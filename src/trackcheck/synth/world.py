# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""A procedurally drawn world: flat coloured tools moving over a pegboard. No people, no real footage.

The world is the truth: exact positions, what hides what, when a tool is out of the picture. Annotators
(``annotate``) see it imperfectly, and faults (``faults``) are injected into what they wrote.

The generator also plants situations that look like faults and are not (``hard`` list): a tool passing
behind a cover, leaving and coming back, a real dash across the picture, an uneven frame rate, two similar
tools side by side, two recordings made at the same bench.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from trackcheck.formats.tables import frame_times
from trackcheck.media import Image
from trackcheck.model import UNIT, Box, Sample

W, H = 480, 270
Point = tuple[float, float]

# outline of each tool in its own coordinates (pixels, pointing right), and its body colour (BGR)
TOOLS: dict[str, tuple[list[Point], tuple[int, int, int]]] = {
    "gripper": ([(-34, -6), (10, -6), (16, -13), (34, -10), (34, -5), (20, -3), (20, 3), (34, 5), (34, 10), (16, 13), (10, 6), (-34, 6)], (150, 118, 46)),
    "hook": ([(-36, -5), (14, -5), (26, -14), (34, -6), (30, 6), (20, 8), (19, 3), (25, 1), (26, -4), (14, 5), (-36, 5)], (66, 120, 214)),
    "probe": ([(-40, -3), (22, -3), (25, -8), (33, -9), (39, -4), (39, 4), (33, 9), (25, 8), (22, 3), (-40, 3)], (168, 84, 120)),
    "roller": ([(-30, -4), (6, -4), (6, -15), (28, -15), (28, 15), (6, 15), (6, 4), (-30, 4)], (92, 140, 70)),
}  # fmt: skip
BANDS = [(60, 60, 60), (40, 200, 240), (230, 230, 230), (200, 80, 200), (80, 220, 120)]
ATTRIBUTES = {"state": ["open", "closed"]}
SCHEMA: dict[str, dict[str, Any]] = {
    "gripper": {"attributes": ATTRIBUTES},
    "hook": {"attributes": {}},
    "probe": {"attributes": {}},
    "roller": {"attributes": {}},
}


@dataclass(slots=True)
class Hard:
    """Something that looks like a fault and is not."""

    type: str
    clip: str
    first: int
    last: int
    tracks: list[str] = field(default_factory=list)


@dataclass(slots=True)
class Tool:
    track: int
    label: str
    band: int
    scale: float
    path: list[tuple[float, float, float, float]]  # per axis: amplitude, frequency, phase (x, then y, then angle), offset
    home: Point
    angle: float
    spin: float
    dashes: list[tuple[float, float, float]] = field(default_factory=list)  # time, dx, dy
    trips: list[tuple[float, float, float]] = field(default_factory=list)  # out of the picture: from, to, direction (+1 right)
    active: tuple[float, float] = (-1e9, 1e9)

    def pose(self, t: float) -> tuple[float, float, float]:
        ax, ay = self.home
        for i, (amp, freq, phase, _) in enumerate(self.path):
            v = amp * math.sin(2 * math.pi * freq * t + phase)
            if i % 2 == 0:
                ax += v
            else:
                ay += v
        for t0, dx, dy in self.dashes:
            s = 1 / (1 + math.exp(max(-40.0, min(40.0, -(t - t0) / 0.022))))
            ax += dx * s
            ay += dy * s
        for a, b, d in self.trips:
            # smooth out-and-back, fully outside in the middle
            s = max(0.0, min(1.0, (t - a) / 0.55)) * max(0.0, min(1.0, (b - t) / 0.55))
            s = s * s * (3 - 2 * s)
            edge = (W + 60 - ax) if d > 0 else (-60 - ax)
            ax += edge * s
        return ax, ay, self.angle + self.spin * math.sin(2 * math.pi * 0.21 * t + self.angle)

    def outline(self, t: float) -> list[Point]:
        x, y, a = self.pose(t)
        c, s = math.cos(a) * self.scale, math.sin(a) * self.scale
        return [(x + px * c - py * s, y + px * s + py * c) for px, py in TOOLS[self.label][0]]


@dataclass(slots=True)
class Cover:
    """An unlabelled panel in front of everything."""

    x: float
    y: float
    w: float
    h: float
    t0: float
    t1: float
    vx: float

    def rect(self, t: float) -> tuple[int, int, int, int] | None:
        if not self.t0 <= t <= self.t1:
            return None
        x = self.x + self.vx * (t - self.t0)
        return round(x), round(self.y), round(x + self.w), round(self.y + self.h)


@dataclass(slots=True)
class View:
    """What is true about one tool in one frame."""

    box: Box  # the whole outline, cut at the picture's edge
    poly: tuple[int, ...]  # the outline in stored units, not cut
    visible: float  # share of the whole outline that can be seen
    inside: float  # share of the outline inside the picture


@dataclass(slots=True)
class World:
    clip: str
    recording: str
    bench: int
    tools: list[Tool]
    covers: list[Cover]
    frames: list[tuple[int, int]]
    noise: int = 0
    shake: float = 0.0
    flicker: float = 0.0
    origin: int | None = None  # time zero of the movement, when it is not the first frame
    hard: list[Hard] = field(default_factory=list)
    views: dict[int, dict[int, View]] = field(default_factory=dict)  # frame -> track -> view
    _board: Image | None = None

    def seconds(self, t_us: int) -> float:
        return (t_us - (self.frames[0][1] if self.origin is None else self.origin)) / 1e6

    def shift(self, t: float) -> Point:
        if not self.shake:
            return 0.0, 0.0
        return self.shake * math.sin(2.1 * t), self.shake * math.cos(1.7 * t)

    def look(self) -> None:
        """Compute every view once."""
        for n, t_us in self.frames:
            t = self.seconds(t_us)
            sx, sy = self.shift(t)
            polys = {}
            for tool in self.tools:
                if tool.active[0] <= t <= tool.active[1]:
                    polys[tool.track] = [(x + sx, y + sy) for x, y in tool.outline(t)]
            owner = np.zeros((H, W), np.uint8)
            for k, tool in enumerate(self.tools, 1):
                if tool.track in polys:
                    cv2.fillPoly(owner, [_ipts(polys[tool.track])], k)
            for cov in self.covers:
                if r := cov.rect(t):
                    cv2.rectangle(owner, (r[0], r[1]), (r[2] - 1, r[3] - 1), 250, -1)
            row: dict[int, View] = {}
            for k, tool in enumerate(self.tools, 1):
                if tool.track not in polys:
                    continue
                pts = polys[tool.track]
                big = np.zeros((H + 400, W + 400), np.uint8)
                cv2.fillPoly(big, [_ipts([(x + 200, y + 200) for x, y in pts])], 1)
                total = max(1, int(big.sum()))
                inside = int(big[200 : 200 + H, 200 : 200 + W].sum())
                seen = int((owner == k).sum())
                xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                box = Box(_u(min(xs)), _u(min(ys)), _u(max(xs)), _u(max(ys))).clipped(W, H)
                poly = tuple(v for x, y in pts for v in (_u(x), _u(y)))
                row[tool.track] = View(box, poly, seen / total, inside / total)
            self.views[n] = row

    def board(self) -> Image:
        if self._board is None:
            rng = random.Random(f"bench{self.bench}")  # nosec B311 - drawing, not security
            img = np.full((H + 80, W + 80, 3), (246, 244, 242), np.uint8)
            for y in range(12, H + 80, 24):
                for x in range(12, W + 80, 24):
                    cv2.circle(img, (x, y), 2, (214, 209, 204), -1, cv2.LINE_AA)
            for _ in range(7):
                x, y = rng.randrange(10, W), rng.randrange(10, H)
                w, h = rng.randrange(20, 90), rng.randrange(8, 40)
                g = rng.randrange(206, 232)
                cv2.rectangle(img, (x, y), (x + w, y + h), (g + 6, g + 3, g), -1)
            cv2.rectangle(img, (0, H + 22), (W + 80, H + 80), (222, 217, 212), -1)
            for x in range(0, W + 80, 10):
                cv2.line(img, (x, H + 22), (x, H + (34 if x % 50 == 0 else 28)), (150, 146, 142), 1)
            self._board = img
        return self._board

    def draw(self, n: int, t_us: int) -> Image:
        t = self.seconds(t_us)
        sx, sy = self.shift(t)
        ox, oy = 40 - round(sx), 40 - round(sy)
        img = self.board()[oy : oy + H, ox : ox + W].copy()
        for tool in self.tools:
            if not tool.active[0] <= t <= tool.active[1]:
                continue
            x0, y0, _ = tool.pose(t - 0.006)
            x1, y1, _ = tool.pose(t + 0.006)
            far = math.hypot(x1 - x0, y1 - y0) > 14
            if far:  # a fast tool smears: blend three moments of the exposure
                acc = np.zeros((H, W, 3), np.float32)
                for dt in (-0.006, 0.0, 0.006):
                    acc += _tool(img.copy(), tool, t + dt, sx, sy).astype(np.float32)
                img = np.rint(acc / 3).astype(np.uint8)
            else:
                img = _tool(img, tool, t, sx, sy)
        for cov in self.covers:
            if r := cov.rect(t):
                cv2.rectangle(img, (r[0], r[1]), (r[2] - 1, r[3] - 1), (202, 198, 196), -1)
                cv2.rectangle(img, (r[0], r[1]), (r[2] - 1, r[3] - 1), (168, 164, 160), 1)
                for k in range(r[0] + 8, r[2], 14):
                    cv2.line(img, (k, r[1]), (max(r[0], k - 8), r[3] - 1), (192, 188, 186), 1)
        if self.flicker or self.noise:
            gain = 1 + self.flicker * math.sin(11.0 * t)
            f = img.astype(np.float32) * gain
            if self.noise:
                rs = np.random.RandomState((hash_int(self.clip) + n) % 2**31)
                f += rs.randint(-self.noise, self.noise + 1, (H, W, 1))
            img = np.clip(np.rint(f), 0, 255).astype(np.uint8)
        return img

    def images(self) -> dict[int, Image]:
        return {n: self.draw(n, t) for n, t in self.frames}

    def kinematics(self, arms: dict[str, Tool], um_per_px: int, rng: random.Random, offset_us: int = 0, drift_ppm: int = 0) -> list[Sample]:
        t0, t1 = self.frames[0][1] - 600_000, self.frames[-1][1] + 600_000
        out = []
        for arm, tool in sorted(arms.items()):
            t = t0
            while t <= t1:
                x, y, _ = tool.pose(self.seconds(t))
                when = t + offset_us + (t - t0) * drift_ppm // 1_000_000
                out.append(
                    Sample(
                        when,
                        arm,
                        round(x * um_per_px + rng.gauss(0, 60)),
                        round(y * um_per_px + rng.gauss(0, 60)),
                        round(rng.gauss(0, 200)),
                    )
                )
                t += 10_000
        return sorted(out, key=lambda s: (s.t_us, s.arm))


def hash_int(text: str) -> int:
    v = 0
    for ch in text:
        v = (v * 131 + ord(ch)) % 2**31
    return v


def _u(v: float) -> int:
    return round(v * UNIT)


def _ipts(pts: list[Point]) -> np.ndarray[Any, np.dtype[np.int32]]:
    return np.array([[round(x), round(y)] for x, y in pts], np.int32)


def _tool(img: Image, tool: Tool, t: float, sx: float, sy: float) -> Image:
    pts = [(x + sx, y + sy) for x, y in tool.outline(t)]
    color = TOOLS[tool.label][1]
    fixed = np.array([[round(x * 16), round(y * 16)] for x, y in pts], np.int32)
    cv2.fillPoly(img, [fixed], color, cv2.LINE_AA, 4)
    dark = tuple(int(c * 0.55) for c in color)
    cv2.polylines(img, [fixed], True, dark, 1, cv2.LINE_AA, 4)
    x, y, a = tool.pose(t)
    c, s = math.cos(a) * tool.scale, math.sin(a) * tool.scale
    band = [(-24, -6), (-14, -6), (-14, 6), (-24, 6)]
    bp = np.array([[round((x + sx + px * c - py * s) * 16), round((y + sy + px * s + py * c) * 16)] for px, py in band], np.int32)
    cv2.fillPoly(img, [bp], BANDS[tool.band % len(BANDS)], cv2.LINE_AA, 4)
    return img


def make_tool(rng: random.Random, track: int, label: str, home: Point, calm: float = 1.0) -> Tool:
    path = []
    for i in range(4):
        amp = rng.uniform(18, 46) * calm / (1 + i // 2)
        path.append((amp, rng.uniform(0.12, 0.34) * (1 + i // 2), rng.uniform(0, 6.28), 0.0))
    return Tool(track, label, rng.randrange(len(BANDS)), rng.uniform(0.85, 1.25), path, home, rng.uniform(0, 6.28), rng.uniform(0.2, 0.6))


RATES = [(25, 1), (30, 1), (30000, 1001), (24000, 1001)]


def make_frames(rng: random.Random, n: int, variable: bool) -> list[tuple[int, int]]:
    start = rng.randrange(10**6, 10**9)
    if not variable:
        num, den = rng.choice(RATES)
        return frame_times(n, num, den, start)
    out, t = [], start
    slow_from, slow_to = sorted(rng.sample(range(20, n - 5), 2))
    late = rng.randrange(10, n - 10) if rng.random() < 0.4 else -1  # one late frame, nothing lost
    for i in range(n):
        out.append((i, t))
        step = 33_333 if not slow_from <= i < slow_to else 66_667
        t += step + rng.randrange(-4_000, 4_001) + (step * rng.randrange(40, 85) // 100 if i == late else 0)
    return out


def make_world(seed: str, clip: str, recording: str, bench: int, n: int = 150, calm: float = 1.0, periodic: bool = False) -> World:
    """One clip, with a random choice of the situations that only look like faults."""
    rng = random.Random(f"world:{seed}")  # nosec B311
    variable = rng.random() < 0.3
    frames = make_frames(rng, n, variable)
    length = (frames[-1][1] - frames[0][1]) / 1e6
    count = rng.choice([2, 2, 3, 3, 4])
    homes = [(W * 0.22, H * 0.3), (W * 0.72, H * 0.32), (W * 0.3, H * 0.74), (W * 0.76, H * 0.76)]
    rng.shuffle(homes)
    labels = [rng.choice(list(TOOLS)) for _ in range(count)]
    if rng.random() < 0.5 and count >= 2:
        labels[1] = labels[0]  # two of a kind, so identities can be confused
    tools = []
    for i in range(count):
        hx, hy = homes[i]
        tool = make_tool(rng, i + 1, labels[i], (hx + rng.uniform(-20, 20), hy + rng.uniform(-14, 14)), calm)
        if periodic:
            tool.path = [(rng.uniform(40, 60), 1.0, rng.uniform(0, 6.28), 0.0)]
        tools.append(tool)
    w = World(clip, recording, bench, tools, [], frames)
    if variable:
        w.hard.append(Hard("variable_frame_rate", clip, frames[0][0], frames[-1][0]))
    if rng.random() < 0.35:
        w.noise = rng.choice([3, 6, 10])
    if rng.random() < 0.3:
        w.flicker = rng.uniform(0.02, 0.07)
    if rng.random() < 0.25:
        w.shake = rng.uniform(2, 7)
    if calm >= 1 and not periodic:
        _situations(rng, w, length)
    w.look()
    _note_hard(w)
    return w


def _situations(rng: random.Random, w: World, length: float) -> None:
    tools = w.tools
    if rng.random() < 0.45:  # a real dash
        tool = rng.choice(tools)
        x = tool.home[0]
        dx = rng.uniform(110, 190) * (1 if x < W / 2 else -1)
        tool.dashes.append((rng.uniform(0.2, 0.8) * length, dx, rng.uniform(-30, 30)))
    if rng.random() < 0.45:  # leaves and comes back
        tool = rng.choice(tools)
        if not tool.dashes:
            a = rng.uniform(0.1, 0.45) * length
            tool.trips.append((a, a + rng.uniform(1.5, 2.2), 1 if tool.home[0] > W / 2 else -1))
    if rng.random() < 0.5:  # a cover slides in front
        tool = rng.choice(tools)
        if not tool.trips:
            t0 = rng.uniform(0.1, 0.7) * length
            x, y, _ = tool.pose(t0 + 0.25)
            speed = rng.uniform(220, 420) * rng.choice([-1, 1])
            width = rng.uniform(95, 130)
            w.covers.append(Cover(x - width / 2 - speed * 0.3, y - 60, width, 120, t0, t0 + 0.6, speed))
    if len(tools) >= 2 and tools[0].label == tools[1].label and rng.random() < 0.5:  # two alike, close together
        one, two = tools[0], tools[1]
        two.path, two.angle, two.spin, two.scale = list(one.path), one.angle, one.spin, one.scale
        two.home = (one.home[0] + rng.uniform(4, 12), one.home[1] + rng.uniform(4, 12))
        two.dashes, two.trips = list(one.dashes), list(one.trips)
        two.band = (one.band + 1) % len(BANDS)
        w.hard.append(Hard("similar_side_by_side", w.clip, w.frames[0][0], w.frames[-1][0], ["1", "2"]))
    if rng.random() < 0.2 and len(tools) >= 3:  # one tool is exchanged for another of the same kind
        old = tools[-1]
        if not old.trips and not old.dashes:
            t = rng.uniform(0.4, 0.6) * length
            new = Tool(len(tools) + 1, old.label, old.band + 2, old.scale, list(old.path), old.home, old.angle + 0.5, old.spin)
            old.active, new.active = (-1e9, t), (t + 0.12, 1e9)
            tools.append(new)
            i = min(range(len(w.frames)), key=lambda k: abs(w.seconds(w.frames[k][1]) - t))
            w.hard.append(Hard("tool_exchange", w.clip, max(0, i - 2), i + 6, [str(old.track), str(new.track)]))


def _note_hard(w: World) -> None:
    """Derive the occlusion, leaving and dash records from what really happened."""
    numbers = [n for n, _ in w.frames]
    for tool in w.tools:
        tr = tool.track
        hidden = [n for n in numbers if tr in w.views[n] and w.views[n][tr].visible < 0.15 and w.views[n][tr].inside > 0.5]
        out = [n for n in numbers if tr in w.views[n] and w.views[n][tr].inside <= 0.25]
        if hidden:
            w.hard.append(Hard("occlusion", w.clip, hidden[0], hidden[-1], [str(tr)]))
        if out:
            w.hard.append(Hard("leave_and_return", w.clip, out[0], out[-1], [str(tr)]))
        for t0, _, _ in tool.dashes:
            i = min(range(len(numbers)), key=lambda k: abs(w.seconds(w.frames[k][1]) - t0))
            w.hard.append(Hard("fast_real_motion", w.clip, numbers[max(0, i - 4)], numbers[min(len(numbers) - 1, i + 4)], [str(tr)]))
