# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""What the pictures say. Scores are integers in thousandths, so a threshold never sits on a float's last bit."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from trackcheck.detect.work import Meter, Reel
from trackcheck.media import Frames, Image
from trackcheck.model import UNIT, Box

Array = np.ndarray[Any, np.dtype[Any]]
Ref = tuple[int, Box]


STILL = 0.7  # pixels
SWAY_FRAMES = 30
SMALL_WIDE = 200
SAME_SCENE = 0.8  # grey levels: two pictures that differ by less have not moved
BETTER = 0.85  # of the difference without moving
SMALLS = 400  # small pictures kept, of all clips together
MOVED, SMALL, MATCH = 1500, 1000, 0.08  # work (see work.py): one registration, one small picture, one pixel searched


class Eyes:
    """Looks at one clip. Every answer is None when the picture is not there or too little of it is."""

    def __init__(
        self,
        frames: Frames | None,
        size: tuple[int, int] = (0, 0),
        tools: Callable[[int], list[Box]] | None = None,
        meter: Meter | None = None,
        smalls: OrderedDict[tuple[int, int], Array | None] | None = None,
    ) -> None:
        self.frames, self.size = frames, size
        self.tools = tools or (lambda _n: [])  # boxes of the labelled tools in a frame
        self.meter = meter or Meter()
        self._reel = Reel(self.meter, frames, size) if frames is not None else None
        self._smalls: OrderedDict[tuple[int, int], Array | None] = OrderedDict() if smalls is None else smalls
        self._scale = 1
        self._sway: float | None = None
        self._shifts: dict[tuple[int, int], tuple[float, float] | None] = {}

    def image(self, n: int) -> Image | None:
        if self.frames is None or self._reel is None:
            return None
        self._reel.get(n)
        return self.frames.get(n)

    def small(self, n: int) -> Array | None:
        """Grey picture at about 200 pixels wide without its slow changes and without the labelled tools, for
        registration: the question is how the scene moved, not what moved in it."""
        key = (id(self), n)
        if key not in self._smalls:
            img = self.image(n)
            if img is None:
                self._smalls[key] = None
            else:
                self.meter.spend(SMALL + img.size / 300)
                k = max(1, round(img.shape[1] / SMALL_WIDE))
                self._scale = k
                g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                size = (max(16, g.shape[1] // k), max(16, g.shape[0] // k))
                f: Array = cv2.resize(g, size, interpolation=cv2.INTER_AREA).astype(np.float32)
                seen = np.ones(f.shape, np.float32)
                tools = self.tools(n)
                self.meter.spend(2 * len(tools))
                for b in tools:
                    x1, y1 = int(b.x1 // (UNIT * k)) - 3, int(b.y1 // (UNIT * k)) - 3
                    x2, y2 = int(b.x2 // (UNIT * k)) + 4, int(b.y2 // (UNIT * k)) + 4
                    seen[max(0, y1) : max(0, y2), max(0, x1) : max(0, x2)] = 0
                slow = cv2.GaussianBlur(f * seen, (0, 0), 6) / np.maximum(cv2.GaussianBlur(seen, (0, 0), 6), 1e-3)
                f = (f - slow) * seen
                f[(f == 0) & (seen > 0)] = 1e-3  # 0 is kept for what is not looked at
                self._smalls[key] = f
            got = self._smalls[key]
            while len(self._smalls) > SMALLS:
                self._smalls.popitem(last=False)
            return got
        return self._smalls[key]

    def _moved(self, a: int, b: int) -> tuple[float, float] | None:
        """Phase correlation proposes a movement; it is taken only if the pictures really fit better that way. On
        a bare background the correlation finds nothing and says something all the same."""
        pa, pb = self.small(a), self.small(b)
        if pa is None or pb is None or pa.shape != pb.shape:
            return None
        self.meter.spend(MOVED)
        h, w = pa.shape
        window = cv2.createHanningWindow((w, h), cv2.CV_32F)
        (dx, dy), _ = cv2.phaseCorrelate(pa * window, pb * window)
        if abs(dx) > 0.15 * w or abs(dy) > 0.15 * h or np.hypot(dx, dy) < 0.15:
            return 0.0, 0.0
        back = cv2.warpAffine(pb, np.array([[1, 0, -dx], [0, 1, -dy]], np.float32), (w, h), flags=cv2.INTER_LINEAR)
        seen = (pa != 0) & (back != 0) & (pb != 0)
        if float(seen.mean()) < 0.25:
            return 0.0, 0.0
        moved = float(np.minimum(np.abs(pa - back)[seen], 20).mean())
        fixed = float(np.minimum(np.abs(pa - pb)[seen], 20).mean())
        return (dx * self._scale, dy * self._scale) if fixed > SAME_SCENE and moved < BETTER * fixed else (0.0, 0.0)

    def sway(self) -> float:
        """The most the scene moves between a few pictures of the clip, in pixels. A fixed camera needs no comparison
        of every pair of frames."""
        if self._sway is None:
            some = self.frames.numbers() if self.frames is not None else []
            some = some[:: max(1, len(some) // SWAY_FRAMES)]
            at = [(0.0, 0.0), *(m for b in some[1:] if (m := self._moved(some[0], b)) is not None)]
            self._sway = max(max(p[axis] for p in at) - min(p[axis] for p in at) for axis in (0, 1))
        return self._sway

    def shift(self, a: int, b: int) -> tuple[float, float] | None:
        """How far the scene moved from frame a to frame b, in pixels (camera movement)."""
        if a == b or self.sway() < STILL:
            return 0.0, 0.0
        key = (min(a, b), max(a, b))
        if key not in self._shifts:
            self._shifts[key] = self._moved(*key)
        got = self._shifts[key]
        if got is None:
            return None
        return got if a < b else (-got[0], -got[1])

    def crop(self, n: int, box: Box, pad: int = 0) -> Image | None:
        img = self.image(n)
        if img is None:
            return None
        h, w = img.shape[:2]
        x1, y1 = max(0, box.x1 // UNIT - pad), max(0, box.y1 // UNIT - pad)
        x2, y2 = min(w, -(-box.x2 // UNIT) + pad), min(h, -(-box.y2 // UNIT) + pad)
        if x2 - x1 < 6 or y2 - y1 < 6:
            return None
        out: Image = img[y1:y2, x1:x2]
        return out

    def match(self, refs: list[Ref], n: int, box: Box, search: int) -> int | None:
        """How well the object seen in `refs` can be found in frame n within `search` pixels of `box`
        (normalised correlation, 1000 = identical)."""
        best: int | None = None
        for rn, rbox in refs:
            tpl = self.crop(rn, rbox)
            if tpl is None:
                continue
            # search window: room for the template around the centre of the expected box
            th, tw = tpl.shape[:2]
            cx, cy = box.cx2 // 2, box.cy2 // 2
            hw, hh = tw * UNIT // 2, th * UNIT // 2
            win = self.crop(n, Box(cx - hw, cy - hh, cx + hw, cy + hh), search + 1)
            if win is None or win.shape[0] < th or win.shape[1] < tw:
                continue
            if float(tpl.std()) < 2.0 or float(win.std()) < 2.0:
                score = 0
            else:
                self.meter.spend(100 + win.size * MATCH)
                res = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
                score = round(float(np.nan_to_num(res).max()) * 1000)
            best = score if best is None else max(best, score)
        return best

    def same(self, a: int, b: int, box: Box) -> bool:
        """Nothing changed at this place between two frames (camera movement and light allowed for)."""
        move = self.shift(a, b)
        pa = self.crop(a, box, 2)
        if move is None or pa is None:
            return False
        self.meter.spend(100 + pa.size / 20)
        pb = self.crop(b, box.moved(round(move[0]) * UNIT, round(move[1]) * UNIT), 2)
        if pb is None or pb.shape != pa.shape:
            return False
        d = pb.astype(np.float32) - pa.astype(np.float32)
        d -= np.median(d, axis=(0, 1))
        size = np.abs(d).max(axis=2)
        noise = float(np.median(size))
        return float((size > max(24.0, 4.0 * noise)).mean()) < 0.06 and noise < 20

    def colours(self, n: int, box: Box) -> Array | None:
        """A colour histogram of the box, for telling two similar tools apart."""
        c = self.crop(n, box)
        if c is None:
            return None
        self.meter.spend(50 + c.size / 100)
        q = (c // 43).astype(np.int32).reshape(-1, 3)
        hist = np.bincount(q[:, 0] * 36 + q[:, 1] * 6 + q[:, 2], minlength=216).astype(np.float64)
        return hist / hist.sum()

    @staticmethod
    def distance(a: Array, b: Array) -> int:
        """0 (same colours) to 1000 (nothing in common)."""
        return round((1.0 - float(np.minimum(a, b).sum())) * 1000)


@dataclass(slots=True)
class Thumbs:
    numbers: list[int]  # frames that were decoded
    grey: Array  # frames x height x width
    room: Array  # median of a few frames, larger: the scene without what moves
    bad: list[int]  # frames whose picture is there but cannot be decoded
    sizes: dict[tuple[int, int], list[int]]  # (width, height) of the pictures -> frames


THUMB_FRAMES = 4000  # a longer clip is sampled


def thumbnails(frames: Frames, numbers: list[int], wide: int = 64, room_wide: int = 400) -> Thumbs:
    have = set(frames.numbers())
    want = [n for n in numbers if n in have]
    if len(want) > THUMB_FRAMES:
        want = want[:: -(-len(want) // THUMB_FRAMES)]
    bad: list[int] = []
    sizes: dict[tuple[int, int], list[int]] = {}
    grey: list[Array] = []
    rooms: list[Array] = []
    out: list[int] = []
    first: tuple[int, int] | None = None
    step = max(1, len(want) // 15)
    for i, n in enumerate(want):
        img = frames.get(n)
        if img is None:
            bad.append(n)
            continue
        h, w = img.shape[:2]
        sizes.setdefault((w, h), []).append(n)
        if first is None:
            first = (w, h)
        if (w, h) != first:
            continue
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        grey.append(cv2.resize(g, (wide, max(4, round(h * wide / w))), interpolation=cv2.INTER_AREA))
        out.append(n)
        if i % step == 0 and len(rooms) < 21:
            rooms.append(cv2.resize(g, (room_wide, max(4, round(h * room_wide / w))), interpolation=cv2.INTER_AREA))
    if not grey:
        empty = np.zeros((0, 4, wide), np.uint8)
        return Thumbs([], empty, empty[:0], bad, sizes)
    return Thumbs(out, np.stack(grey), np.median(np.stack(rooms), axis=0).astype(np.uint8), bad, sizes)
