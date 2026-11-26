# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""What detectors share: the dataset, its pictures, and the findings made so far."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import OrderedDict

from trackcheck.dataset import Dataset
from trackcheck.detect.pixels import Array, Eyes, Thumbs, thumbnails
from trackcheck.detect.presence import Witness
from trackcheck.detect.work import CLIP_LAYERS, RUN_BASE, RUN_CLIPS, Meter, Work, limit_of
from trackcheck.model import UNIT, Box, Clip, Finding, Layer, Shape, Track, lerp_box

MAX_PER_CHECK = 400  # findings of one kind in one layer; a file that is wrong everywhere is said to be so once
MAX_PER_FRAME = 250  # boxes of one layer in one frame; beyond it boxes are not compared with each other


class Context:
    def __init__(self, ds: Dataset) -> None:
        self.ds = ds
        self._findings: list[Finding] = []
        self._by_layer: dict[tuple[str, str], list[Finding]] = {}
        self.skipped: list[str] = []
        self.meter = Meter()
        self._work: dict[tuple[str, str], Work] = {}
        self._run = Work(RUN_BASE + sum(limit_of(len(c.frames), c.width, c.height) for c in ds.clips.values()) // RUN_CLIPS)
        self._unseen: dict[tuple[str, str], dict[str, int]] = {}
        self._smalls: OrderedDict[tuple[int, int], Array | None] = OrderedDict()
        self._eyes: dict[str, Eyes] = {}
        self._times: dict[str, dict[int, int]] = {}
        self._numbers: dict[str, list[int]] = {}
        self._thumbs: dict[str, Thumbs | None] = {}
        self._witness: dict[tuple[str, str], Witness] = {}
        self._frames: dict[tuple[str, str], dict[int, list[tuple[Track, Shape]]]] = {}

    # ── findings ────────────────────────────────────────────────────────────────────────────────

    @property
    def findings(self) -> list[Finding]:
        return self._findings

    def add(self, found: list[Finding]) -> None:
        counts: dict[tuple[str, str, str], int] = {}
        for f in found:
            key = (f.kind, f.clip, f.annotator)
            counts[key] = counts.get(key, 0) + 1
            if counts[key] <= MAX_PER_CHECK:
                self._findings.append(f)
                self._by_layer.setdefault((f.clip, f.annotator), []).append(f)
        for (kind, clip, who), n in counts.items():
            if n > MAX_PER_CHECK:
                by = f" by {who}" if who else ""
                self.skipped.append(f"{clip}{by}: {n} findings of kind {kind}; only the first {MAX_PER_CHECK} are listed")

    def near(self, kind: set[str], clip: str, annotator: str, track: str, first: int, last: int, margin: int = 2) -> bool:
        """Is there already a finding of these kinds about this track around these frames?"""
        return any(
            f.kind in kind and (track in f.tracks or not f.tracks) and f.first - margin <= last and f.last + margin >= first
            for f in self._by_layer.get((clip, annotator), [])
        )

    def of(self, clip: str, annotator: str) -> list[Finding]:
        return self._by_layer.get((clip, annotator), [])

    # ── work ────────────────────────────────────────────────────────────────────────────────────

    def work(self, clip: Clip, annotator: str) -> Work:
        key = (clip.id, annotator)
        if key not in self._work:
            limit = limit_of(len(clip.frames), clip.width, clip.height)
            whole = self._work.setdefault((clip.id, "\0"), Work(CLIP_LAYERS * limit, self._run))
            self._work[key] = Work(limit, whole)
        return self._work[key]

    def room(self, clip: Clip, layer: Layer) -> bool:
        """From here on this layer pays for what is looked at. False when it has nothing left."""
        self.meter.work = self.work(clip, layer.annotator)
        return not self.meter.over

    def unseen(self, clip: Clip, layer: Layer, what: str, n: int = 1) -> None:
        """Something was not looked at; the report will say how much."""
        of = self._unseen.setdefault((clip.id, layer.annotator), {})
        of[what] = of.get(what, 0) + n

    def said(self) -> list[str]:
        """What was not checked, and why."""
        out = list(self.skipped)
        for (clip, who), of in self._unseen.items():
            left = ", ".join(f"{n} {what}" for what, n in sorted(of.items()))
            out.append(f"{clip} by {who}: not looked at, there was too much to look at in this layer: {left}")
        return sorted(set(out))

    # ── a clip ──────────────────────────────────────────────────────────────────────────────────

    def eyes(self, clip: str) -> Eyes:
        if clip not in self._eyes:
            frames = self.ds.open_frames(clip)
            if frames is None:
                self.skipped.append(f"{clip}: no pictures, so gaps and jumps are judged from the numbers alone")
            layers = self.ds.layers_of(clip)

            def tools(n: int) -> list[Box]:
                return [s.box for la in layers for _, s in self.by_frame(la).get(n, [])]

            size = (self.ds.clips[clip].width, self.ds.clips[clip].height)
            self._eyes[clip] = Eyes(frames, size, tools, self.meter, self._smalls)
        return self._eyes[clip]

    def times(self, clip: str) -> dict[int, int]:
        if clip not in self._times:
            self._times[clip] = self.ds.clips[clip].time_of()
        return self._times[clip]

    def numbers(self, clip: str) -> list[int]:
        if clip not in self._numbers:
            self._numbers[clip] = [n for n, _ in self.ds.clips[clip].frames]
        return self._numbers[clip]

    def between(self, clip: str, a: int, b: int) -> list[int]:
        """The clip's frames strictly between two numbers. Never longer than the clip, whatever the numbers are."""
        n = self.numbers(clip)
        return n[bisect_right(n, a) : bisect_left(n, b)]

    def media_hash(self, clip: str) -> str:
        """Content of a clip's media file. Two paths may hold the same file; a path is not the content."""
        return self.ds.media_hash(clip)

    def thumbs(self, clip: str) -> Thumbs | None:
        """Every picture of a clip once, small. The one pass that decodes everything: it also finds the pictures
        that cannot be decoded."""
        if clip not in self._thumbs:
            frames = self.ds.open_frames(clip)
            self._thumbs[clip] = thumbnails(frames, self.numbers(clip)) if frames is not None else None
        return self._thumbs[clip]

    # ── a layer ─────────────────────────────────────────────────────────────────────────────────

    def layers(self) -> list[tuple[Clip, Layer]]:
        return [(self.ds.clips[k[0]], self.ds.layers[k]) for k in sorted(self.ds.layers)]

    def by_frame(self, layer: Layer) -> dict[int, list[tuple[Track, Shape]]]:
        key = (layer.clip, layer.annotator)
        if key not in self._frames:
            out: dict[int, list[tuple[Track, Shape]]] = {}
            for t in layer.tracks:
                for s in t.visible():
                    out.setdefault(s.frame, []).append((t, s))
            self._frames[key] = out
        return self._frames[key]

    def crowded(self, layer: Layer) -> bool:
        """Too many boxes in one frame to compare them with each other."""
        most = max((len(v) for v in self.by_frame(layer).values()), default=0)
        if most > MAX_PER_FRAME:
            note = f"{layer.clip} by {layer.annotator}: {most} boxes in one frame, so boxes are not compared with each other"
            if note not in self.skipped:
                self.skipped.append(note)
            return True
        return False

    def witness(self, clip: Clip, layer: Layer) -> Witness:
        key = (layer.clip, layer.annotator)
        if key not in self._witness:
            self._witness[key] = Witness(self.eyes(clip.id), layer, clip.width, clip.height, self.numbers(clip.id))
        return self._witness[key]

    def at(self, clip: str, a: Shape, b: Shape, frame: int) -> Box:
        """Where the object should be at `frame`, in a straight line in time (not in frame numbers: the frame
        rate may vary)."""
        t = self.times(clip)
        ta, tb, tf = t.get(a.frame), t.get(b.frame), t.get(frame)
        if ta is None or tb is None or tf is None or tb <= ta:
            return lerp_box(a.box, b.box, frame - a.frame, max(1, b.frame - a.frame))
        return lerp_box(a.box, b.box, tf - ta, tb - ta)


def curved(times: dict[int, int], before: list[Shape], after: list[Shape], frame: int) -> Box | None:
    """Where the object should be at `frame` if it goes on as it went before the hole and comes as it goes on after:
    a cubic through both sides. `before` ends at the hole, `after` starts there. None when the sides are too short."""
    if len(before) < 3 or len(after) < 3 or frame not in times:
        return None
    p0, p, q, q1 = before[-3], before[-1], after[0], after[2]
    a, b, c, d = (times.get(s.frame) for s in (p0, p, q, q1))
    if a is None or b is None or c is None or d is None or not a < b < c < d:
        return None
    h = c - b
    u = (times[frame] - b) / h
    out = []
    for name in ("x1", "y1", "x2", "y2"):
        v0, v1, v2, v3 = (getattr(s.box, name) for s in (p0, p, q, q1))
        m1, m2 = (v1 - v0) / (b - a) * h, (v3 - v2) / (d - c) * h
        out.append(round((2 * u**3 - 3 * u**2 + 1) * v1 + (u**3 - 2 * u**2 + u) * m1 + (-2 * u**3 + 3 * u**2) * v2 + (u**3 - u**2) * m2))
    return Box(*out) if out[2] > out[0] and out[3] > out[1] else None


def px(units: float) -> str:
    """Stored units as pixels for a message."""
    return f"{units / UNIT:.0f} px"


def touches_edge(box: Box, clip: Clip, margin: int = 3) -> bool:
    m = margin * UNIT
    return box.x1 <= m or box.y1 <= m or box.x2 >= clip.width * UNIT - m or box.y2 >= clip.height * UNIT - m


def centre_distance(a: Box, b: Box) -> float:
    return float((((a.cx2 - b.cx2) ** 2 + (a.cy2 - b.cy2) ** 2) ** 0.5) / 2)


def set_box(clip: Clip, annotator: str, t: Track, frame: int, box: Box) -> dict[str, object]:
    box = box.clipped(clip.width, clip.height)
    return {"op": "set_box", "clip": clip.id, "annotator": annotator, "track": t.id, "frame": frame, "box": box.as_list()}


def sample(frames: list[int], n: int = 7) -> list[int]:
    """At most n of the frames, both ends included."""
    return frames if len(frames) <= n else [frames[round(i * (len(frames) - 1) / (n - 1))] for i in range(n)]
