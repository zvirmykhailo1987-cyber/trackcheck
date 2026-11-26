# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Can a tool still be seen where it should be?

A template of the tool's box is a poor witness: next to a cover the box holds a piece of the cover, and that piece
is found again in every frame. So a picture is compared with the *scene* instead: the same place in frames where the
tool is known to be somewhere else (aligned for camera movement, evened out for light). What differs from the scene
is foreground; what of it has the colours this tool has where it is plainly seen is the tool. The answer is the share
of the tool's usual foreground that is there now.

    share >= SEEN   the tool is in plain view
    share <= GONE   it is not
    between         partly hidden: not a fault either way
    None            nothing to compare with: the caller must not conclude anything from pixels
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from trackcheck.detect.centred import Centred
from trackcheck.media import Image
from trackcheck.model import UNIT, Box, Layer, Shape, Track, intersection

Array = np.ndarray[Any, np.dtype[Any]]
SEEN = 0.62
GONE = 0.30
MUCH = 1.40  # more than the tool can be: something else of its colours is there
PAD = 0.18  # of the box, on each side: a straight line is not exactly where the tool is
MIN_FOREGROUND = 40  # pixels
REACH = 60  # frames on each side in which scenes and references are looked for
SCENE, PER_PIXEL = 300, 0.8  # work (see work.py)


@dataclass(slots=True)
class Look:
    share: float | None
    why: str = ""


class Witness:
    """Answers for one layer of one clip."""

    def __init__(self, eyes: Any, layer: Layer, width: int, height: int, numbers: list[int], others: list[Layer] | None = None) -> None:
        self.eyes, self.layer, self.w, self.h = eyes, layer, width, height
        self.numbers = numbers
        self.boxes: dict[int, list[tuple[str, Box]]] = {}
        for la in [layer, *(others or [])]:
            for t in la.tracks:
                for s in t.visible():
                    self.boxes.setdefault(s.frame, []).append((t.id if la is layer else "", s.box))
        self._shape: dict[str, dict[int, Shape]] = {t.id: {s.frame: s for s in t.visible()} for t in layer.tracks}
        self._models: dict[tuple[str, int], Model | None] = {}
        self._centred: dict[tuple[str, int, int], Centred] = {}

    # ── geometry ────────────────────────────────────────────────────────────────────────────────

    def rect(self, box: Box) -> tuple[int, int, int, int]:
        px, py = box.w * PAD, box.h * PAD
        x1, y1 = int((box.x1 - px) // UNIT), int((box.y1 - py) // UNIT)
        x2, y2 = int(-(-(box.x2 + px) // UNIT)), int(-(-(box.y2 + py) // UNIT))
        return max(0, x1), max(0, y1), min(self.w, x2), min(self.h, y2)

    def patch(self, n: int, r: tuple[int, int, int, int], dx: float = 0.0, dy: float = 0.0) -> Image | None:
        """The rectangle of frame n, moved by a whole number of pixels; None when it leaves the picture."""
        img = self.eyes.image(n)
        if img is None:
            return None
        ox, oy = round(dx), round(dy)
        x1, y1, x2, y2 = r[0] + ox, r[1] + oy, r[2] + ox, r[3] + oy
        if x1 < 0 or y1 < 0 or x2 > img.shape[1] or y2 > img.shape[0] or x2 - x1 < 8 or y2 - y1 < 8:
            return None
        out: Image = img[y1:y2, x1:x2]
        return out

    def taken(self, n: int, place: Box) -> bool:
        """Some labelled tool is there."""
        there = self.boxes.get(n, [])
        self.eyes.meter.spend(1 + len(there) / 2)
        return any(intersection(place, b) > 0 for _, b in there)

    # ── the scene without the tool ──────────────────────────────────────────────────────────────

    def scene(self, tid: str, n: int, r: tuple[int, int, int, int]) -> tuple[Image, Image, float] | None:
        """(scene, this frame, noise) at one place: the median of frames in which no known box is there."""
        here = self.patch(n, r)
        if here is None:
            return None
        own = self._shape[tid]
        at = bisect_left(self.numbers, n)
        near = self.numbers[max(0, at - REACH) : at + REACH + 1]
        near.sort(key=lambda c: abs(c - n))
        grown = Box((r[0] - 4) * UNIT, (r[1] - 4) * UNIT, (r[2] + 4) * UNIT, (r[3] + 4) * UNIT)
        rows: list[Image] = []
        tried = 0
        sway = round((self.eyes.sway() * 1.2 + 2) * UNIT)
        core = Box(grown.x1 + sway, grown.y1 + sway, grown.x2 - sway, grown.y2 - sway)  # in any frame, wherever the camera
        for c in near:
            if abs(c - n) < 2 or c not in own:  # where the tool is must be known
                continue
            tried += 1
            if tried % 2 and tried > 6:
                continue
            if core.w > 0 and core.h > 0 and self.taken(c, core):
                continue
            move = self.eyes.shift(n, c)
            if move is None:
                continue
            dx, dy = move
            place = grown.moved(round(dx * UNIT), round(dy * UNIT))
            if self.taken(c, place):
                continue
            p = self.patch(c, r, dx, dy)
            if p is None:
                continue
            rows.append(p)
            if len(rows) >= 9:
                break
        if len(rows) < 3:
            return None
        self.eyes.meter.spend(SCENE + here.size * PER_PIXEL)
        stack: Array = np.stack(rows).astype(np.float32)
        mid: Image = np.median(stack, axis=0).astype(np.float32)
        noise = float(np.median(np.abs(stack - mid))) * 1.48
        return mid, here, noise

    def foreground(self, tid: str, n: int, r: tuple[int, int, int, int]) -> tuple[Array, Image, Image] | None:
        """(mask, this frame, scene): what differs from the scene, after evening out the light."""
        got = self.scene(tid, n, r)
        if got is None:
            return None
        mid, here, noise = got
        cur = here.astype(np.float32)
        diff: Array = cur - mid
        # light: the offset most pixels share (the tool is not most of the padded rectangle's border)
        edge = np.ones(diff.shape[:2], bool)
        m = max(2, min(diff.shape[:2]) // 8)
        edge[m:-m, m:-m] = False
        diff = diff - np.median(diff[edge], axis=0)
        size = np.abs(diff).max(axis=2)
        mask = size > max(22.0, 4.0 * noise)
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
        out: tuple[Array, Image, Image] = (mask, here, mid.astype(np.uint8))
        return out

    def colours(self, tid: str, n: int, box: Box) -> Array | None:
        """Colours of what is in the box and is not the scene. A histogram of the whole box is mostly scene, and
        two tools that change sides change scenes."""
        got = self.foreground(tid, n, self.rect(box))
        if got is None or int(got[0].sum()) < MIN_FOREGROUND:
            return None
        hist = np.bincount(Model.quant(got[1])[got[0]], minlength=512).astype(np.float64)
        out: Array = _blur(hist / hist.sum())
        return out

    # ── what the tool looks like ────────────────────────────────────────────────────────────────

    def model(self, tid: str, n: int) -> Model | None:
        """Colours of the tool in frames near n in which it is plainly seen."""
        key = (tid, n // 8)
        if key in self._models:
            return self._models[key]
        own = self._shape[tid]
        frames = sorted(own, key=lambda f: abs(f - n))
        picked: list[tuple[Array, Image, Image]] = []
        self.eyes.meter.spend(len(own))
        for f in frames[: 2 * REACH]:
            if self.eyes.meter.over:
                break  # whoever asked is told that it was not looked at
            self.eyes.meter.spend(1 + len(self.boxes.get(f, [])) / 2)
            s = own[f]
            if s.occluded or abs(f - n) < 1:
                continue
            b = s.box
            if b.x1 <= 2 * UNIT or b.y1 <= 2 * UNIT or b.x2 >= (self.w - 2) * UNIT or b.y2 >= (self.h - 2) * UNIT:
                continue
            if any(t != tid and intersection(b, o) * 20 > b.area for t, o in self.boxes.get(f, [])):
                continue
            if picked and f % 3:
                continue
            got = self.foreground(tid, f, self.rect(b))
            if got is not None and int(got[0].sum()) >= MIN_FOREGROUND:
                picked.append(got)
            if len(picked) >= 8:
                break
        self._models[key] = Model.fit(picked)
        return self._models[key]

    # ── the answer ──────────────────────────────────────────────────────────────────────────────

    def look(self, t: Track, n: int, box: Box) -> Look:
        r = self.rect(box)
        self.eyes.meter.spend(20 + len(self.boxes.get(n, [])))
        for other, b in self.boxes.get(n, []):
            if other != t.id and intersection(b, box) * 10 > 3 * box.area:
                return Look(None, "another box is there")
        model = self.model(t.id, n)
        if model is None:
            return Look(None, "the tool does not stand out from its surroundings")
        got = self.foreground(t.id, n, r)
        if got is None:
            return Look(None, "no frame shows this place without the tool")
        return Look(model.share(*got))

    def beside(self, t: Track, first: int, last: int) -> Centred:
        """The second witness, for the frames of one hole."""
        key = (t.id, first, last)
        if key not in self._centred:
            self._centred[key] = Centred(self.eyes, self._shape[t.id], self.boxes, t.id, first, last)
        return self._centred[key]

    def free(self, t: Track, n: int, box: Box) -> bool:
        """No other box is there."""
        return not any(o != t.id and intersection(b, box) * 10 > 3 * box.area for o, b in self.boxes.get(n, []))


@dataclass(slots=True)
class Model:
    ratio: Array  # per quantised colour: tool against scene
    usual: float  # foreground pixels of tool colours in plain view

    @staticmethod
    def quant(img: Image) -> Array:
        q = (img // 32).astype(np.int32)
        out: Array = q[..., 0] * 64 + q[..., 1] * 8 + q[..., 2]
        return out

    @staticmethod
    def fit(seen: list[tuple[Array, Image, Image]]) -> Model | None:
        if len(seen) < 2:
            return None
        tool = np.zeros(512)
        scene = np.zeros(512)
        for mask, here, mid in seen:
            tool += np.bincount(Model.quant(here)[mask], minlength=512) / mask.sum()
            scene += np.bincount(Model.quant(mid).ravel(), minlength=512) / mask.size
        tool, scene = _blur(tool / tool.sum()), _blur(scene / scene.sum())
        ratio = tool / (tool + scene + 1e-9)
        m = Model(ratio, 1.0)
        counts = sorted(m._count(*s) for s in seen)
        m.usual = float(counts[len(counts) * 3 // 4])
        return m if m.usual >= MIN_FOREGROUND else None

    def _count(self, mask: Array, here: Image, _mid: Image) -> float:
        return float((mask & (self.ratio[Model.quant(here)] > 0.5)).sum())

    def share(self, mask: Array, here: Image, mid: Image) -> float:
        return self._count(mask, here, mid) / self.usual


def _blur(hist: Array) -> Array:
    """Neighbouring colours share their weight, so that a change of light does not move a colour out of the model."""
    cube = hist.reshape(8, 8, 8)
    for axis in range(3):
        cube = 0.6 * cube + 0.2 * np.roll(cube, 1, axis) + 0.2 * np.roll(cube, -1, axis)
    out: Array = cube.ravel()
    return out
