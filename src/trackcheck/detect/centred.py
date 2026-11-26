# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""The second witness: what moves with the box.

Used where no frame shows the place without the tool (it hardly moves). Crops of the box from frames before and after
are laid on one another. Pixels that stay the same in them while the box travels over the picture are the tool;
a post or the table slides through such a stack and drops out. Of those, the ones that are found just as well next to
the box say nothing and are dropped too. What is left is looked for where the tool should be.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from trackcheck.media import Image
from trackcheck.model import UNIT, Box, Shape, intersection

Array = np.ndarray[Any, np.dtype[Any]]
SIDE = 48  # crops are brought to at most this size
STEADY = 16  # grey levels a pixel of the tool may wander
CLOSE = 30  # grey levels within which a pixel is found again
LEAST = 40  # pixels
SPREAD = 0.35  # of the box's diagonal the references must travel, or nothing can be told apart
SEARCH = 0.14  # of the box, how far off the straight line the tool may be
CROP = 120  # work (see work.py)


class Centred:
    """Built for one track around one hole."""

    def __init__(self, eyes: Any, own: dict[int, Shape], boxes: dict[int, list[tuple[str, Box]]], tid: str, first: int, last: int) -> None:
        self.eyes, self.tid, self.boxes = eyes, tid, boxes
        self.mask: Array | None = None
        eyes.meter.spend(2 * len(own))
        near = [f for f in own if f < first - 1 or f > last + 1]
        before = sorted((f for f in near if f < first), reverse=True)[:45]
        after = sorted(f for f in near if f > last)[:45]
        good = [f for side in (before, after) for f in self._plain(side, own)[::3][:6]]
        if len(good) < 5:
            return
        some = [own[f].box for f in good]
        w, h = float(np.median([b.w for b in some])) / UNIT, float(np.median([b.h for b in some])) / UNIT
        scale = min(1.0, SIDE / max(w, h))
        self.size = max(8, round(w * scale)), max(8, round(h * scale))
        cx, cy = [b.cx2 / 2 for b in some], [b.cy2 / 2 for b in some]
        if np.hypot(max(cx) - min(cx), max(cy) - min(cy)) < SPREAD * float(np.median([b.diag for b in some])):
            return
        crops = [c for f in good if (c := self._crop(f, own[f].box)) is not None]
        if len(crops) < 5:
            return
        stack: Array = np.stack(crops).astype(np.float32)
        mid: Array = np.median(stack, axis=0)
        stack = stack - np.median(stack - mid, axis=(1, 2))[:, None, None, :]
        mid = np.median(stack, axis=0)
        steady = np.median(np.abs(stack - mid).max(axis=3), axis=0) < STEADY
        self.mid = mid
        beside = []
        for f in good:
            b = own[f].box
            for dx, dy in ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0), (0.5, 0.5), (-0.5, -0.5)):
                o = b.moved(round(dx * b.w), round(dy * b.h))
                if not any(intersection(o, x) > 0 for t, x in boxes.get(f, []) if t != tid) and (c := self._crop(f, o)) is not None:
                    beside.append(self._close(c.astype(np.float32)))
        if len(beside) < 6:
            return
        mask = steady & (np.mean(beside, axis=0) < 0.4)
        if int(mask.sum()) < LEAST:
            return
        self.mask = mask
        usual = [s for f in good if (s := self._best(f, own[f].box)) is not None]
        null = [s for f in good if (s := self._best(f, own[f].box.moved(own[f].box.w, own[f].box.h // 2))) is not None]
        self.usual = float(np.median(usual)) if usual else 0.0
        self.null = float(np.median(null)) if null else 0.0
        if self.usual < 0.5 or self.null > 0.6 * self.usual:
            self.mask = None

    def _plain(self, frames: list[int], own: dict[int, Shape]) -> list[int]:
        out = []
        for f in frames:
            b = own[f].box
            self.eyes.meter.spend(1 + len(self.boxes.get(f, [])) / 2)
            if own[f].occluded or b.x1 <= 2 * UNIT or b.y1 <= 2 * UNIT:
                continue
            if any(t != self.tid and intersection(b, o) * 20 > b.area for t, o in self.boxes.get(f, [])):
                continue
            out.append(f)
        return out

    def _crop(self, n: int, box: Box, dx: float = 0.0, dy: float = 0.0) -> Image | None:
        img = self.eyes.image(n)
        if img is None:
            return None
        x1, y1 = round(box.x1 / UNIT + dx), round(box.y1 / UNIT + dy)
        x2, y2 = round(box.x2 / UNIT + dx), round(box.y2 / UNIT + dy)
        if x1 < 0 or y1 < 0 or x2 > img.shape[1] or y2 > img.shape[0] or x2 - x1 < 6 or y2 - y1 < 6:
            return None
        self.eyes.meter.spend(CROP + (x2 - x1) * (y2 - y1) / 300)
        out: Image = cv2.resize(img[y1:y2, x1:x2], self.size, interpolation=cv2.INTER_AREA)
        return out

    def _close(self, crop: Array) -> Array:
        d = crop - self.mid
        d = d - np.clip(np.median(d, axis=(0, 1)), -25, 25)
        out: Array = np.abs(d).max(axis=2) < CLOSE
        return out

    def _best(self, n: int, box: Box) -> float | None:
        if self.mask is None:
            return None
        best: float | None = None
        sx, sy = SEARCH * box.w / UNIT, SEARCH * box.h / UNIT
        for dx in (0.0, -sx, -sx / 2, sx / 2, sx):
            for dy in (0.0, -sy, -sy / 2, sy / 2, sy):
                c = self._crop(n, box, dx, dy)
                if c is not None:
                    v = float(self._close(c.astype(np.float32))[self.mask].mean())
                    best = v if best is None else max(best, v)
        return best

    def share(self, n: int, box: Box) -> float | None:
        """0 = what is found next to the tool, 1 = what is found when it is plainly seen."""
        v = self._best(n, box)
        return None if v is None else max(0.0, (v - self.null) / (self.usual - self.null))
