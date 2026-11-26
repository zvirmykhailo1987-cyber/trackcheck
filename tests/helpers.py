# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""A tiny world for tests: textured blocks on a plain board, exact positions, no generator involved."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from trackcheck.dataset import Dataset
from trackcheck.media import ArrayFrames, Image
from trackcheck.model import UNIT, Box, Clip, Layer, Sample, Shape, Track, track_id

W, H = 320, 180
Path = Callable[[int], tuple[float, float] | None]  # frame -> top left corner in pixels, None = out of sight
SCHEMA: dict[str, dict[str, Any]] = {
    "hook": {"attributes": {"state": ["open", "closed"]}},
    "probe": {"attributes": {}},
    "roller": {"attributes": {}},
}


def texture(seed: int, w: int = 40, h: int = 24) -> Image:
    rs = np.random.RandomState(seed)
    return np.kron(rs.randint(0, 255, (h // 4, w // 4, 3)), np.ones((4, 4, 1))).astype(np.uint8)


def draw(paths: list[Path], n: int, cover: Callable[[int], tuple[int, int, int, int] | None] | None = None) -> Image:
    img = np.full((H, W, 3), 225, np.uint8)
    img[::12, ::12] = 190
    for i, p in enumerate(paths):
        at = p(n)
        if at is None:
            continue
        tex = texture(i + 1)
        x, y = round(at[0]), round(at[1])
        x1, y1, x2, y2 = max(0, x), max(0, y), min(W, x + tex.shape[1]), min(H, y + tex.shape[0])
        if x2 > x1 and y2 > y1:
            img[y1:y2, x1:x2] = tex[y1 - y : y2 - y, x1 - x : x2 - x]
    if cover and (r := cover(n)):
        img[r[1] : r[3], r[0] : r[2]] = 140
    return img


def box(x: float, y: float, w: float = 40, h: float = 24) -> Box:
    return Box(round(x * UNIT), round(y * UNIT), round((x + w) * UNIT), round((y + h) * UNIT))


def track(src: str, label: str, boxes: dict[int, Box], clip: str = "c1", who: str = "ann-a", **kw: Any) -> Track:
    return Track(track_id(clip, who, src), src, label, [Shape(f, b, **kw) for f, b in sorted(boxes.items())])


def line(x0: float, y0: float, vx: float, vy: float = 0.0) -> Path:
    return lambda n: (x0 + vx * n, y0 + vy * n)


def scene(
    paths: list[Path],
    n: int = 60,
    labels: list[str] | None = None,
    fmt: str = "mot",
    pixels: bool = True,
    cover: Callable[[int], tuple[int, int, int, int] | None] | None = None,
    times: list[int] | None = None,
    clip: str = "c1",
    split: str = "train",
    recording: str = "rec-1",
) -> Dataset:
    """One clip by one annotator who saw everything exactly."""
    ds = Dataset("test", SCHEMA)
    frames = [(i, times[i] if times else i * 40_000) for i in range(n)]
    ds.clips[clip] = Clip(clip, recording, split, W, H, frames)
    layer = Layer(clip, "ann-a", fmt)
    labels = labels or ["hook", "probe", "roller", "hook"]
    for i, p in enumerate(paths):
        boxes = {}
        for f in range(n):
            at = p(f)
            if at is not None:
                b = box(*at).clipped(W, H)
                if b.w > 10 * UNIT and b.h > 10 * UNIT:
                    boxes[f] = b
        layer.tracks.append(track(str(i + 1), labels[i], boxes, clip))
    layer.declared = {la: [] for la in SCHEMA}
    ds.layers[(clip, "ann-a")] = layer.normalised()
    images = {f: draw(paths, f, cover) for f in range(n)} if pixels else None
    ds.open_frames = lambda c: ArrayFrames(images) if images is not None and c == clip else None
    return ds


def drop(ds: Dataset, src: str, frames: range | list[int], who: str = "ann-a", clip: str = "c1") -> None:
    t = next(t for t in ds.layers[(clip, who)].tracks if t.src_id == src)
    gone = set(frames)
    t.shapes = [s for s in t.shapes if s.frame not in gone]


def move(ds: Dataset, src: str, frames: list[int], dx: float, dy: float, who: str = "ann-a", clip: str = "c1") -> None:
    from dataclasses import replace

    t = next(t for t in ds.layers[(clip, who)].tracks if t.src_id == src)
    t.shapes = [replace(s, box=s.box.moved(round(dx * UNIT), round(dy * UNIT))) if s.frame in frames else s for s in t.shapes]


def kinematics(p: Path, n: int, um: int = 100, offset_us: int = 0, step: int = 10_000) -> list[Sample]:
    """Smoothly interpolated path at 100 Hz."""
    out = []
    t = -600_000
    while t <= n * 40_000 + 600_000:
        f = t / 40_000
        x, y = p(f) or (0.0, 0.0)  # type: ignore[arg-type]
        out.append(Sample(t + offset_us, "A1", round(x * um), round(y * um), 0))
        t += step
    return out
