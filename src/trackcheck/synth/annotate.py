# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Simulated annotators: what a person would have written about a world, imperfect in ordinary ways
(jittered edges, interpolation between key frames, different habits about hidden tools)."""

from __future__ import annotations

import random
from dataclasses import dataclass, replace

import cv2
import numpy as np

from trackcheck.formats.rle import from_array, polygon_bounds
from trackcheck.model import UNIT, Box, Layer, Shape, Track, lerp_box, track_id
from trackcheck.synth.world import SCHEMA, H, View, W, World

LABELS = sorted(SCHEMA)
MIN_INSIDE = 0.25
MIN_SEEN = 0.15


@dataclass(frozen=True, slots=True)
class Habits:
    jitter: float = 0.6  # pixels, per box edge
    every: int = 5  # CVAT: a key frame every N frames
    keeps_hidden: bool = False  # goes on drawing a tool that is covered
    edge_lag: int = 0  # frames late at the start of a track, early at its end
    masks: str = "box"  # box | poly | mask


def seen(v: View | None, keeps_hidden: bool) -> bool:
    return v is not None and v.inside > MIN_INSIDE and (keeps_hidden or v.visible >= MIN_SEEN)


def _jitter(rng: random.Random, b: Box, sigma: float) -> Box:
    e = [round(rng.gauss(0, sigma) * UNIT) for _ in range(4)]
    out = Box(b.x1 + e[0], b.y1 + e[1], b.x2 + e[2], b.y2 + e[3])
    if rng.random() > 0.2:  # most of the time the tool snaps to the edge; sometimes a box ends a pixel beyond it
        out = out.clipped(W, H)
    else:
        out = Box(max(out.x1, -150), max(out.y1, -150), min(out.x2, W * UNIT + 150), min(out.y2, H * UNIT + 150))
    return out if out.w > 100 and out.h > 100 else b


def _mask(rng: random.Random, v: View, kind: str, fmt: str) -> dict[str, object]:
    """A polygon or run-length mask for one view, cut at the picture's edge."""
    dx, dy = round(rng.gauss(0, 0.3) * UNIT), round(rng.gauss(0, 0.3) * UNIT)
    pts = [(min(max(x + dx, 0), W * UNIT), min(max(y + dy, 0), H * UNIT)) for x, y in zip(v.poly[0::2], v.poly[1::2], strict=True)]
    poly = tuple(c for p in pts for c in p)
    if kind == "poly" and v.inside > 0.98:
        area = abs(sum(pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1] for i in range(len(pts)))) / 2
        return {"polys": (poly,), "area": round(area / UNIT), "box": polygon_bounds((poly,))}
    if kind == "mask":
        img = np.zeros((H, W), np.uint8)
        cv2.fillPoly(img, [np.array([[round(x / UNIT), round(y / UNIT)] for x, y in pts], np.int32)], 1)
        if int(img.sum()) < 20:
            return {}
        if fmt == "coco":
            return {"rle": from_array(img), "area": int(img.sum()) * UNIT}
        ys, xs = np.flatnonzero(img.any(axis=1)), np.flatnonzero(img.any(axis=0))
        x0, y0, x1, y1 = int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1
        box = Box(x0 * UNIT, y0 * UNIT, x1 * UNIT, y1 * UNIT)
        return {"rle": from_array(img[y0:y1, x0:x1], "row", x0, y0), "box": box}
    return {}


def annotate(world: World, annotator: str, fmt: str, habits: Habits, seed: str) -> Layer:
    rng = random.Random(f"annotate:{seed}")  # nosec B311
    numbers = [n for n, _ in world.frames]
    layer = Layer(world.clip, annotator, fmt)
    layer.declared = {la: sorted(SCHEMA[la]["attributes"]) if fmt == "cvat" else [] for la in LABELS}
    if fmt != "cvat":
        layer.categories = {str(i + 1): la for i, la in enumerate(LABELS)}
    for tool in world.tools:
        src = str(tool.track)
        t = Track(track_id(world.clip, annotator, src), src, tool.label)
        runs: list[list[int]] = []
        for n in numbers:
            if seen(world.views[n].get(tool.track), habits.keeps_hidden):
                if runs and runs[-1][-1] == numbers[numbers.index(n) - 1]:
                    runs[-1].append(n)
                else:
                    runs.append([n])
        for run in runs:
            lag = min(habits.edge_lag, max(0, (len(run) - 6) // 2))
            run = run[lag : len(run) - lag] if lag else run
            boxes = {n: _jitter(rng, world.views[n][tool.track].box, habits.jitter) for n in run}
            keys = set(run[:: habits.every]) | {run[-1]} if fmt == "cvat" else set(run)
            last_key = run[0]
            attrs: tuple[tuple[str, str], ...] = ()
            if fmt == "cvat" and tool.label == "gripper":
                state = random.Random(f"state:{world.recording}:{tool.track}").choice(["open", "closed"])  # nosec B311
                attrs = (("state", state),)  # what the tool does, not a habit of the annotator
            for n in run:
                if n in keys:
                    last_key = n
                else:
                    nxt = min(k for k in keys if k > n)
                    boxes[n] = lerp_box(boxes[last_key], boxes[nxt], n - last_key, nxt - last_key)
                view = world.views[n][tool.track]
                s = Shape(n, boxes[n], occluded=view.visible < 0.6 * view.inside, keyframe=n in keys, attrs=attrs)
                if fmt == "mot":
                    vis = f"{max(0.0, min(1.0, view.visible)):.2f}".rstrip("0").rstrip(".")
                    s = replace(s, attrs=(), extra=(("visibility", vis),), occluded=float(vis) < 0.5)
                elif habits.masks != "box" and (fmt == "coco" or tool.label == "roller"):
                    s = replace(s, **_mask(rng, view, habits.masks, fmt))  # type: ignore[arg-type]
                t.shapes.append(s)
            if fmt == "cvat" and run[-1] != numbers[-1]:
                after = numbers[numbers.index(run[-1]) + 1]
                t.shapes.append(Shape(after, boxes[run[-1]], outside=True, keyframe=True, attrs=attrs))
        if t.shapes:
            layer.tracks.append(t)
    return layer
