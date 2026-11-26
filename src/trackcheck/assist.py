# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Proposals for the boxes a person would otherwise draw by hand: a straight line in time, and optical flow
followed from both sides. They are only proposals: nothing here writes to a dataset."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from trackcheck.dataset import Dataset
from trackcheck.detect.context import Context
from trackcheck.model import UNIT, Box, Finding, Shape, Track, iou, lerp_box

FLOW_KINDS = ("track_gap", "missing_label", "teleport")
MAX_FLOW_FRAMES = 60
GOOD_ERROR = 1.5  # pixels, forward and back
GOOD_AGREEMENT = 0.6


@dataclass(slots=True)
class Proposal:
    name: str  # line | flow | given
    title: str
    ops: list[dict[str, Any]]
    notes: list[str] = field(default_factory=list)
    good: bool = True
    boxes: dict[tuple[str, int], Box] = field(default_factory=dict)  # (track, frame) -> proposed box


def _boxes(ops: list[dict[str, Any]]) -> dict[tuple[str, int], Box]:
    return {(o["track"], o["frame"]): Box(*o["box"]) for o in ops if o["op"] == "set_box"}


def _gray(ctx: Context, clip: str, n: int) -> Any:
    img = ctx.eyes(clip).image(n)
    return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _step(prev: Any, cur: Any, box: Box) -> tuple[Box, float] | None:
    """Move a box from one picture to the next with sparse flow. Returns the box and the forward-back error."""
    h, w = prev.shape[:2]
    x1, y1 = max(0, box.x1 // UNIT), max(0, box.y1 // UNIT)
    x2, y2 = min(w, box.x2 // UNIT), min(h, box.y2 // UNIT)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    mask = np.zeros_like(prev)
    mask[y1:y2, x1:x2] = 255
    pts = cv2.goodFeaturesToTrack(prev, 40, 0.02, 3, mask=mask)
    if pts is None or len(pts) < 4:
        return None
    nxt, ok1, _ = cv2.calcOpticalFlowPyrLK(prev, cur, pts, None, winSize=(21, 21), maxLevel=3)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(cur, prev, nxt, None, winSize=(21, 21), maxLevel=3)
    err = np.linalg.norm((pts - back).reshape(-1, 2), axis=1)
    good = (ok1.reshape(-1) == 1) & (ok2.reshape(-1) == 1) & (err < 2.0)
    move = (nxt - pts).reshape(-1, 2)[good]
    # the background inside the box stands still: follow the points that move, unless nothing does
    if len(move) < 4:
        return None
    speed = np.linalg.norm(move, axis=1)
    if (speed > 0.6).sum() >= 4:
        move = move[speed > 0.6]
    dx, dy = np.median(move, axis=0)
    return box.moved(round(float(dx) * UNIT), round(float(dy) * UNIT)), float(np.median(err[good]))


def _follow(ctx: Context, clip: str, start: Shape, frames: list[int]) -> tuple[dict[int, Box], float] | None:
    box, prev = start.box, _gray(ctx, clip, start.frame)
    out: dict[int, Box] = {}
    worst = 0.0
    for n in frames:
        cur = _gray(ctx, clip, n)
        step = _step(prev, cur, box) if prev is not None and cur is not None else None
        if step is None:
            return None
        box, err = step
        worst = max(worst, err)
        out[n] = box
        prev = cur
    return out, worst


def _around(t: Track, first: int, last: int) -> tuple[Shape, Shape] | None:
    vis = t.visible()
    before = [s for s in vis if s.frame < first]
    after = [s for s in vis if s.frame > last]
    return (before[-1], after[0]) if before and after else None


def _flow(ds: Dataset, ctx: Context, f: Finding) -> Proposal | None:
    clip, layer = ds.clips[f.clip], ds.layers[(f.clip, f.annotator)]
    frames = ctx.between(clip.id, f.first - 1, f.last + 1)
    if not frames or len(frames) > MAX_FLOW_FRAMES:
        return None
    ops: list[dict[str, Any]] = []
    notes: list[str] = []
    good = True
    for tid in f.tracks:
        t = layer.track(tid)
        around = _around(t, f.first, f.last) if t is not None else None
        if t is None or around is None:
            return None
        p, q = around
        span = ctx.between(clip.id, p.frame, q.frame)
        ahead = _follow(ctx, f.clip, p, [*span, q.frame])
        behind = _follow(ctx, f.clip, q, [*reversed(span), p.frame])
        if ahead is None or behind is None:
            return None
        meet = iou(ahead[0][q.frame], q.box)
        err = max(ahead[1], behind[1])
        ok = err <= GOOD_ERROR and meet >= GOOD_AGREEMENT
        good = good and ok
        notes.append(f"{t.label} {t.src_id}: followed forward it ends {meet * 100:.0f}% on the next box, point error {err:.1f} px")
        times = ctx.times(f.clip)
        for n in frames:
            num, den = times[n] - times[p.frame], times[q.frame] - times[p.frame]
            box = lerp_box(ahead[0][n], behind[0][n], num, den).clipped(clip.width, clip.height)
            if box.area <= 0:
                return None
            ops.append({"op": "set_box", "clip": f.clip, "annotator": f.annotator, "track": tid, "frame": n, "box": box.as_list()})
    return Proposal("flow", "Optical flow from both sides", ops, notes, good, _boxes(ops))


def propose(ds: Dataset, f: Finding) -> list[Proposal]:
    """Options for a person, the one that looks most reliable first."""
    out: list[Proposal] = []
    if f.fix:
        ops = [dict(o) for o in f.fix]
        boxes = _boxes(ops)
        name, title = ("line", "Straight line in time") if f.kind in FLOW_KINDS else ("given", "Suggested correction")
        out.append(Proposal(name, title, ops, [], True, boxes))
    if f.kind in FLOW_KINDS and (f.clip, f.annotator) in ds.layers:
        flow = _flow(ds, Context(ds), f)
        if flow is not None and flow.ops:
            out.insert(0 if flow.good else len(out), flow)
    return out
