# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Jumps: a box that is away from its tool for a few frames and then back."""

from __future__ import annotations

import itertools
from statistics import median

from trackcheck.detect.context import Context, centre_distance, px, set_box
from trackcheck.detect.presence import GONE, MUCH, SEEN
from trackcheck.model import UNIT, Clip, Finding, Layer, Shape, Track

PRESENT = 640
ABSENT = 480
MAX_AWAY_US = 450_000  # longer than this is not a slip of one box


def teleports(ctx: Context) -> list[Finding]:
    out = []
    for clip, layer in ctx.layers():
        for t in layer.tracks:
            if not ctx.room(clip, layer):
                ctx.unseen(clip, layer, "tracks for jumps")
                continue
            out += _jumps(ctx, clip, layer, t)
    return out


def _jumps(ctx: Context, clip: Clip, layer: Layer, t: Track) -> list[Finding]:
    vis = [s for s in t.visible() if s.box.w > 0 and s.box.h > 0]
    if len(vis) < 8:
        return []
    times = ctx.times(clip.id)
    speeds = []
    for p, q in itertools.pairwise(vis):
        dt = times.get(q.frame, 0) - times.get(p.frame, 0)
        if 0 < dt < 400_000:
            speeds.append(centre_distance(p.box, q.box) / dt)
    if not speeds:
        return []
    usual = median(speeds)
    out: list[Finding] = []
    i = 1
    while i < len(vis) - 1:
        p = vis[i - 1]
        # only a step that is large for this track can start a jump
        dt0 = max(1, times.get(vis[i].frame, 0) - times.get(p.frame, 0))
        if centre_distance(p.box, vis[i].box) <= max(0.25 * p.box.diag, 2.5 * usual * dt0):
            i += 1
            continue
        hit = None
        for k in range(1, len(vis) - i):
            q = vis[i + k]
            if times.get(q.frame, 0) - times.get(p.frame, 0) > MAX_AWAY_US + 2 * dt0:
                break
            ctx.meter.spend(3 + 2 * k)
            if ctx.meter.over:
                break
            away = vis[i : i + k]
            off = [centre_distance(s.box, ctx.at(clip.id, p, q, s.frame)) for s in away]
            span = max(1, times.get(q.frame, 0) - times.get(p.frame, 0))
            size = median([p.box.diag, q.box.diag])
            back = centre_distance(p.box, q.box)
            if min(off) > max(0.3 * size, 3.0 * usual * span / (k + 1)) and back < min(off) * 1.2 + 0.2 * size:
                hit = (q, away, off)
                break
        f = _judge(ctx, clip, layer, t, p, *hit) if hit is not None and not ctx.meter.over else None
        if ctx.meter.over:
            ctx.unseen(clip, layer, "tracks for jumps")
            return out
        if hit is not None and f is not None:
            out.append(f)
            i += len(hit[1]) + 1
        else:
            i += 1
    return out


def _judge(ctx: Context, clip: Clip, layer: Layer, t: Track, p: Shape, q: Shape, away: list[Shape], off: list[float]) -> Finding | None:
    first, last = away[0].frame, away[-1].frame
    if ctx.near({"id_switch", "box_outside", "duplicate"}, clip.id, layer.annotator, t.id, first, last, 0):
        return None
    eyes = ctx.eyes(clip.id)
    notes = [f"frame {s.frame}: {px(o)} from the line between frames {p.frame} and {q.frame}" for s, o in zip(away, off, strict=True)]
    notes = notes[:4]
    conf = "unsure"
    if eyes.frames is None:
        notes.append("no pictures to compare")
    else:
        w = ctx.witness(clip, layer)
        here = [w.look(t, s.frame, s.box).share for s in away]
        there = [w.look(t, s.frame, ctx.at(clip.id, p, q, s.frame)).share for s in away]
        pairs = [(h, th) for h, th in zip(here, there, strict=True) if h is not None and th is not None]
        if pairs:
            at_box = sum(SEEN <= h <= MUCH for h, _ in pairs)
            at_line = sum(SEEN <= th <= MUCH for _, th in pairs)
            lost = sum(h <= GONE for h, _ in pairs)
            notes.append(f"pictures: the tool is in plain view at the box in {at_box}, on the line in {at_line} of {len(pairs)} frames")
            if at_box and at_box >= at_line:
                return None  # it really is at the box: a real, fast movement
            if at_line * 2 > len(pairs):
                conf = "sure" if lost == len(pairs) else "likely"
                return _finding(ctx, clip, layer, t, p, q, away, off, conf, notes)
        # the scene could not be compared, or the tool is seen at neither place: compare the pictures of the tool
        refs = [(p.frame, p.box), (q.frame, q.box)]
        search = max(6, round(0.15 * p.box.diag / UNIT))
        scored = [
            (h, th)
            for s in away
            if (h := eyes.match(refs, s.frame, s.box, 4)) is not None
            and (th := eyes.match(refs, s.frame, ctx.at(clip.id, p, q, s.frame), search)) is not None
        ]
        if scored:
            h_, th_ = sum(x[0] for x in scored) // len(scored), sum(x[1] for x in scored) // len(scored)
            notes.append(f"pictures: {max(0, h_) / 10:.0f}% alike at the box, {max(0, th_) / 10:.0f}% where the tool should be")
            if h_ >= th_ - 30 and h_ >= ABSENT:
                return None
            conf = "unsure" if max(th_, h_) < PRESENT else "sure" if th_ >= PRESENT and th_ - h_ >= 150 else "likely"
    return _finding(ctx, clip, layer, t, p, q, away, off, conf, notes)


def _finding(
    ctx: Context, clip: Clip, layer: Layer, t: Track, p: Shape, q: Shape, away: list[Shape], off: list[float], conf: str, notes: list[str]
) -> Finding:
    fix = tuple(set_box(clip, layer.annotator, t, s.frame, ctx.at(clip.id, p, q, s.frame)) for s in away)
    n = len(away)
    said = f"{t.label} {t.src_id} jumps {px(max(off))} for {n} frame{'s' if n > 1 else ''} and comes back"
    return Finding("teleport", clip.id, layer.annotator, (t.id,), away[0].frame, away[-1].frame, conf, said, tuple(notes), fix)
