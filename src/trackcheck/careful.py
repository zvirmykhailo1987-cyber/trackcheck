# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""A careful script: what somebody who knows the faults writes in an afternoon, with the usual means. Boxes are put
on straight lines between their neighbours, two boxes are the same when they overlap, and a place is looked at by
comparing colours. The fair opponent of the evals; `baseline.py` is the hurried one.

Its thresholds were chosen on the dev seeds and on nothing else."""

from __future__ import annotations

import itertools
from collections import Counter
from statistics import median
from typing import Any

import cv2
import numpy as np

from trackcheck.dataset import Dataset
from trackcheck.detect import sync
from trackcheck.detect.content import runs
from trackcheck.detect.context import Context, centre_distance, touches_edge
from trackcheck.detect.pairs import agreement
from trackcheck.formats.rle import area, polygon_area2
from trackcheck.media import Frames
from trackcheck.model import UNIT, Box, Clip, Finding, Layer, Sample, Shape, Track, intersection, iou

ALIKE = 0.62  # of the colours in the box
GAP_US = 2_000_000
GAIN = 0.5  # of overlap, for an exchange of two ids
FAR = 0.8  # of a box's diagonal, for a jump
EDGE = 2 * UNIT
RUN = 8  # frames two annotators have to differ for
STILL = 5.0  # grey levels between two small pictures that show the same


def _f(kind: str, clip: str, who: str, tracks: tuple[str, ...], a: int, b: int, message: str, key: str = "") -> Finding:
    return Finding(kind, clip, who, tracks, a, b, "likely", message, (), (), key)


def _colours(frames: Frames | None, n: int, b: Box) -> Any:
    img = frames.get(n) if frames is not None else None
    if img is None:
        return None
    crop = img[max(0, b.y1 // UNIT) : max(0, b.y2 // UNIT), max(0, b.x1 // UNIT) : max(0, b.x2 // UNIT)]
    if crop.size < 100:
        return None
    hist = cv2.calcHist([crop], [0, 1, 2], None, [6, 6, 6], [0, 256] * 3).ravel()
    return hist / hist.sum()


def _seen(ctx: Context, frames: Frames | None, t: Track, layer: Layer, p: Shape, q: Shape, at: list[int]) -> bool:
    """Is the tool where a straight line says it should be, and nothing else in front of it?"""
    clip = layer.clip
    look = [c for s in (p, q) if (c := _colours(frames, s.frame, s.box)) is not None]
    if not look:
        return False
    for n in at[:: max(1, len(at) // 5)]:
        b = ctx.at(clip, p, q, n)
        if any(u is not t and intersection(s.box, b) * 5 > b.area for u, s in ctx.by_frame(layer).get(n, [])):
            return False
        here = _colours(frames, n, b)
        if here is None or max(float(np.minimum(here, c).sum()) for c in look) < ALIKE:
            return False
    return True


def _holes(ctx: Context, clip: Clip, layer: Layer) -> list[Finding]:
    out: list[Finding] = []
    frames, times, used = ctx.ds.open_frames(clip.id), ctx.times(clip.id), ctx.by_frame(layer)
    empty = [n for n in ctx.numbers(clip.id) if n not in used]
    spans: dict[tuple[int, int], list[str]] = {}
    for t in layer.tracks:
        outside = {s.frame for s in t.shapes if s.outside}
        for p, q in itertools.pairwise(t.visible()):
            between = ctx.between(clip.id, p.frame, q.frame)
            if not between or times.get(q.frame, 0) - times.get(p.frame, 0) > GAP_US or p.occluded or q.occluded:
                continue
            if any(p.frame < f < q.frame for f in outside) or (touches_edge(p.box, clip) and touches_edge(q.box, clip)):
                continue
            if not _seen(ctx, frames, t, layer, p, q, between):
                continue
            none = set(between) & set(empty)
            for a, b in runs(sorted(none)):
                spans.setdefault((a, b), []).append(t.id)
            if rest := [n for n in between if n not in none]:
                out.append(_f("track_gap", clip.id, layer.annotator, (t.id,), rest[0], rest[-1], "seen where it should be"))
    out += [_f("missing_label", clip.id, layer.annotator, tuple(ids), a, b, "seen and not labelled") for (a, b), ids in spans.items()]
    return out


def _over(b: Box, clip: Clip) -> tuple[int, ...]:
    return -b.x1, -b.y1, b.x2 - clip.width * UNIT, b.y2 - clip.height * UNIT


def _motion(ctx: Context, clip: Clip, layer: Layer) -> list[Finding]:
    out: list[Finding] = []
    who = layer.annotator
    for t in layer.tracks:
        vis = t.visible()
        i = 1
        while i < len(vis) - 1:
            for k in range(1, min(6, len(vis) - i)):
                p, q, away = vis[i - 1], vis[i + k], vis[i : i + k]
                off = min(centre_distance(s.box, ctx.at(clip.id, p, q, s.frame)) for s in away)
                if q.frame - p.frame < 12 and off > FAR * p.box.diag and centre_distance(p.box, q.box) < off:
                    out.append(_f("teleport", clip.id, who, (t.id,), away[0].frame, away[-1].frame, "away and back"))
                    i += k
                    break
            i += 1
        same = Counter(s.frame for s in t.shapes if not s.outside)
        out += [_f("duplicate", clip.id, who, (t.id,), f, f, "two records") for f, n in same.items() if n > 1]
        bad = [s.frame for s in vis if s.box.area <= 0 or max(_over(s.box, clip)) > EDGE]
        out += [_f("box_outside", clip.id, who, (t.id,), a, b, "coordinates out of range") for a, b in runs(bad)]
    at = {t.id: {s.frame: s.box for s in t.visible()} for t in layer.tracks}
    for a, b in itertools.combinations(sorted(at), 2):
        fa, fb = at[a], at[b]
        both = sorted(set(fa) & set(fb))
        close = [f for f in both if iou(fa[f], fb[f]) > 0.8]
        if len(close) >= 5:
            out.append(_f("duplicate", clip.id, who, (a, b), close[0], close[-1], "two tracks on one object"))
            continue
        for f in both:
            if f - 1 in fa and f - 1 in fb:
                keep = iou(fa[f - 1], fa[f]) + iou(fb[f - 1], fb[f])
                swap = iou(fa[f - 1], fb[f]) + iou(fb[f - 1], fa[f])
                if swap > keep + GAIN:
                    out.append(_f("id_switch", clip.id, who, (a, b), f, f, "boxes fit the other track"))
                    break
    ends = [(t, vis) for t in layer.tracks if len(vis := t.visible()) >= 4]
    for (a1, va), (b1, vb) in itertools.permutations(ends, 2):
        if 1 <= vb[0].frame - va[-1].frame <= 5 and a1.label == b1.label and iou(va[-1].box, vb[0].box) > 0.4:
            out.append(_f("id_switch", clip.id, who, (a1.id, b1.id), vb[0].frame, vb[0].frame, "goes on under another id"))
    return out


def _side(o: tuple[int, int], a: tuple[int, int], b: tuple[int, int]) -> int:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _crosses(p: tuple[int, ...]) -> bool:
    pts = list(zip(p[0::2], p[1::2], strict=True))
    n = len(pts)
    edges = [(pts[i], pts[(i + 1) % n]) for i in range(n)]
    return n <= 200 and any(
        _side(*e, f[0]) * _side(*e, f[1]) < 0 and _side(*f, e[0]) * _side(*f, e[1]) < 0 for e, f in itertools.combinations(edges, 2)
    )


def _records(ds: Dataset, clip: Clip, layer: Layer) -> list[Finding]:
    out: list[Finding] = []
    who = layer.annotator
    for t in layer.tracks:
        vis = t.visible()
        span = (vis[0].frame, vis[-1].frame) if vis else (-1, -1)
        allowed = ds.schema.get(t.label, {"attributes": {}})["attributes"]
        wrong = {k for s in t.shapes for k, v in s.attrs if v not in allowed.get(k, ())}
        if vis and (t.label not in ds.schema or wrong or any(k == "second label" for s in t.shapes for k, _ in s.extra)):
            out.append(_f("schema_drift", clip.id, who, (t.id,), *span, "not in the schema"))
        for s in t.shapes:
            bad = bool(s.note) or any(len(p) < 6 or len(p) % 2 or polygon_area2(p) == 0 or _crosses(p) for p in s.polys)
            if s.rle is not None and not bad:
                bad = min(s.rle.counts, default=0) < 0 or sum(s.rle.counts) != s.rle.h * s.rle.w
                bad = bad or (s.rle.order == "col" and (s.rle.h, s.rle.w) != (clip.height, clip.width))
                bad = bad or (s.area is not None and abs(s.area / UNIT - area(s.rle)) > 0.2 * area(s.rle) + 10)
            elif s.polys and s.area is not None and not bad:
                real = sum(abs(polygon_area2(p)) for p in s.polys) / (2 * UNIT * UNIT)
                bad = abs(s.area / UNIT - real) > 0.2 * real + 10
            if bad:
                out.append(_f("invalid_mask", clip.id, who, (t.id,), s.frame, s.frame, "malformed"))
    return out


def _clip(ctx: Context, clip: Clip) -> list[Finding]:
    ds, out = ctx.ds, []
    dt = [b[1] - a[1] for a, b in itertools.pairwise(clip.frames)]
    for i, ((a, _), (b, _)) in enumerate(itertools.pairwise(clip.frames)):
        near = median(dt[max(0, i - 4) : i + 5])
        if b - a > 1:
            out.append(_f("missing_frame", clip.id, "", (), a + 1, b - 1, "numbers skipped"))
        elif dt[i] > 1.9 * near and max(dt[max(0, i - 4) : i] or [0]) < 1.5 * near and max(dt[i + 1 : i + 5] or [0]) < 1.5 * near:
            out.append(_f("missing_frame", clip.id, "", (), a, b, "a long interval"))
    frames = ds.open_frames(clip.id)
    if frames is not None:
        have = set(frames.numbers())
        for a, b in runs([n for n, _ in clip.frames if n not in have or frames.get(n) is None]):
            out.append(_f("missing_frame", clip.id, "", (), a, b, "no picture"))
    best: tuple[int, sync.Clock] | None = None
    for arm, label in clip.arms.items():
        rows = [Sample(s.t_us, s.arm, s.x_um, s.y_um, s.z_um) for s in ds.kinematics.get(clip.id, []) if s.arm == arm]
        kin = sync._kin_speed(rows, clip.um_per_px)
        for t in [t for la in ds.layers_of(clip.id) for t in la.tracks if t.label == label]:
            box = sync._box_speed(t, ctx.times(clip.id))
            got = sync.clock(box, kin) if box is not None and kin is not None else None
            if got is not None and (best is None or got.peak > best[0]):
                best = (got.peak, got)
    if best is not None and best[0] > 600 and abs(best[1].lag) > 40_000 and best[1].at_zero < best[0] - 80:
        out.append(_f("clock_offset", clip.id, "", (), -1, -1, "correlation is better elsewhere"))
    return out


def _small(ds: Dataset, cid: str) -> Any:
    frames = ds.open_frames(cid)
    img = frames.get(frames.numbers()[0]) if frames is not None and frames.numbers() else None
    last = frames.get(frames.numbers()[-1]) if frames is not None and frames.numbers() else None
    if img is None or last is None:
        return None
    grey = [cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) for i in (img, last)]
    return np.stack([cv2.resize(g, (32, 18), interpolation=cv2.INTER_AREA).astype(float) for g in grey])


def _leaks(ds: Dataset) -> list[Finding]:
    out: list[Finding] = []
    small = {c: _small(ds, c) for c in ds.clips}
    clips = sorted(ds.clips.values(), key=lambda c: c.id)
    for j, b in enumerate(clips):
        for a in clips[:j]:
            if a.split == b.split:
                continue
            sa, sb = small[a.id], small[b.id]
            same = a.recording == b.recording or (ds.media_hash(a.id) != "" and ds.media_hash(a.id) == ds.media_hash(b.id))
            if not same and sa is not None and sb is not None:
                same = min(float(np.abs(sa - x).mean()) for x in (sb, sb[:, :, ::-1])) < STILL
            if same:
                out.append(_f("leakage", a.id, "", (), -1, -1, "the same recording", b.id))
                break
    return out


def run(ds: Dataset) -> list[Finding]:
    ctx = Context(ds)
    out: list[Finding] = []
    votes: dict[str, Counter[str]] = {}
    for la in ds.layers.values():
        for i, name in la.categories.items():
            votes.setdefault(i, Counter())[name] += 1
    for cid, clip in sorted(ds.clips.items()):
        out += _clip(ctx, clip)
        layers = ds.layers_of(cid)
        for la in layers:
            out += _holes(ctx, clip, la) + _motion(ctx, clip, la) + _records(ds, clip, la)
            if any(votes[i].most_common(1)[0][0] != name for i, name in la.categories.items()):
                out.append(_f("schema_drift", cid, la.annotator, (), -1, -1, "ids of labels differ from most files", "categories"))
        for x, y in itertools.combinations(layers, 2):
            by: dict[tuple[str, str], list[int]] = {}
            for _, ta, tb, n, _ in agreement(x, y, clip).events:
                by.setdefault((ta, tb), []).append(n)
            for (ta, tb), frames in by.items():
                for a, b in runs(frames):
                    if b - a >= RUN:
                        out.append(_f("disagreement", cid, y.annotator, tuple(i for i in (ta, tb) if i), a, b, "boxes differ", x.annotator))
    out += _leaks(ds)
    return list({f.id: f for f in out}.values())
