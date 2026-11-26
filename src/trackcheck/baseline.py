# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""What a quick script would do: one threshold per fault, no pictures, no look at how good a match of the
kinematics is, no tolerance. The thing to beat in the evals."""

from __future__ import annotations

import itertools
from collections import Counter

from trackcheck.dataset import Dataset
from trackcheck.detect import sync
from trackcheck.detect.content import runs
from trackcheck.detect.context import Context, centre_distance
from trackcheck.detect.pairs import agreement
from trackcheck.model import UNIT, Finding, Layer, Sample, iou

JUMP = 60 * UNIT


def _f(kind: str, clip: str, who: str, tracks: tuple[str, ...], a: int, b: int, message: str, key: str = "") -> Finding:
    return Finding(kind, clip, who, tracks, a, b, "likely", message, (), (), key)


def _layer(clip: str, w: int, h: int, la: Layer, schema: set[str], numbers: list[int]) -> list[Finding]:
    out: list[Finding] = []
    who = la.annotator
    used = {s.frame for t in la.tracks for s in t.visible()}
    if used:
        for a, b in runs([n for n in numbers if min(used) < n < max(used) and n not in used]):
            out.append(_f("missing_label", clip, who, (), a, b, "no labels"))
    prev: dict[str, dict[int, object]] = {}
    for t in la.tracks:
        vis = t.visible()
        prev[t.id] = {s.frame: s.box for s in vis}
        if t.label not in schema and vis:
            out.append(_f("schema_drift", clip, who, (t.id,), vis[0].frame, vis[-1].frame, "unknown label"))
        outside = {s.frame for s in t.shapes if s.outside}
        for p, q in itertools.pairwise(vis):
            if q.frame - p.frame > 1:
                if not any(p.frame < f < q.frame for f in outside):
                    out.append(_f("track_gap", clip, who, (t.id,), p.frame + 1, q.frame - 1, "hole in the track"))
            elif centre_distance(p.box, q.box) > JUMP:
                out.append(_f("teleport", clip, who, (t.id,), q.frame, q.frame, "moved more than 60 px"))
        bad = [s.frame for s in vis if s.box.x1 < 0 or s.box.y1 < 0 or s.box.x2 > w * UNIT or s.box.y2 > h * UNIT or s.box.area <= 0]
        for a, b in runs(bad):
            out.append(_f("box_outside", clip, who, (t.id,), a, b, "coordinates out of range"))
        rows = Counter((s.frame, s.box) for s in t.shapes if not s.outside)
        for (frame, _), n in rows.items():
            if n > 1:
                out.append(_f("duplicate", clip, who, (t.id,), frame, frame, "identical rows"))
        for s in t.shapes:
            broken = any(len(p) < 6 or len(p) % 2 for p in s.polys) or (s.rle is not None and sum(s.rle.counts) != s.rle.h * s.rle.w)
            if broken:
                out.append(_f("invalid_mask", clip, who, (t.id,), s.frame, s.frame, "malformed"))
    for t in la.tracks:
        for s in t.visible():
            own = prev[t.id].get(s.frame - 1)
            if own is None or iou(own, s.box) > 0:  # type: ignore[arg-type]
                continue
            for u in la.tracks:
                other = prev[u.id].get(s.frame - 1) if u is not t else None
                if other is not None and iou(other, s.box) > 0:  # type: ignore[arg-type]
                    out.append(_f("id_switch", clip, who, tuple(sorted((t.id, u.id))), s.frame, s.frame, "took another track's place"))
    return out


def run(ds: Dataset) -> list[Finding]:
    out: list[Finding] = []
    ctx = Context(ds)
    for cid, clip in ds.clips.items():
        for (a, _), (b, _) in zip(clip.frames, clip.frames[1:], strict=False):
            if b - a > 1:
                out.append(_f("missing_frame", cid, "", (), a + 1, b - 1, "numbers skipped"))
        layers = ds.layers_of(cid)
        for la in layers:
            out += _layer(cid, clip.width, clip.height, la, set(ds.schema), ctx.numbers(cid))
        for i, a1 in enumerate(layers):
            for b1 in layers[i + 1 :]:
                by: dict[tuple[str, str], list[int]] = {}
                for _, ta, tb, n, _ in agreement(a1, b1, clip).events:
                    by.setdefault((ta, tb), []).append(n)
                for (ta, tb), frames in by.items():
                    for x, y in runs(frames):
                        out.append(_f("disagreement", cid, b1.annotator, tuple(i for i in (ta, tb) if i), x, y, "boxes differ"))
        for arm, label in clip.arms.items():
            rows = [Sample(s.t_us, s.arm, s.x_um, s.y_um, s.z_um) for s in ds.kinematics.get(cid, []) if s.arm == arm]
            kin = sync._kin_speed(rows, clip.um_per_px)
            track = next((t for la in layers for t in la.tracks if t.label == label), None)
            box = sync._box_speed(track, ctx.times(cid)) if track else None
            got = sync.clock(box, kin) if box is not None and kin is not None else None
            if got is not None and abs(got.lag) > 40_000:
                out.append(_f("clock_offset", cid, "", (), -1, -1, "best correlation is elsewhere"))
                break
    clips = sorted(ds.clips.values(), key=lambda c: c.id)
    for j, b2 in enumerate(clips):
        for a2 in clips[:j]:
            if a2.split != b2.split and a2.recording == b2.recording:
                out.append(_f("leakage", a2.id, "", (), -1, -1, "same recording", b2.id))
                break
    return list({f.id: f for f in out}.values())
