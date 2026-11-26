# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Faults between two annotators of one clip."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from trackcheck.detect.assign import assign
from trackcheck.detect.context import MAX_PER_FRAME, Context
from trackcheck.detect.work import Meter
from trackcheck.model import Box, Clip, Finding, Layer, Shape, Track, iou, overlaps

LOW_IOU = 0.5
EXACT = 2500  # cells of a group that is matched exactly
MIN_ATTR_RUN = 12  # a value that flips is typed a little earlier or later by everyone
MATCH_IOU = 0.1  # below this two boxes are not about the same object
MIN_RUN = 6  # shorter differences at the start or end of a track are habits, not disagreements


@dataclass(slots=True)
class Agreement:
    clip: str
    a: str
    b: str
    frames: int = 0
    matched: int = 0
    only_a: int = 0
    only_b: int = 0
    iou_sum: float = 0.0
    same_label: int = 0
    events: list[tuple[str, str, str, int, float]] = field(default_factory=list)  # kind, track a, track b, frame, iou
    unseen: int = 0  # frames that were not compared, there was too much to compare

    @property
    def mean_iou(self) -> float | None:
        return self.iou_sum / self.matched if self.matched else None


def _by_frame(layer: Layer) -> dict[int, list[tuple[Track, Shape]]]:
    out: dict[int, list[tuple[Track, Shape]]] = {}
    for t in layer.tracks:
        for s in t.visible():
            out.setdefault(s.frame, []).append((t, s))
    return out


def match(a: list[Box], b: list[Box], meter: Meter | None = None) -> list[tuple[int, int]]:
    """Best one-to-one pairs of overlapping boxes. Boxes fall into groups that do not touch each other, and only
    inside a group is there anything to decide; a group too large for an exact answer is matched greedily."""
    if not a or not b:
        return []
    meter = meter or Meter()
    meter.spend(40 + len(a) * len(b) / 20)
    inter, share = overlaps(a, b)
    near = [np.flatnonzero(row).tolist() for row in inter > 0]
    group = {}
    out = []
    back: dict[int, list[int]] = {}
    for i, js in enumerate(near):
        for j in js:
            back.setdefault(j, []).append(i)
    for i in range(len(a)):
        if i in group or not near[i]:
            continue
        rows, cols, todo = [], set(), [i]
        group[i] = True
        while todo:
            r = todo.pop()
            rows.append(r)
            for j in near[r]:
                if j in cols:
                    continue
                cols.add(j)
                for r2 in back[j]:
                    if r2 not in group:
                        group[r2] = True
                        todo.append(r2)
        rs, cs = sorted(rows), sorted(cols)
        if len(rs) * len(cs) <= EXACT:
            meter.spend(len(rs) * len(cs) * min(len(rs), len(cs)))
            out += [(rs[x], cs[y]) for x, y in assign((1.0 - share[np.ix_(rs, cs)]).tolist())]
        else:
            used: set[int] = set()
            got: set[int] = set()
            edges = [(-float(share[x, y]), x, y) for x in rs for y in near[x]]
            meter.spend(len(edges) * 2)
            for _, r, c in sorted(edges):
                if r not in got and c not in used:
                    got.add(r)
                    used.add(c)
                    out.append((r, c))
    return sorted(out)


def agreement(a: Layer, b: Layer, clip: Clip, attributes: frozenset[str] = frozenset(), meter: Meter | None = None) -> Agreement:
    """Match the two annotators box by box, frame by frame. `attributes`: names whose values are compared, where
    both give one."""
    meter = meter or Meter()
    fa, fb = _by_frame(a), _by_frame(b)
    res = Agreement(clip.id, a.annotator, b.annotator)
    for n, _ in clip.frames:
        la, lb = fa.get(n, []), fb.get(n, [])
        if not la and not lb:
            continue
        res.frames += 1
        meter.spend(5 + 4 * (len(la) + len(lb)))
        if len(la) * len(lb) > MAX_PER_FRAME**2 or meter.over:
            res.unseen += 1  # nobody compares hundreds of boxes with hundreds of boxes
            continue
        pairs = match([s.box for _, s in la], [s.box for _, s in lb], meter)
        took_a, took_b = set(), set()
        for i, j in pairs:
            v = iou(la[i][1].box, lb[j][1].box)
            if v < MATCH_IOU:
                continue
            took_a.add(i)
            took_b.add(j)
            res.matched += 1
            res.iou_sum += v
            ta, tb = la[i][0], lb[j][0]
            if ta.label == tb.label:
                res.same_label += 1
            else:
                res.events.append(("label", ta.id, tb.id, n, v))
            va, vb = dict(la[i][1].attrs), dict(lb[j][1].attrs)
            for k in sorted(attributes & set(va) & set(vb)):
                if va[k] != vb[k]:
                    res.events.append((f"attr:{k}", ta.id, tb.id, n, v))
            if v < LOW_IOU:
                res.events.append(("place", ta.id, tb.id, n, v))
        for i, (t, s) in enumerate(la):
            if i not in took_a:
                res.only_a += 1
                res.events.append(("hidden_a" if s.occluded else "only_a", t.id, "", n, 0.0))
        for j, (t, s) in enumerate(lb):
            if j not in took_b:
                res.only_b += 1
                res.events.append(("hidden_b" if s.occluded else "only_b", "", t.id, n, 0.0))
    return res


def disagreements(ctx: Context) -> list[Finding]:
    out = []
    for cid, clip in ctx.ds.clips.items():
        layers = ctx.ds.layers_of(cid)
        for i, a in enumerate(layers):
            for b in layers[i + 1 :]:
                if not (ctx.crowded(a) or ctx.crowded(b)):
                    out += _pair(ctx, clip, a, b)
    return out


def _value(layer: Layer, ids: set[str], name: str, first: int, last: int) -> str:
    for t in layer.tracks:
        if t.id in ids:
            for s in t.visible():
                if first <= s.frame <= last and name in dict(s.attrs):
                    return dict(s.attrs)[name]
    return ""


def _pair(ctx: Context, clip: Clip, a: Layer, b: Layer) -> list[Finding]:
    ctx.room(clip, b)  # the second of the two pays
    res = agreement(a, b, clip, frozenset(k for spec in ctx.ds.schema.values() for k in spec["attributes"]), ctx.meter)
    if res.unseen:
        ctx.unseen(clip, b, f"frames against {a.annotator}", res.unseen)
    other = {"track_gap", "missing_label", "teleport", "box_outside", "duplicate"}
    frames: dict[tuple[str, str], list[tuple[int, str, float]]] = {}
    labels = {la.annotator: {t.id: t.label for t in la.tracks} for la in (a, b)}
    holes = {
        la.annotator: [
            (f.first, f.last, {labels[la.annotator].get(t, "") for t in f.tracks})
            for f in ctx.of(clip.id, la.annotator)
            if f.kind in ("track_gap", "missing_label")
        ]
        for la in (a, b)
    }
    for kind, ta, tb, n, v in res.events:
        # a difference another finding already explains is not reported twice
        if kind == "label":
            if any(ctx.near({"id_switch"}, clip.id, la.annotator, tid, n, n, 0) for la, tid in ((a, ta), (b, tb))):
                continue
            if any(t.label not in ctx.ds.schema for la, tid in ((a, ta), (b, tb)) for t in la.tracks if t.id == tid):
                continue  # a label outside the schema is reported as such
        if ta and ctx.near(other, clip.id, a.annotator, ta, n, n, 0):
            continue
        if tb and ctx.near(other, clip.id, b.annotator, tb, n, n, 0):
            continue
        if kind in ("only_a", "only_b"):  # the other annotator's hole is already reported as a gap
            mine, theirs, tid = (a, b, ta) if kind == "only_a" else (b, a, tb)
            label = labels[mine.annotator][tid]
            if any(x <= n <= y and (label in names or not names) for x, y, names in holes[theirs.annotator]):
                continue
        frames.setdefault((ta, tb), []).append((n, kind, v))
    stretches: list[tuple[int, int, set[str], set[str], set[str], list[float]]] = []
    for (ta, tb), rows in frames.items():
        named = sorted({r[1] for r in rows if r[1].startswith("attr:")})
        # a hidden tool that one of them keeps is a habit
        for kinds in ({"label"}, {"place", "only_a", "only_b"}, *({k} for k in named)):
            run: list[tuple[int, str, float]] = []
            for row in [r for r in sorted(rows) if r[1] in kinds] + [(10**9, "", 0.0)]:
                if run and row[0] > run[-1][0] + 3:
                    if len(run) >= (MIN_ATTR_RUN if named and kinds <= set(named) else MIN_RUN):
                        stretches.append((run[0][0], run[-1][0], {ta} - {""}, {tb} - {""}, {r[1] for r in run}, [r[2] for r in run]))
                    run = []
                run.append(row)
    # one shifted object shows up as "only A" and "only B" over the same frames: join them
    stretches.sort(key=lambda s: (s[0], s[1], sorted(s[2]), sorted(s[3])))
    joined: list[tuple[int, int, set[str], set[str], set[str], list[float]]] = []
    for s in stretches:
        for k, t in enumerate(joined):
            overlap = min(s[1], t[1]) - max(s[0], t[0]) + 1
            apart = s[4] != t[4] and any(k == "label" or k.startswith("attr:") for k in s[4] | t[4])
            if not apart and overlap * 2 >= min(s[1] - s[0], t[1] - t[0]) + 1 and not (s[2] & t[2] and s[3] & t[3] and s[2] != t[2]):
                if (s[2] and t[2] and s[2] != t[2]) or (s[3] and t[3] and s[3] != t[3]):
                    continue
                joined[k] = (min(s[0], t[0]), max(s[1], t[1]), s[2] | t[2], s[3] | t[3], s[4] | t[4], s[5] + t[5])
                break
        else:
            joined.append(s)
    out = []
    for first, last, tas, tbs, kinds, ious in joined:
        n = last - first + 1
        names = [f"{la.annotator}: {t.label} {t.src_id}" for la, ids in ((a, tas), (b, tbs)) for t in la.tracks if t.id in ids]
        attr = next((k[5:] for k in sorted(kinds) if k.startswith("attr:")), "")
        if attr:
            values = [_value(la, ids, attr, first, last) for la, ids in ((a, tas), (b, tbs))]
            said = f"{a.annotator} and {b.annotator} give one object different values of {attr} in {n} frames"
            names.append(f"{attr}: '{values[0]}' and '{values[1]}'")
        elif kinds == {"label"}:
            said = f"{a.annotator} and {b.annotator} give one object different labels in {n} frames"
        elif not tbs:
            said = f"{a.annotator} labels an object in {n} frames, {b.annotator} does not"
        elif not tas:
            said = f"{b.annotator} labels an object in {n} frames, {a.annotator} does not"
        else:
            said = f"{a.annotator} and {b.annotator} draw one object differently in {n} frames"
        told = (
            f"overlap {min(ious):.2f}-{max(ious):.2f} over {len(ious)} differing boxes"
            if max(ious) > 0
            else "no box of the other overlaps it"
        )
        notes = [*names, told]
        fix = []
        if len(tas) == 1 and len(tbs) == 1 and kinds != {"label"} and not attr:
            for src, dst, ts, td in ((a, b, tas, tbs), (b, a, tbs, tas)):
                fix.append(
                    {
                        "op": "copy_shapes",
                        "clip": clip.id,
                        "from": src.annotator,
                        "from_track": next(iter(ts)),
                        "annotator": dst.annotator,
                        "track": next(iter(td)),
                        "first": first,
                        "last": last,
                    }
                )
            fix = fix[:1]
        out.append(
            Finding(
                "disagreement",
                clip.id,
                b.annotator,
                tuple(sorted(tas | tbs)),
                first,
                last,
                "sure" if n >= 10 else "likely",
                said,
                tuple(notes),
                tuple(fix),
                key=a.annotator + ("|label" if kinds == {"label"} else f"|{attr}" if attr else ""),
            )
        )
    return out
