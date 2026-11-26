# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Faults visible in single records: boxes, masks, labels."""

from __future__ import annotations

import difflib
from bisect import bisect_left, bisect_right
from collections import Counter
from typing import Any

from trackcheck.detect.context import Context, px
from trackcheck.formats import rle as masks
from trackcheck.model import UNIT, Box, Clip, Finding, Layer, Shape, Track, iou, second_label

EDGE_TOLERANCE = 2 * UNIT  # rounding at the picture's edge is not a fault
AREA_TOLERANCE = 20  # per cent: raster and polygon area differ on thin shapes


def runs(frames: list[int]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for f in sorted(set(frames)):
        if out and out[-1][1] + 1 >= f:
            out[-1] = (out[-1][0], f)
        else:
            out.append((f, f))
    return out


def box_problem(box: Box, clip: Clip) -> str:
    w, h = clip.width * UNIT, clip.height * UNIT
    if box.x2 < box.x1 or box.y2 < box.y1:
        return "the corners are swapped"
    if box.area == 0:
        return "the box has no area"
    over = max(-box.x1, -box.y1, box.x2 - w, box.y2 - h)
    if over > EDGE_TOLERANCE:
        return f"the box reaches {px(over)} past the {clip.width}x{clip.height} picture"
    return ""


def boxes_outside(ctx: Context) -> list[Finding]:
    out = []
    for clip, layer in ctx.layers():
        for t in layer.tracks:
            bad: dict[int, tuple[Shape, str]] = {}
            for s in t.visible():
                if s.polys and s.box.area == 0:
                    continue  # the box is only the extent of a broken polygon, which is reported as such
                if why := box_problem(s.box, clip):
                    bad[s.frame] = (s, why)
            vis = [o for o in t.visible() if o.frame not in bad]
            at = [o.frame for o in vis]
            for first, last in runs(list(bad)):
                s, why = bad[first]
                fix = []
                lo, hi = bisect_left(at, first), bisect_right(at, last)
                before = [o for o in vis[max(0, lo - 1) : lo] if first - o.frame <= 10]
                after = [o for o in vis[hi : hi + 1] if o.frame - last <= 10]
                for f in range(first, last + 1):
                    b = bad[f][0].box.clipped(clip.width, clip.height)
                    if before and after:  # cutting a box at the edge is only right when it fits its neighbours
                        line = ctx.at(clip.id, before[-1], after[0], f).clipped(clip.width, clip.height)
                        b = b if iou(b, line) >= 0.6 else line
                    if b.area > 0:
                        fix.append(_set(clip, layer, t, f, b))
                note = [f"frame {f}: box {_xy(bad[f][0].box)}" for f in range(first, min(last, first + 3) + 1)]
                out.append(
                    Finding(
                        "box_outside",
                        clip.id,
                        layer.annotator,
                        (t.id,),
                        first,
                        last,
                        "sure",
                        f"{t.label} {t.src_id}: {why}",
                        (*note, *([s.src] if s.src else [])),
                        tuple(fix),
                    )
                )
    return out


def _set(clip: Clip, layer: Layer, t: Track, frame: int, box: Box) -> dict[str, Any]:
    return {"op": "set_box", "clip": clip.id, "annotator": layer.annotator, "track": t.id, "frame": frame, "box": box.as_list()}


def _xy(b: Box) -> str:
    return f"({b.x1 / UNIT:.2f}, {b.y1 / UNIT:.2f})-({b.x2 / UNIT:.2f}, {b.y2 / UNIT:.2f})"


CROSSING_BUDGET = 20_000_000  # pairs of polygon edges in one layer; a few seconds
CLIP_LAYERS = 3  # as many layers' worth of work in one clip, however many layers it has


def mask_problem(s: Shape, clip: Clip, budget: masks.Budget | None = None) -> str:
    """Why the mask of a shape is not usable, or ''. Raises masks.TooMuch when nothing is wrong with what was looked at
    and the edges of a polygon were too many to look at."""
    if s.note:
        return s.note
    real: int | None = None
    if s.rle is not None:
        if s.rle.order == "col" and (s.rle.h, s.rle.w) != (clip.height, clip.width):
            return f"the mask is {s.rle.w}x{s.rle.h}, the picture is {clip.width}x{clip.height}"
        if why := masks.problem(s.rle):
            return why
        real = masks.area(s.rle)
        b = masks.bounds(s.rle)
        if b is not None and iou(b, s.box) < 0.3:
            return "the mask and the box are in different places"
    much = False
    for p in s.polys:
        try:
            if why := masks.polygon_problem(p, budget):
                return why
        except masks.TooMuch:
            much = True
    if s.polys:
        real = sum(abs(masks.polygon_area2(p)) for p in s.polys) // (2 * UNIT * UNIT)
        if iou(masks.polygon_bounds(s.polys), s.box) < 0.3:
            return "the polygon and the box are in different places"
    if real is not None and s.area is not None:
        declared = s.area // UNIT
        if abs(declared - real) > max(10, real * AREA_TOLERANCE // 100):
            return f"the declared area is {declared} px, the mask covers {real} px"
    if much:
        raise masks.TooMuch
    return ""


def invalid_masks(ctx: Context) -> list[Finding]:
    out = []
    of_clip: dict[str, masks.Budget] = {}
    for clip, layer in ctx.layers():
        budget = masks.Budget(CROSSING_BUDGET, of_clip.setdefault(clip.id, masks.Budget(CLIP_LAYERS * CROSSING_BUDGET)))
        left_out = 0
        for t in layer.tracks:
            first_of: dict[int, int] = {}
            for i, s in enumerate(t.shapes):
                first_of.setdefault(s.frame, i)
            for i, s in enumerate(t.shapes):
                if s.outside or not (s.polys or s.rle is not None or s.note):
                    continue
                try:
                    why = mask_problem(s, clip, budget)
                except masks.TooMuch:
                    why, left_out = "", left_out + 1
                if why:
                    fix = {"op": "drop_mask", "clip": clip.id, "annotator": layer.annotator, "track": t.id, "frame": s.frame}
                    out.append(
                        Finding(
                            "invalid_mask",
                            clip.id,
                            layer.annotator,
                            (t.id,),
                            s.frame,
                            s.frame,
                            "sure",
                            f"{t.label} {t.src_id}: {why}",
                            tuple(x for x in (f"frame {s.frame}: {why}", s.src) if x),
                            (fix,),
                            key=str(i) if first_of[s.frame] != i else "",
                        )
                    )
        if left_out:
            what = f"{left_out} outlines were not looked at for crossing edges, there is too much in them"
            ctx.skipped.append(f"{clip.id} by {layer.annotator}: {what}")
    return out


def schema_drift(ctx: Context) -> list[Finding]:
    ds = ctx.ds
    out = []
    names = list(ds.schema)
    votes: dict[str, Counter[str]] = {}
    for layer in ds.layers.values():
        for cid, name in layer.categories.items():
            votes.setdefault(cid, Counter())[name] += 1
    for clip, layer in ctx.layers():
        for t in layer.tracks:
            if not t.shapes:
                continue
            first, last = t.shapes[0].frame, t.shapes[-1].frame
            if t.label not in ds.schema:
                close = difflib.get_close_matches(t.label.strip().lower(), names, 1, 0.7)
                hint = f"; the schema has '{close[0]}'" if close else ""
                fix = ({"op": "relabel", "clip": clip.id, "annotator": layer.annotator, "track": t.id, "label": close[0]},) if close else ()
                out.append(
                    Finding(
                        "schema_drift",
                        clip.id,
                        layer.annotator,
                        (t.id,),
                        first,
                        last,
                        "sure",
                        f"track {t.src_id}: label '{t.label}' is not in the schema{hint}",
                        (f"label: {t.label}", "schema: " + ", ".join(sorted(names))),
                        fix,
                    )
                )
                continue
            allowed = ds.schema[t.label]["attributes"]
            wrong: dict[tuple[str, str], list[int]] = {}
            strange: dict[str, list[int]] = {}
            other: dict[str, list[int]] = {}
            for s in t.shapes:
                if (second := second_label(s)) is not None:
                    other.setdefault(second, []).append(s.frame)
                for k, v in s.attrs:
                    if k not in allowed:
                        strange.setdefault(k, []).append(s.frame)
                    elif v not in allowed[k]:
                        wrong.setdefault((k, v), []).append(s.frame)
            for second, frames in sorted(other.items()):
                out.append(
                    Finding(
                        "schema_drift",
                        clip.id,
                        layer.annotator,
                        (t.id,),
                        min(frames),
                        max(frames),
                        "sure",
                        f"{t.label} {t.src_id}: one object has two labels, '{t.label}' and '{second}'",
                        (f"{len(frames)} frames, first {min(frames)}",),
                        (),
                        key=f"label={second}",
                    )
                )
            for k, frames in sorted(strange.items()):
                close = difflib.get_close_matches(k.strip().lower(), [*allowed], 1, 0.7)
                hint = f"; the schema has '{close[0]}'" if close else ""
                out.append(
                    Finding(
                        "schema_drift",
                        clip.id,
                        layer.annotator,
                        (t.id,),
                        min(frames),
                        max(frames),
                        "sure",
                        f"{t.label} {t.src_id}: attribute '{k}' is not in the schema{hint}",
                        (
                            f"{len(frames)} frames, first {min(frames)}",
                            f"attributes of {t.label}: {', '.join(sorted(allowed)) or 'none'}",
                        ),
                        (),
                        key=k,
                    )
                )
            for (k, v), frames in sorted(wrong.items()):
                said = f"{k}='{v}' is not one of {allowed[k]}"
                out.append(
                    Finding(
                        "schema_drift",
                        clip.id,
                        layer.annotator,
                        (t.id,),
                        min(frames),
                        max(frames),
                        "sure",
                        f"{t.label} {t.src_id}: {said}",
                        (f"{len(frames)} frames, first {min(frames)}",),
                        (),
                        key=f"{k}={v}",
                    )
                )
        odd = []
        for cid, name in sorted(layer.categories.items()):
            (top, n), *rest = votes[cid].most_common()
            if name != top and n > (rest[0][1] if rest else 0):
                odd.append((cid, name, top, n))
        if odd:
            made = _numbering(layer, votes)
            renumber = {"op": "recategorise", "clip": clip.id, "annotator": layer.annotator, "map": made}
            cid, name, top, n = odd[0]
            out.append(
                Finding(
                    "schema_drift",
                    clip.id,
                    layer.annotator,
                    (),
                    -1,
                    -1,
                    "sure",
                    f"category ids changed meaning: {cid} is '{name}' here and '{top}' in {n} other files",
                    tuple(f"id {c}: '{here}' here, '{there}' in {k} other files" for c, here, there, k in odd),
                    (renumber,) if made else (),
                    key="categories",
                )
            )
    return out


def _numbering(layer: Layer, votes: dict[str, Counter[str]]) -> dict[str, str]:
    """The layer's category ids as most other files have them, complete, or {} when it cannot be said. Labels keep
    their names; a name the others do not know keeps its id when that is free. MOT files count their labels from 1
    without holes, so holes are filled with what the others have there."""
    usual: dict[str, str] = {}
    for cid, names in sorted(votes.items()):
        (top, n), *rest = names.most_common()
        if n > (rest[0][1] if rest else 0) and top not in usual.values():
            usual[cid] = top
    ids = {name: cid for cid, name in usual.items()}
    have = list(dict.fromkeys([*layer.categories.values(), *(t.label for t in layer.tracks)]))
    out = {ids[name]: name for name in have if name in ids}
    for cid, name in layer.categories.items():
        if name not in ids and cid not in out and cid not in usual:
            out[cid] = name
    free = 1
    for name in have:
        if name not in out.values():
            while str(free) in out or str(free) in usual:
                free += 1
            out[str(free)] = name
    if layer.format == "mot":
        most = max(int(c) for c in out)
        for i in range(1, most):
            if str(i) not in out:
                if usual.get(str(i)) is None or usual[str(i)] in out.values():
                    return {}
                out[str(i)] = usual[str(i)]
    if not all(c.isascii() and c.isdigit() for c in out):
        return {}
    return dict(sorted(out.items(), key=lambda kv: int(kv[0])))
