# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Numbers and geometry behind the pages. Charts are drawn by the templates as SVG: the content security
policy allows no script and no inline style."""

from __future__ import annotations

import itertools
from collections import Counter
from statistics import median
from typing import Any

from trackcheck.assist import Proposal
from trackcheck.dataset import Dataset
from trackcheck.detect import sync
from trackcheck.detect.context import Context
from trackcheck.detect.pairs import agreement
from trackcheck.detect.work import Meter, Work
from trackcheck.model import KINDS, UNIT, Box, Clip, Finding, Layer, Sample
from trackcheck.store import Decision, Store

STATES = ("open", "returned", "accepted", "confirmed", "rejected")
STATE_LABEL = {
    "open": "Open",
    "returned": "Came back",
    "accepted": "To be applied",
    "confirmed": "Known issue",
    "rejected": "False alarm",
}
CONF_LABEL = {"sure": "Sure", "likely": "Likely", "unsure": "Unsure"}
TRACK_COLOURS = 6


def ticks(hi: float, n: int = 4) -> list[float]:
    """Round axis values from 0 up to at least hi."""
    if hi <= 0:
        return [0, 1]
    raw = hi / n
    mag = 10.0 ** (len(str(int(raw))) - 1) if raw >= 1 else 0.1
    while mag * 10 <= raw:
        mag *= 10
    step = next(s * mag for s in (1, 2, 2.5, 5, 10, 20) if s * mag >= raw)
    out, v = [0.0], 0.0
    while v < hi:
        v += step
        out.append(round(v, 6))
    return out


def overview(findings: list[Finding], current: dict[str, Decision]) -> dict[str, Any]:
    states = Counter(Store.state(current.get(f.id)) for f in findings)
    todo = [f for f in findings if Store.state(current.get(f.id)) in ("open", "returned")]
    kinds: list[dict[str, Any]] = []
    for k, name in KINDS.items():
        rows = [f for f in findings if f.kind == k]
        by = Counter(Store.state(current.get(f.id)) for f in rows)
        kinds.append(
            {
                "kind": k,
                "name": name,
                "total": len(rows),
                "open": by["open"] + by["returned"],
                "done": len(rows) - by["open"] - by["returned"],
            }
        )
    return {
        "states": states,
        "todo": todo,
        "conf": Counter(f.confidence for f in todo),
        "kinds": kinds,
        "top": max((k["total"] for k in kinds), default=0),
        "total": len(findings),
    }


RANK = {"sure": 0, "likely": 1, "unsure": 2}


def ordered(findings: list[Finding], current: dict[str, Decision], advice: dict[str, dict[str, Any]]) -> list[Finding]:
    """The queue: what is certain first, then what the second opinion calls a fault; decided ones last."""

    def key(f: Finding) -> tuple[Any, ...]:
        done = Store.state(current.get(f.id)) not in ("open", "returned")
        verdict = {"fault": 0, "unclear": 1, "ordinary": 2}.get(advice.get(f.id, {}).get("verdict", ""), 1)
        return done, RANK[f.confidence], verdict, list(KINDS).index(f.kind), f.clip, f.first, f.id

    return sorted(findings, key=key)


def fps(clip: Clip) -> tuple[float, bool]:
    """Median frames per second, and whether the rate varies."""
    dt = [b[1] - a[1] for a, b in zip(clip.frames, clip.frames[1:], strict=False)]
    if not dt:
        return 0.0, False
    m = median(dt)
    odd = sum(abs(d - m) > 0.15 * m for d in dt)
    return 1e6 / m, odd > 0.05 * len(dt)


def lanes(clip: Clip, layer: Layer | None, findings: list[Finding], frame: int, width: int = 620) -> dict[str, Any]:
    """The timeline: one lane per track, what is missing in it, and where the findings are."""
    numbers = [n for n, _ in clip.frames]
    lo, hi = numbers[0], max(numbers[-1], numbers[0] + 1)
    left = 124

    def x(n: float) -> float:
        return round(left + (width - left - 8) * (n - lo) / (hi - lo + 1), 2)

    rows = []
    for i, t in enumerate(layer.tracks if layer else []):
        bars: list[list[int]] = []
        for s in t.visible():
            if bars and s.frame == bars[-1][1] + 1:
                bars[-1][1] = s.frame
            else:
                bars.append([s.frame, s.frame])
        marks = [f for f in findings if t.id in f.tracks and f.first >= 0]
        rows.append(
            {
                "label": t.label,
                "src": t.src_id,
                "colour": i % TRACK_COLOURS,
                "bars": [{"x": x(a), "w": max(1.5, round(x(b + 1) - x(a), 2)), "a": a, "b": b} for a, b in bars],
                "marks": [
                    {"x": x(f.first), "w": max(8.0, round(x(f.last + 1) - x(f.first), 2)), "id": f.id, "title": f.message} for f in marks
                ],
            }
        )
    whole = [f for f in findings if f.first >= 0 and not f.tracks]
    step = next(s for s in (10, 20, 25, 50, 100, 250, 500, 1000, 5000, 10**6) if (hi - lo) / s <= 12)
    hop = max(5, -(-(hi - lo) // 300))  # links to every fifth frame, and never more than 300 of them
    return {
        "w": width,
        "left": left,
        "rows": rows,
        "clip_marks": [
            {"x": x(f.first), "w": max(8.0, round(x(f.last + 1) - x(f.first), 2)), "id": f.id, "title": f.message} for f in whole
        ],
        "ticks": [{"x": x(n), "n": n} for n in range(lo - lo % step if lo % step == 0 else lo + step - lo % step, hi + 1, step)],
        "cursor": x(frame + 0.5),
        "jump": [{"x": x(n), "n": n, "w": round(x(n + hop) - x(n), 2)} for n in range(lo, hi + 1, hop)],
    }


def strip(clip: Clip, findings: list[Finding], current: dict[str, Decision], width: int = 640) -> dict[str, Any]:
    lo, hi = clip.frames[0][0], max(clip.frames[-1][0], clip.frames[0][0] + 1)

    def x(n: int) -> float:
        return round(width * (n - lo) / (hi - lo + 1), 2)

    marks = []
    for f in findings:
        if f.first >= 0:
            state = Store.state(current.get(f.id))
            marks.append(
                {
                    "x": x(f.first),
                    "w": max(5.0, round(x(f.last + 1) - x(f.first), 2)),
                    "id": f.id,
                    "title": f.message,
                    "cls": "open" if state in ("open", "returned") else "done",
                }
            )
    return {
        "w": width,
        "marks": marks,
        "whole": [f for f in findings if f.first < 0 and Store.state(current.get(f.id)) in ("open", "returned")],
    }


def px_box(b: Box) -> dict[str, float]:
    return {"x": b.x1 / UNIT, "y": b.y1 / UNIT, "w": max(0, b.w) / UNIT, "h": max(0, b.h) / UNIT}


def overlay(
    clip: Clip, layer: Layer | None, frame: int, focus: set[str], proposal: dict[tuple[str, int], Box] | None = None
) -> dict[str, Any]:
    """Boxes to draw over one frame. `focus` tracks are drawn as the subject, the others quietly."""
    boxes = []
    order = [t.id for t in layer.tracks if t.id in focus] if layer else []
    for i, t in enumerate(layer.tracks if layer else []):
        for s in t.shapes:
            if s.frame != frame or s.outside:
                continue
            boxes.append(
                {
                    **px_box(s.box),
                    "name": f"{t.label} {t.src_id}",
                    "focus": t.id in focus,
                    "mark": order.index(t.id) if t.id in focus else 0,
                    "colour": i % TRACK_COLOURS,
                    "hidden": s.occluded,
                    "polys": [" ".join(f"{x / UNIT},{y / UNIT}" for x, y in zip(p[0::2], p[1::2], strict=False)) for p in s.polys],
                }
            )
    made = [{**px_box(b), "name": "proposed"} for (_, n), b in sorted((proposal or {}).items(), key=lambda kv: str(kv[0])) if n == frame]
    return {"frame": frame, "w": clip.width, "h": clip.height, "boxes": boxes, "proposed": made}


def film(ds: Dataset, f: Finding, proposal: dict[tuple[str, int], Box] | None) -> list[dict[str, Any]]:
    """Up to five frames around a finding."""
    clip = ds.clips[f.clip]
    numbers = [n for n, _ in clip.frames]
    if f.first < 0:
        picks = [numbers[len(numbers) * k // 4] for k in (1, 2, 3)] if f.kind == "leakage" else [numbers[len(numbers) // 2]]
    else:
        before = [n for n in numbers if n < f.first][-1:]
        after = [n for n in numbers if n > f.last][:1]
        inside = [n for n in numbers if f.first <= n <= f.last]
        mid = [inside[0], inside[len(inside) // 2], inside[-1]] if inside else []
        picks = sorted(set(before + mid + after))
    out = []
    layers = [ds.layers.get((f.clip, f.annotator))]
    if f.kind == "disagreement":
        layers = [ds.layers.get((f.clip, f.key.split("|")[0])), ds.layers.get((f.clip, f.annotator))]
    elif f.annotator == "":
        layers = ds.layers_of(f.clip)[:1]  # type: ignore[assignment]
    for n in picks:
        views = [overlay(clip, la, n, set(f.tracks), proposal if i == 0 else None) for i, la in enumerate(layers) if la is not None]
        base = views[0] if views else overlay(clip, None, n, set())
        base["second"] = views[1]["boxes"] if len(views) > 1 else []
        base["inside"] = f.first <= n <= f.last
        out.append(base)
    return out


def zoom(frames: list[dict[str, Any]], clip: Clip) -> dict[str, float]:
    """One view box for all frames of the strip: around the boxes of interest, not closer than a third of the picture."""
    xs: list[float] = []
    ys: list[float] = []
    for fr in frames:
        for b in [x for x in fr["boxes"] if x["focus"]] + fr["proposed"] + [x for x in fr["second"] if x["focus"]]:
            xs += [b["x"], b["x"] + b["w"]]
            ys += [b["y"], b["y"] + b["h"]]
    if not xs:
        return {"x": 0, "y": 0, "w": clip.width, "h": clip.height}
    aspect = clip.width / clip.height
    w = max((max(xs) - min(xs)) * 1.5, clip.width * 0.4)
    h = max((max(ys) - min(ys)) * 1.5, clip.height * 0.4)
    w, h = max(w, h * aspect), max(h, w / aspect)
    if w >= clip.width:
        return {"x": 0, "y": 0, "w": clip.width, "h": clip.height}
    x = min(max(0.0, (min(xs) + max(xs)) / 2 - w / 2), clip.width - w)
    y = min(max(0.0, (min(ys) + max(ys)) / 2 - h / 2), clip.height - h)
    return {"x": round(x, 1), "y": round(y, 1), "w": round(w, 1), "h": round(h, 1)}


# ── charts ──────────────────────────────────────────────────────────────────────────────────────────


def _frame_chart(
    series: list[dict[str, Any]], band: tuple[float, float] | None, unit_y: str, unit_x: str, w: int = 580, h: int = 220
) -> dict[str, Any]:
    """Line chart geometry: several series of (x, y) on one scale, with a highlighted band."""
    xs = [p[0] for s in series for p in s["points"]]
    ys = [p[1] for s in series for p in s["points"]]
    if not xs:
        return {}
    x0, x1 = min(xs), max(xs)
    top = ticks(max(ys))
    hi = top[-1]
    left, right, up, down = 52, 10, 12, 34
    span = max(x1 - x0, 1e-9)

    def fx(v: float) -> float:
        return float(round(left + (w - left - right) * (v - x0) / span, 1))

    def fy(v: float) -> float:
        return float(round(up + (h - up - down) * (1 - v / hi), 1))

    step = next(s for s in (1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 5000, 10**5, 10**7) if span / s <= 9)
    first = int(-(-x0 // step) * step)
    lines = []
    for s in series:
        runs: list[list[str]] = [[]]
        prev = None
        for x, y in s["points"]:
            if prev is not None and s.get("gap") and x - prev > s["gap"]:
                runs.append([])
            runs[-1].append(f"{fx(x)},{fy(y)}")
            prev = x
        lines.append(
            {
                "name": s["name"],
                "cls": s["cls"],
                "paths": [" ".join(r) for r in runs if len(r) > 1],
                "dots": [r[0].split(",") for r in runs if len(r) == 1],
            }
        )
    return {
        "w": w,
        "h": h,
        "x0": left,
        "x1": w - right,
        "base": h - down,
        "lines": lines,
        "yt": [{"y": fy(v), "v": f"{v:g}"} for v in top],
        "xt": [{"x": fx(v), "v": f"{v:g}"} for v in range(first, int(x1) + 1, step)],
        "band": {"x": fx(max(x0, band[0])), "w": max(3.0, round(fx(min(x1, band[1])) - fx(max(x0, band[0])), 1))} if band else None,
        "unit_y": unit_y,
        "unit_x": unit_x,
        "top": up,
    }


def motion_chart(ds: Dataset, f: Finding) -> dict[str, Any]:
    """Centre of the tracks over frames: x and y in pixels, the finding highlighted."""
    layer = ds.layers.get((f.clip, f.annotator))
    if layer is None or f.first < 0 or not f.tracks:
        return {}
    around = max(18, f.last - f.first + 8)
    lo, hi = f.first - 18, min(f.last + 18, f.first + 18 + around)
    series = []
    for i, tid in enumerate(f.tracks[:2]):
        t = layer.track(tid)
        vis = [s for s in t.visible() if lo <= s.frame <= hi] if t else []
        if t is None or not vis:
            continue
        for axis in ("x", "y"):
            centres = [(s.frame, (s.box.cx2 if axis == "x" else s.box.cy2) / 2 / UNIT) for s in vis]
            pts = [(float(n), max(0.0, round(c, 1))) for n, c in centres]
            series.append({"name": f"{t.label} {t.src_id}, {axis}", "cls": f"s{i * 2 + (axis == 'y')}", "points": pts, "gap": 1.5})
    return _frame_chart(series, (f.first - 0.5, f.last + 0.5), "centre, px", "frame")


def interval_chart(ds: Dataset, f: Finding) -> dict[str, Any]:
    """Time between frames around a finding about lost frames."""
    fr = ds.clips[f.clip].frames
    pts = [(float(b[0]), (b[1] - a[1]) / 1000) for a, b in itertools.pairwise(fr) if f.first - 25 <= b[0] <= f.last + 25]
    return _frame_chart(
        [{"name": "time since the frame before", "cls": "s0", "points": pts}], (f.first - 0.5, f.last + 0.5), "ms", "frame", h=180
    )


def clock_chart(ds: Dataset, clip: str) -> dict[str, Any]:
    """Speed of the tool in the video and in the kinematics, before any correction proposed now."""
    c = ds.clips[clip]
    best: tuple[sync.Clock, str, Any, Any] | None = None
    shift = ds.kin_shift.get(clip, 0)
    ctx = Context(ds)
    for arm, label in sorted(c.arms.items()):
        kin = sync._kin_speed(
            [Sample(s.t_us + shift, s.arm, s.x_um, s.y_um, s.z_um) for s in ds.kinematics.get(clip, []) if s.arm == arm],
            c.um_per_px,
        )
        for la in ds.layers_of(clip):
            for t in la.tracks:
                box = sync._box_speed(t, ctx.times(clip)) if t.label == label else None
                got = sync.clock(box, kin) if box is not None and kin is not None else None
                if got is not None and (best is None or max(got.peak, got.line) > max(best[0].peak, best[0].line)):
                    best = (got, f"{arm} / {t.label} {t.src_id}", box, kin)
    if best is None:
        return {}
    found, name, box, kin = best
    t0 = c.frames[0][1]
    tb = [(round((t - t0) / 1e6 * 1000) / 1000, float(v)) for t, v in zip(box[0], box[1], strict=True)]
    lo, hi = tb[0][0], tb[-1][0]
    raw = [((t - t0) / 1e6, float(v)) for t, v in zip(kin[0][::3], kin[1][::3], strict=True) if lo <= (t - t0) / 1e6 <= hi]
    series = [
        {"name": f"video, {name}", "cls": "s0", "points": tb},
        {"name": "kinematics as recorded", "cls": "s1", "points": raw},
    ]
    chart = _frame_chart(series, None, "speed, px/s", "time, s", h=220)
    if chart:
        chart["lag_ms"] = found.lag / 1000
    return chart


PAGE_WORK = 20_000_000  # what one page may cost to make (see detect/work.py); the rest is said not to be compared


def agreement_rows(ds: Dataset) -> list[dict[str, Any]]:
    out = []
    meter = Meter()
    meter.work = Work(PAGE_WORK)
    for cid, clip in ds.clips.items():
        layers = ds.layers_of(cid)
        for i, a in enumerate(layers):
            for b in layers[i + 1 :]:
                r = agreement(a, b, clip, meter=meter)
                total = r.matched + r.only_a + r.only_b
                out.append(
                    {
                        "r": r,
                        "share": r.matched / total if total else None,
                        "label": r.same_label / r.matched if r.matched else None,
                    }
                )
    return out


def describe_op(op: dict[str, Any], ds: Dataset) -> str:
    layer = ds.layers.get((op.get("clip", ""), op.get("annotator", "")))

    def name(tid: str) -> str:
        t = layer.track(tid) if layer else None
        return f"{t.label} {t.src_id}" if t else tid

    k = op["op"]
    if k == "set_box":
        x1, y1, x2, y2 = (v / UNIT for v in op["box"])
        return f"frame {op['frame']}: box of {name(op['track'])} becomes ({x1:g}, {y1:g})-({x2:g}, {y2:g})"
    if k in ("delete_shape", "delete_extra", "drop_mask"):
        said = {
            "delete_shape": "remove the box of",
            "delete_extra": "keep one record of",
            "drop_mask": "remove the mask, keep the box of",
        }[k]
        return f"frame {op['frame']}: {said} {name(op['track'])}"
    if k == "swap":
        return f"frames {op['first']}-{op['last']}: exchange {name(op['a'])} and {name(op['b'])}"
    if k == "join":
        return f"join {name(op['from'])} into {name(op['into'])}"
    if k == "relabel":
        return f"label of {name(op['track'])} becomes '{op['label']}'"
    if k == "recategorise":
        return "category ids: " + ", ".join(f"{i} is '{n}'" for i, n in sorted(op["map"].items()))
    if k == "copy_shapes":
        return f"frames {op['first']}-{op['last']}: take the boxes of {op['from']} for {op['annotator']}"
    if k == "shift_kinematics":
        return f"move the kinematics of {op['clip']} by {op['us'] / 1000:+g} ms"
    return f"move {op['clip']} and its recording to {op['split']}"


def op_summary(ops: list[dict[str, Any]], ds: Dataset, limit: int = 4) -> list[str]:
    out = [describe_op(o, ds) for o in ops[:limit]]
    if len(ops) > limit:
        out.append(f"and {len(ops) - limit} more like these")
    return out


def pick(proposals: list[Proposal], name: str) -> Proposal | None:
    return next((p for p in proposals if p.name == name), proposals[0] if proposals else None)
