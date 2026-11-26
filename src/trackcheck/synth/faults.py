# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Faults injected into simulated annotations, with their truth."""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from typing import Any

from trackcheck.model import UNIT, Box, Layer, Rle, Shape, Track, iou, track_id
from trackcheck.synth.world import SCHEMA, TOOLS, H, W

PX = UNIT


@dataclass(slots=True)
class Truth:
    kind: str
    clip: str
    annotator: str
    tracks: list[str]  # ids in the source file
    first: int
    last: int
    note: str = ""
    other: str = ""  # the second clip of a leak

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class Place:
    """Keeps faults apart, so that one is not hidden under another."""

    used: list[tuple[set[str], int, int]] = field(default_factory=list)

    def free(self, tracks: set[str], first: int, last: int, margin: int = 10) -> bool:
        return not any((tracks & t or not t or not tracks) and first - margin <= b and last + margin >= a for t, a, b in self.used)

    def take(self, tracks: set[str], first: int, last: int) -> None:
        self.used.append((tracks, first, last))


def runs_of(t: Track) -> list[list[Shape]]:
    """Stretches of consecutive frames."""
    out: list[list[Shape]] = []
    for s in t.visible():
        if out and out[-1][-1].frame + 1 == s.frame:
            out[-1].append(s)
        else:
            out.append([s])
    return out


def _spot(rng: random.Random, t: Track, place: Place, length: int, edge: int = 8) -> list[Shape] | None:
    """`length` consecutive shapes with `edge` good frames on both sides."""
    options = []
    for run in runs_of(t):
        for i in range(edge, len(run) - length - edge + 1):
            options.append(run[i : i + length])
    rng.shuffle(options)
    for o in options[:40]:
        if place.free({t.src_id}, o[0].frame, o[-1].frame):
            return o
    return None


def _fits(spot: list[Shape], dx: int, dy: int) -> bool:
    moved = [s.box.moved(dx, dy) for s in spot]
    return all(b.clipped(W, H) == b for b in moved)


def _long_tracks(layer: Layer, rng: random.Random, n: int = 40) -> list[Track]:
    ts = [t for t in layer.tracks if len(t.visible()) >= n]
    rng.shuffle(ts)
    return ts


def _alone(layer: Layer, t: Track, s: Shape, limit: float = 0.2) -> bool:
    return all(iou(s.box, o.box) < limit for u in layer.tracks if u is not t for o in u.visible() if o.frame == s.frame)


def track_gap(layer: Layer, place: Place, rng: random.Random) -> Truth | None:
    for t in _long_tracks(layer, rng):
        spot = _spot(rng, t, place, rng.choice([1, 1, 2, 3, 4, 6, 9]))
        if spot and (rng.random() < 0.3 or not any(s.occluded for s in spot)):
            frames = {s.frame for s in spot}
            if not any(frames <= {s.frame for s in u.visible()} for u in layer.tracks if u is not t):
                continue  # frames without any label are another fault
            t.shapes = [s for s in t.shapes if s.frame not in frames]
            place.take({t.src_id}, spot[0].frame, spot[-1].frame)
            return Truth("track_gap", layer.clip, layer.annotator, [t.src_id], spot[0].frame, spot[-1].frame, f"{len(spot)} frames removed")
    return None


def missing_label(layer: Layer, place: Place, rng: random.Random) -> Truth | None:
    if len(layer.tracks) < 2:
        return None
    frames = sorted({s.frame for t in layer.tracks for s in t.visible()})
    k = rng.choice([1, 2, 3, 5])
    order = list(range(10, len(frames) - k - 10))
    rng.shuffle(order)
    for i in order[:60]:
        span = frames[i : i + k]
        around = frames[i - 3 : i + k + 3]
        full = [t for t in layer.tracks if set(around) <= {s.frame for s in t.visible()}]
        if len(full) >= 2 and place.free(set(), span[0], span[-1]):
            for t in layer.tracks:
                t.shapes = [s for s in t.shapes if s.frame not in span]
            place.take(set(), span[0], span[-1])
            return Truth("missing_label", layer.clip, layer.annotator, [t.src_id for t in full], span[0], span[-1], "every label removed")
    return None


def teleport(layer: Layer, place: Place, rng: random.Random) -> Truth | None:
    for t in _long_tracks(layer, rng):
        spot = _spot(rng, t, place, rng.choice([1, 1, 1, 2, 3]))
        if not spot:
            continue
        far = rng.choice([0.4, 0.6, 1.0, 1.6, 2.5]) * spot[0].box.diag
        sx, sy = rng.choice([-1, 1]), rng.choice([-1, 1])
        dx, dy = round(far * 0.8 * sx), round(far * 0.6 * sy)
        if not _fits(spot, dx, dy):
            dx, dy = -dx, -dy
            if not _fits(spot, dx, dy):
                continue
        frames = {s.frame for s in spot}
        t.shapes = [
            replace(s, box=s.box.moved(dx, dy), polys=(), rle=None, area=None) if s.frame in frames and not s.outside else s
            for s in t.shapes
        ]
        place.take({t.src_id}, spot[0].frame, spot[-1].frame)
        return Truth("teleport", layer.clip, layer.annotator, [t.src_id], spot[0].frame, spot[-1].frame, f"moved {far / PX:.0f} px")
    return None


def id_switch(layer: Layer, place: Place, rng: random.Random) -> Truth | None:
    style = rng.choice(["swap", "cross", "cross", "new_id", "gap_new_id"])
    if style in ("new_id", "gap_new_id"):
        for t in _long_tracks(layer, rng, 60):
            spot = _spot(rng, t, place, 1, 20)
            if not spot:
                continue
            f = spot[0].frame
            if not place.free({t.src_id}, f, t.shapes[-1].frame):
                continue
            if style == "gap_new_id":
                hole = range(f - rng.randrange(1, 6), f)
                t.shapes = [s for s in t.shapes if s.frame not in hole]
            src = str(max(int(u.src_id) for u in layer.tracks) + 1)
            new = Track(track_id(layer.clip, layer.annotator, src), src, t.label, [s for s in t.shapes if s.frame >= f])
            t.shapes = [s for s in t.shapes if s.frame < f]
            if layer.format == "cvat":
                t.shapes.append(replace(t.shapes[-1], frame=t.shapes[-1].frame + 1, outside=True, polys=(), rle=None, area=None))
            layer.tracks.append(new)
            place.take({t.src_id, src}, f, new.shapes[-1].frame)
            return Truth("id_switch", layer.clip, layer.annotator, [t.src_id, src], f, f, "the track goes on under a new id")
        return None
    pairs = [(a, b) for i, a in enumerate(layer.tracks) for b in layer.tracks[i + 1 :]]
    rng.shuffle(pairs)
    pairs.sort(key=lambda p: p[0].label != p[1].label)
    for a, b in pairs:
        fa, fb = {s.frame: s for s in a.visible()}, {s.frame: s for s in b.visible()}
        both = sorted(set(fa) & set(fb))
        ok = [f for f in both if all(g in fa and g in fb for g in range(f - 10, f + 12))]
        overlap = style == "cross"
        ok = [f for f in ok if (iou(fa[f].box, fb[f].box) > 0.0) == overlap]
        ok = [f for f in ok if place.free({a.src_id, b.src_id}, f, f, 14)]
        if not ok:
            continue
        f = rng.choice(ok)
        last = max(both) if rng.random() < 0.5 else min(max(both), f + rng.randrange(6, 30))
        if not place.free({a.src_id, b.src_id}, f, last):
            continue
        cut = {g for g in both if f <= g <= last}
        sa, sb = [s for s in a.shapes if s.frame in cut], [s for s in b.shapes if s.frame in cut]
        a.shapes = [s for s in a.shapes if s.frame not in cut] + sb
        b.shapes = [s for s in b.shapes if s.frame not in cut] + sa
        place.take({a.src_id, b.src_id}, f, last)
        return Truth("id_switch", layer.clip, layer.annotator, [a.src_id, b.src_id], f, last, f"ids swapped ({style})")
    return None


def duplicate(layer: Layer, place: Place, rng: random.Random) -> Truth | None:
    style = rng.choice(["row", "row_jitter", "track"])
    for t in _long_tracks(layer, rng):
        spot = _spot(rng, t, place, 1 if style != "track" else rng.choice([6, 12, 25]), 3)
        if not spot:
            continue
        first, last = spot[0].frame, spot[-1].frame
        if style == "track":
            src = str(max(int(u.src_id) for u in layer.tracks) + 1)
            new = Track(track_id(layer.clip, layer.annotator, src), src, t.label)
            far = rng.choice([60, 120, 300])
            new.shapes = [
                replace(
                    s,
                    box=s.box.moved(rng.randrange(-far, far + 1), rng.randrange(-far, far + 1)).clipped(W, H),
                    polys=(),
                    rle=None,
                    area=None,
                )
                for s in spot
            ]
            if layer.format == "cvat":
                new.shapes.append(replace(new.shapes[-1], frame=last + 1, outside=True))
            layer.tracks.append(new)
            place.take({t.src_id, src}, first, last)
            return Truth("duplicate", layer.clip, layer.annotator, [t.src_id, src], first, last, "the same object under two ids")
        s = spot[0]
        extra = (
            s
            if style == "row"
            else replace(s, box=s.box.moved(rng.randrange(40, 160), rng.randrange(-120, 121)), polys=(), rle=None, area=None)
        )
        t.shapes.append(extra)
        place.take({t.src_id}, first, last)
        return Truth("duplicate", layer.clip, layer.annotator, [t.src_id], first, last, f"two records of one frame ({style})")
    return None


def box_outside(layer: Layer, place: Place, rng: random.Random) -> Truth | None:
    for t in _long_tracks(layer, rng):
        spot = _spot(rng, t, place, rng.choice([1, 1, 2, 4]), 3)
        if not spot:
            continue
        frames = {s.frame for s in spot}
        style = rng.choice(["past_edge", "past_edge", "inverted", "empty"])
        over = rng.randrange(3, 60) * PX

        def bad(b: Box, style: str = style, over: int = over) -> Box:
            if style == "inverted":
                return Box(b.x2, b.y1, b.x1, b.y2)
            if style == "empty":
                return Box(b.x1, b.y1, b.x1, b.y2)
            if b.cx2 > W * PX:
                return Box(b.x1, b.y1, W * PX + over, b.y2)
            return Box(-over, b.y1, b.x2, b.y2)

        t.shapes = [
            replace(s, box=bad(s.box), polys=(), rle=None, area=None) if s.frame in frames and not s.outside else s for s in t.shapes
        ]
        place.take({t.src_id}, spot[0].frame, spot[-1].frame)
        return Truth("box_outside", layer.clip, layer.annotator, [t.src_id], spot[0].frame, spot[-1].frame, style)
    return None


def invalid_mask(layer: Layer, place: Place, rng: random.Random) -> Truth | None:
    for t in _long_tracks(layer, rng, 20):
        with_mask = [s for s in t.visible() if s.polys or s.rle is not None]
        rng.shuffle(with_mask)
        for s in with_mask[:20]:
            if not place.free({t.src_id}, s.frame, s.frame, 4):
                continue
            if s.polys:
                p = list(s.polys[0])
                style = rng.choice(["crossing", "two_points", "flat"] + (["odd", "wrong_area"] if layer.format == "coco" else []))
                if style == "crossing":
                    i = len(p) // 4 * 2
                    p[0:2], p[i : i + 2] = p[i : i + 2], p[0:2]
                elif style == "two_points":
                    p = p[:4]
                elif style == "odd":
                    p = p[:-1]
                elif style == "flat":
                    p = [p[0], p[1], p[0] + 500, p[1], p[0] + 1000, p[1]]
                broken = replace(
                    s, polys=(tuple(p),), area=s.area if style != "wrong_area" else (s.area or 0) * rng.choice([13, 16, 20]) // 10
                )
            else:
                r = s.rle
                if r is None:
                    continue
                style = rng.choice(["short", "empty"] + (["wrong_size", "wrong_area"] if layer.format == "coco" else []))
                if style == "short":
                    broken = replace(s, rle=replace(r, counts=(*r.counts[:-1], r.counts[-1] + 7)))
                elif style == "empty":
                    broken = replace(s, rle=replace(r, counts=(r.h * r.w,)))
                elif style == "wrong_size":
                    broken = replace(s, rle=Rle(r.h - 1, r.w, (*r.counts[:-1], max(0, r.counts[-1] - r.w))))
                else:
                    broken = replace(s, area=(s.area or 0) * rng.choice([13, 16, 20]) // 10)
            t.shapes = [broken if x is s else x for x in t.shapes]
            place.take({t.src_id}, s.frame, s.frame)
            return Truth("invalid_mask", layer.clip, layer.annotator, [t.src_id], s.frame, s.frame, style)
    return None


def schema_drift(layer: Layer, place: Place, rng: random.Random) -> Truth | None:
    t = rng.choice(layer.tracks)
    if not place.free({t.src_id}, -1, -1, 0):
        return None
    style = rng.choice(["case", "typo", "unknown"] + (["attribute"] if layer.format == "cvat" else ["categories"]))
    frames = [s.frame for s in t.shapes]
    if style == "attribute":
        grip = [u for u in layer.tracks if u.label == "gripper"]
        if not grip:
            style = "case"
        else:
            t = rng.choice(grip)
            frames = [s.frame for s in t.shapes]
            t.shapes = [replace(s, attrs=(("state", "half-open"),)) for s in t.shapes]
            return Truth(
                "schema_drift",
                layer.clip,
                layer.annotator,
                [t.src_id],
                min(frames),
                max(frames),
                "attribute value not in the schema",
            )
    if style == "categories":
        names = list(layer.categories.values())
        rotated = names[1:] + names[:1]
        layer.categories = {k: v for k, v in zip(layer.categories, rotated, strict=True)}
        return Truth("schema_drift", layer.clip, layer.annotator, [], -1, -1, "categories")
    old = t.label
    t.label = {"case": old.capitalize(), "typo": old[:2] + old[3:], "unknown": "bracket"}[style]
    layer.declared[t.label] = layer.declared.get(old, [])
    place.take({t.src_id}, -1, -1)
    return Truth("schema_drift", layer.clip, layer.annotator, [t.src_id], min(frames), max(frames), f"label {style}")


def disagreement(layer: Layer, place: Place, rng: random.Random) -> Truth | None:
    """Applied to the second annotator's layer."""
    style = rng.choice(["shifted", "absent", "label", "larger"])
    for t in _long_tracks(layer, rng):
        k = rng.choice([10, 18, 30])
        spot = _spot(rng, t, place, k, 2)
        if not spot or not all(_alone(layer, t, s) for s in spot[::5]):
            continue
        frames = {s.frame for s in spot}
        if style == "absent":
            frames = {s.frame for s in t.shapes if s.frame >= spot[0].frame}  # a hole would be a gap; this one stops for good
            t.shapes = [s for s in t.shapes if s.frame not in frames]
            if layer.format == "cvat":
                t.shapes.append(replace(spot[0], outside=True, polys=(), rle=None, area=None))
        elif style == "label":
            frames = {s.frame for s in t.shapes}
            t.label = rng.choice([x for x in TOOLS if x != t.label])
            known = SCHEMA[t.label]["attributes"]
            t.shapes = [replace(s, attrs=tuple((k, v) for k, v in s.attrs if k in known)) for s in t.shapes]
        else:
            part = rng.choice([0.25, 0.4, 0.55])
            dx, dy = round(spot[0].box.w * part), round(spot[0].box.h * part)

            def bad(b: Box, dx: int = dx, dy: int = dy, style: str = style) -> Box:
                if style == "larger":
                    return Box(b.x1 - dx, b.y1 - dy, b.x2 + dx, b.y2 + dy).clipped(W, H)
                return b.moved(dx if b.cx2 < W * PX else -dx, dy if b.cy2 < H * PX else -dy)

            t.shapes = [
                replace(s, box=bad(s.box), polys=(), rle=None, area=None) if s.frame in frames and not s.outside else s for s in t.shapes
            ]
        place.take({t.src_id}, min(frames), max(frames))
        return Truth("disagreement", layer.clip, layer.annotator, [t.src_id], min(frames), max(frames), style)
    return None


LAYER_FAULTS: dict[str, Callable[[Layer, Place, random.Random], Truth | None]] = {
    "track_gap": track_gap,
    "missing_label": missing_label,
    "teleport": teleport,
    "id_switch": id_switch,
    "duplicate": duplicate,
    "box_outside": box_outside,
    "invalid_mask": invalid_mask,
    "schema_drift": schema_drift,
    "disagreement": disagreement,
}
