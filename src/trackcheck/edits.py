# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Corrections as data. An operation is a small JSON object; applying a list of them to a dataset is a pure
function, so a version can be rebuilt from its parent and its operations."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

from trackcheck.dataset import Dataset
from trackcheck.model import COORD_LIMIT, SPLITS, Box, Layer, Shape, Track, canonical_json, with_box


class OpError(ValueError):
    """The operation is malformed, or does not fit the dataset it is applied to."""


FIELDS: dict[str, dict[str, type[str] | type[int] | type[list[Any]] | type[dict[str, Any]]]] = {
    "set_box": {"clip": str, "annotator": str, "track": str, "frame": int, "box": list},
    "delete_shape": {"clip": str, "annotator": str, "track": str, "frame": int},
    "delete_extra": {"clip": str, "annotator": str, "track": str, "frame": int},
    "swap": {"clip": str, "annotator": str, "a": str, "b": str, "first": int, "last": int},
    "join": {"clip": str, "annotator": str, "into": str, "from": str},
    "relabel": {"clip": str, "annotator": str, "track": str, "label": str},
    "recategorise": {"clip": str, "annotator": str, "map": dict},
    "drop_mask": {"clip": str, "annotator": str, "track": str, "frame": int},
    "copy_shapes": {"clip": str, "from": str, "from_track": str, "annotator": str, "track": str, "first": int, "last": int},
    "shift_kinematics": {"clip": str, "us": int},
    "move_clip": {"clip": str, "split": str},
}
SAYS = {
    "set_box": "set a box",
    "delete_shape": "delete a record",
    "delete_extra": "keep one record of the frame",
    "swap": "exchange two ids",
    "join": "join two tracks",
    "relabel": "change the label",
    "recategorise": "correct the category ids",
    "drop_mask": "remove the mask, keep the box",
    "copy_shapes": "take the other annotator's boxes",
    "shift_kinematics": "shift the kinematics clock",
    "move_clip": "move the clip to another split",
}


def check(op: Any) -> dict[str, Any]:
    """Shape and types of one operation. Unknown fields are refused."""
    if not isinstance(op, dict) or op.get("op") not in FIELDS:
        raise OpError("unknown operation")
    want = FIELDS[op["op"]]
    if set(op) != set(want) | {"op"}:
        raise OpError(f"{op['op']}: expected the fields {', '.join(sorted(want))}")
    for k, kind in want.items():
        v = op[k]
        if not isinstance(v, kind) or isinstance(v, bool):
            raise OpError(f"{op['op']}: {k} must be {kind.__name__}")
        if isinstance(v, str) and (not v or len(v) > 100):
            raise OpError(f"{op['op']}: {k} is empty or too long")
    if op["op"] == "set_box":
        b = op["box"]
        if len(b) != 4 or any(isinstance(v, bool) or not isinstance(v, int) or abs(v) > COORD_LIMIT for v in b):
            raise OpError("set_box: box must be four integers in hundredths of a pixel")
        if b[2] <= b[0] or b[3] <= b[1]:
            raise OpError("set_box: the box has no area")
    if op["op"] == "recategorise" and not all(isinstance(k, str) and isinstance(v, str) for k, v in op["map"].items()):
        raise OpError("recategorise: map must be id to name")
    if op["op"] == "move_clip" and op["split"] not in SPLITS:
        raise OpError("move_clip: unknown split")
    if op["op"] == "shift_kinematics" and abs(op["us"]) > 3_600_000_000:
        raise OpError("shift_kinematics: more than an hour")
    if op.get("last", 0) < op.get("first", 0):
        raise OpError(f"{op['op']}: the last frame is before the first")
    return dict(op)


def _layer(ds: Dataset, op: dict[str, Any], key: str = "annotator") -> Layer:
    layer = ds.layers.get((op["clip"], op[key]))
    if layer is None:
        raise OpError(f"{op['op']}: no annotations by {op[key]} for {op['clip']}")
    return layer


def _track(layer: Layer, tid: str, op: dict[str, Any]) -> Track:
    t = layer.track(tid)
    if t is None:
        raise OpError(f"{op['op']}: the track no longer exists")
    return t


def _types(s: Shape) -> tuple[tuple[str, str], ...]:
    """What goes with a record's attributes when they are copied: which of them are numbers. Ids and the rest of what
    the source said belong to that one record."""
    return tuple((k, v) for k, v in s.extra if k.startswith("json:"))


def _set_box(ds: Dataset, op: dict[str, Any]) -> None:
    t = _track(_layer(ds, op), op["track"], op)
    clip, frame, box = ds.clips[op["clip"]], op["frame"], Box(*op["box"])
    if frame not in clip.time_of():
        raise OpError("set_box: the clip has no such frame")
    if box.clipped(clip.width, clip.height) != box:
        raise OpError("set_box: the box leaves the picture")
    for i, s in enumerate(t.shapes):
        if s.frame == frame and not s.outside:
            t.shapes[i] = with_box(s, box)
            return
    near = min((s for s in t.shapes if not s.outside), key=lambda s: abs(s.frame - frame), default=None)
    made = Shape(frame, box, attrs=near.attrs, extra=_types(near)) if near is not None else Shape(frame, box)
    t.shapes = [s for s in t.shapes if not (s.outside and s.frame == frame)] + [made]


def _delete_shape(ds: Dataset, op: dict[str, Any]) -> None:
    layer = _layer(ds, op)
    t = _track(layer, op["track"], op)
    keep = [s for s in t.shapes if s.frame != op["frame"] or s.outside]
    if len(keep) == len(t.shapes):
        raise OpError("delete_shape: there is no record in that frame")
    t.shapes = keep
    if not any(not s.outside for s in t.shapes):
        layer.tracks.remove(t)


def _delete_extra(ds: Dataset, op: dict[str, Any]) -> None:
    t = _track(_layer(ds, op), op["track"], op)
    same = [s for s in t.shapes if s.frame == op["frame"] and not s.outside]
    if len(same) < 2:
        raise OpError("delete_extra: the frame has one record")
    # keep the record closest to the line through the neighbours, or the first when there are none
    before = [s for s in t.visible() if s.frame < op["frame"]][-1:]
    after = [s for s in t.visible() if s.frame > op["frame"]][:1]
    best = same[0]
    if before and after:
        mx = (before[0].box.cx2 + after[0].box.cx2) / 2
        my = (before[0].box.cy2 + after[0].box.cy2) / 2
        best = min(same, key=lambda s: (s.box.cx2 - mx) ** 2 + (s.box.cy2 - my) ** 2)
    t.shapes = [s for s in t.shapes if s not in same] + [best]


def _swap(ds: Dataset, op: dict[str, Any]) -> None:
    layer = _layer(ds, op)
    a, b = _track(layer, op["a"], op), _track(layer, op["b"], op)
    if a is b:
        raise OpError("swap: needs two tracks")

    def inside(s: Shape) -> bool:
        return bool(op["first"] <= s.frame <= op["last"])

    pa, pb = [s for s in a.shapes if inside(s)], [s for s in b.shapes if inside(s)]
    a.shapes = [s for s in a.shapes if not inside(s)] + pb
    b.shapes = [s for s in b.shapes if not inside(s)] + pa


def _join(ds: Dataset, op: dict[str, Any]) -> None:
    layer = _layer(ds, op)
    a, b = _track(layer, op["into"], op), _track(layer, op["from"], op)
    if a is b or a.label != b.label:
        raise OpError("join: needs two tracks of one label")
    taken = {s.frame for s in a.shapes if not s.outside}
    more = [s for s in b.shapes if s.outside or s.frame not in taken]
    frames = {s.frame for s in more if not s.outside}
    a.shapes = [s for s in a.shapes if not (s.outside and s.frame in frames)] + more
    layer.tracks.remove(b)


def _relabel(ds: Dataset, op: dict[str, Any]) -> None:
    layer = _layer(ds, op)
    if op["label"] not in ds.schema:
        raise OpError(f"relabel: '{op['label']}' is not in the schema")
    t = _track(layer, op["track"], op)
    old = t.label
    t.label = op["label"]
    layer.declared.setdefault(t.label, list(layer.declared.get(old, [])))
    if old not in ds.schema and not any(u.label == old for u in layer.tracks):
        layer.declared.pop(old, None)


def _recategorise(ds: Dataset, op: dict[str, Any]) -> None:
    """The whole numbering at once: two ids of one name, or a name without an id, could not be written."""
    layer = _layer(ds, op)
    made: dict[str, str] = op["map"]
    known = set(layer.categories.values()) | {t.label for t in layer.tracks}
    if not layer.categories or not all(i.isascii() and i.isdigit() and len(i) < 10 and i == str(int(i)) for i in made):
        raise OpError("recategorise: category ids are whole numbers")
    if not set(made.values()) <= known | set(ds.schema) or not known <= set(made.values()):
        raise OpError("recategorise: unknown category, or one that would have no id")
    if len(set(made.values())) != len(made):
        raise OpError("recategorise: one name has two ids")
    if layer.format == "mot" and {int(i) for i in made} != set(range(1, len(made) + 1)):
        raise OpError("recategorise: MOT labels are counted from 1 without holes")
    layer.categories = dict(made)
    layer.declared |= {n: [] for n in made.values() if n not in layer.declared}


def _drop_mask(ds: Dataset, op: dict[str, Any]) -> None:
    t = _track(_layer(ds, op), op["track"], op)
    hit = False
    for i, s in enumerate(t.shapes):
        if s.frame == op["frame"] and (s.polys or s.rle is not None or s.note):
            t.shapes[i] = replace(s, polys=(), rle=None, area=None, note="")
            hit = True
    if not hit:
        raise OpError("drop_mask: there is no mask in that frame")


def _copy_shapes(ds: Dataset, op: dict[str, Any]) -> None:
    src = _track(_layer(ds, op, "from"), op["from_track"], op)
    dst = _track(_layer(ds, op), op["track"], op)
    part = [s for s in src.visible() if op["first"] <= s.frame <= op["last"]]
    if not part:
        raise OpError("copy_shapes: nothing to copy")
    like = next(iter(dst.shapes), None)
    attrs, extra = (like.attrs, _types(like)) if like is not None else ((), ())
    keep = [s for s in dst.shapes if not op["first"] <= s.frame <= op["last"]]
    dst.shapes = keep + [with_box(replace(s, attrs=attrs, extra=extra), s.box) for s in part]


def _shift(ds: Dataset, op: dict[str, Any]) -> None:
    if op["clip"] not in ds.kinematics:
        raise OpError("shift_kinematics: the clip has no kinematics")
    ds.kin_shift[op["clip"]] = ds.kin_shift.get(op["clip"], 0) + op["us"]


def _move_clip(ds: Dataset, op: dict[str, Any]) -> None:
    c = ds.clips[op["clip"]]
    # a recording is moved as a whole, or the leak would only change places
    for k, other in ds.clips.items():
        if other.recording == c.recording:
            ds.clips[k] = replace(other, split=op["split"])


APPLY: dict[str, Callable[[Dataset, dict[str, Any]], None]] = {
    "set_box": _set_box,
    "delete_shape": _delete_shape,
    "delete_extra": _delete_extra,
    "swap": _swap,
    "join": _join,
    "relabel": _relabel,
    "recategorise": _recategorise,
    "drop_mask": _drop_mask,
    "copy_shapes": _copy_shapes,
    "shift_kinematics": _shift,
    "move_clip": _move_clip,
}


# Every operation was made looking at the data as it was. So records are corrected first, under the ids they had,
# and only then do ids, labels, clocks and splits change: a box set on track A before A and B are exchanged would
# otherwise land on B's object.
PHASE = {
    "drop_mask": 0,
    "delete_extra": 1,
    "delete_shape": 1,
    "set_box": 1,
    "copy_shapes": 2,
    "recategorise": 3,
    "relabel": 3,
    "swap": 4,
    "join": 5,
    "shift_kinematics": 6,
    "move_clip": 6,
}
Cell = tuple[str, ...]


def claims(ds: Dataset, op: dict[str, Any]) -> list[tuple[Cell, str]]:
    """What an operation lays claim to, and what it wants there. Two that want different things of one place do
    not go together, whatever the order."""
    k, want = op["op"], canonical_json(op).decode()
    clip = op["clip"]
    if k in ("set_box", "delete_shape", "delete_extra"):
        return [(("cell", clip, op["annotator"], op["track"], str(op["frame"])), want)]
    if k == "drop_mask":
        return []  # removing a broken mask goes with anything
    if k == "copy_shapes":
        frames = [n for n, _ in ds.clips[clip].frames if op["first"] <= n <= op["last"]]
        return [(("cell", clip, op["annotator"], op["track"], str(f)), want) for f in frames]
    if k in ("swap", "join", "relabel"):
        ids = {"swap": ("a", "b"), "join": ("into", "from"), "relabel": ("track",)}[k]
        return [(("track", clip, op["annotator"], op[i]), want) for i in ids]
    if k == "recategorise":
        return [(("categories", clip, op["annotator"]), want)]
    if k == "shift_kinematics":
        return [(("clock", clip), want)]
    return [(("split", ds.clips[clip].recording), op["split"])]


def conflict(ds: Dataset, taken: dict[Cell, str], ops: list[dict[str, Any]]) -> str:
    """Why these operations do not go with those already taken, or ''. Takes their place when they do."""
    mine: dict[Cell, str] = {}
    for op in ops:
        if check(op)["clip"] not in ds.clips:
            return f"there is no clip {op['clip'][:64]}"
        for cell, want in claims(ds, check(op)):
            if taken.get(cell, mine.get(cell, want)) != want:
                return f"another accepted change wants something else of the same {'track' if cell[0] == 'cell' else cell[0]}"
            mine[cell] = want
    taken |= mine
    return ""


def apply(ds: Dataset, ops: list[dict[str, Any]]) -> Dataset:
    """A new dataset; the old one is untouched. The first operation that does not fit stops everything. Operations
    may come in any order and all refer to `ds`."""
    out = ds.copy()
    for op in sorted((check(o) for o in ops), key=lambda o: PHASE[o["op"]]):
        if op["clip"] not in out.clips:
            raise OpError(f"{op['op']}: no clip {op['clip']}")
        APPLY[op["op"]](out, op)
    out.layers = {k: v.normalised() for k, v in out.layers.items()}
    return out
