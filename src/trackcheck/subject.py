# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""What a decision was about, as a hash.

A finding's id says which clip, tracks and frames it names, not what was there. After another import the same id
may stand for other data, and a decision about the old data must not be taken for one about the new. So every
finding is bound to the records it is about: the shapes of its tracks in and around its frames, and for findings
about a whole clip or layer the rows those rest on.
"""

from __future__ import annotations

from typing import Any

from trackcheck.dataset import Dataset
from trackcheck.model import Finding, Layer, canonical_json, sha

AROUND = 3  # frames on each side


def _track(layer: Layer, tid: str, first: int, last: int) -> Any:
    t = layer.track(tid)
    if t is None:
        return None
    part = [s.as_dict() for s in t.shapes if first < 0 or first - AROUND <= s.frame <= last + AROUND]
    return [t.label, t.src_id, part]


def _clip(ds: Dataset, cid: str) -> Any:
    c = ds.clips.get(cid)
    if c is None:
        return None
    frames = sha(canonical_json([list(f) for f in c.frames]))
    return [c.id, c.recording, c.split, c.width, c.height, frames, ds.media_hash(cid), ds.kin_shift.get(cid, 0)]


def subject(ds: Dataset, f: Finding) -> str:
    """The finding and the data it rests on."""
    d = f.as_dict()
    parts: list[Any] = [d["kind"], d["clip"], d["annotator"], d["tracks"], d["first"], d["last"], d["key"], d["message"]]
    parts.append([dict(o) for o in f.fix])
    layers = [la for la in ds.layers_of(f.clip) if not f.annotator or f.kind == "disagreement" or la.annotator == f.annotator]
    if f.kind in ("leakage", "missing_frame", "clock_offset"):
        parts.append(_clip(ds, f.clip))
    if f.kind == "leakage":
        parts.append(_clip(ds, f.key))
    elif f.kind == "clock_offset":
        rows = [[s.t_us, s.arm, s.x_um, s.y_um] for s in ds.kinematics.get(f.clip, [])]
        labels = set(ds.clips[f.clip].arms.values())
        parts.append(sha(canonical_json(rows)))
        parts.append([_track(la, t.id, -1, -1) for la in layers for t in la.tracks if t.label in labels])
    elif f.tracks:
        for la in layers:
            parts.append([_track(la, t, f.first, f.last) for t in f.tracks])
    elif f.kind == "schema_drift":
        parts.append([[la.annotator, la.categories, [[t.id, t.label] for t in la.tracks]] for la in layers])
    elif f.annotator:
        parts.append([[la.annotator, [_track(la, t.id, max(0, f.first), f.last) for t in la.tracks]] for la in layers])
    return sha(canonical_json(parts))


def touched(ds: Dataset, ops: list[dict[str, Any]]) -> str:
    """The data a correction changes or copies, as it is now."""
    parts: list[Any] = []
    for o in ops:
        for who, keys in (("annotator", ("track", "a", "b", "into")), ("from", ("from_track",))):
            layer = ds.layers.get((o["clip"], o[who])) if who in o and (who != "from" or o["op"] == "copy_shapes") else None
            if layer is None:
                continue
            first, last = o.get("first", o.get("frame", -1)), o.get("last", o.get("frame", -1))
            parts += [_track(layer, o[k], first, last) for k in keys if k in o]
            if o["op"] == "join":
                parts.append(_track(layer, o["from"], -1, -1))
            if o["op"] == "recategorise":
                parts.append(dict(layer.categories))
        if o["op"] in ("shift_kinematics", "move_clip"):
            parts.append(_clip(ds, o["clip"]))
    return sha(canonical_json([ops, parts]))
