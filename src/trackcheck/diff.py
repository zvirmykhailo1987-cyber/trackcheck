# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""What changed between two versions, by stable identifiers rather than by lines of a file."""

from __future__ import annotations

from typing import Any

from trackcheck.dataset import Dataset
from trackcheck.model import Layer, Shape, Track, canonical_json, iou


def _shapes(t: Track) -> dict[tuple[int, bool], list[Shape]]:
    out: dict[tuple[int, bool], list[Shape]] = {}
    for s in t.shapes:
        out.setdefault((s.frame, s.outside), []).append(s)
    return out


def _track(a: Track, b: Track) -> dict[str, Any] | None:
    sa, sb = _shapes(a), _shapes(b)
    added = sorted(k[0] for k in set(sb) - set(sa))
    removed = sorted(k[0] for k in set(sa) - set(sb))
    moved, masks, other = [], [], []
    for k in sorted(set(sa) & set(sb)):
        x, y = sa[k], sb[k]
        if [canonical_json(s.as_dict()) for s in x] == [canonical_json(s.as_dict()) for s in y]:
            continue
        if len(x) != len(y):
            (removed if len(x) > len(y) else added).append(k[0])
        elif x[0].box != y[0].box:
            moved.append({"frame": k[0], "iou": round(iou(x[0].box, y[0].box) * 1000)})
        elif x[0].polys != y[0].polys or x[0].rle != y[0].rle:
            masks.append(k[0])
        else:
            other.append(k[0])
    if not (added or removed or moved or masks or other or a.label != b.label):
        return None
    return {
        "track": a.id,
        "src_id": a.src_id,
        "label": [a.label, b.label],
        "added": sorted(added),
        "removed": sorted(removed),
        "moved": moved,
        "masks": masks,
        "other": other,
    }


def _layer(a: Layer, b: Layer) -> dict[str, Any] | None:
    ta, tb = {t.id: t for t in a.tracks}, {t.id: t for t in b.tracks}
    changed = [c for k in sorted(set(ta) & set(tb)) if (c := _track(ta[k], tb[k]))]
    new = [{"track": k, "src_id": tb[k].src_id, "label": tb[k].label, "shapes": len(tb[k].shapes)} for k in sorted(set(tb) - set(ta))]
    gone = [{"track": k, "src_id": ta[k].src_id, "label": ta[k].label, "shapes": len(ta[k].shapes)} for k in sorted(set(ta) - set(tb))]
    cats = {k: [a.categories.get(k), b.categories.get(k)] for k in sorted(set(a.categories) | set(b.categories))}
    cats = {k: v for k, v in cats.items() if v[0] != v[1]}
    if not (changed or new or gone or cats):
        return None
    return {"clip": a.clip, "annotator": a.annotator, "tracks": changed, "new": new, "gone": gone, "categories": cats}


def diff(a: Dataset, b: Dataset) -> dict[str, Any]:
    layers = []
    for k in sorted(set(a.layers) & set(b.layers)):
        if d := _layer(a.layers[k], b.layers[k]):
            layers.append(d)
    clips = []
    for c in sorted(set(a.clips) & set(b.clips)):
        x, y = a.clips[c], b.clips[c]
        what = {f: [getattr(x, f), getattr(y, f)] for f in ("recording", "split", "media", "frames") if getattr(x, f) != getattr(y, f)}
        if "frames" in what:
            what["frames"] = [len(x.frames), len(y.frames)]
        sx, sy = a.kin_shift.get(c, 0), b.kin_shift.get(c, 0)
        if sx != sy:
            what["kinematics_shift_us"] = [sx, sy]
        if what:
            clips.append({"clip": c, "changed": what})
    out = {
        "layers": layers,
        "layers_added": [list(k) for k in sorted(set(b.layers) - set(a.layers))],
        "layers_removed": [list(k) for k in sorted(set(a.layers) - set(b.layers))],
        "clips": clips,
        "clips_added": sorted(set(b.clips) - set(a.clips)),
        "clips_removed": sorted(set(a.clips) - set(b.clips)),
        "schema_changed": a.schema != b.schema,
    }
    out["summary"] = {
        "boxes_moved": sum(len(t["moved"]) for la in layers for t in la["tracks"]),
        "shapes_added": sum(len(t["added"]) for la in layers for t in la["tracks"]) + sum(n["shapes"] for la in layers for n in la["new"]),
        "shapes_removed": sum(len(t["removed"]) for la in layers for t in la["tracks"])
        + sum(n["shapes"] for la in layers for n in la["gone"]),
        "masks_changed": sum(len(t["masks"]) for la in layers for t in la["tracks"]),
        "labels_changed": sum(t["label"][0] != t["label"][1] for la in layers for t in la["tracks"]),
        "tracks_added": sum(len(la["new"]) for la in layers),
        "tracks_removed": sum(len(la["gone"]) for la in layers),
        "clips_changed": len(clips),
    }
    return out
