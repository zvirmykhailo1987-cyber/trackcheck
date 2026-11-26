# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""COCO detection/segmentation JSON: https://cocodataset.org/#format-data

COCO knows images, not videos. Two extensions are read: ``track_id`` on an annotation (the id of the
object over time) and the frame number, taken from ``frame_index`` on the image or from the digits that
end its file name (``frame_000123.png``). Without ``track_id`` every annotation is its own track, so the
identity checks have nothing to say and the reader warns about it.
"""

from __future__ import annotations

import json
import re
from typing import Any

from trackcheck.formats import MAX_FILE, MAX_FRAME, MAX_RECORDS, Lost, Problems, Read
from trackcheck.formats.rle import pack, to_picture, unpack
from trackcheck.model import (
    COORD_LIMIT,
    SECOND_LABEL,
    UNIT,
    Box,
    FormatError,
    Layer,
    Rle,
    Shape,
    Track,
    bad_text,
    from_units,
    load_json,
    second_label,
    to_units,
    track_id,
)

DIGITS = re.compile(r"(?<![0-9])([0-9]{1,9})\.[A-Za-z0-9]{1,5}\Z")
WHOLE = re.compile(r"-?[0-9]{1,18}")
KNOWN_ANN = {"id", "image_id", "category_id", "segmentation", "area", "bbox", "iscrowd", "track_id", "attributes", "score"}
KNOWN_IMG = {
    "id",
    "width",
    "height",
    "file_name",
    "license",
    "flickr_url",
    "coco_url",
    "date_captured",
    "frame_index",
    "video_id",
}


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _num(v: Any, name: str, limit: int = COORD_LIMIT) -> int:
    if isinstance(v, bool) or not isinstance(v, int | float):
        raise ValueError(f"{name} is not a number")
    u = to_units(v)
    if abs(u) > limit:
        raise ValueError(f"{name} is out of range")
    return u


def _segmentation(seg: Any) -> dict[str, Any]:
    if isinstance(seg, list):
        polys = []
        for p in seg:
            if not isinstance(p, list) or not p:
                raise ValueError("segmentation: a polygon must be a non-empty list of numbers")
            polys.append(tuple(_num(v, "segmentation") for v in p))
        return {"polys": tuple(polys)}
    if isinstance(seg, dict):
        size = seg.get("size")
        if not isinstance(size, list) or len(size) != 2 or not all(_is_int(v) and 0 < v <= 100_000 for v in size):
            raise ValueError("segmentation: RLE size must be [height, width]")
        counts = seg.get("counts")
        note = ""
        if isinstance(counts, str):
            try:
                runs = unpack(counts)
            except ValueError as exc:
                runs, note = [], f"packed run lengths cannot be read: {exc}"
        elif isinstance(counts, list) and all(_is_int(c) and abs(c) < 2**40 for c in counts):
            runs = counts
        else:
            raise ValueError("segmentation: RLE counts must be a string or a list of integers")
        return {"rle": Rle(size[0], size[1], tuple(runs), "col"), "note": note}
    raise ValueError("segmentation must be a list of polygons or an RLE object")


def _attributes(given: dict[str, Any]) -> tuple[tuple[tuple[str, str], ...], list[tuple[str, str]]]:
    """Attribute values as text, and for those that were a number or true/false, what they were."""
    attrs, kept = [], []
    for k, v in given.items():
        if why := bad_text(k):
            raise ValueError(f"an attribute name {why}")
        if k == "occluded":
            if not isinstance(v, bool):
                raise ValueError("the attribute occluded must be true or false")
            if not v:
                kept.append(("occluded", "false"))
            continue
        if isinstance(v, str):
            if v and (why := bad_text(v.replace("\n", " ").replace("\t", " "), 2000)):
                raise ValueError(f"the attribute {k[:40]!r} {why}")
            attrs.append((k, v))
        elif isinstance(v, bool | int | float):
            attrs.append((k, json.dumps(v)))
            kept.append((f"json:{k}", "1"))
        else:
            raise ValueError(f"the attribute {k[:40]!r} must be a text, a number or true/false")
    return tuple(sorted(attrs)), kept


def read(data: bytes, clip: str, annotator: str, path: str = "coco.json") -> Read:
    if len(data) > MAX_FILE:
        raise FormatError(path, [f"the file is larger than {MAX_FILE // 2**20} MB"])
    doc = load_json(data, path)
    if not isinstance(doc, dict):
        raise FormatError(path, ["the top level must be an object"])
    bad = Problems()
    warn: set[str] = set()
    for key in ("images", "annotations", "categories"):
        if not isinstance(doc.get(key), list):
            bad.add(f"'{key}' is missing or not a list")
    if bad:
        raise FormatError(path, bad)
    if len(doc["annotations"]) > MAX_RECORDS or len(doc["images"]) > MAX_RECORDS:
        raise FormatError(path, [f"more than {MAX_RECORDS} records"])
    cats: dict[int, str] = {}
    for i, c in enumerate(doc["categories"]):
        if not isinstance(c, dict) or not _is_int(c.get("id")) or not isinstance(c.get("name"), str) or not c["name"]:
            bad.add(f"categories[{i}]: needs an integer id and a name")
        elif c["id"] in cats:
            bad.add(f"categories[{i}]: id {c['id']} appears twice")
        elif why := bad_text(c["name"]):
            bad.add(f"categories[{i}]: the name {why}")
        elif c["name"] in cats.values():
            bad.add(f"categories[{i}]: the name {c['name'][:40]!r} appears twice")
        else:
            cats[c["id"]] = c["name"]
    frames: dict[int, int] = {}
    images: dict[int, tuple[int, str]] = {}
    used: set[int] = set()
    for i, im in enumerate(doc["images"]):
        if not isinstance(im, dict) or not all(_is_int(im.get(k)) for k in ("id", "width", "height")):
            bad.add(f"images[{i}]: needs integer id, width and height")
            continue
        warn |= {f"images: field {str(k)[:40]!r} is not used" for k in set(im) - KNOWN_IMG}
        n: Any = im.get("frame_index")
        if n is None:
            m = DIGITS.search(str(im.get("file_name", "")))
            n = int(m.group(1)) if m else None
        if not _is_int(n) or not 0 <= n <= MAX_FRAME:
            bad.add(f"images[{i}]: no frame number (frame_index, or digits at the end of file_name)")
        elif im["id"] in frames:
            bad.add(f"images[{i}]: id {im['id']} appears twice")
        elif n in used:
            bad.add(f"images[{i}]: frame {n} appears twice")
        else:
            used.add(n)
            frames[im["id"]] = n
            name = im.get("file_name", "")
            if not isinstance(name, str) or (name and bad_text(name, 500)):
                bad.add(f"images[{i}]: file_name must be a text without control characters")
                name = ""
            images[n] = (im["id"], name)
    tracks: dict[str, Track] = {}
    typed: dict[str, type] = {}  # track 1 and track "1" are two ids; they must not become one object
    ann_ids: set[int] = set()
    for i, a in enumerate(doc["annotations"]):
        where = f"annotations[{i}]"
        if not isinstance(a, dict):
            bad.add(f"{where}: not an object")
            continue
        warn |= {f"annotations: field {str(k)[:40]!r} is not used" for k in set(a) - KNOWN_ANN}
        if not all(_is_int(a.get(k)) for k in ("id", "image_id", "category_id")):
            bad.add(f"{where}: id, image_id and category_id must be integers")
            continue
        if a["image_id"] not in frames:
            bad.add(f"{where}: image_id {a['image_id']} is not in images")
            continue
        if a["category_id"] not in cats:
            bad.add(f"{where}: category_id {a['category_id']} is not in categories")
            continue
        if a["id"] in ann_ids:
            bad.add(f"{where}: annotation id {a['id']} appears twice")
            continue
        ann_ids.add(a["id"])
        tid = a.get("track_id")
        if tid is None:
            src_id = f"a{a['id']}"
            warn.add("annotations without track_id: identity over time cannot be checked")
        elif (_is_int(tid) and 0 <= tid < 10**18) or (isinstance(tid, str) and not bad_text(tid, 64)):
            src_id = str(tid)
            if typed.setdefault(src_id, type(tid)) is not type(tid):
                bad.add(f"{where}: track_id {src_id!r} is a number here and a text elsewhere")
                continue
        else:
            bad.add(f"{where}: track_id must be a whole number or a short string")
            continue
        try:
            bbox = a.get("bbox")
            if not isinstance(bbox, list) or len(bbox) != 4:
                raise ValueError("bbox must be [x, y, width, height]")
            x, y, w, h = (_num(v, "bbox") for v in bbox)
            seg = _segmentation(a["segmentation"]) if a.get("segmentation") else {}
            extra = a.get("attributes") or {}
            if not isinstance(extra, dict):
                raise ValueError("attributes must be an object")
            attrs, kept = _attributes(extra)
            kept += [("id", str(a["id"]))]
            for k in ("iscrowd", "score"):
                if a.get(k) is not None and not (k == "iscrowd" and _is_int(a[k]) and a[k] == 0):  # 0 is what absence means
                    _num(a[k], k)
                    kept.append((k, json.dumps(a[k])))
            area = None if a.get("area") is None or not seg else _num(a["area"], "area", 10**13)
        except ValueError as exc:
            bad.add(f"{where}: {exc}")
            continue
        label = cats[a["category_id"]]
        t = tracks.get(src_id)
        if t is None:
            made = (("track_id", "none" if tid is None else "text"),) if not _is_int(tid) else ()
            t = tracks[src_id] = Track(track_id(clip, annotator, src_id), src_id, label, [], made)
        elif t.label != label:  # one object with two labels: keep the first, remember the other for the detector
            kept.append((SECOND_LABEL, label))
        box = Box(x, y, x + w, y + h)
        t.shapes.append(
            Shape(
                frames[a["image_id"]],
                box,
                occluded=extra.get("occluded") is True,
                attrs=attrs,
                area=area,
                extra=tuple(sorted(kept)),
                src=where,
                **seg,
            )
        )
    if bad:
        raise FormatError(path, bad)
    layer = Layer(clip, annotator, "coco", list(tracks.values()), {n: [] for n in cats.values()}, {str(k): v for k, v in cats.items()})
    layer.declared_size, layer.images = len(frames), images
    return Read(layer.normalised(), sorted(warn))


def write(layer: Layer, width: int, height: int, frames: list[int], labels: list[str], lost: Lost | None = None) -> bytes:
    lost = Lost() if lost is None else lost
    native = layer.format == "coco"  # what another format's extras are called means nothing here
    cat = {n: int(i) for i, n in layer.categories.items() if i.lstrip("-").isdigit()}  # ids the source file used
    spoken = {v for t in layer.tracks for s in t.shapes if (v := second_label(s)) is not None}
    for n in sorted((set(labels) | spoken | {t.label for t in layer.tracks}) - set(cat)):
        cat[n] = max(0, *cat.values()) + 1 if cat else 1
    # a label of a frame the clip does not have is a finding, not something to drop
    labelled = {s.frame for t in layer.tracks for s in t.shapes if not s.outside}
    known = sorted({*frames, *layer.images, *labelled})
    image_ids = {f: i for f, (i, _) in layer.images.items()} or {f: f + 1 for f in known}
    names = {f: n for f, (_, n) in layer.images.items()}
    free = max((*image_ids.values(), *known), default=0) + 1
    for f in known:
        if f not in image_ids:
            image_ids[f], free = free, free + 1
    taken = {own for t in layer.tracks for s in t.shapes if native and (own := _own_id(s)) is not None}
    given: set[int] = set()
    next_id = 1
    anns: list[dict[str, Any]] = []
    for t in layer.tracks:
        made = dict(t.extra).get("track_id") if native else None
        for s in t.shapes:
            if s.outside:
                lost["records that say 'outside the view' (COCO has only what is there)"] += 1
                continue
            kept = dict(s.extra) if native else {}
            ann_id = _own_id(s) if native else None
            if ann_id is None or ann_id in given:
                while next_id in taken:
                    next_id += 1
                ann_id = next_id
                taken.add(ann_id)
            given.add(ann_id)
            b = s.box
            a: dict[str, Any] = {
                "id": ann_id,
                "image_id": image_ids[s.frame],
                "category_id": cat[second_label(s) or t.label],
                "bbox": [_out(v) for v in (b.x1, b.y1, b.w, b.h)],
                "iscrowd": json.loads(kept.get("iscrowd", "0")),
                "area": _out(s.area) if s.area is not None else float(from_units(b.area, UNIT * UNIT)),
                "segmentation": [],
            }
            if made != "none":
                plain = made != "text" and t.src_id.isascii() and t.src_id.isdigit() and t.src_id == str(int(t.src_id[:18]))
                a["track_id"] = int(t.src_id) if plain else t.src_id
            if "score" in kept:
                a["score"] = json.loads(kept["score"])
            if s.polys:
                a["segmentation"] = [[_out(v) for v in p] for p in s.polys]
            elif s.rle is not None and s.rle.order == "col":
                a["segmentation"] = {"size": [s.rle.h, s.rle.w], "counts": pack(s.rle.counts)}
            elif s.rle is not None:
                whole, cut = to_picture(s.rle, width, height)
                if whole is None:
                    lost["masks that cannot be decoded (the box is kept)"] += 1
                else:
                    a["segmentation"] = {"size": [height, width], "counts": pack(whole.counts)}
                    if cut:
                        lost["masks cut at the edge of the picture"] += 1
            extra: dict[str, Any] = {k: json.loads(v) if f"json:{k}" in kept else v for k, v in s.attrs if k != "occluded"}
            if any(k == "occluded" for k, _ in s.attrs):
                lost["the attribute 'occluded' (COCO files use that name for hidden objects)"] += 1
            if s.occluded:
                extra["occluded"] = True
            elif "occluded" in kept:
                extra["occluded"] = False
            for k, _ in s.extra:
                if not native and k != SECOND_LABEL:
                    lost[f"the {k} of a record"] += 1
            if not s.keyframe:
                lost["the mark of an interpolated record"] += 1
            if extra:
                a["attributes"] = extra
            anns.append(a)
        for k, _ in t.extra:
            if not native:
                lost[f"the {k} of a track"] += 1
    doc = {
        "info": {"description": f"{layer.clip} by {layer.annotator}", "version": "1.0"},
        "licenses": [],
        "images": [
            {"id": image_ids[f], "width": width, "height": height, "file_name": names.get(f) or f"frame_{f:06d}.png", "frame_index": f}
            for f in known
        ],
        "categories": [{"id": i, "name": n, "supercategory": ""} for n, i in cat.items()],
        "annotations": anns,
    }
    return (json.dumps(doc, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def _own_id(s: Shape) -> int | None:
    """The annotation id the source file gave this record."""
    return next((int(v) for k, v in s.extra if k == "id" and WHOLE.fullmatch(v) and not s.outside), None)


def _out(v: int) -> int | float:
    return v // UNIT if v % UNIT == 0 else float(from_units(v))
