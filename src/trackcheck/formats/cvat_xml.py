# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""CVAT for video 1.1: https://docs.cvat.ai/docs/dataset_management/formats/format-cvat/

Boxes, polygons and masks are read. Any other shape (polyline, points, skeleton, cuboid, ellipse) and a
rotated box is refused by name, because checking only part of a file would look like a clean file.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any
from xml.sax.saxutils import escape, quoteattr  # nosec B406 - escaping on output only

import defusedxml.ElementTree as ET
from defusedxml.common import DefusedXmlException

from trackcheck.formats import MAX_FILE, MAX_FRAME, MAX_RECORDS, Lost, Problems, Read, Unwritable, whole_ids
from trackcheck.formats.rle import cropped, fill, polygon_bounds
from trackcheck.model import COORD_LIMIT, SECOND_LABEL, UNIT, Box, FormatError, Layer, Rle, Shape, Track, bad_text, to_units, track_id

SHAPES = ("box", "polygon", "mask")
COMMON = {"frame", "outside", "occluded", "keyframe"}
OWN = {
    "box": COMMON | {"xtl", "ytl", "xbr", "ybr", "rotation"},
    "polygon": COMMON | {"points"},
    "mask": COMMON | {"rle", "left", "top", "width", "height"},
}


def _plain(el: Any) -> None:
    """Names of another namespace would have to be written back with it; CVAT has none."""
    for k in el.attrib:
        if k.startswith("{"):
            raise ValueError(f"the XML attribute {k[:60]!r} is of another namespace")


def _int(value: str | None, name: str) -> int:
    if value is None:
        raise ValueError(f"{name} is missing")
    text = value.strip(" ")
    body = text[1:] if text[:1] == "-" else text
    if not (body.isascii() and body.isdigit()) or len(body) > 11:
        raise ValueError(f"{name} is not an integer: {text[:20]!r}")
    return int(text)


def _bool(value: str | None, name: str, default: bool) -> bool:
    if value is None:
        return default
    if value not in ("0", "1"):
        raise ValueError(f"{name} must be 0 or 1, not {value[:20]!r}")
    return value == "1"


def _coord(value: str | None, name: str) -> int:
    if value is None:
        raise ValueError(f"{name} is missing")
    v = to_units(value)
    if abs(v) > COORD_LIMIT:
        raise ValueError(f"{name} is out of range")
    return v


def _points(value: str | None) -> tuple[int, ...]:
    if not value:
        raise ValueError("points are missing")
    out: list[int] = []
    for pair in value.split(";"):
        x, sep, y = pair.partition(",")
        if not sep:
            raise ValueError(f"a point is not 'x,y': {pair[:30]!r}")
        out += [_coord(x, "x"), _coord(y, "y")]
    return tuple(out)


def _shape(el: Any) -> Shape:
    frame = _int(el.get("frame"), "frame")
    if not 0 <= frame <= MAX_FRAME:
        raise ValueError(f"frame {frame} is not between 0 and {MAX_FRAME}")
    extra = tuple(sorted((k, v) for k, v in el.attrib.items() if k not in OWN[el.tag]))
    outside = _bool(el.get("outside"), "outside", False)
    occluded = _bool(el.get("occluded"), "occluded", False)
    keyframe = _bool(el.get("keyframe"), "keyframe", True)
    attrs: dict[str, str] = {}
    _plain(el)
    for a in el:
        if a.tag != "attribute":
            raise ValueError(f"unexpected <{str(a.tag)[:30]}> inside <{el.tag}>")
        if why := bad_text(a.get("name") or ""):
            raise ValueError(f"an attribute name {why}")
        if len(a) or a.get("name") in attrs:
            raise ValueError(f"the attribute {a.get('name')[:40]!r} is there twice or holds elements")
        attrs[a.get("name")] = (a.text or "").strip()
    if el.get("rotation") is not None and to_units(el.get("rotation")) != 0:
        raise ValueError("rotated boxes are not supported")
    if el.tag == "box":
        x1, y1, x2, y2 = (_coord(el.get(k), k) for k in ("xtl", "ytl", "xbr", "ybr"))
        return Shape(frame, Box(x1, y1, x2, y2), outside, occluded, keyframe, attrs=tuple(attrs.items()), extra=extra)
    if el.tag == "polygon":
        pts = _points(el.get("points"))
        return Shape(frame, polygon_bounds((pts,)), outside, occluded, keyframe, polys=(pts,), attrs=tuple(attrs.items()), extra=extra)
    left, top, w, h = (_int(el.get(k), k) for k in ("left", "top", "width", "height"))
    if max(abs(left), abs(top), abs(w), abs(h)) * UNIT > COORD_LIMIT:
        raise ValueError("the mask rectangle is out of range")
    counts = tuple(_int(c, "rle") for c in (el.get("rle") or "").split(",") if c.strip())
    if not counts:
        raise ValueError("rle is missing")
    box = Box(left * UNIT, top * UNIT, (left + w) * UNIT, (top + h) * UNIT)
    return Shape(frame, box, outside, occluded, keyframe, rle=Rle(h, w, counts, "row", left, top), attrs=tuple(attrs.items()), extra=extra)


def read(data: bytes, clip: str, annotator: str, path: str = "annotations.xml") -> Read:
    if len(data) > MAX_FILE:
        raise FormatError(path, [f"the file is larger than {MAX_FILE // 2**20} MB"])
    try:
        root = ET.fromstring(data, forbid_dtd=True)
    except DefusedXmlException as exc:
        raise FormatError(path, [f"the XML uses a DTD or an entity, which is refused ({type(exc).__name__})"]) from exc
    except (ET.ParseError, ValueError, LookupError) as exc:
        raise FormatError(path, [f"not well-formed XML: {str(exc)[:120]}"]) from exc
    bad = Problems()
    warn: set[str] = set()
    if root.tag != "annotations":
        raise FormatError(path, [f"the root element is <{str(root.tag)[:40]}>, expected <annotations>"])
    version = (root.findtext("version") or "").strip()
    if version != "1.1":
        bad.add(f"version is {version[:20]!r}, expected '1.1'")
    if root.find("image") is not None:
        bad.add("this is 'CVAT for images'; export the task as 'CVAT for video 1.1'")
    task = root.find("meta/task")
    if task is None:  # a job export carries <job> with the same layout inside
        task = root.find("meta/job")
    declared: dict[str, list[str]] = {}
    size: int | None = None
    if task is None:
        bad.add("meta/task is missing")
    else:
        for lab in task.findall("labels/label"):
            name = (lab.findtext("name") or "").strip()
            if why := bad_text(name):
                bad.add(f"a label name {why}")
                continue
            if name in declared:
                bad.add(f"the label {name[:40]!r} is declared twice")
                continue
            declared[name] = [(a.findtext("name") or "").strip() for a in lab.findall("attributes/attribute")]
        raw = task.findtext("size")
        if raw is not None:
            try:
                size = _int(raw, "meta/task/size")
            except ValueError as exc:
                bad.add(str(exc))
    tracks: list[Track] = []
    seen: set[str] = set()
    mixed: list[str] = []  # tracks whose shapes are not all of one type
    records = 0
    for i, el in enumerate(root):
        if el.tag in ("version", "meta", "image"):
            continue
        if el.tag != "track":
            bad.add(f"unexpected <{str(el.tag)[:40]}> under <annotations>")
            continue
        src, label = el.get("id"), el.get("label")
        kept = tuple(sorted((k, v) for k, v in el.attrib.items() if k not in ("id", "label")))
        warn |= {f"tracks: {k[:40]!r} is kept but not used" for k in set(el.attrib) - {"id", "label", "source", "group_id"}}
        where = f"track id={src!r}"
        if src is None or not (src.isascii() and src.isdigit()) or len(src) > 18:
            bad.add(f"element {i}: a track id must be a whole number")
            continue
        if label is None or bad_text(label):
            bad.add(f"{where}: the label {'is missing' if label is None else bad_text(label)}")
            continue
        src = str(int(src))  # 01 and 1 are the same whole number
        if src in seen:
            bad.add(f"{where} appears twice")
            continue
        seen.add(src)
        try:
            _plain(el)
        except ValueError as exc:
            bad.add(f"{where}: {exc}")
            continue
        tr = Track(track_id(clip, annotator, src), src, label, [], kept)
        for j, sh in enumerate(el):
            place = f"{where} {str(sh.tag)[:30]}[{j}]"
            if sh.tag not in SHAPES:
                bad.add(f"{place}: shape type <{str(sh.tag)[:30]}> is not supported")
                continue
            records += 1
            if records > MAX_RECORDS:
                raise FormatError(path, [f"more than {MAX_RECORDS} shapes"])
            try:
                made = replace(_shape(sh), src=place)
                tr.shapes.append(made)
                warn |= {f"{sh.tag}: {k[:40]!r} is kept but not used" for k, _ in made.extra if k not in ("z_order", "source")}
            except ValueError as exc:
                bad.add(f"{place}: {exc}")
        if not len(el):
            bad.add(f"{where} has no shapes")
        if len({sh.tag for sh in el}) > 1:
            mixed.append(src)
        tracks.append(tr)
    if mixed:
        warn.add(
            f"{len(mixed)} track(s) change shape type mid-track (first: id={mixed[0]}); "
            "CVAT 2.83 imports such a track, then cannot export the task"
        )
    if bad:
        raise FormatError(path, bad)
    return Read(Layer(clip, annotator, "cvat", tracks, declared, {}, size).normalised(), sorted(warn))


def _fmt(v: int) -> str:
    """Always two decimals, as CVAT writes them."""
    sign, v = ("-" if v < 0 else ""), abs(v)
    return f"{sign}{v // UNIT}.{v % UNIT:02d}"


def write(
    layer: Layer, width: int, height: int, name: str, size: int, schema: dict[str, Any] | None = None, lost: Lost | None = None
) -> bytes:
    """Deterministic: the same layer always gives the same bytes (no dump date)."""
    lost = Lost() if lost is None else lost
    native = layer.format == "cvat"
    labels = dict(layer.declared) if native else {**{t.label: [] for t in layer.tracks}, **layer.declared}
    out = ['<?xml version="1.0" encoding="utf-8"?>', "<annotations>", "  <version>1.1</version>", "  <meta>", "    <task>"]
    out += [
        f"      <name>{escape(_xml(name))}</name>",
        f"      <size>{size}</size>",
        "      <mode>interpolation</mode>",
        "      <labels>",
    ]
    for lab in sorted(labels):
        out += ["        <label>", f"          <name>{escape(_xml(lab))}</name>", "          <attributes>"]
        values = ((schema or {}).get(lab) or {}).get("attributes", {})
        for a in sorted(labels[lab]):
            out += ["            <attribute>", f"              <name>{escape(_xml(a))}</name>", "              <mutable>True</mutable>"]
            if values.get(a):
                out.append("              <input_type>select</input_type>")
                out.append(f"              <values>{escape(_xml(chr(10).join(values[a])))}</values>")
            out.append("            </attribute>")
        out += ["          </attributes>", "        </label>"]
    out += ["      </labels>", "      <original_size>", f"        <width>{width}</width>", f"        <height>{height}</height>"]
    out += ["      </original_size>", "    </task>", "  </meta>"]
    nums = whole_ids([t.src_id for t in layer.tracks], 0)
    for t in layer.tracks:
        num = nums[t.src_id]
        if str(num) != t.src_id:
            lost[f"track id {t.src_id!r} is written as {num}"] += 1
        kept = dict(t.extra) if native else {}
        for k, _ in t.extra:
            if not native:
                lost[f"the {k} of a track"] += 1
        if not native:
            kept["source"] = "manual"
        out.append(f'  <track id="{num}" label={_quoted(t.label)}' + "".join(f" {k}={_quoted(v)}" for k, v in sorted(kept.items())) + ">")
        for s in t.shapes:
            tail = f'outside="{int(s.outside)}" occluded="{int(s.occluded)}" keyframe="{int(s.keyframe)}"'
            tag, body = _geometry(s, width, height, lost, native)
            for k, v in s.extra:
                if native and k not in OWN[tag]:
                    tail += f" {k}={_quoted(v)}"
                elif not native:
                    lost["a second label of one object" if k == SECOND_LABEL else f"the {k} of a record"] += 1
            if s.area is not None:
                lost["the declared area of a mask"] += 1
            attrs = sorted(s.attrs)
            if attrs:
                out.append(f'    <{tag} frame="{s.frame}" {body} {tail}>')
                for k, v in attrs:
                    if v != v.strip():
                        lost["spaces around an attribute value"] += 1
                    out.append(f"      <attribute name={_quoted(k)}>{escape(_xml(v))}</attribute>")
                out.append(f"    </{tag}>")
            else:
                out.append(f'    <{tag} frame="{s.frame}" {body} {tail}/>')
        out.append("  </track>")
    out.append("</annotations>")
    return ("\n".join(out) + "\n").encode("utf-8")


def _xml(v: str) -> str:
    """Text XML 1.0 can hold, or Unwritable."""
    for c in v:
        if not (c in "\t\n\r" or " " <= c <= "\ud7ff" or "\ue000" <= c <= "\ufffd" or c >= "\U00010000"):
            raise Unwritable(f"the text {v[:40]!r} has a character XML cannot hold")
    return v


def _quoted(v: str) -> str:
    return quoteattr(_xml(v), {"\n": "&#10;", "\t": "&#9;", "\r": "&#13;"})


def _geometry(s: Shape, width: int, height: int, lost: Lost, native: bool) -> tuple[str, str]:
    b = s.box
    box = "box", f'xtl="{_fmt(b.x1)}" ytl="{_fmt(b.y1)}" xbr="{_fmt(b.x2)}" ybr="{_fmt(b.y2)}"'
    rle = s.rle
    if rle is not None and rle.order == "col":
        rle = cropped(rle)
        if rle is None:
            lost["masks that cannot be decoded (the box is kept)"] += 1
            return box
    broken = any(len(p) % 2 or len(p) < (2 if native else 6) for p in s.polys)  # what CVAT itself wrote goes back as it was
    if rle is None and s.polys and (len(s.polys) > 1 or broken):
        if broken:
            lost["polygons that are not polygons (the box is kept)"] += 1
            return box
        rle = fill(s.polys, width, height)
        if rle is None:
            lost["polygons outside the picture (the box is kept)"] += 1
            return box
        lost["objects of several polygons, written as one mask"] += 1
    if rle is not None:
        runs = ", ".join(str(c) for c in rle.counts)
        place = Box(rle.left * UNIT, rle.top * UNIT, (rle.left + rle.w) * UNIT, (rle.top + rle.h) * UNIT)
        if place != b:
            lost["boxes that differ from their mask (a CVAT mask has no box of its own)"] += 1
        return "mask", f'rle="{runs}" left="{rle.left}" top="{rle.top}" width="{rle.w}" height="{rle.h}"'
    if s.polys:
        p = s.polys[0]
        if polygon_bounds(s.polys) != b:
            lost["boxes that differ from their polygon (a CVAT polygon has no box of its own)"] += 1
        return "polygon", 'points="' + ";".join(f"{_fmt(x)},{_fmt(y)}" for x, y in zip(p[0::2], p[1::2], strict=True)) + '"'
    return box
