# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""The canonical model every format is read into.

Two rules keep a dataset reproducible on any machine:

* **No floats are stored.** Coordinates are integers in hundredths of a pixel, time is integer
  microseconds, kinematic positions are integer micrometres. ``canonical_json`` refuses a float.
* **Identifiers are derived, never counted.** A track's id comes from its clip, its annotator and the id
  it had in the source file, so importing the same files twice, or in another order, gives the same ids.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, field, replace
from decimal import ROUND_HALF_EVEN, Decimal
from typing import Any

import numpy as np

UNIT = 100  # stored units per pixel
COORD_LIMIT = 100_000 * UNIT  # a coordinate beyond 100 000 px is a parsing accident, not an annotation
SPLITS = ("train", "val", "test")


class FormatError(ValueError):
    """A file that cannot be read as its declared format. Carries every problem found, with its place."""

    def __init__(self, path: str, problems: list[str]) -> None:
        self.path, self.problems = path, problems
        more = f" (+{len(problems) - 1} more)" if len(problems) > 1 else ""
        super().__init__(f"{path}: {problems[0]}{more}")


def canonical_json(value: Any) -> bytes:
    """The one way an object becomes bytes: sorted keys, no spaces, UTF-8, integers and strings only."""

    def check(v: Any, where: str) -> None:
        if isinstance(v, bool) or v is None or isinstance(v, int | str):
            return
        if isinstance(v, dict):
            for k, x in v.items():
                if not isinstance(k, str):
                    raise TypeError(f"non-string key at {where}")
                check(x, f"{where}.{k}")
            return
        if isinstance(v, list | tuple):
            for i, x in enumerate(v):
                check(x, f"{where}[{i}]")
            return
        raise TypeError(f"{type(v).__name__} is not allowed in canonical data ({where})")

    check(value, "$")
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def short_id(prefix: str, *parts: str) -> str:
    """A stable identifier from its parts. The separator cannot occur inside a part, so ("ab", "c") and
    ("a", "bc") never collide."""
    h = hashlib.sha256()
    for p in parts:
        raw = p.encode("utf-8")
        h.update(len(raw).to_bytes(4, "big") + raw)
    return f"{prefix}-{h.hexdigest()[:12]}"


NUMBER = re.compile(r"[+-]?(?:[0-9]{1,16}(?:\.[0-9]{0,30})?|\.[0-9]{1,30})(?:[eE][+-]?[0-9]{1,3})?")


MAX_DEPTH = 50


def load_json(data: bytes, path: str) -> Any:
    """JSON without the loose ends of the standard reader: a repeated key, NaN, a lone surrogate and a number of
    thousands of digits are refused, and so is a document nested too deep to read."""

    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in items:
            if k in out:
                raise ValueError(f"the key {k[:40]!r} appears twice in one object")
            out[k] = v
        return out

    def constant(name: str) -> Any:
        raise ValueError(f"{name} is not a JSON number")

    try:
        doc = json.loads(data.decode("utf-8-sig"), object_pairs_hook=pairs, parse_constant=constant)
        level = [doc]
        for depth in range(MAX_DEPTH + 1):  # how deep Python can read depends on the platform, so there is a limit of our own
            level = [v for x in level if isinstance(x, dict | list) for v in (x.values() if isinstance(x, dict) else x)]
            if not level:
                break
            if depth == MAX_DEPTH:
                raise ValueError(f"nested more than {MAX_DEPTH} deep")
        json.dumps(doc, ensure_ascii=False).encode("utf-8")  # a lone surrogate cannot be written back
    except (ValueError, RecursionError) as exc:
        raise FormatError(path, [f"not valid JSON: {ascii(str(exc))[1:121]}"]) from exc
    return doc


def bad_text(s: str, limit: int = 200) -> str:
    """Why a name cannot be kept in every format, or ''."""
    if not s:
        return "is empty"
    if len(s) > limit:
        return f"is longer than {limit} characters"
    if any(unicodedata.category(c) in ("Cc", "Cs", "Zl", "Zp") or c in "￾￿" for c in s):
        return "has a control character"
    return ""


def to_units(text: str | int | float, scale: int = UNIT) -> int:
    """Decimal text to integer units, rounding half to even. A float is read through its shortest
    decimal form, so 12.3 in a JSON file means exactly 12.3."""
    if isinstance(text, bool):
        raise ValueError("not a number")
    if isinstance(text, int) and abs(text) > 10**12:
        raise ValueError("number out of range")
    raw = repr(text) if isinstance(text, float) else str(text).strip(" ")
    if not NUMBER.fullmatch(raw):
        raise ValueError(f"not a number: {raw[:40]!r}")
    d = Decimal(raw)
    if abs(d) > 10**12:
        raise ValueError("number out of range")
    return int((d * scale).to_integral_value(rounding=ROUND_HALF_EVEN))


def from_units(v: int, scale: int = UNIT) -> str:
    """Integer units to the shortest exact decimal text (1230 -> '12.3')."""
    d = Decimal(v) / Decimal(scale)
    text = format(d, "f")
    return (text.rstrip("0").rstrip(".") if "." in text else text) or "0"


@dataclass(frozen=True, slots=True)
class Box:
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def w(self) -> int:
        return self.x2 - self.x1

    @property
    def h(self) -> int:
        return self.y2 - self.y1

    @property
    def area(self) -> int:
        return max(0, self.w) * max(0, self.h)

    @property
    def cx2(self) -> int:
        """Twice the centre, so it stays an integer."""
        return self.x1 + self.x2

    @property
    def cy2(self) -> int:
        return self.y1 + self.y2

    @property
    def diag(self) -> float:
        return float((self.w**2 + self.h**2) ** 0.5)

    def as_list(self) -> list[int]:
        return [self.x1, self.y1, self.x2, self.y2]

    def clipped(self, width: int, height: int) -> Box:
        w, h = width * UNIT, height * UNIT
        x1, x2 = sorted((min(max(self.x1, 0), w), min(max(self.x2, 0), w)))
        y1, y2 = sorted((min(max(self.y1, 0), h), min(max(self.y2, 0), h)))
        return Box(x1, y1, x2, y2)

    def moved(self, dx: int, dy: int) -> Box:
        return Box(self.x1 + dx, self.y1 + dy, self.x2 + dx, self.y2 + dy)


def intersection(a: Box, b: Box) -> int:
    return max(0, min(a.x2, b.x2) - max(a.x1, b.x1)) * max(0, min(a.y2, b.y2) - max(a.y1, b.y1))


def iou(a: Box, b: Box) -> float:
    inter = intersection(a, b)
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def overlaps(a: list[Box], b: list[Box]) -> tuple[np.ndarray[Any, np.dtype[Any]], np.ndarray[Any, np.dtype[Any]]]:
    """(shared area, overlap) of every box of a with every box of b. The same numbers as `intersection` and `iou`."""
    x = np.array([p.as_list() for p in a], dtype=np.int64).reshape(-1, 4)[:, None, :]
    y = np.array([p.as_list() for p in b], dtype=np.int64).reshape(-1, 4)[None, :, :]
    w = np.maximum(0, np.minimum(x[..., 2], y[..., 2]) - np.maximum(x[..., 0], y[..., 0]))
    h = np.maximum(0, np.minimum(x[..., 3], y[..., 3]) - np.maximum(x[..., 1], y[..., 1]))
    inter = w * h
    area = [np.maximum(0, z[..., 2] - z[..., 0]) * np.maximum(0, z[..., 3] - z[..., 1]) for z in (x, y)]
    union = area[0] + area[1] - inter
    return inter, np.where(union > 0, inter / np.maximum(union, 1), 0.0)


def lerp_box(a: Box, b: Box, num: int, den: int) -> Box:
    """Box at num/den of the way from a to b, in exact integer arithmetic (half away from zero)."""

    def mix(p: int, q: int) -> int:
        n = p * (den - num) + q * num
        s = 1 if n >= 0 else -1
        return s * ((2 * abs(n) + den) // (2 * den))

    return Box(mix(a.x1, b.x1), mix(a.y1, b.y1), mix(a.x2, b.x2), mix(a.y2, b.y2))


@dataclass(frozen=True, slots=True)
class Rle:
    """A mask as run lengths, zeros first. ``order`` is 'col' (COCO, whole image) or 'row' (CVAT, inside
    the rectangle at left/top)."""

    h: int
    w: int
    counts: tuple[int, ...]
    order: str = "col"
    left: int = 0
    top: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {"h": self.h, "w": self.w, "counts": list(self.counts), "order": self.order, "left": self.left, "top": self.top}


@dataclass(frozen=True, slots=True)
class Shape:
    frame: int
    box: Box
    outside: bool = False
    occluded: bool = False
    keyframe: bool = True
    polys: tuple[tuple[int, ...], ...] = ()
    rle: Rle | None = None
    attrs: tuple[tuple[str, str], ...] = ()
    area: int | None = None  # declared mask area in square pixels x UNIT, when the format carries one
    extra: tuple[tuple[str, str], ...] = ()  # what the source says and no check uses; kept for the way back
    note: str = ""  # why the mask could not be read, kept so that the detector can report it
    src: str = ""  # where in the source file; evidence only, not part of the content

    def as_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"frame": self.frame, "box": self.box.as_list()}
        if self.outside:
            d["outside"] = True
        if self.occluded:
            d["occluded"] = True
        if not self.keyframe:
            d["keyframe"] = False
        if self.polys:
            d["polys"] = [list(p) for p in self.polys]
        if self.rle is not None:
            d["rle"] = self.rle.as_dict()
        if self.attrs:
            d["attrs"] = [list(a) for a in sorted(self.attrs)]
        if self.area is not None:
            d["area"] = self.area
        if self.extra:
            d["extra"] = [list(a) for a in sorted(self.extra)]
        if self.note:
            d["note"] = self.note
        return d

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Shape:
        rle = d.get("rle")
        return Shape(
            frame=d["frame"],
            box=Box(*d["box"]),
            outside=d.get("outside", False),
            occluded=d.get("occluded", False),
            keyframe=d.get("keyframe", True),
            polys=tuple(tuple(p) for p in d.get("polys", [])),
            rle=Rle(rle["h"], rle["w"], tuple(rle["counts"]), rle["order"], rle["left"], rle["top"]) if rle else None,
            attrs=tuple((k, v) for k, v in d.get("attrs", [])),
            area=d.get("area"),
            extra=tuple((k, v) for k, v in d.get("extra", [])),
            note=d.get("note", ""),
        )


def _order(s: Shape) -> tuple[Any, ...]:
    """The one order of records: by frame, then by content, and equal ones by the numbers the source gave them."""
    d = s.as_dict()
    d.pop("extra", None)
    said = [(k, int(v) if v.isascii() and v.isdigit() and len(v) < 19 else -1, v) for k, v in sorted(s.extra)]
    return s.frame, s.outside, canonical_json(d), said


@dataclass(slots=True)
class Track:
    id: str
    src_id: str
    label: str
    shapes: list[Shape] = field(default_factory=list)  # sorted by frame; a repeated frame is kept (a fault)
    extra: tuple[tuple[str, str], ...] = ()

    def visible(self) -> list[Shape]:
        """One shape per frame, the first record of each, without the 'outside' markers."""
        out: dict[int, Shape] = {}
        for s in self.shapes:
            if not s.outside:
                out.setdefault(s.frame, s)
        return [out[f] for f in sorted(out)]

    def as_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"id": self.id, "src_id": self.src_id, "label": self.label, "shapes": [s.as_dict() for s in self.shapes]}
        if self.extra:
            d["extra"] = [list(a) for a in sorted(self.extra)]
        return d

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Track:
        shapes = [Shape.from_dict(s) for s in d["shapes"]]
        return Track(d["id"], d["src_id"], d["label"], shapes, tuple((k, v) for k, v in d.get("extra", [])))


SECOND_LABEL = "second label"  # in Shape.extra; with a space in it, so that no XML attribute can be called that


def second_label(s: Shape) -> str | None:
    """A record whose file calls the object something else than its other records do."""
    return next((v for k, v in s.extra if k == SECOND_LABEL), None)


@dataclass(slots=True)
class Layer:
    """Everything one annotator said about one clip, from one file."""

    clip: str
    annotator: str
    format: str
    tracks: list[Track] = field(default_factory=list)
    declared: dict[str, list[str]] = field(default_factory=dict)  # labels the file declares -> attribute names
    categories: dict[str, str] = field(default_factory=dict)  # numeric category id -> name (COCO, MOT)
    declared_size: int | None = None  # frames the file says the clip has (CVAT <size>)
    images: dict[int, tuple[int, str]] = field(default_factory=dict)  # frame -> image id and file name (COCO)

    @property
    def id(self) -> str:
        return short_id("lay", self.clip, self.annotator)

    def normalised(self) -> Layer:
        """Sorted into the one canonical order, whatever order the source had."""
        tracks = [replace_track(t, sorted(t.shapes, key=_order)) for t in sorted(self.tracks, key=lambda t: (t.src_id, t.id))]
        return Layer(self.clip, self.annotator, self.format, tracks, self.declared, self.categories, self.declared_size, self.images)

    def as_dict(self) -> dict[str, Any]:
        return {
            "clip": self.clip,
            "annotator": self.annotator,
            "format": self.format,
            "declared": {k: sorted(v) for k, v in self.declared.items()},
            "categories": dict(self.categories),
            "declared_size": self.declared_size,
            "images": {str(f): list(v) for f, v in self.images.items()},
            "tracks": [t.as_dict() for t in self.tracks],
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Layer:
        return Layer(
            d["clip"],
            d["annotator"],
            d["format"],
            [Track.from_dict(t) for t in d["tracks"]],
            {k: list(v) for k, v in d["declared"].items()},
            dict(d["categories"]),
            d["declared_size"],
            {int(f): (v[0], v[1]) for f, v in d.get("images", {}).items()},
        )

    def track(self, track_id: str) -> Track | None:
        return next((t for t in self.tracks if t.id == track_id), None)


def replace_track(t: Track, shapes: list[Shape]) -> Track:
    return Track(t.id, t.src_id, t.label, shapes, t.extra)


def track_id(clip: str, annotator: str, src_id: str) -> str:
    return short_id("trk", clip, annotator, src_id)


@dataclass(frozen=True, slots=True)
class Sample:
    """One kinematics row."""

    t_us: int
    arm: str
    x_um: int
    y_um: int
    z_um: int


@dataclass(slots=True)
class Clip:
    id: str
    recording: str
    split: str
    width: int
    height: int
    frames: list[tuple[int, int]]  # (frame number, t_us), in file order
    media: str = ""  # path of the media inside the source, or the blob hash inside a store
    arms: dict[str, str] = field(default_factory=dict)  # kinematics arm -> label it drives
    um_per_px: int = 0

    def time_of(self) -> dict[int, int]:
        return dict(self.frames)


@dataclass(frozen=True, slots=True)
class Finding:
    """One suspected fault, with the numbers it rests on."""

    kind: str
    clip: str
    annotator: str
    tracks: tuple[str, ...]  # track ids
    first: int
    last: int
    confidence: str  # sure | likely | unsure
    message: str
    evidence: tuple[str, ...]
    fix: tuple[dict[str, Any], ...] = ()  # proposed operations, never applied without a person
    key: str = ""  # extra identity when kind/clip/tracks/frames do not tell two findings apart

    @property
    def id(self) -> str:
        return short_id("f", self.kind, self.clip, self.annotator, "|".join(sorted(self.tracks)), str(self.first), str(self.last), self.key)

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "clip": self.clip,
            "annotator": self.annotator,
            "tracks": list(self.tracks),
            "first": self.first,
            "last": self.last,
            "confidence": self.confidence,
            "message": self.message,
            "evidence": list(self.evidence),
            "fix": [dict(o) for o in self.fix],
            "key": self.key,
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Finding:
        return Finding(
            d["kind"],
            d["clip"],
            d["annotator"],
            tuple(d["tracks"]),
            d["first"],
            d["last"],
            d["confidence"],
            d["message"],
            tuple(d["evidence"]),
            tuple(d["fix"]),
            d.get("key", ""),
        )


def with_box(s: Shape, box: Box) -> Shape:
    """A shape with a new box. Its mask no longer fits, so it is dropped rather than left wrong."""
    return replace(s, box=box, polys=(), rle=None, area=None, note="", keyframe=True)


KINDS: dict[str, str] = {
    "missing_frame": "Missing frame",
    "missing_label": "Missing labels",
    "track_gap": "Track gap",
    "id_switch": "ID switch",
    "teleport": "Teleport",
    "duplicate": "Duplicate record",
    "box_outside": "Box outside the frame",
    "invalid_mask": "Invalid mask",
    "schema_drift": "Label schema drift",
    "clock_offset": "Clock offset",
    "disagreement": "Annotators disagree",
    "leakage": "Split leakage",
}
CONFIDENCE = ("sure", "likely", "unsure")
