# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""A dataset: the manifest (``dataset.json``), the files it names, and their canonical form.

``build`` is a pure function of file contents, so the same files always give the same objects.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from trackcheck.formats import MAX_FILE, Problems, coco, cvat_xml, mot, tables
from trackcheck.media import Frames, open_media
from trackcheck.model import SPLITS, Clip, FormatError, Layer, Sample, bad_text, canonical_json, load_json, sha

FORMAT = "trackcheck/dataset/1"
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
READERS = ("cvat", "coco", "mot")
MAX_CLIPS = 2000


@dataclass(slots=True)
class Dataset:
    name: str
    schema: dict[str, dict[str, Any]]  # label -> {"attributes": {name: [allowed values]}}
    clips: dict[str, Clip] = field(default_factory=dict)
    layers: dict[tuple[str, str], Layer] = field(default_factory=dict)
    kinematics: dict[str, list[Sample]] = field(default_factory=dict)
    kin_shift: dict[str, int] = field(default_factory=dict)  # accepted corrections, microseconds added to t_us
    warnings: list[str] = field(default_factory=list)
    open_frames: Callable[[str], Frames | None] = field(default=lambda _clip: None)
    hash_media: Callable[[str], str] | None = None  # content hash of a clip's media, where it is not its name
    unopened: dict[str, str] = field(default_factory=dict)  # clip -> why its pictures could not be opened

    def media_hash(self, clip: str) -> str:
        """Two clips may name two files with the same content, and that must be noticed either way."""
        return self.hash_media(clip) if self.hash_media is not None else self.clips[clip].media

    def layers_of(self, clip: str) -> list[Layer]:
        return [self.layers[k] for k in sorted(self.layers) if k[0] == clip]

    def copy(self) -> Dataset:
        return Dataset(
            self.name,
            self.schema,
            dict(self.clips),
            {k: Layer.from_dict(v.as_dict()) for k, v in self.layers.items()},
            dict(self.kinematics),
            dict(self.kin_shift),
            list(self.warnings),
            self.open_frames,
            self.hash_media,
            self.unopened,
        )


def safe_path(value: Any) -> str:
    """A relative path inside the dataset folder, or ValueError."""
    if not isinstance(value, str) or not value or bad_text(value, 300) or "\\" in value or ":" in value or "\0" in value:
        raise ValueError("path must be a relative path with forward slashes")
    p = PurePosixPath(value)
    if p.is_absolute() or ".." in p.parts or str(p) == ".":
        raise ValueError("path leaves the dataset folder")
    return str(p)


def _keys(d: Any, where: str, need: set[str], may: set[str], bad: Problems) -> bool:
    if not isinstance(d, dict):
        bad.add(f"{where}: must be an object")
        return False
    missing, extra = need - set(d), set(d) - need - may
    for k in sorted(missing):
        bad.add(f"{where}: '{k}' is missing")
    for k in sorted(extra):
        bad.add(f"{where}: unknown field '{str(k)[:40]}'")
    return not missing and not extra


def parse_manifest(data: bytes, path: str = "dataset.json") -> dict[str, Any]:
    """Strict: unknown fields, wrong types and unsafe paths are all refused, each with its place."""
    if len(data) > MAX_FILE:
        raise FormatError(path, ["the file is too large"])
    doc = load_json(data, path)
    bad = Problems()
    if not _keys(doc, "$", {"format", "name", "labels", "clips"}, set(), bad):
        raise FormatError(path, bad)
    if doc["format"] != FORMAT:
        bad.add(f"format must be '{FORMAT}'")
    if not isinstance(doc["name"], str) or not ID.match(doc["name"]):
        bad.add("name must be letters, digits, dot, dash or underscore")
    labels, clips = doc["labels"], doc["clips"]
    if not isinstance(labels, dict) or not labels:
        bad.add("labels must be a non-empty object")
        labels = {}
    for name, spec in labels.items():
        where = f"labels.{name[:40]}"
        if (why := bad_text(name)) or name != name.strip():
            bad.add(f"{where}: the name {why or 'has spaces around it'}")
        if not _keys(spec, where, set(), {"attributes"}, bad):
            continue
        attrs = spec.get("attributes", {})
        if isinstance(attrs, dict) and any(bad_text(k) for k in attrs):
            bad.add(f"{where}.attributes: an attribute name is empty, too long or has a control character")
        if not isinstance(attrs, dict) or not all(isinstance(v, list) and v and all(isinstance(x, str) for x in v) for v in attrs.values()):
            bad.add(f"{where}.attributes: each must be a list of allowed values")
    if not isinstance(clips, list) or not clips or len(clips) > MAX_CLIPS:
        bad.add(f"clips must be a list of 1 to {MAX_CLIPS}")
        clips = []
    ids: set[str] = set()
    for i, c in enumerate(clips):
        where = f"clips[{i}]"
        need = {"id", "recording", "split", "width", "height", "frames", "annotations"}
        if not _keys(c, where, need, {"media", "kinematics"}, bad):
            continue
        for k in ("id", "recording"):
            if not isinstance(c[k], str) or not ID.match(c[k]):
                bad.add(f"{where}.{k}: letters, digits, dot, dash or underscore, at most 64")
        if str(c["id"]) in ids:
            bad.add(f"{where}.id: {str(c['id'])[:80]!r} appears twice")
        ids.add(str(c["id"]))
        if c["split"] not in SPLITS:
            bad.add(f"{where}.split: must be one of {', '.join(SPLITS)}")
        for k in ("width", "height"):
            if isinstance(c[k], bool) or not isinstance(c[k], int) or not 1 <= c[k] <= 20_000:
                bad.add(f"{where}.{k}: must be a whole number of pixels")
        paths = [("frames", c["frames"])] + ([("media", c["media"])] if c.get("media") is not None else [])
        kin = c.get("kinematics")
        if kin is not None and _keys(kin, f"{where}.kinematics", {"path", "arms", "um_per_px"}, set(), bad):
            paths.append(("kinematics.path", kin["path"]))
            if not isinstance(kin["arms"], dict) or not all(isinstance(v, str) for v in kin["arms"].values()):
                bad.add(f"{where}.kinematics.arms: arm name to label")
            if isinstance(kin["um_per_px"], bool) or not isinstance(kin["um_per_px"], int) or kin["um_per_px"] < 1:
                bad.add(f"{where}.kinematics.um_per_px: must be a whole number")
        if not isinstance(c["annotations"], list):
            bad.add(f"{where}.annotations: must be a list")
            continue
        who: set[str] = set()
        for j, a in enumerate(c["annotations"]):
            at = f"{where}.annotations[{j}]"
            if not _keys(a, at, {"format", "path", "annotator"}, {"labels"}, bad):
                continue
            if a["format"] not in READERS:
                bad.add(f"{at}.format: must be one of {', '.join(READERS)}")
            if not isinstance(a["annotator"], str) or not ID.match(a["annotator"]):
                bad.add(f"{at}.annotator: letters, digits, dot, dash or underscore")
            elif a["annotator"].lower() in who:  # Ann and ann are one person, whoever may decide about their work
                bad.add(f"{at}.annotator: {a['annotator']!r} appears twice for this clip")
            else:
                who.add(a["annotator"].lower())
            if (a["format"] == "mot") != ("labels" in a):
                bad.add(f"{at}: 'labels' (a labels.txt) is needed for mot and only for mot")
            paths += [("annotations.path", a["path"])] + ([("annotations.labels", a["labels"])] if "labels" in a else [])
        for name, value in paths:
            try:
                safe_path(value)
            except ValueError as exc:
                bad.add(f"{where}.{name}: {exc}")
    if bad:
        raise FormatError(path, bad)
    result: dict[str, Any] = doc
    return result


def files_named(doc: dict[str, Any]) -> list[str]:
    """Every file a manifest names, media included."""
    out = []
    for c in doc["clips"]:
        out.append(safe_path(c["frames"]))
        if c.get("media"):
            out.append(safe_path(c["media"]))
        if c.get("kinematics"):
            out.append(safe_path(c["kinematics"]["path"]))
        for a in c["annotations"]:
            out.append(safe_path(a["path"]))
            if "labels" in a:
                out.append(safe_path(a["labels"]))
    return sorted(set(out))


def media_named(doc: dict[str, Any]) -> set[str]:
    return {safe_path(c["media"]) for c in doc["clips"] if c.get("media")}


def read_layer(fmt: str, data: bytes, clip: str, annotator: str, path: str, labels: bytes | None) -> tuple[Layer, list[str]]:
    if fmt == "cvat":
        r = cvat_xml.read(data, clip, annotator, path)
    elif fmt == "coco":
        r = coco.read(data, clip, annotator, path)
    elif fmt == "mot":
        r = mot.read(data, clip, annotator, mot.read_labels(labels or b"", f"{path} labels"), path)
    else:
        raise FormatError(path, [f"unknown format {fmt[:20]!r}"])
    return r.layer, [f"{path}: {w}" for w in r.warnings]


def build(manifest: bytes, get: Callable[[str], bytes]) -> Dataset:
    """Manifest and files to a dataset. Collects the problems of every file before it gives up."""
    doc = parse_manifest(manifest)
    problems: list[str] = []
    ds = Dataset(doc["name"], {k: {"attributes": v.get("attributes", {})} for k, v in doc["labels"].items()})

    def load(path: str) -> bytes | None:
        try:
            return get(safe_path(path))
        except (OSError, KeyError) as exc:
            problems.append(f"{path}: cannot be read ({type(exc).__name__})")
            return None

    for c in doc["clips"]:
        clip = Clip(c["id"], c["recording"], c["split"], c["width"], c["height"], [], c.get("media") or "")
        ds.clips[clip.id] = clip
        try:
            if (raw := load(c["frames"])) is not None:
                clip.frames = tables.read_frames(raw, c["frames"])
        except FormatError as exc:
            problems += [f"{exc.path}: {p}" for p in exc.problems]
        if kin := c.get("kinematics"):
            clip.arms, clip.um_per_px = dict(kin["arms"]), kin["um_per_px"]
            try:
                if (raw := load(kin["path"])) is not None:
                    ds.kinematics[clip.id] = tables.read_kinematics(raw, kin["path"])
            except FormatError as exc:
                problems += [f"{exc.path}: {p}" for p in exc.problems]
        for a in c["annotations"]:
            raw = load(a["path"])
            labels = load(a["labels"]) if "labels" in a else None
            if raw is None or ("labels" in a and labels is None):
                continue
            try:
                layer, warn = read_layer(a["format"], raw, clip.id, a["annotator"], a["path"], labels)
            except FormatError as exc:
                problems += [f"{exc.path}: {p}" for p in exc.problems]
                continue
            ds.layers[(clip.id, a["annotator"])] = layer
            ds.warnings += warn
    if problems:
        raise FormatError("dataset", problems)
    return ds


def opener(ds: Dataset, path_of: Callable[[str], Path]) -> Callable[[str], Frames | None]:
    """Opens a clip's pictures once. What cannot be opened is noted in the dataset, and becomes a finding."""
    cache: dict[str, Frames | None] = {}
    unopened = ds.unopened = {}

    def frames(clip: str) -> Frames | None:
        if clip not in cache:
            c = ds.clips[clip]
            try:
                cache[clip] = open_media(path_of(c.media), [n for n, _ in c.frames], (c.width, c.height)) if c.media else None
            except PermissionError:
                unopened[clip], cache[clip] = "the path leads out of the dataset, or may not be read", None
            except OSError as exc:
                unopened[clip], cache[clip] = exc.strerror or type(exc).__name__, None
            except ValueError as exc:  # MediaError, or a path no system accepts
                unopened[clip], cache[clip] = str(exc)[:200], None
        return cache[clip]

    return frames


def load_folder(root: Path) -> Dataset:
    """Read a dataset folder in place (``trackcheck check``), without a store."""
    root = root.resolve()
    path = root / "dataset.json"
    if not path.is_file():
        raise FormatError(str(path), ["dataset.json is missing"])

    def inside(rel: str) -> Path:
        p = (root / rel).resolve()
        if not p.is_relative_to(root):
            raise PermissionError(rel)
        return p

    def get(rel: str) -> bytes:
        p = inside(rel)
        if p.stat().st_size > MAX_FILE:
            raise FormatError(rel, [f"the file is larger than {MAX_FILE // 2**20} MB"])
        return p.read_bytes()

    ds = build(path.read_bytes(), get)
    hashes: dict[str, str] = {}

    def media_hash(clip: str) -> str:
        c = ds.clips[clip]
        if clip not in hashes:
            try:
                with inside(c.media).open("rb") as fh:
                    hashes[clip] = hashlib.file_digest(fh, "sha256").hexdigest() if c.media else ""
            except OSError:
                hashes[clip] = ""
        return hashes[clip]

    ds.open_frames, ds.hash_media = opener(ds, inside), media_hash
    return ds


def objects(ds: Dataset) -> tuple[dict[str, Any], dict[str, bytes]]:
    """Canonical content of a dataset: a tree of hashes and the objects behind them (media stays by hash)."""
    blobs: dict[str, bytes] = {}

    def put(value: Any) -> str:
        data = canonical_json(value)
        h = sha(data)
        blobs[h] = data
        return h

    clips = []
    for cid in sorted(ds.clips):
        c = ds.clips[cid]
        entry: dict[str, Any] = {
            "id": c.id,
            "recording": c.recording,
            "split": c.split,
            "width": c.width,
            "height": c.height,
            "frames": put([list(f) for f in c.frames]),
            "media": c.media or None,
            "kinematics": None,
            "layers": {la.annotator: put(la.as_dict()) for la in ds.layers_of(cid)},
        }
        if cid in ds.kinematics:
            entry["kinematics"] = {
                "data": put([[s.t_us, s.arm, s.x_um, s.y_um, s.z_um] for s in ds.kinematics[cid]]),
                "shift_us": ds.kin_shift.get(cid, 0),
                "arms": c.arms,
                "um_per_px": c.um_per_px,
            }
        clips.append(entry)
    return {"name": ds.name, "schema": put(ds.schema), "clips": clips}, blobs


def from_objects(tree: dict[str, Any], get: Callable[[str], bytes]) -> Dataset:
    ds = Dataset(tree["name"], json.loads(get(tree["schema"])))
    for e in tree["clips"]:
        frames = [(f[0], f[1]) for f in json.loads(get(e["frames"]))]
        c = Clip(e["id"], e["recording"], e["split"], e["width"], e["height"], frames, e["media"] or "")
        if k := e["kinematics"]:
            c.arms, c.um_per_px = dict(k["arms"]), k["um_per_px"]
            ds.kinematics[c.id] = [Sample(*row) for row in json.loads(get(k["data"]))]
            if k["shift_us"]:
                ds.kin_shift[c.id] = k["shift_us"]
        ds.clips[c.id] = c
        for who, h in e["layers"].items():
            ds.layers[(c.id, who)] = Layer.from_dict(json.loads(get(h)))
    return ds
