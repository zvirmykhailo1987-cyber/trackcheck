# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""A version as a zip that anybody can check: the dataset in its formats, the version's manifest, a datasheet
and the hash of every file. Entries are sorted, dated 1980 and stored uncompressed, so the same version gives
the same bytes on any machine (a compressor's output may change between its versions)."""

from __future__ import annotations

import json
import os
import tempfile
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, BinaryIO

from trackcheck.dataset import FORMAT, Dataset, build
from trackcheck.formats import Lost, Unwritable, coco, cvat_xml, mot, tables
from trackcheck.model import KINDS, FormatError, Layer, Sample, canonical_json, sha
from trackcheck.store import Store, Version

NATIVE = "native"
FORMATS = (NATIVE, "cvat", "coco", "mot")


def _layer_files(ds: Dataset, layer: Layer, fmt: str, lost: Lost) -> tuple[dict[str, bytes], dict[str, Any]]:
    clip = ds.clips[layer.clip]
    base = f"clips/{layer.clip}/{layer.annotator}"
    numbers = [n for n, _ in clip.frames]
    labels = sorted(ds.schema)
    if fmt == "cvat":
        size = layer.declared_size if layer.declared_size is not None else len(numbers)
        data = cvat_xml.write(layer, clip.width, clip.height, f"{ds.name}-{layer.clip}", size, ds.schema, lost)
        return {f"{base}.xml": data}, {"format": "cvat", "path": f"{base}.xml", "annotator": layer.annotator}
    if fmt == "coco":
        data = coco.write(layer, clip.width, clip.height, numbers, labels, lost)
        return {f"{base}.json": data}, {"format": "coco", "path": f"{base}.json", "annotator": layer.annotator}
    names = [layer.categories[k] for k in sorted(layer.categories, key=int)] if layer.categories else labels
    files = {f"{base}.gt.txt": mot.write(layer, names, lost), f"{base}.labels.txt": mot.write_labels(layer, names)}
    ref = {"format": "mot", "path": f"{base}.gt.txt", "annotator": layer.annotator, "labels": f"{base}.labels.txt"}
    return files, ref


def files_of(ds: Dataset, fmt: str, losses: dict[str, Lost] | None = None) -> tuple[dict[str, bytes], dict[str, str]]:
    """(file path -> bytes, media path -> object id) of a dataset written in one format. What the format cannot
    say is counted per file in `losses`; what it cannot hold at all raises Unwritable."""
    if fmt not in FORMATS:
        raise ValueError(f"format must be one of {', '.join(FORMATS)}")
    files: dict[str, bytes] = {}
    media: dict[str, str] = {}
    clips = []
    for cid in sorted(ds.clips):
        c = ds.clips[cid]
        entry: dict[str, Any] = {
            "id": cid,
            "recording": c.recording,
            "split": c.split,
            "width": c.width,
            "height": c.height,
            "frames": f"clips/{cid}/frames.csv",
            "annotations": [],
        }
        files[entry["frames"]] = tables.write_frames(c.frames)
        if c.media:
            entry["media"] = f"clips/{cid}/media"
            media[entry["media"]] = c.media
        if cid in ds.kinematics:
            path = f"clips/{cid}/kinematics.csv"
            shift = ds.kin_shift.get(cid, 0)  # an accepted correction is written into the times
            rows = [Sample(s.t_us + shift, s.arm, s.x_um, s.y_um, s.z_um) for s in ds.kinematics[cid]]
            files[path] = tables.write_kinematics(rows)
            entry["kinematics"] = {"path": path, "arms": c.arms, "um_per_px": c.um_per_px}
        for layer in ds.layers_of(cid):
            lost = Lost()
            try:
                made, ref = _layer_files(ds, layer, layer.format if fmt == NATIVE else fmt, lost)
            except Unwritable as exc:
                raise Unwritable(f"{cid} by {layer.annotator} cannot be written as {fmt}: {exc}") from exc
            if losses is not None and lost:
                losses[ref["path"]] = lost
            files.update(made)
            entry["annotations"].append(ref)
        clips.append(entry)
    manifest = {"format": FORMAT, "name": ds.name, "labels": ds.schema, "clips": clips}
    files["dataset.json"] = (json.dumps(manifest, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode()
    try:
        back = build(files["dataset.json"], files.__getitem__)
    except FormatError as exc:
        raise Unwritable(f"what was written as {fmt} cannot be read again: {'; '.join(exc.problems)[:300]}") from exc
    if losses is not None:
        for entry in clips:
            for ref in entry["annotations"]:
                key = (entry["id"], ref["annotator"])
                if more := differences(ds.layers[key], back.layers[key]):
                    losses.setdefault(ref["path"], Lost()).update(more)
    return files, media


def differences(made: Layer, back: Layer) -> Lost:
    """What is not the same after reading the file again, found by comparing everything and not by knowing the format.
    Records are counted by frame and by what they say, so a difference is counted where it is and not where the
    writer thought of it."""
    out = Lost()
    prefix = "read back and compared: "

    def count(what: str, a: Counter[Any], b: Counter[Any]) -> None:
        if n := max(sum((a - b).values()), sum((b - a).values())):
            out[prefix + what] = n

    da, db = made.as_dict(), back.as_dict()
    rows = [[(t, s) for t in d["tracks"] for s in t["shapes"]] for d in (da, db)]
    count("records (number per frame)", *(Counter(s["frame"] for _, s in r) for r in rows))
    for name in sorted({k for r in rows for _, s in r for k in s} - {"frame"}):
        a, b = (Counter((s["frame"], canonical_json(s[name])) for _, s in r if name in s) for r in rows)
        count(f"records whose {NAMES.get(name, name)} differs", a, b)
    count("records whose label differs", *(Counter((s["frame"], t["label"]) for t, s in r) for r in rows))
    for name in sorted({k for d in (da, db) for t in d["tracks"] for k in t} - {"id", "shapes"}):
        ta, tb = (Counter(canonical_json(t[name]) for t in d["tracks"] if name in t) for d in (da, db))
        count(f"tracks whose {NAMES.get(name, name)} differs", ta, tb)
    if not out:  # everything is there; is it also together?
        ta, tb = (Counter(canonical_json([t["label"], t["shapes"]]) for t in d["tracks"]) for d in (da, db))
        count("tracks whose records are not the same ones", ta, tb)
    for name in ("declared", "categories", "declared_size", "images"):
        if da[name] != db[name]:
            out[f"{prefix}{NAMES.get(name, name)} of the file differs"] = 1
    return out


NAMES = {
    "extra": "what else the source said",
    "attrs": "attributes",
    "polys": "outline",
    "rle": "mask",
    "note": "note about a broken mask",
    "src_id": "id",
    "declared": "the list of labels",
    "categories": "the numbering of labels",
    "declared_size": "the stated length",
    "images": "the list of pictures",
}


def datasheet(store: Store, v: Version, fmt: str) -> str:
    ds = store.load(v.id)
    lines = [f"# {ds.name}, version {v.id[:12]}", ""]
    lines += [f"- version: `{v.id}`", f"- content: `{v.content}`", f"- written as: {fmt}"]
    splits = Counter(c.split for c in ds.clips.values())
    frames = sum(len(c.frames) for c in ds.clips.values())
    shapes = sum(len(t.shapes) for la in ds.layers.values() for t in la.tracks)
    tracks = sum(len(la.tracks) for la in ds.layers.values())
    lines += [f"- clips: {len(ds.clips)} ({', '.join(f'{k} {n}' for k, n in sorted(splits.items()))}), frames: {frames}"]
    lines += [f"- annotation layers: {len(ds.layers)}, tracks: {tracks}, records: {shapes}", "", "## Lineage", ""]
    cur: Version | None = v
    while cur is not None:
        doc = store.manifest(cur.id)
        what = {"import": "imported from files", "layer": "one annotator's file added"}.get(cur.kind, "")
        if cur.kind == "apply":
            what = f"{len(doc['op']['groups'])} reviewed corrections applied"
        lines.append(f"- `{cur.id[:12]}` {what}")
        cur = store.version(cur.parent) if cur.parent else None
    lines += ["", "## Findings of the checks in this version", ""]
    counts: Counter[tuple[str, str]] = Counter((f.kind, f.confidence) for f in store.findings(v.id))
    if not counts:
        lines.append("None.")
    else:
        lines += ["| Kind | Confidence | Findings |", "|---|---|---|"]
        lines += [f"| {KINDS[k]} | {c} | {n} |" for (k, c), n in sorted(counts.items())]
    lines += ["", "What reviewers decided about them later is in the store's log: a version's export never changes.", ""]
    return "\n".join(lines)


def losses_text(fmt: str, losses: dict[str, Lost]) -> str:
    if not losses:
        return f"Written as {fmt}. Read back, the files say everything the dataset holds.\n"
    where = "" if fmt == NATIVE else " What a format has no place for is in the native export."
    lines = [f"Written as {fmt} and read back. This is not the same as in the dataset:{where}", ""]
    for path, lost in sorted(losses.items()):
        lines.append(path)
        lines += [f"  {n} x {what}" for what, n in sorted(lost.items())]
    return "\n".join(lines) + "\n"


def write_zip(store: Store, v: Version, fmt: str, out: BinaryIO) -> str:
    """Write the export and return the SHA-256 of its list of file hashes. Nothing is written to `out` before
    everything has been made and read back."""
    ds = store.load(v.id)
    losses: dict[str, Lost] = {}
    files, media = files_of(ds, fmt, losses)
    files["LOSSES.txt"] = losses_text(fmt, losses).encode()
    files["VERSION.json"] = store.objects.get(v.id) + b"\n"
    files["DATASHEET.md"] = datasheet(store, v, fmt).encode()
    sums = {p: sha(d) for p, d in files.items()} | media
    listing = "".join(f"{h}  {p}\n" for p, h in sorted(sums.items())).encode()
    files["SHA256SUMS"] = listing
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
        for path in sorted([*files, *media]):
            info = zipfile.ZipInfo(path, date_time=(1980, 1, 1, 0, 0, 0))
            info.external_attr = 0o644 << 16
            info.create_system = 3
            z.writestr(info, files[path] if path in files else store.objects.path(media[path]).read_bytes())
    return sha(listing)


def save(store: Store, v: Version, fmt: str, target: Path) -> str:
    """The export as a file, complete or not at all: what was there before stays until the new one is whole."""
    fd, name = tempfile.mkstemp(prefix=target.name[:40] + ".", suffix=".part", dir=target.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            digest = write_zip(store, v, fmt, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(name, target)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise
    return digest


def write_folder(files: dict[str, bytes], root: Path) -> None:
    for rel, data in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
