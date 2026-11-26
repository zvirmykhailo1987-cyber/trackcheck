# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""MOT-style ground truth, as CVAT writes it and MOTChallenge describes it:
``frame, id, left, top, width, height, not ignored, class, visibility[, skipped]``

* https://docs.cvat.ai/docs/dataset_management/formats/format-mot/ (the columns and labels.txt)
* https://motchallenge.net/instructions/ (frame numbers, ids and boxes are 1-based)

MOT has no marker for "the object left the picture": a row is simply not there. That makes a gap
ambiguous, and it is why the gap detector looks at the pixels.
"""

from __future__ import annotations

from trackcheck.formats import MAX_FILE, MAX_FRAME, MAX_RECORDS, Lost, Problems, Read, Unwritable, whole_ids
from trackcheck.model import (
    COORD_LIMIT,
    NUMBER,
    SECOND_LABEL,
    UNIT,
    Box,
    FormatError,
    Layer,
    Shape,
    Track,
    bad_text,
    from_units,
    second_label,
    to_units,
    track_id,
)


def read_labels(data: bytes, path: str = "labels.txt") -> list[str]:
    try:
        names = [line.strip() for line in data.decode("utf-8-sig").split("\n") if line.strip()]
    except UnicodeDecodeError as exc:
        raise FormatError(path, ["not UTF-8 text"]) from exc
    if not names or len(names) > 1000:
        raise FormatError(path, ["expected between 1 and 1000 label names, one per line"])
    for name in names:
        if why := bad_text(name):
            raise FormatError(path, [f"the label {name[:40]!r} {why}"])
    if len(set(names)) != len(names):
        raise FormatError(path, ["a label appears twice"])
    return names


WHITE = " " + chr(9) + chr(13)


def _whole(text: str, name: str) -> int:
    body = text[1:] if text[:1] == "-" else text
    if not (body.isascii() and body.isdigit()) or len(body) > 11:
        raise ValueError(f"{name} is not a whole number: {text[:20]!r}")
    return int(text)


def read(data: bytes, clip: str, annotator: str, labels: list[str], path: str = "gt.txt") -> Read:
    if len(data) > MAX_FILE:
        raise FormatError(path, [f"the file is larger than {MAX_FILE // 2**20} MB"])
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise FormatError(path, ["not UTF-8 text"]) from exc
    bad = Problems()
    tracks: dict[str, Track] = {}
    records = 0
    for n, line in enumerate(text.split("\n"), 1):
        if not line.strip():
            continue
        records += 1
        if records > MAX_RECORDS:
            raise FormatError(path, [f"more than {MAX_RECORDS} rows"])
        cells = [c.strip(WHITE) for c in line.split(",")]
        if len(cells) not in (9, 10):
            bad.add(f"line {n}: expected 9 or 10 values, found {len(cells)}")
            continue
        try:
            frame, obj, flag, cls = (_whole(cells[i], name) for i, name in ((0, "frame"), (1, "id"), (6, "flag"), (7, "class")))
            x, y, w, h = (to_units(c) for c in cells[2:6])
            vis = to_units(cells[8], 1000)
        except ValueError as exc:
            bad.add(f"line {n}: {exc}")
            continue
        if frame > MAX_FRAME:
            bad.add(f"line {n}: frame {frame} is larger than {MAX_FRAME}")
        elif frame < 1 or obj < 1:
            bad.add(f"line {n}: frame and id are 1-based")
        elif max(abs(x), abs(y), abs(w), abs(h)) > COORD_LIMIT:
            bad.add(f"line {n}: a coordinate is out of range")
        elif flag not in (0, 1):
            bad.add(f"line {n}: the 'not ignored' flag must be 0 or 1")
        elif not 1 <= cls <= len(labels):
            bad.add(f"line {n}: class {cls} is not one of the {len(labels)} labels (tracker results are not ground truth)")
        elif not 0 <= vis <= 1000:
            bad.add(f"line {n}: visibility must be between 0 and 1")
        else:
            label, src = labels[cls - 1], str(obj)
            t = tracks.setdefault(src, Track(track_id(clip, annotator, src), src, label))
            extra: tuple[tuple[str, str], ...] = (("visibility", from_units(vis, 1000)),)
            if flag == 0:
                extra += (("ignored", "1"),)
            if len(cells) == 10 and cells[9]:
                if cells[9] not in ("0", "1"):
                    bad.add(f"line {n}: the 'skipped' flag must be 0 or 1")
                    continue
                extra += (("skipped", cells[9]),)
            if t.label != label:
                extra += ((SECOND_LABEL, label),)
            left, top = x - UNIT, y - UNIT
            box = Box(left, top, left + w, top + h)
            t.shapes.append(Shape(frame - 1, box, occluded=vis < 500, extra=tuple(sorted(extra)), src=f"line {n}"))
    if not records:
        bad.add("the file has no rows")
    if bad:
        raise FormatError(path, bad)
    cats = {str(i + 1): name for i, name in enumerate(labels)}
    return Read(Layer(clip, annotator, "mot", list(tracks.values()), {n: [] for n in labels}, cats).normalised())


def _names(layer: Layer, labels: list[str]) -> list[str]:
    extra = {t.label for t in layer.tracks} | {v for t in layer.tracks for s in t.shapes if (v := second_label(s)) is not None}
    return list(labels) + sorted(extra - set(labels))


def write(layer: Layer, labels: list[str], lost: Lost | None = None) -> bytes:
    """Rows sorted by frame, then id. What has no column is counted in `lost`."""
    lost = Lost() if lost is None else lost
    cls = {n: i + 1 for i, n in enumerate(_names(layer, labels))}
    nums = whole_ids([t.src_id for t in layer.tracks], 1)
    native = layer.format == "mot"  # what another format's extras are called means nothing here
    rows: list[tuple[int, int, int, str]] = []
    for t in layer.tracks:
        num = nums[t.src_id]
        if str(num) != t.src_id:
            lost[f"track id {t.src_id!r} is written as {num}"] += 1
        for k, _ in t.extra:
            if not native:
                lost[f"the {k} of a track"] += 1
        for s in t.shapes:
            if s.outside:
                lost["records that say 'outside the view' (MOT has only what is there)"] += 1
                continue
            a = dict(s.extra) if native else {}
            vis = a.get("visibility", "0" if s.occluded else "1")
            if not NUMBER.fullmatch(vis) or not 0 <= to_units(vis, 1000) <= 1000:  # every cell is written from something checked
                raise Unwritable(f"visibility {vis[:20]!r} is not a number between 0 and 1")
            b = s.box
            cells = ",".join(from_units(v) for v in (b.x1 + UNIT, b.y1 + UNIT, b.w, b.h))
            flag = 0 if a.get("ignored") == "1" else 1
            row = f"{s.frame + 1},{num},{cells},{flag},{cls[second_label(s) or t.label]},{vis}"
            if a.get("skipped") in ("0", "1"):
                row += "," + a["skipped"]
            rows.append((s.frame, num, len(rows), row + "\n"))
            if s.polys or s.rle is not None:
                lost["masks (MOT has boxes only)"] += 1
            for k, _ in s.attrs:
                lost[f"attribute {k!r}"] += 1
            for k, _ in s.extra:
                if not native and k != SECOND_LABEL:
                    lost[f"the {k} of a record"] += 1
            if s.occluded != (to_units(vis, 1000) < 500):
                lost["the mark of a hidden object (its visibility says otherwise)"] += 1
            if not s.keyframe:
                lost["the mark of an interpolated record"] += 1
    return "".join(r[3] for r in sorted(rows)).encode("utf-8")


def write_labels(layer: Layer, labels: list[str]) -> bytes:
    names = _names(layer, labels)
    for n in names:
        if bad_text(n) or n != n.strip():
            raise Unwritable(f"the label {n[:40]!r} cannot be a line of labels.txt")
    return ("\n".join(names) + "\n").encode("utf-8")
