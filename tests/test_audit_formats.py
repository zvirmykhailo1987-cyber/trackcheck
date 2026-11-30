# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""What an independent audit found in the readers, the writers and the checks' use of time."""

from __future__ import annotations

import io
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as hs

from trackcheck import cli, detect, media, views
from trackcheck.dataset import build, load_folder, parse_manifest
from trackcheck.formats import MAX_FRAME, Lost, Unwritable, coco, cvat_xml, mot, tables
from trackcheck.formats import rle as masks
from trackcheck.model import Box, FormatError, Layer, Rle, Shape, Track, canonical_json, load_json, to_units

ROOT = Path(__file__).resolve().parents[1]
FRAMES = b"frame,t_us\n" + b"".join(b"%d,%d\n" % (i, i * 40_000) for i in range(100))


def manifest(anns: list[dict[str, Any]], **more: Any) -> bytes:
    clip = {"id": "c", "recording": "r", "split": "train", "width": 480, "height": 270, "frames": "f", "annotations": anns, **more}
    return json.dumps({"format": "trackcheck/dataset/1", "name": "x", "labels": {"a": {}}, "clips": [clip]}).encode()


def ann(fmt: str, path: str = "a", who: str = "pat") -> dict[str, Any]:
    return {"format": fmt, "path": path, "annotator": who, **({"labels": "l"} if fmt == "mot" else {})}


def cvat(shapes: str, tid: str = "0") -> bytes:
    head = "<annotations><version>1.1</version><meta><task><size>100</size></task></meta>"
    return f'{head}<track id="{tid}" label="a">{shapes}</track></annotations>'.encode()


def xbox(frame: Any = 0, **more: Any) -> str:
    vals = {"frame": frame, "xtl": 10, "ytl": 10, "xbr": 90, "ybr": 60, **more}
    return "<box " + " ".join(f'{k}="{v}"' for k, v in vals.items()) + "/>"


def coco_doc(anns: list[dict[str, Any]], images: int = 100, cats: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    ims = [{"id": i, "width": 480, "height": 270, "frame_index": i} for i in range(images)]
    return {"images": ims, "categories": cats or [{"id": 1, "name": "a"}], "annotations": anns}


def an(i: int = 1, **more: Any) -> dict[str, Any]:
    return {"id": i, "image_id": 0, "category_id": 1, "bbox": [1, 1, 5, 5], **more}


def rcoco(anns: list[dict[str, Any]], **kw: Any) -> Layer:
    return coco.read(json.dumps(coco_doc(anns, **kw)).encode(), "c", "pat").layer


def checked(files: dict[str, bytes], anns: list[dict[str, Any]], seconds: float) -> detect.Report:
    """Run the checks and hold them to a time that no honest machine misses by accident."""
    ds = build(manifest(anns), lambda k: files[k])
    t0 = time.perf_counter()
    rep = detect.run(ds)
    assert time.perf_counter() - t0 < seconds, "the checks took too long"
    return rep


# ── C1, M13: far frame numbers ──────────────────────────────────────────────────────────────────────


def test_c1_frame_numbers_beyond_any_clip_are_refused() -> None:
    for far in (MAX_FRAME + 1, 99_999_999_999):
        for read in (
            lambda n=far: cvat_xml.read(cvat(xbox(0) + xbox(n)), "c", "p"),
            lambda n=far: mot.read(b"%d,1,1,1,5,5,1,1,1\n" % (n + 1), "c", "p", ["a"]),
            lambda n=far: coco.read(
                json.dumps({**coco_doc([an()]), "images": [{"id": 0, "width": 9, "height": 9, "frame_index": n}]}).encode(), "c", "p"
            ),
            lambda n=far: tables.read_frames(b"frame,t_us\n0,0\n%d,40000\n" % n),
        ):
            with pytest.raises(FormatError):
                read()


def test_c1_the_time_of_the_checks_does_not_depend_on_frame_numbers() -> None:
    from dataclasses import replace

    data = cvat(xbox(0) + xbox(50) + xbox(60))
    ds = build(manifest([ann("cvat")]), lambda k: {"f": FRAMES, "a": data}[k])
    t = ds.layers[("c", "pat")].tracks[0]
    t.shapes = [replace(s, frame=3 * 10**8 if s.frame == 60 else s.frame) for s in t.shapes]
    ds.clips["c"].frames.append((4 * 10**8, 10**9))  # whatever a reader lets in one day
    t0 = time.perf_counter()
    detect.run(ds)
    assert time.perf_counter() - t0 < 5
    far = cvat(xbox(0) + xbox(50) + xbox(MAX_FRAME))
    rep = checked({"f": FRAMES, "a": far}, [ann("cvat")], 5.0)
    assert [(f.kind, f.first) for f in rep.findings if f.kind == "missing_frame"] == [("missing_frame", MAX_FRAME)]
    wide = b"frame,t_us\n0,0\n%d,40000\n" % MAX_FRAME
    checked({"f": wide, "a": far}, [ann("cvat")], 5.0)


def test_m13_the_timeline_of_a_clip_with_far_frames_stays_small() -> None:
    wide = b"frame,t_us\n0,0\n%d,40000\n" % MAX_FRAME
    ds = build(manifest([ann("cvat")]), lambda k: {"f": wide, "a": cvat(xbox(0))}[k])
    made = views.lanes(ds.clips["c"], ds.layers[("c", "pat")], [], 0)
    assert len(made["jump"]) <= 302 and len(made["ticks"]) <= 13
    assert views.strip(ds.clips["c"], [], {})["marks"] == []


# ── H7: many of something ───────────────────────────────────────────────────────────────────────────


def test_h7_thousands_of_annotations_without_track_id() -> None:
    anns = [an(i, image_id=i % 100, bbox=[(i * 37) % 400, (i * 53) % 200, 40, 30]) for i in range(4000)]
    checked({"f": FRAMES, "a": json.dumps(coco_doc(anns)).encode()}, [ann("coco")], 12.0)


def test_h7_masks_far_larger_than_the_picture_are_not_decoded() -> None:
    side = 5792
    seg = {"size": [side, side], "counts": [0, side * side]}
    anns = [an(i, image_id=i % 100, track_id=i % 7, segmentation=seg) for i in range(400)]
    rep = checked({"f": FRAMES, "a": json.dumps(coco_doc(anns)).encode()}, [ann("coco")], 10.0)
    assert any("the picture is 480x270" in f.message for f in rep.findings)
    runs = f'rle="0,{side * side}" left="0" top="0" width="{side}" height="{side}"'
    shapes = "".join(f'<mask frame="{i}" outside="0" occluded="0" {runs}/>' for i in range(100))
    checked({"f": FRAMES, "a": cvat(shapes)}, [ann("cvat")], 10.0)


def test_h7_large_polygons_are_checked_within_a_budget() -> None:
    pts = ";".join(f"{240 + 100 * math.cos(i / 5000 * 6.283):.2f},{135 + 100 * math.sin(i / 5000 * 6.283):.2f}" for i in range(5000))
    shapes = "".join(f'<polygon frame="{i}" points="{pts}" outside="0" occluded="0"/>' for i in range(60))
    rep = checked({"f": FRAMES, "a": cvat(shapes)}, [ann("cvat")], 25.0)
    assert rep.findings == [] and not any("crossing" in s for s in rep.skipped)  # large, but every edge was looked at
    comb = ";".join(f"{10 if i % 2 else 470},{1 + i * 0.1:.2f}" for i in range(2500)) + ";5,255;478,255;478,0.5"
    shapes = "".join(f'<polygon frame="{i}" points="{comb}" outside="0" occluded="0"/>' for i in range(30))
    rep = checked({"f": FRAMES, "a": cvat(shapes)}, [ann("cvat")], 25.0)
    said = [s for s in rep.skipped if "crossing edges" in s]  # what was left out is said
    assert 0 < int(said[0].split(": ")[1].split()[0]) < 30


@pytest.mark.parametrize("n", [200, 400])
def test_h7_hundreds_of_boxes_by_two_annotators_in_one_frame(n: int) -> None:
    rnd = random.Random(1)

    def rows() -> bytes:
        return b"".join(b"1,%d,%d,%d,40,30,1,1,1\n" % (i, rnd.randint(1, 430), rnd.randint(1, 230)) for i in range(1, n + 1))

    rep = checked({"f": FRAMES, "a": rows(), "b": rows(), "l": b"a\n"}, [ann("mot"), ann("mot", "b", "quinn")], 12.0)
    assert (n > 250) == any("boxes in one frame" in s for s in rep.skipped)


def test_h7_hundreds_of_tracks_all_along() -> None:
    rows = b"".join(
        b"%d,%d,%d,%d,20,20,1,1,1\n" % (f + 1, i, 1 + (i * 23) % 450, 1 + (i * 7) % 240) for f in range(100) for i in range(1, 121)
    )
    checked({"f": FRAMES, "a": rows, "l": b"a\n"}, [ann("mot")], 40.0)


def test_h7_one_kind_of_finding_is_listed_only_so_often() -> None:
    rows = "".join(xbox(i % 100, xtl=-50 - i, xbr=40) for i in range(3000))
    rep = checked({"f": FRAMES, "a": cvat(rows)}, [ann("cvat")], 20.0)
    assert len([f for f in rep.findings if f.kind == "box_outside"]) <= 400
    anns = [an(i, image_id=i % 100, track_id=i, bbox=[-50, 1, 5, 5]) for i in range(900)]
    rep = checked({"f": FRAMES, "a": json.dumps(coco_doc(anns)).encode()}, [ann("coco")], 20.0)
    assert len([f for f in rep.findings if f.kind == "box_outside"]) == 400
    assert any("only the first 400" in s for s in rep.skipped)


# ── H5, M3: what a number, a name and a JSON file may be ────────────────────────────────────────────


@pytest.mark.parametrize(
    "text",
    ["1e9999999", "1e-9999999", "1_0", "٣", "²", "１２", "NaN", "Infinity", "-inf", "0x10", "", " ", "1 0", "--1", "1.", "9" * 20, "\n1"],
)
def test_h5_m3_only_ordinary_numbers_are_numbers(text: str) -> None:
    if text == "1.":
        assert to_units(text) == 100
        return
    with pytest.raises(ValueError):
        to_units(text)
    if text.startswith(chr(10)):
        return  # inside an XML attribute a line break is a space, and so it is everywhere in XML
    for read in (
        lambda: cvat_xml.read(cvat(xbox(xtl=text)), "c", "p"),
        lambda: mot.read(f"1,1,{text},1,5,5,1,1,1\n".encode(), "c", "p", ["a"]),
    ):
        with pytest.raises(FormatError):
            read()


def test_h5_numbers_of_thousands_of_digits() -> None:
    for value in (10**4000, 10**13, 1e300):
        with pytest.raises(FormatError):
            coco.read(json.dumps(coco_doc([an(bbox=[value, 1, 1, 1])])).encode(), "c", "p")
    with pytest.raises(FormatError):
        coco.read(b'{"images": [' + b"9" * 6000 + b"]}", "c", "p")
    assert to_units(10**12, 1) == 10**12


@pytest.mark.parametrize(
    "data",
    [
        b'{"a": 1, "a": 2}',
        b'{"a": NaN}',
        b'{"a": -Infinity}',
        b'{"a": "\\ud800"}',
        b'{"\\udc00": 1}',
        b"\xff\xfe",
        b"[" * 200_000,
        b"[" * 60 + b"]" * 60,
        b'{"a":' * 5_000 + b"1" + b"}" * 5_000,
        b"",
    ],
)
def test_h5_m3_json_is_read_strictly(data: bytes) -> None:
    with pytest.raises(FormatError):
        load_json(data, "x.json")
    for read in (lambda: coco.read(data, "c", "p"), lambda: parse_manifest(data)):
        with pytest.raises(FormatError):
            read()


@pytest.mark.parametrize("field", ["id", "recording", "split", "width", "height", "frames", "annotations", "media"])
@pytest.mark.parametrize("value", [[], {}, None, 1.5, True, "c\n", "\ud800", 10**50])
def test_h5_a_manifest_of_wrong_types_is_refused_not_a_crash(field: str, value: Any) -> None:
    if (field, value) in (("annotations", []), ("media", None)):
        return
    doc = json.loads(manifest([]))
    doc["clips"][0][field] = value
    with pytest.raises(FormatError):
        parse_manifest(json.dumps(doc).encode())


def test_h5_annotation_entries_of_wrong_types() -> None:
    for bad in ({"format": []}, {"annotator": []}, {"annotator": "p\n"}, {"path": {}}, {"path": "../x"}, {"format": "yolo"}):
        with pytest.raises(FormatError):
            parse_manifest(manifest([{**ann("cvat"), **bad}]))
    with pytest.raises(FormatError):  # Pat and pat are one person
        parse_manifest(manifest([ann("cvat"), ann("cvat", "b", "PAT")]))


@given(hs.binary(max_size=300) | hs.text(max_size=200).map(lambda s: s.encode("utf-8", "surrogatepass")))
@settings(max_examples=300, deadline=None)
def test_h5_no_reader_crashes_on_anything(data: bytes) -> None:
    for read in (
        lambda: coco.read(data, "c", "p"),
        lambda: cvat_xml.read(data, "c", "p"),
        lambda: mot.read(data, "c", "p", ["a"]),
        lambda: mot.read_labels(data),
        lambda: parse_manifest(data),
        lambda: tables.read_frames(data),
        lambda: tables.read_kinematics(data),
    ):
        try:
            read()
        except FormatError:
            pass


json_values = hs.recursive(
    hs.none() | hs.booleans() | hs.integers(-(10**20), 10**20) | hs.floats(allow_nan=False) | hs.text(max_size=8),
    lambda x: hs.lists(x, max_size=3) | hs.dictionaries(hs.sampled_from(["id", "image_id", "bbox", "segmentation", "x"]), x, max_size=3),
    max_leaves=8,
)


@given(
    hs.dictionaries(
        hs.sampled_from(["id", "image_id", "category_id", "bbox", "segmentation", "area", "track_id", "attributes", "score", "iscrowd"]),
        json_values,
    )
)
@settings(max_examples=300, deadline=None)
def test_h5_no_coco_annotation_crashes_the_reader(fields: dict[str, Any]) -> None:
    doc = coco_doc([{**an(), **fields}])
    try:
        layer = coco.read(json.dumps(doc).encode(), "c", "p").layer
    except FormatError:
        return
    canonical_json(layer.as_dict())
    again = coco.read(coco.write(layer, 480, 270, list(range(100)), ["a"]), "c", "p").layer
    assert [t.src_id for t in again.tracks] == [t.src_id for t in layer.tracks]


@pytest.mark.parametrize(
    ("name", "frame"),
    [
        ("img_1700000000005.png", None),
        ("frame_000012.png", 12),
        ("video_2_frame7.jpg", 7),
        ("a/1234567890.png", None),
        ("7.٣", None),
        ("x٣.png", None),
    ],
)
def test_m3_a_frame_number_is_the_whole_number(name: str, frame: int | None) -> None:
    doc = {**coco_doc([an()]), "images": [{"id": 0, "width": 9, "height": 9, "file_name": name}]}
    if frame is None:
        with pytest.raises(FormatError, match="no frame number"):
            coco.read(json.dumps(doc).encode(), "c", "p")
    else:
        assert coco.read(json.dumps(doc).encode(), "c", "p").layer.tracks[0].shapes[0].frame == frame


def test_m3_what_a_cvat_file_says_besides_is_kept_and_mentioned() -> None:
    r = cvat_xml.read(cvat(xbox(outsid="1", z_order="3")), "c", "p")
    assert r.warnings == ["box: 'outsid' is kept but not used"]
    out = cvat_xml.write(r.layer, 480, 270, "n", 1).decode()
    assert 'outsid="1"' in out and 'z_order="3"' in out


def test_a_track_that_changes_shape_type_is_mentioned() -> None:
    """A live CVAT 2.83.0 imported a track that went from polygon to box, then failed to export the task
    (NotImplementedError; evals/results/cvat-live.json). The file is still read, and the track is named."""
    poly = '<polygon frame="0" points="10,10;90,10;90,60" outside="0" occluded="0" keyframe="1"/>'
    r = cvat_xml.read(cvat(poly + xbox(1, outside=0, occluded=0, keyframe=1), "7"), "c", "p")
    assert r.warnings == [
        "1 track(s) change shape type mid-track (first: id=7); CVAT 2.83 imports such a track, then cannot export the task"
    ]
    assert [bool(s.polys) for s in r.layer.tracks[0].shapes] == [True, False]
    same = cvat_xml.read(cvat(xbox(0) + xbox(1)), "c", "p")
    assert same.warnings == []


@pytest.mark.parametrize(
    "bad",
    [
        '<box frame="0" xtl="1" ytl="1" xbr="9" ybr="9"><attribute name="k">1</attribute><attribute name="k">2</attribute></box>',
        '<box frame="0" xtl="1" ytl="1" xbr="9" ybr="9"><attribute name="k"><b/></attribute></box>',
        '<box frame="0" xtl="1" ytl="1" xbr="9" ybr="9"><attribute name="">1</attribute></box>',
        '<box frame="0&#10;" xtl="1" ytl="1" xbr="9" ybr="9"/>',
        '<box frame="٣" xtl="1" ytl="1" xbr="9" ybr="9"/>',
    ],
)
def test_m3_cvat_oddities_are_refused(bad: str) -> None:
    with pytest.raises(FormatError):
        cvat_xml.read(cvat(bad), "c", "p")


def test_m3_labels_declared_twice_and_rows_with_a_strange_flag() -> None:
    labels = "<labels><label><name>a</name></label><label><name>a</name></label></labels>"
    data = f"<annotations><version>1.1</version><meta><task>{labels}</task></meta></annotations>".encode()
    with pytest.raises(FormatError, match="declared twice"):
        cvat_xml.read(data, "c", "p")
    with pytest.raises(FormatError, match="skipped"):
        mot.read(b"1,1,1,1,5,5,1,1,1,HELLO\n", "c", "p", ["a"])
    with pytest.raises(FormatError, match="twice"):
        mot.read_labels(b"a\nb\na\n")


# polygons in hundredths of a pixel
TOUCH = (0, 0, 1000, 1000, 2000, 0, 2000, 2000, 1000, 1000, 0, 2000)
THROUGH = (0, 0, 1000, 1000, 2000, 2000, 2000, 0, 1000, 1000, 0, 2000)
BOW = (0, 0, 2000, 2000, 2000, 0, 0, 2000)
ON_EDGE_TOUCH = (0, 0, 4000, 0, 4000, 2000, 2000, 0, 0, 2000)
ON_EDGE_THROUGH = (0, 0, 4000, 0, 4000, 2000, 2000, 0, 1500, -1000, 1000, 0, 0, 2000)
SPIKE = (0, 0, 1000, 0, 1000, 1000, 1000, 3000, 1000, 1000, 0, 1000)


@pytest.mark.parametrize(
    ("poly", "crosses"),
    [
        (TOUCH, False),
        (THROUGH, True),
        (BOW, True),
        (ON_EDGE_TOUCH, False),
        (ON_EDGE_THROUGH, True),
        (SPIKE, False),
        ((0, 0, 1000, 0, 1000, 1000, 0, 1000), False),
    ],
)
def test_m3_an_outline_that_goes_through_itself_in_a_corner(poly: tuple[int, ...], crosses: bool) -> None:
    n = len(poly) // 2
    for k in range(n):  # whatever corner it starts from, and in both directions
        pts = [poly[2 * ((i + k) % n) : 2 * ((i + k) % n) + 2] for i in range(n)]
        for order in (pts, pts[::-1]):
            flat = tuple(v for p in order for v in p)
            assert (masks.self_crossing(flat) is not None) is crosses, flat
            assert ("cross" in masks.polygon_problem(flat)) is crosses


@given(hs.lists(hs.tuples(hs.integers(0, 6), hs.integers(0, 6)), min_size=3, max_size=8))
@settings(max_examples=400, deadline=None)
def test_proper_crossings_agree_with_the_plain_definition(pts: list[tuple[int, int]]) -> None:
    flat = tuple(v for p in pts for v in p)
    n = len(pts)
    side = lambda o, p, q: (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])
    sign = lambda v: (v > 0) - (v < 0)
    plain = False
    for i in range(n):
        for j in range(i + 1, n):
            a, b, c, d = pts[i], pts[(i + 1) % n], pts[j], pts[(j + 1) % n]
            if sign(side(c, d, a)) * sign(side(c, d, b)) < 0 and sign(side(a, b, c)) * sign(side(a, b, d)) < 0:
                plain = True
    found = masks.self_crossing(flat)
    assert found is not None if plain else True


@given(hs.integers(1, 12), hs.integers(1, 12), hs.randoms(use_true_random=False), hs.sampled_from(["col", "row"]))
@settings(max_examples=200, deadline=None)
def test_bounds_of_a_mask_come_out_of_its_runs(h: int, w: int, rnd: random.Random, order: str) -> None:
    m = np.array([[rnd.random() < 0.3 for _ in range(w)] for _ in range(h)])
    got = masks.bounds(masks.from_array(m, order, 5, 7))
    if not m.any():
        assert got is None
        return
    ys, xs = np.flatnonzero(m.any(axis=1)), np.flatnonzero(m.any(axis=0))
    assert got == Box((xs[0] + 5) * 100, (ys[0] + 7) * 100, (xs[-1] + 6) * 100, (ys[-1] + 8) * 100)


# ── M2: nothing is lost in silence ──────────────────────────────────────────────────────────────────


def test_m2_coco_goes_round_with_everything_it_said() -> None:
    doc = {
        "images": [{"id": 77, "width": 480, "height": 270, "file_name": "v1/img_5.jpg"}],
        "categories": [{"id": 4, "name": "a"}],
        "annotations": [
            {"id": 900, "image_id": 77, "category_id": 4, "track_id": "01", "bbox": [1, 1, 5, 5], "iscrowd": 1, "score": 0.3},
            {
                "id": 901,
                "image_id": 77,
                "category_id": 4,
                "track_id": 1,
                "bbox": [2, 2, 6, 6],
                "attributes": {"n": 3, "ok": True, "t": "x"},
                "segmentation": [[2, 2, 8, 2, 8, 8]],
                "area": 17.5,
            },
            {"id": 902, "image_id": 77, "category_id": 4, "bbox": [3, 3, 6, 6], "attributes": {"occluded": False}},
        ],
    }
    layer = coco.read(json.dumps(doc).encode(), "c", "p").layer
    assert sorted((t.src_id, len(t.shapes)) for t in layer.tracks) == [("01", 1), ("1", 1), ("a902", 1)]
    lost = Lost()
    back = json.loads(coco.write(layer, 480, 270, [5], ["a"], lost))
    assert not lost and back["images"][0]["id"] == 77 and back["images"][0]["file_name"] == "v1/img_5.jpg"
    by = {a["id"]: a for a in back["annotations"]}
    for a in doc["annotations"]:
        got = by[a["id"]]  # type: ignore[index]
        for k, v in a.items():  # type: ignore[attr-defined]
            assert got[k] == v, k
        assert ("track_id" in got) == ("track_id" in a)
    again = coco.read(coco.write(layer, 480, 270, [5], ["a"]), "c", "p").layer
    assert canonical_json(again.as_dict()) == canonical_json(layer.as_dict())


def test_m2_ids_that_only_look_alike_stay_apart() -> None:
    with pytest.raises(FormatError, match="a number here and a text elsewhere"):
        rcoco([an(1, track_id="1"), an(2, track_id=1, image_id=1)])
    with pytest.raises(FormatError, match="appears twice"):
        rcoco([an(1), an(1, image_id=1)])
    with pytest.raises(FormatError, match="twice"):  # 7 and 07 are one whole number in CVAT
        cvat_xml.read(
            cvat(xbox(), "7").replace(b"</annotations>", f'<track id="07" label="a">{xbox(1)}</track></annotations>'.encode()), "c", "p"
        )
    layer = rcoco(
        [an(1, track_id="01"), an(2, track_id="1", image_id=1), an(3, track_id="²", image_id=2), an(4, track_id="left", image_id=3)]
    )
    for data, read in (
        (cvat_xml.write(layer, 480, 270, "n", 4), lambda d: cvat_xml.read(d, "c", "p").layer),
        (mot.write(layer, ["a"]), lambda d: mot.read(d, "c", "p", ["a"]).layer),
        (coco.write(layer, 480, 270, list(range(100)), ["a"]), lambda d: coco.read(d, "c", "p").layer),
    ):
        assert len(read(data).tracks) == 4
    zero = cvat_xml.read(
        cvat(xbox(), "0").replace(b"</annotations>", f'<track id="100000" label="a">{xbox(1)}</track></annotations>'.encode()), "c", "p"
    ).layer
    assert len(mot.read(mot.write(zero, ["a"]), "c", "p", ["a"]).layer.tracks) == 2


def test_m2_names_that_would_break_another_format_are_refused_at_the_door() -> None:
    for name in ("first\nline", "a\x01", "", " ", "x" * 300):
        with pytest.raises(FormatError):
            rcoco([an()], cats=[{"id": 1, "name": name}])
    with pytest.raises(FormatError):
        rcoco([an(attributes={"k": "a\x01b"})])
    with pytest.raises(FormatError):
        rcoco([an(attributes={"k\n": "a"})])
    with pytest.raises(FormatError):
        rcoco([an(attributes={"k": {"deep": 1}})])
    with pytest.raises(FormatError):
        rcoco([an()], cats=[{"id": 1, "name": "a"}, {"id": 2, "name": "a"}])


def test_m2_an_attribute_called_visibility_cannot_write_rows() -> None:
    layer = rcoco([an(track_id=1, attributes={"visibility": "1\n9,99,1,1,50,50,1,1,1"})])
    lost = Lost()
    rows = mot.write(layer, ["a"], lost).decode().splitlines()
    assert len(rows) == 1 and lost["attribute 'visibility'"] == 1
    forged = Layer("c", "p", "mot", [Track("t", "1", "a", [Shape(0, Box(0, 0, 100, 100), extra=(("visibility", "1\n9,9"),))])])
    with pytest.raises(Unwritable):
        mot.write(forged, ["a"])


def test_m2_a_label_labels_txt_cannot_hold_is_not_written() -> None:
    layer = rcoco([an(track_id=1, category_id=2)], cats=[{"id": 1, "name": " "}, {"id": 2, "name": "b"}])
    with pytest.raises(Unwritable):
        mot.write_labels(layer, [" ", "b"])
    bad = Layer("c", "p", "coco", [Track("t", "1", "a\x01", [Shape(0, Box(0, 0, 100, 100))])])
    with pytest.raises(Unwritable):
        cvat_xml.write(bad, 10, 10, "n", 1)


def test_m2_masks_go_from_one_format_to_the_other_pixel_by_pixel() -> None:
    m = np.zeros((270, 480), bool)
    m[20:60, 30:90] = True
    m[30:40, 50:60] = False
    col = masks.from_array(m)
    layer = Layer("c", "p", "coco", [Track("t", "1", "a", [Shape(0, Box(3000, 2000, 9000, 6000), rle=col)])])
    lost = Lost()
    s = cvat_xml.read(cvat_xml.write(layer, 480, 270, "n", 1, lost=lost), "c", "p").layer.tracks[0].shapes[0]
    assert not lost and s.rle is not None and (s.rle.left, s.rle.top, s.rle.order) == (30, 20, "row")
    back, cut = masks.to_picture(s.rle, 480, 270)
    assert back == col and not cut
    native = cvat_xml.read(cvat_xml.write(layer, 480, 270, "n", 1), "c", "p").layer
    again = coco.read(coco.write(native, 480, 270, [0], ["a"]), "c", "p").layer.tracks[0].shapes[0]
    assert again.rle == col
    whole, cut = masks.to_picture(Rle(40, 40, (0, 1600), "row", 460, 250), 480, 270)
    assert whole is not None and cut and masks.area(whole) == 20 * 20
    assert masks.to_picture(Rle(40, 40, (0, 1600), "row", 900, 900), 480, 270) == (None, False)
    assert masks.to_picture(Rle(40, 40, (0, 7), "row"), 480, 270) == (None, False)


def test_m2_polygons_one_format_has_no_word_for() -> None:
    parts = rcoco([an(track_id=1, segmentation=[[1, 1, 40, 1, 40, 40], [50, 50, 90, 50, 90, 90]], bbox=[1, 1, 89, 89])])
    lost = Lost()
    s = cvat_xml.read(cvat_xml.write(parts, 480, 270, "n", 1, lost=lost), "c", "p").layer.tracks[0].shapes[0]
    assert lost["objects of several polygons, written as one mask"] == 1 and s.rle is not None
    assert 1500 < masks.area(s.rle) < 1800  # both triangles
    odd = rcoco([an(track_id=1, segmentation=[[1, 1, 2, 2, 3]])])
    lost = Lost()
    s = cvat_xml.read(cvat_xml.write(odd, 480, 270, "n", 1, lost=lost), "c", "p").layer.tracks[0].shapes[0]
    assert s.polys == () and lost["polygons that are not polygons (the box is kept)"] == 1
    broken = Layer("c", "p", "coco", [Track("t", "1", "a", [Shape(0, Box(0, 0, 100, 100), rle=Rle(9, 9, (5, 5)))])])
    lost = Lost()
    cvat_xml.write(broken, 480, 270, "n", 1, lost=lost)
    assert lost["masks that cannot be decoded (the box is kept)"] == 1


def test_m2_a_broken_cvat_polygon_goes_back_as_it_was() -> None:
    data = cvat('<polygon frame="0" points="1.00,2.00;3.00,4.00" outside="0" occluded="0" keyframe="1"/>')
    out = cvat_xml.write(cvat_xml.read(data, "c", "p").layer, 480, 270, "n", 1)
    assert b'points="1.00,2.00;3.00,4.00"' in out


def test_m2_a_label_of_a_frame_the_clip_does_not_have_is_exported_too() -> None:
    layer = cvat_xml.read(cvat(xbox(0) + xbox(150)), "c", "p").layer
    doc = json.loads(coco.write(layer, 480, 270, list(range(100)), ["a"]))
    assert sorted(i["frame_index"] for i in doc["images"])[-1] == 150 and len(doc["annotations"]) == 2


@given(hs.text(max_size=12), hs.text(max_size=20))
@settings(max_examples=200, deadline=None)
def test_m2_any_attribute_a_reader_lets_in_can_be_written_by_every_format(key: str, value: str) -> None:
    try:
        layer = rcoco([an(track_id=1, attributes={key: value})])
    except FormatError:
        return
    if key == "occluded":
        return
    s = cvat_xml.read(cvat_xml.write(layer, 480, 270, "n", 1), "c", "p").layer.tracks[0].shapes[0]
    assert key == "label" or dict(s.attrs) == {key: value.strip()} or value != value.strip()
    assert len(mot.write(layer, ["a"]).splitlines()) == 1
    assert json.loads(coco.write(layer, 480, 270, [0], ["a"]))["annotations"][0].get("attributes", {}).get(key, value) == value


# ── H4: pictures that are not pictures ──────────────────────────────────────────────────────────────


def picture(seed: int, w: int = 160, h: int = 90) -> Any:
    return np.random.default_rng(seed).integers(0, 255, (h, w, 3)).astype(np.uint8)


def with_media(root: Path, images: dict[int, Any], n: int = 20) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "f").write_bytes(b"frame,t_us\n" + b"".join(b"%d,%d\n" % (i, i * 40_000) for i in range(n)))
    doc = json.loads(manifest([], media="m.zip"))
    doc["clips"][0] |= {"width": 160, "height": 90}
    (root / "dataset.json").write_text(json.dumps(doc), encoding="utf-8")
    media.write_zip(root / "m.zip", images)
    return root


def rewrite(z: Path, fn: Any, method: int = zipfile.ZIP_DEFLATED) -> None:
    with zipfile.ZipFile(z) as f:
        rows = [(i.filename, f.read(i)) for i in f.infolist()]
    with zipfile.ZipFile(z, "w", method) as f:
        for name, data in rows:
            f.writestr(name, fn(name, data))


def missing(root: Path) -> list[tuple[int, int, str]]:
    return [(f.first, f.last, f.message) for f in detect.run(load_folder(root)).findings if f.kind == "missing_frame"]


def test_h4_every_picture_is_decoded_once(tmp_path: Path) -> None:
    root = with_media(tmp_path / "ok", {i: picture(i) for i in range(20)})
    assert missing(root) == []
    rewrite(root / "m.zip", lambda n, d: b"garbage, not a picture" * 20 if "00000" in n else d)
    ((a, b, said),) = missing(root)
    assert (a, b) == (0, 9) and "cannot be read" in said


def test_h4_a_truncated_picture_and_one_of_another_size(tmp_path: Path) -> None:
    root = with_media(tmp_path / "cut", {i: picture(i) for i in range(20)})
    rewrite(root / "m.zip", lambda n, d: d[:60] if n.endswith("07.png") else media.png(picture(1, 80, 45)) if n.endswith("11.png") else d)
    assert [(a, b) for a, b, _ in missing(root)] == [(7, 7), (11, 11)]


def test_h4_compressed_data_that_is_damaged(tmp_path: Path) -> None:
    root = with_media(tmp_path / "zl", {i: picture(i) for i in range(20)})
    rewrite(root / "m.zip", lambda n, d: d)
    raw = bytearray((root / "m.zip").read_bytes())
    at = 0
    while (at := raw.find(b"PK\x03\x04", at)) >= 0:
        raw[at + 53 : at + 83] = bytes([255]) * 30  # from the first byte of the compressed data on: no such block type
        at += 4
    (root / "m.zip").write_bytes(raw)
    assert [(a, b) for a, b, _ in missing(root)] == [(0, 19)]


def test_h5_an_encrypted_zip_is_said_to_be_one(tmp_path: Path) -> None:
    root = with_media(tmp_path / "enc", {i: picture(i) for i in range(20)})
    raw = bytearray((root / "m.zip").read_bytes())
    for mark, off in ((b"PK\x03\x04", 6), (b"PK\x01\x02", 8)):
        at = 0
        while (at := raw.find(mark, at)) >= 0:
            raw[at + off] |= 1
            at += 4
    (root / "m.zip").write_bytes(raw)
    found = detect.run(load_folder(root)).findings
    assert [(f.kind, f.confidence, "encrypted" in f.evidence[0]) for f in found] == [("missing_frame", "sure", True)]
    assert cli.run(["check", str(root)]) == 1


@pytest.mark.parametrize("method", [zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA])
def test_h4_other_compressions_are_read_or_reported(tmp_path: Path, method: int) -> None:
    root = with_media(tmp_path / str(method), {i: picture(i) for i in range(20)})
    rewrite(root / "m.zip", lambda n, d: d, method)
    assert missing(root) == []
    raw = (root / "m.zip").read_bytes()
    (root / "m.zip").write_bytes(raw.replace(raw[200:260], b"\x00" * 60, 1))
    assert len(missing(root)) <= 1  # damaged, not a crash


def test_h4_sizes_are_read_from_the_header() -> None:
    import cv2

    for w, h in ((160, 90), (33, 517)):
        assert media.picture_size(media.png(picture(1, w, h))) == (w, h)
        ok, jpg = cv2.imencode(".jpg", picture(1, w, h))
        assert ok and media.picture_size(jpg.tobytes()) == (w, h)
    for bad in (
        b"",
        b"\xff\xd8",
        b"\xff\xd8\xff\xe0\x00\x10",
        b"\x89PNG\r\n\x1a\n",
        b"GIF89a" * 9,
        b"\xff\xd8\xff\xff\xff\xff",
        b"\xff\xd8ab" * 9,
    ):
        assert media.picture_size(bad) is None


def test_m3_a_picture_whose_number_is_too_long_is_refused(tmp_path: Path) -> None:
    with zipfile.ZipFile(tmp_path / "m.zip", "w") as z:
        z.writestr("img_1700000000005.png", b"x")
    with pytest.raises(media.MediaError, match="no usable frame number"):
        media.ZipFrames(tmp_path / "m.zip")


def test_a_video_of_another_size_is_not_read_as_this_clip(tmp_path: Path) -> None:
    import cv2

    p = tmp_path / "v.avi"
    out = cv2.VideoWriter(str(p), cv2.VideoWriter.fourcc(*"MJPG"), 25, (160, 90))
    for i in range(6):
        out.write(picture(i))
    out.release()
    assert media.open_media(p, list(range(6)), (160, 90)).get(2) is not None
    assert media.open_media(p, list(range(6)), (320, 180)).get(2) is None


def test_m4_the_same_media_under_two_names_is_a_leak_for_check_and_for_the_store(tmp_path: Path) -> None:
    from trackcheck.store import Store

    root = with_media(tmp_path / "leak", {i: picture(1) for i in range(20)})
    shutil.copy(root / "m.zip", root / "n.zip")
    doc = json.loads((root / "dataset.json").read_text(encoding="utf-8"))
    other = {**doc["clips"][0], "id": "d", "recording": "s", "split": "test", "media": "n.zip"}
    doc["clips"].append(other)
    (root / "dataset.json").write_text(json.dumps(doc), encoding="utf-8")
    here = [f.kind for f in detect.run(load_folder(root)).findings]
    st = Store(tmp_path / "s")
    assert here == [f.kind for f in st.findings(st.import_folder(root, "sam").id)] == ["leakage"]


# ── the command line ────────────────────────────────────────────────────────────────────────────────


def command(*args: Any, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[bytes]:
    full = {**os.environ, "PYTHONPATH": str(ROOT / "src"), **(env or {})}
    return subprocess.run([sys.executable, "-m", "trackcheck.cli", *map(str, args)], capture_output=True, env=full, check=False)


def test_h5_a_crash_does_not_look_like_a_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def boom(*_: Any) -> Any:
        raise ZeroDivisionError("by accident")

    monkeypatch.setattr(cli, "load_folder", boom)
    assert cli.run(["check", str(tmp_path)]) == 3 and "internal error" in capsys.readouterr().err
    monkeypatch.setenv("TRACKCHECK_DEBUG", "1")
    with pytest.raises(ZeroDivisionError):
        cli.run(["check", str(tmp_path)])


def test_m14_a_console_of_another_code_page_gets_the_whole_report(tmp_path: Path) -> None:
    (tmp_path / "f").write_bytes(FRAMES)
    (tmp_path / "a").write_bytes(cvat(xbox()).replace(b'label="a"', 'label="拡大鏡"'.encode()))
    (tmp_path / "dataset.json").write_bytes(manifest([ann("cvat")]))
    done = command("check", tmp_path, env={"PYTHONIOENCODING": "cp1251", "PYTHONUTF8": "0"})
    assert done.returncode == 1 and b"schema" in done.stdout and b"Traceback" not in done.stderr and b"findings in" in done.stdout


def test_a_folder_that_cannot_be_read_leaves_no_store(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "dataset.json").write_text("[1", encoding="utf-8")
    assert cli.run(["init", str(tmp_path / "store"), str(tmp_path / "src")]) == 2
    assert not (tmp_path / "store").exists()


@pytest.mark.parametrize(
    ("flag", "value"), [("--clips", 0), ("--clips", 1), ("--clips", 99), ("--frames", 5), ("--frames", 20), ("--frames", 10**9)]
)
def test_a_synthetic_set_too_small_or_too_large_is_refused(tmp_path: Path, flag: str, value: int) -> None:
    assert cli.run(["synth", str(tmp_path / "out"), flag, str(value)]) == 2 and not (tmp_path / "out").exists()


def test_the_smallest_synthetic_set_works(tmp_path: Path) -> None:
    assert cli.run(["synth", str(tmp_path / "out"), "--clips", "2", "--frames", "60", "--seed", "3"]) == 0
    assert (tmp_path / "out" / "dataset" / "dataset.json").is_file()


def test_a_naive_look_at_far_frames_ends_too() -> None:
    from trackcheck import baseline

    ds = build(manifest([ann("cvat")]), lambda k: {"f": FRAMES, "a": cvat(xbox(0) + xbox(MAX_FRAME))}[k])
    t0 = time.perf_counter()
    baseline.run(ds)
    assert time.perf_counter() - t0 < 3


def test_readers_warn_in_one_line_each() -> None:
    out = io.StringIO()
    print(*coco.read(json.dumps(coco_doc([an(zzz=1)])).encode(), "c", "p").warnings, sep="\n", file=out)
    assert len(out.getvalue().splitlines()) == 2
