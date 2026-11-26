# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
from __future__ import annotations

import json
from dataclasses import replace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from trackcheck.formats import Lost, coco, cvat_xml, mot, tables
from trackcheck.formats.rle import from_array
from trackcheck.model import Box, FormatError, Layer, Rle, Sample, Shape, Track, track_id

NAMES = ["hook", "probe", "roller & <co>"]
coord = st.integers(0, 40_000)


def a_box(w: int, h: int) -> st.SearchStrategy[Box]:
    return st.builds(lambda x, y, dx, dy: Box(x, y, x + dx, y + dy), coord, coord, st.integers(1, w), st.integers(1, h))


def layers(fmt: str) -> st.SearchStrategy[Layer]:
    def build(tracks: list[tuple[str, list[tuple[int, Box, bool, bool]]]]) -> Layer:
        la = Layer("c1", "ann-a", fmt, declared={n: [] for n in NAMES})
        if fmt != "cvat":
            la.categories = {str(i + 1): n for i, n in enumerate(NAMES)}
        for i, (label, shapes) in enumerate(tracks, 1):
            t = Track(track_id("c1", "ann-a", str(i)), str(i), label)
            for f, b, occ, out in shapes:
                if fmt == "cvat":
                    t.shapes.append(Shape(f, b, outside=out, occluded=occ, keyframe=not occ))
                elif fmt == "coco":
                    t.shapes.append(Shape(f, b, occluded=occ))
                else:
                    t.shapes.append(Shape(f, b, occluded=occ, extra=(("visibility", "0.3" if occ else "1"),)))
            la.tracks.append(t)
        return la.normalised()

    shape = st.tuples(st.integers(0, 30), a_box(9000, 9000), st.booleans(), st.booleans())
    return st.lists(st.tuples(st.sampled_from(NAMES), st.lists(shape, min_size=1, max_size=6)), min_size=1, max_size=4).map(build)


def same(a: Layer, b: Layer) -> None:
    strip = lambda la: [(t.id, t.label, [replace(s, src="", area=None, extra=()) for s in t.shapes]) for t in la.tracks]
    assert strip(a) == strip(b)


@settings(deadline=None)
@given(layers("cvat"))
def test_cvat_round_trip(la: Layer) -> None:
    data = cvat_xml.write(la, 480, 270, "n & <m>", 31)
    back = cvat_xml.read(data, "c1", "ann-a").layer
    same(la, back)
    assert back.declared_size == 31 and set(back.declared) == set(NAMES)
    assert cvat_xml.write(back, 480, 270, "n & <m>", 31) == data


@settings(deadline=None)
@given(layers("coco"))
def test_coco_round_trip(la: Layer) -> None:
    data = coco.write(la, 480, 270, list(range(31)), NAMES)
    back = coco.read(data, "c1", "ann-a").layer
    same(la, back)
    assert back.categories == la.categories
    assert coco.write(back, 480, 270, list(range(31)), NAMES) == data


@settings(deadline=None)
@given(layers("mot"))
def test_mot_round_trip(la: Layer) -> None:
    data = mot.write(la, NAMES)
    back = mot.read(data, "c1", "ann-a", mot.read_labels(mot.write_labels(la, NAMES))).layer
    same(la, back)
    assert mot.write(back, NAMES) == data


def test_category_ids_of_the_source_survive_an_export() -> None:
    la = Layer("c1", "a", "coco", [Track("t", "1", "hook", [Shape(0, Box(0, 0, 100, 100))])], categories={"1": "roller", "5": "hook"})
    doc_ = json.loads(coco.write(la, 10, 10, [0], ["hook", "probe", "roller"]))
    assert {c["id"]: c["name"] for c in doc_["categories"]} == {1: "roller", 5: "hook", 6: "probe"}
    assert doc_["annotations"][0]["category_id"] == 5


def test_mot_is_one_based_as_documented() -> None:
    # the row in CVAT's documentation of the format
    r = mot.read(b"1,1,1363,569,103,241,1,1,0.86014\n", "c", "a", ["cat"]).layer
    s = r.tracks[0].shapes[0]
    assert s.frame == 0
    assert s.box == Box(136200, 56800, 146500, 80900)
    assert dict(s.extra)["visibility"] == "0.86" and not s.occluded and s.attrs == ()
    assert mot.read(b"1,1,1,1,5,5,0,1,0.2,\n", "c", "a", ["cat"]).layer.tracks[0].shapes[0].extra == (
        ("ignored", "1"),
        ("visibility", "0.2"),
    )


@pytest.mark.parametrize(
    ("row", "says"),
    [
        ("1,1,1,1,5,5,1,1", "found 8"),
        ("0,1,1,1,5,5,1,1,1", "1-based"),
        ("1,1,1,1,5,5,1,-1,-1", "class -1"),
        ("1,1,1,1,5,5,1,3,1", "class 3"),
        ("1,1,1,1,5,5,2,1,1", "flag"),
        ("1,1,1,1,5,5,1,1,1.5", "visibility"),
        ("1,1,x,1,5,5,1,1,1", "not a number"),
        ("1.5,1,1,1,5,5,1,1,1", "whole number"),
        ("1,1,1e9,1,5,5,1,1,1", "out of range"),
        ("", "no rows"),
    ],
)
def test_mot_says_what_is_wrong_and_where(row: str, says: str) -> None:
    with pytest.raises(FormatError) as e:
        mot.read(row.encode(), "c", "a", ["hook", "probe"])
    assert any(says in p for p in e.value.problems)
    if row:
        assert "line 1" in e.value.problems[0]


def test_every_problem_is_reported_not_only_the_first() -> None:
    with pytest.raises(FormatError) as e:
        mot.read(b"bad\n1,1,1,1,5,5,1,1,1\nworse\n", "c", "a", ["x"])
    assert [p.split(":")[0] for p in e.value.problems] == ["line 1", "line 3"]
    with pytest.raises(FormatError) as e:
        mot.read(b"bad\n" * 500, "c", "a", ["x"])
    assert len(e.value.problems) == 50 and e.value.problems.total == 500  # type: ignore[attr-defined]


CVAT = """<?xml version="1.0" encoding="utf-8"?><annotations><version>1.1</version><meta><task><size>5</size>
<labels><label><name>car</name><attributes><attribute><name>state</name></attribute></attributes></label></labels></task></meta>{}</annotations>"""


def cvat(body: str, head: str = CVAT) -> Layer:
    return cvat_xml.read(head.format(body).encode(), "c", "a").layer


def test_cvat_documented_polygon_track_with_outside() -> None:
    la = cvat(
        '<track id="0" label="car"><polygon frame="0" points="324.79,213.16;323.74,227.90;347.42,237.37" outside="0" occluded="0" keyframe="1">'
        '</polygon><polygon frame="1" points="324.79,213.16;323.74,227.90;347.42,237.37" outside="1" occluded="0" keyframe="1"></polygon></track>'
    )
    a, b = la.tracks[0].shapes
    assert a.polys == ((32479, 21316, 32374, 22790, 34742, 23737),)
    assert a.box == Box(32374, 21316, 34742, 23737)
    assert b.outside and len(la.tracks[0].visible()) == 1
    assert la.declared == {"car": ["state"]}


def test_cvat_mask_and_attributes() -> None:
    la = cvat(
        '<track id="3" label="car"><mask frame="2" rle="1, 2, 1" left="10" top="20" width="2" height="2"><attribute name="state"> open </attribute></mask></track>'
    )
    s = la.tracks[0].shapes[0]
    assert s.rle == Rle(2, 2, (1, 2, 1), "row", 10, 20) and s.attrs == (("state", "open"),)
    assert s.box == Box(1000, 2000, 1200, 2200)


BOX = '<box frame="0" xtl="1" ytl="1" xbr="5" ybr="5"/>'


@pytest.mark.parametrize(
    ("body", "says"),
    [
        ('<track id="0" label="car"><polyline frame="0" points="1,1;2,2"/></track>', "polyline"),
        ('<track id="0" label="car"><skeleton frame="0"/></track>', "skeleton"),
        ('<track id="0" label="car"><box frame="0" xtl="1" ytl="1" xbr="5" ybr="5" rotation="12"/></track>', "rotated"),
        ('<track id="0" label="car"><box frame="0" xtl="1" ytl="1" xbr="5"/></track>', "ybr is missing"),
        ('<track id="0" label="car"><box frame="-1" xtl="1" ytl="1" xbr="5" ybr="5"/></track>', "not between"),
        ('<track id="0" label="car"><box frame="0" xtl="nan" ytl="1" xbr="5" ybr="5"/></track>', "not a number"),
        (
            '<track id="0" label="car"><box frame="0" xtl="1" ytl="1" xbr="5" ybr="5" outside="yes"/></track>',
            "outside must be 0 or 1",
        ),
        ('<track id="0" label="car"><polygon frame="0" points="1,1;2"/></track>', "not 'x,y'"),
        ('<track id="0" label="car"><mask frame="0" left="0" top="0" width="2" height="2"/></track>', "rle is missing"),
        ('<track id="0" label="car"><box frame="0" xtl="1" ytl="1" xbr="5" ybr="5"><x/></box></track>', "unexpected <x>"),
        (f'<track id="0" label="car">{BOX}</track><track id="0" label="car">{BOX}</track>', "appears twice"),
        (f'<track id="x" label="car">{BOX}</track>', "whole number"),
        (f'<track id="1">{BOX}</track>', "label is missing"),
        ('<track id="1" label="car"></track>', "no shapes"),
        ('<image id="0" name="a.png"/>', "CVAT for images"),
        ("<other/>", "unexpected <other>"),
    ],
)
def test_cvat_refuses(body: str, says: str) -> None:
    with pytest.raises(FormatError) as e:
        cvat(body)
    assert any(says in p for p in e.value.problems), e.value.problems


@pytest.mark.parametrize(
    ("data", "says"),
    [
        (b"", "not well-formed"),
        (b"<a/>", "root element"),
        (b"<annotations><version>1.0</version></annotations>", "version is '1.0'"),
        (b"<annotations><version>1.1</version></annotations>", "meta/task is missing"),
        (b'<!DOCTYPE a [<!ENTITY x "y">]><annotations/>', "refused"),
        (b'<!DOCTYPE lolz [<!ENTITY a "1"><!ENTITY b "&a;&a;">]><annotations>&b;</annotations>', "refused"),
        (b'<?xml version="1.0" encoding="no-such"?><annotations/>', "not well-formed"),
        (b"\xff\xfe\x00", "not well-formed"),
    ],
)
def test_cvat_refuses_hostile_or_foreign_xml(data: bytes, says: str) -> None:
    with pytest.raises(FormatError) as e:
        cvat_xml.read(data, "c", "a")
    assert any(says in p for p in e.value.problems)


def doc(**kw: object) -> dict[str, object]:
    base: dict[str, object] = {
        "images": [{"id": 7, "width": 20, "height": 10, "file_name": "frames/frame_000003.png"}],
        "categories": [{"id": 1, "name": "hook"}],
        "annotations": [{"id": 1, "image_id": 7, "category_id": 1, "bbox": [1, 2.5, 3, 4], "track_id": 9, "iscrowd": 0}],
    }
    return {**base, **kw}


def read_coco(d: object) -> Layer:
    return coco.read(json.dumps(d).encode(), "c", "a").layer


def test_coco_frame_from_the_file_name_and_zero_based_boxes() -> None:
    s = read_coco(doc()).tracks[0].shapes[0]
    assert s.frame == 3 and s.box == Box(100, 250, 400, 650)


def test_coco_masks_packed_plain_and_polygons() -> None:
    import numpy as np

    m = np.zeros((10, 20), bool)
    m[2:5, 3:9] = True
    r = from_array(m)
    ann = {"id": 1, "image_id": 7, "category_id": 1, "bbox": [3, 2, 6, 3], "track_id": 9, "area": 18}
    from trackcheck.formats.rle import pack

    for counts in (list(r.counts), pack(r.counts)):
        s = read_coco(doc(annotations=[{**ann, "segmentation": {"size": [10, 20], "counts": counts}}])).tracks[0].shapes[0]
        assert s.rle == r and s.area == 1800
    s = read_coco(doc(annotations=[{**ann, "segmentation": [[3, 2, 9, 2, 9, 5]]}])).tracks[0].shapes[0]
    assert s.polys == ((300, 200, 900, 200, 900, 500),)
    broken = read_coco(doc(annotations=[{**ann, "segmentation": {"size": [10, 20], "counts": "~~"}}])).tracks[0].shapes[0]
    assert "cannot be read" in broken.note  # kept, so that the detector reports it with its place


def test_coco_without_track_ids_warns_and_keeps_every_box() -> None:
    r = coco.read(
        json.dumps(doc(annotations=[{"id": i, "image_id": 7, "category_id": 1, "bbox": [1, 1, 2, 2], "odd": 1} for i in (1, 2)])).encode(),
        "c",
        "a",
    )
    assert len(r.layer.tracks) == 2
    assert any("track_id" in w for w in r.warnings) and any("'odd' is not used" in w for w in r.warnings)


def test_coco_one_object_with_two_labels_is_remembered() -> None:
    ann = {"image_id": 7, "bbox": [1, 1, 2, 2], "track_id": 1}
    d = doc(
        categories=[{"id": 1, "name": "hook"}, {"id": 2, "name": "probe"}],
        annotations=[{"id": 1, "category_id": 1, **ann}, {"id": 2, "category_id": 2, **ann}],
    )
    t = read_coco(d).tracks[0]
    assert t.label == "hook" and ("second label", "probe") in [a for s in t.shapes for a in s.extra]


@pytest.mark.parametrize(
    ("d", "says"),
    [
        ([], "top level"),
        ({"images": 1}, "'images'"),
        (doc(images=[{"id": "7", "width": 1, "height": 1}]), "integer id"),
        (doc(images=[{"id": 7, "width": 1, "height": 1, "file_name": "x.png"}]), "no frame number"),
        (
            doc(
                images=[
                    {"id": 7, "width": 1, "height": 1, "frame_index": 1},
                    {"id": 8, "width": 1, "height": 1, "frame_index": 1},
                ]
            ),
            "frame 1 appears twice",
        ),
        (
            doc(
                images=[
                    {"id": 7, "width": 1, "height": 1, "frame_index": 1},
                    {"id": 7, "width": 1, "height": 1, "frame_index": 2},
                ]
            ),
            "id 7 appears twice",
        ),
        (doc(categories=[{"id": 1, "name": "a"}, {"id": 1, "name": "b"}]), "id 1 appears twice"),
        (doc(categories=[{"id": 1}]), "a name"),
        (doc(annotations=[3]), "not an object"),
        (doc(annotations=[{"id": 1, "image_id": 8, "category_id": 1, "bbox": [1, 1, 1, 1]}]), "not in images"),
        (doc(annotations=[{"id": 1, "image_id": 7, "category_id": 2, "bbox": [1, 1, 1, 1]}]), "not in categories"),
        (doc(annotations=[{"id": True, "image_id": 7, "category_id": 1, "bbox": [1, 1, 1, 1]}]), "must be integers"),
        (doc(annotations=[{"id": 1, "image_id": 7, "category_id": 1, "bbox": [1, 1, 1]}]), "bbox must be"),
        (doc(annotations=[{"id": 1, "image_id": 7, "category_id": 1, "bbox": [1, 1, "1", 1]}]), "not a number"),
        (doc(annotations=[{"id": 1, "image_id": 7, "category_id": 1, "bbox": [1, 1, 1e12, 1]}]), "out of range"),
        (doc(annotations=[{"id": 1, "image_id": 7, "category_id": 1, "bbox": [1, 1, 1, 1], "track_id": -1}]), "track_id"),
        (doc(annotations=[{"id": 1, "image_id": 7, "category_id": 1, "bbox": [1, 1, 1, 1], "attributes": [1]}]), "attributes"),
        (doc(annotations=[{"id": 1, "image_id": 7, "category_id": 1, "bbox": [1, 1, 1, 1], "segmentation": [[]]}]), "non-empty"),
        (
            doc(
                annotations=[{"id": 1, "image_id": 7, "category_id": 1, "bbox": [1, 1, 1, 1], "segmentation": {"size": [1], "counts": ""}}]
            ),
            "RLE size",
        ),
        (
            doc(
                annotations=[
                    {
                        "id": 1,
                        "image_id": 7,
                        "category_id": 1,
                        "bbox": [1, 1, 1, 1],
                        "segmentation": {"size": [1, 1], "counts": 5},
                    }
                ]
            ),
            "RLE counts",
        ),
        (
            doc(annotations=[{"id": 1, "image_id": 7, "category_id": 1, "bbox": [1, 1, 1, 1], "segmentation": "x"}]),
            "segmentation must",
        ),
    ],
)
def test_coco_refuses(d: object, says: str) -> None:
    with pytest.raises(FormatError) as e:
        read_coco(d)
    assert any(says in p for p in e.value.problems), e.value.problems


@pytest.mark.parametrize("data", [b"{", b"\xff\xff", b"[" * 100_000, b'{"images": NaN'])
def test_coco_refuses_broken_json(data: bytes) -> None:
    with pytest.raises(FormatError):
        coco.read(data, "c", "a")


def test_coco_json_nan_is_not_a_coordinate() -> None:
    with pytest.raises(FormatError):
        coco.read(
            json.dumps(doc(annotations=[{"id": 1, "image_id": 7, "category_id": 1, "bbox": [float("nan"), 1, 1, 1]}])).encode(),
            "c",
            "a",
        )


frames = st.lists(st.tuples(st.integers(1, 5), st.integers(1, 10**6)), min_size=1, max_size=50)


@given(frames)
def test_frame_table_round_trip(steps: list[tuple[int, int]]) -> None:
    rows, n, t = [], -1, 0
    for dn, dt in steps:
        n, t = n + dn, t + dt
        rows.append((n, t))
    assert tables.read_frames(tables.write_frames(rows)) == rows


@given(st.lists(st.tuples(st.sampled_from(["A1", "A2"]), st.integers(-(10**9), 10**9), st.integers(1, 1000)), min_size=1, max_size=40))
def test_kinematics_round_trip(rows: list[tuple[str, int, int]]) -> None:
    t = 0
    out = []
    for arm, v, dt in rows:
        t += dt
        out.append(Sample(t, arm, v, -v, 0))
    assert tables.read_kinematics(tables.write_kinematics(out)) == out


@pytest.mark.parametrize(
    ("data", "says"),
    [
        (b"", "first line"),
        (b"frame,t\n", "first line"),
        (b"frame,t_us\n", "no rows"),
        (b"frame,t_us\n0\n", "expected 2"),
        (b"frame,t_us\n0,1.5\n", "not an integer"),
        (b"frame,t_us\n0,1\n0,2\n", "does not follow"),
        (b"frame,t_us\n0,5\n1,5\n", "time does not increase"),
        (b"frame,t_us\n-1,5\n", "out of range"),
        (b"\xff\xfe", "UTF-8"),
        ("frame,t_us\n٣,5\n".encode(), "not an integer"),
    ],
)
def test_frame_table_refuses(data: bytes, says: str) -> None:
    with pytest.raises(FormatError) as e:
        tables.read_frames(data)
    assert any(says in p for p in e.value.problems)


@pytest.mark.parametrize(
    ("data", "says"),
    [
        (b"1,A,1,1", "expected 5"),
        (b"1,,1,1,1", "arm name"),
        (b"1,A,x,1,1", "not an integer"),
        (b"2,A,1,1,1\n2,A,1,1,1", "does not increase"),
        (b"99999999999999999,A,1,1,1", "not an integer"),
        (b"", "no rows"),
    ],
)
def test_kinematics_refuses(data: bytes, says: str) -> None:
    with pytest.raises(FormatError) as e:
        tables.read_kinematics(b"t_us,arm,x_um,y_um,z_um\n" + data)
    assert any(says in p for p in e.value.problems)


@settings(max_examples=150, deadline=None)
@given(st.binary(max_size=300))
def test_no_reader_crashes_on_noise(data: bytes) -> None:
    for read in (
        lambda: cvat_xml.read(data, "c", "a"),
        lambda: coco.read(data, "c", "a"),
        lambda: mot.read(data, "c", "a", ["x"]),
        lambda: tables.read_frames(data),
        lambda: tables.read_kinematics(data),
        lambda: mot.read_labels(data),
    ):
        try:
            read()
        except FormatError:
            pass


json_values = st.recursive(
    st.none() | st.booleans() | st.integers(-5, 10**6) | st.floats(allow_nan=False) | st.text(max_size=5),
    lambda c: (
        st.lists(c, max_size=4) | st.dictionaries(st.sampled_from(["id", "image_id", "bbox", "size", "counts", "name"]), c, max_size=4)
    ),
    max_leaves=12,
)


@settings(max_examples=150, deadline=None)
@given(st.lists(json_values, max_size=3), st.lists(json_values, max_size=3), st.lists(json_values, max_size=3))
def test_coco_never_crashes_on_odd_structures(i: list[object], a: list[object], c: list[object]) -> None:
    try:
        read_coco({"images": i, "annotations": a, "categories": c})
    except FormatError:
        pass


def test_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    for mod, call in (
        (cvat_xml, lambda: cvat_xml.read(b"x" * 11, "c", "a")),
        (coco, lambda: coco.read(b"x" * 11, "c", "a")),
        (mot, lambda: mot.read(b"x" * 11, "c", "a", ["x"])),
        (tables, lambda: tables.read_frames(b"x" * 11)),
    ):
        monkeypatch.setattr(mod, "MAX_FILE", 10)
        with pytest.raises(FormatError, match="larger than"):
            call()
        monkeypatch.undo()
    monkeypatch.setattr(mot, "MAX_RECORDS", 1)
    with pytest.raises(FormatError, match="more than 1"):
        mot.read(b"1,1,1,1,5,5,1,1,1\n" * 2, "c", "a", ["x"])
    monkeypatch.setattr(cvat_xml, "MAX_RECORDS", 1)
    with pytest.raises(FormatError, match="more than 1"):
        cvat(f'<track id="1" label="car">{BOX}{BOX}</track>')
    monkeypatch.setattr(coco, "MAX_RECORDS", 0)
    with pytest.raises(FormatError, match="more than 0"):
        read_coco(doc())


def test_exported_mot_numbers_tracks_that_have_no_number() -> None:
    la = Layer("c", "a", "coco", [Track("t", "left", "hook", [Shape(0, Box(0, 0, 100, 100))])])
    lost = Lost()
    assert mot.write(la, ["hook"], lost).startswith(b"1,1,1,1,1,1,1,1,1")
    assert b'id="1"' in cvat_xml.write(la, 10, 10, "n", 1, lost=lost)
    assert lost["track id 'left' is written as 1"] == 2  # and it is said
