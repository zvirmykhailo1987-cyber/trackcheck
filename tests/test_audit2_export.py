# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""What a second audit found in the exports: every file is read again by our own reader, and what differs is said."""

from __future__ import annotations

import io
import json
import time
import zipfile
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as hs
from test_audit_formats import FRAMES, ann, coco_doc, cvat, manifest, xbox
from test_audit_store import boxes, small, walk, xml

from trackcheck import cli, detect, edits, export
from trackcheck.dataset import Dataset, build, load_folder
from trackcheck.formats import Lost, Unwritable, coco, cvat_xml, mot
from trackcheck.model import Box, FormatError, Layer, Shape, Track
from trackcheck.store import Store


def dataset(body: bytes, fmt: str = "cvat", labels: bytes = b"a\n") -> Dataset:
    return build(manifest([ann(fmt)]), lambda k: {"f": FRAMES, "a": body, "l": labels}[k])


def written(ds: Dataset, fmt: str) -> tuple[Dataset, dict[str, Lost]]:
    losses: dict[str, Lost] = {}
    files, _ = export.files_of(ds, fmt, losses)
    return build(files["dataset.json"], files.__getitem__), losses


def said(losses: dict[str, Lost]) -> set[str]:
    return {k for lost in losses.values() for k in lost}


# ── H3: category ids ────────────────────────────────────────────────────────────────────────────────


def numbered(root: Path, fmt: str, files: list[dict[int, str]]) -> Path:
    root.mkdir()
    clips: list[dict[str, Any]] = []
    for i, cats in enumerate(files):
        c, ids = f"c{i}", {n: k for k, n in cats.items()}
        (root / f"{c}.csv").write_bytes(b"frame,t_us\n" + b"".join(b"%d,%d\n" % (k, k * 40000) for k in range(30)))
        rows = [(k, t, n) for t, n in ((1, "grasper"), (2, "probe")) if n in ids for k in range(30)]
        if fmt == "mot":
            (root / f"{c}.lab").write_text("\n".join(cats[k] for k in sorted(cats)) + "\n")
            (root / f"{c}.a").write_text("".join(f"{k + 1},{t},{20 + 200 * t + k},50,60,40,1,{ids[n]},1\n" for k, t, n in rows))
            a = {"format": "mot", "path": f"{c}.a", "annotator": "p", "labels": f"{c}.lab"}
        else:
            anns = [
                {"id": k + 100 * t, "image_id": k, "category_id": ids[n], "track_id": t, "bbox": [20 + 200 * t + k, 50, 60, 40]}
                for k, t, n in rows
            ]
            images = [{"id": k, "width": 900, "height": 270, "file_name": f"f{k:03d}.png"} for k in range(30)]
            doc = {"images": images, "annotations": anns, "categories": [{"id": k, "name": n} for k, n in cats.items()]}
            (root / f"{c}.a").write_text(json.dumps(doc))
            a = {"format": "coco", "path": f"{c}.a", "annotator": "p"}
        clips.append({"id": c, "recording": c, "split": "train", "width": 900, "height": 270, "frames": f"{c}.csv", "annotations": [a]})
    doc = {"format": "trackcheck/dataset/1", "name": "x", "labels": {"grasper": {}, "probe": {}, "hook": {}}, "clips": clips}
    (root / "dataset.json").write_text(json.dumps(doc))
    return root


USUAL = {1: "grasper", 2: "probe"}
ODD: dict[str, tuple[str, dict[int, str], dict[str, str]]] = {
    "mot, a third label moves": ("mot", {1: "probe", 2: "hook", 3: "grasper"}, {"1": "grasper", "2": "probe", "3": "hook"}),
    "mot, one label only": ("mot", {1: "probe"}, {"1": "grasper", "2": "probe"}),
    "mot, exchanged": ("mot", {1: "probe", 2: "grasper"}, {"1": "grasper", "2": "probe"}),
    "coco, exchanged": ("coco", {1: "probe", 2: "grasper"}, {"1": "grasper", "2": "probe"}),
    "coco, a hole": ("coco", {1: "probe", 5: "grasper"}, {"1": "grasper", "2": "probe"}),
    "coco, a label of its own": ("coco", {1: "probe", 2: "hook", 7: "grasper"}, {"1": "grasper", "2": "probe", "3": "hook"}),
}


@pytest.mark.parametrize("case", sorted(ODD))
def test_h3_a_corrected_numbering_is_what_the_export_says(tmp_path: Path, case: str) -> None:
    fmt, cats, want = ODD[case]
    st = Store(tmp_path / "s")
    v = st.import_folder(numbered(tmp_path / "d", fmt, [USUAL, USUAL, USUAL, cats]), "sam")
    f = next(f for f in st.findings(v.id) if f.key == "categories")
    assert f.clip == "c3" and f.fix[0]["map"] == want
    st.decide(v.id, f.id, "accept", "renumber it", "rita", "reviewer")
    v2, blocked = st.publish(v.id, "sam", "steward")
    assert not blocked and not [f for f in st.findings(v2.id) if f.kind == "schema_drift"]
    before, after = st.load(v.id).layers[("c3", "p")], st.load(v2.id).layers[("c3", "p")]
    assert [(t.label, len(t.shapes)) for t in after.tracks] == [(t.label, len(t.shapes)) for t in before.tracks]
    out = io.BytesIO()
    export.write_zip(st, v2, "native", out)
    with zipfile.ZipFile(out) as z:
        z.extractall(tmp_path / "x")
    back = load_folder(tmp_path / "x").layers[("c3", "p")]
    assert {k: n for k, n in back.categories.items() if k in want} == want
    assert [(t.label, len(t.shapes)) for t in back.tracks] == [(t.label, len(t.shapes)) for t in before.tracks]


def test_h3_a_numbering_that_cannot_be_written_is_not_offered(tmp_path: Path) -> None:
    root = numbered(tmp_path / "d", "coco", [{0: "grasper", 2: "probe"}] * 3 + [{0: "probe", -4: "grasper"}])
    f = next(f for f in detect.run(load_folder(root)).findings if f.key == "categories")
    assert f.fix == () or all(int(k) >= 0 for k in f.fix[0]["map"])
    root = numbered(tmp_path / "e", "mot", [{1: "grasper", 2: "probe", 3: "hook"}] * 2 + [{1: "probe", 2: "hook"}])
    for f in detect.run(load_folder(root)).findings:
        if f.key == "categories" and f.fix:
            m = f.fix[0]["map"]
            assert sorted(m, key=int) == [str(i + 1) for i in range(len(m))] and len(set(m.values())) == len(m)


@pytest.mark.parametrize(
    "numbering",
    [
        {"1": "probe"},
        {"1": "probe", "2": "probe"},
        {"1": "grasper", "3": "probe"},
        {"01": "grasper", "2": "probe"},
        {"1": "x", "2": "probe"},
    ],
)
def test_h3_a_numbering_that_loses_a_label_is_refused(tmp_path: Path, numbering: dict[str, str]) -> None:
    ds = load_folder(numbered(tmp_path / "d", "mot", [USUAL]))
    with pytest.raises(edits.OpError):
        edits.apply(ds, [{"op": "recategorise", "clip": "c0", "annotator": "p", "map": numbering}])


# ── H4: names that mean something to us and nothing to the file ─────────────────────────────────────

CASES: dict[str, str] = {
    "visibility is text": 'visibility="abc"',
    "visibility above one": 'visibility="5"',
    "visibility below zero": 'visibility="-1"',
    "visibility with an exponent": 'visibility="1e-400"',
    "iscrowd is text": 'iscrowd="x"',
    "iscrowd is an object": 'iscrowd="{}"',
    "score is not a number": 'score="NaN"',
    "id is not a digit": 'id="²"',
    "id is very long": f'id="{"9" * 5000}"',
    "skipped": 'skipped="1"',
    "ignored": 'ignored="1"',
    "occluded again": 'json="1"',
}


@pytest.mark.parametrize("fmt", export.FORMATS)
@pytest.mark.parametrize("case", sorted(CASES))
def test_h4_what_a_cvat_file_calls_its_extras_means_nothing_in_another_format(case: str, fmt: str) -> None:
    ds = dataset(cvat(xbox(0) + xbox(1, xtl=11) + xbox(2)[:-2] + " " + CASES[case] + "/>"))
    back, losses = written(ds, fmt)
    la = back.layers[("c", "pat")]
    assert sum(len(t.shapes) for t in la.tracks) == 3 and [t.src_id for t in la.tracks] == [
        "0" if fmt in ("native", "cvat", "coco") else "1"
    ]
    if fmt == "native":
        assert la.as_dict()["tracks"] == ds.layers[("c", "pat")].as_dict()["tracks"]
        assert said(losses) <= {"read back and compared: the list of labels of the file differs"}
    if fmt in ("coco", "mot"):
        assert any(x.startswith("the ") and x.endswith("of a record") for x in said(losses))


@pytest.mark.parametrize("fmt", export.FORMATS)
def test_h4_a_track_that_says_track_id_none_keeps_its_identity(fmt: str) -> None:
    body = cvat(xbox(0) + xbox(1)).replace(b'label="a"', b'label="a" track_id="none"')
    back, losses = written(dataset(body), fmt)
    assert len(back.layers[("c", "pat")].tracks) == 1
    assert (fmt in ("coco", "mot")) == ("the track_id of a track" in said(losses))


@pytest.mark.parametrize("fmt", export.FORMATS)
def test_h4_an_attribute_called_label_is_an_attribute(fmt: str) -> None:
    doc = json.loads(manifest([ann("cvat")]))
    doc["labels"] = {"a": {"attributes": {"label": ["probe", "hook"]}}, "probe": {}}
    body = cvat(xbox(0)[:-2] + '><attribute name="label">probe</attribute></box>')
    ds = build(json.dumps(doc).encode(), lambda k: {"f": FRAMES, "a": body}[k])
    assert not [f for f in detect.run(ds).findings if f.kind == "schema_drift"]
    back, losses = written(ds, fmt)
    assert [t.label for t in back.layers[("c", "pat")].tracks] == ["a"]
    assert (fmt == "mot") == ("attribute 'label'" in said(losses))


@pytest.mark.parametrize("fmt", ["mot", "coco"])
def test_h4_a_second_label_is_still_found_and_still_written(fmt: str) -> None:
    if fmt == "mot":
        ds = dataset(b"1,1,10,10,40,40,1,1,1\n2,1,10,10,40,40,1,2,1\n", "mot", b"a\nb\n")
    else:
        anns = [{"id": i, "image_id": i, "category_id": 1 + i, "track_id": 1, "bbox": [9, 9, 40, 40]} for i in range(2)]
        ds = dataset(json.dumps(coco_doc(anns, cats=[{"id": 1, "name": "a"}, {"id": 2, "name": "b"}])).encode(), "coco")
    ds.schema["b"] = {"attributes": {}}
    assert [f.key for f in detect.run(ds).findings if f.kind == "schema_drift"] == ["label=b"]
    back, losses = written(ds, fmt)
    a, b = back.layers[("c", "pat")].as_dict(), ds.layers[("c", "pat")].as_dict()
    assert a["tracks"] == b["tracks"] and said(losses) <= {"read back and compared: the list of pictures of the file differs"}
    _, losses = written(ds, "cvat")
    assert "a second label of one object" in said(losses)


def test_h4_an_attribute_called_occluded_is_left_out_of_coco_and_said() -> None:
    ds = dataset(cvat(xbox(0)[:-2] + '><attribute name="occluded">x</attribute></box>'))
    _, losses = written(ds, "coco")
    assert any("'occluded'" in x for x in said(losses)) and any("attributes differs" in x for x in said(losses))


@pytest.mark.parametrize("where", ["box", "track", "xml:lang"])
def test_h4_names_of_another_namespace_are_refused_when_they_are_read(where: str) -> None:
    more = 'xml:lang="en"' if where == "xml:lang" else 'n:foo="1"'
    body = cvat(xbox(0)).decode().replace("<annotations>", '<annotations xmlns:n="http://x">')
    body = body.replace("<track ", f"<track {more} ") if where == "track" else body.replace("<box ", f"<box {more} ")
    with pytest.raises(FormatError, match="namespace"):
        cvat_xml.read(body.encode(), "c", "p")


def test_h4_a_refused_export_leaves_the_file_that_was_there(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    st, vid = small(tmp_path, xml(boxes(1, walk(20))))
    target = tmp_path / "good.zip"
    target.write_bytes(b"an export of last week")
    real = mot.write
    monkeypatch.setattr(mot, "write", lambda *a, **k: real(*a, **k) + b"1,1,nonsense\n")
    args = ["export", str(tmp_path / "store"), vid[:12], str(target), "--format", "mot", "--user", "sam"]
    assert cli.run(args) == 2
    assert target.read_bytes() == b"an export of last week" and [p.name for p in tmp_path.glob("*.part")] == []
    assert not [r for r in st.rows("SELECT action FROM audit") if r["action"] == "version.export"]
    monkeypatch.undo()
    assert cli.run(args) == 0 and zipfile.is_zipfile(target)


def test_h4_an_export_our_own_reader_would_refuse_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    ds = dataset(cvat(xbox(0)))
    monkeypatch.setattr(coco, "write", lambda *a, **k: b'{"images":[]}')
    with pytest.raises(Unwritable, match="cannot be read again"):
        export.files_of(ds, "coco")


def test_h4_a_difference_no_writer_counted_is_found_by_comparing(monkeypatch: pytest.MonkeyPatch) -> None:
    ds = dataset(cvat(xbox(0) + xbox(1) + xbox(2)))
    real = cvat_xml.write
    for old, new, what in (
        (b'xtl="10.00"', b'xtl="11.00"', "box differs"),
        (b'frame="2"', b'frame="3"', "number per frame"),
        (b'outside="0"', b'outside="1"', "outside differs"),
        (b'label="a"', b'label="b"', "label differs"),
        (b"<size>100</size>", b"<size>99</size>", "stated length"),
        (b'track id="0"', b'track id="4"', "id differs"),
    ):
        monkeypatch.setattr(cvat_xml, "write", lambda *a, o=old, n=new, **k: real(*a, **k).replace(o, n))
        _, losses = written(ds, "cvat")
        assert any(what in x for x in said(losses)), what


def test_h4_records_that_changed_hands_are_found_by_comparing() -> None:
    def layer(flip: bool) -> Layer:
        a, b = Box(0, 0, 100, 100), Box(500, 500, 900, 900)
        one = [Shape(0, a), Shape(1, b if flip else a)]
        two = [Shape(0, b), Shape(1, a if flip else b)]
        return Layer("c", "p", "cvat", [Track("1", "1", "a", one), Track("2", "2", "a", two)])

    assert not export.differences(layer(True), layer(True))
    assert list(export.differences(layer(True), layer(False))) == ["read back and compared: tracks whose records are not the same ones"]


def test_h4_numbers_stay_numbers_when_records_are_copied() -> None:
    anns = [
        {
            "id": i,
            "image_id": i % 10,
            "category_id": 1,
            "track_id": i // 10,
            "bbox": [9, 9, 40, 40],
            "attributes": {"n": "abc" if i < 10 else 3},
        }
        for i in range(20)
        if i != 4
    ]
    ds = dataset(json.dumps(coco_doc(anns)).encode(), "coco")
    a, b = (t.id for t in ds.layers[("c", "pat")].tracks)
    op = {"op": "copy_shapes", "clip": "c", "annotator": "pat", "track": a, "from": "pat", "from_track": b, "first": 2, "last": 5}
    box = {"op": "set_box", "clip": "c", "annotator": "pat", "track": b, "frame": 30, "box": [0, 0, 100, 100]}
    out = edits.apply(ds, [op, box])
    back, _ = written(out, "coco")  # used to stop at the text that was said to be a number
    values = {
        k: v
        for t in back.layers[("c", "pat")].tracks
        if t.src_id == "1"
        for s in t.shapes
        if s.frame == 30
        for k, v in (*s.attrs, *s.extra)
    }
    assert values["n"] == "3" and values["json:n"] == "1"


@given(
    hs.lists(
        hs.tuples(
            hs.sampled_from(
                ["visibility", "iscrowd", "score", "id", "skipped", "ignored", "track_id", "json", "label", "occluded2", "z_order"]
            ),
            hs.text(alphabet="019aZ-.{}\"'<&é²  ", max_size=6),
        ),
        max_size=4,
        unique_by=lambda kv: kv[0],
    ),
    hs.sampled_from(export.FORMATS),
)
@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_h4_whatever_the_extras_are_called_every_export_is_read_again(extra: list[tuple[str, str]], fmt: str) -> None:
    ds = dataset(cvat(xbox(0) + xbox(1) + xbox(5)))
    la = ds.layers[("c", "pat")]
    from dataclasses import replace

    la.tracks[0].shapes = [replace(s, extra=tuple(sorted(extra)), attrs=tuple(sorted(extra))) for s in la.tracks[0].shapes]
    la.tracks[0].extra = tuple(sorted(extra))
    try:
        back, losses = written(ds, fmt)
    except Unwritable:
        return
    made = back.layers[("c", "pat")]
    assert len(made.tracks) == 1
    if made.as_dict() | {"format": ""} != la.as_dict() | {"format": ""}:
        assert losses


def test_m_a_record_with_thousands_of_attributes_is_read_in_a_moment() -> None:
    body = cvat(xbox(0)[:-2] + ">" + "".join(f'<attribute name="n{i}">1</attribute>' for i in range(20000)) + "</box>")
    t = time.perf_counter()
    cvat_xml.read(body, "c", "p")
    assert time.perf_counter() - t < 5
    twice = cvat(xbox(0)[:-2] + '><attribute name="n">1</attribute><attribute name="n">2</attribute></box>')
    with pytest.raises(FormatError, match="twice"):
        cvat_xml.read(twice, "c", "p")
