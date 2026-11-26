# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from trackcheck import dataset as dm
from trackcheck.media import ArrayFrames, MediaError, VideoFrames, ZipFrames, open_media, png, write_zip
from trackcheck.model import FormatError, canonical_json
from trackcheck.synth.make import Made


def manifest() -> dict[str, object]:
    return {
        "format": dm.FORMAT,
        "name": "demo",
        "labels": {"hook": {"attributes": {"state": ["open"]}}},
        "clips": [
            {"id": "c1", "recording": "r1", "split": "train", "width": 100, "height": 50, "frames": "f.csv",
             "annotations": [{"format": "mot", "path": "a.txt", "labels": "l.txt", "annotator": "ann-a"}]}
        ],
    }  # fmt: skip


FILES = {"f.csv": b"frame,t_us\n0,0\n1,40000\n", "a.txt": b"1,1,1,1,5,5,1,1,1\n", "l.txt": b"hook\n"}


def build(doc: object) -> dm.Dataset:
    return dm.build(json.dumps(doc).encode(), lambda p: FILES[p])


def test_a_minimal_dataset() -> None:
    ds = build(manifest())
    assert list(ds.clips) == ["c1"] and ds.layers[("c1", "ann-a")].tracks[0].label == "hook"
    assert dm.files_named(manifest()) == ["a.txt", "f.csv", "l.txt"]


BAD = [
    (("format",), "other", "format must be"),
    (("name",), "has space", "name must be"),
    (("labels",), {}, "non-empty"),
    (("labels",), {"hook": {"colour": 1}}, "unknown field 'colour'"),
    (("labels",), {"hook": {"attributes": {"state": "open"}}}, "list of allowed values"),
    (("labels",), {"hook": 1}, "must be an object"),
    (("clips",), [], "clips must be"),
    (("clips", 0, "id"), "../x", "letters, digits"),
    (("clips", 0, "split"), "holdout", "must be one of"),
    (("clips", 0, "width"), 0, "whole number of pixels"),
    (("clips", 0, "width"), True, "whole number of pixels"),
    (("clips", 0, "frames"), "../../etc/passwd", "leaves the dataset"),
    (("clips", 0, "frames"), "/etc/passwd", "leaves the dataset"),
    (("clips", 0, "frames"), "C:/x", "relative path"),
    (("clips", 0, "frames"), "a\\b", "relative path"),
    (("clips", 0, "frames"), 5, "relative path"),
    (("clips", 0, "media"), "a/../../b", "leaves the dataset"),
    (("clips", 0, "kinematics"), {"path": "k.csv"}, "'arms' is missing"),
    (("clips", 0, "kinematics"), {"path": "k.csv", "arms": {"A": 1}, "um_per_px": 1}, "arm name to label"),
    (("clips", 0, "kinematics"), {"path": "k.csv", "arms": {}, "um_per_px": 0}, "whole number"),
    (("clips", 0, "annotations"), {}, "must be a list"),
    (("clips", 0, "annotations", 0, "format"), "yolo", "must be one of"),
    (("clips", 0, "annotations", 0, "annotator"), "", "letters, digits"),
    (("clips", 0, "annotations", 0, "format"), "cvat", "only for mot"),
    (("clips", 0, "extra"), 1, "unknown field 'extra'"),
]


@pytest.mark.parametrize(("where", "value", "says"), BAD)
def test_the_manifest_is_strict(where: tuple[object, ...], value: object, says: str) -> None:
    doc: object = manifest()
    at: object = doc
    for k in where[:-1]:
        at = at[k]  # type: ignore[index]
    at[where[-1]] = value  # type: ignore[index]
    with pytest.raises(FormatError) as e:
        dm.parse_manifest(json.dumps(doc).encode())
    assert any(says in p for p in e.value.problems), e.value.problems


def test_manifest_top_level_and_twins() -> None:
    for raw in (b"[]", b"{", b"\xff", b"{}", b"[" * 99_999):
        with pytest.raises(FormatError):
            dm.parse_manifest(raw)
    doc = manifest()
    doc["clips"] = [*doc["clips"], *copy.deepcopy(doc["clips"])]  # type: ignore[misc,index]
    with pytest.raises(FormatError, match="appears twice"):
        build(doc)
    doc = manifest()
    doc["clips"][0]["annotations"] *= 2  # type: ignore[index]
    with pytest.raises(FormatError, match="twice for this clip"):
        build(doc)


def test_problems_of_several_files_are_reported_together() -> None:
    files = {"f.csv": b"frame,t_us\n", "a.txt": b"x\n", "l.txt": b"hook\n"}
    with pytest.raises(FormatError) as e:
        dm.build(json.dumps(manifest()).encode(), lambda p: files[p])
    assert len(e.value.problems) == 2
    with pytest.raises(FormatError, match="cannot be read"):
        dm.build(json.dumps(manifest()).encode(), lambda p: {}[p])


@settings(max_examples=60, deadline=None)
@given(
    st.recursive(
        st.none() | st.booleans() | st.integers() | st.text(max_size=6),
        lambda c: (
            st.lists(c, max_size=3) | st.dictionaries(st.sampled_from(["format", "name", "labels", "clips", "id", "frames"]), c, max_size=4)
        ),
    )
)
def test_odd_manifests_are_refused_not_crashed(v: object) -> None:
    with pytest.raises(FormatError):
        dm.parse_manifest(json.dumps(v).encode())


def test_folder_and_memory_give_the_same_dataset(made: Made, folder: Path) -> None:
    a, b = made.dataset(), dm.load_folder(folder / "dataset")
    for c in b.clips.values():
        c.media = a.clips[c.id].media
    assert dm.objects(a) == dm.objects(b)
    for cid in a.clips:
        fa, fb = a.open_frames(cid), b.open_frames(cid)
        assert fa is not None and fb is not None
        n = fa.numbers()[5]
        assert (fa.get(n) == fb.get(n)).all()  # type: ignore[union-attr]
    assert b.open_frames("c01") is b.open_frames("c01")


def test_objects_round_trip(made: Made) -> None:
    ds = made.dataset()
    ds.kin_shift[next(iter(ds.kinematics))] = -5
    tree, blobs = dm.objects(ds)
    again = dm.from_objects(tree, blobs.__getitem__)
    assert dm.objects(again) == (tree, blobs)
    canonical_json(tree)


def test_order_of_records_in_a_file_does_not_matter() -> None:
    rows = [f"{f},{i},{f + i},{i},5,5,1,1,1\n" for f in range(1, 5) for i in (1, 2)]
    out = []
    for order in (rows, rows[::-1]):
        ds = dm.build(
            json.dumps(manifest()).encode(),
            lambda p, o=order: {**FILES, "a.txt": "".join(o).encode(), "f.csv": b"frame,t_us\n0,0\n1,1\n2,2\n3,3\n"}[p],
        )
        out.append(dm.objects(ds))
    assert out[0] == out[1]


def test_missing_folder_and_unreadable_media(tmp_path: Path, folder: Path) -> None:
    with pytest.raises(FormatError, match="missing"):
        dm.load_folder(tmp_path)
    import shutil

    shutil.copytree(folder / "dataset", tmp_path / "d")
    (tmp_path / "d/clips/c01/frames.zip").write_bytes(b"PK not a zip")
    ds = dm.load_folder(tmp_path / "d")
    assert ds.open_frames("c01") is None and "not a readable zip" in ds.unopened["c01"]


# ── pictures ────────────────────────────────────────────────────────────────────────────────────


def test_zip_is_reproducible_and_lossless(made: Made, tmp_path: Path) -> None:
    images = {n: made.images["c01"][n] for n in list(made.images["c01"])[:4]}
    write_zip(tmp_path / "a.zip", images)
    write_zip(tmp_path / "b.zip", dict(reversed(images.items())))
    assert (tmp_path / "a.zip").read_bytes() == (tmp_path / "b.zip").read_bytes()
    z = open_media(tmp_path / "a.zip", [])
    assert z.numbers() == sorted(images)
    for n, img in images.items():
        got = z.get(n)
        assert got is not None and (got == img).all()
    assert z.get(99_999) is None
    assert png(images[min(images)])[:4] == b"\x89PNG"


def test_video_frames_are_read_in_order_and_backwards(made: Made, tmp_path: Path) -> None:
    import cv2

    path = tmp_path / "v.avi"
    imgs = [made.images["c01"][n] for n in list(made.images["c01"])[:12]]
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (480, 270))
    assert w.isOpened()
    for i in imgs:
        w.write(i)
    w.release()
    v = open_media(path, list(range(100, 112)))
    assert isinstance(v, VideoFrames) and v.numbers() == list(range(100, 112))
    for n in (107, 101, 111, 100):  # the decoder must reopen to go back
        got = v.get(n)
        assert got is not None
        errors = [abs(got.astype(int) - i.astype(int)).mean() for i in imgs]
        assert errors.index(min(errors)) == n - 100
    assert v.get(5) is None
    again = VideoFrames(path, list(range(100, 112)))
    again._decode = lambda n: None  # type: ignore[method-assign,assignment]
    assert again.get(107) is not None  # another reader of the same file takes it from the shared cache
    assert again.get(103) is None


def test_the_picture_cache_stays_within_its_bytes() -> None:
    import numpy as np

    from trackcheck.media import ImageCache

    c = ImageCache(1000)
    for i in range(10):
        c.put(("a", i), np.zeros(300, np.uint8))
    assert c.used == 900 and c.get(("a", 0)) is None and c.get(("a", 9)) is not None
    c.put(("a", 9), np.zeros(300, np.uint8))
    assert c.used == 900
    c.put(("big", 0), np.zeros(5000, np.uint8))
    assert c.used == 0 and not c.rows


def test_broken_media(tmp_path: Path) -> None:
    import zipfile

    with pytest.raises(MediaError, match="does not exist"):
        open_media(tmp_path / "no", [])
    (tmp_path / "x.avi").write_bytes(b"not a video")
    with pytest.raises(MediaError, match="cannot be opened"):
        open_media(tmp_path / "x.avi", [0])
    with zipfile.ZipFile(tmp_path / "e.zip", "w") as z:
        z.writestr("readme.txt", "x")
    with pytest.raises(MediaError, match="no numbered"):
        ZipFrames(tmp_path / "e.zip")
    with zipfile.ZipFile(tmp_path / "t.zip", "w") as z:
        z.writestr("a/frame_1.png", "x")
        z.writestr("b/frame_01.png", "x")
    with pytest.raises(MediaError, match="twice"):
        ZipFrames(tmp_path / "t.zip")
    with zipfile.ZipFile(tmp_path / "g.zip", "w") as z:
        z.writestr("frame_1.png", b"garbage")
        z.writestr("frame_2.png", b"")
    g = ZipFrames(tmp_path / "g.zip")
    assert g.get(1) is None and g.get(2) is None and g.get(3) is None
    assert ArrayFrames({}).numbers() == []


def test_a_small_file_that_unpacks_into_a_huge_one_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import zipfile

    from trackcheck import media

    with zipfile.ZipFile(tmp_path / "bomb.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("frame_1.png", b"\0" * 2_000_000)
    monkeypatch.setattr(media, "MAX_IMAGE", 1_000_000)
    with pytest.raises(MediaError, match="larger than"):
        ZipFrames(tmp_path / "bomb.zip")
    monkeypatch.setattr(media, "MAX_FRAMES", 0)
    monkeypatch.setattr(media, "MAX_IMAGE", 10**9)
    with pytest.raises(MediaError, match="more than 0 frames"):
        ZipFrames(tmp_path / "bomb.zip")
