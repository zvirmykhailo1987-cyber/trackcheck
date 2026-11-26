# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""What a second audit found in the media: files that cannot be opened, files that were never closed."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import struct
import zipfile
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pytest
from test_audit_formats import FRAMES, ann, cvat, picture, with_media, xbox

from trackcheck import cli, detect, media
from trackcheck.dataset import build, load_folder
from trackcheck.store import Store

Break = Callable[[bytes], bytes]
BROKEN: dict[str, Break] = {
    "cut in half": lambda b: b[: len(b) // 2],
    "random bytes": lambda b: hashlib.shake_256(b).digest(5000),
    "a zip's first bytes and nothing else": lambda b: b[:30],
    "empty": lambda b: b"",
    "a text": lambda b: b"this is not a video",
    "a zip without pictures": lambda b: b"PK\x05\x06" + bytes(18),
    "a directory that lies about its size": lambda b: b[:-12] + struct.pack("<II", 2**31, 2**31 - 5) + b[-4:],
}


@pytest.mark.parametrize("how", sorted(BROKEN))
def test_h1_media_that_cannot_be_opened_is_a_sure_finding_everywhere(tmp_path: Path, how: str) -> None:
    root = with_media(tmp_path / "d", {i: picture(i) for i in range(20)})
    (root / "m.zip").write_bytes(BROKEN[how]((root / "m.zip").read_bytes()))
    found = detect.run(load_folder(root)).findings
    assert [(f.kind, f.confidence) for f in found if f.confidence == "sure"] == [("missing_frame", "sure")]
    assert cli.run(["check", str(root)]) == 1
    st = Store(tmp_path / "s")
    v = st.import_folder(root, "sam")
    said = [f for f in st.findings(v.id) if f.kind == "missing_frame"]
    assert [(f.first, f.last, f.confidence) for f in said] == [(0, 19, "sure")] and str(tmp_path) not in "".join(said[0].evidence)


def test_h1_media_that_is_not_there_is_a_finding_of_the_check(tmp_path: Path) -> None:
    root = with_media(tmp_path / "d", {i: picture(i) for i in range(20)})
    (root / "m.zip").unlink()
    assert cli.run(["check", str(root)]) == 1
    doc = json.loads((root / "dataset.json").read_text("utf8"))
    doc["clips"][0]["media"] = "../m.zip"
    (root / "dataset.json").write_text(json.dumps(doc))
    assert cli.run(["check", str(root)]) != 0


def test_h1_two_empty_media_files_are_not_the_same_recording() -> None:
    clips = []
    for c, split in (("a", "train"), ("b", "test")):
        clips.append(
            {
                "id": c,
                "recording": c,
                "split": split,
                "width": 480,
                "height": 270,
                "frames": "f",
                "media": "m.zip",
                "annotations": [ann("cvat")],
            }
        )
    doc = {"format": "trackcheck/dataset/1", "name": "x", "labels": {"a": {}}, "clips": clips}
    ds = build(json.dumps(doc).encode(), lambda k: {"f": FRAMES, "a": cvat(xbox(0))}[k])
    assert ds.media_hash("a") == ds.media_hash("b")
    assert not [f for f in detect.run(ds).findings if f.kind == "leakage"]
    ds.open_frames = lambda _c: media.ArrayFrames({i: picture(i) for i in range(100)})
    assert [f.confidence for f in detect.run(ds).findings if f.kind == "leakage"] == ["sure"]


def test_h2_no_clip_is_left_out_however_many_there_are(tmp_path: Path) -> None:
    n = 90
    good = media.png(picture(1))
    for k in range(n):
        with zipfile.ZipFile(tmp_path / f"m{k}.zip", "w") as z:
            for i in range(4):
                z.writestr(f"f_{i:03d}.png", (b"garbage" if i == 2 else good) + bytes([k]))
    clips = [
        {
            "id": f"c{k}",
            "recording": f"r{k}",
            "split": "train",
            "width": 160,
            "height": 90,
            "frames": "f",
            "media": f"m{k}.zip",
            "annotations": [],
        }
        for k in range(n)
    ]
    (tmp_path / "f").write_bytes(b"frame,t_us\n" + b"".join(b"%d,%d\n" % (i, i * 40000) for i in range(4)))
    doc = {"format": "trackcheck/dataset/1", "name": "x", "labels": {"a": {}}, "clips": clips}
    (tmp_path / "dataset.json").write_text(json.dumps(doc))
    ds = load_folder(tmp_path)
    found = detect.run(ds).findings
    assert len({f.clip for f in found if f.kind == "missing_frame" and f.first == 2}) == n
    held = [f for c in ds.clips if isinstance(f := ds.open_frames(c), media.ZipFrames) and f.zip is not None]
    assert 0 < len(held) <= media.HANDLES.limit


def test_h2_a_file_that_was_closed_for_another_is_opened_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(media, "HANDLES", media.Handles(1))
    monkeypatch.setattr(media, "CACHE", media.ImageCache(0))
    a = media.open_media(with_media(tmp_path / "a", {i: picture(i) for i in range(3)}) / "m.zip", [])
    b = media.open_media(with_media(tmp_path / "b", {i: picture(i + 5) for i in range(3)}) / "m.zip", [])
    assert isinstance(a, media.ZipFrames) and isinstance(b, media.ZipFrames)
    for _ in range(3):
        assert (a.get(1) == picture(1)).all() and (b.get(1) == picture(6)).all()  # type: ignore[union-attr]
        assert a.zip is None and b.zip is not None
    with a.lock:  # somebody is reading from it: it is not closed under their hands
        a.zip = zipfile.ZipFile(a.path)
        media.HANDLES.used(a)
        assert (b.get(2) == picture(7)).all() and a.zip is not None  # type: ignore[union-attr]
    del a, b
    gc.collect()
    assert all(ref() is None for ref in media.HANDLES.rows.values())


def test_h2_a_video_that_was_closed_goes_on_where_it_was_asked_for(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "v.avi"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 48))
    for i in range(12):
        vw.write(np.full((48, 64, 3), 20 * i, np.uint8))
    vw.release()
    v = media.open_media(path, list(range(12)), (64, 48))
    assert isinstance(v, media.VideoFrames)
    for n in (3, 4, 1, 9):
        v.close()
        monkeypatch.setattr(media, "CACHE", media.ImageCache(0))
        img = v.get(n)
        assert img is not None and abs(float(img.mean()) - 20 * n) < 4
    v.close()
    os.remove(path)  # nothing holds it


def test_m_a_picture_is_read_as_it_is_stored(tmp_path: Path) -> None:
    """An orientation mark in a JPEG turns what a viewer shows. Boxes are about the stored pixels."""
    img = np.zeros((270, 480, 3), np.uint8)
    img[:60, :60] = 255
    j = cv2.imencode(".jpg", img)[1].tobytes()
    mark = b"Exif\0\0II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x06\0\0\0\0\0\0\0"
    with zipfile.ZipFile(tmp_path / "m.zip", "w") as z:
        z.writestr("f_000.jpg", j[:2] + b"\xff\xe1" + struct.pack(">H", len(mark) + 2) + mark + j[2:])
    got = media.open_media(tmp_path / "m.zip", [0], (480, 270)).get(0)
    assert got is not None and got.shape == (270, 480, 3) and got[:50, :50].mean() > 240


def test_5_the_generator_writes_the_same_bytes_on_every_system(tmp_path: Path) -> None:
    media.write_zip(tmp_path / "a.zip", {0: picture(1), 7: picture(2)})
    with zipfile.ZipFile(tmp_path / "a.zip") as z:
        assert {i.create_system for i in z.infolist()} == {3}
    raw = (tmp_path / "a.zip").read_bytes()
    at = raw.index(b"PK\x01\x02")
    assert raw[at + 5] == 3  # "version made by", upper byte: Unix


def test_m_pictures_that_belong_to_no_row_and_pictures_that_are_all_one_are_said(tmp_path: Path) -> None:
    same = {i: picture(1) for i in range(30)}
    rep = detect.run(load_folder(with_media(tmp_path / "d", same)))
    assert any("10 pictures belong to no row" in s for s in rep.skipped) and any("look the same" in s for s in rep.skipped)
