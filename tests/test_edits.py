# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
from helpers import H, W, box, line, scene, track

from trackcheck import detect, edits
from trackcheck.dataset import Dataset, objects
from trackcheck.model import UNIT, Layer, Shape

PATHS = [line(40, 30, 1.5), line(60, 110, 2.0, 0.2)]
BASE = {"clip": "c1", "annotator": "ann-a"}


def ids(ds: Dataset) -> list[str]:
    return [t.id for t in ds.layers[("c1", "ann-a")].tracks]


def do(ds: Dataset, **op: Any) -> Dataset:
    return edits.apply(ds, [{**BASE, **op} if op["op"] not in ("shift_kinematics", "move_clip") else {"clip": "c1", **op}])


def shapes(ds: Dataset, i: int = 0) -> list[Shape]:
    return ds.layers[("c1", "ann-a")].tracks[i].shapes


def test_set_box_replaces_or_adds_and_drops_the_mask() -> None:
    ds = scene(PATHS)
    t = ids(ds)[0]
    s = shapes(ds)[5]
    shapes(ds)[5] = replace(s, polys=((0, 0, 1, 1, 2, 0),), attrs=(("state", "open"),))
    b = box(10, 10)
    out = do(ds, op="set_box", track=t, frame=5, box=b.as_list())
    got = next(x for x in shapes(out) if x.frame == 5)
    assert got.box == b and got.polys == () and got.attrs == (("state", "open"),)
    shapes(ds).pop(7)
    out = do(ds, op="set_box", track=t, frame=7, box=b.as_list())
    assert [x.frame for x in shapes(out)] == list(range(60))
    assert shapes(ds)[7].frame == 8  # the original is untouched


def test_set_box_takes_away_an_outside_marker() -> None:
    ds = scene(PATHS, fmt="cvat")
    t = ds.layers[("c1", "ann-a")].tracks[0]
    t.shapes = [replace(s, outside=True) if s.frame == 9 else s for s in t.shapes]
    out = do(ds, op="set_box", track=t.id, frame=9, box=box(1, 1).as_list())
    assert [s.outside for s in shapes(out) if s.frame == 9] == [False]


@pytest.mark.parametrize(
    ("op", "says"),
    [
        ({"op": "set_box", "track": "T", "frame": 999, "box": [0, 0, 100, 100]}, "no such frame"),
        ({"op": "set_box", "track": "T", "frame": 1, "box": [0, 0, W * UNIT + 1, 100]}, "leaves the picture"),
        ({"op": "set_box", "track": "T", "frame": 1, "box": [0, 0, 0, 100]}, "no area"),
        ({"op": "set_box", "track": "T", "frame": 1, "box": [0, 0, 1.5, 100]}, "four integers"),
        ({"op": "set_box", "track": "T", "frame": 1, "box": [0, 0, 100]}, "four integers"),
        ({"op": "set_box", "track": "nope", "frame": 1, "box": [0, 0, 100, 100]}, "no longer exists"),
        ({"op": "set_box", "track": "T", "frame": True, "box": [0, 0, 100, 100]}, "frame must be int"),
        ({"op": "set_box", "track": "T", "frame": 1, "box": [0, 0, 100, 100], "extra": 1}, "expected the fields"),
        ({"op": "delete_shape", "track": "T", "frame": 999}, "no record"),
        ({"op": "delete_extra", "track": "T", "frame": 3}, "one record"),
        ({"op": "drop_mask", "track": "T", "frame": 3}, "no mask"),
        ({"op": "swap", "a": "T", "b": "T", "first": 1, "last": 2}, "two tracks"),
        ({"op": "swap", "a": "T", "b": "U", "first": 5, "last": 2}, "before the first"),
        ({"op": "join", "into": "T", "from": "U"}, "one label"),
        ({"op": "relabel", "track": "T", "label": "banana"}, "not in the schema"),
        ({"op": "recategorise", "map": {"9": "hook"}}, "whole numbers"),
        ({"op": "recategorise", "map": {"9": 1}}, "id to name"),
        ({"op": "copy_shapes", "from": "ann-a", "from_track": "T", "track": "U", "first": 900, "last": 950}, "nothing to copy"),
        ({"op": "copy_shapes", "from": "ann-z", "from_track": "T", "track": "U", "first": 1, "last": 2}, "no annotations by"),
        ({"op": "shift_kinematics", "us": 5}, "no kinematics"),
        ({"op": "shift_kinematics", "us": 10**11}, "more than an hour"),
        ({"op": "move_clip", "split": "holdout"}, "unknown split"),
        ({"op": "relabel", "track": "", "label": "hook"}, "empty or too long"),
        ({"op": "explode"}, "unknown operation"),
    ],
)
def test_operations_that_do_not_fit(op: dict[str, Any], says: str) -> None:
    ds = scene(PATHS)
    a, b = ids(ds)
    op = {k: {"T": a, "U": b}.get(v, v) if isinstance(v, str) else v for k, v in op.items()}
    before = objects(ds)
    with pytest.raises(edits.OpError, match=says):
        do(ds, **op)
    assert objects(ds) == before


def test_unknown_clip_and_wrong_types() -> None:
    with pytest.raises(edits.OpError, match="no clip"):
        edits.apply(scene(PATHS), [{"op": "move_clip", "clip": "zz", "split": "val"}])
    for bad in (None, [], "x", {"op": []}, {}):
        with pytest.raises((edits.OpError, TypeError)):
            edits.check(bad)


def test_one_bad_operation_stops_all_of_them() -> None:
    ds = scene(PATHS)
    good = {**BASE, "op": "delete_shape", "track": ids(ds)[0], "frame": 3}
    with pytest.raises(edits.OpError):
        edits.apply(ds, [good, good])


def test_delete_shape_and_the_last_one_takes_the_track() -> None:
    ds = scene(PATHS)
    out = do(ds, op="delete_shape", track=ids(ds)[0], frame=3)
    assert [s.frame for s in shapes(out)][:5] == [0, 1, 2, 4, 5]
    t = ids(ds)[0]
    out = edits.apply(ds, [{**BASE, "op": "delete_shape", "track": t, "frame": f} for f in range(60)])
    assert len(ids(out)) == 1


def test_delete_extra_keeps_the_record_that_fits_the_neighbours() -> None:
    ds = scene(PATHS)
    t = ds.layers[("c1", "ann-a")].tracks[0]
    right = t.shapes[10]
    t.shapes.insert(10, replace(right, box=right.box.moved(900, 0)))
    out = do(ds, op="delete_extra", track=t.id, frame=10)
    assert [s.box for s in shapes(out) if s.frame == 10] == [right.box]
    t.shapes = [right, replace(right, box=right.box.moved(5, 5))]
    assert len(shapes(do(ds, op="delete_extra", track=t.id, frame=10))) == 1


def test_swap_undoes_a_swap_and_the_finding_goes_away() -> None:
    ds = scene(PATHS, labels=["hook", "hook"])
    a, b = ids(ds)
    wrong = do(ds, op="swap", a=a, b=b, first=30, last=59)
    (f,) = detect.run(wrong).findings
    assert f.kind == "id_switch"
    wrong.open_frames = ds.open_frames
    fixed = edits.apply(wrong, list(f.fix))
    assert objects(fixed)[0]["clips"][0]["layers"] == objects(ds.copy())[0]["clips"][0]["layers"]


def test_join_moves_shapes_and_removes_the_marker_between() -> None:
    ds = scene(PATHS, labels=["hook", "hook"], fmt="cvat")
    la = ds.layers[("c1", "ann-a")]
    a = la.tracks[0]
    tail = [s for s in a.shapes if s.frame >= 30]
    a.shapes = [s for s in a.shapes if s.frame < 30] + [replace(tail[0], outside=True)]
    la.tracks.append(track("9", "hook", {s.frame: s.box for s in tail}))
    out = do(ds, op="join", into=a.id, **{"from": la.tracks[-1].id})
    assert [s.frame for s in shapes(out)] == list(range(60)) and not any(s.outside for s in shapes(out))
    assert len(ids(out)) == 2


def test_relabel_and_categories() -> None:
    ds = scene(PATHS, fmt="coco")
    la = ds.layers[("c1", "ann-a")]
    la.tracks[0].label = "Hook"
    la.declared["Hook"] = ["state"]
    la.categories = {"1": "probe", "2": "hook"}
    out = do(ds, op="relabel", track=la.tracks[0].id, label="hook")
    got = out.layers[("c1", "ann-a")]
    assert got.tracks[0].label == "hook" and "Hook" not in got.declared
    with pytest.raises(edits.OpError, match="no id"):  # a track would be left without a number
        do(ds, op="recategorise", map={"1": "hook", "2": "probe"})
    out = do(out, op="recategorise", map={"1": "hook", "2": "probe"})
    assert out.layers[("c1", "ann-a")].categories == {"1": "hook", "2": "probe"}


def test_drop_mask_keeps_the_box() -> None:
    ds = scene(PATHS)
    s = shapes(ds)[4]
    shapes(ds)[4] = replace(s, polys=((1, 1, 2, 2),), area=5, note="x")
    got = shapes(do(ds, op="drop_mask", track=ids(ds)[0], frame=4))[4]
    assert got.box == s.box and not got.polys and got.area is None and not got.note


def test_copy_shapes_from_the_other_annotator() -> None:
    ds = scene(PATHS)
    b = Layer("c1", "ann-b", "mot", declared={})
    b.tracks.append(track("1", "hook", {f: box(5, 5) for f in range(60)}, who="ann-b", attrs=(("visibility", "1"),)))
    ds.layers[("c1", "ann-b")] = b
    src = ds.layers[("c1", "ann-a")].tracks[0]
    out = edits.apply(
        ds,
        [
            {
                "op": "copy_shapes",
                "clip": "c1",
                "from": "ann-a",
                "from_track": src.id,
                "annotator": "ann-b",
                "track": b.tracks[0].id,
                "first": 10,
                "last": 12,
            }
        ],
    )
    got = out.layers[("c1", "ann-b")].tracks[0].shapes
    assert [s.box == src.shapes[s.frame].box for s in got][9:14] == [False, True, True, True, False]
    assert all(s.attrs == (("visibility", "1"),) for s in got) and len(got) == 60


def test_shift_adds_up_and_moving_a_clip_moves_its_recording() -> None:
    ds = scene(PATHS)
    ds.kinematics["c1"] = []
    ds.clips["c2"] = replace(ds.clips["c1"], id="c2")
    ds.clips["c3"] = replace(ds.clips["c1"], id="c3", recording="other")
    out = edits.apply(ds, [{"op": "shift_kinematics", "clip": "c1", "us": 5}] * 2 + [{"op": "move_clip", "clip": "c2", "split": "val"}])
    assert out.kin_shift == {"c1": 10}
    assert [c.split for c in out.clips.values()] == ["val", "val", "train"]
    assert [c.split for c in ds.clips.values()] == ["train"] * 3


def test_every_operation_has_fields_words_and_code() -> None:
    assert set(edits.FIELDS) == set(edits.APPLY) == set(edits.SAYS)


def test_boxes_stay_inside_the_picture() -> None:
    ds = scene(PATHS)
    out = do(ds, op="set_box", track=ids(ds)[0], frame=1, box=[0, 0, W * UNIT, H * UNIT])
    assert shapes(out)[1].box.area == W * H * UNIT * UNIT
