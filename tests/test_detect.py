# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Every detector against a hand-made scene: the fault, and the ordinary situation that looks like it."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from helpers import SCHEMA, H, W, box, draw, drop, kinematics, line, move, scene, track

from trackcheck import detect
from trackcheck.dataset import Dataset
from trackcheck.detect.context import Context
from trackcheck.detect.pairs import agreement
from trackcheck.detect.pixels import Eyes
from trackcheck.media import ArrayFrames
from trackcheck.model import UNIT, Box, Clip, Finding, Layer, Rle, Shape


def found(ds: Dataset, kind: str = "") -> list[Finding]:
    return [f for f in detect.run(ds).findings if not kind or f.kind == kind]


SLOW = line(40, 30, 1.5)
LOW = line(60, 110, 2.0, 0.2)


def test_a_clean_scene_has_no_findings() -> None:
    assert found(scene([SLOW, LOW])) == []


# ── missing frames ──────────────────────────────────────────────────────────────────────────────


def test_skipped_frame_numbers() -> None:
    ds = scene([SLOW, LOW])
    ds.clips["c1"].frames = [f for f in ds.clips["c1"].frames if f[0] not in (20, 21)]
    for la in ds.layers.values():
        for t in la.tracks:
            t.shapes = [s for s in t.shapes if s.frame not in (20, 21)]
    (f,) = found(ds)
    assert (f.kind, f.first, f.last, f.confidence) == ("missing_frame", 20, 21, "sure")


def test_frame_lost_and_renumbered_shows_in_the_times() -> None:
    times = [i * 40_000 + (40_000 if i >= 30 else 0) for i in range(60)]
    (f,) = found(scene([lambda n: SLOW(n + (n >= 30)), lambda n: LOW(n + (n >= 30))], times=times), "missing_frame")
    assert (f.first, f.last, f.confidence) == (29, 30, "likely")


def test_a_change_of_frame_rate_is_not_a_lost_frame() -> None:
    times = [i * 33_000 if i < 30 else 30 * 33_000 + (i - 30) * 66_000 for i in range(60)]
    assert found(scene([SLOW, LOW], times=times), "missing_frame") == []


def test_one_long_interval_between_two_frame_rates_is_left_open() -> None:
    times = [i * 33_000 if i < 30 else 29 * 33_000 + 140_000 + (i - 30) * 66_000 for i in range(60)]
    assert found(scene([SLOW, LOW], times=times), "missing_frame") == []


def test_uneven_times_are_not_lost_frames() -> None:
    times = list(np.cumsum([33_000 + (i * 7919 % 9000) - 4500 for i in range(60)]))
    assert found(scene([SLOW, LOW], times=[int(t) for t in times]), "missing_frame") == []


def test_row_without_a_picture_and_labels_beyond_the_clip() -> None:
    ds = scene([SLOW, LOW])
    images = {i: draw([SLOW, LOW], i) for i in range(60) if i != 33}
    ds.open_frames = lambda c: ArrayFrames(images)
    t = ds.layers[("c1", "ann-a")].tracks[0]
    t.shapes.append(replace(t.shapes[-1], frame=64))
    got = {(f.first, f.last, f.annotator) for f in found(ds, "missing_frame")}
    assert got == {(33, 33, ""), (64, 64, "ann-a")}


# ── gaps ────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("frames", [range(20, 21), range(20, 25), range(10, 22)])
def test_a_hole_while_the_tool_is_seen(frames: range) -> None:
    ds = scene([SLOW, LOW])
    drop(ds, "1", frames)
    (f,) = found(ds)
    assert (f.kind, f.first, f.last, f.confidence) == ("track_gap", frames[0], frames[-1], f.confidence) and f.confidence != "unsure"
    assert [o["frame"] for o in f.fix] == list(frames)
    for o in f.fix:  # a straight line in time gives the true box back
        assert abs(o["box"][0] - round(SLOW(o["frame"])[0] * UNIT)) <= 100


def test_a_hole_behind_a_cover_is_an_occlusion() -> None:
    cover = lambda n: (60, 0, 260, 80) if 15 <= n < 30 else None
    ds = scene([lambda n: None if 15 <= n < 30 else SLOW(n), LOW], cover=cover)
    assert found(ds) == []
    ds = scene([SLOW, LOW])  # the same hole without the cover is a fault
    drop(ds, "1", range(15, 30))
    assert [f.kind for f in found(ds)] == ["track_gap"]


def test_a_tool_that_leaves_and_returns() -> None:
    def trip(n: int) -> tuple[float, float] | None:
        x = W - 45 + 120 * math.sin(min(max(n - 10, 0), 30) / 30 * math.pi)
        return (x, 40) if x < W - 14 else None

    assert found(scene([trip, LOW])) == []


def test_outside_marker_explains_a_hole() -> None:
    ds = scene([SLOW, LOW], fmt="cvat")
    drop(ds, "1", range(20, 25))
    t = ds.layers[("c1", "ann-a")].tracks[0]
    t.shapes.append(Shape(20, t.shapes[0].box, outside=True))
    assert found(ds, "track_gap") == []


def test_gap_without_pictures_is_less_certain() -> None:
    ds = scene([SLOW, LOW], pixels=False)
    drop(ds, "1", range(20, 23))
    (f,) = found(ds)
    assert f.confidence == "unsure"
    rep = detect.run(ds)
    assert any("no pictures" in s for s in rep.skipped)
    ds2 = scene([SLOW, LOW], pixels=False)
    drop(ds2, "1", range(10, 30))
    assert found(ds2) == []  # long: without pictures it may as well be an absence


def test_everything_missing_in_the_same_frames_is_one_finding() -> None:
    ds = scene([SLOW, LOW, line(200, 60, 0.5)])
    for src in "123":
        drop(ds, src, range(25, 28))
    (f,) = found(ds)
    assert (f.kind, f.first, f.last, len(f.tracks)) == ("missing_label", 25, 27, 3)
    assert len(f.fix) == 9


def test_two_holes_at_once_while_a_third_is_labelled_are_two_gaps() -> None:
    ds = scene([SLOW, LOW, line(200, 60, 0.5)])
    for src in "12":
        drop(ds, src, range(25, 28))
    assert sorted(f.kind for f in found(ds)) == ["track_gap", "track_gap"]


# ── jumps ───────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("frames", [[30], [30, 31], [30, 31, 32]])
def test_a_box_that_jumps_and_comes_back(frames: list[int]) -> None:
    ds = scene([SLOW, LOW])
    move(ds, "1", frames, 60, 40)
    (f,) = found(ds)
    assert (f.kind, f.first, f.last, f.confidence) == ("teleport", frames[0], frames[-1], "sure")


def test_a_real_dash_there_and_back_is_not_a_jump() -> None:
    dash = lambda n: (40 + 1.5 * n + (70 if n in (30, 31) else 0), 30.0)
    assert found(scene([dash, LOW])) == []


def test_a_real_dash_one_way_is_not_a_jump() -> None:
    assert found(scene([lambda n: (40 + n + (120 if n >= 30 else 0), 30.0), LOW])) == []


def test_jump_without_pictures_is_unsure() -> None:
    ds = scene([SLOW, LOW], pixels=False)
    move(ds, "1", [30], 60, 40)
    assert [(f.kind, f.confidence) for f in found(ds)] == [("teleport", "unsure")]


def test_uneven_frame_times_do_not_make_a_jump() -> None:
    # constant speed in time, but one interval is three times longer: the step in pixels is three times larger
    times = [i * 40_000 + (80_000 if i >= 30 else 0) for i in range(60)]
    p = lambda n: (20 + times[n] / 40_000 * 3.0, 30.0)
    assert found(scene([p, LOW], times=times), "teleport") == []


# ── identity ────────────────────────────────────────────────────────────────────────────────────


def swap(ds: Dataset, first: int, last: int) -> None:
    a, b = ds.layers[("c1", "ann-a")].tracks[:2]
    sa = [s for s in a.shapes if first <= s.frame <= last]
    sb = [s for s in b.shapes if first <= s.frame <= last]
    a.shapes = sorted([s for s in a.shapes if s not in sa] + sb, key=lambda s: s.frame)
    b.shapes = sorted([s for s in b.shapes if s not in sb] + sa, key=lambda s: s.frame)


@pytest.mark.parametrize("last", [59, 45])
def test_two_tracks_exchange_identities(last: int) -> None:
    ds = scene([SLOW, LOW], labels=["hook", "hook"])
    swap(ds, 30, last)
    (f,) = found(ds)
    assert (f.kind, f.first, f.last, f.confidence) == ("id_switch", 30, last, "sure")
    assert f.fix[0]["op"] == "swap"


def test_two_tools_that_really_change_places_keep_their_identities() -> None:
    a = lambda n: SLOW(n) if n < 30 else LOW(n)
    b = lambda n: LOW(n) if n < 30 else SLOW(n)
    assert found(scene([a, b], labels=["hook", "hook"]), "id_switch") == []


def test_crossing_paths_without_a_switch_are_left_alone() -> None:
    ds = scene([line(40, 60, 4), line(240, 66, -4)], labels=["hook", "hook"])
    assert found(ds, "id_switch") == []


def test_switch_at_a_crossing_is_seen_in_the_colours() -> None:
    ds = scene([line(40, 60, 4), line(240, 66, -4)], labels=["hook", "hook"])
    swap(ds, 25, 59)
    got = found(ds, "id_switch")
    assert len(got) == 1 and abs(got[0].first - 25) <= 10


def test_one_object_goes_on_under_a_new_id() -> None:
    ds = scene([SLOW, LOW])
    la = ds.layers[("c1", "ann-a")]
    old = la.tracks[0]
    la.tracks.append(track("9", "hook", {s.frame: s.box for s in old.shapes if s.frame >= 32}))
    old.shapes = [s for s in old.shapes if s.frame < 30]
    (f,) = found(ds)
    assert (f.kind, f.first) == ("id_switch", 32) and f.fix[0]["op"] == "join"


def test_another_tool_taking_the_place_is_not_a_switch() -> None:
    ds = scene(
        [lambda n: SLOW(n) if n < 30 else None, LOW, lambda n: (SLOW(n)[0] + 8, SLOW(n)[1] + 4) if n >= 33 else None],
        labels=["hook", "probe", "hook"],
    )
    assert found(ds, "id_switch") == []


# ── duplicates ──────────────────────────────────────────────────────────────────────────────────


def test_the_same_record_twice() -> None:
    ds = scene([SLOW, LOW])
    t = ds.layers[("c1", "ann-a")].tracks[0]
    t.shapes.insert(11, t.shapes[10])
    (f,) = found(ds)
    assert (f.kind, f.first) == ("duplicate", 10) and "identical" in f.message


def test_one_object_under_two_ids_and_two_objects_side_by_side() -> None:
    ds = scene([SLOW, LOW])
    la = ds.layers[("c1", "ann-a")]
    la.tracks.append(track("9", "hook", {s.frame: s.box.moved(60, -40) for s in la.tracks[0].shapes if 20 <= s.frame < 30}))
    (f,) = found(ds)
    assert (f.kind, f.first, f.last) == ("duplicate", 20, 29)
    assert {o["track"] for o in f.fix} == {la.tracks[-1].id}
    close = scene([SLOW, lambda n: (SLOW(n)[0] + 14, SLOW(n)[1] + 10)], labels=["hook", "hook"])
    assert found(close, "duplicate") == []


# ── boxes, masks, labels ────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("b", "says"),
    [
        (Box(-600, 1000, 3000, 3000), "past the 320x180"),
        (Box(3000, 1000, 1000, 3000), "swapped"),
        (Box(1000, 1000, 1000, 3000), "no area"),
        (Box(1000, 1000, 3000, H * UNIT + 201), "past"),
    ],
)
def test_boxes_that_are_not_in_the_picture(b: Box, says: str) -> None:
    ds = scene([SLOW, LOW])
    t = ds.layers[("c1", "ann-a")].tracks[0]
    t.shapes[20] = replace(t.shapes[20], box=b)
    f = found(ds, "box_outside")[0]
    assert says in f.message and f.first == 20


def test_the_proposed_box_fits_its_neighbours() -> None:
    for b, same in ((Box(-5000, 3000, 11000, 5400), False), (Box(0, 0, 0, 0), False), (None, True)):
        ds = scene([SLOW, LOW])
        t = ds.layers[("c1", "ann-a")].tracks[0]
        old = t.shapes[20].box
        t.shapes[20] = replace(t.shapes[20], box=b or Box(old.x2, old.y1, old.x1, old.y2))
        got = found(ds, "box_outside")[0].fix[0]["box"]
        assert (got == old.as_list()) if same else all(abs(p - q) <= 100 for p, q in zip(got, old.as_list(), strict=True))


def test_rounding_at_the_edge_is_not_a_fault() -> None:
    ds = scene([lambda n: (W - 40.0, 40.0 + 0.2 * n), LOW])
    t = ds.layers[("c1", "ann-a")].tracks[0]
    t.shapes[5] = replace(t.shapes[5], box=Box(t.shapes[5].box.x1, t.shapes[5].box.y1, W * UNIT + 200, t.shapes[5].box.y2))
    assert found(ds) == []


def masked(**kw: object) -> list[Finding]:
    ds = scene([SLOW, LOW])
    t = ds.layers[("c1", "ann-a")].tracks[0]
    t.shapes[20] = replace(t.shapes[20], **kw)  # type: ignore[arg-type]
    return found(ds, "invalid_mask")


def test_masks() -> None:
    b = box(*SLOW(20))
    good = (b.x1, b.y1, b.x2, b.y1, b.x2, b.y2, b.x1, b.y2)
    real = 40 * 24 * UNIT
    assert masked(polys=(good,), area=real) == []
    assert masked(polys=(good,), area=real * 118 // 100) == []  # raster and polygon differ a little
    assert "declared area" in masked(polys=(good,), area=real * 2)[0].message
    assert "cross" in masked(polys=((b.x1, b.y1, b.x2, b.y2, b.x2, b.y1, b.x1, b.y2),))[0].message
    far = tuple(v + (9000 if i % 2 == 0 else 0) for i, v in enumerate(good))
    assert "different places" in masked(polys=(far,))[0].message
    full = np.zeros((H, W), bool)
    full[b.y1 // 100 : b.y2 // 100, b.x1 // 100 : b.x2 // 100] = True
    from trackcheck.formats.rle import from_array

    assert masked(rle=from_array(full)) == []
    assert "the mask is 320x100" in masked(rle=from_array(full[:100]))[0].message
    assert "different places" in masked(rle=from_array(np.roll(full, 60, axis=1)))[0].message
    assert "add up" in masked(rle=Rle(H, W, (5, 5)))[0].message
    assert masked(rle=Rle(2, 2, (1, 3), "row", b.x1 // 100, b.y1 // 100))  # a 2x2 mask in a 40x24 box
    assert "broken" in masked(note="broken")[0].message


def test_labels_outside_the_schema_with_a_hint() -> None:
    ds = scene([SLOW, LOW])
    ds.layers[("c1", "ann-a")].tracks[0].label = "Hook "
    (f,) = found(ds)
    assert f.kind == "schema_drift" and f.fix[0]["label"] == "hook"
    ds.layers[("c1", "ann-a")].tracks[0].label = "banana"
    assert found(ds)[0].fix == ()


def test_attribute_values_and_two_labels_on_one_object() -> None:
    ds = scene([SLOW, LOW], labels=["hook", "probe"])
    t = ds.layers[("c1", "ann-a")].tracks[0]
    t.shapes[5] = replace(t.shapes[5], attrs=(("state", "ajar"),))
    t.shapes[6] = replace(t.shapes[6], attrs=(("state", "open"), ("free", "text")))
    t.shapes[7] = replace(t.shapes[7], extra=(("second label", "probe"),))
    assert sorted(f.message.split(": ")[1][:20] for f in found(ds)) == sorted(
        ["attribute 'free' is ", "one object has two l", "state='ajar' is not "]
    )


def test_category_ids_that_change_meaning() -> None:
    ds = scene([SLOW], fmt="coco")
    for k in ("c2", "c3"):
        more = scene([SLOW], clip=k, fmt="coco", recording=k)
        ds.clips[k] = more.clips[k]
        ds.layers[(k, "ann-a")] = more.layers[(k, "ann-a")]
    for k, names in (("c1", "hook probe"), ("c2", "hook probe"), ("c3", "probe hook")):
        ds.layers[(k, "ann-a")].categories = {str(i): n for i, n in enumerate(names.split(), 1)}
    got = [f for f in found(ds, "schema_drift")]
    assert [(f.clip, f.fix[0]["op"]) for f in got] == [("c3", "recategorise")]
    ds.layers.pop(("c2", "ann-a"))  # one against one: nobody can say who is right
    assert found(ds, "schema_drift") == []


# ── clocks ──────────────────────────────────────────────────────────────────────────────────────


def wander(n: float) -> tuple[float, float]:
    return 120 + 60 * math.sin(n / 9) + 25 * math.sin(n / 4.1 + 1), 80 + 30 * math.sin(n / 6.5 + 2)


def clocked(offset: int, path=wander, n: int = 150, arms: dict[str, str] | None = None, stretch: float = 0.0) -> Dataset:  # type: ignore[no-untyped-def]
    ds = scene([path], n=n, labels=["hook"])
    ds.clips["c1"].arms, ds.clips["c1"].um_per_px = arms or {"A1": "hook"}, 100
    rows = kinematics(path, n, offset_us=offset)
    ds.kinematics["c1"] = [replace(s, t_us=round(s.t_us * (1 + stretch))) for s in rows]
    return ds


@pytest.mark.parametrize("ms", [-420, -120, 90, 250, 640])
def test_clock_offset_is_measured(ms: int) -> None:
    (f,) = found(clocked(ms * 1000))
    assert f.kind == "clock_offset"
    assert abs(f.fix[0]["us"] + ms * 1000) <= 30_000
    assert ("ahead" if ms > 0 else "behind") in f.message


@pytest.mark.parametrize("ms", [0, 20, -30])
def test_small_offsets_are_left_alone(ms: int) -> None:
    assert found(clocked(ms * 1000)) == []


def test_a_frame_of_difference_is_left_alone_even_when_it_could_be_measured(monkeypatch: pytest.MonkeyPatch) -> None:
    sharp = lambda n: (150 + 50 * math.sin(n / 3.1) + 30 * math.sin(n * n / 150), 80 + 20 * math.sin(n / 2.3))
    ds = clocked(40_000, sharp)
    assert found(ds) == []
    monkeypatch.setattr("trackcheck.detect.sync.MIN_LAG_US", 0)
    assert [f.kind for f in found(ds)] == ["clock_offset"]


def test_still_and_periodic_movement_cannot_be_compared(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("trackcheck.detect.sync.FAR_US", 1_210_000)  # without the look further out: the peaks inside alone say it
    for path in (lambda n: (100 + 0.01 * math.sin(n), 80.0), lambda n: (120 + 50 * math.sin(n * 2 * math.pi / 25), 80.0)):
        ds = clocked(300_000, path)
        rep = detect.run(ds)
        assert [f for f in rep.findings if f.kind == "clock_offset"] == []
        assert any("c1" in s and "clock" in s for s in rep.skipped)


def test_drifting_clock_gets_no_shift() -> None:
    (f,) = found(clocked(-100_000, stretch=0.06))
    assert "drifts" in f.message and f.fix == ()


def test_an_accepted_shift_is_applied_before_the_check() -> None:
    ds = clocked(250_000)
    ds.kin_shift["c1"] = -250_000
    assert found(ds) == []


def test_arm_of_another_label_is_not_compared() -> None:
    ds = clocked(250_000, arms={"A1": "probe"})
    assert found(ds) == []


# ── two annotators ──────────────────────────────────────────────────────────────────────────────


def second(ds: Dataset, change) -> Dataset:  # type: ignore[no-untyped-def]
    la = ds.layers[("c1", "ann-a")]
    b = Layer("c1", "ann-b", "mot", declared=dict(la.declared))
    for t in la.tracks:
        boxes = {s.frame: change(t.src_id, s.frame, s.box) for s in t.shapes}
        b.tracks.append(track(t.src_id, t.label, {f: x for f, x in boxes.items() if x is not None}, who="ann-b"))
    ds.layers[("c1", "ann-b")] = b
    return ds


def test_small_differences_are_agreement() -> None:
    ds = second(scene([SLOW, LOW]), lambda src, f, b: b.moved(80 * (-1) ** f, 60) if 2 <= f < 58 else None)
    assert found(ds) == []
    r = agreement(ds.layers[("c1", "ann-a")], ds.layers[("c1", "ann-b")], ds.clips["c1"])
    assert r.matched == 112 and r.only_a == 8 and r.only_b == 0 and r.same_label == 112
    assert r.mean_iou is not None and 0.9 < r.mean_iou < 1


def test_one_object_drawn_elsewhere_is_one_finding() -> None:
    ds = second(scene([SLOW, LOW]), lambda src, f, b: b.moved(0, 6000) if src == "1" and 20 <= f < 35 else b)
    (f,) = found(ds)
    assert (f.kind, f.first, f.last, len(f.tracks), f.annotator) == ("disagreement", 20, 34, 2, "ann-b")
    assert f.fix[0]["op"] == "copy_shapes"


def test_an_object_one_of_them_left_out() -> None:
    ds = second(scene([SLOW, LOW], fmt="cvat"), lambda src, f, b: None if src == "2" else b)
    (f,) = found(ds)
    assert f.kind == "disagreement" and "ann-a labels an object in 60 frames, ann-b does not" in f.message


def test_different_labels_for_one_object() -> None:
    ds = second(scene([SLOW, LOW]), lambda src, f, b: b)
    ds.layers[("c1", "ann-b")].tracks[0].label = "roller"
    (f,) = found(ds)
    assert "different labels" in f.message


def test_a_hole_that_is_already_a_gap_is_not_a_disagreement_too() -> None:
    ds = second(scene([SLOW, LOW]), lambda src, f, b: None if src == "1" and 20 <= f < 30 else b)
    assert [(f.kind, f.annotator) for f in found(ds)] == [("track_gap", "ann-b")]


def test_hidden_boxes_one_keeps_and_the_other_drops_are_a_habit() -> None:
    ds = second(scene([SLOW, LOW], fmt="cvat"), lambda src, f, b: None if src == "1" and f >= 40 else b)
    t = ds.layers[("c1", "ann-a")].tracks[0]
    t.shapes = [replace(s, occluded=s.frame >= 40) for s in t.shapes]
    assert found(ds, "disagreement") == []


# ── leakage ─────────────────────────────────────────────────────────────────────────────────────


def two(a, b, **kw):  # type: ignore[no-untyped-def]
    ds = scene(a, clip="c1", recording="rec-1", split="train")
    other = scene(b, clip="c2", recording=kw.get("recording", "rec-2"), split=kw.get("split", "test"))
    ds.clips["c2"] = other.clips["c2"]
    ds.layers[("c2", "ann-a")] = other.layers[("c2", "ann-a")]
    one, two_ = ds.open_frames, other.open_frames
    ds.open_frames = lambda c: one(c) if c == "c1" else two_(c)
    return ds


PATHS = [line(30, 30, 3), line(200, 110, -2, 0.2)]


def test_one_recording_in_two_splits() -> None:
    (f,) = found(two(PATHS, [line(60, 100, 1), SLOW], recording="rec-1"))
    assert f.kind == "leakage" and (f.clip, f.key, f.confidence) == ("c1", "c2", "sure")
    assert found(two(PATHS, PATHS, split="train", recording="rec-1")) == []


def test_the_same_pictures_under_another_name_even_shifted_in_time() -> None:
    assert [f.kind for f in found(two(PATHS, PATHS))] == ["leakage"]
    later = [lambda n, p=p: p(n + 12) for p in PATHS]
    assert [f.kind for f in found(two(PATHS, later))] == ["leakage"]


def test_the_same_room_with_other_movement_is_not_a_leak() -> None:
    assert found(two(PATHS, [line(250, 130, -3), line(40, 40, 2, 1)])) == []


def test_two_still_clips_of_one_room_are_not_called_a_leak() -> None:
    still = [lambda n: (100.0, 60.0)]
    assert found(two(still, still), "leakage") == []


def test_one_finding_per_clip_however_many_share_the_recording() -> None:
    ds = two(PATHS, PATHS, recording="rec-1")
    ds.clips["c0"] = replace(ds.clips["c1"], id="c0", recording="rec-1")
    ds.open_frames = lambda c: None
    assert [(f.clip, f.key) for f in found(ds, "leakage")] == [("c0", "c2")]


# ── pictures ────────────────────────────────────────────────────────────────────────────────────


def test_eyes_find_what_is_there_and_not_what_is_not() -> None:
    frames = ArrayFrames({0: draw([SLOW], 0), 1: draw([lambda n: (90.0, 90.0)], 1), 2: draw([], 2)})
    eyes = Eyes(frames)
    ref = [(0, box(*SLOW(0)))]
    assert (eyes.match(ref, 1, box(92, 88), 8) or 0) > 950
    assert (eyes.match(ref, 2, box(92, 88), 8) or 0) < 480
    assert eyes.match(ref, 9, box(92, 88), 8) is None
    assert eyes.match([(0, Box(0, 0, 200, 200))], 1, box(0, 0), 8) is None  # two pixels are nothing to look at
    assert Eyes(None).colours(0, box(1, 1)) is None
    a, b = eyes.colours(0, box(*SLOW(0))), eyes.colours(2, box(*SLOW(0)))
    assert a is not None and b is not None and eyes.distance(a, a) == 0 and eyes.distance(a, b) > 500


def test_context_interpolates_in_time_not_in_frame_numbers() -> None:
    ds = scene([SLOW], n=5, times=[0, 10_000, 20_000, 110_000, 120_000])
    ctx = Context(ds)
    a, b = Shape(1, Box(0, 0, 100, 100)), Shape(3, Box(1000, 0, 1100, 100))
    assert ctx.at("c1", a, b, 2).x1 == 100
    assert ctx.at("c1", a, Shape(9, Box(1000, 0, 1100, 100)), 5).x1 == 500  # unknown time: frame numbers


def test_report_is_sorted_unique_and_counts_frames() -> None:
    ds = scene([SLOW, LOW])
    drop(ds, "1", range(30, 33))
    drop(ds, "2", range(10, 12))
    rep = detect.run(ds)
    assert [f.first for f in rep.findings] == [10, 30]
    assert rep.frames == 60 and rep.layers == 1 and rep.counts()["track_gap"] == 2
    assert len({f.id for f in rep.findings}) == 2
    ds2 = Dataset("empty", SCHEMA, {"c": Clip("c", "r", "train", W, H, [(0, 0)])})
    assert detect.run(ds2).findings == []
