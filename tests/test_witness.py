# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""What the checks may conclude from pictures, and what they must not. The situations come from the first run on
datasets by another author: covers with edges, cameras that move, light that changes, tools that stay."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import cv2
import numpy as np
import pytest
from helpers import H, W, box, draw, drop, kinematics, line, move, scene, track

from trackcheck import detect
from trackcheck.dataset import Dataset
from trackcheck.detect import leaks, sync
from trackcheck.detect.context import Context, curved, sample
from trackcheck.detect.pixels import Eyes, thumbnails
from trackcheck.media import ArrayFrames
from trackcheck.model import UNIT, Box, Clip, Finding, Layer, Shape, Track, track_id

FAST = line(10, 60, 4.0)  # crosses the picture in a minute: every place is seen with and without it
LOW = line(40, 120, 2.0, 0.1)
POST = (120, 30, 150, 110)  # x1, y1, x2, y2


def frames_of(ds: Dataset, fn: Any) -> None:
    """Change every picture of a scene."""
    old = ds.open_frames("c1")
    assert old is not None
    made = {n: fn(n, old.get(n).copy()) for n in old.numbers()}  # type: ignore[union-attr]
    ds.open_frames = lambda c: ArrayFrames(made) if c == "c1" else None


def found(ds: Dataset, kind: str = "") -> list[Finding]:
    return [f for f in detect.run(ds).findings if not kind or f.kind == kind]


def witness(ds: Dataset) -> tuple[Context, Any, Track]:
    ctx = Context(ds)
    layer = ds.layers[("c1", "ann-a")]
    return ctx, ctx.witness(ds.clips["c1"], layer), layer.tracks[0]


def mark_outside(ds: Dataset, frames: list[int]) -> None:
    """What CVAT writes for a hole: one shape that says 'outside'."""
    t = ds.layers[("c1", "ann-a")].tracks[0]
    last = [s for s in t.shapes if s.frame < frames[0]][-1]
    t.shapes.append(replace(last, frame=frames[0], outside=True))
    t.shapes.sort(key=lambda s: s.frame)


# ── is the tool there? ──────────────────────────────────────────────────────────────────────────────


def test_a_tool_in_plain_view_gone_and_half_hidden() -> None:
    ds = scene([FAST, LOW])
    _, w, t = witness(ds)
    assert 0.8 <= w.look(t, 30, box(*FAST(30))).share <= 1.2  # type: ignore[misc]
    assert w.look(t, 30, box(20, 60)).share < 0.1  # an empty place
    ds = scene([FAST, LOW], cover=lambda n: (148, 50, 200, 100) if n == 30 else None)  # half of it
    _, w, t = witness(ds)
    share = w.look(t, 30, box(*FAST(30))).share  # type: ignore[misc]
    assert 0.2 < share < 0.62


def test_a_place_where_another_tool_lay_is_not_the_empty_scene() -> None:
    parked = lambda n: (112, 60) if n < 20 or n >= 52 else None
    ds = scene([FAST, parked])
    _, w, t = witness(ds)
    assert 0.75 <= w.look(t, 31, box(*FAST(31))).share <= 1.25  # type: ignore[misc]
    got = w.scene(t.id, 31, w.rect(box(*FAST(31))))  # type: ignore[misc]
    assert got is not None and abs(got[0] - 225).mean() < 8  # the bare board, not a mixture of the tools that passed


def test_the_witness_says_when_it_cannot_know() -> None:
    ds = scene([lambda n: (100, 60), LOW])  # it never moves: no picture shows the place without it
    _, w, t = witness(ds)
    look = w.look(t, 30, box(100, 60))
    assert look.share is None and "stand out" in look.why
    ds = scene([FAST, LOW])
    _, w, t = witness(ds)
    b = box(*LOW(30))  # type: ignore[misc]
    assert w.look(t, 30, b).share is None and "another box" in w.look(t, 30, b).why


def test_a_camera_that_shakes_and_light_that_changes() -> None:
    ds = scene([FAST, LOW])
    rng = np.random.default_rng(5)
    floor = cv2.GaussianBlur(rng.integers(90, 200, (H + 40, W + 40, 3)).astype(np.uint8), (0, 0), 2)
    shake = {n: (int(rng.integers(-5, 6)), int(rng.integers(-5, 6))) for n in range(60)}

    def real(n: int, img: Any) -> Any:
        dx, dy = shake[n]
        back = floor[20 - dy : 20 - dy + H, 20 - dx : 20 - dx + W].copy()
        for p, seed in ((FAST, 1), (LOW, 2)):
            x, y = (round(v) for v in p(n))  # type: ignore[misc]
            tool = img[y : y + 24, x : x + 40]
            part = back[y + dy : y + dy + 24, x + dx : x + dx + 40]
            part[:] = tool[: part.shape[0], : part.shape[1]]
        return np.clip(back.astype(np.int16) + (n % 7) * 4 - 12, 0, 255).astype(np.uint8)

    frames_of(ds, real)
    layer = ds.layers[("c1", "ann-a")]
    for t in layer.tracks:
        t.shapes = [replace(s, box=s.box.moved(shake[s.frame][0] * UNIT, shake[s.frame][1] * UNIT)) for s in t.shapes]
    ctx = Context(ds)
    eyes = ctx.eyes("c1")
    assert eyes.sway() > 4
    assert eyes.shift(10, 20) == pytest.approx((shake[20][0] - shake[10][0], shake[20][1] - shake[10][1]), abs=1.1)
    back = eyes.shift(20, 10)
    assert back is not None and back == pytest.approx(tuple(-v for v in eyes.shift(10, 20)))  # type: ignore[union-attr]
    drop(ds, "1", range(28, 33))
    (f,) = found(ds)
    assert (f.kind, f.first, f.last) == ("track_gap", 28, 32)


def test_a_fixed_camera_is_not_said_to_move() -> None:
    ds = scene([FAST, LOW])
    eyes = Context(ds).eyes("c1")
    assert eyes.sway() < 0.7 and eyes.shift(3, 40) == (0.0, 0.0)
    assert Eyes(None).sway() == 0.0 and Eyes(None).shift(1, 2) == (0.0, 0.0)


def test_nothing_changed_at_a_place() -> None:
    ds = scene([lambda n: (100, 60), FAST])
    eyes = Context(ds).eyes("c1")
    assert eyes.same(5, 40, box(100, 60))
    assert not eyes.same(5, 24, box(*FAST(24)))  # type: ignore[misc]
    assert not eyes.same(5, 999, box(100, 60))


# ── holes ───────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("marked", [False, True])
def test_a_tool_behind_a_post_is_not_a_gap(marked: bool) -> None:
    """The post has edges that are in every picture: a template of the box next to it finds them again and again."""
    ds = scene([FAST, LOW], cover=lambda n: POST)
    frames = [n for n in range(60) if 70 <= FAST(n)[0] <= 152]  # type: ignore[index]
    drop(ds, "1", frames)
    if marked:
        mark_outside(ds, frames)
    assert found(ds, "track_gap") == []


def test_a_cover_that_comes_and_goes_explains_a_hole() -> None:
    ds = scene([FAST, LOW], cover=lambda n: (90, 40, 230, 110) if 24 <= n < 40 else None)
    drop(ds, "1", range(24, 40))
    assert found(ds, "track_gap") == []


def test_a_hole_the_file_marks_is_only_contradicted_by_plain_pictures() -> None:
    ds = scene([FAST, LOW])
    drop(ds, "1", range(28, 33))
    mark_outside(ds, list(range(28, 33)))
    (f,) = found(ds, "track_gap")
    assert f.confidence == "likely" and any("outside the view" in e for e in f.evidence)
    ds = scene([FAST, LOW])
    drop(ds, "1", range(28, 33))
    mark_outside(ds, list(range(28, 33)))
    t = ds.layers[("c1", "ann-a")].tracks[0]
    t.shapes = [replace(s, occluded=True) if s.frame == 33 else s for s in t.shapes]  # marked as hidden next to it
    assert found(ds, "track_gap") == []


def test_a_tool_that_left_and_came_back_is_not_a_gap() -> None:
    away = lambda n: FAST(n) if not 25 <= n < 35 else None
    ds = scene([away, LOW])
    assert found(ds, "track_gap") == []


def test_a_long_absence_is_a_new_appearance() -> None:
    times = [i * 400_000 for i in range(60)]
    ds = scene([FAST, LOW], times=times)
    drop(ds, "1", range(20, 35))  # six seconds
    assert found(ds, "track_gap") == []


def test_a_tool_that_stays_is_judged_by_what_changed() -> None:
    ds = scene([lambda n: (100, 60), LOW])
    drop(ds, "1", range(25, 30))
    (f,) = found(ds, "track_gap")
    assert f.confidence in ("sure", "likely")
    ds = scene([lambda n: (100, 60), LOW], cover=lambda n: (95, 55, 150, 90) if 25 <= n < 30 else None)
    drop(ds, "1", range(25, 30))
    assert found(ds, "track_gap") == []


def test_the_second_witness_follows_the_box_not_the_table() -> None:
    slow = line(60, 60, 0.8)  # always near its own place: the first witness has no scene to compare with
    ds = scene([slow, LOW])
    _, w, t = witness(ds)
    c = w.beside(t, 28, 32)
    assert c.mask is not None
    assert c.share(30, box(*slow(30))) > 0.85  # type: ignore[misc,operator]
    assert c.share(30, box(200, 20)) < 0.5  # type: ignore[operator]
    assert w.beside(t, 28, 32) is c
    loose = scene([slow, LOW])
    for x in loose.layers[("c1", "ann-a")].tracks:  # boxes with much table in them
        x.shapes = [replace(s, box=Box(s.box.x1 - 1200, s.box.y1 - 1200, s.box.x2 + 1200, s.box.y2 + 1200)) for s in x.shapes]
    _, w, t = witness(loose)
    mask = w.beside(t, 28, 32).mask
    assert mask is not None and mask[:4].mean() < 0.3 and mask[12:-12, 12:-12].mean() > 0.6
    still = scene([lambda n: (100, 60), LOW])
    _, w, t = witness(still)
    assert w.beside(t, 28, 32).mask is None  # it never moves: tool and table cannot be told apart
    assert w.beside(t, 28, 32).share(30, box(100, 60)) is None
    drop(ds, "1", range(28, 33))
    (f,) = found(ds, "track_gap")
    assert (f.first, f.last) == (28, 32)
    ds = scene([slow, LOW], cover=lambda n: (70, 50, 150, 100) if 28 <= n < 33 else None)
    drop(ds, "1", range(28, 33))
    assert found(ds, "track_gap") == []


def test_a_short_hole_on_a_bend_is_seen_where_the_movement_leads() -> None:
    bend = lambda n: (20 + 3.0 * n, 30 + 0.6 * min(abs(n - 30), 8) ** 2)
    ds = scene([bend, line(200, 150, 0.5)])
    drop(ds, "1", range(26, 36))
    got = found(ds, "track_gap")
    assert [(f.first, f.last) for f in got] == [(26, 35)]
    times = {n: n * 40_000 for n in range(60)}
    s = [Shape(n, box(*bend(n))) for n in range(60)]
    mid = curved(times, s[23:26], s[36:39], 30)
    assert mid is not None and abs(mid.y1 - box(*bend(30)).y1) < 5 * UNIT
    assert curved(times, s[24:26], s[36:39], 30) is None and curved(times, s[23:26], s[36:39], 99) is None
    assert curved({**times, 36: 0}, s[23:26], s[36:39], 30) is None


def test_hundreds_of_frames_are_sampled() -> None:
    assert sample([1, 2, 3]) == [1, 2, 3]
    got = sample(list(range(1000)))
    assert len(got) == 7 and (got[0], got[-1]) == (0, 999)


# ── frames without any label ────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("frames", "want"), [(range(0, 2), False), (range(0, 6), True), (range(54, 60), True), (range(58, 60), False)])
def test_labels_that_start_late_or_end_early(frames: range, want: bool) -> None:
    ds = scene([FAST, LOW, line(180, 20, -1.5)])
    for src in "123":
        drop(ds, src, frames)
    got = found(ds, "missing_label")
    assert bool(got) is want
    if want:
        assert (got[0].first, got[0].last, got[0].fix) == (frames[0], frames[-1], ()) and got[0].confidence == "likely"


def test_a_clip_whose_tools_come_in_later_is_not_missing_labels() -> None:
    late = lambda p: lambda n: p(n) if n >= 8 else None
    ds = scene([late(FAST), late(LOW), late(line(180, 20, -1.5))])
    assert found(ds, "missing_label") == []


def test_a_clip_labelled_only_in_its_second_half_is_a_choice() -> None:
    ds = scene([FAST, LOW], n=120)
    for src in "12":
        drop(ds, src, range(0, 70))
    assert found(ds, "missing_label") == []


def test_a_file_labelled_every_tenth_frame_is_said_to_be_one() -> None:
    ds = scene([line(10, 60, 0.3), LOW], n=700)
    for t in ds.layers[("c1", "ann-a")].tracks:
        t.shapes = [s for s in t.shapes if s.frame % 10 == 0]
    rep = detect.run(ds)
    assert not [f for f in rep.findings if f.kind == "missing_label"] and any("labelled every 10 frames" in s for s in rep.skipped)


def test_one_tool_without_boxes_is_a_gap_and_two_are_missing_labels() -> None:
    ds = scene([FAST, LOW])
    drop(ds, "1", range(28, 31))
    assert [f.kind for f in found(ds)] == ["track_gap"]
    drop(ds, "2", range(28, 31))
    (f,) = found(ds)
    assert f.kind == "missing_label" and len(f.fix) == 6


# ── jumps ───────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("k", [1, 3, 5, 8])
def test_a_box_that_is_away_for_up_to_eight_frames(k: int) -> None:
    ds = scene([FAST, LOW])
    frames = list(range(26, 26 + k))
    move(ds, "1", frames, 30, -38)
    (f,) = found(ds, "teleport")
    assert (f.first, f.last) == (frames[0], frames[-1]) and f.confidence in ("sure", "likely")
    assert [o["frame"] for o in f.fix] == frames


def test_a_tool_that_really_goes_there_is_not_a_jump() -> None:
    dash = lambda n: (FAST(n)[0] + 30, FAST(n)[1] - 38) if 26 <= n < 31 else FAST(n)  # type: ignore[index]
    assert found(scene([dash, LOW]), "teleport") == []


# ── one recording in two splits ─────────────────────────────────────────────────────────────────────


def action(seed: int, n: int, bench: int = 0, w: int = W, h: int = H) -> dict[int, Any]:
    """Two tools over a textured bench."""
    rng = np.random.default_rng(1000 + bench)
    floor = cv2.resize(rng.integers(60, 220, (h // 12, w // 12, 3)).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    ways = np.random.default_rng(seed)
    f = [ways.uniform(0.04, 0.11) for _ in range(4)]
    p = [ways.uniform(0, 6) for _ in range(4)]
    out = {}
    for i in range(n):
        img = floor.copy()
        for k in (0, 1):
            x = int(w / 2 + (w / 2 - 50) * np.sin(f[2 * k] * i + p[2 * k]))
            y = int(h / 2 + (h / 2 - 30) * np.cos(f[2 * k + 1] * i + p[2 * k + 1]))
            cv2.rectangle(img, (x - 20, y - 12), (x + 20, y + 12), (30, 30, 200) if k else (200, 40, 20), -1)
        out[i] = img
    return out


def two_clips(a: dict[int, Any], b: dict[int, Any]) -> Dataset:
    ds = Dataset("x", {"a": {"attributes": {}}})
    pics = {"c1": a, "c2": b}
    for cid, split in (("c1", "train"), ("c2", "test")):
        h, w = pics[cid][0].shape[:2]
        ds.clips[cid] = Clip(cid, f"rec-{cid}", split, w, h, [(i, i * 40_000) for i in range(len(pics[cid]))])
    ds.open_frames = lambda c: ArrayFrames(pics[c])
    return ds


def renumber(images: list[Any]) -> dict[int, Any]:
    return dict(enumerate(images))


COPIES: dict[str, Any] = {
    "the same": lambda p: p,
    "smaller": lambda p: {n: cv2.resize(i, (240, 136), interpolation=cv2.INTER_AREA) for n, i in p.items()},
    "brighter": lambda p: {n: cv2.convertScaleAbs(i, alpha=1.25, beta=15) for n, i in p.items()},
    "compressed": lambda p: {n: cv2.imdecode(cv2.imencode(".jpg", i, [cv2.IMWRITE_JPEG_QUALITY, 40])[1], 1) for n, i in p.items()},
    "starts later": lambda p: renumber([p[n] for n in sorted(p)][25:]),
    "every second": lambda p: renumber([p[n] for n in sorted(p)][::2]),
    "every third": lambda p: renumber([p[n] for n in sorted(p)][::3]),
    "mirrored": lambda p: {n: i[:, ::-1].copy() for n, i in p.items()},
    "mirrored, then cropped": lambda p: {n: i[14:-10, 22:-18][:, ::-1].copy() for n, i in p.items()},
    "cropped": lambda p: {n: i[14:-10, 22:-18].copy() for n, i in p.items()},
}


@pytest.mark.parametrize("how", sorted(COPIES))
def test_a_copy_is_recognised_by_its_movement(how: str) -> None:
    pics = action(1, 100)
    (f,) = found(two_clips(pics, COPIES[how](pics)), "leakage")
    assert f.key == "c2" and "same movement" in f.evidence[0]
    if how.startswith("mirrored"):
        assert f.evidence[0].endswith(", mirrored")
    if how == "every third":
        assert "every 3rd frame" in f.evidence[0]


def test_a_copy_on_a_bare_bench_is_found_by_its_traces() -> None:
    bare = {n: np.where((i == i).all(axis=2, keepdims=True), i, i) for n, i in action(1, 100).items()}
    floor = np.median(np.stack(list(bare.values())), axis=0).astype(np.uint8)
    plain = {n: np.where(np.abs(i.astype(int) - floor).max(axis=2, keepdims=True) > 25, i, 210).astype(np.uint8) for n, i in bare.items()}
    (f,) = found(two_clips(plain, COPIES["cropped"](plain)), "leakage")
    assert "cropped" in f.evidence[0]


def test_two_recordings_of_one_bench_are_not_a_copy() -> None:
    for seed in (2, 3, 4):
        assert found(two_clips(action(1, 100), action(seed, 100)), "leakage") == []
    assert found(two_clips(action(1, 100, bench=1), action(2, 100, bench=2)), "leakage") == []


def test_clips_with_nothing_to_compare_are_left_alone() -> None:
    still = {n: np.full((H, W, 3), 120, np.uint8) for n in range(60)}
    assert found(two_clips(still, still), "leakage") == []
    short = action(1, 12)
    assert found(two_clips(short, short), "leakage") == []


def test_pairs_are_compared_only_so_often(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(leaks, "MAX_PAIRS", 0)
    pics = action(1, 60)
    rep = detect.run(two_clips(pics, pics))
    assert rep.findings == [] and any("not compared by their pictures" in s for s in rep.skipped)


def test_every_picture_is_looked_at_once_and_odd_ones_are_listed() -> None:
    pics: dict[int, Any] = action(1, 30)
    pics[7] = None
    pics[9] = pics[9][:90]
    t = thumbnails(ArrayFrames(pics), list(range(40)))
    assert t.bad == [7] and len(t.numbers) == 28 and set(t.sizes) == {(W, H), (W, 90)}
    assert thumbnails(ArrayFrames({0: None}), [0]).numbers == []  # type: ignore[dict-item]
    long = thumbnails(ArrayFrames({i: pics[0] for i in range(9001)}), list(range(9001)))
    assert len(long.numbers) <= 4000


# ── clocks ──────────────────────────────────────────────────────────────────────────────────────────

WAVE = lambda n: (140 + 60 * np.sin(n / 9) + 30 * np.sin(n / 3.7), 80 + 30 * np.cos(n / 6))


def with_clock(change: Any, n: int = 200) -> Dataset:
    ds = scene([WAVE, LOW], n=n, pixels=False, labels=["hook", "probe"])
    ds.clips["c1"].arms, ds.clips["c1"].um_per_px = {"A1": "hook"}, 100
    rows = kinematics(WAVE, n)
    ds.kinematics["c1"] = [replace(s, t_us=s.t_us + change(s.t_us)) for s in rows]
    return ds


def test_a_clock_that_runs_faster_is_a_drift_and_gets_no_shift() -> None:
    (f,) = found(with_clock(lambda t: t // 10), "clock_offset")  # 0.8 s over 8 s
    assert "drifts" in f.message and f.fix == ()
    (f,) = found(with_clock(lambda t: 300_000 - t // 12), "clock_offset")
    assert "drifts" in f.message


@pytest.mark.parametrize("ms", [-900, -350, 250, 1100])
def test_a_clock_that_is_off_by_a_constant_gets_a_shift(ms: int) -> None:
    (f,) = found(with_clock(lambda t: ms * 1000), "clock_offset")
    assert f.fix[0]["us"] == pytest.approx(-ms * 1000, abs=25_000)


def test_a_clock_that_is_right_is_not_mentioned() -> None:
    assert found(with_clock(lambda t: 0), "clock_offset") == []
    assert found(with_clock(lambda t: 15_000), "clock_offset") == []


def test_arms_that_disagree_about_one_clock_accuse_nobody() -> None:
    ds = with_clock(lambda t: 0)
    other = lambda n: (150 + 70 * np.sin(n / 7 + 1) + 20 * np.sin(n / 2.9), 120 + 25 * np.cos(n / 8))
    ds.layers[("c1", "ann-a")].tracks[1] = track("2", "probe", {f: box(*other(f)) for f in range(200)})
    ds.clips["c1"].arms = {"A1": "hook", "A2": "probe"}
    ds.kinematics["c1"] += [replace(s, arm="A2") for s in kinematics(other, 200, offset_us=400_000)]
    rep = detect.run(ds)
    assert not [f for f in rep.findings if f.kind == "clock_offset"] and any("arms disagree" in s for s in rep.skipped)
    ds.kinematics["c1"] = [replace(s, t_us=s.t_us + (400_000 if s.arm == "A1" else 0)) for s in ds.kinematics["c1"]]
    assert len(found(ds, "clock_offset")) == 1  # now they agree


def test_a_recording_of_weeks_does_not_fill_the_memory() -> None:
    t = np.array([0.0, 1e6, 9e15])
    assert len(sync.Resampled((t, np.array([1.0, 2.0, 3.0]))).v) == 1


# ── attributes ──────────────────────────────────────────────────────────────────────────────────────


def with_second(value: str, frames: range) -> Dataset:
    ds = scene([FAST, LOW], labels=["hook", "probe"], fmt="cvat")
    a = ds.layers[("c1", "ann-a")]
    for t in a.tracks:
        if t.label == "hook":
            t.shapes = [replace(s, attrs=(("state", "open"),)) for s in t.shapes]
    b = Layer("c1", "ann-b", "cvat", declared=dict(a.declared))
    for t in a.tracks:
        rows = [replace(s, attrs=(("state", value),)) if s.frame in frames and t.label == "hook" else s for s in t.shapes]
        b.tracks.append(Track(track_id("c1", "ann-b", t.src_id), t.src_id, t.label, rows))
    ds.layers[("c1", "ann-b")] = b
    return ds


def test_two_values_of_one_attribute_are_a_disagreement() -> None:
    (f,) = found(with_second("closed", range(20, 40)), "disagreement")
    assert (f.first, f.last) == (20, 39) and "state" in f.message and f.fix == ()
    assert any("'open' and 'closed'" in e for e in f.evidence)
    assert found(with_second("closed", range(20, 28)), "disagreement") == []  # typed a little later
    assert found(with_second("open", range(20, 40)), "disagreement") == []


def test_an_attribute_the_schema_does_not_know() -> None:
    ds = scene([FAST, LOW], labels=["hook", "probe"], fmt="cvat")
    t = ds.layers[("c1", "ann-a")].tracks[0]
    t.shapes = [replace(s, attrs=(("State", "open"),)) if s.frame >= 10 else s for s in t.shapes]
    (f,) = found(ds)
    assert f.kind == "schema_drift" and "the schema has 'state'" in f.message and (f.first, f.last) == (10, 59)


def test_a_wrong_attribute_does_not_hide_a_wrong_label() -> None:
    ds = with_second("closed", range(0))
    b = ds.layers[("c1", "ann-b")]
    b.tracks[0].label = "roller"  # roller has no 'state'
    b.tracks[0].shapes = [replace(s, attrs=(("state", "open"),)) for s in b.tracks[0].shapes]
    kinds = sorted(f.kind for f in found(ds))
    assert kinds == ["disagreement", "schema_drift"]


def test_drawn_pictures_hold_the_tool() -> None:
    img = draw([FAST], 30)
    b: Box = box(*FAST(30))  # type: ignore[misc]
    assert img[b.y1 // UNIT + 2 : b.y2 // UNIT - 2, b.x1 // UNIT + 2 : b.x2 // UNIT - 2].std() > 40
