# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""What a second audit found: small files with very long runs, and everything else that had no bound."""

from __future__ import annotations

import asyncio
import random
import threading
import time
import tracemalloc
from dataclasses import replace

import httpx
import pytest
from fastapi.testclient import TestClient
from test_audit_formats import FRAMES, ann, checked, cvat
from webhelp import csrf

from trackcheck import demo as demo_mod
from trackcheck import detect, views, web
from trackcheck.dataset import Dataset
from trackcheck.demo import DemoPool, Full
from trackcheck.detect import content, holes, sync, work
from trackcheck.detect import pairs as pairs_mod
from trackcheck.detect.context import Context
from trackcheck.detect.pairs import match
from trackcheck.detect.presence import Witness
from trackcheck.formats import rle as masks
from trackcheck.model import UNIT, Box, Clip, Layer, Shape, Track, intersection, iou, overlaps, track_id
from trackcheck.store import Conflict, Store
from trackcheck.synth.make import Made, make


def outline(kind: str, n: int, seed: int = 1) -> list[tuple[int, int]]:
    xs = list(range(n))
    random.Random(seed).shuffle(xs)
    if kind == "line":
        return [(1000 + 4 * x, 5000) for x in xs]
    if kind == "line and a point":  # it has an area, so the cheap check does not answer
        return [(1000 + 4 * x, 5000) for x in xs[:-1]] + [(9000, 20000)]
    if kind == "few places":
        return [(1000 + 10 * (x % 40), 5000 + 10 * (x % 39)) for x in range(n)]
    assert kind == "two lines"
    return [(1000 + 4 * x, 5000 if i % 2 else 5004) for i, x in enumerate(xs)]


@pytest.mark.parametrize("kind", ["line", "line and a point", "few places", "two lines"])
def test_c1_an_outline_that_runs_along_itself_takes_little_time_and_memory(kind: str) -> None:
    shapes = ""
    for i in range(3):
        pts = ";".join(f"{x / 100:.2f},{y / 100:.2f}" for x, y in outline(kind, 5000, i + 1))
        shapes += f'<polygon frame="{i}" points="{pts}" outside="0" occluded="0"/>'
    tracemalloc.start()
    t = time.perf_counter()
    rep = checked({"f": FRAMES, "a": cvat(shapes)}, [ann("cvat")], 60.0)
    took, peak = time.perf_counter() - t, tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert took < 20 and peak < 250 * 2**20, (took, peak // 2**20)
    said = any("crossing edges" in s for s in rep.skipped)
    assert said or sum(f.kind == "invalid_mask" for f in rep.findings) == 3  # found, or said not to have been looked at
    if kind == "line":
        assert [f.message.split(": ")[-1] for f in rep.findings if f.kind == "invalid_mask"] == ["a polygon has no area"] * 3


@pytest.mark.parametrize("kind", ["line", "line and a point", "few places"])
def test_c1_an_outline_is_bounded_by_itself_and_not_only_by_the_budget(monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    monkeypatch.setattr(content, "CROSSING_BUDGET", 10**12)
    if kind == "line":  # then points on one line are known before any pair is made, whatever the other bounds are
        monkeypatch.setattr(masks, "MAX_TOUCHES", 10**9)
    pts = ";".join(f"{x / 100:.2f},{y / 100:.2f}" for x, y in outline(kind, 5000))
    tracemalloc.start()
    t = time.perf_counter()
    checked({"f": FRAMES, "a": cvat(f'<polygon frame="0" points="{pts}" outside="0" occluded="0"/>')}, [ann("cvat")], 60.0)
    took, peak = time.perf_counter() - t, tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert took < 15 and peak < 250 * 2**20, (took, peak // 2**20)


def test_c1_corners_on_edges_are_bounded_by_their_number_whatever_the_budget() -> None:
    poly = tuple(v for p in outline("line and a point", 3000) for v in p)
    t = time.perf_counter()
    with pytest.raises(masks.TooMuch):
        masks.polygon_problem(poly, masks.Budget(10**12))
    assert time.perf_counter() - t < 2.5  # 0.3 s; without the bound 6 s, and minutes for 5 000 points


def test_c1_an_outline_that_does_not_fit_takes_nothing_from_the_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(masks, "MAX_TOUCHES", 10**9)
    monkeypatch.setattr(content, "CROSSING_BUDGET", 13_000_000)  # the pairs of the huge one fit, its corners on edges do not
    test_c1_a_small_outline_after_a_huge_one_is_still_looked_at()


def test_c1_a_small_outline_after_a_huge_one_is_still_looked_at() -> None:
    huge = ";".join(f"{x / 100:.2f},{y / 100:.2f}" for x, y in outline("line and a point", 5000))
    bow = "10,10;60,60;60,10;10,60"
    shapes = f'<polygon frame="0" points="{huge}" outside="0" occluded="0"/><polygon frame="1" points="{bow}" outside="0" occluded="0"/>'
    rep = checked({"f": FRAMES, "a": cvat(shapes)}, [ann("cvat")], 60.0)
    assert [f.first for f in rep.findings if "cross" in f.message] == [1]
    assert any("1 outlines were not looked at for crossing edges" in s for s in rep.skipped)


def test_c1_what_is_not_looked_at_for_crossings_is_still_looked_at_for_the_rest() -> None:
    huge = ";".join(f"{x / 100:.2f},{y / 100:.2f}" for x, y in outline("line and a point", 5000))
    rep = checked(
        {
            "f": FRAMES,
            "a": cvat(
                f'<polygon frame="0" points="{huge}" outside="0" occluded="0"/><polygon frame="1" points="1,1;2,2" outside="0" occluded="0"/>'
            ),
        },
        [ann("cvat")],
        60.0,
    )
    assert any("three are needed" in f.message for f in rep.findings)


def test_c1_many_layers_of_one_clip_share_a_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    comb = ";".join(f"{10 if i % 2 else 470},{1 + i * 0.5:.2f}" for i in range(500)) + ";5,255;478,255;478,0.5"
    body = cvat(f'<polygon frame="1" points="{comb}" outside="0" occluded="0"/>')
    monkeypatch.setattr(content, "CROSSING_BUDGET", 130_000)  # one such outline takes about 125 000
    looked: list[int] = []
    real = masks._side
    monkeypatch.setattr(masks, "_side", lambda o, p, q: (looked.append(len(o)), real(o, p, q))[1])
    rep = checked({"f": FRAMES, "a": body}, [ann("cvat", "a", f"p{i}") for i in range(12)], 60.0)
    assert len([s for s in rep.skipped if "crossing edges" in s]) == 12 - content.CLIP_LAYERS
    assert sum(looked) <= 4 * content.CLIP_LAYERS * 130_000


# ── C2: holes, and all the other looking ────────────────────────────────────────────────────────────


def holey(clip: Clip, tracks: int, step: int, wide: int = 40, high: int = 12, lanes: int = 20) -> Layer:
    out = []
    for t in range(tracks):
        y, x0 = (t % lanes) * (clip.height // lanes), (t * 37) % (clip.width - wide)
        boxes = {}
        for i, (n, _) in enumerate(clip.frames):
            if (i + t) % step == 0:
                x = (x0 + i * 9) % (clip.width - wide)
                boxes[n] = Box(x * UNIT, y * UNIT, (x + wide) * UNIT, (y + high) * UNIT)
        out.append(Track(track_id(clip.id, "evil", str(t)), str(t), "probe", [Shape(f, b) for f, b in boxes.items()]))
    return Layer(clip.id, "evil", "mot", out)


def one_layer(made: Made, layer: Layer | None = None, **more: Layer) -> Dataset:
    ds = made.dataset().copy()
    cid = sorted(ds.clips)[0]
    ds.open_frames = made.dataset().open_frames
    ds.clips, ds.kinematics = {cid: ds.clips[cid]}, {}
    layer = layer or holey(ds.clips[cid], 60, 2)
    ds.layers = {(cid, "evil"): layer} | {(cid, who): replace(la, annotator=who) for who, la in more.items()}
    return ds


def little(monkeypatch: pytest.MonkeyPatch, units: int) -> None:
    for name, value in (("BASE", units), ("PER_FRAME", 0), ("PICTURES", 0)):
        monkeypatch.setattr(work, name, value)


def decoded(ds: Dataset) -> list[int]:
    """Counts the pictures that the witness compares: the work itself, not the time it took."""
    looks: list[int] = []
    real = Witness.foreground

    def counted(self: Witness, tid: str, n: int, r: tuple[int, int, int, int]) -> object:
        looks.append(n)
        return real(self, tid, n, r)

    Witness.foreground = counted  # type: ignore[method-assign,assignment]
    try:
        detect.run(ds)
    finally:
        Witness.foreground = real  # type: ignore[method-assign]
    return looks


def test_c2_a_file_with_a_thousand_holes_is_looked_at_for_a_while_and_no_longer(made: Made) -> None:
    t = time.perf_counter()
    rep = detect.run(one_layer(made))
    assert time.perf_counter() - t < 60
    said = [s for s in rep.skipped if "not looked at" in s]
    assert len(said) == 1 and "holes in tracks" in said[0] and "by evil" in said[0]


def test_c2_the_work_grows_no_further_with_the_number_of_holes(made: Made, monkeypatch: pytest.MonkeyPatch) -> None:
    little(monkeypatch, 3_000_000)
    clip = one_layer(made).clips[sorted(made.dataset().clips)[0]]
    few, many = (len(decoded(one_layer(made, holey(clip, n, 2)))) for n in (80, 160))
    assert many < 1.3 * few + 50


def test_c2_the_same_file_is_left_out_at_the_same_place_every_time(made: Made, monkeypatch: pytest.MonkeyPatch) -> None:
    little(monkeypatch, 3_000_000)
    a, b = detect.run(one_layer(made)), detect.run(one_layer(made))
    assert a.skipped == b.skipped and [f.id for f in a.findings] == [f.id for f in b.findings]


def test_c2_holes_beyond_the_bound_are_not_even_begun(made: Made, monkeypatch: pytest.MonkeyPatch) -> None:
    little(monkeypatch, 2_000_000)
    calls: list[int] = []
    real = holes.judge
    monkeypatch.setattr(holes, "judge", lambda *a: calls.append(1) or real(*a))
    rep = detect.run(one_layer(made))
    left = int(next(s for s in rep.skipped if "holes in tracks" in s).split(": ")[-1].split()[0].replace(",", ""))
    assert len(calls) < left / 4


def test_c2_layers_of_one_clip_share_a_bound(made: Made, monkeypatch: pytest.MonkeyPatch) -> None:
    little(monkeypatch, 1_000_000)
    clip = one_layer(made).clips[sorted(made.dataset().clips)[0]]
    bad = holey(clip, 30, 2)
    one = len(decoded(one_layer(made, bad)))
    ten = len(decoded(one_layer(made, bad, **{f"p{i}": bad for i in range(9)})))
    assert 0 < ten <= (work.CLIP_LAYERS + 2) * one, (one, ten)


@pytest.mark.parametrize("limit", [1_000, 60_000, 400_000])
def test_c2_a_hole_that_was_only_half_looked_at_gives_no_finding(made: Made, monkeypatch: pytest.MonkeyPatch, limit: int) -> None:
    full = {f.id for f in detect.run(made.dataset()).findings}
    little(monkeypatch, limit)
    rep = detect.run(made.dataset())
    assert {f.id for f in rep.findings if f.kind in ("track_gap", "teleport", "missing_label")} < full
    assert any("not looked at" in s for s in rep.skipped)


def test_c2_ordinary_files_never_reach_the_bound(made: Made) -> None:
    assert not any("not looked at" in s for s in detect.run(made.dataset()).skipped)


def test_c2_a_video_is_counted_from_its_beginning_when_it_goes_back() -> None:
    meter = work.Meter()
    meter.work = work.Work(10**12)

    class Video:
        in_order = True

        def numbers(self) -> list[int]:
            return list(range(100))

    reel = work.Reel(meter, Video(), (4000, 4000))  # few of these are at hand
    for n in range(100):
        reel.get(n)
    once, one = meter.work.used, work.decode_cost(4000, 4000)
    assert once == 100 * one  # one by one, and never less than a picture
    reel.get(0)
    reel.get(90)
    assert meter.work.used == once + one + 12 * one  # back to the beginning, and 90 pictures on
    reel.get(90)
    assert meter.work.used == once + 13 * one


def test_c2_many_tracks_against_the_kinematics(made: Made, monkeypatch: pytest.MonkeyPatch) -> None:
    little(monkeypatch, 1_000_000)
    ds = made.dataset().copy()
    ds.open_frames = lambda _c: None
    cid = next(c for c in sorted(ds.clips) if c in ds.kinematics and ds.clips[c].arms)
    clip = ds.clips[cid]
    label = sorted(clip.arms.values())[0]
    ds.clips, ds.kinematics = {cid: clip}, {cid: ds.kinematics[cid]}
    tracks = holey(clip, 2000, 1).tracks
    for t in tracks:
        t.label = label
    ds.layers = {(cid, "evil"): Layer(cid, "evil", "mot", tracks)}
    calls: list[int] = []
    real = sync.clock
    sync.clock = lambda *a: (calls.append(1), real(*a))[1]  # type: ignore[assignment]
    try:
        out = sync.clock_offsets(ctx := Context(ds))
    finally:
        sync.clock = real
    assert 0 < len(calls) < 200 and isinstance(out, list)
    assert any("tracks against the kinematics" in s for s in ctx.said())


# ── C2: the console ─────────────────────────────────────────────────────────────────────────────────


def test_c2_health_answers_while_every_thread_is_taken(pool: DemoPool) -> None:
    app = web.create_app(demo=pool)
    stop = threading.Event()

    @app.get("/stuck")
    def stuck() -> str:
        stop.wait(20)
        return "done"

    async def run() -> float:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
            jobs = [asyncio.create_task(c.get("/stuck")) for _ in range(60)]
            await asyncio.sleep(1.0)
            t = time.perf_counter()
            r = await asyncio.wait_for(c.get("/health"), 5)
            took = time.perf_counter() - t
            stop.set()
            await asyncio.gather(*jobs)
            assert r.status_code == 200
            return took

    assert asyncio.run(run()) < 2


def test_c2_few_uploads_are_worked_on_at_a_time(pool: DemoPool, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRACKCHECK_HEAVY_PER_MIN", "1000")
    monkeypatch.setattr(web, "GATE_WAIT_S", 0.2)
    app = web.create_app(demo=pool)
    running, most, hold, lock = 0, 0, threading.Event(), threading.Lock()

    def slow(self: Store, *a: object) -> object:
        nonlocal running, most
        with lock:
            running += 1
            most = max(most, running)
        hold.wait(20)
        with lock:
            running -= 1
        raise Conflict("enough")

    monkeypatch.setattr(Store, "add_layer", slow)
    codes: list[int] = []

    def upload() -> None:
        c = TestClient(app)
        token = csrf(c)
        c.post("/role", data={"csrf": token, "role": "steward"})
        data = {"csrf": csrf(c), "base": "x", "clip": "c01", "annotator": "z", "fmt": "mot", "note": ""}
        codes.append(c.post("/import", data=data, files={"file": ("a", b"1")}).status_code)

    threads = [threading.Thread(target=upload) for _ in range(3)]
    for th in threads:
        th.start()
    threads[-1].join(0.1)
    deadline = time.perf_counter() + 30
    while 503 not in codes and time.perf_counter() < deadline:
        time.sleep(0.05)
    hold.set()
    for th in threads:
        th.join(30)
    assert most == 2 and sorted(codes) == [409, 409, 503]


def test_m_one_address_cannot_hold_every_private_copy(pool: DemoPool) -> None:
    pool.limit, pool.per_address = 5, 3
    mine = [pool.new_id() for _ in range(3)]
    for s in mine:
        pool.release(pool.take(s, True, "203.0.113.7"))
    with pytest.raises(Full, match="your address"):
        pool.take(pool.new_id(), True, "203.0.113.7")
    for s in mine:  # opening a page with each of them keeps them alive, as it should
        pool.release(pool.take(s, False, "203.0.113.7"))
    pool.release(pool.take(pool.new_id(), True, "198.51.100.1"))
    assert len(pool.stores) == 4
    pool.busy_s = 0.0  # later, when its oldest copy has been left alone
    pool.release(pool.take(pool.new_id(), True, "203.0.113.7"))
    assert len(pool.stores) == 4 and mine[0] not in pool.stores


def test_h1_looking_at_a_page_keeps_a_private_copy(pool: DemoPool, monkeypatch: pytest.MonkeyPatch) -> None:
    now = [0.0]
    monkeypatch.setattr(demo_mod.time, "monotonic", lambda: now[0])
    pool.limit, pool.busy_s = 2, 100.0
    a, b = pool.new_id(), pool.new_id()
    pool.release(pool.take(a, True))
    pool.release(pool.take(b, True))
    now[0] = 99.0
    pool.release(pool.take(a, False))  # a only looked
    now[0] = 150.0
    pool.release(pool.take(pool.new_id(), True))
    assert a in pool.stores and b not in pool.stores


# ── H8: files labelled every few frames ─────────────────────────────────────────────────────────────


def thinned(made: Made, every: int) -> Dataset:
    ds = made.dataset().copy()
    ds.open_frames = made.dataset().open_frames
    for la in ds.layers.values():
        for t in la.tracks:
            t.shapes = [s for s in t.shapes if s.frame % every == 0]
        la.tracks = [t for t in la.tracks if t.shapes]
    return ds


@pytest.fixture(scope="module")
def clean() -> Made:
    m = make(10, n_frames=120, clips=2, clean=True)
    m.render()
    return m


@pytest.mark.parametrize("every", [2, 3, 5, 7])
def test_h8_a_file_labelled_every_few_frames_is_a_habit_and_not_a_hundred_faults(clean: Made, every: int) -> None:
    rep = detect.run(thinned(clean, every))
    assert len([f for f in rep.findings if f.kind in ("missing_label", "track_gap")]) <= 2
    assert sum(f"labelled every {every} frames" in s for s in rep.skipped) == len(thinned(clean, every).layers)


def test_h8_a_frame_that_was_forgotten_in_such_a_file_is_still_found(clean: Made) -> None:
    ds = thinned(clean, 3)
    cid, who = sorted(ds.layers)[0]
    for t in ds.layers[(cid, who)].tracks:
        t.shapes = [s for s in t.shapes if s.frame not in (60, 63)]
    found = [f for f in detect.run(ds).findings if f.kind == "missing_label" and f.clip == cid]
    assert any(f.first <= 60 <= f.last for f in found)


def test_h8_an_ordinary_file_with_a_few_holes_has_no_habit(clean: Made) -> None:
    ds = clean.dataset()
    ctx = Context(ds)
    assert {holes._habit(ctx, ds.clips[la.clip], la) for la in ds.layers.values()} == {1}
    half = thinned(clean, 1)
    la = half.layers[sorted(half.layers)[0]]
    for t in la.tracks:  # every other frame for a while and every frame after that: nobody's habit
        t.shapes = [s for s in t.shapes if s.frame % 2 == 0 or s.frame > 60]
    assert holes._habit(Context(half), half.clips[la.clip], la) == 1
    for t in la.tracks:  # every second frame, then every third: steps of two are most, but not most of all
        t.shapes = [
            s
            for s in thinned(clean, 1).layers[sorted(half.layers)[0]].track(t.id).shapes
            if (s.frame % 2 == 0 if s.frame < 60 else s.frame % 3 == 0)
        ]  # type: ignore[union-attr]
    assert holes._habit(Context(half), half.clips[la.clip], la) == 1


# ── boxes against boxes ─────────────────────────────────────────────────────────────────────────────


def rows(made: Made, tracks: int, frames: int, wide: int, high: int, who: str = "evil") -> Layer:
    clip = made.dataset().clips[sorted(made.dataset().clips)[0]]
    out = []
    for t in range(tracks):
        x, y = (t * 37) % max(1, clip.width - wide), (t * 13) % max(1, clip.height - high)
        b = Box(x * UNIT, y * UNIT, (x + wide) * UNIT, (y + high) * UNIT)
        out.append(Track(track_id(clip.id, who, str(t)), str(t), "probe", [Shape(n, b) for n, _ in clip.frames[:frames]]))
    return Layer(clip.id, who, "mot", out)


def test_c1_twenty_thousand_boxes_in_one_frame_are_not_compared_with_each_other(made: Made) -> None:
    t = time.perf_counter()
    detect.run(one_layer(made, rows(made, 20_000, 1, 40, 30)))
    assert time.perf_counter() - t < 15  # 49 s before


def test_c1_a_large_group_of_boxes_is_gone_through_once() -> None:
    boxes = [Box(i, i, 40_000 + i, 20_000 + i) for i in range(500)]
    t = time.perf_counter()
    assert len(match(boxes, boxes)) == 500
    assert time.perf_counter() - t < 3


def test_c1_two_hundred_large_boxes_by_two_people(made: Made) -> None:
    t = time.perf_counter()
    rep = detect.run(one_layer(made, rows(made, 200, 70, 400, 220), quinn=rows(made, 200, 70, 400, 220)))
    assert time.perf_counter() - t < 60  # 79 s before, for 120 frames
    assert sum(f.kind == "duplicate" for f in rep.findings) == 800 and any("only the first 400" in s for s in rep.skipped)


def test_boxes_are_matched_as_the_plain_definition_says() -> None:
    rnd = random.Random(5)
    for _ in range(60):
        a, b = ([Box(x, y, x + rnd.randint(0, 60), y + rnd.randint(0, 60)) for x, y in [(rnd.randint(-5, 80), rnd.randint(-5, 80)) for _ in range(rnd.randint(1, 9))]] for _ in range(2))  # fmt: skip
        inter, share = overlaps(a, b)
        assert inter.tolist() == [[intersection(p, q) for q in b] for p in a]
        assert share.tolist() == [[iou(p, q) for q in b] for p in a]
        pairs = match(a, b)
        assert len({i for i, _ in pairs}) == len(pairs) == len({j for _, j in pairs})


def test_c1_the_page_of_agreements_is_made_within_a_bound(made: Made, monkeypatch: pytest.MonkeyPatch) -> None:
    layer = rows(made, 60, 70, 200, 100)
    ds = one_layer(made, layer, **{f"p{i}": layer for i in range(5)})
    monkeypatch.setattr(views, "PAGE_WORK", 100_000)
    looked: list[int] = []
    real = pairs_mod.match
    monkeypatch.setattr(pairs_mod, "match", lambda *a: looked.append(1) or real(*a))
    made_rows = views.agreement_rows(ds)
    assert len(made_rows) == 15 and 0 < len(looked) < 70
    assert sum(r["r"].unseen for r in made_rows) == 15 * 70 - len(looked)


def test_c1_frames_two_people_were_not_compared_in_are_said(made: Made, monkeypatch: pytest.MonkeyPatch) -> None:
    little(monkeypatch, 60_000)
    rep = detect.run(one_layer(made, rows(made, 60, 70, 200, 100), quinn=rows(made, 60, 70, 200, 100)))
    assert any("frames against evil" in s for s in rep.skipped)
