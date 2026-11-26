# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
from __future__ import annotations

from decimal import Decimal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from trackcheck.detect.assign import assign
from trackcheck.evals import wilson
from trackcheck.formats import tables
from trackcheck.model import Box, Finding, Shape, canonical_json, from_units, intersection, iou, lerp_box, short_id, to_units

coord = st.integers(-10_000, 10_000)
boxes = st.builds(lambda x, y, w, h: Box(x, y, x + w, y + h), coord, coord, st.integers(1, 9000), st.integers(1, 9000))


def test_canonical_json_is_one_way_and_refuses_floats() -> None:
    assert canonical_json({"b": 1, "a": ["x", None, True]}) == b'{"a":["x",null,true],"b":1}'
    assert canonical_json({"k": "ї"}) == '{"k":"ї"}'.encode()
    for bad in (1.5, {"a": [1, 2.0]}, {1: 2}, {"a": {"b": float("nan")}}, b"x"):
        with pytest.raises(TypeError):
            canonical_json(bad)


def test_short_id_does_not_confuse_parts() -> None:
    assert short_id("t", "ab", "c") != short_id("t", "a", "bc")
    assert short_id("t", "ab", "c") == short_id("t", "ab", "c")
    assert short_id("t", "").startswith("t-")


@pytest.mark.parametrize(
    ("text", "want"),
    [("12.3", 1230), ("12.345", 1234), ("12.355", 1236), (0.1 + 0.2, 30), (-1.005, -100), ("1e2", 10000), (7, 700), (" 4 ", 400)],
)
def test_to_units_rounds_half_to_even_and_never_drifts(text: object, want: int) -> None:
    assert to_units(text) == want  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", ["", "x", "nan", "inf", "1e30", "0x10", True])
def test_to_units_refuses(bad: object) -> None:
    with pytest.raises(ValueError):
        to_units(bad)  # type: ignore[arg-type]


@given(st.integers(-(10**9), 10**9))
def test_units_round_trip(v: int) -> None:
    assert to_units(from_units(v)) == v
    assert Decimal(from_units(v)) * 100 == v


@given(boxes, boxes)
def test_iou_is_symmetric_and_bounded(a: Box, b: Box) -> None:
    assert iou(a, b) == iou(b, a)
    assert 0 <= iou(a, b) <= 1
    assert iou(a, a) == 1
    assert intersection(a, b) <= min(a.area, b.area)


@given(boxes, boxes, st.integers(1, 50))
def test_lerp_box_hits_both_ends_and_stays_between(a: Box, b: Box, den: int) -> None:
    assert lerp_box(a, b, 0, den) == a
    assert lerp_box(a, b, den, den) == b
    mid = lerp_box(a, b, den // 2, den)
    assert min(a.x1, b.x1) <= mid.x1 <= max(a.x1, b.x1)


@given(boxes)
def test_clipped_box_is_inside_and_idempotent(b: Box) -> None:
    c = b.clipped(50, 40)
    assert 0 <= c.x1 <= c.x2 <= 5000 and 0 <= c.y1 <= c.y2 <= 4000
    assert c.clipped(50, 40) == c


def test_clipped_repairs_swapped_corners() -> None:
    assert Box(900, 100, 300, 500).clipped(100, 100) == Box(300, 100, 900, 500)


def test_finding_id_is_stable_and_separates() -> None:
    f = Finding("teleport", "c1", "a", ("t2", "t1"), 3, 4, "sure", "m", ())
    g = Finding("teleport", "c1", "a", ("t1", "t2"), 3, 4, "likely", "other words", ("e",))
    assert f.id == g.id  # the order of tracks, the wording and the confidence do not change who it is
    assert f.id != Finding("teleport", "c1", "a", ("t1", "t2"), 3, 5, "sure", "m", ()).id
    assert f.id != Finding("teleport", "c1", "a", ("t1", "t2"), 3, 4, "sure", "m", (), key="x").id
    assert Finding.from_dict(f.as_dict()) == f


def test_shape_dict_round_trip_keeps_everything() -> None:
    s = Shape(
        3,
        Box(1, 2, 3, 4),
        outside=True,
        occluded=True,
        keyframe=False,
        polys=((1, 2, 3, 4, 5, 6),),
        attrs=(("a", "b"),),
        area=700,
        note="n",
    )
    assert Shape.from_dict(s.as_dict()) == s


matrices = st.tuples(st.integers(1, 5), st.integers(1, 5)).flatmap(
    lambda d: st.lists(st.lists(st.integers(0, 20), min_size=d[1], max_size=d[1]), min_size=d[0], max_size=d[0])
)


@given(matrices)
def test_assignment_of_any_size_is_complete(cost: list[list[int]]) -> None:
    assert len(assign([[float(c) for c in r] for r in cost])) == min(len(cost), len(cost[0]))


@settings(max_examples=400)
@given(matrices)
def test_assignment_is_optimal(cost: list[list[int]]) -> None:
    from itertools import permutations

    pairs = assign([[float(c) for c in r] for r in cost])
    n, m = len(cost), len(cost[0])
    assert len(pairs) == min(n, m)
    assert len({i for i, _ in pairs}) == len({j for _, j in pairs}) == min(n, m)
    total = sum(cost[i][j] for i, j in pairs)
    if n <= m:
        best = min(sum(cost[i][p[i]] for i in range(n)) for p in permutations(range(m), n))
    else:
        best = min(sum(cost[p[j]][j] for j in range(m)) for p in permutations(range(n), m))
    assert total == best


def test_assignment_of_nothing() -> None:
    assert assign([]) == [] and assign([[]]) == []


@given(st.integers(1, 400), st.sampled_from([(25, 1), (30000, 1001), (24000, 1001), (60000, 1001)]))
def test_frame_times_never_accumulate_error(n: int, rate: tuple[int, int]) -> None:
    num, den = rate
    frames = tables.frame_times(n, num, den, 5)
    last, t = frames[-1]
    exact = Decimal(last) * den * 1_000_000 / num
    assert abs(Decimal(t - 5) - exact) <= Decimal("0.5")


def test_a_million_frames_of_ntsc_video_do_not_drift() -> None:
    assert tables.frame_times(1_000_001, 30000, 1001)[-1] == (1_000_000, 33_366_666_667)


def test_wilson() -> None:
    assert wilson(0, 0) is None
    assert wilson(10, 10) == [0.7225, 1.0]
    assert wilson(0, 10) == [0.0, 0.2775]
    lo, hi = wilson(50, 100) or [0, 0]
    assert round(lo + hi, 3) == 1.0 and 0.40 < lo < 0.41
