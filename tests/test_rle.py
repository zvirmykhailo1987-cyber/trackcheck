# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from trackcheck.formats import rle
from trackcheck.model import Box, Rle

# the mask in CVAT's documentation of "CVAT for video 1.1": 13 x 15, an ellipse
DOC = (3, 5, 7, 7, 5, 9, 3, 11, 2, 11, 2, 12, 1, 12, 1, 26, 1, 12, 1, 12, 2, 11, 3, 9, 5, 7, 7, 5, 3)
masks = st.integers(1, 9).flatmap(
    lambda h: st.integers(1, 9).flatmap(
        lambda w: st.lists(st.booleans(), min_size=h * w, max_size=h * w).map(lambda v: np.array(v).reshape(h, w))
    )
)


def test_the_documented_cvat_mask_reads_row_by_row() -> None:
    r = Rle(15, 13, DOC, "row", 707, 888)
    assert rle.problem(r) == ""
    m = rle.to_array(r)
    assert m.shape == (15, 13)
    assert m[0].tolist() == [False] * 3 + [True] * 5 + [False] * 5
    assert m[7].all()
    assert rle.bounds(r) == Box(70700, 88800, 72000, 90300)


@given(masks, st.sampled_from(["row", "col"]))
def test_masks_round_trip(m: np.ndarray, order: str) -> None:
    r = rle.from_array(m, order)
    assert sum(r.counts) == m.size
    assert (rle.to_array(r) == m).all()
    assert rle.area(r) == int(m.sum())
    assert (rle.problem(r) == "") == bool(m.any())


@given(masks)
def test_bounds_are_tight(m: np.ndarray) -> None:
    r = rle.from_array(m, "col")
    b = rle.bounds(r)
    if not m.any():
        assert b is None
        return
    assert b is not None
    ys, xs = np.nonzero(m)
    assert (b.x1, b.y1, b.x2, b.y2) == (xs.min() * 100, ys.min() * 100, (xs.max() + 1) * 100, (ys.max() + 1) * 100)


@given(st.lists(st.integers(0, 10**7), min_size=1, max_size=40))
def test_packed_counts_round_trip(counts: list[int]) -> None:
    text = rle.pack(counts)
    assert all(48 <= ord(c) <= 111 for c in text)
    assert rle.unpack(text) == counts


def test_packed_counts_known_values() -> None:
    # computed by hand from rleToString in maskApi.c: 6 = 0b00110 fits in five bits, '6' is chr(6 + 48)
    assert rle.pack([6, 1]) == "61"
    assert rle.unpack("61") == [6, 1]
    assert rle.pack([100]) == "T3"  # 100 = 3 * 32 + 4: low part 4 + continue bit 32 + 48 = 'T', high part '3'


@pytest.mark.parametrize("bad", ["\x00", "p", "~", "T", "oooooooooooooooooooo", "ї"])
def test_unpack_refuses_what_could_not_be_written(bad: str) -> None:
    with pytest.raises(ValueError):
        rle.unpack(bad)


@pytest.mark.parametrize(
    ("r", "says"),
    [
        (Rle(0, 5, (0,)), "is empty"),
        (Rle(2, 2, (5,)), "add up to 5"),
        (Rle(2, 2, (2, -1, 3)), "negative"),
        (Rle(2, 2, (4,)), "no pixel"),
        (Rle(10**5, 10**5, (10**10,)), "larger than"),
        (Rle(2, 2, (1, 3)), ""),
    ],
)
def test_problem_names_the_fault(r: Rle, says: str) -> None:
    assert says in rle.problem(r) and (rle.problem(r) == "") == (says == "")


SQUARE = (0, 0, 1000, 0, 1000, 1000, 0, 1000)


@pytest.mark.parametrize(
    ("poly", "says"),
    [
        (SQUARE, ""),
        ((0, 0, 1000, 0, 500, 300, 1000, 1000, 0, 1000), ""),  # concave is fine
        ((0, 0, 1000, 0, 500, 500, 1000, 1000, 0, 1000, 500, 500), ""),  # touching itself at a point is fine
        ((0, 0, 1000, 1000, 1000, 0, 0, 1000), "cross"),
        ((0, 0, 1000, 0), "2 points"),
        ((0, 0), "1 point,"),
        ((0, 0, 1, 1, 2), "odd number"),
        ((0, 0, 500, 0, 1000, 0), "no area"),
        ((5, 5, 5, 5, 5, 5, 5, 5), "different points"),
        ((0,) * 10_004, "more than 5000"),
    ],
)
def test_polygon_problems(poly: tuple[int, ...], says: str) -> None:
    got = rle.polygon_problem(poly)
    assert says in got and (got == "") == (says == "")


def test_polygon_area_is_exact_and_signed() -> None:
    assert rle.polygon_area2(SQUARE) == 2_000_000
    assert rle.polygon_area2((0, 0, 0, 1000, 1000, 1000, 1000, 0)) == -2_000_000
    assert rle.polygon_bounds((SQUARE, (-5, 7, 3, 9, 2, 2000))) == Box(-5, 0, 1000, 2000)
