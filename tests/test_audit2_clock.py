# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""H5 of the second audit: a clock that is further off than is looked for was given another shift, and was sure of it."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from trackcheck.detect import sync
from trackcheck.detect.context import Context
from trackcheck.synth.make import Made, make


@pytest.fixture(scope="module")
def clean() -> list[Made]:
    return [make(seed, n_frames=150, clips=4, clean=True) for seed in (2001, 2002, 2003, 2005, 2008)]


def judged(made: list[Made], ms: int) -> tuple[int, int, int, list[str]]:
    """(clips, right, wrong, what was said) when every clock is moved by ms"""
    n = right = wrong = 0
    said: list[str] = []
    for m in made:
        ds = m.dataset().copy()
        ds.open_frames = lambda _c: None
        n += len(ds.kinematics)
        ds.kinematics = {c: [replace(s, t_us=s.t_us + ms * 1000) for s in rows] for c, rows in ds.kinematics.items()}
        ctx = Context(ds)
        for f in sync.clock_offsets(ctx):
            ok = bool(f.fix) and abs(int(f.fix[0]["us"]) + ms * 1000) < 60_000
            right, wrong = right + ok, wrong + (not ok)
        said += ctx.skipped
    return n, right, wrong, said


@pytest.mark.parametrize("ms", [1300, -1300, 1500, -1600, 2000, -2500, 3000])
def test_h5_a_clock_further_off_than_is_looked_for_gets_no_shift(clean: list[Made], ms: int) -> None:
    n, right, wrong, _ = judged(clean, ms)
    assert n > 8 and wrong == 0 and right == 0


def test_h5_it_is_said_that_the_clock_may_be_further_off(clean: list[Made]) -> None:
    n, _, _, said = judged(clean, 1500)
    assert sum("further than is looked for" in s for s in said) * 2 > n


@pytest.mark.parametrize("ms", [300, -600, 1100, -1100])
def test_h5_a_clock_within_reach_is_still_found(clean: list[Made], ms: int) -> None:
    n, right, wrong, _ = judged(clean, ms)
    assert wrong == 0 and right * 2 > n


def test_h5_the_slope_of_a_peak_outside_is_not_a_peak() -> None:
    lags = np.arange(-40, 41)
    inside = np.abs(lags) <= 10
    bump = np.exp(-(((lags - 13) / 6.0) ** 2))
    assert sync._beyond(bump, inside)[1]
    far, edge = sync._beyond(np.exp(-(((lags - 8) / 3.0) ** 2)), inside)
    assert not edge and far < 0.5  # its own slope is not another peak
    far, edge = sync._beyond(np.maximum(np.exp(-(((lags - 2) / 3.0) ** 2)), 0.9 * np.exp(-(((lags - 30) / 3.0) ** 2))), inside)
    assert not edge and 0.85 < far < 0.95
