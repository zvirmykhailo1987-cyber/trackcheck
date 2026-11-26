# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Changes of the detectors that no test noticed, and that mattered: limits, margins, and what a witness may say."""

from __future__ import annotations

import io
import zipfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from helpers import W, box, drop, line, scene, track
from test_audit_store import boxes, small, walk, xml

from trackcheck import detect, export
from trackcheck.dataset import Dataset
from trackcheck.detect import holes, identity, sync
from trackcheck.detect.context import Context
from trackcheck.detect.presence import Look
from trackcheck.formats import rle
from trackcheck.model import UNIT, Box, Finding, Layer, Track
from trackcheck.synth.make import Made

SLOW = line(40, 30, 1.5)
LOW = line(60, 110, 2.0, 0.2)


# ── limits ──────────────────────────────────────────────────────────────────────────────────────────


def test_h7_an_outline_of_too_many_points_is_said_to_be_one() -> None:
    poly = tuple(v for i in range(rle.MAX_POINTS + 1) for v in (i * 10, (i * i) % 997))
    assert "more than 5000" in rle.polygon_problem(poly)


def test_h7_a_layer_of_too_many_tracks_is_not_compared_pair_by_pair(monkeypatch: pytest.MonkeyPatch) -> None:
    ds = scene([SLOW], pixels=False)
    la = ds.layers[("c1", "ann-a")]
    monkeypatch.setattr(identity, "MAX_TRACKS", 12)
    la.tracks += [track(str(i + 10), "hook", {f: box(5 + 20 * i % 260, 5 + 3 * f) for f in range(6)}) for i in range(13)]
    looked: list[int] = []
    monkeypatch.setattr(identity, "_swaps", lambda *a: looked.append(1) or [])
    ctx = Context(ds)
    identity.id_switches(ctx)
    assert looked == [] and any("more than 12 tracks" in s for s in ctx.skipped)


def test_an_export_is_the_same_on_every_system(tmp_path: Path) -> None:
    st, v1 = small(tmp_path, xml(boxes(1, walk(20))))
    out = io.BytesIO()
    export.write_zip(st, st.version(v1), "native", out)
    with zipfile.ZipFile(out) as z:
        assert {i.create_system for i in z.infolist()} == {3}


# ── clocks ──────────────────────────────────────────────────────────────────────────────────────────


def test_a_drift_has_to_be_large_and_better_than_a_shift() -> None:
    base = sync.Clock(0, 700, 400, 700, start=0, end=120_000, line=900, line_second=500)
    assert sync.drifts(base)
    assert not sync.drifts(replace(base, end=110_000))  # numbers, not the constants: a changed constant must show
    assert not sync.drifts(replace(base, line=base.peak + sync.DRIFT_GAIN - 1))
    assert not sync.drifts(replace(base, line_second=base.line - sync.MARGIN + 1))


@pytest.mark.parametrize(
    ("change", "n"),
    [
        ({}, 1),
        ({"at_zero": 830}, 0),  # moving the clock helps by 70 thousandths: too little
        ({"at_zero": 820}, 1),
        ({"lag": sync.MIN_LAG_US - 10_000}, 0),
        ({"second": 900 - sync.MARGIN + 1}, 0),
        ({"peak": sync.MIN_PEAK - 1, "second": 300, "at_zero": 300}, 0),
        ({"beyond": 900 - sync.FAR_MARGIN + 1}, 0),
        ({"beyond": 900 - sync.FAR_MARGIN}, 1),
        ({"edge": True}, 0),
    ],
)
def test_a_shift_has_to_help_and_to_be_the_only_one(made: Made, monkeypatch: pytest.MonkeyPatch, change: dict[str, Any], n: int) -> None:
    ds = made.dataset().copy()
    cid = next(c for c in sorted(ds.kinematics) if ds.clips[c].arms)
    ds.kinematics = {cid: ds.kinematics[cid]}
    made_up = replace(sync.Clock(200_000, 900, 500, 500), **change)
    monkeypatch.setattr(sync, "clock", lambda *_: made_up)
    assert len(sync.clock_offsets(Context(ds))) == n


# ── what a witness may say ──────────────────────────────────────────────────────────────────────────


def test_a_hole_that_the_work_ran_out_in_the_middle_of_gives_no_finding(monkeypatch: pytest.MonkeyPatch) -> None:
    ds = scene([SLOW, LOW])
    drop(ds, "1", range(20, 27))
    told = Told({"1": [1.0]})
    real = told.look

    def costly(t: Track, n: int, b: Box) -> Look:
        meter.spend(10**12)  # the work runs out in the middle of looking; what is seen then does not count
        return real(t, n, b)

    ctx = Context(ds)
    meter = ctx.meter
    told.look = costly  # type: ignore[method-assign]
    monkeypatch.setattr(Context, "witness", lambda *_: told)
    monkeypatch.setattr(holes, "_unchanged", lambda *_: False)
    for check in (holes.gaps,):
        assert [f for f in check(ctx) if f.kind == "track_gap"] == []
    assert any("holes in tracks" in s for s in ctx.said())


class Told:
    """Says what it is told to, frame by frame."""

    def __init__(self, shares: dict[str, list[float | None]], second: float | None = None) -> None:
        self.shares, self.second, self.n = shares, second, dict.fromkeys(shares, 0)

    def look(self, t: Track, n: int, b: Box) -> Look:
        row = self.shares.get(t.src_id, [1.0])
        self.n[t.src_id] = self.n.get(t.src_id, 0) + 1
        return Look(row[(self.n[t.src_id] - 1) % len(row)])

    def beside(self, *_: Any) -> Any:
        return SimpleNamespace(share=lambda _f, _b: self.second)


def verdict(monkeypatch: pytest.MonkeyPatch, shares: list[float | None], second: float | None = None) -> list[Finding]:
    ds = scene([SLOW, LOW])
    drop(ds, "1", range(20, 27))
    monkeypatch.setattr(Context, "witness", lambda *_: Told({"1": shares}, second))
    monkeypatch.setattr(holes, "_unchanged", lambda *_: False)
    return [f for f in detect.run(ds).findings if f.kind == "track_gap"]


def test_a_hole_is_a_fault_only_when_at_least_half_of_the_looks_say_something(monkeypatch: pytest.MonkeyPatch) -> None:
    assert len(verdict(monkeypatch, [1.0, 1.0, 1.0, 1.0, None, None, None])) == 1
    assert verdict(monkeypatch, [1.0, 1.0, 1.0, None, None, None, None]) == []


def test_more_of_a_tools_colours_than_it_has_is_something_else(monkeypatch: pytest.MonkeyPatch) -> None:
    assert len(verdict(monkeypatch, [1.2])) == 1
    assert verdict(monkeypatch, [1.6]) == []


def test_the_second_witness_has_to_be_clear(monkeypatch: pytest.MonkeyPatch) -> None:
    assert len(verdict(monkeypatch, [None], 0.85)) == 1
    assert verdict(monkeypatch, [None], 0.75) == []


@pytest.mark.parametrize(("third", "n"), [(1.0, 1), (0.0, 0)])
def test_a_start_at_which_one_tool_is_really_gone_is_no_forgotten_start(monkeypatch: pytest.MonkeyPatch, third: float, n: int) -> None:
    ds = scene([SLOW, LOW, line(200, 60, 0.5)])
    for src in "123":
        drop(ds, src, range(6))
    monkeypatch.setattr(Context, "witness", lambda *_: Told({"1": [1.0], "2": [1.0], "3": [third]}))
    assert len([f for f in detect.run(ds).findings if f.kind == "missing_label"]) == n


def test_one_tool_that_leaves_at_the_edge_and_another_that_comes_in_there() -> None:
    def ds(x: float) -> Dataset:
        out = scene([SLOW], pixels=False)
        out.layers[("c1", "ann-a")] = Layer(
            "c1",
            "ann-a",
            "mot",
            [track("1", "hook", {f: box(x, 40) for f in range(20)}), track("2", "hook", {f: box(x, 40) for f in range(22, 40)})],
        )
        return out

    said = lambda d: [f for f in detect.run(d).findings if f.kind == "id_switch"]
    assert len(said(ds(100))) == 1 and said(ds(0)) == [] and said(ds(W - 40)) == []
    assert UNIT == 100
