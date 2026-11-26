# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Faults in time: lost frames, and a kinematics clock that does not agree with the video."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from statistics import median
from typing import Any

import numpy as np

from trackcheck.detect.content import runs
from trackcheck.detect.context import Context
from trackcheck.model import Finding, Layer, Sample, Track

Array = np.ndarray[Any, np.dtype[Any]]
SPIKE = 1.85  # an interval this much longer than its neighbours suggests a lost frame
STEP_US = 10_000
MAX_LAG_US = 1_200_000  # a shift is looked for this far
FAR_US = 4_000_000  # and this far it is looked whether something else fits as well
FAR_MARGIN = 50  # which must be this much worse
MIN_LAG_US = 50_000
MIN_PEAK = 600
MARGIN = 100  # the next best match must be this much worse
GAIN = 80  # and moving the clock must help at least this much
DRIFT_GAIN = 60  # a drifting clock must fit better than a shifted one by this much
ARMS_APART_US = 100_000
MIN_DRIFT_US = 120_000
CLOCK = 120  # work (see work.py), per box


def missing_frames(ctx: Context) -> list[Finding]:
    out = []
    for cid, clip in ctx.ds.clips.items():
        numbers = [n for n, _ in clip.frames]
        for (a, ta), (b, tb) in zip(clip.frames, clip.frames[1:], strict=False):
            if b - a > 1:
                n = b - a - 1
                out.append(
                    _missing(
                        cid,
                        a + 1,
                        b - 1,
                        "sure",
                        f"frame numbers {a + 1}-{b - 1} do not exist" if n > 1 else f"frame {a + 1} does not exist",
                        [f"frames.csv goes from {a} ({ta} us) to {b} ({tb} us)"],
                    )
                )
        out += _spikes(cid, clip.frames)
        frames = ctx.ds.open_frames(cid)
        if frames is None and cid in ctx.ds.unopened:
            why = f"{clip.media if len(clip.media) < 64 else clip.media[:12]}: {ctx.ds.unopened[cid]}"
            said = "the pictures of this clip cannot be opened, none was looked at"
            out.append(_missing(cid, numbers[0], numbers[-1], "sure", said, [why]))
        if frames is not None:
            have = set(frames.numbers())
            if more := len(have - set(numbers)):
                ctx.skipped.append(f"{cid}: {more} pictures belong to no row of the frame table and were not looked at")
            for first, last in runs([n for n in numbers if n not in have]):
                said = f"frames {first}-{last} are" if last > first else f"frame {first} is"
                out.append(
                    _missing(
                        cid,
                        first,
                        last,
                        "sure",
                        f"{said} in the frame table but has no picture",
                        [f"{len(have)} pictures, {len(numbers)} rows"],
                    )
                )
            thumbs = ctx.thumbs(cid)
            if thumbs is not None and len(thumbs.numbers) > 2 and not (thumbs.grey != thumbs.grey[0]).any():
                ctx.skipped.append(f"{cid}: all its pictures look the same, so they say nothing about the labels")
            for first, last in runs(thumbs.bad if thumbs is not None else []):
                said = f"the pictures of frames {first}-{last}" if last > first else f"the picture of frame {first}"
                note = f"not a {clip.width}x{clip.height} picture that can be decoded"
                out.append(_missing(cid, first, last, "sure", f"{said} cannot be read", [note]))
        known = set(numbers)
        for layer in ctx.ds.layers_of(cid):
            stray = {s.frame for tr in layer.tracks for s in tr.shapes if not s.outside} - known
            # a label inside a hole of the frame numbers is part of that hole, which is reported above
            for first, last in runs([f for f in stray if not numbers[0] < f < numbers[-1]]):
                said = f"frames {first}-{last}" if last > first else f"frame {first}"
                out.append(
                    _missing(
                        cid,
                        first,
                        last,
                        "sure",
                        f"{layer.annotator} labelled {said}, which the clip does not have",
                        [f"the clip has frames {numbers[0]}-{numbers[-1]}"],
                        layer.annotator,
                    )
                )
    return out


def _missing(clip: str, first: int, last: int, conf: str, message: str, notes: list[str], annotator: str = "") -> Finding:
    return Finding("missing_frame", clip, annotator, (), first, last, conf, message, tuple(notes))


def _spikes(cid: str, frames: list[tuple[int, int]]) -> list[Finding]:
    """One interval much longer than its neighbours, while the neighbours agree with each other. A change of
    frame rate moves one side only, and is left alone."""
    out = []
    dt = [b[1] - a[1] for a, b in itertools.pairwise(frames)]
    for i, d in enumerate(dt):
        if frames[i + 1][0] - frames[i][0] > 1:
            continue
        before, after = dt[max(0, i - 4) : i], dt[i + 1 : i + 5]
        if len(before) < 3 or len(after) < 3:
            continue
        mb, ma = median(before), median(after)
        near = max(mb, ma)
        if d >= SPIKE * near and near <= 1.5 * min(mb, ma):
            lost = max(1, round(d / near) - 1)
            a, b = frames[i][0], frames[i + 1][0]
            out.append(
                _missing(
                    cid,
                    a,
                    b,
                    "likely" if d >= 1.9 * near else "unsure",
                    f"about {lost} frame{'s' if lost > 1 else ''} lost between {a} and {b}",
                    [f"{d} us between them, {round(near)} us between their neighbours"],
                )
            )
    return out


# ── clocks ──────────────────────────────────────────────────────────────────────────────────────────


def _box_speed(track: Track, times: dict[int, int]) -> tuple[Array, Array] | None:
    """Speed of the box centre (pixels per second) at the middle of each pair of frames."""
    vis = [s for s in track.visible() if s.frame in times]
    if len(vis) < 40:
        return None
    t = np.array([times[s.frame] for s in vis], dtype=np.float64)
    xy = np.array([[s.box.cx2 / 200, s.box.cy2 / 200] for s in vis])
    pad = np.pad(xy, ((2, 2), (0, 0)), mode="edge")
    steady = np.median(np.stack([pad[i : i + len(xy)] for i in range(5)]), axis=0)  # a jump is not a movement
    pad = np.pad(steady, ((2, 2), (0, 0)), mode="edge")
    smooth = np.mean(np.stack([pad[i : i + len(xy)] for i in range(5)]), axis=0)
    dt = np.diff(t)
    ok = dt < 250_000
    v = np.hypot(*np.diff(smooth, axis=0).T) / np.maximum(dt, 1) * 1e6
    mid = (t[1:] + t[:-1]) / 2
    return mid[ok], v[ok]


def _kin_speed(samples: list[Sample], um_per_px: int) -> tuple[Array, Array] | None:
    t = np.array([s.t_us for s in samples], dtype=np.float64)
    if len(t) < 20:
        return None
    xyz = np.array([[s.x_um, s.y_um] for s in samples], dtype=np.float64) / max(1, um_per_px)
    k = 15
    kernel = np.ones(k) / k
    sm = np.stack([np.convolve(np.pad(xyz[:, i], (k // 2, k // 2), mode="edge"), kernel, mode="valid") for i in range(2)], axis=1)
    v = np.hypot(*np.diff(sm, axis=0).T) / np.maximum(np.diff(t), 1) * 1e6
    return (t[1:] + t[:-1]) / 2, v


class Resampled:
    """Speed of the kinematics on an even time grid, so that a whole plane of clock models costs one lookup each."""

    def __init__(self, kin: tuple[Array, Array]) -> None:
        t, v = kin
        self.t0, self.step = float(t[0]), 5_000.0
        grid = np.arange(t[0], t[-1], self.step) if t[-1] - t[0] < 4e9 else np.array([t[0]])  # an hour
        self.v = np.interp(grid, t, v)

    def score(self, vb: Array, at: Array) -> Array:
        """Correlation of the box speeds with the kinematics at each row of times; -1 where too few overlap."""
        i = np.round((at - self.t0) / self.step).astype(np.int64)
        ok = (i >= 0) & (i < len(self.v))
        w = self.v[np.clip(i, 0, len(self.v) - 1)]
        n = ok.sum(axis=1)
        few = n < max(30, 0.5 * at.shape[1])
        n = np.maximum(n, 1)
        b = np.broadcast_to(vb, w.shape)
        mw, mb = (w * ok).sum(axis=1) / n, (b * ok).sum(axis=1) / n
        dw, db = (w - mw[:, None]) * ok, (b - mb[:, None]) * ok
        den = np.sqrt((dw * dw).sum(axis=1) * (db * db).sum(axis=1))
        out: Array = np.where((den > 0) & ~few, (dw * db).sum(axis=1) / np.maximum(den, 1e-12), -1.0)
        return out


@dataclass(slots=True)
class Clock:
    """How far the kinematics clock is ahead of the video, as one number and as a straight line."""

    lag: int  # us
    peak: int  # correlation in thousandths
    second: int  # the best elsewhere
    at_zero: int  # without any correction
    start: int = 0  # us ahead at the first frame, and
    end: int = 0  # at the last one, when the clock drifts
    line: int = 0  # correlation of the line, 0 when none was found
    line_second: int = 0
    beyond: int = -1000  # the best correlation of a shift that is further than is looked for
    edge: bool = False  # the peak reaches the end of what is looked for, so it is not known to be a peak
    line_edge: bool = False

    @property
    def best(self) -> int:
        """Of everything that was looked at. The track that moves as the arm does is the one that fits best anywhere,
        also where its clock is too far off to be judged."""
        return max(self.peak, self.line, self.beyond)


def clock(box: tuple[Array, Array], kin: tuple[Array, Array]) -> Clock | None:
    """None when there is too little movement to say anything."""
    tb, vb = box
    if len(tb) < 30 or float(np.std(vb)) < 8.0:
        return None
    grid = Resampled(kin)
    if len(grid.v) < 30:
        return None
    lags = np.arange(-FAR_US, FAR_US + 1, STEP_US)
    wide = grid.score(vb, tb[None, :] + lags[:, None])
    inside = np.abs(lags) <= MAX_LAG_US
    beyond, edge = _beyond(wide, inside)
    lags, scores = lags[inside], wide[inside]
    j = int(np.argmax(scores))
    peak = float(scores[j])
    left = right = j  # the peak reaches as far as the curve stays near its top
    while left > 0 and scores[left - 1] > 0.75 * peak:
        left -= 1
    while right + 1 < len(scores) and scores[right + 1] > 0.75 * peak:
        right += 1
    rest = np.concatenate([scores[:left], scores[right + 1 :]])
    second = float(rest.max()) if len(rest) else -1.0
    if (right - left) * STEP_US > 800_000:  # no peak at all: slow movement looks alike at every lag
        second = peak
    out = Clock(int(lags[j]), round(peak * 1000), round(second * 1000), round(float(scores[len(lags) // 2]) * 1000))
    out.beyond, out.edge = round(beyond * 1000), edge
    _line(out, tb, vb, grid)
    return out


def _beyond(wide: Array, inside: Array) -> tuple[float, bool]:
    """(the best score further than is looked for, not counting the slope of the best peak; is that peak higher out
    there, so that what looks like a peak is only its slope)"""
    j = int(np.argmax(np.where(inside, wide, -2.0)))
    left = right = j
    while left > 0 and wide[left - 1] > 0.75 * wide[j]:
        left -= 1
    while right + 1 < len(wide) and wide[right + 1] > 0.75 * wide[j]:
        right += 1
    rest = ~inside
    rest[left : right + 1] = False
    return (float(wide[rest].max()) if rest.any() else -1.0), bool(wide[left : right + 1].max() > wide[j])


def _line(out: Clock, tb: Array, vb: Array, grid: Resampled) -> None:
    """A clock that runs at another speed: ahead by `start` at the first frame and by `end` at the last."""
    if tb[-1] - tb[0] < 3_000_000:
        return  # too short to tell a drift from a shift
    part = (tb - tb[0]) / (tb[-1] - tb[0])
    coarse = np.arange(-MAX_LAG_US, MAX_LAG_US + 1, 4 * STEP_US)
    plane = np.stack([grid.score(vb, tb + s + part * (coarse[:, None] - s)) for s in coarse])
    a, b = np.unravel_index(int(np.argmax(plane)), plane.shape)
    peak = float(plane[a, b])
    if peak * 1000 < MIN_PEAK:
        return
    # elsewhere: another place on the plane that is not on the slope of this peak
    far = np.maximum(np.abs(coarse[:, None] - coarse[a]), np.abs(coarse[None, :] - coarse[b])) > 320_000
    second = float(plane[far].max()) if far.any() else -1.0
    fine = np.arange(-4 * STEP_US, 4 * STEP_US + 1, STEP_US)
    best = (peak, int(coarse[a]), int(coarse[b]))
    for ds in fine:
        s = coarse[a] + ds
        row = grid.score(vb, tb + s + part * (coarse[b] + fine[:, None] - s))
        k = int(np.argmax(row))
        if row[k] > best[0]:
            best = (float(row[k]), int(s), int(coarse[b] + fine[k]))
    out.line, out.start, out.end, out.line_second = round(best[0] * 1000), best[1], best[2], round(second * 1000)
    out.line_edge = max(abs(best[1]), abs(best[2])) >= MAX_LAG_US


def drifts(c: Clock) -> bool:
    """A line fits clearly better than any constant, and is itself the only good line."""
    return c.line >= max(MIN_PEAK, c.peak + DRIFT_GAIN) and abs(c.end - c.start) >= MIN_DRIFT_US and c.line_second <= c.line - MARGIN


def _tracks_for(layer: Layer, label: str) -> list[Track]:
    return [t for t in layer.tracks if t.label == label]


def clock_offsets(ctx: Context) -> list[Finding]:
    out = []
    for cid, samples in sorted(ctx.ds.kinematics.items()):
        clip = ctx.ds.clips[cid]
        shift = ctx.ds.kin_shift.get(cid, 0)
        times = ctx.times(cid)
        best: tuple[Clock, str, Track] | None = None
        by_arm: dict[str, Clock] = {}
        for arm, label in sorted(clip.arms.items()):
            rows = [Sample(s.t_us + shift, s.arm, s.x_um, s.y_um, s.z_um) for s in samples if s.arm == arm]
            kin = _kin_speed(rows, clip.um_per_px)
            if kin is None:
                continue
            for layer in ctx.ds.layers_of(cid):
                for t in _tracks_for(layer, label):
                    if not ctx.room(clip, layer):
                        ctx.unseen(clip, layer, "tracks against the kinematics")
                        continue
                    ctx.meter.spend(5000 + CLOCK * len(t.shapes))
                    box = _box_speed(t, times)
                    got = clock(box, kin) if box is not None else None
                    if got is not None and (arm not in by_arm or got.peak > by_arm[arm].peak):
                        by_arm[arm] = got
                    if got is not None and (best is None or got.best > best[0].best):
                        best = (got, arm, t)
        if best is None:
            ctx.skipped.append(f"{cid}: too little movement to compare the kinematics clock with the video")
            continue
        c, arm, track = best
        drift = drifts(c)
        good = c.line if drift else c.peak
        if good >= MIN_PEAK and (c.beyond > good - (MARGIN if drift else FAR_MARGIN) or (c.line_edge if drift else c.edge)):
            far = f"a shift of more than {MAX_LAG_US / 1e6:.1f} s, which is further than is looked for, fits as well"
            ctx.skipped.append(f"{cid}: the kinematics clock is not judged: {far} ({c.beyond / 10:.0f}% against {good / 10:.0f}%)")
            continue
        if not drift and (c.peak < MIN_PEAK or c.second > c.peak - MARGIN):
            ctx.skipped.append(f"{cid}: the kinematics clock cannot be compared (best match {c.peak / 10:.0f}%, next {c.second / 10:.0f}%)")
            continue
        if not drift and (abs(c.lag) < MIN_LAG_US or c.peak - c.at_zero < GAIN):
            continue
        clear = [x for x in by_arm.values() if x.peak >= MIN_PEAK and x.second <= x.peak - MARGIN]
        if not drift and any(abs(x.lag - c.lag) > ARMS_APART_US for x in clear):
            ctx.skipped.append(f"{cid}: the arms disagree about the kinematics clock, so it is not judged")
            continue  # one clock cannot be ahead by two amounts: one of the labels is wrong
        who = f"arm {arm} against {track.label} {track.src_id}"
        fix: tuple[dict[str, object], ...] = ()
        if drift:
            notes = [
                f"{who}: speeds match best ({c.line / 10:.0f}%) with a clock that is {c.start / 1000:+.0f} ms ahead at the start "
                f"and {c.end / 1000:+.0f} ms at the end",
                f"the best single shift gives {c.peak / 10:.0f}%, so a shift will not fix it",
            ]
            said = f"the kinematics clock drifts from {c.start / 1000:+.0f} to {c.end / 1000:+.0f} ms"
            sure = c.line >= 800 and c.line_second <= c.line - 200 and c.line >= c.peak + 100
        else:
            notes = [
                f"{who}: speeds match best ({c.peak / 10:.0f}%) with the kinematics moved by {-c.lag / 1000:+.0f} ms",
                f"outside that peak the best match is {c.second / 10:.0f}%",
            ]
            said = f"the kinematics clock is {abs(c.lag) / 1000:.0f} ms {'ahead of' if c.lag > 0 else 'behind'} the video"
            fix = ({"op": "shift_kinematics", "clip": cid, "us": -c.lag},)
            sure = c.peak >= 800 and c.second <= c.peak - 200
        out.append(Finding("clock_offset", cid, "", (), -1, -1, "sure" if sure else "likely", said, tuple(notes), fix))
    return out
