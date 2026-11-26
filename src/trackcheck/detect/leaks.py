# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""One recording in two splits.

Ids and hashes are compared first. Then the pictures: a copy may have been cropped, resized, mirrored, made
brighter, cut or thinned out, and two different recordings of one bench share the whole background. So the
backgrounds are used only to line the two pictures up, and what is compared is the *movement*: which places change
in which frames, over every shift in time and over every second and third frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from trackcheck.detect.context import Context
from trackcheck.model import Clip, Finding

Array = np.ndarray[Any, np.dtype[Any]]
WIDE = 64  # cells of the movement map
LOOK = 360  # frames of a clip that are compared
NEED = 20  # frames the two must share
ENOUGH = 0.004  # of all cells must move on average
SAME = 0.55
SURE = 0.75
MAX_PAIRS = 3000
STRIDES = ((1, 1), (1, 2), (2, 1), (1, 3), (3, 1))


@dataclass(slots=True)
class Print:
    numbers: list[int]
    moves: Array  # frames x height x width, bool
    room: Array  # the median picture, grey, for lining up
    points: Any = None
    words: Any = None
    mirrored: Any = None


def fingerprint(ctx: Context, c: Clip) -> Print | None:
    thumbs = ctx.thumbs(c.id)
    if thumbs is None or len(thumbs.numbers) < NEED:
        return None
    numbers = thumbs.numbers[:LOOK]
    stack = thumbs.grey[: len(numbers)].astype(np.float32)
    stack -= stack.mean(axis=(1, 2), keepdims=True)
    spread = float(np.median(stack.std(axis=(1, 2))))
    still = np.median(stack, axis=0)
    diff = stack - still
    diff -= np.median(diff, axis=(1, 2), keepdims=True)
    moves = np.abs(diff) > max(14.0, 0.45 * spread)
    if float(moves.mean()) < ENOUGH:
        return None
    return Print(numbers, moves, thumbs.room)


def _line_up(a: Print, b: Print) -> list[tuple[str, Array]]:
    """Ways to put picture b over picture a, as affine maps from a's cells to b's cells (what warpAffine wants
    with WARP_INVERSE_MAP), most trusted first."""
    ha, wa = a.moves.shape[1:]
    hb, wb = b.moves.shape[1:]
    stretch = np.array([[wb / wa, 0, 0], [0, hb / ha, 0]], np.float64)
    mirror = np.array([[-wb / wa, 0, wb - 1.0], [0, hb / ha, 0]], np.float64)
    ways: list[tuple[str, Array]] = []
    for name, flip in (("", False), ("mirrored", True)):
        got = _affine(a.room, b.room, flip)
        if got is not None:
            sa, sb = a.room.shape[1] / wa, b.room.shape[1] / wb
            m = got.copy()  # room coordinates to cell coordinates
            m[:, :2] *= sa
            m[:, 2] = got[:, 2]
            m /= sb
            scale = float(np.hypot(got[0, 0], got[1, 0]))
            kind = name or ("" if abs(scale * wa / wb * sa / sb - 1) < 0.02 else "cropped or resized")
            ways.append((kind, m))
    if not ways:  # a bare background: try the plain ways, and the place where the traces of movement fit best
        ways = [("", stretch), ("mirrored", mirror)]
        for name, flip in (("cropped or resized", False), ("mirrored and cropped", True)):
            if (m2 := _by_traces(a, b, flip)) is not None:
                ways.append((name, m2))
    return ways


def _by_traces(a: Print, b: Print, flip: bool) -> Array | None:
    """Scale and place at which the summed movement of b lies best on that of a."""
    ta = cv2.GaussianBlur(a.moves.mean(axis=0).astype(np.float32), (0, 0), 1.0)
    tb = cv2.GaussianBlur(b.moves.mean(axis=0).astype(np.float32), (0, 0), 1.0)
    if flip:
        tb = np.ascontiguousarray(tb[:, ::-1])
    best: tuple[float, float, int, int] | None = None
    pad = 10
    canvas = cv2.copyMakeBorder(ta, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
    for scale in np.arange(0.7, 1.36, 0.05):  # cells of a per cell of b
        w, h = round(tb.shape[1] * scale), round(tb.shape[0] * scale)
        if w > canvas.shape[1] or h > canvas.shape[0]:
            continue
        res = cv2.matchTemplate(canvas, cv2.resize(tb, (w, h), interpolation=cv2.INTER_AREA), cv2.TM_CCOEFF_NORMED)
        y, x = np.unravel_index(int(np.argmax(res)), res.shape)
        if best is None or res[y, x] > best[0]:
            best = (float(res[y, x]), float(scale), int(x) - pad, int(y) - pad)
    if best is None or best[0] < 0.6:
        return None
    _, scale, left, top = best
    m = np.array([[1 / scale, 0, -left / scale], [0, 1 / scale, -top / scale]], np.float64)
    if flip:
        m[0] = -m[0]
        m[0, 2] += tb.shape[1] - 1
    out: Array = m
    return out


def _affine(ra: Array, rb: Array, flip: bool) -> Array | None:
    """Similarity from room a to room b, or None. Found from the corners both pictures share."""
    img = rb[:, ::-1] if flip else rb
    orb = cv2.ORB.create(500, fastThreshold=10)
    ka, da = orb.detectAndCompute(ra, None)
    kb, db = orb.detectAndCompute(np.ascontiguousarray(img), None)
    if da is None or db is None or len(ka) < 12 or len(kb) < 12:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    if len(pairs) < 12:
        return None
    pa = np.array([ka[p.queryIdx].pt for p in pairs], np.float32)
    pb = np.array([kb[p.trainIdx].pt for p in pairs], np.float32)
    m, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=2.5, maxIters=3000)
    if m is None or int(inl.sum()) < max(12, 0.25 * len(pairs)):
        return None
    scale = float(np.hypot(m[0, 0], m[1, 0]))
    if not 0.4 <= scale <= 2.5 or abs(float(np.arctan2(m[1, 0], m[0, 0]))) > 0.2:
        return None
    if flip:
        m[0] = -m[0]
        m[0, 2] += rb.shape[1] - 1
    out: Array = m
    return out


@dataclass(slots=True)
class Same:
    share: float = 0.0
    shift: int = 0
    stride: tuple[int, int] = (1, 1)
    frames: int = 0
    how: str = ""


def compare(a: Print, b: Print) -> Same:
    best = Same()
    h, w = a.moves.shape[1:]
    for how, m in _line_up(a, b):
        warp = [cv2.warpAffine(x, m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) for x in b.moves.astype(np.float32)]
        valid = cv2.warpAffine(np.ones(b.moves.shape[1:], np.float32), m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) > 0.5
        if valid.mean() < 0.3:
            continue
        x = a.moves[:, valid].astype(np.float32)
        y = (np.stack(warp)[:, valid] > 0.5).astype(np.float32)
        if float(x.mean()) < ENOUGH or float(y.mean()) < ENOUGH:
            continue
        both = x @ y.T
        sx, sy = x.sum(axis=1), y.sum(axis=1)
        for p, q in STRIDES:
            na, nb = len(range(0, len(x), p)), len(range(0, len(y), q))
            least = max(NEED, min(na, nb) // 2)
            for shift in range(-(len(x) - 1), len(y)):
                # frames i of a and j of b with j*? stepping p in a for q in b
                ia = np.arange(max(0, -shift), len(x), p)
                jb = np.arange(max(0, shift), len(y), q)
                n = min(len(ia), len(jb))
                if n < least:
                    continue
                ia, jb = ia[:n], jb[:n]
                inter = float(both[ia, jb].sum())
                union = float(sx[ia].sum() + sy[jb].sum()) - inter
                if union > 0 and inter / union > best.share:
                    best = Same(inter / union, shift, (p, q), n, how)
    return best


def leakage(ctx: Context) -> list[Finding]:
    ds = ctx.ds
    clips = [ds.clips[c] for c in sorted(ds.clips)]
    out = []
    prints: dict[str, Print | None] = {}
    pairs = 0

    def fp(c: Clip) -> Print | None:
        if c.id not in prints:
            prints[c.id] = fingerprint(ctx, c)
        return prints[c.id]

    for j, b in enumerate(clips):  # one finding per clip, against the first clip that shows the same recording
        for a in clips[:j]:
            if a.split == b.split:
                continue
            notes: list[str] = []
            conf = ""
            if a.recording == b.recording:
                conf = "sure"
                notes.append(f"both are from recording {a.recording}")
            if a.media and b.media and ctx.media_hash(a.id) and ctx.media_hash(a.id) == ctx.media_hash(b.id) and _shows(ctx, a):
                conf = "sure"
                notes.append("the media files are identical")
            if not conf:
                pairs += 1
                if pairs > MAX_PAIRS:
                    continue
                pa, pb = fp(a), fp(b)
                if pa is not None and pb is not None:
                    s = compare(pa, pb)
                    if s.share >= SAME:
                        conf = "sure" if s.share >= SURE else "likely"
                        notes.append(_said(s))
            if conf:
                fix = ({"op": "move_clip", "clip": b.id, "split": a.split},)
                said = f"{a.id} ({a.split}) and {b.id} ({b.split}) show the same recording"
                out.append(Finding("leakage", a.id, "", (), -1, -1, conf, said, tuple(notes), fix, key=b.id))
                break
    if pairs > MAX_PAIRS:
        ctx.skipped.append(f"{pairs - MAX_PAIRS} pairs of clips were not compared by their pictures (at most {MAX_PAIRS} are)")
    return out


def _shows(ctx: Context, c: Clip) -> bool:
    """Two empty files are identical and show no recording."""
    thumbs = ctx.thumbs(c.id)
    return thumbs is not None and len(thumbs.numbers) > 0


def _said(s: Same) -> str:
    p, q = s.stride
    thin = "" if p == q else f", every {max(p, q)}{'nd' if max(p, q) == 2 else 'rd'} frame of one"
    how = f", {s.how}" if s.how else ""
    much = f"{s.share * 100:.0f}% overlap over {s.frames} frames"
    return f"the same movement in the same places: {much}, {abs(s.shift)} frames apart{thin}{how}"
