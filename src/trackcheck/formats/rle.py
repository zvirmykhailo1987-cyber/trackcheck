# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Run-length masks and polygons: decode, encode, measure, and say what is wrong with them.

COCO runs count column by column over the whole image, zeros first, and may be packed into a string
(``rleToString`` in the COCO API's maskApi.c). CVAT runs count row by row inside a rectangle.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from trackcheck.model import UNIT, Box, Rle

Array = np.ndarray[Any, np.dtype[Any]]
MAX_MASK_PIXELS = 2**25


def unpack(text: str) -> list[int]:
    """COCO's packed counts to run lengths (``rleFrString``). Raises ValueError on anything it could not
    have produced."""
    counts: list[int] = []
    p = 0
    while p < len(text):
        x = shift = 0
        while True:
            if p >= len(text):
                raise ValueError("packed run lengths end in the middle of a number")
            c = ord(text[p]) - 48
            if not 0 <= c < 64:
                raise ValueError(f"character {text[p]!r} cannot occur in packed run lengths")
            x |= (c & 0x1F) << shift
            p += 1
            shift += 5
            if not c & 0x20:
                if c & 0x10:
                    x |= -1 << shift
                break
            if shift > 60:
                raise ValueError("a packed run length is too large")
        if len(counts) > 2:
            x += counts[-2]
        counts.append(x)
    return counts


def pack(counts: list[int] | tuple[int, ...]) -> str:
    """Run lengths to COCO's packed string (``rleToString``)."""
    out: list[str] = []
    for i, n in enumerate(counts):
        x = n - counts[i - 2] if i > 2 else n
        more = True
        while more:
            c = x & 0x1F
            x >>= 5
            more = x != -1 if c & 0x10 else x != 0
            out.append(chr((c | 0x20 if more else c) + 48))
    return "".join(out)


def problem(rle: Rle) -> str:
    """Why these run lengths are not a mask, or ''."""
    if rle.h <= 0 or rle.w <= 0:
        return f"mask size {rle.w}x{rle.h} is empty"
    if rle.h * rle.w > MAX_MASK_PIXELS:
        return f"mask size {rle.w}x{rle.h} is larger than {MAX_MASK_PIXELS} pixels"
    if any(c < 0 for c in rle.counts):
        return "a run length is negative"
    total, want = sum(rle.counts), rle.h * rle.w
    if total != want:
        return f"run lengths add up to {total}, the mask has {want} pixels"
    if not area(rle):
        return "the mask has no pixel set"
    return ""


def area(rle: Rle) -> int:
    return sum(rle.counts[1::2])


def to_array(rle: Rle) -> Array:
    """A valid mask as a boolean image of its own size."""
    runs = np.asarray(rle.counts, dtype=np.int64)
    values = np.arange(len(runs)) % 2 == 1
    flat = np.repeat(values, runs)
    return flat.reshape((rle.w, rle.h)).T if rle.order == "col" else flat.reshape((rle.h, rle.w))


def from_array(mask: Array, order: str = "col", left: int = 0, top: int = 0) -> Rle:
    h, w = mask.shape
    flat = (mask.T.reshape(-1) if order == "col" else mask.reshape(-1)).astype(bool)
    change = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    edges = np.concatenate([np.array([0]), change, np.array([flat.size])])
    counts = [int(x) for x in np.diff(edges)]
    if flat.size and flat[0]:
        counts = [0, *counts]
    return Rle(h, w, tuple(counts), order, left, top)


def bounds(rle: Rle) -> Box | None:
    """The tight box of a valid mask, in stored units, pixel edges included. From the runs alone: a mask of 30
    million pixels is three numbers here."""
    runs = np.asarray(rle.counts, dtype=np.int64)
    ends = np.cumsum(runs)
    start, end = ends[0::2][: len(runs) // 2], ends[1::2]
    on = end > start
    start, end = start[on], end[on] - 1
    if not len(start):
        return None
    line = rle.h if rle.order == "col" else rle.w
    l0, l1, p0, p1 = start // line, end // line, start % line, end % line
    over = bool((l1 > l0).any())  # a run that goes on in the next line touches both ends of it
    lo = 0 if over else int(p0.min())
    hi = line - 1 if over else int(p1.max())
    lines = (int(l0.min()), int(l1.max()))
    (x0, x1), (y0, y1) = (lines, (lo, hi)) if rle.order == "col" else ((lo, hi), lines)
    return Box((x0 + rle.left) * UNIT, (y0 + rle.top) * UNIT, (x1 + 1 + rle.left) * UNIT, (y1 + 1 + rle.top) * UNIT)


def to_picture(rle: Rle, width: int, height: int) -> tuple[Rle | None, bool]:
    """A CVAT mask as a COCO one: columns of the whole picture. The second value says that some of it lay outside."""
    if problem(rle) or width * height > MAX_MASK_PIXELS:
        return None, False
    m = to_array(rle)
    full = np.zeros((height, width), bool)
    x0, y0 = max(0, rle.left), max(0, rle.top)
    x1, y1 = min(width, rle.left + rle.w), min(height, rle.top + rle.h)
    if x1 <= x0 or y1 <= y0:
        return None, False
    part = m[y0 - rle.top : y1 - rle.top, x0 - rle.left : x1 - rle.left]
    full[y0:y1, x0:x1] = part
    if not part.any():
        return None, False
    return from_array(full), int(part.sum()) != int(m.sum())


def cropped(rle: Rle) -> Rle | None:
    """A COCO mask as a CVAT one: rows inside the rectangle it fills."""
    if problem(rle) or (b := bounds(rle)) is None:
        return None
    x0, y0, x1, y1 = (v // UNIT for v in b.as_list())
    return from_array(to_array(rle)[y0:y1, x0:x1], "row", x0, y0)


def fill(polys: tuple[tuple[int, ...], ...], width: int, height: int) -> Rle | None:
    """Polygons as one mask, in the part of the picture they cover."""
    b = polygon_bounds(polys)
    x0, y0 = max(0, b.x1 // UNIT), max(0, b.y1 // UNIT)
    x1, y1 = min(width, -(-b.x2 // UNIT)), min(height, -(-b.y2 // UNIT))
    if x1 <= x0 or y1 <= y0 or (x1 - x0) * (y1 - y0) > MAX_MASK_PIXELS:
        return None
    img = np.zeros((y1 - y0, x1 - x0), np.uint8)
    for p in polys:  # each on its own, so that where two overlap is inside as well
        pts = np.array([[round(p[i] / UNIT) - x0, round(p[i + 1] / UNIT) - y0] for i in range(0, len(p), 2)], np.int32)
        cv2.fillPoly(img, [pts], (1,))
    return from_array(img > 0, "row", x0, y0) if img.any() else None


def polygon_area2(poly: tuple[int, ...]) -> int:
    """Twice the signed area, exact, in square stored units."""
    xs, ys = poly[0::2], poly[1::2]
    n = len(xs)
    return sum(xs[i] * ys[(i + 1) % n] - xs[(i + 1) % n] * ys[i] for i in range(n))


def polygon_bounds(polys: tuple[tuple[int, ...], ...]) -> Box:
    xs = [v for p in polys for v in p[0::2]]
    ys = [v for p in polys for v in p[1::2]]
    return Box(min(xs), min(ys), max(xs), max(ys))


Point = tuple[int, int]
CHUNK = 500_000  # pairs of edges looked at together


def _sweep(poly: tuple[int, ...]) -> tuple[Array, Array, Array]:
    """(corners, edges by their left end, how many later edges begin before each one ends)"""
    pts = np.asarray(poly, dtype=np.int64).reshape(-1, 2)
    nxt = np.roll(pts, -1, axis=0)
    lo, hi = np.minimum(pts[:, 0], nxt[:, 0]), np.maximum(pts[:, 0], nxt[:, 0])
    order = np.argsort(lo, kind="stable")
    later = np.searchsorted(lo[order], hi[order], side="right") - np.arange(len(pts)) - 1
    return pts, order, later


def _side(o: Array, p: Array, q: Array) -> Array:
    r: Array = (p[:, 0] - o[:, 0]) * (q[:, 1] - o[:, 1]) - (p[:, 1] - o[:, 1]) * (q[:, 0] - o[:, 0])
    return r


class TooMuch(Exception):
    """There is more to look at than the budget allows. The caller says that it was not looked at."""


class Budget:
    """A number of steps, not of seconds: the same file is judged the same way on a busy machine."""

    def __init__(self, left: int, parent: Budget | None = None) -> None:
        self.left, self.parent = left, parent

    def take(self, n: int) -> None:
        """Nothing is taken when it does not fit, so that a small polygon after a huge one is still looked at."""
        chain = [self, *([self.parent] if self.parent is not None else [])]
        if any(b.left < n for b in chain):
            raise TooMuch
        for b in chain:
            b.left -= n


TOUCH_COST, MEET_COST = 25, 60  # in pairs of edges: these are looked at one by one
MAX_TOUCHES = 20_000  # corners on edges of one polygon
MAX_MEET = 40  # corners in one point


def self_crossing(poly: tuple[int, ...], budget: Budget | None = None) -> tuple[int, int] | None:
    """Two edges that cross, or None. Touching is allowed, going through is not: also when two edges meet exactly in
    a corner and the line goes on to the other side. Exact integers. Raises TooMuch."""
    pts, order, later = _sweep(poly)
    n = len(pts)
    budget = budget or Budget(n * n + 10_000_000)
    budget.take(int(later.sum()))
    a, b = pts, np.roll(pts, -1, axis=0)
    ylo, yhi = np.minimum(a[:, 1], b[:, 1]), np.maximum(a[:, 1], b[:, 1])
    on_edge: list[Array] = []  # rows of (edge, corner lying inside it)
    touches = 0
    upto = np.cumsum(later)
    start = 0
    while start < n:
        done = int(upto[start - 1]) if start else 0
        stop = max(start + 1, int(np.searchsorted(upto, done + CHUNK, side="right")))
        k = np.repeat(np.arange(start, stop), later[start:stop])
        first = np.repeat(upto[start:stop] - later[start:stop], later[start:stop])
        m = np.arange(len(k)) + done - first + k + 1
        i, j = order[k], order[m]
        gap = (i - j) % n
        keep = (gap != 1) & (gap != n - 1) & (ylo[i] <= yhi[j]) & (ylo[j] <= yhi[i])
        i, j = i[keep], j[keep]
        start = stop
        if not len(i):
            continue
        d1, d2 = _side(a[j], b[j], a[i]), _side(a[j], b[j], b[i])
        d3, d4 = _side(a[i], b[i], a[j]), _side(a[i], b[i], b[j])
        hit = np.flatnonzero((np.sign(d1) * np.sign(d2) < 0) & (np.sign(d3) * np.sign(d4) < 0))
        if len(hit):
            return min((min(int(i[h]), int(j[h])), max(int(i[h]), int(j[h]))) for h in hit[:1000])
        for flat, edge, corner in ((d1 == 0, j, i), (d3 == 0, i, j)):
            e, v = edge[flat], corner[flat]
            along = ((a[v] - a[e]) * (b[e] - a[e])).sum(axis=1)
            inside = (along > 0) & (along < ((b[e] - a[e]) ** 2).sum(axis=1))
            touches += int(inside.sum())
            budget.take(TOUCH_COST * int(inside.sum()))
            if touches > MAX_TOUCHES:
                raise TooMuch
            on_edge.append(np.stack([e[inside], v[inside]], axis=1))
    return _through_corner(pts, np.concatenate(on_edge).tolist() if on_edge else [], budget)


def _through_corner(pts: Array, on_edge: list[list[int]], budget: Budget) -> tuple[int, int] | None:
    """Corners that lie on one another: does the outline pass through itself there, or only touch?"""
    extra: dict[int, list[int]] = {}
    for edge, v in on_edge:
        extra.setdefault(edge, []).append(v)
    ring: list[tuple[Point, int]] = []  # the outline with those corners put into the edges they lie on
    for i, (x, y) in enumerate(pts.tolist()):
        if not ring or ring[-1][0] != (x, y):
            ring.append(((x, y), i))
        more = {(int(pts[v, 0]), int(pts[v, 1])) for v in extra.get(i, [])}
        for q in sorted(more, key=lambda q, x=x, y=y: (q[0] - x) ** 2 + (q[1] - y) ** 2):  # type: ignore[misc]
            ring.append((q, i))
    while len(ring) > 1 and ring[0][0] == ring[-1][0]:
        ring.pop()
    m = len(ring)
    where: dict[Point, list[int]] = {}
    for k, (p, _) in enumerate(ring):
        where.setdefault(p, []).append(k)
    budget.take(MEET_COST * sum(len(at) * (len(at) - 1) // 2 for at in where.values()))
    if max(map(len, where.values())) > MAX_MEET:
        raise TooMuch
    for p, at in where.items():
        for s, k in enumerate(at):
            for k2 in at[s + 1 :]:
                if abs(k - k2) in (1, m - 1):
                    continue
                rays = [ring[(k - 1) % m][0], ring[(k + 1) % m][0], ring[(k2 - 1) % m][0], ring[(k2 + 1) % m][0]]
                d = [(q[0] - p[0], q[1] - p[1]) for q in rays]
                if any(_same_way(d[x], d[y]) for x in range(4) for y in range(x + 1, 4)):
                    continue  # they run along each other
                if _before(d[0], d[1], d[2]) != _before(d[0], d[1], d[3]):
                    return min(ring[k][1], ring[k2][1]), max(ring[k][1], ring[k2][1])
    return None


def _same_way(u: Point, v: Point) -> bool:
    return u[0] * v[1] == u[1] * v[0] and u[0] * v[0] + u[1] * v[1] > 0


def _before(u: Point, v: Point, w: Point) -> bool:
    """Turning from u, is w met before v? Exact."""

    def half(p: Point) -> int:
        c, d = u[0] * p[1] - u[1] * p[0], u[0] * p[0] + u[1] * p[1]
        return 0 if c > 0 or (c == 0 and d > 0) else 1

    hv, hw = half(v), half(w)
    if hv != hw:
        return hw < hv
    return w[0] * v[1] - w[1] * v[0] > 0


MAX_POINTS = 5000


def _on_one_line(poly: tuple[int, ...]) -> bool:
    pts = np.asarray(poly, dtype=np.int64).reshape(-1, 2)
    d = pts - pts[0]
    far = d[int(np.argmax((d**2).sum(axis=1)))]
    return not (d[:, 0] * far[1] - d[:, 1] * far[0]).any()


def polygon_problem(poly: tuple[int, ...], budget: Budget | None = None) -> str:
    """Raises TooMuch when its edges are too many to be compared within the budget; everything else was looked at."""
    if len(poly) % 2:
        return f"a polygon has an odd number of coordinates ({len(poly)})"
    n = len(poly) // 2
    if n < 3:
        return f"a polygon has {n} point{'s' if n != 1 else ''}, three are needed"
    if n > MAX_POINTS:
        return f"a polygon has {n} points, more than {MAX_POINTS}"
    if len(set(zip(poly[0::2], poly[1::2], strict=True))) < 3:
        return "a polygon has fewer than three different points"
    if _on_one_line(poly):
        return "a polygon has no area"
    flat = "a polygon has no area" if polygon_area2(poly) == 0 else ""
    try:
        pair = self_crossing(poly, budget)
    except TooMuch:
        if flat:
            return flat
        raise
    return f"polygon edges {pair[0]} and {pair[1]} cross" if pair is not None else flat
