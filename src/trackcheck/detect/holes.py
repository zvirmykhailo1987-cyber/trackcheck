# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Holes: a track without boxes for a while, or frames in which nothing is labelled.

A hole is a fault only when the tool can be seen in it. Tools go behind things, leave and come back, and most
formats have no way to say so; a hole by itself says nothing. So the pictures are asked (see presence.py), and:

* every frame looked at shows the tool in plain view: a fault;
* the tool is gone, or partly hidden, or something else is there: an ordinary hole, no finding;
* the pictures cannot say (nothing to compare with): no finding; with no pictures at all, a short hole that nothing
  explains is reported as *unsure*.
"""

from __future__ import annotations

import itertools
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass

from trackcheck.detect.context import Context, centre_distance, curved, px, sample, set_box, touches_edge
from trackcheck.detect.presence import GONE, MUCH, SEEN
from trackcheck.model import Clip, Finding, Layer, Shape, Track, intersection, lerp_box

MAX_GAP_US = 4_000_000  # a longer absence is treated as a new appearance
BLIND_GAP = 4  # frames: the longest hole reported when there are no pictures
CLEAR = 0.8  # of the usual, for the second witness
BEND = 0.15  # of the box: below this the two guesses are one
BEND_US = 600_000  # a movement is not guessed further than this
HEAD_MIN = 3  # frames: the first and last few are labelled late and early by everyone
HABIT_LEAST, HABIT = 8, 8  # steps, and tenths of them that have to be alike, for a file labelled every few frames
MAX_SPANS = 60  # stretches without labels; a file with more labels every tenth frame on purpose
HEAD = 45  # frames at the start or end of a clip that are looked at
RANK = ("sure", "likely", "unsure")


@dataclass(slots=True)
class Verdict:
    conf: str  # '' = no finding
    notes: list[str]
    seen: int = 0
    gone: int = 0


def _holes(t: Track) -> list[tuple[Shape, Shape]]:
    """Neighbouring visible shapes that are not neighbouring frames."""
    vis = t.visible()
    return [(p, q) for p, q in itertools.pairwise(vis) if q.frame - p.frame > 1]


def judge(ctx: Context, clip: Clip, layer: Layer, t: Track, p: Shape, q: Shape, frames: list[int], said: bool) -> Verdict:
    """What the pictures say about one hole. `said`: the annotator marked the tool as outside the view."""
    name = f"{t.label} {t.src_id}"
    where = f"box at frame {p.frame} and again at {q.frame}, {px(centre_distance(p.box, q.box))} apart"
    left = touches_edge(p.box, clip) and touches_edge(q.box, clip)
    hidden = p.occluded or q.occluded
    eyes = ctx.eyes(clip.id)
    if eyes.frames is None:
        blocked = any(_covered(ctx, layer, t, f, p, q) for f in sample(frames, 5))
        if said or left or hidden or blocked or len(frames) > BLIND_GAP:
            return Verdict("", [])
        return Verdict("unsure", ["no pictures to look at, and nothing in the numbers explains the hole", where])
    w = ctx.witness(clip, layer)
    looks = sample(frames)
    boxes = [ctx.at(clip.id, p, q, f) for f in looks]
    vis = t.visible()
    before, after = [s for s in vis if s.frame <= p.frame], [s for s in vis if s.frame >= q.frame]
    times = ctx.times(clip.id)
    quick = times.get(q.frame, 0) - times.get(p.frame, 0) <= BEND_US
    bends = [curved(times, before[-3:], after[:3], f) if quick else None for f in looks]
    shares = []
    for i, (f, b, bend) in enumerate(zip(looks, boxes, bends, strict=True)):
        share = w.look(t, f, b).share
        if bend is not None and share is not None and not SEEN <= share <= MUCH and centre_distance(b, bend) > BEND * b.diag:
            other_way = w.look(t, f, bend).share  # not on the straight line: perhaps where its movement leads
            if other_way is not None and SEEN <= other_way <= MUCH:
                share, boxes[i] = other_way, bend
        shares.append(share)
    other = 0
    if any(s is None for s in shares) and not any(s is not None and s <= GONE for s in shares):
        second = w.beside(t, frames[0], frames[-1])
        for i, (f, b) in enumerate(zip(looks, boxes, strict=True)):
            if shares[i] is None and (c := second.share(f, b)) is not None:
                # a weaker witness: it has to be clear to count as seen, and what is in between counts as hidden
                shares[i], other = (1.0 if c >= CLEAR else min(c, 0.55)), other + 1
    known = [s for s in shares if s is not None]
    if not known and _unchanged(ctx, clip, p, q, looks):
        known = [1.0] * len(looks)
    seen = sum(SEEN <= s <= MUCH for s in known)
    gone = sum(s <= GONE or s > MUCH for s in known)
    if not known or len(known) * 2 < len(looks):
        return Verdict("", [], seen, gone)  # the pictures cannot tell, and a hole alone says nothing
    notes = [f"{name} is in plain view in {seen} of {len(known)} frames in which that could be told", where]
    lo, hi = min(known), max(known)
    span = f"{lo * 100:.0f}%" if round(lo * 100) == round(hi * 100) else f"{lo * 100:.0f}-{hi * 100:.0f}%"
    notes.append(f"its colours are there to {span} of the usual amount")
    if said:
        notes.append("the file says the tool is outside the view")
    if left:
        notes.append("both boxes touch the edge of the picture")
    if hidden:
        notes.append("marked as hidden next to the hole")
    if said and (hidden or left or other):
        return Verdict("", notes, seen, gone)  # what the file says is only contradicted by the plainest of pictures
    if seen == len(known):
        plain = lo >= 0.7 and not (said or left or hidden) and len(known) == len(looks) and other * 2 <= len(known)
        conf = "sure" if plain else "likely"
        return Verdict(conf, notes, seen, gone)
    if gone == 0 and seen * 5 >= len(known) * 4 and lo >= 0.5 and not (left or hidden or said):
        return Verdict("likely", notes, seen, gone)
    return Verdict("", notes, seen, gone)


def _covered(ctx: Context, layer: Layer, t: Track, f: int, p: Shape, q: Shape) -> bool:
    box = ctx.at(layer.clip, p, q, f)
    return any(u is not t and intersection(s.box, box) * 2 > box.area > 0 for u, s in ctx.by_frame(layer).get(f, []))


def _unchanged(ctx: Context, clip: Clip, p: Shape, q: Shape, looks: list[int]) -> bool:
    """A tool that stays where it is leaves no frame that shows the place without it. Then the question is simpler:
    did anything change there between the box before and the box after?"""
    if p.occluded or q.occluded or intersection(p.box, q.box) * 10 < 7 * max(p.box.area, q.box.area):
        return False
    eyes = ctx.eyes(clip.id)
    return all(eyes.same(p.frame, n, p.box) and eyes.same(q.frame, n, q.box) for n in looks)


def gaps(ctx: Context) -> list[Finding]:
    out: list[Finding] = []
    for clip, layer in ctx.layers():
        empty = _empty_spans(ctx, clip, layer)
        looked = empty
        if (every := _habit(ctx, clip, layer)) > 1:
            first, last = ctx.numbers(clip.id)[0], ctx.numbers(clip.id)[-1]
            looked = [s for s in empty if len(s) >= every or s[0] == first or s[-1] == last]
            note = "what is between is not taken for missing labels, and exchanged identities cannot be looked for"
            ctx.skipped.append(f"{clip.id} by {layer.annotator}: labelled every {every} frames; {note}")
        out += _missing_labels(ctx, clip, layer, looked)
        bare = {f for span in empty for f in span}
        for t in layer.tracks:
            outside = {s.frame for s in t.shapes if s.outside}
            for p, q in _holes(t):
                frames = [f for f in ctx.between(clip.id, p.frame, q.frame) if f not in bare]
                if not frames:
                    continue  # the frames do not exist, or nothing is labelled in them: other findings
                times = ctx.times(clip.id)
                if times.get(q.frame, 0) - times.get(p.frame, 0) > MAX_GAP_US:
                    continue
                if any(ctx.near({"id_switch"}, clip.id, layer.annotator, t.id, f, f, 1) for f in (frames[0], frames[-1])):
                    continue
                if not ctx.room(clip, layer):
                    ctx.unseen(clip, layer, "holes in tracks")
                    continue
                v = judge(ctx, clip, layer, t, p, q, frames, any(f in outside for f in frames))
                if ctx.meter.over:
                    ctx.unseen(clip, layer, "holes in tracks")
                    continue
                if not v.conf:
                    continue
                n = len(frames)
                out.append(
                    Finding(
                        "track_gap",
                        clip.id,
                        layer.annotator,
                        (t.id,),
                        frames[0],
                        frames[-1],
                        v.conf,
                        f"{t.label} {t.src_id} has no box in {n} frame{'s' if n > 1 else ''} and then goes on",
                        tuple(v.notes),
                        tuple(set_box(clip, layer.annotator, t, f, ctx.at(clip.id, p, q, f)) for f in frames),
                    )
                )
    return out


# ── frames without any label ────────────────────────────────────────────────────────────────────────


def _empty_spans(ctx: Context, clip: Clip, layer: Layer) -> list[list[int]]:
    """Runs of the clip's frames in which this annotator labelled nothing, heads and tails included."""
    used = ctx.by_frame(layer)
    if not used:
        return []
    spans: list[list[int]] = []
    prev = None
    for n in ctx.numbers(clip.id):
        if n in used:
            prev = None
            continue
        if prev is not None:
            spans[-1].append(n)
        else:
            spans.append([n])
        prev = n
    return spans


def _habit(ctx: Context, clip: Clip, layer: Layer) -> int:
    """Every how many frames this file is labelled, when it is labelled at regular steps; otherwise 1."""
    used = ctx.by_frame(layer)
    at = [i for i, n in enumerate(ctx.numbers(clip.id)) if n in used]
    steps = Counter(b - a for a, b in itertools.pairwise(at))
    if sum(steps.values()) < HABIT_LEAST:
        return 1
    every, n = steps.most_common(1)[0]
    return every if n * 10 >= HABIT * sum(steps.values()) else 1


def _missing_labels(ctx: Context, clip: Clip, layer: Layer, spans: list[list[int]]) -> list[Finding]:
    out: list[Finding] = []
    numbers = ctx.numbers(clip.id)
    if len(spans) > MAX_SPANS:
        why = "a file labelled every few frames is not checked for missing labels"
        ctx.skipped.append(f"{clip.id} by {layer.annotator}: {len(spans)} stretches without labels; {why}")
        return out
    ctx.room(clip, layer)
    seen = [(t, vis, [s.frame for s in vis]) for t in layer.tracks if (vis := t.visible())] if spans else []
    for span in spans:
        head, tail = span[0] == numbers[0], span[-1] == numbers[-1]
        if head and tail:
            continue
        if (head or tail) and not HEAD_MIN <= len(span) <= HEAD:
            continue  # a long unlabelled start or end is a choice, not an oversight
        ctx.meter.spend(3 * len(seen))
        if ctx.meter.over:
            ctx.unseen(clip, layer, "stretches without labels")
            continue
        members: list[tuple[Track, Shape, Shape, Verdict]] = []
        for t, vis, at in seen:
            i, j = bisect_left(at, span[0]), bisect_right(at, span[-1])
            if head:
                pair = _outward(vis[j : j + 5], span[0], -1)
            elif tail:
                pair = _outward(vis[max(0, i - 5) : i][::-1], span[-1], 1)
            else:
                pair = (vis[i - 1], vis[j]) if i and j < len(vis) else None
            if pair is None:
                continue
            p, q = pair
            if not (head or tail) and len(ctx.between(clip.id, p.frame, q.frame)) > 3 * len(span) + 30:
                continue
            if ctx.meter.over:
                break
            ctx.meter.spend(len(t.shapes) / 10)
            said = any(s.outside and span[0] <= s.frame <= span[-1] for s in t.shapes)
            members.append((t, p, q, judge(ctx, clip, layer, t, p, q, span, said and not (head or tail))))
        if ctx.meter.over:
            ctx.unseen(clip, layer, "stretches without labels")
            continue
        told = [m for m in members if m[3].conf]
        if not told or ((head or tail) and (len(told) < 2 or any(m[3].gone and m not in told for m in members))):
            continue
        best = min((m[3].conf for m in told), key=RANK.index)
        if head or tail:
            best = "likely" if best == "sure" else best
        said_frames = f"frame {span[0]}" if len(span) == 1 else f"frames {span[0]}-{span[-1]}"
        side = "after them" if head else "before them" if tail else "before and after"
        n = len(told)
        out.append(
            Finding(
                "missing_label",
                clip.id,
                layer.annotator,
                tuple(m[0].id for m in told),
                span[0],
                span[-1],
                best,
                f"no labels at all in {said_frames}, {n} tool{'s are' if n > 1 else ' is'} labelled {side} and can be seen",
                tuple(f"{m[0].label} {m[0].src_id}: {m[3].notes[0]}" for m in told),
                tuple(set_box(clip, layer.annotator, m[0], f, ctx.at(clip.id, m[1], m[2], f)) for m in told for f in span)
                if not (head or tail)
                else (),
            )
        )
    return out


def _outward(shapes: list[Shape], end: int, way: int) -> tuple[Shape, Shape] | None:
    """A straight continuation of a track to the end of the clip: the known shape nearest to the span and a
    made-up one at its far end, going on as the track does. `shapes` starts at the known end."""
    if len(shapes) < 4 or shapes[0].frame * way > end * way:
        return None
    a, b = shapes[0], shapes[min(4, len(shapes) - 1)]
    steps = abs(a.frame - b.frame) or 1
    far = min(abs(end - a.frame), 8)  # a guess is only a guess for a few frames
    guess = lerp_box(b.box, a.box, steps + far, steps)
    made = Shape(a.frame + (end - a.frame), guess, occluded=a.occluded)
    return (made, a) if way < 0 else (a, made)
