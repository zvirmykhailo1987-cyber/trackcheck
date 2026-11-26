# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Faults visible in how a track moves: duplicates, identity switches, gaps, jumps.

The hard part is not finding oddities, it is leaving alone the ones that are real: a tool behind a cover,
a tool that left and came back, a real dash, a late frame. The numbers propose, the pictures decide.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from trackcheck.detect.context import MAX_PER_CHECK, Context, centre_distance, px, touches_edge
from trackcheck.model import Box, Clip, Finding, Layer, Shape, Track, iou, overlaps

PRESENT = 640  # a tool is seen at a place when its picture matches at least this well
DUPLICATE_IOU = 0.85
MAX_RENAME_GAP = 6  # frames
MAX_TRACKS = 400  # with four boxes or more, in one layer


# ── duplicates ──────────────────────────────────────────────────────────────────────────────────────


def duplicates(ctx: Context) -> list[Finding]:
    out = []
    for clip, layer in ctx.layers():
        for t in layer.tracks:
            seen: dict[int, int] = {}
            for s in t.shapes:
                if not s.outside:
                    seen[s.frame] = seen.get(s.frame, 0) + 1
            for frame, n in sorted(seen.items()):
                if n > 1:
                    same = [s for s in t.shapes if s.frame == frame and not s.outside]
                    exact = all(s.box == same[0].box for s in same)
                    op = {"op": "delete_extra", "clip": clip.id, "annotator": layer.annotator, "track": t.id, "frame": frame}
                    out.append(
                        Finding(
                            "duplicate",
                            clip.id,
                            layer.annotator,
                            (t.id,),
                            frame,
                            frame,
                            "sure",
                            f"{t.label} {t.src_id} has {n} records in frame {frame}" + (", identical" if exact else ", different boxes"),
                            tuple(s.src or f"record {i}" for i, s in enumerate(same)),
                            (op,),
                        )
                    )
        if ctx.crowded(layer):
            continue
        by_id = {t.id: t for t in layer.tracks}
        long = {t.id: len(t.visible()) for t in layer.tracks}
        listed = 0
        for (ida, idb), (hits, worst) in _close(ctx, layer).items():
            a, b = by_id[ida], by_id[idb]
            if len(hits) < 3:
                continue
            shorter = min(long[ida], long[idb])
            if len(hits) < 0.6 * shorter and _longest(hits) < 8:
                continue
            small = b if long[idb] <= long[ida] else a
            listed += 1
            if listed > MAX_PER_CHECK:
                hits = hits[:1]  # it is counted and not listed; no need to write out what would be changed
            fix = [{"op": "delete_shape", "clip": clip.id, "annotator": layer.annotator, "track": small.id, "frame": f} for f in hits]
            out.append(
                Finding(
                    "duplicate",
                    clip.id,
                    layer.annotator,
                    (a.id, b.id),
                    hits[0],
                    hits[-1],
                    "sure" if a.label == b.label and worst >= 0.9 else "likely",
                    f"{a.label} {a.src_id} and {b.label} {b.src_id} cover the same object in {len(hits)} frames",
                    (f"overlap at least {worst:.2f} in {len(hits)} frames", f"track {small.src_id} is the shorter one"),
                    tuple(fix),
                )
            )
    return out


def _close(ctx: Context, layer: Layer) -> dict[tuple[str, str], tuple[list[int], float]]:
    """Pairs of tracks, the frames in which their boxes nearly coincide, and the smallest overlap there. Called only
    for layers that are not crowded."""
    rank = {t.id: i for i, t in enumerate(layer.tracks)}
    out: dict[tuple[str, str], tuple[list[int], float]] = {}
    for f, rows in sorted(ctx.by_frame(layer).items()):
        ids = [t.id for t, _ in rows]
        at = [s.box for _, s in rows]
        _, share = overlaps(at, at)
        for i, j in np.argwhere(np.triu(share >= DUPLICATE_IOU, 1)).tolist():
            pair = (ids[i], ids[j]) if rank[ids[i]] < rank[ids[j]] else (ids[j], ids[i])
            frames, worst = out.get(pair, ([], 2.0))
            frames.append(f)
            out[pair] = frames, min(worst, float(share[i, j]))
    return dict(sorted(out.items(), key=lambda kv: (rank[kv[0][0]], rank[kv[0][1]])))


@dataclass(slots=True)
class Path:
    """One track, with the frames in which it is not where it was going."""

    track: Track
    at: dict[int, Shape]
    jumps: set[int]


def _paths(layer: Layer) -> list[Path]:
    out = []
    for t in layer.tracks:
        at = {s.frame: s for s in t.visible()}
        if len(at) >= 4:
            # two tracks that exchange places jump by 0.3 of their size together, so one of them by 0.15 of its own
            jumps = {f for f, s in at.items() if (p := _predict(at, f)) is not None and centre_distance(s.box, p) >= 0.149 * s.box.diag}
            out.append(Path(t, at, jumps))
    return out


def _meet(ctx: Context, layer: Layer, paths: list[Path]) -> set[tuple[str, str]]:
    """Pairs of these tracks whose boxes ever overlap."""
    among = {p.track.id: i for i, p in enumerate(paths)}
    met = np.zeros((len(paths), len(paths)), bool)
    for rows in ctx.by_frame(layer).values():
        rows = [r for r in rows if r[0].id in among]
        ctx.meter.spend(20 + len(rows) ** 2 / 10)
        if ctx.meter.over:
            break  # the pairs are then said not to have been looked at
        if len(rows) > 1:
            at = [s.box for _, s in rows]
            where = np.array([among[t.id] for t, _ in rows])
            met[np.ix_(where, where)] |= overlaps(at, at)[0] > 0
    return {(paths[i].track.id, paths[j].track.id) for i, j in np.argwhere(met).tolist() if i != j}


def _longest(frames: list[int]) -> int:
    best = run = 0
    prev = None
    for f in sorted(frames):
        run = run + 1 if prev is not None and f == prev + 1 else 1
        best, prev = max(best, run), f
    return best


# ── identity ────────────────────────────────────────────────────────────────────────────────────────


def _predict(fs: dict[int, Shape], f: int, back: int = 3) -> Box | None:
    """Where a track should be at frame f, going on as it did over the last frames."""
    p, q = fs.get(f - 1), fs.get(f - 1 - back)
    if p is None:
        return None
    if q is None:
        return p.box
    dx, dy = (p.box.cx2 - q.box.cx2) // (2 * back), (p.box.cy2 - q.box.cy2) // (2 * back)
    return p.box.moved(dx, dy)


def id_switches(ctx: Context) -> list[Finding]:
    out = []
    for clip, layer in ctx.layers():
        paths = _paths(layer)
        if len(paths) > MAX_TRACKS:
            ctx.skipped.append(f"{clip.id} by {layer.annotator}: more than {MAX_TRACKS} tracks, so identities are not compared")
            continue
        ctx.room(clip, layer)
        meet = _meet(ctx, layer, paths)
        for i, a in enumerate(paths):
            for b in paths[i + 1 :]:
                if ctx.meter.over:
                    ctx.unseen(clip, layer, "pairs of tracks for exchanged identities")
                    continue
                if a.jumps or b.jumps or (a.track.id, b.track.id) in meet:
                    out += _swaps(ctx, clip, layer, a, b, (a.track.id, b.track.id) in meet)
        out += _renamed(ctx, clip, layer)
    return out


def _swaps(ctx: Context, clip: Clip, layer: Layer, pa_: Path, pb_: Path, meet: bool) -> list[Finding]:
    a, b, fa, fb = pa_.track, pb_.track, pa_.at, pb_.at
    both = sorted(set(fa) & set(fb))
    ctx.meter.spend((len(fa) + len(fb)) / 8 + len(both) / 4)
    if len(both) < 4:
        return []
    cuts: list[tuple[int, str, list[str]]] = []
    for f in sorted((pa_.jumps | pb_.jumps) & set(both)):
        pa, pb = _predict(fa, f), _predict(fb, f)
        if pa is None or pb is None:
            continue
        keep = centre_distance(fa[f].box, pa) + centre_distance(fb[f].box, pb)
        swap = centre_distance(fa[f].box, pb) + centre_distance(fb[f].box, pa)
        size = (fa[f].box.diag + fb[f].box.diag) / 2
        if keep < 0.3 * size or swap > 0.45 * keep:
            continue
        verdict, notes = _looks_swapped(ctx, clip, fa, fb, f - 1, f)
        if verdict == "no":
            continue
        conf = "sure" if verdict == "yes" and swap < 0.25 * keep else "likely" if verdict == "yes" or swap < 0.2 * keep else "unsure"
        jump = f"frame {f}: the boxes fit the other track ({px(swap)} off) better than their own ({px(keep)} off)"
        cuts.append((f, conf, [jump, *notes]))
    out = []
    while cuts:
        f, conf, notes = cuts.pop(0)
        # a second cut soon after is the switch back
        end = max(both)
        if cuts:
            end = cuts[0][0] - 1
            notes = [*notes, cuts[0][2][0]]
            cuts.pop(0)
        out.append(_switch(clip, layer, a, b, f, end, conf, notes))
    if not out and meet:
        out += _crossings(ctx, clip, layer, a, b, fa, fb, both)
    return out


def _switch(clip: Clip, layer: Layer, a: Track, b: Track, first: int, last: int, conf: str, notes: list[str]) -> Finding:
    op = {"op": "swap", "clip": clip.id, "annotator": layer.annotator, "a": a.id, "b": b.id, "first": first, "last": last}
    return Finding(
        "id_switch",
        clip.id,
        layer.annotator,
        (a.id, b.id),
        first,
        last,
        conf,
        f"{a.label} {a.src_id} and {b.label} {b.src_id} exchange identities from frame {first}",
        tuple(notes),
        (op,),
    )


def _looks_swapped(ctx: Context, clip: Clip, fa: dict[int, Shape], fb: dict[int, Shape], p: int, f: int) -> tuple[str, list[str]]:
    """Do the pictures agree that A's box at f shows what B's box showed at p? yes | no | unknown"""
    eyes = ctx.eyes(clip.id)
    aa, bb = eyes.match([(p, fa[p].box)], f, fa[f].box, 6), eyes.match([(p, fb[p].box)], f, fb[f].box, 6)
    ab, ba = eyes.match([(p, fa[p].box)], f, fb[f].box, 6), eyes.match([(p, fb[p].box)], f, fa[f].box, 6)
    if aa is None or bb is None or ab is None or ba is None:
        return "unknown", ["no pictures to compare"]
    keep, swap = (aa + bb) // 2, (ab + ba) // 2
    note = f"pictures: {max(0, swap) / 10:.0f}% alike when exchanged, {max(0, keep) / 10:.0f}% when kept"
    if swap >= keep + 60:
        return "yes", [note]
    if keep >= swap + 60:
        return "no", [note]
    return "unknown", [note]


def _crossings(
    ctx: Context, clip: Clip, layer: Layer, a: Track, b: Track, fa: dict[int, Shape], fb: dict[int, Shape], both: list[int]
) -> list[Finding]:
    """Two tracks that pass over each other can exchange ids without any jump. Compare their colours just
    before and just after the crossing."""
    eyes = ctx.eyes(clip.id)
    if eyes.frames is None:
        return []
    ctx.meter.spend(4 * len(both))
    out = []
    i = 0
    while i < len(both):
        if iou(fa[both[i]].box, fb[both[i]].box) == 0:
            i += 1
            continue
        j = i
        while j + 1 < len(both) and iou(fa[both[j + 1]].box, fb[both[j + 1]].box) > 0:
            j += 1
        before, after = both[max(0, i - 3) : i], both[j + 1 : j + 4]
        if len(before) == 3 and len(after) == 3 and both[j] - both[i] < 60:
            if ctx.meter.over:
                break  # said where the layer is gone through
            w = ctx.witness(clip, layer)
            pairs = [(t.id, fs) for t, fs in ((a, fa), (b, fb))]
            sides = [[w.colours(tid, f, fs[f].box) for f in span] for span in (before, after) for tid, fs in pairs]
            if all(h is not None for side in sides for h in side):
                a0, b0, a1, b1 = (np.mean([h for h in side if h is not None], axis=0) for side in sides)
                keep = eyes.distance(a0, a1) + eyes.distance(b0, b1)
                swap = eyes.distance(a0, b1) + eyes.distance(b0, a1)
                apart = eyes.distance(a0, b0)
                if swap * 10 < keep * 7 and keep - swap > 60 and apart > 50:
                    notes = [
                        f"the boxes overlap in frames {both[i]}-{both[j]}",
                        f"colours before and after differ by {keep / 20:.0f}% when the ids are kept and {swap / 20:.0f}% when exchanged",
                    ]
                    out.append(_switch(clip, layer, a, b, (both[i] + both[j]) // 2, both[-1], "likely", notes))
        i = j + 1
    return out


def _renamed(ctx: Context, clip: Clip, layer: Layer) -> list[Finding]:
    """One object that goes on under a new id."""
    out = []
    ends = [(t, vis) for t in layer.tracks if len(vis := t.visible()) >= 4]
    starts: dict[int, list[tuple[Track, list[Shape]]]] = {}
    for t, vis in ends:
        starts.setdefault(vis[0].frame, []).append((t, vis))
    for a, va in ends:
        last = va[-1]
        if ctx.meter.over:
            ctx.unseen(clip, layer, "tracks that may go on under another id")
            continue
        for b, vb in [x for k in range(1, MAX_RENAME_GAP + 1) for x in starts.get(last.frame + k, [])]:
            first = vb[0]
            if b is a or not 1 <= first.frame - last.frame <= MAX_RENAME_GAP:
                continue
            ctx.meter.spend(len(va) / 10)
            guess = _predict({s.frame: s for s in va}, last.frame + 1) or last.box
            off = centre_distance(guess, first.box)
            drifted = a.label not in ctx.ds.schema or b.label not in ctx.ds.schema  # a misspelt label is not another tool
            if off > 0.5 * last.box.diag or (a.label != b.label and not drifted):
                continue
            score = ctx.eyes(clip.id).match([(last.frame, last.box)], first.frame, first.box, 6)
            if score is not None and score < PRESENT:
                continue
            if (
                touches_edge(last.box, clip)
                and touches_edge(first.box, clip)
                and (score is None or score < 800 or off > 0.2 * last.box.diag)
            ):
                continue  # one tool left and another came in
            notes = [
                f"track {a.src_id} ends at frame {last.frame}, track {b.src_id} starts at {first.frame}, {px(off)} from where it should be",
                "no pictures to compare" if score is None else f"pictures: {score / 10:.0f}% alike",
            ]
            op = {"op": "join", "clip": clip.id, "annotator": layer.annotator, "into": a.id, "from": b.id}
            fix = (op,) if a.label == b.label else ()
            out.append(
                Finding(
                    "id_switch",
                    clip.id,
                    layer.annotator,
                    (a.id, b.id),
                    first.frame,
                    first.frame,
                    "unsure" if score is None else "sure" if score >= 800 else "likely",
                    f"{a.label} {a.src_id} goes on as {b.src_id} from frame {first.frame}",
                    tuple(notes),
                    fix,
                )
            )
    return out
