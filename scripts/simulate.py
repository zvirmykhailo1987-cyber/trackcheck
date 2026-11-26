# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""A month of use: twenty working days, a delivery of two clips a day with a realistic share of faults, two
reviewers who make mistakes and sometimes decide about the same finding at once, a steward who publishes every
evening, and two evenings on which the process is killed while publishing.

The outcome is not measured with the detectors but against the drawn world itself: in how many (tool, frame)
places the annotation has a box of the right track in the right place, before and after the review.

    python scripts/simulate.py            # writes docs/simulation.json
    python scripts/simulate.py --check    # runs again and compares (timings excluded)
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trackcheck import assist, baseline
from trackcheck.evals import matches
from trackcheck.model import Layer, iou, track_id
from trackcheck.store import Conflict, Store
from trackcheck.synth.annotate import seen
from trackcheck.synth.make import Made, make

DAYS = 20
KILLED = (6, 14)
SECONDS_PER_FINDING = 45  # an assumption, stated wherever it is used
RIGHT_WHEN_REAL = 0.96  # a reviewer confirms a real fault
RIGHT_WHEN_FALSE = 0.92  # a reviewer recognises a false alarm
OUT = ROOT / "docs" / "simulation.json"

CRASH = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[2])
from trackcheck.store import Store
st = Store(Path(sys.argv[1]))
st.publish(st.head().id, 'sam', 'steward', 'evening')
"""


def agreement_with_world(made: Made, layers: dict[tuple[str, str], Layer]) -> Counter[str]:
    """Every place where a tool is in plain view: is there a box of its own track over it?"""
    out: Counter[str] = Counter()
    for (clip, who), layer in layers.items():
        world = made.worlds[clip]
        by = {t.id: {s.frame: s.box for s in t.visible()} for t in layer.tracks}
        own = {track_id(clip, who, str(tool.track)): tool.track for tool in world.tools}
        for tool in world.tools:
            boxes = by.get(track_id(clip, who, str(tool.track)), {})
            for n, _ in world.frames:
                v = world.views[n].get(tool.track)
                if v is None or not seen(v, False) or v.visible < 0.6 * v.inside:
                    continue  # hidden or leaving: annotators may differ
                out["places"] += 1
                b = boxes.get(n)
                out["right" if b is not None and iou(b, v.box) >= 0.5 else "no_box" if b is None else "wrong_box"] += 1
        out["boxes_of_nobody"] += sum(len(b) for t, b in by.items() if t not in own)
    return out


def review(made: Made, st: Store, rng: random.Random, tally: Counter[str]) -> None:
    head = st.head()
    if head is None:
        return
    ds = st.load(head.id)
    for f in st.findings(head.id):
        real = any(matches(f, t) for t in made.truth)
        sees = rng.random() < (RIGHT_WHEN_REAL if real else RIGHT_WHEN_FALSE)
        fault = real == sees
        who, other = rng.sample(["rita", "rob"], 2)
        options = assist.propose(ds, f)
        tally["findings"] += 1
        tally["real" if real else "false_alarm"] += 1
        tally["judged_wrongly"] += not sees
        first: int
        if fault:
            ops = options[0].ops if options else []
            first = st.decide(head.id, f.id, "accept", "the pictures show it", who, "reviewer", ops).seq
            tally["accepted" if ops else "known_issues"] += 1
        else:
            first = st.decide(head.id, f.id, "reject", "an ordinary situation", who, "reviewer").seq
            tally["rejected"] += 1
        if rng.random() < 0.05:  # the other reviewer had the page open
            try:
                st.decide(head.id, f.id, "reject", "decided from an old page", other, "reviewer", seen=0)
                tally["LOST_UPDATE"] += 1
            except Conflict:
                tally["conflicts_stopped"] += 1
        if rng.random() < 0.03:
            st.decide(head.id, f.id, "undo", "pressed the wrong button", who, "reviewer", seen=first)
            tally["undone"] += 1
            last = st.decisions(f.id)[-1].seq
            if fault:
                st.decide(head.id, f.id, "accept", "again, now right", who, "reviewer", options[0].ops if options else [], seen=last)
            else:
                st.decide(head.id, f.id, "reject", "again, now right", who, "reviewer", seen=last)


def run() -> dict[str, Any]:
    rng = random.Random("month")
    tally: Counter[str] = Counter()
    kinds: Counter[str] = Counter()
    before: Counter[str] = Counter()
    after: Counter[str] = Counter()
    habits: Counter[str] = Counter()  # the same people before any fault was injected: late starts, interpolation
    naive = frames = published = killed = 0
    days = []
    problems: list[str] = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        for day in range(1, DAYS + 1):
            made = make(5000 + day, n_frames=100, clips=2, rate=0.22)
            root = Path(tmp) / f"d{day}"
            made.write(root)
            ticks = itertools.count(1_796_000_000_000_000 + day * 86_400_000_000, 1_000_000)
            st = Store(root / "store", clock=lambda t=ticks: next(t))
            v1 = st.import_folder(root / "dataset", "sam", f"delivery {day}")
            found = st.findings(v1.id)
            kinds.update(t.kind for t in made.truth)
            naive += len(baseline.run(made.dataset()))
            frames += sum(len(w.frames) for w in made.worlds.values())
            review(made, st, rng, tally)
            vid = v1.id
            if st.pending():
                if day in KILLED:
                    st.close()
                    env = {**os.environ, "TRACKCHECK_CRASH": "before_commit" if day == KILLED[0] else "after_objects"}
                    died = subprocess.run([sys.executable, "-c", CRASH, str(root / "store"), str(ROOT / "src")], env=env, check=False)
                    killed += died.returncode == 42
                    st = Store(root / "store", clock=lambda t=ticks: next(t))
                    if len(st.versions()) != 1 or st.verify():
                        problems.append(f"day {day}: the store is not whole after the kill")
                v2, blocked = st.publish(v1.id, "sam", "steward", "evening")
                tally["blocked"] += len(blocked)
                published += 1
                vid = v2.id
            for v in st.versions():
                if not st.rebuild(v.id)["same"]:
                    problems.append(f"day {day}: version {v.id[:12]} does not rebuild")
            problems += [f"day {day}: {p}" for p in st.verify()]
            habits += agreement_with_world(made, made.unfaulted)
            before += agreement_with_world(made, st.load(v1.id).layers)
            after += agreement_with_world(made, st.load(vid).layers)
            days.append({"day": day, "faults": len(made.truth), "findings": len(found), "findings_next_morning": len(st.findings(vid))})
            st.close()
            print(days[-1], flush=True)
    right = [round(c["right"] / c["places"], 4) for c in (before, after, habits)]
    wrong = [c["places"] - c["right"] + c["boxes_of_nobody"] for c in (before, after, habits)]
    hours = round(tally["findings"] * SECONDS_PER_FINDING / 3600, 1)
    return {
        "what": "synthetic month, rules only, simulated people; see the docstring of scripts/simulate.py",
        "assumptions": {
            "seconds_per_finding": SECONDS_PER_FINDING,
            "reviewer_right_when_real": RIGHT_WHEN_REAL,
            "reviewer_right_when_false": RIGHT_WHEN_FALSE,
        },
        "summary": (
            f"{DAYS} working days, {frames} frames, {sum(kinds.values())} injected faults: {tally['findings']} findings to review "
            f"({tally['false_alarm']} false alarms, about {hours} h at an assumed {SECONDS_PER_FINDING} s each), {published} versions. "
            f"Places where the annotation is wrong against the drawn world: {wrong[0]} before the review, {wrong[1]} after it, "
            f"{wrong[2]} in the same work before any fault was injected."
        ),
        "frames": frames,
        "faults": dict(sorted(kinds.items())),
        "tally": dict(sorted(tally.items())),
        "findings_a_naive_script_would_queue": naive,
        "review_hours_at_assumed_speed": hours,
        "versions_published": published,
        "killed_while_publishing": killed,
        "problems": problems,
        "world_before": dict(sorted(before.items())),
        "world_after": dict(sorted(after.items())),
        "world_without_faults": dict(sorted(habits.items())),
        "right_share_before_after_without_faults": right,
        "wrong_places_before_after_without_faults": wrong,
        "days": days,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    res = json.loads(json.dumps(run()))
    print(res["summary"])
    if a.check:
        same = json.loads(OUT.read_text(encoding="utf-8")) == res
        print("same as docs/simulation.json" if same else "DIFFERENT from docs/simulation.json")
        return 0 if same else 1
    OUT.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
    return 1 if res["problems"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
