# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""How good the detectors are, on synthetic datasets whose faults are known.

    python -m trackcheck.evals                  # run the dev seeds, write evals/results/latest.json
    python -m trackcheck.evals --verify         # run again and compare with the committed file
    python -m trackcheck.evals --folder DIR     # score a folder of datasets somebody else made (HOLDOUT_FORMAT.md)

The generator and the detectors were written by the same person, so these numbers are circular: they say
the detectors find the faults their author thought of. See evals/HOLDOUT_FORMAT.md for the way out.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from trackcheck import baseline, careful, detect
from trackcheck.dataset import Dataset, load_folder
from trackcheck.model import KINDS, Finding, FormatError, track_id
from trackcheck.paths import HOME
from trackcheck.synth.faults import Truth
from trackcheck.synth.make import make
from trackcheck.synth.world import Hard

DEV_SEEDS = list(range(1, 41))
RESULTS = HOME / "evals" / "results" / "latest.json"
SLACK = 2  # frames of tolerance when a finding is matched to a fault
START_SLACK = 10  # an identity switch must be placed within this many frames
RELATED: dict[str, set[str]] = {
    "occlusion": {"track_gap", "missing_label", "teleport", "id_switch", "disagreement"},
    "leave_and_return": {"track_gap", "missing_label", "teleport", "id_switch", "disagreement", "box_outside"},
    "fast_real_motion": {"teleport", "id_switch", "track_gap"},
    "variable_frame_rate": {"missing_frame", "clock_offset"},
    "similar_side_by_side": {"id_switch", "duplicate"},
    "tool_exchange": {"id_switch", "duplicate", "track_gap"},
    "still_motion": {"clock_offset"},
    "periodic_motion": {"clock_offset"},
    "same_bench": {"leakage"},
}


def wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    """95% Wilson interval of k out of n, rounded to 4 places; None when there is nothing to measure."""
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, mid - half), 4), round(min(1.0, mid + half), 4)]


def matches(f: Finding, t: Truth) -> bool:
    if f.kind != t.kind:
        return False
    if t.kind == "leakage":
        return {f.clip, f.key} == {t.clip, t.other}
    if f.clip != t.clip or (t.annotator and f.annotator and f.annotator != t.annotator):
        return False
    if t.first >= 0 and (f.first > t.last + SLACK or f.last < t.first - SLACK):
        return False
    if t.kind == "id_switch" and abs(f.first - t.first) > START_SLACK:
        return False
    if t.tracks and f.tracks and t.annotator:
        # the object may be named by either annotator's track when two of them are compared
        who = {t.annotator, f.annotator, *(f.key.split("|")[:1] if f.kind == "disagreement" else [])}
        return bool({track_id(t.clip, w, s) for s in t.tracks for w in who} & set(f.tracks))
    return True


def _pair() -> list[int]:
    return [0, 0]


@dataclass(slots=True)
class Score:
    truth: Counter[str] = field(default_factory=Counter)
    found: Counter[str] = field(default_factory=Counter)  # faults found
    raised: Counter[str] = field(default_factory=Counter)  # findings
    right: Counter[str] = field(default_factory=Counter)  # findings that match a fault
    near: Counter[str] = field(default_factory=Counter)  # false alarms next to a fault of another kind
    by_conf: dict[str, list[int]] = field(default_factory=lambda: {"sure": [0, 0], "likely": [0, 0], "unsure": [0, 0]})
    missed: list[dict[str, Any]] = field(default_factory=list)
    false: list[dict[str, Any]] = field(default_factory=list)
    hard: dict[str, list[int]] = field(default_factory=lambda: defaultdict(_pair))  # type -> [cases, with a false alarm]
    frames: int = 0
    clean_datasets: int = 0
    clean_findings: int = 0

    def add(self, name: str, findings: list[Finding], truth: list[Truth], hard: list[Hard], frames: int, ds: Dataset) -> None:
        self.frames += frames
        taken: set[int] = set()
        wrong: list[Finding] = []
        for f in findings:
            self.raised[f.kind] += 1
            hit = next((i for i, t in enumerate(truth) if i not in taken and matches(f, t)), None)
            again = hit is None and any(matches(f, t) for t in truth)
            if hit is not None:
                taken.add(hit)
            ok = hit is not None or again
            self.by_conf[f.confidence][0 if ok else 1] += 1
            if ok:
                self.right[f.kind] += 1
            else:
                wrong.append(f)
                near = any(
                    f.clip in (t.clip, t.other) and (t.first < 0 or (f.first <= t.last + 12 and f.last >= t.first - 12)) for t in truth
                )
                self.near[f.kind] += near
                self.false.append({"dataset": name, "kind": f.kind, "clip": f.clip, "frames": [f.first, f.last], "message": f.message})
        for i, t in enumerate(truth):
            self.truth[t.kind] += 1
            if i in taken:
                self.found[t.kind] += 1
            else:
                self.missed.append({"dataset": name, "kind": t.kind, "clip": t.clip, "frames": [t.first, t.last], "note": t.note})
        for h in hard:
            case = self.hard[h.type]
            case[0] += 1
            case[1] += any(
                f.kind in RELATED.get(h.type, set())
                and (f.clip == h.clip or (h.type == "same_bench" and h.clip in (f.clip, f.key)))
                and (f.first < 0 or (f.first <= h.last + SLACK and f.last >= h.first - SLACK))
                and (not h.tracks or not f.tracks or _touch(f, h, ds))
                for f in wrong
            )
        if not truth:
            self.clean_datasets += 1
            self.clean_findings += len(findings)

    def merge(self, other: Score) -> None:
        """Add the counts of other datasets. In the order of the datasets, the result does not depend on who counted."""
        for mine, theirs in (
            (self.truth, other.truth),
            (self.found, other.found),
            (self.raised, other.raised),
            (self.right, other.right),
            (self.near, other.near),
        ):
            mine.update(theirs)
        for rows, more in ((self.by_conf, other.by_conf), (self.hard, other.hard)):
            for k, v in more.items():
                rows[k] = [x + y for x, y in zip(rows[k], v, strict=True)]
        self.missed += other.missed
        self.false += other.false
        self.frames += other.frames
        self.clean_datasets += other.clean_datasets
        self.clean_findings += other.clean_findings

    def table(self) -> dict[str, Any]:
        out = {}
        for k in KINDS:
            t, fo, ra, ri = self.truth[k], self.found[k], self.raised[k], self.right[k]
            out[k] = {
                "faults": t,
                "found": fo,
                "recall": round(fo / t, 4) if t else None,
                "recall_ci": wilson(fo, t),
                "findings": ra,
                "right": ri,
                "precision": round(ri / ra, 4) if ra else None,
                "precision_ci": wilson(ri, ra),
                "false_alarms": ra - ri,
                "false_near_other_fault": self.near[k],
            }
        t, fo, ra, ri = (sum(c.values()) for c in (self.truth, self.found, self.raised, self.right))
        total = {
            "faults": t,
            "found": fo,
            "recall": round(fo / t, 4) if t else None,
            "recall_ci": wilson(fo, t),
            "findings": ra,
            "right": ri,
            "precision": round(ri / ra, 4) if ra else None,
            "precision_ci": wilson(ri, ra),
            "false_alarms": ra - ri,
            "false_per_1000_frames": round((ra - ri) * 1000 / self.frames, 3) if self.frames else None,
        }
        return {
            "by_kind": out,
            "total": total,
            "hard_negatives": {k: {"cases": v[0], "with_false_alarm": v[1]} for k, v in sorted(self.hard.items())},
            "by_confidence": {k: {"right": v[0], "wrong": v[1]} for k, v in self.by_conf.items()},
            "clean": {"datasets": self.clean_datasets, "findings": self.clean_findings},
        }


def _touch(f: Finding, h: Hard, ds: Dataset) -> bool:
    ids = {track_id(h.clip, la.annotator, s) for la in ds.layers_of(h.clip) for s in h.tracks}
    return bool(ids & set(f.tracks))


def one_seed(seed: int) -> tuple[Score, Score, Score, float]:
    made = make(seed, clean=seed % 10 == 0)
    made.render()
    ds = made.dataset()
    frames = sum(len(c.frames) for c in ds.clips.values())
    ours, naive, fair = Score(), Score(), Score()
    t0 = time.perf_counter()
    rep = detect.run(ds)
    spent = time.perf_counter() - t0
    ours.add(made.name, rep.findings, made.truth, made.hard, frames, ds)
    naive.add(made.name, baseline.run(ds), made.truth, made.hard, frames, ds)
    fair.add(made.name, careful.run(ds), made.truth, made.hard, frames, ds)
    return ours, naive, fair, spent


def run_dev(seeds: list[int], jobs: int = 1) -> tuple[dict[str, Any], dict[str, Any]]:
    """(reproducible results, timing)."""
    ours, naive, fair = Score(), Score(), Score()
    spent = 0.0
    with ProcessPoolExecutor(jobs) as ex:
        for a, b, c, s in ex.map(one_seed, seeds) if jobs > 1 else map(one_seed, seeds):
            ours.merge(a)
            naive.merge(b)
            fair.merge(c)
            spent += s
    result = {
        "what": "synthetic dev set, rules only (no model was called)",
        "circular": "the generator and the detectors have one author; see evals/HOLDOUT_FORMAT.md",
        "seeds": [seeds[0], seeds[-1]],
        "datasets": len(seeds),
        "frames": ours.frames,
        "cost_usd": 0,
        "detectors": ours.table(),
        "naive": naive.table(),
        "careful": fair.table(),
        "missed": ours.missed,
        "false_alarms": ours.false,
    }
    timing = {"seconds": round(spent, 2), "frames": ours.frames, "seconds_per_1000_frames": round(spent * 1000 / ours.frames, 2)}
    return result, timing


def read_truth(path: Path) -> tuple[list[Truth], list[Hard]]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("format") != "trackcheck/truth/1":
        raise FormatError(str(path), ["format must be 'trackcheck/truth/1'"])
    if not isinstance(doc.get("faults"), list) or not all(isinstance(f, dict) for f in doc["faults"]):
        raise FormatError(str(path), ["'faults' must be a list of objects"])
    unknown = {str(f.get("kind")) for f in doc["faults"]} - set(KINDS)
    if unknown:
        raise FormatError(str(path), [f"unknown kind {sorted(unknown)}"])
    try:
        return [Truth(**f) for f in doc["faults"]], [
            Hard(**{k: v for k, v in h.items() if k != "note"}) for h in doc.get("hard_negatives", [])
        ]  # the format lets a situation have a note, as a fault has
    except TypeError as exc:
        raise FormatError(str(path), [f"a fault or a situation has a wrong field: {exc}"]) from exc


def check_files(folder: Path, manifest: Path) -> list[str]:
    """What differs from a list of file hashes (sha256sum's format) made when the folder was scored first."""
    want = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        want[line[66:]] = line[:64]  # "hash  path", or "hash *path" where the tool read in binary mode
    inside = {rel.removeprefix(f"{folder.name}/"): h for rel, h in want.items() if rel.startswith(f"{folder.name}/")}
    want = inside or want  # a list made one level up names this folder, and others that are not scored
    out = []
    have = {p.relative_to(folder).as_posix(): p for p in folder.rglob("*") if p.is_file()}
    for rel in sorted(set(want) | set(have)):
        if rel not in have:
            out.append(f"{rel}: missing")
        elif rel not in want:
            out.append(f"{rel}: not in the list")
        else:
            with have[rel].open("rb") as fh:
                if hashlib.file_digest(fh, "sha256").hexdigest() != want[rel]:
                    out.append(f"{rel}: changed")
    return out


def run_folder(folder: Path) -> dict[str, Any]:
    """Score every <name>/dataset + <name>/truth.json in a folder."""
    ours, naive, fair = Score(), Score(), Score()
    names, refused = [], []
    for sub in sorted(p for p in folder.iterdir() if (p / "truth.json").is_file()):
        truth, hard = read_truth(sub / "truth.json")
        try:
            ds = load_folder(sub / "dataset")
        except FormatError as exc:
            refused.append({"dataset": sub.name, "problems": exc.problems})
            for t in truth:  # a dataset that cannot be read counts as everything missed
                ours.truth[t.kind] += 1
                naive.truth[t.kind] += 1
                fair.truth[t.kind] += 1
                ours.missed.append({"dataset": sub.name, "kind": t.kind, "clip": t.clip, "frames": [t.first, t.last], "note": "refused"})
            continue
        frames = sum(len(c.frames) for c in ds.clips.values())
        ours.add(sub.name, detect.run(ds).findings, truth, hard, frames, ds)
        naive.add(sub.name, baseline.run(ds), truth, hard, frames, ds)
        fair.add(sub.name, careful.run(ds), truth, hard, frames, ds)
        names.append(sub.name)
    return {
        "what": "outside folder, rules only (no model was called)",
        "datasets": names,
        "refused": refused,
        "frames": ours.frames,
        "detectors": ours.table(),
        "naive": naive.table(),
        "careful": fair.table(),
        "missed": ours.missed,
        "false_alarms": ours.false,
    }


def show(table: dict[str, Any]) -> str:
    rows = [f"{'kind':15} {'recall':>16} {'precision':>18} {'false':>6}"]
    for k, r in [*table["by_kind"].items(), ("total", table["total"])]:
        rec = "-" if r["recall"] is None else f"{r['recall'] * 100:5.1f}% {r['found']}/{r['faults']}"
        pre = "-" if r["precision"] is None else f"{r['precision'] * 100:5.1f}% {r['right']}/{r['findings']}"
        rows.append(f"{k:15} {rec:>16} {pre:>18} {r['false_alarms']:>6}")
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="trackcheck.evals")
    ap.add_argument("--verify", action="store_true", help="compare with the committed results instead of writing")
    ap.add_argument("--folder", type=Path, help="score datasets with truth files in a folder")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1), help="processes; the result does not depend on it")
    ap.add_argument("--manifest", type=Path, help="with --folder: refuse to score unless every file has the hash listed here")
    ap.add_argument("--note", default="", help="with --folder: a sentence kept in the result, such as 'no longer blind'")
    ap.add_argument("--seeds", type=int, default=0, help="only the first N dev seeds (never written)")
    a = ap.parse_args(argv)
    if a.folder:
        if a.manifest and (problems := check_files(a.folder, a.manifest)):
            print("\n".join(problems[:20]))
            print(f"{len(problems)} files differ from {a.manifest}; nothing was scored")
            return 2
        res = run_folder(a.folder)
        if a.note:
            res["note"] = a.note
        print(show(res["detectors"]))
        print("\nnaive script\n" + show(res["naive"]))
        print("\ncareful script\n" + show(res["careful"]))
        if a.out:
            a.out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
        return 0
    res, timing = run_dev(DEV_SEEDS[: a.seeds] if a.seeds else DEV_SEEDS, a.jobs)
    print(show(res["detectors"]))
    print("\nnaive script\n" + show(res["naive"]))
    print("\ncareful script\n" + show(res["careful"]))
    print(f"\n{timing['seconds_per_1000_frames']} s per 1000 frames")
    if a.seeds:
        return 0
    if a.verify:
        want = json.loads(RESULTS.read_text(encoding="utf-8"))
        same = all(want.get(k) == json.loads(json.dumps(v)) for k, v in res.items())
        print("same as the committed results" if same else "DIFFERENT from the committed results")
        return 0 if same else 1
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
    (RESULTS.parent / "timing.json").write_text(json.dumps(timing, indent=1) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
