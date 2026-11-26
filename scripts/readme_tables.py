# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Write the numbers of the README from the result files, so that no number is typed by hand.

python scripts/readme_tables.py            # rewrites the blocks between the markers
python scripts/readme_tables.py --check    # fails when the README does not match the files
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
NAMES = {
    "missing_frame": "Missing frame", "missing_label": "Missing labels", "track_gap": "Track gap", "id_switch": "ID switch",
    "teleport": "Teleport", "duplicate": "Duplicate record", "box_outside": "Box outside the frame", "invalid_mask": "Invalid mask",
    "schema_drift": "Label schema drift", "clock_offset": "Clock offset", "disagreement": "Annotators disagree", "leakage": "Split leakage",
}  # fmt: skip


def load(rel: str) -> Any:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def pct(x: float | None) -> str:
    return "—" if x is None else f"{x * 100:.1f}%"


def cell(k: int, n: int, ci: list[float] | None) -> str:
    return "—" if not n or ci is None else f"{k}/{n} ({ci[0] * 100:.0f}–{ci[1] * 100:.0f}%)"


def results() -> str:
    r = load("evals/results/latest.json")
    d, n, c = r["detectors"], r["naive"], r["careful"]
    t, nt, ct = d["total"], n["total"], c["total"]
    rows = [
        f"{r['datasets']} generated datasets (seeds {r['seeds'][0]}–{r['seeds'][1]}), {r['frames']} frames, {t['faults']} injected faults. "
        f"Source: [`evals/results/latest.json`](evals/results/latest.json).",
        "",
        "| | trackcheck | simple script | careful script |",
        "|---|---|---|---|",
        f"| faults found | **{t['found']} of {t['faults']}** ({pct(t['recall'])}, CI {pct(t['recall_ci'][0])}–{pct(t['recall_ci'][1])}) | {nt['found']} ({pct(nt['recall'])}) | {ct['found']} ({pct(ct['recall'])}) |",
        f"| findings that are right (several may point at one fault) | **{t['right']} of {t['findings']}** ({pct(t['precision'])}, CI {pct(t['precision_ci'][0])}–{pct(t['precision_ci'][1])}) | {nt['right']} of {nt['findings']} ({pct(nt['precision'])}) | {ct['right']} of {ct['findings']} ({pct(ct['precision'])}) |",
        f"| false alarms | **{t['false_alarms']}** ({t['false_per_1000_frames']} per 1 000 frames) | {nt['false_alarms']} ({nt['false_per_1000_frames']}) | {ct['false_alarms']} ({ct['false_per_1000_frames']}) |",
        f"| findings in the {d['clean']['datasets']} datasets without faults | {d['clean']['findings']} | {n['clean']['findings']} | {c['clean']['findings']} |",
        "",
        "| Kind | found / faults (95% CI) | right / findings (95% CI) | false | simple script: found, false | careful script: found, false |",
        "|---|---|---|---|---|---|",
    ]
    for k, name in NAMES.items():
        a, b, e = d["by_kind"][k], n["by_kind"][k], c["by_kind"][k]
        rows.append(
            f"| {name} | {cell(a['found'], a['faults'], a['recall_ci'])} | {cell(a['right'], a['findings'], a['precision_ci'])} "
            f"| {a['false_alarms']} | {b['found']}, {b['false_alarms']} | {e['found']}, {e['false_alarms']} |"
        )
    rows += [
        "",
        "Situations that only look like faults, and how many of them drew a false alarm of a related kind:",
        "",
        "| Situation | cases | trackcheck | simple script | careful script |",
        "|---|---|---|---|---|",
    ]
    for k, v in d["hard_negatives"].items():
        rows.append(
            f"| {k.replace('_', ' ')} | {v['cases']} | {v['with_false_alarm']} | {n['hard_negatives'][k]['with_false_alarm']} | {c['hard_negatives'][k]['with_false_alarm']} |"
        )
    sure = d["by_confidence"]
    rows += ["", "By confidence: " + ", ".join(f"*{k}* right {v['right']} of {v['right'] + v['wrong']}" for k, v in sure.items()) + "."]
    tm = load("evals/results/timing.json")
    rows += [
        f"This run took {tm['seconds_per_1000_frames']} s per 1 000 frames, on a laptop under other load ([`timing.json`](evals/results/timing.json)); "
        "see *Speed* below for measurements side by side. Model cost: $0, no model was called."
    ]
    return "\n".join(rows)


def month() -> str:
    s = load("docs/simulation.json")
    t = s["tally"]
    w = s["wrong_places_before_after_without_faults"]
    return "\n".join(
        [
            "| | |",
            "|---|---|",
            f"| findings to review | {t['findings']} ({t['false_alarm']} false alarms); a simple script would queue {s['findings_a_naive_script_would_queue']} |",
            f"| reviewing time | about {s['review_hours_at_assumed_speed']} h, at an *assumed* {s['assumptions']['seconds_per_finding']} s per finding |",
            f"| wrong places against the drawn world, of {s['world_before']['places']} | {w[0]} as delivered, {w[1]} after the month, {w[2]} in the same work before any fault was injected |",
            f"| two people on one finding | {t['conflicts_stopped']} times; the second was stopped every time, nothing overwritten |",
            f"| process killed while publishing | {s['killed_while_publishing']} evenings; nothing lost, publishing repeated |",
            f"| versions | {s['versions_published']} published, every one rebuilt byte for byte; problems: {len(s['problems'])} |",
        ]
    )


def checks() -> str:
    out = []
    c = load("docs/test-results.json")
    out.append(
        f"* {c['passed']} tests pass; {c['statement_percent']}% of statements and {c['branch_percent']}% of branches run in them "
        f"([`docs/test-results.json`](docs/test-results.json))."
    )
    m = load("docs/mutation-results.json")
    out.append(
        f"* {m['caught']} of {m['bugs_injected']} bugs put in on purpose make the one test named for each of them fail "
        f"([`docs/mutation-results.json`](docs/mutation-results.json))."
    )
    for name, rel, says in (
        ("local process", "evals/results/e2e.json", "console, MCP over stdio, CLI, fake CVAT over HTTP"),
        ("container (read-only, uid 10001)", "evals/results/e2e-container.json", "console"),
    ):
        e = load(rel)
        load_row = next(c["info"] for c in e["checks"] if c["check"].startswith("load"))
        out.append(f"* End to end against the {name}: {e['passed']} of {e['of']} checks ({says}); {load_row} ([`{rel}`]({rel})).")
    return "\n".join(out)


def blind_table(folder: str) -> str:
    """One blind set: the first run as it was, and what the code says now. Simple script: in the first run (it has not
    been changed since). Careful script: written after the first run, its thresholds chosen on the dev seeds only."""
    first, after = load(f"evals/{folder}/first_run.json"), load(f"evals/{folder}/after_fixes.json")
    a, b, n, c = first["detectors"], after["detectors"], first["naive"], after["careful"]
    ta, tb, tn, tc = a["total"], b["total"], n["total"], c["total"]
    rows = [
        f"{len(first['datasets'])} datasets, {first['frames']} frames, {ta['faults']} faults. Source: "
        f"[`first_run.json`](evals/{folder}/first_run.json), [`after_fixes.json`](evals/{folder}/after_fixes.json).",
        "",
        "| | **first run, blind** | after the fixes, **no longer blind** | simple script | careful script |",
        "|---|---|---|---|---|",
        f"| faults found | **{ta['found']} of {ta['faults']}** ({pct(ta['recall'])}, CI {pct(ta['recall_ci'][0])}–{pct(ta['recall_ci'][1])}) | {tb['found']} of {tb['faults']} ({pct(tb['recall'])}) | {tn['found']} ({pct(tn['recall'])}) | {tc['found']} ({pct(tc['recall'])}) |",
        f"| findings that are right | **{ta['right']} of {ta['findings']}** ({pct(ta['precision'])}, CI {pct(ta['precision_ci'][0])}–{pct(ta['precision_ci'][1])}) | {tb['right']} of {tb['findings']} ({pct(tb['precision'])}) | {tn['right']} of {tn['findings']} ({pct(tn['precision'])}) | {tc['right']} of {tc['findings']} ({pct(tc['precision'])}) |",
        f"| false alarms | **{ta['false_alarms']}** ({ta['false_per_1000_frames']} per 1 000 frames) | {tb['false_alarms']} | {tn['false_alarms']} | {tc['false_alarms']} |",
        f"| findings in the {a['clean']['datasets']} datasets without faults | **{a['clean']['findings']}** | {b['clean']['findings']} | {n['clean']['findings']} | {c['clean']['findings']} |",
        "",
        "| Kind | first run: found / faults (95% CI) | false | after: found | false | simple: found | false | careful: found | false |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for k, name in NAMES.items():
        x, y, u, v = (t["by_kind"][k] for t in (a, b, n, c))
        rows.append(
            f"| {name} | {cell(x['found'], x['faults'], x['recall_ci'])} | {x['false_alarms']} | {y['found']}/{y['faults']} | {y['false_alarms']} "
            f"| {u['found']} | {u['false_alarms']} | {v['found']} | {v['false_alarms']} |"
        )
    said = [
        ", ".join(
            f"*{k}* right {v['right']} of {v['right'] + v['wrong']}" for k, v in d["by_confidence"].items() if v["right"] + v["wrong"]
        )
        for d in (a, b)
    ]
    rows += ["", f"By confidence, first run: {said[0]}. After the fixes: {said[1]}."]
    return "\n".join(rows)


def blind() -> str:
    return blind_table("blind-1")


def blind2() -> str:
    return blind_table("blind-2")


def speed() -> str:
    m = load("evals/results/speed.json")
    rows = [m["what"], "", "| Pictures | first build | build that was audited | now |", "|---|---|---|---|"]
    rows += [f"| {r['pictures']} | {r['first']} | {r['audited']} | {r['now']} |" for r in m["rows"]]
    return "\n".join(rows)


BLOCKS = {"results": results, "blind2": blind2, "blind": blind, "speed": speed, "month": month, "checks": checks}


def render(text: str) -> str:
    for name, fn in BLOCKS.items():
        pattern = re.compile(rf"(<!-- {name} -->\n).*?(<!-- /{name} -->)", re.S)
        if not pattern.search(text):
            raise SystemExit(f"README has no block {name}")
        body = fn()
        text = pattern.sub(lambda m, b=body: f"{m.group(1)}{b}\n{m.group(2)}", text)
    return text


if __name__ == "__main__":
    now = README.read_text(encoding="utf-8")
    new = render(now)
    if "--check" in sys.argv:
        print("README matches the result files" if new == now else "README does NOT match the result files")
        raise SystemExit(0 if new == now else 1)
    README.write_text(new, encoding="utf-8", newline="\n")
