# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Run the whole suite with branch coverage and write docs/test-results.json, which the README quotes."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
    report = Path(tmp) / "c.json"
    argv = [sys.executable, "-m", "pytest", "-q", "--cov", f"--cov-report=json:{report}"]
    done = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    print(done.stdout[-400:])
    if done.returncode:
        raise SystemExit(done.returncode)
    totals = json.loads(report.read_text(encoding="utf-8"))["totals"]
passed = int(re.findall(r"(\d+) passed", done.stdout)[-1])
doc = {
    "passed": passed,
    "statements": totals["num_statements"],
    "statements_covered": totals["covered_lines"],
    "statement_percent": round(100 * totals["covered_lines"] / totals["num_statements"], 1),
    "branches": totals["num_branches"],
    "branches_covered": totals["covered_branches"],
    "branch_percent": round(100 * totals["covered_branches"] / totals["num_branches"], 1),
}
(ROOT / "docs" / "test-results.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
