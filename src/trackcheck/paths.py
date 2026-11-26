# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Where the project's files are: the source checkout, or TRACKCHECK_HOME in an installed copy."""

from __future__ import annotations

import os
from pathlib import Path


def _home() -> Path:
    if env := os.environ.get("TRACKCHECK_HOME"):
        return Path(env)
    here = Path(__file__).resolve().parents[2]
    return here if (here / "pyproject.toml").exists() else Path.cwd()


HOME = _home()
