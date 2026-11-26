# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Readers and writers. A reader either returns a complete layer or raises ``FormatError`` with every
problem it found: nothing in a file is dropped silently."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from trackcheck.model import Layer

MAX_FILE = 20 * 1024 * 1024  # bytes of one annotation file
MAX_RECORDS = 400_000  # shapes in one file
MAX_FRAME = 10_000_000  # the largest frame number; at 60 fps that is 46 hours
MAX_PROBLEMS = 50  # reported per file; the count is exact, the list is not endless


@dataclass(slots=True)
class Read:
    layer: Layer
    warnings: list[str] = field(default_factory=list)


Lost = Counter[str]  # what a format has no place for, and how many times it was left out


class Unwritable(ValueError):
    """The layer cannot be written in this format at all."""


def whole_ids(src: list[str], least: int) -> dict[str, int]:
    """Distinct whole numbers for source ids. An id that is already a plain number keeps it, whatever comes first;
    '01' and '1' are different ids and stay different."""
    out: dict[str, int] = {}
    for s in src:
        if s.isascii() and s.isdigit() and len(s) <= 18 and s == str(int(s)) and int(s) >= least:
            out[s] = int(s)
    taken = set(out.values())
    free = max(taken, default=0) + 1
    for s in src:
        if s not in out:
            while free in taken:
                free += 1
            out[s] = free
            taken.add(free)
    return out


class Problems(list[str]):
    """Collects problems, keeps the first MAX_PROBLEMS and counts the rest."""

    total = 0

    def add(self, text: str) -> None:
        self.total += 1
        if len(self) < MAX_PROBLEMS:
            self.append(text[:300])
