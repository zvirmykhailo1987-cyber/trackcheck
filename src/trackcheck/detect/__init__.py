# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Detectors. Each reads a dataset and returns findings with the numbers they rest on.

A detector never changes anything. Where a fault and an ordinary situation look alike in the annotation
(a gap that may be an occlusion), it looks at the pictures, the times and the kinematics before it speaks,
and it says how sure it is.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from trackcheck.dataset import Dataset
from trackcheck.detect import content, holes, identity, jumps, leaks, pairs, sync
from trackcheck.detect.context import Context
from trackcheck.model import KINDS, Finding

ORDER: tuple[Callable[[Context], list[Finding]], ...] = (
    sync.missing_frames,
    content.boxes_outside,
    content.invalid_masks,
    content.schema_drift,
    identity.duplicates,
    identity.id_switches,
    holes.gaps,
    jumps.teleports,
    sync.clock_offsets,
    leaks.leakage,
    pairs.disagreements,
)


@dataclass(slots=True)
class Report:
    findings: list[Finding] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)  # checks that could not run, and why
    frames: int = 0
    layers: int = 0

    def counts(self) -> dict[str, int]:
        return {k: sum(f.kind == k for f in self.findings) for k in KINDS}


def run(ds: Dataset) -> Report:
    ctx = Context(ds)
    for detector in ORDER:
        ctx.add(detector(ctx))
    seen: dict[str, Finding] = {}
    for f in ctx.findings:
        seen.setdefault(f.id, f)
    order = {k: i for i, k in enumerate(KINDS)}
    findings = sorted(seen.values(), key=lambda f: (f.clip, f.first, order[f.kind], f.id))
    return Report(findings, ctx.said(), sum(len(c.frames) for c in ds.clips.values()), len(ds.layers))
