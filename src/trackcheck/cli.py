# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Command line.

trackcheck check FOLDER                      findings of a dataset folder, without storing anything
trackcheck synth OUT --seed 7                a synthetic dataset with known faults
trackcheck init STORE FOLDER                 import a folder into a store
trackcheck findings|versions|verify STORE
trackcheck decide STORE FINDING accept|reject --user NAME --reason TEXT
trackcheck publish STORE --user NAME
trackcheck diff STORE A B                    rebuild STORE VERSION
trackcheck export STORE VERSION OUT.zip --user NAME
trackcheck user STORE add NAME ROLE          prints the access token once
trackcheck cvat-pull URL TASK OUT.xml        token from TRACKCHECK_CVAT_TOKEN
trackcheck advise STORE --max-usd 0.5        model opinion on unsure findings (needs a key)

Exit code: 0 nothing to report, 1 findings (see --fail-on) or a difference, 2 refused input, 3 an internal error.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from trackcheck import __version__, advice, detect, diff, export
from trackcheck.cvat_client import CvatClient, CvatError
from trackcheck.dataset import load_folder
from trackcheck.edits import OpError
from trackcheck.formats import Unwritable
from trackcheck.media import MediaError
from trackcheck.model import KINDS, Finding, FormatError
from trackcheck.store import Store, StoreError, can


def _out(value: Any) -> None:
    print(json.dumps(value, indent=1, ensure_ascii=False))


def _line(f: Finding) -> str:
    where = f"{f.clip}" + (f" frames {f.first}-{f.last}" if f.first >= 0 else "")
    return f"{f.id}  {f.confidence:6} {KINDS[f.kind]:22} {where:24} {f.message}"


def _store(path: Path) -> Store:
    if not (path / "state.db").is_file():
        raise StoreError(f"there is no store at {path}; make one with: trackcheck init STORE FOLDER")
    return Store(path)


def _may(st: Store, user: str, perm: str) -> str:
    """The user's role, when it allows this. Whoever can read the store's files can read the data all the same; this
    keeps the log honest."""
    role = st.role(user)
    if role is None or not can(role, perm):
        raise StoreError(f"{user} may not do this")
    return role


def cmd_check(a: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    ds = load_folder(a.folder)
    rep = detect.run(ds)
    if a.json:
        _out({"findings": [f.as_dict() for f in rep.findings], "skipped": rep.skipped, "warnings": ds.warnings})
    else:
        for f in rep.findings:
            print(_line(f))
        for s in [*rep.skipped, *ds.warnings]:
            print(f"note: {s}")
        print(f"{len(rep.findings)} findings in {rep.frames} frames, {rep.layers} annotation files, {time.perf_counter() - t0:.1f} s")
    limit = {"never": (), "sure": ("sure",), "likely": ("sure", "likely"), "any": ("sure", "likely", "unsure")}[a.fail_on]
    return 1 if any(f.confidence in limit for f in rep.findings) else 0


def cmd_synth(a: argparse.Namespace) -> int:
    from trackcheck.synth.make import make

    if not 2 <= a.clips <= 26 or not 60 <= a.frames <= 2000:
        raise StoreError("--clips is 2 to 26, --frames is 60 to 2000")
    made = make(a.seed, clips=a.clips, n_frames=a.frames, clean=a.clean)
    made.write(a.out)
    print(f"{a.out / 'dataset'}: {len(made.worlds)} clips, {len(made.truth)} injected faults listed in {a.out / 'truth.json'}")
    return 0


def cmd_init(a: argparse.Namespace) -> int:
    if not (a.store / "state.db").is_file():
        load_folder(a.folder)  # a folder that cannot be read leaves no store behind
    v = Store(a.store).import_folder(a.folder, a.user)
    print(f"version {v.id[:12]}: imported")
    return 0


def cmd_findings(a: argparse.Namespace) -> int:
    st = _store(a.store)
    head = st.head()
    cur = st.current()
    rows = st.findings(head.id) if head else []
    for f in rows:
        state = st.state(cur.get(f.id))
        if a.state in ("all", state):
            print(f"{state:9} {_line(f)}")
    return 0


def cmd_versions(a: argparse.Namespace) -> int:
    for v in _store(a.store).versions():
        print(f"{v.id[:12]}  {v.kind:6}  {v.author:16}  {v.note}")
    return 0


def cmd_decide(a: argparse.Namespace) -> int:
    st = _store(a.store)
    head = st.head()
    role = st.role(a.user)
    if head is None or role is None:
        raise StoreError("no dataset, or no such user")
    last = st.decisions(a.finding)
    d = st.decide(head.id, a.finding, a.action, a.reason, a.user, role, seen=last[-1].seq if last else 0)
    print(f"decision {d.seq}: {d.action}")
    return 0


def cmd_publish(a: argparse.Namespace) -> int:
    st = _store(a.store)
    head = st.head()
    role = st.role(a.user)
    if head is None or role is None:
        raise StoreError("no dataset, or no such user")
    v, blocked = st.publish(head.id, a.user, role, a.note)
    print(f"version {v.id[:12]}: published")
    for b in blocked:
        print(f"not applied: {b['finding']}: {b['why']}")
    return 0


def cmd_diff(a: argparse.Namespace) -> int:
    st = _store(a.store)
    va, vb = st.find_version(a.a), st.find_version(a.b)
    _out(diff.diff(st.load(va.id), st.load(vb.id)))
    return 0


def cmd_rebuild(a: argparse.Namespace) -> int:
    st = _store(a.store)
    res = st.rebuild(st.find_version(a.version).id)
    for s in res["steps"]:
        print(f"{s['version'][:12]}  {'same' if s['same'] else 'DIFFERENT'}  {s['objects']} objects")
    return 0 if res["same"] else 1


def cmd_export(a: argparse.Namespace) -> int:
    st = _store(a.store)
    _may(st, a.user, "export")
    v = st.find_version(a.version)
    digest = export.save(st, v, a.format, a.out)
    st.audit(a.user, "version.export", v.id, format=a.format, files=digest)
    print(f"{a.out}: version {v.id[:12]}, file list {digest[:16]}")
    return 0


def cmd_verify(a: argparse.Namespace) -> int:
    st = _store(a.store)
    problems = st.verify(a.anchor, a.access_anchor)
    for p in problems:
        print(p)
    print("keep these two elsewhere; only they can show that the end of a log was taken away:")
    print(f"--anchor {st.anchor('audit')}")
    print(f"--access-anchor {st.anchor('access')}")
    print("store is whole" if not problems else f"{len(problems)} problems")
    return 1 if problems else 0


def cmd_user(a: argparse.Namespace) -> int:
    st = _store(a.store)
    if a.what == "add":
        print(st.add_user(a.name, a.role or "viewer"))
    else:
        st.disable_user(a.name)
        print("disabled")
    return 0


def cmd_cvat(a: argparse.Namespace) -> int:
    token = os.environ.get("TRACKCHECK_CVAT_TOKEN", "")
    if not token:
        raise CvatError("set TRACKCHECK_CVAT_TOKEN")
    c = CvatClient(a.url, token)
    try:
        a.out.write_bytes(c.export(a.task))
    finally:
        c.close()
    print(f"{a.out}: annotations of task {a.task}")
    return 0


def cmd_advise(a: argparse.Namespace) -> int:
    run = advice.advise(_store(a.store), a.max_usd)
    print(
        f"asked {run.asked}, kept {run.kept}, dropped {run.dropped}, ${run.usd:.4f}" + (f"; stopped: {run.stopped}" if run.stopped else "")
    )
    return 0


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="trackcheck", description="Quality desk for video annotation datasets")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name: str, fn: Any, *args: tuple[str, dict[str, Any]]) -> None:
        p = sub.add_parser(name)
        for flag, kw in args:
            p.add_argument(flag, **kw)
        p.set_defaults(fn=fn)

    path: dict[str, Any] = {"type": Path}
    user: tuple[str, dict[str, Any]] = ("--user", {"default": "cli"})
    add("check", cmd_check, ("folder", path), ("--json", {"action": "store_true"}),
        ("--fail-on", {"choices": ["never", "sure", "likely", "any"], "default": "sure"}))  # fmt: skip
    add("synth", cmd_synth, ("out", path), ("--seed", {"type": int, "default": 1}), ("--clips", {"type": int, "default": 6}),
        ("--frames", {"type": int, "default": 150}), ("--clean", {"action": "store_true"}))  # fmt: skip
    add("init", cmd_init, ("store", path), ("folder", path), user)
    add("findings", cmd_findings, ("store", path), ("--state", {"default": "all"}))
    add("versions", cmd_versions, ("store", path))
    add("decide", cmd_decide, ("store", path), ("finding", {}), ("action", {"choices": ["accept", "reject", "undo"]}),
        ("--user", {"required": True}), ("--reason", {"required": True}))  # fmt: skip
    add("publish", cmd_publish, ("store", path), ("--user", {"required": True}), ("--note", {"default": ""}))
    add("diff", cmd_diff, ("store", path), ("a", {}), ("b", {}))
    add("rebuild", cmd_rebuild, ("store", path), ("version", {}))
    add("export", cmd_export, ("store", path), ("version", {}), ("out", path),
        ("--format", {"choices": list(export.FORMATS), "default": "native"}), ("--user", {"required": True}))  # fmt: skip
    add("verify", cmd_verify, ("store", path), ("--anchor", {"default": ""}), ("--access-anchor", {"default": ""}))
    add("user", cmd_user, ("store", path), ("what", {"choices": ["add", "disable"]}), ("name", {}), ("role", {"nargs": "?"}))
    add("cvat-pull", cmd_cvat, ("url", {}), ("task", {"type": int}), ("out", path))
    add("advise", cmd_advise, ("store", path), ("--max-usd", {"type": float, "default": 0.5}))
    return ap


def run(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # a console of another code page must not stop a report halfway
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="backslashreplace")
    a = parser().parse_args(argv)
    try:
        code: int = a.fn(a)
        return code
    except FormatError as exc:
        for p in exc.problems:
            print(f"{exc.path}: {p}", file=sys.stderr)
        return 2
    except (StoreError, OpError, CvatError, MediaError, Unwritable, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # 1 means "findings"; a crash must not look like a verdict
        if os.environ.get("TRACKCHECK_DEBUG"):
            raise
        print(f"internal error: {type(exc).__name__}: {exc} (set TRACKCHECK_DEBUG=1 for the traceback)", file=sys.stderr)
        return 3


def main() -> None:
    raise SystemExit(run())


if __name__ == "__main__":
    main()
