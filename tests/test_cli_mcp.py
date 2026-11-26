# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from trackcheck import cli, mcp_server
from trackcheck.store import Store

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def run(capsys: pytest.CaptureFixture[str], *argv: object) -> tuple[int, str, str]:
    code = cli.run([str(a) for a in argv])
    out = capsys.readouterr()
    return code, out.out, out.err


def test_the_whole_way_on_the_command_line(tmp_path: Path, folder: Path, capsys: pytest.CaptureFixture[str]) -> None:
    s = tmp_path / "s"
    code, out, _ = run(capsys, "check", folder / "dataset")
    assert code == 1 and "Track gap" in out and "findings in" in out
    assert run(capsys, "check", folder / "dataset", "--fail-on", "never")[0] == 0
    code, out, _ = run(capsys, "check", folder / "dataset", "--json")
    want = {f["id"] for f in json.loads(out)["findings"]}
    code, out, _ = run(capsys, "init", s, folder / "dataset")
    assert code == 0 and "imported" in out
    code, out, _ = run(capsys, "findings", s)
    assert {line.split()[1] for line in out.splitlines()} == want
    assert run(capsys, "findings", s, "--state", "rejected")[1] == ""
    for name, role in (("rita", "reviewer"), ("sam", "steward")):
        code, out, _ = run(capsys, "user", s, "add", name, role)
        assert code == 0 and len(out.strip()) > 20
    gap = next(line.split()[1] for line in run(capsys, "findings", s)[1].splitlines() if "Track gap" in line)
    other = next(line.split()[1] for line in run(capsys, "findings", s)[1].splitlines() if "Leakage" in line or "leakage" in line)
    assert run(capsys, "decide", s, gap, "accept", "--user", "rita", "--reason", "seen in the pictures")[0] == 0
    assert run(capsys, "decide", s, other, "reject", "--user", "rita", "--reason", "known and wanted")[0] == 0
    code, _, err = run(capsys, "decide", s, gap, "accept", "--user", "sam", "--reason", "seen")
    assert code == 2 and "only a reviewer" in err
    assert run(capsys, "decide", s, gap, "accept", "--user", "nobody", "--reason", "seen")[0] == 2
    code, _, err = run(capsys, "publish", s, "--user", "rita")
    assert code == 2 and "only a steward" in err
    assert run(capsys, "publish", s, "--user", "nobody")[0] == 2
    assert run(capsys, "publish", s, "--user", "sam", "--note", "one")[0] == 0
    ids = [line.split()[0] for line in run(capsys, "versions", s)[1].splitlines()]
    assert len(ids) == 2
    code, out, _ = run(capsys, "diff", s, *ids)
    assert json.loads(out)["summary"]["shapes_added"] > 0
    code, out, _ = run(capsys, "rebuild", s, ids[1])
    assert code == 0 and out.count("same") == 2
    for name in ("a.zip", "b.zip"):
        assert run(capsys, "export", s, ids[1], tmp_path / name, "--format", "cvat", "--user", "sam")[0] == 0
    assert (tmp_path / "a.zip").read_bytes() == (tmp_path / "b.zip").read_bytes()
    code, out, _ = run(capsys, "verify", s)
    assert code == 0 and out.splitlines()[-1] == "store is whole"
    anchor = out.split("--anchor ")[1].split()[0]
    assert run(capsys, "verify", s, "--anchor", anchor)[0] == 0
    assert run(capsys, "verify", s, "--anchor", "1:" + "0" * 64)[0] == 1  # another log than the one it was taken from
    assert run(capsys, "user", s, "disable", "rita")[0] == 0
    code, out, _ = run(capsys, "advise", s, "--max-usd", "0.01")
    assert code == 0 and "asked" in out  # no key: nothing is sent
    assert Store(s).verify() == []


def test_synth_writes_a_dataset_and_its_truth(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert run(capsys, "synth", tmp_path, "--seed", "3", "--clips", "2", "--frames", "70")[0] == 0
    assert json.loads((tmp_path / "truth.json").read_text(encoding="utf-8"))["format"] == "trackcheck/truth/1"
    assert run(capsys, "check", tmp_path / "dataset", "--fail-on", "never")[0] == 0


def test_errors_are_messages_not_tracebacks(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    for argv in (["check", tmp_path], ["findings", tmp_path], ["verify", tmp_path / "no"], ["init", tmp_path / "s", tmp_path]):
        code, _, err = run(capsys, *argv)
        assert code == 2 and err and "Traceback" not in err
    (tmp_path / "dataset.json").write_text("{}", encoding="utf-8")
    code, _, err = run(capsys, "check", tmp_path)
    assert code == 2 and "'clips' is missing" in err
    monkeypatch.delenv("TRACKCHECK_CVAT_TOKEN", raising=False)
    code, _, err = run(capsys, "cvat-pull", "https://cvat.example.com", "7", tmp_path / "x.xml")
    assert code == 2 and "TRACKCHECK_CVAT_TOKEN" in err


def test_verify_reports_damage(store: Store, capsys: pytest.CaptureFixture[str]) -> None:
    store.db.execute("DROP TRIGGER audit_no_update")
    store.db.execute("UPDATE audit SET actor='x' WHERE seq=1")
    store.close()
    code, out, _ = run(capsys, "verify", store.root)
    assert code == 1 and "entry 1 was changed" in out


def test_cvat_pull_over_real_http(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    import socket

    from fake_cvat import FakeCvat, serve

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    fake = FakeCvat(b"<annotations/>", base=f"http://127.0.0.1:{port}")
    fake.ready_after = 0
    stop = serve(fake, port)
    try:
        monkeypatch.setenv("TRACKCHECK_CVAT_TOKEN", "demo")
        code, _, err = run(capsys, "cvat-pull", fake.base, "7", tmp_path / "x.xml")
        assert code == 0, err
        assert (tmp_path / "x.xml").read_bytes() == b"<annotations/>"
    finally:
        stop()


# ── MCP ─────────────────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def served(store: Store, monkeypatch: pytest.MonkeyPatch) -> Store:
    monkeypatch.setattr(mcp_server, "_store", store)
    return store


def test_mcp_tools_agree_with_the_store_and_show_no_picture(served: Store) -> None:
    head = served.head()
    assert head is not None
    s = mcp_server.summary()
    assert s["version"] == head.id and sum(sum(v.values()) for v in s["findings"].values()) == len(served.findings(head.id))
    rows = mcp_server.findings(limit=1000)
    assert rows["total"] == len(served.findings(head.id)) and len(rows["findings"]) <= 100
    gap = mcp_server.findings(kind="track_gap")["findings"][0]
    one = mcp_server.finding(gap["id"])
    assert one["decided_by"] == "rules" and one["boxes"] and one["proposed_operations"]
    assert mcp_server.findings(clip="zz")["total"] == 0 and mcp_server.findings(state="rejected")["total"] == 0
    assert [v["id"] for v in mcp_server.versions()["versions"]] == [head.id]
    assert mcp_server.compare(head.id, head.id[:8])["summary"]["boxes_moved"] == 0
    assert "png" not in json.dumps([s, rows, one]).lower()
    assert {
        r["actor"] for r in served.rows("SELECT actor FROM access WHERE action IN ('summary','findings','finding','versions','compare')")
    } == {"mcp"}


def test_mcp_tools_refuse_nonsense(served: Store) -> None:
    assert "error" in mcp_server.findings(kind="nope")
    assert "error" in mcp_server.finding("f-x")
    assert "error" in mcp_server.compare("zz", "zz")
    assert "error" in mcp_server.validate("yolo", "x")
    assert "error" in mcp_server.validate("cvat", "x" * 2_000_001)
    assert mcp_server.validate("cvat", "<x/>")["valid"] is False
    good = mcp_server.validate("mot", "1,1,1,1,5,5,1,1,1", "hook")
    assert good["valid"] and good["tracks"] == 1 and len(served.versions()) == 1


def test_mcp_without_a_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mcp_server, "_store", None)
    monkeypatch.setenv("TRACKCHECK_STORE", str(tmp_path))
    assert "error" in mcp_server.summary() and "error" in mcp_server.findings() and "error" in mcp_server.finding("x")


async def _tools() -> list[Any]:
    return list(await mcp_server.server.list_tools())


def test_every_mcp_tool_is_marked_read_only() -> None:
    import asyncio

    tools = asyncio.run(_tools())
    assert sorted(t.name for t in tools) == ["compare", "finding", "findings", "summary", "validate", "versions"]
    assert all(t.annotations.read_only_hint for t in tools)
