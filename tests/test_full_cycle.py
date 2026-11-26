# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""One dataset all the way round: generated, checked on the command line, imported, reviewed by one person and
published by another over HTTP, exported, imported again, and every layer must tell the same story."""

from __future__ import annotations

import io
import json
import re
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from trackcheck import cli, dataset, detect, diff, mcp_server, web
from trackcheck.model import Finding, track_id
from trackcheck.store import Store
from trackcheck.synth.make import Made


def test_full_cycle(made: Made, folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("TRACKCHECK_COOKIE_SECURE", "0")
    monkeypatch.setenv("TRACKCHECK_WRITES_PER_MIN", "1000")
    # the command line, the library and the store say the same about the same files
    assert cli.run(["check", str(folder / "dataset"), "--json", "--fail-on", "never"]) == 0
    from_cli = {f["id"] for f in json.loads(capsys.readouterr().out)["findings"]}
    st = Store(tmp_path / "s")
    v1 = st.import_folder(folder / "dataset", "sam")
    tokens = {n: st.add_user(n, r) for n, r in (("rita", "reviewer"), ("sam", "steward"))}
    assert from_cli == {f.id for f in st.findings(v1.id)} == {f.id for f in detect.run(made.dataset()).findings}

    app = web.create_app(store=st)
    rita, sam = TestClient(app, follow_redirects=True), TestClient(app, follow_redirects=True)
    rita.post("/login", data={"token": tokens["rita"]})
    sam.post("/login", data={"token": tokens["sam"]})
    monkeypatch.setattr(mcp_server, "_store", st)

    # every finding is on the queue page, the API and the MCP tools
    page = rita.get("/queue?state=all").text
    assert all(i in page for i in from_cli)
    assert {f["id"] for f in rita.get("/api/findings").json()} == from_cli
    assert {f["id"] for f in mcp_server.findings(limit=100)["findings"]} == from_cli

    # rita works through the queue: accepts what truth confirms and can be fixed, keeps the rest, rejects false alarms
    from trackcheck.evals import matches

    accepted, kept, rejected = [], [], []
    for f in st.findings(v1.id):
        html = rita.get(f"/findings/{f.id}").text
        field = lambda n, h=html: re.search(rf'name="{n}" value="([^"]*)"', h).group(1)  # type: ignore[union-attr]
        data = {"csrf": field("csrf"), "base": field("base"), "seen": field("seen")}
        real = any(matches(f, t) for t in made.truth)
        option = re.findall(r'name="proposal" value="(\w+)"', html)[0]
        if not real:
            data |= {"action": "reject", "reason": "nothing is wrong in the pictures"}
            rejected.append(f)
        else:
            data |= {"action": "accept", "reason": "the pictures show the fault", "proposal": option}
            (accepted if option != "none" else kept).append(f)
        r = rita.post(f"/findings/{f.id}", data=data)
        assert r.status_code == 200, (f.kind, re.findall(r'role="alert">([^<]+)', r.text))
    assert accepted and kept
    o = rita.get("/").text
    assert f'<div class="v">{len(accepted)}</div>' in o and f'<div class="v">{len(kept)}</div>' in o

    # rita may not publish, sam may; nothing else may have moved the dataset
    data = {
        "csrf": re.search(r'name="csrf" value="([^"]+)"', sam.get("/versions").text).group(1),
        "base": v1.id,
        "note": "round one",
    }  # type: ignore[union-attr]
    assert (
        rita.post("/publish", data={**data, "csrf": re.search(r'name="csrf" value="([^"]+)"', rita.get("/").text).group(1)}).status_code
        == 403
    )  # type: ignore[union-attr]
    assert sam.post("/publish", data=data).status_code == 200
    v2 = st.head()
    assert v2 is not None and v2.parent == v1.id

    # accepted faults are gone, rejected ones stay silent, known issues stay listed
    now = {f.id for f in st.findings(v2.id)}
    blocked = json.loads(st.rows("SELECT detail FROM audit WHERE action='version.apply'")[0]["detail"])["blocked"]
    stubborn = [f for f in accepted if f.id in now and f.id not in blocked]
    assert len(stubborn) <= 1, [(f.kind, f.message) for f in stubborn]
    cur, again_todo = st.current(), {d.finding for d in st.outdated()}
    # a rejection holds as long as the data under it does: a correction next door opens the question again
    assert all(f.id in again_todo or f.id not in now or Store.state(cur[f.id]) == "rejected" for f in rejected)
    assert sum(f.id in again_todo for f in rejected) <= len(rejected) // 3
    todo = sum(Store.state(cur.get(i)) in ("open", "returned") for i in now)
    assert f'<div class="v accent">{todo}</div>' in rita.get("/").text
    d = diff.diff(st.load(v1.id), st.load(v2.id))
    shown = sam.get(f"/versions/{v2.id[:12]}").text
    if d["summary"]["boxes_moved"]:
        assert f'<td>Boxes moved</td><td class="n">{d["summary"]["boxes_moved"]}</td>' in shown
    assert mcp_server.compare(v1.id, v2.id) == d

    # rebuild, export, import the export elsewhere: the same annotations with the same identities
    assert st.rebuild(v2.id)["same"]
    z = sam.post(f"/versions/{v2.id[:12]}/export", data={"csrf": data["csrf"], "fmt": "native"})
    with zipfile.ZipFile(io.BytesIO(z.content)) as fh:
        fh.extractall(tmp_path / "out")
    sheet = (tmp_path / "out" / "DATASHEET.md").read_text(encoding="utf-8")
    assert v2.id in sheet and v1.id[:12] in sheet
    again = Store(tmp_path / "again").import_folder(tmp_path / "out", "sam")
    a, b = st.load(v2.id), dataset.load_folder(tmp_path / "out")
    for key, la in a.layers.items():
        assert {t.id for t in la.tracks} == {t.id for t in b.layers[key].tracks}
    second = {f.id for f in Store(tmp_path / "again").findings(again.id)}
    assert second == now  # the checks say the same about the export as about the version

    # the logs tell who did what, and nothing has been touched
    actions = [r["action"] for r in st.rows("SELECT action FROM audit ORDER BY seq")]
    assert actions[0] == "version.import" and actions.count("version.apply") == 1 and actions[-1] == "version.export"
    assert sum(a.startswith("decision.") for a in actions) == len(from_cli)
    assert st.verify() == []


def test_a_second_round_after_new_work_arrives(store: Store, made: Made) -> None:
    """A new annotator's file comes in, is checked against the first one, and its faults go through the same queue."""
    head = store.head()
    assert head is not None
    key = next(k for k in sorted(store.load(head.id).layers) if store.load(head.id).layers[k].format == "cvat")
    path = next(p for p in made.files if p == f"clips/{key[0]}/{key[1]}.xml")
    text = made.files[path].decode()
    frame = re.search(r'<box frame="(\d+)" xtl="([\d.]+)"', text)
    assert frame
    lines = text.splitlines()
    cut = [i for i, x in enumerate(lines) if '<box frame="3' in x and 'outside="0"' in x][5]
    shifted = re.sub(r'xtl="([\d.]+)"', lambda m: f'xtl="-{300 + float(m.group(1)):.2f}"', lines[cut])
    v, _ = store.add_layer(head.id, key[0], "ann-c", "cvat", "\n".join([*lines[:cut], shifted, *lines[cut + 1 :]]).encode(), None, "sam")
    new: list[Finding] = [f for f in store.findings(v.id) if f.annotator == "ann-c"]
    assert "box_outside" in {f.kind for f in new}
    f = next(f for f in new if f.kind == "box_outside")
    store.decide(v.id, f.id, "accept", "outside the picture", "rita", "reviewer")
    v3, blocked = store.publish(v.id, "sam", "steward")
    assert blocked == [] and f.id not in {x.id for x in store.findings(v3.id)}
    assert store.rebuild(v3.id)["same"]
    assert track_id(key[0], "ann-c", "1") != track_id(key[0], key[1], "1")
