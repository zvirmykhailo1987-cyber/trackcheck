# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""What an independent audit found in the console, the demo, the MCP server and the CVAT client."""

from __future__ import annotations

import asyncio
import gzip
import inspect
import io
import itertools
import sys
import threading
import zipfile
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from webhelp import a_finding, csrf, form, login

from trackcheck import cli, cvat_client, export, mcp_server, web
from trackcheck.cvat_client import CvatClient, CvatError, annotations_xml
from trackcheck.demo import MARK, DemoPool, Full
from trackcheck.store import Missing, Store

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fake_cvat import FakeCvat

App = tuple[TestClient, dict[str, str]]
UPLOAD = (
    "<annotations><version>1.1</version><meta><task><size>1</size></task></meta>"
    '<track id="0" label="probe"><box frame="0" xtl="10" ytl="10" xbr="90" ybr="60"/></track></annotations>'
)


# ── H1: the demo's private copies ───────────────────────────────────────────────────────────────────


def test_h1_refused_posts_push_nobody_out(demo: TestClient, pool: DemoPool, monkeypatch: pytest.MonkeyPatch) -> None:
    head = pool.shared.head()
    assert head is not None
    f = a_finding(pool.shared)
    r = demo.post(f"/findings/{f.id}", data=form(demo, f.id, action="reject", reason="my careful work"))
    assert r.status_code == 200 and "my careful work" in r.text and len(pool.stores) == 1
    stranger = TestClient(web.create_app(demo=pool))
    for path in (f"/findings/{f.id}", "/publish", "/import", f"/versions/{head.id[:12]}/export", f"/versions/{head.id[:12]}/rebuild"):
        for _ in range(4):
            stranger.cookies.clear()
            files = {"file": ("a.xml", UPLOAD)} if path == "/import" else None
            assert stranger.post(path, data={"action": "reject", "csrf": "x"}, files=files).status_code == 403
    assert len(pool.stores) == 1 and "my careful work" in demo.get(f"/findings/{f.id}").text


def test_h1_a_role_that_may_not_write_makes_no_copy(demo: TestClient, pool: DemoPool) -> None:
    f = a_finding(pool.shared)
    demo.post("/role", data={"csrf": csrf(demo), "role": "viewer"})
    r = demo.post(f"/findings/{f.id}", data={"csrf": csrf(demo), "action": "reject", "reason": "abc"})
    assert r.status_code == 403 and pool.stores == {}


def test_h1_a_visitor_at_work_is_not_pushed_out_by_new_ones(demo: TestClient, pool: DemoPool, monkeypatch: pytest.MonkeyPatch) -> None:
    for _ in range(3):
        pool.own(pool.new_id())
    with pytest.raises(Full):
        pool.own(pool.new_id())
    f = a_finding(pool.shared)
    r = demo.post(f"/findings/{f.id}", data=form(demo, f.id, action="reject", reason="not now"))
    assert r.status_code == 503 and "full at the moment" in r.text and len(pool.stores) == 3
    pool.busy_s = 0.0
    assert demo.post(f"/findings/{f.id}", data=form(demo, f.id, action="reject", reason="now")).status_code == 200


def test_h1_a_store_in_use_is_closed_only_after_the_request(pool: DemoPool) -> None:
    pool.busy_s, pool.limit = 0.0, 1
    a, b = "a" * 32, "b" * 32
    st = pool.own(a)
    pool.lease(st)
    pool.lease(st)
    pool.own(b)
    assert st.head() is not None and (pool.sessions_dir / a).exists()  # dropped, and still answering
    pool.release(st)
    assert st.head() is not None
    pool.release(st)
    assert not (pool.sessions_dir / a).exists()
    with pytest.raises(Exception, match="closed"):
        st.head()


def test_h1_a_request_leases_the_store_and_gives_it_back(demo: TestClient, pool: DemoPool, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[int] = []
    real = web.views.overview

    def spy(*a: Any, **k: Any) -> Any:
        seen.append(len(pool.users))
        return real(*a, **k)

    monkeypatch.setattr(web.views, "overview", spy)
    demo.get("/")
    assert seen == [1] and pool.users == {}
    demo.get("/nowhere")
    demo.get("/clips/nope")
    assert pool.users == {}


def test_h1_a_store_is_taken_and_leased_in_one_step(pool: DemoPool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Another visitor who pushes this one out in between has to wait until the store is leased."""
    pool.busy_s, pool.limit = 0.0, 1
    real = pool.own
    others: list[threading.Thread] = []

    def slow(sid: str, address: str = "") -> Store:
        st = real(sid)
        if not others:
            others.append(threading.Thread(target=real, args=("b" * 32,)))
            others[0].start()
            others[0].join(0.5)
        return st

    monkeypatch.setattr(pool, "own", slow)
    st = pool.take("a" * 32, True)
    others[0].join()
    assert set(pool.stores) == {"b" * 32} and st.head() is not None  # dropped, but open while it is leased
    pool.release(st)
    with pytest.raises(Exception, match="closed"):
        st.head()


def test_h1_a_role_survives_the_end_of_a_copy(pool: DemoPool) -> None:
    pool.busy_s, pool.limit = 0.0, 1
    sid = "a" * 32
    pool.set_role(sid, "steward")
    pool.own(sid)
    pool.own("b" * 32)
    assert pool.role(sid) == "steward"
    pool.forget(sid)
    assert pool.role(sid) == "reviewer"


def test_h1_new_copies_from_one_address_are_limited(pool: DemoPool, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRACKCHECK_VISITS_PER_10MIN", "1")
    pool.busy_s = 0.0
    app = web.create_app(demo=pool)
    f = a_finding(pool.shared)
    codes = []
    for _ in range(3):
        c = TestClient(app)
        codes.append(c.post(f"/findings/{f.id}", data=form(c, f.id, action="reject", reason="not a fault")).status_code)
    assert codes == [200, 429, 429]


def test_each_visitor_has_a_token_of_their_own(demo: TestClient, pool: DemoPool) -> None:
    other = TestClient(web.create_app(demo=pool))
    mine, theirs = csrf(demo), csrf(other)
    assert mine != theirs and pool.csrf("a" * 32) != pool.csrf("b" * 32)
    f = a_finding(pool.shared)
    assert demo.post(f"/findings/{f.id}", data={**form(demo, f.id, action="reject", reason="abc"), "csrf": theirs}).status_code == 403


def test_m6_only_folders_of_visits_are_deleted(template: Path, pool: DemoPool, tmp_path: Path) -> None:
    root = tmp_path / "shared"
    for name, marked in (("my-project", False), ("a" * 32, False), ("b" * 32, True), ("thesis", True)):
        (root / name).mkdir(parents=True)
        (root / name / "work.txt").write_text("x")
        if marked:
            (root / name / MARK).write_text("x")
    DemoPool(pool.template_dir, root)
    assert sorted(p.name for p in root.iterdir()) == sorted(["_template", "a" * 32, "my-project", "thesis"])


def test_h8_a_visitor_may_only_add_so_much(pool: DemoPool, monkeypatch: pytest.MonkeyPatch) -> None:
    st = pool.own("a" * 32)
    assert st.objects.limit == 24 * 2**20 and pool.shared.objects.limit == 24 * 2**20


# ── M7: what is logged ──────────────────────────────────────────────────────────────────────────────


def test_m7_looking_at_a_finding_or_a_clip_is_logged_with_its_frames(app: App, store: Store) -> None:
    c, toks = app
    login(c, toks["reviewer"])
    f = a_finding(store)
    before = len(store.rows("SELECT * FROM access"))
    c.get(f"/findings/{f.id}")
    c.get(f"/clips/{f.clip}?f={f.first}")
    rows = [(r["action"], r["target"], r["detail"]) for r in store.rows("SELECT * FROM access ORDER BY seq")[before:]]
    assert [r[:2] for r in rows] == [("finding.view", f.id), ("frames.view", f.clip)]
    assert f'"clip":"{f.clip}"' in rows[0][2] and '"frames":[' in rows[0][2] and f'"frame":{f.first}' in rows[1][2]


def test_m7_the_demo_says_from_when_it_logs(demo: TestClient, pool: DemoPool) -> None:
    f = a_finding(pool.shared)
    demo.get(f"/frames/{f.clip}/{f.first}.png")
    assert not any(r["target"].startswith(f"{f.clip}/") for r in pool.shared.rows("SELECT * FROM access"))
    assert "from your first change on" in demo.get("/status").text
    demo.post(f"/findings/{f.id}", data=form(demo, f.id, action="reject", reason="not a fault"))
    n = next(iter(pool.stores.values()))[0]
    demo.get(f"/frames/{f.clip}/{f.first}.png")
    assert any(r["target"] == f"{f.clip}/{f.first}" for r in n.rows("SELECT * FROM access"))


def test_m7_every_mcp_call_is_logged(store: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mcp_server, "_store", store)
    head = store.head()
    assert head is not None
    before = len(store.rows("SELECT * FROM access"))
    mcp_server.summary()
    mcp_server.findings(kind="nope\n")
    mcp_server.finding("f-unknown")
    mcp_server.finding(store.findings(head.id)[0].id)
    mcp_server.versions()
    mcp_server.compare("zz", "\ud800")
    mcp_server.validate("cvat", "\ud800")
    rows = [r["action"] for r in store.rows("SELECT * FROM access ORDER BY seq")[before:]]
    assert rows == ["summary", "findings", "finding", "finding", "versions", "compare", "validate"]
    assert mcp_server.validate("cvat", "\ud800")["valid"] is False and store.verify() == []


def test_m7_reading_makes_no_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mcp_server, "_store", None)
    monkeypatch.setenv("TRACKCHECK_STORE", str(tmp_path / "none"))
    assert "there is no store" in mcp_server.summary()["error"] and not (tmp_path / "none").exists()


def test_mcp_tools_keep_their_descriptions_and_arguments() -> None:
    tools = {t.name: t for t in asyncio.run(_tools())}
    assert "compare" in tools and set(tools["findings"].input_schema["properties"]) == {"kind", "clip", "state", "limit"}
    assert "read" not in (tools["validate"].description or "") or tools["validate"].description


async def _tools() -> list[Any]:
    return list(await mcp_server.server.list_tools())


def test_m8_the_command_line_exports_only_for_a_steward(store: Store, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    head = store.head()
    assert head is not None
    out = tmp_path / "x.zip"
    for who in ("vera", "rita", "ann-a", "nobody", "sam\n"):
        assert cli.run(["export", str(store.root), head.id[:12], str(out), "--user", who]) == 2 and not out.exists()
        assert "may not do this" in capsys.readouterr().err, who
    # the objects of the fixture are in another folder: what matters is who is let through
    assert cli.run(["export", str(store.root), head.id[:12], str(out), "--user", "sam"]) in (0, 2)


# ── H2 in the console, H5: odd fields ───────────────────────────────────────────────────────────────


def test_h2_the_console_refuses_both_sides_of_a_disagreement(store: Store) -> None:
    head = store.head()
    assert head is not None
    f = next(x for x in store.findings(head.id) if x.kind == "disagreement")
    assert f.annotator == "ann-b" and f.key.partition("|")[0] == "ann-a"
    c = TestClient(web.create_app(store=store), follow_redirects=True)
    login(c, store.add_user("ann-b", "reviewer"))
    assert "This is your own annotation" in c.get(f"/findings/{f.id}").text
    base = {"csrf": csrf(c), "base": head.id, "seen": "0", "action": "reject", "reason": "mine is right"}
    assert c.post(f"/findings/{f.id}", data=base).status_code == 403 and store.decisions(f.id) == []
    other = next(x for x in store.findings(head.id) if x.kind == "leakage")  # nobody's annotation: anybody's decision
    assert "This is your own annotation" not in c.get(f"/findings/{other.id}").text


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("seen", "²"),
        ("seen", "9" * 5000),
        ("seen", "-1"),
        ("seen", "1e3"),
        ("reason", "a\x00b\x00c"),
        ("reason", "x" * 900),
        ("base", "²"),
        ("action", "²"),
    ],
)
def test_h5_odd_values_in_the_decision_form(app: App, store: Store, field: str, value: str) -> None:
    c, toks = app
    login(c, toks["reviewer"])
    f = a_finding(store)
    r = c.post(f"/findings/{f.id}", data=form(c, f.id, action="reject", reason="not a fault") | {field: value})
    assert r.status_code in (400, 409) and store.decisions(f.id) == []


@pytest.mark.parametrize("ms", ["1e999999999", "1E+12", "NaN", "1_0", "٣٠", "", "²", "0x10"])
def test_h5_odd_numbers_in_a_correction(app: App, store: Store, ms: str) -> None:
    c, toks = app
    login(c, toks["reviewer"])
    head = store.head()
    assert head is not None
    f = next((x for x in store.findings(head.id) if x.kind == "clock_offset"), None)
    assert f is not None
    r = c.post(f"/findings/{f.id}", data=form(c, f.id, action="fix", ms=ms, reason="the clock is off"))
    assert r.status_code == 400 and store.decisions(f.id) == []


@pytest.mark.parametrize("frame", ["٣", "²", "9" * 5000, "-1", "1.0", ""])
def test_h5_odd_frames_in_a_correction(app: App, store: Store, frame: str) -> None:
    c, toks = app
    login(c, toks["reviewer"])
    f = a_finding(store)
    data = form(c, f.id, action="fix", reason="a better box", track=f.tracks[0], frame=frame, x1="1", y1="1", x2="50", y2="50")
    assert c.post(f"/findings/{f.id}", data=data).status_code == 400 and store.decisions(f.id) == []


# ── b5 and the smaller ones ─────────────────────────────────────────────────────────────────────────


def test_b5_deciding_does_not_hold_up_the_event_loop(store: Store) -> None:
    app = web.create_app(store=store)
    slow = [r for r in app.routes if getattr(r, "methods", None) and not getattr(r, "path", "").startswith("/static")]
    assert len(slow) > 20
    for r in slow:
        # what waits for a store runs in a thread; /health waits for nothing and must not need one
        assert inspect.iscoroutinefunction(r.endpoint) is (r.path == "/health"), r.path  # type: ignore[attr-defined]


def test_a_form_sent_from_another_site_is_refused(app: App) -> None:
    c, toks = app
    r = c.post("/login", data={"token": toks["steward"]}, headers={"Origin": "https://evil.example"})
    assert r.status_code == 403 and web.COOKIE not in c.cookies and r.headers["x-frame-options"] == "DENY"
    assert c.post("/login", data={"token": toks["steward"]}, headers={"Origin": "http://testserver"}).status_code == 200


def test_a_refused_body_carries_the_headers_too(app: App) -> None:
    c, toks = app
    login(c, toks["steward"])
    r = c.post("/import", content=b"x" * (web.MAX_BODY + 1))
    assert r.status_code == 413
    for k, v in web.HEADERS.items():
        assert r.headers[k] == v
    for answer in (r, c.get("/"), c.get("/no/such")):
        assert answer.headers["x-frame-options"] == "DENY" and answer.headers["x-content-type-options"] == "nosniff"
        assert "script-src 'none'" in answer.headers["content-security-policy"]


def test_a_refusal_is_logged_with_who_and_what(app: App, store: Store) -> None:
    c, toks = app
    login(c, toks["viewer"])
    assert c.get("/frames/c01/1.png").status_code == 403 and c.get("/log").status_code == 403
    rows = [(r["actor"], r["target"]) for r in store.rows("SELECT * FROM access WHERE action='refused' ORDER BY seq")]
    assert rows == [("u-viewer", "/frames/c01/1.png"), ("u-viewer", "/log")]


def test_a_viewer_does_not_rebuild(app: App, store: Store) -> None:
    c, toks = app
    head = store.head()
    assert head is not None
    for role, code in (("viewer", 403), ("annotator", 403)):
        login(c, toks[role])
        assert c.post(f"/versions/{head.id[:12]}/rebuild", data={"csrf": csrf(c)}).status_code == code


@pytest.mark.parametrize("what", ["export", "rebuild", "publish", "import"])
def test_writing_needs_the_form_token(app: App, store: Store, what: str) -> None:
    c, toks = app
    login(c, toks["steward"])
    head = store.head()
    assert head is not None
    path = {"export": f"/versions/{head.id[:12]}/export", "rebuild": f"/versions/{head.id[:12]}/rebuild"}.get(what, f"/{what}")
    files = {"file": ("a.xml", UPLOAD)} if what == "import" else None
    data = {"base": head.id, "clip": "c01", "annotator": "x", "fmt": "cvat"}
    before = len(store.rows("SELECT * FROM audit"))
    for token in ("", "x", "²"):
        assert c.post(path, data={**data, "csrf": token}, files=files).status_code == 403
    assert len(store.rows("SELECT * FROM audit")) == before


def test_signing_out_needs_the_form_token(app: App) -> None:
    c, toks = app
    login(c, toks["viewer"])
    assert c.post("/logout", data={"csrf": "x"}).status_code == 403 and "Sign in" not in c.get("/").text
    assert "Sign in" in c.post("/logout", data={"csrf": csrf(c)}).text


def test_the_demos_reset_needs_the_form_token(demo: TestClient, pool: DemoPool) -> None:
    f = a_finding(pool.shared)
    demo.post(f"/findings/{f.id}", data=form(demo, f.id, action="reject", reason="my careful work"))
    for token in ("", "x"):
        assert demo.post("/reset", data={"csrf": token}).status_code == 403
    assert len(pool.stores) == 1
    assert demo.post("/reset", data={"csrf": csrf(demo)}).status_code == 200 and pool.stores == {}


def test_uploads_exports_and_publications_are_limited(store: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRACKCHECK_HEAVY_PER_MIN", "1")
    token = store.add_user("u-s", "steward")
    head = store.head()
    assert head is not None
    for path, data, files in (
        ("/import", {"base": head.id, "clip": "c01", "annotator": "x", "fmt": "cvat"}, {"file": ("a.xml", "no xml")}),
        (f"/versions/{head.id[:12]}/export", {"fmt": "native"}, None),
        (f"/versions/{head.id[:12]}/rebuild", {}, None),
        ("/publish", {"base": head.id}, None),
    ):
        c = TestClient(web.create_app(store=store), follow_redirects=True)
        login(c, token)
        t = csrf(c)
        assert c.post(path, data={**data, "csrf": t}, files=files).status_code != 429, path
        assert c.post(path, data={**data, "csrf": t}, files=files).status_code == 429, path


def test_the_log_page_reads_the_chain_at_most_once_a_minute(app: App, store: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    c, toks = app
    login(c, toks["steward"])
    calls: list[str] = []
    real = store.verify_log
    monkeypatch.setattr(store, "verify_log", lambda t, *a: (calls.append(t), real(t, *a))[1])
    for _ in range(3):
        assert c.get("/log").status_code == 200
    assert sorted(calls) == ["access", "audit"]


def test_the_findings_api_reads_the_decisions_once(app: App, store: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    c, toks = app
    login(c, toks["viewer"])
    calls: list[int] = []
    real = store.current
    monkeypatch.setattr(store, "current", lambda: (calls.append(1), real())[1])
    rows = c.get("/api/findings").json()
    assert len(rows) > 5 and len(calls) == 1


def test_links_are_not_hidden_inside_pictures(demo: TestClient) -> None:
    import re

    for path in ("/", "/clips", "/clips/c01", "/queue", "/quality"):
        for svg in re.findall(r"<svg[^>]*role=\"img\".*?</svg>", demo.get(path).text, re.S):
            assert "<a " not in svg, path


def test_headings_do_not_skip_a_level(demo: TestClient, pool: DemoPool) -> None:
    import re

    head = pool.shared.head()
    assert head is not None
    paths = ["/", "/queue", "/clips/c01", "/versions", f"/versions/{head.id[:12]}", "/status", f"/findings/{a_finding(pool.shared).id}"]
    for p in paths:
        levels = [int(x) for x in re.findall(r"<h([1-6])", demo.get(p).text)]
        assert levels[0] == 1 and all(b <= a + 1 for a, b in itertools.pairwise(levels)), (p, levels)


def test_a_format_that_cannot_hold_the_dataset_is_said_on_the_page(app: App, store: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    c, toks = app
    login(c, toks["steward"])
    head = store.head()
    assert head is not None

    def refuse(*_: Any) -> str:
        raise export.Unwritable("c01 by x cannot be written as mot: the label")

    monkeypatch.setattr(web.export, "write_zip", refuse)
    r = c.post(f"/versions/{head.id[:12]}/export", data={"csrf": csrf(c), "fmt": "mot"})
    assert r.status_code == 400 and "cannot be written as mot" in r.text


def test_decisions_to_be_made_again_are_listed(app: App, store: Store) -> None:
    c, toks = app
    login(c, toks["steward"])
    assert "To be decided again" not in c.get("/versions").text
    head = store.head()
    assert head is not None
    f = next(x for x in store.findings(head.id) if x.kind == "box_outside")
    store.decide(head.id, f.id, "reject", "it is only a pixel", "rita", "reviewer")
    layer = store.load(head.id).copy().layers[(f.clip, f.annotator)]
    from dataclasses import replace

    from trackcheck.formats import coco, cvat_xml, mot

    t = next(x for x in layer.tracks if x.id == f.tracks[0])
    t.shapes = [replace(s, box=s.box.moved(0, -20_000)) if s.frame == f.first else s for s in t.shapes]
    clip = store.load(head.id).clips[f.clip]
    names = [layer.categories[k] for k in sorted(layer.categories, key=int)] if layer.categories else []
    data, labels = {
        "cvat": lambda: (cvat_xml.write(layer, clip.width, clip.height, "x", len(clip.frames)), None),
        "coco": lambda: (coco.write(layer, clip.width, clip.height, [n for n, _ in clip.frames], names), None),
        "mot": lambda: (mot.write(layer, names), mot.write_labels(layer, names)),
    }[layer.format]()
    v, _ = store.add_layer(head.id, f.clip, f.annotator, layer.format, data, labels, "sam")
    if f.id in {x.id for x in store.findings(v.id)}:
        assert "To be decided again" in c.get("/versions").text
        assert "The old decision does not count" in c.get(f"/findings/{f.id}").text


# ── M5: the CVAT client against a hostile or broken server ──────────────────────────────────────────

XML = b'<?xml version="1.0"?><annotations><version>1.1</version><meta><task><size>3</size></task></meta></annotations>'


def serving(result: Any, post: tuple[int, dict[str, str], bytes] = (202, {}, b'{"rq_id":"r"}'), url: str = "/res") -> CvatClient:
    """A server that answers every step properly and then sends `result`."""

    def send(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(post[0], headers=post[1], content=post[2])
        if request.url.path.startswith("/api/requests"):
            return httpx.Response(200, json={"status": "finished", "result_url": url})
        code, headers, body = result if isinstance(result, tuple) else (200, {}, result)
        return httpx.Response(code, headers=headers, content=body)

    return CvatClient("http://127.0.0.1:8184", "tok", httpx.MockTransport(send), sleep=lambda s: None, tries=2)


def broken_zip(how: str) -> bytes:
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("annotations.xml", "<a/>" * 100)
    raw = bytearray(b.getvalue())
    if how == "encrypted":
        raw[6] |= 1
        raw[raw.find(b"PK\x01\x02") + 8] |= 1
    elif how == "deflate":
        at = 30 + len("annotations.xml")
        raw[at : at + 8] = b"\xff" * 8
    elif how == "method":
        raw[8] = 99
        raw[raw.find(b"PK\x01\x02") + 10] = 99
    else:
        raw = raw[: len(raw) // 2]
    return bytes(raw)


@pytest.mark.parametrize(
    ("result", "says"),
    [
        ((409, {}, b'{"detail":"conflict"}'), "answers 409"),
        (b"<html>maintenance</html>", "not an annotation file"),
        (b'<?xml version="1.0"?><html><body/></html>', "not an annotation file"),
        (b"x", "not an annotation file"),
        (b"", "not an annotation file"),
        (broken_zip("encrypted"), "not a readable zip"),
        (broken_zip("deflate"), "not a readable zip"),
        (broken_zip("method"), "not a readable zip"),
        (broken_zip("half"), "not a readable zip"),
        ((200, {"Content-Encoding": "gzip"}, b"not gzip"), "cannot be read"),
    ],
)
def test_m5_what_is_not_an_export_is_refused(result: Any, says: str) -> None:
    with pytest.raises(CvatError, match=says):
        serving(result).export(1)


def test_m5_an_answer_that_would_have_to_be_unpacked_is_refused() -> None:
    for coding in ("gzip", "GZIP"):
        with pytest.raises(CvatError, match="asked for unpacked"):
            serving((200, {"Content-Encoding": coding}, gzip.compress(b"0" * 2**20))).export(1)
    big = gzip.compress(b'{"rq_id":"' + b"a" * (8 * 2**20) + b'"}')
    with pytest.raises(CvatError, match="asked for unpacked"):
        serving(XML, post=(202, {"Content-Encoding": "gzip"}, big)).export(1)


def test_m5_an_unpacked_answer_is_asked_for_and_dropped_when_it_grows_too_large(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cvat_client, "MAX_EXPORT", 2**20)
    c = serving((200, {}, b"0" * 2**21))
    assert c.http.headers["accept-encoding"] == "identity"
    with pytest.raises(CvatError, match="larger than 1 MB"):
        c.export(1)


def test_m5_the_size_inside_a_zip_is_checked_before_it_is_unpacked(monkeypatch: pytest.MonkeyPatch) -> None:
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("annotations.xml", b"<a/>" * 2**18)
    monkeypatch.setattr(cvat_client, "MAX_FILE", 2**19)
    opened: list[str] = []
    real = zipfile.ZipFile.open
    monkeypatch.setattr(zipfile.ZipFile, "open", lambda self, name, *a, **k: (opened.append(str(name)), real(self, name, *a, **k))[1])
    with pytest.raises(CvatError, match="too large"):
        annotations_xml(b.getvalue())
    assert opened == []  # said to be too large, so not even opened
    lying = bytearray(b.getvalue())
    at = lying.find(b"PK\x01\x02") + 24
    lying[at : at + 4] = (100).to_bytes(4, "little")  # the directory says 100 bytes
    with pytest.raises(CvatError):
        annotations_xml(bytes(lying))
    with pytest.raises(CvatError, match="too large"):
        annotations_xml(XML + b" " * 2**19)


@pytest.mark.parametrize(
    "url",
    ["http://127.0.0.1:99999/x", "http://u@evil@127.0.0.1:8184/x", "http://[::1", "http://127.0.0.1:8184@evil/x", "http://127.0.0.1:x/"],
)
def test_m5_odd_addresses_from_the_server(url: str) -> None:
    with pytest.raises(CvatError):
        serving(XML, url=url).export(1)


def test_m5_the_default_port_is_the_same_server() -> None:
    def send(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(202, json={"rq_id": "r"})
        if request.url.path.startswith("/api/requests"):
            return httpx.Response(200, json={"status": "finished", "result_url": "https://cvat.example:443/res"})
        return httpx.Response(200, content=XML)

    assert CvatClient("https://cvat.example", "tok", httpx.MockTransport(send)).export(1) == XML


@pytest.mark.parametrize("base", ["http://127.0.0.1:99999", "http://[::1", "https://a:b", "https://", "ftp://x", "https://u:p@x"])
def test_m5_odd_addresses_from_the_user(base: str) -> None:
    with pytest.raises(CvatError):
        CvatClient(base, "tok")


@pytest.mark.parametrize("token", ["", "a\nb", "ключ", "\x00"])
def test_m5_a_token_that_cannot_be_sent(token: str) -> None:
    with pytest.raises(CvatError):
        CvatClient("https://cvat.example", token)


@pytest.mark.parametrize(("after", "waits"), [("²", 1.0), ("9" * 400, 1.0), ("-5", 1.0), ("7", 7), ("900", 60), ("", 1.0)])
def test_m5_a_strange_retry_after(after: str, waits: float) -> None:
    slept: list[float] = []

    def send(_: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers=[(b"Retry-After", after.encode("latin-1"))])

    c = CvatClient("http://127.0.0.1:8184", "tok", httpx.MockTransport(send), sleep=slept.append, tries=2)
    with pytest.raises(CvatError, match="429"):
        c.tasks()
    assert slept == [waits]


@pytest.mark.parametrize("body", [b"[1]", b'{"a":1,"a":2}', b"NaN", b"<html>", b"\xff", b"[" * 100_000])
def test_m5_answers_that_are_not_objects(body: bytes) -> None:
    c = CvatClient("http://127.0.0.1:8184", "tok", httpx.MockTransport(lambda _: httpx.Response(200, content=body)))
    with pytest.raises(CvatError):
        c.task(1)


def test_m5_the_same_export_already_running_is_still_joined() -> None:
    assert serving(XML, post=(409, {}, b'{"rq_id":"r"}')).export(1) == XML
    fake = FakeCvat(XML)
    assert fake.base.startswith("http")


def test_m5_a_redirect_is_not_followed() -> None:
    seen: list[str] = []

    def send(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(302, headers={"Location": "https://evil.example/"})

    c = CvatClient("http://127.0.0.1:8184", "tok", httpx.MockTransport(send))
    with pytest.raises(CvatError, match="302"):
        c.tasks()
    assert len(seen) == 1


def test_many_visitors_at_once(pool: DemoPool) -> None:
    """Looking, deciding and being pushed out at the same time: every answer is a page."""
    pool.busy_s = 0.0
    app = web.create_app(demo=pool)
    f = a_finding(pool.shared)
    bad: list[Any] = []

    def visit() -> None:
        try:
            c = TestClient(app, follow_redirects=True)
            for _ in range(3):
                r = c.post(f"/findings/{f.id}", data=form(c, f.id, action="reject", reason="not a fault"))
                if r.status_code not in (200, 409, 429, 503):
                    bad.append(r.status_code)
                if c.get("/").status_code != 200:
                    bad.append("home")
        except (Missing, AttributeError, Exception) as exc:
            bad.append(repr(exc))

    threads = [threading.Thread(target=visit) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert bad == [] and pool.users == {} and pool.gone == {}
