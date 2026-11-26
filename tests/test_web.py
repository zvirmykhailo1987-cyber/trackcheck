# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
from __future__ import annotations

import io
import re
import shutil
import zipfile
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from webhelp import a_finding, csrf, form, login

from trackcheck import web
from trackcheck.demo import MARK, DemoPool
from trackcheck.store import Store

PUBLIC = ["/", "/queue", "/clips", "/agreement", "/versions", "/quality", "/status"]


# ── everybody ───────────────────────────────────────────────────────────────────────────────────


def test_every_page_has_the_headers_and_no_script(demo: TestClient, pool: DemoPool) -> None:
    head = pool.shared.head()
    assert head is not None
    paths = [
        *PUBLIC,
        f"/versions/{head.id[:12]}",
        "/clips/c01",
        "/clips/c01?f=5&layer=ann-a",
        "/clips/c01?f=-99",
        "/queue?state=all",
        "/queue?kind=teleport&clip=c02&conf=sure&page_n=99",
    ]
    paths += [f"/findings/{f.id}" for f in pool.shared.findings(head.id)]
    for p in paths:
        r = demo.get(p)
        assert r.status_code == 200, p
        csp = r.headers["content-security-policy"]
        assert "script-src 'none'" in csp and "frame-ancestors 'none'" in csp and "unsafe" not in csp
        assert r.headers["x-content-type-options"] == "nosniff" and r.headers["cache-control"] == "no-store"
        assert "<script" not in r.text and " style=" not in r.text and "javascript:" not in r.text
        assert not re.search(r"https?://(?!www\.w3\.org)", r.text), p


def test_filters_do_not_trust_their_values(demo: TestClient) -> None:
    for q in ("kind=<script>", "clip=../../x", "conf='%20OR%201=1", "state=nope", "page_n=-5", "page_n=1000000"):
        assert demo.get(f"/queue?{q}").status_code == 200
    assert demo.get("/queue?page_n=x").status_code == 400


@pytest.mark.parametrize(
    "path",
    [
        "/no/such",
        "/findings/f-zzz",
        "/clips/zzz",
        "/versions/zzzzzz",
        "/versions/%2e%2e",
        "/frames/c01/999.png",
        "/frames/zz/1.png",
        "/frames/c01/-5.png",
    ],
)
def test_unknown_things_are_a_404_page(demo: TestClient, path: str) -> None:
    r = demo.get(path)
    assert r.status_code == 404 and "overview" in r.text.lower()


def test_api_speaks_json_also_when_it_fails(demo: TestClient) -> None:
    s = demo.get("/api/summary").json()
    rows = demo.get("/api/findings").json()
    assert s["findings"] == len(rows) and sum(s["kinds"].values()) == len(rows)
    assert demo.get(f"/api/findings/{rows[0]['id']}").json()["state"] == "open"
    assert {r["kind"] for r in demo.get("/api/findings?kind=leakage").json()} <= {"leakage"}
    assert demo.get("/api/findings/nope").json() == {"error": "There is no such finding in the current version."}
    assert demo.get("/api/nope").status_code == 404
    assert demo.get("/health").json()["ok"] is True


def test_text_from_files_is_escaped(store: Store, app: tuple[TestClient, dict[str, str]]) -> None:
    c, toks = app
    evil = b"1,1,10,10,50,50,1,1,1\n2,1,10,10,50,50,1,1,1\n3,1,10,10,50,50,1,1,1\n"
    head = store.head()
    assert head is not None
    v, _ = store.add_layer(head.id, "c01", "ann-evil", "mot", evil, b"<img src=x onerror=alert(1)>\n", "sam")
    login(c, toks["reviewer"])
    f = next(f for f in store.findings(v.id) if f.annotator == "ann-evil" and f.kind == "schema_drift")
    for p in (f"/findings/{f.id}", "/queue?state=all", "/clips/c01?layer=ann-evil", f"/versions/{v.id[:12]}", "/"):
        page = c.get(p).text
        assert "<img src=x" not in page
    assert "&lt;img src=x" in c.get(f"/findings/{f.id}").text


# ── signing in, roles ───────────────────────────────────────────────────────────────────────────


def test_without_a_session_there_is_nothing(app: tuple[TestClient, dict[str, str]]) -> None:
    c, toks = app
    for p in [*PUBLIC, "/log", "/import", "/frames/c01/1.png", "/findings/x"]:
        r = c.get(p, follow_redirects=False)
        assert r.status_code == 303 and r.headers["location"] == "/login", p
    assert c.get("/api/summary").status_code == 401
    assert c.post("/publish").status_code in (200, 303) and "Sign in" in c.post("/publish").text
    assert c.post("/login", data={"token": "wrong"}).status_code == 401
    assert c.post("/login", data={"token": toks["viewer"][:-1]}).status_code == 401


def test_session_cookie_is_protected_and_ends(app: tuple[TestClient, dict[str, str]], store: Store) -> None:
    c, toks = app
    r = c.post("/login", data={"token": toks["viewer"]}, follow_redirects=False)
    cookie = r.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie
    assert c.get("/").status_code == 200
    token = csrf(c)
    assert c.post("/logout", data={"csrf": "x"}).status_code == 403
    c.post("/logout", data={"csrf": token})
    assert c.get("/", follow_redirects=False).status_code == 303
    assert [r["action"] for r in store.rows("SELECT action FROM access WHERE actor='u-viewer'")] == ["login"]


def test_login_attempts_are_limited(app: tuple[TestClient, dict[str, str]]) -> None:
    c, _ = app
    codes = [c.post("/login", data={"token": "x"}).status_code for _ in range(12)]
    assert codes[0] == 401 and codes[-1] == 429


ROLE_TABLE = [
    ("viewer", {"/frames/c01/1.png": 403, "/log": 403, "/import": 403}),
    ("annotator", {"/frames/c01/1.png": 200, "/log": 403, "/import": 403}),
    ("reviewer", {"/frames/c01/1.png": 200, "/log": 403, "/import": 403}),
    ("steward", {"/frames/c01/1.png": 200, "/log": 200, "/import": 200}),
]


@pytest.mark.parametrize(("role", "want"), ROLE_TABLE)
def test_each_role_gets_what_it_may(app: tuple[TestClient, dict[str, str]], store: Store, role: str, want: dict[str, int]) -> None:
    c, toks = app
    login(c, toks[role])
    for path, code in want.items():
        assert c.get(path).status_code == code, (role, path)
    refused = [r["target"] for r in store.rows("SELECT target FROM access WHERE action='refused'")]
    assert sorted(refused) == sorted(p for p, code in want.items() if code == 403)
    f = a_finding(store)
    data = (
        form(c, f.id, action="reject", reason="a real situation")
        if role == "reviewer"
        else {"csrf": csrf(c), "action": "reject", "reason": "x y z", "base": store.head().id, "seen": "0"}
    )  # type: ignore[union-attr]
    assert c.post(f"/findings/{f.id}", data=data).status_code == (200 if role == "reviewer" else 403)
    assert c.post("/publish", data={"csrf": csrf(c), "base": store.head().id}).status_code == (400 if role == "steward" else 403)  # type: ignore[union-attr]
    export = c.post(f"/versions/{store.head().id[:12]}/export", data={"csrf": csrf(c), "fmt": "mot"})  # type: ignore[union-attr]
    assert export.status_code == (200 if role == "steward" else 403)


def test_a_viewer_sees_numbers_but_no_picture(app: tuple[TestClient, dict[str, str]], store: Store) -> None:
    c, toks = app
    login(c, toks["viewer"])
    page = c.get(f"/findings/{a_finding(store).id}").text
    assert "<image" not in page and "picture hidden for this role" in page and "Reviewers decide" in page
    assert "<image" not in c.get("/clips/c01").text
    assert store.rows("SELECT 1 FROM access WHERE action IN ('frame','finding.view','frames.view')") == []


def test_every_picture_is_logged_with_who_and_which(app: tuple[TestClient, dict[str, str]], store: Store) -> None:
    c, toks = app
    login(c, toks["reviewer"])
    page = c.get(f"/findings/{a_finding(store).id}").text
    pics = re.findall(r'href="(/frames/[^"]+)"', page)
    assert pics
    for p in pics:
        r = c.get(p)
        assert r.status_code == 200 and r.content[:4] == b"\x89PNG" and r.headers["cache-control"] == "no-store"
    rows = store.rows("SELECT actor, target FROM access WHERE action='frame'")
    assert [f"/frames/{r['target']}.png" for r in rows] == pics and {r["actor"] for r in rows} == {"u-reviewer"}
    assert store.verify_log("access") == ""


def test_own_annotations_cannot_be_decided_in_the_console(app: tuple[TestClient, dict[str, str]], store: Store) -> None:
    c, _ = app
    f = a_finding(store)
    token = store.add_user(f"{f.annotator}x", "reviewer")
    store.db.execute("UPDATE users SET name=? WHERE name=?", (f.annotator, f"{f.annotator}x")) if store.role(
        f.annotator
    ) is None else store.db.execute(
        "UPDATE users SET role='reviewer', token=(SELECT token FROM users WHERE name=?) WHERE name=?",
        (f"{f.annotator}x", f.annotator),
    )
    store.db.execute("DELETE FROM users WHERE name=?", (f"{f.annotator}x",))
    login(c, token)
    assert "This is your own annotation" in c.get(f"/findings/{f.id}").text
    r = c.post(
        f"/findings/{f.id}",
        data={"csrf": csrf(c), "base": store.head().id, "seen": "0", "action": "reject", "reason": "it is fine"},
    )  # type: ignore[union-attr]
    assert r.status_code == 403 and store.decisions() == []


# ── forms ───────────────────────────────────────────────────────────────────────────────────────


def test_forms_need_their_token(app: tuple[TestClient, dict[str, str]], store: Store) -> None:
    c, toks = app
    f = a_finding(store)
    login(c, toks["reviewer"])
    good = form(c, f.id, action="reject", reason="a real situation")
    for token in ("", "x", good["csrf"][:-1]):
        assert c.post(f"/findings/{f.id}", data={**good, "csrf": token}).status_code == 403
    other = TestClient(c.app, follow_redirects=True)
    login(other, toks["steward"])
    assert other.post("/publish", data={"csrf": good["csrf"], "base": good["base"]}).status_code == 403  # somebody else's token
    assert store.decisions() == []


def test_decisions_through_the_form(app: tuple[TestClient, dict[str, str]], store: Store) -> None:
    c, toks = app
    login(c, toks["reviewer"])
    f = a_finding(store)
    for bad, says in (
        ({"action": "accept", "reason": "x"}, "reason of 3"),
        ({"action": "explode", "reason": "because"}, "unknown action"),
        ({"action": "fix", "reason": "because"}, "incomplete"),
    ):
        r = c.post(f"/findings/{f.id}", data=form(c, f.id, proposal="line", **bad))
        assert r.status_code == 400 and says in r.text
    r = c.post(f"/findings/{f.id}", data=form(c, f.id, action="accept", reason="seen in the pictures", proposal="line"))
    assert r.status_code == 200 and "To be applied" in r.text and "u-reviewer" in r.text
    stale = {**form(c, f.id), "seen": "0", "action": "reject", "reason": "changed my mind"}
    assert c.post(f"/findings/{f.id}", data=stale).status_code == 409
    old = {**form(c, f.id), "base": "0" * 64, "action": "reject", "reason": "changed my mind"}
    assert c.post(f"/findings/{f.id}", data=old).status_code == 409
    r = c.post(f"/findings/{f.id}", data=form(c, f.id, action="undo", reason="a slip"))
    assert r.status_code == 200 and "Taken back" in r.text
    r = c.post(f"/findings/{f.id}", data=form(c, f.id, action="accept", reason="known, leave it", proposal="none"))
    assert "Known issue" in r.text
    assert [d.action for d in store.decisions()] == ["accept", "undo", "accept"]


def test_manual_corrections_of_every_kind(app: tuple[TestClient, dict[str, str]], store: Store) -> None:
    c, toks = app
    login(c, toks["reviewer"])
    head = store.head()
    assert head is not None
    done = {}
    for f in store.findings(head.id):
        extra: dict[str, str] = {}
        if f.kind == "schema_drift" and f.tracks:
            extra = {"label": "roller"}
        elif f.kind == "leakage":
            extra = {"clip": f.key, "split": "train"}
        elif f.kind == "clock_offset":
            extra = {"ms": "-12.5"}
        elif f.kind == "id_switch" and f.fix and f.fix[0]["op"] == "swap":
            extra = {"first": str(f.first), "last": str(f.last)}
        elif f.kind in ("track_gap", "teleport"):
            extra = {"track": f.tracks[0], "frame": str(f.first), "x1": "10", "y1": "20.25", "x2": "60", "y2": "50"}
        else:
            continue
        r = c.post(f"/findings/{f.id}", data=form(c, f.id, action="fix", reason="measured by hand", **extra))
        assert r.status_code == 200, (f.kind, r.text[:500])
        done[f.kind] = store.current()[f.id].ops[0]
    assert done["track_gap"]["box"] == [1000, 2025, 6000, 5000]
    assert done["clock_offset"]["us"] == -12_500
    assert done["schema_drift"]["label"] == "roller" and done["leakage"]["split"] == "train"


@pytest.mark.parametrize("extra", [{"x1": "a"}, {"x1": "nan"}, {"x1": "99999"}, {"frame": "x"}, {"frame": "99999"}, {"x1": "70"}, {}])
def test_manual_boxes_that_make_no_sense(app: tuple[TestClient, dict[str, str]], store: Store, extra: dict[str, str]) -> None:
    c, toks = app
    login(c, toks["reviewer"])
    f = a_finding(store)
    good = {"track": f.tracks[0], "frame": str(f.first), "x1": "10", "y1": "20", "x2": "60", "y2": "50"}
    r = c.post(f"/findings/{f.id}", data=form(c, f.id, action="fix", reason="measured", **({**good, **extra} if extra else {})))
    assert r.status_code == 400 and store.decisions() == []


def test_uploads(app: tuple[TestClient, dict[str, str]], store: Store) -> None:
    c, toks = app
    login(c, toks["steward"])
    page = c.get("/import").text
    base = {
        "csrf": csrf(c, "/import"),
        "base": re.search(r'name="base" value="(\w+)"', page).group(1),
        "clip": "c01",
        "annotator": "ann-c",
        "fmt": "mot",
    }  # type: ignore[union-attr]
    up = lambda data, labels=b"gripper\n", **kw: c.post(
        "/import", data={**base, **kw}, files={"file": ("gt.txt", data), "labels": ("labels.txt", labels)}
    )
    r = up(b"garbage\n1,1,1\n")
    assert r.status_code == 422 and "line 1" in r.text and "line 2" in r.text
    assert store.rows("SELECT action FROM audit ORDER BY seq DESC LIMIT 1")[0]["action"] == "import.refused"
    assert up(b"1,1,1,1,9,9,1,1,1", clip="zz").status_code == 400
    assert up(b"1,1,1,1,9,9,1,1,1", annotator="../x").status_code == 400
    assert up(b"1,1,1,1,9,9,1,1,1", base="0" * 64).status_code == 409
    assert up(b"1,1,1,1,9,9,1,1,1", csrf="x").status_code == 403
    r = c.post("/import", data=base)
    assert r.status_code == 400
    r = up(b"1,1,10,10,90,90,1,1,1\n2,1,10,10,90,90,1,1,1\n")
    assert r.status_code == 200 and "The file was read" in r.text and len(store.versions()) == 2
    xml = b'<!DOCTYPE a [<!ENTITY x SYSTEM "file:///etc/passwd">]><annotations>&x;</annotations>'
    r = c.post("/import", data={**base, "base": store.head().id, "fmt": "cvat"}, files={"file": ("a.xml", xml)})  # type: ignore[union-attr]
    assert r.status_code == 422 and "refused" in r.text and "root:" not in r.text


def test_bodies_over_the_limit_are_refused_declared_or_not(app: tuple[TestClient, dict[str, str]]) -> None:
    c, toks = app
    login(c, toks["steward"])
    big = b"x" * (web.MAX_BODY + 1)
    assert c.post("/import", data={"csrf": "x"}, files={"file": ("a", big)}).status_code == 413

    def stream() -> Any:
        for _ in range(8):
            yield b"x" * (1 << 20)

    assert c.post("/import", content=stream(), headers={"content-type": "application/octet-stream"}).status_code == 413


def test_export_download_and_rebuild_page(app: tuple[TestClient, dict[str, str]], store: Store) -> None:
    c, toks = app
    login(c, toks["steward"])
    vid = store.head().id[:12]  # type: ignore[union-attr]
    a = c.post(f"/versions/{vid}/export", data={"csrf": csrf(c), "fmt": "cvat"})
    b = c.post(f"/versions/{vid}/export", data={"csrf": csrf(c), "fmt": "cvat"})
    assert a.content == b.content and a.headers["content-disposition"].endswith(f'{vid}-cvat.zip"')
    assert "SHA256SUMS" in zipfile.ZipFile(io.BytesIO(a.content)).namelist()
    assert c.post(f"/versions/{vid}/export", data={"csrf": csrf(c), "fmt": "yolo"}).status_code == 400
    r = c.post(f"/versions/{vid}/rebuild", data={"csrf": csrf(c)})
    assert "every byte is the same" in r.text
    assert [x["action"] for x in store.rows("SELECT action FROM audit ORDER BY seq DESC LIMIT 3")] == [
        "version.rebuild",
        "version.export",
        "version.export",
    ]


def test_rate_limits(store: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRACKCHECK_READS_PER_MIN", "5")
    c = TestClient(web.create_app(store=store))
    codes = [c.get("/login").status_code for _ in range(7)]
    assert codes == [200] * 5 + [429] * 2 and c.get("/health").status_code == 200
    limiter = web.RateLimiter(2, 10, max_keys=2)
    assert [limiter.allow("a", t) for t in (0, 1, 2, 10.5)] == [True, True, False, True]
    for k in "bcd":
        limiter.allow(k, 0)
    assert len(limiter.hits) == 2


def test_an_empty_store_says_what_to_do(tmp_path: Path) -> None:
    st = Store(tmp_path)
    token = st.add_user("sam", "steward")
    c = TestClient(web.create_app(store=st))
    login(c, token)
    for p in ("/", "/queue", "/clips", "/agreement"):
        assert "trackcheck init" in c.get(p).text
    for p in ("/versions", "/status", "/log", "/import", "/quality"):
        assert c.get(p).status_code == 200
    assert c.get("/api/summary").status_code == 404 and c.get("/api/findings").json() == []


# ── the demo ────────────────────────────────────────────────────────────────────────────────────


def test_visitors_do_not_see_each_others_decisions(demo: TestClient, pool: DemoPool) -> None:
    other = TestClient(demo.app, follow_redirects=True)
    f = a_finding(pool.shared)
    r = demo.post(f"/findings/{f.id}", data=form(demo, f.id, action="reject", reason="a real situation"))
    assert r.status_code == 200 and "False alarm" in r.text
    assert "Nobody has decided yet" in other.get(f"/findings/{f.id}").text
    assert pool.shared.decisions() == [] and len(pool.stores) == 1
    assert demo.post("/reset", data={"csrf": csrf(demo, "/status")}).status_code == 200
    assert "Nobody has decided yet" in demo.get(f"/findings/{f.id}").text and len(pool.stores) == 0


def test_looking_makes_no_private_copy_and_writes_nothing(demo: TestClient, pool: DemoPool) -> None:
    before = len(pool.shared.rows("SELECT 1 FROM access")), len(pool.shared.rows("SELECT 1 FROM audit"))
    for p in [*PUBLIC, "/clips/c01", "/frames/c01/1.png", f"/findings/{a_finding(pool.shared).id}"]:
        demo.get(p)
    assert len(pool.stores) == 0
    assert (len(pool.shared.rows("SELECT 1 FROM access")), len(pool.shared.rows("SELECT 1 FROM audit"))) == before


def test_roles_can_be_tried_and_the_whole_way_works_for_one_visitor(demo: TestClient, pool: DemoPool) -> None:
    f = a_finding(pool.shared)
    demo.post(f"/findings/{f.id}", data=form(demo, f.id, action="accept", reason="seen in the pictures", proposal="line"))
    assert demo.get("/log").status_code == 403
    demo.post("/role", data={"csrf": csrf(demo), "role": "steward"})
    page = demo.get("/versions").text
    assert "1 accepted correction" in page
    base = re.search(r'name="base" value="(\w+)"', page).group(1)  # type: ignore[union-attr]
    r = demo.post("/publish", data={"csrf": csrf(demo), "base": base, "note": "my version"})
    assert r.status_code == 200 and "my version" in r.text and "gone" in r.text
    assert "chain is whole" in demo.get("/log").text
    demo.post("/role", data={"csrf": csrf(demo), "role": "god"})
    assert "steward" in demo.get("/").text
    assert demo.post("/role", data={"csrf": "x", "role": "viewer"}).status_code == 403
    assert len(pool.shared.versions()) == 1


def test_visits_are_limited_and_expire(pool: DemoPool) -> None:
    sids = [pool.new_id() for _ in range(5)]
    pool.busy_s = 0.0
    for s in sids:
        pool.own(s)
    assert len(pool.stores) == 3 and not (pool.sessions_dir / sids[0]).exists()
    pool.ttl_s = -1
    pool.own(pool.new_id())
    assert len(pool.stores) == 1
    assert DemoPool.valid("a" * 32) and not DemoPool.valid("../../x") and not DemoPool.valid("")
    for i in range(5100):
        pool.set_role(f"{i:032x}", "viewer")
    assert len(pool.roles) == 5000 and pool.role("zz") == "reviewer"


def test_a_made_up_session_cookie_is_replaced(demo: TestClient) -> None:
    demo.cookies.set(web.COOKIE, "../../../etc")
    r = demo.get("/")
    assert r.status_code == 200 and re.search(rf"{web.COOKIE}=[0-9a-f]{{32}}", r.headers["set-cookie"])


def test_demo_has_no_sign_in_and_tokens_have_no_role_switch(demo: TestClient, app: tuple[TestClient, dict[str, str]]) -> None:
    assert demo.get("/login", follow_redirects=False).headers["location"] == "/"
    assert demo.post("/login", data={"token": "x"}).status_code == 404
    c, toks = app
    login(c, toks["viewer"])
    for p in ("/role", "/reset"):
        assert c.post(p, data={"csrf": csrf(c), "role": "steward"}).status_code == 404


def test_old_session_folders_are_cleared_at_start(template: Path, tmp_path: Path) -> None:
    old = tmp_path / "sessions" / ("a" * 32)
    old.mkdir(parents=True)
    (old / MARK).write_text("x")
    shutil.copyfile(template / "state.db", tmp_path / "state.db")
    pool = DemoPool(tmp_path, tmp_path / "sessions")
    assert [p.name for p in pool.sessions_dir.iterdir()] == ["_template"]


def test_the_demo_template_is_deterministic_and_has_a_history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from trackcheck import demo

    monkeypatch.setattr(demo, "FRAMES", 70)
    monkeypatch.setattr(demo, "CLIPS", 3)
    ids = []
    for name in ("a", "b"):
        demo.build_demo(tmp_path / name)
        st = Store(tmp_path / name / "store")
        ids.append([v.id for v in st.versions()])
        assert st.verify() == [] and [r["name"] for r in st.rows("SELECT name FROM users ORDER BY name")] == [
            "ann-a",
            "rita",
            "sam",
            "vera",
        ]
        assert sorted(p.name for p in (tmp_path / name).iterdir()) == ["store"]
        st.close()
    assert ids[0] == ids[1] and ids[0]


def test_the_server_builds_its_demo_when_there_is_none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from trackcheck import demo

    monkeypatch.setattr(demo, "FRAMES", 70)
    monkeypatch.setattr(demo, "CLIPS", 2)
    monkeypatch.setenv("TRACKCHECK_DEMO", "1")
    monkeypatch.setenv("TRACKCHECK_DEMO_DIR", str(tmp_path / "d"))
    c = TestClient(web.create_app())
    assert c.get("/health").json() == {"ok": True, "version": web.__version__, "dataset": True, "demo": True}
    monkeypatch.setenv("TRACKCHECK_DEMO", "0")
    monkeypatch.setenv("TRACKCHECK_STORE", str(tmp_path / "s"))
    assert TestClient(web.create_app()).get("/health").json()["dataset"] is False
