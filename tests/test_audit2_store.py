# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""What a second audit found in the store, and the places its changes to the code went unnoticed."""

from __future__ import annotations

import sqlite3
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from test_audit_store import bad_box, boxes, one, small, walk, worked, xml, yes

from trackcheck import cli, edits, subject
from trackcheck.model import Finding, Sample, sha
from trackcheck.store import Conflict, Store, StoreError

KEY = "kept outside"


def raw(root: Path) -> sqlite3.Connection:
    """Somebody who can write the file."""
    db = sqlite3.connect(root / "state.db", isolation_level=None)
    for (name,) in db.execute("select name from sqlite_master where type='trigger'").fetchall():
        db.execute(f"drop trigger {name}")
    return db


# ── H6: what a key shows, and what only an anchor does ──────────────────────────────────────────────


def test_h6_a_log_whose_end_was_taken_away_is_shown_by_its_anchor_and_by_nothing_else(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TRACKCHECK_LOG_KEY", KEY)
    st, v1, v2 = worked(tmp_path)
    st.access("rita", "frame", "c/1")
    st.access("rita", "frame", "c/2")
    audit, access = st.anchor("audit"), st.anchor("access")
    assert st.verify(audit, access) == []
    db = raw(st.root)
    last = db.execute("select max(seq) from audit").fetchone()[0]
    db.execute("delete from audit where seq>=?", (last - 1,))
    db.execute("delete from published")
    db.execute("delete from decisions where seq=2")
    db.execute("update heads set version=?", (v1,))
    db.execute("delete from versions where id=?", (v2,))
    db.execute("delete from access where seq>=1")
    db.close()
    cut = Store(st.root)
    assert cut.verify() == []  # the key alone does not show it: this is the limit that the README states
    assert len(cut.verify(audit, access)) == 2 and "access log" in cut.verify("", access)[0]
    assert "audit log" in cut.verify(audit)[0]


def test_h6_the_command_prints_both_anchors_and_takes_them_back(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    st, _, _ = worked(tmp_path)
    st.access("rita", "frame", "c/1")
    assert cli.run(["verify", str(st.root)]) == 0
    out = capsys.readouterr().out
    audit, access = out.split("--anchor ")[1].split()[0], out.split("--access-anchor ")[1].split()[0]
    assert cli.run(["verify", str(st.root), "--anchor", audit, "--access-anchor", access]) == 0
    raw(st.root).execute("delete from access")
    assert cli.run(["verify", str(st.root), "--anchor", audit]) == 0
    assert cli.run(["verify", str(st.root), "--anchor", audit, "--access-anchor", access]) == 1


def test_h6_an_anchor_taken_before_the_first_entry_is_no_complaint(tmp_path: Path) -> None:
    st, _, _ = worked(tmp_path)
    assert st.anchor("access") == "0:" and st.verify("", "0:") == []


def test_h6_a_planted_token_and_a_planted_session_are_shown(tmp_path: Path) -> None:
    st, _, _ = worked(tmp_path)
    token = st.add_user("rita", "reviewer")
    hit = st.login(token)
    assert hit is not None and st.session(hit[1]) and st.verify() == []
    db = raw(st.root)
    db.execute("insert into sessions values(?,?,?,?)", (sha(b"raw"), "rita", "c", 9 * 10**18))
    assert st.session("raw") is not None and [p for p in st.verify() if p.startswith("sessions")]
    db.execute("delete from sessions where token=?", (sha(b"raw"),))
    db.execute("update sessions set user='sam'")
    assert [p for p in st.verify() if p.startswith("sessions")]
    db.execute("delete from sessions")
    assert st.verify() == []
    db.execute("update users set token=? where name='sam'", (sha(b"mine"),))
    db.close()
    assert st.login("mine") is not None and [p for p in st.verify() if p.startswith("users")]


# ── changes of the code that no test noticed ────────────────────────────────────────────────────────


def test_s_a_head_moves_forward_only_under_the_table_itself(tmp_path: Path) -> None:
    st, v1, _ = worked(tmp_path)
    with pytest.raises(sqlite3.DatabaseError):
        st.db.execute("UPDATE heads SET version=?", (v1,))


def test_s_a_file_is_not_kept_when_the_dataset_changed_while_it_was_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    st, v1 = small(tmp_path, xml(boxes(1, bad_box(walk(20), 50))))
    yes(st, one(st, "box_outside"))
    from trackcheck import store as mod

    real = mod.dm.read_layer

    def publish_meanwhile(*a: Any, **k: Any) -> Any:
        monkeypatch.setattr(mod.dm, "read_layer", real)
        st.publish(v1, "sam", "steward")
        return real(*a, **k)

    monkeypatch.setattr(mod.dm, "read_layer", publish_meanwhile)
    body = xml(boxes(1, walk(33)))
    with pytest.raises(Conflict):
        st.add_layer(v1, "c", "pat", "cvat", body, None, "sam")
    assert not st.objects.has(sha(body))


def test_s_a_whole_file_counts_against_the_limit_before_it_is_copied(tmp_path: Path) -> None:
    from trackcheck.store import Objects

    objects = Objects(tmp_path / "o", limit=1000)
    (tmp_path / "big").write_bytes(b"x" * 2000)
    with pytest.raises(StoreError):
        objects.put_file(tmp_path / "big")
    assert not [p for p in (tmp_path / "o").rglob("*") if p.is_file()]


def test_s_a_change_that_does_not_fit_is_refused_when_it_is_decided(tmp_path: Path) -> None:
    st, v1 = small(tmp_path, xml(boxes(1, bad_box(walk(20), 50))))
    f = one(st, "box_outside")
    op = {**f.fix[0], "frame": 100_000}
    with pytest.raises((StoreError, edits.OpError)):
        st.decide(v1, f.id, "fix", "somewhere else", "rita", "reviewer", [op])
    assert st.decisions() == []


def test_s_the_same_change_from_two_findings_is_made_once(tmp_path: Path) -> None:
    st, v1 = small(tmp_path, xml(boxes(1, bad_box(walk(20), 50)), boxes(2, bad_box(walk(250), 20))))
    f, g = (x for x in st.findings(v1) if x.kind == "box_outside")
    op = {"op": "delete_shape", "clip": "c", "annotator": "pat", "track": f.tracks[0], "frame": 70}
    for x in (f, g):  # deleting it twice would not fit
        st.decide(v1, x.id, "fix", "both need it", "rita", "reviewer", [op])
    v2, blocked = st.publish(v1, "sam", "steward")
    assert blocked == [] and [len(g["ops"]) for g in st.manifest(v2.id)["op"]["groups"]] == [1, 0]


CLAIMS: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
    (
        "copied records",
        {"op": "copy_shapes", "track": "A", "from": "pat", "from_track": "B", "first": 10, "last": 20},
        {"op": "set_box", "track": "A", "frame": 15, "box": [0, 0, 100, 100]},
    ),
    ("clocks", {"op": "shift_kinematics", "us": 1000}, {"op": "shift_kinematics", "us": 2000}),
    ("splits", {"op": "move_clip", "split": "train"}, {"op": "move_clip", "split": "test"}),
    (
        "ids",
        {"op": "swap", "a": "A", "b": "B", "first": 0, "last": 9},
        {"op": "relabel", "track": "A", "label": "a"},
    ),
    ("joined tracks", {"op": "join", "into": "A", "from": "B"}, {"op": "relabel", "track": "B", "label": "a"}),
    ("numberings", {"op": "recategorise", "map": {"1": "a"}}, {"op": "recategorise", "map": {"2": "a"}}),
]


@pytest.mark.parametrize(("what", "first", "second"), CLAIMS, ids=[c[0] for c in CLAIMS])
def test_e_two_wishes_for_one_place_are_noticed_whichever_comes_first(
    tmp_path: Path, what: str, first: dict[str, Any], second: dict[str, Any]
) -> None:
    st, v1 = small(tmp_path, xml(boxes(1, walk(20)), boxes(2, walk(250))))
    ds = st.load(v1)
    ids = {n: t.id for n, t in zip("AB", ds.layers[("c", "pat")].tracks, strict=True)}

    def made(op: dict[str, Any]) -> dict[str, Any]:
        out = {k: ids.get(v, v) if isinstance(v, str) else v for k, v in op.items()} | {"clip": "c"}
        return out if op["op"] in ("shift_kinematics", "move_clip") else out | {"annotator": "pat"}

    for a, b in ((first, second), (second, first)):
        taken: dict[edits.Cell, str] = {}
        assert edits.conflict(ds, taken, [made(a)]) == ""
        assert edits.conflict(ds, dict(taken), [made(a)]) == ""  # the same wish twice is no conflict
        assert edits.conflict(ds, taken, [made(b)]) != "", what


def with_more(tmp_path: Path) -> tuple[Any, Finding]:
    st, v1 = small(tmp_path, xml(boxes(1, bad_box(walk(20), 50)), boxes(2, walk(250))))
    ds = st.load(v1).copy()
    ds.kinematics["c"] = [Sample(i * 1000, "A1", i, i, 0) for i in range(50)]
    la = ds.layers[("c", "pat")]
    ds.layers[("c", "quinn")] = replace(la, annotator="quinn", tracks=[replace(t, shapes=list(t.shapes)) for t in la.tracks])
    ds.clips["d"] = replace(ds.clips["c"], id="d")
    return ds, one(st, "box_outside")


def moved(ds: Any, who: str, frame: int) -> Any:
    out = ds.copy()
    t = out.layers[("c", who)].tracks[0]
    t.shapes = [replace(s, box=s.box.moved(7, 0)) if s.frame == frame else s for s in t.shapes]
    return out


def test_s_what_a_decision_is_about_reaches_a_little_around_it(tmp_path: Path) -> None:
    ds, f = with_more(tmp_path)
    now = subject.subject(ds, f)
    for frame, changed in ((50, True), (52, True), (47, True), (60, False)):
        assert (subject.subject(moved(ds, "pat", frame), f) != now) is changed, frame


def test_s_a_disagreement_is_about_both_annotators(tmp_path: Path) -> None:
    ds, f = with_more(tmp_path)
    g = replace(f, kind="disagreement", key="quinn|label")
    assert subject.subject(moved(ds, "quinn", 50), g) != subject.subject(ds, g)
    assert subject.subject(moved(ds, "quinn", 50), f) == subject.subject(ds, f)  # a box outside is about one


def test_s_a_clock_is_about_the_kinematics(tmp_path: Path) -> None:
    ds, f = with_more(tmp_path)
    g = replace(f, kind="clock_offset", annotator="", tracks=(), first=-1, last=-1)
    other = ds.copy()
    other.kinematics["c"] = [*ds.kinematics["c"][:-1], Sample(49_000, "A1", 99, 99, 0)]
    assert subject.subject(other, g) != subject.subject(ds, g)


def test_s_a_leak_is_about_both_clips(tmp_path: Path) -> None:
    ds, f = with_more(tmp_path)
    g = replace(f, kind="leakage", annotator="", tracks=(), first=-1, last=-1, key="d")
    other = ds.copy()
    other.clips["d"] = replace(ds.clips["d"], split="test")
    assert subject.subject(other, g) != subject.subject(ds, g)


def test_s_what_a_change_touches_is_everything_it_takes_from(tmp_path: Path) -> None:
    ds, _ = with_more(tmp_path)
    a, b = (t.id for t in ds.layers[("c", "pat")].tracks)
    join = [{"op": "join", "clip": "c", "annotator": "pat", "into": a, "from": b}]
    other = ds.copy()
    t = other.layers[("c", "pat")].tracks[1]
    t.shapes = [replace(s, box=s.box.moved(7, 0)) for s in t.shapes]
    assert subject.touched(other, join) != subject.touched(ds, join)
    for op in ({"op": "shift_kinematics", "clip": "c", "us": 5}, {"op": "move_clip", "clip": "c", "split": "test"}):
        other = ds.copy()
        other.clips["c"] = replace(ds.clips["c"], split="val")
        other.kin_shift["c"] = 77
        assert subject.touched(other, [op]) != subject.touched(ds, [op]), op["op"]


def test_s_verify_reads_the_media_and_the_manifests(tmp_path: Path) -> None:
    st, _, v2 = worked(tmp_path)
    assert st.verify() == []
    db = raw(st.root)
    db.execute("update versions set content=? where id=?", ("0" * 64, v2))
    db.close()
    assert any("content hash" in p for p in st.verify())


def test_s_verify_follows_the_parents(tmp_path: Path) -> None:
    st, _, v2 = worked(tmp_path)
    db = raw(st.root)
    db.execute("update versions set parent=NULL where id=?", (v2,))
    db.close()
    assert any("another thing" in p or "something else" in p for p in st.verify())


def test_s_verify_notices_a_chain_that_does_not_follow(tmp_path: Path) -> None:
    from trackcheck.store import _chain

    st, _, _ = worked(tmp_path)
    db = raw(st.root)
    r = st.rows("SELECT * FROM audit WHERE seq=2")[0]
    other = "f" * 64
    h = _chain(b"", other, r["seq"], r["ts"], r["actor"], r["action"], r["target"], r["detail"])
    db.execute("update audit set prev=?, hash=? where seq=2", (other, h))
    db.close()
    assert "entry 2 was changed" in st.verify_log("audit")


def test_m_the_annotator_whose_work_a_change_is_made_on_cannot_undo_it(tmp_path: Path) -> None:
    from trackcheck.store import NotAllowed

    data = xml(boxes(1, walk(20)))
    st, v1 = small(tmp_path, data)
    v2, _ = st.add_layer(v1, "c", "quinn", "cvat", xml(boxes(1, [(a + 25, b, c + 25, d) for a, b, c, d in walk(20)])), None, "sam")
    f = next(x for x in st.findings(v2.id) if x.kind == "disagreement")
    g = replace(f, kind="track_gap", annotator="pat", key="")  # a finding about pat alone, with a change of quinn's layer
    st._reports.clear()
    st.findings(v2.id)
    st._reports[v2.id] = ([g], [], {g.id: "x"})
    quinn = st.load(v2.id).layers[("c", "quinn")].tracks[0].id
    op = {"op": "delete_shape", "clip": "c", "annotator": "quinn", "track": quinn, "frame": 3}
    d = st.decide(v2.id, g.id, "fix", "quinn is wrong", "rita", "reviewer", [op])
    with pytest.raises(NotAllowed):
        st.decide(v2.id, g.id, "undo", "I was right", "Quinn", "reviewer", seen=d.seq)
    assert st.decide(v2.id, g.id, "undo", "rita changed her mind", "rita", "reviewer", seen=d.seq).action == "undo"
