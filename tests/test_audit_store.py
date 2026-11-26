# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""What an independent audit found in the store. The name of a test starts with the item it keeps closed."""

from __future__ import annotations

import io
import json
import os
import sqlite3
import subprocess
import sys
import threading
import zipfile
from pathlib import Path
from typing import Any

import pytest

from trackcheck import detect, export
from trackcheck import store as store_mod
from trackcheck.dataset import build
from trackcheck.model import Box, Finding, canonical_json, with_box
from trackcheck.store import Conflict, NotAllowed, Store, StoreError

FRAMES = b"frame,t_us\n" + b"".join(b"%d,%d\n" % (i, i * 40_000) for i in range(100))


def boxes(tid: int, xs: list[tuple[float, float, float, float]]) -> str:
    rows = "".join(f'<box frame="{i}" xtl="{a:.2f}" ytl="{b:.2f}" xbr="{c:.2f}" ybr="{d:.2f}"/>' for i, (a, b, c, d) in enumerate(xs))
    return f'<track id="{tid}" label="a">{rows}</track>'


def xml(*tracks: str) -> bytes:
    return f"<annotations><version>1.1</version><meta><task><size>100</size></task></meta>{''.join(tracks)}</annotations>".encode()


def manifest(**more: Any) -> bytes:
    clip = {"id": "c", "recording": "r", "split": "train", "width": 480, "height": 270, "frames": "f"}
    clip |= {"annotations": [{"format": "cvat", "path": "a", "annotator": "pat"}], **more}
    return json.dumps({"format": "trackcheck/dataset/1", "name": "x", "labels": {"a": {}}, "clips": [clip]}).encode()


def walk(x: float, n: int = 100, y: float = 100) -> list[tuple[float, float, float, float]]:
    return [(x + i * 0.2, y, x + 60 + i * 0.2, y + 50) for i in range(n)]


def small(tmp: Path, data: bytes, **more: Any) -> tuple[Store, str]:
    src = tmp / "src"
    src.mkdir(parents=True)
    (src / "f").write_bytes(FRAMES)
    (src / "a").write_bytes(data)
    (src / "dataset.json").write_bytes(manifest(**more))
    st = Store(tmp / "store")
    st.add_user("sam", "steward")
    return st, st.import_folder(src, "sam").id


def bad_box(xs: list[tuple[float, float, float, float]], at: int, low: float = 400) -> list[tuple[float, float, float, float]]:
    return [(*x[:3], low) if i == at else x for i, x in enumerate(xs)]


def one(st: Store, kind: str) -> Finding:
    head = st.head()
    assert head is not None
    (f,) = [x for x in st.findings(head.id) if x.kind == kind]
    return f


def yes(st: Store, f: Finding, who: str = "rita") -> Any:
    head = st.head()
    assert head is not None
    last = st.decisions(f.id)
    return st.decide(head.id, f.id, "accept", "seen in the picture", who, "reviewer", seen=last[-1].seq if last else 0)


# ── C2, C3, H6: a decision is about data, not about an id ───────────────────────────────────────────


def test_c2_a_correction_is_not_put_on_data_imported_since(tmp_path: Path) -> None:
    st, v1 = small(tmp_path, xml(boxes(1, bad_box(walk(20), 50))))
    f = one(st, "box_outside")
    yes(st, f)
    # the annotator delivers again: another box, still too low, so the finding has the same id
    v2, _ = st.add_layer(v1, "c", "pat", "cvat", xml(boxes(1, bad_box(walk(90), 50))), None, "sam")
    assert one(st, "box_outside").id == f.id
    assert st.pending() == [] and [d.finding for d in st.outdated()] == [f.id]
    assert st.state(st.current().get(f.id)) == "open"
    with pytest.raises(StoreError, match="no accepted changes"):
        st.publish(v2.id, "sam", "steward")
    yes(st, one(st, "box_outside"), "rob")  # looked at again: now it counts
    v3, blocked = st.publish(v2.id, "sam", "steward")
    assert blocked == [] and one_box(st, v3.id, 50).y2 == 15_000 and one_box(st, v3.id, 50).x1 > 9_000


def one_box(st: Store, vid: str, frame: int) -> Box:
    layer = st.load(vid).layers[("c", "pat")]
    return next(s.box for s in layer.tracks[0].shapes if s.frame == frame)


def test_c2_a_decision_about_a_finding_that_is_gone_is_not_published(tmp_path: Path) -> None:
    st, v1 = small(tmp_path, xml(boxes(1, bad_box(walk(20), 50))))
    yes(st, one(st, "box_outside"))
    v2, _ = st.add_layer(v1, "c", "pat", "cvat", xml(boxes(1, walk(20))), None, "sam")
    assert [f for f in st.findings(v2.id) if f.kind == "box_outside"] == []
    assert st.pending() == [] and st.outdated() == []
    with pytest.raises(StoreError):
        st.publish(v2.id, "sam", "steward")


def test_c2_data_that_changed_under_an_accepted_fix_blocks_it_at_publication(tmp_path: Path) -> None:
    """The finding and its neighbourhood are the same, but the correction reaches further than the finding."""
    st, v1 = small(tmp_path, xml(boxes(1, bad_box(walk(20), 50))))
    f = one(st, "box_outside")
    far = {"op": "set_box", "clip": "c", "annotator": "pat", "track": f.tracks[0], "frame": 90, "box": [3000, 3000, 9000, 9000]}
    st.decide(v1, f.id, "fix", "also the end", "rita", "reviewer", [*f.fix, far])
    changed = [x if i != 90 else (200, 20, 260, 70) for i, x in enumerate(bad_box(walk(20), 50))]
    v2, _ = st.add_layer(v1, "c", "pat", "cvat", xml(boxes(1, changed)), None, "sam")
    assert len(st.pending()) == 1  # the finding itself is unchanged
    with pytest.raises(StoreError, match="not the data it was made for"):
        st.publish(v2.id, "sam", "steward")


def test_c3_a_decision_taken_back_while_the_version_is_made_is_not_published(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    st, v1 = small(tmp_path, xml(boxes(1, bad_box(walk(20), 50))))
    f = one(st, "box_outside")
    d = yes(st, f)
    real = detect.run

    def slow(ds: Any) -> Any:
        second = Store(tmp_path / "store")
        second.decide(v1, f.id, "undo", "I was wrong", "rita", "reviewer", seen=d.seq)
        second.close()
        return real(ds)

    monkeypatch.setattr(store_mod.detect, "run", slow)
    with pytest.raises(Conflict, match="decision was changed"):
        st.publish(v1, "sam", "steward")
    head = st.head()
    assert head is not None and head.id == v1 and st.rows("SELECT * FROM published") == [] and st.verify() == []


def test_c3_one_decision_cannot_get_into_two_versions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    st, v1 = small(tmp_path, xml(boxes(1, bad_box(walk(20), 50))))
    yes(st, one(st, "box_outside"))
    real, done = detect.run, []

    def slow(ds: Any) -> Any:
        rep = real(ds)
        if not done:
            done.append(1)
            second = Store(tmp_path / "store")
            second.publish(v1, "sam", "steward")
            second.close()
        return rep

    monkeypatch.setattr(store_mod.detect, "run", slow)
    with pytest.raises(Conflict):
        st.publish(v1, "sam", "steward")
    assert len(st.versions()) == 2 and st.verify() == []


def test_h6_a_rejection_does_not_hide_another_fault_at_the_same_place(tmp_path: Path) -> None:
    st, v1 = small(tmp_path, xml(boxes(1, bad_box(walk(20), 50, 273))))  # 3 px too low
    f = one(st, "box_outside")
    st.decide(v1, f.id, "reject", "3 px past the edge is fine", "rita", "reviewer")
    assert st.state(st.current()[f.id]) == "rejected"
    v2, _ = st.add_layer(v1, "c", "pat", "cvat", xml(boxes(1, bad_box(walk(20), 50, 90_000))), None, "sam")
    again = one(st, "box_outside")
    assert again.id == f.id and st.state(st.current().get(f.id)) == "open"
    assert [d.action for d in st.outdated()] == ["reject"] and v2.parent == v1


def test_h6_a_rejection_is_about_the_records_it_was_made_on(tmp_path: Path) -> None:
    """The finding and its proposal are the same to the letter; only the boxes are others."""
    odd = boxes(1, walk(20)).replace('label="a"', 'label="zz"')
    st, v1 = small(tmp_path, xml(odd))
    f = one(st, "schema_drift")
    st.decide(v1, f.id, "reject", "agreed with the team", "rita", "reviewer")
    st.add_layer(v1, "c", "pat", "cvat", xml(boxes(1, walk(200)).replace('label="a"', 'label="zz"')), None, "sam")
    assert one(st, "schema_drift") == f
    assert st.state(st.current().get(f.id)) == "open" and [d.finding for d in st.outdated()] == [f.id]


def test_h6_a_rejection_survives_what_does_not_touch_it(tmp_path: Path) -> None:
    st, v1 = small(tmp_path, xml(boxes(1, bad_box(walk(20), 50, 273)), boxes(2, walk(250))))
    f = one(st, "box_outside")
    st.decide(v1, f.id, "reject", "3 px past the edge is fine", "rita", "reviewer")
    other = walk(250)
    other[10] = (200, 20, 260, 70)
    st.add_layer(v1, "c", "pat", "cvat", xml(boxes(1, bad_box(walk(20), 50, 273)), boxes(2, other)), None, "sam")
    assert st.state(st.current()[f.id]) == "rejected" and st.outdated() == []


# ── C4: several corrections in one version ──────────────────────────────────────────────────────────


def test_c4_a_box_goes_to_the_tool_it_was_drawn_for_when_ids_are_exchanged_too(tmp_path: Path) -> None:
    sw = range(40, 61)
    left = lambda i: 20 + i * 0.2
    right = lambda i: 300 + i * 0.2
    a = [((right if i in sw else left)(i), 100, (right if i in sw else left)(i) + 60, 400 if i == 50 else 150) for i in range(100)]
    b = [((left if i in sw else right)(i), 100, (left if i in sw else right)(i) + 60, 150) for i in range(100)]
    for order in ((0, 1), (1, 0)):
        st, v1 = small(tmp_path / str(order), xml(boxes(1, a), boxes(2, b)))
        todo = [one(st, "id_switch"), one(st, "box_outside")]
        for k in order:
            yes(st, todo[k])
        v2, blocked = st.publish(v1, "sam", "steward")
        assert blocked == []
        for t in st.load(v2.id).layers[("c", "pat")].tracks:
            xs = [s.box.x1 for s in t.visible()]
            assert max(xs) - min(xs) < 3_000, "a track jumps from one tool to the other"
            assert all(s.box.y2 == 15_000 for s in t.visible())
        assert [f.kind for f in st.findings(v2.id)] == [] and st.rebuild(v2.id)["same"]


def test_c4_corrections_that_want_different_things_of_one_place_are_not_merged(tmp_path: Path) -> None:
    st, v1 = small(tmp_path, xml(boxes(1, bad_box(walk(20), 50)), boxes(2, bad_box(walk(250), 20))))
    f, g = (x for x in st.findings(v1) if x.kind == "box_outside")
    mine = {"op": "set_box", "clip": "c", "annotator": "pat", "track": f.tracks[0], "frame": f.first, "box": [100, 100, 900, 900]}
    st.decide(v1, g.id, "fix", "another idea for the same box", "rita", "reviewer", [mine])
    yes(st, f, "rob")
    v2, blocked = st.publish(v1, "sam", "steward")
    assert [b["finding"] for b in blocked] == [f.id] and "something else" in blocked[0]["why"]
    track = st.load(v2.id).layers[("c", "pat")].track(f.tracks[0])
    assert track is not None and [s.box for s in track.shapes if s.frame == f.first] == [Box(100, 100, 900, 900)]


def test_c4_the_same_change_asked_for_twice_is_made_once(tmp_path: Path) -> None:
    st, v1 = small(tmp_path, xml(boxes(1, bad_box(walk(20), 50)), boxes(2, bad_box(walk(250), 20))))
    f, g = (x for x in st.findings(v1) if x.kind == "box_outside")
    yes(st, f)
    st.decide(v1, g.id, "fix", "both at once", "rob", "reviewer", [*g.fix, *f.fix])
    v2, blocked = st.publish(v1, "sam", "steward")
    assert blocked == [] and [x.kind for x in st.findings(v2.id)] == [] and st.rebuild(v2.id)["same"]


def test_c4_a_contradictory_correction_is_refused_at_once(tmp_path: Path) -> None:
    st, v1 = small(tmp_path, xml(boxes(1, bad_box(walk(20), 50))))
    f = one(st, "box_outside")
    op = {"op": "set_box", "clip": "c", "annotator": "pat", "track": f.tracks[0], "frame": 50, "box": [100, 100, 900, 900]}
    with pytest.raises(StoreError, match="contradicts itself"):
        st.decide(v1, f.id, "fix", "two boxes", "rita", "reviewer", [op, {**op, "box": [100, 100, 900, 800]}])
    assert st.decisions() == []


# ── C5: labels outside the clip ─────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("lo", "hi", "want"), [(0, 100, None), (1, 101, (100, 100)), (0, 102, (100, 101)), (0, 150, (100, 149)), (101, 150, (101, 149))]
)
def test_c5_labels_beyond_the_last_frame_are_reported(lo: int, hi: int, want: tuple[int, int] | None) -> None:
    rows = "".join(f'<box frame="{i}" xtl="{10 + i}" ytl="10" xbr="{90 + i}" ybr="60"/>' for i in range(lo, hi))
    data = xml(f'<track id="0" label="a">{rows}</track>')
    found = [f for f in detect.run(build(manifest(), lambda k: {"f": FRAMES, "a": data}[k])).findings if f.kind == "missing_frame"]
    assert [(f.first, f.last, f.confidence) for f in found] == ([(*want, "sure")] if want else [])


def test_c5_a_label_inside_a_hole_of_the_frame_numbers_is_one_finding() -> None:
    frames = b"frame,t_us\n" + b"".join(b"%d,%d\n" % (i, i * 40_000) for i in range(100) if i not in (40, 41))
    ds = build(manifest(), lambda k: {"f": frames, "a": xml(boxes(1, walk(20)))}[k])
    assert [(f.first, f.last) for f in detect.run(ds).findings if f.kind == "missing_frame"] == [(40, 41)]


# ── H2: nobody decides about their own work ─────────────────────────────────────────────────────────


def two_annotators(tmp_path: Path) -> tuple[Store, str, Finding]:
    st, v1 = small(tmp_path, xml(boxes(1, walk(20))))
    other = [x if not 30 <= i < 60 else (x[0] + 40, x[1] + 20, x[2] + 40, x[3] + 20) for i, x in enumerate(walk(20))]
    v2, _ = st.add_layer(v1, "c", "quinn", "cvat", xml(boxes(1, other)), None, "sam")
    return st, v2.id, one(st, "disagreement")


@pytest.mark.parametrize("who", ["pat", "quinn", "Pat", "QUINN"])
def test_h2_neither_side_of_a_disagreement_decides_it(tmp_path: Path, who: str) -> None:
    st, v, f = two_annotators(tmp_path)
    for action in ("accept", "reject"):
        with pytest.raises(NotAllowed, match="annotator of the work"):
            st.decide(v, f.id, action, "mine is right", who, "reviewer")
    st.decide(v, f.id, "reject", "both are fine", "rita", "reviewer")


def test_h2_a_fix_may_not_change_the_deciders_own_layer(tmp_path: Path) -> None:
    st, v1 = small(tmp_path, xml(boxes(1, bad_box(walk(20), 50))))
    v2, _ = st.add_layer(v1, "c", "quinn", "cvat", xml(boxes(1, walk(250))), None, "sam")
    f = one(st, "box_outside")  # pat's
    mine = st.load(v2.id).layers[("c", "quinn")].tracks[0].id
    op = {"op": "set_box", "clip": "c", "annotator": "quinn", "track": mine, "frame": 5, "box": [100, 100, 900, 900]}
    with pytest.raises(NotAllowed):
        st.decide(v2.id, f.id, "fix", "while I am here", "quinn", "reviewer", [op])
    assert st.decisions() == []


def test_h2_names_that_only_look_different_are_refused(tmp_path: Path) -> None:
    st, v1 = small(tmp_path, xml(boxes(1, bad_box(walk(20), 50))))
    st.add_user("rita", "reviewer")
    for name in ("rita\n", "Rita", "RITA", " rita", "pat\n", ""):
        with pytest.raises(StoreError):
            st.add_user(name, "reviewer")
    for who in ("pat\n", "Pat", "new\n"):
        with pytest.raises(StoreError):
            st.add_layer(v1, "c", who, "cvat", xml(boxes(1, walk(250))), None, "sam")
    f = one(st, "box_outside")
    with pytest.raises(NotAllowed):
        st.decide(v1, f.id, "reject", "own work", "PAT", "reviewer")
    v2, _ = st.add_layer(v1, "c", "Zoe", "cvat", xml(boxes(1, bad_box(walk(250), 20))), None, "sam")
    g = next(x for x in st.findings(v2.id) if x.annotator == "Zoe")
    with pytest.raises(NotAllowed):
        st.decide(v2.id, g.id, "reject", "own work", "zoe", "reviewer")


# ── H3: the logs and the tables ─────────────────────────────────────────────────────────────────────


def worked(tmp_path: Path) -> tuple[Store, str, str]:
    st, v1 = small(tmp_path, xml(boxes(1, bad_box(walk(20), 50)), boxes(2, bad_box(walk(250), 20))))
    f, g = (x for x in st.findings(v1) if x.kind == "box_outside")
    st.decide(v1, f.id, "reject", "a careful reason", "rita", "reviewer")
    yes(st, g)
    v2, _ = st.publish(v1, "sam", "steward")
    assert st.verify() == []
    return st, v1, v2.id


REPLACED = [
    "INSERT OR REPLACE INTO decisions SELECT seq,finding,version,'accept',ops,'no look',user,ts,subject,touched FROM decisions WHERE seq=1",
    "INSERT OR REPLACE INTO versions SELECT id,seq,dataset,parent,content,kind,report,'mallory',0,note FROM versions WHERE seq=2",
    "INSERT OR REPLACE INTO audit SELECT seq,ts,'mallory',action,target,detail,prev,hash FROM audit WHERE seq=1",
    "INSERT OR REPLACE INTO access VALUES(1,1,'x','y','z','{}','','')",
    "INSERT OR REPLACE INTO published SELECT decision,(SELECT id FROM versions WHERE seq=1) FROM published",
    "INSERT OR REPLACE INTO decisions SELECT 99,finding,version,action,ops,reason,user,ts,subject,touched FROM decisions WHERE seq=1",
    "UPDATE heads SET version=(SELECT id FROM versions WHERE seq=1)",
    "DELETE FROM heads",
    "INSERT OR REPLACE INTO heads SELECT dataset,(SELECT id FROM versions WHERE seq=1) FROM heads",
]


@pytest.mark.parametrize("sql", REPLACED)
def test_h3_a_row_cannot_be_replaced(tmp_path: Path, sql: str) -> None:
    st, _, _ = worked(tmp_path)
    if "access" in sql:
        st.access("rita", "frame", "c/1")
    with pytest.raises(sqlite3.IntegrityError):
        st.db.execute(sql)
    assert st.verify() == []


def tampered(st: Store, *sql: str) -> list[str]:
    """What verify says after somebody with the file switched the triggers off first."""
    db = sqlite3.connect(st.root / "state.db", isolation_level=None)
    for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='trigger'").fetchall():
        db.execute(f"DROP TRIGGER {name}")
    for s in sql:
        db.execute(s)
    db.close()
    st._reports.clear()
    return st.verify()


@pytest.mark.parametrize(
    ("sql", "says"),
    [
        ("UPDATE decisions SET reason='no look' WHERE seq=1", "decision 1: the row was changed"),
        ("UPDATE decisions SET user='mallory' WHERE seq=2", "decision 2: the row was changed"),
        ("UPDATE decisions SET ops='[]' WHERE seq=2", "decision 2: the row was changed"),
        ("UPDATE decisions SET subject='x' WHERE seq=1", "decision 1: the row was changed"),
        ("DELETE FROM decisions WHERE seq=1", "decision 1: the audit log has it"),
        (
            "INSERT INTO decisions SELECT 3,finding,version,action,ops,reason,user,ts,subject,touched FROM decisions WHERE seq=1",
            "decision 3",
        ),
        ("UPDATE versions SET author='mallory' WHERE seq=2", "the row was changed"),
        ("UPDATE versions SET report=(SELECT report FROM versions WHERE seq=1) WHERE seq=2", "the row was changed"),
        ("UPDATE versions SET ts=0 WHERE seq=1", "the row was changed"),
        ("DELETE FROM published", "published: the table differs"),
        ("UPDATE heads SET version=(SELECT id FROM versions WHERE seq=1)", "head: it is not the last version"),
        ("UPDATE users SET role='reviewer'", "users: the table differs"),
        ("INSERT INTO users VALUES('mallory','steward','x',1)", "users: the table differs"),
    ],
)
def test_h3_a_changed_table_is_found(tmp_path: Path, sql: str, says: str) -> None:
    st, _, _ = worked(tmp_path)
    assert any(says in p for p in tampered(st, sql))


def test_h3_a_rewritten_chain_needs_the_key(tmp_path: Path) -> None:
    (tmp_path / "s").mkdir()
    for key, hidden in (("", True), ("a key kept elsewhere", False)):
        root = tmp_path / f"s-{len(key)}"
        st = Store(root, key=key)
        for i in range(4):
            st.access("rita", "frame", f"c/{i}")
        db = sqlite3.connect(root / "state.db", isolation_level=None)
        for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='trigger'").fetchall():
            db.execute(f"DROP TRIGGER {name}")
        prev = "0" * 64
        for seq, ts, _, action, target, detail in db.execute("SELECT seq,ts,actor,action,target,detail FROM access").fetchall():
            made = store_mod._chain(b"", prev, seq, ts, "nobody", action, target, detail)
            db.execute("UPDATE access SET actor='nobody', prev=?, hash=? WHERE seq=?", (prev, made, seq))
            prev = made
        db.close()
        assert (st.verify_log("access") == "") is hidden  # without a key a rewritten chain is whole in itself ...


def test_h3_an_anchor_kept_elsewhere_shows_a_rewritten_chain(tmp_path: Path) -> None:
    st, _, _ = worked(tmp_path)
    kept = st.anchor("audit")
    st.audit("sam", "later", "x")
    assert st.verify(kept) == []
    last = dict(st.rows("SELECT * FROM audit ORDER BY seq DESC LIMIT 1")[0])
    for seq in (last["seq"], last["seq"] - 1):
        row = dict(st.rows("SELECT * FROM audit WHERE seq=?", seq)[0])
        forged = store_mod._chain(b"", row["prev"], seq, row["ts"], "mallory", row["action"], row["target"], row["detail"])
        tampered(st, f"UPDATE audit SET actor='mallory', hash='{forged}' WHERE seq={seq}")
    got = st.verify(kept)
    assert any("changed" in p or "rewritten" in p for p in got)
    whole, _, _ = worked(tmp_path / "whole")
    assert "of the anchor is missing" in whole.verify_log("audit", "999:abc")
    assert "not the one the anchor" in whole.verify_log("audit", "2:abc")


def test_h3_verify_reads_what_a_version_was_made_from(tmp_path: Path) -> None:
    st, v1, _ = worked(tmp_path)
    op = st.manifest(v1)["op"]
    for h in (op["manifest"], op["files"]["a"], op["files"]["f"]):
        p = st.objects.path(h)
        kept = p.read_bytes()
        p.write_bytes(b"damaged")
        assert any(v1[:12] in x and "damaged" in x for x in st.verify())
        p.unlink()
        assert any(v1[:12] in x and "missing" in x for x in st.verify())
        p.write_bytes(kept)
    assert st.verify() == []


def test_h3_a_store_of_another_build_is_refused(tmp_path: Path) -> None:
    db = sqlite3.connect(tmp_path / "state.db")
    db.execute("CREATE TABLE decisions(seq INTEGER PRIMARY KEY)")
    db.commit()
    db.close()
    with pytest.raises(StoreError, match="another build"):
        Store(tmp_path)


# ── H8, a6, M14: files and threads ──────────────────────────────────────────────────────────────────


def held(st: Store) -> int:
    return sum(p.stat().st_size for p in (st.root / "objects").rglob("*") if p.is_file())


def test_h8_a_refused_upload_leaves_no_file(tmp_path: Path) -> None:
    st, v1 = small(tmp_path, xml(boxes(1, walk(20))))
    before = held(st)
    big = xml(boxes(1, walk(20))) + b"<!--" + b"x" * 50_000 + b"-->"  # the same annotations in another file
    with pytest.raises(Conflict, match="nothing changed"):
        st.add_layer(v1, "c", "pat", "cvat", big, None, "sam")
    with pytest.raises(Conflict):
        st.add_layer("0" * 64, "c", "pat", "cvat", xml(boxes(1, walk(30))), None, "sam")
    assert held(st) == before


def test_h8_a_copy_may_only_grow_so_far(tmp_path: Path) -> None:
    small(tmp_path, xml(boxes(1, walk(20))))
    st = Store(tmp_path / "store", limit=60_000)
    head = st.head()
    assert head is not None
    with pytest.raises(StoreError, match="used up"):
        for i in range(20):
            head, _ = st.add_layer(head.id, "c", f"n{i}", "cvat", xml(boxes(1, walk(20 + i))) + b" " * 9_000, None, "sam")
    assert held(st) < 200_000 and st.verify() == []


def test_a6_many_threads_may_read_many_versions(tmp_path: Path) -> None:
    st, v = small(tmp_path, xml(boxes(1, walk(20))))
    for i in range(10):
        v = st.add_layer(v, "c", f"n{i}", "cvat", xml(boxes(1, walk(20 + i))), None, "sam")[0].id
    ids = [x.id for x in st.versions()]
    errors: list[BaseException] = []

    def read() -> None:
        try:
            for _ in range(25):
                for i in ids:
                    st.findings(i)
        except BaseException as exc:
            errors.append(exc)

    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        threads = [threading.Thread(target=read) for _ in range(12)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        sys.setswitchinterval(old)
    assert errors == []


def test_m14_two_processes_may_store_the_same_object(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    objects = store_mod.Objects(tmp_path)
    real = os.replace
    target = {"made": False}

    def busy(a: Any, b: Any) -> None:
        if not target["made"]:
            target["made"] = True
            raise PermissionError("in use")
        real(a, b)

    monkeypatch.setattr(store_mod.os, "replace", busy)
    h = objects.put(b"one")
    assert objects.get(h) == b"one"  # tried again

    def never(a: Any, b: Any) -> None:
        Path(b).write_bytes(Path(a).read_bytes())  # the other process was first
        raise PermissionError("in use")

    monkeypatch.setattr(store_mod.os, "replace", never)
    h = objects.put(b"two")
    assert objects.get(h) == b"two" and not list(tmp_path.rglob(".tmp-*"))

    def refuse(_a: Any, _b: Any) -> None:
        raise PermissionError("read-only")

    monkeypatch.setattr(store_mod.os, "replace", refuse)
    with pytest.raises(PermissionError):
        objects.put(b"three")
    assert not list(tmp_path.rglob(".tmp-*"))


def test_objects_reach_the_disk_before_they_get_their_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []
    real_sync, real_replace = os.fsync, os.replace
    monkeypatch.setattr(store_mod.os, "fsync", lambda fd: (seen.append("sync"), real_sync(fd)))
    monkeypatch.setattr(store_mod.os, "replace", lambda a, b: (seen.append("name"), real_replace(a, b)))
    store_mod.Objects(tmp_path).put(b"x")
    assert seen == ["sync", "name"]


def test_a_disabled_user_has_no_session_left(tmp_path: Path) -> None:
    st = Store(tmp_path)
    st.add_user("rita", "reviewer")
    raw = st.open_session("rita", 3600)
    st.disable_user("rita")
    assert st.session(raw) is None and st.rows("SELECT * FROM sessions") == []


# ── M1, M2, M8: exports ─────────────────────────────────────────────────────────────────────────────


def zipped(st: Store, vid: str, fmt: str = "native") -> bytes:
    out = io.BytesIO()
    export.write_zip(st, st.version(vid), fmt, out)
    return out.getvalue()


def test_m1_the_export_of_a_version_never_changes(tmp_path: Path) -> None:
    st, v1 = small(tmp_path, xml(boxes(1, bad_box(walk(20), 50)), boxes(2, bad_box(walk(250), 20))))
    f, g = (x for x in st.findings(v1) if x.kind == "box_outside")
    before = {fmt: zipped(st, v1, fmt) for fmt in export.FORMATS}
    st.decide(v1, f.id, "reject", "not a fault", "rita", "reviewer")
    yes(st, g)
    st.publish(v1, "sam", "steward")
    assert {fmt: zipped(st, v1, fmt) for fmt in export.FORMATS} == before


def test_m2_what_a_format_cannot_hold_is_listed_in_the_export(tmp_path: Path) -> None:
    track = (
        '<track id="7" label="a" group_id="3"><box frame="0" xtl="1" ytl="1" xbr="60" ybr="50" z_order="4">'
        '<attribute name="mood">calm</attribute></box>'
        '<box frame="1" xtl="1" ytl="1" xbr="60" ybr="50" outside="1"/></track>'
    )
    st, v1 = small(tmp_path, xml(track, boxes(8, walk(250))))
    text = {}
    for fmt in export.FORMATS:
        with zipfile.ZipFile(io.BytesIO(zipped(st, v1, fmt))) as z:
            text[fmt] = z.read("LOSSES.txt").decode()
            if fmt == "native":
                made = z.read("clips/c/pat.xml").decode()
    assert 'z_order="4"' in made and 'group_id="3"' in made and "calm" in made and "say everything" in text["native"]
    assert "say everything" in text["cvat"]
    assert "the z_order of a record" in text["coco"] and "outside the view" in text["coco"] and "group_id" in text["coco"]
    assert "attribute 'mood'" in text["mot"] and "outside the view" in text["mot"]


def test_the_digest_covers_the_list_of_losses(tmp_path: Path) -> None:
    st, v1 = small(tmp_path, xml(boxes(1, walk(20))))
    with zipfile.ZipFile(io.BytesIO(zipped(st, v1))) as z:
        assert b"LOSSES.txt" in z.read("SHA256SUMS")


# ── the store's own rules, as another process sees them ─────────────────────────────────────────────


def test_a_crash_between_the_files_and_the_row_leaves_the_old_version(tmp_path: Path) -> None:
    st, v1 = small(tmp_path, xml(boxes(1, bad_box(walk(20), 50))))
    yes(st, one(st, "box_outside"))
    st.close()
    code = f"from trackcheck.store import Store; s = Store(__import__('pathlib').Path({str(tmp_path / 'store')!r})); s.publish({v1!r}, 'sam', 'steward')"
    env = {**os.environ, "TRACKCHECK_CRASH": "before_commit", "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    assert subprocess.run([sys.executable, "-c", code], env=env, check=False).returncode == 42
    again = Store(tmp_path / "store")
    head = again.head()
    assert head is not None and head.id == v1 and len(again.pending()) == 1 and again.verify() == []


def test_a_decision_needs_the_version_it_was_made_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The head moves between the check and the write."""
    st, v1 = small(tmp_path, xml(boxes(1, bad_box(walk(20), 50))))
    f = one(st, "box_outside")
    real = st.subjects

    def late(vid: str) -> dict[str, str]:
        monkeypatch.setattr(st, "subjects", real)
        second = Store(tmp_path / "store")
        second.add_layer(v1, "c", "quinn", "cvat", xml(boxes(1, walk(250))), None, "sam")
        second.close()
        return real(vid)

    monkeypatch.setattr(st, "subjects", late)
    with pytest.raises(Conflict):
        st.decide(v1, f.id, "reject", "not a fault", "rita", "reviewer")
    assert st.decisions() == []


def test_the_box_helper_drops_a_mask_and_keeps_what_the_source_said() -> None:
    from trackcheck.model import Shape

    s = Shape(1, Box(0, 0, 100, 100), polys=((0, 0, 100, 0, 100, 100),), extra=(("z_order", "4"),))
    moved = with_box(s, Box(0, 0, 200, 200))
    assert moved.polys == () and moved.extra == (("z_order", "4"),) and canonical_json(moved.as_dict())
