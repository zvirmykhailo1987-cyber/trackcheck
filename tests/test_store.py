# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
from __future__ import annotations

import io
import json
import os
import sqlite3
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from trackcheck import dataset as dm
from trackcheck import diff, export
from trackcheck import store as store_mod
from trackcheck.model import Finding, FormatError, canonical_json, sha
from trackcheck.store import PERMS, Conflict, Missing, NotAllowed, Objects, Store, StoreError, can
from trackcheck.synth.make import Made

ROOT = Path(__file__).resolve().parents[1]


def first(store: Store, kind: str | None = None, fix: bool = True) -> Finding:
    head = store.head()
    assert head is not None
    return next(f for f in store.findings(head.id) if (kind is None or f.kind == kind) and (not fix or f.fix) and f.annotator != "rita")


def accept(store: Store, f: Finding, who: str = "rita") -> None:
    head = store.head()
    assert head is not None
    last = store.decisions(f.id)
    store.decide(head.id, f.id, "accept", "seen in the pictures", who, "reviewer", seen=last[-1].seq if last else 0)


# ── objects ─────────────────────────────────────────────────────────────────────────────────────


def test_objects_are_named_by_content_and_checked_when_read(tmp_path: Path) -> None:
    o = Objects(tmp_path)
    h = o.put(b"hello")
    assert h == sha(b"hello") and o.get(h) == b"hello" and o.put(b"hello") == h
    (tmp_path / "f").write_bytes(b"hello" * 10)
    h2 = o.put_file(tmp_path / "f")
    assert o.get(h2) == b"hello" * 10 and o.put_file(tmp_path / "f") == h2
    o.path(h).write_bytes(b"hellp")
    with pytest.raises(StoreError, match="damaged"):
        o.get(h)
    for bad in ("", "../../etc/passwd", "g" * 64, "a" * 64):
        with pytest.raises(Missing):
            o.get(bad)
    assert not [p for p in tmp_path.rglob(".tmp-*")]


def test_a_failed_write_leaves_nothing(tmp_path: Path) -> None:
    o = Objects(tmp_path)

    def boom(_fh: object) -> None:
        raise OSError("disk full")

    with pytest.raises(OSError):
        o._write("a" * 64, boom)
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == []


def test_shared_objects_are_read_but_not_written(tmp_path: Path) -> None:
    shared, own = Objects(tmp_path / "shared"), Objects(tmp_path / "own", tmp_path / "shared")
    h = shared.put(b"base")
    assert own.get(h) == b"base" and own.put(b"base") == h
    assert not (tmp_path / "own").exists()
    own.put(b"mine")
    assert not shared.has(sha(b"mine"))


# ── import and rebuild ──────────────────────────────────────────────────────────────────────────


def test_import_is_all_or_nothing(folder: Path, tmp_path: Path) -> None:
    import shutil

    shutil.copytree(folder / "dataset", tmp_path / "d")
    ann = next((tmp_path / "d" / "clips").rglob("*.gt.txt"))
    ann.write_text("garbage\n", encoding="utf-8")
    st = Store(tmp_path / "s")
    with pytest.raises(FormatError):
        st.import_folder(tmp_path / "d", "sam")
    assert st.head() is None and st.versions() == []
    assert not list((tmp_path / "s").rglob("objects/*"))
    next((tmp_path / "d" / "clips").rglob("frames.csv")).unlink()
    with pytest.raises(FormatError, match="does not exist"):
        st.import_folder(tmp_path / "d", "sam")
    with pytest.raises(FormatError, match="missing"):
        st.import_folder(tmp_path, "sam")


def test_the_same_files_give_the_same_version_anywhere(folder: Path, tmp_path: Path, store: Store) -> None:
    again = Store(tmp_path / "other", clock=lambda: 5).import_folder(folder / "dataset", "somebody else", "another note")
    head = store.head()
    assert head is not None and again.id == head.id and again.content == head.content
    with pytest.raises(Conflict, match="already holds"):
        Store(tmp_path / "other").import_folder(folder / "dataset", "sam")


def test_rebuild_is_byte_identical_through_every_kind_of_version(store: Store, made: Made) -> None:
    f = first(store)
    accept(store, f)
    head = store.head()
    assert head is not None
    store.publish(head.id, "sam", "steward")
    path, data = next((p, d) for p, d in made.files.items() if p.endswith(".xml"))
    v, warnings = store.add_layer(store.head().id, path.split("/")[1], "ann-z", "cvat", data, None, "sam")  # type: ignore[union-attr]
    assert warnings == [] and v.kind == "layer"
    res = store.rebuild(v.id)
    assert res["same"] and [s["same"] for s in res["steps"]] == [True] * 3
    assert [store.version(s["version"]).kind for s in res["steps"]] == ["import", "apply", "layer"]
    assert store.verify() == []


def test_a_changed_source_or_object_is_found(store: Store, template: Path, tmp_path: Path) -> None:
    head = store.head()
    assert head is not None
    h = head.report
    real = store.objects.path(h)
    copy = store.objects.dirs[0] / Objects._rel(h)
    copy.parent.mkdir(parents=True, exist_ok=True)
    copy.write_bytes(real.read_bytes().replace(b"sure", b"sure"))
    assert store.verify() == []  # the same bytes
    copy.write_bytes(real.read_bytes()[:-1] + b" ")
    assert any("damaged" in p for p in store.verify())
    copy.unlink()
    media = store.manifest(head.id)["tree"]["clips"][0]["media"]
    bad = store.objects.dirs[0] / Objects._rel(media)
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_bytes(b"PK other pictures")
    assert any(media[:12] in p and "damaged" in p for p in store.verify())


def test_upload_is_refused_before_anything_is_stored(store: Store, made: Made) -> None:
    head = store.head()
    assert head is not None
    before = sorted(p for p in store.root.rglob("*") if p.is_file() and "objects" in str(p))
    with pytest.raises(FormatError):
        store.add_layer(head.id, "c01", "ann-z", "cvat", b"<x/>", None, "sam")
    with pytest.raises(Missing):
        store.add_layer(head.id, "zzz", "ann-z", "cvat", b"<x/>", None, "sam")
    with pytest.raises(StoreError, match="annotator names"):
        store.add_layer(head.id, "c01", "../z", "mot", b"1,1,1,1,5,5,1,1,1", b"hook", "sam")
    with pytest.raises(Conflict):
        store.add_layer("0" * 64, "c01", "z", "mot", b"1,1,1,1,5,5,1,1,1", b"hook", "sam")
    with pytest.raises(FormatError, match="unknown format"):
        store.add_layer(head.id, "c01", "z", "yolo", b"", None, "sam")
    assert sorted(p for p in store.root.rglob("*") if p.is_file() and "objects" in str(p)) == before


def test_replacing_a_layer_keeps_the_old_version(store: Store) -> None:
    head = store.head()
    assert head is not None
    old = store.load(head.id)
    key = sorted(old.layers)[0]
    v, _ = store.add_layer(head.id, key[0], key[1], "mot", b"1,1,1,1,50,50,1,1,1\n", b"gripper", "sam", "redone")
    assert len(store.load(v.id).layers[key].tracks) == 1
    assert len(store.load(head.id).layers[key].tracks) == len(old.layers[key].tracks) > 1
    d = diff.diff(store.load(head.id), store.load(v.id))
    assert d["layers"][0]["clip"] == key[0] and d["summary"]["shapes_removed"] > 0
    with pytest.raises(Conflict, match="nothing changed"):
        store.add_layer(v.id, key[0], key[1], "mot", b"1,1,1,1,50,50,1,1,1\n", b"gripper", "sam")


# ── decisions ───────────────────────────────────────────────────────────────────────────────────


def test_roles_do_what_they_should() -> None:
    assert [r for r in PERMS if can(r, "decide")] == ["reviewer"]
    assert [r for r in PERMS if can(r, "publish")] == ["steward"]
    assert [r for r in PERMS if can(r, "pixels")] == ["annotator", "reviewer", "steward"]
    assert not can("root", "read") and not can("", "read")


def test_a_decision_needs_role_reason_and_current_version(store: Store) -> None:
    f, head = first(store), store.head()
    assert head is not None
    for role in ("viewer", "annotator", "steward", "x"):
        with pytest.raises(NotAllowed):
            store.decide(head.id, f.id, "accept", "because", "rita", role)
    for reason in ("", "  x ", "y" * 501):
        with pytest.raises(StoreError, match="reason"):
            store.decide(head.id, f.id, "accept", reason, "rita", "reviewer")
    with pytest.raises(StoreError, match="unknown action"):
        store.decide(head.id, f.id, "delete", "because", "rita", "reviewer")
    with pytest.raises(Conflict):
        store.decide("0" * 64, f.id, "accept", "because", "rita", "reviewer")
    with pytest.raises(Missing):
        store.decide(head.id, "f-000000000000", "accept", "because", "rita", "reviewer")
    with pytest.raises(StoreError, match="nothing to undo"):
        store.decide(head.id, f.id, "undo", "because", "rita", "reviewer")
    with pytest.raises(StoreError, match="at least one change"):
        store.decide(head.id, f.id, "fix", "because", "rita", "reviewer", [])
    assert store.decisions() == []


def test_nobody_decides_about_their_own_annotation(store: Store) -> None:
    head = store.head()
    assert head is not None
    f = next(f for f in store.findings(head.id) if f.annotator == "ann-a")
    with pytest.raises(NotAllowed, match="annotator of the work"):
        store.decide(head.id, f.id, "reject", "it is fine", "ann-a", "reviewer")


def test_two_people_at_once_the_second_is_told(store: Store) -> None:
    f, head = first(store), store.head()
    assert head is not None
    d = store.decide(head.id, f.id, "accept", "first look", "rita", "reviewer", seen=0)
    with pytest.raises(Conflict, match="somebody else"):
        store.decide(head.id, f.id, "reject", "second look", "rob", "reviewer", seen=0)
    assert store.decide(head.id, f.id, "reject", "second look", "rob", "reviewer", seen=d.seq).action == "reject"
    assert store.current()[f.id].user == "rob"


def test_undo_then_decide_again(store: Store) -> None:
    f, head = first(store), store.head()
    assert head is not None
    accept(store, f)
    assert Store.state(store.current()[f.id]) == "accepted" and len(store.pending()) == 1
    d = store.decide(head.id, f.id, "undo", "a slip", "rita", "reviewer", seen=store.decisions(f.id)[-1].seq)
    assert f.id not in store.current() and store.pending() == [] and Store.state(None) == "open"
    with pytest.raises(StoreError, match="nothing to undo"):
        store.decide(head.id, f.id, "undo", "again", "rita", "reviewer", seen=d.seq)
    assert [x.action for x in store.decisions(f.id)] == ["accept", "undo"]


def test_a_fix_may_only_touch_the_clip_of_its_finding(store: Store) -> None:
    f, head = first(store, "track_gap"), store.head()
    assert head is not None
    other = next(c for c in store.load(head.id).clips if c != f.clip)
    with pytest.raises(StoreError, match="only change the clip"):
        store.decide(head.id, f.id, "fix", "because", "rita", "reviewer", [{"op": "move_clip", "clip": other, "split": "val"}])
    leak = first(store, "leakage")
    assert store.decide(
        head.id, leak.id, "fix", "because", "rita", "reviewer", [{"op": "move_clip", "clip": leak.key, "split": "train"}]
    ).ops


def test_accept_without_a_change_is_a_known_issue(store: Store) -> None:
    f, head = first(store), store.head()
    assert head is not None
    store.decide(head.id, f.id, "accept", "cannot be fixed here", "rita", "reviewer", [])
    assert Store.state(store.current()[f.id]) == "confirmed" and store.pending() == []
    with pytest.raises(StoreError, match="no accepted changes"):
        store.publish(head.id, "sam", "steward")


# ── publishing ──────────────────────────────────────────────────────────────────────────────────


def test_publish_fixes_findings_and_keeps_rejections(store: Store) -> None:
    head = store.head()
    assert head is not None
    fixable = [f for f in store.findings(head.id) if f.fix and f.kind in ("track_gap", "box_outside", "teleport", "invalid_mask")]
    for f in fixable:
        accept(store, f)
    rejected = next(f for f in store.findings(head.id) if f not in fixable)
    store.decide(head.id, rejected.id, "reject", "a real situation", "rita", "reviewer")
    with pytest.raises(NotAllowed):
        store.publish(head.id, "rita", "reviewer")
    with pytest.raises(Conflict):
        store.publish("0" * 64, "sam", "steward")
    v, blocked = store.publish(head.id, "sam", "steward", "  round   one ")
    assert blocked == [] and v.parent == head.id and v.note == "round one" and v.kind == "apply"
    left = {f.id for f in store.findings(v.id)}
    assert not left & {f.id for f in fixable}
    assert rejected.id in left and Store.state(store.current()[rejected.id]) == "rejected"
    assert store.pending() == []
    assert {d.published for d in store.decisions() if d.action == "accept"} == {v.id}
    undone = store.decide(v.id, rejected.id, "undo", "a closer look", "rita", "reviewer", seen=store.decisions(rejected.id)[-1].seq)
    assert undone.action == "undo" and rejected.id not in store.current()  # a rejection is never published, so it can be taken back
    d = diff.diff(store.load(head.id), store.load(v.id))
    assert d["summary"]["shapes_added"] > 0 and d["clips_added"] == [] and not d["schema_changed"]


def test_a_fix_that_did_not_help_comes_back(store: Store) -> None:
    head = store.head()
    assert head is not None
    f = first(store, "track_gap")
    frame = f.first
    layer = store.load(head.id).layers[(f.clip, f.annotator)]
    t = layer.track(f.tracks[0])
    assert t is not None
    far = t.visible()[0]
    store.decide(
        head.id,
        f.id,
        "fix",
        "a wrong correction",
        "rita",
        "reviewer",
        [
            {
                "op": "set_box",
                "clip": f.clip,
                "annotator": f.annotator,
                "track": t.id,
                "frame": far.frame,
                "box": far.box.as_list(),
            }
        ],
    )
    v, _ = store.publish(head.id, "sam", "steward")
    assert f.id in {x.id for x in store.findings(v.id)} and frame == f.first
    assert Store.state(store.current()[f.id]) == "returned"
    with pytest.raises(StoreError, match="published version"):
        store.decide(v.id, f.id, "undo", "because", "rita", "reviewer", seen=store.decisions(f.id)[-1].seq)


def test_changes_that_exclude_each_other_are_reported_not_forced(store: Store) -> None:
    head = store.head()
    assert head is not None
    gap = first(store, "track_gap")
    other = next(f for f in store.findings(head.id) if f.clip == gap.clip and f.id != gap.id and f.kind != "leakage")
    t = gap.tracks[0]
    layer = store.load(head.id).layers[(gap.clip, gap.annotator)]
    frames = [s.frame for s in layer.track(t).visible()]  # type: ignore[union-attr]
    kill = [{"op": "delete_shape", "clip": gap.clip, "annotator": gap.annotator, "track": t, "frame": f} for f in frames]
    store.decide(head.id, other.id, "fix", "the track is wrong", "rita", "reviewer", kill)
    accept(store, gap)
    v, blocked = store.publish(head.id, "sam", "steward")
    assert [b["finding"] for b in blocked] == [gap.id] and "no longer exists" in blocked[0]["why"]
    assert store.pending() == []  # the data it was about is gone with the track
    entry = store.rows("SELECT detail FROM audit ORDER BY seq DESC LIMIT 1")[0]["detail"]
    assert json.loads(entry)["blocked"] == [gap.id]
    assert store.rebuild(v.id)["same"]


# ── logs, users ─────────────────────────────────────────────────────────────────────────────────


def test_logs_cannot_be_changed_and_a_forged_row_is_found(store: Store) -> None:
    for i in range(5):
        store.audit("rita", "test", str(i), n=i)
        store.access("rita", "frame", str(i))
    for sql in (
        "UPDATE audit SET actor='x'",
        "DELETE FROM audit",
        "UPDATE access SET target='y'",
        "DELETE FROM decisions",
        "UPDATE versions SET author='z'",
        "DELETE FROM published",
    ):
        try:
            store.db.execute(sql)
        except sqlite3.IntegrityError as exc:
            assert "append-only" in str(exc)
        else:
            assert "decisions" in sql or "published" in sql  # empty tables: nothing to delete
    assert store.verify() == []
    store.db.execute("DROP TRIGGER audit_no_update")
    store.db.execute("UPDATE audit SET detail='{}' WHERE seq=3")
    assert store.verify_log("audit") == "entry 3 was changed" and "audit log: entry 3 was changed" in store.verify()
    store.db.execute("DROP TRIGGER access_no_delete")
    store.db.execute("DELETE FROM access WHERE seq=2")
    assert store.verify_log("access") == "entry 2 is missing"


def test_a_row_put_in_by_hand_breaks_the_chain(store: Store) -> None:
    store.audit("a", "x", "y")
    last = store.rows("SELECT * FROM audit ORDER BY seq DESC LIMIT 1")[0]
    store.db.execute("INSERT INTO audit VALUES(?,?,?,?,?,?,?,?)", (last["seq"] + 1, 1, "evil", "x", "y", "{}", last["hash"], "f" * 64))
    assert "was changed" in store.verify_log("audit")


def test_users_tokens_and_sessions(tmp_path: Path) -> None:
    now = [1_000_000_000]
    st = Store(tmp_path, clock=lambda: now[0])
    token = st.add_user("rita", "reviewer")
    assert token not in (tmp_path / "state.db").read_bytes().decode("latin-1")
    with pytest.raises(Conflict):
        st.add_user("rita", "viewer")
    with pytest.raises(StoreError, match="role must"):
        st.add_user("x", "root")
    with pytest.raises(StoreError, match="user names"):
        st.add_user("a b", "viewer")
    assert st.login("wrong") is None and st.login("") is None
    hit = st.login(token, ttl_s=10)
    assert hit is not None and hit[0] == "rita"
    found = st.session(hit[1])
    assert found is not None and found[:2] == ("rita", "reviewer") and len(found[2]) > 20
    now[0] += 10_000_001
    assert st.session(hit[1]) is None
    _, again = st.login(token) or ("", "")
    assert st.session(again)
    st.logout(again)
    assert st.session(again) is None
    _, third = st.login(token) or ("", "")
    st.disable_user("rita")
    assert st.session(third) is None and st.login(token) is None and st.role("rita") is None
    with pytest.raises(Missing):
        st.disable_user("nobody")
    assert st.verify_log("audit") == "" and st.verify_log("access") == ""


def test_a_user_switched_off_by_hand_has_no_session(tmp_path: Path) -> None:
    st = Store(tmp_path)
    hit = st.login(st.add_user("rita", "reviewer"))
    assert hit is not None and st.session(hit[1])
    st.db.execute("UPDATE users SET active=0")
    assert st.session(hit[1]) is None


def test_two_stewards_publish_at_the_same_moment(store: Store, template: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The second one's version is computed while the first one's becomes the current one."""
    head = store.head()
    assert head is not None
    accept(store, first(store, "track_gap"))
    other = Store(store.root, shared=template)
    real, done = store_mod.detect.run, []

    def slow(ds: dm.Dataset) -> object:
        if not done:
            done.append(True)
            done.append(other.publish(head.id, "sam", "steward", "first")[0].id)
        return real(ds)

    monkeypatch.setattr(store_mod.detect, "run", slow)
    with pytest.raises(Conflict, match="meantime"):
        store.publish(head.id, "sam", "steward", "second")
    now = store.head()
    assert now is not None and now.id == done[1] and len(store.versions()) == 2 and store.verify() == []


def test_rebuild_notices_a_version_that_is_not_what_its_operation_gives(store: Store) -> None:
    head = store.head()
    assert head is not None
    doc = store.manifest(head.id)
    doc["tree"]["clips"][0]["split"] = "test" if doc["tree"]["clips"][0]["split"] != "test" else "val"
    forged = store.objects.put(canonical_json(doc))
    row = (forged, 2, head.dataset, None, sha(canonical_json(doc["tree"])), "import", head.report, "evil", 1, "")
    store.db.execute("INSERT INTO versions VALUES(?,?,?,?,?,?,?,?,?,?)", row)
    assert any("the audit log does not" in p for p in store.verify())  # whole in itself, but nobody made it
    assert store.rebuild(forged)["same"] is False and store.rebuild(head.id)["same"] is True


def test_find_version_by_prefix(store: Store) -> None:
    head = store.head()
    assert head is not None and store.find_version(head.id[:8]).id == head.id
    for bad in ("", "abc", "zzzzzzzz", "%%%%%%%%", head.id[:6] + "g", "0" * 12):
        with pytest.raises(Missing):
            store.find_version(bad)
    with pytest.raises(Missing):
        store.version("nope")


# ── a crash ─────────────────────────────────────────────────────────────────────────────────────

CRASH = """
import sys
from pathlib import Path
from trackcheck.store import Store
st = Store(Path(sys.argv[1]), shared=Path(sys.argv[2]))
head = st.head()
f = next(f for f in st.findings(head.id) if f.kind == 'track_gap')
if not st.decisions(f.id):
    st.decide(head.id, f.id, 'accept', 'seen in the pictures', 'rita', 'reviewer')
v, _ = st.publish(head.id, 'sam', 'steward')
print(v.id)
"""


@pytest.mark.parametrize("point", ["after_objects", "before_commit"])
def test_a_process_killed_while_publishing_loses_nothing_and_repeats_exactly(store: Store, template: Path, point: str) -> None:
    root = store.root
    head = store.head()
    store.close()
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "TRACKCHECK_CRASH": point}
    died = subprocess.run([sys.executable, "-c", CRASH, str(root), str(template)], env=env, capture_output=True, text=True, check=False)
    assert died.returncode == 42, died.stderr
    st = Store(root, shared=template)
    assert st.head() == head and len(st.versions()) == 1  # the new version does not exist
    assert len(st.pending()) == 1  # the decision does
    assert st.verify() == []
    st.close()
    env.pop("TRACKCHECK_CRASH")
    done = subprocess.run([sys.executable, "-c", CRASH, str(root), str(template)], env=env, capture_output=True, text=True, check=True)
    st = Store(root, shared=template)
    now = st.head()
    assert now is not None and now.id == done.stdout.strip() and st.rebuild(now.id)["same"] and st.verify() == []


def test_a_crash_in_one_process_and_a_plain_run_in_another_give_the_same_id(store: Store, template: Path, tmp_path: Path) -> None:
    import shutil

    ids = []
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        shutil.copyfile(template / "state.db", tmp_path / name / "state.db")
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
        if name == "a":
            subprocess.run(
                [sys.executable, "-c", CRASH, str(tmp_path / name), str(template)],
                env={**env, "TRACKCHECK_CRASH": "after_objects"},
                check=False,
            )
        out = subprocess.run(
            [sys.executable, "-c", CRASH, str(tmp_path / name), str(template)],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        ids.append(out.stdout.strip())
    assert ids[0] == ids[1] != ""


# ── export and diff ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("fmt", export.FORMATS)
def test_export_is_byte_identical_complete_and_reads_back(store: Store, tmp_path: Path, fmt: str) -> None:
    head = store.head()
    assert head is not None
    a, b = io.BytesIO(), io.BytesIO()
    d1, d2 = export.write_zip(store, head, fmt, a), export.write_zip(store, head, fmt, b)
    assert a.getvalue() == b.getvalue() and d1 == d2
    root = tmp_path / "x"
    with zipfile.ZipFile(a) as z:
        z.extractall(root)
        assert z.namelist() == sorted(z.namelist())
    sums = dict(line.split("  ")[::-1] for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines())
    files = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} - {"SHA256SUMS"}
    assert set(sums) == files
    assert all(sha((root / p).read_bytes()) == h for p, h in sums.items())
    assert canonical_json(json.loads((root / "VERSION.json").read_text(encoding="utf-8"))) == store.objects.get(head.id)
    sheet = (root / "DATASHEET.md").read_text(encoding="utf-8")
    assert head.id in sheet and "Findings of the checks" in sheet and (root / "LOSSES.txt").is_file()
    back, ds = dm.load_folder(root), store.load(head.id)
    assert set(back.layers) == set(ds.layers) and back.schema == ds.schema
    for k, la in ds.layers.items():
        visible = lambda x: {(t.src_id, s.frame, s.box) for t in x.tracks for s in t.visible() if s.box.w > 0 and s.box.h > 0}
        if fmt == "native":
            assert visible(back.layers[k]) == visible(la)
            assert {t.id for t in back.layers[k].tracks} == {t.id for t in la.tracks}
        else:
            assert len(visible(back.layers[k])) == len(visible(la))


def test_export_writes_an_accepted_clock_shift_into_the_times(store: Store) -> None:
    head = store.head()
    assert head is not None
    ds = store.load(head.id).copy()
    cid = next(iter(ds.kinematics))
    files, _ = export.files_of(ds, "native")
    ds.kin_shift[cid] = 1000
    moved, _ = export.files_of(ds, "native")
    path = f"clips/{cid}/kinematics.csv"
    a, b = files[path].decode().splitlines()[1], moved[path].decode().splitlines()[1]
    assert int(b.split(",")[0]) - int(a.split(",")[0]) == 1000
    with pytest.raises(ValueError, match="format must be"):
        export.files_of(ds, "yolo")


def test_diff_names_what_changed(store: Store) -> None:
    from dataclasses import replace as rep

    head = store.head()
    assert head is not None
    a = store.load(head.id)
    b = a.copy()
    key = sorted(b.layers)[0]
    t = b.layers[key].tracks[0]
    t.shapes[0] = rep(t.shapes[0], box=t.shapes[0].box.moved(50, 0))
    t.shapes[1] = rep(t.shapes[1], polys=((0, 0, 5, 5, 5, 0),), rle=None)
    t.shapes[2] = rep(t.shapes[2], occluded=not t.shapes[2].occluded)
    t.shapes.append(rep(t.shapes[3]))
    t.label = "other"
    gone = b.layers[key].tracks.pop()
    b.layers[key].categories = {"1": "x"}
    b.kin_shift[next(iter(b.kinematics))] = 7
    b.clips[key[0]] = rep(b.clips[key[0]], split="val", frames=b.clips[key[0]].frames[:-1])
    b.layers.pop(sorted(b.layers)[-1])
    d = diff.diff(a, b)
    tr = d["layers"][0]["tracks"][0]
    assert len(tr["moved"]) == 1 and len(tr["masks"]) == 1 and len(tr["other"]) == 1 and len(tr["added"]) == 1
    assert tr["label"][1] == "other" and d["layers"][0]["gone"][0]["track"] == gone.id and d["layers"][0]["categories"]
    assert d["layers_removed"] and d["summary"]["clips_changed"] >= 1
    assert diff.diff(a, a)["summary"] == dict.fromkeys(d["summary"], 0)
