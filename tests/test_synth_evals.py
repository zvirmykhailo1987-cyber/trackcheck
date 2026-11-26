# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import pytest

from trackcheck import baseline, careful, detect, evals
from trackcheck.model import KINDS, Finding, FormatError, track_id
from trackcheck.synth.annotate import seen
from trackcheck.synth.faults import Place, Truth, runs_of
from trackcheck.synth.make import Made, make
from trackcheck.synth.world import Hard, make_frames, make_world


def test_the_same_seed_gives_the_same_dataset() -> None:
    a, b = make(5, n_frames=70, clips=3), make(5, n_frames=70, clips=3)
    assert a.files == b.files and a.manifest == b.manifest and a.truth_json() == b.truth_json()
    ia, ib = a.worlds["c01"].images(), b.worlds["c01"].images()
    assert all((ia[n] == ib[n]).all() for n in ia)
    assert make(6, n_frames=70, clips=3).files != a.files


def test_a_clean_dataset_has_no_truth() -> None:
    m = make(5, n_frames=70, clips=3, clean=True)
    assert m.truth == [] and m.worlds


def test_only_the_asked_kinds_are_injected() -> None:
    m = make(8, n_frames=80, clips=3, only=["track_gap"], rate=1.0)
    assert {t.kind for t in m.truth} == {"track_gap"}


def test_every_kind_can_be_injected_and_names_real_tracks(made: Made) -> None:
    assert len({t.kind for t in made.truth}) >= 9
    ds = made.dataset()
    for t in made.truth:
        assert t.kind in KINDS and t.clip in ds.clips
        if t.annotator and t.kind not in ("duplicate", "missing_label"):
            ids = {x.src_id for x in ds.layers[(t.clip, t.annotator)].tracks}
            assert set(t.tracks) <= ids
        if t.kind == "leakage":
            assert ds.clips[t.clip].split != ds.clips[t.other].split


def test_the_world_knows_what_is_hidden_and_what_has_left() -> None:
    import random

    w = make_world("x", "c", "r", 1, 150)
    for views in w.views.values():
        for v in views.values():
            assert 0 <= v.visible <= 1.02 and 0 <= v.inside <= 1.02
    assert not seen(None, True)
    frames = make_frames(random.Random(1), 100, True)
    steps = [b[1] - a[1] for a, b in itertools.pairwise(frames)]
    assert min(steps) > 20_000 and max(steps) > 1.5 * min(steps)


def test_places_keep_faults_apart() -> None:
    p = Place()
    p.take({"1"}, 20, 25)
    assert not p.free({"1"}, 30, 31) and p.free({"2"}, 22, 23) and p.free({"1"}, 60, 61) and not p.free(set(), 22, 23)


def test_runs_are_consecutive(made: Made) -> None:
    for la in made.dataset().layers.values():
        for t in la.tracks:
            for r in runs_of(t):
                assert [s.frame for s in r] == list(range(r[0].frame, r[-1].frame + 1))


def test_detectors_find_most_and_beat_the_naive_script(made: Made) -> None:
    ds = made.dataset()
    rep = detect.run(ds)
    ours, naive = evals.Score(), evals.Score()
    ours.add("x", rep.findings, made.truth, made.hard, rep.frames, ds)
    naive.add("x", baseline.run(ds), made.truth, made.hard, rep.frames, ds)
    a, b = ours.table()["total"], naive.table()["total"]
    assert a["recall"] >= 0.85 and a["precision"] >= 0.85
    assert b["recall"] < a["recall"] and b["false_alarms"] > 3 * max(1, a["false_alarms"])


# ── scoring ─────────────────────────────────────────────────────────────────────────────────────


def f(
    kind: str = "track_gap",
    first: int = 10,
    last: int = 12,
    tracks: tuple[str, ...] = (),
    clip: str = "c1",
    who: str = "ann-a",
    key: str = "",
    conf: str = "sure",
) -> Finding:
    return Finding(kind, clip, who, tracks, first, last, conf, "m", (), (), key)


def t(kind: str = "track_gap", first: int = 10, last: int = 12, tracks: list[str] | None = None, other: str = "") -> Truth:
    return Truth(kind, "c1", "ann-a", tracks or [], first, last, "", other)


def test_matching_rules() -> None:
    a = track_id("c1", "ann-a", "1")
    assert evals.matches(f(tracks=(a,)), t(tracks=["1"]))
    assert not evals.matches(f(tracks=(track_id("c1", "ann-a", "2"),)), t(tracks=["1"]))
    assert not evals.matches(f("teleport"), t()) and not evals.matches(f(clip="c2"), t()) and not evals.matches(f(who="ann-b"), t())
    assert evals.matches(f(first=14, last=15), t()) and not evals.matches(f(first=15, last=15), t())
    assert evals.matches(f("id_switch", 18, 90), t("id_switch", 10, 90)) and not evals.matches(
        f("id_switch", 21, 90), t("id_switch", 10, 90)
    )
    assert evals.matches(f("leakage", -1, -1, clip="c2", key="c1"), t("leakage", -1, -1, other="c2"))
    assert not evals.matches(f("leakage", -1, -1, clip="c2", key="c3"), t("leakage", -1, -1, other="c2"))
    other = track_id("c1", "ann-b", "1")
    assert evals.matches(f("disagreement", tracks=(other,), key="ann-b"), t("disagreement", tracks=["1"]))


def score(findings: list[Finding], truth: list[Truth], hard: list[Hard] | None = None) -> evals.Score:
    from helpers import line, scene

    s = evals.Score()
    s.add("d", findings, truth, hard or [], 1000, scene([line(1, 1, 1)], n=5, pixels=False))
    return s


def test_counts_of_found_missed_and_false() -> None:
    s = score([f(), f(first=11, last=11), f("teleport", 40, 41, conf="unsure"), f("teleport", 500, 501)], [t(), t("id_switch", 90, 95)])
    tab = s.table()
    g = tab["by_kind"]["track_gap"]
    assert (g["faults"], g["found"], g["findings"], g["right"]) == (
        1,
        1,
        2,
        2,
    )  # one fault reported in two parts: both right, one found
    p = tab["by_kind"]["teleport"]
    assert (p["false_alarms"], p["precision"], p["recall"]) == (2, 0.0, None)
    assert tab["by_kind"]["id_switch"]["recall"] == 0.0 and len(s.missed) == 1 and len(s.false) == 2
    assert tab["total"]["false_per_1000_frames"] == 2.0 and tab["total"]["recall_ci"] == evals.wilson(1, 2)
    assert tab["by_confidence"]["unsure"] == {"right": 0, "wrong": 1} and tab["by_confidence"]["sure"] == {"right": 2, "wrong": 1}


def test_one_finding_cannot_find_two_faults() -> None:
    s = score([f(first=10, last=30)], [t(first=10, last=12), t(first=25, last=30)])
    assert s.found["track_gap"] == 1 and s.right["track_gap"] == 1


def test_hard_negatives_count_related_false_alarms_only() -> None:
    hard = [
        Hard("occlusion", "c1", 10, 20, ["1"]),
        Hard("occlusion", "c1", 60, 70, ["1"]),
        Hard("variable_frame_rate", "c1", 0, 99),
        Hard("same_bench", "c1", 0, 99),
    ]
    tid = track_id("c1", "ann-a", "1")
    s = score([f("track_gap", 15, 16, (tid,)), f("invalid_mask", 65, 65, (tid,)), f("missing_frame", 5, 6, who="")], [], hard)
    got = s.table()["hard_negatives"]
    assert got["occlusion"] == {"cases": 2, "with_false_alarm": 1}
    assert got["variable_frame_rate"]["with_false_alarm"] == 1 and got["same_bench"]["with_false_alarm"] == 0
    other = track_id("c1", "ann-a", "2")
    assert score([f("track_gap", 15, 16, (other,))], [], hard[:1]).table()["hard_negatives"]["occlusion"]["with_false_alarm"] == 0


def test_clean_datasets_are_counted() -> None:
    s = score([f()], [])
    assert s.table()["clean"] == {"datasets": 1, "findings": 1}


# ── the eval commands ───────────────────────────────────────────────────────────────────────────


def test_an_outside_folder_is_scored(made: Made, folder: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import shutil

    for name in ("one", "broken"):
        shutil.copytree(folder / "dataset", tmp_path / "in" / name / "dataset")
        shutil.copyfile(folder / "truth.json", tmp_path / "in" / name / "truth.json")
    (tmp_path / "in" / "broken" / "dataset" / "dataset.json").write_text("{}", encoding="utf-8")
    (tmp_path / "in" / "no-truth").mkdir()
    assert evals.main(["--folder", str(tmp_path / "in"), "--out", str(tmp_path / "r.json")]) == 0
    res = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert res["datasets"] == ["one"] and res["refused"][0]["dataset"] == "broken"
    n = len(made.truth)
    assert res["detectors"]["total"]["faults"] == 2 * n  # a dataset that cannot be read is not a way to score better
    assert res["detectors"]["total"]["found"] >= 0.85 * n
    assert "total" in capsys.readouterr().out


def test_truth_files_are_checked(tmp_path: Path) -> None:
    p = tmp_path / "t.json"
    p.write_text('{"format": "x"}', encoding="utf-8")
    with pytest.raises(FormatError):
        evals.read_truth(p)
    p.write_text(
        json.dumps(
            {
                "format": "trackcheck/truth/1",
                "faults": [{"kind": "zz", "clip": "c", "annotator": "", "tracks": [], "first": 0, "last": 0}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(FormatError, match="unknown kind"):
        evals.read_truth(p)
    for faults in ("5", "[5]", '[{"kind": "teleport", "where": 5}]'):
        p.write_text('{"format": "trackcheck/truth/1", "faults": ' + faults + "}", encoding="utf-8")
        with pytest.raises(FormatError):
            evals.read_truth(p)


def test_verify_notices_a_different_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    result = {"datasets": 1, "detectors": evals.Score().table(), "naive": evals.Score().table(), "careful": evals.Score().table()}
    result["detectors"]["total"]["found"] = 3  # type: ignore[index]
    monkeypatch.setattr(evals, "run_dev", lambda seeds, jobs: (result, {"seconds": 1, "frames": 1, "seconds_per_1000_frames": 1.0}))
    monkeypatch.setattr(evals, "RESULTS", tmp_path / "r" / "latest.json")
    assert evals.main([]) == 0 and evals.main(["--verify"]) == 0
    assert (tmp_path / "r" / "timing.json").exists()
    doc = json.loads(evals.RESULTS.read_text(encoding="utf-8"))
    doc["detectors"]["total"]["found"] = 4
    evals.RESULTS.write_text(json.dumps(doc), encoding="utf-8")
    assert evals.main(["--verify"]) == 1
    before = evals.RESULTS.read_text(encoding="utf-8")
    assert evals.main(["--seeds", "1"]) == 0 and evals.RESULTS.read_text(encoding="utf-8") == before


def test_a_dev_run_is_reproducible(monkeypatch: pytest.MonkeyPatch) -> None:
    from functools import partial

    monkeypatch.setattr(evals, "make", partial(make, n_frames=60, clips=2))
    a, _ = evals.run_dev([4])
    b, timing = evals.run_dev([4])
    assert a == b and timing["frames"] == a["frames"] and a["cost_usd"] == 0


EVALS = Path(__file__).resolve().parents[1] / "evals"
BLIND, BLIND2 = EVALS / "blind-1", EVALS / "blind-2"


def test_the_first_blind_run_is_kept_as_it_was() -> None:
    """The result of the only run that was ever blind. It must not change, whatever is fixed later."""
    data = (BLIND / "first_run.json").read_bytes()
    assert hashlib.sha256(data).hexdigest() == "0bf0dd5e13173083c976b4e1bae140e52b3df0ca9b06243db2492939d430b48c"
    total = json.loads(data)["detectors"]["total"]
    assert (total["found"], total["faults"], total["false_alarms"]) == (116, 158, 56)
    assert len((BLIND / "files.sha256").read_text(encoding="utf-8").splitlines()) == 453


def test_the_second_blind_run_is_kept_as_it_was_with_the_crash_before_it() -> None:
    kept = {
        "first_run.json": "124d28a2f9a006c63aa6cd52bfc456b35dc5815e9089ee492d4720c83c4f7204",
        "first_run.txt": "4532ff9f3d366acf1cc048f194ce6503fb47facf34fab2089f1bbff28c38b437",
        "official_command_crash.txt": "9243eea366853f24b8f6e07f65b74daceaaf01471dee2f59994224e2b7538bb6",
    }
    assert {n: hashlib.sha256((BLIND2 / n).read_bytes()).hexdigest() for n in kept} == kept
    total = json.loads((BLIND2 / "first_run.json").read_bytes())["detectors"]["total"]
    assert (total["found"], total["faults"], total["false_alarms"]) == (227, 237, 4)
    assert "drops that key" in (BLIND2 / "score_wrapper.py").read_text(encoding="utf-8")


def test_a_situation_may_have_a_note_and_nothing_else_the_format_does_not_have(tmp_path: Path) -> None:
    """What stopped the official command on the second blind set."""
    p = tmp_path / "truth.json"
    hard = {"type": "occlusion", "clip": "c", "first": 3, "last": 9, "tracks": ["1"], "note": "behind a pipe"}
    doc = {"format": "trackcheck/truth/1", "faults": [], "hard_negatives": [hard]}
    p.write_text(json.dumps(doc), encoding="utf-8")
    _, (h,) = evals.read_truth(p)
    assert (h.type, h.first, h.last, h.tracks) == ("occlusion", 3, 9, ["1"])
    doc["hard_negatives"] = [{**hard, "why": "x"}]
    p.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(FormatError):
        evals.read_truth(p)


def test_a_list_of_files_may_be_made_one_level_up_and_in_binary_mode(tmp_path: Path) -> None:
    (tmp_path / "holdout" / "one").mkdir(parents=True)
    (tmp_path / "states").mkdir()
    (tmp_path / "holdout" / "one" / "truth.json").write_text("{}")
    (tmp_path / "states" / "x").write_text("the author's own notes")
    rels = ("holdout/one/truth.json", "states/x")
    lines = [f"{hashlib.sha256((tmp_path / rel).read_bytes()).hexdigest()} *{rel}" for rel in rels]
    (tmp_path / "list").write_text(chr(10).join(lines))
    assert evals.check_files(tmp_path / "holdout", tmp_path / "list") == []
    (tmp_path / "holdout" / "one" / "truth.json").write_text("{} ")
    assert evals.check_files(tmp_path / "holdout", tmp_path / "list") == ["one/truth.json: changed"]


def test_the_careful_script_finds_most_faults_of_a_generated_set(made: Made) -> None:
    ds = made.dataset()
    s = evals.Score()
    s.add("x", careful.run(ds), made.truth, made.hard, 1, ds)
    n = evals.Score()
    n.add("x", baseline.run(ds), made.truth, made.hard, 1, ds)
    a, b = s.table()["total"], n.table()["total"]
    assert a["found"] >= b["found"] and a["false_alarms"] < b["false_alarms"]
    assert {f.kind for f in careful.run(ds)} >= {"box_outside", "invalid_mask", "schema_drift"}


def test_a_folder_is_scored_only_if_it_is_the_one_listed(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    made = tmp_path / "set" / "one"
    make(3, n_frames=60, clips=2, clean=True).write(made)
    listing = "".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(tmp_path / 'set').as_posix()}\n"
        for p in sorted((tmp_path / "set").rglob("*"))
        if p.is_file()
    )
    (tmp_path / "list").write_text(listing, encoding="utf-8")
    argv = [
        "--folder",
        str(tmp_path / "set"),
        "--manifest",
        str(tmp_path / "list"),
        "--note",
        "no longer blind",
        "--out",
        str(tmp_path / "r"),
    ]
    assert evals.main(argv) == 0 and json.loads((tmp_path / "r").read_text(encoding="utf-8"))["note"] == "no longer blind"
    truth = made / "truth.json"
    truth.write_bytes(truth.read_bytes() + b" ")
    (tmp_path / "set" / "more.txt").write_text("x")
    (made / "dataset" / "clips" / "c01" / "frames.csv").unlink()
    assert evals.main(argv) == 2
    said = capsys.readouterr().out
    assert "one/truth.json: changed" in said and "more.txt: not in the list" in said and "frames.csv: missing" in said
