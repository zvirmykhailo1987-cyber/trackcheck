# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
from __future__ import annotations

import itertools
import os
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

os.environ["TRACKCHECK_REPLAY_ONLY"] = "1"
os.environ.pop("ANTHROPIC_API_KEY", None)
os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)

from trackcheck import web
from trackcheck.demo import DemoPool
from trackcheck.store import Store
from trackcheck.synth.make import Made, make

SMALL = {"seed": 110, "n_frames": 70, "clips": 4, "rate": 1.0}


@pytest.fixture(scope="session")
def made() -> Made:
    m = make(**SMALL)
    m.render()
    return m


@pytest.fixture(scope="session")
def folder(made: Made, tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("made")
    made.write(root)
    return root


@pytest.fixture(scope="session")
def template(folder: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A store with the small dataset imported, once."""
    root = tmp_path_factory.mktemp("store")
    ticks = itertools.count(1_795_000_000_000_000, 1_000_000)
    st = Store(root, clock=lambda: next(ticks))
    for role, name in (("viewer", "vera"), ("annotator", "ann-a"), ("reviewer", "rita"), ("reviewer", "rob"), ("steward", "sam")):
        st.add_user(name, role)
    st.import_folder(folder / "dataset", "sam", "first")
    st.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    st.close()
    return root


@pytest.fixture
def store(template: Path, tmp_path: Path) -> Store:
    (tmp_path / "s").mkdir()
    shutil.copyfile(template / "state.db", tmp_path / "s" / "state.db")
    ticks = itertools.count(1_796_000_000_000_000, 1_000_000)
    return Store(tmp_path / "s", shared=template, clock=lambda: next(ticks))


@pytest.fixture(autouse=True)
def plain_cookies(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRACKCHECK_COOKIE_SECURE", "0")
    monkeypatch.setenv("TRACKCHECK_HEAVY_PER_MIN", "100")
    monkeypatch.setenv("TRACKCHECK_WRITES_PER_MIN", "1000")


@pytest.fixture
def pool(template: Path, tmp_path: Path) -> DemoPool:
    (tmp_path / "t").mkdir()
    shutil.copyfile(template / "state.db", tmp_path / "t" / "state.db")
    # the template database with the shared objects beside it
    (tmp_path / "t" / "objects").mkdir()
    for p in (template / "objects").rglob("*"):
        if p.is_file():
            q = tmp_path / "t" / "objects" / p.relative_to(template / "objects")
            q.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, q)
    return DemoPool(tmp_path / "t", tmp_path / "sessions", limit=3)


@pytest.fixture
def demo(pool: DemoPool) -> TestClient:
    return TestClient(web.create_app(demo=pool), follow_redirects=True)


@pytest.fixture
def app(store: Store) -> tuple[TestClient, dict[str, str]]:
    toks = {}
    for role, name in (
        ("viewer", "u-viewer"),
        ("annotator", "u-annotator"),
        ("reviewer", "u-reviewer"),
        ("steward", "u-steward"),
    ):
        toks[role] = store.add_user(name, role)
    return TestClient(web.create_app(store=store), follow_redirects=True), toks
