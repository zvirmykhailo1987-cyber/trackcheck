# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""The public demo: one synthetic dataset with a little history, and a private copy of the state for each
visitor. Pictures and objects are shared and read-only; a visitor's decisions live in a small database of
their own, which is deleted when the visit is over."""

from __future__ import annotations

import hashlib
import hmac
import itertools
import secrets
import shutil
import tempfile
import threading
import time
from collections import OrderedDict
from pathlib import Path

from trackcheck.store import ROLES, Store, StoreError
from trackcheck.synth.make import make

SEED = 110
CLIPS = 8
FRAMES = 120
PEOPLE = {"viewer": "vera", "annotator": "ann-a", "reviewer": "rita", "steward": "sam"}
START_US = 1_795_428_000_000_000  # the demo's own calendar starts on 23 Nov 2026, 10:00 UTC


def build_demo(root: Path) -> Path:
    """Make the template store. Deterministic but for the users' tokens, which nobody can use in demo mode."""
    made = make(SEED, n_frames=FRAMES, clips=CLIPS, rate=1.0)
    for cid, world in made.worlds.items():  # without sensor noise the pictures, and every export, are five times smaller
        world.noise = 0
        have = made.images.get(cid)
        made.images[cid] = {n: world.draw(n, t) for n, t in world.frames if have is None or n in have}
    root.mkdir(parents=True, exist_ok=True)
    ticks = itertools.count(START_US, 97_000_000)
    st = Store(root / "store", clock=lambda: next(ticks))
    for role, name in PEOPLE.items():
        st.add_user(name, role, by="setup")
    with tempfile.TemporaryDirectory(dir=root, ignore_cleanup_errors=True) as source:
        made.write(Path(source))
        v = st.import_folder(Path(source) / "dataset", "sam", "First delivery from the annotators")
    done: set[str] = set()
    for f in st.findings(v.id):
        if f.kind in ("box_outside", "schema_drift") and f.fix and f.kind not in done:
            done.add(f.kind)
            st.decide(v.id, f.id, "accept", "Checked against the picture, the correction is right.", "rita", "reviewer")
    if done:
        v, _ = st.publish(v.id, "sam", "steward", "First round of corrections")
    for f in st.findings(v.id):
        if f.kind == "missing_frame" and f.confidence != "sure":
            st.decide(
                v.id,
                f.id,
                "reject",
                "The camera was late here, the numbering and the movement are continuous.",
                "rita",
                "reviewer",
            )
            break
    st.access("rita", "frames.view", "c02", page="clip")
    st.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    st.close()
    return root


MARK = ".trackcheck-visit"  # only folders with this file in them are ever deleted
QUOTA = 24 * 1024 * 1024  # bytes a visitor may add
BUSY_S = 600.0  # a visitor who did something this recently is not pushed out
PER_ADDRESS = 10  # copies one network address may hold


class Full(StoreError):
    """Every private copy is in use."""


class DemoPool:
    """Isolated visitors. A visitor who only looks shares the template; the first change makes a private copy.
    A copy that a request is using is closed when the request is over, not under its hands."""

    def __init__(self, template: Path, sessions: Path, limit: int = 40, ttl_s: int = 7200, busy_s: float = BUSY_S) -> None:
        self.per_address = PER_ADDRESS
        self.address: dict[str, str] = {}  # visitor -> where the copy was asked for from
        self.template_dir, self.sessions_dir = template, sessions
        self.limit, self.ttl_s, self.busy_s = limit, ttl_s, busy_s
        self.users: dict[int, int] = {}  # id of a store -> requests that use it now
        self.gone: dict[int, tuple[Store, str]] = {}  # dropped, but still in use
        self.secret = secrets.token_bytes(32)
        self.lock = threading.RLock()
        self.stores: OrderedDict[str, tuple[Store, float]] = OrderedDict()
        self.roles: OrderedDict[str, str] = OrderedDict()
        sessions.mkdir(parents=True, exist_ok=True)
        for old in sessions.iterdir():  # left by an earlier process; nothing else in this folder is ours
            if (old.name == "_template" or self.valid(old.name)) and (old / MARK).is_file():
                shutil.rmtree(old, ignore_errors=True)
        # the template's folder may be read-only: its database is opened from a copy
        self.shared = self._copy("_template")

    def new_id(self) -> str:
        return secrets.token_hex(16)

    @staticmethod
    def valid(sid: str) -> bool:
        return len(sid) == 32 and all(c in "0123456789abcdef" for c in sid)

    def csrf(self, sid: str) -> str:
        return hmac.new(self.secret, sid.encode(), hashlib.sha256).hexdigest()

    def role(self, sid: str) -> str:
        return self.roles.get(sid, "reviewer")

    def set_role(self, sid: str, role: str) -> None:
        if role in ROLES:
            with self.lock:
                self.roles[sid] = role
                self.roles.move_to_end(sid)
                while len(self.roles) > 5000:
                    self.roles.popitem(last=False)

    def peek(self, sid: str) -> Store:
        """The visitor's own store if there is one, otherwise the template (never written to)."""
        with self.lock:
            hit = self.stores.get(sid)
            if hit is None:
                return self.shared
            self.stores[sid] = (hit[0], time.monotonic())
            self.stores.move_to_end(sid)
            return hit[0]

    def take(self, sid: str, write: bool, address: str = "") -> Store:
        """The visitor's store, leased in the same breath: between the two nobody may close it. Give it back with
        `release`."""
        with self.lock:
            st = self.own(sid, address) if write else self.peek(sid)
            self.lease(st)
            return st

    def lease(self, st: Store) -> None:
        with self.lock:
            self.users[id(st)] = self.users.get(id(st), 0) + 1

    def release(self, st: Store) -> None:
        with self.lock:
            left = self.users.get(id(st), 1) - 1
            if left > 0:
                self.users[id(st)] = left
                return
            self.users.pop(id(st), None)
            if (dropped := self.gone.pop(id(st), None)) is not None:
                self._close(*dropped)

    def own(self, sid: str, address: str = "") -> Store:
        """A private copy of the template for this visitor, made on first use. A visitor who is at work is never
        pushed out by a new one, and one address cannot hold every copy there is."""
        now = time.monotonic()
        with self.lock:
            for old in [k for k, (_, t) in self.stores.items() if now - t > self.ttl_s and k != sid]:
                self._drop(old)
            if sid in self.stores:
                self.stores[sid] = (self.stores[sid][0], now)
                self.stores.move_to_end(sid)
                return self.stores[sid][0]
            mine = [k for k in self.stores if address and self.address.get(k) == address]
            if len(mine) >= self.per_address:
                if now - self.stores[mine[0]][1] < self.busy_s:
                    raise Full("too many visits from your address are open at the moment; try again in a few minutes")
                self._drop(mine[0])
            while len(self.stores) >= self.limit:
                oldest = next(iter(self.stores))
                if now - self.stores[oldest][1] < self.busy_s:
                    raise Full("the demo is full at the moment; try again in a few minutes")
                self._drop(oldest)
            st = self._copy(sid)
            self.stores[sid] = (st, now)
            self.address[sid] = address
            return st

    def _copy(self, name: str) -> Store:
        root = self.sessions_dir / name
        root.mkdir(parents=True, exist_ok=True)
        (root / MARK).write_text("a visitor's copy of the demo; deleted when the visit is over\n", encoding="utf-8")
        shutil.copyfile(self.template_dir / "state.db", root / "state.db")
        return Store(root, shared=self.template_dir, limit=QUOTA)

    def _drop(self, sid: str) -> None:
        st, _ = self.stores.pop(sid)
        self.address.pop(sid, None)
        if self.users.get(id(st)):
            self.gone[id(st)] = (st, sid)
        else:
            self._close(st, sid)

    def _close(self, st: Store, sid: str) -> None:
        st.close()
        if sid not in self.stores:
            shutil.rmtree(self.sessions_dir / sid, ignore_errors=True)

    def forget(self, sid: str) -> None:
        with self.lock:
            self.roles.pop(sid, None)
            if sid in self.stores:
                self._drop(sid)
