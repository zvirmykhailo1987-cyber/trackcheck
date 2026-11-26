# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Where versions, decisions and logs live.

* **Objects** are files named by their SHA-256, written to a temporary name and renamed, so a crash leaves
  either the whole object or nothing that anybody refers to.
* **A version** is a canonical JSON object (tree of hashes, parents, operation). Its id is its hash; it holds
  no time and no user name, so rebuilding it gives the same id. Who and when is in the audit log.
* **Decisions, versions and the two logs are append-only**, enforced by triggers. The logs are hash chains, and the
  audit log holds the hash of every decision and version row, so ``verify`` finds a row that was changed, replaced,
  removed or slipped in by somebody with the file. With ``TRACKCHECK_LOG_KEY`` the chain is keyed; without a key,
  somebody who may write the file can rewrite the chain from some row on, and only an anchor kept elsewhere
  (``trackcheck verify`` prints one) shows it.
* **A decision is bound to the data it was about** (``subject.py``). When the data under it changes, it no longer
  counts and the finding is open again.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from trackcheck import dataset as dm
from trackcheck import detect, edits
from trackcheck.formats import MAX_FILE
from trackcheck.media import Frames, MediaError
from trackcheck.model import Finding, FormatError, bad_text, canonical_json, sha
from trackcheck.subject import subject, touched

VERSION_FORMAT = "trackcheck/version/1"
ROLES = ("viewer", "annotator", "reviewer", "steward")
PERMS: dict[str, frozenset[str]] = {
    "viewer": frozenset({"read"}),
    "annotator": frozenset({"read", "pixels"}),
    "reviewer": frozenset({"read", "pixels", "decide", "rebuild"}),
    "steward": frozenset({"read", "pixels", "import", "publish", "export", "logs", "rebuild"}),
}
ACTIONS = ("accept", "fix", "reject", "undo")
MAX_REASON = 500


class StoreError(ValueError):
    pass


class NotAllowed(StoreError):
    pass


class Conflict(StoreError):
    pass


class Missing(StoreError):
    pass


def can(role: str, perm: str) -> bool:
    return perm in PERMS.get(role, frozenset())


def crash_point(name: str) -> None:
    """Tests kill the process here; a normal run passes."""
    if os.environ.get("TRACKCHECK_CRASH") == name:
        os._exit(42)


class Objects:
    """Content-addressed files. Reads look in every directory, writes go to the first."""

    def __init__(self, *dirs: Path, limit: int | None = None) -> None:
        self.dirs = dirs
        self.limit, self.used = limit, 0  # bytes this process may add
        self.lock = threading.Lock()

    @staticmethod
    def _rel(h: str) -> str:
        if len(h) != 64 or any(c not in "0123456789abcdef" for c in h):
            raise Missing("not an object id")
        return f"{h[:2]}/{h[2:]}"

    def path(self, h: str) -> Path:
        rel = self._rel(h)
        for d in self.dirs:
            p = d / rel
            if p.is_file():
                return p
        raise Missing(f"object {h[:12]} is missing")

    def has(self, h: str) -> bool:
        try:
            self.path(h)
        except Missing:
            return False
        return True

    def get(self, h: str) -> bytes:
        data = self.path(h).read_bytes()
        if sha(data) != h:
            raise StoreError(f"object {h[:12]} is damaged: its content no longer matches its name")
        return data

    def put(self, data: bytes) -> str:
        h = sha(data)
        if not self.has(h):
            self._reserve(len(data))
            self._write(h, lambda fh: fh.write(data))
        return h

    def _reserve(self, n: int) -> None:
        with self.lock:
            if self.limit is not None and self.used + n > self.limit:
                raise StoreError(f"this copy may hold {self.limit // 2**20} MB of new data, and that is used up")
            self.used += n

    def put_file(self, source: Path) -> str:
        digest = hashlib.sha256()
        with source.open("rb") as fh:
            while chunk := fh.read(1 << 20):
                digest.update(chunk)
        h = digest.hexdigest()
        if not self.has(h):
            self._reserve(source.stat().st_size)

            def copy(out: Any) -> None:
                with source.open("rb") as fh:
                    while chunk := fh.read(1 << 20):
                        out.write(chunk)

            self._write(h, copy)
        return h

    def _write(self, h: str, fill: Callable[[Any], Any]) -> None:
        target = self.dirs[0] / self._rel(h)
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".tmp-")
        try:
            with os.fdopen(fd, "wb") as out:
                fill(out)
                out.flush()
                os.fsync(out.fileno())
            for wait in (0.02, 0.1, 0.5, 0.0):
                try:
                    os.replace(tmp, target)
                    break
                except PermissionError:  # Windows: another process has the same new object open
                    if target.is_file():
                        Path(tmp).unlink(missing_ok=True)
                        break
                    if not wait:
                        raise
                    time.sleep(wait)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise


SCHEMA = """
CREATE TABLE IF NOT EXISTS users(name TEXT PRIMARY KEY, role TEXT NOT NULL, token TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1);
CREATE TABLE IF NOT EXISTS sessions(token TEXT PRIMARY KEY, user TEXT NOT NULL, csrf TEXT NOT NULL, expires INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS versions(id TEXT PRIMARY KEY, seq INTEGER NOT NULL UNIQUE, dataset TEXT NOT NULL, parent TEXT,
  content TEXT NOT NULL, kind TEXT NOT NULL, report TEXT NOT NULL, author TEXT NOT NULL, ts INTEGER NOT NULL, note TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS heads(dataset TEXT PRIMARY KEY, version TEXT NOT NULL REFERENCES versions(id));
CREATE TABLE IF NOT EXISTS decisions(seq INTEGER PRIMARY KEY, finding TEXT NOT NULL, version TEXT NOT NULL, action TEXT NOT NULL,
  ops TEXT NOT NULL, reason TEXT NOT NULL, user TEXT NOT NULL, ts INTEGER NOT NULL, subject TEXT NOT NULL, touched TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS decisions_by_finding ON decisions(finding, seq);
CREATE TABLE IF NOT EXISTS published(decision INTEGER PRIMARY KEY REFERENCES decisions(seq), version TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS advice(finding TEXT PRIMARY KEY, json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS audit(seq INTEGER PRIMARY KEY, ts INTEGER NOT NULL, actor TEXT NOT NULL, action TEXT NOT NULL,
  target TEXT NOT NULL, detail TEXT NOT NULL, prev TEXT NOT NULL, hash TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS access(seq INTEGER PRIMARY KEY, ts INTEGER NOT NULL, actor TEXT NOT NULL, action TEXT NOT NULL,
  target TEXT NOT NULL, detail TEXT NOT NULL, prev TEXT NOT NULL, hash TEXT NOT NULL);
"""
for _table in ("decisions", "published", "audit", "access", "versions"):
    for _verb in ("UPDATE", "DELETE"):
        SCHEMA += (
            f"CREATE TRIGGER IF NOT EXISTS {_table}_no_{_verb.lower()} BEFORE {_verb} ON {_table} "
            f"BEGIN SELECT RAISE(ABORT, '{_table} is append-only'); END;\n"
        )


# INSERT OR REPLACE removes the old row without a DELETE trigger, so a new row may only go on the end
AT_END = """CREATE TRIGGER IF NOT EXISTS @_at_end BEFORE INSERT ON @
  WHEN NEW.seq IS NOT (SELECT COALESCE(MAX(seq), 0) + 1 FROM @) BEGIN SELECT RAISE(ABORT, '@ is append-only'); END;
"""
for _table in ("decisions", "audit", "access", "versions"):
    SCHEMA += AT_END.replace("@", _table)
SCHEMA += """
CREATE TRIGGER IF NOT EXISTS versions_new BEFORE INSERT ON versions WHEN EXISTS(SELECT 1 FROM versions WHERE id=NEW.id)
  BEGIN SELECT RAISE(ABORT, 'versions is append-only'); END;
CREATE TRIGGER IF NOT EXISTS published_new BEFORE INSERT ON published WHEN EXISTS(SELECT 1 FROM published WHERE decision=NEW.decision)
  BEGIN SELECT RAISE(ABORT, 'published is append-only'); END;
CREATE TRIGGER IF NOT EXISTS heads_new BEFORE INSERT ON heads WHEN EXISTS(SELECT 1 FROM heads WHERE dataset=NEW.dataset)
  BEGIN SELECT RAISE(ABORT, 'a head only moves forward'); END;
CREATE TRIGGER IF NOT EXISTS heads_forward BEFORE UPDATE ON heads
  WHEN NEW.dataset IS NOT OLD.dataset OR (SELECT parent FROM versions WHERE id=NEW.version) IS NOT OLD.version
  BEGIN SELECT RAISE(ABORT, 'a head only moves forward'); END;
CREATE TRIGGER IF NOT EXISTS heads_stay BEFORE DELETE ON heads BEGIN SELECT RAISE(ABORT, 'a head only moves forward'); END;
"""
SCHEMA_VERSION = 2

LAST = {
    "audit": "SELECT seq, hash FROM audit ORDER BY seq DESC LIMIT 1",
    "access": "SELECT seq, hash FROM access ORDER BY seq DESC LIMIT 1",
}
ADD = {"audit": "INSERT INTO audit VALUES(?,?,?,?,?,?,?,?)", "access": "INSERT INTO access VALUES(?,?,?,?,?,?,?,?)"}
ALL = {"audit": "SELECT * FROM audit ORDER BY seq", "access": "SELECT * FROM access ORDER BY seq"}
DECISIONS = "SELECT d.*, p.version AS published FROM decisions d LEFT JOIN published p ON p.decision=d.seq "


@dataclass(frozen=True, slots=True)
class Decision:
    seq: int
    finding: str
    version: str
    action: str
    ops: list[dict[str, Any]]
    reason: str
    user: str
    ts: int
    subject: str
    touched: str
    published: str | None

    def row(self) -> str:
        """The hash the audit log keeps of this row."""
        ops = canonical_json(self.ops).decode()
        return sha(
            canonical_json(
                [self.seq, self.finding, self.version, self.action, ops, self.reason, self.user, self.ts, self.subject, self.touched]
            )
        )


@dataclass(frozen=True, slots=True)
class Version:
    id: str
    seq: int
    dataset: str
    parent: str | None
    content: str
    kind: str
    report: str
    author: str
    ts: int
    note: str

    def row(self) -> str:
        return sha(
            canonical_json(
                [self.id, self.seq, self.dataset, self.parent, self.content, self.kind, self.report, self.author, self.ts, self.note]
            )
        )


def _clock() -> int:
    return time.time_ns() // 1000


class Store:
    def __init__(
        self, root: Path, shared: Path | None = None, clock: Callable[[], int] = _clock, limit: int | None = None, key: str | None = None
    ) -> None:
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        dirs = [root / "objects"] + ([shared / "objects"] if shared else [])
        self.objects = Objects(*dirs, limit=limit)
        self.clock = clock
        self.key = (os.environ.get("TRACKCHECK_LOG_KEY", "") if key is None else key).encode()
        self.lock = threading.RLock()
        self.db = sqlite3.connect(root / "state.db", check_same_thread=False, isolation_level=None, timeout=10)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("PRAGMA foreign_keys=ON")
        made = self.db.execute("PRAGMA user_version").fetchone()[0]
        if made not in (0, SCHEMA_VERSION) or (made == 0 and self.db.execute("SELECT 1 FROM sqlite_master").fetchone()):
            self.db.close()
            raise StoreError("this store was made by another build of trackcheck; import the dataset again")
        self.db.executescript(SCHEMA)
        self.db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
        self._datasets: dict[str, dm.Dataset] = {}
        self._reports: dict[str, tuple[list[Finding], list[str], dict[str, str]]] = {}

    def close(self) -> None:
        with self.lock:
            self.db.close()

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        with self.lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                yield self.db
            except BaseException:
                self.db.execute("ROLLBACK")
                raise
            self.db.execute("COMMIT")

    def rows(self, sql: str, *args: Any) -> list[sqlite3.Row]:
        with self.lock:
            return self.db.execute(sql, args).fetchall()

    # ── logs ────────────────────────────────────────────────────────────────────────────────────

    def _log(self, db: sqlite3.Connection, table: str, actor: str, action: str, target: str, detail: dict[str, Any]) -> None:
        last = db.execute(LAST[table]).fetchone()
        seq, prev = (last["seq"] + 1, last["hash"]) if last else (1, "0" * 64)
        ts = self.clock()
        text = canonical_json(detail).decode()
        h = _chain(self.key, prev, seq, ts, actor, action, target, text)
        db.execute(ADD[table], (seq, ts, actor, action, target, text, prev, h))

    def audit(self, actor: str, action: str, target: str, **detail: Any) -> None:
        with self.tx() as db:
            self._log(db, "audit", actor, action, target, detail)

    def access(self, actor: str, action: str, target: str, **detail: Any) -> None:
        with self.tx() as db:
            self._log(db, "access", actor, action, target, detail)

    def verify_log(self, table: str, anchor: str = "") -> str:
        """'' when the chain is whole, otherwise what is wrong and where. `anchor`: SEQ:HASH noted down earlier."""
        prev, want = "0" * 64, 1
        at, _, kept = anchor.partition(":")
        at = "" if at == "0" else at  # taken before there was an entry
        for r in self.rows(ALL[table]):
            if r["seq"] != want:
                return f"entry {want} is missing"
            made = _chain(self.key, prev, r["seq"], r["ts"], r["actor"], r["action"], r["target"], r["detail"])
            if r["prev"] != prev or not hmac.compare_digest(str(r["hash"]), made):
                return f"entry {r['seq']} was changed"
            if at == str(want):
                if not kept or not r["hash"].startswith(kept):
                    return f"entry {want} is not the one the anchor was taken from: the log was rewritten"
                at = ""
            prev, want = r["hash"], want + 1
        return f"entry {at} of the anchor is missing" if at else ""

    def anchor(self, table: str) -> str:
        """SEQ:HASH of the last entry, to be kept somewhere else."""
        last = self.rows(LAST[table])
        return f"{last[0]['seq']}:{last[0]['hash']}" if last else "0:"

    # ── users ───────────────────────────────────────────────────────────────────────────────────

    def add_user(self, name: str, role: str, by: str = "cli") -> str:
        """Returns the access token, shown once and stored only as a hash."""
        if not dm.ID.match(name):
            raise StoreError("user names are letters, digits, dot, dash or underscore")
        if role not in ROLES:
            raise StoreError(f"role must be one of {', '.join(ROLES)}")
        token = secrets.token_urlsafe(24)
        with self.tx() as db:
            if db.execute("SELECT 1 FROM users WHERE name=? COLLATE NOCASE", (name,)).fetchone():
                raise Conflict(f"user {name} exists")  # Ann and ann are one person
            kept = sha(token.encode())
            db.execute("INSERT INTO users(name, role, token) VALUES(?,?,?)", (name, role, kept))
            self._log(db, "audit", by, "user.add", name, {"role": role, "token": sha(kept.encode())})
        return token

    def disable_user(self, name: str, by: str = "cli") -> None:
        with self.tx() as db:
            if db.execute("UPDATE users SET active=0 WHERE name=?", (name,)).rowcount != 1:
                raise Missing(f"no user {name}")
            db.execute("DELETE FROM sessions WHERE user=?", (name,))
            self._log(db, "audit", by, "user.disable", name, {})

    def role(self, name: str) -> str | None:
        r = self.rows("SELECT role FROM users WHERE name=? AND active=1", name)
        return str(r[0]["role"]) if r else None

    def login(self, token: str, ttl_s: int = 8 * 3600) -> tuple[str, str] | None:
        """A session token for an access token, or None."""
        want = sha(token.encode())
        for r in self.rows("SELECT name, token FROM users WHERE active=1"):
            if hmac.compare_digest(r["token"], want):
                return r["name"], self.open_session(r["name"], ttl_s)
        return None

    def open_session(self, user: str, ttl_s: int) -> str:
        raw = secrets.token_urlsafe(32)
        with self.tx() as db:
            db.execute("DELETE FROM sessions WHERE expires<?", (self.clock(),))
            row = (sha(raw.encode()), user, secrets.token_urlsafe(24), self.clock() + ttl_s * 1_000_000)
            db.execute("INSERT INTO sessions VALUES(?,?,?,?)", row)
            self._log(db, "access", user, "login", "", {"session": sha(canonical_json(list(row)))})
        return raw

    def session(self, raw: str) -> tuple[str, str, str] | None:
        """(user, role, csrf) of a live session."""
        r = self.rows(
            "SELECT s.user, s.csrf, u.role FROM sessions s JOIN users u ON u.name=s.user WHERE s.token=? AND s.expires>=? AND u.active=1",
            sha(raw.encode()),
            self.clock(),
        )
        return (r[0]["user"], r[0]["role"], r[0]["csrf"]) if r else None

    def logout(self, raw: str) -> None:
        with self.tx() as db:
            db.execute("DELETE FROM sessions WHERE token=?", (sha(raw.encode()),))

    # ── versions ────────────────────────────────────────────────────────────────────────────────

    def version(self, vid: str) -> Version:
        r = self.rows("SELECT * FROM versions WHERE id=?", vid)
        if not r:
            raise Missing("no such version")
        return Version(**dict(r[0]))

    def find_version(self, prefix: str) -> Version:
        if len(prefix) < 6 or any(c not in "0123456789abcdef" for c in prefix):
            raise Missing("no such version")
        r = self.rows("SELECT * FROM versions WHERE id LIKE ?", prefix + "%")
        if len(r) != 1:
            raise Missing("no such version")
        return Version(**dict(r[0]))

    def versions(self) -> list[Version]:
        return [Version(**dict(r)) for r in self.rows("SELECT * FROM versions ORDER BY seq")]

    def head(self) -> Version | None:
        r = self.rows("SELECT v.* FROM heads h JOIN versions v ON v.id=h.version ORDER BY v.seq DESC LIMIT 1")
        return Version(**dict(r[0])) if r else None

    def manifest(self, vid: str) -> dict[str, Any]:
        doc: dict[str, Any] = json.loads(self.objects.get(vid))
        return doc

    def load(self, vid: str) -> dm.Dataset:
        """The dataset of a version, with its pictures. Cached: versions never change."""
        with self.lock:
            if vid not in self._datasets:
                ds = dm.from_objects(self.manifest(vid)["tree"], self.objects.get)
                ds.open_frames = self._opener(ds)
                self._datasets[vid] = ds
                while len(self._datasets) > 4:
                    self._datasets.pop(next(iter(self._datasets)))
            return self._datasets[vid]

    def _opener(self, ds: dm.Dataset) -> Callable[[str], Frames | None]:
        def path(digest: str) -> Path:
            try:
                return self.objects.path(digest)
            except Missing as exc:
                raise MediaError("the store does not have the media file") from exc

        return dm.opener(ds, path)

    def _report(self, vid: str) -> tuple[list[Finding], list[str], dict[str, str]]:
        with self.lock:
            if vid not in self._reports:
                doc = json.loads(self.objects.get(self.version(vid).report))
                self._reports[vid] = ([Finding.from_dict(f) for f in doc["findings"]], list(doc["skipped"]), dict(doc["subjects"]))
                while len(self._reports) > 8:
                    self._reports.pop(next(iter(self._reports)))
            return self._reports[vid]

    def findings(self, vid: str) -> list[Finding]:
        return self._report(vid)[0]

    def skipped(self, vid: str) -> list[str]:
        return self._report(vid)[1]

    def subjects(self, vid: str) -> dict[str, str]:
        """Finding -> hash of the data it rests on in this version."""
        return self._report(vid)[2]

    def _commit(
        self,
        ds: dm.Dataset,
        parent: Version | None,
        op: dict[str, Any],
        author: str,
        note: str,
        decisions: list[int],
        blocked: list[str],
    ) -> Version:
        """Write a new version. Objects first; the database row, in one transaction, makes it exist."""
        tree, blobs = dm.objects(ds)
        for data in blobs.values():
            self.objects.put(data)
        manifest = {"format": VERSION_FORMAT, "tree": tree, "parents": [parent.id] if parent else [], "op": op}
        vid = self.objects.put(canonical_json(manifest))
        content = sha(canonical_json(tree))
        ds.open_frames = self._opener(ds)
        rep = detect.run(ds)
        subjects = {f.id: subject(ds, f) for f in rep.findings}
        made = {"findings": [f.as_dict() for f in rep.findings], "skipped": rep.skipped, "subjects": subjects}
        report = self.objects.put(canonical_json(made))
        crash_point("after_objects")
        with self.tx() as db:
            head = db.execute("SELECT version FROM heads WHERE dataset=?", (ds.name,)).fetchone()
            if (head["version"] if head else None) != (parent.id if parent else None):
                raise Conflict("another version was published in the meantime; look at it and try again")
            if db.execute("SELECT 1 FROM versions WHERE id=?", (vid,)).fetchone():
                raise Conflict("this version already exists")
            for d in decisions:  # detection took a while: is each of them still the last word, and not published yet?
                last = db.execute(
                    "SELECT MAX(seq) AS n FROM decisions WHERE finding=(SELECT finding FROM decisions WHERE seq=?)", (d,)
                ).fetchone()["n"]
                if last != d or db.execute("SELECT 1 FROM published WHERE decision=?", (d,)).fetchone():
                    raise Conflict("a decision was changed while the version was made; look at it and publish again")
            seq = db.execute("SELECT COALESCE(MAX(seq), 0) + 1 AS n FROM versions").fetchone()["n"]
            db.execute(
                "INSERT INTO versions VALUES(?,?,?,?,?,?,?,?,?,?)",
                (vid, seq, ds.name, parent.id if parent else None, content, op["kind"], report, author, self.clock(), note),
            )
            if head:
                db.execute("UPDATE heads SET version=? WHERE dataset=?", (vid, ds.name))
            else:
                db.execute("INSERT INTO heads VALUES(?,?)", (ds.name, vid))
            for d in decisions:
                db.execute("INSERT INTO published VALUES(?,?)", (d, vid))
            row = Version(**dict(db.execute("SELECT * FROM versions WHERE id=?", (vid,)).fetchone())).row()
            detail = {
                "version": vid,
                "row": row,
                "content": content,
                "findings": len(rep.findings),
                "decisions": decisions,
                "blocked": blocked,
            }
            self._log(db, "audit", author, f"version.{op['kind']}", vid, detail)
            crash_point("before_commit")
        return self.version(vid)

    def import_folder(self, folder: Path, author: str, note: str = "") -> Version:
        """Read a dataset folder completely, or not at all."""
        folder = folder.resolve()
        raw = folder / "dataset.json"
        if not raw.is_file():
            raise FormatError(str(raw), ["dataset.json is missing"])
        manifest = raw.read_bytes()
        doc = dm.parse_manifest(manifest)
        if self.rows("SELECT 1 FROM heads"):
            raise Conflict("this store already holds a dataset; use a separate store for another one")
        media = dm.media_named(doc)
        files: dict[str, str] = {}
        problems = []
        for rel in dm.files_named(doc):
            p = (folder / rel).resolve()
            if not p.is_relative_to(folder) or not p.is_file():
                problems.append(f"{rel}: the file does not exist")
            elif rel not in media and p.stat().st_size > MAX_FILE:
                problems.append(f"{rel}: the file is too large")
        if problems:
            raise FormatError("dataset", problems)
        dm.build(manifest, lambda rel: (folder / rel).read_bytes())  # everything must parse before anything is stored
        for rel in dm.files_named(doc):
            files[rel] = self.objects.put_file(folder / rel)
        op = {"kind": "import", "manifest": self.objects.put(manifest), "files": files}
        return self._commit(self._replay(op, None), None, op, author, _clean(note), [], [])

    def add_layer(
        self, base: str, clip: str, annotator: str, fmt: str, data: bytes, labels: bytes | None, author: str, note: str = ""
    ) -> tuple[Version, list[str]]:
        """Add or replace one annotator's layer of one clip from an uploaded file."""
        head = self.head()
        if head is None or head.id != base:
            raise Conflict("the dataset changed while you were looking at it")
        ds = self.load(head.id)
        if clip not in ds.clips:
            raise Missing(f"no clip {clip[:64]}")
        if not dm.ID.match(annotator):
            raise StoreError("annotator names are letters, digits, dot, dash or underscore")
        known = {who.lower(): who for (c, who) in ds.layers if c == clip}
        if known.get(annotator.lower(), annotator) != annotator:
            raise StoreError(f"this annotator is already known as {known[annotator.lower()]}")
        layer, warnings = dm.read_layer(fmt, data, clip, annotator, "upload", labels)  # raises before anything is stored
        new = ds.copy()
        new.layers[(clip, annotator)] = layer
        if sha(canonical_json(dm.objects(new)[0])) == head.content:
            raise Conflict("nothing changed: the current version already contains exactly this")
        op: dict[str, Any] = {"kind": "layer", "clip": clip, "annotator": annotator, "format": fmt}
        with self.lock:  # a file that cannot become a version any more is not kept
            now = self.head()
            if now is None or now.id != base:
                raise Conflict("the dataset changed while you were looking at it")
            op["file"] = self.objects.put(data)
            op["labels"] = self.objects.put(labels) if labels is not None and fmt == "mot" else None
        return self._commit(self._replay(op, head), head, op, author, _clean(note), [], []), warnings

    def _replay(self, op: dict[str, Any], parent: Version | None, parent_ds: dm.Dataset | None = None) -> dm.Dataset:
        """The dataset an operation gives. The only way a version's content is ever computed."""
        if op["kind"] == "import":
            files = op["files"]
            ds = dm.build(self.objects.get(op["manifest"]), lambda rel: self.objects.get(files[rel]))
            for c in ds.clips.values():
                c.media = files[dm.safe_path(c.media)] if c.media else ""
            return ds
        if parent_ds is None:
            if parent is None:
                raise StoreError("this operation needs a parent")
            parent_ds = self.load(parent.id)
        if op["kind"] == "layer":
            ds = parent_ds.copy()
            labels = self.objects.get(op["labels"]) if op["labels"] else None
            layer, _ = dm.read_layer(op["format"], self.objects.get(op["file"]), op["clip"], op["annotator"], "upload", labels)
            ds.layers[(op["clip"], op["annotator"])] = layer
            return ds
        if op["kind"] == "apply":
            return edits.apply(parent_ds, [o for group in op["groups"] for o in group["ops"]])
        raise StoreError(f"unknown operation kind {op['kind']!r}")

    def rebuild(self, vid: str) -> dict[str, Any]:
        """Compute a version again from its sources, through every ancestor, and compare every byte."""
        chain = []
        v: Version | None = self.version(vid)
        while v is not None:
            chain.append(v)
            v = self.version(v.parent) if v.parent else None
        ds: dm.Dataset | None = None
        steps = []
        for ver in reversed(chain):
            doc = self.manifest(ver.id)
            ds = self._replay(doc["op"], None, ds)
            tree, blobs = dm.objects(ds)
            made = sha(canonical_json({"format": VERSION_FORMAT, "tree": tree, "parents": doc["parents"], "op": doc["op"]}))
            wrong = [h for h, data in blobs.items() if self.objects.get(h) != data]
            steps.append({"version": ver.id, "rebuilt": made, "same": made == ver.id and not wrong, "objects": len(blobs)})
        return {"version": vid, "same": all(s["same"] for s in steps), "steps": steps}

    # ── decisions ───────────────────────────────────────────────────────────────────────────────

    def decisions(self, finding: str | None = None) -> list[Decision]:
        if finding is not None:
            found = self.rows(DECISIONS + "WHERE d.finding=? ORDER BY d.seq", finding)
        else:
            found = self.rows(DECISIONS + "ORDER BY d.seq")
        return [Decision(**{**dict(r), "ops": json.loads(r["ops"])}) for r in found]

    def _in_force(self) -> dict[str, Decision]:
        out: dict[str, Decision] = {}
        for d in self.decisions():
            if d.action == "undo":
                out.pop(d.finding, None)
            else:
                out[d.finding] = d
        return out

    def current(self) -> dict[str, Decision]:
        """The decision in force for each finding of the current version. An undo leaves none, and so does a change
        of the data the decision was about."""
        head = self.head()
        now = self.subjects(head.id) if head else {}
        return {k: d for k, d in self._in_force().items() if d.published or now.get(k) == d.subject}

    def outdated(self) -> list[Decision]:
        """Decisions about findings that are still there, on data that is not: to be decided again."""
        head = self.head()
        now = self.subjects(head.id) if head else {}
        found = [d for k, d in self._in_force().items() if not d.published and k in now and now[k] != d.subject]
        return sorted(found, key=lambda d: d.seq)

    @staticmethod
    def state(d: Decision | None) -> str:
        """open | accepted | confirmed | rejected | returned (fixed in an earlier version, and found again)"""
        if d is None:
            return "open"
        if d.action == "reject":
            return "rejected"
        if not d.ops:
            return "confirmed"
        return "returned" if d.published else "accepted"

    def decide(
        self,
        base: str,
        fid: str,
        action: str,
        reason: str,
        user: str,
        role: str,
        ops: list[dict[str, Any]] | None = None,
        seen: int = 0,
    ) -> Decision:
        """Record one person's decision. `seen` is the last decision they saw on this finding (0: none)."""
        if not can(role, "decide"):
            raise NotAllowed("only a reviewer decides")
        if action not in ACTIONS:
            raise StoreError("unknown action")
        reason = " ".join(reason.split())
        if not 3 <= len(reason) <= MAX_REASON:
            raise StoreError(f"a reason of 3 to {MAX_REASON} characters is needed")
        if why := bad_text(reason, MAX_REASON):
            raise StoreError(f"the reason {why}")
        head = self.head()
        if head is None or head.id != base:
            raise Conflict("the dataset changed while you were looking at it")
        f = next((x for x in self.findings(head.id) if x.id == fid), None)
        if f is None:
            raise Missing("no such finding in the current version")
        who = parties(f)
        if action in ("accept", "fix"):
            groups = [edits.check(o) for o in (list(f.fix) if ops is None else ops)]
            if action == "fix" and not groups:
                raise StoreError("a fix needs at least one change")
            for o in groups:
                if o["clip"] != f.clip and not (f.kind == "leakage" and o["clip"] == f.key):
                    raise StoreError("a fix may only change the clip of the finding")
            ds = self.load(head.id)
            edits.apply(ds, groups)  # it must fit before it is recorded
            if why := edits.conflict(ds, {}, groups):
                raise StoreError(f"the change contradicts itself: {why}")
            who |= {o[k].lower() for o in groups for k in ("annotator", "from") if k in o and (k != "from" or o["op"] == "copy_shapes")}
        else:
            groups = []
        if action == "undo":  # whose work the undone change was made on counts as much as whose the finding is about
            who |= {o["annotator"].lower() for d in self.decisions(fid)[-1:] for o in d.ops if "annotator" in o}
        if user.lower() in who:
            raise NotAllowed("the annotator of the work cannot decide about it")
        about = self.subjects(head.id)[fid]
        touched_now = touched(self.load(head.id), groups) if groups else ""
        with self.tx() as db:
            last = db.execute("SELECT seq, action, user FROM decisions WHERE finding=? ORDER BY seq DESC LIMIT 1", (fid,)).fetchone()
            if (last["seq"] if last else 0) != seen:
                raise Conflict("somebody else decided about this finding in the meantime")
            if action == "undo":
                if last is None or last["action"] == "undo":
                    raise StoreError("there is nothing to undo")
                if db.execute("SELECT 1 FROM published WHERE decision=?", (last["seq"],)).fetchone():
                    raise StoreError("the decision is in a published version; a new decision is needed instead")
            at = db.execute("SELECT version FROM heads").fetchone()
            if at is None or at["version"] != head.id:
                raise Conflict("the dataset changed while you were looking at it")
            seq = db.execute("SELECT COALESCE(MAX(seq), 0) + 1 AS n FROM decisions").fetchone()["n"]
            made = Decision(seq, fid, head.id, action, groups, reason, user, self.clock(), about, touched_now, None)
            db.execute(
                "INSERT INTO decisions VALUES(?,?,?,?,?,?,?,?,?,?)",
                (seq, fid, head.id, action, canonical_json(groups).decode(), reason, user, made.ts, about, touched_now),
            )
            detail = {"decision": seq, "row": made.row(), "kind": f.kind, "clip": f.clip, "reason": reason}
            self._log(db, "audit", user, f"decision.{action}", fid, detail)
        return made

    def pending(self) -> list[Decision]:
        """Accepted changes that are not in a version yet, oldest first."""
        return sorted((d for d in self.current().values() if d.ops and d.published is None), key=lambda d: d.seq)

    def publish(self, base: str, user: str, role: str, note: str = "") -> tuple[Version, list[dict[str, str]]]:
        """Apply every accepted change as a new version. A change made on data that has changed since, or one that
        wants something else of the same place than an earlier one, is left out and reported, never forced."""
        if not can(role, "publish"):
            raise NotAllowed("only a steward publishes")
        head = self.head()
        if head is None or head.id != base:
            raise Conflict("the dataset changed while you were looking at it")
        ds = self.load(head.id)
        groups: list[dict[str, Any]] = []
        used: list[int] = []
        blocked: list[dict[str, str]] = []
        taken: dict[edits.Cell, str] = {}
        flat: list[dict[str, Any]] = []
        for d in self.pending():
            why = "" if touched(ds, d.ops) == d.touched else "the data it changes is not the data it was made for"
            try:
                why = why or edits.conflict(ds, taken, d.ops)
                new = [o for o in d.ops if o not in flat]  # two findings may ask for the same change
                if not why:
                    edits.apply(ds, flat + new)
            except edits.OpError as exc:
                why = str(exc)
            if why:
                blocked.append({"finding": d.finding, "why": why})
                continue
            flat += new
            groups.append({"finding": d.finding, "ops": new})
            used.append(d.seq)
        if not groups:
            said = f": {blocked[0]['why']}" if blocked else ""
            raise StoreError(f"there are no accepted changes that can be published{said}")
        op = {"kind": "apply", "groups": groups}
        v = self._commit(self._replay(op, head), head, op, user, _clean(note), used, [b["finding"] for b in blocked])
        return v, blocked

    # ── health ──────────────────────────────────────────────────────────────────────────────────

    def verify(self, anchor: str = "", access_anchor: str = "") -> list[str]:
        """Every problem with the store: damaged or missing objects, broken chains, rows that the logs do not know or
        know otherwise, versions that do not add up. `anchor`, `access_anchor`: SEQ:HASH of the two logs noted down
        earlier; without them a log whose last entries were taken away, or a whole older copy, looks whole."""
        out = []
        for table, kept in (("audit", anchor), ("access", access_anchor)):
            if why := self.verify_log(table, kept):
                out.append(f"{table} log: {why}")
        out += self._verify_rows()
        parent: str | None = None
        for v in self.versions():
            if v.parent != parent:
                out.append(f"version {v.id[:12]}: it does not follow the version before it")
            parent = v.id
            try:
                out += [f"version {v.id[:12]}: {why}" for why in self._verify_version(v)]
            except (StoreError, KeyError, TypeError, AttributeError, ValueError, OSError) as exc:
                out.append(f"version {v.id[:12]}: {exc}")
        return out

    def _verify_version(self, v: Version) -> list[str]:
        doc = self.manifest(v.id)
        op = doc["op"]
        out = []
        if sha(canonical_json(doc["tree"])) != v.content:
            out.append("the content hash does not match")
        if doc["parents"] != ([v.parent] if v.parent else []) or op["kind"] != v.kind:
            out.append("its row says something else than its manifest")
        refs, big = {doc["tree"]["schema"], v.report}, set()
        for c in doc["tree"]["clips"]:
            refs |= {c["frames"], *c["layers"].values()} | ({c["kinematics"]["data"]} if c["kinematics"] else set())
            big |= {c["media"]} if c["media"] else set()
        if op["kind"] == "import":  # what it was made from, or it could not be rebuilt
            refs.add(op["manifest"])
            big |= set(op["files"].values())
        elif op["kind"] == "layer":
            refs |= {op["file"]} | ({op["labels"]} if op["labels"] else set())
        for h in sorted(refs):
            self.objects.get(h)
        for h in sorted(big - refs):
            digest = hashlib.sha256()
            with self.objects.path(h).open("rb") as fh:
                while chunk := fh.read(1 << 20):
                    digest.update(chunk)
            if digest.hexdigest() != h:
                out.append(f"file {h[:12]} is damaged")
        return out

    def _verify_rows(self) -> list[str]:
        """The tables against what the audit log says went into them."""
        said: dict[str, dict[Any, str]] = {"decision": {}, "version": {}}
        published: dict[int, str] = {}
        users: dict[str, tuple[str, int, str]] = {}
        for r in self.rows(ALL["audit"]):
            try:
                detail = json.loads(r["detail"])
            except ValueError:
                return ["audit log: an entry cannot be read"]
            if r["action"].startswith("decision."):
                said["decision"][detail.get("decision")] = detail.get("row", "")
            elif r["action"] in ("version.import", "version.layer", "version.apply"):
                said["version"][detail.get("version")] = detail.get("row", "")
                published |= {d: detail.get("version") for d in detail.get("decisions", [])}
            elif r["action"] == "user.add":
                users[r["target"]] = (detail.get("role"), 1, detail.get("token", ""))
            elif r["action"] == "user.disable" and r["target"] in users:
                users[r["target"]] = (users[r["target"]][0], 0, users[r["target"]][2])
        out = []
        have: dict[str, dict[Any, str]] = {
            "decision": {d.seq: d.row() for d in self.decisions()},
            "version": {v.id: v.row() for v in self.versions()},
        }
        for what in ("decision", "version"):
            for k in sorted(set(said[what]) | set(have[what]), key=str):
                name = f"{what} {str(k)[:12]}"
                if k not in have[what]:
                    out.append(f"{name}: the audit log has it, the table does not")
                elif k not in said[what]:
                    out.append(f"{name}: the table has it, the audit log does not")
                elif have[what][k] != said[what][k]:
                    out.append(f"{name}: the row was changed")
        if {r["decision"]: r["version"] for r in self.rows("SELECT * FROM published")} != published:
            out.append("published: the table differs from the audit log")
        vs = self.versions()
        heads = [r["version"] for r in self.rows("SELECT version FROM heads")]
        if heads != ([vs[-1].id] if vs else []):
            out.append("head: it is not the last version")
        now = {r["name"]: (r["role"], r["active"], sha(r["token"].encode())) for r in self.rows("SELECT * FROM users")}
        if now != users:
            out.append("users: the table differs from the audit log")
        opened = {json.loads(r["detail"]).get("session") for r in self.rows("SELECT detail FROM access WHERE action='login'")}
        if any(sha(canonical_json(list(r))) not in opened for r in self.rows("SELECT token, user, csrf, expires FROM sessions")):
            out.append("sessions: one was not opened by signing in")
        return out


def _clean(note: str) -> str:
    """A note on one line, of characters that can be written back."""
    return " ".join("".join(c for c in note if not bad_text(c) or c.isspace()).split())[:MAX_REASON]


def parties(f: Finding) -> set[str]:
    """Whose work a finding is about: nobody decides about their own. A disagreement is about two."""
    names = {f.annotator} | ({f.key.partition("|")[0]} if f.kind == "disagreement" else set())
    return {n.lower() for n in names if n}


def _chain(key: bytes, prev: str, seq: int, ts: int, actor: str, action: str, target: str, detail: str) -> str:
    data = canonical_json([prev, seq, ts, actor, action, target, detail])
    return hmac.new(key, data, hashlib.sha256).hexdigest() if key else sha(data)
