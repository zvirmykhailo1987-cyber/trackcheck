# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Pull annotations from a CVAT server through its documented REST API. Read only: nothing is written back.

The calls are those of CVAT's OpenAPI file (https://github.com/cvat-ai/cvat/blob/develop/cvat/schema.yml,
version 2.84.1 when this was written):

    GET  /api/tasks                                list, paged by ``next``
    GET  /api/tasks/{id}                           name, size, media type
    GET  /api/tasks/{id}/data/meta                 deleted frames, frame range
    POST /api/tasks/{id}/dataset/export?format=... 202 with ``rq_id``
    GET  /api/requests/{rq_id}                     queued | started | failed | finished, ``result_url``

Tested in CI against a fake server (scripts/fake_cvat.py); checked by hand against a live CVAT 2.83.0
(scripts/cvat_live_check.py, evals/results/cvat-live.json).
"""

from __future__ import annotations

import io
import lzma
import time
import zipfile
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote, urlsplit

import httpx

from trackcheck.formats import MAX_FILE
from trackcheck.model import FormatError, load_json

FORMAT = "CVAT for video 1.1"
ACCEPT = "application/vnd.cvat+json"
MAX_PAGES = 200
MAX_WAIT_S = 600
MAX_EXPORT = 200 * 1024 * 1024


MAX_JSON = 20 * 1024 * 1024


class CvatError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class Answer:
    status: int
    headers: dict[str, str]  # names in lower case
    body: bytes


class CvatClient:
    def __init__(
        self,
        base: str,
        token: str,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], float] = time.monotonic,
        tries: int = 4,
    ) -> None:
        try:
            parts = urlsplit(base)
            port = parts.port
        except ValueError as exc:
            raise CvatError(f"the server address cannot be read: {exc}") from exc
        if not token or not token.isascii() or not token.isprintable():
            raise CvatError("the token is not a token")
        if parts.scheme not in ("http", "https") or not parts.hostname or parts.username or parts.query or parts.fragment:
            raise CvatError("the server address must be like https://cvat.example.com")
        local = parts.hostname in ("localhost", "127.0.0.1", "::1")
        if parts.scheme == "http" and not local:
            raise CvatError("a token is only sent over https")
        self.origin = (parts.scheme, parts.hostname, port or {"http": 80, "https": 443}[parts.scheme])
        self.base = base.rstrip("/")
        self.sleep, self.now, self.tries = sleep, now, tries
        self.http = httpx.Client(
            timeout=30,
            transport=transport,
            follow_redirects=False,  # a redirect could carry the token to another host
            headers={"Authorization": f"Bearer {token}", "Accept": ACCEPT, "Accept-Encoding": "identity", "User-Agent": "trackcheck"},
        )

    def close(self) -> None:
        self.http.close()

    def _own(self, url: str) -> str:
        """An address the server gave us, only if it is on the same server."""
        full = url if "://" in url else self.base + ("" if url.startswith("/") else "/") + url
        try:
            p = urlsplit(full)
            same = (p.scheme, p.hostname, p.port or {"http": 80, "https": 443}.get(p.scheme)) == self.origin and not p.username
        except ValueError as exc:
            raise CvatError("the server sent an address that cannot be read") from exc
        if not same:
            raise CvatError("the server pointed to another host; refused, because the token would go there")
        return full

    def _read(self, method: str, url: str, limit: int, **kw: Any) -> Answer:
        """One answer, read piece by piece and dropped when it grows too large. It was asked for unpacked: a packed
        one is unpacked by the piece, and one piece may be gigabytes."""
        with self.http.stream(method, url, **kw) as r:
            parts, size = [], 0
            if r.headers.get("content-encoding", "identity").strip().lower() not in ("", "identity"):
                raise CvatError("the answer is packed, and was asked for unpacked")
            if 200 <= r.status_code < 300 or r.status_code == 409:
                for part in r.iter_bytes(1 << 16):
                    size += len(part)
                    if size > limit:
                        raise CvatError(f"the answer is larger than {limit // 2**20} MB")
                    parts.append(part)
            return Answer(r.status_code, dict(r.headers), b"".join(parts))

    def _call(self, method: str, url: str, limit: int = 0, running: bool = False, **kw: Any) -> Answer:
        """Retries what may pass by itself: 429, 5xx and a lost connection, with a growing wait. `running`: 409 is an
        answer (the same export is under way), not a refusal."""
        wait = 1.0
        for attempt in range(1, self.tries + 1):
            try:
                r = self._read(method, self._own(url), limit or MAX_JSON, **kw)
            except (httpx.InvalidURL, httpx.DecodingError) as exc:
                raise CvatError(f"the answer or the address cannot be read ({type(exc).__name__})") from exc
            except httpx.TransportError as exc:
                if attempt == self.tries:
                    raise CvatError(f"the server cannot be reached ({type(exc).__name__})") from exc
                self.sleep(wait)
                wait = min(wait * 2, 30)
                continue
            if r.status == 429 or r.status >= 500:
                if attempt == self.tries:
                    raise CvatError(f"the server answers {r.status}")
                after = r.headers.get("retry-after", "")
                self.sleep(min(int(after), 60) if after.isascii() and after.isdigit() and len(after) < 9 else wait)
                wait = min(wait * 2, 30)
                continue
            if r.status in (401, 403):
                raise CvatError("the server refused the token" if r.status == 401 else "the token has no access to this")
            if r.status == 404:
                raise CvatError("there is no such task")
            if not 200 <= r.status < 300 and not (running and r.status == 409):
                raise CvatError(f"the server answers {r.status}")
            return r
        raise CvatError("no answer")

    def _json(self, method: str, url: str, **kw: Any) -> dict[str, Any]:
        r = self._call(method, url, **kw)
        try:
            doc = load_json(r.body, "answer")
        except FormatError as exc:
            raise CvatError("the answer is not JSON") from exc
        if not isinstance(doc, dict):
            raise CvatError("the answer is not an object")
        return doc

    def tasks(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        url: str | None = "/api/tasks?page_size=100"
        for _ in range(MAX_PAGES):
            doc = self._json("GET", url or "")
            rows = doc.get("results")
            if not isinstance(rows, list):
                raise CvatError("the task list has no 'results'")
            out += [{"id": t.get("id"), "name": t.get("name"), "size": t.get("size")} for t in rows if isinstance(t, dict)]
            url = doc.get("next")
            if not url:
                return out
        raise CvatError(f"more than {MAX_PAGES} pages")

    def task(self, task_id: int) -> dict[str, Any]:
        return self._json("GET", f"/api/tasks/{int(task_id)}")

    def data_meta(self, task_id: int) -> dict[str, Any]:
        return self._json("GET", f"/api/tasks/{int(task_id)}/data/meta")

    def export(self, task_id: int, every_s: float = 2.0) -> bytes:
        """The annotations.xml of a task, as 'CVAT for video 1.1'."""
        started = self._json(
            "POST", f"/api/tasks/{int(task_id)}/dataset/export", running=True, params={"format": FORMAT, "save_images": "false"}
        )  # 202, or 409 when the same export is already running: both carry rq_id
        rq = started.get("rq_id")
        if not isinstance(rq, str) or not rq:
            raise CvatError("the export did not start: no rq_id in the answer")
        deadline = self.now() + MAX_WAIT_S
        while True:
            doc = self._json("GET", f"/api/requests/{quote(rq, safe='')}")
            status = doc.get("status")
            if status == "finished":
                break
            if status == "failed":
                raise CvatError(f"the export failed: {str(doc.get('message', ''))[:120]}")
            if status not in ("queued", "started"):
                raise CvatError(f"unknown export status {str(status)[:20]!r}")
            if self.now() >= deadline:
                raise CvatError("the export did not finish in time")
            self.sleep(every_s)
        url = doc.get("result_url")
        if not isinstance(url, str):
            raise CvatError("the export finished without a result_url")
        return annotations_xml(self._call("GET", url, MAX_EXPORT).body)


def annotations_xml(data: bytes) -> bytes:
    """annotations.xml out of CVAT's zip (or the file itself). The size is checked before it is unpacked."""
    if data[:2] != b"PK":
        start = data[:400].removeprefix(b"\xef\xbb\xbf").lstrip()
        if not start.startswith((b"<?xml", b"<annotations")) or b"<html" in data[:2000].lower():
            raise CvatError("the server sent something that is not an annotation file")
        if len(data) > MAX_FILE:
            raise CvatError("annotations.xml is too large")
        return data
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            info = next((i for i in z.infolist() if i.filename == "annotations.xml"), None)
            if info is None:
                raise CvatError("the export has no annotations.xml")
            if info.file_size > MAX_FILE:
                raise CvatError("annotations.xml is too large")
            with z.open(info) as fh:
                out = fh.read(MAX_FILE + 1)
    except (zipfile.BadZipFile, RuntimeError, NotImplementedError, EOFError, OSError, ValueError, zlib.error, lzma.LZMAError) as exc:
        if isinstance(exc, CvatError):
            raise
        raise CvatError("the export is not a readable zip") from exc
    if len(out) > MAX_FILE:
        raise CvatError("annotations.xml is too large")
    return out
