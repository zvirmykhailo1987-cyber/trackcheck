# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""A CVAT server that only does what the client needs, with the faults a real one has: slow exports, 429, 5xx,
paging, a running export (409). It follows CVAT's OpenAPI file; it is not CVAT.

    python scripts/fake_cvat.py --port 8199 --xml annotations.xml      # token: demo
"""

from __future__ import annotations

import io
import json
import sys
import zipfile
from collections.abc import Callable
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit


class FakeCvat:
    def __init__(self, xml: bytes, token: str = "demo", base: str = "http://127.0.0.1:8199") -> None:
        self.xml, self.token, self.base = xml, token, base
        self.polls = 0
        self.ready_after = 2
        self.fail = ""  # failed | strange | no_url | elsewhere | no_rq | never
        self.hiccups: list[int] = []  # status codes answered first
        self.retry_after = ""
        self.zipped = True
        self.conflict = False
        self.seen: list[tuple[str, str]] = []

    def handle(self, method: str, url: str, headers: dict[str, str]) -> tuple[int, dict[str, str], bytes]:
        p = urlsplit(url)
        path, q = p.path, parse_qs(p.query)
        self.seen.append((method, path))
        if self.hiccups:
            return self.hiccups.pop(0), ({"Retry-After": self.retry_after} if self.retry_after else {}), b"later"
        if headers.get("authorization") != f"Bearer {self.token}":
            return 401, {}, b'{"detail":"Authentication credentials were not provided."}'

        def js(value: Any, code: int = 200) -> tuple[int, dict[str, str], bytes]:
            return code, {"Content-Type": "application/vnd.cvat+json"}, json.dumps(value).encode()

        if (method, path) == ("GET", "/api/tasks"):
            page = int(q.get("page", ["1"])[0])
            rows = [{"id": i, "name": f"task {i}", "size": 10} for i in range(page * 2 - 1, page * 2 + 1)]
            return js(
                {
                    "count": 4,
                    "next": f"{self.base}/api/tasks?page={page + 1}" if page < 2 else None,
                    "previous": None,
                    "results": rows,
                }
            )
        if path == "/api/tasks/7":
            return js({"id": 7, "name": "task 7", "size": 10, "mode": "interpolation"})
        if path == "/api/tasks/7/data/meta":
            return js({"size": 10, "start_frame": 0, "stop_frame": 9, "deleted_frames": [], "frames": None})
        if path == "/api/tasks/8":
            return js({"detail": "You do not have permission"}, 403)
        if (method, path) == ("POST", "/api/tasks/7/dataset/export"):
            if q.get("format") != ["CVAT for video 1.1"] or q.get("save_images") != ["false"]:
                return js({"detail": "bad format"}, 405)
            return js({} if self.fail == "no_rq" else {"rq_id": "action=export&target=task&id=7"}, 409 if self.conflict else 202)
        if path.startswith("/api/requests/") and unquote(path.rsplit("/", 1)[1]) == "action=export&target=task&id=7":
            self.polls += 1
            if self.fail == "never" or self.polls <= self.ready_after:
                return js({"id": "x", "status": "queued" if self.polls == 1 else "started", "progress": 0.5})
            if self.fail == "failed":
                return js({"id": "x", "status": "failed", "message": "disk full"})
            if self.fail == "strange":
                return js({"id": "x", "status": "melted"})
            url = (
                None
                if self.fail == "no_url"
                else "https://elsewhere.example/x"
                if self.fail == "elsewhere"
                else f"{self.base}/api/tasks/7/dataset/download?rq_id=x"
            )
            return js({"id": "x", "status": "finished", "result_url": url})
        if path == "/api/tasks/7/dataset/download":
            if not self.zipped:
                return 200, {}, self.xml
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as z:
                z.writestr("annotations.xml", self.xml)
            return 200, {"Content-Type": "application/zip"}, buf.getvalue()
        return js({"detail": "Not found."}, 404)


def serve(fake: FakeCvat, port: int) -> Callable[[], None]:
    """Run it over real HTTP; returns a function that stops it."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def _go(self) -> None:
            code, headers, body = fake.handle(self.command, self.path, {k.lower(): v for k, v in self.headers.items()})
            self.send_response(code)
            for k, v in headers.items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = do_POST = _go

        def log_message(self, *_a: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server.shutdown


if __name__ == "__main__":
    import argparse
    import time
    from pathlib import Path

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8199)
    ap.add_argument("--xml", type=Path, required=True)
    a = ap.parse_args()
    serve(FakeCvat(a.xml.read_bytes(), base=f"http://127.0.0.1:{a.port}"), a.port)
    print(f"fake CVAT on http://127.0.0.1:{a.port}, token 'demo'", flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        sys.exit(0)
