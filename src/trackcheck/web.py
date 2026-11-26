# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""The console: what is wrong with a dataset, the pictures behind every claim, and the people's decisions.

    TRACKCHECK_STORE=var/store uvicorn trackcheck.web:create_app --factory --port 8163      # users with tokens
    TRACKCHECK_DEMO=1 uvicorn trackcheck.web:create_app --factory --port 8163               # public demo

No page runs a script. Pictures are only served to roles that may see them, and each one is logged (in the demo: in
the visitor's own copy, from their first change on; before that they look at a template everybody shares).
"""

from __future__ import annotations

import hmac
import json
import math
import os
import tempfile
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlsplit

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.exceptions import HTTPException as StarletteHTTPException

from trackcheck import __version__, advice, assist, diff, export, views
from trackcheck.dataset import READERS
from trackcheck.demo import PEOPLE, DemoPool, Full, build_demo
from trackcheck.edits import OpError
from trackcheck.formats import Unwritable
from trackcheck.media import MediaError, png
from trackcheck.model import CONFIDENCE, KINDS, UNIT, Finding, FormatError, from_units, to_units
from trackcheck.paths import HOME
from trackcheck.store import ROLES, Conflict, Decision, Missing, NotAllowed, Store, StoreError, can, parties

HERE = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(HERE / "templates"))
COOKIE = "tc_session"
PAGE = 40
MAX_BODY = 6 * 1024 * 1024
ROLE_SAYS = {
    "viewer": "numbers and text, no pictures",
    "annotator": "pictures, no decisions",
    "reviewer": "decides about findings",
    "steward": "imports, publishes, exports, reads the logs",
}
KIND_SAYS = {
    "missing_frame": "Frames lost in recording or export, or labelled without existing.",
    "missing_label": "Frames in which nothing is labelled although tools are there.",
    "track_gap": "A hole in one track while the tool can be seen.",
    "id_switch": "Two tracks exchange identities, or one goes on under a new id.",
    "teleport": "A box jumps away and comes back while the tool does not.",
    "duplicate": "The same object or the same record twice.",
    "box_outside": "A box beyond the picture, inverted or empty.",
    "invalid_mask": "A polygon or run-length mask that is not a mask, or does not fit its box or area.",
    "schema_drift": "Labels, attributes or category ids that differ from the schema.",
    "clock_offset": "The kinematics clock and the video disagree.",
    "disagreement": "Two annotators describe the same frames differently.",
    "leakage": "One recording in two splits, under one name or two.",
}


def when(ts_us: int) -> str:
    return datetime.fromtimestamp(ts_us / 1e6, UTC).strftime("%d %b %Y, %H:%M")


def num(n: float | None) -> str:
    return "—" if n is None else f"{n:,.0f}".replace(",", " ")


def pct(x: float | None, digits: int = 1) -> str:
    return "—" if x is None else f"{x * 100:.{digits}f}%"


templates.env.filters.update(when=when, num=num, pct=pct, px=lambda v: from_units(v))
templates.env.globals.update(
    KINDS=KINDS, KIND_SAYS=KIND_SAYS, STATE_LABEL=views.STATE_LABEL, CONF_LABEL=views.CONF_LABEL, ROLE_SAYS=ROLE_SAYS,
    STATES=views.STATES, CONFIDENCE=CONFIDENCE, can=can, num=num,
)  # fmt: skip


class RateLimiter:
    """Per-address sliding window with bounded memory."""

    def __init__(self, limit: int, window_s: float, max_keys: int = 10_000) -> None:
        self.limit, self.window_s, self.max_keys = limit, window_s, max_keys
        self.hits: OrderedDict[str, deque[float]] = OrderedDict()
        self.lock = threading.Lock()

    def allow(self, key: str, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        with self.lock:
            q = self.hits.pop(key, deque())
            while q and now - q[0] > self.window_s:
                q.popleft()
            self.hits[key] = q
            while len(self.hits) > self.max_keys:
                self.hits.popitem(last=False)
            if len(q) >= self.limit:
                return False
            q.append(now)
            return True


HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "same-origin",
    "X-Frame-Options": "DENY",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Content-Security-Policy": (
        "default-src 'self'; img-src 'self'; style-src 'self'; script-src 'none'; object-src 'none'; "
        "frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
    ),
}


def whole(text: str, name: str) -> int:
    """A whole number of ordinary digits, as a form should send it."""
    if not (text.isascii() and text.isdigit()) or len(text) > 9:
        raise StoreError(f"{name} must be a whole number")
    return int(text)


async def fields(request: Request) -> dict[str, str]:
    """The text fields of a form. Reading it is the only part of a decision that waits for the network."""
    return {k: v for k, v in (await request.form()).items() if isinstance(v, str)}


GATE_WAIT_S = 4.0


class BodyLimit:
    """Refuses a body over the limit, whether its length is declared or not."""

    def __init__(self, app: Any, limit: int = MAX_BODY) -> None:
        self.app, self.limit = app, limit

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http" or scope["method"] in ("GET", "HEAD"):
            await self.app(scope, receive, send)
            return
        length = dict(scope["headers"]).get(b"content-length", b"")
        if length.isdigit() and int(length) > self.limit:
            await self._refuse(send)
            return
        chunks, total, more = [], 0, True
        while more:
            message = await receive()
            if message["type"] != "http.request":
                return
            chunks.append(message.get("body", b""))
            total += len(chunks[-1])
            more = message.get("more_body", False)
            if total > self.limit:
                await self._refuse(send)
                return
        body = b"".join(chunks)
        sent = False

        async def replay() -> Any:
            nonlocal sent
            if sent:
                return await receive()
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}

        await self.app(scope, replay, send)

    @staticmethod
    async def _refuse(send: Any) -> None:
        text = b"The upload is larger than 6 MB."
        headers = [(b"content-type", b"text/plain; charset=utf-8"), (b"content-length", str(len(text)).encode())]
        headers += [(k.lower().encode(), v.encode()) for k, v in {**HEADERS, "Cache-Control": "no-store"}.items()]
        await send({"type": "http.response.start", "status": 413, "headers": headers})
        await send({"type": "http.response.body", "body": text})


@dataclass(slots=True)
class Actor:
    user: str
    role: str
    csrf: str
    sid: str
    store: Store
    private: bool  # writes to the logs of this store are allowed


class LoginNeeded(Exception):
    pass


def create_app(store: Store | None = None, demo: DemoPool | None = None) -> FastAPI:
    app = FastAPI(title="trackcheck", docs_url=None, redoc_url=None, openapi_url=None)
    app.mount("/static", StaticFiles(directory=str(HERE / "static")), name="static")
    secure = os.environ.get("TRACKCHECK_COOKIE_SECURE", "1") == "1"
    if store is None and demo is None:
        if os.environ.get("TRACKCHECK_DEMO") == "1":
            root = Path(os.environ.get("TRACKCHECK_DEMO_DIR", HOME / "var" / "demo"))
            if not (root / "store" / "state.db").is_file():
                build_demo(root)
            demo = DemoPool(root / "store", Path(os.environ.get("TRACKCHECK_SESSIONS", root / "sessions")))
        else:
            store = Store(Path(os.environ.get("TRACKCHECK_STORE", HOME / "var" / "store")))
    logins = RateLimiter(10, 600)
    writes = RateLimiter(int(os.environ.get("TRACKCHECK_WRITES_PER_MIN", "60")), 60)
    reads = RateLimiter(int(os.environ.get("TRACKCHECK_READS_PER_MIN", "1200")), 60)
    fresh = RateLimiter(int(os.environ.get("TRACKCHECK_VISITS_PER_10MIN", "10")), 600)
    checked: dict[str, tuple[float, str]] = {}  # log -> when it was last verified, and the result
    heavy = RateLimiter(int(os.environ.get("TRACKCHECK_HEAVY_PER_MIN", "6")), 60)
    gate = threading.BoundedSemaphore(int(os.environ.get("TRACKCHECK_HEAVY_AT_ONCE", "2")))
    loaded = demo is not None or (store is not None and store.head() is not None)

    def ip(request: Request) -> str:
        return request.client.host if request.client else "?"

    @contextmanager
    def turn(request: Request, what: str) -> Iterator[None]:
        """For what takes seconds of work. Few of them at a time, so that the threads that answer everybody else
        are never all taken; the work goes on when the one who asked has left."""
        if not heavy.allow(ip(request)):
            raise HTTPException(429, f"Too many {what} in a minute. Wait a little.")
        if not gate.acquire(timeout=GATE_WAIT_S):
            raise HTTPException(503, "The server is busy with other people's work. Try again in a minute.")
        try:
            yield
        finally:
            gate.release()

    # ── who is asking ───────────────────────────────────────────────────────────────────────────

    def actor(request: Request, perm: str = "read", token: str | None = None) -> Actor:
        """Who is asking. `token`: the form's token, for a request that writes; it and the role are checked before
        anything is made for the visitor."""
        sid = request.cookies.get(COOKIE, "")
        if demo is not None:
            if not DemoPool.valid(sid):
                sid = str(getattr(request.state, "sid", None) or demo.new_id())
                request.state.sid = sid
            role = demo.role(sid)
            if token is not None:
                same_token(demo.csrf(sid), token)
            write = token is not None and can(role, perm)
            if write and demo.peek(sid) is demo.shared and not fresh.allow(ip(request)):
                raise HTTPException(429, "Too many new visits from your address. Wait ten minutes.")
            own = demo.take(sid, write, ip(request))
            request.state.leased = [*getattr(request.state, "leased", []), own]
            a = Actor(PEOPLE[role], role, demo.csrf(sid), sid, own, own is not demo.shared)
        else:
            if store is None:
                raise LoginNeeded
            found = store.session(sid) if sid else None
            if found is None:
                raise LoginNeeded
            a = Actor(found[0], found[1], found[2], sid, store, True)
            if token is not None:
                same_token(a.csrf, token)
        if not can(a.role, perm):
            if a.private:
                a.store.access(a.user, "refused", request.url.path[:100], needed=perm)
            raise NotAllowed(f"your role ({a.role}) does not allow this")
        return a

    def same_token(want: str, token: str) -> None:
        if not token or not hmac.compare_digest(want.encode(), token.encode()):
            raise HTTPException(403, "The form expired. Open the page again and resend.")

    def saw(a: Actor, action: str, target: str, **detail: Any) -> None:
        if a.private:
            a.store.access(a.user, action, target, **detail)

    @app.middleware("http")
    async def frame(request: Request, call_next: Any) -> Any:
        if not request.url.path.startswith("/static/") and request.url.path != "/health":
            limiter = writes if request.method == "POST" else reads
            if not limiter.allow(ip(request)):
                return Response("Too many requests. Wait a minute.", 429, headers={"Retry-After": "60", **HEADERS})
        origin = request.headers.get("origin", "")
        if request.method == "POST" and origin and urlsplit(origin).netloc != request.headers.get("host", ""):
            return Response("This form was sent from another site.", 403, headers=HEADERS)  # the sign-in form has no token
        try:
            resp = await call_next(request)
        finally:
            for used in getattr(request.state, "leased", []):
                if demo is not None:
                    demo.release(used)
        resp.headers.update(HEADERS)
        if not request.url.path.startswith("/static/"):
            resp.headers["Cache-Control"] = "no-store"
        if demo is not None and getattr(request.state, "sid", None):
            resp.set_cookie(COOKIE, request.state.sid, httponly=True, samesite="lax", secure=secure, max_age=7200)
        return resp

    app.add_middleware(BodyLimit)

    def page(request: Request, name: str, a: Actor | None = None, status: int = 200, **ctx: Any) -> HTMLResponse:
        head = a.store.head() if a else None
        base = {"path": request.url.path, "version": __version__, "a": a, "demo": demo is not None, "head": head, "roles": ROLES}
        return templates.TemplateResponse(request, name, {**base, **ctx}, status_code=status)

    def current_actor(request: Request) -> Actor | None:
        try:
            return actor(request)
        except (LoginNeeded, NotAllowed):
            return None

    def fail(request: Request, status: int, message: str) -> Response:
        if request.url.path.startswith("/api/"):
            return JSONResponse({"error": message}, status_code=status)
        return page(request, "error.html", current_actor(request), status, code=status, message=message)

    # plain functions on purpose: they may wait for a store, and what runs on the event loop must not wait for anything

    @app.exception_handler(LoginNeeded)
    def login_needed(request: Request, _exc: Exception) -> Response:
        if request.url.path.startswith("/api/"):
            return JSONResponse({"error": "sign in first"}, status_code=401)
        return RedirectResponse("/login", 303)

    @app.exception_handler(StarletteHTTPException)
    def http_error(request: Request, exc: StarletteHTTPException) -> Response:
        unknown = exc.status_code == 404 and exc.detail == "Not Found"
        return fail(request, exc.status_code, "There is no page at this address." if unknown else str(exc.detail))

    @app.exception_handler(RequestValidationError)
    def bad_input(request: Request, _exc: RequestValidationError) -> Response:
        return fail(request, 400, "The request has a missing or malformed field.")

    @app.exception_handler(StoreError)
    def store_error(request: Request, exc: StoreError) -> Response:
        codes = {NotAllowed: 403, Conflict: 409, Missing: 404, Full: 503}
        code = next((c for kind, c in codes.items() if isinstance(exc, kind)), 400)
        return fail(request, code, str(exc)[:1].upper() + str(exc)[1:] + ".")

    @app.exception_handler(OpError)
    def op_error(request: Request, exc: OpError) -> Response:
        return fail(request, 400, f"The change does not fit: {exc}.")

    # ── reading ─────────────────────────────────────────────────────────────────────────────────

    @app.get("/", response_class=HTMLResponse)
    def home(request: Request) -> HTMLResponse:
        a = actor(request)
        head = a.store.head()
        if head is None:
            return page(request, "empty.html", a)
        ds, cur = a.store.load(head.id), a.store.current()
        found = a.store.findings(head.id)
        by_clip = {c: [f for f in found if c in (f.clip, f.key if f.kind == "leakage" else "")] for c in ds.clips}
        queue = views.ordered(found, cur, advice.saved(a.store))
        clips = [
            {"clip": c, "strip": views.strip(c, by_clip[c.id], cur),
             "open": sum(Store.state(cur.get(f.id)) in ("open", "returned") for f in by_clip[c.id])}
            for c in ds.clips.values()
        ]  # fmt: skip
        return page(
            request, "home.html", a, o=views.overview(found, cur), clips=clips, ds=ds,
            queue=[f for f in queue if Store.state(cur.get(f.id)) in ("open", "returned")][:6],
            pending=a.store.pending(), frames=sum(len(c.frames) for c in ds.clips.values()),
            records=sum(len(t.shapes) for la in ds.layers.values() for t in la.tracks), skipped=a.store.skipped(head.id),
        )  # fmt: skip

    @app.get("/queue", response_class=HTMLResponse)
    def queue(request: Request, kind: str = "", clip: str = "", conf: str = "", state: str = "todo", page_n: int = 1) -> HTMLResponse:
        a = actor(request)
        head = a.store.head()
        if head is None:
            return page(request, "empty.html", a)
        ds, cur, opinion = a.store.load(head.id), a.store.current(), advice.saved(a.store)
        kind = kind if kind in KINDS else ""
        clip = clip if clip in ds.clips else ""
        conf = conf if conf in CONFIDENCE else ""
        state = state if state in (*views.STATES, "all", "todo") else "todo"
        wanted = {"todo": ("open", "returned"), "all": views.STATES}.get(state, (state,))
        rows = [
            f
            for f in views.ordered(a.store.findings(head.id), cur, opinion)
            if (not kind or f.kind == kind)
            and (not clip or clip in (f.clip, f.key if f.kind == "leakage" else ""))
            and (not conf or f.confidence == conf)
            and Store.state(cur.get(f.id)) in wanted
        ]
        pages = max(1, math.ceil(len(rows) / PAGE))
        page_n = min(max(1, page_n), pages)
        params = {k: v for k, v in {"kind": kind, "clip": clip, "conf": conf, "state": state}.items() if v and v != "todo"}
        return page(
            request, "queue.html", a, rows=rows[(page_n - 1) * PAGE : page_n * PAGE], total=len(rows), pages=pages, page_n=page_n,
            f={"kind": kind, "clip": clip, "conf": conf, "state": state}, clips=sorted(ds.clips), cur=cur, ds=ds, opinion=opinion,
            state_of=lambda f: Store.state(cur.get(f.id)), qs=lambda **kw: "?" + urlencode({**params, **kw}),
        )  # fmt: skip

    def find(a: Actor, fid: str) -> Finding:
        head = a.store.head()
        f = next((x for x in a.store.findings(head.id) if x.id == fid), None) if head else None
        if f is None:
            raise Missing("there is no such finding in the current version")
        return f

    def finding_page(request: Request, a: Actor, f: Finding, show: str = "", status: int = 200, error: str = "") -> HTMLResponse:
        head = a.store.head()
        if head is None:
            raise Missing("the store holds no dataset")
        ds, cur = a.store.load(head.id), a.store.current()
        clip = ds.clips[f.clip]
        proposals = assist.propose(ds, f)
        chosen = views.pick(proposals, show)
        pixels = can(a.role, "pixels")
        film = views.film(ds, f, chosen.boxes if chosen else None)
        layer = ds.layers.get((f.clip, f.annotator))
        tracks = [t for t in (layer.tracks if layer else []) if t.id in f.tracks]
        other = ds.clips.get(f.key) if f.kind == "leakage" else None
        if pixels:
            saw(a, "finding.view", f.id, clip=f.clip, frames=[x["frame"] for x in film])
        chart: dict[str, Any] = {}
        if f.kind == "missing_frame":
            chart = views.interval_chart(ds, f)
        elif f.kind == "clock_offset":
            chart = views.clock_chart(ds, f.clip)
        elif f.kind not in ("leakage", "schema_drift"):
            chart = views.motion_chart(ds, f)
        history = a.store.decisions(f.id)
        order = [x.id for x in views.ordered(a.store.findings(head.id), cur, advice.saved(a.store))]
        i = order.index(f.id)
        first = max(0, f.first)
        box = None
        if tracks and f.first >= 0:
            made = chosen.boxes.get((tracks[0].id, f.first)) if chosen else None
            here = next((s.box for s in tracks[0].visible() if s.frame == f.first), None)
            box = made or here
        return page(
            request, "finding.html", a, status, f=f, clip=clip, film=film, zoom=views.zoom(film, clip), proposals=proposals,
            chosen=chosen, pixels=pixels, chart=chart, state=Store.state(cur.get(f.id)), history=history, error=error,
            seen=history[-1].seq if history else 0,
            undoable=bool(history) and history[-1].action != "undo" and history[-1].published is None,
            tracks=tracks, other=other, first=first, box=box, schema=sorted(ds.schema), ds=ds, advice=advice.saved(a.store).get(f.id),
            says=lambda ops: views.op_summary(ops, ds), prev=order[i - 1] if i else None, next=order[i + 1] if i + 1 < len(order) else None,
            lane=views.lanes(clip, layer, [f], first) if layer else None, mine=a.user.lower() in parties(f),
            outdated=any(d.finding == f.id for d in a.store.outdated()),
            other_film=views.film(ds, Finding("leakage", other.id, "", (), -1, -1, "sure", "", ()), None) if other else [],
        )  # fmt: skip

    @app.get("/findings/{fid}", response_class=HTMLResponse)
    def finding(request: Request, fid: str, show: str = "") -> HTMLResponse:
        a = actor(request)
        return finding_page(request, a, find(a, fid), show[:20])

    @app.get("/clips", response_class=HTMLResponse)
    def clips(request: Request) -> HTMLResponse:
        a = actor(request)
        head = a.store.head()
        if head is None:
            return page(request, "empty.html", a)
        ds, cur = a.store.load(head.id), a.store.current()
        found = a.store.findings(head.id)
        rows = []
        for c in ds.clips.values():
            rate, varies = views.fps(c)
            own = [f for f in found if c.id in (f.clip, f.key if f.kind == "leakage" else "")]
            rows.append(
                {"c": c, "fps": rate, "varies": varies, "layers": ds.layers_of(c.id), "kin": c.id in ds.kinematics,
                 "open": sum(Store.state(cur.get(f.id)) in ("open", "returned") for f in own), "all": len(own),
                 "strip": views.strip(c, own, cur)}
            )  # fmt: skip
        return page(request, "clips.html", a, rows=rows, ds=ds)

    @app.get("/clips/{cid}", response_class=HTMLResponse)
    def clip_page(request: Request, cid: str, f: int | None = None, layer: str = "") -> HTMLResponse:
        a = actor(request)
        head = a.store.head()
        ds = a.store.load(head.id) if head else None
        if head is None or ds is None or cid not in ds.clips:
            raise Missing("there is no such clip")
        c = ds.clips[cid]
        numbers = [n for n, _ in c.frames]
        at = min(numbers, key=lambda n: abs(n - f)) if f is not None and abs(f) < 10**9 else numbers[0]
        layers = ds.layers_of(cid)
        chosen = next((la for la in layers if la.annotator == layer), layers[0] if layers else None)
        cur = a.store.current()
        own = [x for x in a.store.findings(head.id) if cid in (x.clip, x.key if x.kind == "leakage" else "")]
        on = [x for x in own if chosen and x.annotator in ("", chosen.annotator)]
        pixels = can(a.role, "pixels")
        if pixels:
            saw(a, "frames.view", cid, frame=at)
        rate, varies = views.fps(c)
        i = numbers.index(at)
        step = {k: numbers[min(max(0, i + d), len(numbers) - 1)] for k, d in (("b10", -10), ("b1", -1), ("f1", 1), ("f10", 10))}
        return page(
            request, "clip.html", a, c=c, at=at, t_ms=(c.time_of()[at] - c.frames[0][1]) / 1000, layers=layers, layer=chosen, step=step,
            view=views.overlay(c, chosen, at, set()), lane=views.lanes(c, chosen, on, at, 1080), pixels=pixels, findings=own, cur=cur,
            fps=rate, varies=varies, ds=ds, state_of=lambda x: Store.state(cur.get(x.id)), last=numbers[-1], firstn=numbers[0],
        )  # fmt: skip

    @app.get("/frames/{cid}/{n}.png")
    def picture(request: Request, cid: str, n: int) -> Response:
        a = actor(request, "pixels")
        head = a.store.head()
        ds = a.store.load(head.id) if head else None
        if ds is None or cid not in ds.clips:
            raise Missing("there is no such clip")
        frames = ds.open_frames(cid)
        img = frames.get(n) if frames is not None and 0 <= n < 10**9 else None
        if img is None:
            raise Missing("there is no picture of this frame")
        saw(a, "frame", f"{cid}/{n}")
        try:
            return Response(png(img), media_type="image/png")
        except MediaError as exc:
            raise Missing(str(exc)) from exc

    @app.get("/agreement", response_class=HTMLResponse)
    def agree(request: Request) -> HTMLResponse:
        a = actor(request)
        head = a.store.head()
        if head is None:
            return page(request, "empty.html", a)
        ds = a.store.load(head.id)
        rows = views.agreement_rows(ds)
        found = [f for f in a.store.findings(head.id) if f.kind == "disagreement"]
        cur = a.store.current()
        return page(
            request,
            "agreement.html",
            a,
            rows=rows,
            findings=found,
            cur=cur,
            state_of=lambda f: Store.state(cur.get(f.id)),
            clips=len(ds.clips),
        )

    @app.get("/versions", response_class=HTMLResponse)
    def versions(request: Request) -> HTMLResponse:
        a = actor(request)
        vs = a.store.versions()
        head = a.store.head()
        counts = {v.id: len(a.store.findings(v.id)) for v in vs}
        ds = a.store.load(head.id) if head else None
        pending, again = a.store.pending(), a.store.outdated()
        return page(request, "versions.html", a, counts=counts, pending=pending, again=again, formats=export.FORMATS,
                    says=lambda ops: views.op_summary(ops, ds, 2) if ds else [], vs=vs)  # fmt: skip

    @app.get("/versions/{vid}", response_class=HTMLResponse)
    def version_page(request: Request, vid: str, against: str = "") -> HTMLResponse:
        a = actor(request)
        v = a.store.find_version(vid)
        base_id = a.store.find_version(against).id if against else v.parent
        d = diff.diff(a.store.load(base_id), a.store.load(v.id)) if base_id else None
        return version_view(request, a, v.id, base_id, d, None)

    def version_view(request: Request, a: Actor, vid: str, base_id: str | None, d: Any, rebuilt: Any) -> HTMLResponse:
        v = a.store.version(vid)
        doc = a.store.manifest(v.id)
        now = {f.id for f in a.store.findings(v.id)}
        before = {f.id: f for f in a.store.findings(base_id)} if base_id else {}
        return page(
            request, "version.html", a, v=v, d=d, op=doc["op"], base=base_id, rebuilt=rebuilt, formats=export.FORMATS,
            gone=[f for k, f in before.items() if k not in now], new=[f for f in a.store.findings(v.id) if base_id and f.id not in before],
            total=len(now), ds=a.store.load(v.id), tree=doc["tree"], vs=a.store.versions(),
        )  # fmt: skip

    @app.post("/versions/{vid}/rebuild", response_class=HTMLResponse)
    def rebuild(request: Request, vid: str, csrf: str = Form("")) -> HTMLResponse:
        a = actor(request, "rebuild", csrf)
        v = a.store.find_version(vid)
        with turn(request, "rebuilds"):
            res = a.store.rebuild(v.id)
        a.store.audit(a.user, "version.rebuild", v.id, same=res["same"])
        d = diff.diff(a.store.load(v.parent), a.store.load(v.id)) if v.parent else None
        return version_view(request, a, v.id, v.parent, d, res)

    @app.post("/versions/{vid}/export")
    def export_zip(request: Request, vid: str, csrf: str = Form(""), fmt: str = Form("native")) -> StreamingResponse:
        a = actor(request, "export", csrf)
        if fmt not in export.FORMATS:
            raise StoreError("unknown export format")
        v = a.store.find_version(vid)
        tmp = tempfile.SpooledTemporaryFile(max_size=8 * 1024 * 1024)  # noqa: SIM115 - closed by the generator
        try:
            with turn(request, "exports"):
                digest = export.write_zip(a.store, v, fmt, tmp)  # type: ignore[arg-type]
        except Unwritable as exc:
            tmp.close()
            raise StoreError(str(exc)) from exc
        except BaseException:
            tmp.close()
            raise
        a.store.audit(a.user, "version.export", v.id, format=fmt, files=digest)
        size = tmp.tell()
        tmp.seek(0)

        def chunks() -> Iterator[bytes]:
            with tmp:
                while data := tmp.read(1 << 18):
                    yield data

        name = f"trackcheck-{v.id[:12]}-{fmt}.zip"
        return StreamingResponse(
            chunks(),
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{name}"', "Content-Length": str(size)},
        )

    @app.get("/quality", response_class=HTMLResponse)
    def quality(request: Request) -> HTMLResponse:
        a = current_actor(request)
        if a is None:
            raise LoginNeeded

        def result(name: str) -> Any:
            p = HOME / "evals" / "results" / name
            return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None

        def blind(folder: str, title: str, says: str) -> list[dict[str, Any]]:
            first, after = result(f"../{folder}/first_run.json"), result(f"../{folder}/after_fixes.json")
            return [{"title": title, "says": says, "first": first, "after": after}] if first else []

        blinds = blind(
            "blind-2",
            "The second blind set, by another author",
            "The first run on frozen code is the headline. Nothing was tuned on this set; the second column was scored after fixes "
            "from an audit. The simple script beats the detectors on clock offsets.",
        ) + blind(
            "blind-1",
            "The first blind set, by a first other author",
            "The first run is the honest number. The rules were then rewritten from its misses; the second column is not blind.",
        )

        sim = HOME / "docs" / "simulation.json"
        return page(
            request,
            "quality.html",
            a,
            r=result("latest.json"),
            t=result("timing.json"),
            blinds=blinds,
            sim=json.loads(sim.read_text(encoding="utf-8")) if sim.is_file() else None,
        )

    def log_state(a: Actor, table: str) -> str:
        """The whole chain is read at most once a minute, however often the page is opened."""
        key = f"{id(a.store)}/{table}"
        hit = checked.get(key)
        if hit is None or time.monotonic() - hit[0] > 60:
            if len(checked) > 500:
                checked.clear()
            hit = checked[key] = (time.monotonic(), a.store.verify_log(table))
        return hit[1]

    @app.get("/log", response_class=HTMLResponse)
    def log(request: Request) -> HTMLResponse:
        a = actor(request, "logs")
        audit = a.store.rows("SELECT * FROM audit ORDER BY seq DESC LIMIT 60")
        access = a.store.rows("SELECT * FROM access ORDER BY seq DESC LIMIT 60")
        counts = {
            "audit": a.store.rows("SELECT COUNT(*) AS n FROM audit")[0]["n"],
            "access": a.store.rows("SELECT COUNT(*) AS n FROM access")[0]["n"],
        }
        return page(request, "log.html", a, audit=audit, access=access, counts=counts,
                    broken={t: log_state(a, t) for t in ("audit", "access")})  # fmt: skip

    @app.get("/status", response_class=HTMLResponse)
    def status(request: Request) -> HTMLResponse:
        a = actor(request)
        head = a.store.head()
        return page(request, "status.html", a, skipped=a.store.skipped(head.id) if head else [], kinds=KIND_SAYS)

    # ── writing ─────────────────────────────────────────────────────────────────────────────────

    def manual_fix(f: Finding, form: dict[str, str]) -> list[dict[str, Any]]:
        """One change typed by the reviewer, from the fields of the form."""
        try:
            if f.kind == "schema_drift":
                return [{"op": "relabel", "clip": f.clip, "annotator": f.annotator, "track": f.tracks[0], "label": form["label"]}]
            if f.kind == "leakage":
                clip = form["clip"]
                return [{"op": "move_clip", "clip": clip, "split": form["split"]}]
            if f.kind == "clock_offset":
                return [{"op": "shift_kinematics", "clip": f.clip, "us": to_units(form["ms"], 1000)}]
            if f.kind == "id_switch":
                a, b = f.tracks
                return [
                    {
                        "op": "swap",
                        "clip": f.clip,
                        "annotator": f.annotator,
                        "a": a,
                        "b": b,
                        "first": whole(form["first"], "the first frame"),
                        "last": whole(form["last"], "the last frame"),
                    }
                ]
            track = form["track"] if form["track"] in f.tracks else f.tracks[0]
            box = [to_units(form[k]) for k in ("x1", "y1", "x2", "y2")]
            return [
                {
                    "op": "set_box",
                    "clip": f.clip,
                    "annotator": f.annotator,
                    "track": track,
                    "frame": whole(form["frame"], "the frame"),
                    "box": box,
                }
            ]
        except (KeyError, ValueError, IndexError) as exc:
            raise StoreError("the correction is incomplete or not a number") from exc

    @app.post("/findings/{fid}", response_class=HTMLResponse)
    def decide(request: Request, fid: str, form: dict[str, str] = Depends(fields)) -> Response:
        a = actor(request, "decide", form.get("csrf", ""))
        f = find(a, fid)
        action = form.get("action", "")
        ops: list[dict[str, Any]] | None = None
        head = a.store.head()
        if head is None:
            raise Missing("the store holds no dataset")
        try:
            if action == "accept":
                name = form.get("proposal", "")
                made = [p for p in assist.propose(a.store.load(head.id), f) if p.name == name]
                ops = made[0].ops if made else []
            elif action == "fix":
                ops = manual_fix(f, form)
            seen = whole(form.get("seen", "0"), "the last decision seen")
            a.store.decide(form.get("base", ""), fid, action, form.get("reason", ""), a.user, a.role, ops, seen)
        except (OpError, StoreError) as exc:
            if isinstance(exc, NotAllowed | Conflict | Missing):
                raise
            return finding_page(request, a, f, status=400, error=str(exc))
        return RedirectResponse(f"/findings/{fid}", 303)

    @app.post("/publish")
    def publish(request: Request, csrf: str = Form(""), base: str = Form(""), note: str = Form("")) -> Response:
        a = actor(request, "publish", csrf)
        with turn(request, "publications"):
            v, _ = a.store.publish(base, a.user, a.role, note)
        return RedirectResponse(f"/versions/{v.id[:12]}", 303)

    def import_page(request: Request, a: Actor, status: int = 200, **ctx: Any) -> HTMLResponse:
        head = a.store.head()
        clips = sorted(a.store.load(head.id).clips) if head else []
        base: dict[str, Any] = {"clips": clips, "formats": READERS, "problems": [], "warnings": [], "form": {}, "made": None}
        return page(request, "import.html", a, status, **{**base, **ctx})

    @app.get("/import", response_class=HTMLResponse)
    def import_form(request: Request, clip: str = Query("")) -> HTMLResponse:
        return import_page(request, actor(request, "import"), form={"clip": clip[:64]})

    @app.post("/import", response_class=HTMLResponse)
    def import_post(
        request: Request,
        csrf: str = Form(""),
        base: str = Form(""),
        clip: str = Form(""),
        annotator: str = Form(""),
        fmt: str = Form(""),
        note: str = Form(""),
        file: UploadFile = File(...),
        labels: UploadFile | None = File(None),
    ) -> Response:
        a = actor(request, "import", csrf)
        data = file.file.read()
        extra = labels.file.read() if labels is not None and labels.filename else None
        form = {"clip": clip[:64], "annotator": annotator[:64], "fmt": fmt[:10], "note": note[:200]}
        try:
            with turn(request, "uploads"):
                v, warnings = a.store.add_layer(base, clip, annotator, fmt, data, extra, a.user, note.strip()[:200])
        except FormatError as exc:
            a.store.audit(a.user, "import.refused", clip[:64], problems=len(exc.problems))
            return import_page(request, a, 422, problems=exc.problems, form=form)
        except StoreError as exc:
            if isinstance(exc, NotAllowed):
                raise
            return import_page(request, a, 409 if isinstance(exc, Conflict) else 400, problems=[str(exc)], form=form)
        return import_page(request, a, made=v, warnings=warnings, form={})

    def own_visit(request: Request, token: str) -> str:
        """The visitor's id, when the form is theirs. Makes no copy of anything."""
        a = actor(request)
        same_token(a.csrf, token)
        return a.sid

    @app.post("/role")
    def role(request: Request, csrf: str = Form(""), role: str = Form("")) -> Response:
        if demo is None:
            raise HTTPException(404, "There is no page at this address.")
        sid = own_visit(request, csrf)
        demo.set_role(sid, role)
        return RedirectResponse("/", 303)

    @app.post("/reset")
    def reset(request: Request, csrf: str = Form("")) -> Response:
        if demo is None:
            raise HTTPException(404, "There is no page at this address.")
        sid = own_visit(request, csrf)
        demo.forget(sid)
        return RedirectResponse("/", 303)

    @app.get("/login", response_class=HTMLResponse)
    def login_form(request: Request) -> Response:
        if demo is not None:
            return RedirectResponse("/", 303)
        return page(request, "login.html", error="")

    @app.post("/login", response_class=HTMLResponse)
    def login(request: Request, token: str = Form("")) -> Response:
        if store is None:
            raise HTTPException(404, "There is no page at this address.")
        if not logins.allow(ip(request)):
            return page(request, "login.html", status=429, error="Too many attempts. Wait ten minutes.")
        hit = store.login(token[:200].strip())
        if hit is None:
            store.access("?", "login.refused", "")
            return page(request, "login.html", status=401, error="This access token is not known.")
        resp = RedirectResponse("/", 303)
        resp.set_cookie(COOKIE, hit[1], httponly=True, samesite="strict", secure=secure, max_age=8 * 3600)
        return resp

    @app.post("/logout")
    def logout(request: Request, csrf: str = Form("")) -> Response:
        a = actor(request)
        same_token(a.csrf, csrf)
        if store is not None:
            store.logout(a.sid)
        resp = RedirectResponse("/login", 303)
        resp.delete_cookie(COOKIE)
        return resp

    # ── JSON ────────────────────────────────────────────────────────────────────────────────────

    @app.get("/health")
    async def health() -> dict[str, Any]:
        """Answers from the event loop and waits for nothing: no thread, no lock, no database."""
        return {"ok": True, "version": __version__, "dataset": loaded, "demo": demo is not None}

    def as_json(f: Finding, cur: dict[str, Decision]) -> dict[str, Any]:
        return {**f.as_dict(), "state": Store.state(cur.get(f.id)), "decided_by": "rules"}

    @app.get("/api/summary")
    def api_summary(request: Request) -> dict[str, Any]:
        a = actor(request)
        head = a.store.head()
        if head is None:
            raise Missing("the store holds no dataset")
        o = views.overview(a.store.findings(head.id), a.store.current())
        return {
            "version": head.id,
            "content": head.content,
            "findings": o["total"],
            "states": dict(o["states"]),
            "kinds": {k["kind"]: k["total"] for k in o["kinds"]},
        }

    @app.get("/api/findings")
    def api_findings(request: Request, kind: str = "", clip: str = "") -> list[dict[str, Any]]:
        a = actor(request)
        head = a.store.head()
        rows = a.store.findings(head.id) if head else []
        cur = a.store.current()
        return [as_json(f, cur) for f in rows if (not kind or f.kind == kind) and (not clip or f.clip == clip)][:500]

    @app.get("/api/findings/{fid}")
    def api_finding(request: Request, fid: str) -> dict[str, Any]:
        a = actor(request)
        return as_json(find(a, fid), a.store.current())

    app.state.unit = UNIT
    return app


def main() -> None:
    import uvicorn

    uvicorn.run("trackcheck.web:create_app", factory=True, host="127.0.0.1", port=int(os.environ.get("PORT", "8163")))


if __name__ == "__main__":
    main()
