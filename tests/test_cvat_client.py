# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fake_cvat import FakeCvat

from trackcheck.cvat_client import CvatClient, CvatError, annotations_xml
from trackcheck.formats import cvat_xml

XML = b"""<?xml version="1.0"?><annotations><version>1.1</version><meta><task><size>3</size></task></meta>
<track id="0" label="hook"><box frame="0" xtl="1" ytl="1" xbr="5" ybr="5" outside="0" occluded="0" keyframe="1"/></track></annotations>"""


class Clock:
    def __init__(self) -> None:
        self.t, self.slept = 0.0, []  # type: ignore[var-annotated]

    def sleep(self, s: float) -> None:
        self.slept.append(s)
        self.t += s


def client(fake: FakeCvat, clock: Clock | None = None, token: str = "demo", **kw: object) -> CvatClient:
    def send(request: httpx.Request) -> httpx.Response:
        code, headers, body = fake.handle(request.method, str(request.url), dict(request.headers))
        return httpx.Response(code, headers=headers, content=body)

    c = clock or Clock()
    return CvatClient(fake.base, token, httpx.MockTransport(send), c.sleep, lambda: c.t, **kw)  # type: ignore[arg-type]


@pytest.fixture
def fake() -> FakeCvat:
    return FakeCvat(XML)


def test_export_waits_downloads_and_reads(fake: FakeCvat) -> None:
    clock = Clock()
    data = client(fake, clock).export(7)
    assert data == XML and cvat_xml.read(data, "c", "a").layer.tracks[0].label == "hook"
    assert clock.slept == [2.0, 2.0]
    assert [m for m, _ in fake.seen] == ["POST", "GET", "GET", "GET", "GET"]  # nothing is ever written back


def test_an_export_that_is_already_running_is_joined_and_plain_xml_is_accepted(fake: FakeCvat) -> None:
    fake.conflict, fake.zipped = True, False
    assert client(fake).export(7) == XML


def test_tasks_are_paged(fake: FakeCvat) -> None:
    c = client(fake)
    assert [t["id"] for t in c.tasks()] == [1, 2, 3, 4]
    assert c.task(7)["mode"] == "interpolation" and c.data_meta(7)["stop_frame"] == 9
    c.close()


def test_passing_trouble_is_retried_with_growing_waits(fake: FakeCvat) -> None:
    fake.hiccups = [503, 429, 500]
    clock = Clock()
    assert client(fake, clock).task(7)["id"] == 7
    assert clock.slept == [1.0, 2.0, 4.0]
    fake.hiccups, fake.retry_after = [429], "7"
    clock = Clock()
    client(fake, clock).task(7)
    assert clock.slept == [7.0]
    fake.hiccups, fake.retry_after = [429], "99999"
    clock = Clock()
    client(fake, clock).task(7)
    assert clock.slept == [60]


def test_lasting_trouble_is_an_error(fake: FakeCvat) -> None:
    fake.hiccups = [503] * 4
    with pytest.raises(CvatError, match="503"):
        client(fake).task(7)

    def dead(_r: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no")

    with pytest.raises(CvatError, match="cannot be reached"):
        CvatClient(fake.base, "t", httpx.MockTransport(dead), lambda _s: None).task(1)


@pytest.mark.parametrize(
    ("setup", "says"),
    [
        ({"fail": "failed"}, "disk full"),
        ({"fail": "strange"}, "unknown export status"),
        ({"fail": "no_url"}, "without a result_url"),
        ({"fail": "elsewhere"}, "another host"),
        ({"fail": "no_rq"}, "no rq_id"),
        ({"fail": "never"}, "in time"),
    ],
)
def test_exports_that_go_wrong(fake: FakeCvat, setup: dict[str, str], says: str) -> None:
    for k, v in setup.items():
        setattr(fake, k, v)
    with pytest.raises(CvatError, match=says):
        client(fake).export(7)


def test_the_token_never_leaves_the_server(fake: FakeCvat) -> None:
    fake.fail = "elsewhere"
    hosts = []

    def send(request: httpx.Request) -> httpx.Response:
        hosts.append(request.url.host)
        code, headers, body = fake.handle(request.method, str(request.url), dict(request.headers))
        return httpx.Response(code, headers=headers, content=body)

    with pytest.raises(CvatError):
        CvatClient(fake.base, "demo", httpx.MockTransport(send), lambda _s: None).export(7)
    assert set(hosts) == {"127.0.0.1"}
    moved = CvatClient(
        fake.base,
        "demo",
        httpx.MockTransport(lambda r: httpx.Response(302, headers={"Location": "https://evil.example/"})),
        lambda _s: None,
    )
    with pytest.raises(CvatError, match="302"):
        moved.task(7)


def test_refusals(fake: FakeCvat) -> None:
    for task, token, says in ((7, "wrong", "refused the token"), (8, "demo", "no access"), (9, "demo", "no such task")):
        with pytest.raises(CvatError, match=says):
            client(fake, token=token).task(task)


@pytest.mark.parametrize(
    "url", ["http://cvat.example.com", "ftp://x", "cvat.example.com", "https://u:p@x.example", "https://x.example/?a=1", ""]
)
def test_addresses_that_would_leak_the_token(url: str) -> None:
    with pytest.raises(CvatError):
        CvatClient(url, "t")


def test_odd_answers(fake: FakeCvat) -> None:
    for body, says in ((b"<html>", "not JSON"), (b"[]", "not an object")):
        c = CvatClient(fake.base, "t", httpx.MockTransport(lambda r, b=body: httpx.Response(200, content=b)), lambda _s: None)
        with pytest.raises(CvatError, match=says):
            c.task(1)
    c = CvatClient(fake.base, "t", httpx.MockTransport(lambda r: httpx.Response(200, content=b"{}")), lambda _s: None)
    with pytest.raises(CvatError, match="results"):
        c.tasks()
    forever = CvatClient(
        fake.base,
        "t",
        httpx.MockTransport(lambda r: httpx.Response(200, json={"results": [], "next": fake.base + "/api/tasks"})),
        lambda _s: None,
    )
    with pytest.raises(CvatError, match="pages"):
        forever.tasks()


def test_zip_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("other.xml", "x")
    with pytest.raises(CvatError, match="no annotations"):
        annotations_xml(buf.getvalue())
    with pytest.raises(CvatError, match="not a readable zip"):
        annotations_xml(b"PK garbage")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("annotations.xml", b"\0" * 100_000)
    monkeypatch.setattr("trackcheck.cvat_client.MAX_FILE", 1000)
    with pytest.raises(CvatError, match="too large"):
        annotations_xml(buf.getvalue())
