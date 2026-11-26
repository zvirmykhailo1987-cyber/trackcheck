# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""A visitor of the console."""

from __future__ import annotations

import re

from fastapi.testclient import TestClient

from trackcheck.model import Finding
from trackcheck.store import Store


def login(c: TestClient, token: str) -> None:
    c.cookies.clear()
    r = c.post("/login", data={"token": token})
    assert r.status_code == 200 and "Sign in" not in r.text


def csrf(c: TestClient, path: str = "/") -> str:
    m = re.search(r'name="csrf" value="([^"]+)"', c.get(path).text)
    assert m
    return m.group(1)


def a_finding(st: Store, kind: str = "track_gap") -> Finding:
    head = st.head()
    assert head is not None
    return next(f for f in st.findings(head.id) if f.kind == kind)


def form(c: TestClient, fid: str, **kw: str) -> dict[str, str]:
    page = c.get(f"/findings/{fid}").text
    get = lambda n: re.search(rf'name="{n}" value="([^"]*)"', page).group(1)  # type: ignore[union-attr]
    return {"csrf": get("csrf"), "base": get("base"), "seen": get("seen"), **kw}
