# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""End to end against the real processes, every way in:

1. the running demo console over HTTP: every page, headers, isolation of visitors, a decision, a publication, a
   byte-identical export, uploads good and hostile, a load burst;
2. the MCP server over its stdio protocol, as another agent would start it;
3. the command line on a fresh dataset, including the CVAT pull from a fake server over real HTTP.

    python scripts/e2e_check.py --url http://127.0.0.1:8163 [--out evals/results/e2e.json] [--web-only]
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
ENV = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONIOENCODING": "utf-8", "TRACKCHECK_REPLAY_ONLY": "1"}
results: list[dict[str, Any]] = []


def check(name: str, ok: bool, info: str = "") -> bool:
    results.append({"check": name, "ok": bool(ok), "info": info})
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({info})" if info else ""), flush=True)
    return ok


def visitor(base: str) -> httpx.Client:
    return httpx.Client(base_url=base, timeout=60, follow_redirects=True)


def field(html: str, name: str) -> str:
    m = re.search(rf'name="{name}" value="([^"]*)"', html)
    return m.group(1) if m else ""


def role(c: httpx.Client, name: str) -> None:
    c.post("/role", data={"csrf": field(c.get("/").text, "csrf"), "role": name})


def web(base: str) -> None:
    c = visitor(base)
    check("health", c.get("/health").json()["ok"] is True)
    s = c.get("/api/summary").json()
    found = c.get("/api/findings").json()
    check("API summary = API findings", s["findings"] == len(found) and sum(s["kinds"].values()) == len(found), f"{len(found)} findings")
    home = c.get("/").text
    todo = sum(f["state"] in ("open", "returned") for f in found)
    check("overview shows the same number", f'<div class="v accent">{todo}</div>' in home, f"{todo} waiting")
    vids = re.findall(r'href="/versions/(\w{12})"', c.get("/versions").text)
    gap = next(f for f in found if f["kind"] == "track_gap")
    pages = [
        "/",
        "/queue",
        "/queue?state=all",
        "/clips",
        "/agreement",
        "/versions",
        "/quality",
        "/status",
        f"/clips/{gap['clip']}",
        *[f"/versions/{v}" for v in dict.fromkeys(vids)],
    ]
    pages += [f"/findings/{f['id']}" for f in found]
    bad = []
    for p in pages:
        r = c.get(p)
        if r.status_code != 200 or "script-src 'none'" not in r.headers.get("content-security-policy", ""):
            bad.append(f"{p}:{r.status_code}")
        if re.search(r"<script| style=|https?://(?!www\.w3\.org)", r.text):
            bad.append(f"{p}:script, inline style or third party")
    check(f"{len(pages)} pages answer, with CSP, no script, no inline style, no third party", not bad, ", ".join(bad[:4]))
    check("unknown page is a 404 page", c.get("/no/such").status_code == 404)
    pic = c.get(f"/frames/{gap['clip']}/1.png")
    check(
        "a picture for a reviewer", pic.status_code == 200 and pic.content[:4] == b"\x89PNG" and pic.headers["cache-control"] == "no-store"
    )

    other = visitor(base)
    html = c.get(f"/findings/{gap['id']}").text
    data = {
        "csrf": field(html, "csrf"),
        "base": field(html, "base"),
        "seen": field(html, "seen"),
        "action": "accept",
        "proposal": re.findall(r'name="proposal" value="(\w+)"', html)[0],
        "reason": "seen in the pictures",
    }
    check("a decision without the form's token is refused", c.post(f"/findings/{gap['id']}", data={**data, "csrf": "x"}).status_code == 403)
    r = c.post(f"/findings/{gap['id']}", data=data)
    check("a reviewer accepts a gap with a proposed box", r.status_code == 200 and "To be applied" in r.text)
    check("an old page cannot overwrite it", c.post(f"/findings/{gap['id']}", data={**data, "action": "reject"}).status_code == 409)
    check("another visitor does not see it", "Nobody has decided yet" in other.get(f"/findings/{gap['id']}").text)
    codes = {httpx.post(f"{base}/findings/{gap['id']}", data={"action": "reject"}, timeout=60).status_code for _ in range(50)}
    check(
        "fifty posts of strangers are refused and push nobody out",
        codes == {403} and "seen in the pictures" in c.get(f"/findings/{gap['id']}").text,
    )
    r = httpx.post(f"{base}/role", data={"role": "steward"}, headers={"Origin": "https://evil.example"}, timeout=60)
    check("a form sent from another site is refused", r.status_code == 403)
    role(c, "viewer")
    check(
        "a viewer gets no picture",
        c.get(f"/frames/{gap['clip']}/1.png").status_code == 403 and "<image" not in c.get(f"/findings/{gap['id']}").text,
    )
    role(c, "steward")
    html = c.get("/versions").text
    r = c.post("/publish", data={"csrf": field(html, "csrf"), "base": field(html, "base"), "note": "end to end"})
    new = str(r.url).rsplit("/", 1)[1]
    ok = r.status_code == 200 and "end to end" in r.text
    check(
        "a steward publishes; the finding is gone in the new version",
        ok and gap["id"] not in {f["id"] for f in c.get("/api/findings").json()},
        new,
    )
    token = field(c.get(f"/versions/{new}").text, "csrf")
    r = c.post(f"/versions/{new}/rebuild", data={"csrf": token})
    check("the version rebuilds byte for byte", "every byte is the same" in r.text)
    a, b = (c.post(f"/versions/{new}/export", data={"csrf": token, "fmt": "native"}).content for _ in range(2))
    names = zipfile.ZipFile(io.BytesIO(a)).namelist()
    check(
        "two exports are byte-identical",
        a == b and {"SHA256SUMS", "DATASHEET.md", "LOSSES.txt"} <= set(names),
        f"{len(a) // 1024} KB, {len(names)} files",
    )
    html = c.get("/import").text
    form = {"csrf": field(html, "csrf"), "base": field(html, "base"), "clip": gap["clip"], "annotator": "ann-e2e", "fmt": "cvat"}
    evil = b'<!DOCTYPE a [<!ENTITY x SYSTEM "file:///etc/passwd">]><annotations>&x;</annotations>'
    r = c.post("/import", data=form, files={"file": ("a.xml", evil)})
    check("XML with an external entity is refused", r.status_code == 422 and "root:" not in r.text)
    r = c.post("/import", data=form, files={"file": ("a.xml", b"x" * (7 * 1024 * 1024))})
    check("7 MB upload is refused, with the headers of every page", r.status_code == 413 and "content-security-policy" in r.headers)
    far = b'<annotations><version>1.1</version><meta><task><size>1</size></task></meta><track id="0" label="probe">'
    far += b"".join(b'<box frame="%d" xtl="10" ytl="10" xbr="90" ybr="60"/>' % n for n in (0, 99_999_999_999)) + b"</track></annotations>"
    t0 = time.perf_counter()
    r = c.post("/import", data=form, files={"file": ("a.xml", far)})
    check("a label on frame 99 999 999 999 is refused at once", r.status_code == 422 and time.perf_counter() - t0 < 5)
    good = b"".join(b"%d,1,10,10,60,40,1,1,1\n" % i for i in range(1, 9))
    r = c.post("/import", data={**form, "fmt": "mot"}, files={"file": ("gt.txt", good), "labels": ("labels.txt", b"gripper\n")})
    check("a MOT file becomes a new version", r.status_code == 200 and "The file was read" in r.text)
    log = c.get("/log").text
    check("the logs list it and both chains are whole", log.count("chain is whole") == 2 and "version.layer" in log)
    role(c, "reviewer")
    check("a reviewer may not read the logs", c.get("/log").status_code == 403)
    check("the demo itself is unchanged", visitor(base).get("/api/summary").json() == s)

    pool = httpx.Client(base_url=base, timeout=60, limits=httpx.Limits(max_connections=16))
    urls = ["/", "/queue", "/clips", "/versions", f"/findings/{gap['id']}", f"/clips/{gap['clip']}", "/agreement", "/status"]

    def hit(i: int) -> tuple[float, int]:
        start = time.perf_counter()
        code = pool.get(urls[i % len(urls)]).status_code
        return (time.perf_counter() - start) * 1000, code

    t0 = time.perf_counter()
    with ThreadPoolExecutor(16) as ex:
        got = list(ex.map(hit, range(400)))
    wall = time.perf_counter() - t0
    ms = sorted(x[0] for x in got)
    check(
        "load: 400 requests, 16 at a time, all 200",
        all(x[1] == 200 for x in got),
        f"p50 {statistics.median(ms):.0f} ms, p95 {ms[380]:.0f} ms, {400 / wall:.0f} req/s",
    )


async def mcp(store: Path) -> None:
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    env = {**ENV, "TRACKCHECK_STORE": str(store)}
    params = StdioServerParameters(command=sys.executable, args=["-m", "trackcheck.mcp_server"], env=env, cwd=str(ROOT))
    async with stdio_client(params) as (read, write), ClientSession(read, write) as s:
        await s.initialize()
        tools = sorted(t.name for t in (await s.list_tools()).tools)
        check(
            "MCP lists its six read-only tools",
            tools == ["compare", "finding", "findings", "summary", "validate", "versions"],
            ", ".join(tools),
        )

        async def call(name: str, **kw: Any) -> Any:
            return json.loads((await s.call_tool(name, kw)).content[0].text)

        summary = await call("summary")
        rows = await call("findings", limit=100)
        n = sum(sum(v.values()) for v in summary["findings"].values())
        check("MCP summary = MCP findings", n == rows["total"], f"{n} findings")
        one = await call("finding", finding_id=rows["findings"][0]["id"])
        check("MCP finding has evidence", bool(one["evidence"]))
        check("MCP refuses a broken file", (await call("validate", format="cvat", text="<x/>"))["valid"] is False)


def cli(tmp: Path) -> Path:
    def run(*argv: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "trackcheck.cli", *argv],
            capture_output=True,
            text=True,
            encoding="utf-8",
            env={**ENV, **(env or {})},
            cwd=tmp,
            check=False,
        )

    r = run("synth", "made", "--seed", "9", "--clips", "3", "--frames", "80")
    check("CLI synth", r.returncode == 0, r.stdout.strip()[-60:])
    r = run("check", "made/dataset", "--json")
    n = len(json.loads(r.stdout)["findings"])
    check("CLI check finds something and says so in the exit code", n > 0 and r.returncode == 1, f"{n} findings")
    check("CLI init", run("init", "store", "made/dataset").returncode == 0)
    vid = run("versions", "store").stdout.split()[0]
    check("CLI rebuild is the same", run("rebuild", "store", vid).returncode == 0)
    r = run("verify", "store")
    anchor = r.stdout.split("--anchor ")[1].split()[0] if "--anchor " in r.stdout else "?"
    check("CLI verify, with its own anchor", r.returncode == 0 and run("verify", "store", "--anchor", anchor).returncode == 0)
    check("CLI user", run("user", "store", "add", "sam", "steward").returncode == 0)
    check(
        "CLI export is for a steward",
        run("export", "store", vid, "no.zip", "--user", "rita").returncode == 2 and not (tmp / "no.zip").exists(),
    )
    check(
        "CLI export",
        run("export", "store", vid, "out.zip", "--format", "coco", "--user", "sam").returncode == 0
        and (tmp / "out.zip").stat().st_size > 1000,
    )
    from fake_cvat import FakeCvat, serve

    xml = next((tmp / "made/dataset/clips").rglob("*.xml")).read_bytes()
    fake = FakeCvat(xml, base="http://127.0.0.1:8198")
    stop = serve(fake, 8198)
    try:
        r = run("cvat-pull", "http://127.0.0.1:8198", "7", "pulled.xml", env={"TRACKCHECK_CVAT_TOKEN": "demo"})
        check("CLI cvat-pull from a fake CVAT over HTTP", r.returncode == 0 and (tmp / "pulled.xml").read_bytes() == xml)
    finally:
        stop()
    return tmp / "store"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8163")
    ap.add_argument("--out", type=Path, default=ROOT / "evals" / "results" / "e2e.json")
    ap.add_argument("--web-only", action="store_true")
    a = ap.parse_args()
    web(a.url)
    if not a.web_only:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
            store = cli(Path(t))
            asyncio.run(mcp(store))
    ok = all(r["ok"] for r in results)
    a.out.write_text(
        json.dumps({"url": a.url, "passed": sum(r["ok"] for r in results), "of": len(results), "checks": results}, indent=1) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"{sum(r['ok'] for r in results)} of {len(results)}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
