# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Every screen of the running demo at 1280 and 375 px, light and dark, with measured checks: horizontal
overflow, text overlapping text, contrast, images that did not load, console errors.

    python scripts/screens.py --url http://127.0.0.1:8163 --out screens      # needs Playwright (Chromium)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from playwright.sync_api import Page, sync_playwright

CHECK = r"""() => {
  const out = {overflow: [], contrast: [], small: [], clipped: []};
  const w = document.documentElement.clientWidth;
  if (document.documentElement.scrollWidth > w + 1) out.overflow.push('page ' + document.documentElement.scrollWidth + '>' + w);
  const scrolls = el => { for (let p = el; p; p = p.parentElement) { const o = getComputedStyle(p).overflowX; if (o === 'auto' || o === 'scroll') return true; } return false; };
  for (const el of document.querySelectorAll('main *')) {
    const r = el.getBoundingClientRect();
    if (r.width && r.right > w + 1 && !scrolls(el) && !el.closest('svg') && getComputedStyle(el).position !== 'absolute') out.overflow.push(el.tagName + '.' + el.className + ' ' + Math.round(r.right));
  }
  const cv = document.createElement('canvas'); cv.width = cv.height = 1; const cx = cv.getContext('2d', {willReadFrequently: true});
  const rgb = c => { cx.clearRect(0, 0, 1, 1); cx.fillStyle = c; cx.fillRect(0, 0, 1, 1); return [...cx.getImageData(0, 0, 1, 1).data]; };
  const lum = c => { const f = c.slice(0, 3).map(v => { v /= 255; return v <= .03928 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4; }); return .2126 * f[0] + .7152 * f[1] + .0722 * f[2]; };
  const bgOf = el => { const stack = []; for (let p = el; p; p = p.parentElement) { const c = rgb(getComputedStyle(p).backgroundColor); if (c[3]) { stack.push(c); if (c[3] === 255) break; } }
    let b = rgb(getComputedStyle(document.body).backgroundColor); for (const c of stack.reverse()) { const a = c[3] / 255; b = b.map((v, i) => i < 3 ? c[i] * a + v * (1 - a) : 255); } return b; };
  const seen = new Set();
  const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  while (walk.nextNode()) {
    const t = walk.currentNode, el = t.parentElement; if (!t.textContent.trim() || !el || el.closest('script,style,title,option,.sr')) continue;
    const r = el.getBoundingClientRect(); if (!r.width || !r.height) continue;
    const cs = getComputedStyle(el), svg = !!el.closest('svg'); if (cs.visibility === 'hidden') continue;
    if (svg && el.closest('.pic')) continue;
    const fg = rgb(svg ? cs.fill : cs.color), bg = bgOf(svg ? el.closest('svg').parentElement : el);
    const a = lum(fg), b = lum(bg), k = (Math.max(a, b) + .05) / (Math.min(a, b) + .05), size = parseFloat(cs.fontSize);
    const need = size >= 24 || (size >= 18.6 && +cs.fontWeight >= 600) ? 3 : 4.5;
    const key = el.tagName + '.' + (el.className.baseVal ?? el.className) + k.toFixed(1);
    if (k < need && !seen.has(key)) { seen.add(key); out.contrast.push(key + ' "' + t.textContent.trim().slice(0, 30) + '"'); }
    if (svg) { const box = el.ownerSVGElement.getBoundingClientRect(), vb = el.ownerSVGElement.viewBox.baseVal; const px = vb && vb.width ? size * box.width / vb.width : size;
      if (px < 8.5 && box.width > 60) { const s = 'svg text ' + px.toFixed(1) + 'px'; if (!seen.has(s)) { seen.add(s); out.small.push(s + ' "' + t.textContent.trim().slice(0, 20) + '"'); } }
      if (r.right > box.right + 2 || r.left < box.left - 2) out.clipped.push('"' + t.textContent.trim().slice(0, 30) + '"'); }
  }
  // text boxes that cover each other
  out.overlap = [];
  const ts = [...document.querySelectorAll('main svg.chart text')].map(e => [e, e.getBoundingClientRect()]);
  for (let i = 0; i < ts.length; i++) for (let j = i + 1; j < ts.length; j++) {
    const p = ts[i][1], q = ts[j][1]; if (ts[i][0].ownerSVGElement !== ts[j][0].ownerSVGElement) continue;
    const x = Math.min(p.right, q.right) - Math.max(p.left, q.left), y = Math.min(p.bottom, q.bottom) - Math.max(p.top, q.top);
    if (x > 2 && y > 4) out.overlap.push(ts[i][0].textContent.slice(0, 20) + ' / ' + ts[j][0].textContent.slice(0, 20));
  }
  out.images = [...document.querySelectorAll('img')].filter(i => !i.complete || !i.naturalWidth).map(i => i.src);
  return out;
}"""


def role(page: Page, base: str, name: str) -> None:
    page.goto(base + "/")
    page.select_option("#role", name)
    page.click(".who button")
    page.wait_for_load_state()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8163")
    ap.add_argument("--out", type=Path, default=Path("screens"))
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    problems: dict[str, Any] = {}
    shots = 0
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for theme in ("light", "dark"):
            for width, height in ((1280, 900), (375, 812)):
                ctx = browser.new_context(viewport={"width": width, "height": height}, color_scheme=theme, device_scale_factor=1)
                page = ctx.new_page()
                errors: list[str] = []
                page.on("console", lambda m, e=errors: e.append(m.text) if m.type == "error" else None)
                page.on("requestfailed", lambda r, e=errors: e.append(f"failed {r.url}"))
                page.goto(a.url + "/")
                found = page.evaluate("async u => (await fetch(u + '/api/findings')).json()", a.url)
                first: dict[str, str] = {}
                for f in found:
                    first.setdefault(f["kind"], f["id"])
                page.goto(a.url + "/versions")
                versions = [x.get_attribute("href") for x in page.locator(".lineage a.id").all()]
                gap = next((f for f in found if f["kind"] == "track_gap"), found[0])
                screens: list[tuple[str, str, str]] = [
                    ("reviewer", "home", "/"),
                    ("reviewer", "queue", "/queue"),
                    ("reviewer", "queue-all", "/queue?state=all"),
                    ("reviewer", "queue-empty", "/queue?kind=teleport&conf=unsure&clip=c01"),
                    *[("reviewer", f"finding-{k}", f"/findings/{i}") for k, i in sorted(first.items())],
                    ("reviewer", "clips", "/clips"),
                    ("reviewer", "clip", f"/clips/{gap['clip']}?f={max(0, gap['first'])}"),
                    ("reviewer", "agreement", "/agreement"),
                    ("reviewer", "versions", "/versions"),
                    ("reviewer", "version", versions[0] or "/versions"),
                    ("reviewer", "version-first", versions[-1] or "/versions"),
                    ("reviewer", "quality", "/quality"),
                    ("reviewer", "status", "/status"),
                    ("reviewer", "error-404", "/no/such/page"),
                    ("viewer", "finding-viewer", f"/findings/{gap['id']}"),
                    ("viewer", "error-403", "/log"),
                    ("annotator", "finding-annotator", f"/findings/{gap['id']}"),
                    ("steward", "import", "/import"),
                    ("steward", "log", "/log"),
                    ("steward", "versions-steward", "/versions"),
                    ("steward", "version-steward", versions[0] or "/versions"),
                ]
                now = "reviewer"
                for who, name, path in screens:
                    if a.only and a.only not in name:
                        continue
                    if who != now:
                        role(page, a.url, who)
                        now = who
                    errors.clear()
                    page.goto(a.url + path, wait_until="networkidle")
                    res = page.evaluate(CHECK)
                    real = [e for e in errors if "40" not in e or name.startswith("finding")]
                    bad = {k: v[:8] for k, v in res.items() if v}
                    if real:
                        bad["console"] = real[:4]
                    if bad:
                        problems[f"{name} {width} {theme}"] = bad
                    page.screenshot(path=str(a.out / f"{name}-{width}-{theme}.png"), full_page=True)
                    shots += 1
                ctx.close()
        browser.close()
    print(json.dumps(problems, indent=1, ensure_ascii=False))
    print(f"{shots} screens, {len(problems)} with problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
