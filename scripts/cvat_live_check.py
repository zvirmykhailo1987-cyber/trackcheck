# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""A round trip through a real CVAT server, run by hand (not in CI): what the annotation-platform side of the work looks like.

    CVAT_ADMIN_USER=... CVAT_ADMIN_PASSWORD=... python scripts/cvat_live_check.py http://localhost:8080 CLIP_DIR [CLIP_DIR ...]

For each clip, with the admin account, through CVAT's documented REST API: an annotator account is registered; a project is
set up with the label schema of the clip (labels and their attributes); a task is created in it and assigned to the annotator;
the clip's frames are uploaded as task data; the clip's annotations (CVAT for video 1.1) are imported. Then a read-only API
access token is issued, a write with it must be refused, and `trackcheck cvat-pull` (the product's own command) exports the
task with that token. The pulled file is read by trackcheck's reader and compared with the original shape by shape.

Writes evals/results/cvat-live.json. Passwords and tokens are never printed or written.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import secrets
import subprocess  # nosec B404 - runs this interpreter with fixed arguments
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

import defusedxml.ElementTree as ET
import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from trackcheck.formats import cvat_xml
from trackcheck.model import Layer

CVAT_JSON = "application/vnd.cvat+json"


def wait(c: httpx.Client, rq: str, limit_s: float = 600) -> dict[str, Any]:
    end = time.monotonic() + limit_s
    while True:
        r = c.get(f"/api/requests/{rq}")
        r.raise_for_status()
        doc: dict[str, Any] = r.json()
        if doc.get("status") == "finished":
            return doc
        if doc.get("status") == "failed":
            raise SystemExit(f"CVAT request failed: {str(doc.get('message'))[:300]}")
        if time.monotonic() > end:
            raise SystemExit("CVAT request did not finish in time")
        time.sleep(1)


def schema(xml: bytes) -> list[dict[str, Any]]:
    """The label schema the clip's own file declares, as CVAT wants it for a project."""
    root = ET.fromstring(xml, forbid_dtd=True)
    out = []
    for lab in root.findall("meta/task/labels/label"):
        attrs = []
        for at in lab.findall("attributes/attribute"):
            values = [v for v in (at.findtext("values") or "").split("\n") if v]
            attrs.append(
                {
                    "name": at.findtext("name"),
                    "mutable": (at.findtext("mutable") or "").lower() == "true",
                    "input_type": at.findtext("input_type"),
                    "values": values,
                    "default_value": values[0] if values else "",
                }
            )
        out.append({"name": lab.findtext("name"), "type": "any", "attributes": attrs})
    return out


def shapes(layer: Layer) -> dict[tuple[str, int, int], tuple[Any, ...]]:
    """Every shape keyed by (label, n-th track of that label in order of first frame, frame)."""
    out: dict[tuple[str, int, int], tuple[Any, ...]] = {}
    seen: dict[str, int] = {}
    for t in sorted(layer.tracks, key=lambda t: (t.label, t.shapes[0].frame if t.shapes else -1, t.src_id)):
        n = seen.get(t.label, 0)
        seen[t.label] = n + 1
        for s in t.shapes:
            out[(t.label, n, s.frame)] = (s.box, s.outside, s.occluded, s.keyframe, tuple(sorted(s.attrs)), s.polys, s.rle)
    return out


def one(url: str, clip: Path, user: str, password: str) -> dict[str, Any]:
    xml_path = sorted(clip.glob("ann-*.xml"))[0]
    xml = xml_path.read_bytes()
    frames = (clip / "frames.zip").read_bytes()
    with zipfile.ZipFile(clip / "frames.zip") as z:
        n_frames = len([i for i in z.infolist() if not i.is_dir()])
    original = cvat_xml.read(xml, "clip", "original").layer
    steps: list[str] = []
    t0 = time.monotonic()

    c = httpx.Client(base_url=url, auth=(user, password), headers={"Accept": CVAT_JSON}, timeout=120)
    about = c.get("/api/server/about").json()
    steps.append(f"server: CVAT {about.get('version')}")

    # 1. a second user, the annotator, registered through the public API
    name = "annotator-" + secrets.token_hex(3)
    pw = secrets.token_urlsafe(18)
    r = httpx.post(
        url + "/api/auth/register",
        headers={"Accept": CVAT_JSON},
        json={
            "username": name,
            "email": f"{name}@example.test",
            "password1": pw,
            "password2": pw,
            "first_name": "Synthetic",
            "last_name": "Annotator",
        },
        timeout=60,
    )
    r.raise_for_status()
    uid = next(u["id"] for u in c.get("/api/users", params={"search": name}).json()["results"] if u["username"] == name)
    steps.append("annotator account registered")

    # 2. project with the clip's label schema
    labels = schema(xml)
    r = c.post("/api/projects", json={"name": f"trackcheck live check {dt.date.today()}", "labels": labels})
    r.raise_for_status()
    project = r.json()
    steps.append(f"project {project['id']}: {len(labels)} labels, {sum(len(x['attributes']) for x in labels)} attributes")

    # 3. task in the project, assigned to the annotator, frames as data
    r = c.post("/api/tasks", json={"name": f"{clip.name}-{xml_path.stem}", "project_id": project["id"], "assignee_id": uid})
    r.raise_for_status()
    task = r.json()
    r = c.post(
        f"/api/tasks/{task['id']}/data/",
        files={"client_files[0]": ("frames.zip", frames, "application/zip")},
        data={"image_quality": "95", "sorting_method": "natural"},
    )
    r.raise_for_status()
    wait(c, r.json()["rq_id"])
    meta = c.get(f"/api/tasks/{task['id']}/data/meta").json()
    size = c.get(f"/api/tasks/{task['id']}").json().get("size")
    steps.append(f"task {task['id']}: {size} frames uploaded, assigned to the annotator")

    # 4. the clip's annotations imported as CVAT 1.1
    r = c.post(
        f"/api/tasks/{task['id']}/annotations/",
        params={"format": "CVAT 1.1"},
        files={"annotation_file": ("annotations.xml", xml, "application/xml")},
    )
    r.raise_for_status()
    wait(c, r.json()["rq_id"])
    steps.append("annotations imported (CVAT 1.1)")

    # 5. a read-only token for trackcheck; a write with it must be refused
    r = c.post("/api/auth/access_tokens", json={"name": "trackcheck read-only", "read_only": True})
    r.raise_for_status()
    token = r.json()["value"]
    w = httpx.post(
        url + "/api/projects",
        headers={"Authorization": f"Bearer {token}", "Accept": CVAT_JSON},
        json={"name": "must be refused", "labels": []},
        timeout=60,
    )
    write_refused = w.status_code in (401, 403)
    steps.append(f"read-only token issued; a write with it answered {w.status_code}")

    # 6. the product's own command pulls the task with that token
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "pulled.xml"
        env = {**os.environ, "TRACKCHECK_CVAT_TOKEN": token, "PYTHONPATH": str(ROOT / "src")}
        env.pop("CVAT_ADMIN_PASSWORD", None)
        t1 = time.monotonic()
        p = subprocess.run(
            [sys.executable, "-m", "trackcheck.cli", "cvat-pull", url, str(task["id"]), str(out)],  # nosec B603
            env=env,
            capture_output=True,
            text=True,
            timeout=900,
            check=False,
        )
        pull_s = round(time.monotonic() - t1, 1)
        if p.returncode != 0:
            steps.append(f"trackcheck cvat-pull refused: {p.stderr.strip()[-200:]}")
            return {
                "clip": {"folder": clip.as_posix(), "file": xml_path.name, "task_size": size},
                "server": {"product": "CVAT", "version": about.get("version"), "where": "local docker compose"},
                "steps": steps,
                "read_only_token_write_refused": write_refused,
                "pull_error": p.stderr.strip()[-200:],
                "seconds": round(time.monotonic() - t0, 1),
            }
        pulled_xml = out.read_bytes()
    pulled = cvat_xml.read(pulled_xml, "clip", "pulled").layer
    steps.append(f"trackcheck cvat-pull: {len(pulled_xml)} bytes in {pull_s} s")

    # 7. shape by shape
    before, after = shapes(original), shapes(pulled)
    same = sum(1 for k, v in before.items() if after.get(k) == v)
    key_before = {k: v for k, v in before.items() if v[3]}
    key_same = sum(1 for k, v in key_before.items() if after.get(k) == v)
    differ = [k for k, v in before.items() if k in after and after[k] != v]
    box_only = sum(1 for k in differ if before[k][1:] == after[k][1:])
    px = [max(abs(getattr(before[k][0], f) - getattr(after[k][0], f)) for f in ("x1", "y1", "x2", "y2")) / 100 for k in differ]
    kinds = sorted({"polygon" if v[5] else "mask" if v[6] else "box" for v in before.values()})
    return {
        "clip": {
            "folder": clip.as_posix(),
            "file": xml_path.name,
            "frames_in_zip": n_frames,
            "task_size": size,
            "deleted_frames": meta.get("deleted_frames"),
            "shape_kinds": kinds,
        },
        "server": {"product": "CVAT", "version": about.get("version"), "where": "local docker compose"},
        "steps": steps,
        "label_schema": {"labels": len(labels), "attributes": sum(len(x["attributes"]) for x in labels)},
        "read_only_token_write_refused": write_refused,
        "tracks": {"original": len(original.tracks), "pulled": len(pulled.tracks)},
        "shapes": {
            "original": len(before),
            "pulled": len(after),
            "identical": same,
            "keyframes_original": len(key_before),
            "keyframes_identical": key_same,
            "missing_after_round_trip": len(set(before) - set(after)),
            "added_by_cvat": len(set(after) - set(before)),
            "differing": len(differ),
            "differing_keyframes": sum(1 for k in differ if before[k][3]),
            "differing_only_in_box": box_only,
            "max_px_difference": max(px, default=0.0),
        },
        "seconds": round(time.monotonic() - t0, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("clips", type=Path, nargs="+", help="clip folders with ann-*.xml and frames.zip")
    ap.add_argument("--out", type=Path, default=ROOT / "evals" / "results" / "cvat-live.json")
    a = ap.parse_args()
    user, password = os.environ["CVAT_ADMIN_USER"], os.environ["CVAT_ADMIN_PASSWORD"]
    runs = [one(a.url, clip, user, password) for clip in a.clips]
    doc = {"measured": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), "runs": runs}
    a.out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(doc, indent=1))
    return 0 if all(r["read_only_token_write_refused"] for r in runs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
