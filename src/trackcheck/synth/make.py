# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Put a synthetic dataset together: worlds, annotators, faults, files, truth."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from trackcheck import dataset as ds_mod
from trackcheck.formats import coco, cvat_xml, mot, tables
from trackcheck.media import ArrayFrames, Frames, Image, write_zip
from trackcheck.model import KINDS, Layer
from trackcheck.synth.annotate import LABELS, Habits, annotate
from trackcheck.synth.faults import LAYER_FAULTS, Place, Truth
from trackcheck.synth.world import SCHEMA, H, Hard, Tool, W, World, make_world

UM_PER_PX = 120


@dataclass(slots=True)
class Made:
    name: str
    manifest: dict[str, Any]
    files: dict[str, bytes]  # everything but the media
    worlds: dict[str, World]
    images: dict[str, dict[int, Image]] = field(default_factory=dict)
    truth: list[Truth] = field(default_factory=list)
    hard: list[Hard] = field(default_factory=list)
    unfaulted: dict[tuple[str, str], Layer] = field(default_factory=dict)  # what the annotators wrote before any fault

    def render(self) -> None:
        for cid, w in self.worlds.items():
            if cid not in self.images:
                self.images[cid] = w.images()

    def dataset(self) -> ds_mod.Dataset:
        """Parsed from the files, frames from memory."""
        out = ds_mod.build(json.dumps(self.manifest).encode(), lambda p: self.files[p])

        def frames(clip: str) -> Frames:
            if clip not in self.images:
                self.images[clip] = self.worlds[clip].images()
            return ArrayFrames(self.images[clip])

        out.open_frames = frames
        return out

    def truth_json(self) -> dict[str, Any]:
        return {
            "format": "trackcheck/truth/1",
            "faults": [t.as_dict() for t in self.truth],
            "hard_negatives": [asdict(h) for h in self.hard],
        }

    def write(self, folder: Path) -> None:
        self.render()
        (folder / "dataset").mkdir(parents=True, exist_ok=True)
        root = folder / "dataset"
        (root / "dataset.json").write_text(json.dumps(self.manifest, indent=1) + "\n", encoding="utf-8", newline="\n")
        for rel, data in self.files.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
        for cid in self.worlds:
            write_zip(root / f"clips/{cid}/frames.zip", self.images[cid])
        (folder / "truth.json").write_text(json.dumps(self.truth_json(), indent=1) + "\n", encoding="utf-8", newline="\n")


def serialise(layer: Layer, frames: list[int], name: str) -> tuple[dict[str, bytes], dict[str, Any]]:
    base = f"clips/{layer.clip}/{layer.annotator}"
    layer = layer.normalised()
    if layer.format == "cvat":
        path = f"{base}.xml"
        data = cvat_xml.write(layer, W, H, name, len(frames), {k: v for k, v in SCHEMA.items()})
        return {path: data}, {"format": "cvat", "path": path, "annotator": layer.annotator}
    if layer.format == "coco":
        path = f"{base}.json"
        data = coco.write(layer, W, H, frames, LABELS)
        return {path: data}, {"format": "coco", "path": path, "annotator": layer.annotator}
    names = [layer.categories[k] for k in sorted(layer.categories, key=int)]
    path, lab = f"{base}.gt.txt", f"{base}.labels.txt"
    files = {path: mot.write(layer, names), lab: mot.write_labels(layer, names)}
    return files, {"format": "mot", "path": path, "annotator": layer.annotator, "labels": lab}


def _drop_frames(w: World, rng: random.Random, place: Place) -> tuple[Truth, int | None] | None:
    """Frames lost in recording or export. Returns the truth and, for a lost picture only, its number."""
    n = len(w.frames)
    i, k = rng.randrange(20, n - 25), rng.choice([1, 1, 2, 4])
    style = rng.choice(["skipped", "renumbered", "no_picture"])
    first = w.frames[i][0]
    if style == "no_picture":
        place.take(set(), first, first)
        return Truth("missing_frame", w.clip, "", [], first, first, "in the frame table, not in the media"), first
    rest = w.frames[:i] + w.frames[i + k :]
    if style == "skipped":
        w.frames = rest
        place.take(set(), first - 1, first + k)
        return Truth("missing_frame", w.clip, "", [], first, first + k - 1, f"{k} frame numbers skipped"), None
    old = [f for f, _ in rest]
    w.frames = [(j, t) for j, (_, t) in enumerate(rest)]
    moved = {o: j for j, o in enumerate(old)}
    w.views = {moved[o]: w.views[o] for o in old}
    for h in w.hard:
        h.first, h.last = (moved.get(f, min(f, len(rest) - 1)) for f in (h.first, h.last))
    place.take(set(), i - 1, i)
    return Truth("missing_frame", w.clip, "", [], i - 1, i, f"{k} frames lost, the rest renumbered"), None


FORMATS = ["cvat", "mot", "coco", "cvat", "mot", "coco"]


def make(seed: int, n_frames: int = 150, rate: float = 0.8, clips: int = 6, only: list[str] | None = None, clean: bool = False) -> Made:
    """One dataset. Every fault kind is injected with probability `rate` (some twice), `clean` injects none."""
    rng = random.Random(f"make:{seed}")  # nosec B311
    name = f"synth-{seed:04d}"
    worlds: dict[str, World] = {}
    layers: dict[tuple[str, str], Layer] = {}
    places: dict[str, Place] = {}
    lost: dict[str, int] = {}
    truth: list[Truth] = []
    manifest: dict[str, Any] = {"format": ds_mod.FORMAT, "name": name, "labels": SCHEMA, "clips": []}
    files: dict[str, bytes] = {}
    ids = [f"c{i + 1:02d}" for i in range(clips)]
    splits = {cid: ("train" if i < clips - 2 else "val" if i == clips - 2 else "test") for i, cid in enumerate(ids)}
    recording = {cid: f"rec-{seed:04d}-{i + 1:02d}" for i, cid in enumerate(ids)}
    wanted = [k for k in KINDS if (only is None or k in only)]
    plan = [] if clean else [k for k in wanted if rng.random() < rate] + [k for k in wanted if rng.random() < rate * 0.4]
    if clips >= 4 and rng.random() < 0.5:  # two clips of one recording in one split: allowed, not a leak
        recording[ids[1]] = recording[ids[0]]
    leaks = [k for k in plan if k == "leakage"][: 1 if clips < 6 else 2]
    copies: dict[str, str] = {}
    for j, _ in enumerate(leaks):
        a, b = ids[j], ids[clips - 1 - j]
        if rng.random() < 0.5:
            recording[b] = recording[a]
        else:
            copies[b] = a
    for j, b in enumerate(ids):  # the truth is one leak per clip, against the first clip of another split that shows the same
        for a in ids[:j]:
            if splits[a] != splits[b] and (recording[a] == recording[b] or copies.get(b) == a):
                said = "one recording in two splits" if recording[a] == recording[b] else "the same pictures under another recording name"
                truth.append(Truth("leakage", a, "", [], -1, -1, said, b))
                break
    moods = {cid: "busy" for cid in ids}
    if clips >= 6:
        moods[ids[2]] = rng.choice(["busy", "still", "periodic"])
    for i, cid in enumerate(ids):
        bench = seed * 10 + (0 if i < 3 else 1)  # several recordings share a bench: same background, not a leak
        mood = moods[cid]
        if cid in copies:
            src = worlds[copies[cid]]
            cut = rng.choice([0, 0, 14, 31])  # sometimes the copy starts later
            rows = [(i, t) for i, (_, t) in enumerate(src.frames[cut:])]
            w = World(cid, recording[cid], src.bench, src.tools, src.covers, rows, src.noise, src.shake, src.flicker)
            w.origin = src.frames[0][1]
            w.flicker, w.noise = src.flicker, max(2, src.noise)
            w.hard = [
                replace(h, clip=cid, tracks=list(h.tracks), first=max(0, h.first - cut), last=h.last - cut)
                for h in src.hard
                if h.last - cut > 3
            ]
            w.look()
        else:
            w = make_world(f"{seed}:{cid}", cid, recording[cid], bench, n_frames, 0.05 if mood == "still" else 1.0, mood == "periodic")
        if mood != "busy":
            w.hard.append(Hard(f"{mood}_motion", cid, 0, n_frames - 1))
        worlds[cid] = w
        places[cid] = Place()
    for i, a in enumerate(ids):  # two recordings at one bench, in different splits: the same room is not a leak
        for b in ids[i + 1 :]:
            if splits[a] != splits[b] and worlds[a].bench == worlds[b].bench and recording[a] != recording[b] and b not in copies:
                worlds[a].hard.append(Hard("same_bench", a, 0, n_frames - 1))
                break
    for _ in [k for k in plan if k == "missing_frame"]:
        cid = rng.choice(ids)
        if cid in lost or cid in copies or cid in copies.values() or places[cid].used:
            continue
        if made := _drop_frames(worlds[cid], rng, places[cid]):
            truth.append(made[0])
            if made[1] is not None:
                lost[cid] = made[1]
    second = set(rng.sample(ids, min(2, clips)))
    kin = set(rng.sample(ids, min(3, clips))) | {cid for cid in ids if moods[cid] != "busy"}
    for i, cid in enumerate(ids):
        fmt = FORMATS[(i + seed) % len(FORMATS)]
        masks = rng.choice(["poly", "mask"]) if fmt == "coco" else rng.choice(["box", "poly", "mask"])
        h = Habits(rng.uniform(0.3, 0.9), rng.choice([3, 5, 8]), rng.random() < 0.3 and fmt == "cvat", 0, masks)
        layers[(cid, "ann-a")] = annotate(worlds[cid], "ann-a", fmt, h, f"{seed}:{cid}:a")
        if cid in second:
            fmt2 = rng.choice(["cvat", "mot", "coco"])
            h2 = Habits(rng.uniform(0.5, 1.3), rng.choice([3, 5, 8]), rng.random() < 0.3 and fmt2 == "cvat", rng.choice([0, 1, 2]), "box")
            layers[(cid, "ann-b")] = annotate(worlds[cid], "ann-b", fmt2, h2, f"{seed}:{cid}:b")
    unfaulted = {k: Layer.from_dict(la.as_dict()) for k, la in layers.items()}
    for kind in plan:
        if kind not in LAYER_FAULTS:
            continue
        keys = sorted(k for k in layers if (k[1] == "ann-b") == (kind == "disagreement"))
        if kind == "invalid_mask":
            keys = [k for k in keys if any(s.polys or s.rle for t in layers[k].tracks for s in t.shapes)]
        if kind != "disagreement" and rng.random() < 0.25:  # sometimes the only annotator of a doubly annotated clip stays clean
            keys = [k for k in keys if k[0] not in second] or keys
        rng.shuffle(keys)
        for key in keys:
            if not layers[key].tracks:
                continue
            if t := LAYER_FAULTS[kind](layers[key], places[key[0]], rng):
                truth.append(t)
                break
    offsets: dict[str, tuple[int, int]] = {}
    for _ in [k for k in plan if k == "clock_offset"]:
        options = [cid for cid in sorted(kin) if moods[cid] == "busy" and cid not in offsets]
        if options:
            cid = rng.choice(options)
            length = worlds[cid].frames[-1][1] - worlds[cid].frames[0][1] + 1_200_000
            if rng.random() < 0.2:
                offsets[cid] = (0, rng.choice([-1, 1]) * rng.randrange(300_000, 600_000) * 1_000_000 // length)
                note = "the kinematics clock drifts"
            else:
                offsets[cid] = (rng.choice([-1, 1]) * rng.randrange(90_000, 700_000), 0)
                note = f"offset {offsets[cid][0] / 1000:.0f} ms"
            truth.append(Truth("clock_offset", cid, "", [], -1, -1, note))
    for cid in ids:
        w = worlds[cid]
        numbers = [n for n, _ in w.frames]
        entry: dict[str, Any] = {
            "id": cid,
            "recording": recording[cid],
            "split": splits[cid],
            "width": W,
            "height": H,
            "frames": f"clips/{cid}/frames.csv",
            "media": f"clips/{cid}/frames.zip",
            "annotations": [],
        }
        files[entry["frames"]] = tables.write_frames(w.frames)
        if cid in kin:
            arms: dict[str, Tool] = {}
            for tool in w.tools[:2]:
                if tool.active == (-1e9, 1e9) and tool.label not in [x.label for x in arms.values()]:
                    arms[f"A{len(arms) + 1}"] = tool
            off, ppm = offsets.get(cid, (rng.randrange(-8_000, 8_001), 0))
            samples = w.kinematics(arms, UM_PER_PX, random.Random(f"kin:{seed}:{cid}"), off, ppm)  # nosec B311
            path = f"clips/{cid}/kinematics.csv"
            files[path] = tables.write_kinematics(samples)
            entry["kinematics"] = {"path": path, "arms": {a: t.label for a, t in arms.items()}, "um_per_px": UM_PER_PX}
        for who in ("ann-a", "ann-b"):
            if (cid, who) in layers:
                written, ref = serialise(layers[(cid, who)], numbers, f"{name}-{cid}")
                files.update(written)
                entry["annotations"].append(ref)
        manifest["clips"].append(entry)
    out = Made(name, manifest, files, worlds, {}, truth, [h for w in worlds.values() for h in w.hard], unfaulted)
    for cid, n in lost.items():
        imgs = worlds[cid].images()
        imgs.pop(n)
        out.images[cid] = imgs
    return out
