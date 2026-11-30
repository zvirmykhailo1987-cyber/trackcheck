# trackcheck

**Which claims in this video annotation dataset are wrong?** `trackcheck` reads annotations (CVAT for video
1.1, COCO, MOT) with their frames, times and kinematics, reports twelve kinds of faults with the numbers and
pictures behind each, puts them in front of a person, and writes reviewed versions that rebuild byte for byte.

It comes as a command line tool, a web console for annotators, reviewers and data stewards, and a read-only
MCP server. Rules find; a person decides; nothing is changed without both a reviewer's decision and a
steward's publication, and nothing is sent anywhere.

![Overview of the console](docs/screenshot-home.png)

## Measured

Rules only: no model was called for any number here. All pictures are drawn and all faults were put in on purpose. Every
author of every set, this project's own included, is a language model that worked under the same person's direction;
"another author" means another session with other instructions that did not see the detectors.

### The second blind set: the first run on frozen code

After the first blind set (below) the rules were rewritten. Then another author made 24 new datasets from
[`evals/HOLDOUT_FORMAT.md`](evals/HOLDOUT_FORMAT.md) alone, with a generator, pictures and habits of its own, and the frozen code was scored
on them once. **That run is the headline: 227 of 237 faults, 4 false alarms in 21 097 frames.** It is a result on synthetic
drawings by a language model, not on footage.

The official command did not get that far. It stopped on the first truth file, because this project's reader refused a
`note` in a hard negative although the format invites one
([`official_command_crash.txt`](evals/blind-2/official_command_crash.txt)). The score was made through a wrapper that drops that key and
changes nothing else ([`score_wrapper.py`](evals/blind-2/score_wrapper.py)); the reader has been corrected since.

No detector was tuned on this set. The fixes that followed came from an audit, and gave the same counts on it when it was
scored again; that column is nevertheless *no longer blind*.

<!-- blind2 -->
24 datasets, 21097 frames, 237 faults. Source: [`first_run.json`](evals/blind-2/first_run.json), [`after_fixes.json`](evals/blind-2/after_fixes.json).

| | **first run, blind** | after the fixes, **no longer blind** | simple script | careful script |
|---|---|---|---|---|
| faults found | **227 of 237** (95.8%, CI 92.4%–97.7%) | 227 of 237 (95.8%) | 135 (57.0%) | 205 (86.5%) |
| findings that are right | **262 of 266** (98.5%, CI 96.2%–99.4%) | 262 of 266 (98.5%) | 158 of 451 (35.0%) | 236 of 265 (89.1%) |
| false alarms | **4** (0.19 per 1 000 frames) | 4 | 293 | 29 |
| findings in the 8 datasets without faults | **1** | 1 | 74 | 11 |

| Kind | first run: found / faults (95% CI) | false | after: found | false | simple: found | false | careful: found | false |
|---|---|---|---|---|---|---|---|---|
| Missing frame | 16/16 (81–100%) | 0 | 16/16 | 0 | 5 | 0 | 13 | 0 |
| Missing labels | 13/14 (69–99%) | 0 | 13/14 | 0 | 11 | 12 | 10 | 1 |
| Track gap | 21/25 (65–94%) | 2 | 21/25 | 2 | 21 | 202 | 20 | 2 |
| ID switch | 25/25 (87–100%) | 0 | 25/25 | 0 | 8 | 17 | 25 | 2 |
| Teleport | 13/13 (77–100%) | 2 | 13/13 | 2 | 13 | 58 | 13 | 13 |
| Duplicate record | 15/15 (80–100%) | 0 | 15/15 | 0 | 3 | 0 | 15 | 0 |
| Box outside the frame | 17/17 (82–100%) | 0 | 17/17 | 0 | 17 | 2 | 17 | 0 |
| Invalid mask | 31/31 (89–100%) | 0 | 31/31 | 0 | 8 | 0 | 28 | 0 |
| Label schema drift | 16/16 (81–100%) | 0 | 16/16 | 0 | 4 | 0 | 16 | 0 |
| Clock offset | 13/16 (57–93%) | 0 | 13/16 | 0 | 15 | 2 | 13 | 0 |
| Annotators disagree | 33/33 (90–100%) | 0 | 33/33 | 0 | 26 | 0 | 26 | 0 |
| Split leakage | 14/16 (64–96%) | 0 | 14/16 | 0 | 4 | 0 | 9 | 11 |

By confidence, first run: *sure* right 233 of 234, *likely* right 29 of 31, *unsure* right 0 of 1. After the fixes: *sure* right 233 of 234, *likely* right 29 of 31, *unsure* right 0 of 1.
<!-- /blind2 -->

**What the simple and the careful script say about these numbers.** The simple script is a hurried one: one threshold per
fault, no pictures ([`baseline.py`](src/trackcheck/baseline.py)). It is a weak opponent, and on clock offsets it still beats the detectors
(15 of 16 with 2 false against 13 of 16), because it takes every best match at its word. The careful script
([`careful.py`](src/trackcheck/careful.py), about 250 lines) was written after the first run to be a fair one: straight lines between
neighbours with a look at the colours and at what else is in the way, overlap for identities, small pictures for leaks. Its
thresholds were chosen on the dev seeds only. It uses this project's readers, its matching of two annotators and its
correlation of clocks. It finds 205 of 237 with 29 false alarms: most of the distance between 135 and 227 is covered by
ordinary means, and what the detectors add is mainly fewer false alarms, leaks and gaps on harder pictures.

**The ten misses and four false alarms, by cause** (not corrected: that would be tuning on the set):

| What | Cause, as the numbers of the detectors show it |
|---|---|
| clocks `y3` (cable-loom), `u3` (drone-top): drifts of 3% and −1.8% | the speeds fit almost as well without any correction (96% and 87%); the line that fits best gains 1 point and less |
| clock `q3` (puzzle-table): 65 ms | the best match is only 62%, and moving the clock gains 7 points where 8 are asked for |
| leaks `p1` (garden-bot), `s2` (solder-bench): mirrored copies | too little of the movement lines up |
| gap `g-05` (glass-line) | 20 frames; looked for on a straight line, seen in 4 of 7 frames and gone in 2 |
| gap `w-4` (wood-cnc) | neither witness has anything to compare with |
| gaps `s1` (solder-bench), `w-1` (wood-cnc), marked `outside` in the file | seen in every frame, but only by the weaker witness, which may not contradict the file |
| missing labels `i2` (ice-depot), end of a clip | two tools in plain view; where the third should be, nothing is seen in one frame, so the stretch is left alone |
| false gaps `s2`, `s6` (solder-bench, frame 60) | one hidden frame each, in which 64% and 111% of the tool's colours were there all the same |
| false jumps `m04` (steel-mill), `w-1` (wood-cnc) | real fast movements; the pictures spoke for the line (3 of 3 frames), or for nothing (called *unsure*) |

### The first blind set

24 datasets by a first other author. The first run found **116 of 158 with 56 false alarms**, 53 of them holes of hidden tools,
against 472 of 481 and 28 on the set of the same author as the detectors. The rules were rewritten from what its misses had in
common ([`docs/DESIGN.md`](docs/DESIGN.md)), which makes the set training data; the second column is *not* a blind result.

<!-- blind -->
24 datasets, 10798 frames, 158 faults. Source: [`first_run.json`](evals/blind-1/first_run.json), [`after_fixes.json`](evals/blind-1/after_fixes.json).

| | **first run, blind** | after the fixes, **no longer blind** | simple script | careful script |
|---|---|---|---|---|
| faults found | **116 of 158** (73.4%, CI 66.0%–79.7%) | 148 of 158 (93.7%) | 94 (59.5%) | 124 (78.5%) |
| findings that are right | **125 of 181** (69.1%, CI 62.0%–75.3%) | 156 of 156 (100.0%) | 115 of 538 (21.4%) | 132 of 147 (89.8%) |
| false alarms | **56** (5.186 per 1 000 frames) | 0 | 423 | 15 |
| findings in the 6 datasets without faults | **26** | 0 | 131 | 6 |

| Kind | first run: found / faults (95% CI) | false | after: found | false | simple: found | false | careful: found | false |
|---|---|---|---|---|---|---|---|---|
| Missing frame | 11/13 (58–96%) | 0 | 13/13 | 0 | 5 | 0 | 11 | 0 |
| Missing labels | 3/13 (8–50%) | 0 | 9/13 | 0 | 7 | 12 | 3 | 1 |
| Track gap | 5/14 (16–61%) | 53 | 11/14 | 0 | 5 | 132 | 5 | 12 |
| ID switch | 13/14 (69–99%) | 3 | 13/14 | 0 | 7 | 68 | 14 | 0 |
| Teleport | 6/13 (23–71%) | 0 | 12/13 | 0 | 13 | 211 | 13 | 2 |
| Duplicate record | 13/13 (77–100%) | 0 | 13/13 | 0 | 3 | 0 | 13 | 0 |
| Box outside the frame | 13/13 (77–100%) | 0 | 13/13 | 0 | 13 | 0 | 13 | 0 |
| Invalid mask | 13/13 (77–100%) | 0 | 13/13 | 0 | 8 | 0 | 12 | 0 |
| Label schema drift | 11/13 (58–96%) | 0 | 13/13 | 0 | 5 | 0 | 13 | 0 |
| Clock offset | 9/13 (42–87%) | 0 | 13/13 | 0 | 13 | 0 | 9 | 0 |
| Annotators disagree | 11/13 (58–96%) | 0 | 13/13 | 0 | 11 | 0 | 11 | 0 |
| Split leakage | 8/13 (36–82%) | 0 | 12/13 | 0 | 4 | 0 | 7 | 0 |

By confidence, first run: *sure* right 112 of 132, *likely* right 13 of 36, *unsure* right 0 of 13. After the fixes: *sure* right 134 of 134, *likely* right 22 of 22.
<!-- /blind -->

### The set of this project

**These numbers are circular.** The generator that draws these datasets and the detectors have one author, and the
detectors were tuned on these seeds. They show that the faults their author thought of are found, and how often
look-alikes fool the checks. They are not an estimate for anything else, as the first blind run showed.

<!-- results -->
40 generated datasets (seeds 1–40), 35728 frames, 481 injected faults. Source: [`evals/results/latest.json`](evals/results/latest.json).

| | trackcheck | simple script | careful script |
|---|---|---|---|
| faults found | **445 of 481** (92.5%, CI 89.8%–94.5%) | 321 (66.7%) | 439 (91.3%) |
| findings that are right (several may point at one fault) | **459 of 478** (96.0%, CI 93.9%–97.4%) | 370 of 1909 (19.4%) | 463 of 523 (88.5%) |
| false alarms | **19** (0.532 per 1 000 frames) | 1539 (43.075) | 60 (1.679) |
| findings in the 4 datasets without faults | 1 | 153 | 4 |

| Kind | found / faults (95% CI) | right / findings (95% CI) | false | simple script: found, false | careful script: found, false |
|---|---|---|---|---|---|
| Missing frame | 32/33 (85–99%) | 32/42 (61–87%) | 10 | 12, 0 | 32, 4 |
| Missing labels | 32/41 (63–88%) | 32/32 (89–100%) | 0 | 41, 19 | 41, 0 |
| Track gap | 24/39 (46–75%) | 24/24 (86–100%) | 0 | 39, 305 | 25, 3 |
| ID switch | 35/36 (86–100%) | 35/35 (90–100%) | 0 | 9, 22 | 31, 11 |
| Teleport | 32/33 (85–99%) | 32/33 (85–99%) | 1 | 22, 102 | 20, 8 |
| Duplicate record | 37/39 (83–99%) | 37/37 (91–100%) | 0 | 10, 0 | 39, 2 |
| Box outside the frame | 41/41 (91–100%) | 41/41 (91–100%) | 0 | 41, 451 | 41, 2 |
| Invalid mask | 45/45 (92–100%) | 45/45 (92–100%) | 0 | 13, 0 | 43, 0 |
| Label schema drift | 38/39 (87–100%) | 38/38 (91–100%) | 0 | 29, 0 | 38, 0 |
| Clock offset | 39/43 (78–96%) | 39/41 (84–99%) | 2 | 43, 20 | 41, 6 |
| Annotators disagree | 47/49 (86–99%) | 61/67 (82–96%) | 6 | 41, 620 | 47, 21 |
| Split leakage | 43/43 (92–100%) | 43/43 (92–100%) | 0 | 21, 0 | 41, 3 |

Situations that only look like faults, and how many of them drew a false alarm of a related kind:

| Situation | cases | trackcheck | simple script | careful script |
|---|---|---|---|---|
| fast real motion | 105 | 0 | 34 | 0 |
| leave and return | 80 | 0 | 64 | 3 |
| occlusion | 103 | 0 | 75 | 3 |
| periodic motion | 11 | 0 | 8 | 2 |
| same bench | 58 | 0 | 0 | 4 |
| similar side by side | 67 | 0 | 9 | 2 |
| still motion | 10 | 0 | 1 | 0 |
| tool exchange | 14 | 0 | 0 | 11 |
| variable frame rate | 77 | 10 | 10 | 6 |

By confidence: *sure* right 418 of 422, *likely* right 41 of 56, *unsure* right 0 of 0.
This run took 6.76 s per 1 000 frames, on a laptop under other load ([`timing.json`](evals/results/timing.json)); see *Speed* below for measurements side by side. Model cost: $0, no model was called.
<!-- /results -->

Before the first blind run this table said 472 of 481 found and 28 false alarms (the generator has
been corrected in three small places since, see [`docs/DESIGN.md`](docs/DESIGN.md)). Most of what was given up are holes of
tools that hardly move or lie under another box: pictures cannot say whether such a tool is there, and the rule now keeps
silent. On this set the careful script, whose thresholds were chosen on it too, finds about as many faults, with more false alarms.
A lost frame and a late one look alike in the times; such findings are never called *sure*. The generator makes
late frames and uneven frame rates on purpose.

### Speed

<!-- speed -->
Seconds per 1 000 frames, measured one after another on one laptop with little other load, on the same two generated clips (1080p: the same pictures enlarged, 89 frames). Two runs of one build differ by about 7%. The second auditor measured the middle build on a busy machine: 23 (480x270), 258 (1080p pictures), 645 (1080p video).

| Pictures | first build | build that was audited | now |
|---|---|---|---|
| 480×270, zip of PNG | 1.9 | 6.0 | 6.3 |
| 480×270, mp4v | not measured | 7.5 | 7.0 |
| 1920×1080, zip of PNG | 21 | 144 | 133 |
| 1920×1080, mp4v | 27 | 171 | 183 |
<!-- /speed -->

The rewrite after the first blind run made checking three to seven times slower; an earlier version of this page gave the new
number (8.78, on a busy machine) without the old one (1.68). Time grows with what there is to look at, with the size of the pictures and with a moving
camera. A video is read from its beginning whenever the checks go back, so a long one costs more than these short ones did; where the limit on work
(see Limits) is reached, the report says what was not looked at.

### A simulated month

[`scripts/simulate.py`](scripts/simulate.py): twenty working days, two clips a day, two simulated reviewers who
are wrong now and then, a steward who publishes every evening. The outcome is measured against the drawn world,
not with the detectors ([`docs/simulation.json`](docs/simulation.json)).

<!-- month -->
| | |
|---|---|
| findings to review | 72 (8 false alarms); a simple script would queue 568 |
| reviewing time | about 0.9 h, at an *assumed* 45 s per finding |
| wrong places against the drawn world, of 22714 | 645 as delivered, 433 after the month, 381 in the same work before any fault was injected |
| two people on one finding | 6 times; the second was stopped every time, nothing overwritten |
| process killed while publishing | 2 evenings; nothing lost, publishing repeated |
| versions | 20 published, every one rebuilt byte for byte; problems: 0 |
<!-- /month -->

Part of what stays wrong is ordinary: late starts, interpolation between key frames. Part is faults with no
correction here (a lost frame cannot be drawn back) or that were missed.

## Run it

```bash
pip install -c requirements.lock -e ".[dev]"       # the tool alone: pip install -e .

trackcheck synth made --seed 7                     # a synthetic dataset with known faults
trackcheck check made/dataset                      # findings, without storing anything; exit 1 on sure ones
trackcheck init store made/dataset                 # import into a store
trackcheck user store add rita reviewer            # prints an access token once
trackcheck user store add sam steward
trackcheck findings store
trackcheck versions store
trackcheck verify store                            # also prints an anchor of each log, to keep elsewhere

TRACKCHECK_STORE=store TRACKCHECK_COOKIE_SECURE=0 trackcheck-web     # console on http://127.0.0.1:8163
TRACKCHECK_STORE=store trackcheck-mcp                                # MCP over stdio, six read-only tools

TRACKCHECK_DEMO=1 TRACKCHECK_COOKIE_SECURE=0 trackcheck-web          # public demo, no accounts
docker build -t trackcheck . && docker run --read-only --tmpfs /tmp -e TRACKCHECK_COOKIE_SECURE=0 -p 8163:8163 trackcheck
```

Where new programs may not be started (Windows App Control), use `python -m trackcheck.cli`,
`python -m trackcheck.web` and `python -m trackcheck.mcp_server` instead; that is how it was tested here.

`trackcheck decide`, `publish`, `diff`, `rebuild`, `export`, `cvat-pull` and `advise` are described by
`trackcheck --help`. Exit code 0: nothing to report, 1: findings or a difference, 2: refused input, 3: an internal
error. Serve over HTTPS and leave `TRACKCHECK_COOKIE_SECURE` alone outside your own machine;
behind a reverse proxy set `FORWARDED_ALLOW_IPS`. A five-minute tour: [`docs/DEMO.md`](docs/DEMO.md).

Your own data: a folder with a `dataset.json` as in [`evals/HOLDOUT_FORMAT.md`](evals/HOLDOUT_FORMAT.md)
(without `truth.json`).

## What it checks

| Kind | What |
|---|---|
| Missing frame | frames lost in recording or export, rows without a picture or with one that cannot be read or has another size, labels on frames that do not exist |
| Missing labels | frames in which nothing is labelled although tools are there |
| Track gap | a hole in a track while the tool can be seen |
| ID switch | two tracks exchange identities, also during a crossing; one goes on under a new id |
| Teleport | a box jumps away and comes back while the tool does not |
| Duplicate record | the same record twice, the same object under two ids |
| Box outside the frame | beyond the picture, inverted, empty |
| Invalid mask | polygons that cross or pass through themselves in a corner, have no area, too few points; run lengths that do not add up; wrong size, place or area |
| Label schema drift | labels, attribute names and values, category ids that differ from the schema or between files |
| Clock offset | kinematics shifted or drifting against the video |
| Annotators disagree | two people describe the same frames differently: place, size, label, attribute, or whether anything is there |
| Split leakage | one recording in two splits, by name, by file, or by the same movement: also cropped, resized, mirrored, brighter, cut or thinned out |

Strict import: integer coordinates (1/100 px), integer microseconds, stable ids; a file is read completely or
refused with every problem and its place. Variable frame rate is normal, not an error.

| A finding | An identity switch, dark | On a phone |
|---|---|---|
| ![gap](docs/screenshot-finding.png) | ![switch](docs/screenshot-switch-dark.png) | ![phone](docs/screenshot-phone.png) |

## How it works

```
CVAT / COCO / MOT + frames.csv + pictures + kinematics.csv
   └─► strict readers ─► canonical objects (integers, hashes) ─► version
                                        │
        twelve detectors (pictures, times, kinematics as witnesses)
                                        │
        review queue ─► accept a proposal / correct / known issue / false alarm, always with a reason
                                        │
        steward publishes ─► new version = hash(content + parent + operations) ─► diff, rebuild, export
```

* **Proposals** are a straight line in time or optical flow from both sides. They always need a person.
* **Roles**: viewer (numbers, no pictures), annotator (pictures), reviewer (decides, not about own work),
  steward (imports, publishes, exports, reads the logs). Reviewers cannot publish, stewards cannot decide.
* **A decision is about data, not about an id.** When the records under it change, it stops counting and the finding is
  open again. Corrections that contradict each other are reported, not merged.
* **Logs**: decisions and every picture shown, append-only and chained by hash, with a key if you set one (in the demo
  from a visitor's first change on). `trackcheck verify` compares the tables with the log, users and sessions included, and
  reads every stored object and source file. What it cannot show is under Limits.
* **Model opinion** (off without a key, built and tested with fakes only): for findings the rules do not call
  *sure*, numbers only, every quote checked by code, advisory.
* **CVAT**: pulls annotations through the documented REST API, never writes back. Tested in CI against
  [`scripts/fake_cvat.py`](scripts/fake_cvat.py), and by hand against a **live CVAT 2.83.0** in Docker
  ([`scripts/cvat_live_check.py`](scripts/cvat_live_check.py), [`cvat-live.json`](evals/results/cvat-live.json), 30.11.2026):
  for each of three synthetic clips a project with the clip's label schema, a task with its frames assigned to a newly
  registered annotator, the annotations imported as CVAT 1.1; then a read-only access token (a write with it is refused, 403)
  and `trackcheck cvat-pull` with that token. What came back: every keyframe identical (63 of 63 boxes; 123 of 123 shapes of
  a clip with polygons); shapes between keyframes are **not** kept by CVAT: it interpolates them again (130 of 388 and 160 of
  233 differed, by up to 113 and 33 px). A track that changes from polygon to box was imported by CVAT and then could not be
  exported by it (`NotImplementedError` in its interpolation); `cvat-pull` reports that failure, and since this run the
  CVAT reader warns about such a track when a file is read (trackcheck's own generator made one, and still can).

Why it is built this way, with the format documents it follows: [`docs/DESIGN.md`](docs/DESIGN.md).

## Tested

<!-- checks -->
* 1034 tests pass; 97.9% of statements and 94.8% of branches run in them ([`docs/test-results.json`](docs/test-results.json)).
* 290 of 290 bugs put in on purpose make the one test named for each of them fail ([`docs/mutation-results.json`](docs/mutation-results.json)).
* End to end against the local process: 37 of 37 checks (console, MCP over stdio, CLI, fake CVAT over HTTP); p50 103 ms, p95 219 ms, 146 req/s ([`evals/results/e2e.json`](evals/results/e2e.json)).
* End to end against the container (read-only, uid 10001): 24 of 24 checks (console); p50 165 ms, p95 368 ms, 86 req/s ([`evals/results/e2e-container.json`](evals/results/e2e-container.json)).
<!-- /checks -->
* What an independent audit of the first build found is kept closed by `tests/test_audit_*.py` and
  `tests/test_witness.py`, what a second one found by `tests/test_audit2_*.py`; the names say which item. The second audit showed
  that several of the first fixes fitted the examples; those were done again as classes.
* Property tests (Hypothesis) on the readers, masks, geometry, time and assignment; noise and odd structures
  never crash a reader.
* A full circle over HTTP ([`tests/test_full_cycle.py`](tests/test_full_cycle.py)): generated, checked, reviewed,
  published, exported, imported again; every layer must tell the same story.
* A process killed while publishing ([`tests/test_store.py`](tests/test_store.py)).
* Every screen at 1 280 and 375 px, light and dark, measured for overflow, contrast, text size and overlaps
  ([`scripts/screens.py`](scripts/screens.py)), and looked at.
* ruff, mypy `--strict`, bandit, pip-audit against the lock file.

```bash
python -m pytest --cov
python -m trackcheck.evals --verify                # the dev set must give the committed numbers
python scripts/simulate.py --check                 # so must the month
python scripts/mutation_check.py                   # about half an hour
python scripts/e2e_check.py --url http://127.0.0.1:8163
python scripts/readme_tables.py --check            # the numbers above come from the files
```

## Limits

What two independent audits and two blind runs found and what is left of it. Numbers marked (audit) were measured by the second auditor on
the build before the last fixes, with faults put into the first blind set; the detectors they are about were not changed since.

* **Synthetic only.** Both blind sets and the set of this project are drawings, made by language models. Short clips (60–220
  frames). Nothing was tried on real footage; heavy blur, smoke and deforming objects will weaken the picture checks.
* **Long absences are mostly missed** (audit). Gaps found by their length: 1 frame 54 of 57, 2 frames 48 of 57, 4 frames 49 of 58,
  8 frames 38 of 54, 16 frames 23 of 47, 30 frames 5 of 34. Stretches of 20 frames without labels: 31 of 47. Jumps of half a box
  for 5 frames: 35 of 57.
* **Without pictures** (audit) gaps are found 2 times in 14 with 29 false alarms, missing labels 4 times in 13. The report says when a
  clip has none.
* **Loose boxes and changed pictures** (audit). With boxes 10% and 20% too large: gaps 9 and 7 of 14, missing labels 8 and 6 of 13, one
  wrong finding called *sure* each. Grey pictures: 8 false alarms. Contrast lowered to 0.8: one wrong *sure*.
* **No finding is not proof of no fault.** A hole is reported only when pictures show the tool: not for a tool that
  stays in one place together with its background, does not stand out from it, or lies under another box. One or two
  unlabelled frames at the ends of a clip, wrong labels with a consistent look, and small constant shifts of one
  annotator alone are not found. A crop of a bare background may pass as another recording; so may a mirrored copy.
* **Clocks** are judged up to ±1.2 s. Where a shift further out (up to 4 s is looked at) fits as well, nothing is said but that. Of 54
  clocks moved by 1.3 to 3 s none gets a shift any more; of 54 moved by 1.25 s one is called a drift (*likely*). The price: 44 to 46
  instead of 45 to 46 of 54 are right and *sure* within reach, and two more faults of this project's set are missed.
* **A file labelled every second to every tenth frame** is taken for what it is: the frames between are not missing labels. Exchanged
  identities are looked for between neighbouring frames only, so not in such a file. The report says so.
* **A late frame may be reported as lost**, a tool exchanged for a twin as an identity switch, interpolation
  error as a disagreement.
* **COCO without `track_id`** has no identity over time, so the identity checks say nothing (the reader warns).
* **Work has limits, not a deadline** ([`docs/DESIGN.md`](docs/DESIGN.md)). Each layer, each clip and each run may cause a counted amount of picture
  work; holes, jumps, crossings and clock comparisons beyond it are not looked at, and the report says how many. The same holds for
  edges of polygons, boxes in a frame and findings of a kind. Counted work is an estimate of time: the known worst small files
  now take 10–25 s here where they took minutes, but there is no proof that no file takes longer.
* **Exports** are read again by this project's own reader and compared record by record; what differs is listed and counted in
  `LOSSES.txt`, and what cannot be read again is refused. What other tools make of the files was not tested. What a reader does
  not keep (it warns) is lost before that.
* **The logs.** A key (`TRACKCHECK_LOG_KEY`) stops a rewritten chain. It does **not** show that the last entries were cut off, or that a
  whole older copy of the store was put back: only anchors of both logs, kept elsewhere, do (`trackcheck verify` prints them).
  Without a key and an anchor, somebody who can write the file can rewrite it from some row on. Roles on the command line are a
  matter of honesty: whoever has the files has the data.
* **A rejection next to a corrected place opens again**: decisions are bound to the records around them. Two exchanges of one track in
  different frames cannot be published in one version; the second is reported and waits for the next.
* **One dataset per store**, a folder and SQLite. Memory holds the annotations of the open versions: 368 MB for a demo with 40
  visitors of two versions each (audit).
* **The demo** logs a visitor's views only from their first change on. One address may hold ten of the forty copies, so ten idle
  minutes or four addresses fill it.
* **Media.** A file that cannot be opened is a *sure* finding; pictures that belong to no row, and clips whose pictures are all the
  same, are only noted. Orientation marks in JPEG files are ignored, as annotations are about stored pixels.
* **Not tested**: CVAT beyond the round trip above (masks, CVAT's cloud storage, other versions), a real model, video files
  other than MJPG AVI and (in the blind sets) mp4v MP4, macOS.

## AI, privacy, licence

* **The code, tests and texts were written with AI coding agents** under the author's direction, checked by tests, by
  mutations, by two audits (each by another AI session) and by the author's reviews.
* No finding, number or text of this repository's results was written by a model at run time. If a key is set
  and somebody runs `trackcheck advise`, numbered lines of numbers go to the Anthropic API under that key, with
  names of clips, recordings and people replaced and no pictures; answers are marked as a model's.
* The tool has no telemetry and sends nothing. Pictures leave the server only for roles that may see them.
* Not a medical device, makes no medical claim, ships no real footage and no personal data: all pictures are
  drawn by [`synth/world.py`](src/trackcheck/synth/world.py).
* MIT. Fonts: IBM Plex (OFL). Icons: Lucide (ISC).
