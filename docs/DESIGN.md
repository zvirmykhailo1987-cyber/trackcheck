# Design notes

Why the tool is built the way it is. Numbers live in the README and in `evals/results/`; this file explains
the choices behind them.

## The question

A video annotation dataset is a claim: *in this frame, this object, here*. Before a model is trained on it,
somebody should ask which of these claims are wrong. Most wrong claims look exactly like something ordinary:
a hole in a track is a fault, or the tool was behind something; a jump is a fault, or the tool was fast. A
check that cannot tell the two apart buries a reviewer in alarms. So the detectors are built around the
ordinary explanation, and the evals count how often they fall for it.

## Formats, and where they are written down

Read on 24 November 2026.

| What | Source | What was taken from it |
|---|---|---|
| CVAT for video 1.1 | [docs.cvat.ai, CVAT format](https://docs.cvat.ai/docs/dataset_management/formats/format-cvat/) | root, `version` 1.1, `meta/task`, labels and attributes, `track` with `box`/`polygon`/`mask`, `outside`, `occluded`, `keyframe`, mask rectangles. The mask in the page's example (13 × 15) is a test: it only reads as an ellipse row by row, starting with background |
| MOT as CVAT writes it | [docs.cvat.ai, MOT](https://docs.cvat.ai/docs/dataset_management/formats/format-mot/) | `gt/gt.txt` columns, `labels.txt`; the example row is a test |
| MOTChallenge | [instructions](https://motchallenge.net/instructions/) (the site said "currently offline"; read in the [2023 archive copy](https://web.archive.org/web/2023/https://motchallenge.net/instructions/)), and the [MOTChallengeEvalKit README](https://github.com/dendorferpatrick/MOTChallengeEvalKit/blob/master/MOT/README.md) | frames, ids and boxes are 1-based; the seventh value says whether a ground-truth row counts |
| COCO | [cocodataset.org, data format](https://cocodataset.org/#format-data) | images, categories, annotations; `bbox` is x, y, width, height from the top left, 0-based; polygons or RLE |
| COCO run lengths | [maskApi.c](https://github.com/cocodataset/cocoapi/blob/master/common/maskApi.c), [mask.py](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/mask.py) | column by column, zeros first, the packed string (`rleToString`/`rleFrString`) |
| CVAT REST API | [schema.yml](https://github.com/cvat-ai/cvat/blob/develop/cvat/schema.yml), version 2.84.1 | `POST /api/tasks/{id}/dataset/export` answers 202 (or 409) with `rq_id`; `GET /api/requests/{id}` goes queued, started, finished/failed and gives `result_url`; bearer access token |

Two things are not in those documents and are stated as choices: COCO has no tracks, so `track_id` on an
annotation is read as an extension (several video datasets use it), and the frame number comes from
`frame_index` or the digits at the end of `file_name`. Not verified against a live CVAT: whether its MOT
exporter writes left/top 1-based to the last digit. The reader follows MOTChallenge.

What a live CVAT 2.83.0 showed (`scripts/cvat_live_check.py`, `evals/results/cvat-live.json`): CVAT keeps keyframes
only; shapes between keyframes are interpolated again on import, so a pull gives every keyframe back exactly and the
shapes between them moved (up to 113 px in a box clip). A track whose shapes change type (polygon, then box) is imported
and then cannot be exported; the CVAT reader warns about such a track, and does not refuse it.

A reader is strict. It returns everything in a file or refuses the file with every problem and its place.
Shapes it does not check (polylines, skeletons, cuboids, ellipses, rotated boxes) are refused by name,
because checking half a file looks like a clean file.

## No floats

Coordinates are integers in hundredths of a pixel (CVAT writes two decimals), time is integer microseconds,
kinematics are integer micrometres. `canonical_json` refuses a float. Frame times at 30000/1001 are rounded
from the exact fraction for each frame, so frame 1 000 000 is as exact as frame 1. Interpolation is integer
arithmetic along time, not along frame numbers, because the frame rate may vary. Scores from pictures are
floats inside OpenCV and leave as whole thousandths.

Identifiers are derived, not counted: a track's id is a hash of clip, annotator and the id in the source
file; a finding's id is a hash of kind, clip, annotator, tracks and frames. So the same files give the same
ids in any order. An id says *where*, not *what was there*, so a decision is bound to more than the id (below).

## The detectors

Numbers propose, pictures decide, and every finding says how sure it is. The rule the first blind run taught:
**an absence is not a fault; an absence with the tool in plain view is one.** Where nothing can tell, nothing is said.

* **The witness** (`detect/presence.py`). A picture of the box is a poor witness: next to a cover it holds a piece of
  the cover, and that piece is found again in every frame. So a place is compared with the *scene*: the same place in
  frames in which no label is there, moved by the camera's movement (phase correlation of the picture without the
  labelled tools, taken only if the pictures really fit better that way) and evened out for light. What differs from
  the scene and has the colours the tool has elsewhere is the tool; the answer is the share of its usual amount.
* **The second witness** (`detect/centred.py`) is asked only where no frame shows the place without the tool, because
  it hardly moves. Crops of the box are laid on one another; pixels that stay while the box travels are the tool, a
  post slides through and drops out. A tool that does not move at all has no second witness either; then the only
  question is whether anything changed at that place.
* **Gaps.** Every looked-at frame in plain view: *sure*, or *likely* when something speaks for an absence (an edge, a
  mark of hidden, an `outside` marker, the weaker witness). Gone, half hidden or unknown anywhere: no finding. An
  `outside` marker is a claim of the annotator and is contradicted only by the plainest pictures. A short hole on a
  bend is also looked for where the movement before and after leads. Without any pictures, a hole of up to four frames
  that nothing explains is *unsure*, a longer one is nothing.
* **Missing labels.** Frames in which nothing is labelled, inside a clip or at its ends (three frames or more there),
  with the tools of the track before or after in plain view; at an end at least two of them.
* **Jumps.** A box away for up to about eight frames. Seen at the box as often as on the line: it really went there.
* **Identity.** Two tracks whose next boxes fit each other better than themselves, confirmed by the pictures; an
  exchange during a crossing by the colours of what is *not scene* before and after; a track that ends where another
  of its kind begins, if the pictures show the same thing.
* **Lost frames.** A skipped number, a missing, unreadable or wrongly sized picture, a label outside the clip are
  certain. A single interval 1.85 times its neighbours or more is only likely or unsure: a late frame looks the same.
* **Clock.** Speed of a box against speed of its arm, over shifts of ±1.2 s and over straight lines (a clock that
  runs at another speed). A line must fit clearly better than any shift and be the only good one; drift gets no fix. Shifts up to ±4 s are looked at as well,
  and where one of them fits as well (or the peak only continues out there), the clock is said not to be judged.
  Refused when there is little movement, when another shift fits as well, when moving helps too little, or when two
  arms name different shifts for one clock.
* **Disagreement.** Boxes of two annotators are matched one to one inside groups that overlap (exactly up to 2 500
  cells, greedily beyond). Labels, places, objects only one has, and attribute values (12 frames or more).
* **Leakage.** Recording id, media hash, or the same movement. The backgrounds only line two pictures up (corner
  features; plain, mirrored, cropped, resized); what is compared is which places change in which frames, at all shifts
  and for every second and third frame. On a bare background the traces of movement are used to line up.
* **Masks, boxes, labels.** Exact integer geometry, outlines that pass through themselves in a corner included. Two
  pixels of tolerance at the edge, 20% on areas.

Detectors run in order; a later one can see what earlier ones found. Nothing is learned from data.

**Work is counted** (`detect/work.py`), not timed, so that a busy machine reports what an idle one does. Every look at the pictures
costs an estimated number of units: a decoded picture (as if nobody else used the cache; a video from its beginning when it
goes back), a scene, a crop, a correlation, a registration, boxes of two people compared. A layer may spend 12 million and 50 000 and 24 pictures
for each frame of its clip; the layers of a clip together three times that; a run 40 million and a quarter of what its clips could ask for. The most any layer of
the sets that existed spent is half of its share. When a share is used up, what is left is not looked at, a hole that was half looked at gives no finding, and the
report counts what was left out by kind. The estimates are coarse: a unit was about half a microsecond on the
machine they were made on, so a layer of a 120-frame clip of 480×270 may take some 15 s.

Other limits: 400 findings of a kind in a layer, 250 boxes of a frame compared with each other, 400 tracks compared for identity,
20 million pairs of polygon edges in a layer and 60 million in a clip, 20 000 corners of one polygon that lie on its edges, 40 corners in
one point, 3 000 pairs of clips compared by pictures. Points on one line are recognised before any pair is made. Frame numbers never
set the amount of work; loops go over the clip's frames. At most 64 media files are open at a time, whatever the number of clips.

## The first blind run, and what came of it

A set by another author (24 datasets, 158 faults, its own pictures, habits and file writers) was run once on the frozen
build: 116 of 158 faults, 56 false alarms, against 472 of 481 and 28 on the set of the same author. Both numbers stay
in the README and the result file is never edited. What the misses and alarms had in common:

| What was seen | General idea that followed |
|---|---|
| 53 of the 56 false alarms were gaps: tools behind posts and panels with edges | ask the scene, not a template; unknown is not a finding |
| gaps marked `outside` by CVAT were never looked at | a marker is a claim, the pictures may contradict it |
| missing labels only inside clips, only with two tracks | ends of clips, single tracks |
| jumps of four or five frames | a window in time, not in frames |
| clocks that drift by half a second and more were refused as "no match" | search lines, not only shifts |
| cropped, mirrored, thinned-out, brighter copies | line the pictures up first, compare movement at other strides |
| attribute names and values | compare them |
| labels on the frame after the last | off by one, fixed at its cause |

Nothing names a size, a seed or a dataset of that set. But the choice of what to look at came from reading its misses,
so the set is training data now.

**The price, measured on the set of this project:** fewer faults found than before (the README has both tables'
numbers), nearly all of the difference gaps and missing labels of tools that hardly move or lie under another box. The
old template found those and called covers tools as well. One rule cannot have both; this one prefers silence. The generator
was corrected where the new rules showed it to be wrong: an attribute is now a property of the tool and not of the
annotator, an annotator who leaves an object out stops for good, and a gap has another track labelled beside it.

**Truths that are disputed**, case by case:

* *Gaps written with `outside="1"`.* The file says "not in view", the picture says otherwise. Agreed with the author:
  a claim that is wrong is what this tool looks for. But one look is not enough: every looked-at frame must show the
  tool by the scene witness, and nothing else may speak for an absence. The three gaps of the set that are still
  missed are of this kind.
* *One recording id on disjoint stretches in two splits.* Agreed: the id is what splits are made by; *sure*.
* *A mirrored copy.* Agreed, when the movement says so.
* *Attribute names.* Agreed: a name outside the schema is drift.
* *Boxes with `"segmentation": []`.* Agreed: not a mask, not a fault.
* *Two frames without labels at the end of a clip.* Not agreed: people start and stop a frame or two late; reporting
  that would put two findings on most clips. Three frames or more are reported. One fault of the set stays missed.
* *Labels on tools that are 30–85% visible.* Agreed, not faults; the share between "seen" and "gone" is never one.

What stays missed there and why: a crop of a bare background (51% of the movement overlaps; two different recordings
reach 46% there, and the threshold stays where it separates them), a jump onto another tool, a tool that does not
stand out from what is behind it, a tool that comes out of a place no frame shows empty.

## The second blind run and the second audit

Another author, another 24 datasets, frozen code, one run: 227 of 237 and 4 false alarms. The official command stopped before it, on a
key the format allows and the reader refused; the run was made through a wrapper that drops the key, and both are kept beside the result. Nothing was tuned on this set. The
README lists every miss and every false alarm with its cause.

The second audit looked for what the first fixes had missed, and found that four of them fitted the examples they were made from:

| Finding | What was done as a class |
|---|---|
| a budget of pairs bounded polygons, but not their memory, nor holes, nor jumps, nor clocks | counted work for everything that looks at pictures; corners on edges and corners in a point are charged before they are collected |
| unreadable pictures were found, unreadable *files* were not | whatever cannot be opened is a *sure* finding, in the check and in the store; nothing is inferred from pictures that are not there |
| names of one format were understood in another | what a source calls its extras means something only when it goes back to the same format; the second label of an object has a key no file can contain |
| losses were listed where a writer had thought of them | every export is read again by our own reader and compared with the dataset; differences are counted, unreadable files refused |
| the best match at the edge of the search was a shift | it is looked whether something further out fits as well, and the track that fits best anywhere decides |
| visitors who press reload keep a demo full | an address holds at most ten of the forty copies |

A corrected numbering of categories now gives every label a number, and a whole one: before, two ids could have one name, and the
export said something else than the correction.

## The model layer

Rules decide. A model is asked only about findings the rules do not call *sure*, and only when a person runs
`trackcheck advise` with a key. It sees numbered lines of numbers, with names of clips, recordings and people
replaced; never a picture. It must cite a line with an exact quote, and code checks the quote. What is kept
is shown to the reviewer and orders the queue. It cannot close a finding or change a box. This layer was
built and tested with fakes; no real model was called, and every published number is rules only.

## People decide

A finding is accepted (with one of the proposals or as a known issue), corrected by hand, or rejected, always
with a reason. Nobody decides about their own work: not the annotator of the finding, not either side of a
disagreement, and nobody whose layer the correction would change; names differ by more than capital letters, or they
are one name. Two people on one finding: the second is told, nothing is overwritten. Decisions change nothing until a
steward publishes; reviewers cannot publish and stewards cannot decide.

**A decision is about data.** It is stored with a hash of the records the finding rests on (its tracks in and around its
frames; for a clock the kinematics and the labelled arms; for a leak both clips). When those change, by a new delivery
or by a correction next door, the decision no longer counts, the finding is open again and the old decision is listed
as "to be decided again". A rejection therefore hides exactly what was rejected. An accepted correction is stored with
a hash of the data it changes as well, and is not applied to other data.

**Several corrections in one version.** Every correction was made looking at the data as it was, so all of them refer
to it: records first, under the ids they had, then labels, then exchanged and joined ids, then clocks and splits. Two
that want different things of one box, track, clock or split are not merged; the later one is reported and stays
open. While a version is being made, a decision may be taken back; that is checked again inside the transaction.

Proposals are a straight line in time and, where pictures allow, sparse optical flow followed from both
sides, blended by time, with its forward-back error and how well it arrives. When those are bad it is
offered last and marked.

## Versions

A version is a canonical JSON object: a tree of hashes, its parent, and the operation that made it (import of
these files, one file added, these operations applied). Its name is its hash. It holds no date and no user,
so the same inputs give the same name anywhere; who and when is in the audit log. *Rebuild* computes every
ancestor again from the stored source files and compares every byte. Content goes into one code path only
(`Store._replay`), for publishing and for rebuilding.

Objects are written to a temporary name, synced and renamed; one SQLite transaction then makes the version
exist. Killing the process between the two, or inside the transaction, is a test: the decision survives, the
version does not exist, and publishing again gives the same id.

Exports are stored (not compressed) zips with sorted entries and a fixed date: a compressor may change its
output between releases. They hold the findings of the checks and nothing about later decisions, so the export of a
version never changes. Every export is read again before it is handed out and compared with the dataset: what differs is counted in
`LOSSES.txt` inside the zip, next to what the writers know they left out; what cannot be read again, or cannot be held at all (a label with a
line break, a character XML forbids), stops the export with a message and leaves the file that was there. Source ids, file names,
`score`, `iscrowd`, `z_order`, `group_id`, unknown CVAT attributes and MOT visibility are carried along unread and come
back in the format they came from.

## Logs and access

Real data of this kind is sensitive, so the tool behaves as if it were. A viewer role gets numbers and no
pictures, and the server does not send them. Every picture sent is a row in the access log. (In the public demo a
visitor looks at a template everybody shares; their own log starts with their own copy, at the first change.)

Decisions, versions and both logs are append-only by triggers, `INSERT OR REPLACE` included, and a head only moves to a
child of the version it is at. The logs are hash chains. The audit log holds a hash of every decision and version row,
so `trackcheck verify` compares the tables with it, reads every object a version refers to, the source files it was
made from included, and follows parents and head. Somebody who can write the file can switch triggers off; they are
found unless they also rewrite the chain. A key for the chain (`TRACKCHECK_LOG_KEY`, kept outside the store) stops a rewrite. It does not
show a chain that was cut off at its end, or a whole older copy put in place: a shorter chain is whole in itself. Only anchors of
both logs kept elsewhere show that (`verify` prints them, `--anchor` and `--access-anchor` compare). Users' tokens and open sessions are
compared with the logs too: a planted one is found, as long as the log itself is whole. Whoever has the files has the data; roles on
the command line keep the log honest, not the data safe.

## The console

No script at all (`script-src 'none'`), no inline style, nothing from another host. Pictures carry their
boxes as SVG drawn by the server, so a frame, its boxes and its proposal are one image a person can zoom.
Direction: *the light table*. White ground, graphite text, one accent (magenta), which always means "look
here". Confidence is shown as weight (three bars), not as another colour. Pictures lie on a slightly grey
table in both themes. The timeline with one lane per track is the recurring form.

## What the tests were tested with

`scripts/mutation_check.py` breaks one guarantee at a time. The first set had 83 of them; its first full run caught 74,
and the nine that survived got tests, or were found redundant, before the file was committed. An independent audit then
showed two things: ten of thirty mutations of its own survived, and the script counted any non-zero exit of pytest as
caught. Now every mutation names the test that must notice, only that test runs, and it counts only when pytest reports
*that test* as failed; a timeout, a broken import or a missing test is an error. The audit's mutations are among the
injected ones. The first run by this rule noticed 198 of 214: thirteen tests looked at the wrong thing and were made
sharper or exchanged, two mutations were replaced because a second check hid them, and one test that never ended was
given a bound it can miss in seconds. One mutation came later with a race the tests had found. The committed file is a
full run after all that; the one of 215 it reported as an error (the mutation itself did not parse) was mended and run
again alone.

After the second audit the set grew to 289: its 25 surviving mutations and 5 surviving reverts that mattered, and one or more
for every fix of this round. The full run caught 278. Of the 11 it did not, two tests were sharpened that a new, second guard had
made blind (a periodic clock, an export refused for another reason), and nine new tests had compared with constants that the
mutation itself changed, or allowed too much time; they were made exact and those 11 were run again with `--again` until all were
caught. The committed file is that state; no full run was made after the last sharpening. The live CVAT check added one
more (290): the warning about a track that changes shape type, run alone and caught.

Tests named after audit items (`tests/test_audit_*.py`) were run against the build that was audited as well: those for
faults failed there. The end-to-end check against the container found that stored objects, private to their owner, could
not be read by the container's user; unit tests could not have seen it. Picture operations run on one thread each: on
several, results and speed depended on what else the machine was doing.

## The demo

Synthetic pictures only. A visitor who looks shares the template; the first change gives them a private copy
of the small database (objects stay shared and read-only). A copy is made only after the form's token and the role are
checked, ten new ones from an address in ten minutes, ten held by one address, 24 MB of new data each. With all forty in use, somebody who did
nothing for ten minutes makes room; nobody at work is pushed out, the newcomer is asked to come back. A copy in use by a
request is closed when the request is over. At start only folders that carry the mark of a visit are deleted. Decoded
pictures are cached once for the process, within a number of bytes. Uploads, publications, rebuilds and exports take seconds of work; two
run at a time, the others are asked to come back, and what was started goes on when its visitor leaves. `/health` answers from the
event loop: it needs no thread, no lock and no database.

## Deliberately not done

No writing back to CVAT, no training, no automatic correction, no C++ fast path (the brief says it is not
required), no database server, no accounts beyond access tokens.
