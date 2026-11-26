# How to make a blind holdout for this project

You do not need to read any of the code, and it is better if you do not. Make datasets and a list of the
faults in them, in the formats below, then run one command.

## Layout

```
my-holdout/
  any-name-1/
    dataset/
      dataset.json
      ...files it names
    truth.json
  any-name-2/
    ...
```

## dataset.json

Unknown fields, wrong types and paths that leave the folder are refused.

```json
{
  "format": "trackcheck/dataset/1",
  "name": "any-name-1",
  "labels": {
    "gripper": {"attributes": {"state": ["open", "closed"]}},
    "hook": {"attributes": {}}
  },
  "clips": [
    {
      "id": "c01",
      "recording": "rec-1",
      "split": "train",
      "width": 480,
      "height": 270,
      "frames": "clips/c01/frames.csv",
      "media": "clips/c01/frames.zip",
      "kinematics": {"path": "clips/c01/kinematics.csv", "arms": {"A1": "gripper"}, "um_per_px": 120},
      "annotations": [
        {"format": "cvat", "path": "clips/c01/ann-a.xml", "annotator": "ann-a"},
        {"format": "coco", "path": "clips/c01/ann-b.json", "annotator": "ann-b"},
        {"format": "mot", "path": "clips/c01/ann-c.gt.txt", "labels": "clips/c01/ann-c.labels.txt", "annotator": "ann-c"}
      ]
    }
  ]
}
```

* `split` is `train`, `val` or `test`. `media` and `kinematics` may be left out.
* Names are letters, digits, dot, dash, underscore, at most 64 characters.
* Choose any picture size, number of frames, tools, backgrounds, movement. Nothing has to look like the
  generator of this project; it is better if it does not. No real people, please.

| File | Format |
|---|---|
| `frames.csv` | first line `frame,t_us`; then frame number and time in integer microseconds, both increasing |
| `media` | a zip of PNG or JPEG pictures whose names end in the frame number (`frame_000012.png`), or a video file whose k-th picture is the k-th row of `frames.csv` |
| `cvat` | "CVAT for video 1.1" XML: tracks of boxes, polygons or masks |
| `coco` | COCO detection/segmentation JSON with `track_id` on annotations and the frame number in `frame_index` or at the end of `file_name` |
| `mot` | `frame,id,left,top,width,height,not_ignored,class,visibility`, everything 1-based; `labels.txt` has one label per line |
| `kinematics.csv` | first line `t_us,arm,x_um,y_um,z_um`; integers; time increases for each arm |

## truth.json

```json
{
  "format": "trackcheck/truth/1",
  "faults": [
    {"kind": "track_gap", "clip": "c01", "annotator": "ann-a", "tracks": ["3"], "first": 40, "last": 43},
    {"kind": "leakage", "clip": "c01", "annotator": "", "tracks": [], "first": -1, "last": -1, "other": "c05"}
  ],
  "hard_negatives": [
    {"type": "occlusion", "clip": "c02", "first": 60, "last": 75, "tracks": ["1"]}
  ]
}
```

`tracks` are the ids in the annotation file. `note` is optional. Frames are the frame numbers of `frames.csv`.

| `kind` | One fault is | frames | tracks |
|---|---|---|---|
| `missing_frame` | frames lost, or without a picture, or labelled without existing; when the rest was renumbered, the two frames on either side of the loss | yes | empty, `annotator` empty |
| `missing_label` | frames in which every label was left out although tools are there | yes | any |
| `track_gap` | a hole in one track while its tool can be seen | the hole | one |
| `id_switch` | two tracks exchange identities (from `first` to `last`), or one goes on under a new id (`first` = `last` = the first frame of the new id) | yes | both |
| `teleport` | a box away from its tool for a few frames | yes | one |
| `duplicate` | one frame recorded twice in a track, or one object under two ids | yes | one or both |
| `box_outside` | a box beyond the picture by more than 2 px, inverted or empty | yes | one |
| `invalid_mask` | a polygon or run-length mask that is not one, or does not fit its box, its picture or its declared area | yes | one |
| `schema_drift` | a label, an attribute value or a category id that differs from the schema or from the other files | first and last frame of the track; `-1` for a whole file | one, or empty for a file |
| `clock_offset` | the kinematics clock is shifted or drifts against the video | `-1` | empty, `annotator` empty |
| `disagreement` | two annotators describe the same frames differently; `annotator` is the one later in the alphabet | yes | one |
| `leakage` | a clip shows the same recording as an earlier clip (by id) of another split; `clip` is the earlier one, `other` the later. One per later clip | `-1` | empty |

## Where an author asked, and the answer

The author of the first blind set ("blind-1") worked from this file alone and wrote down every place that left room.
This is how those places are to be read; none of it describes how the tool works.

1. **MOT numbers.** Everything in a MOT file is 1-based: file frame = frame number of `frames.csv` + 1, left and top =
   pixel + 1. Use MOT only where frame numbers start at 0 or write them + 1 all the same.
2. **What CVAT writes.** Either every frame (`keyframe="0"` for interpolated ones) or only some: only shapes that are
   written count, nothing is interpolated by the reader. A hole is either no shapes at all, or CVAT's one shape with
   `outside="1"` where it begins. Both are holes. An `outside` marker is a claim that the tool is not in view; if the
   pictures show it in plain view, the hole is a `track_gap` fault. If that is arguable in your set, say so in `note`.
3. **Frames that do not exist.** For rows missing from `frames.csv`, the fault is the missing rows, whether or not
   labels exist for them: one `missing_frame` with the missing numbers. Labels before the first or after the last row
   are a `missing_frame` fault of their own, with those numbers and the annotator named. When the rest was renumbered,
   the fault needs a time hole that a frame rate change cannot explain.
4. **COCO and MOT category ids** are whatever the file says. A fault is a file whose ids mean something else than in
   most other files of the dataset that use ids; at least two must agree against it.
5. **COCO without masks**: `"segmentation": []` is a plain box, not a broken mask.
6. **`missing_label`** is a stretch in which the annotator labelled *nothing*. It may lie inside, at the start or at
   the end of a clip. A stretch of one or two frames at the very start or end is an annotator's habit in the set of
   this project and is not reported by the tool; if your set counts it as a fault, it counts as missed.
7. **`track_gap` needs another track that is labelled throughout** the hole. Otherwise it is a `missing_label`.
8. **How much of the tool must be seen.** A hole is a fault when the tool is at least about 85% visible in all of it,
   and no fault when it is less than about 60% visible somewhere. Leave the range between out of your set.
9. **`id_switch`.** An exchange runs from `first` to `last`; when it is never exchanged back, `last` is the last frame
   both are labelled. A tool that leaves and returns under a new id is not a fault.
10. **`schema_drift`** is a label, an attribute *name*, an attribute *value* or a category id.
11. **`disagreement`.** `annotator` is the later one in the alphabet. For another class, or an object only one of them
    drew, the frames are the first and last frame of that annotator's track; an object only the earlier one drew has
    no track to name, so leave `tracks` empty or leave it out. A different attribute value counts from 12 frames on.
12. **`leakage`.** The same recording id in two splits is a leak even when the two clips share no frame: the id is
    what a split is made by. The same pictures are a leak under any id, also cropped, resized, mirrored, brighter,
    cut or thinned out. Two recordings of one bench are not, nor are two clips of one recording in one split.
13. **Kinematics.** x to the right and y down as in the picture, any offset, any point of the tool that moves with it.
    An arm's label should be unique in its clip. A few milliseconds of lag are not a fault; 50 ms are.
14. **Two faults of one kind on one track** should be at least six frames apart, so that the tolerance of two frames
    cannot join them.
15. **Names** are compared without regard to capital letters: two annotators `pat` and `Pat` of one clip are refused.

A finding matches a fault when the kind, the clip, the annotator and (when both name some) a track agree and
the frames overlap with two frames of tolerance. An identity switch must also start within ten frames.
One finding can find one fault. Findings that match nothing are false alarms.

`hard_negatives` are situations that are not faults. Known types are counted in a table of their own:
`occlusion`, `leave_and_return`, `fast_real_motion`, `variable_frame_rate`, `similar_side_by_side`,
`tool_exchange`, `still_motion`, `periodic_motion`, `same_bench`. Other names are counted as cases only.

## Score it

```bash
python -m trackcheck.evals --folder my-holdout --out evals/results/holdout.json
```

It prints recall and precision per kind with counts; the file adds Wilson intervals, the missed faults, the
false alarms, the hard negatives and the naive baseline on the same data. A dataset that cannot be read is
listed under `refused` and all its faults count as missed. No model is called.

Please do not tell the author which faults are where before the first run, and run it once. Keep that result file and
its hash: a set is blind only until somebody has looked at its misses.

## blind-1, and what is kept of it

[`blind-1/`](blind-1/) holds the result of the first run (`first_run.json`, never edited; a test pins its hash), the
hash of every file of the set (`files.sha256`; the set itself is 217 MB and is not in this repository) and the result
on the same files after the rules were changed (`after_fixes.json`). The second number is **not a blind result**: the
misses and false alarms of the first run were read, and the rules were rewritten because of them. To score the set
again, with a check that it is the same one:

```bash
python -m trackcheck.evals --folder path/to/holdout --manifest evals/blind-1/files.sha256 --note "..." --out result.json
```
