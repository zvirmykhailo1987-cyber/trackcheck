# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Break the code on purpose and check that the tests notice. Writes docs/mutation-results.json.

Coverage says a line ran. This says a test fails when the line is wrong. Each mutation removes one guarantee
from a temporary copy of the project and names the test that has to notice. Only that test runs. It counts as
caught when **that test fails**: pytest must report it as failed (exit code 1, the test's name among the failures).
A broken import, a test that is not found, a timeout or a crash of pytest is reported as "error", never as caught.
Every named test must pass on the unmodified copy first. A mutation its test does not notice is reported as
"survived": the fix is a better test, never deleting the mutation.

    python scripts/mutation_check.py [--jobs 3]   # all mutations
    python scripts/mutation_check.py --check      # only verify that every mutation still applies to the code
    python scripts/mutation_check.py --only text  # mutations whose name contains the text, nothing written
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

ROOT = Path(__file__).resolve().parent.parent
SKIP = {".venv", ".git", "__pycache__", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".hypothesis", "docs", ".coverage", "var", "screens"}
TIMEOUT_S = 300
RULE = "caught means: the named test, run alone, is reported as failed"
S = "src/trackcheck/"
D = S + "detect/"

# name, file, old, new, the test that must fail
M = [
    ("Canonical data may hold a float", S + "model.py", "isinstance(v, int | str):", "isinstance(v, int | str | float):", "model::test_canonical_json_is_one_way_and_refuses_floats"),
    ("Identifiers forget where one part ends", S + "model.py", "h.update(len(raw).to_bytes(4, \"big\") + raw)", "h.update(raw)", "model::test_short_id_does_not_confuse_parts"),
    ("Coordinates are cut instead of rounded", S + "model.py", "rounding=ROUND_HALF_EVEN", "rounding=\"ROUND_DOWN\"", "model::test_to_units_rounds_half_to_even_and_never_drifts"),
    ("The order of records in a file changes the version", S + "model.py", "sorted(t.shapes, key=_order)", "list(t.shapes)", "dataset::test_order_of_records_in_a_file_does_not_matter"),
    ("A moved box keeps its old mask", S + "model.py", "return replace(s, box=box, polys=(), rle=None, area=None, note=\"\", keyframe=True)", "return replace(s, box=box)", "edits::test_set_box_replaces_or_adds_and_drops_the_mask"),
    ("Frame times accumulate rounding", S + "formats/tables.py", "start_us + (2 * i * den * 1_000_000 + num) // (2 * num)", "start_us + i * ((den * 1_000_000) // num)", "model::test_frame_times_never_accumulate_error"),
    ("Time may stand still in the frame table", S + "formats/tables.py", "elif out and t <= out[-1][1]:", "elif out and t < out[-1][1]:", "formats::test_frame_table_refuses"),
    ("MOT boxes are read as 0-based", S + "formats/mot.py", "left, top = x - UNIT, y - UNIT", "left, top = x, y", "formats::test_mot_round_trip"),
    ("MOT frames are read as 0-based", S + "formats/mot.py", "Shape(frame - 1, box", "Shape(frame, box", "formats::test_mot_round_trip"),
    ("Tracker results pass as ground truth", S + "formats/mot.py", "elif not 1 <= cls <= len(labels):", "elif cls > len(labels):", "formats::test_mot_says_what_is_wrong_and_where"),
    ("XML entities are expanded", S + "formats/cvat_xml.py", "ET.fromstring(data, forbid_dtd=True)", "__import__('xml.etree.ElementTree').etree.ElementTree.fromstring(data)", "formats::test_cvat_refuses_hostile_or_foreign_xml"),
    ("Unknown CVAT shapes are dropped silently", S + "formats/cvat_xml.py", "bad.add(f\"{place}: shape type <{str(sh.tag)[:30]}> is not supported\")\n", "pass\n", "formats::test_cvat_refuses"),
    ("Rotated boxes are read as upright", S + "formats/cvat_xml.py", "and to_units(el.get(\"rotation\")) != 0:", "and False:", "formats::test_cvat_refuses"),
    ("COCO references are not checked", S + "formats/coco.py", "if a[\"image_id\"] not in frames:", "if False:", "formats::test_coco_refuses"),
    ("Packed masks lose their sign", S + "formats/rle.py", "x |= -1 << shift", "pass", "rle::test_packed_counts_round_trip"),
    ("Masks are read row by row everywhere", S + "formats/rle.py", "flat.reshape((rle.w, rle.h)).T if rle.order == \"col\" else flat", "flat.reshape((rle.h, rle.w)) if rle.order == \"col\" else flat", "rle::test_masks_round_trip"),
    ("A manifest may name files outside its folder", S + "dataset.py", "if p.is_absolute() or \"..\" in p.parts or str(p) == \".\":", "if False:", "dataset::test_the_manifest_is_strict"),
    ("Unknown manifest fields are ignored", S + "dataset.py", "for k in sorted(extra):", "for k in []:", "dataset::test_the_manifest_is_strict"),
    ("An image bomb is unpacked", S + "media.py", "if info.file_size > MAX_IMAGE:", "if False:", "dataset::test_a_small_file_that_unpacks_into_a_huge_one_is_refused"),
    ("A video is never rewound", S + "media.py", "        if i < self._next or self._cap is None:\n", "        if self._cap is None:\n", "dataset::test_video_frames_are_read_in_order_and_backwards"),
    ("A late frame rate change is a lost frame", D + "sync.py", "near <= 1.5 * min(mb, ma)", "True", "detect::test_one_long_interval_between_two_frame_rates_is_left_open"),
    ("Pictures are not compared with the frame table", D + "sync.py", "have = set(frames.numbers())", "have = set(numbers)", "detect::test_row_without_a_picture_and_labels_beyond_the_clip"),
    ("A small clock difference is reported", D + "sync.py", "MIN_LAG_US = 50_000", "MIN_LAG_US = 0", "detect::test_a_frame_of_difference_is_left_alone_even_when_it_could_be_measured"),
    ("Gaps are filled by frame number, not by time", D + "context.py", "return lerp_box(a.box, b.box, tf - ta, tb - ta)", "return lerp_box(a.box, b.box, frame - a.frame, b.frame - a.frame)", "detect::test_context_interpolates_in_time_not_in_frame_numbers"),
    ("Rounding at the edge is a fault", D + "content.py", "EDGE_TOLERANCE = 2 * UNIT", "EDGE_TOLERANCE = 0", "detect::test_rounding_at_the_edge_is_not_a_fault"),
    ("The size of a mask is not checked", D + "content.py", "if s.rle.order == \"col\" and (s.rle.h, s.rle.w) != (clip.height, clip.width):", "if False:", "detect::test_masks"),
    ("The declared mask area is not checked", D + "content.py", "if abs(declared - real) > max(10, real * AREA_TOLERANCE // 100):", "if False:", "detect::test_masks"),
    ("A minority decides what a category id means", D + "content.py", "            if name != top and n > (rest[0][1] if rest else 0):", "            if name != top and n >= 1:", "detect::test_category_ids_that_change_meaning"),
    ("Assignment ignores the potentials (greedy)", D + "assign.py", "cur = cost[i0 - 1][j - 1] - u[i0] - v[j]", "cur = cost[i0 - 1][j - 1]", "model::test_assignment_is_optimal"),
    ("One bad operation does not stop the others", S + "edits.py", "        APPLY[op[\"op\"]](out, op)\n", "        try:\n            APPLY[op[\"op\"]](out, op)\n        except OpError:\n            pass\n", "edits::test_operations_that_do_not_fit"),
    ("A correction changes the version it starts from", S + "edits.py", "out = ds.copy()", "out = ds", "edits::test_set_box_replaces_or_adds_and_drops_the_mask"),
    ("A box may be set outside the picture", S + "edits.py", "if box.clipped(clip.width, clip.height) != box:", "if False:", "edits::test_operations_that_do_not_fit"),
    ("Moving a clip leaves its recording behind", S + "edits.py", "if other.recording == c.recording:", "if k == op[\"clip\"]:", "edits::test_shift_adds_up_and_moving_a_clip_moves_its_recording"),
    ("Objects are not checked when read", S + "store.py", "        if sha(data) != h:\n            raise StoreError(f\"object {h[:12]} is damaged", "        if False:\n            raise StoreError(f\"object {h[:12]} is damaged", "store::test_objects_are_named_by_content_and_checked_when_read"),
    ("A deleted log row is not noticed", S + "store.py", "if r[\"seq\"] != want:", "if False:", "store::test_logs_cannot_be_changed_and_a_forged_row_is_found"),
    ("Log rows can be changed", S + "store.py", "for _table in (\"decisions\", \"published\", \"audit\", \"access\", \"versions\"):", "for _table in (\"decisions\",):", "store::test_logs_cannot_be_changed_and_a_forged_row_is_found"),
    ("A viewer may decide", S + "store.py", "        if not can(role, \"decide\"):", "        if False:", "store::test_a_decision_needs_role_reason_and_current_version"),
    ("A reviewer may publish", S + "store.py", "        if not can(role, \"publish\"):", "        if False:", "store::test_publish_fixes_findings_and_keeps_rejections"),
    ("A decision needs no reason", S + "store.py", "if not 3 <= len(reason) <= MAX_REASON:", "if False:", "store::test_a_decision_needs_role_reason_and_current_version"),
    ("The second of two decisions wins silently", S + "store.py", "if (last[\"seq\"] if last else 0) != seen:", "if False:", "store::test_two_people_at_once_the_second_is_told"),
    ("A fix may touch any clip", S + "store.py", "if o[\"clip\"] != f.clip and not (f.kind == \"leakage\" and o[\"clip\"] == f.key):", "if False:", "store::test_a_fix_may_only_touch_the_clip_of_its_finding"),
    ("A published decision can be undone", S + "store.py", "if db.execute(\"SELECT 1 FROM published WHERE decision=?\", (last[\"seq\"],)).fetchone():", "if False:", "store::test_a_fix_that_did_not_help_comes_back"),
    ("Publishing from an old page overwrites a newer version", S + "store.py", "            if (head[\"version\"] if head else None) != (parent.id if parent else None):", "            if False:", "store::test_two_stewards_publish_at_the_same_moment"),
    ("Rebuild always says the same", S + "store.py", "\"same\": made == ver.id and not wrong", "\"same\": True", "store::test_rebuild_notices_a_version_that_is_not_what_its_operation_gives"),
    ("Access tokens are stored readable", S + "store.py", "            kept = sha(token.encode())\n", "            kept = token\n", "store::test_users_tokens_and_sessions"),
    ("A disabled user stays signed in", S + "store.py", "WHERE s.token=? AND s.expires>=? AND u.active=1", "WHERE s.token=? AND s.expires>=?", "store::test_a_user_switched_off_by_hand_has_no_session"),
    ("A session never ends", S + "store.py", "WHERE s.token=? AND s.expires>=? AND", "WHERE s.token=? AND ?>0 AND", "store::test_users_tokens_and_sessions"),
    ("Exports carry the time of day", S + "export.py", "info = zipfile.ZipInfo(path, date_time=(1980, 1, 1, 0, 0, 0))", "import time\n            info = zipfile.ZipInfo(path, date_time=(1980, 1, 1, 0, 0, __import__('itertools').count and (time.time_ns() // 1000) % 59))", "store::test_export_is_byte_identical_complete_and_reads_back"),
    ("The export forgets the accepted clock shift", S + "export.py", "Sample(s.t_us + shift, s.arm", "Sample(s.t_us, s.arm", "store::test_export_writes_an_accepted_clock_shift_into_the_times"),
    ("The model sees names", S + "advice.py", "            e = e.replace(word, \"X\")\n", "            pass\n", "assist::test_the_model_sees_no_names"),
    ("A model answer needs no true quote", S + "advice.py", "and q.strip() in lines[n - 1]:", "and True:", "assist::test_answers_without_a_true_quote_are_dropped"),
    ("The spend cap is not kept", S + "advice.py", "if run.usd >= max_usd:", "if False:", "assist::test_money_and_failures_stop_the_run"),
    ("An unreliable optical flow is offered first", S + "assist.py", "out.insert(0 if flow.good else len(out), flow)", "out.insert(0, flow)", "assist::test_a_flow_that_does_not_arrive_is_offered_last_and_marked"),
    ("The CVAT token is sent without encryption", S + "cvat_client.py", "if parts.scheme == \"http\" and not local:", "if False:", "cvat_client::test_addresses_that_would_leak_the_token"),
    ("Pictures go to every role", S + "web.py", "        a = actor(request, \"pixels\")\n", "        a = actor(request)\n", "web::test_each_role_gets_what_it_may"),
    ("Pictures are not logged", S + "web.py", "        saw(a, \"frame\", f\"{cid}/{n}\")\n", "", "web::test_every_picture_is_logged_with_who_and_which"),
    ("Uploads have no limit when the length is not declared", S + "web.py", "            if total > self.limit:\n", "            if False:\n", "web::test_bodies_over_the_limit_are_refused_declared_or_not"),
    ("Pages may run scripts", S + "web.py", "script-src 'none'", "script-src 'self'", "web::test_every_page_has_the_headers_and_no_script"),
    ("Only one finding can find a fault, however many it names", S + "evals.py", "                taken.add(hit)\n", "                pass\n", "synth_evals::test_detectors_find_most_and_beat_the_naive_script"),
    ("A dataset that is refused is left out of the score", S + "evals.py", "                ours.truth[t.kind] += 1\n                naive", "                naive", "synth_evals::test_an_outside_folder_is_scored"),
    ("A polygon may cross itself", S + "formats/rle.py", "    return f\"polygon edges {pair[0]} and {pair[1]} cross\" if pair is not None else flat\n", "    return flat\n", "audit_formats::test_m3_an_outline_that_goes_through_itself_in_a_corner"),
    ("An outline may pass through itself in a corner", S + "formats/rle.py", "    return _through_corner(pts, np.concatenate(on_edge).tolist() if on_edge else [], budget)\n", "    return None\n", "audit_formats::test_m3_an_outline_that_goes_through_itself_in_a_corner"),
    ("A corner on an edge is not looked at", S + "formats/rle.py", "            on_edge.append(np.stack([e[inside], v[inside]], axis=1))\n", "", "audit_formats::test_m3_an_outline_that_goes_through_itself_in_a_corner"),
    ("The box of a mask ignores runs over several columns", S + "formats/rle.py", "    lo = 0 if over else int(p0.min())\n", "    lo = int(p0.min())\n", "audit_formats::test_bounds_of_a_mask_come_out_of_its_runs"),
    ("A mask of another size is decoded first", D + "content.py", "        if s.rle.order == \"col\" and (s.rle.h, s.rle.w) != (clip.height, clip.width):\n            return f\"the mask is {s.rle.w}x{s.rle.h}, the picture is {clip.width}x{clip.height}\"\n        if why := masks.problem(s.rle):\n            return why\n", "        if why := masks.problem(s.rle):\n            return why\n        masks.to_array(s.rle)\n        if s.rle.order == \"col\" and (s.rle.h, s.rle.w) != (clip.height, clip.width):\n            return f\"the mask is {s.rle.w}x{s.rle.h}, the picture is {clip.width}x{clip.height}\"\n", "audit_formats::test_h7_masks_far_larger_than_the_picture_are_not_decoded"),
    ("Polygons are checked without a budget", D + "content.py", "                    why = mask_problem(s, clip, budget)\n", "                    why = mask_problem(s, clip)\n", "audit_formats::test_h7_large_polygons_are_checked_within_a_budget"),
    ("Findings of one kind are listed without end", D + "context.py", "            if counts[key] <= MAX_PER_CHECK:", "            if True:", "audit_formats::test_h7_one_kind_of_finding_is_listed_only_so_often"),
    ("Hundreds of boxes are compared with each other", D + "context.py", "        if most > MAX_PER_FRAME:", "        if False:", "audit_formats::test_h7_hundreds_of_boxes_by_two_annotators_in_one_frame"),
    ("Frame numbers have no limit", S + "formats/__init__.py", "MAX_FRAME = 10_000_000", "MAX_FRAME = 10**15", "audit_formats::test_c1_frame_numbers_beyond_any_clip_are_refused"),
    ("The frames of a hole are counted, not looked up", D + "context.py", "        return n[bisect_right(n, a) : bisect_left(n, b)]", "        have = set(n)\n        return [f for f in range(a + 1, b) if f in have]", "audit_formats::test_c1_the_time_of_the_checks_does_not_depend_on_frame_numbers"),
    ("The timeline links to every fifth frame number", S + "views.py", "    hop = max(5, -(-(hi - lo) // 300))", "    hop = 5", "audit_formats::test_m13_the_timeline_of_a_clip_with_far_frames_stays_small"),
    ("Numbers may be written in any way Python reads", S + "model.py", "    if not NUMBER.fullmatch(raw):", "    if False:", "audit_formats::test_h5_m3_only_ordinary_numbers_are_numbers"),
    ("A JSON key may be there twice", S + "model.py", "            if k in out:\n                raise ValueError", "            if False:\n                raise ValueError", "audit_formats::test_h5_m3_json_is_read_strictly"),
    ("NaN is a number in JSON", S + "model.py", "parse_constant=constant)", ")", "audit_formats::test_h5_m3_json_is_read_strictly"),
    ("A lone surrogate passes the reader", S + "model.py", "        json.dumps(doc, ensure_ascii=False).encode(\"utf-8\")  # a lone surrogate cannot be written back\n", "", "audit_formats::test_h5_m3_json_is_read_strictly"),
    ("A frame number is the last nine digits", S + "formats/coco.py", "(?<![0-9])([0-9]{1,9})", "([0-9]{1,9})", "audit_formats::test_m3_a_frame_number_is_the_whole_number"),
    ("A picture number is the last nine digits", S + "media.py", "            if len(m.group(1)) > 9 or not info.filename.isprintable():", "            if False:", "audit_formats::test_m3_a_picture_whose_number_is_too_long_is_refused"),
    ("A name may end with a line break", S + "dataset.py", "ID = re.compile(r\"[A-Za-z0-9][A-Za-z0-9._-]{0,63}\\Z\")", "ID = re.compile(r\"[A-Za-z0-9][A-Za-z0-9._-]{0,63}$\")", "audit_formats::test_h5_annotation_entries_of_wrong_types"),
    ("Pat and pat are two people in a manifest", S + "dataset.py", "            elif a[\"annotator\"].lower() in who:", "            elif a[\"annotator\"] in who:", "audit_formats::test_h5_annotation_entries_of_wrong_types"),
    ("COCO ids 1 and '1' become one object", S + "formats/coco.py", "            if typed.setdefault(src_id, type(tid)) is not type(tid):", "            if False:", "audit_formats::test_m2_ids_that_only_look_alike_stay_apart"),
    ("Two COCO annotations may have one id", S + "formats/coco.py", "        if a[\"id\"] in ann_ids:", "        if False:", "audit_formats::test_m2_ids_that_only_look_alike_stay_apart"),
    ("COCO category ids are renumbered on export", S + "formats/coco.py", "    cat = {n: int(i) for i, n in layer.categories.items() if i.lstrip(\"-\").isdigit()}", "    cat: dict[str, int] = {}", "audit_formats::test_m2_coco_goes_round_with_everything_it_said"),
    ("COCO image ids are renumbered on export", S + "formats/coco.py", "    image_ids = {f: i for f, (i, _) in layer.images.items()} or {f: f + 1 for f in known}", "    image_ids = {f: f + 1 for f in known}", "audit_formats::test_m2_coco_goes_round_with_everything_it_said"),
    ("COCO score and crowd flag are dropped", S + "formats/coco.py", "                    kept.append((k, json.dumps(a[k])))\n", "", "audit_formats::test_m2_coco_goes_round_with_everything_it_said"),
    ("COCO attribute types are lost", S + "formats/coco.py", "json.loads(v) if f\"json:{k}\" in kept else v for k, v", "v for k, v", "audit_formats::test_m2_coco_goes_round_with_everything_it_said"),
    ("COCO area is not exported", S + "formats/coco.py", "_out(s.area) if s.area is not None else float", "float", "audit_formats::test_m2_coco_goes_round_with_everything_it_said"),
    ("A label beyond the clip is left out of a COCO export", S + "formats/coco.py", "    known = sorted({*frames, *layer.images, *labelled})", "    known = sorted({*frames, *layer.images})", "audit_formats::test_m2_a_label_of_a_frame_the_clip_does_not_have_is_exported_too"),
    ("Different ids get one number on export", S + "formats/__init__.py", "            while free in taken:\n                free += 1\n", "            free = 1\n", "audit_formats::test_m2_ids_that_only_look_alike_stay_apart"),
    ("An attribute can write a MOT row", S + "formats/mot.py", "            if not NUMBER.fullmatch(vis) or", "            if False and", "audit_formats::test_m2_an_attribute_called_visibility_cannot_write_rows"),
    ("A line break in a label reaches labels.txt", S + "formats/mot.py", "        if bad_text(n) or n != n.strip():", "        if False:", "audit_formats::test_m2_a_label_labels_txt_cannot_hold_is_not_written"),
    ("XML is written with characters it cannot hold", S + "formats/cvat_xml.py", "            raise Unwritable(f\"the text {v[:40]!r} has a character XML cannot hold\")", "            pass", "audit_formats::test_m2_a_label_labels_txt_cannot_hold_is_not_written"),
    ("Only the first polygon of an object is written to CVAT", S + "formats/cvat_xml.py", "    if rle is None and s.polys and (len(s.polys) > 1 or broken):", "    if rle is None and s.polys and broken:", "audit_formats::test_m2_polygons_one_format_has_no_word_for"),
    ("What CVAT says besides is dropped", S + "formats/cvat_xml.py", "                    tail += f\" {k}={_quoted(v)}\"\n", "                    pass\n", "audit_formats::test_m3_what_a_cvat_file_says_besides_is_kept_and_mentioned"),
    ("COCO masks are dropped in a CVAT export", S + "formats/cvat_xml.py", "        rle = cropped(rle)\n", "        rle = None\n", "audit_formats::test_m2_masks_go_from_one_format_to_the_other_pixel_by_pixel"),
    ("Losses are not listed in the export", S + "export.py", "            if losses is not None and lost:", "            if False:", "audit_store::test_m2_what_a_format_cannot_hold_is_listed_in_the_export"),
    ("The export shows decisions made after the version", S + "export.py", "Counter((f.kind, f.confidence) for f in store.findings(v.id))", "Counter((f.kind, store.state(store.current().get(f.id))) for f in store.findings(v.id))", "audit_store::test_m1_the_export_of_a_version_never_changes"),
    ("Media left out of SHA256SUMS", S + "export.py", "for p, d in files.items()} | media", "for p, d in files.items()}", "store::test_export_is_byte_identical_complete_and_reads_back"),
    ("Pictures of another size are decoded", S + "media.py", "            if self.size is not None and picture_size(data) != self.size:", "            if False:", "audit_formats::test_h4_a_truncated_picture_and_one_of_another_size"),
    ("Unreadable pictures are not reported", D + "sync.py", "runs(thumbs.bad if thumbs is not None else [])", "runs([])", "audit_formats::test_h4_every_picture_is_decoded_once"),
    ("A damaged zip entry stops everything", S + "media.py", "    zlib.error,\n    lzma.LZMAError,\n)", "    lzma.LZMAError,\n)", "audit_formats::test_h4_compressed_data_that_is_damaged"),
    ("An encrypted zip is not recognised", S + "media.py", "            if info.flag_bits & 1:", "            if False:", "audit_formats::test_h5_an_encrypted_zip_is_said_to_be_one"),
    ("The picture cache has no end", S + "media.py", "            while self.used > self.limit and self.rows:", "            while False:", "dataset::test_the_picture_cache_stays_within_its_bytes"),
    ("Labels one frame beyond the clip are not reported", D + "sync.py", "if not numbers[0] < f < numbers[-1]", "if f > numbers[-1] + 1 or f < numbers[0]", "audit_store::test_c5_labels_beyond_the_last_frame_are_reported"),
    ("A label inside a hole of the numbers is reported twice", D + "sync.py", "for f in stray if not numbers[0] < f < numbers[-1]", "for f in stray", "audit_store::test_c5_a_label_inside_a_hole_of_the_frame_numbers_is_one_finding"),
    ("A periodic movement is trusted", D + "sync.py", "if not drift and (c.peak < MIN_PEAK or c.second > c.peak - MARGIN):", "if not drift and c.peak < MIN_PEAK:", "detect::test_still_and_periodic_movement_cannot_be_compared"),
    ("A drifting clock gets a shift", D + "sync.py", "        drift = drifts(c)\n", "        drift = False\n", "witness::test_a_clock_that_runs_faster_is_a_drift_and_gets_no_shift"),
    ("Every clock drifts", D + "sync.py", "    return c.line >= max(MIN_PEAK, c.peak + DRIFT_GAIN) and abs", "    return c.line >= MIN_PEAK or abs", "witness::test_a_clock_that_is_off_by_a_constant_gets_a_shift"),
    ("The clock shift points the wrong way", D + "sync.py", "\"us\": -c.lag}", "\"us\": c.lag}", "witness::test_a_clock_that_is_off_by_a_constant_gets_a_shift"),
    ("An accepted clock shift is forgotten", D + "sync.py", "Sample(s.t_us + shift, s.arm", "Sample(s.t_us, s.arm", "detect::test_an_accepted_shift_is_applied_before_the_check"),
    ("Arms that disagree still accuse the clock", D + "sync.py", "if not drift and any(abs(x.lag - c.lag) > ARMS_APART_US for x in clear):", "if False:", "witness::test_arms_that_disagree_about_one_clock_accuse_nobody"),
    ("A recording of weeks fills the memory", D + "sync.py", "if t[-1] - t[0] < 4e9 else", "if True else", "witness::test_a_recording_of_weeks_does_not_fill_the_memory"),
    ("Every hole is a gap, the pictures are not asked", D + "holes.py", "    if seen == len(known):\n", "    if True:\n", "witness::test_a_cover_that_comes_and_goes_explains_a_hole"),
    ("A hole the pictures cannot judge is a gap", D + "holes.py", "    if not known or len(known) * 2 < len(looks):\n", "    if False:\n", "witness::test_a_tool_that_stays_is_judged_by_what_changed"),
    ("An outside marker says nothing", D + "holes.py", "    if said and (hidden or left or other):", "    if False:", "witness::test_a_hole_the_file_marks_is_only_contradicted_by_plain_pictures"),
    ("A cover in the picture counts as the tool", D + "presence.py", "SEEN = 0.62", "SEEN = -1.0", "witness::test_a_cover_that_comes_and_goes_explains_a_hole"),
    ("The scene is taken from frames that show a tool there", D + "presence.py", "        return any(intersection(place, b) > 0 for _, b in there)\n", "        return False\n", "witness::test_a_place_where_another_tool_lay_is_not_the_empty_scene"),
    ("Another tool in the place counts as this one", D + "presence.py", "            if other != t.id and intersection(b, box) * 10 > 3 * box.area:", "            if False:", "witness::test_the_witness_says_when_it_cannot_know"),
    ("The second witness trusts a tool that never moves", D + "centred.py", "SPREAD = 0.35", "SPREAD = -1.0", "witness::test_the_second_witness_follows_the_box_not_the_table"),
    ("The second witness keeps the table", D + "centred.py", "        mask = steady & (np.mean(beside, axis=0) < 0.4)", "        mask = steady", "witness::test_the_second_witness_follows_the_box_not_the_table"),
    ("Camera movement is not evened out", D + "pixels.py", "        if a == b or self.sway() < STILL:", "        if True:", "witness::test_a_camera_that_shakes_and_light_that_changes"),
    ("Labelled tools move the scene", D + "pixels.py", "        self.tools = tools or (lambda _n: [])", "        self.tools = lambda _n: []", "witness::test_a_fixed_camera_is_not_said_to_move"),
    ("A few late frames are missing labels", D + "holes.py", "HEAD_MIN = 3", "HEAD_MIN = 1", "witness::test_labels_that_start_late_or_end_early"),
    ("The end of a clip is not looked at", D + "holes.py", "        if (head or tail) and not HEAD_MIN <= len(span) <= HEAD:", "        if head or tail:", "witness::test_labels_that_start_late_or_end_early"),
    ("A long absence is a gap", D + "holes.py", "                if times.get(q.frame, 0) - times.get(p.frame, 0) > MAX_GAP_US:\n                    continue\n", "", "witness::test_a_long_absence_is_a_new_appearance"),
    ("A bend is only looked for on the straight line", D + "holes.py", "if bend is not None and share is not None", "if False and share is not None", "witness::test_a_short_hole_on_a_bend_is_seen_where_the_movement_leads"),
    ("A jump the pictures show is left alone", D + "jumps.py", "            if at_box and at_box >= at_line:", "            if at_line and at_line >= at_box:", "witness::test_a_box_that_is_away_for_up_to_eight_frames"),
    ("Only a frame or two can be a jump", D + "jumps.py", "MAX_AWAY_US = 450_000", "MAX_AWAY_US = 60_000", "witness::test_a_box_that_is_away_for_up_to_eight_frames"),
    ("Crossing tools exchange ids whatever the pictures say", D + "identity.py", "        if verdict == \"no\":\n            continue\n", "", "detect::test_two_tools_that_really_change_places_keep_their_identities"),
    ("Colours at a crossing are not compared", D + "identity.py", "if swap * 10 < keep * 7 and keep - swap > 60 and apart > 50:", "if False:", "detect::test_switch_at_a_crossing_is_seen_in_the_colours"),
    ("Every crossing is an exchange", D + "identity.py", "if swap * 10 < keep * 7 and keep - swap > 60 and apart > 50:", "if True:", "detect::test_crossing_paths_without_a_switch_are_left_alone"),
    ("A tool in another's place is the same tool", D + "identity.py", "if score is not None and score < PRESENT:", "if False:", "detect::test_another_tool_taking_the_place_is_not_a_switch"),
    ("Tools side by side are duplicates", D + "identity.py", "DUPLICATE_IOU = 0.85", "DUPLICATE_IOU = 0.2", "detect::test_one_object_under_two_ids_and_two_objects_side_by_side"),
    ("A habit about hidden tools is a disagreement", D + "pairs.py", "({\"label\"}, {\"place\", \"only_a\", \"only_b\"}, *", "({\"label\"}, {\"place\", \"only_a\", \"only_b\", \"hidden_a\"}, *", "detect::test_hidden_boxes_one_keeps_and_the_other_drops_are_a_habit"),
    ("A gap is reported again as a disagreement", D + "pairs.py", "if kind in (\"only_a\", \"only_b\"):", "if False:", "detect::test_a_hole_that_is_already_a_gap_is_not_a_disagreement_too"),
    ("Values of attributes are not compared", D + "pairs.py", "                if va[k] != vb[k]:", "                if False:", "witness::test_two_values_of_one_attribute_are_a_disagreement"),
    ("A value typed a little later is a disagreement", D + "pairs.py", "MIN_ATTR_RUN = 12", "MIN_ATTR_RUN = 2", "witness::test_two_values_of_one_attribute_are_a_disagreement"),
    ("Attribute names are not compared with the schema", D + "content.py", "                    if k not in allowed:\n", "                    if False:\n", "witness::test_an_attribute_the_schema_does_not_know"),
    ("The same room is a leak", D + "leaks.py", "SAME = 0.55", "SAME = 0.0", "witness::test_two_recordings_of_one_bench_are_not_a_copy"),
    ("A leak is only seen without a time shift", D + "leaks.py", "            for shift in range(-(len(x) - 1), len(y)):", "            for shift in (0,):", "witness::test_a_copy_is_recognised_by_its_movement"),
    ("A thinned-out copy is not a leak", D + "leaks.py", "STRIDES = ((1, 1), (1, 2), (2, 1), (1, 3), (3, 1))", "STRIDES = ((1, 1),)", "witness::test_a_copy_is_recognised_by_its_movement"),
    ("A mirrored copy is not a leak", D + "leaks.py", "    for name, flip in ((\"\", False), (\"mirrored\", True)):", "    for name, flip in ((\"\", False),):", "witness::test_a_copy_is_recognised_by_its_movement"),
    ("Two names of one file are two files", S + "dataset.py", "        return self.hash_media(clip) if self.hash_media is not None else self.clips[clip].media", "        return self.clips[clip].media", "audit_formats::test_m4_the_same_media_under_two_names_is_a_leak_for_check_and_for_the_store"),
    ("The log is not chained", S + "store.py", "    data = canonical_json([prev, seq, ts, actor, action, target, detail])\n", "    data = canonical_json([seq])\n", "store::test_logs_cannot_be_changed_and_a_forged_row_is_found"),
    ("The log key is not used", S + "store.py", "    return hmac.new(key, data, hashlib.sha256).hexdigest() if key else sha(data)", "    return sha(data)", "audit_store::test_h3_a_rewritten_chain_needs_the_key"),
    ("An anchor is not compared", S + "store.py", "                if not kept or not r[\"hash\"].startswith(kept):", "                if False:", "audit_store::test_h3_an_anchor_kept_elsewhere_shows_a_rewritten_chain"),
    ("A row can be replaced", S + "store.py", "  WHEN NEW.seq IS NOT (SELECT COALESCE", "  WHEN NEW.seq > 10000 AND NEW.seq IS NOT (SELECT COALESCE", "audit_store::test_h3_a_row_cannot_be_replaced"),
    ("A head can be moved back", S + "store.py", "  WHEN NEW.dataset IS NOT OLD.dataset OR (SELECT parent FROM versions WHERE id=NEW.version) IS NOT OLD.version\n", "  WHEN NEW.dataset IS NOT OLD.dataset\n", "audit_store::test_h3_a_row_cannot_be_replaced"),
    ("Changed decision and version rows are not noticed", S + "store.py", "                elif have[what][k] != said[what][k]:", "                elif False:", "audit_store::test_h3_a_changed_table_is_found"),
    ("Rows nobody logged are not noticed", S + "store.py", "                elif k not in said[what]:", "                elif False:", "audit_store::test_h3_a_changed_table_is_found"),
    ("Verify does not read the source files", S + "store.py", "            refs.add(op[\"manifest\"])\n", "", "audit_store::test_h3_verify_reads_what_a_version_was_made_from"),
    ("Verify skips media and source files", S + "store.py", "            if digest.hexdigest() != h:\n                out", "            if False:\n                out", "audit_store::test_h3_verify_reads_what_a_version_was_made_from"),
    ("A decision outlives its data", S + "store.py", "if d.published or now.get(k) == d.subject}", "if True}", "audit_store::test_c2_a_correction_is_not_put_on_data_imported_since"),
    ("A correction is applied to other data than it was made for", S + "store.py", "            why = \"\" if touched(ds, d.ops) == d.touched else", "            why = \"\" if True else", "audit_store::test_c2_data_that_changed_under_an_accepted_fix_blocks_it_at_publication"),
    ("A decision taken back meanwhile is published", S + "store.py", "                if last != d or db.execute(\"SELECT 1 FROM published WHERE decision=?\", (d,)).fetchone():", "                if False:", "audit_store::test_c3_a_decision_taken_back_while_the_version_is_made_is_not_published"),
    ("The subject forgets the records", S + "subject.py", "            parts.append([_track(la, t, f.first, f.last) for t in f.tracks])", "            parts.append([])", "audit_store::test_h6_a_rejection_is_about_the_records_it_was_made_on"),
    ("Operations run in the order they were accepted", S + "edits.py", "    for op in sorted((check(o) for o in ops), key=lambda o: PHASE[o[\"op\"]]):", "    for op in (check(o) for o in ops):", "audit_store::test_c4_a_box_goes_to_the_tool_it_was_drawn_for_when_ids_are_exchanged_too"),
    ("Corrections that contradict each other are merged", S + "edits.py", "            if taken.get(cell, mine.get(cell, want)) != want:", "            if False:", "audit_store::test_c4_corrections_that_want_different_things_of_one_place_are_not_merged"),
    ("People decide about their own annotation", S + "store.py", "        if user.lower() in who:", "        if user.lower() in {f.annotator.lower()} and False:", "audit_store::test_h2_neither_side_of_a_disagreement_decides_it"),
    ("The other side of a disagreement decides", S + "store.py", "    names = {f.annotator} | ({f.key.partition(\"|\")[0]} if f.kind == \"disagreement\" else set())", "    names = {f.annotator}", "audit_store::test_h2_neither_side_of_a_disagreement_decides_it"),
    ("A fix may change one's own layer", S + "store.py", "            who |= {o[k].lower() for o in groups", "            _ = {o[k].lower() for o in groups", "audit_store::test_h2_a_fix_may_not_change_the_deciders_own_layer"),
    ("Capital letters make another person", S + "store.py", "    return {n.lower() for n in names if n}", "    return {n for n in names if n}", "audit_store::test_h2_names_that_only_look_different_are_refused"),
    ("A stale page may decide", S + "store.py", "            if at is None or at[\"version\"] != head.id:", "            if False:", "audit_store::test_a_decision_needs_the_version_it_was_made_on"),
    ("An upload is kept before it is known to be new", S + "store.py", "        if sha(canonical_json(dm.objects(new)[0])) == head.content:", "        self.objects.put(data)\n        if sha(canonical_json(dm.objects(new)[0])) == head.content:", "audit_store::test_h8_a_refused_upload_leaves_no_file"),
    ("A copy may grow without end", S + "store.py", "            if self.limit is not None and self.used + n > self.limit:", "            if False:", "audit_store::test_h8_a_copy_may_only_grow_so_far"),
    ("Objects are not flushed to the disk", S + "store.py", "                os.fsync(out.fileno())\n", "", "audit_store::test_objects_reach_the_disk_before_they_get_their_name"),
    ("Objects are written in place, not renamed", S + "store.py", "                    os.replace(tmp, target)\n                    break\n", "                    target.write_bytes(Path(tmp).read_bytes())\n                    break\n", "audit_store::test_objects_reach_the_disk_before_they_get_their_name"),
    ("A disabled user keeps the sessions", S + "store.py", "            db.execute(\"DELETE FROM sessions WHERE user=?\", (name,))\n", "", "audit_store::test_a_disabled_user_has_no_session_left"),
    ("A refused form makes a private copy", S + "web.py", "            if token is not None:\n                same_token(demo.csrf(sid), token)\n            write", "            if token is not None:\n                demo.own(sid)\n                same_token(demo.csrf(sid), token)\n            write", "audit_web::test_h1_refused_posts_push_nobody_out"),
    ("Forms need no token", S + "web.py", "        if not token or not hmac.compare_digest(want.encode(), token.encode()):", "        if False:", "audit_web::test_writing_needs_the_form_token"),
    ("Every visitor has the same token", S + "demo.py", "return hmac.new(self.secret, sid.encode(), hashlib.sha256).hexdigest()", "return hmac.new(self.secret, b\"\", hashlib.sha256).hexdigest()", "audit_web::test_each_visitor_has_a_token_of_their_own"),
    ("The demo's reset needs no token", S + "web.py", "        sid = own_visit(request, csrf)\n        demo.forget(sid)\n", "        sid = actor(request).sid\n        demo.forget(sid)\n", "audit_web::test_the_demos_reset_needs_the_form_token"),
    ("An export needs no token", S + "web.py", "        a = actor(request, \"export\", csrf)\n", "        a = actor(request, \"export\")\n", "audit_web::test_writing_needs_the_form_token"),
    ("A publication needs no token", S + "web.py", "        a = actor(request, \"publish\", csrf)\n", "        a = actor(request, \"publish\")\n", "audit_web::test_writing_needs_the_form_token"),
    ("An upload needs no token", S + "web.py", "        a = actor(request, \"import\", csrf)\n", "        a = actor(request, \"import\")\n", "audit_web::test_writing_needs_the_form_token"),
    ("Signing out needs no token", S + "web.py", "        same_token(a.csrf, csrf)\n        if store is not None:", "        if store is not None:", "audit_web::test_signing_out_needs_the_form_token"),
    ("A working visitor is pushed out", S + "demo.py", "                if now - self.stores[oldest][1] < self.busy_s:", "                if False:", "audit_web::test_h1_a_visitor_at_work_is_not_pushed_out_by_new_ones"),
    ("A store is closed under a request", S + "demo.py", "        if self.users.get(id(st)):\n            self.gone", "        if False:\n            self.gone", "audit_web::test_h1_a_store_in_use_is_closed_only_after_the_request"),
    ("Leases are not given back", S + "web.py", "                    demo.release(used)\n", "                    pass\n", "audit_web::test_h1_a_request_leases_the_store_and_gives_it_back"),
    ("A role is lost with the copy", S + "demo.py", "        st, _ = self.stores.pop(sid)\n", "        st, _ = self.stores.pop(sid)\n        self.roles.pop(sid, None)\n", "audit_web::test_h1_a_role_survives_the_end_of_a_copy"),
    ("Every folder is deleted at start", S + "demo.py", "            if (old.name == \"_template\" or self.valid(old.name)) and (old / MARK).is_file():", "            if True:", "audit_web::test_m6_only_folders_of_visits_are_deleted"),
    ("Visitors of the demo share one store", S + "demo.py", "            st = self._copy(sid)\n", "            st = self.shared\n", "web::test_visitors_do_not_see_each_others_decisions"),
    ("Demo visits never expire", S + "demo.py", "if now - t > self.ttl_s and k != sid", "if False", "web::test_visits_are_limited_and_expire"),
    ("New copies are not limited", S + "web.py", "if write and demo.peek(sid) is demo.shared and not fresh.allow(ip(request)):", "if False:", "audit_web::test_h1_new_copies_from_one_address_are_limited"),
    ("Looking at a finding is not logged", S + "web.py", "            saw(a, \"finding.view\", f.id, clip=f.clip, frames=[x[\"frame\"] for x in film])", "            pass", "audit_web::test_m7_looking_at_a_finding_or_a_clip_is_logged_with_its_frames"),
    ("Looking at a clip is not logged", S + "web.py", "            saw(a, \"frames.view\", cid, frame=at)", "            pass", "audit_web::test_m7_looking_at_a_finding_or_a_clip_is_logged_with_its_frames"),
    ("Refusals are not logged", S + "web.py", "                a.store.access(a.user, \"refused\"", "                (lambda *x, **k: 0)(a.user, \"refused\"", "audit_web::test_a_refusal_is_logged_with_who_and_what"),
    ("MCP validation is not logged", S + "mcp_server.py", "    store().access(\"mcp\", \"validate\", _short(format), characters=len(text))\n", "", "audit_web::test_m7_every_mcp_call_is_logged"),
    ("MCP makes a store by reading", S + "mcp_server.py", "        if not (path / \"state.db\").is_file():  # reading must not make a store\n", "        if False:\n", "audit_web::test_m7_reading_makes_no_store"),
    ("The command line exports for everybody", S + "cli.py", "    if role is None or not can(role, perm):", "    if False:", "audit_web::test_m8_the_command_line_exports_only_for_a_steward"),
    ("A crash looks like findings", S + "cli.py", "        return 3\n", "        return 1\n", "audit_formats::test_h5_a_crash_does_not_look_like_a_verdict"),
    ("A console of another code page stops the report", S + "cli.py", "            stream.reconfigure(errors=\"backslashreplace\")", "            pass", "audit_formats::test_m14_a_console_of_another_code_page_gets_the_whole_report"),
    ("A folder that cannot be read leaves a store", S + "cli.py", "        load_folder(a.folder)  # a folder that cannot be read leaves no store behind\n", "        pass\n", "audit_formats::test_a_folder_that_cannot_be_read_leaves_no_store"),
    ("Forms from other sites are taken", S + "web.py", "        if request.method == \"POST\" and origin and urlsplit(origin).netloc != request.headers.get(\"host\", \"\"):", "        if False:", "audit_web::test_a_form_sent_from_another_site_is_refused"),
    ("A refused body has no headers", S + "web.py", "        headers += [(k.lower().encode(), v.encode()) for k, v in {**HEADERS, \"Cache-Control\": \"no-store\"}.items()]\n", "", "audit_web::test_a_refused_body_carries_the_headers_too"),
    ("A viewer rebuilds", S + "web.py", "        a = actor(request, \"rebuild\", csrf)\n", "        a = actor(request, \"read\", csrf)\n", "audit_web::test_a_viewer_does_not_rebuild"),
    ("Deciding holds up the event loop", S + "web.py", "    def decide(request: Request, fid: str, form: dict[str, str] = Depends(fields)) -> Response:", "    async def decide(request: Request, fid: str, form: dict[str, str] = Depends(fields)) -> Response:", "audit_web::test_b5_deciding_does_not_hold_up_the_event_loop"),
    ("Odd digits reach int()", S + "web.py", "    if not (text.isascii() and text.isdigit()) or len(text) > 9:", "    if not text.isdigit():", "audit_web::test_h5_odd_values_in_the_decision_form"),
    ("No limit on sign-in attempts", S + "web.py", "        if not logins.allow(ip(request)):", "        if False:", "web::test_login_attempts_are_limited"),
    ("No limit on requests", S + "web.py", "            if not limiter.allow(ip(request)):", "            if False:", "web::test_rate_limits"),
    ("No limit on uploads", S + "web.py", "            raise HTTPException(429, f\"Too many {what} in a minute. Wait a little.\")", "            HTTPException(429, f\"Too many {what} in a minute. Wait a little.\")", "audit_web::test_uploads_exports_and_publications_are_limited"),
    ("No frame protection", S + "web.py", "    \"X-Frame-Options\": \"DENY\",\n", "", "audit_web::test_a_refused_body_carries_the_headers_too"),
    ("The session cookie is readable by scripts", S + "web.py", "hit[1], httponly=True", "hit[1], httponly=False", "web::test_session_cookie_is_protected_and_ends"),
    ("A refused import is not audited", S + "web.py", "            a.store.audit(a.user, \"import.refused\", clip[:64], problems=len(exc.problems))\n", "", "web::test_uploads"),
    ("The CVAT token follows the server anywhere", S + "cvat_client.py", "        if not same:\n", "        if False:\n", "cvat_client::test_the_token_never_leaves_the_server"),
    ("CVAT redirects are followed", S + "cvat_client.py", "follow_redirects=False", "follow_redirects=True", "audit_web::test_m5_a_redirect_is_not_followed"),
    ("The size of a CVAT answer is not limited", S + "cvat_client.py", "                    if size > limit:", "                    if False:", "audit_web::test_m5_an_unpacked_answer_is_asked_for_and_dropped_when_it_grows_too_large"),
    ("A CVAT zip bomb is unpacked", S + "cvat_client.py", "            if info.file_size > MAX_FILE:", "            if False:", "audit_web::test_m5_the_size_inside_a_zip_is_checked_before_it_is_unpacked"),
    ("A CVAT error page is an annotation file", S + "cvat_client.py", "        if not start.startswith((b\"<?xml\", b\"<annotations\")) or b\"<html\" in data[:2000].lower():", "        if False:", "audit_web::test_m5_what_is_not_an_export_is_refused"),
    ("409 is always an answer", S + "cvat_client.py", "not (running and r.status == 409):", "r.status != 409:", "audit_web::test_m5_what_is_not_an_export_is_refused"),
    ("Retry-After may be anything", S + "cvat_client.py", "if after.isascii() and after.isdigit() and len(after) < 9 else wait", "if after.isdigit() else wait", "audit_web::test_m5_a_strange_retry_after"),
    ("Of two records the first is always kept", S + "edits.py", "best = min(same, key=lambda s: (s.box.cx2 - mx) ** 2 + (s.box.cy2 - my) ** 2)", "pass", "edits::test_delete_extra_keeps_the_record_that_fits_the_neighbours"),
    ("A clock may be shifted by any amount", S + "edits.py", "abs(op[\"us\"]) > 3_600_000_000", "False", "edits::test_operations_that_do_not_fit"),
    ("A removed mask leaves its area", S + "edits.py", "replace(s, polys=(), rle=None, area=None, note=\"\")", "replace(s, polys=(), rle=None, note=\"\")", "edits::test_drop_mask_keeps_the_box"),
    ("An opinion outlives its data", S + "advice.py", "if v.get(\"subject\") == now.get(k)}", "if True}", "assist::test_an_opinion_is_dropped_when_its_data_changes"),
    ("A store is leased a moment after it is taken", S + "demo.py", "        with self.lock:\n            st = self.own(sid, address) if write else self.peek(sid)\n            self.lease(st)\n            return st\n", "        st = self.own(sid, address) if write else self.peek(sid)\n        self.lease(st)\n        return st\n", "audit_web::test_h1_a_store_is_taken_and_leased_in_one_step"),
    ("Points on one line go to the crossing check", S + "formats/rle.py", "    if _on_one_line(poly):\n", "    if False:\n", "audit2_work::test_c1_an_outline_is_bounded_by_itself_and_not_only_by_the_budget"),
    ("Corners on edges are collected without end", S + "formats/rle.py", "            if touches > MAX_TOUCHES:\n                raise TooMuch\n", "", "audit2_work::test_c1_corners_on_edges_are_bounded_by_their_number_whatever_the_budget"),
    ("An outline that did not fit uses up the budget", S + "formats/rle.py", "        if any(b.left < n for b in chain):\n            raise TooMuch\n", "        if self.left < 0:\n            raise TooMuch\n", "audit2_work::test_c1_an_outline_that_does_not_fit_takes_nothing_from_the_budget"),
    ("Every layer has its own crossing budget", D + "content.py", "masks.Budget(CROSSING_BUDGET, of_clip.setdefault(clip.id, masks.Budget(CLIP_LAYERS * CROSSING_BUDGET)))", "masks.Budget(CROSSING_BUDGET)", "audit2_work::test_c1_many_layers_of_one_clip_share_a_bound"),
    ("What was not looked at for crossings is not said", D + "content.py", "                    why, left_out = \"\", left_out + 1\n", "                    why = \"\"\n", "audit2_work::test_c1_a_small_outline_after_a_huge_one_is_still_looked_at"),
    ("Holes are looked at without end", D + "holes.py", "                if not ctx.room(clip, layer):\n                    ctx.unseen(clip, layer, \"holes in tracks\")\n                    continue\n", "", "audit2_work::test_c2_holes_beyond_the_bound_are_not_even_begun"),
    ("What was not looked at is not said", D + "context.py", "        of[what] = of.get(what, 0) + n\n", "", "audit2_work::test_c2_a_file_with_a_thousand_holes_is_looked_at_for_a_while_and_no_longer"),
    ("A hole half looked at is judged", D + "holes.py", "                if ctx.meter.over:\n                    ctx.unseen(clip, layer, \"holes in tracks\")\n                    continue\n", "", "audit2_detect::test_a_hole_that_the_work_ran_out_in_the_middle_of_gives_no_finding"),
    ("Every layer has its own bound of work", D + "work.py", "        return self.used > self.limit or (self.parent is not None and self.parent.over)\n", "        return self.used > self.limit\n", "audit2_work::test_c2_layers_of_one_clip_share_a_bound"),
    ("A video that goes back is counted as one picture", D + "work.py", "            steps = i + 1 - self.next if i >= self.next else i + 1\n", "            steps = 1\n", "audit2_work::test_c2_a_video_is_counted_from_its_beginning_when_it_goes_back"),
    ("Clocks are compared without end", D + "sync.py", "                    if not ctx.room(clip, layer):\n", "                    if False:\n", "audit2_work::test_c2_many_tracks_against_the_kinematics"),
    ("Health waits for a thread", S + "web.py", "    async def health() -> dict[str, Any]:\n", "    def health() -> dict[str, Any]:\n", "audit2_work::test_c2_health_answers_while_every_thread_is_taken"),
    ("Any number of uploads is worked on at once", S + "web.py", "        if not gate.acquire(timeout=GATE_WAIT_S):\n", "        if False:\n", "audit2_work::test_c2_few_uploads_are_worked_on_at_a_time"),
    ("One address may hold every copy", S + "demo.py", "            if len(mine) >= self.per_address:\n", "            if False:\n", "audit2_work::test_m_one_address_cannot_hold_every_private_copy"),
    ("A visitor who looks keeps no copy alive", S + "demo.py", "            self.stores[sid] = (hit[0], time.monotonic())\n            self.stores.move_to_end(sid)\n", "", "audit2_work::test_h1_looking_at_a_page_keeps_a_private_copy"),
    ("A file labelled every few frames is a hundred faults", D + "holes.py", "    return every if n * 10 >= HABIT * sum(steps.values()) else 1\n", "    return 1\n", "audit2_work::test_h8_a_file_labelled_every_few_frames_is_a_habit_and_not_a_hundred_faults"),
    ("Any steps at all are a habit", D + "holes.py", "    return every if n * 10 >= HABIT * sum(steps.values()) else 1\n", "    return every if n * 10 >= 5 * sum(steps.values()) else 1\n", "audit2_work::test_h8_an_ordinary_file_with_a_few_holes_has_no_habit"),
    ("A forgotten frame is part of the habit", D + "holes.py", "            looked = [s for s in empty if len(s) >= every or", "            looked = [s for s in empty if", "audit2_work::test_h8_a_frame_that_was_forgotten_in_such_a_file_is_still_found"),
    ("Media that cannot be opened is no finding", D + "sync.py", "        if frames is None and cid in ctx.ds.unopened:\n", "        if False:\n", "audit2_media::test_h1_media_that_cannot_be_opened_is_a_sure_finding_everywhere"),
    ("Two empty files are one recording", D + "leaks.py", " and _shows(ctx, a):\n", ":\n", "audit2_media::test_h1_two_empty_media_files_are_not_the_same_recording"),
    ("Files stay open", S + "media.py", "                if len(self.rows) <= self.limit:\n                    break\n", "                break\n", "audit2_media::test_h2_no_clip_is_left_out_however_many_there_are"),
    ("A file is closed while it is read", S + "media.py", "elif old is not f and old.lock.acquire(blocking=False):", "elif old is not f and (old.lock.acquire(blocking=False) or True):", "audit2_media::test_h2_a_file_that_was_closed_for_another_is_opened_again"),
    ("A picture is turned as a viewer would", S + "media.py", "COLOUR = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION", "COLOUR = cv2.IMREAD_COLOR", "audit2_media::test_m_a_picture_is_read_as_it_is_stored"),
    ("The generator's zip says where it was made", S + "media.py", "            info.create_system = 3  # the same bytes on every system\n", "            info.create_system = 0\n", "audit2_media::test_5_the_generator_writes_the_same_bytes_on_every_system"),
    ("The export's zip says where it was made", S + "export.py", "            info.create_system = 3\n", "            info.create_system = 0\n", "audit2_detect::test_an_export_is_the_same_on_every_system"),
    ("A numbering may lose a label", S + "edits.py", "or not known <= set(made.values()):", "or False:", "audit2_export::test_h3_a_numbering_that_loses_a_label_is_refused"),
    ("MOT labels are numbered with holes", D + "content.py", "    if layer.format == \"mot\":\n        most", "    if False:\n        most", "audit2_export::test_h3_a_corrected_numbering_is_what_the_export_says"),
    ("Names of another format mean something in COCO", S + "formats/coco.py", "            kept = dict(s.extra) if native else {}\n", "            kept = dict(s.extra)\n", "audit2_export::test_h4_what_a_cvat_file_calls_its_extras_means_nothing_in_another_format"),
    ("Names of another format mean something in MOT", S + "formats/mot.py", "            a = dict(s.extra) if native else {}\n", "            a = dict(s.extra)\n", "audit2_export::test_h4_what_a_cvat_file_calls_its_extras_means_nothing_in_another_format"),
    ("A track may say it has no id", S + "formats/coco.py", "        made = dict(t.extra).get(\"track_id\") if native else None\n", "        made = dict(t.extra).get(\"track_id\")\n", "audit2_export::test_h4_a_track_that_says_track_id_none_keeps_its_identity"),
    ("Names of another namespace are written back", S + "formats/cvat_xml.py", "        if k.startswith(\"{\"):\n", "        if False:\n", "audit2_export::test_h4_names_of_another_namespace_are_refused_when_they_are_read"),
    ("An export is not read again", S + "export.py", "    except FormatError as exc:\n        raise Unwritable(f\"what was written", "    except KeyError as exc:\n        raise Unwritable(f\"what was written", "audit2_export::test_h4_an_export_our_own_reader_would_refuse_is_refused"),
    ("An export is not compared", S + "export.py", "                if more := differences(ds.layers[key], back.layers[key]):\n", "                if more := Lost():\n", "audit2_export::test_h4_a_difference_no_writer_counted_is_found_by_comparing"),
    ("Records may change hands unnoticed", S + "export.py", "    if not out:  # everything is there; is it also together?\n", "    if False:\n", "audit2_export::test_h4_records_that_changed_hands_are_found_by_comparing"),
    ("A refused export empties the file", S + "cli.py", "    digest = export.save(st, v, a.format, a.out)\n", "    a.out.write_bytes(b\"\")\n    digest = export.save(st, v, a.format, a.out)\n", "audit2_export::test_h4_a_refused_export_leaves_the_file_that_was_there"),
    ("Copied records bring the marks of others", S + "edits.py", "with_box(replace(s, attrs=attrs, extra=extra), s.box)", "with_box(replace(s, attrs=attrs), s.box)", "audit2_export::test_h4_numbers_stay_numbers_when_records_are_copied"),
    ("Attributes are compared with each other", S + "formats/cvat_xml.py", "if len(a) or a.get(\"name\") in attrs:", "if len(a) or any(k == a.get(\"name\") for k in list(attrs)):", "audit2_export::test_m_a_record_with_thousands_of_attributes_is_read_in_a_moment"),
    ("The access log has no anchor", S + "store.py", "((\"audit\", anchor), (\"access\", access_anchor))", "((\"audit\", anchor), (\"access\", \"\"))", "audit2_store::test_h6_the_command_prints_both_anchors_and_takes_them_back"),
    ("A token may be exchanged", S + "store.py", "        if now != users:\n", "        if {k: v[:2] for k, v in now.items()} != {k: v[:2] for k, v in users.items()}:\n", "audit2_store::test_h6_a_planted_token_and_a_planted_session_are_shown"),
    ("A session may be planted", S + "store.py", "        if any(sha(canonical_json(list(r))) not in opened", "        if any(False and sha(canonical_json(list(r))) not in opened", "audit2_store::test_h6_a_planted_token_and_a_planted_session_are_shown"),
    ("The best match at the edge is a shift", D + "sync.py", "        if good >= MIN_PEAK and (c.beyond > good", "        if False and (c.beyond > good", "audit2_clock::test_h5_a_clock_further_off_than_is_looked_for_gets_no_shift"),
    ("The slope of a peak is a peak", D + "sync.py", "bool(wide[left : right + 1].max() > wide[j])", "False", "audit2_clock::test_h5_the_slope_of_a_peak_outside_is_not_a_peak"),
    ("A track that is too far off does not count", D + "sync.py", "        return max(self.peak, self.line, self.beyond)\n", "        return max(self.peak, self.line)\n", "audit2_clock::test_h5_a_clock_further_off_than_is_looked_for_gets_no_shift"),
    ("An upload on a stale base is kept", S + "store.py", "            if now is None or now.id != base:\n                raise Conflict(\"the dataset changed while you were looking at it\")\n            op[\"file\"]", "            op[\"file\"]", "audit2_store::test_s_a_file_is_not_kept_when_the_dataset_changed_while_it_was_read"),
    ("A whole file is copied past the limit", S + "store.py", "            self._reserve(source.stat().st_size)\n", "", "audit2_store::test_s_a_whole_file_counts_against_the_limit_before_it_is_copied"),
    ("A head may go anywhere", S + "store.py", "  WHEN NEW.dataset IS NOT OLD.dataset OR (", "  WHEN NEW.dataset IS NOT OLD.dataset AND (", "audit2_store::test_s_a_head_moves_forward_only_under_the_table_itself"),
    ("A fix is not tried when it is decided", S + "store.py", "            edits.apply(ds, groups)  # it must fit before it is recorded\n", "", "audit2_store::test_s_a_change_that_does_not_fit_is_refused_when_it_is_decided"),
    ("The same change is made twice", S + "store.py", "                new = [o for o in d.ops if o not in flat]", "                new = list(d.ops)", "audit2_store::test_s_the_same_change_from_two_findings_is_made_once"),
    ("Copied records claim nothing", S + "edits.py", "        return [((\"cell\", clip, op[\"annotator\"], op[\"track\"], str(f)), want) for f in frames]", "        return []", "audit2_store::test_e_two_wishes_for_one_place_are_noticed_whichever_comes_first"),
    ("Clocks claim nothing", S + "edits.py", "        return [((\"clock\", clip), want)]", "        return []", "audit2_store::test_e_two_wishes_for_one_place_are_noticed_whichever_comes_first"),
    ("Splits claim nothing", S + "edits.py", "    return [((\"split\", ds.clips[clip].recording), op[\"split\"])]", "    return []", "audit2_store::test_e_two_wishes_for_one_place_are_noticed_whichever_comes_first"),
    ("Ids claim nothing", S + "edits.py", "        return [((\"track\", clip, op[\"annotator\"], op[i]), want) for i in ids]", "        return []", "audit2_store::test_e_two_wishes_for_one_place_are_noticed_whichever_comes_first"),
    ("Numberings claim nothing", S + "edits.py", "        return [((\"categories\", clip, op[\"annotator\"]), want)]", "        return []", "audit2_store::test_e_two_wishes_for_one_place_are_noticed_whichever_comes_first"),
    ("A decision is about one frame", S + "subject.py", "AROUND = 3", "AROUND = 0", "audit2_store::test_s_what_a_decision_is_about_reaches_a_little_around_it"),
    ("A disagreement is about one of two", S + "subject.py", " or f.kind == \"disagreement\" or la", " or la", "audit2_store::test_s_a_disagreement_is_about_both_annotators"),
    ("A clock is not about the kinematics", S + "subject.py", "        parts.append(sha(canonical_json(rows)))\n", "", "audit2_store::test_s_a_clock_is_about_the_kinematics"),
    ("A leak is about one clip", S + "subject.py", "        parts.append(_clip(ds, f.key))\n", "        pass\n", "audit2_store::test_s_a_leak_is_about_both_clips"),
    ("A join does not touch what it takes", S + "subject.py", "                parts.append(_track(layer, o[\"from\"], -1, -1))", "                pass", "audit2_store::test_s_what_a_change_touches_is_everything_it_takes_from"),
    ("A shift does not touch the clip", S + "subject.py", "        if o[\"op\"] in (\"shift_kinematics\", \"move_clip\"):", "        if False:", "audit2_store::test_s_what_a_change_touches_is_everything_it_takes_from"),
    ("The content hash is not compared", S + "store.py", "        if sha(canonical_json(doc[\"tree\"])) != v.content:", "        if False:", "audit2_store::test_s_verify_reads_the_media_and_the_manifests"),
    ("Anybody undoes a change of their work", S + "store.py", "        if action == \"undo\":  # whose", "        if False:  # whose", "audit2_store::test_m_the_annotator_whose_work_a_change_is_made_on_cannot_undo_it"),
    ("An outline may have any number of points", S + "formats/rle.py", "    if n > MAX_POINTS:", "    if False:", "audit2_detect::test_h7_an_outline_of_too_many_points_is_said_to_be_one"),
    ("Any number of tracks is compared", D + "identity.py", "        if len(paths) > MAX_TRACKS:", "        if False:", "audit2_detect::test_h7_a_layer_of_too_many_tracks_is_not_compared_pair_by_pair"),
    ("A group of boxes is gone through again for every column", D + "pairs.py", "                if j in cols:\n                    continue\n", "", "audit2_work::test_c1_a_large_group_of_boxes_is_gone_through_once"),
    ("The page of agreements has no bound", D + "pairs.py", "        if len(la) * len(lb) > MAX_PER_FRAME**2 or meter.over:\n", "        if len(la) * len(lb) > MAX_PER_FRAME**2:\n", "audit2_work::test_c1_the_page_of_agreements_is_made_within_a_bound"),
    ("A shift need not help", D + "sync.py", "GAIN = 80  # and", "GAIN = 0  # and", "audit2_detect::test_a_shift_has_to_help_and_to_be_the_only_one"),
    ("Any slope is a drift", D + "sync.py", "MIN_DRIFT_US = 120_000", "MIN_DRIFT_US = 100_000", "audit2_detect::test_a_drift_has_to_be_large_and_better_than_a_shift"),
    ("One look speaks for a hole", D + "holes.py", "    if not known or len(known) * 2 < len(looks):", "    if not known:", "audit2_detect::test_a_hole_is_a_fault_only_when_at_least_half_of_the_looks_say_something"),
    ("More than the tool is the tool", D + "presence.py", "MUCH = 1.40", "MUCH = 99.0", "audit2_detect::test_more_of_a_tools_colours_than_it_has_is_something_else"),
    ("The weaker witness is believed early", D + "holes.py", "CLEAR = 0.8", "CLEAR = 0.3", "audit2_detect::test_the_second_witness_has_to_be_clear"),
    ("A tool that is gone at an end does not count", D + "holes.py", "(len(told) < 2 or any(m[3].gone and m not in told for m in members))", "(len(told) < 2)", "audit2_detect::test_a_start_at_which_one_tool_is_really_gone_is_no_forgotten_start"),
    ("A tool that comes in is one that left", D + "identity.py", "                continue  # one tool left and another came in", "                pass", "audit2_detect::test_one_tool_that_leaves_at_the_edge_and_another_that_comes_in_there"),
    ("A note in a truth file stops the evals", S + "evals.py", "for k, v in h.items() if k != \"note\"", "for k, v in h.items()", "synth_evals::test_a_situation_may_have_a_note_and_nothing_else_the_format_does_not_have"),
    ("A packed answer is unpacked", S + "cvat_client.py", "            if r.headers.get(\"content-encoding\", \"identity\").strip().lower() not in (\"\", \"identity\"):", "            if False:", "audit_web::test_m5_an_answer_that_would_have_to_be_unpacked_is_refused"),
    ("A track that changes shape type is not mentioned", S + "formats/cvat_xml.py", "        if len({sh.tag for sh in el}) > 1:\n", "        if False:\n", "audit_formats::test_a_track_that_changes_shape_type_is_mentioned"),
]  # fmt: skip


def copy_project(target: Path) -> None:
    shutil.copytree(ROOT, target, ignore=lambda _d, names: [n for n in names if n in SKIP], dirs_exist_ok=True)


def node(test: str) -> tuple[str, str]:
    """'store::test_x' as pytest's file and name."""
    file, _, name = test.partition("::")
    return f"tests/test_{file}.py", name


def run_test(cwd: Path, test: str) -> tuple[str, str]:
    """('passed' | 'failed' | 'error', what pytest said)"""
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("PYTHONPATH", None)
    file, name = node(test)
    argv = [sys.executable, "-m", "pytest", "-q", "--no-header", "--tb=line", "-p", "no:cacheprovider", "-o", "addopts=", f"{file}::{name}"]
    run = subprocess.Popen(
        argv, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
        start_new_session=os.name != "nt",
    )  # fmt: skip
    try:
        out, err = run.communicate(timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired:
        if os.name == "nt":  # a venv's python.exe starts another one; both have to go
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(run.pid)], capture_output=True, check=False)
        else:
            os.killpg(run.pid, signal.SIGKILL)
        run.communicate()
        return "error", f"the test did not finish in {TIMEOUT_S} s"
    done = subprocess.CompletedProcess(argv, run.returncode, out, err)
    failed = re.findall(r"^FAILED (\S+?)(?:\[| |$)", done.stdout, re.M)
    if done.returncode == 0 and re.search(r"\d+ passed", done.stdout):
        return "passed", ""
    if done.returncode == 1 and f"{file}::{name}" in failed:
        return "failed", f"{file}::{name}"
    return "error", f"exit {done.returncode}: {(done.stdout + done.stderr)[-200:].strip()}"


def apply(text: str, old: str, new: str, name: str) -> str:
    if text.count(old) != 1:
        raise SystemExit(f"Mutation applies {text.count(old)} times instead of once, fix the script: {name}")
    return text.replace(old, new, 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--only", default="")
    ap.add_argument("--again", action="store_true", help="only those not caught last time (after changing tests); updates the file")
    a = ap.parse_args()
    names = [m[0] for m in M]
    if len(set(names)) != len(names):
        raise SystemExit("two mutations have one name")
    for name, rel, old, new, test in M:
        apply((ROOT / rel).read_text(encoding="utf-8"), old, new, name)
        file, fn = node(test)
        if not re.search(rf"^def {re.escape(fn)}\(", (ROOT / file).read_text(encoding="utf-8"), re.M):
            raise SystemExit(f"there is no test {test}, named by: {name}")
    if a.check:
        print(len(M), "mutations apply, every named test exists")
        return 0
    todo = [m for m in M if a.only.lower() in m[0].lower()]
    out = ROOT / "docs" / "mutation-results.json"
    old_rows = {r["bug"]: r for r in json.loads(out.read_text(encoding="utf-8"))["results"]} if a.again else {}
    if a.again:
        todo = [m for m in M if not old_rows.get(m[0], {}).get("caught")]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        copies: Queue[Path] = Queue()
        for i in range(a.jobs):
            copy_project(Path(tmp) / f"c{i}")
            copies.put(Path(tmp) / f"c{i}")

        def before(test: str) -> tuple[str, str, str]:
            work = copies.get()
            try:
                return test, *run_test(work, test)
            finally:
                copies.put(work)

        def one(m: tuple[str, str, str, str, str]) -> dict[str, object]:
            name, rel, old, new, test = m
            work = copies.get()
            try:
                path = work / rel
                original = path.read_text(encoding="utf-8")
                path.write_text(apply(original, old, new, name), encoding="utf-8", newline="\n")
                state, said = run_test(work, test)
                path.write_text(original, encoding="utf-8", newline="\n")
            finally:
                copies.put(work)
            word = {"failed": "caught", "passed": "SURVIVED", "error": "ERROR"}[state]
            print(f"{word:9} {name}  [{test}]", said if state == "error" else "", flush=True)
            return {
                "bug": name,
                "file": rel,
                "caught": state == "failed",
                "test": test,
                **({} if state == "failed" else {"state": state, "said": said}),
            }

        with ThreadPoolExecutor(a.jobs) as ex:
            bad = [(t, s, w) for t, s, w in ex.map(before, sorted({m[4] for m in todo})) if s != "passed"]
            if bad:
                raise SystemExit(f"On the unmodified copy these named tests do not pass, so nothing here could be trusted: {bad}")
            rows = list(ex.map(one, todo))
    if a.again:
        new_rows = {str(r["bug"]): r for r in rows}
        rows = [new_rows.get(m[0]) or old_rows[m[0]] for m in M]
    caught = sum(bool(r["caught"]) for r in rows)
    print(caught, "of", len(rows))
    if not a.only:
        doc = {"measured": dt.date.today().isoformat(), "bugs_injected": len(rows), "caught": caught, "rule": RULE, "results": rows}
        out.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return 0 if caught == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
