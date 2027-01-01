# W6-S8 acceptance tests: long history in the lane D private pool

Plan rows: §3.0 **W6-S8** (history to 131072 + 64) and §1.7 "Long-history
supply" as **amended 2026-11-29 (owner)**: the long history rides in the
`pool_d` snapshot ("one longer pool"; no separate long-history archive), the
published eval sets carry the history the judge used, and the readiness counts
the arming gate reads are measured on the pool, not on the forge mirror. Not
in this WP: environment qualification for the long contexts, deep backfill and
new long sources.

These tests are the spec. `PATHS` lists what the change touches. The
fixtures are hand-written `pool_d/1` band snapshots in the shape the builder
writes (`helpers.py`); every array is a few MB at most and nothing imports
torch. The builder itself, end to end on a parquet mirror, is pinned by
`tests/unit/test_pool_d_long_history.py` (it needs pandas / pyarrow, which
main CI's unit job has) and by the updated W6b tests.

## Contract

### Builder (`cascade/pool/pool_d_build.py`)

Constants: `HISTORY_LENGTH = 131072` (`PoolDBuildConfig.history_length`
default), `MEMBERSHIP_HISTORY = 16384`.

| Name | Contract |
|---|---|
| `_cut(values, cfg)` | the membership cut: keep / refuse (`too_short`, `target_gap`, `too_much_missing`, `degenerate`) on the newest `min(history_length, MEMBERSHIP_HISTORY) + horizon` points only. Its result is byte-identical to a `history_length = 16384` build's, whatever lies before those points |
| `_extend_back(older, kept, room, cfg)` | the history in front of the cut: at most `room` of the `older` points right before it, float32, oldest first. Walking back from the cut it stops before the first point at which the stored history (`kept` + extension) would hold more than `max_missing_frac` non-finite points; it starts at a real value; gaps inside it are linearly interpolated between real neighbours. Empty when there is no room or nothing usable. It never refuses a series |
| stored length | `history_len` = the cut's history + the extension, at most `history_length + (target_points - horizon)`: under horizon bands the extra `target_points - horizon` points let the window at the region's earliest cut reach `history_length` |
| `long_history_counts(meta, contexts)` | per context (sorted, unique): `{"context", "series", "sources"}`, counting the series (and their distinct `source`) whose EVERY window receives that many points: `history_len - (target_points - horizon) >= context` |
| `readiness_doc(meta, contexts)` | `{"schema": "laned_readiness/1", "rungs": long_history_counts(...)}`: the document `cascade.eval.lane_d_scorer.armed_record` and `cascade.lane_d.ops_jobs evidence --readiness` read. CLI: `--readiness-out PATH` |
| `snapshot_sha256(pool_dir)` | the same digest as before, read in 1 MiB chunks |

### Windows (`cascade/validator/lane_d.py`, unchanged)

The loader reads `metadata.history_length`: each band window's history is the
`history_length` points before its cut (fewer when the series stores fewer).
A snapshot with `history_length = 16384` loads exactly as before (same
window ids, targets, clocks, digest; the window at an earlier cut is up to
`target_points - horizon` points short of 16384, as today), whatever the
arrays hold. With mixed pins the OLDEST pin's copy of a shared window id is
the one scored.

### Scoring

An entry is forecast at `effective_context(declared, armed)`: a declared
32768 entry receives the newest 32768 points of a window that has them once
32768 is armed, what the window has when it has fewer, and at most 16384
while 32768 is unarmed. The score cache key of a window covers its history
bytes, so a long window never reuses its 16384 truncation's row.

### Publish

`settlement_eval_build.HISTORY_CAP = pool_d_spent.HISTORY_CAP = 131072`
(the longest scorer context); `settlement_evals.publish_laned(history_cap=None)`
and `build_request(..., history_cap=None)` use it. The eval set's history of
each window equals the judge's window; metadata without `history_length` is
read as 16384 (`LEGACY_HISTORY_LENGTH`, the loader's fallback). The spent
preview publishes (and keys the house's cached row on) the newest
`metadata.history_length` stored points, not the band slack in front of
them. Manifests carry `history_cap`; the READMEs name it.

### Box memory (`cascade/pool/pool_d_split.py`)

`join_split` copies `hist.npz` from the tar to disk in 1 MiB chunks, hashing
on the way; a refused join leaves nothing behind (no `hist.npz.part`, no new
directory). Refusal codes are W6c's, unchanged.

## What is pinned

| Behaviour | Test |
|---|---|
| A: membership unchanged | `test_constants`, `test_membership_cut_is_the_16384_builds`, `test_old_gaps_never_refuse_a_series_the_16384_build_keeps`, `test_refusals_match_the_16384_build` |
| A: extension rule | `test_extension_takes_every_older_point_up_to_the_room`, `test_extension_is_empty_without_room_or_older_points`, `test_a_gappy_old_stretch_shortens_the_extension`, `test_small_gaps_are_interpolated_between_real_neighbours`, `test_stored_history_never_exceeds_the_missing_fraction` |
| A: end to end (pandas) | `tests/unit/test_pool_d_long_history.py` |
| B: every band window gets the full length | `test_every_band_window_of_a_long_series_gets_131072`, `test_without_the_slack_the_earlier_cuts_come_up_short`, `test_a_shorter_series_gets_what_it_has` |
| C: publish what was judged | `test_default_caps_are_the_longest_scorer_context`, `test_eval_set_carries_each_window_as_the_judge_cut_it`, `test_eval_set_of_an_old_snapshot_is_unchanged`, `test_metadata_without_history_length_is_read_as_16384`, `test_published_manifest_and_readme_name_the_cap`, `test_spent_preview_carries_the_judged_history` |
| D: box memory flat | `test_join_and_hash_memory_stay_flat_as_hist_grows`, `test_a_refused_join_leaves_nothing_behind`, `test_snapshot_sha256_is_the_whole_file_formula` |
| E: old snapshot, mixed pins | `test_an_old_snapshot_loads_as_before`, `test_long_arrays_under_old_metadata_are_still_cut_to_16384`, `test_mixed_pins_keep_the_oldest_copy` |
| F: declared context | `test_a_declared_32768_entry_receives_32768_when_armed`, `test_an_unarmed_32768_declaration_is_scored_at_16384`, `test_an_old_snapshot_gives_a_32768_entry_at_most_16384` |
| G: score cache key | `test_cache_key_of_a_long_window_differs_from_its_16k_truncation`, `test_spent_preview_key_matches_the_judged_history` |
| readiness from the pool | `test_long_history_counts_per_context`, `test_counts_are_what_the_loader_gives`, `test_readiness_document_is_what_the_arming_gate_reads` |
