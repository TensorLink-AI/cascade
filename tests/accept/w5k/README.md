# W5k acceptance tests: the public-source draw (rev6.18 A1, A2, A4; F3)

W5k is new in plan rev6.18 (F3 row). Each lane D settlement draws, per
public source, a window set from that source's W6p index and the settlement
block hash; the same windows serve KING_D, the house and every challenger.
Module: `cascade/validator/lane_d_public.py`; wiring:
`settle_lane_d(..., public_indexes={source: index dir})` records the report's
`public` block (W7a). Scoring the windows is exposed here; the 50/50
combination with the live half is F4.

Accept: `scripts/laned/accept W5k` (CI). Fixtures: `f3_fixture.py` reaches
`tests/accept/w6p/fixtures.py` lazily (an `AssertionError` on a main without
F3). Nothing here imports torch; pyarrow writes the tiny fixtures.

## The draw (pinned; `draw_public`)

Inputs: the index (W6p), `source`, the boundary block hash, `horizon` =
`[lane_d] horizon` (64), `n_windows` = 5000 (A1), `m` = 128 history points.

1. A series of `L` points has `k = max(0, (L - m) // h)` target slots;
   `k = 0` series are never drawn.
2. Cells = `"<family>|<freq>"`; families merge year-split folders (W6p
   `family_of`: `cmip6_*`, `era5_*`, `largest_*`). Capacity = the series with
   `k >= 1` (GiftEvalPretrain, one window per series) or `Σ k` (RMISC,
   `multi_window`).
3. Quota: `cascade.validator.lane_d_draw.split_quota` (the live W5j rule:
   smallest capacity first, scarce cells whole, surplus re-split).
4. Cells in key order, rounds `r = 1, 2, …` (one round without
   `multi_window`): the pool is the series holding `r - 1` windows with
   `k >= r`, ranked by `H("pick", ordinal, r)` (ties by ordinal); the first
   `remaining` get one cut each:
   - one window per series: `c = m + H("cut", ordinal, 1) mod (L - h - m + 1)`;
   - several: slots `m + o + j·h` (`j < k`), `o = H("offset", ordinal, 0) mod
     (L - m - k·h + 1)`; round `r` takes the unused slot at
     `H("slot", ordinal, r) mod #unused` (ascending). Targets never overlap.
5. `H(kind, o, r) = int(sha256(f"{seed}:{kind}:{o}:{r}"))`, `seed =
   f"{block_hash}:lane_d_public:{source}"` (hash ranking: numpy-independent,
   re-derivable by any auditor from the index).

Window id `"<source>:<series_id>:<cut>:h<h>"`; the history is everything
before the cut (≤ 131072 points), the target the next `h` points.

**Storage-weighted picks** (owner 2027-01-01; `[lane_d]
public_min_values_per_window = V`, 0 = off and step 4 as above). Steps 1-3
and the cuts are unchanged; step 4 becomes, over every drawable series
(cells in key order, each by ordinal), with `w` = its slots under
`multi_window` else 1 and `b = quota(cell) * w / capacity(cell)`:

- `pi = min(lam * b, w, L * C / V)` (`C` = `n_channels`, at least 1), `lam`
  solved so `sum(pi) = sum(quota)` (every cap when they sum to less);
- series ordered by the top 64 bits of `H("order", ordinal, 0)` (ties by
  ordinal); `u = H("start", 0, 0) / 2**256`; a series takes
  `ceil(S_i - u) - ceil(S_{i-1} - u)` windows (`S` the running sum of `pi`
  in that order, at most `w`; the running count `ceil(S_i - u)` capped at
  `sum(quota)`), its cuts rounds `1 .. k` of the step-4 cut rule;
- `quota` (the report field) = the drawn count per cell; the draw logs
  `{rule: "storage_cap/1", min_values_per_window, target, drawn, capped,
  lambda}` (report `extensions.public_draw`, `lane-d-public-draw/1`).

Tests: `tests/accept/w_hz/test_lane_d_public_storage.py`.

**Balanced storage picks** (owner 2027-01-01; `[lane_d] public_freq_floor
= f`, `public_floor_min_values = Vf`, both 0 = off and the storage picks as
above). `k(series)` = the GIFT-Eval base unit class of its `freq` (S/T, H,
D, W, M, Q, A; none = never floored), `F_k = min(f * sum(quota), sum_k
min(w, L * C / Vf))`; solve the storage `pi` over the series of unfloored
classes for `sum(quota) - sum(floored F_k)`; every class with `sum_k pi <
F_k` is floored at once with `pi = min(g * L * C, w, L * C / Vf)`, `g` so
that `sum_k pi = F_k`; repeat until none is under. The systematic sample,
cuts and `quota` are as above; the draw logs `{rule: "storage_balance/1",
..., freq_floor, floor_min_values, floors, expected_by_class}`.

Tests: `tests/accept/w_hz/test_lane_d_public_balance.py`.

## Reading and scoring

- `read_public_windows(draw, index_dir=, data_root=, block_hash=,
  max_channels=)` reads ONLY the drawn series (W6p `read_series`) and builds
  each window. A `(C, L)` series is one multichannel window under F2's rule
  (`cascade.eval.lane_d_channels`: empty channels dropped, at most
  `max_channels` by the block hash). Owner 2026-11-30: a missing target
  point is masked (the window is scored on the points it has; a channel with
  no target point at all leaves with the empty channels) and a short history
  is used at its own length. Drops, identical for every model, only when
  nothing can be scored: `public_nonfinite_target` (no target point at all),
  `public_short_history` (finite history suffix < 32, one model patch),
  `public_no_channel`, `public_no_scale` (no channel of scale: all zero, or
  since 2026-12-28 all float32 denormals, `target_has_scale`).
- `score_public_windows(windows, {digest: {window_id: q}})` →
  `{digest: {source: [{window_id, family, crps, mase}]}}` through F2's
  `score_window`; a missing forecast is a `ValueError`.

| Item | Test |
|---|---|
| the spec rule, bound to the block hash, deterministic | `test_the_draw_is_the_spec_rule_and_bound_to_the_block_hash` |
| 5000 per source (A1) | `test_budget_is_5000_windows_per_source` |
| equal share per (family, freq), live rule, family merge | `test_equal_share_per_family_and_frequency_reuses_the_live_rule` |
| one window per series, cut inside the series | `test_one_window_per_series_with_the_cut_inside_the_series` |
| RMISC: several non-overlapping windows per series | `test_small_rmisc_folders_give_several_non_overlapping_windows_per_series` |
| reads only the drawn series | `test_reads_only_the_drawn_series` |
| (C, L) windows under F2's channel rule | `test_multichannel_windows_follow_the_f2_channel_rule` |
| drops; masked target points; short histories used | `test_unscorable_windows_are_dropped_for_every_model` |
| a channel with no target point leaves the window | `test_a_channel_with_no_target_point_leaves_the_window` |
| a masked target scores on the points it has | `test_a_masked_target_scores_on_the_points_it_has` |
| per-source per-window scores via F2's API | `test_public_windows_score_through_the_f2_per_window_api` |
| one draw for every model | `test_one_draw_serves_the_king_the_house_and_every_challenger` |

## Size rule (owner 2026-11-30; `keep_public`, `test_w5k_keep.py`)

The public half judges exactly `PUBLIC_KEEP_TOTAL` = 5000 of the windows that
survive the drops above (all of them when fewer survive). There is no balance
by cell in the public half.

1. `draw_public` returns `n_series`, the number of rows in the source's index
   (drawable or not). `draw_series(draws)` → `{source: n_series}`.
2. `keep_quotas(series, total)`: each source's share of `total` in proportion
   to its number of series, largest remainder, ties by source name
   (3,356,339 / 241,950 series → 4664 / 336).
3. `keep_public(windows, boundary_block_hash=, series=, total=)`: within a
   source the windows are ranked by `sha256(f"{block_hash}:lane_d_public:keep:
   {window_id}")` (ties by id) and the first `quota` are kept; a source that
   cannot fill its share is filled from the other sources' spare windows in
   the same rank order. Returns the kept windows (by id) and the windows left
   out as drops with reason `public_cell_balance` (`KEEP_DROP`: the reason the
   deployed report schema and checkers already know).
4. `keep_record(...)` is the rule as applied, signed under the report's
   `extensions.public_keep`: `{schema: "lane-d-public-keep/1", total, seed,
   series, quota, kept, reason}`. The signed `public.sources` block is
   unchanged (no new field).

| Item | Test |
|---|---|
| 5000, split by number of series | `test_the_public_half_is_5000_split_by_number_of_series` |
| exactly the total, each source at its share | `test_exactly_the_total_is_kept_each_source_at_its_share` |
| a short source is filled from the other | `test_a_source_that_cannot_fill_its_share_is_filled_from_the_other` |
| fewer survivors than the total are all kept | `test_fewer_survivors_than_the_total_are_all_kept` |
| decided by the block hash alone | `test_the_kept_set_is_decided_by_the_block_hash_alone` |
| a window of no drawn source is refused | `test_a_window_of_no_drawn_source_is_refused` |
| the record | `test_the_keep_record_states_the_rule_as_applied` |
| the draw carries the series count | `test_a_draw_carries_its_sources_number_of_series` |

## Hippius mirror reader (owner 2026-11-24, issue #894)

`read_public_windows(draw, index_dir=, reader=, ...)`: with `reader(row) ->
(C, L)` (the eval host's `PublicMirror.reader`, W6p) the series come from
it instead of `data_root`; it is called only for the drawn rows and the
windows / drops equal the local read's. Neither is a `ValueError`. The draw
itself is unchanged. `test_w5k_reader.py`.
