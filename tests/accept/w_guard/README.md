# Lane D: fresh-only score and the old-window guard (owner 2026-12-07)

Settlement 9668700 crowned 537ba5ab on live windows whose targets were
observed up to 48 h before its reveal (the "embargo" windows). Its sources
are public in real time, so those targets were trainable: +18.3 % on targets
18 h+ before the reveal, -3.3 % on targets after it. A replay on random older
windows (2 days to 6 months) showed the same lean on any pre-reveal data and
-5.1 % after the reveal.

The fix has two parts.

1. **Score only post-reveal targets.** This is the existing rev3 rule at
   `embargo_hours = 0` (`e = min(feed, cfg) = 0`; every target point's data
   time and first-seen time after `max(T_E, T_K) + forward_margin`), with
   `forward_margin_hours = 1`. Both are signed parameters the frozen
   satellites (890fe6d1) already read from the overlay, so the change ships as
   overlay keys, never as code defaults (a default the overlay does not
   restate would mismatch the satellites' `ld_params`: a burn).
   `test_the_released_checker_pays_a_fresh_only_report` proves the old checker
   pays such a report.
2. **Guard on the prior cascade eval pool** (owner: "a guard on prior cascade
   eval pool (from beginning to up to 2 weeks ago) and it must be better on
   average and not regressed on the lcb"; `cascade/validator/lane_d_guard.py`).
   The box draws `guard_windows` windows from its eval pool snapshots
   (`snapshot-<block>-<sha12>/`, the first one to the fixed block
   `guard_pool_max_block` = 9587260, the last block of 25 Nov 2026 UTC),
   seeded by the settlement's block hash, at most `guard_per_feed` per feed.
   Owner 2026-12-08: the snapshots are rebuilt with the longest history the
   forge archive holds up to each as_of and kept on the pool_d builder VM;
   the VM draws and packs the bundle (each window cut to max(armed contexts)
   + horizon) and the box pipes it to the eval host's `guard-put` (sha-checked,
   cached by sha256). Unreachable VM = hold. Each model is forecast at its own
   declared context. The host scores
   each crowning candidate and KING_D on it. The candidate's per-metric paired
   LCBs fold into the gate's signed `king_d` LCBs (elementwise minimum), so
   the frozen satellites' `paired_gate` rule re-derives a regression
   (LCB < -tau_public). "Better on average" (mean clipped log ratio > 0) is
   enforced with no satellite update through the folded value
   `g_m = min(LCB_m, mean_gain - tau_public - 1e-9)`, which is below -tau
   exactly when the LCB regressed or the mean gain is <= 0; LCB, mean and
   folded values are recorded in `extensions.eval_pool_guard`. A candidate
   the guard cannot score is `bench_hold`. Main validator only;
   `guard_windows = 0` (the default) is off.
