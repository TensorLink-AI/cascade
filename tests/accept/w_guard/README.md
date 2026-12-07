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
2. **Old windows guard, never score** (`cascade/validator/lane_d_guard.py`).
   A crowning candidate must not be worse than KING_D or the house
   (paired LCB `>= -tau_public`) on a random sample of old windows cut from the
   newest snapshot's histories. The guard's LCBs fold into the §1.3b gate's
   signed result (elementwise minimum), so the released `paired_gate` rule
   re-derives the same outcome from the signed numbers. A candidate the guard
   cannot judge is `bench_hold`. Main validator only; `guard_windows = 0`
   (the default) is off.
