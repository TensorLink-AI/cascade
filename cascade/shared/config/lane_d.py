"""``[lane_d]`` — lane D "open weights" (LANE_D_PLAN §1, §14.2; DEC-CA-0062).

The table parses and lands on :attr:`ChainConfig.lane_d`. Activation is a
signed-overlay ``from_block`` at an era boundary (D10, D45) — never a
chain.toml edit and never a DEC-CA-0045 vote — and the kill switch is an
overlay ``until_block`` or ``share = 0`` (T21). Every key except
``remainder`` (the burn destination, release-only; ``netconfig``) is
overlay-settable. With ``from_block = 0`` (shipped) the lane is never active
and no consensus surface reads the table, so an unarmed table moves no
digest, receipt, verdict or weight vector (invariant 1).

Retired (rev6.18 B11): ``confirm_on_king_change`` and the DEC-CA-0062 keys
(``targets``, ``teacher_*``, ``real_corpus_ref``, ``data_sources``,
``augmentations``, ``expert_choice``, ``max_context_length``,
``pool_prefix``, ``gain_margin``, the payout schedule). No lane D code read
them; the parser ignores them (:data:`RETIRED_LANE_D_KEYS`, listed in the
loader's ``RETIRED_KEYS``) so a deployed file that still carries them loads.
``notes`` is still carried for the dashboards.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

from ..aug_panel import DEFAULT_PANEL, resolve

LANE_D_TAKES_FROM = ("lane_a", "lane_b", "lane_c")
LANE_D_REMAINDERS = ("burn",)
# D2 (rev6.6): the context variants an entry may DECLARE, all of them from
# launch; 131072 is the cap. Arming is computed per settlement from its two
# gates (cascade.eval.lane_d_scorer.armed_record), never configured here.
LANE_D_CONTEXTS = (4096, 8192, 16384, 32768, 65536, 131072)
LANE_D_MAX_CONTEXT = 131072
# §1.1: the fixed ``horizon`` (bands off) is at most 16 CPM patches x 32 points.
LANE_D_MAX_HORIZON = 512
# Owner 2026-11-27: per-window horizons from GIFT-Eval's short / medium / long
# terms (cascade.shared.lane_d_horizons); the longest is capped at this.
LANE_D_MAX_BAND_HORIZON = 2048
LANE_D_HORIZON_BANDS = ("short", "medium", "long")
# D14: BF16 only.
LANE_D_DTYPES = ("BF16",)
# rev6.18 B11: keys a deployed [lane_d] table may still carry that no code
# reads. The parser ignores them; never re-use one of these names for a knob.
RETIRED_LANE_D_KEYS = frozenset({
    "confirm_on_king_change",
    # rev6.23 (owner 2026-11-24): the court pays explicit court_weights; the
    # geometric king_decay is read by no release. (Lane A's [scoring]
    # king_decay is a different, live key.)
    "king_decay",
    "targets", "teacher_ref", "teacher_api", "teacher_mode", "teacher_models",
    "real_corpus_ref", "data_sources", "augmentations", "expert_choice",
    "max_context_length", "pool_prefix", "gain_margin", "full_rounds",
    "half_life_rounds", "floor", "win_ttl_eras",
})
# §16 suite names (data, not a closed list: any non-empty unique names load).
LANE_D_GATE_SUITES = ("gift", "boom", "time", "fev")
# rev6.18 F4 (A7, D24): keys a deployed [lane_d] table may still carry that no
# code reads any more: the W5i backtest cap / floor (D24, backtest dropped)
# and the A10 low-frequency slice (A7, the check removed). The parser
# ignores them (listed in the loader's RETIRED_KEYS) so such a file loads;
# never re-use one of these names for a knob.
RETIRED_LANE_D_F4_KEYS = frozenset({"backtest_weight_cap", "backtest_ratio_floor",
                                    "lowfreq_freqs"})


def lane_d_crown_bar(start: float, end: float, warmup: int, tenure: int) -> float:
    """``start - (start - end) * tenure / warmup`` (rev6.23): exactly
    ``start`` at tenure 0 and exactly ``end`` from tenure ``warmup`` on. One
    expression, so every re-derivation gets the same float."""
    t, w = max(0, int(tenure)), int(warmup)
    if t >= w:
        return float(end)
    return float(start) - (float(start) - float(end)) * t / w


@dataclass(frozen=True)
class LaneDConfig:
    # Activation (D10/D45): 0 = off; an era-boundary block arms it. The lane
    # closes after ``until_block`` (0 = no end; the T21 kill switch).
    from_block: int = 0
    until_block: int = 0
    # DEC-CA-0075 rule menu: lane D runs the max-T crown test and pays the
    # court until beaten; the keys exist so the choice is explicit and
    # recorded (other menu entries are refused for lane D in this release)
    test_family: str = "maxt"
    pay_curve: str = "indefinite_until_beaten"
    # Emissions: ``share`` of the total, carved from ``takes_from`` (D1/D48
    # move it to lane_a by overlay); the unpaid remainder burns (D21).
    share: float = 0.0
    takes_from: str = "lane_b"
    remainder: str = "burn"
    # What an entry is judged at (§1.1, D2, D14).
    contexts: tuple[int, ...] = LANE_D_CONTEXTS
    horizon: int = 64
    # Owner 2026-11-27: each window is scored at its own horizon, drawn per
    # window from these GIFT-Eval bands of its frequency (short = 1x,
    # medium = 10x, long = 15x the base horizon, patch-aligned, capped at
    # ``max_horizon``); ``band_slots`` candidate targets per band per series
    # per snapshot. Owner 2026-11-30: neither half is balanced by cell. The
    # live (frequency class, band) cells keep what the settlement's draw
    # gives them; the public half keeps exactly 5000 of its scorable
    # windows, split between the sources by their number of series.
    # ``min_cell_windows`` (the retired equal-count cut's floor) decides
    # nothing now: it stays a field of the signed ``horizon_bands`` record,
    # which the report schema requires. ``horizon_bands = []`` is the fixed
    # ``horizon`` rule (byte for byte the pre-band behaviour).
    horizon_bands: tuple[str, ...] = LANE_D_HORIZON_BANDS
    max_horizon: int = LANE_D_MAX_BAND_HORIZON
    band_slots: int = 1
    min_cell_windows: int = 50
    # Owner 2026-12-12 ("live pool should have multivariate too"): the
    # channels of a multichannel pool_d panel (stored per channel, one
    # ``pool_series_id``) are judged as ONE (C, L) window
    # (cascade/shared/lane_d_panels.py); False = one univariate window per
    # channel (the rule before). Read by the loader on the box AND the eval
    # host (it travels in the judge request's [lane_d] record); not a signed
    # report parameter, not an overlay key.
    live_multichannel: bool = False
    dtypes: tuple[str, ...] = LANE_D_DTYPES
    # Forward-only judging (§1.3, D5). rev6.14 (a): two clocks per entry, T =
    # wall(max(T_E, T_K)): the eligibility / fresh boundary b = T +
    # forward_margin_hours (default 0) and the judging start j = T +
    # eval_delay_hours (default 6, the owner's "delay eval by 6 hours").
    forward_margin_hours: float = 0.0
    eval_delay_hours: float = 6.0
    min_windows: int = 1000
    min_clusters: int = 20
    min_long_series: int = 300
    max_source_share: float = 0.25
    # rev6.23 (owner 2026-11-24): the crown bar decays with KING_D's tenure,
    # linearly from ``d_margin_start`` to ``d_margin`` (the end, the floor)
    # over ``d_margin_warmup_settlements`` settlements (see :meth:`crown_bar`).
    d_margin: float = 0.01
    d_margin_start: float = 0.03
    d_margin_warmup_settlements: int = 32
    alpha: float = 0.05
    bootstrap_B: int = 10_000
    # W2e (rev6.10 (a)/(b), rev6.11 (a), rev6.12 (b)): the per-series embargo
    # top-up (0 = the rev3 rule), the per-settlement window cap (>= min_windows)
    # and the minimum fresh share of a frozen set (1 = fresh windows only).
    embargo_hours: float = 48.0
    max_windows_per_settlement: int = 5000
    # Owner 2026-11-23 ("fresh data should always be in there, but trade off";
    # "first verdict ~6 h"): 0.2, was 0.5 (W1 forge: ~250 fresh windows at T+6 h).
    # Fresh windows are still drawn first and always included.
    min_fresh_window_share: float = 0.2
    # Owner 2026-11-30 ("like lane A, with at least some guaranteed unseen
    # data"): the least share of a judged live set that must be unseen windows
    # (fresh + embargo). Below 1 the rest of the set is drawn from the newest
    # snapshot's other windows ("seen": data a model could have trained on);
    # 1 = unseen windows only (the rule before). Read by the main validator
    # and this release's checkers only: not a signed parameter, not an
    # overlay key (the report keeps the released format). The fresh share
    # above counts every window that is not an embargo window, seen included.
    min_unseen_window_share: float = 1.0
    # Owner 2026-12-07 ("a guard on prior cascade eval pool ... better on
    # average and not regressed on the lcb"; cascade/validator/lane_d_guard.py):
    # guard_windows windows (0 = off, the rule before; the deployed chain.toml
    # arms it) drawn from the eval pool snapshots whose block is at most
    # guard_pool_max_block, at most guard_per_feed per feed. Owner 22:2x ("we
    # use cascade eval pools up to 25 Nov"): the default is the last block of
    # 25 Nov 2026 UTC, 9587260 (chain Timestamp.Now 2026-11-25T23:59:48Z;
    # 9587261 is 2026-11-26T00:00:00Z), before lane D went live at 9590400.
    # Main validator only: not signed parameters, not overlay keys.
    guard_windows: int = 0
    guard_pool_max_block: int = 9_587_260
    guard_per_feed: int = 12
    # Owner 2026-12-26 ("add the augment test to lane D as well";
    # cascade/validator/lane_d_aug.py, lane_d_aug_guard.py): the augmentation
    # (anti-memorisation) guard. "off" (the default) asks nothing; "shadow"
    # scores aug_windows seeded, unmemorisable copies of the public half on
    # the eval host for every public-scored model and LOGS what the guard
    # would have held (never a verdict, never a signed number); "enforce"
    # folds a failing guard into the gate's KING_D LCBs (as the eval pool
    # guard). Public credit = min(mean x_public, mean x_aug / aug_credit_div).
    # Thresholds are PROVISIONAL. Main validator only: not signed
    # parameters, not overlay keys, left out of the judge request.
    # aug_families (owner 2026-12-28, the 2026-12-26 memorisation test v2):
    # tsmix / tirex / mvmix, ONE family per copy (cascade/shared/aug_transforms.py).
    aug_guard_mode: str = "off"
    aug_windows: int = 1000
    aug_families: tuple[str, ...] = ("tsmix", "tirex", "mvmix")
    aug_credit_div: float = 0.85
    aug_min_windows: int = 300
    # Owner 2026-12-28 ("Build this": the adaptive augmentation guard;
    # cascade/shared/aug_registry.py, aug_lifecycle.py,
    # cascade/validator/lane_d_aug_adaptive.py). SHADOW ONLY: it never
    # changes a verdict, a gate, a weight or a signed number. "off" (the
    # default) changes nothing; "shadow" (needs aug_private_dir, the PRIVATE
    # transform directory, the same path on the box and the eval host, and
    # the salt in env CASCADE_AUG_SALT) asks the eval host for copies under
    # aug_adaptive_draw transforms drawn from the main pool with HMAC(salt,
    # block hash) settings (aug_adaptive_windows copies in all), plus the
    # held-back set once per new king (surprise check), and runs the
    # adaptation monitor. aug_heldback_size: the held-back set's size;
    # aug_reserve_size: the reserve that refills it (owner 2026-12-28 21:40,
    # "Ok to all": the first sync gives main >= aug_adaptive_draw, then the
    # held-back set, then the reserve, the rest to main). The entry test
    # (cascade/shared/aug_honest.py; the OUTSIDE honest panel Chronos-3 +
    # Timestral-209M only, per-window clamped edges, never mean CRPS):
    # aug_entry_edge_move = max |pair edge move| per cut, aug_entry_stability =
    # max spread of a panel model's robust move across cuts,
    # aug_entry_min_cuts / aug_entry_min_full_cuts = cuts with a panel model /
    # with both. aug_broken_retention / aug_broken_settlements: BROKEN when an
    # outside honest model keeps less than that share of its edge over the
    # house for that many observations in a row. aug_honest_panel (owner
    # ~23:10): the panel, a list of built-in pin names or full pin tables
    # (cascade/shared/aug_panel.py); default Chronos-3 + Timestral-209M.
    # aug_learned_rise /
    # aug_gaming_alert: the monitor's PROVISIONAL thresholds. Main validator
    # only: not signed parameters, not overlay keys, left out of the judge
    # request.
    aug_adaptive_mode: str = "off"
    aug_private_dir: str = ""
    aug_adaptive_draw: int = 4
    aug_adaptive_windows: int = 600
    aug_heldback_size: int = 3
    aug_reserve_size: int = 6
    aug_entry_edge_move: float = 0.05
    aug_entry_stability: float = 0.10
    aug_entry_min_cuts: int = 2
    aug_entry_min_full_cuts: int = 1
    aug_learned_rise: float = 0.25
    aug_broken_retention: float = 0.25
    aug_broken_settlements: int = 3
    aug_gaming_alert: float = 0.05
    aug_honest_panel: tuple = DEFAULT_PANEL
    # Owner 2026-12-28 ~23:40 ("we need to get rid of the overfitting kings";
    # cascade/validator/lane_d_disguise.py, cascade/shared/disguise.py): the
    # DISGUISED public half. "off" (default) changes nothing; "shadow" scores
    # every judged model and every past king of the crown chain on seeded
    # copies of EVERY kept public window, one per family (disguise_families;
    # owner 2026-12-29: tsmix + tirex, mvmix dropped; "all scored public
    # windows": disguise_windows_per_family = 0, a cap when > 0; every level
    # of a copy from its history only), logs and writes the would-be verdicts, the
    # Timestral floor diagnostic (disguise_floor_reference, record only) and
    # the retro chain replay beside the state, nothing signed or paid moves;
    # "enforce" makes the verdicts' public half the equal-count disguised
    # copies (signed as the public rows, so a released checker re-derives the
    # same LCB) and runs the retro replay ONCE at the first enforce
    # settlement. A family with fewer than disguise_min_per_family copies
    # leaves the half unbuilt (shadow: recorded; enforce: the settlement is
    # retried, infrastructure). disguise_floor_live: Timestral is also
    # forecast on the cohorts' live windows (eval host). Main validator only,
    # never signed.
    disguise_mode: str = "off"
    # owner 2026-12-29 ~13:40: 1,000 per group by default (0 = every kept window)
    disguise_windows_per_family: int = 1000
    disguise_min_per_family: int = 100
    disguise_families: tuple[str, ...] = ("tsmix", "tirex")
    disguise_floor_reference: str = "timestral-209m"
    disguise_floor_live: bool = True
    # Owner 2026-12-29 ~13:00 UTC (the duel rule, cascade/shared/disguise.py):
    # the disguised half's per-window statistic is in Timestral units
    # (disguise_floor_reference must name the reference when the disguise is
    # on), the crown bar is disguise_margin (3%, both lanes; enforce needs the
    # EFFECTIVE crown bar = disguise_margin and window_ratio_floor = 0.5 so the
    # frozen satellite checker re-derives every verdict), the half
    # pools disguise_hidden_k private transforms per settlement (one salted
    # seed; 0 = public families only; > 0 needs aug_private_dir) and the
    # one-time retro replays the chain on disguise_retro_seeds seeds, a crown
    # standing on >= 2/3 of them.
    disguise_margin: float = 0.03
    disguise_hidden_k: int = 4
    disguise_retro_seeds: int = 3
    # owner 2026-12-31 ("sample 1 public family and increase the number of
    # hidden ones"): k >= 1 draws k of disguise_families per settlement from
    # the block hash (public, no salt; cascade.shared.disguise.public_families),
    # 0 (default) = every family. disguise_families = [] (no public family)
    # is allowed when disguise_hidden_k >= 1.
    disguise_public_k: int = 0
    # owner 2026-12-31 / 2027-01-01 (the stratified hidden draw,
    # cascade/shared/disguise_hidden.py): one slot category per hidden
    # transform (value / temporal / regime / memory / blend, or "any"),
    # exactly disguise_hidden_k of them; each slot draws a transform of its
    # private manifest category ("disguise_category"), the slots shuffled per
    # settlement, a category with none left falling back to "any". () (the
    # default) = the uniform draw, byte-identical. Box side only.
    disguise_hidden_strata: tuple = ()
    # owner 2027-01-01 (crown integrity, cascade/shared/crown_integrity.py):
    # [lane_d.integrity] coverage / exposure / LOFO / advantage / confirmation,
    # each off | shadow | enforce with its own *_from activation settlement.
    # Main validator only (never a signed field; _JUDGE_SKIP_FIELDS). Lane D
    # enforces through the gate (block = gate_regression, hold / inconclusive
    # = bench_hold with the entry re-queued): states the frozen checkers accept.
    integrity: object = None
    # owner review 2026-12-29 (GPU budget): the SHADOW retro runs once (at the
    # first shadow settlement, retried until complete), then every N > 0
    # settlements; the enforce retro runs once regardless
    disguise_retro_shadow_every: int = 0
    # owner review 2026-12-29: incomplete enforce retro attempts before a chain
    # king with no scores fails its crown (alerted: lane_d_disguise_retro_stuck)
    disguise_retro_max_attempts: int = 8
    # re-audit 4 (2026-12-29, the global backstop): a retro is decided within
    # this many settlements of its first one; at the wall whatever is
    # undecided keeps its original verdict (lane_d_disguise_retro_stuck
    # cause=wall) and the lane un-holds
    disguise_retro_max_boundaries: int = 4
    # re-audit N3: the retro is scored in chunks of copy groups per eval-host
    # call, at most disguise_retro_step_seconds of eval-host time (lock waits
    # included) per settlement, resumed from the box's reply cache next step
    disguise_retro_chunk_groups: int = 4
    disguise_retro_step_seconds: int = 2400
    # owner 2026-12-31 (G1 "self-consistency against Timestral",
    # cascade/shared/disguise.py THE REAL-DATA GUARD): on up to
    # disguise_real_guard_k real public parents of the verdict's copies (first
    # in the block hash's parent rank) each judged model's and KING_D's edge
    # over Timestral on the copies minus its edge on the raw window; would
    # block iff the one-sided LCB of the mean exceeds disguise_real_guard_tau.
    # "off" (default): nothing asked, nothing recorded; "shadow": the eval host
    # also scores Timestral on the raw parents, recorded beside the state and
    # logged (ld_real_guard), never a verdict change. NO "enforce" in lane D:
    # the frozen 09f19baa checker re-derives every cleared verdict from signed
    # data, so a block after a clear would fail it on the other validators.
    # Main validator only, never signed; never the retro.
    disguise_real_guard: str = "off"
    disguise_real_guard_k: int = 1000
    disguise_real_guard_tau: float = 0.05
    # owner 2027-01-01 (cascade/validator/lane_d_prune.py): from the
    # settlement at this boundary on (0 = off, the default: the state is
    # byte-identical), a ``lost`` entry's ``frozen_set`` moves to the
    # content-addressed archive beside the state (``<stem>_frozen_sets/``)
    # and the entry keeps its sha256 commitment (``frozen_set_sha256``).
    # Nothing reads a lost entry's set (it is never judged again) and no
    # released checker reads a frozen set or recomputes a state digest, so
    # the signed reports are unchanged. Main validator only: never signed,
    # never an overlay (netconfig_bounds.RELEASE_ONLY_KEYS), left out of the
    # judge request.
    state_prune_from_block: int = 0
    # Owner 2027-01-01: the public draw weighted by storage
    # (cascade/validator/lane_d_public.py, _storage_picks): no public series is
    # drawn more often than once per this many of its stored values (length x
    # channels), so a bank of B values covers at most B / this many of the
    # drawn windows. 0 = off (the even split, byte for byte). Box side: the
    # eval hosts read the draw the box sends, and a satellite does not
    # re-derive the public windows; the report's signed shape is unchanged
    # (the rule is logged in extensions["public_draw"]). Lane B's
    # public_source = "lane_d_cut" reuses this draw.
    public_min_values_per_window: int = 0
    # Owner 2027-01-01: the BALANCED storage draw (lane_d_public.py,
    # balanced_inclusion), only with public_min_values_per_window > 0; both
    # keys 0 = off (the storage draw byte for byte). public_freq_floor (share
    # of a source's drawn windows) with public_floor_min_values (Vf): each
    # GIFT-Eval frequency class draws at least min(floor * n, its windows at
    # one per Vf stored values), so a tiny class (monthly, weekly) is never
    # drawn more densely than that. Box side like the storage rule
    # (release-only, left out of the judge request; logged in
    # extensions["public_draw"]); lane B's lane_d_cut reuses it.
    public_freq_floor: float = 0.0
    public_floor_min_values: int = 0
    # Owner 2027-01-01 (cascade/validator/lane_d_privacy.py): from this
    # settlement on, the published signed report carries opaque hidden-copy ids
    # (salted per settlement and per copy) and only the public extensions; the
    # real per-copy scores and every diagnostic not needed for public
    # verification go to a private sidecar whose sha256 is signed. 0 = off
    # (every report byte for byte as before). Box side (the main validator
    # signs; satellites never re-derive the redacted fields).
    report_privacy_from_block: int = 0
    # Owner 2027-01-02 ("missing-history mask, default off"): pool_d records
    # which stored history points were missing before its past-only linear
    # fill (``hmask.npz``, pool_d_build --history-mask, bound in
    # metadata.json). From the settlement at boundary >= this block (> 0) the
    # lane D live forecast input carries those points as missing, so the
    # model's observed mask (cascade.eval.pad_mask.observed_context, the
    # path the public half already takes for NaN) masks them; the scoring
    # history (MASE scale) and every target are unchanged, and a target with
    # a gap is still refused at build time. 0 = off (windows, forecasts and
    # report byte for byte as before). Box side (the box tells the eval host
    # in the settle request and refuses a reply without the echo); release-
    # only, never an overlay (netconfig_bounds), left out of the judge record.
    history_mask_from_block: int = 0
    # Owner 2027-01-02 (corpus expansion, cascade/eval/lane_d_public_extra.py):
    # extra historical public sources from the release's registry
    # (data/lane_d/public_extra_sources.toml). In force from the settlement
    # at boundary >= public_extra_from_block > 0 with a non-empty list; ()
    # or 0 = off (draw, keep rule and report byte for byte as before). The
    # extra sources together get floor(public_extra_share * 5000) judged
    # public windows, split evenly, each capped at public_extra_source_cap
    # (public_extra_small_cap below public_extra_small_values stored
    # values), each quota a cap; the base sources are displaced in
    # proportion to their keep with the extras off (keep_plan: RMISC never
    # loses more than its share; owner 2027-01-02). Box
    # side (the eval hosts read the draw and keep rule the box sends; the
    # rule is logged in extensions["public_keep"]["fixed"]); release-only,
    # never an overlay (netconfig_bounds), left out of the judge request.
    public_extra_sources: tuple[str, ...] = ()
    public_extra_from_block: int = 0
    public_extra_share: float = 0.0
    public_extra_source_cap: float = 0.02
    public_extra_small_cap: float = 0.01
    public_extra_small_values: int = 20_700_000
    # Owner 2027-01-02 (publisher balancing, default off): from the settlement
    # at boundary >= public_extra_publisher_balance_from_block > 0 the extra
    # sources' budget is split equally per PUBLISHER (the registry's
    # ``publisher``), then equally over each publisher's sources, under the
    # same per-source caps; 0 = the equal per-source split, byte for byte.
    # Box side, release-only (the fixed quotas are recorded in the keep
    # record, which the checker reads).
    public_extra_publisher_balance_from_block: int = 0
    # Owner 2027-01-02 (the source-registry migration; cascade/shared/
    # lane_d_source_registry.py, docs/LANE_D_REGISTRY_MIGRATION.md): the
    # content-addressed registry of every public source in force. Its ref
    # (<repo>@<revision>) and sha256 are eval DATA keys (overlay-settable, the
    # real_corpus_ref precedent) that a dual-read checker compares with the
    # commitment a lane-d-report/2 carries. Inert alone: nothing reads them
    # while report_registry_from_block = 0, and an older node ignores them.
    public_registry_ref: str = ""
    public_registry_sha256: str = ""
    # From this settlement on the box signs lane-d-report/2 (the registry
    # commitment; public sources from the registry). 0 = off: every report is
    # lane-d-report/1 byte for byte. Release-only (box side, never an
    # overlay). The loader refuses a block > 0 unless the ref, the sha256 and
    # report_registry_ack (= REGISTRY_ACK, stating that every satellite still
    # on a /1-only checker burns lane D's share from that block) are all
    # explicitly configured and the legacy extra-source knobs are off.
    report_registry_from_block: int = 0
    report_registry_ack: str = ""
    # W2e (rev6.18 A3, F4): the public half's weight in the combined score
    # L = (1 - w) L_live + w L_pub (0 = the public half off: not drawn, its
    # point-gain condition not applied) and the per-window ratio clamp
    # [floor, 1 / floor]. Both overlay-settable; no cross-key rule.
    public_weight: float = 0.5
    window_ratio_floor: float = 0.5
    # Rotating external-benchmark gate (§1.3b, D2b).
    gate_suites: tuple[str, ...] = LANE_D_GATE_SUITES
    gate_weights: tuple[tuple[str, float], ...] = tuple((s, 1.0) for s in LANE_D_GATE_SUITES)
    tau_public: float = 0.01
    # Court (§1.4, D7). rev6.23 (owner 2026-11-24): explicit slot weights,
    # KING_D first, one per slot (``1 + reward_prior_kings``), summing to 1;
    # they replace the retired geometric ``king_decay``.
    reward_prior_kings: int = 2
    court_weights: tuple[float, ...] = (0.80, 0.15, 0.05)
    # Owner 2026-12-01 ("miners only stop getting paid when someone beats
    # them"): while a settlement's lane D report is not yet known, the weight
    # vector pays the court of the most recent published settlement at most
    # this many settlements back (0 = never carry: the share burns, the rule
    # before). Older than that, or none ever published: lane D's share burns.
    # A weight-side knob only: not a signed report parameter, not part of the
    # eval host's judge request (lane_d_config_record leaves it out).
    court_carry_max_settlements: int = 2
    # Owner 2026-12-01 (display only): the main validator's full public bench
    # of a lane D king sweeps one suite per settlement; with less allowance
    # left before the pre-settlement guard than this estimate of one suite's
    # sweep (seconds), it is not started (retried next settlement). Never a
    # signed report parameter; left out of the judge request.
    king_bench_suite_estimate_s: float = 1800.0
    # Rate limits, queue and TTLs (D3, D8, A1, A8, A9, B10).
    max_entries_per_settlement: int = 8
    max_open_per_coldkey: int = 2
    max_judged_per_coldkey_per_settlement: int = 2
    max_coldkey_unresolved_settlements: int = 4
    max_reveal_delay_days: int = 14
    max_bench_holds: int = 4
    loser_ttl_eras: int = 4
    max_mirror_lag_hours: float = 6.0
    ready_ttl_blocks: int = 7200
    # Free-form owner notes carried through for the dashboards.
    notes: dict = field(default_factory=dict)

    def crown_bar(self, tenure: int) -> float:
        """rev6.23: the bar a combined LCB must reach to crown at a settlement
        where KING_D (a miner or the house) has held the crown ``tenure``
        lane D settlements: ``d_margin_start`` at tenure 0, falling linearly
        to ``d_margin`` at ``d_margin_warmup_settlements`` and flat after."""
        return lane_d_crown_bar(self.d_margin_start, self.d_margin,
                                self.d_margin_warmup_settlements, tenure)

    def active(self, boundary: int | None) -> bool:
        """Whether the SETTLEMENT at ``boundary`` judges lane D: its era starts
        at or after ``from_block`` (the settlement AT ``from_block`` belongs to
        the era before it, as in lane C) and it is not past ``until_block``."""
        if self.from_block <= 0 or boundary is None:
            return False
        b = int(boundary)
        return b > self.from_block and (self.until_block <= 0 or b <= self.until_block)


def _int(raw: object, name: str, *, lo: int, hi: int | None = None) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"[lane_d] {name} must be an integer; got {raw!r}")
    if raw < lo or (hi is not None and raw > hi):
        span = f">= {lo}" if hi is None else f"in [{lo}, {hi}]"
        raise ValueError(f"[lane_d] {name} must be {span}; got {raw!r}")
    return int(raw)


def _float(raw: object, name: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"[lane_d] {name} must be a number; got {raw!r}")
    return float(raw)


def _public_balance(ld: dict) -> dict:
    """Owner 2027-01-01: ``[lane_d] public_freq_floor`` /
    ``public_floor_min_values`` (the balanced storage draw; both 0 = off),
    only with ``public_min_values_per_window > 0``."""
    floor = _float(ld.get("public_freq_floor", 0.0), "public_freq_floor")
    vf = _int(ld.get("public_floor_min_values", 0), "public_floor_min_values", lo=0, hi=10**12)
    # at most 7 frequency classes, so floors never ask for more than the draw
    if not (math.isfinite(floor) and 0.0 <= floor <= 0.1):
        raise ValueError(f"[lane_d] public_freq_floor must be in [0, 0.1]; got {floor!r}")
    v = ld.get("public_min_values_per_window", 0)
    if floor > 0.0 and not (isinstance(v, int) and v > 0):
        raise ValueError("[lane_d] public_freq_floor needs public_min_values_per_window > 0 "
                         "(the storage draw)")
    if floor > 0.0 and vf < 1:
        raise ValueError("[lane_d] public_freq_floor needs public_floor_min_values >= 1")
    if floor > 0.0 and isinstance(v, int) and vf > v:
        raise ValueError("[lane_d] public_floor_min_values must be <= "
                         "public_min_values_per_window (a floor only relaxes the storage cap)")
    if floor <= 0.0 and vf > 0:
        raise ValueError("[lane_d] public_floor_min_values needs public_freq_floor > 0")
    return {"public_freq_floor": floor, "public_floor_min_values": vf}


# Owner 2027-01-02: arming the extra public sources is refused until the signed
# report can carry them. lane-d-report/1 (frozen; every released satellite
# validates it, ld_schema = burn) closes public.sources[].source to
# {gift_eval_pretrain, rmisc}, pins revision to a 40-hex HF commit and closes
# verdicts[].sources to {live, gift_eval_pretrain, rmisc}: a settlement with an
# extra source in force fails closed at the box's own report validation
# (tests/accept/w_hz/test_lane_d_public_extra.py). The carriage (a report
# schema the satellites accept, or the private-stratum path) is an owner
# decision; until it ships, only block 0 parses.
EXTRA_ARMING_BLOCKED = ("[lane_d] public_extra_from_block > 0 is refused: the signed report "
                        "(lane-d-report/1) cannot carry an extra public source yet (source enum, "
                        "revision pattern, verdict source names); the carriage is pending")


def _extra_activation_guard(start: int) -> None:
    raise ValueError(EXTRA_ARMING_BLOCKED)


def _public_extra(ld: dict) -> dict:
    """Owner 2027-01-02: the extra historical public sources (all default
    off). Names must be the release registry's licence-clear sources; the
    share in [0, 0.30]; each cap in (0, 0.30] with small cap <= source cap."""
    raw = ld.get("public_extra_sources", [])
    if not isinstance(raw, (list, tuple)) or not all(isinstance(x, str) and x for x in raw) \
            or len(set(raw)) != len(raw):
        raise ValueError("[lane_d] public_extra_sources must be a list of distinct names")
    start = _int(ld.get("public_extra_from_block", 0), "public_extra_from_block", lo=0)
    share = _float(ld.get("public_extra_share", 0.0), "public_extra_share")
    cap = _float(ld.get("public_extra_source_cap", 0.02), "public_extra_source_cap")
    small = _float(ld.get("public_extra_small_cap", 0.01), "public_extra_small_cap")
    small_v = _int(ld.get("public_extra_small_values", 20_700_000),
                   "public_extra_small_values", lo=0, hi=10**13)
    balance = _int(ld.get("public_extra_publisher_balance_from_block", 0),
                   "public_extra_publisher_balance_from_block", lo=0)
    for name, v, lo in (("public_extra_share", share, 0.0), ("public_extra_source_cap", cap, 1e-9),
                        ("public_extra_small_cap", small, 1e-9)):
        if not (math.isfinite(v) and lo <= v <= 0.30):
            raise ValueError(f"[lane_d] {name} must be in [{lo:g}, 0.30]; got {v!r}")
    if small > cap:
        raise ValueError("[lane_d] public_extra_small_cap must be <= public_extra_source_cap")
    if raw:
        from ...eval.lane_d_public_extra import extra_sources

        reg = extra_sources()
        bad = [n for n in raw if n not in reg or reg[n].licence.get("verdict") != "clear"]
        if bad:
            raise ValueError(f"[lane_d] public_extra_sources: {bad} not licence-clear sources of "
                             "data/lane_d/public_extra_sources.toml")
        if start > 0 and share <= 0.0:
            raise ValueError("[lane_d] public_extra_from_block > 0 needs public_extra_share > 0")
    if start > 0:
        _extra_activation_guard(start)
    return {"public_extra_sources": tuple(raw), "public_extra_from_block": start,
            "public_extra_share": share, "public_extra_source_cap": cap,
            "public_extra_small_cap": small, "public_extra_small_values": small_v,
            "public_extra_publisher_balance_from_block": balance}


# Owner 2027-01-02 (the source-registry migration, activation disabled): the
# exact words an operator types to arm lane-d-report/2. A satellite that still
# runs a /1-only checker (09f19baa, 890fe6d1, 0445a442) burns lane D's share
# on every /2 report (ld_schema), so arming is a deliberate, stated act, never
# a default and never an overlay.
REGISTRY_ACK = "lane-d-report/2 burns lane D on every satellite still on a /1-only checker"
REGISTRY_ARMING_REFUSED = (
    "[lane_d] report_registry_from_block > 0 is refused unless public_registry_ref "
    "(<repo>@<revision>), public_registry_sha256 (64 hex) and report_registry_ack = "
    "REGISTRY_ACK are all configured and public_extra_from_block = 0 "
    "(docs/LANE_D_REGISTRY_MIGRATION.md)")


def _registry(ld: dict, extra_from_block: int) -> dict:
    """Owner 2027-01-02: the source-registry knobs (all default off)."""
    from ..lane_d_source_registry import is_ref, is_sha

    ref = ld.get("public_registry_ref", "")
    sha = ld.get("public_registry_sha256", "")
    ack = ld.get("report_registry_ack", "")
    if not isinstance(ref, str) or (ref and not is_ref(ref)):
        raise ValueError(f"[lane_d] public_registry_ref must be '' or <repo>@<revision>; "
                         f"got {ref!r}")
    if not isinstance(sha, str) or (sha and not is_sha(sha)):
        raise ValueError(f"[lane_d] public_registry_sha256 must be '' or 64 lower-case hex; "
                         f"got {sha!r}")
    if bool(ref) != bool(sha):
        raise ValueError("[lane_d] public_registry_ref and public_registry_sha256 are set "
                         "together or not at all")
    if not isinstance(ack, str):
        raise ValueError("[lane_d] report_registry_ack must be a string")
    start = _int(ld.get("report_registry_from_block", 0), "report_registry_from_block", lo=0)
    if start > 0 and not (ref and sha and ack == REGISTRY_ACK and int(extra_from_block) == 0):
        raise ValueError(REGISTRY_ARMING_REFUSED)
    return {"public_registry_ref": ref, "public_registry_sha256": sha,
            "report_registry_from_block": start, "report_registry_ack": ack}


def _king_bench_estimate(raw: object) -> float:
    """``[lane_d] king_bench_suite_estimate_s``: seconds in [60, 86400]."""
    v = _float(raw, "king_bench_suite_estimate_s")
    if not (math.isfinite(v) and 60.0 <= v <= 86400.0):
        raise ValueError(f"[lane_d] king_bench_suite_estimate_s must be in [60, 86400]; "
                         f"got {raw!r}")
    return v


def _open_unit(raw: object, name: str) -> float:
    """A float in (0, 1)."""
    v = _float(raw, name)
    if not 0.0 < v < 1.0:
        raise ValueError(f"[lane_d] {name} must be in (0, 1); got {raw!r}")
    return v


def _half_open_unit(raw: object, name: str) -> float:
    """A float in (0, 1]."""
    v = _float(raw, name)
    if not 0.0 < v <= 1.0:
        raise ValueError(f"[lane_d] {name} must be in (0, 1]; got {raw!r}")
    return v


def _names(raw: object, name: str) -> tuple[str, ...]:
    """A non-empty list of unique non-empty strings."""
    if (not isinstance(raw, (list, tuple)) or not raw
            or not all(isinstance(x, str) and x.strip() for x in raw)
            or len(set(raw)) != len(raw)):
        raise ValueError(f"[lane_d] {name} must be a non-empty list of unique non-empty "
                         f"strings; got {raw!r}")
    return tuple(raw)


def _contexts(raw: object) -> tuple[int, ...]:
    if (not isinstance(raw, (list, tuple)) or not raw
            or not all(type(c) is int and c in LANE_D_CONTEXTS for c in raw)
            or len(set(raw)) != len(raw)):
        raise ValueError(f"[lane_d] contexts must be a non-empty list of unique values from "
                         f"{list(LANE_D_CONTEXTS)} (cap {LANE_D_MAX_CONTEXT}); got {raw!r}")
    return tuple(int(c) for c in raw)


def _bands(raw: object) -> tuple[str, ...]:
    """``horizon_bands``: unique names from :data:`LANE_D_HORIZON_BANDS`, in
    that order; ``[]`` = the fixed ``horizon`` rule."""
    if not isinstance(raw, list | tuple) or not all(isinstance(b, str) for b in raw):
        raise ValueError(f"[lane_d] horizon_bands must be a list of names; got {raw!r}")
    bad = sorted(set(raw) - set(LANE_D_HORIZON_BANDS))
    if bad or len(set(raw)) != len(raw):
        raise ValueError(f"[lane_d] horizon_bands {list(raw)!r}: unique names from "
                         f"{list(LANE_D_HORIZON_BANDS)}")
    return tuple(b for b in LANE_D_HORIZON_BANDS if b in set(raw))


def _dtypes(raw: object) -> tuple[str, ...]:
    if (not isinstance(raw, (list, tuple)) or not raw
            or not all(isinstance(d, str) and d in LANE_D_DTYPES for d in raw)
            or len(set(raw)) != len(raw)):
        raise ValueError(f"[lane_d] dtypes must be a non-empty subset of {list(LANE_D_DTYPES)} "
                         f"(D14: BF16 only); got {raw!r}")
    return tuple(raw)


def _gate_weights(raw: object, suites: tuple[str, ...]) -> tuple[tuple[str, float], ...]:
    """``{suite = weight}`` over ``gate_suites`` (absent ⇒ equal over them),
    held as ``(suite, weight)`` pairs in ``gate_suites`` order."""
    if raw is None:
        return tuple((s, 1.0) for s in suites)
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"[lane_d] gate_weights must be a table suite -> weight; got {raw!r}")
    unknown = sorted(str(k) for k in raw if k not in suites)
    if unknown:
        raise ValueError(f"[lane_d] gate_weights names {unknown}, not in gate_suites "
                         f"{list(suites)}")
    out = []
    for s in suites:
        if s not in raw:
            continue
        w = _float(raw[s], f"gate_weights.{s}")
        if w < 0.0:
            raise ValueError(f"[lane_d] gate_weights.{s} must be >= 0; got {w!r}")
        out.append((s, w))
    if sum(w for _, w in out) <= 0.0:
        raise ValueError("[lane_d] gate_weights must have a positive sum")
    return tuple(out)


def _court_weights(raw: object, reward_prior_kings: int) -> tuple[float, ...]:
    """rev6.23: one finite weight >= 0 per court slot (KING_D, then
    ``reward_prior_kings`` prior kings), summing to 1 within 1e-9."""
    want = 1 + int(reward_prior_kings)
    if not isinstance(raw, (list, tuple)) or len(raw) != want:
        raise ValueError(f"[lane_d] court_weights must be a list of {want} numbers "
                         f"(1 + reward_prior_kings); got {raw!r}")
    out = []
    for i, w in enumerate(raw):
        v = _float(w, f"court_weights[{i}]")
        if not math.isfinite(v) or v < 0.0:
            raise ValueError(f"[lane_d] court_weights[{i}] must be a finite number >= 0; "
                             f"got {w!r}")
        out.append(v)
    if abs(math.fsum(out) - 1.0) > 1e-9:
        raise ValueError(f"[lane_d] court_weights must sum to 1 (within 1e-9); got "
                         f"{math.fsum(out)!r}")
    return tuple(out)


LANE_D_AUG_MODES = ("off", "shadow", "enforce")
LANE_D_AUG_FAMILIES = ("tsmix", "tirex", "mvmix")   # = cascade.shared.aug_transforms.FAMILIES


def _aug_guard(ld: dict) -> dict:
    """The augmentation guard's ``aug_*`` keys (owner 2026-12-26), parsed
    and range-checked; absent keys take the field defaults."""
    mode = ld.get("aug_guard_mode", "off")
    if mode not in LANE_D_AUG_MODES:
        raise ValueError(f"[lane_d] aug_guard_mode must be one of {LANE_D_AUG_MODES}; "
                         f"got {mode!r}")
    fams = ld.get("aug_families", list(LANE_D_AUG_FAMILIES))
    if not isinstance(fams, (list, tuple)) or not fams \
            or any(not isinstance(f, str) for f in fams):
        raise ValueError(f"[lane_d] aug_families must be a non-empty list of names; got "
                         f"{fams!r}")
    bad = sorted(set(fams) - set(LANE_D_AUG_FAMILIES))
    if bad or len(set(fams)) != len(fams):
        raise ValueError(f"[lane_d] aug_families: unknown or repeated {bad or list(fams)} "
                         f"(known {list(LANE_D_AUG_FAMILIES)})")
    div = _float(ld.get("aug_credit_div", 0.85), "aug_credit_div")
    if not 0.0 < div <= 1.0:
        raise ValueError(f"[lane_d] aug_credit_div must be in (0, 1]; got {div!r}")
    n = _int(ld.get("aug_windows", 1000), "aug_windows", lo=1, hi=5000)
    floor = _int(ld.get("aug_min_windows", 300), "aug_min_windows", lo=1)
    if floor > n:
        raise ValueError(f"[lane_d] aug_min_windows={floor} must be <= aug_windows={n}")
    return {"aug_guard_mode": str(mode), "aug_windows": n,
            "aug_families": tuple(str(f) for f in fams), "aug_credit_div": div,
            "aug_min_windows": floor}


LANE_D_AUG_ADAPTIVE_MODES = ("off", "shadow")


def _aug_adaptive(ld: dict) -> dict:
    """The adaptive augmentation guard's keys (owner 2026-12-28), parsed and
    range-checked; absent keys take the field defaults. ``shadow`` without
    ``aug_private_dir`` is accepted and runs nothing (logged at request time):
    a config typo never stops the validator."""
    mode = ld.get("aug_adaptive_mode", "off")
    if mode not in LANE_D_AUG_ADAPTIVE_MODES:
        raise ValueError(f"[lane_d] aug_adaptive_mode must be one of "
                         f"{LANE_D_AUG_ADAPTIVE_MODES}; got {mode!r}")
    d = ld.get("aug_private_dir", "")
    if not isinstance(d, str) or (d and not d.startswith("/")):
        raise ValueError(f"[lane_d] aug_private_dir must be an absolute path or \"\"; got {d!r}")

    def unit(name: str, default: float, hi: float) -> float:
        v = _float(ld.get(name, default), name)
        if not 0.0 < v <= hi:
            raise ValueError(f"[lane_d] {name} must be in (0, {hi}]; got {v!r}")
        return v

    return {"aug_adaptive_mode": str(mode), "aug_private_dir": d,
            "aug_adaptive_draw": _int(ld.get("aug_adaptive_draw", 4), "aug_adaptive_draw",
                                      lo=1, hi=10),
            "aug_adaptive_windows": _int(ld.get("aug_adaptive_windows", 600),
                                         "aug_adaptive_windows", lo=1, hi=5000),
            "aug_heldback_size": _int(ld.get("aug_heldback_size", 3), "aug_heldback_size",
                                      lo=0, hi=20),
            "aug_reserve_size": _int(ld.get("aug_reserve_size", 6), "aug_reserve_size",
                                     lo=0, hi=200),
            "aug_entry_edge_move": unit("aug_entry_edge_move", 0.05, 1.0),
            "aug_entry_stability": unit("aug_entry_stability", 0.10, 1.0),
            "aug_entry_min_cuts": _int(ld.get("aug_entry_min_cuts", 2), "aug_entry_min_cuts",
                                       lo=1, hi=20),
            "aug_entry_min_full_cuts": _int(ld.get("aug_entry_min_full_cuts", 1),
                                            "aug_entry_min_full_cuts", lo=1, hi=20),
            "aug_learned_rise": unit("aug_learned_rise", 0.25, 10.0),
            "aug_broken_retention": unit("aug_broken_retention", 0.25, 1.0),
            "aug_broken_settlements": _int(ld.get("aug_broken_settlements", 3),
                                           "aug_broken_settlements", lo=1, hi=100),
            "aug_gaming_alert": unit("aug_gaming_alert", 0.05, 1.0),
            "aug_honest_panel": _honest_panel(ld.get("aug_honest_panel"))}


def _integrity(ld: dict):
    """``[lane_d.integrity]`` (owner 2027-01-01, crown integrity; absent = every
    mechanism off)."""
    from ..crown_integrity import parse_integrity

    if ld.get("integrity") is None:
        return None                              # absent: the pre-integrity config, byte for byte
    ic = parse_integrity(ld.get("integrity"), "lane_d")
    if ic.real_guard_mode != "off" and ld.get("disguise_real_guard", "off") == "off":
        raise ValueError("[lane_d.integrity] real_guard_mode needs disguise_real_guard = "
                         "\"shadow\" (the guard is computed there)")
    return ic


def _disguise(ld: dict) -> dict:
    """The disguised public half's keys (owner 2026-12-28 ~23:40; the duel
    rule 2026-12-29 ~13:00), parsed and guarded (:mod:`cascade.shared.disguise`)."""
    from ..disguise import (
        ALL_WINDOWS,
        DEFAULT_FAMILIES,
        DEFAULT_PER_FAMILY,
        DISGUISE_MARGIN,
        HIDDEN_K,
        MAX_WINDOWS_PER_FAMILY,
        RETRO_SEEDS,
        check_families,
        check_floor_reference,
        check_groups,
        check_hidden_k,
        check_hidden_strata,
        check_margin,
        check_mode,
        check_retro_seeds,
    )

    guard = ld.get("disguise_real_guard", "off")
    if guard == "enforce":
        # owner 2026-12-31: shadow only in lane D (the frozen checker)
        raise ValueError("[lane_d] disguise_real_guard = \"enforce\" is not the lane D "
                         "switch: keep disguise_real_guard = \"shadow\" (it computes the "
                         "guard) and set [lane_d.integrity] real_guard_mode = \"enforce\" "
                         "(owner 2027-01-01: a block joins the gate as a folded regression, "
                         "a signed state the frozen satellite checkers accept)")
    try:
        mode = check_mode(ld.get("disguise_mode", "off"))
        # owner 2026-12-31: [] (no public family) with disguise_hidden_k >= 1;
        # disguise_public_k of them drawn per settlement (0 = all)
        fams = check_families(ld.get("disguise_families", list(DEFAULT_FAMILIES)),
                              allow_empty=True)
        ref = check_floor_reference(ld.get("disguise_floor_reference", "timestral-209m"))
        margin = check_margin(ld.get("disguise_margin", DISGUISE_MARGIN))
        hidden_k = check_hidden_k(ld.get("disguise_hidden_k", HIDDEN_K))
        public_k = ld.get("disguise_public_k", 0)
        check_groups(fams, public_k, hidden_k)
        # owner 2026-12-31 / 2027-01-01: [] = the uniform hidden draw
        strata = check_hidden_strata(ld.get("disguise_hidden_strata", []), hidden_k)
        seeds = check_retro_seeds(ld.get("disguise_retro_seeds", RETRO_SEEDS))
        guard, guard_k, guard_tau = _real_guard(ld, guard)
    except ValueError as e:
        raise ValueError(f"[lane_d] {e}") from e
    if mode != "off" and not ref:
        raise ValueError("[lane_d] disguise_mode shadow / enforce needs "
                         "disguise_floor_reference (the statistic is in its units)")
    # disguise_hidden_k > 0 without a usable private dir / salt is refused at
    # RUNTIME (fail closed, retried; never a public-only stand-in)
    # The enforce bar / clip agreement with the satellites (d_margin_start =
    # d_margin = disguise_margin, window_ratio_floor = 0.5) is checked on the
    # EFFECTIVE config at each settlement (lane_d_disguise.bar_problem): the
    # base file's d_margin is overlaid (live-seq overlays set 0.03).
    # owner 2026-12-29: 0 = every kept public window (the default), > 0 a cap
    n = _int(ld.get("disguise_windows_per_family", DEFAULT_PER_FAMILY),
             "disguise_windows_per_family",
             lo=0, hi=MAX_WINDOWS_PER_FAMILY)
    lo = _int(ld.get("disguise_min_per_family", 100), "disguise_min_per_family", lo=1)
    if n != ALL_WINDOWS and lo > n:
        raise ValueError(f"[lane_d] disguise_min_per_family={lo} must be <= "
                         f"disguise_windows_per_family={n}")
    live = ld.get("disguise_floor_live", True)
    if not isinstance(live, bool):
        raise ValueError(f"[lane_d] disguise_floor_live must be a bool; got {live!r}")
    return {"disguise_mode": mode, "disguise_windows_per_family": n,
            "disguise_min_per_family": lo, "disguise_families": fams,
            "disguise_floor_reference": ref, "disguise_floor_live": live,
            "disguise_margin": margin, "disguise_hidden_k": hidden_k,
            "disguise_public_k": int(public_k), "disguise_hidden_strata": strata,
            "disguise_retro_seeds": seeds,
            "disguise_retro_shadow_every": _int(ld.get("disguise_retro_shadow_every", 0),
                                                "disguise_retro_shadow_every", lo=0,
                                                hi=10_000),
            "disguise_retro_max_attempts": _int(ld.get("disguise_retro_max_attempts", 8),
                                                "disguise_retro_max_attempts", lo=1,
                                                hi=1_000),
            "disguise_retro_max_boundaries": _int(ld.get("disguise_retro_max_boundaries", 4),
                                                  "disguise_retro_max_boundaries", lo=1,
                                                  hi=1_000),
            "disguise_retro_chunk_groups": _int(ld.get("disguise_retro_chunk_groups", 4),
                                                "disguise_retro_chunk_groups", lo=1, hi=64),
            "disguise_retro_step_seconds": _int(ld.get("disguise_retro_step_seconds", 2400),
                                                "disguise_retro_step_seconds", lo=60,
                                                hi=10_800),
            "disguise_real_guard": guard, "disguise_real_guard_k": guard_k,
            "disguise_real_guard_tau": guard_tau}


def _real_guard(ld: dict, guard) -> tuple:
    """``(disguise_real_guard, _k, _tau)`` (owner 2026-12-31): the defaults
    when no key is set (nothing imported), else checked
    (:mod:`cascade.shared.disguise_real_guard`)."""
    keys = ("disguise_real_guard", "disguise_real_guard_k", "disguise_real_guard_tau")
    if not any(k in ld for k in keys):
        return "off", 1000, 0.05
    from ..disguise_real_guard import (
        REAL_GUARD_K,
        REAL_GUARD_TAU,
        check_real_guard_k,
        check_real_guard_mode,
        check_real_guard_tau,
    )

    return (check_real_guard_mode(guard, allowed=("off", "shadow")),
            check_real_guard_k(ld.get("disguise_real_guard_k", REAL_GUARD_K)),
            check_real_guard_tau(ld.get("disguise_real_guard_tau", REAL_GUARD_TAU)))


def _honest_panel(raw) -> tuple:
    """``aug_honest_panel``: absent = the default panel; else a list of
    built-in pin names / pin tables (:func:`cascade.shared.aug_panel.resolve`)."""
    if raw is None:
        return DEFAULT_PANEL
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"[lane_d] aug_honest_panel must be a list; got {raw!r}")
    try:
        return resolve(raw)
    except ValueError as e:
        raise ValueError(f"[lane_d] {e}") from e


def parse_lane_d(raw: object, *, era_blocks_at: Callable[[int], int] | None = None
                 ) -> LaneDConfig:
    """Parse + guard ``[lane_d]`` (absent table ⇒ the defaults, never active).

    ``era_blocks_at(block)`` is the era length on the grid in force at
    ``block`` (the loader passes it): an armed ``from_block`` and a set
    ``until_block`` must be era boundaries on it, with ``until_block`` after
    ``from_block``. Without it (a bare call) only those orderings are checked."""
    ld = raw if isinstance(raw, dict) else {}

    def on_era(name: str, block: int) -> None:
        era = max(1, int(era_blocks_at(block))) if era_blocks_at is not None else 1
        if block % era:
            raise ValueError(f"[lane_d] {name}={block} must be an era boundary "
                             f"(a multiple of {era})")

    fb = _int(ld.get("from_block", 0), "from_block", lo=0)
    if fb:
        on_era("from_block", fb)
    ub = _int(ld.get("until_block", 0), "until_block", lo=0)
    if ub:
        if ub <= fb:
            raise ValueError(f"[lane_d] until_block={ub} must follow from_block={fb}")
        on_era("until_block", ub)
    share = _float(ld.get("share", 0.0), "share")
    if not 0.0 <= share < 1.0:
        raise ValueError(f"[lane_d] share must be in [0, 1); got {share!r}")
    takes = ld.get("takes_from", "lane_b")
    if takes not in LANE_D_TAKES_FROM:
        raise ValueError(f"[lane_d] takes_from must be one of {LANE_D_TAKES_FROM}; got {takes!r}")
    rem = ld.get("remainder", "burn")
    if rem not in LANE_D_REMAINDERS:
        raise ValueError(f"[lane_d] remainder must be one of {LANE_D_REMAINDERS}; got {rem!r}")

    contexts = _contexts(ld.get("contexts", list(LANE_D_CONTEXTS)))
    horizon = _int(ld.get("horizon", 64), "horizon", lo=1, hi=LANE_D_MAX_HORIZON)
    dtypes = _dtypes(ld.get("dtypes", list(LANE_D_DTYPES)))
    bands = _bands(ld.get("horizon_bands", list(LANE_D_HORIZON_BANDS)))
    max_h = _int(ld.get("max_horizon", LANE_D_MAX_BAND_HORIZON), "max_horizon", lo=32,
                 hi=LANE_D_MAX_BAND_HORIZON)
    if max_h % 32:
        raise ValueError(f"[lane_d] max_horizon={max_h} must be a multiple of the 32-point patch")
    if bands and max_h < horizon:
        raise ValueError(f"[lane_d] max_horizon={max_h} must be >= horizon={horizon}")
    slots = _int(ld.get("band_slots", 1), "band_slots", lo=1, hi=64)
    min_cell = _int(ld.get("min_cell_windows", 50), "min_cell_windows", lo=1)
    live_mc = ld.get("live_multichannel", False)
    if not isinstance(live_mc, bool):
        raise ValueError(f"[lane_d] live_multichannel must be a bool; got {live_mc!r}")
    fwd = _float(ld.get("forward_margin_hours", 0.0), "forward_margin_hours")
    if fwd < 0.0:
        raise ValueError(f"[lane_d] forward_margin_hours must be >= 0; got {fwd!r}")
    delay = _float(ld.get("eval_delay_hours", 6.0), "eval_delay_hours")
    if not math.isfinite(delay) or delay < 0.0:
        raise ValueError(f"[lane_d] eval_delay_hours must be >= 0; got {delay!r}")
    if fwd > delay:
        # rev6.14 (a): b <= j, else judging could start before a fresh point exists.
        raise ValueError(f"[lane_d] forward_margin_hours ({fwd}) must be <= eval_delay_hours "
                         f"({delay})")
    lag = _float(ld.get("max_mirror_lag_hours", 6.0), "max_mirror_lag_hours")
    if lag <= 0.0:
        raise ValueError(f"[lane_d] max_mirror_lag_hours must be > 0; got {lag!r}")
    tau = _float(ld.get("tau_public", 0.01), "tau_public")
    if not 0.0 <= tau < 1.0:
        raise ValueError(f"[lane_d] tau_public must be in [0, 1); got {tau!r}")
    suites = _names(ld.get("gate_suites", list(LANE_D_GATE_SUITES)), "gate_suites")
    gate_w = _gate_weights(ld.get("gate_weights"), suites)

    # W2e keys and their cross-key checks (re-run at every overlay adoption:
    # netconfig.validate_overlay rebuilds the merged config through here).
    min_windows = _int(ld.get("min_windows", 1000), "min_windows", lo=1)
    d_margin = _open_unit(ld.get("d_margin", 0.01), "d_margin")
    # rev6.23: the tenure-decaying crown bar; ``d_margin`` is its end.
    d_start = _open_unit(ld.get("d_margin_start", 0.03), "d_margin_start")
    if d_margin > d_start:
        raise ValueError(f"[lane_d] d_margin={d_margin} (the bar's end) must be <= "
                         f"d_margin_start={d_start} (rev6.23)")
    d_warmup = _int(ld.get("d_margin_warmup_settlements", 32),
                    "d_margin_warmup_settlements", lo=1)
    rpk = _int(ld.get("reward_prior_kings", 2), "reward_prior_kings", lo=0)
    court_w = _court_weights(ld.get("court_weights", [0.80, 0.15, 0.05]), rpk)
    embargo = _float(ld.get("embargo_hours", 48.0), "embargo_hours")
    if embargo < 0.0:
        raise ValueError(f"[lane_d] embargo_hours must be >= 0; got {embargo!r}")
    max_windows = _int(ld.get("max_windows_per_settlement", 5000),
                       "max_windows_per_settlement", lo=1)
    if max_windows < min_windows:
        raise ValueError(f"[lane_d] max_windows_per_settlement={max_windows} must be >= "
                         f"min_windows={min_windows}")
    fresh = _float(ld.get("min_fresh_window_share", 0.2), "min_fresh_window_share")
    if not 0.0 <= fresh <= 1.0:
        raise ValueError(f"[lane_d] min_fresh_window_share must be in [0, 1]; got {fresh!r}")
    unseen = _float(ld.get("min_unseen_window_share", 1.0), "min_unseen_window_share")
    if not 0.0 < unseen <= 1.0:
        raise ValueError(f"[lane_d] min_unseen_window_share must be in (0, 1]; got {unseen!r}")
    # rev6.18 A3 (F4): the public half's weight, range [0, 1), and the
    # per-window ratio clamp floor, range (0, 1). Not tied to any other key
    # (D24: the backtest cap and its loader inequality are deleted).
    public_weight = _float(ld.get("public_weight", 0.5), "public_weight")
    if not 0.0 <= public_weight < 1.0:
        raise ValueError(f"[lane_d] public_weight must be in [0, 1); got {public_weight!r}")
    ratio_floor = _open_unit(ld.get("window_ratio_floor", 0.5), "window_ratio_floor")
    notes = ld.get("notes", {})
    extra = _public_extra(ld)
    registry = _registry(ld, extra["public_extra_from_block"])
    from ..rules_menu import parse_lane_menu

    family, curve = parse_lane_menu("lane_d", ld)
    return LaneDConfig(
        test_family=family, pay_curve=curve,
        from_block=fb, until_block=ub, share=share, takes_from=takes, remainder=rem,
        contexts=contexts, horizon=horizon, dtypes=dtypes,
        horizon_bands=bands, max_horizon=max_h, band_slots=slots, min_cell_windows=min_cell,
        live_multichannel=live_mc,
        forward_margin_hours=fwd, eval_delay_hours=delay,
        min_windows=min_windows,
        min_clusters=_int(ld.get("min_clusters", 20), "min_clusters", lo=1),
        min_long_series=_int(ld.get("min_long_series", 300), "min_long_series", lo=0),
        max_source_share=_half_open_unit(ld.get("max_source_share", 0.25), "max_source_share"),
        d_margin=d_margin,
        alpha=_open_unit(ld.get("alpha", 0.05), "alpha"),
        bootstrap_B=_int(ld.get("bootstrap_B", 10_000), "bootstrap_B", lo=100),
        embargo_hours=embargo, max_windows_per_settlement=max_windows,
        min_fresh_window_share=fresh, min_unseen_window_share=unseen,
        guard_windows=_int(ld.get("guard_windows", 0), "guard_windows", lo=0),
        guard_pool_max_block=_int(ld.get("guard_pool_max_block", 9_587_260),
                                  "guard_pool_max_block", lo=0),
        guard_per_feed=_int(ld.get("guard_per_feed", 12), "guard_per_feed", lo=1),
        **_aug_guard(ld),
        **_aug_adaptive(ld),
        **_disguise(ld),
        integrity=_integrity(ld),
        state_prune_from_block=_int(ld.get("state_prune_from_block", 0),
                                    "state_prune_from_block", lo=0),
        public_min_values_per_window=_int(ld.get("public_min_values_per_window", 0),
                                          "public_min_values_per_window", lo=0,
                                          hi=10**12),
        **_public_balance(ld),
        report_privacy_from_block=_int(ld.get("report_privacy_from_block", 0),
                                       "report_privacy_from_block", lo=0),
        history_mask_from_block=_int(ld.get("history_mask_from_block", 0),
                                     "history_mask_from_block", lo=0),
        **extra,
        **registry,
        public_weight=public_weight,
        window_ratio_floor=ratio_floor,
        gate_suites=suites, gate_weights=gate_w, tau_public=tau,
        d_margin_start=d_start, d_margin_warmup_settlements=d_warmup,
        reward_prior_kings=rpk, court_weights=court_w,
        court_carry_max_settlements=_int(ld.get("court_carry_max_settlements", 2),
                                         "court_carry_max_settlements", lo=0, hi=64),
        king_bench_suite_estimate_s=_king_bench_estimate(
            ld.get("king_bench_suite_estimate_s", 1800.0)),
        max_entries_per_settlement=_int(ld.get("max_entries_per_settlement", 8),
                                        "max_entries_per_settlement", lo=1),
        max_open_per_coldkey=_int(ld.get("max_open_per_coldkey", 2),
                                  "max_open_per_coldkey", lo=1),
        max_judged_per_coldkey_per_settlement=_int(
            ld.get("max_judged_per_coldkey_per_settlement", 2),
            "max_judged_per_coldkey_per_settlement", lo=1),
        max_coldkey_unresolved_settlements=_int(
            ld.get("max_coldkey_unresolved_settlements", 4),
            "max_coldkey_unresolved_settlements", lo=1),
        max_reveal_delay_days=_int(ld.get("max_reveal_delay_days", 14),
                                   "max_reveal_delay_days", lo=1),
        max_bench_holds=_int(ld.get("max_bench_holds", 4), "max_bench_holds", lo=0),
        loser_ttl_eras=_int(ld.get("loser_ttl_eras", 4), "loser_ttl_eras", lo=0),
        max_mirror_lag_hours=lag,
        ready_ttl_blocks=_int(ld.get("ready_ttl_blocks", 7200), "ready_ttl_blocks", lo=1),
        notes=dict(notes) if isinstance(notes, dict) else {},
    )


def court_carry_boundaries(round_cfg, boundary: int, max_settlements: int) -> list[int]:
    """The settlement boundaries before ``boundary`` whose published lane D
    court a vector at ``boundary`` may carry while ``boundary``'s own report
    is not yet known, newest first: at most ``max_settlements`` of them
    (``[lane_d] court_carry_max_settlements``), each the previous boundary on
    the grid in force just before the later one (a cadence change is
    honoured). One function, so the weight fold and the audit agree."""
    from .rounds import effective_epoch_blocks

    out: list[int] = []
    b = int(boundary)
    for _ in range(max(0, int(max_settlements))):
        if b <= 0:
            break
        eb = max(1, int(effective_epoch_blocks(round_cfg, b - 1)))
        b = (b - 1) // eb * eb
        out.append(b)
    return out


# ── rev6.18 B5: the qualified lane D scoring environments ────────────────────
#
# The list is a committed file (``deploy/laned/scoring_envs.toml``), not a
# chain.toml / overlay key: adding an environment is a release (PR + owner
# merge) and its ``from_block`` activates it, so every validator holds the
# entry before any report names it. Stdlib only: the audit imports these.

SCORING_ENVS_FILE = "deploy/laned/scoring_envs.toml"
SCORING_ENV_STATUSES = ("qualified", "candidate")
SCORING_ENV_KEYS = frozenset({"name", "status", "from_block", "until_block", "lock",
                              "lock_sha256", "torch_build", "gpu_models", "driver_min",
                              "driver_max", "evidence"})
# The report's ``host`` record (B7): exactly these keys.
HOST_KEYS = ("env", "gpu_model", "driver", "torch_build", "fingerprint", "identity")
_HEX64 = frozenset("0123456789abcdef")


class ScoringEnvError(ValueError):
    """The scoring environment list is unreadable or malformed."""


@dataclass(frozen=True)
class ScoringEnv:
    """One ``[[env]]`` of the scoring environment list (B5)."""

    name: str
    status: str
    from_block: int
    until_block: int
    lock: str
    lock_sha256: str
    torch_build: str
    gpu_models: tuple[str, ...]
    driver_min: str
    driver_max: str
    evidence: str

    def qualified_at(self, boundary: int) -> bool:
        """May this environment score the settlement at ``boundary``?"""
        b = int(boundary)
        return (self.status == "qualified" and b > self.from_block
                and (self.until_block <= 0 or b <= self.until_block))


def driver_version(raw: object) -> tuple[int, ...] | None:
    """``"580.65.06"`` -> ``(580, 65, 6)``; ``None`` for anything else."""
    if not isinstance(raw, str) or not raw:
        return None
    parts = raw.strip().split(".")
    if not all(p.isdigit() for p in parts):
        return None
    return tuple(int(p) for p in parts)


def _is_hex64(v: object) -> bool:
    return isinstance(v, str) and len(v) == 64 and set(v) <= _HEX64


def _env_name_ok(v: object) -> bool:
    ok = set("abcdefghijklmnopqrstuvwxyz0123456789._-")
    return isinstance(v, str) and bool(v) and v[0].isalnum() and set(v) <= ok and v == v.lower()


def parse_scoring_envs(raw: object) -> tuple[ScoringEnv, ...]:
    """The ``[[env]]`` entries of a parsed scoring environment list (B5).
    Raises :class:`ScoringEnvError` on any defect (fail closed)."""
    def bad(why: str):
        raise ScoringEnvError(f"scoring envs: {why}")

    if not isinstance(raw, dict) or set(raw) != {"env"} or not isinstance(raw["env"], list) \
            or not raw["env"]:
        bad("the file must hold exactly a non-empty [[env]] list")
    out, names = [], set()
    for i, e in enumerate(raw["env"]):
        if not isinstance(e, dict) or set(e) != SCORING_ENV_KEYS:
            got = sorted(e) if isinstance(e, dict) else type(e).__name__
            bad(f"env[{i}] keys {got} != {sorted(SCORING_ENV_KEYS)}")
        name = e["name"]
        if not _env_name_ok(name) or name in names:
            bad(f"env[{i}] name {name!r} is malformed or duplicated")
        names.add(name)
        if e["status"] not in SCORING_ENV_STATUSES:
            bad(f"{name}: status {e['status']!r} not in {SCORING_ENV_STATUSES}")
        for k in ("from_block", "until_block"):
            if isinstance(e[k], bool) or not isinstance(e[k], int) or e[k] < 0:
                bad(f"{name}: {k} must be an integer >= 0")
        if e["until_block"] and e["until_block"] <= e["from_block"]:
            bad(f"{name}: until_block must be 0 or > from_block")
        for k in ("lock", "lock_sha256", "torch_build", "driver_min", "driver_max", "evidence"):
            if not isinstance(e[k], str):
                bad(f"{name}: {k} must be a string")
        if not e["torch_build"] or "/cuda-" not in e["torch_build"]:
            bad(f"{name}: torch_build must be '<torch version>/cuda-<cuda version>'")
        models = e["gpu_models"]
        if (not isinstance(models, list) or not models
                or not all(isinstance(m, str) and m.strip() == m and m for m in models)
                or len(set(models)) != len(models)):
            bad(f"{name}: gpu_models must be a non-empty list of unique exact names")
        lo = driver_version(e["driver_min"])
        hi = driver_version(e["driver_max"]) if e["driver_max"] else None
        if lo is None or (e["driver_max"] and (hi is None or hi < lo)):
            bad(f"{name}: driver_min / driver_max must be dotted integers, min <= max")
        if e["status"] == "qualified" and (not e["lock"] or not _is_hex64(e["lock_sha256"])
                                           or not e["evidence"]):
            bad(f"{name}: a qualified env needs lock, lock_sha256 (64 hex) and evidence")
        out.append(ScoringEnv(name=name, status=e["status"], from_block=int(e["from_block"]),
                              until_block=int(e["until_block"]), lock=e["lock"],
                              lock_sha256=e["lock_sha256"], torch_build=e["torch_build"],
                              gpu_models=tuple(models), driver_min=e["driver_min"],
                              driver_max=e["driver_max"], evidence=e["evidence"]))
    return tuple(out)


def scoring_envs_path(root=None):
    """The committed list's path under ``root`` (default: this checkout)."""
    from pathlib import Path

    base = Path(__file__).resolve().parents[3] if root is None else Path(root)
    return base / SCORING_ENVS_FILE


def load_scoring_envs(path=None) -> tuple[ScoringEnv, ...]:
    """The scoring environment list at ``path`` (default: the committed
    file of this checkout). Raises :class:`ScoringEnvError`."""
    import tomllib
    from pathlib import Path

    p = scoring_envs_path() if path is None else Path(path)
    try:
        raw = tomllib.loads(p.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
        raise ScoringEnvError(f"scoring envs {p}: {e}") from e
    return parse_scoring_envs(raw)


def host_identity(env: str, gpu_model: str, driver: str, torch_build: str,
                  fingerprint: str) -> str:
    """B6: sha256 hex of the scoring host's identity (environment name, GPU
    model, driver, torch build and the host fingerprint), each field
    length-prefixed so no two tuples collide."""
    import hashlib

    h = hashlib.sha256(b"lane-d-host/1")
    for part in (env, gpu_model, driver, torch_build, fingerprint):
        b = str(part).encode("utf-8")
        h.update(len(b).to_bytes(8, "big"))
        h.update(b)
    return h.hexdigest()


def host_problem(host: object, envs, boundary: int) -> str | None:
    """Why the report ``host`` record does not name an environment qualified
    at ``boundary`` (B5/B7), or ``None`` when it does. Pure: the validator
    checks it before scoring, the audit re-checks the signed record."""
    why = host_record_problem(host)
    if why:
        return why
    by_name = {e.name: e for e in envs}
    env = by_name.get(host["env"])
    if env is None:
        return f"scoring env {host['env']!r} is not in the scoring environment list"
    if not env.qualified_at(boundary):
        return (f"scoring env {env.name!r} ({env.status}, from_block {env.from_block}, "
                f"until_block {env.until_block}) is not qualified at boundary {int(boundary)}")
    if host["torch_build"] != env.torch_build:
        return f"torch build {host['torch_build']!r} != {env.name}'s {env.torch_build!r}"
    if host["gpu_model"] not in env.gpu_models:
        return f"GPU {host['gpu_model']!r} is not allowed in {env.name}"
    drv = driver_version(host["driver"])
    if drv is None or drv < driver_version(env.driver_min) or (
            env.driver_max and drv > driver_version(env.driver_max)):
        return (f"driver {host['driver']!r} outside {env.name}'s range "
                f"[{env.driver_min}, {env.driver_max or '-'}]")
    return None


def host_record_problem(host: object) -> str | None:
    """Why ``host`` is not a well-formed report ``host`` record (exactly
    :data:`HOST_KEYS`, non-empty strings, a 64-hex fingerprint and an
    ``identity`` that hashes the other fields), or ``None``."""
    if not isinstance(host, dict) or set(host) != set(HOST_KEYS) \
            or not all(isinstance(host[k], str) and host[k] for k in HOST_KEYS):
        return f"host record keys/types differ from {list(HOST_KEYS)}"
    if not _is_hex64(host["fingerprint"]):
        return "host fingerprint is not 64 lower-case hex"
    want = host_identity(host["env"], host["gpu_model"], host["driver"], host["torch_build"],
                         host["fingerprint"])
    if host["identity"] != want:
        return "host identity does not hash the host's fields"
    return None


__all__ = [
    "HOST_KEYS",
    "SCORING_ENVS_FILE",
    "SCORING_ENV_STATUSES",
    "ScoringEnv",
    "ScoringEnvError",
    "driver_version",
    "host_identity",
    "host_problem",
    "host_record_problem",
    "load_scoring_envs",
    "parse_scoring_envs",
    "scoring_envs_path",
    "LANE_D_CONTEXTS",
    "LANE_D_DTYPES",
    "LANE_D_GATE_SUITES",
    "LANE_D_MAX_CONTEXT",
    "LANE_D_MAX_HORIZON",
    "LANE_D_REMAINDERS",
    "LANE_D_TAKES_FROM",
    "RETIRED_LANE_D_F4_KEYS",
    "RETIRED_LANE_D_KEYS",
    "LaneDConfig",
    "court_carry_boundaries",
    "lane_d_crown_bar",
    "parse_lane_d",
]
