"""Main-only knobs of lane B Track A (``laneb_arch.toml``).

NOT consensus and NOT an overlay table: the frozen satellites (890fe6d1)
never read these. The consensus terms of the arch slot are the signed
``[lane_b]`` keys the satellites already parse (``domains``, ``share``,
``gain_margin``, ``alpha``, ``tau_domain``, ``tau_public``,
``min_target_windows``, ``min_target_clusters``, ``bootstrap_B``,
``horizon_targets``, ``acceptance_from_block``); :func:`consensus_terms`
reads them from the loaded ``ChainConfig`` and :func:`arch_slot_problems`
names every way the loaded ``[lane_b]`` would make the frozen checker burn.

The file is optional; absent = the track is OFF. Unknown keys are refused
(a typo'd knob must never silently no-op).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

from . import SLOT

DEFAULT_PATH = "laneb_arch.toml"
# The judge pod's pinned torch build (the reproducibility contract).
PINNED_TORCH = "2.4.1+cu124"
# sm_80 / sm_86 / sm_89 / sm_90 only: Blackwell (sm_120) has no torch 2.4.1
# kernels (2026-11-28 01:27 "no kernel image is available"). RTX6000 = the Ada
# card (the handshake's gpu_model match refuses "RTX PRO 6000 Blackwell").
ALLOWED_SKUS = ("L40S", "L40", "RTX6000", "A100", "A6000", "A40", "H100", "RTX4090")
WEIGHT_DTYPES = ("F32", "BF16")
# hard ceiling on concurrent judge pods per boundary (and per retro): each job
# streams its pushes and holds ssh / tar children on the 4-core / 7.9 GB box.
# 8 -> 16 (owner 2026-12-30 "can we have 14 eval pods to clear the deck"): a job
# in flight no longer holds its windows in box memory (.pod_scores.spill), the
# pod scores its own windows (the box verifies a sample) and the Timestral
# reference runs on the pod, so neither box memory nor the eval host's lock
# grows with the pod count; the box DISK does (each job keeps its request and
# its pulled forecasts until its verdict, ~1-2 GB at the lane D cut)
MAX_PARALLEL_PODS = 16


# Owner 2026-12-26 (red team): with the augmentation guard on, the public half
# the aug twins are withheld from keeps at least this many windows.
AUG_MIN_PUBLIC = 2000

# Owner 2026-12-10: the base model is Chronos-3 large (1.5B, Apache-2.0).
# The [lane_b_arch.base_model] pin names this repo; its file sha256s and the
# runtime image digest are filled in at pod time (base_pin_problems refuses
# the pin until they are).
BASE_MODEL_REPO = "amazon/chronos-3-large"

# owner 2026-12-31: the crown multiplicity cap's range (1 = off); audit of
# #1167: at most 20, and the signed bootstrap must leave at least
# MIN_TAIL_REPLICATES replicates beyond the crown LCB's quantile
# (bootstrap_B x alpha / cap >= 10)
MAX_MULTIPLICITY_CAP = 20
MIN_TAIL_REPLICATES = 10


def multiplicity_problems(cap: int, *, alpha: float, bootstrap_B: int) -> list[str]:
    """Why ``multiplicity_cap`` cannot run under the signed ``[lane_b]``
    ``alpha`` / ``bootstrap_B`` (``bootstrap_B x alpha / cap`` below
    :data:`MIN_TAIL_REPLICATES`), else ``[]``. Cap 1 (off) never fails."""
    if int(cap) <= 1:
        return []
    tail = float(bootstrap_B) * float(alpha) / int(cap)
    if not tail >= MIN_TAIL_REPLICATES:
        return [f"multiplicity_cap {int(cap)}: bootstrap_B x alpha / cap = "
                f"{int(bootstrap_B)} x {float(alpha)} / {int(cap)} = {tail:.2f} < "
                f"{MIN_TAIL_REPLICATES} (too few bootstrap replicates beyond the crown "
                "LCB's quantile)"]
    return []

# Owner 2026-12-21: the optional [lane_b_arch.reference] table pins a TRAINED
# checkpoint (the 69.02M Cascade MoE base, deploy/presets/cascade-moe-v2-7m.toml)
# that replaces the lane D king as lane B's geometry base, parameter-cap base,
# wall reference and vacant-slot bar, and turns the per-settlement re-check
# against the lane D king OFF. Absent / empty = the lane D king rule, unchanged.
REFERENCE_KEYS = ("label", "repo", "revision", "key", "config_sha256", "weights_sha256")
REFERENCE_FILES = ("config.json", "weights.safetensors")
_REF_REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}")
_REF_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,255}")
_REF_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ._()+-]{0,63}")
_REF_HEX40 = re.compile(r"[0-9a-f]{40}")
_REF_HEX64 = re.compile(r"[0-9a-f]{64}")


LIVE_RULES_SCHEMA = "laneb-live-rules/1"
# the frequency classes of lane D's equal-weight cells (lane_d_horizons.CELL_CLASS)
LIVE_HORIZON_CLASSES = ("subdaily", "daily", "weekly", "monthly", "quarterly", "yearly")
# Owner 2026-12-28: 32 points for sub-daily series (lane D's short band is 64,
# so an hourly series qualified only ~67 h after the bound). Daily stays 32:
# one 32-point patch is the shortest horizon every scored window has ever had
# (every lane B / lane D band is a whole number of patches, so an entry is
# never asked for a partial patch); GIFT's daily short band is already 32.
DEFAULT_LIVE_SHORT_HORIZONS = {"subdaily": 32, "daily": 32}
# Owner 2026-12-28: lane B's over_lag limit (lane D: 6 h; ~1,174 of 2,515
# series were over it). The per-point first-seen > bound rule is what keeps a
# window unseen, so this only drops feeds a week or more behind their source.
DEFAULT_LIVE_MAX_MIRROR_LAG_HOURS = 168.0


def live_short_horizon_problems(table) -> list[str]:
    """Why ``table`` (``[lane_b_arch] live_short_horizons``) is not ``{frequency
    class: h}`` with every ``h`` a whole number of 32-point patches in
    ``[32, 2048]``."""
    from collections.abc import Mapping

    from ..shared.lane_d_horizons import MAX_HORIZON_CAP, PATCH_POINTS

    if not isinstance(table, Mapping):
        return ["live_short_horizons must be a table {frequency class: points}"]
    out = []
    bad = sorted(set(map(str, table)) - set(LIVE_HORIZON_CLASSES))
    if bad:
        out.append(f"live_short_horizons: unknown frequency classes {bad} "
                   f"(known {list(LIVE_HORIZON_CLASSES)})")
    for k, v in table.items():
        if isinstance(v, bool) or not isinstance(v, int) or v < PATCH_POINTS \
                or v > MAX_HORIZON_CAP or v % PATCH_POINTS:
            out.append(f"live_short_horizons.{k} must be a multiple of {PATCH_POINTS} "
                       f"in [{PATCH_POINTS}, {MAX_HORIZON_CAP}]")
    return out


@dataclass(frozen=True)
class ArchConfig:
    enabled: bool = False
    slot: str = SLOT
    # caps (owner 2026-12-07 / 12-08)
    k_arch: float = 1.5                 # entry wall <= k_arch x lane D king forward wall
    param_cap_factor: float = 1.10      # unique params <= factor x lane D base params
    gpu_mem_cap_mb: int = 40_000        # torch.cuda.max_memory_allocated of the entry
    host_mem_cap_mb: int = 24_000       # sandbox child RSS watchdog
    code_max_files: int = 32
    code_max_bytes: int = 262_144       # the model/ package, all files together
    code_file_max_bytes: int = 65_536
    config_max_bytes: int = 65_536
    # judging
    live_windows: int = 2000            # lane B's own fresh live draw per job
    public_windows: int = 600           # public half: weighted into the verdict + its own guard
    # owner 2026-12-12: the verdict LCB is the combined two-part statistic
    # (1 - public_weight) x live + public_weight x public (lane D rev6.18 A3's
    # rule); the public half's own LCB guard (>= -tau_public) still applies.
    # 0 = live only (the pre-2026-12-12 rule).
    public_weight: float = 0.75
    # 2026-12-26 (miner report + the 3ef32578 full GIFT-Eval 0.285 vs lane D's
    # 0.484): a public-benchmark gain that comes with a LIVE loss is the sign of
    # training on the public series, not a better model. The live half's own
    # LCB guard: a pass needs live LCB >= -live_guard_tau (the public guard's
    # tau_public mirrored on live). Main-only (stricter than the frozen rule,
    # so a satellite never burns on it); < 0 = off.
    live_guard_tau: float = 0.01
    # owner 2026-12-26 ("immediately add"; king 3ef32578 is a 0.135 rel-L2
    # fine-tune of 6c976064, another coldkey's PRIVATE entry): an entry is
    # refused before any rental when d(E, P) <= lineage_max_rel_l2 AND
    # d(E, P) <= lineage_ratio x d(E, nearest public model) for an earlier,
    # other-coldkey entry P that was not public at E's reveal (.lineage).
    # Main-only: a refusal has no verdict row, so it never reaches a satellite.
    # owner 2026-12-26 ("let's shadow it a few days", then option B):
    # lineage_mode = "off" | "shadow" (log every verdict, refuse nothing) |
    # "enforce" (rule B refuses: flagged AND carrying the parent's PRIVATE
    # config.json / model/__init__.py; every other verdict is only logged).
    # lineage_check = false is the old switch, an alias for "off"
    # (lineage_mode_in_force).
    lineage_mode: str = "enforce"
    # rule B's design match (owner 2026-12-26): "all" = refused only when
    # BOTH config.json and model/__init__.py are the parent's private files
    # (3ef32578 / 2da2442f); "any" = one is enough (it also refuses the
    # clusters sharing one private model/__init__.py, see docs/LANE_B_V2.md)
    lineage_design_match: str = "all"
    # apply rule B RETROSPECTIVELY to the sitting arch king (owner 2026-12-26;
    # held: "I need to coordinate with the true winner"). True + enforce: a
    # king rule B refuses at its own reveal is vacated at the next fold
    # (crown.vacate_reason "derived_from_private"); False: logged would_vacate.
    lineage_vacate_king: bool = False
    # owner 2026-12-26 "the rightful king is dueled first and by themselves":
    # after a lineage vacate voids the victim's verdict, ONLY the victim is
    # planned until it has a conclusive verdict, for at most this many blocks
    # after the void (2700 = 3 settlements); 0 = no hold.
    lineage_victim_hold_blocks: int = 2700
    lineage_check: bool = True
    lineage_max_rel_l2: float = 0.30
    lineage_ratio: float = 0.5
    # the overall time cap of one entry's lineage pass; past it the entry is
    # logged and judged as normal (never refused on a partial pass)
    lineage_entry_timeout_seconds: float = 300.0
    # 2027-01-01 design audit (61e2e963 embeds Timestral-5M, d 0.09-0.11 on
    # all 8 layers; no other entry of 41 matches any of 22 public
    # checkpoints): the intake screen for EXTERNAL pretrained weights
    # (.external_screen). "off" (default) | "shadow" (the verdict is only
    # recorded in the unsigned job record) | "enforce" (at settlements >=
    # external_screen_from a rule 1 weight match is refused before any
    # eval-host call or pod; rules 2-3 stay record-only). The owner decides.
    # Main-only: a refusal has no verdict row, so it never reaches a satellite.
    external_screen: str = "off"
    external_screen_from: int = 0
    # a refusal counts as the entry's own fault (recent_fault_hotkeys) only
    # when true AND the entry was revealed at or after external_screen_from;
    # an entry revealed before the activation boundary is always uncharged
    external_screen_charged: bool = False
    # the lazily fetched registry tensors ("" = <work_dir>/external_cache),
    # capped at external_screen_cache_mb (oldest out first; the 38 audit
    # entries need ~1.1 GB, fetched once)
    external_screen_cache_dir: str = ""
    external_screen_cache_mb: int = 1536
    # one entry's screen; past it the entry is logged and judged as normal
    external_screen_entry_timeout_seconds: float = 300.0
    # the PRIVATE params file (matching thresholds + extra private registries,
    # external_screen.load_params); "" = the public defaults. Never a
    # miner-visible path or value.
    external_screen_private: str = ""
    # 2027-01-01 hardening (default off; both act only while external_screen
    # is on, under its mode and boundary): HARDENED adds the packaged
    # extended registry, the flat-stream matcher (the private params file's
    # "harden" section + its stream index), the exact-spectrum match, and
    # HOLDS (never judges) an entry whose screen timed out, faulted or stayed
    # incomplete under enforce; MATERIALISED asks the judge pod's trusted
    # verifier for the tensors the entry's graph computes from its state and
    # screens them on the box before the verdict can fold (flagged under
    # enforce: barred, uncharged; missing or incomplete under enforce: the
    # job fails as infra, never judged)
    external_screen_hardened: bool = False
    external_screen_materialised: bool = False
    # owner 2026-12-23: the public half drawn from the real benchmark suites
    # (bench_public: a block-hash-seeded rotation balanced across them) instead
    # of lane D's pretraining-corpus draw (GiftEvalPretrain + RMISC), where an
    # entry shipping its own weights scored near-perfect. Names from
    # bench_public.SUITES ("gift", "boom", "time", "fev"); () = lane D's draw.
    # The data lives on the lane D eval host under public_bench_root.
    public_suites: tuple = ()
    public_bench_root: str = "/data/bench"
    # owner 2026-12-29 ~07:45 ("move lane B's whole public scoring to
    # GIFT/rmisc"; "lane B and lane D should be the same for augmentations"):
    # where the NORMAL public half comes from. "bench" (default, unchanged) =
    # public_suites when set, else lane D's draw cut to public_windows.
    # "lane_d_cut" = lane D's public eval itself: EVERY window lane D keeps at
    # the boundary block hash (GIFT-Eval pretrain + rmisc, ~5,000; the same
    # draw, keep rule and windows lane D scores; public_windows is not used),
    # and the aug guard / disguise / adaptive parents are those same windows,
    # by lane D's rules (twins NOT withheld, copies in the fresh launch only,
    # never next to their parent: public_source_rules). Needs public_suites
    # = [] (one source of the public half).
    public_source: str = "bench"
    forward_margin_hours: float = 1.0   # every target point after reveal + margin
    # owner 2026-12-28 ("lane B: more live target windows"), lane B ONLY (lane
    # D's pool, pins and [lane_d] terms are untouched; main-only, the frozen
    # satellites never read these):
    # * live_short_horizons: the short band's horizon per frequency class of
    #   lane B's LIVE windows ({} = lane D's GIFT bands; only ever shortens;
    #   multiples of 32). Sub-daily 32 (lane D 64), daily 32 (= GIFT's).
    # * live_max_mirror_lag_hours: lane B's over_lag limit (lane D's [lane_d]
    #   max_mirror_lag_hours is 6). Every other window rule stays lane D's,
    #   above all every target point first seen AND dated after the bound.
    # * live_pool_pins / live_pool_root: lane B's OWN pool (the builder's
    #   unfiltered build, [pool_d_builder] laneb_pool_prefix): its pins file on
    #   the box and its snapshot root on the lane D eval host. Both empty =
    #   lane D's pool_d pins and eval_pool_root (the rule before 2026-12-28).
    live_short_horizons: dict = field(
        default_factory=lambda: dict(DEFAULT_LIVE_SHORT_HORIZONS))
    live_max_mirror_lag_hours: float = DEFAULT_LIVE_MAX_MIRROR_LAG_HOURS
    live_pool_pins: str = ""
    live_pool_root: str = ""
    eval_delay_hours: float = 24.0      # first judged >= this after the entry's reveal
    window_ratio_floor: float = 0.5     # lane D's per-window clamp (clamped_log_ratios)
    batch_windows: int = 64             # windows per forecast batch (every batch is timed)
    smoke_windows: int = 8              # the verifier's graph windows, MIXED into the batches
    batch_slack: float = 2.0            # any batch <= batch_slack x k_arch x the ref batch wall
    min_batch_timeout: int = 120        # seconds; floor of the per-batch hard timeout
    # trusted MoE verifier (verify.py)
    consistency_tol: float = 5e-3       # graph vs entry forecasts, relative
    ablate_all_min: float = 0.05        # every expert zeroed must move forecasts >= 5 %
    ablate_layer_min: float = 0.002     # per layer: experts permuted / router zeroed
    # blame + rate limits (audits 2026-12-08)
    bar_fault_strikes: int = 3          # judged jobs with arch-king window faults -> vacate
    max_open_jobs_per_hotkey: int = 1   # rental rate limit
    max_open_jobs_per_coldkey: int = 1
    # multiple-testing correction for crowns (owner 2026-12-31, "lets add it"):
    # a challenger's crown LCB (the combined LCB that must clear the bar) is
    # taken at alpha / m, m = min(multiplicity_cap, the DISTINCT HOTKEYS among
    # the challenger jobs planned at its settlement boundary), m >= 1, decided
    # once at plan time and stored on the job (a retry or a later arrival in
    # the boundary never moves it; armed mid-boundary = m 1 for that
    # boundary). Not counted (audit of #1167): the king's hotkey and its
    # coldkey's, unregistered hotkeys, entries refused before judging, and
    # hotkeys with an entry / checkpoint fault in the last 8 boundaries
    # (service.multiplicity_count). The cap is what limits the effect of one
    # miner registering many hotkeys; 1..MAX_MULTIPLICITY_CAP (20) and
    # bootstrap_B x alpha / cap >= 10 (multiplicity_problems). The guards
    # (public / live) keep the signed alpha; the disguise retro never reads
    # it. 1 (default) = OFF: the rule before 2026-12-31, byte-identical.
    # Main-only (no signed field).
    multiplicity_cap: int = 1
    # owner decisions NOT built (hooks only; True is refused until built)
    precommit_forecasts: bool = False   # (a) forecast hashes committed before the targets exist
    bond_required: bool = False         # (b) a submission bond
    # window independence (REVIEW 2026-12-09 lesson 1): one window per series
    # per job (windows.draw) + a hidden singleton re-run of this fraction of
    # windows; a mismatch beyond singleton_tol (relative) is a charged loss
    singleton_audit_fraction: float = 0.05
    singleton_tol: float = 1e-3        # owner 2026-12-10; dry run 12-11: honest lane D entries drift up to 1.4e-4
    # owner 2026-12-29 ~04:15 ("fix the check", .coupling): a mismatch beyond
    # singleton_tol only FLAGS a window; it is re-run in a second launch
    # (alone, then a batch of another composition, two new launches) and is
    # batch_coupled only when a reproduced window differs beyond
    # coupled_gross_tol (~4x the honest routing-flip max 2.4e-2) or at least
    # max(coupled_min_windows, ceil(coupled_max_fraction x audited)) windows
    # reproduce (flip rate 2.5e-4 .. 7.5e-4 per window). A king's non-gross
    # batch_coupled is a SOFT strike (bar_fault_strikes), never king_could_not_run
    coupled_gross_tol: float = 0.1
    coupled_max_fraction: float = 0.01
    coupled_min_windows: int = 3
    # owner 2026-12-29 ~04:15 ("Put uid 209 back as lane B king"): a ONE-SHOT,
    # receipted restore of this arch king's ORIGINAL crown at the next fold
    # (.reinstate), applied while judging_paused stays on; only into a
    # vacant slot; its batch_coupled bar faults are forgiven. "" = off
    reinstate_king: str = ""
    reinstate_reason: str = ""
    # lane D timing (owner 2026-12-09 "scoring like lane D"): the forward
    # margin / eval delay / per-source cap in force are max(these, the
    # [lane_d] in force at the settlement), re-read every settlement
    timing_from_lane_d: bool = True
    # side information (laneb-arch/2, opt-in): channels an entry may declare.
    # text/1 and vision/1 need every encoder file pinned by sha256
    # (encoder_pins; pod-time TODO) before they may be allowed.
    side_inputs_allowed: tuple = ("calendar/1", "graph/1")
    encoder_pins: dict = field(default_factory=dict)
    encoder_device: str = "cpu"         # deterministic; the encoders are small
    # base-model score (owner 2026-12-09): the per-window gain is the CRPS
    # gain in units of a pinned base model's CRPS (stats.base_skill_x).
    # base_model = {repo, files: {name: sha256}, runtime}; POD-TIME TODO:
    # Chronos-3 (owner pick) needs chronos-forecasting 3.0 = torch >= 2.7,
    # not the pinned 2.4.1 -> runs in its own pinned runtime (owner decision).
    # Size (owner 2026-12-10 "Go large"): BASE_MODEL_REPO, 1.5B params.
    statistic: str = "base_skill"
    base_model: dict = field(default_factory=dict)
    base_floor: float = 0.1             # denominator >= base_floor x the bar's CRPS
    base_clip: float = 2.0              # each per-window term clipped to +- base_clip
    # augmentation guard ("edge retention", owner 2026-12-26 + red-team
    # revision; stats.aug_guard, augment.py): aug_windows copies of public
    # series WITHHELD from the public half, each under ONE seeded transform
    # family (aug_families: tsmix / tirex / mvmix, the owner's 2026-12-26
    # memorisation test v2 design, owner 2026-12-28; no stacking, no affine,
    # no live partners), forecast in a FRESH sandbox launch with
    # decoys. The public half is credited at min(public, aug / aug_credit_div)
    # in an extra combined LCB that must reach gain_margin: "enforce" blocks a
    # pass below it, "shadow" (owner: 24 h = 8 settlements) only writes the
    # row fields. aug_credit_div and aug_families are PROVISIONAL (owner: to
    # be calibrated on Chronos-3 / Timestral / Toto 2 retention). Main-only.
    aug_guard_mode: str = "off"
    aug_windows: int = 800
    aug_families: tuple = ("tsmix", "tirex", "mvmix")
    aug_credit_div: float = 0.85
    aug_min_windows: int = 300
    aug_audit_fraction: float = 0.2
    # adaptive augmentation guard (owner 2026-12-28 "Build this"; cascade/
    # shared/aug_registry.py, aug_lifecycle.py, laneb_arch/aug_adaptive.py).
    # SHADOW ONLY, main-only, never a row field: "shadow" (needs
    # aug_guard_mode shadow / enforce, aug_private_dir = the PRIVATE
    # transform directory on the box, and env CASCADE_AUG_SALT) adds
    # aug_adaptive_windows copies under aug_adaptive_draw transforms drawn
    # from the main pool with HMAC(salt, block hash) settings to the aug
    # windows' fresh launch (plus the held-back set once per new arch king:
    # the surprise check), scores them beside the verdict and writes a
    # record + pool file beside the state. The other knobs as [lane_d]'s
    # (owner 2026-12-28 21:40 "Ok to all": the outside honest panel, the
    # reserve, the clamped entry test; lane B's broken monitor reads
    # Chronos-3, the job's base model, against the reference).
    aug_adaptive_mode: str = "off"
    aug_private_dir: str = ""
    aug_adaptive_draw: int = 4
    aug_adaptive_windows: int = 400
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
    # the honest panel (owner ~23:10): built-in pin names or pin tables
    # (cascade/shared/aug_panel.py); the loader resolves a TOML list
    aug_honest_panel: tuple = ("chronos-3", "timestral-209m")
    # the DISGUISED public half + the one-time retro chain replay (owner
    # 2026-12-28 ~23:40 "we need to get rid of the overfitting kings";
    # cascade/shared/disguise.py, laneb_arch/disguise.py). Main-only, never a
    # row field: "off" (nothing), "shadow" (every job also gets one copy per
    # family of EVERY withheld parent, the verdict under the rule is computed
    # and written beside the state, the signed row is the off row; the retro
    # replay runs on ONE judge pod at the first shadow settlement, then every
    # disguise_retro_shadow_every settlements when > 0, outcome logged),
    # "enforce" (the verdict's public half is the disguised copies, averaged
    # per family; the retro replay runs once at the first enforce settlement
    # and its outcome is applied by the next fold; no challenger job is
    # planned until it is applied). Owner 2026-12-29: the parents are ONLY
    # lane D's public eval cut (GIFT-Eval pretrain + rmisc, the eval host's
    # kept lane D public windows at the boundary block hash; never BOOM /
    # TIME), every one of them disguised once per family
    # (disguise_windows_per_family = 0 = all, the default; > 0 caps the
    # copies per family), families tsmix + tirex (mvmix dropped). A family
    # short of disguise_min_per_family copies is "disguise_short" (ours,
    # retried, never charged). disguise_floor_reference: the floor
    # diagnostic's model (record only; lane B's judge image has no Timestral
    # runner, so it is recorded "not computed" with the base model Chronos-3
    # as the recorded proxy; "" = no floor record). The shadow retro
    # interval exists because lane B's retro needs a judge pod (owner rule
    # 2026-12-03: judge pods on demand); 0 (default) = once, 1 = every
    # settlement.
    disguise_mode: str = "off"
    # owner 2026-12-29 ~13:40: 1,000 per group by default (0 = every parent)
    disguise_windows_per_family: int = 1000
    disguise_min_per_family: int = 100
    disguise_families: tuple = ("tsmix", "tirex")
    disguise_floor_reference: str = "timestral-209m"
    disguise_retro_shadow_every: int = 0
    # owner 2026-12-29 ~13:00 UTC (the duel rule, cascade/shared/disguise.py;
    # identical to lane D): the disguised half's per-window statistic is the
    # difference in Timestral units (the reference forecast on every copy by
    # the lane D eval host, laneb_arch/host_reference.py; a copy without a
    # usable reference score is dropped), a crown needs its LCB >=
    # disguise_margin (3%; never below the signed gain_margin), the half
    # pools disguise_hidden_k private transforms per job (one salted seed; 0 =
    # the public families only; > 0 needs aug_private_dir) and the one-time
    # retro replays the chain on disguise_retro_seeds seeds, a crown standing
    # on >= 2/3 of them.
    disguise_margin: float = 0.03
    disguise_hidden_k: int = 4
    disguise_retro_seeds: int = 3
    # owner 2026-12-31 ("sample 1 public family and increase the number of
    # hidden ones"; identical to lane D): k >= 1 draws k of disguise_families
    # per settlement from the block hash (public, no salt; every job of the
    # settlement the same; cascade.shared.disguise.public_families), 0
    # (default) = every family. disguise_families = [] (no public family) is
    # allowed when disguise_hidden_k >= 1.
    disguise_public_k: int = 0
    # owner 2026-12-31 / 2027-01-01 (the stratified hidden draw; identical to
    # lane D, cascade/shared/disguise_hidden.py): one slot category per hidden
    # transform (value / temporal / regime / memory / blend, or "any"),
    # exactly disguise_hidden_k of them; () (default) = the uniform draw,
    # byte-identical. Main-only (no signed field, no record).
    disguise_hidden_strata: tuple = ()
    # owner 2027-01-01 (crown integrity, cascade/shared/crown_integrity.py):
    # [lane_b_arch.integrity] coverage / exposure / LOFO / advantage /
    # confirmation, each off | shadow | enforce with its own *_from activation
    # settlement (a TOML sub-table; absent = all off). Main validator only.
    integrity: object = None
    # owner review 2026-12-29: incomplete enforce retro attempts before a past
    # king with no forecasts fails its crown (alerted: laneb_disguise_retro_stuck)
    disguise_retro_max_attempts: int = 8
    # re-audit 4 (2026-12-29, the global backstop): a retro is decided within
    # this many boundaries of its first one; at the wall the past kings not
    # yet decided keep their original verdict (laneb_disguise_retro_stuck
    # cause=wall) and the slot un-holds
    disguise_retro_max_boundaries: int = 4
    # owner 2026-12-31 (G1 "self-consistency against Timestral",
    # cascade/shared/disguise.py THE REAL-DATA GUARD): on up to
    # disguise_real_guard_k real parents of the copies (the job's own lane D cut
    # public windows, first in the block hash's guard draw) the ENTRY's edge
    # over Timestral on the copies minus its edge on the raw window; a crown is
    # blocked iff the one-sided LCB of the mean exceeds disguise_real_guard_tau.
    # "off" (default): nothing changes, no extra forecast; "shadow": recorded
    # only; "enforce": only ever turns a pass into a fail. Refused unless
    # disguise_mode = "enforce" and public_source = "lane_d_cut" (the raw
    # parents are then windows the entry already forecasts; Timestral is
    # forecast on them on the judge pod). Never the retro; the sitting king's
    # numbers are recorded for calibration only and never decide.
    disguise_real_guard: str = "off"
    disguise_real_guard_k: int = 1000
    disguise_real_guard_tau: float = 0.05
    # pinned reference (owner 2026-12-21; [lane_b_arch.reference], see
    # reference_problems): {label, repo + revision | key, config_sha256,
    # weights_sha256}. Empty = the CURRENT lane D king plays every reference
    # role (the pre-2026-12-21 rule, unchanged).
    reference: dict = field(default_factory=dict)
    # pod
    pod_sku: str = "L40S"
    pod_image: str = ""                 # repo@sha256:<64 hex>; required when enabled
    pod_torch: str = PINNED_TORCH
    job_timeout_seconds: int = 5400
    # infra failures before a job is abandoned (never paid); 5 since 2026-12-23
    # (a never-ready pod, an empty listing and a lost launch race each burned
    # one of 3 in one morning's dry run)
    max_attempts: int = 5
    # a boundary's jobs run IN PARALLEL, each on its own judge pod, at most
    # this many at once (2026-12-23 @9785700: three jobs ran one after another,
    # only the first finished before the fold, the other two folded stale).
    # Owner 2026-12-30: the ONLY lane B scaling knob, also the disguise retro's
    # pod count (one king per pod). Safe default 6 (the live value since
    # 2026-12-30 05:40); up to MAX_PARALLEL_PODS with box disk free for ~2 GB
    # a job. Lium only (never a Shadeform GPU), ~$0.5-0.8/h a pod
    max_parallel_pods: int = 6
    # final audit of #1163 (MED-2/3): a pod whose Timestral forecasts or score
    # table disagree with the box / the eval host is only LOGGED (CRIT) until a
    # live pod-vs-eval-host comparison has been reviewed; true = its executor id
    # and NAT IP are excluded from lane B rentals for 24 h (lane B only; never
    # the shared Lium records, never its GPU / site identity). The verdict uses
    # the eval host's numbers / the box's scores either way
    laneb_quarantine_on_mismatch: bool = False
    # owner 2026-12-28 ~23:55 ("Pause lane B crowns" until the disguised
    # public scoring is live): true = plan no job, abandon every open job as
    # infra (never charged; the entry stays open and keeps its place) and
    # terminate its judge pod, and the fold crowns nothing (judged rows stay
    # judged, unfolded, and fold normally after unpause). A vacant slot keeps
    # burning; a sitting king keeps its slot. Main-only (no signed field).
    judging_paused: bool = False

    def __post_init__(self):
        problems = config_problems(self)
        if problems:
            raise ValueError("laneb_arch.toml refused: " + "; ".join(problems))


def config_problems(c: ArchConfig) -> list[str]:
    out = []
    if not isinstance(c.judging_paused, bool):
        out.append("judging_paused must be true or false")
    if c.slot != SLOT:
        out.append(f"slot must be {SLOT!r}")
    if not 1.0 <= c.k_arch <= 4.0:
        out.append("k_arch must be in [1, 4]")
    if not 1.0 <= c.param_cap_factor <= 2.0:
        out.append("param_cap_factor must be in [1, 2]")
    for k in ("gpu_mem_cap_mb", "host_mem_cap_mb", "code_max_files", "code_max_bytes",
              "code_file_max_bytes", "config_max_bytes", "live_windows", "public_windows",
              "smoke_windows", "batch_windows", "min_batch_timeout", "job_timeout_seconds",
              "max_attempts", "bar_fault_strikes", "max_open_jobs_per_hotkey",
              "max_open_jobs_per_coldkey", "max_parallel_pods"):
        v = getattr(c, k)
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            out.append(f"{k} must be a positive integer")
    for k in ("forward_margin_hours", "eval_delay_hours"):
        v = getattr(c, k)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
            out.append(f"{k} must be a finite number >= 0")
    if not c.forward_margin_hours <= c.eval_delay_hours:
        out.append("forward_margin_hours must be <= eval_delay_hours")
    if isinstance(c.public_weight, bool) or not isinstance(c.public_weight, (int, float)) \
            or not 0.0 <= float(c.public_weight) < 1.0:
        out.append("public_weight must be in [0, 1)")
    if isinstance(c.live_guard_tau, bool) or not isinstance(c.live_guard_tau, (int, float)) \
            or not float(c.live_guard_tau) < 1.0:
        out.append("live_guard_tau must be a number < 1 (< 0 = off)")
    if not isinstance(c.lineage_check, bool):
        out.append("lineage_check must be true or false")
    if c.lineage_mode not in ("off", "shadow", "enforce"):
        out.append('lineage_mode must be "off", "shadow" or "enforce"')
    if c.lineage_design_match not in ("all", "any"):
        out.append('lineage_design_match must be "all" or "any"')
    if not isinstance(c.lineage_vacate_king, bool):
        out.append("lineage_vacate_king must be true or false")
    v = c.multiplicity_cap
    if isinstance(v, bool) or not isinstance(v, int) \
            or not 1 <= v <= MAX_MULTIPLICITY_CAP:
        out.append(f"multiplicity_cap must be an integer in [1, {MAX_MULTIPLICITY_CAP}] "
                   "(1 = off)")
    if not isinstance(c.laneb_quarantine_on_mismatch, bool):
        out.append("laneb_quarantine_on_mismatch must be true or false")
    v = c.lineage_entry_timeout_seconds
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) \
            or not 0.0 < float(v) <= 3600.0:
        out.append("lineage_entry_timeout_seconds must be a number in (0, 3600]")
    if c.external_screen not in ("off", "shadow", "enforce"):
        out.append('external_screen must be "off", "shadow" or "enforce"')
    v = c.external_screen_from
    if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= 10 ** 12:
        out.append("external_screen_from must be a settlement block >= 0")
    if not isinstance(c.external_screen_charged, bool):
        out.append("external_screen_charged must be true or false")
    if not isinstance(c.external_screen_cache_dir, str):
        out.append("external_screen_cache_dir must be a path string")
    v = c.external_screen_cache_mb
    if isinstance(v, bool) or not isinstance(v, int) or not 16 <= v <= 4096:
        out.append("external_screen_cache_mb must be an integer in [16, 4096]")
    if not isinstance(c.external_screen_private, str):
        out.append("external_screen_private must be a path string")
    elif c.external_screen_private and Path(c.external_screen_private).is_file():
        from .external_screen import load_params

        try:
            load_params(c.external_screen_private)
        except (OSError, ValueError, TypeError) as e:
            out.append(f"external_screen_private: {e}")
    for f in ("external_screen_hardened", "external_screen_materialised"):
        if not isinstance(getattr(c, f), bool):
            out.append(f"{f} must be true or false")
    v = c.external_screen_entry_timeout_seconds
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) \
            or not 0.0 < float(v) <= 3600.0:
        out.append("external_screen_entry_timeout_seconds must be a number in (0, 3600]")
    for k, hi in (("lineage_max_rel_l2", 2.0), ("lineage_ratio", 1.0)):
        v = getattr(c, k)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) \
                or not 0.0 < float(v) <= hi:
            out.append(f"{k} must be a number in (0, {hi:g}]")
    if not 0.0 < c.window_ratio_floor < 1.0:
        out.append("window_ratio_floor must be in (0, 1)")
    if not 1.0 <= c.batch_slack <= 4.0:
        out.append("batch_slack must be in [1, 4]")
    if not 0.0 < c.consistency_tol <= 0.05:
        out.append("consistency_tol must be in (0, 0.05]")
    if not 0.0 < c.ablate_layer_min <= c.ablate_all_min <= 1.0:
        out.append("need 0 < ablate_layer_min <= ablate_all_min <= 1")
    if isinstance(c.max_parallel_pods, int) and c.max_parallel_pods > MAX_PARALLEL_PODS:
        out.append(f"max_parallel_pods must be <= {MAX_PARALLEL_PODS} (the box)")
    if c.smoke_windows > c.batch_windows:
        out.append("smoke_windows must be <= batch_windows (one export batch)")
    if c.precommit_forecasts:
        out.append("precommit_forecasts is an owner decision not built yet (hook only)")
    if c.bond_required:
        out.append("bond_required is an owner decision not built yet (hook only)")
    if not 0.0 < c.singleton_audit_fraction <= 1.0:
        out.append("singleton_audit_fraction must be in (0, 1]")
    if not 0.0 < c.singleton_tol <= 1e-2:
        out.append("singleton_tol must be in (0, 0.01]")
    v = c.coupled_gross_tol
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) \
            or not float(c.singleton_tol) < float(v) <= 1.0:
        out.append("coupled_gross_tol must be a number in (singleton_tol, 1]")
    v = c.coupled_max_fraction
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) \
            or not 0.0 <= float(v) <= 0.5:
        out.append("coupled_max_fraction must be a number in [0, 0.5]")
    v = c.coupled_min_windows
    if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= 100:
        out.append("coupled_min_windows must be an integer in [1, 100]")
    if not isinstance(c.reinstate_king, str) or (
            c.reinstate_king and not re.fullmatch(r"[0-9a-f]{64}", c.reinstate_king)):
        out.append('reinstate_king must be "" or a 64-hex arch king digest')
    if not isinstance(c.reinstate_reason, str) or len(c.reinstate_reason) > 200:
        out.append("reinstate_reason must be a string of at most 200 characters")
    out += live_rule_problems(c)
    out += public_suite_problems(c)
    out += public_source_problems(c)
    out += aug_config_problems(c)
    out += side_config_problems(c)
    out += base_config_problems(c)
    if not isinstance(c.reference, dict):
        out.append("reference must be a table")
    elif c.reference:
        out += reference_problems(c.reference)
    if c.pod_sku not in ALLOWED_SKUS:
        out.append(f"pod_sku must be one of {ALLOWED_SKUS} (torch 2.4.1 kernels; never Blackwell)")
    if c.pod_torch != PINNED_TORCH:
        out.append(f"pod_torch must be the pinned {PINNED_TORCH}")
    if c.enabled and not _digest_ref(c.pod_image):
        out.append("pod_image must be pinned as <repo>@sha256:<64 hex> when enabled")
    return out


def lineage_mode_in_force(c) -> str:
    """The lineage rule's mode: ``lineage_mode``, or ``"off"`` when the old
    ``lineage_check = false`` switch is set (back-compat alias). A config
    object without the fields (a test double) is ``"off"``."""
    if getattr(c, "lineage_check", True) is False:
        return "off"
    mode = getattr(c, "lineage_mode", "off")
    return mode if mode in ("off", "shadow", "enforce") else "off"


def live_rule_problems(c: ArchConfig) -> list[str]:
    """Lane B's own live window knobs (owner 2026-12-28)."""
    out = list(live_short_horizon_problems(c.live_short_horizons))
    v = c.live_max_mirror_lag_hours
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
        out.append("live_max_mirror_lag_hours must be a finite number > 0")
    pins, root = c.live_pool_pins, c.live_pool_root
    if not isinstance(pins, str) or not isinstance(root, str):
        return out + ["live_pool_pins / live_pool_root must be strings"]
    if bool(pins) != bool(root):
        out.append("live_pool_pins and live_pool_root are set together (lane B's own pool: "
                   "its pins on the box, its snapshots on the eval host) or not at all")
    for k, v in (("live_pool_pins", pins), ("live_pool_root", root)):
        if v and (not v.startswith("/") or ".." in v.split("/")):
            out.append(f"{k} must be an absolute path without '..'")
    return out


def public_suite_problems(c: ArchConfig) -> list[str]:
    from .bench_public import SUITES

    out = []
    suites = c.public_suites
    if not isinstance(suites, (tuple, list)) or any(not isinstance(x, str) for x in suites):
        return ["public_suites must be a list of suite names"]
    bad = sorted(set(suites) - set(SUITES))
    if bad:
        out.append(f"public_suites: unknown suites {bad} (known {sorted(SUITES)})")
    if len(set(suites)) != len(suites):
        out.append("public_suites: a suite is named twice")
    root = c.public_bench_root
    if not isinstance(root, str) or not root.startswith("/") or ".." in root.split("/"):
        out.append("public_bench_root must be an absolute path without '..'")
    return out


PUBLIC_SOURCES = ("bench", "lane_d_cut")


def lane_d_cut(c) -> bool:
    """Owner 2026-12-29 ~07:45: the normal public half (and every copy's
    parents) is lane D's kept public cut (``public_source = "lane_d_cut"``).
    A config object without the field (a test double) is ``"bench"``."""
    return str(getattr(c, "public_source", "bench") or "bench") == "lane_d_cut"


def public_source_problems(c: ArchConfig) -> list[str]:
    if c.public_source not in PUBLIC_SOURCES:
        return [f"public_source must be one of {PUBLIC_SOURCES}"]
    if c.public_source == "lane_d_cut" and isinstance(c.public_suites, (tuple, list)) \
            and c.public_suites:
        return ['public_source = "lane_d_cut" takes the public half from lane D\'s public '
                "eval cut: set public_suites = [] (one source of the public half)"]
    return []


def aug_from_other_suites(c: ArchConfig) -> bool:
    """Owner 2026-12-27: with the guard on and two or more ``public_suites``,
    the aug parents come from the suites the settlement did NOT draw
    (:func:`.bench_public.aug_windows_from_suites`); the drawn suite is
    judged whole, so it has no series left to withhold."""
    return c.aug_guard_mode != "off" and len(set(c.public_suites or ())) >= 2


def public_keep(c: ArchConfig) -> int:
    """The public candidates the eval host is asked for: the public half,
    plus (augmentation guard on, parents NOT from other suites) the series
    its aug twins come from, which the half never holds (owner 2026-12-26
    red team: twins withheld). With :func:`aug_from_other_suites` the half's
    request is exactly the guard-off one."""
    if lane_d_cut(c):
        # owner 2026-12-29: lane D's whole kept cut (its keep total), the
        # windows lane D scores; the copies' parents are those same windows
        from ..validator.lane_d_public import PUBLIC_KEEP_TOTAL

        return int(PUBLIC_KEEP_TOTAL)
    if c.aug_guard_mode == "off" or aug_from_other_suites(c):
        return int(c.public_windows)
    return int(c.public_windows) + int(c.aug_windows)


def aug_config_problems(c: ArchConfig) -> list[str]:
    """The augmentation guard's knobs (owner 2026-12-26)."""
    from .augment import FAMILIES
    from .stats import AUG_MODES

    out = []
    if c.aug_guard_mode not in AUG_MODES:
        out.append(f"aug_guard_mode must be one of {AUG_MODES}")
    fams = c.aug_families
    if not isinstance(fams, (tuple, list)) or any(not isinstance(x, str) for x in fams) \
            or not fams:
        out.append("aug_families must be a non-empty list of family names")
    else:
        bad = sorted(set(fams) - set(FAMILIES))
        if bad:
            out.append(f"aug_families: unknown families {bad} (known {list(FAMILIES)})")
        if len(set(fams)) != len(fams):
            out.append("aug_families: a family is named twice")
    for k in ("aug_windows", "aug_min_windows"):
        v = getattr(c, k)
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            out.append(f"{k} must be a positive integer")
    for k in ("aug_credit_div", "aug_audit_fraction"):
        v = getattr(c, k)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) \
                or not 0.0 < float(v) <= 1.0:
            out.append(f"{k} must be in (0, 1]")
    if isinstance(c.aug_windows, int) and isinstance(c.aug_min_windows, int) \
            and c.aug_min_windows > c.aug_windows:
        out.append("aug_min_windows must be <= aug_windows")
    if c.aug_guard_mode in ("shadow", "enforce") and c.statistic != "base_skill":
        out.append("aug_guard_mode shadow / enforce needs statistic = \"base_skill\" "
                   "(x is in base-model CRPS units)")
    if c.aug_guard_mode != "off" and isinstance(c.public_windows, int) \
            and not lane_d_cut(c) and c.public_windows < AUG_MIN_PUBLIC:
        out.append(f"aug_guard_mode {c.aug_guard_mode!r} needs public_windows >= "
                   f"{AUG_MIN_PUBLIC} (the public half the aug twins are withheld from)")
    if c.aug_guard_mode == "enforce" and not c.public_suites and not lane_d_cut(c):
        out.append("aug_guard_mode = \"enforce\" needs public_suites (the benchmark-suite "
                   "public half) or public_source = \"lane_d_cut\"")
    out += aug_adaptive_problems(c)
    out += disguise_problems(c)
    return out


def disguise_problems(c: ArchConfig) -> list[str]:
    """The disguised public half's knobs (owner 2026-12-28 ~23:40;
    2026-12-29: ``disguise_windows_per_family`` 0 = every parent)."""
    from ..shared.disguise import (
        ALL_WINDOWS,
        MAX_WINDOWS_PER_FAMILY,
        check_families,
        check_floor_reference,
        check_groups,
        check_hidden_k,
        check_hidden_strata,
        check_margin,
        check_mode,
        check_retro_seeds,
    )
    from ..shared.disguise_real_guard import (
        check_real_guard_k,
        check_real_guard_mode,
        check_real_guard_tau,
    )

    out = []
    for fn, k in ((check_mode, "disguise_mode"),
                  (lambda v: check_families(v, allow_empty=True), "disguise_families"),
                  (check_floor_reference, "disguise_floor_reference"),
                  (check_margin, "disguise_margin"), (check_hidden_k, "disguise_hidden_k"),
                  (check_retro_seeds, "disguise_retro_seeds"),
                  # owner 2026-12-31: the real-data guard
                  (check_real_guard_mode, "disguise_real_guard"),
                  (check_real_guard_k, "disguise_real_guard_k"),
                  (check_real_guard_tau, "disguise_real_guard_tau")):
        try:
            fn(getattr(c, k))
        except ValueError as e:
            out.append(str(e))
    try:
        # owner 2026-12-31: the public draw and the no-public-family pairing
        check_groups(c.disguise_families, c.disguise_public_k, c.disguise_hidden_k)
    except (TypeError, ValueError) as e:
        out.append(str(e))
    try:
        # owner 2026-12-31 / 2027-01-01: the stratified hidden draw ([] = uniform)
        check_hidden_strata(c.disguise_hidden_strata, c.disguise_hidden_k)
    except (TypeError, ValueError) as e:
        out.append(str(e))
    if c.integrity is not None:
        # owner 2027-01-01: crown integrity (a parsed table only)
        from ..shared.crown_integrity import IntegrityConfig, integrity_problems

        if not isinstance(c.integrity, IntegrityConfig):
            out.append("integrity must be a [lane_b_arch.integrity] table")
        else:
            out += [f"integrity: {p}" for p in integrity_problems(c.integrity)]
            if c.integrity.real_guard_mode != "off":
                out.append("integrity real_guard_mode is lane D's switch: lane B enforces the "
                           "real-data guard with disguise_real_guard")
            if c.integrity.on() and c.disguise_mode == "off":
                out.append("integrity needs disguise_mode shadow / enforce")
    for k, lo, hi in (("disguise_windows_per_family", ALL_WINDOWS, MAX_WINDOWS_PER_FAMILY),
                      ("disguise_min_per_family", 1, MAX_WINDOWS_PER_FAMILY),
                      ("disguise_retro_shadow_every", 0, 10_000),
                      ("disguise_retro_max_attempts", 1, 1_000),
                      ("disguise_retro_max_boundaries", 1, 1_000)):
        v = getattr(c, k)
        if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
            out.append(f"{k} must be an integer in [{lo}, {hi}]")
    if isinstance(c.disguise_windows_per_family, int) \
            and isinstance(c.disguise_min_per_family, int) \
            and c.disguise_windows_per_family != ALL_WINDOWS \
            and c.disguise_min_per_family > c.disguise_windows_per_family:
        out.append("disguise_min_per_family must be <= disguise_windows_per_family "
                   "(when it is a cap, > 0)")
    if c.disguise_mode != "off" and c.statistic != "base_skill":
        out.append("disguise_mode shadow / enforce needs statistic = \"base_skill\"")
    if c.disguise_real_guard != "off" and (c.disguise_mode != "enforce"
                                           or str(c.public_source) != "lane_d_cut"):
        # audit of #1166: the guard's raw parents are the job's own lane D cut
        # public windows, and its copies the enforced half's (set the guard
        # "off" before taking disguise_mode off enforce)
        out.append("disguise_real_guard shadow / enforce needs disguise_mode = \"enforce\" and "
                   "public_source = \"lane_d_cut\"")
    if c.disguise_mode != "off" and not c.disguise_floor_reference:
        out.append("disguise_mode shadow / enforce needs disguise_floor_reference (the "
                   "statistic is in its units)")
    return out


def disguise_on(c) -> bool:
    return str(getattr(c, "disguise_mode", "off") or "off") != "off"


def disguise_parent_keep(c) -> int:
    """The lane D public windows the eval host is asked for as the disguised
    copies' parents when the disguised half is on (owner 2026-12-29: lane D's
    whole kept public cut, :data:`~cascade.validator.lane_d_public.PUBLIC_KEEP_TOTAL`,
    the same windows lane D scores; a cap > 0 is applied to the copies, not
    the parents). 0 when off."""
    if not disguise_on(c):
        return 0
    from ..validator.lane_d_public import PUBLIC_KEEP_TOTAL

    return int(PUBLIC_KEEP_TOTAL)


AUG_ADAPTIVE_MODES = ("off", "shadow")


def aug_adaptive_problems(c: ArchConfig) -> list[str]:
    """The adaptive augmentation guard's knobs (owner 2026-12-28)."""
    out = []
    if c.aug_adaptive_mode not in AUG_ADAPTIVE_MODES:
        out.append(f"aug_adaptive_mode must be one of {AUG_ADAPTIVE_MODES}")
    d = c.aug_private_dir
    if not isinstance(d, str) or (d and not d.startswith("/")):
        out.append("aug_private_dir must be an absolute path or \"\"")
    for k, lo, hi in (("aug_adaptive_draw", 1, 10), ("aug_adaptive_windows", 1, 5000),
                      ("aug_heldback_size", 0, 20), ("aug_reserve_size", 0, 200),
                      ("aug_entry_min_cuts", 1, 20), ("aug_entry_min_full_cuts", 1, 20),
                      ("aug_broken_settlements", 1, 100)):
        v = getattr(c, k)
        if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
            out.append(f"{k} must be an integer in [{lo}, {hi}]")
    for k, hi in (("aug_entry_edge_move", 1.0), ("aug_entry_stability", 1.0),
                  ("aug_learned_rise", 10.0), ("aug_broken_retention", 1.0),
                  ("aug_gaming_alert", 1.0)):
        v = getattr(c, k)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) \
                or not 0.0 < float(v) <= hi:
            out.append(f"{k} must be in (0, {hi}]")
    try:
        from ..shared.aug_panel import resolve

        if not isinstance(c.aug_honest_panel, (tuple, list)):
            raise ValueError("aug_honest_panel must be a list")
        resolve(c.aug_honest_panel)
    except ValueError as e:
        out.append(str(e) if "aug_honest_panel" in str(e) else f"aug_honest_panel: {e}")
    if c.aug_adaptive_mode == "shadow" and c.aug_guard_mode == "off":
        out.append("aug_adaptive_mode = \"shadow\" needs aug_guard_mode shadow / enforce "
                   "(the adaptive copies ride the aug windows' fresh launch)")
    return out


def effective_pins(c: ArchConfig) -> dict:
    """The encoder pins in force: the proposed defaults (``side.
    DEFAULT_ENCODERS``) overlaid per channel by ``encoder_pins``."""
    from .side import DEFAULT_ENCODERS

    out = {k: dict(v) for k, v in DEFAULT_ENCODERS.items()}
    for ch, pin in (c.encoder_pins or {}).items():
        if isinstance(pin, dict):
            out[str(ch)] = {**out.get(str(ch), {}), **pin}
    return out


def side_config_problems(c: ArchConfig) -> list[str]:
    from .side import CHANNELS, ENCODED, encoder_pin_problems

    out = []
    allowed = c.side_inputs_allowed
    if not isinstance(allowed, (tuple, list)) or any(not isinstance(x, str) for x in allowed):
        return ["side_inputs_allowed must be a list of channel ids"]
    bad = sorted(set(allowed) - set(CHANNELS))
    if bad:
        out.append(f"side_inputs_allowed: unknown channels {bad} (known {list(CHANNELS)})")
    if not isinstance(c.encoder_pins, dict):
        return out + ["encoder_pins must be a table"]
    unknown = sorted(set(c.encoder_pins) - set(CHANNELS))
    if unknown:
        out.append(f"encoder_pins: unknown channels {unknown}")
    pins = effective_pins(c)
    for ch in allowed:
        if ch in ENCODED:
            out += encoder_pin_problems(ch, pins.get(ch, {}))
    if c.encoder_device not in ("cpu", "cuda"):
        out.append("encoder_device must be cpu or cuda")
    return out


def base_pin_problems(pin) -> list[str]:
    """Why ``pin`` cannot serve as the base model; ``[]`` when its repo,
    every file's sha256 and its runtime image digest are pinned."""
    from .side import _HEX64

    if not isinstance(pin, dict) or not pin:
        return ["base_model is not pinned (pod-time TODO: repo, file sha256s, runtime)"]
    out = []
    if not str(pin.get("repo") or ""):
        out.append("base_model: no repo")
    files = pin.get("files")
    if not isinstance(files, dict) or not files:
        out.append("base_model: no pinned files")
    else:
        for name, sha in files.items():
            if not isinstance(sha, str) or not _HEX64.fullmatch(sha):
                out.append(f"base_model: {name} is not pinned by sha256")
    if not _digest_ref(str(pin.get("runtime") or "")):
        out.append("base_model: runtime must be <repo>@sha256:<64 hex>")
    rev = pin.get("revision")
    if rev is not None and not (isinstance(rev, str) and len(rev) == 40
                                and all(ch in "0123456789abcdef" for ch in rev)):
        out.append("base_model: revision must be a 40-hex Hub commit")
    unknown = sorted(set(pin) - {"repo", "files", "runtime", "license", "params", "revision"})
    if unknown:
        out.append(f"base_model: unknown keys {unknown}")
    return out


def base_config_problems(c: ArchConfig) -> list[str]:
    from .stats import STATISTICS

    out = []
    if c.statistic not in STATISTICS:
        return [f"statistic must be one of {STATISTICS}"]
    for k in ("base_floor", "base_clip"):
        v = getattr(c, k)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            out.append(f"{k} must be a finite number")
    if not out:
        if not 0.0 < c.base_floor <= 1.0:
            out.append("base_floor must be in (0, 1]")
        if not 0.0 < c.base_clip <= 10.0:
            out.append("base_clip must be in (0, 10]")
    if not isinstance(c.base_model, dict):
        return out + ["base_model must be a table"]
    if c.enabled and c.statistic == "base_skill":
        out += base_pin_problems(c.base_model)
    return out


def reference_problems(ref) -> list[str]:
    """Why ``ref`` cannot serve as lane B's pinned reference; ``[]`` when it
    names exactly one source (a Hugging Face ``repo`` at a 40-hex
    ``revision``, or an object ``key`` prefix in the lane D vault bucket), the
    sha256 of both checkpoint files and a short ``label``."""
    if not isinstance(ref, dict) or not ref:
        return ["reference is not pinned"]
    out = []
    unknown = sorted(set(ref) - set(REFERENCE_KEYS))
    if unknown:
        out.append(f"reference: unknown keys {unknown} (known {list(REFERENCE_KEYS)})")
    label = ref.get("label")
    if not isinstance(label, str) or not _REF_LABEL.fullmatch(label):
        out.append("reference: label must be a short plain name (<= 64 chars)")
    repo, rev, key = ref.get("repo"), ref.get("revision"), ref.get("key")
    hub = repo is not None or rev is not None
    if hub and key is not None:
        out.append("reference: name ONE source, repo + revision OR key")
    elif hub:
        if not isinstance(repo, str) or not _REF_REPO.fullmatch(repo) or ".." in repo:
            out.append("reference: repo must be <org>/<name>")
        if not isinstance(rev, str) or not _REF_HEX40.fullmatch(rev):
            out.append("reference: revision must be a 40-hex Hub commit")
    elif key is not None:
        if (not isinstance(key, str) or not _REF_KEY.fullmatch(key) or ".." in key
                or "//" in key or key.endswith("/")):
            out.append("reference: key must be a relative object prefix (no '..', '//', "
                       "leading or trailing '/')")
    else:
        out.append("reference: no source (repo + revision, or key)")
    for k in ("config_sha256", "weights_sha256"):
        v = ref.get(k)
        if not isinstance(v, str) or not _REF_HEX64.fullmatch(v):
            out.append(f"reference: {k} must be 64 lowercase hex")
    return out


def reference_files(ref) -> dict:
    """``{file name: sha256}`` of the pinned reference checkpoint."""
    return {"config.json": str(ref["config_sha256"]),
            "weights.safetensors": str(ref["weights_sha256"])}


def reference_digest(ref) -> str:
    """The reference's identity: sha256 of the canonical JSON of its two
    file pins (sorted keys, compact separators). Independent of where it is
    fetched from and of its label. It names the bar in job keys and verdict
    rows wherever the lane D king's digest stands without a reference."""
    blob = json.dumps(reference_files(ref), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _digest_ref(ref: str) -> bool:
    if not isinstance(ref, str) or "@sha256:" not in ref:
        return False
    hexpart = ref.rsplit("@sha256:", 1)[1]
    return len(hexpart) == 64 and all(ch in "0123456789abcdef" for ch in hexpart)


def load_arch_config(path: str | Path | None = DEFAULT_PATH) -> ArchConfig:
    """The knobs at ``path``; an absent file is the default (track OFF)."""
    if path is None:
        return ArchConfig()
    p = Path(path)
    if not p.is_file():
        return ArchConfig()
    raw = tomllib.loads(p.read_text(encoding="utf-8"))
    table = raw.get("lane_b_arch", raw)
    if not isinstance(table, dict):
        raise ValueError("laneb_arch.toml: [lane_b_arch] must be a table")
    known = {f.name for f in fields(ArchConfig)}
    unknown = sorted(set(table) - known)
    if unknown:
        raise ValueError(f"laneb_arch.toml: unknown keys {unknown}")
    if "side_inputs_allowed" in table:
        table = {**table, "side_inputs_allowed": tuple(table["side_inputs_allowed"])}
    if "public_suites" in table and isinstance(table["public_suites"], list):
        # owner 2026-12-23: the benchmark-suite public half (a TOML array)
        table = {**table, "public_suites": tuple(table["public_suites"])}
    if "aug_families" in table and isinstance(table["aug_families"], list):
        # owner 2026-12-26: the augmentation guard's families (a TOML array)
        table = {**table, "aug_families": tuple(table["aug_families"])}
    if "disguise_families" in table and isinstance(table["disguise_families"], list):
        # owner 2026-12-28 ~23:40: the disguised half's families (a TOML array)
        table = {**table, "disguise_families": tuple(table["disguise_families"])}
    if "disguise_hidden_strata" in table and isinstance(table["disguise_hidden_strata"], list):
        # owner 2026-12-31 / 2027-01-01: the stratified hidden draw's slots
        table = {**table, "disguise_hidden_strata": tuple(table["disguise_hidden_strata"])}
    if "aug_honest_panel" in table and isinstance(table["aug_honest_panel"], list):
        # owner 2026-12-28 ~23:10: names / pin tables -> pinned models (hashable)
        from ..shared.aug_panel import resolve

        table = {**table, "aug_honest_panel": resolve(table["aug_honest_panel"])}
    if "live_short_horizons" in table and isinstance(table["live_short_horizons"], dict):
        # owner 2026-12-28: a TOML table {frequency class: points}
        table = {**table, "live_short_horizons": dict(table["live_short_horizons"])}
    if "integrity" in table:
        # owner 2027-01-01: [lane_b_arch.integrity] (crown integrity)
        from ..shared.crown_integrity import parse_integrity

        table = {**table, "integrity": parse_integrity(table["integrity"], "lane_b_arch")}
    if "reference" in table:
        # [lane_b_arch.reference] (owner 2026-12-21): a sub-table; anything
        # else is refused by config_problems ("reference must be a table")
        ref = table["reference"]
        table = {**table, "reference": dict(ref) if isinstance(ref, dict) else ref}
    return ArchConfig(**table)


# ── consensus terms (signed [lane_b]; the frozen satellites read these) ──────


@dataclass(frozen=True)
class ConsensusTerms:
    gain_margin: float
    alpha: float
    tau_domain: float
    tau_public: float
    min_target_windows: int
    min_target_clusters: int
    bootstrap_B: int


def consensus_terms(lane_b_cfg) -> ConsensusTerms:
    return ConsensusTerms(
        gain_margin=float(lane_b_cfg.gain_margin), alpha=float(lane_b_cfg.alpha),
        tau_domain=float(lane_b_cfg.tau_domain), tau_public=float(lane_b_cfg.tau_public),
        min_target_windows=int(lane_b_cfg.min_target_windows),
        min_target_clusters=int(lane_b_cfg.min_target_clusters),
        bootstrap_B=int(lane_b_cfg.bootstrap_B))


def arch_slot_problems(lane_b_cfg) -> list[str]:
    """Why the loaded ``[lane_b]`` is NOT the v2 one-slot layout the frozen
    890fe6d1 ``check_lane_b`` pays (PLAN §2 launch blockers), else ``[]``.
    The validator refuses to fold an arch verdict while any is present."""
    from ..shared.lane_b import lane_b_slots

    out = []
    slots = tuple(lane_b_slots(lane_b_cfg))
    if slots != (SLOT,):
        out.append(f"[lane_b] slots are {list(slots)}, not [{SLOT!r}] (domains = [\"arch\"], "
                   "horizon_targets = false, suite_targets = false)")
    if bool(getattr(lane_b_cfg, "horizon_targets", True)) and getattr(lane_b_cfg, "horizons", ()):
        out.append("[lane_b] horizon_targets must be false (equal slot split, one slot)")
    if int(getattr(lane_b_cfg, "acceptance_from_block", 0) or 0) != 0:
        out.append("[lane_b] acceptance_from_block must be 0 (the frozen checker otherwise "
                   "demands a warm-start merge proof for every payout: 100 % burn)")
    if bool(getattr(lane_b_cfg, "suite_targets", False)):
        out.append("[lane_b] suite_targets must be false")
    if str(getattr(lane_b_cfg, "remainder", "burn")) != "burn":
        out.append("[lane_b] remainder must stay \"burn\"")
    return out


# ── lane D timing (owner 2026-12-09: scoring like lane D) ────────────────────


@dataclass(frozen=True)
class Timing:
    forward_margin_hours: float
    eval_delay_hours: float
    per_source_cap: float
    source: str


def timing_in_force(c: ArchConfig, lane_d_cfg=None) -> Timing:
    """Lane B's window timing at a settlement: never looser than the
    ``[lane_d]`` in force (seq 13: forward_margin_hours 1.0, eval_delay_hours
    24.0, max_source_share 0.10), re-read by the caller every settlement.
    Without a lane D view (or ``timing_from_lane_d = false``) the knobs."""
    fm, ed, cap = float(c.forward_margin_hours), float(c.eval_delay_hours), 0.10
    if not c.timing_from_lane_d or lane_d_cfg is None:
        return Timing(fm, ed, cap, "laneb_arch.toml")
    d_fm = float(getattr(lane_d_cfg, "forward_margin_hours", 0.0) or 0.0)
    d_ed = float(getattr(lane_d_cfg, "eval_delay_hours", 0.0) or 0.0)
    d_cap = getattr(lane_d_cfg, "max_source_share", None)
    cap = float(d_cap) if d_cap is not None and 0 < float(d_cap) <= 1 else cap
    return Timing(max(fm, d_fm), max(ed, d_ed), cap, "max(laneb_arch.toml, [lane_d] in force)")


def lane_d_param_cap(c: ArchConfig, lane_d_weights) -> tuple[int, int]:
    """``(lane D king params, cap)``: the CURRENT lane D king's element
    count (its weights.safetensors header, torch-free) and
    ``floor(param_cap_factor x`` it). The caller re-reads it every settlement
    (owner 2026-12-09: the cap is pinned to the current lane D king). With a
    pinned reference (owner 2026-12-21) the caller passes the REFERENCE's
    weights instead: ``(reference params, floor(param_cap_factor x`` them))."""
    from .artifact import base_param_count

    base = int(base_param_count(Path(lane_d_weights)))
    return base, int(math.floor(float(c.param_cap_factor) * base))
