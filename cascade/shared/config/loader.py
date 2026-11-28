"""chain.toml path defaults, retired keys and load_chain_config."""

from __future__ import annotations

import re
import sys
import tomllib  # py311+
from dataclasses import replace
from pathlib import Path

from .chain_config import ChainConfig
from .generation import parse_generation
from .lane_c import parse_lane_c
from .lane_d import RETIRED_LANE_D_F4_KEYS, RETIRED_LANE_D_KEYS, parse_lane_d
from .marketcast import check_marketcast_arming, parse_marketcast
from .money import parse_money_safety, parse_validator_cache
from .reliability import parse_reliability
from .rounds import RoundConfig, check_rollover_alignment
from .scoring import (
    EvalConfig,
    ScoringConfig,
    _bench_gate_tolerance,
    _bench_gate_win_rate,
    _gift_gate_mode,
    _margin_mode,
    check_margin_v2,
    check_pad_mask,
    check_shared_ladder,
    parse_bench_workers,
)
from .sections import (
    ActivationConfig,
    DependencyConfig,
    GeneratorConfig,
    ManifestConfig,
    StaticGuardConfig,
    StorageConfig,
    SubnetConfig,
    TelemetryConfig,
    ValidatorConfig,
    WandbConfig,
    parse_netconfig,
)
from .training import parse_training_contract
from .v2 import (
    V2Config,
    check_bench_source,
    check_sentinel_from_block,
    check_v2_activation,
    parse_lane_b,
    parse_v2_economics,
)
from .validators import (
    _validate_packed_sources_mode,
    validate_accepted_fields,
    validate_champion_publish,
    validate_corpus_target_points,
    validate_dedup_mode,
    validate_funded_field_cap,
    validate_funded_host_bench_floor,
    validate_funded_mode,
    validate_funded_pod_skus,
    validate_funded_pods,
    validate_funded_price_cap,
    validate_funded_sku_wall_seconds,
    validate_host_blocklist,
    validate_measured_image,
    validate_nonneg_count,
    validate_nonneg_seconds,
    validate_real_corpus_ref,
    validate_sandbox_mode,
    validate_watchdog_tolerance,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CHAIN_TOML = REPO_ROOT / "chain.toml"
if not DEFAULT_CHAIN_TOML.is_file():
    # Wheels have no checkout root. Ship the same reviewed defaults in-package.
    DEFAULT_CHAIN_TOML = Path(__file__).resolve().parents[2] / "data" / "chain.toml"


# Keys of the retired boundary-round trainer (heat screen, tie run-off, duel
# seating and its activation blocks, commit witness, field-wide dedup screen +
# behavioural probe + its retained token prefix, unfunded-boundary skipping,
# scratch shadow). Deployed chain.tomls still carry them; the loader reads only the keys it knows, so these load and are IGNORED.
# Listed so that stays a deliberate, tested property (tests/unit/test_config.py)
# rather than an accident — never re-use one of these names for a new knob.
RETIRED_KEYS: dict[str, frozenset[str]] = {
    "round": frozenset({
        "heat_num_samples", "heat_infra_requeues", "tie_runoff_windows",
        "tie_runoff_phase_seconds", "init_gate_mode", "duel_field_cap",
        "duel_seat_all", "genesis_generator_ref", "skip_unfunded_rounds",
        "max_rounds_per_day", "funded_capacity_probe", "funded_capacity_reserve",
        "commit_witness_path", "dedup_config_only_enforce",
        "dedup_config_only_from_block", "dedup_phase_seconds", "dedup_plan_seconds",
        "dedup_probe_mode", "dedup_probe_series", "dedup_probe_generate_seconds",
        "dedup_probe_budget_seconds", "dedup_probe_allow_weak_sandbox",
        "dedup_max_tokens", "duel_from_block", "funded_activation_block",
    }),
    "telemetry": frozenset({"scratch_shadow_every_rounds"}),
    # rev6.18 B12: the DEC-CA-0034 init gate's mode / tolerance. Its legacy
    # shadow window is [scoring] init_gate_retired_from_block.
    "scoring": frozenset({"init_gate_mode", "init_gate_tolerance"}),
    # rev6.18 B11: confirm_on_king_change and the DEC-CA-0062 keys; rev6.18
    # F4 (A7, D24): the W5i backtest keys and the A10 slice.
    "lane_d": RETIRED_LANE_D_KEYS | RETIRED_LANE_D_F4_KEYS,
    # Parsed by older releases (hf_cache_seconds was REQUIRED there), read by none.
    "eval": frozenset({"eval_source"}),
    "validator": frozenset({"hf_cache_seconds"}),
    # DEC-CA-0073 (owner 2026-11-24): lane C / MarketCast pay is the
    # gain-scaled full-pay duration ([lane_c] full_pay_min_days /
    # full_pay_max_days / full_pay_max_gain); the gain-tiered period, its
    # decay and the TTL are gone. Overlays naming these are refused.
    "lane_c": frozenset({"full_pay_tiers", "half_life_rounds", "floor", "win_ttl_eras"}),
    "marketcast": frozenset({"full_pay_tiers"}),
    # LANE_D_PLAN rev6.22 (owner 2026-11-24): lane B slots pay in full until
    # replaced, so the gain-tiered decay and the payout TTL are gone. Lane C
    # keeps its own keys of the same names.
    "lane_b": frozenset({"full_pay_tiers", "half_life_rounds", "floor", "win_ttl_eras"}),
}


CKPT_TRANSPORTS = ("ssh", "r2")
_BUCKET_RE = re.compile(r"^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$")


def parse_ckpt_transport(r: dict) -> dict:
    """The ``[round]`` checkpoint-transport knobs (r2 direct harvest), parsed
    and validated: ``funded_harvest_transport``, ``ckpt_relay_host``,
    ``min_free_disk_gb``, ``ckpt_r2_bucket``, ``ckpt_r2_prefix``. Unknown
    transports and malformed buckets/prefixes fail loud — a typo silently
    falling back to the ssh path would re-open the 2026-10-31 disk incident."""
    transport = str(r.get("funded_harvest_transport", "ssh")).strip().lower()
    if transport not in CKPT_TRANSPORTS:
        raise ValueError(f"[round] funded_harvest_transport={transport!r} invalid; "
                         f"expected one of {CKPT_TRANSPORTS}")
    relay = r.get("ckpt_relay_host", "")
    if not isinstance(relay, str):
        raise ValueError("[round] ckpt_relay_host must be a hosts-file entry name (string)")
    gb = r.get("min_free_disk_gb", 30.0)
    if isinstance(gb, bool) or not isinstance(gb, (int, float)) or not (0 <= float(gb) < 1e6):
        raise ValueError(f"[round] min_free_disk_gb must be a finite number >= 0; got {gb!r}")
    bucket = str(r.get("ckpt_r2_bucket", "") or "").strip()
    if bucket and not _BUCKET_RE.match(bucket):
        raise ValueError(f"[round] ckpt_r2_bucket={bucket!r} is not a valid bucket name")
    prefix = str(r.get("ckpt_r2_prefix", "ckpt/"))
    if (prefix.startswith("/") or ".." in prefix.split("/")
            or not re.fullmatch(r"[A-Za-z0-9._/-]*", prefix)):
        raise ValueError(f"[round] ckpt_r2_prefix={prefix!r} invalid (relative key prefix, "
                         "letters/digits/._-/ only, no '..')")
    if prefix and not prefix.endswith("/"):
        prefix += "/"
    return {"funded_harvest_transport": transport, "ckpt_relay_host": relay.strip(),
            "min_free_disk_gb": float(gb), "ckpt_r2_bucket": bucket,
            "ckpt_r2_prefix": prefix}


def _compile_spec_instance(spec, mc_raw: dict):
    """W-CMP2: ``(instance MarketCastConfig, its competition table)`` of an
    accepted non-``mkt`` spec; ``ValueError`` when it cannot run."""
    from dataclasses import replace as _replace

    from ..competition_spec import compile_instance
    from .lane_c import register_spec_kind
    from .marketcast import draw_problems, parse_marketcast

    register_spec_kind(spec.id)
    inst_raw, comp = compile_instance(spec, mc_raw)
    mc_i = parse_marketcast(inst_raw, open_classes=True)
    mc_i = _replace(mc_i, from_block=int(comp["from_block"]))
    why = draw_problems(mc_i)
    if not mc_i.base_sha256 or not mc_i.base_ref:
        why = ["the base model is not pinned"] + list(why)
    if why:
        raise ValueError("; ".join(why))
    import json as _json

    return mc_i, comp, _json.dumps(inst_raw, sort_keys=True, separators=(",", ":"))


def parse_chain_config(raw: dict) -> ChainConfig:
    """Parse an already-loaded ``chain.toml`` table (``tomllib`` shape).

    Every load check runs on it, so a table built in memory — ``chain.toml``
    merged with an owner-signed network-config overlay (DEC-CA-0057,
    :mod:`cascade.shared.netconfig`) — passes exactly the validation a file
    on disk does. ``raw`` is not mutated; the result keeps it as ``.raw``."""
    if not isinstance(raw, dict):
        raise TypeError("parse_chain_config needs a chain.toml table (dict)")
    return load_chain_config(raw=raw)


def load_chain_config(path: Path | str | None = None, *, raw: dict | None = None) -> ChainConfig:
    """Load and parse ``chain.toml``. Raises on a missing file or unsupported
    (too-old) schema; warns and proceeds on a newer schema. ``raw`` (an
    already-loaded table, see :func:`parse_chain_config`) skips the file."""
    if raw is None:
        p = Path(path) if path is not None else DEFAULT_CHAIN_TOML
        if not p.exists():
            raise FileNotFoundError(f"chain.toml not found at {p}")
        with p.open("rb") as fh:
            raw = tomllib.load(fh)

    # Legacy configurations remain unchanged; direct activation fails closed.
    from ..direct_moe import parse_direct_config
    parse_direct_config(raw.get("direct_moe", {}))

    schema = int(raw.get("schema_version", 0))
    if schema < 1:
        raise ValueError(f"chain.toml schema_version={schema} unsupported; need >=1")
    if schema > 1:
        print(
            f"warning: chain.toml schema_version={schema} is newer than this code (1); "
            "fields may be ignored",
            file=sys.stderr,
        )

    sub = raw.get("subnet", {})
    g = raw["generator"]
    t = raw["training"]
    e = raw["eval"]
    s = raw["scoring"]
    d = raw["dependencies"]
    sg = raw["static_guard"]
    st = raw.get("storage", {})
    m = raw["manifest"]
    v = raw["validator"]
    r = raw.get("round", {})
    wb = raw.get("wandb", {})
    tm = raw.get("telemetry", {})

    # Generator code never runs on the orchestrator / a validator without a
    # hardened sandbox (CLAUDE.md operational invariant).
    from ..sandbox_policy import check_generator_sandbox_config
    check_generator_sandbox_config(g, r)

    # Scheduled cadence change — reject a seam that would cut a round short.
    # Both grids must agree at the activation block, else the epoch containing
    # it has two different lengths depending on which side you ask from.
    _eb = int(r.get("epoch_blocks", 7200))
    _ebp = int(r.get("epoch_blocks_prev", 0))
    _eab = int(r.get("epoch_activation_block", 0))
    if bool(_ebp) != bool(_eab):
        raise ValueError(
            "[round] epoch_blocks_prev and epoch_activation_block must be set "
            f"together (got prev={_ebp}, activation={_eab}); both 0 = no "
            "scheduled cadence change"
        )
    if _eab:
        if _ebp < 1 or _eb < 1:
            raise ValueError(
                f"[round] epoch_blocks={_eb} and epoch_blocks_prev={_ebp} must both be >= 1"
            )
        if _eab % _eb or _eab % _ebp:
            raise ValueError(
                f"[round] epoch_activation_block={_eab} must be a multiple of BOTH "
                f"epoch_blocks={_eb} and epoch_blocks_prev={_ebp} — otherwise the "
                "round spanning the seam has no well-defined length"
            )

    # Rolling intake + era king (DEC-CA-0043): every block key names ONE
    # rollover block, aligned to the grid on both sides of it, and the era
    # king gate never precedes the corrections it stacks on. A misaligned or
    # split rollover would let one node open an era where another still runs
    # boundary rounds — refuse to load rather than fork the fleet. The same
    # check guards a rollover resolved at runtime from validator signals
    # (DEC-CA-0045, ``cascade.shared.activation.apply_activation``).
    # Dethrone bar v2 (DEC-CA-0049): refuse a half-configured or floorless bar.
    _mv2_start = float(s.get("win_margin_start_v2", 0.0) or 0.0)
    _mv2_end = float(s.get("win_margin_end_v2", 0.0) or 0.0)
    _mv2_blocks = int(s.get("margin_warmup_blocks_v2", 0) or 0)
    _mv2_from = int(s.get("margin_v2_from_block", 0) or 0)
    check_margin_v2(_mv2_start, _mv2_end, _mv2_blocks, _mv2_from)
    check_pad_mask(e.get("pad_mask_from_block", 0))
    check_shared_ladder(int(e.get("shared_ladder_windows", 0) or 0),
                        int(e.get("shared_ladder_from_block", 0) or 0),
                        tuple(e.get("scored_horizons", ()) or ()),
                        int(e.get("scored_from_block", 0) or 0))
    _rolling = max(0, int(r.get("rolling_from_block", 0) or 0))
    _era_king = max(0, int(s.get("era_king_from_block", 0) or 0))
    _tenure_blocks = max(0, int(s.get("tenure_blocks_from_block", 0) or 0))
    _era_settlements = max(0, int(r.get("era_settlements", 0) or 0))
    check_rollover_alignment(
        rolling_from_block=_rolling,
        era_king_from_block=_era_king,
        tenure_blocks_from_block=_tenure_blocks,
        epoch_blocks=_eb,
        epoch_blocks_prev=_ebp,
        epoch_activation_block=_eab,
        era_settlements=_era_settlements,
        cohort_maxt_from_block=max(0, int(s.get("cohort_maxt_from_block", 0) or 0)),
        cohort_maxt_increment_from_block=max(
            0, int(s.get("cohort_maxt_increment_from_block", 0) or 0)),
        funded_pods=str(r.get("funded_pods", "off") or "off"),
        funded_king_rent=bool(r.get("funded_king_rent", False)),
    )

    # Stake-weighted activation (DEC-CA-0045): validators signal readiness on
    # chain; the rollover block is resolved from those signals at runtime when
    # the DEC-CA-0043 keys are 0. Validated here so a bad threshold or grid
    # never reaches the resolver.
    _forf_succ = str(s.get("forfeit_successor_hotkey", "") or "").strip()
    if _forf_succ and _forf_succ in {str(x) for x in (s.get("forfeit_hotkeys", ()) or ())}:
        raise ValueError(
            f"[scoring] forfeit_successor_hotkey={_forf_succ!r} is itself listed in "
            "forfeit_hotkeys — a forfeited hotkey cannot be crowned")
    ac = raw.get("activation", {})
    _act_feature = str(ac.get("feature", "") or "").strip()
    if _act_feature and not re.fullmatch(r"[A-Za-z0-9._-]+", _act_feature):
        raise ValueError(
            f"[activation] feature={_act_feature!r} must be a token of letters, digits, "
            "'.', '_' or '-' (it is written verbatim into the on-chain note)")
    _act_threshold = float(ac.get("threshold", 0.51))
    if not (0.0 < _act_threshold <= 1.0):
        raise ValueError(
            f"[activation] threshold={_act_threshold} must be in (0, 1] (a fraction "
            "of eligible validator stake)")
    _act_grid_after = max(0, int(ac.get("epoch_blocks_after", 0) or 0))
    if _act_grid_after and _eb % _act_grid_after:
        raise ValueError(
            f"[activation] epoch_blocks_after={_act_grid_after} must divide "
            f"[round] epoch_blocks={_eb}: the resolved rollover is a boundary of "
            "the grid before it and must be one of the grid after it too")
    if _act_feature and not _rolling:
        # The block the fleet resolves is ANY boundary of the loaded grid plus
        # one; ``apply_activation`` must be able to arm it (the DEC-CA-0043
        # rule: it starts an era on the grid after it). Refuse a config whose
        # lock-in could resolve a block the node then cannot apply.
        if _era_settlements < 1:
            raise ValueError(
                "[round] era_settlements must be >= 1 when [activation] feature is set "
                "(the resolved rollover opens an era)")
        _era_after = (_act_grid_after or _eb) * _era_settlements
        if _eb % _era_after:
            raise ValueError(
                f"[round] epoch_blocks={_eb} must be a multiple of the era after the "
                f"rollover ({_act_grid_after or _eb} × era_settlements={_era_settlements} "
                f"= {_era_after}), or a lock-in at some boundary resolves a rollover "
                "that cannot start an era")
        if str(r.get("funded_pods", "off") or "off") != "rent" or not bool(
                r.get("funded_king_rent", False)):
            raise ValueError(
                "[activation] feature is set but [round] funded_pods/funded_king_rent are "
                "not \"rent\"/true — the resolved rollover could not be applied")

    # cascade v2 (DEC-CA-0050): ONE typed activation block. The post-v2
    # contract rides on the live one as a schedule (never in contract_digest);
    # lane B launches separately, leaving the full allocation to lane A first.
    v2raw = raw.get("v2", {}) or {}
    _v2_from = max(0, int(v2raw.get("from_block", 0) or 0))
    training = parse_training_contract(t)
    v2_training = (parse_training_contract(v2raw["training"])
                   if isinstance(v2raw.get("training"), dict) else None)
    check_v2_activation(
        from_block=_v2_from, has_contract=v2_training is not None,
        epoch_blocks=_eb, epoch_blocks_prev=_ebp, epoch_activation_block=_eab,
        era_settlements=_era_settlements, rolling_from_block=_rolling,
        activation_feature=str(ac.get("feature", "") or ""))
    if v2_training is not None:
        if v2_training.train_seed_salt != training.train_seed_salt:
            raise ValueError(
                "[v2.training] train_seed_salt must equal [training] train_seed_salt "
                "(round seeds are derived from it where the era is not known)")
        if v2_training.extra_sizes or v2_training.budget_denomination_after:
            raise ValueError("[v2.training] carries no [[sizes]] and no "
                             "budget_denomination_after schedule")
        training = replace(training, v2_from_block=_v2_from, v2_contract=v2_training)
    generation = parse_generation(raw.get("generation"))
    # DEC-CA-0053: a contract that trains on shards needs the CPU tier.
    for name, c in (("[training]", training), ("[v2.training]", v2_training)):
        if c is not None and c.corpus_mode == "shards" and not generation.enabled:
            raise ValueError(f"{name} corpus_mode = 'shards' needs [generation] enabled = true "
                             "(the CPU tier materialises the shards)")
    lb_raw = raw.get("lane_b", {}) or {}
    _lb_from = lb_raw.get("from_block", 0)
    if type(_lb_from) is not int or _lb_from < 0:
        raise ValueError("[lane_b] from_block must be an integer >= 0 (0 = off)")
    if _lb_from:
        if not _v2_from or _lb_from < _v2_from:
            raise ValueError("[lane_b] from_block needs [v2] from_block set and must be "
                             "at or after it")
        _lb_grid = _ebp if (_eab and _ebp and _lb_from < _eab) else _eb
        _lb_era = max(1, _lb_grid) * max(1, _era_settlements)
        if _lb_from % _lb_era:
            raise ValueError(f"[lane_b] from_block={_lb_from} must be an era boundary "
                             f"(a multiple of {_lb_era})")
    _lb_until = lb_raw.get("until_block", 0)
    if type(_lb_until) is not int or _lb_until < 0:
        raise ValueError("[lane_b] until_block must be an integer >= 0 (0 = no end)")
    if _lb_until:
        # containment kill switch (owner 2026-11-24): an era boundary after
        # the launch; the settlement AT it is lane B's last paid one
        if _lb_until <= _lb_from:
            raise ValueError(f"[lane_b] until_block={_lb_until} must follow from_block="
                             f"{_lb_from}")
        _lbu_grid = _ebp if (_eab and _ebp and _lb_until < _eab) else _eb
        _lbu_era = max(1, _lbu_grid) * max(1, _era_settlements)
        if _lb_until % _lbu_era:
            raise ValueError(f"[lane_b] until_block={_lb_until} must be an era boundary "
                             f"(a multiple of {_lbu_era})")
    # Public launch blocks name era STARTS; the settlement AT that boundary
    # belongs to the preceding era. Keep LaneBConfig.active's inclusive API.
    lane_b = parse_lane_b(lb_raw, from_block=(_lb_from + 1 if _lb_from else 0),
                          era_settlements=_era_settlements,
                          # DEC-CA-0059 horizon targets = the scored ladder
                          horizons=tuple(int(h) for h in (e.get("scored_horizons", ())
                                                          or ())),
                          v2_from_block=_v2_from,
                          # D42: lane B's GPU list starts as [round]'s (its own key)
                          round_funded_pod_skus=validate_funded_pod_skus(
                              r.get("funded_pod_skus", ())),
                          # D38: the suite-target cap stays within [generator]'s
                          generator_max_repo_mb=int(g.get("max_repo_mb", 2048)))
    _mg = int(lane_b.merge_guard_from_block)
    if _mg and _v2_from:
        # a typed merge-guard block is an era boundary at/after the v2 go-live
        # (the era-init gate keys on era starts; DEC-CA-0050 merge guards)
        _mg_grid = _ebp if (_eab and _ebp and 0 < _mg < _eab) else _eb
        _mg_era = max(1, _mg_grid) * max(1, _era_settlements)
        if _mg < _v2_from or _mg % _mg_era:
            raise ValueError(f"[lane_b] merge_guard_from_block={_mg} must be an era boundary "
                             f"(a multiple of {_mg_era}) at or after [v2] from_block="
                             f"{_v2_from}")
    _ab = int(lane_b.acceptance_from_block)
    if _ab:
        _ab_grid = _ebp if (_eab and _ebp and 0 < _ab < _eab) else _eb
        _ab_era = max(1, _ab_grid) * max(1, _era_settlements)
        if not _v2_from or _ab < _v2_from or _ab % _ab_era:
            raise ValueError("[lane_b] acceptance_from_block must be an era boundary "
                             "at or after [v2] from_block")
    # DEC-CA-0056: lane C's typed block must be an era boundary on the grid
    # in force at it, at or after the v2 go-live (checked inside parse_lane_c).
    # DEC-CA-0064: [marketcast] suites admit the mkt:<suite> lane-C targets
    # whether or not MarketCast is armed (MarketCast-only lane C, owner
    # 2026-10-20: the shipped targets must load with it off; active_targets
    # then counts none of them and lane C's share burns). Its cross-table
    # arming checks run below.
    lc_raw = raw.get("lane_c", {}) or {}
    # DEC-CA-0075 (W-CMP): declarative lane-C competitions. A spec composed
    # of registry blocks compiles onto its runner's tables (MarketCast:
    # [marketcast] + [lane_c.competitions.mkt]) and is then parsed by the
    # SAME parsers; a refused spec (unknown block, no runner) never raises —
    # its competition is inert and its share burns (typed, logged).
    from ..competition_spec import compile_marketcast, parse_specs

    _specs_ok, _specs_bad = parse_specs(lc_raw.get("specs") if isinstance(lc_raw, dict)
                                        else None)
    mc_raw = raw.get("marketcast", {}) or {}
    _mkt_spec = next((sp for sp in _specs_ok if sp.id == "mkt"), None)
    if _mkt_spec is not None:
        _comps = lc_raw.get("competitions") if isinstance(lc_raw, dict) else None
        mc_raw, _mkt_comp = compile_marketcast(
            _mkt_spec, mc_raw, (_comps or {}).get("mkt") if isinstance(_comps, dict) else None)
        if _mkt_comp is not None:
            lc_raw = {**lc_raw, "competitions": {**(_comps or {}), "mkt": _mkt_comp}}
    for _r in _specs_bad:
        import logging

        logging.getLogger("cascade.config").error(
            "lane-C competition spec %r REFUSED (%s): %s — it judges nothing and its share "
            "burns", _r.id, _r.code, _r.reason)
        if _r.id == "mkt":
            mc_raw = {**mc_raw, "refused": _r.code}
    marketcast = parse_marketcast(mc_raw)
    # W-CMP2 (DEC-CA-0075): every other accepted spec is an INSTANCE of the
    # multi-instance MarketCast runner — its own kind, targets, competition
    # and compiled table (the legacy [marketcast] model pins and bounds, its
    # own data / metrics / rules). One that cannot compile is refused (typed,
    # its share burns), never a load failure.
    _instances: list = []
    _inst_targets: list = []
    _inst_comps: dict = {}
    _ok_after: list = []
    _bad_after: list = list(_specs_bad)
    for _sp in _specs_ok:
        if _sp.id == "mkt":
            _ok_after.append(_sp)
            continue
        try:
            _mi = _compile_spec_instance(_sp, raw.get("marketcast", {}) or {})
            # its start / end on the era grid, inside lane C (else the lane-C
            # parser would refuse the whole table: a refusal, never a failure)
            _fb_i = int(_mi[1]["from_block"])
            _ub_i = int(_mi[1].get("until_block", 0) or 0)
            for _nm, _b in (("from_block", _fb_i), ("until_block", _ub_i)):
                _eb_i = max(1, _ebp if (_eab and _ebp and 0 < _b < _eab) else _eb) * max(
                    1, _era_settlements)
                if _b and _b % _eb_i:
                    raise ValueError(f"{_nm}={_b} is not an era boundary (era {_eb_i})")
            _lcf0 = int(lc_raw.get("from_block", 0) or 0) if isinstance(lc_raw, dict) else 0
            if not _lcf0 or _fb_i < _lcf0:
                raise ValueError(f"from_block={_fb_i} must be >= [lane_c] from_block "
                                 f"({_lcf0 or 'unset'})")
            if _ub_i and _ub_i <= _fb_i:
                raise ValueError(f"until_block={_ub_i} must be after from_block={_fb_i}")
        except ValueError as _exc:
            from ..competition_spec import SpecRefusal

            _r = SpecRefusal(_sp.id, "bad_value", f"instance does not compile: {_exc}")
            import logging

            logging.getLogger("cascade.config").error(
                "lane-C competition spec %r REFUSED (%s): %s — it judges nothing and its share "
                "burns", _r.id, _r.code, _r.reason)
            _bad_after.append(_r)
            continue
        _mc_i, _comp_i, _tbl_i = _mi
        _instances.append((_sp.id, _mc_i, _tbl_i))
        _inst_targets += [f"{_sp.id}:{n}" for n in _mc_i.target_names]
        _inst_comps[_sp.id] = _comp_i
        _ok_after.append(_sp)
    _specs_ok, _specs_bad = tuple(_ok_after), tuple(sorted(_bad_after, key=lambda r: r.id))
    if _instances:
        from .lane_c import DEFAULT_TARGETS as _LC_DEFAULT_TARGETS

        _comps0 = lc_raw.get("competitions") if isinstance(lc_raw, dict) else None
        _comps1 = dict(_comps0 or {})
        if not _comps0:
            # the derived default made explicit (one weight-1 competition per
            # configured kind), so the instances can join it
            _t0 = lc_raw.get("targets", _LC_DEFAULT_TARGETS) if isinstance(lc_raw, dict) else ()
            for _k in sorted({str(t).partition(":")[0] for t in (_t0 or ())}):
                _comps1.setdefault(_k, {})
        _comps1.update(_inst_comps)
        _t = list(lc_raw.get("targets", _LC_DEFAULT_TARGETS) if isinstance(lc_raw, dict)
                  else _LC_DEFAULT_TARGETS)
        lc_raw = {**lc_raw, "targets": _t + [t for t in _inst_targets if t not in _t],
                  "competitions": _comps1}
    _lc_from = int(lc_raw.get("from_block", 0) or 0) if isinstance(lc_raw, dict) else 0
    _lc_grid = _ebp if (_eab and _ebp and 0 < _lc_from < _eab) else _eb
    lane_c = parse_lane_c(
        lc_raw, v2_from_block=_v2_from,
        era_blocks=max(1, _lc_grid) * max(1, _era_settlements),
        era_settlements=_era_settlements,
        lane_b_share=float((raw.get("lane_b", {}) or {}).get("share", 0.5)),
        # the composite (owner 2026-11-10) admits mkt:market, else mkt:<suite>
        mkt_suites=tuple(marketcast.target_names),
        # concurrent competitions (owner 2026-10-20): MarketCast's start is
        # [marketcast] from_block (one source of truth); a competition block
        # is an era boundary on the grid in force at it
        kind_from_blocks={"mkt": int(marketcast.from_block)},
        era_blocks_at=lambda b: max(1, _ebp if (_eab and _ebp and 0 < b < _eab) else _eb)
        * max(1, _era_settlements),
        specs=(_specs_ok, _specs_bad), instances=tuple(_instances))
    if int(lane_c.until_block):
        # containment (owner 2026-11-24): a closed lane C closes MarketCast
        # and every spec instance with it (derived; no [marketcast] key)
        _ub_lc = int(lane_c.until_block)
        marketcast = replace(marketcast, until_block=_ub_lc)
        lane_c = replace(lane_c, instances=tuple(
            (_k, replace(_mi, until_block=_ub_lc), _t) for _k, _mi, _t in lane_c.instances))
    for _k, _mi, _t in lane_c.instances:
        if not float(_mi.gain_margin) < float(lane_c.full_pay_max_gain):
            raise ValueError(f"[lane_c.specs.{_k}] gain_margin={_mi.gain_margin} must be < "
                             f"[lane_c] full_pay_max_gain={lane_c.full_pay_max_gain}")
    # DEC-CA-0073: an mkt: win's pay-duration ramp starts at
    # [marketcast] gain_margin, so it must lie below [lane_c] full_pay_max_gain
    if not float(marketcast.gain_margin) < float(lane_c.full_pay_max_gain):
        raise ValueError(f"[marketcast] gain_margin={marketcast.gain_margin} must be < "
                         f"[lane_c] full_pay_max_gain={lane_c.full_pay_max_gain} (the mkt: "
                         "pay-duration ramp runs from the margin to the max gain)")

    cfg = ChainConfig(
        schema_version=schema,
        subnet=SubnetConfig(
            netuid=int(sub.get("netuid", 0)),
            name=str(sub.get("name", "cascade")),
            description=str(sub.get("description", "")),
        ),
        generator=GeneratorConfig(
            corpus_n_series=int(g["corpus_n_series"]),
            min_length=int(g["min_length"]),
            max_length=int(g["max_length"]),
            max_total_points=int(g["max_total_points"]),
            max_generate_seconds=int(g["max_generate_seconds"]),
            max_memory_mb=int(g["max_memory_mb"]),
            max_repo_mb=int(g.get("max_repo_mb", 2048)),
            max_channels=int(g.get("max_channels", 1)),
            min_channels=int(g.get("min_channels", 1)),
            king_min_channels=int(g.get("king_min_channels", 0)),
            king_min_channels_refs=tuple(str(r) for r in g.get("king_min_channels_refs", ())),
            corpus_target_points=validate_corpus_target_points(
                g.get("corpus_target_points", 0), int(g["max_total_points"])),
            stream_stall_seconds=int(g.get("stream_stall_seconds", 0)),
            max_abs_value=float(g.get("max_abs_value", 0.0)),
            reject_constant=bool(g.get("reject_constant", False)),
            max_dup_fraction=float(g.get("max_dup_fraction", 1.0)),
            interface_version=int(g.get("interface_version", 1)),
            max_payload_bytes=int(g.get("max_payload_bytes", 0)),
            # Mirrored from the digest-bound [training] keys — single source.
            accepted_fields=validate_accepted_fields(t.get("accepted_fields", ())),
            allow_future_known=bool(t.get("allow_future_known", False)),
            real_corpus_ref=validate_real_corpus_ref(t.get("real_corpus_ref", "")),
            max_missing_frac=float(g.get("max_missing_frac", 0.5)),
            channel_corr_mode=validate_dedup_mode(
                str(g.get("channel_corr_mode", "off")), "channel_corr_mode"),
            max_channel_corr=float(g.get("max_channel_corr", 0.999)),
            sandbox_mode=validate_sandbox_mode(str(g.get("sandbox_mode", "subprocess"))),
            sandbox_image=str(g.get("sandbox_image", "")),
            sandbox_python=str(g.get("sandbox_python", "python3")),
            sandbox_strict=bool(g.get("sandbox_strict", False)),
        ),
        training=training,
        round=RoundConfig(
            **parse_reliability(r),
            **parse_money_safety(r),
            epoch_blocks=int(r.get("epoch_blocks", 7200)),
            round_hours=float(r.get("round_hours", 24.0)),
            epoch_blocks_prev=int(r.get("epoch_blocks_prev", 0)),
            epoch_activation_block=int(r.get("epoch_activation_block", 0)),
            rolling_from_block=_rolling,
            era_settlements=_era_settlements,
            heat_train_hours=float(r.get("heat_train_hours", 0.5)),
            heat_n_windows=int(r.get("heat_n_windows", 256)),
            heat_guard_factor=float(r.get("heat_guard_factor", 1.0)),
            heat_guard_floor_seconds=int(r.get("heat_guard_floor_seconds", 900)),
            finalists=int(r.get("finalists", 1)),
            max_finalists=int(r.get("max_finalists", 1)),
            screen_size=str(r.get("screen_size", "")),
            throne_sizes=tuple(str(x) for x in r.get("throne_sizes", ())),
            funded_bench_margin_seconds=max(0, int(r.get("funded_bench_margin_seconds", 0) or 0)),
            blocked_hotkeys=tuple(str(x) for x in r.get("blocked_hotkeys", ()) or ()),
            blocked_from_block=max(0, int(r.get("blocked_from_block", 0) or 0)),
            lane_a_until_block=max(0, int(r.get("lane_a_until_block", 0) or 0)),
            one_submission_per_hotkey=bool(r.get("one_submission_per_hotkey", True)),
            commit_floor_block=int(r.get("commit_floor_block", 0)),
            submissions_db_path=str(r.get("submissions_db_path", "trainer_submissions.json")),
            funded_mode=validate_funded_mode(str(r.get("funded_mode", "off"))),
            funded_queue_path=str(r.get("funded_queue_path", "funded_queue.json")),
            funded_entry_ttl_hours=float(r.get("funded_entry_ttl_hours", 36.0)),
            funded_pods=validate_funded_pods(str(r.get("funded_pods", "off"))),
            payer_vault_dir=str(r.get("payer_vault_dir", "")),
            funded_pod_sku=str(r.get("funded_pod_sku", "")),
            funded_pod_image=str(r.get("funded_pod_image", "")),
            worker_code_fingerprint=str(r.get("worker_code_fingerprint", "")).strip().lower(),
            funded_ready_timeout_seconds=float(
                r.get("funded_ready_timeout_seconds", RoundConfig.funded_ready_timeout_seconds)),
            funded_robot_duration_days=max(1, int(r.get("funded_robot_duration_days", 1))),
            funded_pod_checkpoint=str(r.get("funded_pod_checkpoint", "harvest")),
            **parse_ckpt_transport(r),
            funded_field_cap=validate_funded_field_cap(
                r.get("funded_field_cap", 0)),
            funded_pod_skus=validate_funded_pod_skus(
                r.get("funded_pod_skus", ())),
            funded_cpu_blocklist=tuple(
                str(x).strip() for x in (r.get("funded_cpu_blocklist", ()) or ())
                if str(x).strip()),
            funded_host_bench_floor=validate_funded_host_bench_floor(
                r.get("funded_host_bench_floor", None)),
            funded_sku_per_leg=bool(r.get("funded_sku_per_leg", True)),
            funded_max_price_per_hour=validate_funded_price_cap(
                "funded_max_price_per_hour", r.get("funded_max_price_per_hour", 1.5)),
            funded_max_leg_cost_usd=validate_funded_price_cap(
                "funded_max_leg_cost_usd", r.get("funded_max_leg_cost_usd", 1.6)),
            operator_max_price_per_hour=(None if r.get("operator_max_price_per_hour") is None
                                         else validate_funded_price_cap(
                "operator_max_price_per_hour", r.get("operator_max_price_per_hour"))),
            funded_sku_wall_seconds=(validate_funded_sku_wall_seconds(
                r["funded_sku_wall_seconds"]) if "funded_sku_wall_seconds" in r
                else RoundConfig.funded_sku_wall_seconds),
            funded_sku_wall_measured_image=validate_measured_image(
                r.get("funded_sku_wall_measured_image", "")),
            unmeasured_image_wall_cap_seconds=validate_nonneg_seconds(
                "unmeasured_image_wall_cap_seconds",
                r.get("unmeasured_image_wall_cap_seconds",
                      RoundConfig.unmeasured_image_wall_cap_seconds)),
            progress_watchdog_grace_seconds=validate_nonneg_seconds(
                "progress_watchdog_grace_seconds",
                r.get("progress_watchdog_grace_seconds",
                      RoundConfig.progress_watchdog_grace_seconds)),
            progress_watchdog_tolerance=validate_watchdog_tolerance(
                r.get("progress_watchdog_tolerance", RoundConfig.progress_watchdog_tolerance)),
            progress_watchdog_early_seconds=validate_nonneg_seconds(
                "progress_watchdog_early_seconds",
                r.get("progress_watchdog_early_seconds",
                      RoundConfig.progress_watchdog_early_seconds)),
            progress_first_step_seconds=validate_nonneg_seconds(
                "progress_first_step_seconds",
                r.get("progress_first_step_seconds", RoundConfig.progress_first_step_seconds)),
            funded_host_blocklist=validate_host_blocklist(
                r.get("funded_host_blocklist", None)),
            funded_host_nccl_timeout_seconds=validate_nonneg_seconds(
                "funded_host_nccl_timeout_seconds",
                r.get("funded_host_nccl_timeout_seconds",
                      RoundConfig.funded_host_nccl_timeout_seconds)),
            funded_host_nccl_busbw_floor=validate_funded_host_bench_floor(
                r.get("funded_host_nccl_busbw_floor", None),
                name="funded_host_nccl_busbw_floor", unit="GB/s", example='"8xH200" = 300'),
            operator_lane_breaker_failures=validate_nonneg_count(
                "operator_lane_breaker_failures",
                r.get("operator_lane_breaker_failures",
                      RoundConfig.operator_lane_breaker_failures)),
            provider_ttl_margin_seconds=validate_nonneg_seconds(
                "provider_ttl_margin_seconds",
                r.get("provider_ttl_margin_seconds", RoundConfig.provider_ttl_margin_seconds)),
            payer_key_check_seconds=validate_nonneg_seconds(
                "payer_key_check_seconds",
                r.get("payer_key_check_seconds", RoundConfig.payer_key_check_seconds)),
            funded_king_rent=bool(r.get("funded_king_rent", False)),
            detached_dispatch=bool(r.get("detached_dispatch", True)),
            dispatch_poll_seconds=max(5, int(r.get("dispatch_poll_seconds", 30))),
            dispatch_reattach_grace_seconds=max(0, int(r.get("dispatch_reattach_grace_seconds", 900))),
            funded_prefetch_shards=bool(r.get("funded_prefetch_shards", True)),
            funded_operator_fallback=bool(r.get("funded_operator_fallback", False)),
            funded_operator_fallback_fresh_window_seconds=max(
                0, int(r.get("funded_operator_fallback_fresh_window_seconds", 3600))),
            operator_lanes_operator_billed_only=bool(
                r.get("operator_lanes_operator_billed_only", False)),
            operator_billed_retry_seconds=validate_nonneg_seconds(
                "operator_billed_retry_seconds", r.get("operator_billed_retry_seconds", 60)),
            funded_require_tensor_digests=bool(r.get("funded_require_tensor_digests", False)),
            funded_release_after_harvest=bool(r.get("funded_release_after_harvest", True)),
            funded_keep_shadow_ema=bool(r.get("funded_keep_shadow_ema", False)),
            submission_vault_dir=str(r.get("submission_vault_dir", "")),
            champion_publish=validate_champion_publish(
                str(r.get("champion_publish", "off"))),
            champion_publish_delay_rounds=int(r.get("champion_publish_delay_rounds", 2)),
            dedup_mode=validate_dedup_mode(str(r.get("dedup_mode", "off")),
                                           "dedup_mode"),
            private_copy_mode=validate_dedup_mode(
                str(r.get("private_copy_mode", "shadow")), "private_copy_mode"),
            private_copy_min_containment=min(1.0, max(0.0, float(
                r.get("private_copy_min_containment", 0.8)))),
            private_copy_min_tokens=max(0, int(r.get("private_copy_min_tokens", 2_000))),
            dedup_embedded_mode=validate_dedup_mode(
                str(r.get("dedup_embedded_mode", "shadow")), "dedup_embedded_mode"),
            dedup_max_text_mb=int(r.get("dedup_max_text_mb", 4)),
            reveal_margin_blocks=int(r.get("reveal_margin_blocks", 25)),
        ),
        eval=EvalConfig(
            eval_dataset=str(e["eval_dataset"]),
            window_pool=str(e.get("window_pool", "")),
            num_samples=int(e["num_samples"]),
            n_windows=int(e["n_windows"]),
            context_length=int(e["context_length"]),
            horizon=int(e["horizon"]),
            run_benchmarks=bool(e.get("run_benchmarks", False)),
            benchmark_project_dir=str(e.get("benchmark_project_dir", "benchmarks")),
            benchmark_suites=tuple(str(s) for s in e.get("benchmark_suites", ())),
            benchmark_num_samples=int(e.get("benchmark_num_samples", 0)),
            benchmark_max_series=int(e.get("benchmark_max_series", 0)),
            gift_gate_datasets=str(e.get("gift_gate_datasets", "")),
            gift_gate_num_samples=int(e.get("gift_gate_num_samples", 0)),
            gift_gate_data_dir=str(e.get("gift_gate_data_dir", "")),
            gift_gate_timeout_s=int(e.get("gift_gate_timeout_s", 3600)),
            cascade_bench_max_series=int(e.get("cascade_bench_max_series", 0)),
            calib_horizons=tuple(int(h) for h in e.get("calib_horizons", ())),
            calib_windows=int(e.get("calib_windows", 256)),
            calib_num_samples=int(e.get("calib_num_samples", 32)),
            scored_horizons=tuple(int(h) for h in e.get("scored_horizons", ())),
            scored_from_block=int(e.get("scored_from_block", 0) or 0),
            shared_ladder_windows=int(e.get("shared_ladder_windows", 0) or 0),
            shared_ladder_from_block=int(e.get("shared_ladder_from_block", 0) or 0),
            shared_ladder_feature=_shared_ladder_pin(e.get("shared_ladder_feature", "")),
            bench_hold_max_hours=float(e.get("bench_hold_max_hours", 2.0)),
            bench_workers=parse_bench_workers(e.get("bench_workers", "auto")),
            bench_paired=bool(e.get("bench_paired", True)),
            mix_from_block=int(e.get("mix_from_block", 0)),
            mix_jitter_alpha=float(e.get("mix_jitter_alpha", 4.0)),
            mix_block_slots=int(e.get("mix_block_slots", 8)),
            mix_class_keep_frac=float(e.get("mix_class_keep_frac", 0.7)),
            mix_series_bag_frac=float(e.get("mix_series_bag_frac", 0.7)),
            mix_target_windows=int(e.get("mix_target_windows", 0)),
            mix_tier_from_block=int(e.get("mix_tier_from_block", 0)),
            mix_tier_jitter_alpha=float(e.get("mix_tier_jitter_alpha", 75.0)),
            pad_mask_from_block=int(e.get("pad_mask_from_block", 0)),
        ),
        scoring=ScoringConfig(
            win_margin_start=float(s["win_margin_start"]),
            win_margin_end=float(s["win_margin_end"]),
            margin_warmup_rounds=int(s["margin_warmup_rounds"]),
            win_margin_start_prev=float(s.get("win_margin_start_prev", 0.0) or 0.0),
            margin_activation_block=max(0, int(s.get("margin_activation_block", 0) or 0)),
            win_margin_start_prev2=float(s.get("win_margin_start_prev2", 0.0) or 0.0),
            margin_activation_block2=max(0, int(s.get("margin_activation_block2", 0) or 0)),
            cohort_maxt_from_block=max(0, int(s.get("cohort_maxt_from_block", 0) or 0)),
            forfeit_hotkeys=tuple(str(x) for x in s.get("forfeit_hotkeys", ()) or ()),
            forfeit_from_block=max(0, int(s.get("forfeit_from_block", 0) or 0)),
            forfeit_successor_hotkey=str(s.get("forfeit_successor_hotkey", "") or "").strip(),
            increment_from_block=max(0, int(s.get("increment_from_block", 0) or 0)),
            cohort_maxt_increment_from_block=max(
                0, int(s.get("cohort_maxt_increment_from_block", 0) or 0)),
            mv_score_from_block=max(0, int(s.get("mv_score_from_block", 0) or 0)),
            entry_fault_from_block=max(0, int(s.get("entry_fault_from_block", 0) or 0)),
            crowning_anchor_from_block=max(
                0, int(s.get("crowning_anchor_from_block", 0) or 0)),
            min_windows=int(s["min_windows"]),
            bootstrap_B=int(s["bootstrap_B"]),
            bootstrap_alpha=float(s["bootstrap_alpha"]),
            dethrone_cp=int(s["dethrone_cp"]),
            min_clusters=int(s.get("min_clusters", 0)),
            reward_prior_kings=int(s.get("reward_prior_kings", 0)),
            burn_uid=int(s.get("burn_uid", 0)),
            king_decay=float(s.get("king_decay", 1.0)),
            king_resync_max_rounds=int(s.get("king_resync_max_rounds", 5)),
            gift_gate_mode=_gift_gate_mode(s.get("gift_gate_mode", "off")),
            gift_gate_tolerance=float(s.get("gift_gate_tolerance", 0.03)),
            gift_gate_min_configs=int(s.get("gift_gate_min_configs", 15)),
            bench_gate_mode=_gift_gate_mode(s.get("bench_gate_mode", "off")),
            bench_gate_min_items=int(s.get("bench_gate_min_items", 10)),
            # DEC-CA-0061 rule v2 thresholds
            bench_gate_tolerance=_bench_gate_tolerance(s.get("bench_gate_tolerance", 0.01)),
            bench_gate_min_win_rate=_bench_gate_win_rate(s.get("bench_gate_min_win_rate", 0.5)),
            # rev6.18 B12: the DEC-CA-0034 init gate is retired; its legacy
            # shadow floor runs only on rounds before this block.
            init_gate_retired_from_block=max(
                0, int(s.get("init_gate_retired_from_block", 0) or 0)),
            margin_mode=_margin_mode(s.get("margin_mode", "level")),
            margin_increment_floor=float(s.get("margin_increment_floor", 0.01)),
            cascade_enabled=bool(s.get("cascade_enabled", False)),
            # ``cascade_reign_rounds`` is the current name; ``cascade_reign_days``
            # is accepted as a legacy alias so deployed files keep loading. The
            # UNIT changed with the clock (days -> rounds) — at the 24h cadence
            # the two were numerically identical, which is why the old value
            # carries over unchanged.
            cascade_reign_days=int(
                s.get("cascade_reign_rounds", s.get("cascade_reign_days", 7))
            ),
            cascade_top_k=int(s.get("cascade_top_k", 3)),
            cascade_quality_epsilon=float(s.get("cascade_quality_epsilon", 0.05)),
            prior_contract_digest=str(s.get("prior_contract_digest", "") or ""),
            contract_from_block=int(s.get("contract_from_block", 0) or 0),
            declared_contract_from_block=int(s.get("declared_contract_from_block", 0) or 0),
            era_king_from_block=_era_king,
            tenure_blocks_from_block=_tenure_blocks,
            margin_warmup_blocks=max(0, int(s.get("margin_warmup_blocks", 0) or 0)),
            cascade_reign_blocks=max(0, int(s.get("cascade_reign_blocks", 0) or 0)),
            king_resync_max_blocks=max(0, int(s.get("king_resync_max_blocks", 0) or 0)),
            win_margin_start_v2=_mv2_start,
            win_margin_end_v2=_mv2_end,
            margin_warmup_blocks_v2=_mv2_blocks,
            margin_v2_from_block=_mv2_from,
        ),
        dependencies=DependencyConfig(
            max_packages=int(d["max_packages"]),
            allowed=tuple(str(x) for x in d["allowed"]),
        ),
        static_guard=StaticGuardConfig(
            blocked=tuple(str(x) for x in sg["blocked"]),
            packed_sources=_validate_packed_sources_mode(
                str(sg.get("packed_sources", "scan"))),
            packed_sources_from_block=int(sg.get("packed_sources_from_block", 0) or 0),
        ),
        storage=StorageConfig(
            hub_registry_url=str(st.get("hub_registry_url", "https://registry.hippius.com")),
            hub_namespace=str(st.get("hub_namespace", "cascade")),
            s3_endpoint=str(st.get("s3_endpoint", "https://s3.hippius.com")),
            s3_region=str(st.get("s3_region", "decentralized")),
            manifest_bucket=str(st.get("manifest_bucket", "cascade-manifests")),
            logs_bucket=str(st.get("logs_bucket", "cascade-logs")),
            pool_bucket=str(st.get("pool_bucket", "")),
            pool_s3_endpoint=str(st.get("pool_s3_endpoint", "")),
            pool_s3_region=str(st.get("pool_s3_region", "")),
            pool_backup_bucket=str(st.get("pool_backup_bucket", "")),
            hf_backup_repo=str(st.get("hf_backup_repo", "")),
            backup_bucket=str(st.get("backup_bucket", "")),
            backup_s3_endpoint=str(st.get("backup_s3_endpoint", "")),
            backup_s3_region=str(st.get("backup_s3_region", "")),
            king_archive_bucket=str(st.get("king_archive_bucket", "")),
            king_archive_s3_endpoint=str(st.get("king_archive_s3_endpoint", "")),
            king_archive_s3_region=str(st.get("king_archive_s3_region", "")),
        ),
        manifest=ManifestConfig(
            trainer_hotkey=str(m["trainer_hotkey"]),
            poll_seconds=int(m["poll_seconds"]),
            validator_hotkey=str(m.get("validator_hotkey", "")),
            hash_link_from_block=int(m.get("hash_link_from_block", 0)),
        ),
        validator=ValidatorConfig(
            weight_set_interval_blocks=int(v["weight_set_interval_blocks"]),
            poll_seconds=int(v["poll_seconds"]),
            state_db_path=str(v["state_db_path"]),
            cascade_state_db_path=str(v.get("cascade_state_db_path", "cascade_state.json")),
            warm_start_init_path=str(v.get("warm_start_init_path", "warm_start_init.json")),
            bootstrap_from_receipts=bool(v.get("bootstrap_from_receipts", True)),
            force_burn=bool(v.get("force_burn", False)),
            **parse_validator_cache(v),
        ),
        wandb=WandbConfig(
            enabled=bool(wb.get("enabled", False)),
            project=str(wb.get("project", "cascade")),
            entity=str(wb.get("entity", "")),
            mode=str(wb.get("mode", "online")),
            funded_key_env=str(wb.get("funded_key_env", "")).strip(),
            validator_summary=bool(wb.get("validator_summary", False)),
        ),
        telemetry=TelemetryConfig(
            host_probe=bool(tm.get("host_probe", True)),
            host_bench=bool(tm.get("host_bench", True)),
            bench_anneal_fraction=float(tm.get("bench_anneal_fraction", 0.0)),
            funded_bench=bool(tm.get("funded_bench", True)),
            funded_bench_verify_top=int(tm.get("funded_bench_verify_top", 1)),
            funded_bench_verify_tolerance=float(
                tm.get("funded_bench_verify_tolerance", 0.02)),
        ),
        activation=ActivationConfig(
            feature=str(ac.get("feature", "") or "").strip(),
            threshold=_act_threshold,
            epoch_blocks_after=_act_grid_after,
            dormant_after_blocks=max(0, int(ac.get("dormant_after_blocks", 0) or 0)),
        ),
        lane_b=lane_b,
        v2=V2Config(from_block=_v2_from,
                    bench_gate_mode=_gift_gate_mode(v2raw.get("bench_gate_mode", "off")),
                    **parse_v2_economics(v2raw)),
        generation=generation,
        lane_c=lane_c,
        # LANE_D_PLAN §14.2: an armed / ending block is an era boundary on the
        # grid in force at it (activation by signed overlay, as lanes B and C).
        lane_d=parse_lane_d(
            raw.get("lane_d", {}),
            era_blocks_at=lambda b: max(1, _ebp if (_eab and _ebp and 0 < b < _eab) else _eb)
            * max(1, _era_settlements)),
        marketcast=marketcast,
        netconfig=parse_netconfig(raw.get("netconfig"), activation_feature=_act_feature),
        raw=raw,
    )
    if (cfg.round.funded_harvest_transport == "r2"
            and not (cfg.storage.backup_s3_endpoint or "").strip()):
        raise ValueError("[round] funded_harvest_transport = \"r2\" needs [storage] "
                         "backup_s3_endpoint (the Cloudflare R2 checkpoint bucket)")
    # DEC-CA-0063: a validator bench source with a block is an era-boundary
    # v2 rule that needs the king ladder (k = 1) and a named main validator.
    _bs = int(cfg.v2.bench_source_from_block)
    if _bs:
        _bs_grid = _ebp if (_eab and _ebp and _bs < _eab) else _eb
        check_bench_source(v2=cfg.v2, owner_hotkey=cfg.netconfig.owner_hotkey,
                           era_blocks=max(1, _bs_grid) * max(1, _era_settlements),
                           manifest_validator_hotkey=cfg.manifest.validator_hotkey)
    # An enforced v2 gate pairs complete suites only; a capped sweep is partial
    # by construction and would hold every challenger.
    # Checked while the launch is still dated (rule block unresolved) and
    # whichever rule block an overlay later names: "enforce" is the condition.
    if cfg.v2.bench_gate_mode == "enforce" and int(cfg.eval.cascade_bench_max_series):
        raise ValueError("[eval] cascade_bench_max_series must be 0 while [v2] bench_gate_mode "
                         "= \"enforce\": the v2 gate requires complete benchmark suites")
    # DEC-CA-0064: an armed MarketCast is an era-boundary block at/after the v2
    # go-live and lane C, scored on the main validator's GPU (DEC-CA-0063).
    if (cfg.v2.commit_from_block and cfg.v2.from_block
            and cfg.v2.commit_from_block > cfg.v2.from_block):
        raise ValueError("[v2] commit_from_block must not follow from_block")
    if (cfg.lane_c.from_block and cfg.lane_c.takes_from == "lane_b"
            and (not cfg.lane_b.from_block
                 or int(cfg.lane_c.from_block) + 1 < int(cfg.lane_b.from_block))):
        # Legacy C allocations drawn from B still need that source to be live.
        # C drawn from A can launch independently, including before B.
        raise ValueError(f"[lane_c] from_block={cfg.lane_c.from_block} needs lane B live by "
                         f"its first settlement ([lane_b] from_block={cfg.lane_b.from_block})")
    _mc = int(cfg.marketcast.from_block)
    if _mc:
        _mc_grid = _ebp if (_eab and _ebp and _mc < _eab) else _eb
        check_marketcast_arming(
            cfg.marketcast, era_blocks=max(1, _mc_grid) * max(1, _era_settlements),
            v2_from_block=_v2_from, lane_c_from_block=int(cfg.lane_c.from_block),
            validator_bench_from=(_bs if str(cfg.v2.bench_source) == "validator" else 0),
            owner_hotkey=str(cfg.netconfig.owner_hotkey or ""))
    # DEC-CA-0067 automatic image repin: the *_after pins are one release for
    # the v2 contract; a measured-wall gate in force needs the after image's
    # measured walls too (else every post-switch rent would be refused).
    _idb = int(cfg.v2.image_decoupled_from_block)
    if _idb:
        # a typed switch is an ERA START at or after the v2 go-live (a
        # resolved one is checked the same way by the activation apply)
        _idb_grid = _ebp if (_eab and _ebp and _idb < _eab) else _eb
        if not _eab and _act_grid_after and cfg.activation.feature:
            # the DEC-CA-0045 rollover is decided on chain (block unknown
            # here): the switch is necessarily past it, on the post-rollover
            # grid (the pre-rollover era is a multiple of it)
            _idb_grid = _act_grid_after
        if _idb % (max(1, _idb_grid) * max(1, _era_settlements)):
            raise ValueError(f"[v2] image_decoupled_from_block={_idb} is not an era start "
                             f"(era = {max(1, _idb_grid) * max(1, _era_settlements)} blocks)")
        if cfg.v2.from_block and _idb < int(cfg.v2.from_block):
            raise ValueError(f"[v2] image_decoupled_from_block={_idb} precedes [v2] "
                             f"from_block={cfg.v2.from_block}")
    # W-IMG (plan rev6.24 (e)): the image-per-seed-epoch rule and the
    # trainer's bound epoch block are era starts; the rule builds on the
    # DEC-CA-0067 decoupled check (entries publish their image from it).
    for _key in ("image_epoch_from_block", "image_after_epoch_block"):
        _blk = int(getattr(cfg.v2, _key, 0) or 0)
        if not _blk:
            continue
        _grid = _ebp if (_eab and _ebp and _blk < _eab) else _eb
        if not _eab and _act_grid_after and cfg.activation.feature:
            _grid = _act_grid_after
        if _blk % (max(1, _grid) * max(1, _era_settlements)):
            raise ValueError(f"[v2] {_key}={_blk} is not an era start "
                             f"(era = {max(1, _grid) * max(1, _era_settlements)} blocks)")
        if cfg.v2.from_block and _blk < int(cfg.v2.from_block):
            raise ValueError(f"[v2] {_key}={_blk} precedes [v2] from_block={cfg.v2.from_block}")
    _ieb = int(cfg.v2.image_epoch_from_block)
    if _ieb:
        if not (cfg.v2.image_decoupled_from_block or cfg.v2.image_decoupled_feature):
            raise ValueError("[v2] image_epoch_from_block needs the DEC-CA-0067 image-decoupled "
                             "check ([v2] image_decoupled_from_block or its v2b vote)")
        if _idb and _ieb < _idb:
            raise ValueError(f"[v2] image_epoch_from_block={_ieb} precedes [v2] "
                             f"image_decoupled_from_block={_idb}")
    _iab = int(cfg.v2.image_after_epoch_block)
    if _iab:
        if not _ieb or _iab < _ieb:
            raise ValueError(f"[v2] image_after_epoch_block={_iab} needs [v2] "
                             "image_epoch_from_block at or before it")
        if not cfg.v2.train_image_digest_after:
            raise ValueError("[v2] image_after_epoch_block needs the [v2] *_after release")
    # LANE_D_PLAN §16: the sentinel arms at an era boundary on the grid in
    # force at it, once the four-suite rule v2 is in force (0 = off).
    _sfb = int(cfg.v2.sentinel_from_block)
    if _sfb:
        _sfb_grid = _ebp if (_eab and _ebp and _sfb < _eab) else _eb
        check_sentinel_from_block(
            _sfb, era_blocks=max(1, _sfb_grid) * max(1, _era_settlements),
            bench_gate_v2_from_block=int(cfg.v2.bench_gate_v2_from_block))
    if cfg.v2.train_image_digest_after:
        if cfg.training.v2_contract is None:
            raise ValueError("[v2] train_image_digest_after needs a [v2.training] contract")
        if (cfg.round.funded_sku_wall_measured_image
                and not cfg.v2.funded_sku_wall_measured_image_after):
            raise ValueError("[v2] funded_sku_wall_measured_image_after is required while "
                             "[round] funded_sku_wall_measured_image gates rents")
    check_image_decoupled_feature(cfg)
    check_shared_ladder_feature(cfg)
    from .chain_config import bind_image_after

    return bind_image_after(cfg)


# DEC-CA-0067 fork guard mode. Set ONLY by the entry points of processes
# that vote on or act on the v2b vote (cascade-validator, cascade-trainer,
# cascade-audit) via :func:`require_vote_pin`: they REFUSE a config whose
# pinned feature is missing or wrong. Every other process (train workers on
# pods, the miner CLI, intake/funding, the provisioner, the satellite) logs
# an ERROR and keeps working — it neither signals nor tallies the vote.
_REQUIRE_VOTE_PIN = False


def require_vote_pin(enabled: bool = True) -> None:
    """Make :func:`check_image_decoupled_feature` refuse (raise) instead of
    logging, for the rest of this process. Called first thing by the
    validator, trainer and audit ``main``."""
    global _REQUIRE_VOTE_PIN
    _REQUIRE_VOTE_PIN = bool(enabled)


def vote_pin_required() -> bool:
    return _REQUIRE_VOTE_PIN


# DEC-CA-0068: a satellite signals the shared-ladder vote but never draws or
# scores windows (it replays the main validator's signed receipts), so a
# satellite config WITHOUT the rule only means it does not vote — harmless.
# It logs an ERROR and keeps running instead of refusing (and going dark on
# weights over an eval knob it never uses). A config whose keys compute a
# DIFFERENT name still refuses: that would put a wrong vote on chain.
_SHARED_LADDER_MISSING_OK = False


def allow_missing_shared_ladder(enabled: bool = True) -> None:
    """Called by the satellite ``main`` only (see above)."""
    global _SHARED_LADDER_MISSING_OK
    _SHARED_LADDER_MISSING_OK = bool(enabled)


def missing_shared_ladder_allowed() -> bool:
    return _SHARED_LADDER_MISSING_OK


def _shared_ladder_pin(value) -> str:
    if not isinstance(value, str):
        raise ValueError(f"[eval] shared_ladder_feature must be a string; got {value!r}")
    return value.strip()


def check_shared_ladder_feature(cfg) -> None:
    """DEC-CA-0068 fork guard (the :func:`check_image_decoupled_feature`
    pattern). The shared-series ladder exists only if a node's chain.toml
    carries ``[eval] shared_ladder_windows``: a node on the release whose
    deployed chain.toml lacks it would neither signal NOR apply the fleet's
    lock-in, and would keep scoring the per-rung ladder after the switch — a
    silent verdict fork. So wherever the ladder can apply (``[activation]`` on
    and ``scored_horizons`` set) the config must pin ``[eval]
    shared_ladder_feature`` to the name its own values compute; missing, or a
    different count / ladder, refuses the validator, trainer and audit
    (:func:`require_vote_pin`). A pinned key is checked even off the ladder."""
    from ..activation import shared_ladder_feature_name

    e = cfg.eval
    pinned = str(getattr(e, "shared_ladder_feature", "") or "")
    horizons = tuple(int(h) for h in (getattr(e, "scored_horizons", ()) or ()))
    want = shared_ladder_feature_name(int(getattr(e, "shared_ladder_windows", 0) or 0), horizons)
    inputs = (f"[eval] shared_ladder_windows={int(getattr(e, 'shared_ladder_windows', 0) or 0)}, "
              f"scored_horizons={list(horizons)}")
    applies = bool(cfg.activation.enabled) and bool(horizons)
    why = ""
    missing = False
    if applies and not want:
        missing = True
        why = (f"[eval] shared_ladder_windows is not set ({inputs}): this release judges "
               "the DEC-CA-0068 shared-series ladder once the fleet decides it, and a node "
               "without it would keep the per-rung draw after the switch. Deploy the release "
               "chain.toml values ([eval] shared_ladder_windows, shared_ladder_from_block and "
               "shared_ladder_feature)")
    elif applies and not pinned:
        missing = True
        why = (f"[eval] shared_ladder_feature is not pinned: this config votes on {want} "
               f"({inputs}). Deploy the release chain.toml values")
    elif pinned and pinned != want:
        why = (f"[eval] shared_ladder_feature = {pinned!r} but this config computes "
               f"{want or 'no feature'} ({inputs}): it would vote on — and judge — a different "
               "DEC-CA-0068 rule than the fleet; fix shared_ladder_windows / scored_horizons "
               "to the release values")
    if not why:
        return
    if _REQUIRE_VOTE_PIN and not (missing and _SHARED_LADDER_MISSING_OK):
        raise ValueError(why + " — refusing to start (this process votes on or acts on the "
                         "shared-ladder vote)")
    if missing and _SHARED_LADDER_MISSING_OK:
        import logging

        logging.getLogger("cascade.config").error(
            "%s — satellite continuing: it does NOT vote on the shared-series ladder until "
            "its chain.toml carries the release values (it never scores windows, so its "
            "receipts and weights are unaffected)", why)
        return
    import logging

    logging.getLogger("cascade.config").error(
        "%s — continuing: this process neither signals nor tallies the vote, but the "
        "validator / trainer / audit on this config will refuse to start", why)


def check_image_decoupled_feature(cfg) -> None:
    """DEC-CA-0067 fork guard: the ``v2b-`` feature this config would vote on
    must equal the PINNED ``[v2] image_decoupled_feature``. Its name hashes
    ``eval_n_windows_after`` and ``quantile_head_after``, so a node whose
    chain.toml lacks (or changes) a key would signal — and tally — a different
    feature, silently: the trainer would never resolve the switch and
    validators would fork. Pinned key required whenever the feature exists
    (``[activation]`` on, v2 scheduled); a pinned key is checked even when it
    does not."""
    from ..activation import image_decoupled_feature, v2b_feature_name_for

    pinned = str(getattr(cfg.v2, "image_decoupled_feature", "") or "")
    spec = image_decoupled_feature(cfg)
    want = spec.name if spec is not None else v2b_feature_name_for(cfg.v2)
    inputs = (f"[v2] eval_n_windows_after={int(cfg.v2.eval_n_windows_after or 0)}, "
              f"quantile_head_after={str(bool(cfg.v2.quantile_head_after)).lower()}")
    why = ""
    if spec is not None and not pinned:
        why = (f"[v2] image_decoupled_feature is not pinned: this config votes on {want} "
               f"({inputs}). Deploy the release chain.toml values ([v2] eval_n_windows_after, "
               "quantile_head_after and image_decoupled_feature)")
    elif pinned and pinned != want:
        why = (f"[v2] image_decoupled_feature = {pinned!r} but this config computes {want} "
               f"({inputs}): it would vote on a different DEC-CA-0067 feature than the "
               "fleet — fix eval_n_windows_after / quantile_head_after to the release values")
    if not why:
        return
    if _REQUIRE_VOTE_PIN:
        raise ValueError(why + " — refusing to start (this process votes on or acts on the "
                         "v2b vote)")
    import logging

    logging.getLogger("cascade.config").error(
        "%s — continuing: this process neither signals nor tallies the vote, but the "
        "validator / trainer / audit on this config will refuse to start", why)
