"""``[lane_b]`` keys of the lane B track (LANE_D_PLAN §12b, §14.2; DEC-CA-0071).

Suite targets (§12b.1), miner-chosen experts (D39, D40), the opening rule
(§12b.4, D41), the sentinel interaction (§12b.5, D35) and the D42 leg cost
(§12b.6). :func:`parse_lane_b_track` reads and checks them; ``parse_lane_b``
(``v2.py``) folds the result into :class:`~.v2.LaneBConfig`.

Every key is overlay-settable (``ALLOWED["lane_b"] = None``) except
``contamination_hashset``, a release-only data pin (``netconfig``). At its
default no key is read by any consensus surface, so the shipped table moves
no contract, numerics, koth, leg-contract or verdict digest (invariant 1):
the defaults are the unarmed behaviour (``suite_targets = false``, no hash
set pinned, ``open_rule = "cogate"``).
"""

from __future__ import annotations

import math
import re

# §12b.4 / D41: the opening rule. "cogate" (today's routing co-gate) is the
# shipped default; "tokens_king_check" (D41 a) and "tokens" (D41 b) arrive with
# the capability release and are switched on by overlay.
LANE_B_OPEN_RULES = ("tokens_king_check", "tokens", "cogate")
# D40 (a): router rows stay frozen in an expert-only leg.
LANE_B_ROUTER_ROWS = ("frozen",)
# D35 (a): a suite-target entry whose target is the era's sentinel defers.
LANE_B_SENTINEL_TARGET_RULES = ("defer",)
# §12b.1: the sub-window hit counts that refuse a suite-target corpus.
LANE_B_CONTAMINATION_HIT_KINDS = ("exact", "normalised")

LANE_B_TRACK_DEFAULTS: dict[str, object] = {
    "suite_targets": False,
    "contamination_hashset": "",
    "contamination_min_hits": (("exact", 1), ("normalised", 3)),
    "suite_target_max_repo_mb": 8,
    "min_experts_frac": 0.03125,       # 8 / 256
    "max_experts_frac": 0.1484375,     # 38 / 256
    "router_rows": "frozen",
    "traffic_steal_bound": 0.02,
    "open_rule": "cogate",
    "sentinel_target_rule": "defer",
    "sentinel_max_defer_eras": 4,
    "funded_pod_skus": (),             # loader: the same file's [round] funded_pod_skus
    # owner 2026-11-24 (rev6.21): up to 12 h legs (lane B is not rolled out:
    # the default lane B behaviour, no activation block)
    "max_leg_hours": 12.0,
    "max_leg_seconds": 54_000,         # 12 h x 1.25
    "guard_factor": 1.25,
    # plan rev6.21 (WB27): the bounds of the miner-chosen lr_scale lever
    "lr_scale_min": 0.5,
    "lr_scale_max": 2.0,
    # owner 2026-11-24: the miner's EMA choice set (code bounds 0.01-0.30)
    "sigma_rel_choices": (0.03, 0.05, 0.10, 0.15, 0.20),
    # owner 2026-11-24: the ceiling of the context_length lever ([training]
    # has no max_context_length; the deployed file's 32768 is [lane_d]'s)
    "max_context_length": 32768,
    # WB26 (DEC-CA-0071 §3 guards 4-5): the anchor-king guard tolerances (no
    # worse than the anchor at alpha). CONSENSUS verdict terms, read only when
    # a suite slot clears.
    "tau_anchor_public": 0.0,
    "tau_anchor_domain": 0.0,
    # owner 2026-12-01 (TRAINER-ONLY, release-only): lane B funded legs' OWN
    # worker image, decoupled from lane A's seed-epoch pins. Both or neither;
    # "" = the epoch image (today's behaviour, byte for byte).
    "pod_image": "",
    "worker_code_fingerprint": "",
}

# Lane B EMA, no cooldown (plan rev6.20, owner 2026-11-24: "let's just do EMA,
# no cooldown"; no activation block, owner 2026-11-24: lanes B/C/D are not
# rolled out yet, so this IS lane B). Every lane B leg's contract carries this
# ``lr_schedule`` (warmup as WSD, then constant LR to the last step, no decay
# tail) and its scored + merged ``weights.safetensors`` is the image's
# sigma_rel 0.10 power EMA (the owner's standing scored width,
# ``pyramid_trainer.POWER_EMA_SIGMA_RELS[POWER_EMA_EVAL]``). Every expert
# manifest entry records ``scored_weights = "ema010"`` and judges refuse any
# other value. Lane A never takes this schedule.
LANE_B_EMA_SCHEDULE = "warmup_constant_ema"
LANE_B_EMA_SIGMA_REL = 0.10
LANE_B_SCORED_EMA = "ema010"
# plan rev6.21 (WB27, owner 2026-11-24): the miner chooses the scored width
# from ``[lane_b] sigma_rel_choices`` (overlay-settable, code bounds below); only
# that EMA is computed, scored and merged. Its label is ``ema<width x 100,
# 3 digits>`` ("ema003", "ema005", "ema010", "ema015", "ema020"); the default
# choice is rev6.20's LANE_B_SCORED_EMA.
LANE_B_EMA_SIGMA_BOUNDS = (0.01, 0.30)
LANE_B_EMA_SIGMA_RELS = (0.03, 0.05, 0.10, 0.15, 0.20)
LANE_B_SCORED_EMA005 = "ema005"


def lane_b_ema_label(sigma_rel: float) -> str:
    """``scored_weights`` of a lane B EMA of width ``sigma_rel``."""
    return f"ema{int(round(float(sigma_rel) * 100)):03d}"


def lane_b_scored_label_ok(label) -> bool:
    """``""`` (a manifest without the field: parseable, refused by the judge)
    or the label of a width in the code bounds."""
    if label == "":
        return True
    if not isinstance(label, str) or len(label) != 6 or not label.startswith("ema") \
            or not label[3:].isdigit():
        return False
    lo, hi = LANE_B_EMA_SIGMA_BOUNDS
    return lo <= int(label[3:]) / 100 <= hi + 1e-12


# examples of what an entry may carry ("" = the raw cooled endpoint: parseable,
# refused by the judge); see lane_b_scored_label_ok for the rule
LANE_B_SCORED_WEIGHTS = ("", LANE_B_SCORED_EMA, LANE_B_SCORED_EMA005)


def lane_b_leg_contract(contract):
    """The lane B leg contract: ``contract`` (the era's contract at the leg's
    hours, ``for_hours``) with ``lr_schedule = LANE_B_EMA_SCHEDULE``. The ONE
    rule the trainer (expected receipt digest) and the worker (the contract
    it trains) both apply. Only the cascade_pyramid trainer implements the
    schedule; lane B runs only on v2 (pyramid) eras, so any other contract
    (a pre-v2 config, tests) passes through unchanged, and a leg trained on
    it never records the EMA and is refused by the judge."""
    from dataclasses import replace

    if str(getattr(contract, "base_arch", "") or "") != "cascade_pyramid":
        return contract
    return replace(contract, lr_schedule=LANE_B_EMA_SCHEDULE)


def lane_b_leg_caps(lane_b_cfg, block: int | None = None) -> tuple[float, int]:
    """``(max_leg_hours, max_leg_seconds)`` of a lane B leg (owner 2026-11-24:
    12 h / 54000 s shipped; no activation block — lane B is not rolled out).
    ``block`` is accepted for call-site symmetry and not consulted."""
    del block
    return (float(getattr(lane_b_cfg, "max_leg_hours", 12.0)),
            int(getattr(lane_b_cfg, "max_leg_seconds", 54_000)))


_HASHSET_RE = re.compile(r"sha256:[0-9a-f]{64}")
# D42: train_hours moves in 0.5 h steps, so the cap sits on the same grid.
_LEG_HOURS_STEP = 0.5


def _bool(key: str, v: object) -> bool:
    if not isinstance(v, bool):
        raise ValueError(f"[lane_b] {key} must be true or false; got {v!r}")
    return v


def _int(key: str, v: object, *, lo: int) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError(f"[lane_b] {key} must be an integer; got {v!r}")
    if v < lo:
        raise ValueError(f"[lane_b] {key} must be >= {lo}; got {v}")
    return int(v)


def _float(key: str, v: object) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"[lane_b] {key} must be a number; got {v!r}")
    f = float(v)
    if not math.isfinite(f):
        raise ValueError(f"[lane_b] {key} must be finite; got {v!r}")
    return f


def _choice(key: str, v: object, allowed: tuple[str, ...]) -> str:
    if not isinstance(v, str) or v not in allowed:
        raise ValueError(f"[lane_b] {key} must be one of {allowed}; got {v!r}")
    return v


def _hashset(v: object) -> str:
    if not isinstance(v, str) or (v != "" and not _HASHSET_RE.fullmatch(v)):
        raise ValueError('[lane_b] contamination_hashset must be "" (none pinned) or '
                         f"sha256:<64 lowercase hex>; got {v!r}")
    return v


_HASHSET_KEY_RE = re.compile(r"^[A-Za-z0-9_.\-]+(?:/[A-Za-z0-9_.\-]+)*$")


def _hashset_key(v: object) -> str:
    """DEC-CA-0075: the storage key of the pinned hash set ("" = release
    artefacts only). A plain relative key in the pool bucket; the bytes it
    holds are only ever used when their sha256 equals the pin."""
    if not isinstance(v, str) or (v and (not _HASHSET_KEY_RE.match(v) or ".." in v.split("/"))):
        raise ValueError(f'[lane_b] contamination_hashset_key must be "" or a relative '
                         f"storage key; got {v!r}")
    return v


def _min_hits(v: object) -> tuple[tuple[str, int], ...]:
    if not isinstance(v, dict) or set(v) != set(LANE_B_CONTAMINATION_HIT_KINDS):
        raise ValueError("[lane_b] contamination_min_hits must be a table "
                         f"{{exact = <int>, normalised = <int>}}; got {v!r}")
    return tuple((k, _int(f"contamination_min_hits.{k}", v[k], lo=1))
                 for k in LANE_B_CONTAMINATION_HIT_KINDS)


def _ema_set(v: object) -> tuple[float, ...]:
    """owner 2026-11-24: the EMA choice set — unique widths in the code bounds
    with at most 2 decimals, containing 0.10 (the default choice)."""
    lo, hi = LANE_B_EMA_SIGMA_BOUNDS
    if not isinstance(v, (list, tuple)) or not v:
        raise ValueError(f"[lane_b] sigma_rel_choices must be a non-empty list; got {v!r}")
    out = []
    for x in v:
        f = _float("sigma_rel_choices", x)
        if not lo <= f <= hi or round(f * 100) != f * 100:
            raise ValueError(f"[lane_b] sigma_rel_choices entries must be in [{lo}, {hi}] with "
                             f"at most 2 decimals; got {x!r}")
        out.append(f)
    if len(set(out)) != len(out) or LANE_B_EMA_SIGMA_REL not in out:
        raise ValueError(f"[lane_b] sigma_rel_choices must be unique and contain "
                         f"{LANE_B_EMA_SIGMA_REL}; got {v!r}")
    return tuple(out)


def _skus(v: object) -> tuple[str, ...]:
    if not isinstance(v, (list, tuple)) or not v:
        raise ValueError(f"[lane_b] funded_pod_skus must be a non-empty list of SKU "
                         f"strings; got {v!r}")
    if any(not isinstance(s, str) or not s.strip() for s in v):
        raise ValueError(f"[lane_b] funded_pod_skus entries must be non-empty strings; "
                         f"got {v!r}")
    if len(set(v)) != len(v):
        raise ValueError(f"[lane_b] funded_pod_skus must be unique; got {v!r}")
    return tuple(v)


def _pod_pins(lb: dict) -> dict[str, str]:
    """``[lane_b] pod_image`` / ``worker_code_fingerprint`` (owner 2026-12-01,
    trainer-only): a digest-pinned ``<repo>:<tag>@sha256:<64 hex>`` ref and its
    64-hex worker code fingerprint (``scripts/worker_code_fingerprint.py``),
    both or neither. No validator reads them (lane B entries record the image a
    leg ran; they never enforce it)."""
    image = lb.get("pod_image", LANE_B_TRACK_DEFAULTS["pod_image"])
    fp = lb.get("worker_code_fingerprint", LANE_B_TRACK_DEFAULTS["worker_code_fingerprint"])
    for key, v in (("pod_image", image), ("worker_code_fingerprint", fp)):
        if not isinstance(v, str):
            raise ValueError(f"[lane_b] {key} must be a string; got {v!r}")
    image, fp = image.strip(), fp.strip().lower()
    if bool(image) != bool(fp):
        raise ValueError("[lane_b] pod_image and worker_code_fingerprint are set together "
                         "(both or neither)")
    if image and not re.fullmatch(r"[^\s@]+:[^\s@/]+@sha256:[0-9a-f]{64}", image):
        raise ValueError(f"[lane_b] pod_image must be pinned by digest "
                         f"('<repo>:<tag>@sha256:<64 hex>'); got {image!r}")
    if fp and not re.fullmatch(r"[0-9a-f]{64}", fp):
        raise ValueError(f"[lane_b] worker_code_fingerprint must be 64 hex; got {fp!r}")
    return {"pod_image": image, "worker_code_fingerprint": fp}


def parse_lane_b_track(lb: dict, *,
                       round_funded_pod_skus: tuple[str, ...] | None = None,
                       generator_max_repo_mb: int | None = None) -> dict[str, object]:
    """The lane B track keys of ``lb`` as ``LaneBConfig`` field values,
    type- and range-checked (``ValueError`` on a refusal).

    ``round_funded_pod_skus`` is the default of ``funded_pod_skus`` (D42: lane
    B's list starts as today's lane A list); ``None`` leaves it empty.
    ``generator_max_repo_mb`` bounds ``suite_target_max_repo_mb`` (D38: a
    stricter cap, never above ``[generator] max_repo_mb``)."""
    d = LANE_B_TRACK_DEFAULTS
    out: dict[str, object] = {
        "suite_targets": _bool("suite_targets", lb.get("suite_targets", d["suite_targets"])),
        "contamination_hashset": _hashset(
            lb.get("contamination_hashset", d["contamination_hashset"])),
        "contamination_min_hits": (_min_hits(lb["contamination_min_hits"])
                                   if "contamination_min_hits" in lb
                                   else d["contamination_min_hits"]),
        "suite_target_max_repo_mb": _int(
            "suite_target_max_repo_mb",
            lb.get("suite_target_max_repo_mb", d["suite_target_max_repo_mb"]), lo=1),
        "min_experts_frac": _float("min_experts_frac",
                                   lb.get("min_experts_frac", d["min_experts_frac"])),
        "max_experts_frac": _float("max_experts_frac",
                                   lb.get("max_experts_frac", d["max_experts_frac"])),
        "router_rows": _choice("router_rows", lb.get("router_rows", d["router_rows"]),
                               LANE_B_ROUTER_ROWS),
        "traffic_steal_bound": _float("traffic_steal_bound",
                                      lb.get("traffic_steal_bound", d["traffic_steal_bound"])),
        "open_rule": _choice("open_rule", lb.get("open_rule", d["open_rule"]),
                             LANE_B_OPEN_RULES),
        "sentinel_target_rule": _choice(
            "sentinel_target_rule", lb.get("sentinel_target_rule", d["sentinel_target_rule"]),
            LANE_B_SENTINEL_TARGET_RULES),
        "sentinel_max_defer_eras": _int(
            "sentinel_max_defer_eras",
            lb.get("sentinel_max_defer_eras", d["sentinel_max_defer_eras"]), lo=1),
        "funded_pod_skus": (_skus(lb["funded_pod_skus"]) if "funded_pod_skus" in lb
                            else tuple(round_funded_pod_skus or ())),
        "max_leg_hours": _float("max_leg_hours", lb.get("max_leg_hours", d["max_leg_hours"])),
        "max_leg_seconds": _int("max_leg_seconds",
                                lb.get("max_leg_seconds", d["max_leg_seconds"]), lo=1),
        "guard_factor": _float("guard_factor", lb.get("guard_factor", d["guard_factor"])),
        "lr_scale_min": _float("lr_scale_min", lb.get("lr_scale_min", d["lr_scale_min"])),
        "lr_scale_max": _float("lr_scale_max", lb.get("lr_scale_max", d["lr_scale_max"])),
        "sigma_rel_choices": _ema_set(lb.get("sigma_rel_choices", d["sigma_rel_choices"])),
        "max_context_length": _int("max_context_length",
                                   lb.get("max_context_length", d["max_context_length"]),
                                   lo=4096),
        "tau_anchor_public": _float("tau_anchor_public",
                                    lb.get("tau_anchor_public", d["tau_anchor_public"])),
        "tau_anchor_domain": _float("tau_anchor_domain",
                                    lb.get("tau_anchor_domain", d["tau_anchor_domain"])),
        "contamination_hashset_key": _hashset_key(lb.get("contamination_hashset_key", "")),
        **_pod_pins(lb),
    }
    from ..rules_menu import parse_lane_menu

    out["test_family"], out["pay_curve"] = parse_lane_menu("lane_b", lb)
    if out["suite_targets"] and not out["contamination_hashset"]:
        raise ValueError("[lane_b] suite_targets = true needs contamination_hashset pinned "
                         "(the contamination check gates every suite-target entry)")
    cap = out["suite_target_max_repo_mb"]
    if generator_max_repo_mb is not None and cap > int(generator_max_repo_mb):
        raise ValueError(f"[lane_b] suite_target_max_repo_mb={cap} must be <= [generator] "
                         f"max_repo_mb={int(generator_max_repo_mb)}")
    lo, hi = out["min_experts_frac"], out["max_experts_frac"]
    for key, f in (("min_experts_frac", lo), ("max_experts_frac", hi)):
        if not 0.0 < f <= 1.0:
            raise ValueError(f"[lane_b] {key} must be in (0, 1]; got {f}")
    if lo > hi:
        raise ValueError(f"[lane_b] min_experts_frac={lo} must be <= max_experts_frac={hi}")
    if not 0.0 <= out["traffic_steal_bound"] <= 1.0:
        raise ValueError(f"[lane_b] traffic_steal_bound must be in [0, 1]; "
                         f"got {out['traffic_steal_bound']}")
    mlh = out["max_leg_hours"]
    steps = mlh / _LEG_HOURS_STEP
    if mlh < _LEG_HOURS_STEP or steps != math.floor(steps):
        raise ValueError(f"[lane_b] max_leg_hours must be >= {_LEG_HOURS_STEP} on the "
                         f"{_LEG_HOURS_STEP} h grid; got {mlh}")
    mcl = out["max_context_length"]
    if mcl > 32768 or mcl & (mcl - 1):
        raise ValueError(f"[lane_b] max_context_length must be a power of two in "
                         f"[4096, 32768]; got {mcl}")
    lr_lo, lr_hi = out["lr_scale_min"], out["lr_scale_max"]
    if not 0.0 < lr_lo <= 1.0 <= lr_hi <= 4.0:
        raise ValueError(f"[lane_b] lr_scale_min/lr_scale_max must satisfy "
                         f"0 < min <= 1.0 <= max <= 4.0; got {lr_lo}, {lr_hi}")
    if out["guard_factor"] < 1.0:
        raise ValueError(f"[lane_b] guard_factor must be >= 1.0 (a factor below 1 truncates "
                         f"every leg); got {out['guard_factor']}")
    for key in ("tau_anchor_public", "tau_anchor_domain"):
        if not 0.0 <= out[key] < 1.0:
            raise ValueError(f"[lane_b] {key} must be in [0, 1); got {out[key]}")
    return out
