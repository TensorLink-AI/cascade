"""Crown integrity (owner 2027-01-01, code review P0 + spec change: the
anti-gaming mechanisms WITH enforcement), both lanes. Numpy only.

Five mechanisms act on a would-be crown of the disguised duel rule
(:mod:`cascade.shared.disguise`), each with a mode ``off`` | ``shadow`` |
``enforce`` and an ACTIVATION BOUNDARY (``*_from``, a settlement block): a
mechanism set to ``enforce`` acts only at settlements ``>= *_from`` and is
``shadow`` (computed, recorded, logged, never acting) before it, so a replay
of any settlement re-derives the same disposition from the config, the
signed inputs and the salted draw the box records.

1. COVERAGE (:func:`coverage_problems`): per copy group at least
   ``min_retained`` kept copies, ``min_parents`` distinct parents and
   ``min_clusters`` dataset clusters, and over the half at least
   ``min_bands`` horizon bands. A shortfall is the draw's, never the
   entry's: disposition INCONCLUSIVE.
2. EXPOSURE concentration (:func:`exposure_problems`): no single source /
   dataset cluster holds more than ``max_source_copy_share`` /
   ``max_cluster_copy_share`` of the kept copies (or of the distinct
   parents). The draw's: INCONCLUSIVE.
3. LOFO (:func:`lofo_problems`): the combined statistic recomputed with each
   copy group left out in turn (the lane's own paired statistic and
   bootstrap, the live half kept, at :data:`cascade.shared.disguise_diag.
   DIAG_B`). A POINT REVERSAL (a drop makes the point <= 0 or below the bar)
   takes ``lofo_point_action``; a CONFIDENCE-ONLY failure (the point stays
   at or above the bar, the LCB falls below it) takes
   ``lofo_confidence_action``; an LCB drop above ``lofo_max_drop_frac`` of
   the full LCB (0 = off) takes ``lofo_drop_action``. The groups that fail
   are IMPLICATED (excluded from the confirmation where feasible).
4. ADVANTAGE concentration (:func:`edge_shares`, :func:`advantage_problems`):
   no single source / cluster contributes more than
   ``max_source_edge_share`` / ``max_cluster_edge_share`` of the combined
   point edge; takes ``advantage_action``.
5. CONFIRMATION (:func:`confirm_outcome`): a crown that needs confirmation
   must also clear the bar on a SECOND, independent hidden draw (its own
   HMAC tag, the implicated groups left out), scored in the same run on the
   same pinned artifacts. Its parents are ADDITIONAL (owner 2027-01-01,
   #1175 follow-up: the confirmation never carves its evidence out of the
   verdict): the spare public windows of the settlement's lane D draw
   (:func:`spare_ids`, drawn windows the keep rule left out, none of a
   series the verdict's kept cut holds), so the verdict's copies, parents
   and groups are the same with the confirmation on or off. Its result
   stands (no cherry-picking: an infra retry re-runs the SAME predetermined
   draw). A confirmation that cannot be evaluated (too few spare parents or
   copies, a host without the spare windows) takes
   ``confirm_unavailable_action``; it never shrinks the verdict.

Actions: ``pass`` (record only), ``confirm``, ``block`` (the verdict is a
fail: the entry's loss on the merits) and ``inconclusive`` (never crowned,
never charged; the entry stays open for a later settlement, at most
``inconclusive_cap`` times, then a conclusive no-crown). Precedence:
inconclusive > block > confirm > pass. Only ENFORCED mechanisms set the
disposition; every computed mechanism sets the would-be disposition
(``would``). Nothing here fails open: an error computing an enforced
mechanism is INCONCLUSIVE (:data:`FAILURES`), never a pass. Go/no-go
2027-01-01 (fail closed): every measure is read through an allow-list, so a
record that is absent, empty, missing a key, non-finite or of a status the
check does not name is NOT COMPUTED (INCONCLUSIVE), never a pass and never
a charged block: the real-data guard decides only ``judged`` (its LCB) and
``too_few`` (a pass, :data:`REAL_GUARD_DECIDED`); an empty advantage record
is inconclusive, not ``advantage_action``; a confirmation without a finite
LCB / point is unavailable, not failed; an unknown action is inconclusive
under enforce (:func:`enforced_action`).

OPERATIONAL FAILURES (:data:`FAILURES`): one deterministic disposition per
class, ``retry`` (ours: uncharged, the same predetermined draw re-run, up to
the lane's attempt cap), ``inconclusive`` or ``charged``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields, replace

import numpy as np

SCHEMA = "cascade-crown-integrity/1"
MODES = ("off", "shadow", "enforce")
PASS, CONFIRM, BLOCK, INCONCLUSIVE = "pass", "confirm", "block", "inconclusive"
ACTIONS = (PASS, CONFIRM, BLOCK, INCONCLUSIVE)
_RANK = {PASS: 0, CONFIRM: 1, BLOCK: 2, INCONCLUSIVE: 3}
MECHANISMS = ("coverage", "exposure", "lofo", "advantage", "confirm", "real_guard")
RETRY, CHARGED = "retry", "charged"
# the confirmation draw's own HMAC tag (cascade.shared.disguise_hidden); its
# copies' opaque labels are c<j> (never a signed group)
CONFIRM_TAG = "cascade-disguise-confirm/1"
CONFIRM_PREFIX = "c"
# owner 2027-01-01 (#1175 follow-up): the confirmation's parents rule
# (:func:`spare_ids`), named in the lane D disguise spec / the lane B host
# request so a host applying another rule is visible
CONFIRM_PARENTS_RULE = "spare/1"

# the operational failure table: class -> disposition (module docstring)
FAILURES: dict[str, str] = {
    "eval_host_unreachable": RETRY,        # ssh denied / refused / timeout (12-31)
    "pod_infra": RETRY,                    # rent, boot, transport, pull
    "confirm_pod_failure": RETRY,          # the confirmation's forecasts missing: the SAME draw
    "reference_unavailable": RETRY,        # Timestral forecasts missing / rejected
    "registry_mismatch": RETRY,            # box and eval host private dir sha differ
    "hidden_pool_short": RETRY,            # main pool < k (fail closed, never a smaller k)
    "compute_failure": INCONCLUSIVE,       # bootstrap / statistic error in an enforced check
    "coverage_short": INCONCLUSIVE,
    "exposure_concentrated": INCONCLUSIVE,
    "confirm_unavailable": INCONCLUSIVE,   # default of confirm_unavailable_action
    "confirm_failed": CHARGED,             # the confirmation ran and did not clear
    "lofo_point_reversal": CHARGED,        # when lofo_point_action = "block"
    "lofo_confidence": CHARGED,            # when lofo_confidence_action = "block"
    "advantage_concentrated": CHARGED,     # when advantage_action = "block"
}


@dataclass(frozen=True)
class IntegrityConfig:
    """``[lane_d.integrity]`` / ``[lane_b_arch.integrity]`` (identical keys;
    main validator only, never a signed field). Every mode defaults to
    ``off``: nothing runs, nothing changes."""

    coverage_mode: str = "off"
    coverage_from: int = 0
    min_retained: int = 200
    min_parents: int = 200
    min_clusters: int = 5
    min_bands: int = 1
    exposure_mode: str = "off"
    exposure_from: int = 0
    # backtest 2027-01-01 (held-out, locked 00:54Z): lane D's public half is
    # structurally ~0.87 one source (gift_eval_pretrain), so 0.9 / 0.2
    max_source_copy_share: float = 0.9
    max_cluster_copy_share: float = 0.2
    lofo_mode: str = "off"
    lofo_from: int = 0
    lofo_point_action: str = CONFIRM
    lofo_confidence_action: str = CONFIRM
    lofo_max_drop_frac: float = 0.0
    lofo_drop_action: str = CONFIRM
    advantage_mode: str = "off"
    advantage_from: int = 0
    max_source_edge_share: float = 1.0
    max_cluster_edge_share: float = 0.35
    advantage_action: str = CONFIRM
    confirm_mode: str = "off"
    confirm_from: int = 0
    confirm_k: int = 4
    # owner 2027-01-01 (#1175 follow-up): the confirmation's parents are the
    # settlement's SPARE public windows (spare_ids), at most this many (the
    # bound on the extra eval-host / pod forecasts; 0 = every spare window).
    # Replaces confirm_share (which reserved a share of the verdict's own
    # parents and shrank every verdict group).
    # Default 4000: above the ~3,450-3,740 metadata-spare windows a live draw
    # has (~20% of them data-rule drops), so every usable one is taken.
    confirm_max_parents: int = 4000
    confirm_min_groups: int = 2
    confirm_min_per_group: int = 100
    confirm_unavailable_action: str = INCONCLUSIVE
    # owner 2027-01-01: the #1166 real-data guard ENFORCED in lane D through
    # this path (lane B enforces it with its own disguise_real_guard): a
    # would_block of a clearing verdict is a BLOCK; an unscored guard of an
    # enforced one INCONCLUSIVE; too few clusters is never a block
    real_guard_mode: str = "off"
    real_guard_from: int = 0
    inconclusive_cap: int = 3
    # owner 2027-01-01: no enforce boundary without a PASSED GPU validation
    # record (the offline evaluator's report, scripts/integrity_validation_eval.py):
    # its sha256, required by the loader whenever a mechanism is "enforce"
    validation_sha256: str = ""

    def on(self) -> bool:
        return any(getattr(self, f"{m}_mode") != "off" for m in MECHANISMS)

    def mode_at(self, mech: str, settlement: int | None) -> str:
        """The mechanism's EFFECTIVE mode at ``settlement``: ``enforce`` only
        at or after its ``*_from``; ``shadow`` before it (and when set
        ``shadow``); ``off`` when off."""
        m = getattr(self, f"{mech}_mode")
        if m == "enforce" and (settlement is None or int(settlement) < int(
                getattr(self, f"{mech}_from"))):
            return "shadow"
        return m

    def record(self) -> dict:
        return asdict(self)


INT_KEYS = {"coverage_from": (0, 10**12), "min_retained": (1, 100_000),
            "min_parents": (1, 100_000), "min_clusters": (1, 10_000), "min_bands": (1, 64),
            "exposure_from": (0, 10**12), "lofo_from": (0, 10**12),
            "advantage_from": (0, 10**12), "confirm_from": (0, 10**12),
            "real_guard_from": (0, 10**12),
            "confirm_k": (1, 16), "confirm_min_groups": (1, 16),
            "confirm_min_per_group": (1, 100_000), "inconclusive_cap": (1, 100),
            "confirm_max_parents": (0, 100_000)}
FLOAT_KEYS = {"max_source_copy_share": (0.0, 1.0), "max_cluster_copy_share": (0.0, 1.0),
              "lofo_max_drop_frac": (0.0, 1.0), "max_source_edge_share": (0.0, 10.0),
              "max_cluster_edge_share": (0.0, 10.0)}
ACTION_KEYS = {"lofo_point_action": (CONFIRM, BLOCK, PASS),
               "lofo_confidence_action": (CONFIRM, BLOCK, PASS),
               "lofo_drop_action": (CONFIRM, BLOCK, PASS),
               "advantage_action": (CONFIRM, BLOCK, PASS, INCONCLUSIVE),
               "confirm_unavailable_action": (INCONCLUSIVE, BLOCK)}


def parse_integrity(raw: object, where: str) -> IntegrityConfig:
    """Parse + guard an ``integrity`` table (absent / empty = all off).
    Unknown keys, bad modes, actions, ranges and an ``enforce`` confirmation
    need (LOFO or advantage asking ``confirm``) without the confirmation
    armed are refused with ``[<where>.integrity] ...``."""
    if raw is None:
        return IntegrityConfig()
    if isinstance(raw, IntegrityConfig):
        return raw
    if not isinstance(raw, Mapping):
        raise ValueError(f"[{where}.integrity] must be a table")
    if "confirm_share" in raw:
        # owner 2027-01-01 (#1175 follow-up): refused by name, never ignored
        raise ValueError(f"[{where}.integrity] confirm_share is removed: the confirmation "
                         f"no longer reserves the verdict's parents (its parents are the "
                         f"spare public windows, at most confirm_max_parents)")
    known = {f.name for f in fields(IntegrityConfig)}
    unknown = sorted(str(k) for k in raw if k not in known)
    if unknown:
        raise ValueError(f"[{where}.integrity] unknown keys {unknown}")
    kw: dict = {}
    for k, v in raw.items():
        if k.endswith("_mode"):
            if v not in MODES:
                raise ValueError(f"[{where}.integrity] {k} must be one of {list(MODES)}; "
                                 f"got {v!r}")
        elif k in INT_KEYS:
            lo, hi = INT_KEYS[k]
            if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
                raise ValueError(f"[{where}.integrity] {k} must be an integer in [{lo}, {hi}]")
        elif k in FLOAT_KEYS:
            lo, hi = FLOAT_KEYS[k]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(
                    float(v)) or not lo <= float(v) <= hi:
                raise ValueError(f"[{where}.integrity] {k} must be a number in [{lo}, {hi}]")
            v = float(v)
        elif k == "validation_sha256":
            if not (isinstance(v, str) and (v == "" or re.fullmatch(r"[0-9a-f]{64}", v))):
                raise ValueError(f"[{where}.integrity] validation_sha256 must be sha256 hex")
        elif k in ACTION_KEYS and v not in ACTION_KEYS[k]:
            raise ValueError(f"[{where}.integrity] {k} must be one of "
                             f"{list(ACTION_KEYS[k])}; got {v!r}")
        kw[k] = v
    cfg = IntegrityConfig(**kw)
    problems = integrity_problems(cfg)
    if problems:
        raise ValueError(f"[{where}.integrity] " + "; ".join(problems))
    return cfg


def integrity_problems(c: IntegrityConfig) -> list[str]:
    """Cross-field problems of a (built) config."""
    out = []
    enf = [m for m in MECHANISMS if getattr(c, f"{m}_mode") == "enforce"]
    if enf and not re.fullmatch(r"[0-9a-f]{64}", str(c.validation_sha256 or "")):
        out.append(f"{enf} enforce needs validation_sha256 (the sha256 of the passed GPU "
                   f"validation report): no enforce boundary without one")
    needs = [k for k, m in (("lofo_point_action", "lofo"), ("lofo_confidence_action", "lofo"),
                            ("lofo_drop_action", "lofo"), ("advantage_action", "advantage"))
             if getattr(c, k) == CONFIRM and getattr(c, f"{m}_mode") == "enforce"]
    if needs and c.confirm_mode != "enforce":
        out.append(f"{needs} ask for a confirmation under enforce: confirm_mode must be "
                   f"\"enforce\" too (with confirm_from <= theirs)")
    if needs and c.confirm_mode == "enforce":
        late = [k for k in needs if int(getattr(c, f"{k.split('_')[0]}_from")) < int(
            c.confirm_from)]
        if late:
            out.append(f"confirm_from {c.confirm_from} is after the activation of {late}")
    return out


def of(cfg) -> IntegrityConfig:
    """A lane config's integrity table (``cfg.integrity``; all off when
    absent)."""
    ic = getattr(cfg, "integrity", None)
    return ic if isinstance(ic, IntegrityConfig) else IntegrityConfig()


def config_record(c: IntegrityConfig) -> dict:
    return asdict(c)


# ── the measurements ───────────────────────────────────────────────────────


def _share_table(rows: Sequence[Mapping], key: str) -> tuple[dict, dict]:
    """``({value: share of rows}, {value: share of distinct parents})``."""
    n = len(rows)
    if not n:
        return {}, {}
    cnt: dict[str, int] = {}
    par: dict[str, set] = {}
    for r in rows:
        v = str(r.get(key))
        cnt[v] = cnt.get(v, 0) + 1
        par.setdefault(v, set()).add(str(r.get("parent")))
    allp = len({str(r.get("parent")) for r in rows}) or 1
    return ({v: c / n for v, c in sorted(cnt.items())},
            {v: len(p) / allp for v, p in sorted(par.items())})


def exposure(rows: Sequence[Mapping]) -> dict:
    """The kept copies' exposure by ``source`` and by ``cluster``: each
    value's share of the copies and of the distinct parents, and the max."""
    out: dict = {}
    for key in ("source", "cluster"):
        cs, ps = _share_table(rows, key)
        worst = {k: max(cs.get(k, 0.0), ps.get(k, 0.0)) for k in set(cs) | set(ps)}
        arg = max(worst, key=lambda k: (worst[k], k)) if worst else None
        out[key] = {"copies": cs, "parents": ps, "max": worst.get(arg, 0.0), "argmax": arg}
    return out


def edge_shares(a: np.ndarray, x: np.ndarray, labels: Sequence) -> dict:
    """The combined point ``sum a_i x_i`` decomposed by label: ``{"point",
    "shares": {label: contribution / point}, "max", "argmax"}``; shares are
    None when the point is not positive (no edge to concentrate)."""
    a = np.asarray(a, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    lab = np.asarray([str(v) for v in labels], dtype=object)
    point = float(np.sum(a * x))
    if not (math.isfinite(point) and point > 0.0):
        return {"point": point, "shares": None, "max": None, "argmax": None}
    sh = {}
    for v in sorted(set(lab.tolist())):
        m = lab == v
        sh[str(v)] = float(np.sum(a[m] * x[m])) / point
    arg = max(sh, key=lambda k: (sh[k], k))
    return {"point": point, "shares": sh, "max": sh[arg], "argmax": arg}


# ── the checks ─────────────────────────────────────────────────────────────


def coverage_problems(cov: Mapping | None, c: IntegrityConfig) -> list[str]:
    if not cov or cov.get("error"):
        return [f"coverage not computed ({(cov or {}).get('error') or 'none'})"]
    out = []
    for g, x in sorted((cov.get("groups") or {}).items()):
        for k, lo in (("retained", c.min_retained), ("parents", c.min_parents),
                      ("clusters", c.min_clusters)):
            if int(x.get(k) or 0) < int(lo):
                out.append(f"group {g}: {k} {int(x.get(k) or 0)} < {lo}")
    bands = set()
    for x in (cov.get("groups") or {}).values():
        bands |= {b for b in (x.get("bands") or {}) if b not in ("-", "None")}
    if c.min_bands > 1 and len(bands) < c.min_bands:
        out.append(f"horizon bands {len(bands)} < {c.min_bands}")
    if not cov.get("groups"):
        out.append("no copy group")
    return out


def _num(v) -> float | None:
    """``v`` as a finite float, else None (a bool, a string, NaN, inf: None)."""
    if isinstance(v, bool) or not isinstance(v, (int, float, np.floating, np.integer)):
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def exposure_problems(exp: Mapping | None, c: IntegrityConfig) -> list[str]:
    """Fail closed (go/no-go 2027-01-01): a record without a finite ``max``
    for BOTH keys, or over no kept copy (``argmax`` None), is not computed
    (INCONCLUSIVE), never a 0.0 share that passes."""
    if not isinstance(exp, Mapping) or not exp:
        return ["exposure not computed"]
    gaps = []
    for key in ("source", "cluster"):
        x = exp.get(key)
        if not isinstance(x, Mapping) or _num(x.get("max")) is None:
            gaps.append(f"exposure {key} not computed")
        elif x.get("argmax") is None:
            gaps.append(f"exposure {key}: no kept copy")
    if gaps:
        return gaps
    out = []
    for key, cap in (("source", c.max_source_copy_share), ("cluster", c.max_cluster_copy_share)):
        m = float(exp[key]["max"])
        if m > float(cap):
            out.append(f"one {key} holds {m:.3f} of the kept copies / parents > {cap}")
    return out


def lofo_problems(rec: Mapping | None, *, bar: float, c: IntegrityConfig
                  ) -> tuple[dict[str, list[str]], list[str]]:
    """``({kind: [groups]}, reasons)``: kinds ``point_reversal``,
    ``confidence``, ``drop``. A record that could not compute every drop is
    ``compute_failure`` (reasons)."""
    kinds: dict[str, list[str]] = {"point_reversal": [], "confidence": [], "drop": []}
    if not isinstance(rec, Mapping) or not rec or rec.get("error") or rec.get("errors"):
        return kinds, [f"lofo not computed ({(rec or {}).get('error') or 'drop errors'})"]
    by = rec.get("by_group")
    if not isinstance(by, Mapping) or not by:
        # fail closed (go/no-go 2027-01-01): no drop computed is not a pass
        return kinds, ["lofo not computed (no group dropped)"]
    base = _num(rec.get("base_lcb"))
    if c.lofo_max_drop_frac > 0 and base is None:
        return kinds, ["lofo not computed (no finite base LCB for the drop fraction)"]
    pts = rec.get("by_group_point") or {}
    for g, lcb_ in sorted(by.items()):
        lcb, p = _num(lcb_), _num(pts.get(g))
        if lcb is None or p is None:
            # None / NaN / inf: every comparison below would be False (a pass)
            return kinds, [f"lofo drop {g} not computed"]
        if p <= 0.0 or p < float(bar):
            kinds["point_reversal"].append(g)
        elif lcb < float(bar):
            kinds["confidence"].append(g)
        if c.lofo_max_drop_frac > 0 and base is not None and base > 0 \
                and (base - lcb) / base > c.lofo_max_drop_frac:
            kinds["drop"].append(g)
    return kinds, []


def _advantage_gaps(adv) -> list[str]:
    """Why an advantage record is NOT COMPUTED (go/no-go 2027-01-01): absent,
    empty, a key missing, or a share max that is not a finite number (no
    positive combined edge to decompose on a clearing verdict included)."""
    if not isinstance(adv, Mapping) or not adv:
        return ["advantage not computed"]
    return [f"advantage {key} shares not computed" for key in ("source", "cluster")
            if not isinstance(adv.get(key), Mapping) or _num(adv[key].get("max")) is None]


def advantage_problems(adv: Mapping | None, c: IntegrityConfig) -> list[str]:
    gaps = _advantage_gaps(adv)
    if gaps:
        return gaps
    out = []
    for key, cap in (("source", c.max_source_edge_share), ("cluster", c.max_cluster_edge_share)):
        m = float(adv[key]["max"])
        if m > float(cap):
            out.append(f"one {key} contributes {m:.3f} of the combined edge > {cap}")
    return out


def advantage_disposition(adv: Mapping | None, c: IntegrityConfig) -> tuple[list[str], str]:
    """``(reasons, action)``: a record that is NOT COMPUTED (absent, empty,
    no finite share) is INCONCLUSIVE (go/no-go 2027-01-01: an empty record
    was charged as ``advantage_action``); a computed concentration takes
    ``advantage_action``."""
    gaps = _advantage_gaps(adv)
    if gaps:
        return gaps, INCONCLUSIVE
    probs = advantage_problems(adv, c)
    return probs, (c.advantage_action if probs else PASS)


# ── the disposition ────────────────────────────────────────────────────────


def _worse(a: str, b: str) -> str:
    return a if _RANK[a] >= _RANK[b] else b


# the real-data guard statuses that are NOT inconclusive (go/no-go
# 2027-01-01, fail closed): ``judged`` is decided by its LCB; ``too_few``
# passes (the guard's own rule: fewer clusters than the floor is never a
# block; OPEN owner decision whether it should be inconclusive instead).
# EVERY other status (no_raw_parents, reference_unscored, unscored, error,
# not_computed, None, anything added later) is INCONCLUSIVE, never a pass.
REAL_GUARD_DECIDED = ("judged", "too_few")


def real_guard_problems(rec: Mapping | None) -> tuple[list[str], str]:
    """``(reasons, action)`` of one model's real-data guard record
    (:func:`cascade.shared.disguise_real_guard.real_guard`, or a top-level
    status of :func:`cascade.validator.lane_d_real_guard.real_guard_records`
    / lane B's ``real_guard`` record). An allow-list, never a deny-list
    (:data:`REAL_GUARD_DECIDED`): a status it does not name is INCONCLUSIVE;
    a ``judged`` record without a finite LCB or a boolean ``would_block`` is
    INCONCLUSIVE too."""
    st = rec.get("status") if isinstance(rec, Mapping) else None
    if st not in REAL_GUARD_DECIDED:
        return [f"real-data guard not computed ({st or 'none'})"], INCONCLUSIVE
    if st == "too_few":
        return [], PASS                                   # never a block (the guard's rule)
    lcb, wb = _num(rec.get("lcb")), rec.get("would_block")
    if lcb is None or not isinstance(wb, bool):
        return ["real-data guard not computed (judged without a finite LCB / would_block)"], \
            INCONCLUSIVE
    if wb:
        return [f"real-data guard LCB {lcb:.4f} > tau {rec.get('tau')}"], BLOCK
    return [], PASS


def enforced_action(act, *, enforced: bool) -> str:
    """A lane's action from an assessment's ``action`` (go/no-go 2027-01-01,
    fail closed): ``pass`` / ``block`` / ``inconclusive`` as they are; an
    unresolved ``confirm`` INCONCLUSIVE; anything else (absent, unknown) is
    INCONCLUSIVE when a mechanism is enforced at the settlement, else
    ``pass`` (nothing enforced acts)."""
    if act in (PASS, BLOCK, INCONCLUSIVE):
        return str(act)
    if act == CONFIRM:
        return INCONCLUSIVE
    return INCONCLUSIVE if enforced else PASS


def assess(c: IntegrityConfig, *, settlement: int | None, bar: float, passed: bool,
           coverage: Mapping | None = None, exposure_: Mapping | None = None,
           lofo: Mapping | None = None, advantage: Mapping | None = None,
           real_guard: Mapping | None = None) -> dict:
    """The disposition of one verdict (module docstring). ``passed``: the
    rule verdict clears. COVERAGE and EXPOSURE judge the draw and apply to
    every verdict; LOFO and ADVANTAGE only to a clearing one (a fail stays a
    fail). Returns ``{"schema", "action", "would", "checks": {mech: {"mode",
    "status": ok|fail|na, "why", "action"}}, "implicated", "reasons"}``."""
    checks: dict[str, dict] = {}
    implicated: set[str] = set()

    def put(mech, probs, act, na=False):
        mode = c.mode_at(mech, settlement)
        if mode == "off":
            return
        st = "na" if na else ("fail" if probs else "ok")
        checks[mech] = {"mode": mode, "status": st, "why": list(probs)[:8],
                        "action": act if st == "fail" else PASS}

    put("coverage", coverage_problems(coverage, c) if c.coverage_mode != "off" else [],
        INCONCLUSIVE)
    put("exposure", exposure_problems(exposure_, c) if c.exposure_mode != "off" else [],
        INCONCLUSIVE)
    if c.lofo_mode != "off":
        if not passed:
            put("lofo", [], PASS, na=True)
        else:
            kinds, err = lofo_problems(lofo, bar=bar, c=c)
            if err:
                put("lofo", err, INCONCLUSIVE)
            else:
                act, why = PASS, []
                for kind, key in (("point_reversal", "lofo_point_action"),
                                  ("confidence", "lofo_confidence_action"),
                                  ("drop", "lofo_drop_action")):
                    if kinds[kind]:
                        act = _worse(act, getattr(c, key))
                        why.append(f"{kind}: {kinds[kind]}")
                        implicated |= set(kinds[kind])
                put("lofo", why, act)
                if "lofo" in checks:
                    checks["lofo"]["kinds"] = kinds
    if c.advantage_mode != "off":
        if not passed:
            put("advantage", [], PASS, na=True)
        else:
            probs, act = advantage_disposition(advantage, c)
            put("advantage", probs, act)
    if c.real_guard_mode != "off":
        if not passed:
            put("real_guard", [], PASS, na=True)
        else:
            probs, act = real_guard_problems(real_guard)
            put("real_guard", probs, act)
    action = would = PASS
    for x in checks.values():
        if x["status"] != "fail":
            continue
        would = _worse(would, x["action"])
        if x["mode"] == "enforce":
            action = _worse(action, x["action"])
    reasons = [f"{m}: {'; '.join(x['why'])}" for m, x in checks.items() if x["status"] == "fail"]
    return {"schema": SCHEMA, "action": action if passed or action == INCONCLUSIVE else PASS,
            "would": would if passed or would == INCONCLUSIVE else PASS, "checks": checks,
            "implicated": sorted(implicated), "reasons": reasons}


def confirm_outcome(c: IntegrityConfig, a: Mapping, *, settlement: int | None,
                    confirm: Mapping | None, bar: float) -> dict:
    """Resolve an ``assess`` record whose action (or would-be action) is
    ``confirm``: ``confirm`` = ``{"lcb", "point", "groups", "error"}`` of the
    confirmation draw (None: not available). Returns ``{"action", "would",
    "confirm": {...}}`` with ``confirm`` resolved to ``pass`` (the crown
    stands), ``block`` (it ran and did not clear: the result stands) or
    ``confirm_unavailable_action``."""
    mode = c.mode_at("confirm", settlement)
    res: dict = {"mode": mode}
    if confirm is None or confirm.get("error"):
        res.update(status="unavailable", why=str((confirm or {}).get("error") or "not run"),
                   action=c.confirm_unavailable_action)
    elif int(confirm.get("groups") or 0) < int(c.confirm_min_groups):
        res.update(status="unavailable", why=f"{int(confirm.get('groups') or 0)} confirmation "
                   f"group(s) < {c.confirm_min_groups}", action=c.confirm_unavailable_action)
    elif _num(confirm.get("lcb")) is None or _num(confirm.get("point")) is None:
        # go/no-go 2027-01-01: a confirmation without a finite LCB / point did
        # not run to a result: unavailable, never charged as a failed one
        res.update(status="unavailable", why="no finite confirmation LCB / point",
                   action=c.confirm_unavailable_action)
    else:
        ok = float(confirm["lcb"]) >= float(bar) and float(confirm["point"]) > 0.0
        res.update(status="passed" if ok else "failed", lcb=confirm.get("lcb"),
                   point=confirm.get("point"), groups=int(confirm.get("groups") or 0),
                   action=PASS if ok else BLOCK)
    for k in ("excluded", "per_group", "by_group", "parents", "verdict_overlap",
              "series_overlap"):
        if confirm is not None and k in confirm:
            res[k] = confirm[k]
    out = dict(a)

    def resolve(x):
        return res["action"] if x == CONFIRM else x

    out["action"] = resolve(a["action"])
    out["would"] = resolve(a["would"])
    if a["action"] == CONFIRM and mode != "enforce":
        # a confirmation asked under enforce but not armed: config refuses it;
        # here (defensive) the unavailable action, never a pass
        out["action"] = c.confirm_unavailable_action
    out["confirm"] = res
    return out


def with_confirm_seed(h: dict, k: int, *, salt: bytes, block_hash, pool, lane: str,
                      seeds: int) -> dict:
    """The hidden spec ``h`` plus its CONFIRMATION seed (module docstring):
    index ``len(h["seeds"])``, ``k`` main transforms drawn under its OWN HMAC
    tag (:data:`CONFIRM_TAG`), predetermined by the block hash (an infra retry
    re-runs the same draw); ``h["confirm_seed"]`` names it. Never a verdict
    seed; an old eval host builds and scores it as one more seed."""
    from . import aug_registry as R

    if int(k) <= 0 or int(seeds) != 1 or len(pool) < 1:
        return h
    kc = min(int(k), len(pool))
    t = f"{CONFIRM_TAG}:{lane}#0"
    names = R.draw_transforms(salt, tag=t, block_hash=str(block_hash), pool=pool, k=kc)
    conf = {"index": len(h["seeds"]), "seed": R.settlement_seed(salt, tag=t,
                                                                block_hash=str(block_hash)),
            "transforms": [{"name": n, "set": "main",
                            "seed": R.transform_seed(salt, tag=t, block_hash=str(block_hash),
                                                     name=n)} for n in names]}
    return {**h, "seeds": [*h["seeds"], conf], "confirm_seed": int(conf["index"])}


def check_confirm_parents(cp, confirm_seed) -> None:
    """The eval host's check of a disguise spec's ``confirm_parents``
    (``ValueError`` otherwise): ``{rule: CONFIRM_PARENTS_RULE, n: int >= 0}``
    beside a confirmation seed."""
    n = cp.get("n") if isinstance(cp, Mapping) else None
    if not isinstance(cp, Mapping) or cp.get("rule") != CONFIRM_PARENTS_RULE \
            or type(n) is not int or n < 0 or confirm_seed is None:
        raise ValueError(f"disguise spec confirm_parents must be {{rule: "
                         f"{CONFIRM_PARENTS_RULE!r}, n: int >= 0}} beside a confirmation seed")


def spare_series(w: Mapping) -> str:
    """A public window's series key (``<source>:<series_id>``; the source is
    the window id's first field, as :func:`cascade.validator.lane_d_public.
    keep_public` reads it)."""
    return f"{str(w['window_id']).split(':', 1)[0]}:{w['series_id']}"


def spare_rank(block_hash, window_id: str) -> str:
    """The confirmation parents' rank key: ``sha256(block hash | CONFIRM_TAG
    | window id)`` (public inputs only)."""
    import hashlib

    return hashlib.sha256(f"{block_hash}|{CONFIRM_TAG}|{window_id}".encode()).hexdigest()


def spare_ids(drawn: Sequence[Mapping], kept_ids, *, block_hash, n: int) -> list[str]:
    """Owner 2027-01-01 (#1175 follow-up): the CONFIRMATION draw's parents,
    ADDITIONAL to the verdict's: of the settlement's drawn lane D public
    windows (``drawn``: ``{window_id, series_id}`` each, every source's draw;
    the metadata only, so the box and the eval host derive the same list) the
    ones NOT in the kept cut (``kept_ids``, the verdict's public parents) and
    of NO series a kept window holds, one per series, ranked by
    :func:`spare_rank` and the first ``n`` taken (0 = all). A window the
    data rules drop stays in the list (the host's read drops it, the box
    leaves it out by the signed drops), so the rule never depends on a
    target, a model or a score: no cherry-picking, and a retry re-derives
    the same list. ``window_id`` order."""
    kept = {str(i) for i in kept_ids}
    kept_ser = {spare_series(w) for w in drawn if str(w["window_id"]) in kept}
    best: dict[str, tuple[str, str]] = {}
    for w in drawn:
        wid = str(w["window_id"])
        if wid in kept:
            continue
        s = spare_series(w)
        if s in kept_ser:
            continue
        r = spare_rank(block_hash, wid)
        if s not in best or (r, wid) < best[s]:
            best[s] = (r, wid)
    ranked = sorted(best.values())
    if int(n) > 0:
        ranked = ranked[:int(n)]
    return sorted(wid for _r, wid in ranked)


def failure_disposition(code: str) -> str:
    """The failure table's disposition of ``code`` (an unknown class is
    INCONCLUSIVE: never a pass)."""
    return FAILURES.get(str(code), INCONCLUSIVE)


def summary_line(rec: Mapping) -> str:
    """One log line's fields (no names; groups are opaque labels)."""
    st = ",".join(f"{m}:{x['mode'][0]}:{x['status']}" for m, x in (rec.get("checks") or {}).items())
    conf = (rec.get("confirm") or {}).get("status")
    return (f"action={rec.get('action')} would={rec.get('would')} checks={st or '-'} "
            f"implicated={','.join(rec.get('implicated') or []) or '-'} "
            f"confirm={conf or '-'}")


# ── the signed / miner-visible reason (typed codes only) ───────────────────
#
# Owner 2027-01-01 (leak fix): an assessment's ``reasons`` name HIDDEN group
# labels (``group h2.1: retained 12 < 30``, ``point_reversal: ['h3.1']``) and
# per-group counts. They stay in the UNSIGNED box-side records (lane B's job
# record under ``laneb_disguise/``, lane D's ``<state>_disguise/integrity-
# <boundary>.json``). Anything SIGNED or shown to a miner (a lane B row's
# ``guard_reason`` / ``inconclusive``, so ``receipts/index.json`` and the
# miner dashboard) carries :func:`public_reason`: ``integrity: <codes>``,
# codes from the closed vocabulary below and nothing else.

_CHECK_CODES = {"coverage": "coverage", "exposure": "exposure", "advantage": "advantage",
                "real_guard": "real_guard"}
_LOFO_CODES = {"point_reversal": "lofo_point", "confidence": "lofo_confidence",
               "drop": "lofo_drop"}
REASON_CODES = frozenset({*_CHECK_CODES.values(), *_LOFO_CODES.values(), "confirm",
                          "inconclusive_cap",
                          *(f"inconclusive:{m}" for m in (*MECHANISMS, "compute"))})
# a hidden copy group's opaque label (cascade.shared.disguise.hidden_label)
HIDDEN_LABEL_RE = re.compile(r"h\d+\.\d+")
PUBLIC_PREFIX = "integrity: "


def _not_computed(x: Mapping) -> bool:
    return any("not computed" in str(w) for w in x.get("why") or ())


def reason_codes(a: Mapping | None) -> list[str]:
    """The typed codes of the ENFORCED mechanisms behind an assessment's
    disposition (:func:`assess` / :func:`confirm_outcome` record, or a
    ``{"error": ...}`` record): a failed enforced check's code (``lofo``: one
    per failed kind), ``inconclusive:<mechanism>`` for an enforced check (or
    a confirmation) that could not be computed, ``confirm`` for a
    confirmation that ran and did not clear; ``inconclusive:compute`` when
    the assessment itself failed. Never a label, a family or a count."""
    a = a or {}
    if a.get("error"):
        return ["inconclusive:compute"]
    out: list[str] = []
    for mech in MECHANISMS:
        x = (a.get("checks") or {}).get(mech)
        if not isinstance(x, Mapping) or x.get("status") != "fail" \
                or x.get("mode") != "enforce" or x.get("action") == PASS:
            continue
        if mech == "lofo":
            kinds = x.get("kinds") or {}
            got = [_LOFO_CODES[k] for k in ("point_reversal", "confidence", "drop")
                   if kinds.get(k)]
            out += got or ["inconclusive:lofo"]
        elif (_not_computed(x) if mech in ("coverage", "exposure")
              else x.get("action") == INCONCLUSIVE):
            out.append(f"inconclusive:{mech}")
        else:
            out.append(_CHECK_CODES.get(mech, f"inconclusive:{mech}"))
    conf = a.get("confirm")
    if isinstance(conf, Mapping) and conf.get("action") not in (None, PASS):
        out.append("confirm" if conf.get("status") == "failed" else "inconclusive:confirm")
    elif a.get("action") == CONFIRM:
        out.append("inconclusive:confirm")            # unresolved: never a pass
    if not out and a.get("action") in (INCONCLUSIVE, BLOCK):
        out.append("inconclusive:compute")
    seen: list[str] = []
    for c in out:
        if c in REASON_CODES and c not in seen:
            seen.append(c)
    return seen


def public_reason(a: Mapping | None, *, capped: bool = False) -> str:
    """``integrity: <code>[,<code>...]`` (:func:`reason_codes`; ``capped``:
    the entry's ``inconclusive_cap`` reached, ``inconclusive_cap`` first):
    the ONLY integrity text a signed or miner-visible field carries."""
    codes = (["inconclusive_cap"] if capped else []) + reason_codes(a)
    text = PUBLIC_PREFIX + (",".join(codes) or "inconclusive:compute")
    if HIDDEN_LABEL_RE.search(text):                  # unreachable: closed vocabulary
        raise ValueError("integrity public reason carries a hidden label")
    return text


def with_(c: IntegrityConfig, **kw) -> IntegrityConfig:
    return replace(c, **kw)


__all__ = ["ACTIONS", "BLOCK", "CHARGED", "CONFIRM", "CONFIRM_PARENTS_RULE", "CONFIRM_PREFIX",
           "CONFIRM_TAG", "FAILURES", "HIDDEN_LABEL_RE", "PUBLIC_PREFIX", "REAL_GUARD_DECIDED",
           "REASON_CODES", "check_confirm_parents", "public_reason", "reason_codes",
           "INCONCLUSIVE", "IntegrityConfig", "MECHANISMS", "MODES", "PASS", "RETRY", "SCHEMA",
           "advantage_disposition", "advantage_problems", "assess", "config_record",
           "confirm_outcome", "enforced_action", "real_guard_problems",
           "coverage_problems", "edge_shares", "exposure", "exposure_problems",
           "failure_disposition", "integrity_problems", "lofo_problems", "of", "parse_integrity",
           "spare_ids", "spare_rank", "spare_series", "summary_line", "with_",
           "with_confirm_seed"]
