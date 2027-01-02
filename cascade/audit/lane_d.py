"""``check_lane_d`` — the audit of one signed lane D report (LANE_D_PLAN
§1.5, §14.3; W9 deepens it).

Invariant 12: this module re-derives everything from the report and the
config. It never imports the producer's eligibility, verdict or weight code
(``cascade.validator.lane_d*``, the emission's lane D producer); it shares
only the generic statistic (``cascade.eval.bootstrap``) and the sr25519
verifier. Checks, in order (the first failure is the verdict):

1. schema ``lane-d-report/1`` and the settlement is one lane D judges;
2. the signature (the signer's sr25519 over the canonical body);
3. the stated parameters equal ``cfg`` (§14.3 rule 2);
4. ``rows_sha256`` over the rows;
5. per cohort: forward-only on both clocks against ``max(T) + margin``, the
   floors, and exactly one finite row per (window, model);
6. per cohort: the max-T LCBs, gains, clears and outcomes re-derived from
   the rows under the rev6.18 A3 combined rule (F4, :func:`_judge`): live
   (forward) rows of the cohort + the settlement's public rows
   (``public.rows``, the kept public windows: drawn minus dropped), each
   per-window ratio clamped to ``[window_ratio_floor, 1/window_ratio_floor]``,
   ``L = (1 − w) L_live + w L_pub``, one two-part max-T cluster bootstrap
   (live clusters = source, public = ``<source>|<family>``); a clear is
   ``LCB ≥ d_margin`` ∧ live gain > 0 ∧ (``w > 0``) public gain > 0, and
   every verdict's per-half / per-source / per-domain point gains (A8) are
   re-derived (burn class ``ld_cohort``; ``public.rows_sha256`` is
   ``ld_rows_sha256``); when a miner holds KING_D the house is a second bar, and its
   judgement (``cohorts[].house_digest``, ``verdicts[].house``) is
   re-derived the same way and must be present exactly then. W5f: a new
   house challenges a miner KING_D alone in its own cohort (its T is the
   report's house record's) with KING_D as its only bar, and a cleared,
   passing house retakes KING_D (``king_after`` the house record,
   ``crowned`` null);
7. the §1.3b gate (W5e): the signed ``gate`` record's draw (``block`` is
   the boundary; ``suite`` / ``eligible`` re-drawn from ``block_hash``, the
   config's ``gate_suites`` / ``gate_weights`` and the stated sentinel),
   every result's outcome and ``blocked_by`` from its four LCBs against
   ``-tau_public``, and each crowning candidate's verdict from its gate
   outcome. Without a gate record nothing crowns (fail closed). The crown
   is the highest-LCB passing first clear or a held candidate re-gated
   ``pass``; the paid court follows from it. rev6.11 (b): there is no
   confirmation stage; a crown is first clear ∧ gate (rev6.18 A7: no A10
   check), and a cohort or verdict of any stage but ``first`` is a problem.

RV7 B2 adds the crown's provenance (README "Correction (RV7 B2)"):

- ``seed`` is ``lane-d/1:{boundary}:{pool.sha256}``; every cohort is
  stage ``first`` and judged against ``king_before``;
- a held candidate's gate result carries ``held_from`` (its hold: an
  earlier boundary, an LCB that cleared ``d_margin``, the same KING_D: a
  king change drops a hold); a verdict-backed result carries none;
- chain mode (``prior_reports``, what W9 runs): each ``held_from`` is shown
  by an earlier report signed by the
  same key, matched by boundary and body digest (recomputed here from the
  canonical body, never through the producer);
- ``era_sentinel``: ``gate.sentinel`` is the era's W-S1 suite.

W9 re-derives what main took on trust (tests/accept/w9/README.md):

- the judged set and every selection skip: ``judged`` is the verdicts,
  ``skipped`` matches ``entries[].reason``, no open entry is silently
  omitted, and the caps walked FIFO by ``(reveal_ts, digest)`` over the
  selection candidates name exactly the ``coldkey_cap_settlement`` skips;
- the registration rules a signed entry record shows (a resolved coldkey,
  an armed context, ``reveal_block - ready_block <= ready_ttl_blocks``);
- each judged window's mirror lag and the king's T (``king_reveal_ts`` of a
  cohort judged against ``king_before`` or the house is that record's);
- the canonical row order under ``rows_sha256``;
- chain mode: ``king_before`` is where the latest verified prior report left
  KING_D (or, after a house holder, this report's refreshed house), the
  house record carries over, and an entry's recorded inputs never change;
- with ``pool_dirs``: every judged snapshot's digest, its ``frontier`` /
  ``feeds`` completeness and each judged window's record and §1.3
  eligibility (:func:`window_refusal`, re-implemented here from the spec).

rev6.18 B3 (owner 2026-11-23): every check has a refusal code
(:data:`REFUSAL_CODES`, the plan's table), ``burn`` or ``alert``. Only the
report signature, the config echo, the scores reproducing the named winner
and the weights matching the paid court burn (lane D's share only, B1:
``cascade.audit.checks.lane_d_pay``); every other failure is an alert that
is logged (cascade-ops tag ``lane_d_check_alert``) while the signed court
stays paid. :func:`lane_d_findings` returns every finding, never stopping
at an alert; :func:`check_lane_d` keeps its one-result form, ``<code>:
<detail>`` of the first. rev6.18 B2: this is the ONE lane D checker for
outside validators; the former satellite replay's rules run inside it
(per report: the court and ``king_after`` records; chain mode, ``chain=``:
:mod:`cascade.audit.lane_d_chain`; ``bench_rows=``: W3b6b).

W14 (the lane D-only fast kill): :func:`check_lane_d_absent` re-derives a
settlement with no lane D report from its absent receipt record (the
structure rules re-implemented here, never imported from the producer). A
satellite burns lane D's share, and only lane D's, on its ``PASS``.
"""

from __future__ import annotations

import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

from ..eval.bootstrap import clamped_log_ratios, log_gain, parts_maxt_lcbs
from ..shared.disguise import encoded_rows_problems
from ..shared.lane_d_horizons import (
    band_slots,
    bands_for,
    bands_on,
    cell_class,
    seen_on,
    signed_seen,
    signed_seen_ids,
)
from ..shared.lane_d_panels import (
    merge_clocks,
    merge_frontier,
    panel_candidates,
    panel_record,
    stack_right,
)
from .checks import CheckResult, _fail, _ok, _warn

NAME = "lane_d"
SCHEMA = "lane-d-report/1"
# Owner 2027-01-02 (the source-registry migration; the box signs it only from
# [lane_d] report_registry_from_block > 0): lane-d-report/2 is /1 plus the
# signed commitment to the content-addressed source registry
# (``public.registry``). The dual-read checker takes a /2 report's public pin
# set (source names, repo / revision, index and file-list hashes, draw
# constants, fixed keep quotas) from that registry instead of
# :data:`PUBLIC_PINS`; every other check is /1's, with the same codes. A /1
# report is checked exactly as before (the store is never read).
SCHEMA_2 = "lane-d-report/2"
REGISTRY_COMMIT_SCHEMA = "lane-d-source-registry/1"
# W14: the absent lane D receipt record (README w14 "The absent record"),
# re-stated from the spec: status is MarketCast's REPORT_ABSENT ("absent") and
# the typed reasons include its INFRA_DEFERRED ("infra_deferred"). Literals,
# not imports: this module's import allowlist is fixed (invariant 12, W9).
ABSENT_NAME = "lane_d_absent"
RECEIPT_SCHEMA = "lane-d-receipt/1"
ABSENT_STATUS = "absent"
ABSENT_REASONS = ("report_absent", "infra_deferred")
ABSENT_KEYS = ("schema", "status", "boundary", "reason", "prior_state_sha256",
               "posterior_state_sha256")
LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def _canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _expected_params(cfg) -> dict:
    return {"share": float(cfg.share), "takes_from": str(cfg.takes_from),
            "remainder": str(cfg.remainder), "horizon": int(cfg.horizon),
            "contexts": [int(c) for c in cfg.contexts],
            "forward_margin_hours": float(cfg.forward_margin_hours),
            "min_windows": int(cfg.min_windows), "min_clusters": int(cfg.min_clusters),
            "d_margin": float(cfg.d_margin), "alpha": float(cfg.alpha),
            "bootstrap_B": int(cfg.bootstrap_B),
            # rev6.23: the tenure-decaying crown bar (d_margin is its end) and
            # the explicit court weights (they replace king_decay).
            "d_margin_start": float(cfg.d_margin_start),
            "d_margin_warmup_settlements": int(cfg.d_margin_warmup_settlements),
            "court_weights": [float(w) for w in cfg.court_weights],
            "reward_prior_kings": int(cfg.reward_prior_kings),
            "max_entries_per_settlement": int(cfg.max_entries_per_settlement),
            "max_judged_per_coldkey_per_settlement":
                int(cfg.max_judged_per_coldkey_per_settlement),
            "scoring_levels": list(LEVELS),
            # §14.3 fields W7a added to lane-d-report/1, re-derived from cfg.
            "horizons": [int(cfg.horizon)],
            "max_mirror_lag_hours": float(cfg.max_mirror_lag_hours),
            "gate_suites": [str(s) for s in cfg.gate_suites],
            "tau_public": float(cfg.tau_public),
            # rev6.18 A3 (F4): the public half's weight and the ratio clamp.
            "public_weight": float(cfg.public_weight),
            "window_ratio_floor": float(cfg.window_ratio_floor),
            # RV4: gate params W7a added to lane-d-report/1 params.
            "gate_weights": {str(s): float(w) for s, w in cfg.gate_weights},
            "max_source_share": float(cfg.max_source_share),
            "min_long_series": int(cfg.min_long_series),
            # rev6.10 (a) / rev6.12 (b) (W2e): the embargo cap, the W5j
            # settlement budget and the minimum fresh share.
            "embargo_hours": float(cfg.embargo_hours),
            "max_windows_per_settlement": int(cfg.max_windows_per_settlement),
            "min_fresh_window_share": float(cfg.min_fresh_window_share),
            # rev6.14 (a): the judging start j = T + eval_delay_hours.
            "eval_delay_hours": float(cfg.eval_delay_hours)}


def _body_digest(report: dict) -> str:
    """sha256 hex of the report's canonical body (every field but
    ``signature``), the digest ``held_from.report_sha256`` names."""
    return hashlib.sha256(_canon({k: v for k, v in report.items() if k != "signature"})
                          ).hexdigest()


def _is_hex64(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and set(value) <= _HEX


def _signature(report: dict, signer_hotkey: str) -> str | None:
    """``None`` when the signature verifies, else why not; raises
    ``SignatureVerifierUnavailable`` when it cannot be checked."""
    from ..shared.sr25519 import verify_hotkey

    sig = report.get("signature")
    if not sig:
        return "unsigned"
    if report.get("signer") != signer_hotkey:
        return f"signer {report.get('signer')!r} is not the pinned {signer_hotkey!r}"
    body = _canon({k: v for k, v in report.items() if k != "signature"})
    return None if verify_hotkey(signer_hotkey, body, str(sig)) else "signature does not verify"


def _close(got, want: float) -> bool:
    return (isinstance(got, (int, float)) and not isinstance(got, bool)
            and math.isclose(float(got), want, rel_tol=1e-9, abs_tol=1e-12))


def _groups(x: np.ndarray, labels: list[str]) -> dict:
    """``{label: (n, gain)}`` of per-window log-ratios grouped by label."""
    out: dict[str, tuple[int, float]] = {}
    for key in sorted(set(labels)):
        sel = np.asarray([lab == key for lab in labels])
        out[str(key)] = (int(sel.sum()), log_gain(float(np.mean(x[sel]))))
    return out


def _judge(report: dict, cfg, scores: dict, bar: str, members: list[str],
           clusters: list, pub: dict | None, cells: list | None = None) -> list[dict]:
    """rev6.18 A3 (F4): per member the re-derived ``{lcb, gain, cleared,
    halves, sources, domains}`` of the cohort against ``bar`` on the signed
    live rows (``scores``), the settlement's signed public rows (``pub``:
    ``{"scores": {digest: (crps, mase)}, "clusters", "sources"}``, required
    at ``public_weight > 0``) and ``report["seed"]`` (module docstring, 6).
    ``halves`` / ``sources`` / ``domains`` values are ``(n, gain)``."""
    floor, w = float(cfg.window_ratio_floor), float(cfg.public_weight)
    xl = [clamped_log_ratios(*scores[bar], *scores[m], floor=floor) for m in members]
    parts = [(xl, list(clusters), 1.0 - w)]
    xp = None
    if w > 0.0:
        xp = [clamped_log_ratios(*pub["scores"][bar], *pub["scores"][m], floor=floor)
              for m in members]
        parts.append((xp, list(pub["clusters"]), w))
    lcbs = parts_maxt_lcbs(parts, alpha=float(cfg.alpha), B=int(cfg.bootstrap_B),
                           seed=str(report["seed"]))
    out = []
    for j, lcb in enumerate(lcbs):
        live = float(np.mean(xl[j]))
        halves = {"live": (int(xl[j].size), log_gain(live))}
        sources = {"live": halves["live"]}
        domains = _groups(xl[j], [f"live|{c}" for c in clusters])
        big_l = (1.0 - w) * live
        if xp is not None:
            p_ = float(np.mean(xp[j]))
            halves["public"] = (int(xp[j].size), log_gain(p_))
            sources.update(_groups(xp[j], list(pub["sources"])))
            domains.update(_groups(xp[j], list(pub["clusters"])))
            big_l += w * p_
        ok = all(g > 0.0 for _, g in halves.values())
        res = {"lcb": float(lcb), "gain": log_gain(big_l),
               "cleared": bool(float(lcb) >= _report_bar(report, cfg) and ok),
               "halves": halves, "sources": sources, "domains": domains}
        if cells is not None:
            per = _groups(xl[j], [f"live|{c}" for c in cells])
            if xp is not None and pub.get("cells") is not None:
                per.update(_groups(xp[j], [f"public|{c}" for c in pub["cells"]]))
            res["cells"] = per
        out.append(res)
    return out


def _gains_problem(stated, want: dict) -> bool:
    """True when a stated ``{key: {n, gain}}`` map is not the re-derived
    ``{key: (n, gain)}`` one."""
    if not isinstance(stated, dict) or set(stated) != set(want):
        return True
    return any(not isinstance(stated[k], dict) or stated[k].get("n") != n
               or not _close(stated[k].get("gain"), g) for k, (n, g) in want.items())


def crown_bar_of(cfg, tenure: int) -> float:
    """rev6.23, re-derived from the parsed ``[lane_d]`` keys (never the
    producer's): ``d_margin_start`` at tenure 0, falling linearly to
    ``d_margin`` at ``d_margin_warmup_settlements`` and flat after."""
    w = int(cfg.d_margin_warmup_settlements)
    t = max(0, int(tenure))
    start, end = float(cfg.d_margin_start), float(cfg.d_margin)
    if t >= w:
        return end
    return start - (start - end) * t / w


def _crown_bar_problem(report: dict, cfg) -> str | None:
    """rev6.23: ``crown_bar`` is ``{tenure, margin}`` with ``margin`` the bar
    re-derived from the config at ``tenure`` (the tenure itself is a chain
    rule: :func:`_continuity_problem`)."""
    cb = report.get("crown_bar")
    if not isinstance(cb, dict) or set(cb) != {"tenure", "margin"}:
        return f"crown_bar {cb!r} is not {{tenure, margin}}"
    t = cb["tenure"]
    if not _int_value(t) or t < 0:
        return f"crown_bar.tenure {t!r} is not an int >= 0"
    want = crown_bar_of(cfg, t)
    if not _close(cb["margin"], want):
        return f"crown_bar.margin {cb['margin']!r} != {want!r} re-derived at tenure {t}"
    return None


def _report_bar(report: dict, cfg) -> float:
    """The bar a verdict clears against: re-derived at the report's stated
    tenure (checked by :func:`_crown_bar_problem` before any cohort)."""
    return crown_bar_of(cfg, int(report["crown_bar"]["tenure"]))


def next_tenure(prior: dict) -> int | None:
    """rev6.23: the tenure the settlement after ``prior`` must state: 1
    after a crown (a miner crowned, or the house retaking from a miner), else
    the prior tenure + 1; ``None`` when ``prior`` carries no ``crown_bar``."""
    cb = prior.get("crown_bar")
    if not isinstance(cb, dict) or not _int_value(cb.get("tenure")):
        return None
    kb, ka = prior.get("king_before") or {}, prior.get("king_after") or {}
    retake = bool(ka.get("house")) and not bool(kb.get("house"))
    return 1 if (prior.get("crowned") is not None or retake) else int(cb["tenure"]) + 1


def _bars(kd: str, hd: str, members) -> list[str]:
    """The bars a cohort is judged against: KING_D only (DEC-CA-0076, owner
    2026-11-24: the house is the bar at genesis because it holds KING_D,
    and no second bar after the first miner crown)."""
    return [kd]


def _house_problems(idx: int, m: str, hv, hd: str, want: dict) -> list[str]:
    """The verdict's ``house`` judgement against the one re-derived from the rows."""
    if not isinstance(hv, dict):
        return [f"cohort {idx}: {m[:12]} has no house judgement (house {hd[:12]} is a bar)"]
    if set(hv) != {"digest", "lcb", "gain", "cleared"}:
        return [f"cohort {idx}: {m[:12]} house judgement keys {sorted(hv)}"]
    out = []
    if hv["digest"] != hd:
        out.append(f"cohort {idx}: {m[:12]} house judgement names {str(hv['digest'])[:12]}, "
                   f"not the house {hd[:12]}")
    lcb, gain, cleared = want["lcb"], want["gain"], want["cleared"]
    if not (_close(hv["lcb"], lcb) and _close(hv["gain"], gain)):
        out.append(f"cohort {idx}: {m[:12]} house lcb/gain {hv['lcb']}/{hv['gain']} != "
                   f"re-derived {lcb}/{gain}")
    if hv["cleared"] is not cleared:
        out.append(f"cohort {idx}: {m[:12]} house cleared={hv['cleared']} != re-derived {cleared}")
    return out


def _stage_problem(report: dict, cfg, cohort: dict, v: dict) -> str | None:
    """Why the cohort's stage cannot hold for verdict ``v``, or ``None``.
    rev6.11 (b): every judgement is the first (and only) verdict, against
    ``king_before``; there is no confirmation stage and no confirmation
    block."""
    stage, kd = cohort["stage"], cohort["king_digest"]
    kb = report["king_before"]["digest"]
    if stage != "first" or v.get("stage") != "first":
        return f"stage {stage!r}/{v.get('stage')!r}: only first verdicts exist (rev6.11 (b))"
    if "confirmation" in v:
        return "a verdict carries a confirmation block (rev6.11 (b): none exists)"
    if kd != kb:
        return f"stage first judged against {str(kd)[:12]}, not king_before {str(kb)[:12]}"
    return None


def _cohort_problems(report: dict, cfg, cohort: dict, rows_by: dict, windows: dict,
                     entries: dict, confirms: dict, pub: dict | None = None) -> list[str]:
    """The cohort's problems. Every member whose re-derived judgement clears
    (rev6.11 (b): a first clear is the crowning candidate) is added to
    ``confirms``; its outcome is the gate's to decide
    (:func:`_crown_problems`). ``pub``: the settlement's public half
    (:func:`_public_half`), ``None`` at ``public_weight = 0``."""
    out = []
    idx = int(cohort["index"])
    kd, members, wids = cohort["king_digest"], list(cohort["members"]), list(cohort["window_ids"])
    hd = str(report["house"]["digest"])
    # W5f: the house challenges a miner KING_D in its own cohort, with its T
    # from the report's house record (it is not a listed entry).
    house_challenger = hd in members
    if house_challenger and (members != [hd] or kd == hd):
        return [f"cohort {idx}: the house {hd[:12]} is a member, but not alone against a "
                f"miner KING_D"]
    ts = [int(cohort["king_reveal_ts"])]
    for m in members:
        if house_challenger:
            ts.append(int(report["house"]["reveal_ts"]))
            continue
        if m not in entries:
            return [f"cohort {idx}: member {m[:12]} is not a listed entry"]
        ts.append(int(entries[m]["reveal_ts"]))
    t_max = max(ts)
    if int(cohort["t_max"]) != t_max:
        out.append(f"cohort {idx}: t_max {cohort['t_max']} != re-derived {t_max}")
    bound = t_max + 3600.0 * float(cfg.forward_margin_hours)
    if len(set(wids)) != len(wids):
        out.append(f"cohort {idx}: duplicate window ids")
    for wid in wids:
        w = windows.get(wid)
        if w is None:
            out.append(f"cohort {idx}: window {wid} has no clock record")
            continue
        # rev6.10 (a) / rev6.12 (a), every cadence: eligible at the feed bound
        # b - e with the window's signed effective embargo e.
        if (int(idx), wid) in signed_seen_ids(report, cfg):
            continue        # owner 2026-11-30: a seen window claims no bound
        e = 3600.0 * float(w["embargo_hours"]) if _finite(w.get("embargo_hours")) else None
        if e is None or not (int(w["min_target_ts"]) > bound - e
                             and int(w["min_first_seen_ts"]) + e > bound):
            out.append(f"cohort {idx}: window {wid} is not forward-only for max(T)={t_max} "
                       f"under its embargo")
    if len(wids) < int(cfg.min_windows):
        out.append(f"cohort {idx}: {len(wids)} windows < min_windows {cfg.min_windows}")
    clusters = [windows[w]["source"] for w in wids if w in windows]
    if len(set(clusters)) < int(cfg.min_clusters):
        out.append(f"cohort {idx}: {len(set(clusters))} clusters < min_clusters {cfg.min_clusters}")
    if out:
        return out
    # W5c change 3 (RV5): with a miner holding KING_D, the report's house is
    # a second bar. Whether it applies is re-derived, never read from the
    # house keys, so an omitted judgement cannot hide the bar. The house is
    # never its own second bar (W5f).
    bars = _bars(kd, hd, members)
    if len(bars) == 1:
        if "house_digest" in cohort:
            return [f"cohort {idx}: house_digest where the house holds KING_D or is the "
                    f"challenger"]
    elif cohort.get("house_digest") != hd:
        return [f"cohort {idx}: house_digest {cohort.get('house_digest')!r} is not the "
                f"report's house {hd[:12]} (a miner holds KING_D)"]
    scores = {}
    for dg in [*bars, *members]:
        crps, mase = [], []
        for wid in wids:
            r = rows_by.get((idx, wid, dg))
            if r is None:
                return [f"cohort {idx}: no row for {dg[:12]} on {wid}"]
            c, m = float(r["crps"]), float(r["mase"])
            if not (math.isfinite(c) and math.isfinite(m) and c >= 0.0 and m >= 0.0):
                return [f"cohort {idx}: non-finite or negative row for {dg[:12]} on {wid}"]
            crps.append(c)
            mase.append(m)
        scores[dg] = (np.asarray(crps), np.asarray(mase))
    if pub is not None:
        lost = [dg for dg in [*bars, *members] if dg not in pub["scores"]]
        if lost:
            return [f"cohort {idx}: no public rows for {[d[:12] for d in lost]}"]
    # owner 2026-11-27: a band report's per-cell point gains (an optional
    # verdict extra) are re-derived from the rows too.
    cells = None
    if any("cells" in v for v in report.get("verdicts", []) if int(v["cohort"]) == idx):
        cells = [f"{cell_class(windows[w].get('freq'))}|{windows[w].get('band')}" for w in wids]
    judged = {b: _judge(report, cfg, scores, b, members, clusters, pub, cells) for b in bars}
    verdicts = {v["digest"]: v for v in report.get("verdicts", []) if int(v["cohort"]) == idx}
    if set(verdicts) != set(members):
        return [f"cohort {idx}: verdicts {sorted(verdicts)} do not cover members {members}"]
    for i, m in enumerate(members):
        v = verdicts[m]
        jd = judged[kd][i]
        lcb, gain, cleared = jd["lcb"], jd["gain"], jd["cleared"]
        if not (_close(v["lcb"], lcb) and _close(v["gain"], gain)):
            out.append(f"cohort {idx}: {m[:12]} lcb/gain {v['lcb']}/{v['gain']} != "
                       f"re-derived {lcb}/{gain}")
        # rev6.18 A8 (F4): the per-half, per-source and per-domain point gains.
        for name in ("halves", "sources", "domains"):
            if _gains_problem(v.get(name), jd[name]):
                out.append(f"cohort {idx}: {m[:12]} {name} are not the re-derived ones")
        if "cells" in v and _gains_problem(v["cells"], jd.get("cells") or {}):
            out.append(f"cohort {idx}: {m[:12]} cells are not the re-derived ones")
        if len(bars) == 1:
            if "house" in v:
                out.append(f"cohort {idx}: {m[:12]} carries a house judgement where the "
                           f"house holds KING_D or is the challenger")
        else:
            out += _house_problems(idx, m, v.get("house"), hd, judged[hd][i])
            cleared = bool(cleared and judged[hd][i]["cleared"])
        if bool(v["cleared"]) != cleared:
            out.append(f"cohort {idx}: {m[:12]} cleared={v['cleared']} != re-derived {cleared}")
        stage = cohort["stage"]
        why = _stage_problem(report, cfg, cohort, v)
        if why:
            out.append(f"cohort {idx}: {m[:12]} {why}")
            continue
        if v["stage"] != stage or v["king_digest"] != kd:
            out.append(f"cohort {idx}: {m[:12]} stage/king {v['stage']}/"
                       f"{str(v['king_digest'])[:12]} != cohort {stage}/{kd[:12]}")
            continue
        if cleared:
            confirms[m] = v
            continue
        want = "lost"
        if v["outcome"] != want:
            out.append(f"cohort {idx}: {m[:12]} outcome {v['outcome']} != re-derived {want}")
    return out


# ── the §1.3b gate (W5e), re-derived ────────────────────────────────────────
#
# The draw is W3b1's consensus function, re-implemented here from its spec
# (invariant 12: the audit never imports ``cascade.validator.lane_d*``): one
# suite from the boundary's block hash over ``gate_suites`` minus the era's
# sentinel, weighted by ``gate_weights`` (absent = 0), by its own tagged
# sha256 mapped onto the cumulative weights in exact rational arithmetic.

_DRAW_TAG = b"cascade|lane_d|gate_suite|v1|"
_DRAW_SPACE = 1 << 256
_HEX = frozenset("0123456789abcdef")
GATE_OUTCOMES = ("pass", "gate_regression", "checkpoint_fault", "bench_hold")
GATE_REFS = ("king_d", "house")
_GATE_METRICS = ("crps", "mase")
_GATE_KEYS = {"suite", "block", "block_hash", "sentinel", "eligible", "results"}
_RESULT_KEYS = {"digest", "outcome", "lcb", "blocked_by", "session"}
# RV7 B2: a held candidate's result also names its hold (optional key).
_HELD_KEYS = {"boundary", "report_sha256", "set_sha256", "lcb", "king_d"}
# W3b6b: the optional bound bench records of a gate result.
_ROWS_ROLES = {"candidate", "king_d", "house"}


def _gate_weights(cfg, suites: list[str]) -> dict[str, Fraction]:
    raw = cfg.gate_weights
    if raw is None:
        return {s: Fraction(1) for s in suites}
    pairs = list(raw.items()) if isinstance(raw, dict) else [tuple(p) for p in raw]
    return {str(s): Fraction(float(w)) for s, w in pairs if str(s) in suites}


def _gate_draw(cfg, block_hash, sentinel) -> tuple[str, list[str]] | str:
    """``(suite, eligible)`` W3b1 draws for ``block_hash`` over ``cfg``, or
    why the stated hash / sentinel cannot be drawn from."""
    if not isinstance(block_hash, str) or not block_hash.startswith("0x") \
            or len(block_hash) != 66 or not set(block_hash[2:]) <= _HEX:
        return f"gate block_hash {block_hash!r} is not 0x + 64 lowercase hex digits"
    if sentinel is not None and (not isinstance(sentinel, str) or not sentinel):
        return f"gate sentinel {sentinel!r} is neither null nor a suite name"
    suites = [str(s) for s in cfg.gate_suites]
    weights = _gate_weights(cfg, suites)
    eligible = [s for s in suites if s != sentinel and weights.get(s, Fraction(0)) > 0]
    if not eligible:
        return f"no eligible gate suite once the sentinel {sentinel!r} is removed"
    total = sum((weights[s] for s in eligible), Fraction(0))
    d = int.from_bytes(hashlib.sha256(_DRAW_TAG + block_hash[2:].encode("ascii")).digest(),
                       "big")
    point = Fraction(d, _DRAW_SPACE) * total
    acc = Fraction(0)
    for s in eligible:
        acc += weights[s]
        if point < acc:
            return s, eligible
    return "the gate draw fell past the cumulative total"


def _finite(x) -> bool:
    return (isinstance(x, (int, float)) and not isinstance(x, bool)
            and math.isfinite(float(x)))


def _result_problem(i: int, res, tau: float) -> str | None:
    """Why ``gate.results[i]`` disagrees with W3b2's ``paired_gate`` rule
    re-derived from its own LCBs, or ``None``."""
    if not isinstance(res, dict) or set(res) - {"held_from", "rows"} != _RESULT_KEYS:
        keys = sorted(res) if isinstance(res, dict) else type(res).__name__
        return f"gate result {i}: keys {keys}"
    if "rows" in res:
        # W3b6b: the bound bench records, three sha256 (verified against the published
        # bytes by check_gate_rows when bench_rows is given).
        rows = res["rows"]
        if not isinstance(rows, dict) or set(rows) != _ROWS_ROLES or not all(
                isinstance(v, str) and len(v) == 64 and set(v) <= _HEX for v in rows.values()):
            return f"gate result {i}: rows is not three sha256 digests"
    dg, outcome = str(res["digest"])[:12], res["outcome"]
    if outcome not in GATE_OUTCOMES:
        return f"gate result {i} ({dg}): outcome {outcome!r} not in {GATE_OUTCOMES}"
    if not isinstance(res["session"], str) or not res["session"]:
        return f"gate result {i} ({dg}): no bench session"
    blocked = res["blocked_by"]
    if not isinstance(blocked, list) or len(set(map(str, blocked))) != len(blocked):
        return f"gate result {i} ({dg}): blocked_by {blocked!r} is not a list of refs"
    lcb = res["lcb"]
    if outcome in ("checkpoint_fault", "bench_hold"):
        if lcb is not None or blocked:
            return f"gate result {i} ({dg}): {outcome} carries LCBs or blocked_by"
        return None
    if not isinstance(lcb, dict) or set(lcb) != set(GATE_REFS) or any(
            not isinstance(lcb[r], dict) or set(lcb[r]) != set(_GATE_METRICS)
            or not all(_finite(lcb[r][m]) for m in _GATE_METRICS) for r in GATE_REFS):
        return f"gate result {i} ({dg}): {outcome} without four finite LCBs"
    below = {r for r in GATE_REFS if any(float(lcb[r][m]) < -tau for m in _GATE_METRICS)}
    want = "gate_regression" if below else "pass"
    if outcome != want:
        return (f"gate result {i} ({dg}): outcome {outcome}; its LCBs re-derive {want} "
                f"(-tau_public={-tau})")
    if set(map(str, blocked)) != below:
        return (f"gate result {i} ({dg}): blocked_by {sorted(map(str, blocked))} != "
                f"re-derived {sorted(below)}")
    return None


def _gate_problems(report: dict, cfg, boundary: int) -> tuple[dict, list[str]]:
    """``({digest: outcome}, problems)`` for the signed ``gate`` record: the
    draw and every result's outcome re-derived from the config and its LCBs.
    No ``gate`` key gives ``({}, [])`` (the gate did not run)."""
    if "gate" not in report:
        return {}, []
    gate = report["gate"]
    if not isinstance(gate, dict):
        return {}, [f"gate is {type(gate).__name__}, not a record"]
    if set(gate) != _GATE_KEYS:
        return {}, [f"gate keys {sorted(gate)}"]
    block = gate["block"]
    if isinstance(block, bool) or not isinstance(block, int) or block != boundary:
        return {}, [f"gate block {block!r} is not the boundary {boundary}"]
    drawn = _gate_draw(cfg, gate["block_hash"], gate["sentinel"])
    if isinstance(drawn, str):
        return {}, [drawn]
    suite, eligible = drawn
    out = []
    if gate["eligible"] != eligible:
        out.append(f"gate eligible {gate['eligible']!r} != re-derived {eligible}")
    if gate["suite"] != suite:
        out.append(f"gate suite {gate['suite']!r} is not the draw {suite!r} for "
                   f"block_hash {gate['block_hash']} (sentinel {gate['sentinel']!r})")
    results = gate["results"]
    if not isinstance(results, list) or not results:
        return {}, [*out, "gate results are empty: the gate ran over no candidate"]
    outcomes: dict = {}
    tau = float(cfg.tau_public)
    for i, res in enumerate(results):
        why = _result_problem(i, res, tau)
        if why:
            out.append(why)
            continue
        if res["digest"] in outcomes:
            out.append(f"gate result {i}: digest {str(res['digest'])[:12]} listed twice")
        outcomes[res["digest"]] = res["outcome"]
    return outcomes, out


_MISSING = object()


def _held_from_problem(report: dict, cfg, boundary: int, hf) -> str | None:
    """RV7 B2 (a), single report: why a held candidate's ``held_from`` cannot
    name its hold, or ``None``. Exactly the five keys; the hold settled at an
    earlier boundary on a KING_D LCB that cleared ``d_margin``; its KING_D
    is still ``king_before`` (no D20 rule: a king change drops a hold).
    Whether that hold exists is chain mode's to show."""
    if hf is _MISSING:
        return "no held_from: nothing binds it to a cleared, held first verdict"
    if not isinstance(hf, dict) or set(hf) != _HELD_KEYS:
        keys = sorted(hf) if isinstance(hf, dict) else type(hf).__name__
        return f"held_from keys {keys}"
    b = hf["boundary"]
    if isinstance(b, bool) or not isinstance(b, int) or b >= boundary:
        return f"held_from boundary {b!r} is not before {boundary}"
    for k in ("report_sha256", "set_sha256", "king_d"):
        if not _is_hex64(hf[k]):
            return f"held_from {k} {hf[k]!r} is not 64 lowercase hex digits"
    if not (_finite(hf["lcb"]) and float(hf["lcb"]) >= float(cfg.d_margin)):
        return f"held_from lcb {hf['lcb']!r} did not clear d_margin {cfg.d_margin}"
    if hf["king_d"] != report["king_before"]["digest"]:
        return "held_from king_d is not king_before (a king change drops a hold)"
    return None


def _crown_problems(report: dict, cfg, boundary: int, confirms: dict, entries: dict
                    ) -> tuple[str | None, list[str]]:
    """``(re-derived crown, problems)``. ``confirms`` maps every verdict
    whose re-derived judgement clears (a first clear that did not fail A10:
    a crowning candidate) to that verdict. W5e: the gate decides each
    candidate (``pass`` crowns or stays ``cleared``, ``gate_regression`` /
    ``checkpoint_fault`` is ``lost``, ``bench_hold`` stays ``cleared``);
    without a gate record every candidate is held and nothing crowns; the
    crown is the highest-LCB passing first clear, or a held candidate
    re-gated ``pass`` (it has no verdict this settlement)."""
    outcomes, out = _gate_problems(report, cfg, boundary)
    if out:
        return None, out
    gated = "gate" in report
    verdicts = {v["digest"]: v for v in report.get("verdicts") or []}
    house = report["house"]

    def reveal_ts(dg: str) -> int:
        # W5f: the house challenger's T is the report's house record's.
        return int(house["reveal_ts"]) if dg == house["digest"] else int(entries[dg]["reveal_ts"])

    for dg in confirms:
        if gated and dg not in outcomes:
            out.append(f"cleared candidate {dg[:12]} has no gate result")
    held = []
    for dg in outcomes:
        if dg in confirms:
            continue
        if dg in verdicts:
            out.append(f"gate result for {str(dg)[:12]}, whose verdict is not a cleared "
                       f"candidate")
        elif dg not in entries and dg != house["digest"]:
            out.append(f"gate result for {str(dg)[:12]}, neither a verdict, a listed entry "
                       f"nor the house")
        else:
            held.append(dg)
    results = {r["digest"]: r for r in report["gate"]["results"]} if gated else {}
    for dg in confirms:
        if "held_from" in results.get(dg, {}):
            out.append(f"{dg[:12]}: held_from on a result judged this settlement")
    for dg in held:
        why = _held_from_problem(report, cfg, boundary, results[dg].get("held_from", _MISSING))
        if why:
            out.append(f"held result {str(dg)[:12]}: {why}")
    if out:
        return None, out
    passing = sorted((v for dg, v in confirms.items() if outcomes.get(dg) == "pass"),
                     key=lambda v: (-float(v["lcb"]), reveal_ts(v["digest"]), v["digest"]))
    # A held candidate's clear (its LCB) is not in this report, so when one
    # passes the crown is the best passing first clear or that candidate.
    allowed = [v["digest"] for v in passing[:1]] + [dg for dg in held if outcomes[dg] == "pass"]
    stated = report.get("crowned")
    if stated is None and house["digest"] in allowed and report["king_after"].get("house") \
            and report["king_after"]["digest"] == house["digest"]:
        # W5f: a house retake names no miner crown (``crowned`` is null).
        crown = house["digest"]
    else:
        crown = stated if stated in allowed else (allowed[0] if allowed else None)
    for dg, v in confirms.items():
        o = outcomes.get(dg)
        if o in (None, "bench_hold"):
            want = "cleared"
        elif o in ("gate_regression", "checkpoint_fault"):
            want = "lost"
        else:
            want = "crowned" if dg == crown else "cleared"
        if v["outcome"] != want:
            out.append(f"{dg[:12]}: outcome {v['outcome']} != re-derived {want} "
                       f"(gate {o or 'absent'})")
    return crown, out


# ── chain mode (RV7 B2): the provenance shown by earlier signed reports ──────


def _verified_priors(prior_reports, signer_hotkey: str) -> list[tuple[int, str, dict]]:
    """``(boundary, body digest, report)`` for each prior report whose
    signature verifies under ``signer_hotkey``; anything else is not
    evidence. Raises ``SignatureVerifierUnavailable`` like :func:`_signature`."""
    out = []
    for p in prior_reports:
        if not isinstance(p, dict) or _signature(p, signer_hotkey):
            continue
        b = p.get("boundary")
        if isinstance(b, bool) or not isinstance(b, int):
            continue
        try:
            dg = _body_digest(p)
        except (TypeError, ValueError):
            continue
        out.append((b, dg, p))
    return out


def _hold_problem(priors, res: dict) -> str | None:
    """Why no verified earlier report shows ``res["held_from"]``: the report
    at that boundary with that body digest, where the digest's first verdict
    cleared (outcome ``cleared``) with that LCB, KING_D and set, and its gate
    record is absent or holds it (``bench_hold``)."""
    hf, dg = res["held_from"], res["digest"]
    p = next((p for b, d, p in priors
              if b == hf["boundary"] and d == hf["report_sha256"]), None)
    if p is None:
        return (f"{str(dg)[:12]}: no verified report at boundary {hf['boundary']} with body "
                f"digest {hf['report_sha256'][:12]} (the hold is not in the chain)")
    for pv in p.get("verdicts") or []:
        if not isinstance(pv, dict) or pv.get("digest") != dg:
            continue
        cohorts = p.get("cohorts") or []
        ci = pv.get("cohort")
        c = cohorts[ci] if isinstance(ci, int) and 0 <= ci < len(cohorts) else None
        if pv.get("stage") == "first" and pv.get("cleared") is True \
                and pv.get("outcome") == "cleared" and pv.get("lcb") == hf["lcb"] \
                and pv.get("king_digest") == hf["king_d"] and isinstance(c, dict) \
                and c.get("stage") == "first" and c.get("set_sha256") == hf["set_sha256"]:
            break
    else:
        return f"{str(dg)[:12]}: held_from does not match a cleared, held first verdict"
    pg = p.get("gate")
    if pg is not None and not any(isinstance(r, dict) and r.get("digest") == dg
                                  and r.get("outcome") == "bench_hold"
                                  for r in (pg.get("results") if isinstance(pg, dict)
                                            else None) or []):
        return f"{str(dg)[:12]}: held_from's report gated it without a bench_hold"
    return None


def _chain_problems(report: dict, prior_reports, signer_hotkey: str,
                    entries: dict) -> str | None:
    """Chain mode: every ``held_from`` is shown by a verified earlier
    report, and the report continues the chain
    (:func:`_continuity_problem`), else why not."""
    priors = _verified_priors(list(prior_reports), signer_hotkey)
    why = _continuity_problem(report, priors, entries)
    if why:
        return why
    for res in (report.get("gate") or {}).get("results") or []:
        if "held_from" in res:
            why = _hold_problem(priors, res)
            if why:
                return why
    return None


def _sentinel_problem(report: dict, era_sentinel) -> str | None:
    """``gate.sentinel`` against the era's W-S1 record (``None``: unarmed)."""
    if era_sentinel is not None and (not isinstance(era_sentinel, dict)
                                     or not isinstance(era_sentinel.get("suite"), str)):
        return f"era_sentinel {era_sentinel!r} is neither None nor a W-S1 record"
    gate = report.get("gate")
    if not isinstance(gate, dict):
        return None
    want = None if era_sentinel is None else era_sentinel["suite"]
    if gate.get("sentinel") != want:
        return f"gate.sentinel {gate.get('sentinel')!r} is not the era's W-S1 suite {want!r}"
    return None


# ── W9: the judged set, the caps and the registration rules ─────────────────

OPEN_STATUSES = ("pending", "hold")
_CAP_SKIP = "coldkey_cap_settlement"
# An entry selected and then dropped (the floors, an unscorable king, a
# malformed forecast) counts against the caps like a judged one, as in the
# producer's selection.
_SELECTED_SKIPS = ("pending_floor", "king_unscored", "checkpoint_fault")
# The signed inputs of an entry record: fixed once registered.
_INPUT_KEYS = ("hotkey", "coldkey", "context", "ready_block", "reveal_block", "reveal_ts")


def _int_value(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _registration_problem(cfg, dg: str, e: dict) -> str | None:
    """The registration rules a signed entry record shows, or ``None``."""
    ck = e.get("coldkey")
    if not isinstance(ck, str) or not ck:
        return f"{dg[:12]}: coldkey {ck!r} is unresolved (coldkey_unresolved), never selected"
    ctx = e.get("context")
    if not _int_value(ctx) or ctx not in [int(c) for c in cfg.contexts]:
        return f"{dg[:12]}: context {ctx!r} is not armed (context_not_armed)"
    ready, reveal = e.get("ready_block"), e.get("reveal_block")
    if not (_int_value(ready) and _int_value(reveal)):
        return f"{dg[:12]}: ready_block / reveal_block {ready!r} / {reveal!r} are not blocks"
    if reveal - ready > int(cfg.ready_ttl_blocks):
        return (f"{dg[:12]}: revealed {reveal - ready} blocks after ready > ready_ttl_blocks "
                f"{int(cfg.ready_ttl_blocks)} (ready_expired)")
    if not _int_value(e.get("reveal_ts")):
        return f"{dg[:12]}: reveal_ts {e.get('reveal_ts')!r} is not a unix time"
    return None


def _judged_set_problems(report: dict, cfg, entries: dict) -> list[str]:
    """README "Judged set" rules 1-5: ``judged`` is the verdicts, every skip
    is a listed entry's typed reason, no open entry is silently omitted, and
    the caps re-derived FIFO by ``(reveal_ts, digest)`` over the selection
    candidates name exactly the ``coldkey_cap_settlement`` skips."""
    verdicts = list(report.get("verdicts") or [])
    vdigests = [v["digest"] for v in verdicts]
    judged = report.get("judged")
    if not isinstance(judged, list) or judged != vdigests:
        return [f"judged {judged!r} is not the verdicts' digests {vdigests}"]
    if len(set(judged)) != len(judged):
        return ["judged lists a digest twice"]
    members = [m for c in report.get("cohorts") or [] for m in c["members"]]
    if sorted(members) != sorted(judged):
        return [f"the verdicts {sorted(judged)} are not exactly the cohort members "
                f"{sorted(members)}"]
    judged_set = set(judged)
    house = report["house"]["digest"]
    skipped = report.get("skipped")
    if not isinstance(skipped, list):
        return [f"skipped is {type(skipped).__name__}, not a list"]
    skip_of: dict[str, str] = {}
    for i, s in enumerate(skipped):
        if not isinstance(s, dict) or set(s) != {"digest", "reason"}:
            return [f"skipped[{i}] is not a {{digest, reason}} record"]
        dg = s["digest"]
        if dg not in entries:
            return [f"skipped {str(dg)[:12]} is not a listed entry"]
        if dg in skip_of:
            return [f"skipped {str(dg)[:12]} appears twice"]
        if dg in judged_set and not (dg == house and s["reason"] == "duplicate_digest"):
            # W5f: a miner copy of the house is refused at dedup while the
            # house itself (same digest, not an entry) is judged.
            return [f"{str(dg)[:12]} is both judged and skipped"]
        if entries[dg].get("reason") != s["reason"]:
            return [f"skipped {str(dg)[:12]} reason {s['reason']!r} != its entry's reason "
                    f"{entries[dg].get('reason')!r}"]
        skip_of[dg] = s["reason"]
    gated = {r["digest"] for r in ((report.get("gate") or {}).get("results") or [])
             if isinstance(r, dict) and "digest" in r}
    out = []
    for dg in sorted(entries):
        if entries[dg].get("status") in OPEN_STATUSES and dg not in judged_set \
                and dg not in skip_of and dg not in gated:
            out.append(f"open entry {dg[:12]} ({entries[dg].get('status')}) is neither judged, "
                       f"skipped nor gated: silently omitted")
    if out:
        return out
    held = gated - judged_set
    # W5f: the house challenger is not a listed entry and is never selected
    # under the caps (it has no coldkey); only miner entries are candidates.
    cands = [dg for dg in judged if dg not in held and dg != house]
    cands += [dg for dg, why in skip_of.items()
              if why in (_CAP_SKIP, *_SELECTED_SKIPS) and dg not in held]
    for dg in cands:
        why = _registration_problem(cfg, dg, entries[dg])
        if why:
            out.append(why)
    if out:
        return out
    cap_all = int(cfg.max_entries_per_settlement)
    cap_cold = int(cfg.max_judged_per_coldkey_per_settlement)
    n, per_cold = 0, {}
    for dg in sorted(cands, key=lambda d: (int(entries[d]["reveal_ts"]), d)):
        ck = entries[dg]["coldkey"]
        over = n >= cap_all or per_cold.get(ck, 0) >= cap_cold
        capped = skip_of.get(dg) == _CAP_SKIP
        if over and not capped:
            out.append(f"{dg[:12]} is over the caps (FIFO by T: {n} selected, {per_cold.get(ck, 0)} "
                       f"on its coldkey) but not skipped {_CAP_SKIP}")
        elif capped and not over:
            out.append(f"{dg[:12]} is skipped {_CAP_SKIP} but its coldkey and the settlement "
                       f"had room (FIFO by T)")
        if not over:
            n += 1
            per_cold[ck] = per_cold.get(ck, 0) + 1
    return out


def _clock_problems(report: dict, cfg, windows: dict) -> list[str]:
    """README rules 6-7: each judged window's mirror lag is within the limit
    (null = unmeasured), and a cohort judged against ``king_before`` or the
    house states that record's T."""
    out = []
    lim = float(cfg.max_mirror_lag_hours)
    named = [report["king_before"], report["house"]]
    seen_ids = signed_seen_ids(report, cfg)
    for c in report.get("cohorts") or []:
        idx = c["index"]
        for wid in c["window_ids"]:
            lag = windows[wid].get("mirror_lag_hours")
            if (int(idx), wid) in seen_ids:                   # the limit is an unseen rule
                if lag is not None and not _finite(lag):
                    out.append(f"cohort {idx}: window {wid} mirror_lag_hours {lag!r}")
                continue
            if lag is not None and not (_finite(lag) and float(lag) <= lim):
                out.append(f"cohort {idx}: window {wid} mirror_lag_hours {lag!r} > "
                           f"max_mirror_lag_hours {lim}")
        for rec in named:
            if c["king_digest"] == rec["digest"] and c["king_reveal_ts"] != rec["reveal_ts"]:
                out.append(f"cohort {idx}: king_reveal_ts {c['king_reveal_ts']!r} is not the "
                           f"named king {str(rec['digest'])[:12]}'s reveal_ts {rec['reveal_ts']!r}")
    return out


CONFIRMATION_STAGE_PRESENT = "confirmation_stage_present"
_DRAW_SEED_TAG = "lane_d_windows"
_FREQ_CLASS = {"D": "daily", "W": "weekly", "M": "monthly", "ME": "monthly", "MS": "monthly",
               "Q": "quarterly", "QE": "quarterly", "QS": "quarterly",
               "A": "yearly", "Y": "yearly", "YE": "yearly"}


def _confirmation_problem(report: dict) -> str | None:
    """rev6.11 (b): there is no confirmation stage; a report carrying one (a
    cohort or verdict stage other than ``first``, a verdict ``confirmation``
    block, an entry ``confirm_pending``) is refused."""
    for key in ("cohorts", "verdicts"):
        for i, x in enumerate(report.get(key) or []):
            if isinstance(x, dict) and (("stage" in x and x["stage"] != "first")
                                        or (key == "verdicts" and "confirmation" in x)):
                return f"{CONFIRMATION_STAGE_PRESENT}: {key}[{i}] carries a confirmation stage"
    for i, e in enumerate(report.get("entries") or []):
        if isinstance(e, dict) and "confirm_pending" in (e.get("status"), e.get("reason")):
            return f"{CONFIRMATION_STAGE_PRESENT}: entries[{i}] is confirm_pending"
    return None


def _geomean_of(rows: list) -> float | None:
    if not rows:
        return None
    lc = sum(math.log(max(float(r["crps"]), 1e-12)) for r in rows) / len(rows)
    lm = sum(math.log(max(float(r["mase"]), 1e-9)) for r in rows) / len(rows)
    return math.sqrt(math.exp(lc) * math.exp(lm))


def _embargo_problems(report: dict, cfg, windows: dict, rows_by: dict) -> list[str]:
    """rev6.10 (a) / rev6.12 (a)/(b) / W5j, re-derived: each judged window's
    embargo record and class at its cohort's bound, each cohort's fresh /
    embargo split and the minimum fresh share, each verdict's sub-scores
    from the rows, the settlement budget (the draw record: :func:`_draw_problems`)."""
    out: list[str] = []
    cap, h = float(cfg.embargo_hours), int(cfg.horizon)
    margin = 3600.0 * float(cfg.forward_margin_hours)
    seen_ids = signed_seen_ids(report, cfg)
    seen_any = {x for _, x in seen_ids}
    for wid, w in windows.items():
        e = w.get("embargo_hours")
        if not _finite(e) or isinstance(e, bool) or float(e) < 0 or float(e) > cap:
            out.append(f"window {wid}: embargo_hours {e!r} is not in [0, {cap}]")
            continue
        e = float(e)
        if wid in seen_any and w.get("embargo_window") is not False:
            out.append(f"window {wid}: a seen window with embargo_window "
                       f"{w.get('embargo_window')!r}")
        if w.get("rule") != ("embargo" if e > 0 else "embargo0"):
            out.append(f"window {wid}: rule {w.get('rule')!r} for e = {e}")
        if not isinstance(w.get("min_release_ts"), int) or isinstance(w.get("min_release_ts"), bool):
            out.append(f"window {wid}: min_release_ts {w.get('min_release_ts')!r} is not a timestamp")
        freq = w.get("freq")
        # owner 2026-11-27: a band window's h is its band horizon under the
        # config's rule; a window without a band is at the fixed horizon.
        hw = h
        if "band" in w:
            hw = (bands_for(freq, cfg.horizon_bands, max_horizon=int(cfg.max_horizon)).get(
                w["band"]) if bands_on(cfg) else None)
        if w.get("timeframe") != freq or w.get("freq_class") != _FREQ_CLASS.get(freq, "subdaily") \
                or w.get("kind") != "forward" or w.get("bin") != "forward" or w.get("h") != hw \
                or wid.rsplit(":", 2)[1:] != [str(w.get("origin")), f"h{hw}"]:
            out.append(f"window {wid}: the draw cell (timeframe/freq_class/kind/bin/h/origin) "
                       f"does not match the window")
    share = float(cfg.min_fresh_window_share)
    judged: set[str] = set()
    for c in report.get("cohorts") or []:
        idx, wids = c["index"], [x for x in c["window_ids"] if x in windows]
        judged.update(wids)
        bound = float(int(c["t_max"])) + margin
        n_emb = n_seen = 0
        flag = {}
        for wid in wids:
            w = windows[wid]
            if (int(idx), wid) in seen_ids:
                # owner 2026-11-30: seen by its signed clocks; signed as not
                # an embargo window and counted with the fresh ones (the
                # released report format)
                flag[wid] = False
                n_seen += 1
                continue
            fresh = int(w["min_target_ts"]) > bound and int(w["min_first_seen_ts"]) > bound
            flag[wid] = not fresh
            if w.get("embargo_window") is fresh:
                out.append(f"cohort {idx}: window {wid} embargo_window "
                           f"{w.get('embargo_window')!r}; re-derived {not fresh}")
            n_emb += 0 if fresh else 1
        n_un = len(wids) - n_seen
        if c.get("embargo_windows") != n_emb or c.get("fresh_windows") != len(wids) - n_emb:
            out.append(f"cohort {idx}: fresh/embargo {c.get('fresh_windows')!r}/"
                       f"{c.get('embargo_windows')!r}; re-derived {len(wids) - n_emb}/{n_emb}")
        if wids and (len(wids) - n_emb) < share * len(wids):
            out.append(f"cohort {idx}: fresh_share_short: {len(wids) - n_emb} fresh of "
                       f"{len(wids)} < {share}")
        unseen_share = float(getattr(cfg, "min_unseen_window_share", 1.0))
        if n_seen and n_un < unseen_share * len(wids):
            out.append(f"cohort {idx}: unseen_share_short: {n_un} unseen of "
                       f"{len(wids)} < {unseen_share}")
        for v in report.get("verdicts") or []:
            if int(v["cohort"]) != int(idx):
                continue
            for name, emb in (("fresh", False), ("embargo", True)):
                rs = [rows_by[(int(idx), x, v["digest"])] for x in wids
                      if flag[x] is emb and (int(idx), x, v["digest"]) in rows_by]
                st = v.get(name)
                want = _geomean_of(rs)
                if not isinstance(st, dict) or st.get("n") != len(rs) or (
                        (want is None) is not (st.get("geomean") is None)) or (
                        want is not None and not math.isclose(float(st["geomean"]), want,
                                                              rel_tol=1e-9)):
                    out.append(f"verdict {str(v['digest'])[:12]}: {name} sub-score is not its "
                               f"rows'")
    if len(judged) > int(cfg.max_windows_per_settlement):
        out.append(f"{len(judged)} judged windows > max_windows_per_settlement "
                   f"{cfg.max_windows_per_settlement}")
    return out


def _draw_problems(report: dict, cfg, windows: dict) -> list[str]:
    """W5j: the draw record is bound to its block hash (the gate's, when the
    gate ran), the budget and the cohorts; per cell the quota is the cohort's
    judged windows of that cell, at most its capacity."""
    cohorts = report.get("cohorts") or []
    gate = report.get("gate")
    if "draw" not in report:
        return ["a gated settlement with judged cohorts has no draw record"] \
            if cohorts and isinstance(gate, dict) else []
    d = report["draw"]
    out = []
    if not isinstance(d, dict) or not cohorts:
        return ["draw record without a drawn cohort"]
    bh = d.get("boundary_block_hash")
    if isinstance(gate, dict) and gate.get("block_hash") != bh:
        out.append(f"draw boundary_block_hash {bh!r} is not the gate's block hash")
    if d.get("seed") != f"{bh}:{_DRAW_SEED_TAG}":
        out.append(f"draw seed {d.get('seed')!r} is not <boundary_block_hash>:{_DRAW_SEED_TAG}")
    if d.get("max_windows_per_settlement") != int(cfg.max_windows_per_settlement):
        out.append("draw max_windows_per_settlement is not the config's")
    dcs = d.get("cohorts")
    if not isinstance(dcs, list) or len(dcs) != len(cohorts):
        return out + ["draw cohorts do not match the report's cohorts"]
    for dc, c in zip(dcs, cohorts, strict=True):
        if not isinstance(dc, dict) or dc.get("index") != c["index"]:
            out.append(f"draw cohort {c['index']}: index mismatch")
            continue
        count: dict[str, int] = {}
        for x in c["window_ids"]:
            w = windows.get(x)
            if w is not None:
                k = f"{w.get('timeframe')}|{w.get('bin')}"
                count[k] = count.get(k, 0) + 1
        quota, capacity = dc.get("quota") or {}, dc.get("capacity") or {}
        for k in sorted(set(quota) | set(count) | set(capacity)):
            if quota.get(k, 0) != count.get(k, 0) or quota.get(k, 0) > capacity.get(k, 0):
                out.append(f"draw cohort {c['index']}: quota {k} {quota.get(k)!r} is not its "
                           f"{count.get(k, 0)} judged windows (capacity {capacity.get(k)!r})")
        if "cells" in c:
            # A cohort's ``cells`` (a report signed before 2026-11-30, when
            # the live cells were cut to equal counts) are its judged windows
            # per (frequency class, band) cell. Since then the cells keep what
            # they drew and a cohort carries no ``cells``; one that does is
            # still bound to its judged set.
            got: dict[str, int] = {}
            for x in c["window_ids"]:
                w = windows.get(x)
                if w is not None:
                    k = f"{cell_class(w.get('freq'))}|{w.get('band')}"
                    got[k] = got.get(k, 0) + 1
            if got != c["cells"]:
                out.append(f"cohort {c['index']}: cells {c['cells']!r} are not its judged "
                           f"windows per cell (re-derived {got!r})")
    return out


def _judging_start_problems(report: dict, cfg) -> list[str]:
    """rev6.14 (a), re-derived: every cohort was frozen at a boundary stamped
    at or after its judging start t_max + 3600 * eval_delay_hours (the signed
    ``boundary_ts``); a ``before_eval_delay`` skip names an entry whose
    start max(T_E, T_K) + delay is after it; ``boundary_ts_missing`` only
    without it."""
    out = []
    delay = 3600.0 * float(cfg.eval_delay_hours)
    bts = report.get("boundary_ts")
    if "boundary_ts" in report and (isinstance(bts, bool) or not isinstance(bts, int)):
        return [f"boundary_ts {bts!r} is not a timestamp"]
    for c in report.get("cohorts") or []:
        if bts is None:
            out.append(f"cohort {c['index']}: frozen without the boundary timestamp")
        elif bts < int(c["t_max"]) + delay:
            out.append(f"cohort {c['index']}: frozen_before_eval_delay: boundary_ts {bts} < "
                       f"t_max {c['t_max']} + {cfg.eval_delay_hours} h")
    reveal = {e["digest"]: int(e["reveal_ts"]) for e in report.get("entries") or []}
    kt = int(report["king_before"]["reveal_ts"])
    for sk in report.get("skipped") or []:
        if sk.get("reason") == "boundary_ts_missing" and bts is not None:
            out.append(f"{str(sk.get('digest'))[:12]}: boundary_ts_missing with a boundary_ts")
        elif sk.get("reason") == "before_eval_delay":
            t = reveal.get(sk.get("digest"))
            if bts is None or t is None or bts >= max(t, kt) + delay:
                out.append(f"{str(sk.get('digest'))[:12]}: before_eval_delay after its judging "
                           f"start")
    return out


def _row_order_problem(report: dict, rows: list) -> str | None:
    """README rule 8: the rows in the canonical order (cohorts by index, each
    cohort's ``window_ids`` in order, per window ``[king, house?, *members]``)."""
    want = []
    for c in sorted(report.get("cohorts") or [], key=lambda c: int(c["index"])):
        models = [c["king_digest"], *([c["house_digest"]] if "house_digest" in c else []),
                  *c["members"]]
        want += [(int(c["index"]), str(w), str(m)) for w in c["window_ids"] for m in models]
    got = [(int(r["cohort"]), str(r["window_id"]), str(r["digest"])) for r in rows]
    if got != want:
        at = next((i for i, (g, w) in enumerate(zip(got, want, strict=False)) if g != w),
                  min(len(got), len(want)))
        return f"rows are not in the canonical order (first difference at row {at})"
    return None


def _continuity_problem(report: dict, priors, entries: dict) -> str | None:
    """README chain rules 9-11 over the verified prior reports below this
    boundary: KING_D continues from the latest one (or, after a house holder,
    from this report's refreshed house), a house digest keeps its record,
    and an entry's recorded inputs never change."""
    boundary = int(report["boundary"])
    earlier = [(b, p) for b, _dg, p in priors if b < boundary]
    if not earlier:
        return None
    latest = max(b for b, _ in earlier)
    kb, house = report["king_before"], report["house"]
    for b, p in earlier:
        if b != latest:
            continue
        ka = p.get("king_after")
        if kb == ka:
            continue
        if isinstance(ka, dict) and ka.get("house") is True and kb == house:
            continue
        return (f"king_before {str(kb.get('digest'))[:12]} is not where the report at {b} "
                f"left KING_D ({str((ka or {}).get('digest'))[:12]})")
    # rev6.23: KING_D's tenure continues from the latest earlier report.
    want_t = next_tenure(next(p for b, p in earlier if b == latest))
    got_t = (report.get("crown_bar") or {}).get("tenure")
    if want_t is not None and got_t != want_t:
        return (f"crown_bar.tenure {got_t!r} does not continue the report at {latest} "
                f"(want {want_t})")
    for b, p in sorted(earlier, key=lambda x: x[0]):
        ph = p.get("house")
        if isinstance(ph, dict) and ph.get("digest") == house["digest"] and ph != house:
            return (f"the house {str(house['digest'])[:12]} differs from its record in the "
                    f"report at {b}")
        for e in p.get("entries") or []:
            if not isinstance(e, dict) or e.get("digest") not in entries:
                continue
            mine = entries[e["digest"]]
            for k in _INPUT_KEYS:
                if e.get(k) != mine.get(k):
                    return (f"{str(e['digest'])[:12]}: {k} {mine.get(k)!r} differs from the "
                            f"report at {b} ({e.get(k)!r})")
    return None


# ── W9 (rev6.1): window eligibility from the judged snapshot itself ─────────
#
# §1.3 re-implemented from W5a's README (invariant 12: never through
# ``cascade.validator.lane_d_forward``), with its labels and precedence.

_SNAPSHOT_FILES = ("metadata.json", "hist.npz", "tgt.npz")


def _feed_key(series: dict):
    return series.get("feed") or series.get("source")


def _feed_embargo(feed: dict, cfg) -> float | None:
    """rev6.10 (a): the effective embargo of a listed feed, ``min(its pinned
    embargo_hours, [lane_d] embargo_hours)``; None (fail closed) when the
    value is absent, not a number (a bool is not one), negative or not
    finite."""
    v = feed.get("embargo_hours")
    if isinstance(v, bool) or not _finite(v) or float(v) < 0:
        return None
    return min(float(v), float(cfg.embargo_hours))


# owner 2026-11-30: the rules a SEEN window may fail (it is not provably
# unseen); a missing clock, an unlisted feed or a forecast product never is.
SEEN_REFUSALS = frozenset({"over_lag", "before_margin", "publish_ahead", "late_mirror",
                           "absent_from_s0", "backfill"})


def window_refusal(series: dict, feeds: dict, bound: float, cfg) -> str | None:
    """The first failing §1.3 rule's label for one ``pool_d/1`` series
    record at ``bound`` (``t_max + 3600 * forward_margin_hours``), or
    ``None`` when the window is eligible. Missing metadata fails closed: an
    unlisted feed (or no ``feeds`` block) is ``unlisted_feed``; an absent,
    ``null``, empty or malformed ``frontier`` is ``absent_from_s0``. A band
    candidate's record carries its ``h`` (owner 2026-11-27)."""
    h = int(series.get("h") or cfg.horizon)
    ts, seen, end = series.get("target_ts"), series.get("first_seen_ts"), series.get("end_ts")
    if not (isinstance(ts, list) and isinstance(seen, list) and h > 0
            and len(ts) == h and len(seen) == h
            and all(_finite(t) for t in ts) and all(_finite(t) for t in seen)
            and _finite(end) and float(end) == float(ts[-1])):
        return "missing_clock"
    key = _feed_key(series)
    feed = feeds.get(key) if isinstance(feeds, dict) and isinstance(key, str) else None
    if not isinstance(feed, dict):
        return "unlisted_feed"
    # rev6.10 (a) / rev6.12 (a), every cadence: e = min(the snapshot's pinned
    # feed embargo_hours, [lane_d] embargo_hours); the clock, S0 and backfill
    # rules are judged at the feed bound b - e. A listed feed without a valid
    # embargo fails closed (W5a row).
    e = _feed_embargo(feed, cfg)
    if e is None:
        return "unlisted_feed"
    bound = float(bound) - 3600.0 * e
    if bool(feed.get("forecast_product", False)):
        return "forecast_product"
    lag = feed.get("mirror_lag_hours")
    if lag is not None and not (_finite(lag) and float(lag) <= float(cfg.max_mirror_lag_hours)):
        return "over_lag"
    data_ok = min(float(t) for t in ts) > bound
    seen_ok = min(float(t) for t in seen) > bound
    if not data_ok and not seen_ok:
        return "before_margin"
    if not seen_ok:
        return "publish_ahead"
    if not data_ok:
        return "late_mirror"
    frontier = series.get("frontier")
    after = []
    for rec in frontier if isinstance(frontier, list) else ():
        if not (isinstance(rec, (list, tuple)) and len(rec) == 2
                and _finite(rec[0]) and _finite(rec[1])):
            return "absent_from_s0"
        if float(rec[0]) > bound:
            after.append((float(rec[0]), float(rec[1])))
    if not after:
        return "absent_from_s0"
    if min(float(t) for t in ts) <= min(after)[1]:
        return "backfill"
    return None


# rev6.18 A4 (F2): the multichannel window's channel pick, re-stated from the
# spec (plan rev6.18 A4; tests/accept/w9/README.md "Multichannel windows"),
# never imported from the producer (invariant 12).
CHANNEL_SEED_TAG = "lane_d_channels"
CHANNEL_FIELDS = ("series_id", "n_channels_raw", "empty_channels", "n_channels", "channels",
                  "channels_sha256")


def channel_pick(block_hash, series_id: str, candidates, max_channels: int) -> list[int]:
    """The scored channels: every candidate when at most ``max_channels``;
    else the ``max_channels`` with the smallest ``sha256(seed ‖ ":" ‖ c)``,
    ``seed = sha256(block_hash ‖ series_id ‖ "lane_d_channels")``, ascending;
    ``[]`` for an over-cap set without a block hash."""
    cand = sorted({int(c) for c in candidates})
    if len(cand) <= int(max_channels):
        return cand
    if block_hash is None:
        return []
    seed = hashlib.sha256(f"{block_hash}{series_id}{CHANNEL_SEED_TAG}".encode()).hexdigest()
    ranked = sorted(cand, key=lambda c: hashlib.sha256(f"{seed}:{c}".encode()).hexdigest())
    return sorted(ranked[:int(max_channels)])


def _channel_problems(report: dict, windows: dict, max_channels) -> list[str]:
    """F2: every judged multichannel window's recorded pick is the one the
    rule gives for its raw channel count, its dropped channels, the
    settlement's block hash (the draw's) and ``[generator] max_channels``."""
    draw = report.get("draw")
    bh = draw.get("boundary_block_hash") if isinstance(draw, dict) else None
    out = []
    for c in report.get("cohorts") or []:
        for wid in c["window_ids"]:
            w = windows.get(wid)
            if w is None or not any(k in w for k in CHANNEL_FIELDS):
                continue
            if any(k not in w for k in CHANNEL_FIELDS):
                out.append(f"window {wid}: a multichannel window lacks a channel field")
                continue
            if max_channels is None:
                out.append(f"window {wid}: multichannel, but no [generator] max_channels to "
                           f"re-derive its pick")
                continue
            raw, empty = int(w["n_channels_raw"]), {int(x) for x in w["empty_channels"]}
            want = channel_pick(bh, str(w["series_id"]),
                                [i for i in range(raw) if i not in empty], int(max_channels))
            if not want:
                out.append(f"window {wid}: no channel can be scored, yet it was judged")
                continue
            body = json.dumps(want, separators=(",", ":")).encode()
            if ([int(x) for x in w["channels"]] != want or int(w["n_channels"]) != len(want)
                    or w["channels_sha256"] != hashlib.sha256(body).hexdigest()):
                out.append(f"window {wid}: channels {w['channels']!r} are not the re-derived "
                           f"pick {want!r}")
    return out


def _snapshot_channels_problem(z, s: dict, w: dict) -> str | None:
    """F2 with the snapshot (z its open hist.npz): the window's
    multichannel record matches the stored series (its id and channel
    count), every scored channel holds a finite value, and a window recorded
    univariate is not a C ≥ 2 series."""
    sid = str(s["series_id"])
    try:
        if s.get("channel_series"):
            # owner 2026-12-12 ([lane_d] live_multichannel): a live panel's
            # (C, L) history is its channels' common span, right-aligned
            hist = stack_right([np.asarray(z[x], dtype=np.float64)
                                for x in s["channel_series"]])
        else:
            hist = np.asarray(z[sid], dtype=np.float64)
    except (OSError, KeyError, ValueError) as e:
        return f"window {w['window_id']}: history unreadable ({type(e).__name__})"
    multi = hist.ndim == 2 and hist.shape[0] > 1
    if not any(k in w for k in CHANNEL_FIELDS):
        return (f"window {w['window_id']}: a {hist.shape[0]}-channel series recorded as "
                f"univariate") if multi else None
    if not multi or w.get("series_id") != sid or int(w["n_channels_raw"]) != hist.shape[0]:
        return (f"window {w['window_id']}: channel record (series {w.get('series_id')!r}, "
                f"{w.get('n_channels_raw')!r} channels) is not the snapshot's {sid!r} "
                f"{tuple(hist.shape)}")
    chans = [int(x) for x in w.get("channels") or []]
    if any(not 0 <= x < hist.shape[0] or not np.isfinite(hist[x]).any() for x in chans):
        return f"window {w['window_id']}: a scored channel is empty in the snapshot"
    return None


def _snapshot_windows_channels(d: Path, judged: list, by_id: dict) -> str | None:
    """:func:`_snapshot_channels_problem` over one snapshot's judged windows
    (its ``hist.npz`` opened once)."""
    try:
        with np.load(d / "hist.npz") as z:
            for w, _bound in judged:
                s = by_id.get(w["window_id"])
                if s is None:
                    continue
                why = _snapshot_channels_problem(z, s, w)
                if why is not None:
                    return why
    except (OSError, ValueError) as e:
        return f"snapshot {d.name}: hist.npz unreadable ({type(e).__name__})"
    return None


def _snapshot_digest(d: Path) -> str:
    parts = "".join(hashlib.sha256((d / n).read_bytes()).hexdigest() for n in _SNAPSHOT_FILES)
    return hashlib.sha256(parts.encode()).hexdigest()


def _band_records(d: Path, meta: dict, cfg) -> dict:
    """Owner 2026-11-27: ``{window_id: series record}`` of a snapshot's band
    candidates, each record the series' with its slice of the region clocks
    (``clk.npz``, its sha256 bound in metadata; a pre-band snapshot's region
    is its stored target) and its ``h``."""
    rec = meta.get("clocks")
    clk = None
    if isinstance(rec, dict) and (d / str(rec.get("file"))).is_file():
        if hashlib.sha256((d / str(rec["file"])).read_bytes()).hexdigest() != rec.get("sha256"):
            return {}
        clk = np.load(d / str(rec["file"]))
    out = {}
    try:
        for s in meta.get("series") or []:
            sid = s.get("series_id")
            if not isinstance(sid, str):
                continue
            if clk is not None and sid in clk.files:
                c = clk[sid]
                ts, seen = [int(t) for t in c[0]], [int(t) for t in c[1]]
            else:
                ts, seen = list(s.get("target_ts") or []), list(s.get("first_seen_ts") or [])
            for _band, h, start in band_slots(ts, s.get("freq"), cfg.horizon_bands,
                                              slots=int(cfg.band_slots),
                                              max_horizon=int(cfg.max_horizon)):
                t, f = ts[start:start + h], seen[start:start + h]
                out[f"{sid}:{int(t[0])}:h{h}"] = {**s, "target_ts": t, "first_seen_ts": f,
                                                  "end_ts": t[-1], "h": h}
    finally:
        if clk is not None:
            clk.close()
    return out


def _panel_records(d: Path, meta: dict, cfg) -> dict:
    """Owner 2026-12-12 (``[lane_d] live_multichannel``): ``{window_id:
    panel record}`` of a snapshot's live panels judged as one ``(C, L)``
    window (:mod:`cascade.shared.lane_d_panels`): the fixed-horizon window
    and, under the band rule, each band candidate over the panel's merged
    region clocks. A panel whose clocks do not align has no record (the
    loader keeps it per channel)."""
    out: dict = {}
    series = [s for s in meta.get("series") or [] if isinstance(s, dict)]
    cands = panel_candidates(series)
    if not cands:
        return out
    h = int(cfg.horizon)
    rec = meta.get("clocks")
    clk = None
    if bands_on(cfg) and isinstance(rec, dict) and (d / str(rec.get("file"))).is_file():
        if hashlib.sha256((d / str(rec["file"])).read_bytes()).hexdigest() != rec.get("sha256"):
            return out
        clk = np.load(d / str(rec["file"]))
    try:
        for gid, members in cands:
            fronts = [m.get("frontier") if isinstance(m.get("frontier"), list) else None
                      for m in members]
            try:
                p = panel_record(gid, members, merge_frontier(fronts))
            except (TypeError, ValueError):
                continue
            if p["frontier"] is None:
                p["frontier"] = []
            out[f"{gid}:{int(p['target_ts'][0])}:h{h}"] = p
            if not bands_on(cfg):
                continue
            clocks = []
            for m in members:
                x = str(m["series_id"])
                if clk is not None and x in clk.files:
                    c = clk[x]
                    clocks.append((c[0], c[1]))
                else:
                    clocks.append((m.get("target_ts") or [], m.get("first_seen_ts") or []))
            merged = merge_clocks(clocks)
            if merged is None:
                continue
            ts, seen = [int(t) for t in merged[0]], [int(t) for t in merged[1]]
            for _band, hb, start in band_slots(ts, p.get("freq"), cfg.horizon_bands,
                                               slots=int(cfg.band_slots),
                                               max_horizon=int(cfg.max_horizon)):
                t, f = ts[start:start + hb], seen[start:start + hb]
                out[f"{gid}:{int(t[0])}:h{hb}"] = {**p, "target_ts": t, "first_seen_ts": f,
                                                   "end_ts": t[-1], "h": hb}
    finally:
        if clk is not None:
            clk.close()
    return out


def _snapshot_problem(report: dict, cfg, pool_dirs, windows: dict) -> str | None:
    """README rules 12-14 against the provided snapshot directories."""
    metas: dict[str, object] = {}
    dirs: dict[str, Path] = {}
    for d in pool_dirs:
        p = Path(d)
        try:
            dg = _snapshot_digest(p)
            meta = json.loads((p / "metadata.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        metas.setdefault(dg, meta)
        dirs.setdefault(dg, p)
    judged: dict[str, list] = {}
    margin = 3600.0 * float(cfg.forward_margin_hours)
    for c in report.get("cohorts") or []:
        bound = float(int(c["t_max"])) + margin
        for wid in c["window_ids"]:
            w = windows[wid]
            sha = w.get("snapshot_sha256")
            if sha not in metas:
                return (f"window {wid} names snapshot {str(sha)[:12]}, which no provided "
                        f"pool directory holds")
            judged.setdefault(sha, []).append((w, bound))
    h = int(cfg.horizon)
    for sha in sorted(judged):
        meta = metas[sha]
        series = meta.get("series") if isinstance(meta, dict) else None
        if not isinstance(series, list):
            return f"snapshot {sha[:12]} has no series list"
        feeds = meta.get("feeds")
        feeds = feeds if isinstance(feeds, dict) else {}
        by_id = {}
        for s in series:
            if not isinstance(s, dict):
                return f"snapshot {sha[:12]}: a series record is not an object"
            sid = s.get("series_id")
            if not isinstance(s.get("frontier"), list):
                return f"snapshot {sha[:12]}: series {sid!r} has no frontier list"
            if _feed_key(s) not in feeds:
                return f"snapshot {sha[:12]}: series {sid!r} feed {_feed_key(s)!r} is not in feeds"
            ts = s.get("target_ts")
            if isinstance(sid, str) and isinstance(ts, list) and ts and _finite(ts[0]):
                by_id[f"{sid}:{int(ts[0])}:h{h}"] = s
        if bands_on(cfg):
            by_id.update(_band_records(dirs[sha], meta, cfg))
        if getattr(cfg, "live_multichannel", False):
            by_id.update(_panel_records(dirs[sha], meta, cfg))
        why = _snapshot_windows_channels(dirs[sha], judged[sha], by_id)
        if why is not None:
            return why
        for w, bound in judged[sha]:
            wid = w["window_id"]
            s = by_id.get(wid)
            if s is None:
                return f"window {wid} is not a series of snapshot {sha[:12]}"
            why = window_refusal(s, feeds, bound, cfg)
            seen = seen_on(cfg) and signed_seen(
                w["min_target_ts"], w["min_first_seen_ts"], w["embargo_hours"],
                w.get("mirror_lag_hours"), bound, cfg.max_mirror_lag_hours)
            if seen and why not in SEEN_REFUSALS:
                return (f"window {wid} is signed as seen but its snapshot at bound {bound} "
                        f"says {why or 'unseen'}")
            if why is not None and not seen:
                return f"window {wid} is refused on its snapshot at bound {bound}: {why}"
            # rev6.10 (a): the snapshot's pinned e is at most the config's, a
            # publish-ahead series (a point seen before its data time) is
            # only protected at e = 0, and the window states that e.
            pinned = feeds[_feed_key(s)].get("embargo_hours")
            if float(pinned) > float(cfg.embargo_hours):
                return (f"window {wid}: its feed pins embargo_hours {pinned!r} above "
                        f"[lane_d] embargo_hours {cfg.embargo_hours}")
            e = _feed_embargo(feeds[_feed_key(s)], cfg)
            if not seen and e > 0.0 and any(float(t) > float(f) for t, f in zip(s["target_ts"],
                                                                  s["first_seen_ts"],
                                                                  strict=False)):
                return (f"window {wid}: a publish-ahead series (a point first seen before its "
                        f"data time) with a non-zero embargo {e}")
            if w.get("min_release_ts") != int(min(s["first_seen_ts"])) + int(round(3600.0 * e)):
                return (f"window {wid}: min_release_ts {w.get('min_release_ts')!r} is not the "
                        f"snapshot's first-seen + 3600 * {e}")
            if w.get("origin") != int(s["target_ts"][0]):
                return f"window {wid}: origin {w.get('origin')!r} is not the snapshot's target start"
            if not _finite(w.get("embargo_hours")) or float(w["embargo_hours"]) != e:
                return (f"window {wid}: embargo_hours {w.get('embargo_hours')!r} is not the "
                        f"snapshot's effective {e}")
            source = s.get("source") or s["series_id"]
            feed = s.get("feed") or source
            lag = feeds[_feed_key(s)].get("mirror_lag_hours")
            want = {"source": source, "feed": feed,
                    "min_target_ts": int(min(s["target_ts"])),
                    "min_first_seen_ts": int(min(s["first_seen_ts"])),
                    "mirror_lag_hours": None if lag is None else float(lag)}
            for k, v in want.items():
                if w.get(k) != v:
                    return f"window {wid}: {k} {w.get(k)!r} is not the snapshot's {v!r}"
    return None


# ── rev6.18 A1/A2/A6 (F3): the public-source draw, re-derived ───────────────
#
# Re-stated from the spec (tests/accept/w5k/README.md, w6p/README.md), never
# imported from the producer (invariant 12): the pinned sources, the draw
# constants, the index format and the draw itself. A mismatch is alert class:
# ``ld_public_index`` for the pinned revision and the index / file-list
# hashes, ``ld_draw`` for the drawn windows.
PUBLIC_SCHEMA = "lane-d-public/1"
PUBLIC_INDEX_SCHEMA = "lane-d-public-index/1"
PUBLIC_SEED_TAG = "lane_d_public"
PUBLIC_PINS = {
    "gift_eval_pretrain": ("Salesforce/GiftEvalPretrain",
                           "6830b624de7ed2b3d3e5b85bb6959d81dcc5d874", False),
    "rmisc": ("nju-zhangsq/RMISC", "d0cdd935300ca9b3b2d6f23e6085db24cb7560c2", True),
}


def public_pins() -> dict[str, tuple[str, str, bool]]:
    """The base pins plus the release registry's extra historical sources
    (owner 2027-01-02; read from data/lane_d/public_extra_sources.toml as
    DATA, never imported from the producer): ``{source: (repo, revision,
    multi_window)}``. An auditor without the registry knows only the base
    pins, and an extra source is then ``ld_public_index`` (alert)."""
    out = dict(PUBLIC_PINS)
    import tomllib

    reg = Path(__file__).resolve().parents[2] / "data" / "lane_d" / "public_extra_sources.toml"
    try:
        doc = tomllib.loads(reg.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return out
    for s in doc.get("source", []) if doc.get("schema") == "lane-d-public-extra/1" else []:
        if isinstance(s, dict) and isinstance(s.get("name"), str) \
                and s.get("name") not in PUBLIC_PINS:
            out[s["name"]] = (str(s.get("repo")), str(s.get("revision")), False)
    return out


PUBLIC_N_WINDOWS = 5000
PUBLIC_MIN_HISTORY = 128
# Owner 2026-11-30: the public half judges exactly 5000 of the windows that
# survive the data rules, split between the sources by their number of
# series; the windows left out are drops with reason ``public_cell_balance``
# and the rule is recorded under ``extensions.public_keep``.
PUBLIC_KEEP_EXTENSION = "public_keep"
PUBLIC_KEEP_SCHEMA = "lane-d-public-keep/1"
PUBLIC_KEEP_TOTAL = 5000
PUBLIC_KEEP_DROP = "public_cell_balance"
# == cascade.validator.lane_d_public.KEEP_DISPLACEMENT (owner 2027-01-02)
PUBLIC_KEEP_DISPLACEMENT = "proportional"


def _pub_canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def _pub_quota(caps: dict[str, int], total: int) -> dict[str, int]:
    """The even split: smallest capacity first (ties by key), scarce cells
    whole, the surplus re-split."""
    quota = {k: 0 for k in caps}
    remaining = dict(sorted(caps.items()))
    want = int(total)
    while remaining and want > 0:
        share = max(1, want // len(remaining))
        key = min(remaining, key=lambda k: (remaining[k], k))
        cap = remaining.pop(key)
        take = min(cap, share if remaining else want)
        quota[key] = take
        want -= take
    return quota


def _pub_hint(seed: str, kind: str, o: int, r: int) -> int:
    return int(hashlib.sha256(f"{seed}:{kind}:{o}:{r}".encode()).hexdigest(), 16)


def _pub_cut(seed: str, o: int, r: int, length: int, h: int, m: int, multi: bool,
             used: list[int]) -> int:
    """One window per series: ``c = m + H(cut, o, 1) mod (L - h - m + 1)``.
    Several: slots ``m + off + j*h`` (``j < k``), ``off = H(offset, o, 0) mod
    (L - m - k*h + 1)``; round ``r`` takes the unused slot at ``H(slot, o, r)
    mod #unused`` (ascending)."""
    if not multi:
        return m + _pub_hint(seed, "cut", o, 1) % (length - h - m + 1)
    k = max(0, (length - m) // h)
    off = _pub_hint(seed, "offset", o, 0) % (length - m - k * h + 1)
    free = [m + off + j * h for j in range(k) if m + off + j * h not in used]
    return free[_pub_hint(seed, "slot", o, r) % len(free)]


def _pub_rows(index_dir) -> tuple[dict, list[dict]]:
    """The manifest and rows of a public index, every hash checked (a
    ``ValueError`` names the first defect)."""
    import gzip

    d = Path(index_dir)
    m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    if m.get("schema") != PUBLIC_INDEX_SCHEMA:
        raise ValueError(f"manifest schema {m.get('schema')!r}")
    files = sorted(({"path": str(f["path"]), "size": int(f["size"]), "sha256": str(f["sha256"])}
                    for f in m["files"]), key=lambda f: f["path"])
    if hashlib.sha256(_pub_canon(files)).hexdigest() != m.get("files_sha256"):
        raise ValueError("files_sha256 is not the manifest's file list")
    h, rows = hashlib.sha256(), []
    with gzip.open(d / "index.jsonl.gz", "rb") as gz:
        for line in gz:
            h.update(line)
            row = json.loads(line)
            if row.get("ordinal") != len(rows) or _pub_canon(row) + b"\n" != line:
                raise ValueError(f"index line {len(rows)} is not canonical / in ordinal order")
            rows.append(row)
    if h.hexdigest() != m.get("index_sha256") or len(rows) != m.get("n_series"):
        raise ValueError("the index bytes do not hash to index_sha256")
    return m, rows


# owner 2027-01-01: the storage-weighted picks, re-stated from
# cascade/validator/lane_d_public.py's rule text (never imported): a series'
# expected windows pi = min(lam * quota * w / capacity, w, length * channels /
# V), sum pi = sum quota, a systematic sample in H(order) order from
# H(start) / 2**256; the report logs it under extensions["public_draw"].
PUBLIC_DRAW_EXTENSION = "public_draw"
PUBLIC_DRAW_SCHEMA = "lane-d-public-draw/1"
PUBLIC_STORAGE_RULE = "storage_cap/1"


# owner 2027-01-01: the BALANCED storage draw, re-stated from the same rule
# text (lane_d_public.py, balanced_inclusion): with public_freq_floor = f
# and public_floor_min_values = Vf, each GIFT-Eval frequency class
# (sub-hourly, hourly, daily, weekly, monthly, quarterly, yearly) under F_c =
# min(f * n, sum min(w, L * C / Vf)) takes exactly F_c, spread pi = min(g *
# L * C, w, L * C / Vf); the rest re-split by the storage rule, until no
# class is under its floor (classes falling under together are floored
# together).
PUBLIC_BALANCE_RULE = "storage_balance/1"
_PUB_BASE_CLASS = {"S": 0, "T": 0, "H": 1, "D": 2, "W": 3, "M": 4, "Q": 5, "A": 6}


def _pub_capped_fill(b, u, n: float) -> np.ndarray:
    """``min(lam * b, u)`` summing to ``n`` (every ``u`` when they cannot)."""
    if b.size == 0 or n <= 0:
        return np.zeros(b.size)
    if float(np.cumsum(u)[-1]) <= float(n):
        return u.copy()
    t = u / b
    order = np.argsort(t, kind="stable")
    done = np.concatenate([[0.0], np.cumsum(u[order])])[:-1]
    left = np.cumsum(b[order][::-1])[::-1]
    lam = (float(n) - done) / left
    lam0 = float(lam[int(np.argmax(lam <= t[order]))])
    return np.minimum(lam0 * b, u)


def _pub_storage_hits(seed: str, members: list[tuple[dict, int, float]], target: int,
                      v: int, floor: float = 0.0, vf: int = 0) -> dict[int, int]:
    """``{ordinal: windows}`` of the storage rule over ``members`` =
    ``[(row, w, base)]`` (every drawable series, cells in key order, each
    cell by ordinal); ``floor`` / ``vf``: the balanced draw's floors."""
    if not members:
        return {}
    base = np.asarray([b for _r, _w, b in members], dtype=np.float64)
    w = np.asarray([x for _r, x, _b in members], dtype=np.int64)
    size = np.asarray([int(r["length"]) * max(1, int(r.get("n_channels", 1) or 1))
                       for r, _w, _b in members], dtype=np.float64)
    ceil_ = np.minimum(w.astype(np.float64), size / float(v))
    most = w.astype(np.float64)
    live = base > 0.0
    pi = np.zeros(len(members))
    if live.any() and target > 0 and floor > 0.0:
        from ..shared.lane_d_horizons import gift_base_freq

        b, u, sz, top = base[live], ceil_[live], size[live], most[live]
        kl = np.asarray([_PUB_BASE_CLASS.get(gift_base_freq(r["freq"]) or "", -1)
                         for (r, _w, _b), ok in zip(members, live, strict=True) if ok],
                        dtype=np.int64)
        fmax = np.minimum(top, sz / float(vf))
        want = {int(c): min(float(floor) * float(target), float(fmax[kl == c].sum()))
                for c in sorted(set(kl.tolist())) if c >= 0}
        got = np.zeros(b.size)
        done: dict[int, float] = {}
        while True:
            free = ~np.isin(kl, np.asarray(sorted(done), dtype=np.int64))
            if free.any():
                got[free] = _pub_capped_fill(b[free], u[free],
                                             max(0.0, float(target) - sum(done.values())))
            under = [c for c, f in want.items()
                     if c not in done and float(got[kl == c].sum()) < f * (1.0 - 1e-12)]
            if not under:
                break
            for c in under:
                sel = kl == c
                got[sel] = _pub_capped_fill(sz[sel], fmax[sel], want[c])
                done[c] = want[c]
        pi[live] = got
    elif live.any() and target > 0:
        pi[live] = _pub_capped_fill(base[live], ceil_[live], float(target))
    ords = np.asarray([int(r["ordinal"]) for r, _w, _b in members], dtype=np.int64)
    keys = np.asarray([_pub_hint(seed, "order", int(o), 0) >> 192 for o in ords],
                      dtype=np.uint64)
    start = _pub_hint(seed, "start", 0, 0) / float(2 ** 256)
    order = np.lexsort((ords, keys))
    run = np.cumsum(pi[order])
    hi = np.minimum(np.ceil(run - start), float(target))
    k = np.zeros(len(members), dtype=np.int64)
    k[order] = (hi - np.concatenate([[0.0], hi[:-1]])).astype(np.int64)
    k = np.minimum(k, w)
    return {int(ords[i]): int(k[i]) for i in np.flatnonzero(k)}


def public_redraw(rows: list[dict], *, source: str, block_hash: str, horizon: int,
                  n_windows: int = PUBLIC_N_WINDOWS, min_history: int = PUBLIC_MIN_HISTORY,
                  multi_window: bool | None = None, bands=None,
                  max_horizon: int = 2048, min_values_per_window: int = 0,
                  freq_floor: float = 0.0, floor_min_values: int = 0) -> dict:
    """The public draw re-derived from index rows: ``{capacity, quota,
    windows}`` (windows ``{window_id, ordinal, family, freq, cut, h,
    length}`` sorted by id). ``bands`` (owner 2026-11-27): each series first
    draws its band, uniform over its frequency's GIFT-Eval bands that fit
    its length, by ``H(band, ordinal, 0)``; its slots and cuts use that h.
    ``min_values_per_window`` (owner 2027-01-01; 0 = the even-split picks):
    the storage-weighted picks, ``quota`` then the drawn count per cell."""
    multi = public_pins()[source][2] if multi_window is None else bool(multi_window)
    h0, m = int(horizon), int(min_history)
    seed = f"{block_hash}:{PUBLIC_SEED_TAG}:{source}"
    band_of: dict[int, tuple[str, int]] = {}
    if bands:
        for r in rows:
            fits = [(b, hb) for b, hb in bands_for(r["freq"], bands,
                                                   max_horizon=max_horizon).items()
                    if max(0, (int(r["length"]) - m) // hb) >= 1]
            if fits:
                band_of[r["ordinal"]] = fits[_pub_hint(seed, "band", r["ordinal"], 0) % len(fits)]

    def h_of(r) -> int:
        return band_of[r["ordinal"]][1] if bands else h0

    def slots_r(r) -> int:
        if bands and r["ordinal"] not in band_of:
            return 0
        return max(0, (int(r["length"]) - m) // h_of(r))

    cells: dict[str, list[dict]] = {}
    for r in rows:
        if slots_r(r) >= 1:
            cells.setdefault(f"{r['family']}|{r['freq']}", []).append(r)
    caps = {k: (sum(slots_r(r) for r in v) if multi else len(v)) for k, v in cells.items()}
    quota = _pub_quota(caps, n_windows)
    taken: dict[int, list[int]] = {}
    v_min = int(min_values_per_window or 0)
    if v_min > 0:
        members = []
        for k in sorted(cells):
            for r in sorted(cells[k], key=lambda r: r["ordinal"]):
                wr = slots_r(r) if multi else 1
                members.append((r, wr, float(quota.get(k, 0)) * wr / float(max(1, caps[k]))))
        hits = _pub_storage_hits(seed, members, sum(int(quota.get(k, 0)) for k in cells), v_min,
                                 floor=float(freq_floor or 0.0),
                                 vf=int(floor_min_values or 0))
        by_o0 = {r["ordinal"]: r for r in rows}
        quota = {k: 0 for k in cells}
        for o, n in sorted(hits.items()):
            r = by_o0[o]
            for rnd in range(1, n + 1):
                c = _pub_cut(seed, o, rnd, int(r["length"]), h_of(r), m, multi, taken.get(o, []))
                taken.setdefault(o, []).append(c)
            quota[f"{r['family']}|{r['freq']}"] += n
    for k in (sorted(cells) if v_min <= 0 else ()):
        left, rnd = quota.get(k, 0), 1
        members = sorted(cells[k], key=lambda r: r["ordinal"])
        while left > 0:
            pool = [r for r in members if len(taken.get(r["ordinal"], ())) == rnd - 1
                    and slots_r(r) >= rnd]
            if not pool:
                break
            pool.sort(key=lambda r: (_pub_hint(seed, "pick", r["ordinal"], rnd), r["ordinal"]))
            for r in pool[:left]:
                o = r["ordinal"]
                c = _pub_cut(seed, o, rnd, int(r["length"]), h_of(r), m, multi, taken.get(o, []))
                taken.setdefault(o, []).append(c)
                left -= 1
            if not multi:
                break
            rnd += 1
    by_o = {r["ordinal"]: r for r in rows}
    windows = sorted(({"window_id": f"{source}:{by_o[o]['series_id']}:{c}:h{h_of(by_o[o])}",
                       "ordinal": o, "family": by_o[o]["family"], "freq": by_o[o]["freq"],
                       "cut": c, "h": h_of(by_o[o]), "length": int(by_o[o]["length"]),
                       **({"band": band_of[o][0]} if bands else {})}
                      for o, cuts in taken.items() for c in cuts),
                     key=lambda w: w["window_id"])
    return {"capacity": dict(sorted(caps.items())), "quota": dict(sorted(quota.items())),
            "windows": windows}


def _public_block_hash(report: dict):
    for k, f in (("draw", "boundary_block_hash"), ("gate", "block_hash")):
        v = report.get(k)
        if isinstance(v, dict) and isinstance(v.get(f), str):
            return v[f]
    return None


def _public_index_problems(report: dict, public_indexes, reg=None) -> list[str]:
    """``ld_public_index``: each source is a pinned one at its pinned repo and
    revision; with ``public_indexes`` ({source: index dir}) the auditor's
    index verifies and its revision, ``index_sha256`` and ``files_sha256``
    are the report's. ``reg`` (lane-d-report/2): the committed registry's
    pin set, in place of :func:`public_pins`."""
    if "public" not in report:
        return []
    pub = report["public"]
    if not isinstance(pub, dict) or pub.get("schema") != PUBLIC_SCHEMA:
        return [f"public schema {pub.get('schema') if isinstance(pub, dict) else pub!r}"]
    out = []
    pins = public_pins() if reg is None else reg["pins"]
    for s in pub["sources"]:
        src = s["source"]
        pin = pins.get(src)
        if pin is None:
            out.append(f"public source {src!r} is not a pinned source")
            continue
        if (s["repo"], s["revision"]) != pin[:2]:
            out.append(f"public {src}: {s['repo']}@{s['revision']} is not the pinned "
                       f"{pin[0]}@{pin[1]}")
        if public_indexes is None or src not in public_indexes:
            continue
        try:
            m, _rows = _pub_rows(public_indexes[src])
        except (OSError, ValueError, KeyError, TypeError) as e:
            out.append(f"public {src}: the auditor's index does not verify: {e}")
            continue
        for k in ("index_sha256", "files_sha256", "revision", "repo"):
            if m.get(k) != s[k]:
                out.append(f"public {src}: {k} {s[k]!r} is not the index's {m.get(k)!r}")
        if m.get("source") != src:
            out.append(f"public {src}: the auditor's index is of {m.get('source')!r}")
    return out


def _public_draw_rule(report: dict, cfg) -> tuple[int, str | None]:
    """``(V, problem)``: the logged storage rule's ``min_values_per_window``
    (0 = the even-split picks) and a problem when the record is malformed or
    is not the auditor's config."""
    rec = (report.get("extensions") or {}).get(PUBLIC_DRAW_EXTENSION)
    want = int(getattr(cfg, "public_min_values_per_window", 0) or 0)
    if rec is None:
        v = 0
    elif (not isinstance(rec, dict) or rec.get("schema") != PUBLIC_DRAW_SCHEMA
          or rec.get("rule") not in (PUBLIC_STORAGE_RULE, PUBLIC_BALANCE_RULE)
          or type(rec.get("min_values_per_window")) is not int
          or rec["min_values_per_window"] < 1):
        return 0, (f"public draw: extensions.{PUBLIC_DRAW_EXTENSION} is not the "
                   f"{PUBLIC_DRAW_SCHEMA} {PUBLIC_STORAGE_RULE} record")
    else:
        v = int(rec["min_values_per_window"])
    if v != want:
        return v, (f"public draw: the report's storage rule V={v} is not the config's "
                   f"public_min_values_per_window={want}")
    return v, None


def _public_balance_rule(report: dict, cfg) -> tuple[dict, str | None]:
    """``(knobs, problem)``: the logged balanced draw's ``{freq_floor,
    floor_min_values}`` (both 0 without it) and a problem when the record is
    malformed or is not the auditor's config."""
    rec = (report.get("extensions") or {}).get(PUBLIC_DRAW_EXTENSION)
    floor = float(getattr(cfg, "public_freq_floor", 0.0) or 0.0)
    want = {"freq_floor": floor,
            "floor_min_values": int(getattr(cfg, "public_floor_min_values", 0) or 0)
            if floor > 0.0 else 0}
    got = {"freq_floor": 0.0, "floor_min_values": 0}
    if isinstance(rec, dict) and rec.get("rule") == PUBLIC_BALANCE_RULE:
        try:
            got = {"freq_floor": float(rec["freq_floor"]),
                   "floor_min_values": int(rec["floor_min_values"])}
        except (KeyError, TypeError, ValueError):
            return {"freq_floor": 0.0, "floor_min_values": 0}, (
                f"public draw: extensions.{PUBLIC_DRAW_EXTENSION} is not the "
                f"{PUBLIC_DRAW_SCHEMA} {PUBLIC_BALANCE_RULE} record")
        if not (got["freq_floor"] > 0.0 and got["floor_min_values"] >= 1):
            return got, f"public draw: the {PUBLIC_BALANCE_RULE} record sets no floor"
    if got != want:
        return got, (f"public draw: the report's balanced draw {got} is not the config's "
                     f"{want}")
    return got, None


def _public_draw_problems(report: dict, cfg, public_indexes, reg=None) -> list[str]:
    """``ld_draw`` for the public half: the seed is the settlement's block
    hash, the draw constants are the spec's (``n_windows`` 5000,
    ``min_history`` 128, ``horizon`` = ``[lane_d] horizon``, ``multi_window``
    per source); with ``public_indexes`` the capacity, quota and every drawn
    window are re-derived from the index and must match."""
    if "public" not in report:
        return []
    bh = _public_block_hash(report)
    out = []
    # owner 2027-01-01: the storage-weighted picks, when the report logs them
    # (extensions["public_draw"]); the auditor's [lane_d]
    # public_min_values_per_window must be the logged one
    v_rule, why = _public_draw_rule(report, cfg)
    if why:
        out.append(why)
    # owner 2027-01-01: the balanced storage draw's knobs (logged beside V)
    bal, why = _public_balance_rule(report, cfg)
    if why:
        out.append(why)
    for s in report["public"]["sources"]:
        src = s["source"]
        pins = public_pins() if reg is None else reg["pins"]
        if src not in pins:
            continue
        if bh is None or s["seed"] != f"{bh}:{PUBLIC_SEED_TAG}:{src}":
            out.append(f"public {src}: seed {s['seed']!r} is not "
                       f"<boundary_block_hash>:{PUBLIC_SEED_TAG}:{src}")
            continue
        n_w, m_h = (PUBLIC_N_WINDOWS, PUBLIC_MIN_HISTORY) if reg is None else reg["draw"][src]
        want = {"n_windows": n_w, "min_history": m_h,
                "horizon": int(cfg.horizon), "multi_window": pins[src][2]}
        bad = sorted(k for k, v in want.items() if s[k] != v)
        if bad:
            out.append(f"public {src}: draw constants {bad} are not the spec's")
            continue
        if public_indexes is None or src not in public_indexes:
            continue
        try:
            m, rows = _pub_rows(public_indexes[src])
        except (OSError, ValueError, KeyError, TypeError):
            continue          # ld_public_index names it
        if m.get("index_sha256") != s["index_sha256"]:
            continue          # ld_public_index names it
        # lane-d-report/2: the draw constants are the committed registry's
        spec = {} if reg is None else {"n_windows": n_w, "min_history": m_h,
                                       "multi_window": pins[src][2]}
        got = public_redraw(rows, source=src, block_hash=bh, horizon=int(cfg.horizon),
                            bands=tuple(cfg.horizon_bands) if bands_on(cfg) else None,
                            max_horizon=int(getattr(cfg, "max_horizon", 2048)),
                            min_values_per_window=v_rule, **bal, **spec)
        for k in ("capacity", "quota"):
            if got[k] != s[k]:
                out.append(f"public {src}: {k} is not the re-derived draw's")
        # owner 2026-12-28 ~23:40 (disguise enforce): the disguised copies
        # "aug|<parent>|<family>" ride the draw's window list; the draw is the
        # rest (the report validator binds each copy to a drawn parent)
        drawn = [w for w in s["windows"] if not str(w["window_id"]).startswith("aug|")]
        if got["windows"] != drawn:
            mine = {w["window_id"] for w in got["windows"]}
            theirs = {w["window_id"] for w in drawn}
            diff = sorted(mine ^ theirs)[:3] or ["(same ids, other fields)"]
            out.append(f"public {src}: the drawn windows are not the re-derived draw "
                       f"(first differences {diff})")
    return out


def public_keep_quotas(series: dict, total: int = PUBLIC_KEEP_TOTAL,
                       fixed: dict | None = None) -> dict:
    """``total`` split between the sources in proportion to their number of
    series (largest remainder, ties by source name). ``fixed`` (owner
    2027-01-02, ``extensions.public_keep.fixed``): sources with a set quota;
    the others split the rest the same way (the nominal split; the applied
    one is :func:`public_keep_plan`)."""
    if fixed:
        rest = {k: v for k, v in series.items() if k not in fixed}
        out = {k: int(v) for k, v in fixed.items()}
        if rest:
            out.update(public_keep_quotas(rest, total - sum(out.values())))
        return dict(sorted(out.items()))
    whole = sum(series.values())
    quota = {k: total * v // whole for k, v in series.items()}
    left = total - sum(quota.values())
    for k in sorted(series, key=lambda k: (-(total * series[k] % whole), k))[:left]:
        quota[k] += 1
    return dict(sorted(quota.items()))


def _series_rekeep(alive: dict, rank, quota: dict, total: int) -> set:
    keep: set = set()
    spare: list = []
    for src in sorted(alive):
        ranked = sorted(alive[src], key=rank)
        keep.update(ranked[:quota[src]])
        spare += ranked[quota[src]:]
    short = total - len(keep)
    if short > 0:
        keep.update(sorted(spare, key=rank)[:short])
    return keep


def public_keep_plan(alive: dict, *, block_hash: str, series: dict,
                     total: int = PUBLIC_KEEP_TOTAL, fixed: dict) -> dict:
    """Owner 2027-01-02 (proportional displacement; the audit's re-statement
    of :func:`cascade.validator.lane_d_public.keep_plan`): the base sources'
    keep with the extras off (``reference``, the series rule over their own
    windows), each extra source ``min(surviving, quota)``, and the base
    sources cut to ``min(sum(reference), total - extras kept)`` in proportion
    to their reference (largest remainder, ties by name)."""
    seed = f"{block_hash}:{PUBLIC_SEED_TAG}:keep"

    def rank(wid: str) -> tuple[str, str]:
        return hashlib.sha256(f"{seed}:{wid}".encode()).hexdigest(), wid

    base_series = {k: v for k, v in series.items() if k not in fixed}
    ref = {k: 0 for k in base_series}
    if base_series and sum(base_series.values()) > 0:
        base = {k: v for k, v in alive.items() if k in base_series}
        for wid in _series_rekeep(base, rank, public_keep_quotas(base_series, total), total):
            ref[wid.split(":", 1)[0]] += 1
    extra = {k: min(len(alive.get(k, ())), int(q)) for k, q in fixed.items()}
    room = min(sum(ref.values()), total - sum(extra.values()))
    cut = (public_keep_quotas(ref, room) if room > 0 and sum(ref.values()) > 0
           else {k: 0 for k in ref})
    return {"reference": dict(sorted(ref.items())), "quota": dict(sorted({**cut, **extra}.items()))}


def public_rekeep(alive: dict, *, block_hash: str, series: dict,
                  total: int = PUBLIC_KEEP_TOTAL, fixed: dict | None = None) -> set:
    """The judged public windows, re-derived: ``alive`` is ``{source: [window
    id]}`` of the drawn windows that survive the data rules. Each source keeps
    its quota by ``sha256(<block hash>:lane_d_public:keep:<window id>)``; a
    short source is filled from the other sources' next windows in the same
    order. ``fixed`` (owner 2027-01-02): the extra sources' caps and the
    proportional displacement of the base sources (:func:`public_keep_plan`)."""
    seed = f"{block_hash}:{PUBLIC_SEED_TAG}:keep"

    def rank(wid: str) -> tuple[str, str]:
        return hashlib.sha256(f"{seed}:{wid}".encode()).hexdigest(), wid

    if fixed:
        quota = public_keep_plan(alive, block_hash=block_hash, series=series, total=total,
                                 fixed=fixed)["quota"]
        keep: set = set()
        for src in sorted(alive):
            keep.update(sorted(alive[src], key=rank)[:quota.get(src, 0)])
        return keep
    return _series_rekeep(alive, rank, public_keep_quotas(series, total), total)


def _fixed_ok(fixed, series: dict, total: int) -> bool:
    """``extensions.public_keep.fixed`` absent, or ``{recorded source: int >=
    0}`` summing to at most ``total`` (owner 2027-01-02)."""
    if fixed is None:
        return True
    return (isinstance(fixed, dict) and bool(fixed) and not set(fixed) - set(series)
            and all(type(v) is int and v >= 0 for v in fixed.values())
            and sum(fixed.values()) <= total)


def _public_keep_problems(report: dict, public_indexes, reg=None) -> list[str]:
    """``ld_draw`` for the public half's size rule (owner 2026-11-30). A
    report that records the rule (``extensions.public_keep``) must have left
    out exactly the windows the rule leaves out: the judged set is re-derived
    from the drawn windows, the data drops, the block hash and the recorded
    series counts, which with ``public_indexes`` must be the index's. A
    report without the record predates the rule (the cell balance of
    2026-11-27) and is not checked here."""
    if "public" not in report:
        return []
    rec = (report.get("extensions") or {}).get(PUBLIC_KEEP_EXTENSION)
    if rec is None:
        return []
    sources = report["public"]["sources"]
    names = sorted(str(s["source"]) for s in sources)
    bh = _public_block_hash(report)
    series = rec.get("series") if isinstance(rec, dict) else None
    if (not isinstance(rec, dict) or rec.get("schema") != PUBLIC_KEEP_SCHEMA
            or rec.get("total") != PUBLIC_KEEP_TOTAL or bh is None
            or rec.get("seed") != f"{bh}:{PUBLIC_SEED_TAG}:keep"
            or not isinstance(series, dict) or sorted(series) != names
            or any(type(v) is not int or v < 0 for v in series.values())
            or sum(series.values()) < 1
            or not _fixed_ok(rec.get("fixed"), series, PUBLIC_KEEP_TOTAL)
            # owner 2027-01-02: fixed quotas come with the proportional
            # displacement rule and its reference; neither without them
            or (rec.get("fixed") is None) != (rec.get("displacement") is None)
            or (rec.get("fixed") is None) != (rec.get("reference") is None)
            or (rec.get("fixed") is not None
                and rec.get("displacement") != PUBLIC_KEEP_DISPLACEMENT)):
        return [f"public keep: the record is not the {PUBLIC_KEEP_SCHEMA} rule (total "
                f"{PUBLIC_KEEP_TOTAL}, seed <boundary_block_hash>:{PUBLIC_SEED_TAG}:keep, "
                f"series for {names})"]
    out = []
    if reg is not None and rec.get("fixed") != reg["fixed"]:
        # lane-d-report/2: the fixed quotas are the committed registry's
        out.append(f"public keep: fixed quotas {rec.get('fixed')} are not the registry's "
                   f"{reg['fixed']}")
    alive, left = {}, {}
    for s in sources:
        src = str(s["source"])
        data = {d["window_id"] for d in s["dropped"] if d["reason"] != PUBLIC_KEEP_DROP}
        left[src] = {d["window_id"] for d in s["dropped"] if d["reason"] == PUBLIC_KEEP_DROP}
        alive[src] = [w["window_id"] for w in s["windows"] if w["window_id"] not in data]
        if public_indexes is not None and src in public_indexes:
            try:
                m = json.loads((Path(public_indexes[src]) / "manifest.json")
                               .read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue      # ld_public_index names it
            if m.get("index_sha256") == s["index_sha256"] and m.get("n_series") != series[src]:
                out.append(f"public keep: {src} has {m.get('n_series')} series in the index, "
                           f"the record says {series[src]}")
    if rec.get("fixed") is not None:
        plan = public_keep_plan(alive, block_hash=bh, series=series, total=PUBLIC_KEEP_TOTAL,
                                fixed=rec["fixed"])
        for k in ("reference", "quota"):
            if rec.get(k) != plan[k]:
                out.append(f"public keep: {k} {rec.get(k)} is not the proportional "
                           f"displacement rule's {plan[k]}")
    keep = public_rekeep(alive, block_hash=bh, series=series, total=PUBLIC_KEEP_TOTAL,
                         fixed=rec.get("fixed"))
    for src in names:
        want = set(alive[src]) - keep
        if left[src] != want:
            diff = sorted(left[src] ^ want)[:3]
            out.append(f"public keep: {src} leaves out {len(left[src])} windows, the rule "
                       f"{len(want)} (first differences {diff})")
    return out


def _public_half(report: dict, cfg) -> tuple[dict | None, tuple[str, str] | None]:
    """rev6.18 A3 (F4): ``(public half, None)`` or ``(None, (code, why))``.

    At ``public_weight > 0`` the report must carry the ``public`` block: its
    ``rows_sha256`` binds ``public.rows`` (``ld_rows_sha256``), one row per
    (kept window, digest) (``ld_rows_duplicate``), each on a kept public
    window (drawn minus dropped) with a finite non-negative score
    (``ld_cohort``). The half is ``{"scores": {digest: (crps, mase)} on the
    kept windows in window_id order, "clusters": ["<source>|<family>"],
    "sources", "n_windows", "n_rows"}`` (a digest missing a window is
    ``ld_rows_count``). At ``public_weight = 0`` a ``public`` block is
    ``ld_cohort`` (nothing is drawn)."""
    w = float(cfg.public_weight)
    if w <= 0.0:
        if "public" in report:
            return None, ("ld_cohort", "a public block at public_weight = 0")
        return None, None
    pubrec = report.get("public")
    if not isinstance(pubrec, dict):
        return None, ("ld_cohort", "public_weight > 0 but the report has no public half")
    prows = list(pubrec.get("rows") or [])
    if hashlib.sha256(_canon(prows)).hexdigest() != pubrec.get("rows_sha256"):
        return None, ("ld_rows_sha256", "public.rows_sha256 does not match public.rows")
    kept: dict[str, tuple[str, str]] = {}
    cell_of: dict[str, str] = {}
    for s in pubrec["sources"]:
        gone = {d["window_id"] for d in s["dropped"]}
        for x in s["windows"]:
            if x["window_id"] not in gone:
                kept[str(x["window_id"])] = (str(s["source"]), str(x["family"]))
                if "band" in x:
                    cell_of[str(x["window_id"])] = f"{cell_class(x['freq'])}|{x['band']}"
    order = sorted(kept)
    pos = {wid: i for i, wid in enumerate(order)}
    got: dict[str, dict[int, tuple[float, float]]] = {}
    for r in prows:
        wid, dg = str(r["window_id"]), str(r["digest"])
        if wid not in pos:
            return None, ("ld_cohort", f"public row on {wid}, not a kept public window")
        c, m = float(r["crps"]), float(r["mase"])
        if not (math.isfinite(c) and math.isfinite(m) and c >= 0.0 and m >= 0.0):
            return None, ("ld_cohort", f"non-finite or negative public row {dg[:12]} on {wid}")
        if pos[wid] in got.setdefault(dg, {}):
            return None, ("ld_rows_duplicate", f"duplicate public row ({wid}, {dg[:12]})")
        got[dg][pos[wid]] = (c, m)
    scores = {}
    for dg, byi in got.items():
        if len(byi) != len(order):
            return None, ("ld_rows_count", f"{dg[:12]} has {len(byi)} of {len(order)} kept "
                                           f"public windows")
        scores[dg] = (np.asarray([byi[i][0] for i in range(len(order))]),
                      np.asarray([byi[i][1] for i in range(len(order))]))
    if not order:
        return None, ("ld_cohort", "public_weight > 0 but no public window is kept")
    return {"scores": scores, "clusters": [f"{kept[x][0]}|{kept[x][1]}" for x in order],
            "sources": [kept[x][0] for x in order], "n_windows": len(order),
            "n_rows": len(prows),
            "cells": [cell_of[x] for x in order] if len(cell_of) == len(order) else None}, None


def _registry_of(report: dict, cfg, registries) -> tuple:
    """lane-d-report/2 (owner 2027-01-02): ``(pin set, None)`` of the
    committed source registry, else ``(why, code)`` with code ``ld_params``
    (the commitment is not the config's ``public_registry_ref`` /
    ``public_registry_sha256``), ``ld_registry`` (commitment or registry
    malformed, or a public source off its registry pins) or ``"transient"``
    (the bytes cannot be had). Re-stated from the spec (invariant 12): only
    the registry's FORMAT is shared (cascade.shared.lane_d_source_registry)."""
    from ..shared.lane_d_source_registry import (
        RegistryError,
        RegistryStore,
        RegistryUnavailable,
        fixed_quotas,
        parse_registry,
    )

    pub = report.get("public")
    rec = pub.get("registry") if isinstance(pub, dict) else None
    if not isinstance(rec, dict) or set(rec) != {"schema", "ref", "sha256"} \
            or rec.get("schema") != REGISTRY_COMMIT_SCHEMA or not _is_hex64(rec.get("sha256")) \
            or not isinstance(rec.get("ref"), str) or not rec["ref"]:
        return (f"{SCHEMA_2} needs public.registry = {{schema {REGISTRY_COMMIT_SCHEMA!r}, ref, "
                "sha256}"), "ld_registry"
    want = (str(getattr(cfg, "public_registry_ref", "") or ""),
            str(getattr(cfg, "public_registry_sha256", "") or ""))
    if (rec["ref"], rec["sha256"]) != want:
        return (f"public.registry {rec['ref']}@sha256:{rec['sha256'][:12]} is not the config's "
                f"public_registry_ref / public_registry_sha256 {want[0] or '(unset)'}"
                f"{'@sha256:' + want[1][:12] if want[1] else ''}"), "ld_params"
    try:
        data = RegistryStore.of(registries).get(rec["sha256"], rec["ref"])
    except RegistryUnavailable as e:
        return f"cannot read the committed source registry: {e}", "transient"
    try:
        doc = parse_registry(data)
    except RegistryError as e:
        return f"the committed source registry is malformed: {e}", "ld_registry"
    reg = {str(s["name"]): s for s in doc["sources"]}
    got = {}
    for s in pub.get("sources") or []:
        if not isinstance(s, dict) or not isinstance(s.get("source"), str):
            return "a public source record is malformed", "ld_registry"
        got[s["source"]] = s
    if sorted(got) != sorted(reg):
        return (f"public sources {sorted(got)} are not the committed registry's "
                f"{sorted(reg)}"), "ld_registry"
    for name in sorted(reg):
        r, s = reg[name], got[name]
        want_s = {"repo": r["provenance"]["repo"], "revision": r["provenance"]["revision"],
                  "index_sha256": r["index_sha256"], "files_sha256": r["files_sha256"],
                  "n_windows": r["draw"]["n_windows"], "min_history": r["draw"]["min_history"],
                  "multi_window": r["draw"]["multi_window"]}
        bad = sorted(k for k, v in want_s.items() if s.get(k) != v)
        if bad:
            return f"public {name}: {bad} are not the committed registry's", "ld_registry"
    return {"pins": {n: (r["provenance"]["repo"], r["provenance"]["revision"],
                         bool(r["draw"]["multi_window"])) for n, r in reg.items()},
            "draw": {n: (int(r["draw"]["n_windows"]), int(r["draw"]["min_history"]))
                     for n, r in reg.items()},
            "fixed": fixed_quotas(doc), "doc": doc}, None


_UNSET = object()

# ── rev6.18 B3: per-check refusal codes (LANE_D_PLAN rev6.18 B3 table) ──────
#
# Only four checks stop pay: the report signature, the config echo
# (= ``config_at(boundary)``), the scores reproducing the named winner
# (``rows_sha256`` and the bootstrap) and the weights matching the paid
# court. Their codes are ``burn``: lane D's share, and only lane D's, goes to
# ``burn_uid`` (B1). Every other failed check is ``alert``: it is logged and
# alerted (cascade-ops tag ``lane_d_check_alert``) and the signed court keeps
# being paid. A verifier that cannot run is neither (``TRANSIENT_CODE``: the
# receipt is retried).
BURN = "burn"
ALERT = "alert"
REFUSAL_CODES: dict[str, str] = {
    "lane_d_record_missing": BURN,
    "lane_d_record_malformed": BURN,
    "lane_d_boundary_mismatch": BURN,
    "lane_d_report_mismatch": BURN,
    "ld_schema": BURN,
    "ld_signature": BURN,
    "ld_not_armed": BURN,
    "lane_d_not_armed": BURN,
    "ld_params": BURN,
    "ld_pay_share": BURN,
    "ld_seed": BURN,
    "ld_rows_sha256": BURN,
    "ld_rows_count": BURN,
    "ld_rows_duplicate": BURN,
    "ld_cohort": BURN,
    "ld_crown": BURN,
    "ld_court": BURN,
    "lane_d_carve_unsupported": BURN,
    "ld_malformed": BURN,
    # owner 2027-01-02: a lane-d-report/2's registry commitment is missing or
    # malformed, the committed registry is malformed, or a public source is
    # not the registry's at its pins (provenance the registry does not back)
    "ld_registry": BURN,
    "ld_scoring_method": ALERT,
    "ld_sentinel": ALERT,
    "ld_row_order": ALERT,
    "ld_clock": ALERT,
    "ld_embargo": ALERT,
    "ld_draw": ALERT,
    "ld_judged_set": ALERT,
    "ld_chain": ALERT,
    "ld_snapshot": ALERT,
    "ld_public_index": ALERT,
    "ld_bench": ALERT,
    # owner 2026-12-29 ~13:00 (the duel rule): an enforce report's encoded
    # public rows are not its signed real scores encoded (ours only; the
    # verdict is re-derived from the rows themselves under ld_cohort)
    "ld_disguise": ALERT,
    # rev6.18 B5/B7 (F5): the signed host's environment is not qualified at
    # the boundary (not one of the four pay-stopping checks).
    "ld_host": ALERT,
}
TRANSIENT_CODE = "ld_verifier_unavailable"
# The cascade-ops follower tag of an alert-class finding (W11).
ALERT_TAG = "lane_d_check_alert"


def refusal_class(code: str) -> str:
    """``burn`` / ``alert`` for a :data:`REFUSAL_CODES` code; an unknown code
    is ``burn`` (fail closed)."""
    return REFUSAL_CODES.get(str(code), BURN)


class LaneDFindings:
    """Every failed check of one report, in check order, as ``(code,
    detail)``. ``transient``: a verifier could not run (retry; neither burn
    nor pay). Checks stop at the first ``burn`` finding; ``alert`` findings
    never stop them, so a burn check behind an alert still runs."""

    def __init__(self) -> None:
        self.findings: list[tuple[str, str]] = []
        self.transient = ""
        self.boundary: int | None = None
        self.n_cohorts = 0
        self.n_rows = 0

    @property
    def burn(self) -> tuple[str, str] | None:
        return next((f for f in self.findings if refusal_class(f[0]) == BURN), None)

    @property
    def alerts(self) -> list[tuple[str, str]]:
        return [f for f in self.findings if refusal_class(f[0]) == ALERT]

    def add(self, code: str, detail: str) -> bool:
        """Record a finding; True when it is a burn (the checks stop)."""
        if code not in REFUSAL_CODES:
            raise ValueError(f"lane D refusal code {code!r} is not in REFUSAL_CODES")
        self.findings.append((code, str(detail)))
        return refusal_class(code) == BURN


def lane_d_findings(report: dict, cfg, *, signer_hotkey: str, prior_reports=None,
                    era_sentinel=_UNSET, pool_dirs=None, bench_rows=None, uid_of=None,
                    chain=None, max_channels=None, public_indexes=None,
                    scoring_envs=None, registries=None) -> LaneDFindings:
    """Run every check of :func:`check_lane_d` and return its findings
    (rev6.18 B3). Same arguments as :func:`check_lane_d`.

    rev6.18 B2 (the W7d satellite replay's rules, ported so no verification
    is lost): ``bench_rows`` (W3b6b): the bound bench records, a
    ``{sha256: bytes}`` mapping or a directory of ``<sha256>.json`` files;
    ``None`` skips :func:`~cascade.audit.lane_d_chain.check_gate_rows`.
    ``uid_of``: the metagraph ``{hotkey: uid}`` at the boundary, pinning each
    court slot's uid (``None``: the stated uid, taken as signed). ``chain``:
    ``{"receipts": [...], "states"?: {...}, "uid_of"?: {...},
    "bench_rows"?: ...}`` runs the chain rules of
    :mod:`cascade.audit.lane_d_chain` over ``prior_reports`` + this report
    (receipt links, ``king_before``, ``prior_kings``, holds, used windows,
    the house challenger, entry progress, state snapshots); their mismatch
    paths become alert-class codes. Every check that can stop pay is
    re-derived from this report alone.

    ``registries`` (owner 2027-01-02, lane-d-report/2 only): where the
    committed source registry's bytes are found (a
    :class:`~cascade.shared.lane_d_source_registry.RegistryStore`, a
    ``{sha256: bytes}`` mapping or a directory; ``None`` = the release's
    store and the local cache). Bytes that cannot be had, or that do not hash
    to the commitment, are ``transient`` (retried), never pay or burn."""
    from ..shared.sr25519 import SignatureVerifierUnavailable
    from .lane_d_chain import check_gate_rows

    f = LaneDFindings()
    if not isinstance(report, dict) or report.get("schema") not in (SCHEMA, SCHEMA_2):
        got = report.get("schema") if isinstance(report, dict) else type(report).__name__
        f.add("ld_schema", f"unknown report schema {got!r}")
        return f
    reg = None          # lane-d-report/2: the committed registry's pin set

    def many(code: str, problems) -> bool:
        return bool(problems) and f.add(code, "; ".join(list(problems)[:5]))

    def one(code: str, why) -> bool:
        return bool(why) and f.add(code, why)

    def alert(code: str, fn) -> None:
        """An alert-class check: a malformed field fails that check only."""
        try:
            got = fn()
        except (KeyError, TypeError, ValueError) as e:
            f.add(code, f"malformed report: {type(e).__name__}: {e}")
            return
        if isinstance(got, list):
            many(code, got)
        else:
            one(code, got)

    try:
        boundary = int(report["boundary"])
        f.boundary = boundary
        if not cfg.active(boundary):
            f.add("ld_not_armed", f"lane D does not judge the settlement at {boundary}")
            return f
        try:
            why = _signature(report, signer_hotkey)
        except SignatureVerifierUnavailable as e:
            f.transient = f"cannot verify the signature: {e}"
            return f
        if one("ld_signature", why):
            return f
        if one("ld_cohort", _confirmation_problem(report)):
            return f
        alert("ld_scoring_method",
              lambda: None if report.get("scoring_method") == "quantile_head"
              else f"scoring_method {report.get('scoring_method')!r}")
        want = _expected_params(cfg)
        if report.get("params") != want:
            diff = sorted(k for k in set(want) | set(report.get("params") or {})
                          if (report.get("params") or {}).get(k) != want.get(k))
            f.add("ld_params", f"stated params differ from config on {diff}")
            return f
        if "host" in report:
            alert("ld_host", lambda: _host_problem(report["host"], boundary, scoring_envs))
        # RV7 B2 (c): the bootstrap seed is the boundary's and the pool's,
        # never a free choice the producer could grind.
        want_seed = f"lane-d/1:{boundary}:{report['pool']['sha256']}"
        if report.get("seed") != want_seed:
            f.add("ld_seed", f"seed {report.get('seed')!r} != {want_seed!r}")
            return f
        if report["schema"] == SCHEMA_2:
            reg, fault = _registry_of(report, cfg, registries)
            if fault == "transient":
                f.transient = reg
                return f
            if fault is not None:
                f.add(fault, reg)
                return f
        if era_sentinel is not _UNSET:
            alert("ld_sentinel", lambda: _sentinel_problem(report, era_sentinel))
        rows = list(report.get("rows") or [])
        f.n_rows = len(rows)
        if hashlib.sha256(_canon(rows)).hexdigest() != report.get("rows_sha256"):
            f.add("ld_rows_sha256", "rows_sha256 does not match the rows")
            return f
        rows_by = {}
        for r in rows:
            key = (int(r["cohort"]), str(r["window_id"]), str(r["digest"]))
            if key in rows_by:
                f.add("ld_rows_duplicate", f"duplicate row {key}")
                return f
            rows_by[key] = r
        # rev6.18 A3 (F4): the public half's rows, bound by their own sha256.
        pub, why = _public_half(report, cfg)
        if why is not None:
            f.add(why[0], why[1])
            return f
        windows = {w["window_id"]: w for w in report.get("windows") or []}
        entries = {e["digest"]: e for e in report.get("entries") or []}
        cohorts = list(report.get("cohorts") or [])
        f.n_cohorts = len(cohorts)
        # One row per (window, model): KING_D, the house when it is a second
        # bar (a miner holds KING_D), and every member.
        house = report["house"]["digest"]
        expected_rows = sum(len(c["window_ids"])
                            * (len(_bars(c["king_digest"], house, c["members"]))
                               + len(c["members"]))
                            for c in cohorts)
        if expected_rows != len(rows):
            f.add("ld_rows_count", f"{len(rows)} rows; the cohorts account for {expected_rows}")
            return f
        if pub is not None:
            models = set()
            for c in cohorts:
                models |= set(_bars(c["king_digest"], house, c["members"])) | set(c["members"])
            if set(pub["scores"]) != models or pub["n_rows"] != len(models) * pub["n_windows"]:
                f.add("ld_rows_count", f"{pub['n_rows']} public rows for "
                                       f"{sorted(d[:12] for d in pub['scores'])}; the cohorts' "
                                       f"{len(models)} models on {pub['n_windows']} kept "
                                       f"public windows")
                return f
        # rev6.23: the crown bar applied is the config's at the stated
        # tenure; every verdict below clears against it.
        if one("ld_params", _crown_bar_problem(report, cfg)):
            return f
        problems, confirms = [], {}
        for c in cohorts:
            problems += _cohort_problems(report, cfg, c, rows_by, windows, entries, confirms,
                                         pub)
        if many("ld_cohort", problems):
            return f
        # rev6.14 (a): no cohort frozen before its judging start (signed
        # boundary_ts), and the two judging-start skips are honest.
        if many("ld_cohort", _judging_start_problems(report, cfg)):
            return f
        alert("ld_row_order", lambda: _row_order_problem(report, rows))
        alert("ld_clock", lambda: _clock_problems(report, cfg, windows))
        alert("ld_embargo", lambda: _embargo_problems(report, cfg, windows, rows_by))
        alert("ld_draw", lambda: _draw_problems(report, cfg, windows))
        # rev6.18 A4 (F2): each multichannel window's channel pick is part of
        # the seeded draw (the boundary block hash): re-derived, alert class.
        alert("ld_draw", lambda: _channel_problems(report, windows, max_channels))
        # rev6.18 A1/A2/A6 (F3): the public draw, re-derived from the auditor's
        # index (``public_indexes``) and the block hash; the pinned revision
        # and the index / file-list hashes. Both alert class.
        alert("ld_public_index", lambda: _public_index_problems(report, public_indexes, reg))
        alert("ld_disguise", lambda: encoded_rows_problems(report))
        alert("ld_draw", lambda: _public_draw_problems(report, cfg, public_indexes, reg))
        # owner 2026-11-30: the public half's judged set (exactly 5000, split
        # by series count), re-derived when the report records the rule.
        alert("ld_draw", lambda: _public_keep_problems(report, public_indexes, reg))
        # The §1.3b gate decides every crowning candidate; the crowning and
        # the paid court follow from it.
        crown, problems = _crown_problems(report, cfg, boundary, confirms, entries)
        if many("ld_crown", problems):
            return f
        alert("ld_judged_set", lambda: _judged_set_problems(report, cfg, entries))
        before, after = report["king_before"], report["king_after"]
        if after.get("house") and (not before.get("house") or report.get("prior_kings")):
            # DEC-CA-0076 (owner 2026-11-24): the house holds KING_D at
            # genesis only; once a miner was crowned it never retakes.
            f.add("ld_crown", "the house holds KING_D after a miner crown (DEC-CA-0076: the "
                              "house is lane D's genesis bar only and never retakes)")
            return f
        if crown is not None and crown == report["house"]["digest"]:
            f.add("ld_crown", f"house retake {crown[:12]}: the house never retakes KING_D "
                              f"(DEC-CA-0076)")
            return f
        elif crown is not None:
            if report.get("crowned") != crown or after["digest"] != crown or after["house"]:
                f.add("ld_crown", f"crowned {report.get('crowned')!r}; re-derived {crown!r}")
                return f
        elif report.get("crowned") is not None or after["digest"] != before["digest"]:
            why = ("no gate record (the gate did not run)" if "gate" not in report
                   else "no gate result passes")
            f.add("ld_crown", f"crowned {report.get('crowned')!r} / king changed, but {why}: "
                              f"nothing may crown")
            return f
        if prior_reports is not None:
            try:
                alert("ld_chain", lambda: (lambda w: f"chain: {w}" if w else None)(
                    _chain_problems(report, prior_reports, signer_hotkey, entries)))
            except SignatureVerifierUnavailable as e:
                f.transient = f"cannot verify the prior reports' signatures: {e}"
                return f
        if pool_dirs is not None:
            alert("ld_snapshot", lambda: (lambda w: f"snapshot: {w}" if w else None)(
                _snapshot_problem(report, cfg, list(pool_dirs), windows)))
        if bench_rows is not None:
            alert("ld_bench", lambda: [f"mismatch at {p}" for p in
                                       check_gate_rows(report, bench_rows, cfg)])
        if one("ld_crown", _king_after_problem(report, entries, crown)):
            return f
        pay = report.get("pay")
        court = (pay or {}).get("court") or []
        if float((pay or {}).get("share", -1.0)) != float(cfg.share):
            f.add("ld_pay_share", "pay share differs from config")
            return f
        if not court or court[0]["digest"] != after["digest"] \
                or (court[0]["hotkey"] is None) != bool(after["house"]):
            f.add("ld_court", "the paid court does not start with KING_D (house slot unpaid)")
            return f
        if len(court) > 1 + int(cfg.reward_prior_kings):
            f.add("ld_court", f"court has {len(court)} slots; at most "
                              f"{1 + int(cfg.reward_prior_kings)}")
            return f
        if any(s["digest"] == report["house"]["digest"] for s in court[1:]):
            f.add("ld_court", "the house sits in the court as a prior king")
            return f
        if one("ld_court", _court_problem(report, cfg, uid_of)):
            return f
        if chain is not None:
            r = _chain_findings(report, cfg, signer_hotkey, prior_reports, chain)
            if r == "transient":
                f.transient = "cannot verify a chain report's signature"
                return f
            for code, detail in r:
                f.add(code, detail)
    except (KeyError, TypeError, ValueError) as e:
        f.add("ld_malformed", f"malformed report: {type(e).__name__}: {e}")
    return f


def _king_after_problem(report: dict, entries: dict, crown) -> str | None:
    """Ported from the W7d replay (G8): the whole ``king_after`` record. A
    miner crown is ``{digest, hotkey, house: False, reveal_ts}`` of the
    crowned entry; a house retake the house record; no crown leaves
    ``king_before``."""
    before, after, house = report["king_before"], report["king_after"], report["house"]
    if crown is not None and crown == house["digest"]:
        want = {"digest": house["digest"], "hotkey": None, "house": True,
                "reveal_ts": house["reveal_ts"]}
    elif crown is not None:
        e = entries[crown]
        want = {"digest": crown, "hotkey": e["hotkey"], "house": False,
                "reveal_ts": e["reveal_ts"]}
    else:
        want = dict(before)
    if after != want:
        diff = sorted(k for k in set(want) | set(after) if after.get(k) != want.get(k))
        return f"king_after differs from the re-derived record on {diff}"
    return None


def _court_problem(report: dict, cfg, uid_of) -> str | None:
    """Ported from the W7d replay (C5, G5): ``pay`` is exactly ``{share,
    court}`` and the court is KING_D then ``prior_kings`` by recency, each
    slot ``{digest, hotkey, uid, burn_reason}``: a house slot has no hotkey
    and no uid (``house_king``), a slot without a uid burns
    (``deregistered``). ``uid_of`` (``{hotkey: uid}``, the metagraph at the
    boundary) pins each uid; without it the stated uid is taken as signed."""
    pay = report["pay"]
    if not isinstance(pay, dict) or set(pay) != {"share", "court"}:
        return f"pay keys {sorted(pay) if isinstance(pay, dict) else pay!r} are not [court, share]"
    stated = pay["court"]
    rpk = max(0, int(cfg.reward_prior_kings))
    kings = [report["king_after"], *list(report.get("prior_kings") or [])[:rpk]]
    want = []
    for i, k in enumerate(kings):
        hk = None if k["house"] else k["hotkey"]
        if hk is None:
            uid = None
        elif uid_of is not None:
            got = uid_of.get(hk)
            uid = got if isinstance(got, int) and not isinstance(got, bool) else None
        else:
            slot = stated[i] if i < len(stated) and isinstance(stated[i], dict) else {}
            got = slot.get("uid")
            uid = got if isinstance(got, int) and not isinstance(got, bool) else None
        burn = None if uid is not None else ("house_king" if hk is None else "deregistered")
        want.append({"digest": k["digest"], "hotkey": hk, "uid": uid, "burn_reason": burn})
    if stated != want:
        at = next((i for i, (g, w) in enumerate(zip(stated, want, strict=False)) if g != w),
                  min(len(stated), len(want)))
        return f"pay.court[{at}] is not the re-derived slot (KING_D, then prior_kings)"
    return None


# Chain mode (rev6.18 B2): the ported W7d chain rules' mismatch paths, by
# leading field, to their B3 code. All are alert-class: the four burn checks
# are re-derived per report above.
_CHAIN_PATH_CODES = (
    ("gate.results", "ld_bench"), ("windows", "ld_draw"), ("draw", "ld_draw"),
    ("entries", "ld_judged_set"), ("armed_", "ld_judged_set"), ("pool", "ld_snapshot"),
    ("scoring_method", "ld_scoring_method"),
)


def _chain_code(path: str) -> str:
    return next((c for p, c in _CHAIN_PATH_CODES if path.startswith(p)), "ld_chain")


def _chain_findings(report: dict, cfg, signer_hotkey: str, prior_reports, chain):
    """``chain`` = ``{"receipts": [lane-d-receipt/1 records, settlement order,
    ending with this report's], "states"?: {boundary: state bytes},
    "uid_of"?: {boundary: {hotkey: uid}}, "bench_rows"?: ...}``. The W7d
    rules (:mod:`cascade.audit.lane_d_chain`) over the reports
    ``prior_reports`` + this one: a list of ``(code, detail)`` for this
    report's boundary, or ``"transient"``."""
    from .lane_d_chain import MISMATCH, UNVERIFIABLE, replay_chain

    if not isinstance(chain, dict) or not isinstance(chain.get("receipts"), (list, tuple)):
        return [("ld_chain", "chain: no receipt records given")]
    b = int(report["boundary"])
    reports = {}
    for p in list(prior_reports or []):
        if isinstance(p, dict) and isinstance(p.get("boundary"), int):
            reports[p["boundary"]] = p
    reports[b] = report
    receipts = [r for r in chain["receipts"]
                if isinstance(r, dict) and isinstance(r.get("boundary"), int)
                and r["boundary"] <= b]
    if not receipts or receipts[-1]["boundary"] != b:
        return [("ld_chain", f"chain: the receipt records do not end at boundary {b}")]
    res = replay_chain(reports, receipts, cfg, signer_ss58=signer_hotkey,
                       uid_of=chain.get("uid_of"), states=chain.get("states"),
                       bench_rows=chain.get("bench_rows"))
    mine = res[-1]
    if mine.status == UNVERIFIABLE:
        if mine.reason == "signature_unverifiable":
            return "transient"
        return [("ld_chain", f"chain: unverifiable ({mine.reason})")]
    if mine.status != MISMATCH:
        return []
    by_code: dict[str, list[str]] = {}
    for p in mine.mismatches:
        by_code.setdefault(_chain_code(p), []).append(p)
    return [(code, "chain: mismatch at " + ", ".join(paths[:8]))
            for code, paths in by_code.items()]


def _host_problem(host, boundary: int, envs) -> str | None:
    """rev6.18 B5/B7: the signed ``host`` names an environment qualified at
    ``boundary`` with a GPU, driver and torch build it allows (an
    unreadable list is a finding too: the auditor cannot vouch for it)."""
    from ..shared.config.lane_d import ScoringEnvError, host_problem, load_scoring_envs

    if envs is None:
        try:
            envs = load_scoring_envs()
        except ScoringEnvError as e:
            return f"scoring host: cannot read the scoring environment list ({e})"
    why = host_problem(host, envs, int(boundary))
    return None if why is None else f"scoring host: {why}"


def check_lane_d(report: dict, cfg, *, signer_hotkey: str, prior_reports=None,
                 era_sentinel=_UNSET, pool_dirs=None, bench_rows=None, uid_of=None,
                 chain=None, max_channels=None, public_indexes=None,
                 scoring_envs=None, registries=None) -> CheckResult:
    """PASS on a genuine report; FAIL when the signature, ``rows_sha256``,
    a stated parameter or the verdict re-derived from the rows disagrees,
    or the crown's provenance does not hold (RV7 B2). rev6.18 B3: the FAIL
    detail is ``<code>: <detail>`` for the first failed check (codes in
    :data:`REFUSAL_CODES`; :func:`lane_d_findings` has every finding and its
    burn / alert class); a verifier that cannot run is a WARN
    ``ld_verifier_unavailable: ...``.

    ``prior_reports`` (chain mode, what W9 runs): the earlier signed reports
    the auditor holds, in any order; each
    each ``held_from`` must be shown by one that verifies under
    ``signer_hotkey``. ``era_sentinel``: the era's W-S1 receipt record
    (``{"suite", "block", "block_hash"}``) or ``None`` when W-S1 is unarmed;
    left unset, ``gate.sentinel`` is not pinned. ``pool_dirs``: snapshot
    directories the auditor holds; every snapshot a judged window names must
    be among them, valid, and give that window's record and eligibility
    (README rules 12-14); ``None`` skips those rules. ``bench_rows``: the
    W3b6b bound bench records (:func:`check_gate_rows`). ``max_channels``
    (rev6.18 A4, F2): ``[generator] max_channels`` at the boundary; every
    judged multichannel window's channel pick is re-derived with it
    (``ld_draw``; with ``pool_dirs`` also checked against the stored series,
    ``ld_snapshot``); ``None`` fails any multichannel window.
    ``public_indexes`` (rev6.18 A6, F3): ``{source: index dir}``, the auditor's
    copies of the public indexes; each named source's index is verified
    against the report's revision / ``index_sha256`` / ``files_sha256``
    (``ld_public_index``) and its draw re-derived from the index and the
    block hash (``ld_draw``); ``None`` checks the report's public block
    alone (pins, seed, constants).
    ``scoring_envs``
    (rev6.18 B5/B7): the scoring environment list a signed ``host`` is
    checked against at the report's boundary (default: the release's
    committed ``deploy/laned/scoring_envs.toml``; ``ld_host``, alert)."""
    f = lane_d_findings(report, cfg, signer_hotkey=signer_hotkey, prior_reports=prior_reports,
                        era_sentinel=era_sentinel, pool_dirs=pool_dirs, bench_rows=bench_rows,
                        uid_of=uid_of, chain=chain, max_channels=max_channels,
                        public_indexes=public_indexes, scoring_envs=scoring_envs,
                        registries=registries)
    if f.findings:
        code, detail = f.findings[0]
        return _fail(NAME, f"{code}: {detail}")
    if f.transient:
        return _warn(NAME, f"{TRANSIENT_CODE}: {f.transient}")
    return _ok(NAME, f"boundary {f.boundary}: {f.n_cohorts} cohort(s), {f.n_rows} rows "
                     f"re-derived")




def _absent_problem(record) -> str | None:
    """The first structure defect of an absent receipt record, or None."""
    if not isinstance(record, dict):
        return f"not an object ({type(record).__name__})"
    missing = [k for k in ABSENT_KEYS if k not in record]
    if missing:
        return f"missing {missing}"
    extra = sorted(str(k) for k in record if k not in ABSENT_KEYS)
    if extra:
        return f"unknown fields {extra}"
    if record["schema"] != RECEIPT_SCHEMA:
        return f"receipt schema {record['schema']!r} is not {RECEIPT_SCHEMA}"
    if record["status"] != ABSENT_STATUS:
        return f"status {record['status']!r} is not {ABSENT_STATUS!r}"
    reason = record["reason"]
    if not isinstance(reason, str) or reason not in ABSENT_REASONS:
        return f"reason {reason!r} is not one of {list(ABSENT_REASONS)}"
    b = record["boundary"]
    if isinstance(b, bool) or not isinstance(b, int) or b < 0:
        return f"boundary {b!r} is not a non-negative int"
    for k in ("prior_state_sha256", "posterior_state_sha256"):
        if not _is_hex64(record[k]):
            return f"{k} {record[k]!r} is not 64 lower-case hex"
    if record["prior_state_sha256"] != record["posterior_state_sha256"]:
        return "an absent settlement moves no state, but its prior != its posterior"
    return None


def check_lane_d_absent(record, cfg, *, boundary: int, previous_posterior_sha256: str,
                        report=None) -> CheckResult:
    """PASS exactly when ``record`` is a well-formed absent lane D receipt
    record, lane D judges the settlement at ``boundary`` (``cfg.active``),
    the record names that boundary, its prior is
    ``previous_posterior_sha256`` (the previous lane D receipt's posterior,
    or the genesis digest before the first settlement) and no ``report`` is
    given for the boundary (a published report contradicts the record).
    Otherwise FAIL. Pure and deterministic."""
    why = _absent_problem(record)
    if why:
        return _fail(ABSENT_NAME, f"absent record: {why}")
    at = record["boundary"]
    if isinstance(boundary, bool) or not isinstance(boundary, int) or at != boundary:
        return _fail(ABSENT_NAME, f"the absent record names boundary {at}, not {boundary!r}")
    if not cfg.active(boundary):
        return _fail(ABSENT_NAME, f"lane D does not judge the settlement at {boundary}")
    if record["prior_state_sha256"] != previous_posterior_sha256:
        return _fail(ABSENT_NAME, f"the absent record's state {record['prior_state_sha256']} "
                                  f"is not the previous posterior {previous_posterior_sha256!r}")
    if report is not None:
        return _fail(ABSENT_NAME, f"a lane D report is given for boundary {boundary}, which "
                                  "the record calls absent")
    return _ok(ABSENT_NAME, f"boundary {boundary}: lane D absent ({record['reason']}); "
                            "lane D's share burns")


__all__ = ["ALERT", "ALERT_TAG", "BURN", "CONFIRMATION_STAGE_PRESENT", "REFUSAL_CODES",
           "TRANSIENT_CODE", "LaneDFindings", "check_lane_d", "check_lane_d_absent",
           "lane_d_findings", "refusal_class", "window_refusal"]
