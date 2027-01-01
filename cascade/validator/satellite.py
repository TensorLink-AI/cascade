"""Satellite validator (DEC-CA-0058): replay the main validator's signed
receipts and set the vector the replay derives — no model, no pool, no torch.

The owner's MAIN validator (``[netconfig] owner_hotkey``, the same key that
signs the DEC-CA-0057 overlays) runs the full path and publishes one signed
receipt per settlement under ``receipts/<main>/round-<id>.json``. A satellite
walks those receipts oldest first and, for each one:

a. verifies the main validator's signature (``main-signature``);
b. fetches the trainer manifest the receipt names (``manifests/round-<id>
   .json``), verifies the trainer's signature, and checks the published text's
   sha256 equals the receipt's ``manifest_sha256`` and the embedded manifest
   equals the published one (``manifest-signature`` / ``manifest-fetch`` /
   ``manifest-digest``);
c. checks continuity: the trainer's hash chain (``prev_round_id`` /
   ``prev_manifest_sha256``), the receipt's ``state_prior_sha256`` against
   the previous receipt's ``state_post`` (king, tenure, court, ladder, lane-B/C
   slots and pending), and the lane-C pending chain
   (:func:`cascade.audit.checks.check_lane_c_chain`) (``continuity`` /
   ``lane_c_chain``);
d. re-derives everything else with the code ``cascade-audit`` runs
   (:func:`cascade.audit.main.audit_receipt`, tier 0 — the verdict, the cohort
   correction, the bench gate replayed from the TRAINER-SIGNED bench report
   — or, from ``[v2] bench_source_from_block`` (DEC-CA-0063), from the MAIN
   validator's own signed report the receipt binds (``bench-source``; a
   satellite never sweeps),
   the king check and ladder, lane-B/C payouts, the weight vector) under the
   config the receipt was judged under (its DEC-CA-0045 blocks and its
   owner-signed DEC-CA-0057 overlay), then rebuilds the weight vector itself
   (:func:`cascade.audit.checks.derive_weights`) and requires it to equal the
   recorded one (``weights-derive``);
e. at every weight push, checks each paid UID against its OWN metagraph: the
   hotkey registered at that UID must be one the receipt pays
   (``reward-uid``). Lane D's verified signed court (#913) is attributed
   apart: a lane D court uid registered to another hotkey burns lane D's
   share only (``lane_d_check_burn``), lanes A/B/C as derived.

All checks pass ⇒ the satellite sets the vector it derived through the chain
client's weight path (float32 → u16 quantisation, ``WEIGHT_RETRY_BLOCKS``
backoff). Any failure ⇒ it burns (``burn_uid``) while staying active and logs
the failing check at every push until a receipt replays cleanly — except
lane D (LANE_D_PLAN rev6.18 B1/B3): at a settlement lane D pays, the
satellite reads the lane D record (``lane-d/reports``, the receipt record
the round receipt embeds) and the audit's one lane D checker decides it
(the ``lane_d`` row, :func:`cascade.audit.checks.check_lane_d_pay`). A
``burn``-class failure burns lane D's share ONLY (lanes A/B/C are set as
derived; log tag ``lane_d_check_burn``); an ``alert``-class one is logged
(``lane_d_check_alert``) and the signed court stays paid. Lanes B and C
are scoped the same way (containment, owner 2026-11-24): a FAIL on a lane
B / lane C row (``lane_b``; ``lane_c``, ``lane_c_chain``, ``marketcast*``)
at a settlement that lane pays burns that lane's share ONLY (log tags
``lane_b_check_burn`` / ``lane_c_check_burn``); lane A and lane D are set
from the satellite's own derivation. Main silent ⇒
it re-asserts the last verified vector until ``[satellite] stale_after_blocks``
past that settlement's boundary, then burns until a new receipt verifies.

A check that cannot run (storage read failure, the bench report or overlay not
readable, no sr25519 verifier) is NOT a failure: the receipt is retried next
poll and the satellite keeps its current vector (the stale clock still runs).

What a satellite cannot detect: fabricated score rows. The rows are replayed,
not re-scored — that is the public reproduce audit's job (checkpoints are
public; ``cascade-audit`` tier 2 re-scores).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import logging
import math
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from ..shared.activation import ActivationRecord, ActivationStore
from ..shared.config import ChainConfig
from ..shared.config.satellite import SatelliteConfig, satellite_config
from .activation_mixin import ActivationMixin
from .weights import WEIGHT_RETRY_BLOCKS, WEIGHTS_RATE_LIMIT_BLOCKS

log = logging.getLogger("cascade.satellite")

FOLLOWING, HOLDING, BURNING = "following", "holding", "burning"
# Audit rows whose WARN means "could not verify" (not "verified with a
# caveat"): the receipt is retried, never accepted, while one of these warns.
UNVERIFIABLE_WARN = frozenset({"receipt-signature", "manifest-signature", "netconfig",
                               "bench-gate", "king-check-bench", "bench-source",
                               "bench-coverage", "calendar-launch"})


# Containment (owner 2026-11-24): audit rows owned by ONE of lanes B / C. A
# FAIL on one of them at a settlement that lane pays burns that lane's share
# only (log tag ``lane_b_check_burn`` / ``lane_c_check_burn``); lane A and
# lane D are set as derived. Everything else (lane A's rows, the sentinel —
# a lane A gate —, the netconfig row, signatures, continuity) still burns the
# whole vector.
LANE_ROWS = {"lane_b": "b", "lane_c": "c", "lane_c_chain": "c", "marketcast": "c",
             "lane_c_registrations": "c"}


def _lane_of_row(name: str) -> str | None:
    """``"b"`` / ``"c"`` for a lane-owned audit row (``marketcast:<kind>``
    spec instances are lane C's), else ``None``."""
    if name.startswith("marketcast:"):
        return "c"
    return LANE_ROWS.get(name)


def _lane_pays(cfg: ChainConfig, lane: str, boundary: int) -> bool:
    return bool((cfg.lane_b if lane == "b" else cfg.lane_c).active(int(boundary)))


def _lane_shares(cfg: ChainConfig, boundary: int) -> dict[str, float]:
    """Lane B's / lane C's allocations at ``boundary`` (0 when not paying)."""
    from ..shared.lane_c import lane_pool_shares

    b = cfg.lane_b if cfg.lane_b.active(boundary) else None
    c = cfg.lane_c if cfg.lane_c.active(boundary) else None
    d = cfg.lane_d if cfg.lane_d.active(boundary) else None
    try:
        sb, sc, _ = lane_pool_shares(b, c, d)
    except ValueError:
        return {"b": 0.0, "c": 0.0}
    return {"b": float(sb) if b is not None else 0.0, "c": float(sc) if c is not None else 0.0}


def within_lane_envelope(recorded: list[float], burned: list[float], *, burn_uid: int,
                         share: float) -> bool:
    """Containment attribution of a ``weights`` mismatch: True when the
    recorded vector differs from ``burned`` (the satellite's derivation with
    the suspect lanes' shares on ``burn_uid``) ONLY by up to ``share`` moved
    off ``burn_uid`` onto other uids — exactly what a wrong lane B / lane C
    payout can do. Every other uid's recorded weight is at least the derived
    one, and the excess sums to at most ``share``."""
    eps = 1e-9
    if len(recorded) != len(burned) or share <= 0.0:
        return False
    excess = 0.0
    for u, (r, w) in enumerate(zip(recorded, burned, strict=True)):
        if u == int(burn_uid):
            continue
        if float(r) < float(w) - eps:
            return False
        excess += float(r) - float(w)
    return excess <= float(share) + eps


class Transient(Exception):
    """A check could not run (storage, verifier). Retry; never a verdict."""


class _Gap(Exception):
    """The walk back from the newest receipt does not reach the anchor."""


@dataclass(frozen=True)
class Replay:
    """One receipt's replay. ``ok`` False ⇒ ``check`` names the first failing
    check. ``vector`` is the derived vector (None = the receipt records none,
    e.g. a gate rejection: the standing vector stays). ``advance`` False ⇒
    the receipt is not the main validator's (bad signature): the anchor does
    not move."""

    ok: bool
    check: str = ""
    detail: str = ""
    vector: list[float] | None = None
    burn_uid: int = 0
    attribution: dict = field(default_factory=dict)
    advance: bool = True
    # #913: when ``vector`` pays lane D's signed court, the same derivation
    # with lane D's share on ``burn_uid`` (lanes A/B/C identical); a lane D
    # payee the satellite's metagraph does not register burns to it.
    vector_d_burned: list[float] | None = None
    # owner 2026-12-01: the earlier boundary whose published lane D court
    # ``vector`` pays because the settlement's own lane D report was not yet
    # known (0 = its own court, or none): sync re-checks for the own report.
    lane_d_carried: int = 0


def _with_court_boundary(receipt, court_boundary: int):
    """``receipt`` with ``lane_d_court_boundary`` = ``court_boundary``, still
    verifying against the bytes the main validator signed (a satellite-side
    view for the audit's lane D reads; never published)."""
    body = getattr(receipt, "_received_body", None) or receipt.canonical_body()
    out = replace(receipt, lane_d_court_boundary=int(court_boundary))
    object.__setattr__(out, "_received_body", body)
    return out


def _carried_lane_d_record(receipt, cfg: ChainConfig, reader: Any):
    """Owner 2026-12-01 ("miners only stop getting paid when someone beats
    them"), the satellite side of the carry: the settlement's own lane D
    record is not published and the receipt names no carried court, so the
    newest record published at most ``[lane_d] court_carry_max_settlements``
    settlements back (:func:`~cascade.shared.config.lane_d.court_carry_boundaries`,
    the bound the main validator and the audit use) is read instead.
    ``(boundary, record)`` or ``(0, None)``. A read failure raises
    :class:`Transient`."""
    from ..audit.main import fetch_lane_d_record
    from ..shared.config.lane_d import court_carry_boundaries

    n = int(getattr(cfg.lane_d, "court_carry_max_settlements", 0) or 0)
    for b in court_carry_boundaries(cfg.round, int(receipt.epoch_start_block), n):
        try:
            rec = fetch_lane_d_record(_with_court_boundary(receipt, b), reader)
        except Exception as e:  # noqa: BLE001 — a read failure is retried, never a burn
            raise Transient(f"lane-d-fetch: {e}") from e
        if rec is not None:
            return b, rec
    return 0, None


def _fail(check: str, detail: str, *, advance: bool = True) -> Replay:
    return Replay(ok=False, check=check, detail=detail, advance=advance)


def pin_main_validator(cfg: ChainConfig, owner: str) -> ChainConfig:
    """``cfg`` with ``[manifest] validator_hotkey`` = the main validator, in
    the parsed config AND its raw table (an overlay rebuilds from raw)."""
    raw = json.loads(json.dumps(getattr(cfg, "raw", None) or {}))
    raw.setdefault("manifest", {})["validator_hotkey"] = owner
    return replace(cfg, raw=raw, manifest=replace(cfg.manifest, validator_hotkey=owner))


def _is_not_found(exc: BaseException) -> bool:
    from ..shared.hippius import ObjectNotFound

    return isinstance(exc, ObjectNotFound)


def _anchor_of(receipt) -> dict:
    return {
        "round_id": str(receipt.round_id),
        "boundary": int(receipt.epoch_start_block),
        "manifest_sha256": str(getattr(receipt, "manifest_sha256", "") or ""),
        "state_post": getattr(receipt, "state_post", None),
        "lane_c": (None if getattr(receipt, "lane_c", None) is None
                   else [dict(r) for r in receipt.lane_c]),
    }


def _attribution(receipt, lane_d_court: dict | None = None) -> dict:
    """Who the receipt pays: every hotkey its posterior state pays (plus the
    verdict's king) and the ``uid -> hotkey`` pairs the lane payout records
    pin explicitly. ``lane_d_court`` (#913): the ``{uid: hotkey}`` slots of
    lane D's verified signed court (KING_D, then prior kings) when the
    derived vector pays it; kept apart under ``"lane_d"`` so a lane D payee
    mismatch burns lane D's share only (:meth:`SatelliteRunner.desired`)."""
    from ..shared.settlement_state import paid_hotkeys

    paid = paid_hotkeys(getattr(receipt, "state_post", None))
    v = receipt.verdict
    if v is not None and v.king_hotkey:
        paid.add(str(v.king_hotkey))
    pinned: dict[str, str] = {}
    for pay in (receipt.lane_b_pay, getattr(receipt, "lane_c_pay", None)):
        for w in (pay or {}).get("wins", ()) or ():
            if w.get("hotkey") is not None and w.get("uid") is not None:
                pinned[str(int(w["uid"]))] = str(w["hotkey"])
                paid.add(str(w["hotkey"]))
    out = {"paid": sorted(paid), "pinned": pinned}
    if lane_d_court:
        out["lane_d"] = {str(int(u)): str(h) for u, h in sorted(lane_d_court.items())}
    return out


def lane_d_payee_problem(vector: list[float], burned: list[float], hotkeys: list[str],
                         attribution: dict) -> str | None:
    """#913: ``None`` when every uid lane D's part of ``vector`` pays (weight
    above ``burned``, the same vector with lane D's share burned) is
    registered on the satellite's own metagraph to the hotkey lane D's
    signed court names for it; else why not."""
    pins = {int(u): str(h) for u, h in (attribution.get("lane_d") or {}).items()}
    for u, (w, b) in enumerate(zip(vector, burned, strict=False)):
        if float(w) - float(b) <= 1e-12:
            continue
        if u not in pins:
            return f"uid {u} carries lane D weight but lane D's signed court names no hotkey for it"
        if u >= len(hotkeys):
            return f"lane D uid {u} is past the metagraph's {len(hotkeys)} uids"
        if str(hotkeys[u]) != pins[u]:
            return (f"lane D uid {u} is registered to {str(hotkeys[u])[:12]}…, lane D's signed "
                    f"court names {pins[u][:12]}…")
    return None


def check_reward_uids(vector: list[float], burn_uid: int, hotkeys: list[str],
                      attribution: dict) -> str | None:
    """DEC-CA-0058 §1e: ``None`` when every paid UID (weight > 0, not the
    burn UID) is registered on the satellite's own metagraph to a hotkey the
    receipt pays (and, for a lane win, to exactly the hotkey the payout
    record names); else why not."""
    paid = set(attribution.get("paid") or ())
    pinned = {int(u): str(h) for u, h in (attribution.get("pinned") or {}).items()}
    # #913: lane D's court slots (checked first by lane_d_payee_problem)
    lane_d = {int(u): str(h) for u, h in (attribution.get("lane_d") or {}).items()}
    for u, w in enumerate(vector):
        if w <= 0 or u == burn_uid:
            continue
        if u >= len(hotkeys):
            return f"uid {u} carries weight but the metagraph has only {len(hotkeys)} uids"
        hk = str(hotkeys[u])
        if u in pinned and pinned[u] != hk:
            return f"uid {u} is registered to {hk[:12]}…, the payout record names {pinned[u][:12]}…"
        if hk not in paid and lane_d.get(u) != hk:
            return f"uid {u} is registered to {hk[:12]}…, which the receipt does not pay"
    return None


def fit_vector(vector: list[float], n_uids: int) -> list[float] | None:
    """``vector`` resized to the metagraph's ``n_uids`` (zero-padded; a
    truncated tail must carry no weight, else None)."""
    v = [float(x) for x in vector]
    if len(v) <= n_uids:
        return v + [0.0] * (n_uids - len(v))
    if any(x > 0 for x in v[n_uids:]):
        return None
    return v[:n_uids]


# ── one receipt ──────────────────────────────────────────────────────────────


def sentinel_replay(receipt, cfg: ChainConfig, client=None) -> str | None:
    """LANE_D_PLAN §16 rule 1 / TS1: the sentinel suite this satellite judges
    the receipt's settlement with. ``None`` when the receipt records no draw.
    Otherwise the hash of the recorded block is read from the chain
    (``client.block_hash``): a readable hash must equal the recorded one and
    draw the recorded suite from ``cfg.v2.sentinel_suites`` (else
    ``ValueError``). An unreadable hash (no client, or ``ChainError``) replays
    the recorded suite, which must still be a configured suite."""
    from ..shared.chain import ChainError
    from ..shared.sentinel import check_record, verify_record

    record = getattr(receipt, "sentinel", None)
    if record is None:
        return None
    check_record(record, cfg)
    onchain: str | None = None
    if client is not None:
        try:
            onchain = str(client.block_hash(int(record["block"])))
        except ChainError as e:
            log.warning("round=%s sentinel block %s hash unreadable (%s); replaying the "
                        "recorded suite", receipt.round_id, record["block"], e)
    return verify_record(record, cfg, onchain)


def replay_receipt(receipt, cfg: ChainConfig, *, reader: Any, prev: dict | None,
                   client=None) -> Replay:
    """Replay one main-validator receipt (DEC-CA-0058 §1a-d) against the
    previous replayed receipt's anchor ``prev`` (None = this satellite's
    first receipt: continuity starts here). Raises :class:`Transient` when a
    check cannot run."""
    from ..audit.checks import (
        FAIL,
        LANE_D_ROW,
        WARN,
        check_lane_c_chain,
        derive_weights,
        ladder_prior_mismatch,
        lane_d_court_payees,
    )
    from ..audit.lane_d import TRANSIENT_CODE
    from ..audit.main import apply_receipt_overlay, audit_receipt, fetch_lane_d_record
    from ..shared.activation import apply_receipt_activation
    from ..shared.era import forfeited_hotkeys
    from ..shared.hippius import manifest_round_key
    from ..shared.manifest import load_manifest, verify_signature
    from ..shared.receipt import verify_receipt_signature
    from ..shared.settlement_state import state_digest

    owner = str(cfg.netconfig.owner_hotkey or "")
    rid = str(receipt.round_id)
    # a. the main validator's signature
    if not owner:
        return _fail("main-signature", "[netconfig] owner_hotkey is empty", advance=False)
    if str(receipt.validator_hotkey) != owner:
        return _fail("main-signature", f"signer {receipt.validator_hotkey[:12]}… is not the main "
                     f"validator {owner[:12]}…", advance=False)
    try:
        if not verify_receipt_signature(receipt, owner):
            return _fail("main-signature", "receipt signature does not verify against the main "
                         "validator", advance=False)
    except RuntimeError as e:          # SignatureVerifierUnavailable
        raise Transient(f"main-signature: cannot verify ({e})") from e
    # b. the trainer manifest it names
    trainer = str(cfg.manifest.trainer_hotkey or "")
    if not trainer:
        return _fail("manifest-signature", "[manifest] trainer_hotkey is unset")
    try:
        manifest = receipt.load_embedded_manifest()
    except (ValueError, KeyError) as e:
        return _fail("manifest-signature", f"embedded manifest unparseable: {e}")
    try:
        if not verify_signature(manifest, trainer):
            return _fail("manifest-signature", "embedded manifest is not signed by the trainer")
    except RuntimeError as e:
        raise Transient(f"manifest-signature: cannot verify ({e})") from e
    try:
        text = reader.get_text(manifest_round_key(rid))
    except Exception as e:  # noqa: BLE001
        if _is_not_found(e):
            return _fail("manifest-fetch", f"{manifest_round_key(rid)} is not published")
        raise Transient(f"manifest-fetch: {e}") from e
    want_sha = str(getattr(receipt, "manifest_sha256", "") or "")
    if not want_sha:
        return _fail("manifest-digest", "the receipt records no manifest_sha256")
    got_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if got_sha != want_sha:
        return _fail("manifest-digest", f"published manifest sha256 {got_sha[:12]}… != the "
                     f"receipt's {want_sha[:12]}…")
    try:
        published = load_manifest(text)
    except (ValueError, KeyError) as e:
        return _fail("manifest-digest", f"published manifest unparseable: {e}")
    if (published.canonical_body() != manifest.canonical_body()
            or published.signature != manifest.signature):
        return _fail("manifest-digest", "the embedded manifest differs from the published one")
    # the config the receipt was judged under (DEC-CA-0045 blocks, then the
    # owner-signed DEC-CA-0057 overlay it stamps)
    cfg_audit = pin_main_validator(cfg, owner)
    cfg_r = apply_receipt_activation(cfg_audit, receipt)
    cfg_r, nc_row = apply_receipt_overlay(receipt, cfg_r, store=reader)
    if nc_row is not None and nc_row.status == FAIL:
        return _fail("netconfig", nc_row.detail)
    if nc_row is not None and nc_row.status == WARN:
        raise Transient(f"netconfig: {nc_row.detail}")
    from ..shared.calendar_launch import calendar_rules_pending, receipt_calendar_config

    if calendar_rules_pending(cfg_r):

        if client is None:
            raise Transient("calendar-launch: chain connection or resolved from_block required")
        try:
            cfg_r = receipt_calendar_config(cfg_r, receipt, client)
        except Exception as exc:
            raise Transient(f"calendar-launch: {exc}") from exc
        cfg_audit = cfg_r
    # c. continuity
    scoped: dict[str, str] = {}       # lane -> the failed lane-owned check
    post = getattr(receipt, "state_post", None)
    if post is None:
        return _fail("continuity", "the receipt records no state_post")
    v = receipt.verdict
    if v is not None and post.get("king") != v.king_hotkey:
        return _fail("continuity", f"state_post king {post.get('king')!r} != the verdict's "
                     f"{v.king_hotkey!r}")
    if prev is not None:
        boundary, pb = int(receipt.epoch_start_block), int(prev["boundary"])
        if boundary <= pb:
            return _fail("continuity", f"boundary {boundary} is not after the previous "
                         f"receipt's {pb}")
        if manifest.prev_round_id and manifest.prev_round_id != prev["round_id"]:
            return _fail("continuity", f"manifest prev_round_id {manifest.prev_round_id} != the "
                         f"previous receipt's round {prev['round_id']}")
        if (manifest.prev_manifest_sha256 and prev.get("manifest_sha256")
                and manifest.prev_manifest_sha256 != prev["manifest_sha256"]):
            return _fail("continuity", "manifest prev_manifest_sha256 != the previous "
                         "receipt's manifest_sha256")
        want_prior = state_digest(prev.get("state_post"))
        got_prior = str(getattr(receipt, "state_prior_sha256", "") or "")
        if got_prior == want_prior:
            # the ladder record's prior key-slash state (DEC-CA-0055 escalating
            # slash) is the previous posterior's — the audit replays the step
            # from it, so it must be bound here
            why = ladder_prior_mismatch((getattr(receipt, "emission", None) or {}).get("ladder"),
                                        prev.get("state_post"))
            if why:
                return _fail("continuity", why)
        else:
            # DEC-CA-0048 forfeiture moves the throne on the BLOCK clock between
            # settlements: the one settlement that first meets the gate may
            # legitimately start from a different state.
            if not (forfeited_hotkeys(cfg_r.scoring, boundary)
                    and not forfeited_hotkeys(cfg_r.scoring, pb)):
                return _fail("continuity", f"prior state {got_prior[:12] or 'absent'} != the "
                             f"previous receipt's posterior {want_prior[:12]}…")
            log.warning("round=%s prior state differs from round %s's posterior across the "
                        "DEC-CA-0048 forfeiture gate; accepted", rid, prev["round_id"])
        prev_ns = SimpleNamespace(round_id=prev["round_id"], epoch_start_block=pb,
                                  lane_c=prev.get("lane_c"))
        row = check_lane_c_chain([prev_ns, receipt], cfg_r)
        if row.status == FAIL:
            if not _lane_pays(cfg_r, "c", boundary):
                return _fail("lane_c_chain", row.detail)
            scoped["c"] = f"lane_c_chain: {row.detail}"
    else:
        log.warning("round=%s: first receipt this satellite replays — continuity is "
                    "anchored here", rid)
    # LANE_D_PLAN §16: a recorded sentinel draw is verified against the era
    # block's hash (or replayed when the hash is unreadable); a receipt with
    # no draw skips this. The audit's ``sentinel`` row below checks the
    # record is present exactly when the era is armed, and replays the gate
    # and king check with the recorded suite.
    try:
        sentinel_replay(receipt, cfg_r, client)
    except ValueError as e:
        return _fail("sentinel", str(e))
    # rev6.18 B1: at a settlement lane D pays, its record (the signed report
    # and its receipt record) is read once and checked by the audit's one
    # lane D checker (audit_receipt -> check_lane_d); a failure burns lane
    # D's share only.
    pays_d = cfg_r.lane_d.active(int(receipt.epoch_start_block))
    lane_d = None
    if pays_d:
        try:
            lane_d = fetch_lane_d_record(receipt, reader)
        except Exception as e:  # noqa: BLE001 — a read failure is retried, never a burn
            raise Transient(f"lane-d-fetch: {e}") from e
        if lane_d is None and not int(getattr(receipt, "lane_d_court_boundary", 0) or 0):
            # owner 2026-12-01: the settlement's report is not published yet;
            # the newest published court within the bound is paid meanwhile
            cb, carried_rec = _carried_lane_d_record(receipt, cfg_r, reader)
            if carried_rec is not None:
                log.warning("round=%s lane D report at %d not published; carrying the "
                            "court published at %d", rid, int(receipt.epoch_start_block), cb)
                receipt, lane_d = _with_court_boundary(receipt, cb), carried_rec
    d_carried = int(getattr(receipt, "lane_d_court_boundary", 0) or 0) if pays_d else 0
    # d. the audit's tier-0 re-derivation (verdict, cohort, bench gate from the
    # trainer-signed report, king check / ladder, lane payouts, weights)
    rows = audit_receipt(receipt, cfg_audit, tier=0, client=None,
                         netconfig_store=reader, bench_store=reader, lane_d=lane_d)
    lane_d_burn = ""
    weights_fail = None
    boundary_r = int(receipt.epoch_start_block)
    for r in rows:
        if r.name == LANE_D_ROW:
            if r.status == FAIL:
                lane_d_burn = r.detail
            continue
        if r.status != FAIL:
            continue
        lane = _lane_of_row(r.name)
        if lane is not None and _lane_pays(cfg_r, lane, boundary_r):
            scoped.setdefault(lane, f"{r.name}: {r.detail}")
            continue
        if r.name == "weights":
            # the recorded vector carries the failed lane's part; decided
            # below once every lane-owned row is known
            weights_fail = r
            continue
        return _fail(r.name, r.detail)
    if weights_fail is not None and not scoped:
        # containment: a weights mismatch that lies wholly inside lane B's /
        # lane C's share (a payout bug, not a lane A one) burns those lanes
        # only; anything else still burns the whole vector
        shares = _lane_shares(cfg_r, boundary_r)
        got_w = [float(w) for w in receipt.weights or ()]
        for cand in (("b",), ("c",), ("b", "c")):
            if not all(shares[x] > 0.0 for x in cand):
                continue
            vec_l, why_l = derive_weights(
                receipt, cfg_r, lane_d=lane_d if pays_d and not lane_d_burn else None,
                burn_lanes=frozenset(cand))
            if vec_l is not None and within_lane_envelope(
                    got_w, vec_l, burn_uid=int(cfg_r.scoring.burn_uid),
                    share=sum(shares[x] for x in cand)):
                for x in cand:
                    scoped[x] = f"weights: {weights_fail.detail}"
                break
        else:
            return _fail(weights_fail.name, weights_fail.detail)
    for r in rows:
        if r.status != WARN:
            continue
        if r.name in UNVERIFIABLE_WARN or (r.name == LANE_D_ROW
                                           and r.detail.startswith(TRANSIENT_CODE)):
            raise Transient(f"{r.name}: {r.detail}")
    for r in rows:
        if r.name == LANE_D_ROW and r.status == WARN:
            log.warning("lane_d_check_alert round=%s %s", rid, r.detail)
    burn = int(cfg_r.scoring.burn_uid)
    if not receipt.weights:
        return Replay(ok=True, vector=None, burn_uid=burn, attribution=_attribution(receipt))
    # a lane D record the lane_d row refused is dropped: derive_weights then
    # burns lane D's share (lane_d_record_missing), lanes A/B/C unchanged
    vec, why = derive_weights(receipt, cfg_r,
                              lane_d=lane_d if pays_d and not lane_d_burn else None,
                              burn_lanes=frozenset(scoped))
    if vec is None:
        return _fail("weights-derive", why)
    if d_carried and not lane_d_burn and not why:
        # the carried court verified; once the settlement's own report is
        # published and verifies, its court is paid instead (the main
        # validator's re-asserts switch the same way)
        own = _with_court_boundary(receipt, 0)
        try:
            own_rec = fetch_lane_d_record(own, reader)
        except Exception as e:  # noqa: BLE001 — keep the carried court, retried by sync
            log.info("round=%s own lane D record unreadable yet (%s)", rid, e)
            own_rec = None
        if own_rec is not None:
            own_vec, own_why = derive_weights(own, cfg_r, lane_d=own_rec,
                                              burn_lanes=frozenset(scoped))
            if own_vec is not None and not own_why:
                twin, _ = derive_weights(own, cfg_r, lane_d=None, burn_lanes=frozenset(scoped))
                log.info("round=%s lane D: the settlement's own court is published; paying "
                         "it instead of the court carried from %d", rid, d_carried)
                return Replay(ok=True, vector=list(own_vec), burn_uid=int(cfg_r.scoring.burn_uid),
                              attribution=_attribution(own, lane_d_court_payees(own_rec)),
                              vector_d_burned=None if twin is None else list(twin))

    def _paid(v: list[float]) -> Replay:
        """``v`` set; when it pays lane D's verified court (#913) the court's
        payees join the attribution and the lane-D-burned twin rides along."""
        if not (pays_d and not lane_d_burn and not why):
            return Replay(ok=True, vector=list(v), burn_uid=burn,
                          attribution=_attribution(receipt))
        twin, _ = derive_weights(receipt, cfg_r, lane_d=None, burn_lanes=frozenset(scoped))
        return Replay(ok=True, vector=list(v), burn_uid=burn,
                      attribution=_attribution(receipt, lane_d_court_payees(lane_d)),
                      vector_d_burned=None if twin is None else list(twin),
                      lane_d_carried=d_carried)

    if scoped:
        # containment: the failed lane's share burns; lane A (and lane D,
        # as derived above) are set from the satellite's own derivation —
        # the recorded vector is not compared, it carries the faulty part
        for lane, detail in sorted(scoped.items()):
            log.warning("lane_%s_check_burn round=%s lane %s's share burns to uid %d, the "
                        "other lanes as derived: %s", lane, rid, lane.upper(), burn, detail)
        if weights_fail is not None:
            log.warning("round=%s weights row (expected with a failed lane): %s", rid,
                        weights_fail.detail)
        if pays_d and why:
            log.warning("lane_d_check_burn round=%s lane D's share burns to uid %d: %s", rid,
                        burn, lane_d_burn or why)
        return _paid(vec)
    if pays_d and why:
        # lane D's share burns; lanes A/B/C were compared by the audit's
        # weights row, so the vector set is the derived one
        log.warning("lane_d_check_burn round=%s lane D's share burns to uid %d, lanes A/B/C "
                    "unchanged: %s", rid, burn, lane_d_burn or why)
        return Replay(ok=True, vector=list(vec), burn_uid=burn,
                      attribution=_attribution(receipt))
    got = [float(w) for w in receipt.weights]
    bad = [u for u, (a, b) in enumerate(zip(vec, got, strict=True))
           if not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)]
    if bad:
        return _fail("weights-derive", f"uid {bad[0]}: derived {vec[bad[0]]} != recorded "
                     f"{got[bad[0]]}")
    return _paid(vec)


# ── storage ──────────────────────────────────────────────────────────────────


class StoreReader:
    """``get_text`` over the manifest-bucket store (``open_manifest_store``,
    so the R2 / HF fallbacks apply), opened lazily."""

    def __init__(self, cfg: ChainConfig, store: Any = None) -> None:
        self.cfg = cfg
        self._store = store

    def get_text(self, key: str) -> str:
        if self._store is None:
            from ..shared.hippius import open_manifest_store

            self._store = open_manifest_store(self.cfg.storage)
        return self._store.get_text(key)


# ── persisted state ──────────────────────────────────────────────────────────


@dataclass
class SatelliteState:
    """``anchor``: the last receipt replayed (verified or failed) — the next
    one must chain from it. ``vector`` / ``burn_uid`` / ``attribution``: the
    last VERIFIED vector and who it pays; ``verified_*``: its receipt.
    ``failing*``: the failing check of the last replayed receipt ("" = it
    replayed cleanly)."""

    anchor: dict | None = None
    vector: list[float] | None = None
    burn_uid: int = 0
    attribution: dict = field(default_factory=dict)
    vector_d_burned: list[float] | None = None
    verified_round: str = ""
    verified_boundary: int = 0
    failing: str = ""
    failing_detail: str = ""
    failing_round: str = ""
    # owner 2026-12-01: the verified vector pays the lane D court carried from
    # this earlier boundary (0 = none); ``lane_d_prev_anchor`` is the anchor
    # its receipt replayed against, so sync can replay it again once the
    # settlement's own lane D report is published.
    lane_d_carried: int = 0
    lane_d_prev_anchor: dict | None = None

    def to_json(self) -> str:
        return json.dumps(self.__dict__, sort_keys=True, indent=2)

    @classmethod
    def from_json(cls, text: str) -> SatelliteState:
        obj = json.loads(text)
        return cls(**{k: obj[k] for k in cls.__dataclass_fields__ if k in obj})


def _load_state(path: Path) -> SatelliteState:
    from ..shared.atomic import read_text_with_backup

    st, source = read_text_with_backup(path, SatelliteState.from_json)
    if source == "absent":
        return SatelliteState()
    if st is None:
        raise RuntimeError(f"satellite state {path} (and .bak) does not parse")
    return st


# ── the runner ───────────────────────────────────────────────────────────────


@dataclass
class SatelliteRunner(ActivationMixin):
    """The satellite loop. Reuses :class:`ActivationMixin` as is, so a
    satellite posts its DEC-CA-0045 / DEC-CA-0057 readiness note exactly like a
    full validator (same tally, same note, its own persisted records)."""

    cfg: ChainConfig
    state_dir: Path
    reader: Any = None
    sat: SatelliteConfig = field(default_factory=SatelliteConfig)
    state: SatelliteState = field(default_factory=SatelliteState)
    hotkey: str = ""
    # ActivationMixin's attributes (no Cascade controller, no overlay view)
    cascade: Any = None
    netconfig: Any = None
    activation_store: ActivationStore | None = None
    _activation: ActivationRecord = field(default_factory=ActivationRecord, repr=False)
    _activation_tally: Any = field(default=None, repr=False)
    _signal_hotkey: str = field(default="", repr=False)
    _signal_sent: str = field(default="", repr=False)
    _forfeit: ActivationRecord = field(default_factory=ActivationRecord, repr=False)
    _forfeit_tally: Any = field(default=None, repr=False)
    _margin_v2: ActivationRecord = field(default_factory=ActivationRecord, repr=False)
    _margin_v2_tally: Any = field(default=None, repr=False)
    _prelaunch: ActivationRecord = field(default_factory=ActivationRecord, repr=False)
    _prelaunch_tally: Any = field(default=None, repr=False)
    _image_decoupled: ActivationRecord = field(default_factory=ActivationRecord, repr=False)
    _image_decoupled_tally: Any = field(default=None, repr=False)
    # DEC-CA-0068 shared ladder: its own record + tally, exactly as the full
    # validator (loop.py) declares them (#790 — without them the mixin's
    # startup raised AttributeError and the satellite never cast the vote).
    _shared_ladder: ActivationRecord = field(default_factory=ActivationRecord, repr=False)
    _shared_ladder_tally: Any = field(default=None, repr=False)
    _cfg_base: Any = field(default=None, repr=False)
    _settlement_block: int | None = field(default=None, repr=False)
    _netconfig_now: int | None = field(default=None, repr=False)
    # weight push bookkeeping
    _last_weight_block: int | None = field(default=None, repr=False)
    _last_pushed: list[float] | None = field(default=None, repr=False)
    _weight_retry_from: int | None = field(default=None, repr=False)
    _mode: str = field(default=BURNING, repr=False)
    _caught_up: bool = field(default=False, repr=False)
    _push_failing: str = field(default="", repr=False)

    @property
    def owner(self) -> str:
        return str(self.cfg.netconfig.owner_hotkey or "")

    @property
    def state_path(self) -> Path:
        return Path(self.state_dir) / "satellite_state.json"

    def _persist(self) -> None:
        from ..shared.atomic import write_text_atomic

        try:
            write_text_atomic(self.state_path, self.state.to_json(), backup=True)
        except OSError as e:
            log.warning("satellite state not written (%s)", e)

    # ── receipts ──

    def _fetch_receipt(self, key: str):
        from ..shared.receipt import load_receipt

        return load_receipt(self.reader.get_text(key))

    def _prev_round_id(self, receipt) -> str:
        """The settlement before ``receipt``: the trainer's signed hash link,
        else the main validator's newest earlier entry in the receipt index."""
        prev = str((receipt.manifest or {}).get("prev_round_id") or "")
        if prev:
            return prev
        from ..shared.hippius import RECEIPT_INDEX_KEY

        try:
            doc = json.loads(self.reader.get_text(RECEIPT_INDEX_KEY))
        except Exception:  # noqa: BLE001 — no index: the gap is reported by the caller
            return ""
        rows = [r for r in (doc.get("rounds") or []) if isinstance(r, dict)
                and str(r.get("validator_hotkey") or "") == self.owner
                and int(r.get("epoch_start_block", 0) or 0) < int(receipt.epoch_start_block)]
        if not rows:
            return ""
        return str(max(rows, key=lambda r: int(r.get("epoch_start_block", 0)))["round_id"])

    def _pending(self, latest) -> list:
        """The receipts after the anchor up to ``latest``, oldest first."""
        from ..shared.hippius import receipt_round_key

        anchor = self.state.anchor
        if anchor is None:
            return [latest]
        out, cur = [latest], latest
        for _ in range(int(self.sat.max_walk)):
            if int(cur.epoch_start_block) <= int(anchor["boundary"]):
                raise _Gap(f"walked back to round {cur.round_id} (block "
                           f"{cur.epoch_start_block}) without meeting round "
                           f"{anchor['round_id']}")
            prev_id = self._prev_round_id(cur)
            if not prev_id:
                raise _Gap(f"round {cur.round_id} names no previous settlement")
            if prev_id == anchor["round_id"]:
                return list(reversed(out))
            try:
                cur = self._fetch_receipt(receipt_round_key(prev_id, self.owner))
            except Exception as e:  # noqa: BLE001
                if _is_not_found(e):
                    raise _Gap(f"the main validator published no receipt for round "
                               f"{prev_id}") from e
                raise Transient(f"receipt read: {e}") from e
            out.append(cur)
        raise _Gap(f"more than {self.sat.max_walk} receipts since round {anchor['round_id']}")

    def _record_failure(self, rid: str, check: str, detail: str) -> None:
        st = self.state
        if (st.failing, st.failing_round) != (check, rid):
            log.error("round=%s FAILED %s: %s — burning until a receipt replays cleanly",
                      rid, check, detail)
        st.failing, st.failing_detail, st.failing_round = check, detail, rid

    def sync(self, client=None) -> None:
        """Read the main validator's newest receipt and replay every receipt
        since the anchor, oldest first. Never raises."""
        from ..shared.hippius import receipt_latest_key

        self._caught_up = False
        try:
            latest = self._fetch_receipt(receipt_latest_key(self.owner))
        except Exception as e:  # noqa: BLE001 — silent or unreadable: hold
            log.info("main validator receipt unavailable (%s)", e)
            return
        anchor = self.state.anchor
        if anchor is not None and str(latest.round_id) == anchor["round_id"]:
            self._caught_up = not self.state.failing
            if self.state.lane_d_carried and not self.state.failing:
                self._recheck_carried_court(latest, client)
            return
        try:
            chain = self._pending(latest)
        except Transient as e:
            log.warning("receipt walk deferred (%s); retrying next poll", e)
            return
        except _Gap as e:
            self._record_failure(str(latest.round_id), "continuity", str(e))
            self._persist()
            return
        for receipt in chain:
            rid = str(receipt.round_id)
            prev_anchor = self.state.anchor
            try:
                res = replay_receipt(receipt, self.cfg, reader=self.reader,
                                     prev=self.state.anchor, client=client)
            except Transient as e:
                log.warning("round=%s not verifiable yet (%s); retrying next poll", rid, e)
                break
            except Exception as e:  # noqa: BLE001 — a replay crash is a failure, not a pass
                res = _fail("replay", f"{type(e).__name__}: {e}")
            if not res.advance:
                self._record_failure(rid, res.check, res.detail)
                break
            self.state.anchor = _anchor_of(receipt)
            if not res.ok:
                self._record_failure(rid, res.check, res.detail)
                continue
            if self.state.failing:
                log.warning("round=%s replays cleanly — resuming after %s on round %s",
                            rid, self.state.failing, self.state.failing_round)
            st = self.state
            st.failing = st.failing_detail = st.failing_round = ""
            st.verified_round, st.verified_boundary = rid, int(receipt.epoch_start_block)
            if res.vector is not None:
                st.vector, st.burn_uid, st.attribution = res.vector, res.burn_uid, res.attribution
                st.vector_d_burned = res.vector_d_burned
            st.lane_d_carried = int(res.lane_d_carried) if res.vector is not None else 0
            st.lane_d_prev_anchor = prev_anchor if st.lane_d_carried else None
            log.info("round=%s verified (%s)", rid,
                     "vector derived" if res.vector is not None else "no vector recorded; "
                     "the standing vector stays")
        else:
            self._caught_up = not self.state.failing
        self._persist()

    def _recheck_carried_court(self, latest, client=None) -> None:
        """Owner 2026-12-01: the verified vector pays a carried lane D court;
        once the settlement's own lane D report is published, replay the same
        receipt again so its own court is paid (the main validator's
        re-asserts switch the same way). Never raises."""
        from ..audit.main import LANE_D_REPORT_KEY

        st = self.state
        try:
            self.reader.get_text(LANE_D_REPORT_KEY.format(
                boundary=int(latest.epoch_start_block)))
        except Exception:  # noqa: BLE001 — not published yet (or unreadable): next poll
            return
        try:
            res = replay_receipt(latest, self.cfg, reader=self.reader,
                                 prev=st.lane_d_prev_anchor, client=client)
        except Exception as e:  # noqa: BLE001 — keep the carried court, retried next poll
            log.info("round=%s lane D own-court re-check deferred (%s)", latest.round_id, e)
            return
        if not res.ok or res.vector is None or res.lane_d_carried:
            return
        st.vector, st.burn_uid, st.attribution = res.vector, res.burn_uid, res.attribution
        st.vector_d_burned = res.vector_d_burned
        st.lane_d_carried, st.lane_d_prev_anchor = 0, None
        log.info("round=%s lane D: switched from the carried court to the settlement's own",
                 latest.round_id)
        self._persist()

    # ── weights ──

    def desired(self, *, now_block: int, hotkeys: list[str]) -> tuple[list[float], str, str]:
        """``(vector, mode, why)`` for a push at ``now_block``."""
        from ..shared.chain import decayed_share_vector
        from ..shared.config import effective_epoch_blocks

        n = len(hotkeys)
        burn = int(self.cfg.scoring.burn_uid)
        burn_vec = decayed_share_vector([], n, decay=self.cfg.scoring.king_decay, burn_uid=burn)
        st = self.state
        self._push_failing = ""
        if st.failing:
            return burn_vec, BURNING, f"{st.failing} failed on round {st.failing_round}"
        if st.vector is None:
            return burn_vec, BURNING, "no verified receipt yet"
        age = int(now_block) - int(st.verified_boundary)
        if age > int(self.sat.stale_after_blocks):
            return burn_vec, BURNING, (f"main validator silent: {age} blocks since round "
                                       f"{st.verified_round} > stale_after_blocks="
                                       f"{self.sat.stale_after_blocks}")
        src, attribution = st.vector, st.attribution
        if st.vector_d_burned is not None and attribution.get("lane_d"):
            # #913: lane D's court payees against this satellite's metagraph;
            # a mismatch burns lane D's share ONLY (lanes A/B/C as derived)
            why_d = lane_d_payee_problem(st.vector, st.vector_d_burned, hotkeys, attribution)
            if why_d is not None:
                log.warning("lane_d_check_burn round=%s lane D's share burns to uid %d, lanes "
                            "A/B/C unchanged: reward-uid: %s", st.verified_round, st.burn_uid,
                            why_d)
                src = st.vector_d_burned
                attribution = {k: v for k, v in attribution.items() if k != "lane_d"}
        vec = fit_vector(src, n)
        why = (check_reward_uids(src, st.burn_uid, hotkeys, attribution)
               if vec is not None else f"vector has weight past the metagraph's {n} uids")
        if why is not None:
            self._push_failing = "reward-uid"
            return burn_vec, BURNING, f"reward-uid: {why}"
        grid = int(effective_epoch_blocks(self.cfg.round, int(now_block)))
        mode = FOLLOWING if (self._caught_up and age <= 2 * grid) else HOLDING
        return vec, mode, f"round {st.verified_round}"

    def push(self, client: Any, *, now_block: int) -> bool:
        """Set the desired vector when it changed or the re-assert interval
        elapsed (never inside the retry backoff or the chain's rate limit).
        True when a push was accepted."""
        try:
            hotkeys = [str(h) for h in client.registered_hotkeys()]
        except Exception as e:  # noqa: BLE001
            log.warning("metagraph read failed (%s); push skipped", e)
            return False
        vec, mode, why = self.desired(now_block=now_block, hotkeys=hotkeys)
        self._mode = mode
        last = self._last_weight_block
        if last is not None and now_block - last < WEIGHTS_RATE_LIMIT_BLOCKS:
            return False
        interval = max(int(self.cfg.validator.weight_set_interval_blocks),
                       WEIGHTS_RATE_LIMIT_BLOCKS)
        due = last is None or vec != self._last_pushed or now_block - last >= interval
        if not due:
            return False
        if (self._weight_retry_from is not None
                and now_block - self._weight_retry_from < WEIGHT_RETRY_BLOCKS):
            return False
        if mode == BURNING:
            log.warning("BURNING to uid %d at block %d: %s", self.cfg.scoring.burn_uid,
                        now_block, why)
        try:
            ok = client.set_weight_vector(list(vec))
        except Exception as e:  # noqa: BLE001 — retried after WEIGHT_RETRY_BLOCKS
            log.warning("weight set failed (%s); retrying in %d blocks", e, WEIGHT_RETRY_BLOCKS)
            ok = False
        if ok is False:
            self._weight_retry_from = int(now_block)
            return False
        self._weight_retry_from = None
        self._last_weight_block, self._last_pushed = int(now_block), list(vec)
        log.info("weights set (%s, %s): %s", mode, why,
                 {u: round(w, 4) for u, w in enumerate(vec) if w > 0})
        return True

    # ── status ──

    def status(self, now_block: int | None = None) -> dict:
        from ..shared.netconfig import out_of_bounds_report

        st = self.state
        oob = out_of_bounds_report()      # #891: in-force keys at the release value
        return {
            **({"netconfig_out_of_bounds": oob} if oob else {}),
            "hotkey": self.hotkey, "main_validator": self.owner, "mode": self._mode,
            "block": now_block, "last_verified_round": st.verified_round,
            "last_verified_boundary": st.verified_boundary,
            "last_failing_check": st.failing or self._push_failing,
            "last_failing_detail": st.failing_detail, "last_failing_round": st.failing_round,
            "stale_after_blocks": int(self.sat.stale_after_blocks),
        }

    def write_status(self, now_block: int | None = None) -> dict:
        from ..shared.atomic import write_text_atomic

        doc = self.status(now_block)
        name = f"satellite-{self.hotkey or 'local'}.json"
        try:
            write_text_atomic(Path(self.state_dir) / "status" / name,
                              json.dumps(doc, sort_keys=True, indent=2))
        except OSError as e:
            log.debug("status not written (%s)", e)
        log.info("satellite status: mode=%s last_verified=%s failing=%s", doc["mode"],
                 doc["last_verified_round"] or "-", doc["last_failing_check"] or "-")
        return doc

    # ── loop ──

    def poll(self, client: Any) -> dict:
        """One pass: readiness note, receipts, weights, status."""
        now = int(client.current_block())
        with contextlib.suppress(Exception):   # activation never disturbs the replay
            self._activation_tick(client)
        self.sync(client=client)
        self.push(client, now_block=now)
        return self.write_status(now)

    def activation_startup(self, client: Any) -> None:
        """Best-effort activation startup — except the DEC-CA-0067 note-budget
        refusal, which stops the satellite (it votes like a validator)."""
        from .activation_mixin import ActivationStartupRefused

        try:
            self._activation_startup(client)
        except ActivationStartupRefused:
            raise
        except Exception as e:  # noqa: BLE001 — activation never disturbs the replay
            log.warning("satellite activation startup failed (%s); retried by the tick", e)

    def run_forever(self, client: Any) -> None:  # pragma: no cover — live loop
        self.activation_startup(client)
        while True:
            try:
                self.poll(client)
            except Exception:  # noqa: BLE001 — the loop must survive any one pass
                log.exception("satellite poll failed; retrying")
            time.sleep(int(self.sat.poll_seconds))


def build_satellite(cfg: ChainConfig, *, state_dir: Path, reader: Any = None,
                    hotkey: str = "") -> SatelliteRunner:
    """A runner with its persisted state, activation records and (when the
    owner key is set) its own read-only-applied, signalling overlay resolver."""
    state_dir = Path(state_dir)
    reader = reader if reader is not None else StoreReader(cfg)
    netconfig = None
    if cfg.netconfig.enabled:
        from ..shared.netconfig import NetConfigResolver

        netconfig = NetConfigResolver(cfg, state_path=state_dir / "netconfig_state.json",
                                      store=reader, signal=True)
    return SatelliteRunner(
        cfg=cfg, state_dir=state_dir, reader=reader, sat=satellite_config(cfg),
        state=_load_state(state_dir / "satellite_state.json"), hotkey=hotkey,
        netconfig=netconfig,
        activation_store=ActivationStore(state_dir / "activation_state.json"))


# ── CLI ──────────────────────────────────────────────────────────────────────


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="cascade-satellite",
                                description="cascade satellite validator (DEC-CA-0058).")
    p.add_argument("--chain-toml", type=Path, default=None)
    p.add_argument("--network", default="finney")
    p.add_argument("--history-network", default="archive",
                   help="chain endpoint for reads at a PAST block the --network node pruned "
                        "(retried there once; never writes / head reads). 'none' disables")
    p.add_argument("--wallet-name", default=None)
    p.add_argument("--wallet-hotkey", default=None)
    p.add_argument("--wallet-path", default=None)
    p.add_argument("--state-dir", type=Path, default=None,
                   help="Where the satellite keeps its state and status (default: the "
                        "directory of [validator] state_db_path).")
    p.add_argument("--once", action="store_true", help="Run one poll and exit.")
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p


def run_from_args(args: argparse.Namespace) -> int:
    from ..shared.chain import ChainClient
    from ..shared.config import load_chain_config

    cfg = load_chain_config(args.chain_toml)
    if not cfg.netconfig.owner_hotkey:
        print("[netconfig] owner_hotkey (the main validator) is empty", file=sys.stderr)
        return 2
    if not cfg.manifest.trainer_hotkey:
        print("[manifest] trainer_hotkey is empty", file=sys.stderr)
        return 2
    if args.wallet_name is None or args.wallet_hotkey is None:
        print("--wallet-name and --wallet-hotkey are required", file=sys.stderr)
        return 2
    state_dir = (getattr(args, "state_dir", None) or getattr(args, "cache_dir", None)
                 or Path(cfg.validator.state_db_path).parent)
    client = ChainClient.from_config(cfg, network=args.network, wallet_name=args.wallet_name,
                                     wallet_hotkey=args.wallet_hotkey,
                                     wallet_path=args.wallet_path,
                                     history_network=getattr(args, "history_network",
                                                             "archive"))
    hotkey = str(client.hotkey_ss58() or "")
    runner = build_satellite(cfg, state_dir=Path(state_dir), hotkey=hotkey)
    from ..shared.logging_util import restore_cascade_logging

    restore_cascade_logging(args.log_level)
    log.info("satellite up: netuid=%s main validator %s, stale after %d blocks", cfg.netuid,
             runner.owner, runner.sat.stale_after_blocks)
    if getattr(args, "once", False):
        runner.activation_startup(client)
        print(json.dumps(runner.poll(client), indent=2, sort_keys=True))
        return 0
    runner.run_forever(client)
    return 0


def main(argv: list[str] | None = None) -> int:
    # DEC-CA-0067: the satellite signals and tallies the v2b vote — a config
    # whose pinned feature is missing or wrong refuses to load
    from ..shared.config.loader import allow_missing_shared_ladder, require_vote_pin

    require_vote_pin()
    # DEC-CA-0068: a satellite never draws windows — a config without the
    # shared ladder only skips that vote (logged), a wrong one still refuses
    allow_missing_shared_ladder()
    from ..shared.env import load_env_files

    load_env_files()
    args = _build_parser().parse_args(argv)
    logging.basicConfig(level=args.log_level,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return run_from_args(args)


if __name__ == "__main__":
    raise SystemExit(main())
