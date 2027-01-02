"""Stake-weighted adoption of the dual-read lane D checker (owner 2027-01-02,
the source-registry migration; docs/LANE_D_REGISTRY_MIGRATION.md).

``python -P -m cascade.laned.registry_adoption --attestations A.json
[--metagraph M.json | --network finney --netuid 91] [--history H.jsonl]
[--era-blocks 3600] [--dormant-after-blocks 7200]``

Read-only toward the chain. A satellite on a ``lane-d-report/1``-only checker
(09f19baa, 890fe6d1, 0445a442) burns lane D's share on every
``lane-d-report/2`` (``ld_schema``). Before the box signs /2, the owner needs
the share of ACTIVE permit stake (permit, stake > 0, weights set within
``--dormant-after-blocks``) that runs a dual-read release. Nothing on chain
says which release a validator runs, so adoption is the owner's ATTESTATION
file: ``{"schema": "lane-d-registry-adoption/1", "dual_read": ["<release
sha>", ...], "hotkeys": {"<ss58>": {"release": "<sha>", "how": "<operator
confirmation | weights observed | ...>"}}}``. A hotkey counts when its
attested release is one of ``dual_read``. Stake comes from
:meth:`cascade.shared.chain.ChainClient.validator_stakes` (the activation
tally's stake, float32 as the fleet tallies it) or a metagraph file
``{"<ss58>": {"stake", "validator_permit", "last_update"?}}``; the eligible
set is :func:`cascade.shared.activation.eligible_validators`.

Owner policy 2027-01-02 (verbatim): "Use 90% adoption for two era boundaries
as a readiness notification only. No automatic activation. Prefer at least
95% adoption before considering activation and provide residual burn
exposure." So:

* ``readiness_notification`` is true once the adopted share is at least
  :data:`READINESS_THRESHOLD` (90%) at :data:`READINESS_BOUNDARIES` (2)
  CONSECUTIVE era boundaries (from ``--history``; a missed boundary restarts
  the count). It is a notification, nothing more.
* ``consideration_threshold_met`` is true when the current share is at least
  :data:`CONSIDERATION_THRESHOLD` (95%): the level at which the owner prefers
  to START considering activation.
* ``residual_burn_exposure`` is the active permit stake NOT attested
  dual-read, in TAO and as a percentage, listed per validator hotkey: what
  ``ld_schema`` would burn lane D's share on if /2 were armed now.
* Nothing here activates anything. ``activation`` is always
  ``"manual_only"``: arming stays the owner's explicit
  ``[lane_d] report_registry_from_block`` + ``report_registry_ack`` in the
  box's deployed chain.toml ("No reward-affecting registry activation without
  explicit approval"). This module never writes a config and never signs.

Stdout is one JSON object. Exit 0 = the readiness notification is due, 1 = not
(yet), 2 = bad input or a chain read failure. The only write is the optional
local ``--history`` log (one JSON line per run).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from cascade.shared import activation as A

SCHEMA = "lane-d-registry-adoption/1"
HISTORY_SCHEMA = "lane-d-registry-adoption-observation/1"
# Owner 2027-01-02: 90% held at two consecutive era boundaries = a readiness
# NOTIFICATION only; 95% = the level before activation is considered at all.
READINESS_THRESHOLD = 0.90
READINESS_BOUNDARIES = 2
CONSIDERATION_THRESHOLD = 0.95
ACTIVATION = "manual_only"           # never automatic, at any share
DEFAULT_ERA_BLOCKS = 3600            # epoch_blocks 900 x era_settlements 4 (absolute grid)
ACTIVE_AFTER_BLOCKS = 7200           # ~1 day at 12 s: "active" = weights set recently
# Back-compat names (#1196): the proposal became the readiness threshold.
PROPOSED_THRESHOLD = READINESS_THRESHOLD
PROPOSED_DORMANT_AFTER_BLOCKS = ACTIVE_AFTER_BLOCKS
EXIT_MEETS, EXIT_BELOW, EXIT_BAD_INPUT = 0, 1, 2
_RELEASE = re.compile(r"^[0-9a-f]{7,40}$")


class InputError(Exception):
    """Bad input (a wrong shape, an unknown release form, no eligible stake)."""


def parse_attestations(raw: object) -> tuple[frozenset[str], dict[str, dict]]:
    """``(dual-read release shas, {hotkey: record})`` of an attestation file."""
    if not isinstance(raw, dict) or raw.get("schema") != SCHEMA:
        raise InputError(f"attestations: schema must be {SCHEMA!r}")
    rel = raw.get("dual_read")
    if not isinstance(rel, list) or not rel or not all(isinstance(r, str) and _RELEASE.fullmatch(r)
                                                       for r in rel):
        raise InputError("attestations: dual_read must be a non-empty list of release shas")
    hk = raw.get("hotkeys")
    if not isinstance(hk, dict):
        raise InputError("attestations: hotkeys must be an object")
    for k, v in hk.items():
        if not isinstance(v, dict) or not isinstance(v.get("release"), str) \
                or not _RELEASE.fullmatch(v["release"]) or not isinstance(v.get("how"), str) \
                or not v["how"].strip():
            raise InputError(f"attestations: {k!r} needs {{release: <sha>, how: <evidence>}}")
    return frozenset(rel), {str(k): dict(v) for k, v in hk.items()}


def _on(release: str, dual: frozenset[str]) -> bool:
    return any(release.startswith(d) or d.startswith(release) for d in dual)


def _pct(x: float) -> float:
    return round(100.0 * float(x), 4)


def residual_burn_exposure(eligible: Sequence[A.ValidatorStake], adopted: set[str]) -> dict:
    """The active permit stake NOT attested dual-read: what ``ld_schema``
    would burn lane D's share on if ``lane-d-report/2`` were armed now. TAO
    (the tally's float32 stake) and percent of active permit stake, per
    validator hotkey, largest first."""
    total = sum(float(v.stake) for v in eligible)
    lag = sorted((v for v in eligible if v.hotkey not in adopted),
                 key=lambda v: (-float(v.stake), v.hotkey))
    tao = sum(float(v.stake) for v in lag)
    share = tao / total if total > 0 else 0.0
    return {"stake_tao": tao, "share": share, "pct": _pct(share),
            "validators": [{"hotkey": v.hotkey, "stake_tao": float(v.stake),
                            "share": float(v.stake) / total, "pct": _pct(float(v.stake) / total)}
                           for v in lag]}


def adoption(validators, attested: Mapping[str, dict], dual_read: frozenset[str], *,
             block: int = 0, threshold: float = READINESS_THRESHOLD,
             dormant_after_blocks: int = 0, era_blocks: int = DEFAULT_ERA_BLOCKS) -> dict:
    """One observation: the stake-weighted share of eligible validators
    attested on a dual-read release, the laggards and the residual burn
    exposure. ``threshold`` is the readiness level (owner: 90%)."""
    vs = [v if isinstance(v, A.ValidatorStake) else A.ValidatorStake(**v) for v in validators]
    eligible = A.eligible_validators(vs, block=int(block),
                                     dormant_after_blocks=int(dormant_after_blocks))
    total = sum(float(v.stake) for v in eligible)
    if total <= 0:
        raise InputError("no eligible stake: no hotkey has a permit and stake > 0")
    on = [v for v in eligible
          if v.hotkey in attested and _on(str(attested[v.hotkey]["release"]), dual_read)]
    signed = sum(float(v.stake) for v in on)
    lag = sorted((v for v in eligible if v not in on), key=lambda v: (-v.stake, v.hotkey))
    ratio = signed / total
    eb = int(era_blocks)
    return {"schema": SCHEMA, "block": int(block), "threshold": float(threshold),
            "era_blocks": eb, "era_boundary": (int(block) // eb) * eb if eb > 0 else int(block),
            "dormant_after_blocks": int(dormant_after_blocks),
            "eligible": len(eligible), "total_stake": total, "adopted_stake": signed,
            "ratio": ratio, "pct": _pct(ratio), "meets_threshold": ratio >= float(threshold),
            "consideration_threshold": CONSIDERATION_THRESHOLD,
            "consideration_threshold_met": ratio >= CONSIDERATION_THRESHOLD,
            "adopted": sorted(v.hotkey for v in on),
            "laggards": [{"hotkey": v.hotkey, "stake": float(v.stake),
                          "share": float(v.stake) / total,
                          "attested": attested.get(v.hotkey)} for v in lag],
            "burn_exposure": 1.0 - ratio,
            "residual_burn_exposure": residual_burn_exposure(eligible, {v.hotkey for v in on}),
            "activation": ACTIVATION, "automatic_activation": False}


def readiness(history: Sequence[Mapping], current: Mapping, *,
              threshold: float = READINESS_THRESHOLD,
              boundaries: int = READINESS_BOUNDARIES) -> dict:
    """Whether the readiness NOTIFICATION is due: the share is at least
    ``threshold`` at ``boundaries`` consecutive era boundaries, the current
    one included. One observation per boundary counts (the latest); a
    boundary with no observation, or one below the threshold, restarts the
    count. It never activates anything."""
    eb = int(current["era_blocks"])
    by: dict[int, float] = {}
    for r in [*history, current]:
        if int(r.get("era_blocks", eb)) != eb:
            continue
        by[int(r["era_boundary"])] = float(r["ratio"])
    b, run = int(current["era_boundary"]), []
    while b in by and by[b] >= float(threshold) and len(run) < int(boundaries):
        run.append(b)
        b -= eb
    due = len(run) >= int(boundaries)
    return {"readiness_threshold": float(threshold), "readiness_boundaries": int(boundaries),
            "consecutive_boundaries_at_threshold": len(run), "boundaries": run,
            "readiness_notification": due, "activation": ACTIVATION,
            "automatic_activation": False}


def _read_history(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        if not isinstance(r, dict) or r.get("schema") != HISTORY_SCHEMA \
                or not isinstance(r.get("era_boundary"), int) \
                or not isinstance(r.get("ratio"), (int, float)):
            raise InputError(f"history line {i}: not a {HISTORY_SCHEMA} record")
        out.append(r)
    return out


def _observation(out: Mapping) -> dict:
    return {"schema": HISTORY_SCHEMA, "block": out["block"], "era_blocks": out["era_blocks"],
            "era_boundary": out["era_boundary"], "ratio": out["ratio"],
            "total_stake": out["total_stake"], "adopted_stake": out["adopted_stake"]}


def _metagraph_file(path: str) -> list[A.ValidatorStake]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise InputError("metagraph: must be {hotkey: {stake, validator_permit}}")
    out = []
    for hk, r in raw.items():
        if not isinstance(r, dict) or isinstance(r.get("stake"), bool) \
                or not isinstance(r.get("stake"), (int, float)) \
                or not isinstance(r.get("validator_permit"), bool):
            raise InputError(f"metagraph: {hk!r} needs numeric stake and boolean "
                             "validator_permit")
        out.append(A.ValidatorStake(hotkey=str(hk), stake=float(r["stake"]),
                                    permit=r["validator_permit"],
                                    last_update=int(r.get("last_update", 0) or 0)))
    return out


def _chain(network: str, netuid: int) -> tuple[list, int]:   # pragma: no cover - network
    from cascade.shared.chain import ChainClient

    client = ChainClient(netuid=netuid, network=network)     # read-only: no signing key is loaded
    head = int(client.current_block())
    return list(client.validator_stakes(head)), head


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -P -m cascade.laned.registry_adoption")
    p.add_argument("--attestations", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--metagraph")
    g.add_argument("--network")
    p.add_argument("--netuid", type=int, default=91)
    p.add_argument("--block", type=int, default=0)
    p.add_argument("--threshold", type=float, default=READINESS_THRESHOLD,
                   help="readiness level (owner 2027-01-02: 0.90)")
    p.add_argument("--dormant-after-blocks", type=int, default=ACTIVE_AFTER_BLOCKS,
                   help="active = weights set within this many blocks (0 = every permit)")
    p.add_argument("--era-blocks", type=int, default=DEFAULT_ERA_BLOCKS)
    p.add_argument("--history", help="local JSONL log of observations (appended)")
    a = p.parse_args(argv)
    try:
        if not 0.0 < a.threshold <= 1.0:
            raise InputError("threshold must be in (0, 1]")
        if a.era_blocks <= 0:
            raise InputError("era-blocks must be > 0")
        dual, att = parse_attestations(json.loads(Path(a.attestations).read_text("utf-8")))
        hist_path = Path(a.history) if a.history else None
        hist = _read_history(hist_path) if hist_path else []
        if a.metagraph:
            vs, block = _metagraph_file(a.metagraph), a.block
        else:
            vs, block = _chain(a.network, a.netuid)
        out = adoption(vs, att, dual, block=block, threshold=a.threshold,
                       dormant_after_blocks=a.dormant_after_blocks, era_blocks=a.era_blocks)
        out.update(readiness(hist, out, threshold=a.threshold))
    except (InputError, OSError, ValueError) as e:
        print(f"registry_adoption: {e}", file=sys.stderr)
        return EXIT_BAD_INPUT
    except Exception as e:  # noqa: BLE001 - a chain read failure
        print(f"registry_adoption: chain read failed: {type(e).__name__}: {e}", file=sys.stderr)
        return EXIT_BAD_INPUT
    if hist_path is not None:
        with hist_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(_observation(out), sort_keys=True) + "\n")
    print(json.dumps(out, sort_keys=True))
    return EXIT_MEETS if out["readiness_notification"] else EXIT_BELOW


if __name__ == "__main__":   # pragma: no cover
    sys.exit(main())
