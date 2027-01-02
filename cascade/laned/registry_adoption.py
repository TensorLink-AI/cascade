"""Stake-weighted adoption of the dual-read lane D checker (owner 2027-01-02,
the source-registry migration; docs/LANE_D_REGISTRY_MIGRATION.md).

``python -P -m cascade.laned.registry_adoption --attestations A.json
[--metagraph M.json | --network finney --netuid 91] [--threshold 0.90]
[--dormant-after-blocks 7200]``

Read-only. A satellite on a ``lane-d-report/1``-only checker (09f19baa,
890fe6d1, 0445a442) burns lane D's share on every ``lane-d-report/2``
(``ld_schema``). Before the box signs /2, the owner therefore needs the share
of eligible validator stake (permit, stake > 0, optionally weights set within
``--dormant-after-blocks``) that runs a dual-read release. Nothing on chain
says which release a validator runs (the readiness note's primary segment
names the rollover feature, not a release), so adoption is the owner's
ATTESTATION file: ``{"schema": "lane-d-registry-adoption/1", "dual_read":
["<release sha>", ...], "hotkeys": {"<ss58>": {"release": "<sha>", "how":
"<operator confirmation | weights observed | ...>"}}}``. A hotkey counts when
its attested release is one of ``dual_read``. Stake comes from
:meth:`cascade.shared.chain.ChainClient.validator_stakes` (the activation
tally's stake, float32 as the fleet tallies it) or a metagraph file
``{"<ss58>": {"stake", "validator_permit", "last_update"?}}``; the eligible
set is :func:`cascade.shared.activation.eligible_validators`.

Stdout is one JSON object (share, threshold, laggards by stake, the stake a
/2 switch would burn on). Exit 0 = share >= threshold, 1 = below, 2 = bad
input or a chain read failure. It never writes to the chain.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Mapping
from pathlib import Path

from cascade.shared import activation as A

SCHEMA = "lane-d-registry-adoption/1"
# The owner decides the threshold (docs/LANE_D_REGISTRY_MIGRATION.md §4); this
# is the proposal, not a rule anything enforces.
PROPOSED_THRESHOLD = 0.90
PROPOSED_DORMANT_AFTER_BLOCKS = 7200        # ~1 day at 12 s: weights set recently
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


def adoption(validators, attested: Mapping[str, dict], dual_read: frozenset[str], *,
             block: int = 0, threshold: float = PROPOSED_THRESHOLD,
             dormant_after_blocks: int = 0) -> dict:
    """The stake-weighted share of eligible validators attested on a dual-read
    release, and the laggards (the stake that burns lane D on a /2 report)."""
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
    return {"schema": SCHEMA, "block": int(block), "threshold": float(threshold),
            "dormant_after_blocks": int(dormant_after_blocks),
            "eligible": len(eligible), "total_stake": total, "adopted_stake": signed,
            "ratio": ratio, "meets_threshold": ratio >= float(threshold),
            "adopted": sorted(v.hotkey for v in on),
            "laggards": [{"hotkey": v.hotkey, "stake": float(v.stake),
                          "share": float(v.stake) / total,
                          "attested": attested.get(v.hotkey)} for v in lag],
            "burn_exposure": 1.0 - ratio}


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

    client = ChainClient(netuid=netuid, network=network)     # read-only, no wallet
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
    p.add_argument("--threshold", type=float, default=PROPOSED_THRESHOLD)
    p.add_argument("--dormant-after-blocks", type=int, default=0)
    a = p.parse_args(argv)
    try:
        if not 0.0 < a.threshold <= 1.0:
            raise InputError("threshold must be in (0, 1]")
        dual, att = parse_attestations(json.loads(Path(a.attestations).read_text("utf-8")))
        if a.metagraph:
            vs, block = _metagraph_file(a.metagraph), a.block
        else:
            vs, block = _chain(a.network, a.netuid)
        out = adoption(vs, att, dual, block=block, threshold=a.threshold,
                       dormant_after_blocks=a.dormant_after_blocks)
    except (InputError, OSError, ValueError) as e:
        print(f"registry_adoption: {e}", file=sys.stderr)
        return EXIT_BAD_INPUT
    except Exception as e:  # noqa: BLE001 - a chain read failure
        print(f"registry_adoption: chain read failed: {type(e).__name__}: {e}", file=sys.stderr)
        return EXIT_BAD_INPUT
    print(json.dumps(out, sort_keys=True))
    return EXIT_MEETS if out["meets_threshold"] else EXIT_BELOW


if __name__ == "__main__":   # pragma: no cover
    sys.exit(main())
