"""Track A runtime glue for the validator (box side, stdlib only)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .config import (
    ArchConfig,
    Timing,
    consensus_terms,
    lane_d_param_cap,
    load_arch_config,
    multiplicity_problems,
    reference_digest,
    timing_in_force,
)

LANE_D_STATE_FILE = "lane_d_state.json"


@dataclass
class ArchRuntime:
    cfg: ArchConfig
    state_dir: Path

    def terms(self, lane_b_cfg):
        return consensus_terms(lane_b_cfg)

    def reference_digest(self) -> str:
        """The pinned reference's digest (owner 2026-12-21,
        :func:`.config.reference_digest`), "" when no reference is pinned
        (the lane D king rule)."""
        return reference_digest(self.cfg.reference) if self.cfg.reference else ""

    def lane_d_king_digest(self) -> str:
        """KING_D's digest from ``lane_d_state.json`` ("" when unreadable:
        the fold is skipped, nothing is paid)."""
        try:
            st = json.loads((self.state_dir / LANE_D_STATE_FILE).read_text(encoding="utf-8"))
            return str(st["king"]["digest"])
        except (OSError, ValueError, KeyError, TypeError):
            return ""


@dataclass(frozen=True)
class SettlementInputs:
    """What the arch track re-reads at EVERY settlement (owner 2026-12-09):
    the current lane D king, the parameter cap pinned to it, and the lane D
    window timing in force."""

    lane_d_digest: str
    lane_d_reveal_ts: int
    lane_d_params: int
    param_cap: int
    timing: Timing


def settlement_inputs(rt: ArchRuntime, *, lane_d_cfg, lane_d_dir) -> SettlementInputs | None:
    """None when the lane D king is unreadable (nothing is planned)."""
    try:
        st = json.loads((rt.state_dir / LANE_D_STATE_FILE).read_text(encoding="utf-8"))
        digest, reveal = str(st["king"]["digest"]), int(st["king"]["reveal_ts"])
        base, cap = lane_d_param_cap(rt.cfg, Path(lane_d_dir) / "weights.safetensors")
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return SettlementInputs(digest, reveal, base, cap, timing_in_force(rt.cfg, lane_d_cfg))


def build_runtime(chain_cfg, state_dir: Path, path: str | Path | None = None):
    """``ArchRuntime`` when ``laneb_arch.toml`` (next to the state db, or
    ``path``) enables the track, else None."""
    cfg = load_arch_config(Path(path) if path is not None else Path(state_dir) / "laneb_arch.toml")
    if not cfg.enabled:
        return None
    lane_b = getattr(chain_cfg, "lane_b", None)
    if lane_b is not None and int(cfg.multiplicity_cap) > 1:
        # owner 2026-12-31 (audit of #1167): the cap must fit the signed
        # bootstrap (plan_jobs re-checks the terms in force every boundary)
        bad = multiplicity_problems(cfg.multiplicity_cap, alpha=float(lane_b.alpha),
                                    bootstrap_B=int(lane_b.bootstrap_B))
        if bad:
            raise ValueError("laneb_arch.toml refused: " + "; ".join(bad))
    return ArchRuntime(cfg=cfg, state_dir=Path(state_dir))
