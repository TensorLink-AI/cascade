"""Lane B v2 Track A: knobs, the frozen-satellite slot layout, the go-live
overlay full-snapshot verifier and cascade-ops event lines (torch-free)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from cascade.laneb_arch import SLOT
from cascade.laneb_arch.config import ArchConfig, arch_slot_problems, load_arch_config
from cascade.laneb_arch.events import PATTERN, event_line
from cascade.laneb_arch.overlay_snapshot import (
    laneb_v2_problems,
    main,
    read_overrides,
    snapshot_problems,
    verify,
)

REPO = Path(__file__).resolve().parents[2]
LIVE = REPO / "deploy/overlays/live-seq13.mainnet.toml"
DRAFT = REPO / "deploy/overlays/laneb-v2-golive-DRAFT.mainnet.toml"


def test_defaults_are_off_and_the_owner_caps():
    c = ArchConfig()
    assert c.enabled is False and c.slot == SLOT
    assert c.k_arch == 1.5 and c.param_cap_factor == 1.10
    assert c.pod_torch == "2.4.1+cu124" and c.pod_sku == "L40S"
    assert c.max_open_jobs_per_hotkey == 1 and c.max_open_jobs_per_coldkey == 1


@pytest.mark.parametrize("over", [{"k_arch": 0.5}, {"param_cap_factor": 3.0},
                                  {"pod_sku": "B200"}, {"pod_torch": "2.5.0"},
                                  {"enabled": True},                  # no pinned image
                                  {"precommit_forecasts": True}, {"bond_required": True},
                                  {"forward_margin_hours": 30.0}])
def test_refused_knobs(over):
    with pytest.raises(ValueError):
        ArchConfig(**over)


BASE = {"repo": "amazon/chronos-3-small", "files": {"model.safetensors": "c" * 64},
        "runtime": "ghcr.io/x/chronos3-runtime@sha256:" + "d" * 64}


def test_enabled_needs_a_digest_pinned_image():
    img = "ghcr.io/x/cascade-worker@sha256:" + "a" * 64
    assert ArchConfig(enabled=True, pod_image=img, base_model=BASE).enabled


def test_enabled_base_skill_needs_a_pinned_base_model():
    img = "ghcr.io/x/cascade-worker@sha256:" + "a" * 64
    with pytest.raises(ValueError, match="base_model is not pinned"):
        ArchConfig(enabled=True, pod_image=img)
    with pytest.raises(ValueError, match="not pinned by sha256"):
        ArchConfig(enabled=True, pod_image=img,
                   base_model={**BASE, "files": {"model.safetensors": "TODO"}})
    with pytest.raises(ValueError, match="runtime must be"):
        ArchConfig(enabled=True, pod_image=img, base_model={**BASE, "runtime": "latest"})
    # the old statistic needs no base model; a disabled track never checks it
    assert ArchConfig(enabled=True, pod_image=img, statistic="log_ratio").enabled
    assert not ArchConfig().enabled


@pytest.mark.parametrize("over", [{"statistic": "ratio"}, {"base_floor": 0.0},
                                  {"base_floor": 1.5}, {"base_clip": 0.0},
                                  {"base_model": "chronos"}])
def test_refused_base_knobs(over):
    with pytest.raises(ValueError):
        ArchConfig(**over)


def test_loader_refuses_unknown_keys_and_absent_is_off(tmp_path):
    assert load_arch_config(tmp_path / "none.toml") == ArchConfig()
    p = tmp_path / "laneb_arch.toml"
    p.write_text("[lane_b_arch]\nk_arch = 1.5\nkarch = 2\n")
    with pytest.raises(ValueError, match="unknown keys"):
        load_arch_config(p)


def test_max_parallel_pods_round_trips_through_the_loader(tmp_path):
    """2026-12-23: a boundary's judge jobs run in parallel; the cap is a
    loader-parsed knob (a dataclass field the loader drops would no-op)."""
    assert ArchConfig().max_parallel_pods == 6          # owner 2026-12-30: the fan-out
    p = tmp_path / "laneb_arch.toml"
    p.write_text("[lane_b_arch]\nmax_parallel_pods = 2\n")
    assert load_arch_config(p).max_parallel_pods == 2
    p.write_text("[lane_b_arch]\nmax_parallel_pods = 16\n")
    assert load_arch_config(p).max_parallel_pods == 16
    for bad in ("0", "17", "true", "2.5"):
        p.write_text(f"[lane_b_arch]\nmax_parallel_pods = {bad}\n")
        with pytest.raises(ValueError, match="max_parallel_pods"):
            load_arch_config(p)


def _lb(**over):
    base = dict(domains=(SLOT,), horizons=(64, 256, 720), horizon_targets=False,
                suite_targets=False, acceptance_from_block=0, remainder="burn")
    base.update(over)
    ns = SimpleNamespace(**base)
    ns.targets = tuple(ns.domains) + (tuple(f"horizon:{h}" for h in ns.horizons)
                                       if ns.horizon_targets else ())
    return ns


def test_slot_layout_problems_name_every_frozen_blocker():
    assert arch_slot_problems(_lb()) == []
    assert any("acceptance_from_block" in p for p in arch_slot_problems(_lb(acceptance_from_block=9)))
    assert any("horizon_targets" in p for p in arch_slot_problems(_lb(horizon_targets=True)))
    assert any("slots" in p for p in arch_slot_problems(_lb(domains=("arch", "tta"))))


# ── the go-live overlay ─────────────────────────────────────────────────────


def test_the_draft_is_a_full_snapshot_of_seq13():
    assert verify(LIVE, DRAFT) == []
    assert main(["--live", str(LIVE), "--draft", str(DRAFT)]) == 0


def test_the_draft_carries_the_decided_split_and_blockers():
    d = read_overrides(DRAFT)
    assert d["lane_d"]["share"] == 0.5 and d["lane_b"]["share"] == 0.35
    assert d["lane_c"]["share"] == 0.15
    assert d["lane_b"]["domains"] == ["arch"] and d["lane_b"]["horizon_targets"] is False
    assert d["lane_b"]["acceptance_from_block"] == 0 and d["lane_b"]["gain_margin"] == 0.03
    assert laneb_v2_problems(d) == []


def test_the_live_snapshot_equals_the_published_seq13_body(tmp_path):
    """The repo copy of seq 13 is the published body's overrides (the box's
    netconfig_state.json candidate at build time), so the verifier diffs
    against what is actually in force."""
    body = {"overrides": read_overrides(LIVE), "seq": 13}
    p = tmp_path / "seq13.json"
    p.write_text(json.dumps({"body": body}))
    assert read_overrides(p) == read_overrides(LIVE)


def test_an_unrestated_key_is_refused(tmp_path):
    live, draft = read_overrides(LIVE), read_overrides(DRAFT)
    del draft["lane_d"]["from_block"]
    probs = snapshot_problems(live, draft)
    assert any(p.startswith("unrestated [lane_d] from_block") for p in probs)
    del draft["marketcast"]
    assert any("[marketcast] windows_per_cell" in p for p in snapshot_problems(live, draft))


def test_an_undeclared_change_or_addition_is_refused():
    live, draft = read_overrides(LIVE), read_overrides(DRAFT)
    draft["lane_d"]["d_margin"] = 0.02
    draft["lane_b"]["tau_public"] = 0.05
    probs = snapshot_problems(live, draft)
    assert any(p.startswith("changed [lane_d] d_margin") for p in probs)
    assert any(p.startswith("added [lane_b] tau_public") for p in probs)


def test_a_declared_change_with_the_wrong_value_is_refused():
    live, draft = read_overrides(LIVE), read_overrides(DRAFT)
    draft["lane_b"]["gain_margin"] = 0.01
    assert any("gain_margin" in p for p in snapshot_problems(live, draft))


def test_the_launch_blockers_are_checked():
    d = read_overrides(DRAFT)
    d["lane_b"]["acceptance_from_block"] = "v2"
    d["lane_b"]["horizon_targets"] = True
    d["lane_c"]["share"] = 0.20
    probs = laneb_v2_problems(d)
    assert len([p for p in probs if "acceptance" in p or "horizon" in p or "lane_c" in p]) == 3


def test_cli_exit_codes(tmp_path, capsys):
    bad = tmp_path / "bad.toml"
    bad.write_text(DRAFT.read_text().replace("from_block = 9590400\n", ""))
    assert main(["--live", str(LIVE), "--draft", str(bad)]) == 1
    assert "RESULT REFUSED" in capsys.readouterr().out
    assert main(["--live", str(tmp_path / "missing.toml"), "--draft", str(DRAFT)]) == 2


def test_the_current_loader_and_bounds_take_the_draft():
    """The main validator's own loader + the owner's overlay bounds accept
    the draft on top of the repo chain.toml (G2 runs the FROZEN loader)."""
    from cascade.shared import netconfig as N
    from cascade.shared.config import load_chain_config
    from cascade.shared.netconfig_bounds import value_refusals

    d = read_overrides(DRAFT)
    assert value_refusals(d) == []
    base = load_chain_config(REPO / "chain.toml")
    cfg = N.build_config(base, {"overrides": d, "effective_block": 9680400,
                                "network": N.network_identity(base), "seq": 14,
                                "prev": "0" * 64, "protocol": N.PROTOCOL},
                         applied_block=9680400)
    from cascade.shared.lane_b import lane_b_slots

    assert lane_b_slots(cfg.lane_b) == (SLOT,)
    assert cfg.lane_b.gain_margin == 0.03 and cfg.lane_b.acceptance_from_block == 0
    assert arch_slot_problems(cfg.lane_b) == []
    assert replace(cfg.lane_b).share == 0.35


# ── cascade-ops events ──────────────────────────────────────────────────────


def test_event_lines_are_parseable_and_clean():
    line = event_line("run", "fail", "9680400:" + "a" * 64 + ":" + "b" * 64,
                      code="pod lost; rm -rf /", n=3)
    m = PATTERN.search(line)
    assert m and m.group(1) == "run" and m.group(2) == "fail"
    assert " " not in line.split("code=")[1].split(" ")[0]
    with pytest.raises(ValueError):
        event_line("bogus", "ok")


def test_the_shipped_mainnet_config_is_off_pinned_and_armable():
    """deploy/laneb_arch.mainnet.toml: OFF as shipped; every pin digest /
    sha256-shaped, so flipping only `enabled` yields a valid armed config."""
    from cascade.laneb_arch.config import base_pin_problems, config_problems

    root = Path(__file__).resolve().parents[2]
    cfg = load_arch_config(root / "deploy" / "laneb_arch.mainnet.toml")
    assert cfg.enabled is False and cfg.public_weight == 0.8
    armed = replace(cfg, enabled=True)
    assert config_problems(armed) == []
    assert base_pin_problems(armed.base_model) == []
    assert "@sha256:" in armed.pod_image and "@sha256:" in armed.base_model["runtime"]
