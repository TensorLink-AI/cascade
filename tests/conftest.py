"""Make the repo root importable so ``import cascade`` works without an
editable install, and expose shared fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cascade.shared.config import ChainConfig, load_chain_config  # noqa: E402

# Credentials that turn "fake" code paths real: with these present, code under
# test that falls through to ``open_manifest_store`` (e.g. the receipt-index
# refresh inside ``_publish_round_receipt``) writes to the LIVE buckets. That
# happened on 2026-07-18 — a test's fixture round landed in the production
# ``receipts/index.json`` because the suite ran in a shell with .env sourced.
# Tests that need a credential set it explicitly via monkeypatch.setenv.
_LIVE_CREDENTIAL_ENV = (
    "HIPPIUS_S3_ACCESS_KEY", "HIPPIUS_S3_SECRET_KEY",
    "CASCADE_LANE_D_VAULT_ACCESS_KEY", "CASCADE_LANE_D_VAULT_SECRET_KEY",
    "HIPPIUS_HUB_TOKEN", "HIPPIUS_TOKEN",
    "HIPPIUS_HUB_USERNAME", "HIPPIUS_REGISTRY_USERNAME",
    "HIPPIUS_HUB_PASSWORD", "HIPPIUS_REGISTRY_PASSWORD",
    "BACKUP_S3_ACCESS_KEY", "BACKUP_S3_SECRET_KEY",
    "HF_TOKEN", "WANDB_API_KEY", "LIUM_API_KEY", "SHADEFORM_API_KEY",
    "VAST_API_KEY", "RUNPOD_API_KEY",
)


@pytest.fixture(autouse=True)
def _box_guard_is_per_test():
    """A test that runs a box service's ``main`` installs the runtime box
    guard (retro P2) process-wide; never leak it into the next test (later
    tests may legitimately import torch)."""
    yield
    guard = sys.modules.get("cascade.shared.box_guard")
    if guard is not None:
        guard.uninstall()


@pytest.fixture(autouse=True)
def _vote_pin_mode_is_per_test():
    """DEC-CA-0067: a test that runs a validator/trainer/audit ``main`` turns
    the process-wide vote-pin guard on; never leak it into the next test."""
    from cascade.shared.config.loader import (
        allow_missing_shared_ladder,
        missing_shared_ladder_allowed,
        require_vote_pin,
        vote_pin_required,
    )

    before = vote_pin_required()
    lad_before = missing_shared_ladder_allowed()
    yield
    require_vote_pin(before)
    allow_missing_shared_ladder(lad_before)


@pytest.fixture(autouse=True)
def _no_live_credentials(monkeypatch):
    """Scrub storage/API credentials so no test can touch live services."""
    for name in _LIVE_CREDENTIAL_ENV:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _isolate_host_quarantine(tmp_path, monkeypatch):
    """Every test gets its own (empty) Lium host-quarantine file and an empty
    permanent host blocklist: a quarantine one test records (a throughput
    abort, a failed NCCL preflight, a lane join) must never leak into another
    test's rent selection or lane gate — nor into the operator's real
    ``~/.cache/cascade/lium_host_quarantine.json``. Tests that need a
    specific file still ``monkeypatch.setenv`` it themselves."""
    from cascade.provision import core as provision_core

    monkeypatch.setenv(provision_core.LIUM_QUARANTINE_FILE_ENV,
                       str(tmp_path / "_lium_host_quarantine.json"))
    from cascade.provision import lium_identity

    monkeypatch.setenv(lium_identity.LIUM_IDENTITY_FILE_ENV,
                       str(tmp_path / "_lium_executor_identity.json"))
    provision_core.set_host_blocklist(())
    yield
    provision_core.set_host_blocklist(())


@pytest.fixture(autouse=True)
def _no_secrets_marker():
    """A test that calls a trainer / validator ``main`` marks the pytest
    process as holding secrets (cascade.shared.sandbox_policy); never let
    that leak into later tests that run generator code."""
    from cascade.shared.sandbox_policy import clear_holds_secrets

    yield
    clear_holds_secrets()


@pytest.fixture(autouse=True)
def _isolate_default_settlement_journal(tmp_path, monkeypatch):
    """Legacy loop fakes stub champion persistence but retain its default path.

    Keep the new undo journal in their temporary directory too. Recovery tests
    with an explicit state bundle path use the real production path unchanged.
    """
    from cascade.validator import settlement_transaction

    original = settlement_transaction.journal_path

    def isolated(runner):
        path = original(runner)
        if Path(runner.cfg.validator.state_db_path) == Path("validator_state.db"):
            return tmp_path / path.name
        return path

    monkeypatch.setattr(settlement_transaction, "journal_path", isolated)


@pytest.fixture(scope="session")
def cfg(tmp_path_factory) -> ChainConfig:
    """The mainnet template with its ENFORCING pins neutralized.

    chain.toml carries the real launch pins (expected_gpu, the worker-image
    digest, the go-live commit floor, the validator_hotkey audit trust
    anchor) — those assert real hardware, a real container env, post-launch
    block heights, and a mainnet signer, none of which exists under pytest.
    Blank them HERE, in one place, so the template can stay production-true
    while every fixture-driven test still runs on fakes. Tests that exercise
    the pins set them explicitly via replace().
    """
    from dataclasses import replace

    from tests.unit.predecision_main import predecision_path

    # The release TYPES the decided rollover (9136800) and the resolved v2
    # launch (9399600) since 2026-11-13 — real-chain state, like the pins.
    # Fixtures run on tiny fake block clocks, so they start from the release
    # file with those blocks untyped (the vote/launch undecided), exactly the
    # file every fixture ran on before. Shipped-file facts: load chain.toml.
    c = load_chain_config(predecision_path(tmp_path_factory.mktemp("predecision")))
    # Tests using fake block clocks also reparse raw configuration (satellites,
    # overlays). Neutralize the real calendar there as well as on cfg.v2.
    import copy

    raw = copy.deepcopy(c.raw)
    raw["v2"]["launch_at_utc"] = ""
    raw["v2"]["commit_open_at_utc"] = ""
    raw["v2"]["commit_from_block"] = 0
    raw["netconfig"]["owner_hotkey"] = ""
    raw["scoring"]["forfeit_from_block"] = 0        # DEC-CA-0067 typed blocks: see scoring=
    raw["scoring"]["margin_v2_from_block"] = 0
    raw["v2"]["image_decoupled_from_block"] = 0     # the typed v2b switch: see v2=
    return replace(c, training=replace(c.training, expected_gpu="",
                                       train_image_digest=""),
                   raw=raw,
                   netconfig=replace(c.netconfig, owner_hotkey=""),
                   v2=replace(c.v2, launch_at_utc="", commit_open_at_utc="",
                              commit_from_block=0, prelaunch_burn_readiness="",
                              # the release types the decided v2b switch (real-
                              # chain state); fixtures keep the vote undecided
                              image_decoupled_from_block=0),
                   # corpus_target_points ships ARMED (DEC-CA-0031): a points-
                   # denominated drain would override every fixture's small
                   # corpus_n_series with a 67M-point draw. Tests that exercise
                   # the points path arm it explicitly via replace().
                   # Generic fixtures replay v1/univariate paths. New-v2
                   # admission tests load the unmodified release policy.
                   generator=replace(c.generator, corpus_target_points=0, min_channels=1,
                                     sandbox_strict=False),  # isolated trusted fixture generators
                   # The scheduled cadence pair and the ARMED funded config
                   # are real-chain state: under pytest's tiny block
                   # numbers the pair resolves every round to the OLD grid, and
                   # funded_mode="required" would route every fixture through
                   # the funded queue. Neutralize like the pins;
                   # funded tests arm their own RoundConfig.
                   round=replace(c.round, commit_floor_block=0, dedup_mode="off",
                                 epoch_blocks_prev=0, epoch_activation_block=0,
                                 funded_mode="off",
                                 funded_pods="off", funded_king_rent=False),
                   # a scheduled fresh-king margin change ships armed: pin the
                   # steady value so fixtures judge every block the same way
                   scoring=replace(c.scoring, win_margin_start_prev=0.0,
                                   margin_activation_block=0,
                                   # DEC-CA-0067 typed the already-decided
                                   # forfeit / margin-v2 blocks (real-chain
                                   # state): fixtures keep them undecided
                                   forfeit_from_block=0, margin_v2_from_block=0),
                   manifest=replace(c.manifest, validator_hotkey=""))


@pytest.fixture(scope="session")
def example_generator_dir() -> Path:
    return REPO_ROOT / "scripts" / "example_generator"


@pytest.fixture()
def two_size_cfg(cfg):
    """A config with a second (synthetic) size in the registry AND a combined
    throne over both sizes, so the multi-size final + combined-throne path stays
    under test even though the shipped chain.toml runs 4M-only at launch."""
    from dataclasses import replace

    from cascade.shared.config import SizeSpec

    spec = SizeSpec(
        arch_preset="toto2-test-xl", base_arch_digest="f" * 64,
        d_model=512, num_layers=8, num_heads=8, mlp_expansion=2,
        ref_throughput_tokens_per_s=90_000,
    )
    training = replace(cfg.training, extra_sizes=(spec,))
    rnd = replace(cfg.round, throne_sizes=(cfg.training.arch_preset, "toto2-test-xl"))
    return replace(cfg, training=training, round=rnd)


@pytest.fixture()
def small_cfg(cfg):
    """Shrink the series count so the example generator's python AR(1) loop runs
    fast under test (the length band stays at the chain.toml values, which the
    example generator's own config.json — 128..1024 — fits inside)."""
    from dataclasses import replace

    gen = replace(cfg.generator, corpus_n_series=6)
    return replace(cfg, generator=gen)


@pytest.fixture(autouse=True)
def _no_real_operator_orphan_sweep(monkeypatch):
    """The operator-account orphan sweep lists (and terminates on) the REAL
    Lium account of whatever machine runs the suite; unit tests that build a
    real trainer must never reach it. Tests of the sweep bind it directly."""
    from cascade.trainer.runner_funded_pods import _FundedPodMixin

    monkeypatch.setattr(_FundedPodMixin, "_sweep_operator_orphans",
                        lambda self, keep_ids, keep_payers: None)


@pytest.fixture(autouse=True)
def _ample_trainer_disk(monkeypatch):
    """The trainer's free-disk guard ([round] min_free_disk_gb) reads the real
    filesystem; keep every test hermetic against the box's actual free space.
    Disk-guard tests install their own fake."""
    from types import SimpleNamespace

    from cascade.trainer import runner_common

    monkeypatch.setattr(runner_common, "DISK_USAGE",
                        lambda _p: SimpleNamespace(total=1 << 50, used=0, free=1 << 50))
    # The ONE space manager (harvest room checks, eval-cache floor) likewise.
    from cascade.shared import disk_space

    monkeypatch.setattr(disk_space, "DISK_USAGE",
                        lambda _p: SimpleNamespace(total=1 << 50, used=0, free=1 << 50))


@pytest.fixture
def operator_legs_preapproved(monkeypatch):
    """Tests of the operator-lane / operator-rent MACHINERY (timing, lanes,
    rents, recovery) predate the 2026-11-02 owner-approval gate: every leg
    they drive counts as approved by the owner. The gate itself — parking,
    single-use approvals, denials, the money preflights — is covered in
    tests/unit/test_money_safety.py, which never uses this fixture."""
    from cascade.trainer import money_guard

    monkeypatch.setattr(money_guard, "operator_leg_gate", lambda runner, gen, **kw: None)
    monkeypatch.setattr(money_guard, "preapproved", lambda runner, hotkey: True)
