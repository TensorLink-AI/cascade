"""Owner 2026-12-01: lane B funded legs run their OWN worker image
(``[lane_b] pod_image`` + ``worker_code_fingerprint``, trainer-only), decoupled
from lane A's seed-epoch pins. Unset = the epoch image, byte-identical.

Torch-free: config loading, the leg pins, the dispatch hook and the lane B
driver with ``_run_funded_leg`` stubbed."""
from __future__ import annotations

import dataclasses
import re
import threading
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

from cascade.shared.config import load_chain_config
from cascade.shared.manifest import contract_digest, numerics_contract_digest
from cascade.trainer.leg_pins import dispatch_host_hook, leg_round, mkt_leg_scope

REPO = Path(__file__).resolve().parents[2]
LB = "sha256:ab45ef5f3e509f27a83898729f50e0f9b6720b021e37a8d171f8d007769fa3be"
LB_REF = "ghcr.io/tensorlink-ai/cascade-worker:worker-v2.1.0-rc5ctx-a555d1a5@" + LB
LB_FP = "acaa23f67f615e1063607d832c01dcf1b1721a38ebc0834c1de2eaeca481e919"
GEN = "alice/metro-gen@sha256:" + "a" * 64


def _toml(tmp_path, keys: dict, src: Path | None = None, name="chain.toml") -> Path:
    text = (src or REPO / "chain.toml").read_text()
    lines = "".join(f"{k} = {v!r}\n".replace("'", '"') for k, v in keys.items())
    text, n = re.subn(r"(?m)^\[lane_b\]\n", "[lane_b]\n" + lines, text, count=1)
    assert n == 1
    p = tmp_path / name
    p.write_text(text)
    return p


def _lane_b(tmp_path, **keys):
    return load_chain_config(_toml(tmp_path, keys)).lane_b


# ── the knobs: loader parse, round trip, validation ─────────────────────────


def test_loader_parses_and_round_trips_the_pins(tmp_path):
    lb = _lane_b(tmp_path, pod_image=LB_REF, worker_code_fingerprint=LB_FP.upper())
    assert getattr(lb, "pod_image", None) == LB_REF
    assert getattr(lb, "worker_code_fingerprint", None) == LB_FP    # lower-cased


def test_shipped_files_and_absent_keys_are_empty(tmp_path):
    for path in ("chain.toml", "chain.testnet.toml"):
        lb = load_chain_config(REPO / path).lane_b
        assert (getattr(lb, "pod_image", None),
                getattr(lb, "worker_code_fingerprint", None)) == ("", "")
    lb = _lane_b(tmp_path, pod_image="", worker_code_fingerprint="")
    assert (getattr(lb, "pod_image", None), getattr(lb, "worker_code_fingerprint", None)) == (
        "", "")


@pytest.mark.parametrize("keys, why", [
    ({"pod_image": LB_REF}, "both or neither"),
    ({"worker_code_fingerprint": LB_FP}, "both or neither"),
    ({"pod_image": "ghcr.io/x/y:tag", "worker_code_fingerprint": LB_FP}, "digest"),
    ({"pod_image": LB, "worker_code_fingerprint": LB_FP}, "digest"),       # no repo:tag
    ({"pod_image": LB_REF[:-1], "worker_code_fingerprint": LB_FP}, "digest"),
    ({"pod_image": LB_REF, "worker_code_fingerprint": "abc"}, "64 hex"),
    ({"pod_image": LB_REF, "worker_code_fingerprint": "g" * 64}, "64 hex"),
])
def test_loader_refuses_half_or_malformed_pins(tmp_path, keys, why):
    with pytest.raises(ValueError, match=why):
        _lane_b(tmp_path, **keys)


def test_an_overlay_can_never_set_the_pins():
    from cascade.shared.netconfig_bounds import key_refusals

    for key in ("pod_image", "worker_code_fingerprint"):
        assert key_refusals({"lane_b": {key: "x"}}), key


# ── the lane B driver: launch spec, contract, hook, record ──────────────────


def _dispatch(cfg, tmp_path, monkeypatch, lane_b):
    """One lane B funded leg through ``RunnerLaneBOps._dispatch_funded`` with
    ``_run_funded_leg`` stubbed: returns what the leg saw on its thread."""
    from cascade.trainer.expert_lane import LaneBSubmission, OpenLeg
    from cascade.trainer.lane_b_driver import RunnerLaneBOps
    from cascade.trainer.loop import TrainerRunner
    from cascade.trainer.remote import RemoteHost

    deployed = tmp_path / "deployed.toml"
    deployed.write_text((REPO / "chain.toml").read_text())
    r = TrainerRunner(cfg=cfg, base_trainer=object(), work_root=tmp_path, trainer_spec="m:C",
                      deployed_chain_toml=deployed)
    era = SimpleNamespace(base_seed=12345, start_block=7200, index=3)
    r.cfg = dataclasses.replace(cfg, lane_b=lane_b,
                                round=dataclasses.replace(cfg.round, funded_mode="required"))
    r.__dict__["_rolling_sched"] = SimpleNamespace(state=SimpleNamespace(current=era))
    monkeypatch.setattr(TrainerRunner, "_dispatcher", lambda self: object())
    pushed = []

    def push(host, *, src=None, dest_name="chain.deployed.toml"):
        pushed.append((dest_name, Path(src).read_text() if src else ""))
        return dataclasses.replace(host, chain_toml=f"{host.workdir}/{dest_name}")

    r._push_deployed_chain_toml = push
    seen = {}

    def run(self, disp, gen, seeds, block, contract, suffix, **kw):
        rnd = leg_round(self)
        seen["round_is_cfg"] = rnd is self.cfg.round
        seen["pins"] = (rnd.funded_pod_image, rnd.worker_code_fingerprint)
        seen["contract"] = contract
        host = RemoteHost(name="pod", host="10.0.0.1", workdir="/w",
                          chain_toml="/w/chain.deployed.toml")
        hook = dispatch_host_hook(self, fingerprint_fn=lambda h, fresh=False: LB_FP,
                                  image_fn=lambda h, fresh=False: LB)
        seen["host"] = hook(host, 7200)
        seen["hook_installed"] = "host_hook" in self._leg_pins_hook()
        return SimpleNamespace(trained_pointer="ptr", corpus_digest="cd", train_block=block,
                               gpu_name="L40S")

    monkeypatch.setattr(TrainerRunner, "_run_funded_leg", run)
    import cascade.funding.lane_b_gpus as lbg

    monkeypatch.setattr(lbg, "lane_b_gpus_from_env",
                        lambda cfg, **kw: lbg.lane_b_gpus(cfg, None))
    ops = RunnerLaneBOps(r, client=None, window_source=None)
    leg = OpenLeg(sub=LaneBSubmission("alice", 7, GEN, "energy", 5),
                  selection={0: [1, 2]}, base_king_ref="kingref", base_era=3,
                  funding={"entry_ref": "x", "gpu": "H100", "gpu_allow_fallback": True})
    ev, out = threading.Event(), {}

    def done(leg, ptr, *a, failure=None, **kw):
        out.update(ptr=ptr, failure=failure, kw=kw)
        ev.set()

    ops.dispatch_leg(leg, 3, 7300, done)
    assert ev.wait(10)
    assert out["failure"] is None and out["ptr"] == "ptr", out
    base = r.cfg.throne_contracts_at(7200)[0]
    return r, seen, out, pushed, base


def test_lane_b_leg_rents_checks_and_declares_its_own_image(cfg, tmp_path, monkeypatch):
    lb = _lane_b(tmp_path, pod_image=LB_REF, worker_code_fingerprint=LB_FP)
    r, seen, out, pushed, base = _dispatch(cfg, tmp_path, monkeypatch, lb)
    # the rent + pod code check read these pins (leg_round)
    assert seen["pins"] == (LB_REF, LB_FP)
    # the leg declares its image (the pod's FINAL check needs it); numerics
    # (everything validators could compare) unchanged
    c = seen["contract"]
    assert c.train_image_digest == LB
    assert numerics_contract_digest(c) == numerics_contract_digest(
        dataclasses.replace(c, train_image_digest=base.train_image_digest))
    # the dispatch hook is installed, code-checks on the lane B pins and
    # pushes the lane B config whose image pins all name it
    assert seen["hook_installed"]
    assert seen["host"].chain_toml.endswith("chain.deployed.laneb.toml")
    raw = tomllib.loads(pushed[-1][1])
    assert raw["v2"]["training"]["train_image_digest"] == LB
    assert (raw["round"]["funded_pod_image"], raw["round"]["worker_code_fingerprint"]) == (
        LB_REF, LB_FP)
    # the expert entry records the image the leg ran
    assert out["kw"]["train_image_digest"] == LB
    # lane A / king (no lane B scope) and lane C / MarketCast keep the round pins
    assert leg_round(r) is r.cfg.round
    from cascade.trainer.leg_pins import leg_round_view

    with mkt_leg_scope(r):                  # the planning view (no qualification read)
        assert leg_round_view(r).funded_pod_image != LB_REF
    assert r.cfg.throne_contracts_at(7200)[0].train_image_digest == base.train_image_digest
    assert base.train_image_digest != LB


def test_empty_keys_are_todays_lane_b_leg(cfg, tmp_path, monkeypatch):
    lb = _lane_b(tmp_path)
    r, seen, out, pushed, base = _dispatch(cfg, tmp_path, monkeypatch, lb)
    assert seen["round_is_cfg"]                                  # same object
    assert seen["contract"].train_image_digest == base.train_image_digest
    assert not seen["hook_installed"] and seen["host"].chain_toml == "/w/chain.deployed.toml"
    assert pushed == []


def test_hook_refuses_a_lane_b_pod_on_another_release(cfg, tmp_path):
    from cascade.trainer.leg_pins import LegImageMismatch, lane_b_leg_scope
    from cascade.trainer.remote import RemoteHost

    lb = _lane_b(tmp_path, pod_image=LB_REF, worker_code_fingerprint=LB_FP)
    runner = SimpleNamespace(cfg=dataclasses.replace(cfg, lane_b=lb))
    host = RemoteHost(name="pod", host="10.0.0.1", workdir="/w")
    epoch_fp = "a0f85c287745c02cbb326393037a8a436c04f110c49d41553829e0ea925edcbc"
    hook = dispatch_host_hook(runner, fingerprint_fn=lambda h, fresh=False: epoch_fp,
                              image_fn=lambda h, fresh=False: LB)
    assert hook(host, 7200) is host                  # not a lane B leg: untouched
    with lane_b_leg_scope(runner), pytest.raises(LegImageMismatch, match="worker code"):
        hook(host, 7200)
    hook = dispatch_host_hook(runner, fingerprint_fn=lambda h, fresh=False: LB_FP,
                              image_fn=lambda h, fresh=False: "sha256:" + "0" * 64)
    with lane_b_leg_scope(runner), pytest.raises(LegImageMismatch, match="runtime image"):
        hook(host, 7200)


def test_lane_b_image_is_never_refused_by_the_after_qualification(cfg, tmp_path, monkeypatch):
    from cascade.trainer.leg_pins import lane_b_leg_scope

    monkeypatch.setattr("cascade.trainer.leg_pins.after_image_refusal",
                        lambda cfg: "not qualified")
    monkeypatch.setattr("cascade.trainer.leg_pins.contract_runs_after", lambda cfg, c: True)
    lb = _lane_b(tmp_path, pod_image=LB_REF, worker_code_fingerprint=LB_FP)
    runner = SimpleNamespace(cfg=dataclasses.replace(cfg, lane_b=lb))
    with lane_b_leg_scope(runner):
        rnd = leg_round(runner)
    assert (rnd.funded_pod_image, rnd.worker_code_fingerprint) == (LB_REF, LB_FP)


# ── the worker resolves the contract the trainer expects ────────────────────


def test_rendered_config_makes_the_worker_derive_the_trainers_contract(tmp_path):
    """With a ``[v2] *_after`` release armed (as deployed), the pod's config
    resolves the lane B image at every block, and its contract digest is the
    trainer's lane B leg contract digest."""
    from cascade.trainer.leg_pins import lane_b_leg_contract_image, render_lane_b_toml
    from tests.unit.test_image_after_repin import AFTER, WALL16, _with

    src = _with(tmp_path, **AFTER, funded_sku_wall_measured_image_after=WALL16)
    deployed = _toml(tmp_path, {"pod_image": LB_REF, "worker_code_fingerprint": LB_FP},
                     src=src, name="deployed.toml")
    tcfg = load_chain_config(deployed)
    text = deployed.read_text()
    out = render_lane_b_toml(text, tcfg)
    assert out.count("\n") == text.count("\n")                  # in place, nothing else
    raw = tomllib.loads(out)
    assert raw["v2"]["train_image_digest_after"] == LB
    assert raw["v2"]["funded_pod_image_after"] == LB_REF
    assert raw["v2"]["worker_code_fingerprint_after"] == LB_FP
    assert raw["v2"]["training"]["base_lr"] == tomllib.loads(text)["v2"]["training"]["base_lr"]
    p = tmp_path / "pod.toml"
    p.write_text(out)
    wcfg = load_chain_config(p)
    v2b = int(tcfg.training.v2_from_block or 0)
    for blk in (v2b, v2b + 36_000, v2b + 3_600_000):
        want = lane_b_leg_contract_image(tcfg, tcfg.training.at_block(blk))
        got = wcfg.training.at_block(blk)
        assert got.train_image_digest == LB
        assert contract_digest(got) == contract_digest(want)
        assert numerics_contract_digest(got) == numerics_contract_digest(
            tcfg.training.at_block(blk))


def test_unset_contract_is_the_same_object(cfg):
    from cascade.trainer.leg_pins import lane_b_leg_contract_image

    c = cfg.training.at_block(0)
    assert lane_b_leg_contract_image(cfg, c) is c
