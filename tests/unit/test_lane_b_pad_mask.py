"""Lane B judging scores short histories with the pad mask from
``[lane_b] pad_mask_from_block`` (code default 9619200): a plain lane B default
(owner 2026-11-24: lane B rules need no network activation), independent of the
network gate ``[eval] pad_mask_from_block``.

Pinned here, torch-free (the evaluator, the eval host and the eval pod are
stand-ins that record the keywords they were called with):

* the knob defaults to 9619200, is parsed by the loader (TOML value -> config,
  absent key -> default) and refuses bad values;
* lane A (``EvaluationMixin._evaluate`` as the duel calls it) stays on the
  edge-pad when only the lane B gate is in force;
* the validator's lane B judge and its merge-acceptance scoring, and the
  trainer's self-judge and merge scores, pass the mask at/after the block and
  nothing before it — both sides at the same block;
* a private eval host without the pad-mask request schema refuses a lane B
  request before any upload (fail closed);
* the network gate still turns the mask on for lane B, and lane A with it."""

from __future__ import annotations

import dataclasses
import json
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]
DEFAULT = 9_619_200
PTR = "metro-v1:trained:hippius:org/ckpt@sha256:" + "b" * 64
CAND = "metro-v1:trained:hippius:org/ckpt@sha256:" + "c" * 64
GEN = "hippius:org/gen@sha256:" + "a" * 64


def _cfg(*, lane_b: int | None = None, eval_gate: int = 0):
    """The checked-in chain.toml; ``lane_b=None`` keeps the code default."""
    from cascade.shared.config import load_chain_config

    cfg = load_chain_config(REPO / "chain.toml")
    lb = cfg.lane_b if lane_b is None else dataclasses.replace(
        cfg.lane_b, pad_mask_from_block=lane_b)
    return dataclasses.replace(
        cfg, lane_b=lb, eval=dataclasses.replace(cfg.eval, pad_mask_from_block=eval_gate))


# ── the knob ────────────────────────────────────────────────────────────────

def test_knob_defaults_to_the_block_and_round_trips_through_the_loader():
    from cascade.shared.config import (
        LANE_B_PAD_MASK_FROM_BLOCK,
        LaneBConfig,
        load_chain_config,
        parse_chain_config,
        parse_lane_b,
    )

    assert LANE_B_PAD_MASK_FROM_BLOCK == DEFAULT
    fields = {f.name: f.default for f in dataclasses.fields(LaneBConfig)}
    assert fields["pad_mask_from_block"] == DEFAULT
    assert parse_lane_b({}).pad_mask_from_block == DEFAULT
    assert parse_lane_b({}) == LaneBConfig()
    for name in ("chain.toml", "chain.testnet.toml"):
        raw = tomllib.loads((REPO / name).read_text())
        # the checked-in files do not carry the key: the code default is the rule
        assert "pad_mask_from_block" not in raw.get("lane_b", {}), name
        cfg = load_chain_config(REPO / name)
        assert cfg.lane_b.pad_mask_from_block == DEFAULT, name
        assert cfg.eval.pad_mask_from_block == 0, name      # the network gate is untouched
    raw = tomllib.loads((REPO / "chain.toml").read_text())
    for value in (9_700_200, 0):
        raw["lane_b"]["pad_mask_from_block"] = value
        got = parse_chain_config(raw)
        assert got.lane_b.pad_mask_from_block == value
        assert got.eval.pad_mask_from_block == 0
    for bad in (-1, True, "9619200", 9619200.0, None):
        raw["lane_b"]["pad_mask_from_block"] = bad
        with pytest.raises(ValueError, match=r"\[lane_b\] pad_mask_from_block"):
            parse_chain_config(raw)
        with pytest.raises(ValueError, match=r"\[lane_b\] pad_mask_from_block"):
            parse_lane_b({"pad_mask_from_block": bad})
    # the [eval] guardrail keeps its own message
    raw["lane_b"].pop("pad_mask_from_block")
    raw["eval"]["pad_mask_from_block"] = -1
    with pytest.raises(ValueError, match=r"\[eval\] pad_mask_from_block"):
        parse_chain_config(raw)


def test_the_default_block_is_an_epoch_boundary_of_the_checked_in_schedule():
    """Both judges read the rule at an epoch-grid block (the trainer at the
    settlement boundary, the validator at the manifest's floored one)."""
    from cascade.shared.config import effective_epoch_blocks

    cfg = _cfg()
    assert DEFAULT % effective_epoch_blocks(cfg.round, DEFAULT) == 0


def test_lane_b_gate_truth_table():
    from cascade.shared.config import lane_b_pad_mask_active, pad_mask_active

    def cfg(lane_b, eval_gate=0):
        return SimpleNamespace(lane_b=SimpleNamespace(pad_mask_from_block=lane_b),
                               eval=SimpleNamespace(pad_mask_from_block=eval_gate))

    on = cfg(DEFAULT)
    assert not lane_b_pad_mask_active(on, None)
    assert not lane_b_pad_mask_active(on, DEFAULT - 1)
    assert lane_b_pad_mask_active(on, DEFAULT) and lane_b_pad_mask_active(on, DEFAULT + 900)
    # 0 = never by this key
    assert not lane_b_pad_mask_active(cfg(0), 10 ** 9)
    # the network gate alone turns lane B on, from ITS block
    net = cfg(0, eval_gate=9_000_000)
    assert lane_b_pad_mask_active(net, 9_000_000) and not lane_b_pad_mask_active(net, 8_999_999)
    # whichever block comes first
    both = cfg(DEFAULT, eval_gate=9_000_000)
    assert lane_b_pad_mask_active(both, 9_000_000)
    # the lane A gate never reads the lane B key
    assert not pad_mask_active(on.eval, DEFAULT + 900)
    # a config without the tables (a test stand-in) is off, never an error
    assert not lane_b_pad_mask_active(SimpleNamespace(), DEFAULT)
    assert not lane_b_pad_mask_active(None, DEFAULT)
    # the real config objects
    real = _cfg()
    assert lane_b_pad_mask_active(real, DEFAULT) and not lane_b_pad_mask_active(real, DEFAULT - 900)
    assert not pad_mask_active(real.eval, DEFAULT)


# ── validator ───────────────────────────────────────────────────────────────

class _Forecasts(list):
    def close(self):
        pass


def _record_scorers(monkeypatch):
    """Stand-ins for the local scorer and the private eval host transport;
    returns the list of ``pad_mask`` keywords they saw (``"absent"`` = the
    pre-rule call)."""
    import cascade.validator.eval_offload as eo
    import cascade.validator.evaluator as ev

    seen = []

    def fake_local(dest, windows, **kw):
        seen.append(kw.get("pad_mask", "absent"))
        return []

    def fake_host(host, dest, windows, **kw):
        seen.append(kw.get("pad_mask", "absent"))
        return _Forecasts()

    monkeypatch.setattr(ev, "evaluate_checkpoint", fake_local)
    monkeypatch.setattr(eo, "forecasts_via_host", fake_host)
    return seen


def _eval_runner(cfg, tmp_path, *, private: bool):
    return SimpleNamespace(evaluate_fn=None, _fetch_checkpoint_dir=lambda _: tmp_path,
                           cfg=cfg, device="cpu", private_eval_timeout_s=60,
                           private_eval_host_fn=(lambda: object()) if private else None)


@pytest.mark.parametrize("private", [False, True], ids=["local", "private-host"])
def test_lane_a_stays_on_the_edge_pad_when_only_the_lane_b_gate_is_in_force(
        monkeypatch, tmp_path, private):
    from cascade.validator.evaluation import EvaluationMixin

    cfg = _cfg()                                  # lane B default on, [eval] gate 0
    seen = _record_scorers(monkeypatch)
    runner = _eval_runner(cfg, tmp_path, private=private)
    entry = SimpleNamespace(size=cfg.training.arch_preset)
    # the duel / king-check call shape: a boundary, no pad_mask keyword
    for block in (None, DEFAULT - 900, DEFAULT, DEFAULT + 900, 10 ** 9):
        EvaluationMixin._evaluate(runner, entry, [], cfg.training, block=block)
    assert seen == ["absent"] * 5
    # ... and the network gate still switches lane A on, exactly as before
    seen.clear()
    runner.cfg = _cfg(eval_gate=DEFAULT)
    for block in (DEFAULT - 900, DEFAULT):
        EvaluationMixin._evaluate(runner, entry, [], cfg.training, block=block)
    assert seen == ["absent", True]


def test_lane_a_call_sites_never_ask_for_the_lane_b_rule():
    """Every ``_evaluate`` caller outside the two lane B sites passes no
    ``pad_mask`` and never names the lane B helper."""
    import ast

    lane_a = ("cascade/validator/loop.py", "cascade/validator/king_check.py",
              "cascade/audit/rederive.py", "cascade/validator/satellite.py")
    for path in lane_a:
        text = (REPO / path).read_text()
        assert "lane_b_pad" not in text, f"{path} reads the lane B pad-mask rule"
    for path in ("cascade/validator/loop.py", "cascade/validator/king_check.py",
                 "cascade/validator/evaluation.py"):
        text = (REPO / path).read_text()
        calls = [n for n in ast.walk(ast.parse(text)) if isinstance(n, ast.Call)
                 and getattr(n.func, "attr", "") == "_evaluate"]
        assert calls or path.endswith("evaluation.py")
        for call in calls:
            seg = ast.get_source_segment(text, call)
            assert "pad" not in seg, f"{path}: a lane A scoring call passes the mask: {seg[:80]}"
    # the two lane B sites both do
    for path in ("cascade/validator/lane_b.py", "cascade/validator/merge_acceptance.py"):
        text = (REPO / path).read_text()
        calls = [ast.get_source_segment(text, n) for n in ast.walk(ast.parse(text))
                 if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "_evaluate"]
        assert calls and all("pad_kw" in seg for seg in calls), path


def _expert_manifest(round_id: str, created_block: int):
    from cascade.shared.expert_manifest import ExpertEntry, ExpertManifest

    e = ExpertEntry(miner_hotkey="hk", miner_uid=1, gen_ref=GEN, domain="energy",
                    selection={0: [1, 2]}, exclude={}, base_king_pointer=PTR,
                    rebased_pointer=CAND, corpus_digest="cd", train_block=5, commit_block=4)
    return ExpertManifest(round_id=round_id, created_block=created_block, king_pointer=PTR,
                          lineage_tokens=1, entries=(e,))


def _judge_round(monkeypatch, tmp_path, cfg, created_block: int, *, private: bool):
    """The real ``_lane_b_judge_experts`` over the real ``_evaluate``: the
    verdict maths is a stand-in that scores one candidate."""
    import cascade.validator.expert_lane as vel
    from cascade.shared.manifest import TrainedEntry, TrainingManifest
    from cascade.validator.evaluation import EvaluationMixin
    from cascade.validator.lane_b import LaneBMixin
    from cascade.validator.loop import ValidatorRunner

    em = _expert_manifest(str(created_block), created_block)
    text = em.to_json()

    def fake_judge_manifest(manifest, **kw):
        kw["evaluate"](CAND)
        return []

    monkeypatch.setattr(vel, "judge_manifest", fake_judge_manifest)

    class Runner(LaneBMixin):
        _evaluate = EvaluationMixin._evaluate
        _epoch_start_block = ValidatorRunner._epoch_start_block
        evaluate_fn = None
        verify_signatures = False
        device = "cpu"
        private_eval_timeout_s = 60
        _lane_b_window_source = object()

        def __init__(self):
            self.cfg = cfg
            self.private_eval_host_fn = (lambda: object()) if private else None

        def _lane_b_read(self, key):
            return text

        def _verdict_windows(self, source, base_seed, *, block=None):
            return []

        def _training_for(self, manifest):
            return cfg.training

        def _lane_b_sentinel_kw(self, manifest):
            return {}

        def _lane_b_merge_ops(self, fetch_dir):
            return SimpleNamespace(merge_check=None)

        def _lane_b_leg_base_contract(self, block):
            return None

        def _fetch_checkpoint_dir(self, e):
            return tmp_path

    king = TrainedEntry(miner_hotkey="5King", miner_uid=1, role="king", gen_ref=GEN,
                        trained_pointer=PTR, corpus_digest="k", train_block=1500)
    manifest = TrainingManifest(round_id=str(em.round_id), created_block=created_block,
                                contract_digest="c", base_arch_digest="b", eval_dataset="d",
                                entries=[king], expert_manifest_sha256=em.digest())
    runner = Runner()
    got = runner._lane_b_judge_experts(manifest)
    assert got.rows == [] and got.apply, got.rows      # judged, never an error row
    return got.block


@pytest.mark.parametrize("private", [False, True], ids=["local", "private-host"])
def test_validator_lane_b_judge_masks_from_the_block_and_pads_before_it(
        monkeypatch, tmp_path, private):
    cfg = _cfg()
    seen = _record_scorers(monkeypatch)
    # the settlement before the block: king + candidate, both the old call
    block = _judge_round(monkeypatch, tmp_path, cfg, DEFAULT - 900 + 7, private=private)
    assert block == DEFAULT - 900 and seen == ["absent", "absent"]
    seen.clear()
    # the settlement AT the block (the manifest's block floors to it)
    block = _judge_round(monkeypatch, tmp_path, cfg, DEFAULT + 7, private=private)
    assert block == DEFAULT and seen == [True, True]
    seen.clear()
    # 0 = never by the lane B key (and the network gate is off)
    _judge_round(monkeypatch, tmp_path, _cfg(lane_b=0), DEFAULT + 900, private=private)
    assert seen == ["absent", "absent"]
    seen.clear()
    # the network gate alone still masks lane B
    _judge_round(monkeypatch, tmp_path, _cfg(lane_b=0, eval_gate=DEFAULT), DEFAULT,
                 private=private)
    assert seen == [True, True]


def test_validator_merge_acceptance_scores_ask_for_the_lane_b_rule(monkeypatch, tmp_path):
    """``verify_acceptance`` scores through ``runner._evaluate`` with the lane
    B keyword read at the acceptance block; the keyword reaches the scorer."""
    from cascade.validator.evaluation import EvaluationMixin, lane_b_pad_kw

    cfg = _cfg()
    assert lane_b_pad_kw(cfg, DEFAULT - 1) == {}
    assert lane_b_pad_kw(cfg, None) == {}
    assert lane_b_pad_kw(cfg, DEFAULT) == {"pad_mask": True}
    assert lane_b_pad_kw(_cfg(lane_b=0), DEFAULT) == {}
    assert lane_b_pad_kw(_cfg(lane_b=0, eval_gate=DEFAULT), DEFAULT) == {"pad_mask": True}
    seen = _record_scorers(monkeypatch)
    runner = _eval_runner(cfg, tmp_path, private=False)
    entry = SimpleNamespace(size=cfg.training.arch_preset)
    for block in (DEFAULT - 900, DEFAULT):
        # the call verify_acceptance makes (cascade/validator/merge_acceptance.py)
        EvaluationMixin._evaluate(runner, entry, [], cfg.training, block=block,
                                  **lane_b_pad_kw(cfg, block))
    assert seen == ["absent", True]
    src = (REPO / "cascade" / "validator" / "merge_acceptance.py").read_text()
    assert "block=block, **lane_b_pad_kw(cfg, block))" in src


def test_a_stale_eval_host_refuses_a_lane_b_request_before_any_upload(monkeypatch, tmp_path):
    """Design point: the eval host check gets the lane B decision. A host
    whose worker lacks the pad-mask schema holds the round (fail closed) and
    receives nothing but the probe."""
    import cascade.eval.checkpoint_guard as guard
    import cascade.validator.eval_offload as eo
    import cascade.validator.private_worker as pw
    from cascade.trainer.remote import RemoteHost
    from cascade.validator.evaluation import EvaluationMixin, lane_b_pad_kw

    cfg = _cfg()
    host = RemoteHost("gpu-fixture", "fixture", user="ubuntu", port=40123, workdir="/w")
    contract = cfg.training.contract_for(cfg.training.arch_preset)
    fields = list(dataclasses.asdict(contract))
    old = [pw.SCHEMA, pw.SCHEMA_QUANTILES, pw.SCHEMA_QUANTILES_BATCHED]
    calls = []

    def run(argv, timeout):
        calls.append(argv)
        if argv[0] == "ssh" and " -c " in argv[-1]:               # the compatibility probe
            return SimpleNamespace(returncode=0, stderr="", stdout=json.dumps(
                {"contract_fields": fields, "schemas": old}))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(guard, "verify_checkpoint", lambda *a, **k: None)
    monkeypatch.setattr(eo, "_ensure_host_release", lambda *a, **k: None)
    monkeypatch.setattr(eo, "run_ssh", run)
    runner = _eval_runner(cfg, tmp_path, private=True)
    runner.private_eval_host_fn = lambda: host
    entry = SimpleNamespace(size=cfg.training.arch_preset)
    with pytest.raises(eo.PrivateEvalUnavailable, match="out of date"):
        EvaluationMixin._evaluate(runner, entry, [], cfg.training, block=DEFAULT,
                                  **lane_b_pad_kw(cfg, DEFAULT))
    # the probe ran; nothing was copied to the host (the rest is the cleanup)
    assert calls and " -c " in calls[0][-1]
    assert all(argv[0] == "ssh" for argv in calls), [argv[0] for argv in calls]
    # the same host with the pad-mask worker is not refused by the check
    new = SimpleNamespace(returncode=0, stderr="", stdout=json.dumps(
        {"contract_fields": fields, "schemas": [*old, pw.SCHEMA_PAD_MASK]}))
    eo.check_private_worker(host, contract, run=lambda argv, timeout: new, pad_mask=True)


# ── trainer ─────────────────────────────────────────────────────────────────

class _RecordingPod:
    def __init__(self):
        self.seen = []

    def evaluate(self, pointer, windows, **kw):
        self.seen.append(kw.get("pad_mask", "absent"))
        return []

    def merge_check(self, *a, **k):
        return None


def _trainer_ops(monkeypatch, cfg, pod):
    """``RunnerLaneBOps`` over the checked-in config's lane B / eval tables;
    the contract, window and decode reads its judge makes are stand-ins."""
    import cascade.shared.config as sc
    import cascade.shared.era as era
    import cascade.validator.expert_lane as vel
    from cascade.trainer.lane_b_driver import RunnerLaneBOps

    contract = SimpleNamespace(primary_size="CONTRACT")
    stub = SimpleNamespace(
        lane_b=cfg.lane_b, eval=cfg.eval,
        training=SimpleNamespace(at_block=lambda b: contract),
        round=None, quantile_head_at=lambda b: True)
    monkeypatch.setattr(era, "settlement_contract_block", lambda r, b: b)
    monkeypatch.setattr(sc, "shared_ladder_quantile_batch", lambda e, b: 3)
    monkeypatch.setattr(vel, "verdict_windows", lambda cfg, src, seed, block: [])

    def fake_judge_manifest(manifest, **kw):
        kw["evaluate"](CAND)                      # one candidate scored
        return []

    monkeypatch.setattr(vel, "judge_manifest", fake_judge_manifest)
    runner = SimpleNamespace(cfg=stub, _fetch_checkpoint_dir=lambda p: "/nowhere")
    return RunnerLaneBOps(runner, None, None, offload=pod)


@pytest.mark.parametrize("where", ["pod", "local"])
def test_trainer_self_judge_and_merge_scores_mask_from_the_same_block(monkeypatch, where):
    import cascade.trainer.lane_b_offload as off
    import cascade.validator.evaluator as ev

    seen_local = []
    monkeypatch.setattr(ev, "evaluate_checkpoint",
                        lambda ckpt, windows, **kw:
                        seen_local.append(kw.get("pad_mask", "absent")) or [])
    if where == "local":
        monkeypatch.setenv(off.LOCAL_EVAL_ENV, "1")
    else:
        monkeypatch.delenv(off.LOCAL_EVAL_ENV, raising=False)

    def run(cfg, block):
        pod = _RecordingPod()
        ops = _trainer_ops(monkeypatch, cfg, pod if where == "pod" else None)
        seen_local.clear()
        ops.judge(_expert_manifest("7", block), "7", block)       # king + one candidate
        ops.merge_scores(CAND, block)                              # the acceptance scores
        return list(pod.seen if where == "pod" else seen_local)

    cfg = _cfg()
    assert run(cfg, DEFAULT - 900) == ["absent"] * 3
    assert run(cfg, DEFAULT) == [True] * 3
    assert run(cfg, DEFAULT + 900) == [True] * 3
    assert run(_cfg(lane_b=0), DEFAULT + 900) == ["absent"] * 3
    assert run(_cfg(lane_b=0, eval_gate=DEFAULT), DEFAULT) == [True] * 3


def test_trainer_and_validator_agree_at_every_boundary_around_the_block(monkeypatch, tmp_path):
    """One config, one boundary: the trainer's self-judge and the validator's
    judge take the same side of the rule."""
    import cascade.trainer.lane_b_offload as off

    cfg = _cfg()
    monkeypatch.delenv(off.LOCAL_EVAL_ENV, raising=False)
    for boundary in (DEFAULT - 1800, DEFAULT - 900, DEFAULT, DEFAULT + 900):
        seen = _record_scorers(monkeypatch)
        # the validator floors the manifest's created_block to the boundary
        assert _judge_round(monkeypatch, tmp_path, cfg, boundary + 11, private=True) == boundary
        pod = _RecordingPod()
        ops = _trainer_ops(monkeypatch, cfg, pod)
        ops.judge(_expert_manifest("7", boundary), "7", boundary)
        want = [True, True] if boundary >= DEFAULT else ["absent", "absent"]
        assert seen == want and pod.seen == want, boundary


# ── nothing a satellite parses changes ──────────────────────────────────────

def test_the_rule_adds_no_wire_field_and_the_satellite_never_reads_it():
    """The decision is recomputed from config + block on each side; it is not
    a field of the expert manifest, the receipt's lane B row or a pod reply.
    The satellite replays signed rows (no scoring) and names neither helper."""
    from cascade.shared.expert_manifest import ExpertEntry, ExpertManifest
    from cascade.shared.receipt import RoundReceipt

    for cls in (ExpertEntry, ExpertManifest, RoundReceipt):
        names = {f.name for f in dataclasses.fields(cls)}
        assert not any("pad_mask" in n for n in names), cls.__name__
    for path in ("cascade/validator/satellite.py", "cascade/shared/receipt.py",
                 "cascade/shared/expert_manifest.py", "cascade/shared/netconfig.py",
                 "cascade/audit/checks.py"):
        assert "pad_mask" not in (REPO / path).read_text(), path
