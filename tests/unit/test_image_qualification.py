"""DEC-CA-0067 owner rule, ENFORCED: the trainer uses the ``[v2] *_after`` pins
only with a valid ``qualifications/<from12>-to-<to12>.json`` record for exactly
that (current image -> after image) pair.

* missing record / other pair / any equal=false / a required world missing
  (required = the GPU counts of the rentable SKUs; world 1 only with a 1-GPU
  SKU) / resume not tested and equal at every required world / fingerprint
  mismatch => refused (rent, dispatch, lane pool, the
  funded leg before its corpus) as an operator fault, never the breaker;
* a valid record => allowed; the emergency override => allowed + ERROR +
  operator alert; pre-switch legs and unarmed configs are unaffected;
* the override knob is loader-parsed (round trip) and ships false;
* scripts/write_image_qualification.py builds a valid record from harness
  outputs (pure-stdlib safetensors hashing) and refuses incomplete evidence.
"""
from __future__ import annotations

import hashlib
import json
import re
import struct
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

import cascade.shared.activation as A
from cascade.shared import image_qualification as Q
from cascade.shared.config import load_chain_config
from tests.unit.test_image_after_repin import (  # noqa: F401
    AFTER,
    FP16,
    RC16,
    REPO,
    SW,
    _LaneHost,
    acfg,
)

RC15 = "sha256:5d41d94bc0c0d3ae3dfd042b0cc7e4d900c7d1f48173808436c12bf764a67641"
# The 8x/4x H100/H200 ladder these cases were written for. The shipped mainnet
# list is 8x only since S0a (R6x typed the deployed value), which needs world 8
# alone; the fixture pins the wider ladder so the 4-GPU cases stay covered.
LADDER_SKUS = ("8xH200", "8xH100", "4xH200", "4xH100")


@pytest.fixture
def armed(acfg, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(Q, "QUALIFICATIONS_DIR", tmp_path / "qualifications")
    cfg = A.apply_image_decoupled_activation(acfg, SW)
    return replace(cfg, round=replace(cfg.round, funded_pod_skus=LADDER_SKUS))


def _pair(cfg):
    return (cfg.training.v2_contract.train_image_digest, cfg.v2.train_image_digest_after,
            cfg.round.worker_code_fingerprint, cfg.v2.worker_code_fingerprint_after)


def build_manifest(image: str, fp: str) -> dict:
    return {"schema": Q.BUILD_SCHEMA, "builder": Q.BUILDER, "run_id": "45999",
            "image": "ghcr.io/tensorlink-ai/cascade-worker@sha256:" + Q.image_hex(image),
            "source_commit": "1" * 39 + "2", "lock_sha256": "3" * 63 + "4", "lock_frozen": True,
            "worker_code_fingerprint": fp, "torch": "2.4.1+cu124", "cuda": "12.4",
            "cuda_arch_list": ["sm_80", "sm_86", "sm_89", "sm_90"], "python": "3.11.10"}


def smoke_doc(image: str, roles=Q.FLEET_SMOKE_ROLES) -> dict:
    out = {}
    for r in roles:
        out[r] = {"role": r, "passed": True, "run_id": "qual-1", "gpus": 8, "detail": "pass"}
        if r in Q.TRAINING_SMOKE_ROLES:
            out[r].update(steps=30, final_loss=6.3)
        if r == "lane_b_expert_bf16":
            out[r]["bf16_autocast"] = True
        if r == "mkt_flat_context":
            out[r].update(grads_finite=True, forward_sha256="5" * 63 + "6")
    return {"image": "sha256:" + Q.image_hex(image), "roles": out}


def walls_doc(image: str, skus=LADDER_SKUS) -> dict:
    return {"image": "sha256:" + Q.image_hex(image),
            "skus": {s: {"gpus": Q.sku_gpus(s), "steps_per_s": 1.9, "measured_steps": 28,
                         "wall_seconds": 13300, "run_id": "walls-1"} for s in skus}}


def golden_doc(image: str) -> dict:
    return {"schema": Q.GOLDEN_SCHEMA, "image": "sha256:" + Q.image_hex(image),
            "gpu_name": "NVIDIA GeForce RTX 4090", "harness": {"steps": 3},
            "worlds": {"8": {"fresh": {}}}}


def _gold_text(image: str) -> str:
    return json.dumps(golden_doc(image), sort_keys=True)


def _good(cfg) -> dict:
    frm, to, ffp, tfp = _pair(cfg)
    comp = {"manifest_sha256": "a" * 64, "tensors": 3, "equal": True,
            "resume_manifest_sha256": "b" * 64, "resume_equal": True}
    sha = lambda t: hashlib.sha256(t.encode()).hexdigest()  # noqa: E731
    return {"schema": Q.SCHEMA, "from_image": "sha256:" + Q.image_hex(frm),
            "to_image": "sha256:" + Q.image_hex(to),
            "from_worker_code_fingerprint": ffp, "to_worker_code_fingerprint": tfp,
            "date_utc": "2026-11-01T08:22:00Z", "run_ids": ["qual-1"], "world_sizes": [4, 8],
            "resume_tested": True, "comparisons": {"4": dict(comp), "8": dict(comp)},
            "golden": {"from": sha(_gold_text(frm)), "to": sha(_gold_text(to))},
            "build": build_manifest(to, tfp), "smoke": smoke_doc(to),
            "measured_walls": walls_doc(to, cfg.round.funded_pod_skus)}


def _write(cfg, obj, name=None):
    frm, to, _, _ = _pair(cfg)
    d = Q.QUALIFICATIONS_DIR
    (d / Q.GOLDEN_DIRNAME).mkdir(parents=True, exist_ok=True)
    for img in (frm, to):
        (d / Q.GOLDEN_DIRNAME / Q.golden_filename(img)).write_text(_gold_text(img))
    (d / (name or Q.record_filename(frm, to))).write_text(json.dumps(obj))


def _hook(cfg, tmp_path, fp=FP16):
    from cascade.trainer.leg_pins import dispatch_host_hook

    src = tmp_path / "chain.toml"
    src.write_text((REPO / "chain.toml").read_text())
    runner = SimpleNamespace(cfg=cfg, deployed_chain_toml=src, work_root=tmp_path,
                             _push_deployed_chain_toml=lambda h, **kw: h)
    return dispatch_host_hook(runner, fingerprint_fn=lambda h, fresh=False: fp,
                              image_fn=lambda h, fresh=False: RC16)


# ── the verdict ──────────────────────────────────────────────────────────────


def test_missing_record_refuses_every_post_switch_path(armed, tmp_path):
    from cascade.trainer.faults import _lane_fault, _OperatorFault
    from cascade.trainer.leg_pins import (
        ImageAfterUnqualified,
        LegImageMismatch,
        after_image_refusal,
        leg_contract_scope,
        leg_round,
    )
    from cascade.trainer.remote import RemoteHost

    st = Q.qualification_status(armed)
    assert not st.usable and "no qualification record" in st.reason
    assert after_image_refusal(armed)
    host = RemoteHost(name="lane", host="10.0.0.1", workdir="/w")
    with pytest.raises(ImageAfterUnqualified) as ei:
        _hook(armed, tmp_path)(host, SW)                        # dispatch
    assert isinstance(ei.value, LegImageMismatch) and isinstance(ei.value, _OperatorFault)
    runner = SimpleNamespace(cfg=armed)
    with leg_contract_scope(runner, armed.training.at_block(SW)), \
            pytest.raises(ImageAfterUnqualified):
        leg_round(runner)                                        # rent
    # pre-switch legs are untouched: current pins, current image
    with leg_contract_scope(runner, armed.training.at_block(SW - 3600)):
        assert leg_round(runner) is armed.round
    cur = _hook(armed, tmp_path, fp=armed.round.worker_code_fingerprint)
    assert cur(host, SW - 3600) is host
    assert not _lane_fault(ImageAfterUnqualified("x"))           # never the lane breaker


def test_valid_record_allows_the_after_release(armed, tmp_path):
    from cascade.trainer.leg_pins import after_image_refusal, leg_contract_scope, leg_round
    from cascade.trainer.remote import RemoteHost

    _write(armed, _good(armed))
    st = Q.qualification_status(armed)
    assert st.usable and st.qualified and not st.override
    assert after_image_refusal(armed) == ""
    runner = SimpleNamespace(cfg=armed)
    with leg_contract_scope(runner, armed.training.at_block(SW)):
        assert leg_round(runner).worker_code_fingerprint == FP16
    host = RemoteHost(name="lane", host="10.0.0.1", workdir="/w")
    assert _hook(armed, tmp_path)(host, SW).chain_toml.endswith("chain.deployed.after.toml")


def _mut(path, value):
    def f(obj):
        node = obj
        for p in path[:-1]:
            node = node[p]
        if value is KeyError:
            node.pop(path[-1])
        else:
            node[path[-1]] = value
        return obj
    return f


@pytest.mark.parametrize("mutate, why", [
    (_mut(("to_image",), RC15), "to_image"),
    (_mut(("from_image",), RC16), "from_image"),
    (_mut(("comparisons", "8", "equal"), False), "world 8: equal"),
    (_mut(("comparisons", "4", "resume_equal"), False), "world 4: resume_equal"),
    (_mut(("comparisons", "8", "resume_manifest_sha256"), KeyError), "world 8: resume_manifest"),
    (_mut(("world_sizes",), [8]), "lacks [4]"),                 # a configured 4-GPU SKU
    (_mut(("world_sizes",), [1, 4]), "lacks [8]"),
    (_mut(("resume_tested",), False), "resume_tested"),
    (_mut(("comparisons", "8"), KeyError), "world 8: no comparison"),
    (_mut(("comparisons", "4", "manifest_sha256"), "short"), "manifest_sha256"),
    (_mut(("to_worker_code_fingerprint",), "e" * 64), "to_worker_code_fingerprint"),
    (_mut(("run_ids",), []), "run_ids"),
    (_mut(("schema",), "v0"), "schema"),
])
def test_any_gap_in_the_record_refuses(armed, mutate, why):
    _write(armed, mutate(_good(armed)))
    st = Q.qualification_status(armed)
    assert not st.usable and why in st.reason, st.reason


def test_required_worlds_are_the_rentable_skus_gpu_counts(armed):
    assert Q.required_worlds(armed) == (4, 8)               # the 8x/4x H100/H200 ladder
    assert Q.required_worlds(load_chain_config(REPO / "chain.toml")) == (8,)  # mainnet: 8x only
    assert Q.required_worlds(load_chain_config(REPO / "chain.testnet.toml")) == (1,)
    assert Q.required_worlds_for_skus(["8xH200", "8xH100"]) == (8,)
    assert Q.required_worlds_for_skus(["8xH200", "H100"]) == (1, 8)
    assert Q.required_worlds_for_skus([]) == Q.DEFAULT_REQUIRED_WORLDS
    rnd = replace(armed.round, funded_pod_skus=("8xH200",), funded_pod_sku="4xH100")
    assert Q.required_worlds(replace(armed, round=rnd)) == (4, 8)


def test_world_1_not_required_without_a_one_gpu_sku(armed):
    rec = _good(armed)
    assert "1" not in rec["comparisons"]
    _write(armed, rec)
    assert Q.qualification_status(armed).qualified
    # an extra listed size needs equality, not a resume check
    rec["world_sizes"] = [1, 4, 8]
    rec["comparisons"]["1"] = {"manifest_sha256": "c" * 64, "tensors": 3, "equal": True}
    _write(armed, rec)
    assert Q.qualification_status(armed).qualified
    rec["comparisons"]["1"]["equal"] = False
    _write(armed, rec)
    assert "world 1: equal" in Q.qualification_status(armed).reason


def test_a_one_gpu_sku_makes_world_1_required(armed):
    cfg = replace(armed, round=replace(armed.round,
                                       funded_pod_skus=(*armed.round.funded_pod_skus, "H100")))
    _write(cfg, _good(cfg))
    st = Q.qualification_status(cfg)
    assert not st.usable and "lacks [1]" in st.reason


def test_only_8_gpu_skus_need_only_world_8(armed):
    cfg = replace(armed, round=replace(armed.round, funded_pod_skus=("8xH200", "8xH100")))
    rec = _good(cfg)
    rec["world_sizes"] = [8]
    rec["comparisons"].pop("4")
    _write(cfg, rec)
    assert Q.qualification_status(cfg).qualified


def test_a_record_for_another_pair_does_not_count(armed):
    other = _good(armed)
    other["to_image"] = RC15
    _write(armed, other, name=Q.record_filename(_pair(armed)[0], RC15))
    st = Q.qualification_status(armed)
    assert not st.usable and "no qualification record" in st.reason


def test_override_allows_and_is_loud(armed, monkeypatch):
    from cascade.trainer.leg_pins import after_image_refusal, log_image_qualification

    cond = log_image_qualification(armed)
    assert cond["code"] == "image_after_unqualified"
    over = replace(armed, v2=replace(armed.v2, image_after_unqualified_override=True,
                                     image_after_unqualified_override_until="2099-01-01"))
    st = Q.qualification_status(over)
    assert st.usable and st.override and not st.qualified
    assert after_image_refusal(over) == ""
    # capture the module logger's ERROR calls directly: an earlier test's
    # logging config (disabled loggers, a raised level) must not hide them
    import cascade.trainer.leg_pins as lp

    seen: list[str] = []
    monkeypatch.setattr(lp.log, "error", lambda msg, *a, **k: seen.append(msg % a))
    cond = log_image_qualification(over)
    assert cond["code"] == "image_after_override"
    assert any("image_after_unqualified_override" in m for m in seen)


def test_unarmed_config_is_unaffected():
    from cascade.trainer.leg_pins import after_image_refusal, image_qualification_condition

    cfg = load_chain_config(REPO / "chain.toml")
    assert Q.qualification_status(cfg).usable
    no_mkt = replace(cfg, marketcast=replace(cfg.marketcast, pod_image="",
                                             worker_code_fingerprint=""))
    assert after_image_refusal(cfg) == "" and image_qualification_condition(no_mkt) is None


def test_operator_alert_carries_the_condition(armed):
    from cascade.shared.config import RoundConfig
    from cascade.trainer.leg_pins import image_qualification_condition
    from cascade.trainer.operator_health import inspect_health

    cond = image_qualification_condition(armed)
    report = inspect_health(now=1, current_block=1, chain_timestamp=1, era=None,
                            last_settled_boundary=0, settlement_boundary=0, queues={},
                            balances={}, cfg=RoundConfig(), image_qualification=[cond])
    assert any(c["code"] == "image_after_unqualified" and c["scope"] == "image"
               for c in report["conditions"])
    plain = inspect_health(now=1, current_block=1, chain_timestamp=1, era=None,
                           last_settled_boundary=0, settlement_boundary=0, queues={},
                           balances={}, cfg=RoundConfig())
    assert not any(c["scope"] == "image" for c in plain["conditions"])


def test_an_unqualified_after_release_does_not_hide_the_marketcast_image(armed, monkeypatch):
    """Both gates can be closed at once: each image has its own alert and its
    own ERROR line."""
    import cascade.trainer.leg_pins as lp
    from cascade.shared.config import RoundConfig
    from cascade.trainer.operator_health import _image_qualification_conditions, inspect_health

    lapsed = replace(armed, marketcast=replace(armed.marketcast,
                                               pod_image_unqualified_override_until="2026-11-30"))
    monkeypatch.setattr(Q.time, "time", lambda: Q.parse_until("2026-12-01"))
    conds = _image_qualification_conditions(SimpleNamespace(cfg=lapsed))
    assert [c["code"] for c in conds] == ["image_after_unqualified", "mkt_image_unqualified"]
    assert "EXPIRED" in conds[1]["reason"]
    report = inspect_health(now=1, current_block=1, chain_timestamp=1, era=None,
                            last_settled_boundary=0, settlement_boundary=0, queues={},
                            balances={}, cfg=RoundConfig(), image_qualification=conds)
    assert {c["code"] for c in report["conditions"] if c["scope"] == "image"} == {
        "image_after_unqualified", "mkt_image_unqualified"}
    seen: list[str] = []
    monkeypatch.setattr(lp.log, "error", lambda msg, *a, **k: seen.append(msg % a))
    assert lp.log_image_qualification(lapsed)["code"] == "image_after_unqualified"
    assert len(seen) == 2 and "MarketCast" in seen[1]


def test_lane_pool_refuses_before_taking_a_lane(armed, tmp_path):
    from cascade.trainer.leg_pins import ImageAfterUnqualified
    from cascade.trainer.loop import TrainerRunner, _FinalLanePool

    hosts = [_LaneHost("new", "10.0.0.2")]
    pool = _FinalLanePool(hosts, lambda: hosts)
    hook = _hook(armed, tmp_path)
    calls = []
    d = SimpleNamespace(host_hook=hook,
                        dispatch=lambda host, **kw: calls.append(host) or host)
    with pytest.raises(ImageAfterUnqualified):
        TrainerRunner._dispatch_on_free_lane(d, pool, hosts, describe="x",
                                             role="challenger", contract_block=SW)
    assert calls == [] and [h.name for h in pool.known_hosts()] == ["new"]


def test_funded_leg_refused_before_corpus_or_rent_unburned(armed):
    from cascade.trainer.leg_pins import ImageAfterUnqualified
    from cascade.trainer.runner_funded_legs import _FundedLegMixin

    seen = []
    runner = SimpleNamespace(
        cfg=armed, _funded_leg_failures={},
        _record_funded_failure=lambda hk, msg, **kw: seen.append((hk, msg, kw)),
        _rent_funded_host=lambda *a, **k: pytest.fail("rented on an unqualified image"))
    gen = SimpleNamespace(hotkey="hk", uid=1, ref="ns/g@sha256:" + "1" * 64)
    with pytest.raises(ImageAfterUnqualified):
        _FundedLegMixin._run_funded_leg_scoped(
            runner, None, gen, SimpleNamespace(base_seed=1), SW, armed.training.at_block(SW),
            "", warm_start_ref="")
    (hk, msg, kw), = seen
    assert kw["miner_fault"] is False and kw["burn"] is False and "not qualified" in msg


def test_a_marketcast_leg_is_never_refused_by_the_after_qualification(armed, tmp_path,
                                                                       monkeypatch):
    """2026-12-14: the [v2] override expiry refused a lane C leg (REFUSED — the
    post-switch after image is not qualified) although a MarketCast leg rents
    [marketcast] pod_image, gated by its own qualification only."""
    from cascade.trainer import runner_funded_legs as RFL
    from cascade.trainer.leg_pins import ImageAfterUnqualified, mkt_leg_scope, mkt_own_image_leg
    from cascade.trainer.remote import RemoteHost

    assert Q.qualification_status(armed).usable is False         # the after image IS unqualified
    mkt = replace(armed, marketcast=replace(
        armed.marketcast,
        pod_image="ghcr.io/tensorlink-ai/cascade-worker:worker-v2.1.0-mkt@sha256:" + "a" * 64,
        worker_code_fingerprint="b" * 64))

    class Past(Exception):
        pass

    def past(*a, **k):
        raise Past()

    monkeypatch.setattr(RFL, "_reupload_pending", past)
    seen = []
    runner = SimpleNamespace(
        cfg=mkt, _funded_leg_failures={},
        _record_funded_failure=lambda hk, msg, **kw: seen.append(msg))
    gen = SimpleNamespace(hotkey="hk", uid=1, ref="ns/g@sha256:" + "1" * 64)
    args = (runner, None, gen, SimpleNamespace(base_seed=1), SW, mkt.training.at_block(SW), "")
    assert not mkt_own_image_leg(runner)
    with pytest.raises(ImageAfterUnqualified):                   # lane A leg: still refused
        RFL._FundedLegMixin._run_funded_leg_scoped(*args, warm_start_ref="")
    seen.clear()
    with mkt_leg_scope(runner):
        assert mkt_own_image_leg(runner)
        with pytest.raises(Past):                                # got past the after gate
            RFL._FundedLegMixin._run_funded_leg_scoped(*args, warm_start_ref="")
        from cascade.trainer.leg_pins import dispatch_host_hook

        hook = dispatch_host_hook(runner, fingerprint_fn=lambda h, fresh=False: FP16,
                                  image_fn=lambda h, fresh=False: "")
        hook.require_qualified(SW)                               # dispatch pre-check: no raise
    assert seen == []
    host = RemoteHost(name="lane", host="10.0.0.1", workdir="/w")
    with pytest.raises(ImageAfterUnqualified):
        _hook(mkt, tmp_path)(host, SW)                          # outside the scope: refused


# ── the knob ─────────────────────────────────────────────────────────────────


def test_override_knob_round_trips_and_ships_false(tmp_path, monkeypatch):
    for path in ("chain.toml", "chain.testnet.toml"):
        assert load_chain_config(REPO / path).v2.image_after_unqualified_override is False
    text = (REPO / "chain.toml").read_text()
    on, n = re.subn(r"(?m)^image_after_unqualified_override\s*=.*$",
                    "image_after_unqualified_override = true\n"
                    'image_after_unqualified_override_until = "2026-11-29T00:00Z"', text)
    assert n == 1
    p = tmp_path / "chain.toml"
    p.write_text(on)
    now = Q.parse_until("2026-11-29T00:00Z") - 3600
    monkeypatch.setattr(Q.time, "time", lambda: now)
    assert load_chain_config(p).v2.image_after_unqualified_override is True
    p.write_text(on.replace("image_after_unqualified_override = true",
                            'image_after_unqualified_override = "yes"'))
    with pytest.raises(ValueError, match="image_after_unqualified_override"):
        load_chain_config(p)


# ── the helper ───────────────────────────────────────────────────────────────


def _safetensors(path: Path, tensors: dict[str, bytes]) -> None:
    header, off, blob = {}, 0, b""
    for k, raw in tensors.items():
        header[k] = {"dtype": "F32", "shape": [len(raw) // 4], "data_offsets": [off, off + len(raw)]}
        off += len(raw)
        blob += raw
    h = json.dumps(header).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(h)) + h + blob)


def _harness_out(root: Path, *, worlds=(4, 8), drift_world=None, resume=True,
                 gpu="NVIDIA GeForce RTX 4090") -> Path:
    """``qualify_pyramid_bitwise.py --solo`` output: B runs only."""
    rows = []
    for w in worlds:
        for run in ("B-fresh", "B-full6") + (("B-resume6",) if resume else ()):
            for f in ("weights.safetensors", "optimizer.safetensors"):
                raw = struct.pack("<4f", 1.0, 2.0, 3.0, float(w))
                if drift_world == w and run == "B-fresh":
                    raw = struct.pack("<4f", 1.0, 2.0, 3.0, 9.0)
                _safetensors(root / f"w{w}" / run / "ckpt" / f, {"layer.w": raw, "layer.b": raw})
        rows.append([w, "B fresh, 3 steps", "RAN", "compared against the golden file"])
        if resume:
            rows.append([w, "B: crash@3+resume vs 6 straight", "PASS", "bit-identical"])
    (root / "summary.json").write_text(json.dumps(
        {"rows": rows, "timing": [], "solo": True, "gpu_name": gpu,
         "harness": {"steps": 3, "resume_at": 3, "seed": 20261031, "channels": 32,
                     "contract_steps": 0, "groups": True}}))
    return root


def _helper():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "write_image_qualification", REPO / "scripts" / "write_image_qualification.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _from_golden(cfg, tmp_path, **kw) -> Path:
    """The FROM image's golden file, from its own --solo runs."""
    frm, _, ffp, _ = _pair(cfg)
    out = _harness_out(tmp_path / "from-qual", **kw)
    gdir = tmp_path / "from-golden"
    assert _helper().main(["--golden-only", "--to-image", frm, "--to-fingerprint", ffp,
                           "--qual-out", str(out), "--out-dir", str(gdir)]) == 0
    return gdir / Q.GOLDEN_DIRNAME / Q.golden_filename(frm)


def _evidence(cfg, tmp_path) -> list[str]:
    _, to, _, tfp = _pair(cfg)
    files = {"build": build_manifest(to, tfp), "smoke": smoke_doc(to),
             "walls": walls_doc(to, cfg.round.funded_pod_skus)}
    argv = []
    for k, v in files.items():
        f = tmp_path / f"{k}.json"
        f.write_text(json.dumps(v))
        argv += [{"build": "--build-manifest", "smoke": "--smoke", "walls": "--walls"}[k], str(f)]
    return argv


def _argv(cfg, out_dir, *outs, golden=None, evidence=()):
    frm, to, ffp, tfp = _pair(cfg)
    argv = ["--from-image", frm, "--to-image", to, "--from-fingerprint", ffp,
            "--to-fingerprint", tfp, "--run-id", "run-1", "--out-dir", str(out_dir),
            # the fixture's 8x/4x ladder (LADDER_SKUS); the shipped mainnet list
            # is 8x only since S0a, so the helper's chain.toml default is (8,)
            "--require-worlds", "4,8", *evidence]
    if golden is not None:
        argv += ["--golden", str(golden)]
    for o in outs:
        argv += ["--qual-out", str(o)]
    return argv


def test_helper_writes_a_record_the_trainer_accepts(armed, tmp_path):
    gold = _from_golden(armed, tmp_path)
    out = _harness_out(tmp_path / "qual")
    rc = _helper().main(_argv(armed, Q.QUALIFICATIONS_DIR, out, golden=gold,
                              evidence=_evidence(armed, tmp_path)))
    assert rc == 0
    rec = json.loads(next(Q.QUALIFICATIONS_DIR.glob("*-to-*.json")).read_text())
    assert rec["schema"] == Q.SCHEMA and rec["world_sizes"] == [4, 8]
    assert rec["resume_tested"] is True and rec["comparisons"]["8"]["equal"] is True
    # both golden files are committed beside the record, and the record pins them
    frm, to, _, _ = _pair(armed)
    for side, img in (("from", frm), ("to", to)):
        g = Q.QUALIFICATIONS_DIR / Q.GOLDEN_DIRNAME / Q.golden_filename(img)
        assert Q.file_sha256(g) == rec["golden"][side]
    assert Q.qualification_status(armed).qualified


@pytest.mark.parametrize("kw", [{"drift_world": 8}, {"worlds": (8,)}, {"worlds": (1, 8)},
                                {"resume": False}, {"gpu": "NVIDIA H200"}])
def test_helper_refuses_incomplete_evidence(armed, tmp_path, kw):
    gold = _from_golden(armed, tmp_path)
    out = _harness_out(tmp_path / "qual", **kw)
    assert _helper().main(_argv(armed, Q.QUALIFICATIONS_DIR, out, golden=gold,
                                evidence=_evidence(armed, tmp_path))) == 1
    assert not list(Q.QUALIFICATIONS_DIR.glob("*-to-*.json"))
    assert not Q.qualification_status(armed).usable


def test_helper_refuses_without_build_smoke_walls_or_golden(armed, tmp_path):
    gold = _from_golden(armed, tmp_path)
    out = _harness_out(tmp_path / "qual")
    assert _helper().main(_argv(armed, Q.QUALIFICATIONS_DIR, out, golden=gold)) == 1
    assert _helper().main(_argv(armed, Q.QUALIFICATIONS_DIR, out,
                                evidence=_evidence(armed, tmp_path))) == 1
    assert not list(Q.QUALIFICATIONS_DIR.glob("*-to-*.json"))


def test_shipped_records_validate():
    """Every committed record names its own pair, carries the schema and
    validates for the shipped SKUs (fingerprints are checked by the trainer
    against the deployed pins). No record committed yet ⇒ skipped, loudly."""
    cfg = load_chain_config(REPO / "chain.toml")
    records = sorted(Q.QUALIFICATIONS_DIR.glob("*-to-*.json"))
    if not records:
        pytest.skip("no qualification record committed yet (qualifications/ is empty): "
                    "every *_after arming is refused until one is")
    for p in records:
        obj = json.loads(p.read_text())
        assert obj.get("schema") == Q.SCHEMA, p.name
        assert p.name == Q.record_filename(obj["from_image"], obj["to_image"])
        assert Q.validate_record(obj, from_image=obj["from_image"], to_image=obj["to_image"],
                                 required=Q.required_worlds(cfg), skus=Q.rentable_skus(cfg),
                                 require_all_walls=Q.walls_all_required(cfg)) == [], p.name
