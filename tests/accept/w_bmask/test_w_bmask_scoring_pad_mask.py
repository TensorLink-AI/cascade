"""W-BMASK scoring pad mask (owner 2026-11-28: "we want mask not pad").

The scoring paths stop edge-padding a short history (the pinned
``pyramid_wrapper._prep`` pads with ``row[0]``). From ``[eval]
pad_mask_from_block`` the duel scorer (lane A: local and the private eval
worker) and the lane B judge score through ``cascade.eval.pad_mask``: the
left padding is unobserved and a patch that is entirely left padding is
never an attention key (#988's version-checked hook, ONE implementation
shared with the bench sidecar). CONSENSUS: release-then-activate, default
off. No padding ⇒ byte-identical scores.

Tests without the ``torch`` mark never import torch; the torch tests run in
CI only (never on the production box).
"""

from __future__ import annotations

import ast
import dataclasses
import importlib
import json
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from .helpers import OBSERVED, REPO, load_observed, series

torch_mark = pytest.mark.torch   # needs torch; CI installs it (uv sync --all-extras)

SHARED = REPO / "cascade" / "eval" / "pad_mask.py"
DOCKERFILE = REPO / "benchmarks" / "Dockerfile"
GATE = 9_000_000


def _shared():
    assert SHARED.is_file(), "cascade/eval/pad_mask.py (the shared pad-mask code) is missing"
    return importlib.import_module("cascade.eval.pad_mask")


def _cfg(gate: int = GATE):
    from cascade.shared.config import load_chain_config

    cfg = load_chain_config(REPO / "chain.toml")
    assert hasattr(cfg.eval, "pad_mask_from_block"), "[eval] pad_mask_from_block is missing"
    return dataclasses.replace(cfg, eval=dataclasses.replace(cfg.eval, pad_mask_from_block=gate))


def _gate():
    import cascade.shared.config as c

    assert hasattr(c, "pad_mask_active"), "cascade.shared.config has no pad_mask_active"
    return c.pad_mask_active


# ── one implementation, shared with the bench sidecar ───────────────────────

def test_the_hook_has_one_implementation_shared_by_sidecar_and_scorers():
    shared = _shared()
    for name in ("LeadingPadKeys", "ObservedMaskWrapper", "observed_context",
                 "KNOWN_ATTENTION_SHA256", "scoring_wrapper", "ScoringPadMask"):
        assert hasattr(shared, name), f"cascade/eval/pad_mask.py has no {name}"
    obs = load_observed()
    assert Path(obs.SHARED_FILE).resolve() == SHARED.resolve()
    assert obs.LeadingPadKeys.__module__ == obs.ObservedMaskWrapper.__module__
    assert obs.KNOWN_ATTENTION_SHA256 == shared.KNOWN_ATTENTION_SHA256
    # observed.py defines none of the mechanics itself (no second copy)
    tree = ast.parse(OBSERVED.read_text())
    defined = {n.name for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
    assert not defined & {"LeadingPadKeys", "ObservedMaskWrapper", "observed_context",
                          "leading_pad_patches", "time_key_mask", "variate_key_mask"}
    assert defined >= {"adapt", "current_method"}
    # the standalone sidecar image ships the shared file beside observed.py
    assert "COPY cascade/eval/pad_mask.py ./cascade_benchmark/_pad_mask.py" in DOCKERFILE.read_text()


def test_shared_file_imports_no_cascade_and_no_torch_at_module_level():
    tree = ast.parse(SHARED.read_text()) if SHARED.is_file() else None
    assert tree is not None, "cascade/eval/pad_mask.py is missing"
    top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    names = {a.name.split(".")[0] for n in top if isinstance(n, ast.Import) for a in n.names}
    names |= {(n.module or "").split(".")[0] for n in top if isinstance(n, ast.ImportFrom)}
    assert "torch" not in names and "cascade" not in names
    assert not any(isinstance(n, ast.ImportFrom) and n.level for n in top)   # loadable by path


def test_scoring_wrapper_off_is_the_pinned_wrapper_itself():
    shared = _shared()
    pinned = SimpleNamespace(quantile_levels=(0.5,))
    assert shared.scoring_wrapper(pinned, pad_mask=False) is pinned
    assert shared.scoring_wrapper(pinned, pad_mask=True) is pinned      # not a pyramid
    assert shared.ScoringPadMask.handles_missing is False                # NaN still refused


# ── the activation knob (CONSENSUS, release-then-activate) ──────────────────

def test_knob_defaults_off_and_round_trips_through_the_loader():
    from cascade.shared.config import load_chain_config, parse_chain_config
    from cascade.shared.config.scoring import EvalConfig

    fields = {f.name: f.default for f in dataclasses.fields(EvalConfig)}
    assert fields.get("pad_mask_from_block") == 0, "[eval] pad_mask_from_block must default to 0"
    assert load_chain_config(REPO / "chain.toml").eval.pad_mask_from_block == 0
    raw = __import__("tomllib").loads((REPO / "chain.toml").read_text())
    raw["eval"]["pad_mask_from_block"] = 9_100_800
    assert parse_chain_config(raw).eval.pad_mask_from_block == 9_100_800
    for bad in (-1, True, "9100800"):
        raw["eval"]["pad_mask_from_block"] = bad
        with pytest.raises(ValueError, match="pad_mask_from_block"):
            parse_chain_config(raw)


def test_gate_is_off_before_the_block_and_without_a_boundary():
    active = _gate()
    off = SimpleNamespace(pad_mask_from_block=0)
    on = SimpleNamespace(pad_mask_from_block=GATE)
    assert not active(off, 10 ** 9)
    assert not active(on, None) and not active(on, GATE - 1)
    assert active(on, GATE) and active(on, GATE + 900)
    assert not active(None, GATE)


# ── lane A: validator duel scoring (local and the private eval worker) ──────

def _validator_calls(monkeypatch, tmp_path, cfg, blocks, *, private: bool):
    import cascade.validator.eval_offload as eo
    import cascade.validator.evaluator as ev
    from cascade.validator.evaluation import EvaluationMixin

    seen = []

    def fake_local(dest, windows, **kw):
        seen.append(kw.get("pad_mask", "absent"))
        return []

    class Forecasts(list):
        def close(self):
            pass

    def fake_host(host, dest, windows, **kw):
        seen.append(kw.get("pad_mask", "absent"))
        return Forecasts()

    monkeypatch.setattr(ev, "evaluate_checkpoint", fake_local)
    monkeypatch.setattr(eo, "forecasts_via_host", fake_host)
    runner = SimpleNamespace(evaluate_fn=None, _fetch_checkpoint_dir=lambda _: tmp_path,
                             cfg=cfg, device="cpu", private_eval_timeout_s=60,
                             private_eval_host_fn=(lambda: object()) if private else None)
    entry = SimpleNamespace(size=cfg.training.arch_preset)
    for b in blocks:
        EvaluationMixin._evaluate(runner, entry, [], cfg.training, block=b)
    return seen


@pytest.mark.parametrize("private", [False, True], ids=["local", "private-host"])
def test_validator_scores_with_the_mask_only_from_the_block(monkeypatch, tmp_path, private):
    cfg = _cfg()
    seen = _validator_calls(monkeypatch, tmp_path, cfg, [None, GATE - 900, GATE, GATE + 900],
                            private=private)
    # before the block (and without a boundary) the call is exactly the old one
    assert seen == ["absent", "absent", True, True]
    off = _validator_calls(monkeypatch, tmp_path, _cfg(0), [GATE, GATE + 900], private=private)
    assert off == ["absent", "absent"]


def test_private_request_is_unchanged_off_and_refused_by_an_old_worker(tmp_path):
    import cascade.validator.private_worker as pw
    from cascade.eval.window import EvalWindow

    assert hasattr(pw, "SCHEMA_PAD_MASK"), "private_worker has no pad-mask schema"
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    for name in pw.CHECKPOINT_FILES:
        (ckpt / name).write_bytes(name.encode())
    contract = _cfg().training.primary_size
    windows = [EvalWindow("w0", np.arange(64.0), np.arange(8.0))]
    levels = tuple(np.linspace(0.1, 0.9, 9))

    def meta(path):
        with np.load(path, allow_pickle=False) as data:
            return json.loads(data["metadata"].tobytes())

    for q, batch, inner in ((None, 1, pw.SCHEMA), (levels, 1, pw.SCHEMA_QUANTILES),
                            (levels, 32, pw.SCHEMA_QUANTILES_BATCHED)):
        plain, masked = tmp_path / f"p{batch}{q is None}.npz", tmp_path / f"m{batch}{q is None}.npz"
        pw.write_request(plain, ckpt, windows, contract=contract, num_samples=4,
                         quantile_levels=q, quantile_batch=batch)
        pw.write_request(masked, ckpt, windows, contract=contract, num_samples=4,
                         quantile_levels=q, quantile_batch=batch, pad_mask=True)
        assert meta(plain)["schema"] == inner and "inner_schema" not in meta(plain)
        m = meta(masked)
        assert m["schema"] == pw.SCHEMA_PAD_MASK and m["inner_schema"] == inner
        # a pre-rule worker only knows the inner schemas: it refuses outright
        assert m["schema"] not in (pw.SCHEMA, pw.SCHEMA_QUANTILES, pw.SCHEMA_QUANTILES_BATCHED)


def test_a_host_without_the_pad_mask_worker_gets_no_upload():
    from cascade.trainer.remote import RemoteHost
    from cascade.validator import eval_offload as eo
    from cascade.validator import private_worker as pw

    assert hasattr(pw, "SCHEMA_PAD_MASK"), "private_worker has no pad-mask schema"
    contract = _cfg().training.primary_size
    host = RemoteHost("gpu-fixture", "fixture", user="ubuntu", port=40123, workdir="/w")
    fields = list(dataclasses.asdict(contract))

    def answer(schemas):
        out = json.dumps({"contract_fields": fields, "schemas": schemas})
        return lambda argv, timeout: SimpleNamespace(returncode=0, stdout=out, stderr="")

    old = answer([pw.SCHEMA, pw.SCHEMA_QUANTILES, pw.SCHEMA_QUANTILES_BATCHED])
    eo.check_private_worker(host, contract, run=old)                      # off: as before
    with pytest.raises(eo.PrivateEvalUnavailable, match="out of date"):
        eo.check_private_worker(host, contract, run=old, pad_mask=True)
    new = answer([pw.SCHEMA, pw.SCHEMA_QUANTILES, pw.SCHEMA_QUANTILES_BATCHED,
                  pw.SCHEMA_PAD_MASK])
    eo.check_private_worker(host, contract, run=new, pad_mask=True)
    assert "SCHEMA_PAD_MASK" in eo.WORKER_PROBE


# ── lane B: the judge on the pod ────────────────────────────────────────────

def test_lane_b_pod_eval_carries_the_mask_only_when_set(monkeypatch, tmp_path):
    import inspect

    import cascade.trainer.lane_b_offload as off
    import cascade.validator.evaluator as ev

    sent = []
    runner = off.LaneBPodRunner(lambda: None)
    assert "pad_mask" in inspect.signature(runner.evaluate).parameters, \
        "LaneBPodRunner.evaluate takes no pad_mask"
    monkeypatch.setattr(runner, "_call", lambda op, pointer, req, ctx, payload=None, **kw:
                        sent.append(payload) or {"scores": []})
    monkeypatch.setattr(off, "decode_scores", lambda doc: [])
    runner.evaluate("p", [], num_samples=4, contract={}, quantile_head=True, quantile_batch=1)
    runner.evaluate("p", [], num_samples=4, contract={}, quantile_head=True, quantile_batch=1,
                    pad_mask=True)
    assert "pad_mask" not in sent[0] and sent[1]["pad_mask"] is True

    seen = []
    monkeypatch.setattr(ev, "evaluate_checkpoint",
                        lambda ckpt, windows, **kw: seen.append(kw.get("pad_mask", "absent")) or [])
    monkeypatch.setattr(off, "_pod_fetch", lambda p, root, **kw: tmp_path)
    monkeypatch.setattr(off, "pod_gpu_arch_refusal", lambda device: None)
    for payload in sent:
        run = tmp_path / f"run{len(seen)}"
        run.mkdir()
        (run / "payload.pkl").write_bytes(pickle.dumps(payload))
        off._pod_op("eval", {"pointer": "p"}, run, tmp_path)
    assert seen == ["absent", True]


def test_every_scoring_site_reads_the_pad_mask_at_its_boundary():
    """The lane B self-judge, the lane B merge scores, the validator duel and
    the audit replay all read ``pad_mask_active`` at the same boundary they
    read ``quantile_head_at`` / the decode batch at. Lane D truncates to
    whole patches (no padding at all, its report untouched) and MarketCast's
    Timestral pads with NaN (= missing to the model): no edge-pad to replace."""
    from cascade.eval.lane_d_scorer import batch_plan, usable_length

    assert usable_length(100, 4096, 32) == 96
    assert batch_plan([100, 64, 5000], context=4096, patch_size=32) == {64: [1], 96: [0], 4096: [2]}
    scorer = (REPO / "cascade" / "eval" / "lane_d_scorer.py").read_text()
    assert "pyramid_wrapper" not in scorer and "np.pad" not in scorer
    adapter = (REPO / "cascade" / "eval" / "timestral_adapter.py").read_text()
    assert "ctx = np.full((len(idx), T), np.nan)" in adapter
    sites = {"cascade/validator/evaluation.py": "_evaluate",
             "cascade/trainer/lane_b_driver.py": ("judge", "merge_scores"),
             "cascade/audit/rederive.py": None}
    for path, fns in sites.items():
        text = (REPO / path).read_text()
        tree = ast.parse(text)
        names = (fns,) if isinstance(fns, str) else fns
        bodies = ([n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                   and n.name in names] if names else [tree])
        found = set()
        for body in bodies:
            src = ast.get_source_segment(text, body) if names else text
            scored = [n for n in ast.walk(body) if isinstance(n, ast.Call)
                      and getattr(n.func, "id", getattr(n.func, "attr", "")) in
                      ("evaluate_checkpoint", "evaluate", "forecasts_via_host")]
            if not scored:
                continue                 # a Protocol stub of the same name
            found.add(getattr(body, "name", "<module>"))
            assert "pad_mask_active(" in src, f"{path}:{getattr(body, 'name', '')} ignores the knob"
            for call in scored:
                seg = ast.get_source_segment(text, call)
                assert "pad_mask" in seg or "_pad_kw" in seg, f"{path}: {seg[:60]} drops the mask"
        assert found >= (set(names) if names else {"<module>"}), f"{path}: scoring site not found"


# ── numerics (torch, CI only) ───────────────────────────────────────────────

CONTEXT = 4096
HORIZON = 48


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    import torch

    from .helpers import tiny_checkpoint

    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        yield tiny_checkpoint(tmp_path_factory.mktemp("w_bmask_scoring") / "pyramid")
    finally:
        torch.set_num_threads(threads)


def _windows(lengths, seed=40):
    from cascade.eval.window import EvalWindow

    out = []
    for i, n in enumerate(lengths):
        s = series(n + HORIZON, seed=seed + i)
        out.append(EvalWindow(f"w{i}", s[:n], s[n:], {"seasonal_period": 24}))
    return out


def _scorer_takes_pad_mask():
    import inspect

    import cascade.validator.evaluator as ev

    for fn in (ev.evaluate_checkpoint, ev.load_forecaster, ev.load_quantile_forecaster,
               ev._import_wrapper, ev.forecast_checkpoint_windows):
        assert "pad_mask" in inspect.signature(fn).parameters, f"{fn.__name__} takes no pad_mask"


def _score(ckpt, windows, **kw):
    from cascade.validator.evaluator import evaluate_checkpoint

    return evaluate_checkpoint(ckpt, windows, num_samples=8, device="cpu",
                               trust_checkpoint_code=True, **kw)


def _bytes(v):
    """A window score as comparable bytes: array fields by dtype, shape and
    buffer (``==`` on arrays is elementwise), floats by their bits (NaN equals
    itself)."""
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        return tuple((f.name, _bytes(getattr(v, f.name))) for f in dataclasses.fields(v))
    if isinstance(v, np.ndarray):
        return (v.dtype.str, v.shape, v.tobytes())
    if isinstance(v, (float, np.floating)):
        return np.float64(v).tobytes()
    if isinstance(v, (list, tuple)):
        return tuple(_bytes(i) for i in v)
    if isinstance(v, dict):
        return tuple((k, _bytes(v[k])) for k in sorted(v, key=str))
    return v


def _same(a, b) -> bool:
    return len(a) == len(b) and all(_bytes(x) == _bytes(y)
                                    for x, y in zip(a, b, strict=True))


@torch_mark
@pytest.mark.parametrize("qh", [False, True], ids=["samples", "quantile-head"])
def test_no_padding_scores_byte_identically(ckpt, qh):
    _scorer_takes_pad_mask()
    windows = _windows([CONTEXT, CONTEXT + 300])
    kw = {"quantile_head": qh}
    assert _same(_score(ckpt, windows, pad_mask=True, **kw), _score(ckpt, windows, **kw))
    # the batched quantile decode (DEC-CA-0068) too
    if qh:
        assert _same(_score(ckpt, windows, pad_mask=True, quantile_batch=2, **kw),
                     _score(ckpt, windows, quantile_batch=2, **kw))


@torch_mark
def test_padded_windows_are_masked_and_leading_pad_keys_excluded(ckpt):
    _scorer_takes_pad_mask()
    from cascade.eval import pad_mask as pm
    from cascade.validator.evaluator import _import_wrapper, load_quantile_forecaster

    h = series(6 * 32, seed=51)                       # 122 whole padding patches at 4096
    pinned = _import_wrapper(ckpt, device="cpu", contract=None, trust_checkpoint_code=True)
    masked = _import_wrapper(ckpt, device="cpu", contract=None, trust_checkpoint_code=True,
                             pad_mask=True)
    assert isinstance(masked, pm.ScoringPadMask) and masked.pad_hook is not None
    q_mask = masked.forecast_quantiles_batch([h], HORIZON)
    # the edge-pad is gone: the pinned wrapper forecasts something else
    assert float(np.abs(q_mask - pinned.forecast_quantiles_batch([h], HORIZON)).max()) > 1e-3
    # the leading-pad keys are excluded: the observed mask WITHOUT the key rule
    # (observed_mask/1) differs; the scorer is exactly the shared rule
    fresh = _import_wrapper(ckpt, device="cpu", contract=None, trust_checkpoint_code=True)
    keys_kept = pm.ObservedMaskWrapper(fresh, pad_keys=False).forecast_quantiles_batch([h], HORIZON)
    assert float(np.abs(q_mask - keys_kept).max()) > 1e-3
    again = _import_wrapper(ckpt, device="cpu", contract=None, trust_checkpoint_code=True)
    np.testing.assert_array_equal(
        q_mask, pm.ObservedMaskWrapper(again, pad_keys=True).forecast_quantiles_batch([h], HORIZON))
    # the scorer's quantile path runs it (window scores move only for padded windows)
    fn = load_quantile_forecaster(ckpt, device="cpu", trust_checkpoint_code=True, pad_mask=True)
    out = fn(h[None], HORIZON)
    assert out.shape == (1, HORIZON, 9) and np.isfinite(out).all()
    windows = _windows([CONTEXT, 6 * 32])
    on, off = _score(ckpt, windows, pad_mask=True), _score(ckpt, windows)
    assert _bytes(on[0]) == _bytes(off[0])
    assert _bytes(on[1]) != _bytes(off[1])


@torch_mark
def test_non_finite_history_is_still_refused_under_the_mask(ckpt):
    _scorer_takes_pad_mask()
    from cascade.validator.evaluator import (
        EvaluatorError,
        load_forecaster,
        load_quantile_forecaster,
    )

    h = series(CONTEXT, seed=60)
    h[100] = np.nan
    fn = load_forecaster(ckpt, device="cpu", trust_checkpoint_code=True, pad_mask=True)
    with pytest.raises(ValueError, match="non-finite forecast history"):
        fn(h[None], HORIZON, 4)
    q = load_quantile_forecaster(ckpt, device="cpu", trust_checkpoint_code=True, pad_mask=True)
    with pytest.raises(EvaluatorError, match="non-finite forecast history"):
        q(h[None], HORIZON)
