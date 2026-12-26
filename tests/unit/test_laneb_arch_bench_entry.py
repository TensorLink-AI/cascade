"""Lane B entry full public bench, pod side (owner 2026-12-26 "I want the full
gift score not a subsample"): the sidecar <-> sandbox bridge, the masked /
multivariate path, the sidecar argv / env and the result schema. Torch-free:
the sandboxed session is a stub, the sidecar a fake (no pod, no GPU)."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import pytest

from cascade.laneb_arch import bench_entry as BE
from cascade.laneb_arch.bench_mask import bench_quantiles, window_kind
from cascade.laneb_arch.sandbox import EntryFault, ModelSession

ROOT = Path(__file__).resolve().parents[2]
LEVELS9 = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
Q21 = (0.01, *(i / 20 for i in range(1, 20)), 0.99)


class StubSession:
    """The sandboxed entry's trusted end: records every batch as received
    and answers the median = 1 + the batch row, a distinct value per window."""

    def __init__(self, fail_on=None):
        self.batches = []
        self.fail_on = fail_on
        self.closed = False

    def bench(self, histories, horizon, *, timeout=None, side=None):
        self.batches.append([np.array(h) for h in histories])
        self.sides = getattr(self, "sides", []) + [side]
        if self.fail_on is not None and self.fail_on(histories):
            raise EntryFault("FloatingPointError", "non-finite pyramid quantiles")
        n = len(histories)
        base = np.arange(n, dtype=np.float64)
        if np.ndim(histories[0]) == 2:
            c = np.shape(histories[0])[0]
            q = np.broadcast_to(base[:, None, None, None], (n, c, horizon, 9)).copy()
        else:
            q = np.broadcast_to(base[:, None, None], (n, horizon, 9)).copy()
        return q + np.asarray(LEVELS9), {"pad_keys": "trimmed", "counts": {"with_missing": 1}}

    def close(self):
        self.closed = True


def _load_wrapper(ck: Path):
    spec = importlib.util.spec_from_file_location("lb_bench_fw", ck / "forecast_wrapper.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Wrapper(str(ck), device="cpu")


@pytest.fixture
def served():
    """``(session, server, wrapper factory)`` over a real unix socket (a
    short /tmp path: AF_UNIX paths are capped at 108 bytes)."""
    d = Path(tempfile.mkdtemp(prefix="lbb-", dir="/tmp"))
    made = []

    def make(session):
        srv = BE.ForecastServer(session, d / "s", timeout=30).start()
        ck = BE.write_checkpoint_dir(d / "ck", socket_path=srv.path, code_root=ROOT)
        made.append(srv)
        return srv, (lambda: _load_wrapper(ck))

    yield make
    for s in made:
        s.stop()
    shutil.rmtree(d, ignore_errors=True)


def _sidecar_pkg():
    """The sidecar's pure-numpy ``multivariate`` / ``quantiles`` modules,
    loaded by path into a private package (its ``__init__`` is skipped)."""
    name = "lbb_cascade_benchmark"
    if name + ".multivariate" in sys.modules:
        return sys.modules[name + ".multivariate"]
    pkg = types.ModuleType(name)
    pkg.__path__ = [str(ROOT / "benchmarks" / "cascade_benchmark")]
    sys.modules[name] = pkg
    for sub in ("quantiles", "multivariate"):
        spec = importlib.util.spec_from_file_location(
            f"{name}.{sub}", ROOT / "benchmarks" / "cascade_benchmark" / f"{sub}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name + ".multivariate"]


# ── the bridge: raw histories reach the sandbox, NaN untouched ───────────────


def test_nan_and_short_histories_reach_the_sandbox_raw(served):
    sess = StubSession()
    srv, wrapper = served(sess)
    w = wrapper()
    assert w.handles_missing is True and list(w.quantile_levels) == list(LEVELS9)
    h_nan = np.array([1.0, np.nan, 3.0, np.inf, 5.0] * 20)
    h_short = np.array([2.0, 4.0, 6.0])                 # shorter than a patch: padded in-sandbox
    q = w.forecast_quantiles_batch([h_nan, h_short], 7)
    assert q.shape == (2, 7, 9)
    got = sess.batches[0]
    # never imputed / zero-filled on the way: the sandbox's observed mask sees the gaps
    np.testing.assert_array_equal(got[0], h_nan)
    assert np.isnan(got[0][1]) and np.isinf(got[0][3])
    np.testing.assert_array_equal(got[1], h_short)
    assert srv.stats()["pad_keys"] == ["trimmed"] and srv.stats()["series"] == 2


def test_a_multivariate_item_is_one_joint_forecast(served):
    """The sidecar's own observed_mask/3 path (multivariate.forecast_windows,
    what CheckpointPredictor calls) sends a (C, L) series as ONE window and
    gets every variate back: no per-channel flattening."""
    mv = _sidecar_pkg()
    sess = StubSession()
    _srv, wrapper = served(sess)
    w = wrapper()
    assert mv.supports_joint(w)
    x = np.arange(3 * 64, dtype=np.float64).reshape(3, 64)
    x[1, 10] = np.nan
    uni = np.arange(64, dtype=np.float64)
    out = mv.forecast_windows(w, [uni, x], 5, LEVELS9, batch_size=512)
    assert [o.shape for o in out] == [(1, 5, 9), (3, 5, 9)]
    joint = [b for b in sess.batches if np.ndim(b[0]) == 2]
    assert len(joint) == 1 and joint[0][0].shape == (3, 64)
    np.testing.assert_array_equal(joint[0][0], x)        # all 3 variates, NaN raw
    # a 40-variate series: ceil(40/32) = 2 contiguous joint groups (20 + 20), all scored
    wide = np.ones((40, 64))
    out = mv.forecast_windows(w, [wide], 5, LEVELS9, batch_size=512)
    assert out[0].shape == (40, 5, 9)
    assert [b[0].shape for b in sess.batches[-1:]] == [(20, 64)]


def test_an_entry_fault_fails_that_batch_only(served):
    sess = StubSession(fail_on=lambda hs: len(hs) == 3)
    srv, wrapper = served(sess)
    w = wrapper()
    # the copied wrapper's EntryForecastError (a RuntimeError) fails the sidecar's dataset
    with pytest.raises(RuntimeError, match="FloatingPointError"):
        w.forecast_quantiles_batch([np.ones(40)] * 3, 4)
    assert w.forecast_quantiles_batch([np.ones(40)] * 2, 4).shape == (2, 4, 9)
    st = srv.stats()
    assert st["errors"] == 1 and st["calls"] == 2 and "FloatingPointError" in st["first_error"]


def test_model_session_bench_uses_the_bench_op(monkeypatch):
    s = ModelSession.__new__(ModelSession)
    s.limits = types.SimpleNamespace(call_seconds=5)
    sent = []
    s._send = lambda op, h, hz, side=None: sent.append((op, len(h), hz))
    s._recv = lambda t: ({"op": "bench", "ok": True, "pad_keys": "none"},
                         {"q": np.zeros((2, 3, 9))})
    q, info = s.bench([np.ones(4), np.ones(4)], 3)
    assert sent == [("bench", 2, 3)] and q.shape == (2, 3, 9) and info == {"pad_keys": "none"}
    s._recv = lambda t: ({"op": "bench", "ok": False, "code": "moe_unused"}, {})
    with pytest.raises(EntryFault, match="moe_unused"):
        s.bench([np.ones(4)], 3)


# ── bench_mask (in-sandbox; torch-free parts) ────────────────────────────────


class FakeMask:
    """Stands in for EntryObservedMask at one input length (its torch
    arithmetic is tested in test_laneb_arch_bench_mask_torch.py): the 21-level
    head, one value per level, + the input length so a row shows its group."""

    quantile_levels = list(Q21)

    def __init__(self, length, log, mode="trimmed"):
        self.length, self.log, self.pad_keys_mode = length, log, mode
        self.counts = {"histories": 0}

    def _q(self, n, *mid):
        return np.broadcast_to(np.asarray(Q21) + self.length, (n, *mid, 21)).copy()

    side_t = None

    def forecast_quantiles_batch(self, hs, h):
        self.log.append(("uni", self.length, len(hs)))
        if self.side_t is not None:
            self.log.append(("side", self.length, self.side_t))
        assert all(min(np.size(x), 4096) <= self.length for x in hs)   # never a whole pad patch
        assert all(self.length - min(np.size(x), 4096) < 32 for x in hs)
        return self._q(len(hs), h)

    def forecast_quantiles_joint(self, ws, h):
        self.log.append(("joint", self.length, len(ws)))
        return self._q(len(ws), ws[0].shape[0], h)


def test_input_length_never_gives_the_model_a_whole_padding_patch():
    from cascade.laneb_arch.bench_mask import input_length

    assert input_length(100, 4096, 32, native=False) == 128     # 28 pad points, 1 partial patch
    assert input_length(128, 4096, 32, native=False) == 128     # no padding at all
    assert input_length(5000, 4096, 32, native=False) == 4096   # cut to the declared context
    assert input_length(3, 4096, 32, native=False) == 32
    assert input_length(100, 4096, 32, native=True) == 4096     # native pad_mask: full context


def test_bench_quantiles_picks_the_nine_levels_groups_and_cuts_micro_batches():
    cfg = types.SimpleNamespace(patch_size=32)
    log = []

    def factory(length):
        return FakeMask(length, log)

    hs = [np.ones(100)] * 10
    q, info = bench_quantiles(None, cfg, None, hs, context=4096, horizon=48, device="cpu",
                              wrapper_factory=factory, max_tokens=4 * 6)
    assert q.shape == (10, 48, 9) and info["pad_keys"] == "trimmed"
    np.testing.assert_allclose(q[0, 0], np.asarray(LEVELS9) + 128)   # exact levels, no interp
    # 100 points -> a 128-point input (4 patches + 2 horizon): 4 windows per forward
    assert [x for x in log if x[0] == "uni"] == [("uni", 128, 4), ("uni", 128, 4),
                                                 ("uni", 128, 2)]
    log.clear()
    mixed = [np.ones(100), np.ones(40), np.ones(9000), np.ones(41)]
    q, _ = bench_quantiles(None, cfg, None, mixed, context=4096, horizon=8, device="cpu",
                           wrapper_factory=factory)
    # one forward per input length; rows come back in input order
    assert [r[0, 0] - LEVELS9[0] for r in q] == pytest.approx([128, 64, 4096, 64])
    log.clear()
    q, _ = bench_quantiles(None, cfg, None, [np.ones((3, 70))] * 5, context=4096, horizon=48,
                           device="cpu", wrapper_factory=factory, max_tokens=3 * 5 * 2)
    assert q.shape == (5, 3, 48, 9)
    assert [x for x in log if x[0] == "joint"] == [("joint", 96, 2)] * 2 + [("joint", 96, 1)]
    with pytest.raises(ValueError, match="mixes shapes"):
        window_kind([np.ones(5), np.ones((2, 5))])
    with pytest.raises(ValueError, match="context"):
        bench_quantiles(None, cfg, None, [np.ones(5)], context=1000, horizon=4, device="cpu",
                        wrapper_factory=factory)


def test_the_sidecar_never_imputes_a_lane_b_entry():
    """Owner 2026-12-26 "NO same-value padding": the sidecar's impute_history
    (forward / back fill) runs only for a wrapper WITHOUT handles_missing;
    the lane B client declares it, so the entry gets the raw history (0.0 +
    unobserved in the sandbox). Fails if either side changes."""
    import ast

    from cascade.laneb_arch.bench_client import Wrapper

    assert Wrapper.handles_missing is True
    src = (ROOT / "benchmarks" / "cascade_benchmark" / "predictor.py").read_text()
    assert 'bool(getattr(self._wrapper, "handles_missing", False))' in src
    tree = ast.parse(src)
    parent = {c: p for p in ast.walk(tree) for c in ast.iter_child_nodes(p)}
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and getattr(n.func, "id", getattr(n.func, "attr", "")) == "impute_history"]
    assert calls, "predictor.py no longer calls impute_history: re-check this guard"
    for call in calls:
        node, guarded = call, False
        while node in parent:
            node = parent[node]
            if isinstance(node, ast.If) and ast.unparse(node.test) == "not self._handles_missing":
                guarded = True
                break
        assert guarded, f"impute_history at line {call.lineno} is not behind handles_missing"
    for banned in ("ffill", "bfill", "fillna", "impute"):
        code = (ROOT / "cascade" / "laneb_arch" / "bench_client.py").read_text()
        assert banned not in code.split('"""', 2)[-1]          # the code, not the docstring


# ── request, argv, env ───────────────────────────────────────────────────────


def _request(**over):
    req = {"schema": BE.REQUEST_SCHEMA, "digest": "ab" * 32, "hotkey": "5Hk",
           "suites": ["gift"], "settings": dict(BE.DEFAULT_SETTINGS),
           "entry": {"context": 4096, "format": "laneb-arch/1", "side_inputs": []},
           "contexts": [4096, 8192], "base_moe": {"d_model": 256}, "param_cap": 10 ** 8,
           "pyramid_sha256": "cd" * 32, "host_mem_cap_mb": 24000, "timeout_s": 3600}
    req.update(over)
    return req


def test_the_request_is_checked():
    assert BE.checked_request(_request())["suites"] == ["gift"]
    with pytest.raises(ValueError, match="side_inputs"):
        BE.checked_request(_request(entry={"context": 4096, "side_inputs": ["text/1"]}))
    ok = _request(entry={"context": 4096, "side_inputs": ["calendar/1", "graph/1"]})
    assert BE.sandbox_spec(BE.checked_request(ok))["side_inputs"] == ["calendar/1", "graph/1"]
    with pytest.raises(ValueError, match="suites"):
        BE.checked_request(_request(suites=["gift", "gift"]))
    with pytest.raises(ValueError, match="settings"):
        BE.checked_request(_request(settings={"num_samples": 100}))
    label = "disguised-aug-" + "e" * 64
    assert BE.checked_request(_request(data_revision_override=label))[
        "data_revision_override"] == label
    with pytest.raises(ValueError, match="data_revision_override"):
        BE.checked_request(_request(data_revision_override="no spaces allowed"))
    with pytest.raises(ValueError, match="FEV"):
        BE.checked_request(_request(suites=["gift", "fev"], data_revision_override=label))
    assert BE.sandbox_spec(_request(model="reference"))["which"] == "king"
    with pytest.raises(ValueError, match="model"):
        BE.checked_request(_request(model="king"))
    spec = BE.sandbox_spec(_request())
    assert spec["which"] == "entry" and spec["context"] == 4096 and spec["side_inputs"] == []


def test_the_sidecar_runs_the_lane_d_king_bench_settings_in_its_own_venv():
    project = Path("/w/code/benchmarks")
    argv = BE.sidecar_argv("uv", project, Path("/w/ck"), Path("/w/r.json"), ["gift", "time"],
                           BE.DEFAULT_SETTINGS, Path("/w/data"))
    s = " ".join(argv)
    assert argv[:4] == ["uv", "run", "--project", str(project)]
    assert "--frozen" in argv and "--extra time" in s
    assert "--suites gift-eval,time" in s and "--num-samples 100" in s
    assert "--max-series 0" in s and "--batch-size 512" in s and "--device cpu" in s
    assert "--bench-method observed_mask/3" in s and "--data-dir /w/data" in s
    assert "--workers" not in argv                                # 1 = the sequential default
    env = BE.sidecar_env({"UV_PROJECT_ENVIRONMENT": "/opt/cascade/.venv", "PATH": "/bin",
                          "CASCADE_BENCH_GIFTEVAL_DATASETS": "m4_daily",
                          "CASCADE_BENCH_METHOD": "impute/0"}, project)
    # never the judge venv (the image sets it): uv sync there would replace torch 2.4.1
    assert env["UV_PROJECT_ENVIRONMENT"] == str(project / ".venv")
    assert "CASCADE_BENCH_GIFTEVAL_DATASETS" not in env and "CASCADE_BENCH_METHOD" not in env
    assert BE.install_argv("uv", project, ["fev"])[1:4] == ["sync", "--project", str(project)]
    assert BE.pinned_revisions(ROOT)["gift"] == "30841734ac5cfddbd0c3bad6d09d2b6b32becbb0"


# ── the result: the lane D king bench's fields ───────────────────────────────


def _report(*, crps=0.48, n=97, skipped=(), rev="30841734ac5cfddbd0c3bad6d09d2b6b32becbb0"):
    rows = [{"full": f"ds{i}/H/short", "CRPS": 0.4 + i * 1e-3, "MASE": 0.7} for i in range(n)]
    return {"checkpoint": "/ck", "bench_method": "observed_mask/3",
            "data_revisions": {"gift-eval": rev},
            "suites": [{"suite": "gift-eval", "status": "ok", "metrics": {"crps": crps,
                                                                          "mase": 0.7},
                        "rows": rows, "n_series": n - len(skipped), "n_expected": n,
                        "skipped": list(skipped), "max_series": 0}]}


def test_summarise_has_the_king_bench_fields_and_rows():
    doc = BE.summarise(_report(), _request(), pinned=BE.pinned_revisions(ROOT),
                       server={"calls": 3}, as_of="2026-12-26T00:00:00Z")
    g = doc["suites"]["gift"]
    assert {k: g[k] for k in ("status", "crps", "mase", "n_items", "partial", "bench_method",
                              "data_revision")} == {
        "status": "ok", "crps": 0.48, "mase": 0.7, "n_items": 97, "partial": False,
        "bench_method": "observed_mask/3",
        "data_revision": "30841734ac5cfddbd0c3bad6d09d2b6b32becbb0"}
    assert doc["gifteval_crps"] == 0.48 and doc["gifteval_mase"] == 0.7 and doc["complete"]
    assert len(doc["rows"]["gift"]) == 97 and doc["rows"]["gift"][0]["item"] == "ds0/H/short"
    assert doc["schema"] == BE.RESULT_SCHEMA and doc["forecast"] == {"calls": 3}
    part = BE.summarise(_report(n=97, skipped=[{"full": "x", "stage": "run", "reason": "r"}]),
                        _request())
    assert part["suites"]["gift"]["partial"] and not part["complete"]
    assert "gifteval_crps" not in part
    wrong = BE.summarise(_report(rev="0" * 40), _request(), pinned=BE.pinned_revisions(ROOT))
    assert wrong["data_revision_mismatch"] == ["gift"] and not wrong["complete"]
    none = BE.summarise(None, _request())
    assert none["suites"]["gift"]["status"] is None and not none["complete"]


# ── the run, end to end (stub sandbox, fake sidecar driving the real client) ─


def test_run_end_to_end(tmp_path, monkeypatch):
    req_path = tmp_path / "request.json"
    req_path.write_text(json.dumps(_request(suites=["gift"])))
    entry = tmp_path / "entry"
    entry.mkdir()
    sess = StubSession()
    launched = {}

    def launch(work, *, code_root, model_dir, spec, limits, gpu_mem_cap_mb):
        launched.update(spec=spec, model_dir=model_dir, limits=limits, cap=gpu_mem_cap_mb)
        return sess

    calls = []

    def runner(argv, *, env, stdout, stderr, timeout, check):
        calls.append(list(argv))
        if argv[1] == "sync":
            assert env["UV_PROJECT_ENVIRONMENT"].endswith("benchmarks/.venv")
            return types.SimpleNamespace(returncode=0)
        ck, report = Path(argv[argv.index("cascade-benchmark") + 1]), \
            Path(argv[argv.index("cascade-benchmark") + 2])
        w = _load_wrapper(ck)                     # the sidecar's predictor does exactly this
        q = w.forecast_quantiles_batch([np.array([1.0, np.nan] * 40)], 8)
        assert q.shape == (1, 8, 9)
        report.write_text(json.dumps(_report()))
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(tempfile, "tempdir", "/tmp")
    doc = BE.run(req_path, entry, tmp_path / "data", tmp_path / "out", code_root=ROOT,
                 launch=launch, runner=runner, uv="uv", environ={"PATH": "/bin"})
    assert doc["schema"] == BE.RESULT_SCHEMA and doc["complete"]
    assert doc["suites"]["gift"]["crps"] == 0.48 and doc["forecast"]["series"] == 1
    assert launched["spec"]["which"] == "entry" and launched["cap"] == 0
    assert launched["limits"].mem_mb == 24000 and launched["limits"].cpu_seconds >= 3600
    assert sess.closed and [c[1] for c in calls] == ["sync", "run"]
    status = json.loads((tmp_path / "out" / BE.STATUS_FILE).read_text())
    assert status["state"] == "done" and status["complete"] is True
    assert json.loads((tmp_path / "out" / BE.RESULT_FILE).read_text())["digest"] == "ab" * 32
    assert (tmp_path / "out" / BE.REPORT_FILE).is_file()


def test_run_records_an_entry_build_fault(tmp_path, monkeypatch):
    req_path = tmp_path / "request.json"
    req_path.write_text(json.dumps(_request()))

    def launch(*a, **k):
        raise EntryFault("moe_rule", "MoEFFN missing")

    def runner(argv, **k):
        return types.SimpleNamespace(returncode=0)

    st = BE.run(req_path, tmp_path, tmp_path, tmp_path / "out", code_root=ROOT, launch=launch,
                runner=runner, uv="uv", environ={})
    assert st["state"] == "error" and st["code"] == "moe_rule"


def test_run_on_disguised_data_expects_the_label_and_says_so(tmp_path, monkeypatch):
    label = "disguised-mix-" + "e" * 64

    def go(rev):
        req_path = tmp_path / "request.json"
        req_path.write_text(json.dumps(_request(data_revision_override=label)))

        def runner(argv, *, env, stdout, stderr, timeout, check):
            if argv[1] == "run":
                Path(argv[argv.index("cascade-benchmark") + 2]).write_text(
                    json.dumps(_report(rev=rev)))
            return types.SimpleNamespace(returncode=0)

        monkeypatch.setattr(tempfile, "tempdir", "/tmp")
        return BE.run(req_path, tmp_path, tmp_path / "data", tmp_path / "out", code_root=ROOT,
                      launch=lambda *a, **k: StubSession(), runner=runner, uv="uv",
                      environ={})

    doc = go(label)
    assert doc["complete"] and doc["disguised"] and doc["data_revision_override"] == label
    assert doc["suites"]["gift"]["data_revision"] == label and doc["gifteval_crps"] == 0.48
    assert doc["pinned_revisions"] == {"gift": BE.pinned_revisions(ROOT)["gift"]}
    # the PINNED data under a disguised request is a mismatch, never a silent mix
    wrong = go(BE.pinned_revisions(ROOT)["gift"])
    assert wrong["data_revision_mismatch"] == ["gift"] and not wrong["complete"]
    assert wrong["disguised"] and "gifteval_crps" not in wrong


# ── side inputs on the public suites (the judge's public-half rule) ──────────


def test_public_side_is_the_judges_public_half_rule_from_histories_only():
    from cascade.laneb_arch.side import graph_features

    rng = np.random.default_rng(0)
    series = [rng.normal(size=300).cumsum() for _ in range(3)]
    hist = [x[:-48] for x in series]
    side = BE.public_side(hist, ["calendar/1", "graph/1"])
    assert not side["anchor_ts"].any() and not side["step_s"].any()     # unknown origin
    want = graph_features(hist, [-1, -1, -1], [0, 0, 0], [0, 0, 0])
    np.testing.assert_array_equal(side["graph"], want)
    # a singleton cohort: a window's features never depend on its batch
    np.testing.assert_array_equal(BE.public_side(hist[:1], ["graph/1"])["graph"][0],
                                  side["graph"][0])
    # the TARGET never reaches a side input: the history decides everything;
    # changing every target point changes nothing, while the full series
    # (history + target) would give other features
    other = [np.concatenate([h, rng.normal(size=48) * 1e3]) for h in hist]
    np.testing.assert_array_equal(BE.public_side([o[:-48] for o in other],
                                                 ["graph/1"])["graph"], side["graph"])
    assert not np.array_equal(BE.public_side(other, ["graph/1"])["graph"], side["graph"])
    assert BE.public_side(hist, []) == {}
    assert set(BE.SIDE_RULE) == set(BE.BENCH_SIDE_CHANNELS)


def test_the_server_sends_each_batch_its_histories_side_arrays(served):
    sess = StubSession()
    srv, wrapper = served(sess)
    srv.side_inputs = ("calendar/1", "graph/1")
    hs = [np.arange(60, dtype=np.float64), np.sin(np.arange(80, dtype=np.float64))]
    wrapper().forecast_quantiles_batch(hs, 8)
    side = sess.sides[-1]
    got = [np.asarray(h) for h in sess.batches[-1]]
    np.testing.assert_array_equal(side["graph"], BE.public_side(got, ["graph/1"])["graph"])
    assert side["anchor_ts"].tolist() == [0, 0] and side["step_s"].tolist() == [0, 0]


def test_bench_quantiles_hands_each_micro_batch_its_windows_side_tensors():
    cfg = types.SimpleNamespace(patch_size=32)
    log, calls = [], []

    def fake_tensors(channels, side, idx, length, n_future, device):
        calls.append((channels, list(idx), length, n_future))
        return {"graph/1": np.asarray(side["graph"])[list(idx)]}

    hs = [np.ones(100)] * 5
    side = {"graph": np.arange(5)[:, None] * np.ones((5, 48)),
            "anchor_ts": np.zeros(5, dtype=np.int64), "step_s": np.zeros(5, dtype=np.int64)}
    bench_quantiles(None, cfg, None, hs, context=4096, horizon=48, device="cpu",
                    wrapper_factory=lambda n: FakeMask(n, log), max_tokens=4 * 6,
                    side_inputs=("graph/1",), side=side, side_tensors=fake_tensors)
    assert [c[1] for c in calls] == [[0, 1, 2, 3], [4]]
    assert calls[0][2:] == (128, 64)
    seen = [x[2]["graph/1"][:, 0].tolist() for x in log if x[0] == "side"]
    assert seen == [[0, 1, 2, 3], [4]]


def test_the_entry_call_gets_side_only_when_set():
    from cascade.laneb_arch.bench_mask import _SideCall

    got = []
    owner = types.SimpleNamespace(side_t=None)
    call = _SideCall(lambda z, **kw: got.append(sorted(kw)), owner)
    call(1, mask=2, with_parameters=True)
    owner.side_t = {"graph/1": 0}
    call(1, mask=2, with_parameters=True)
    assert got == [["mask", "with_parameters"], ["mask", "side", "with_parameters"]]


def test_run_records_how_side_inputs_were_supplied(tmp_path, monkeypatch):
    req_path = tmp_path / "request.json"
    req_path.write_text(json.dumps(_request(entry={"context": 4096, "format": "laneb-arch/2",
                                                   "side_inputs": ["calendar/1", "graph/1"]})))

    def runner(argv, *, env, stdout, stderr, timeout, check):
        if argv[1] == "run":
            Path(argv[argv.index("cascade-benchmark") + 2]).write_text(json.dumps(_report()))
        return types.SimpleNamespace(returncode=0)

    launched = {}

    def launch(work, *, code_root, model_dir, spec, limits, gpu_mem_cap_mb):
        launched["spec"] = spec
        return StubSession()

    monkeypatch.setattr(tempfile, "tempdir", "/tmp")
    doc = BE.run(req_path, tmp_path, tmp_path / "data", tmp_path / "out", code_root=ROOT,
                 launch=launch, runner=runner, uv="uv", environ={})
    assert launched["spec"]["side_inputs"] == ["calendar/1", "graph/1"]
    assert set(doc["side_inputs"]) == {"calendar/1", "graph/1"}
    assert "public-half" in doc["side_inputs"]["calendar/1"]


# ── opt-in timestamps diagnostic (calendar/1 from GIFT-Eval start + freq) ────


def test_the_anchor_index_maps_a_history_to_its_origin_and_never_reads_targets():
    from cascade.laneb_arch import bench_anchor as A

    h1, h2 = np.arange(50, dtype=np.float64), np.ones((3, 40))
    h2[1, 5] = np.nan
    idx = A.build_index([(1_700_000_000, 3600, h1), (1_700_003_600, 900, h2),
                         (1_700_000_000, 3600, h1),                       # same origin: kept
                         (1_800_000_000, 60, np.arange(10.0)), (1_900_000_000, 60, np.arange(10.0))])
    assert idx[A.history_key(h1)] == [1_700_000_000, 3600]
    assert idx[A.window_key(h2)] == [1_700_003_600, 900]                  # a (C, L) window: row 0
    assert idx[A.history_key(h2[1])] == [1_700_003_600, 900]
    assert idx[A.history_key(np.arange(10.0))] == [0, 0]                   # conflicting -> unknown
    side = BE.public_side([h1, np.arange(7.0)], ["calendar/1", "graph/1"],
                          anchors={k: tuple(v) for k, v in idx.items()})
    assert side["anchor_ts"].tolist() == [1_700_000_000, 0] and side["step_s"].tolist() == [3600, 0]
    # graph stays the public-half rule (singleton cohort) under timestamps
    np.testing.assert_array_equal(side["graph"], BE.public_side([h1, np.arange(7.0)],
                                                                ["graph/1"])["graph"])


def test_timestamps_is_opt_in_gift_only_and_labelled(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="side_calendar"):
        BE.checked_request(_request(side_calendar="real"))
    with pytest.raises(ValueError, match="GIFT-Eval only"):
        BE.checked_request(_request(suites=["boom"], side_calendar="timestamps"))
    req_path = tmp_path / "request.json"
    req_path.write_text(json.dumps(_request(side_calendar="timestamps",
                                            entry={"context": 4096, "format": "laneb-arch/2",
                                                   "side_inputs": ["calendar/1"]})))
    from cascade.laneb_arch import bench_anchor as A

    hist = np.arange(60, dtype=np.float64)
    calls = []

    def runner(argv, *, env, stdout, stderr, timeout, check):
        calls.append(argv)
        if any(str(a).endswith("bench_anchor.py") for a in argv):
            out = Path(argv[argv.index("--out") + 1])
            out.write_text(json.dumps({A.history_key(hist): [1_700_000_000, 3600]}))
        elif argv[1] == "run":
            Path(argv[argv.index("cascade-benchmark") + 2]).write_text(json.dumps(_report()))
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(tempfile, "tempdir", "/tmp")
    doc = BE.run(req_path, tmp_path, tmp_path / "data", tmp_path / "out", code_root=ROOT,
                 launch=lambda *a, **k: StubSession(), runner=runner, uv="uv", environ={})
    assert doc["side_calendar"] == "timestamps" and "DIAGNOSTIC" in doc["side_inputs"]["calendar/1"]
    assert [c[1] for c in calls] == ["sync", "run", "run"]
    assert "--frozen" in calls[1] and str(tmp_path / "data" / "gift-eval") in calls[1]
