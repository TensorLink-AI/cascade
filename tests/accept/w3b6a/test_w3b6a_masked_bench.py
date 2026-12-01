"""W3b6a, owner 2026-12-01 ("it's meant to mask NaN"): every lane D bench
suite (the per-settlement gate sweep and the king's full bench) forecasts
through the masked wrapper, with the release's canonical code, for every
entry alike.

* the materialised dir holds the release's ``model.py`` /
  ``forecast_wrapper.py``, never the entry's copies;
* the sidecar pass is run with the masked bench method passed explicitly
  (``observed_mask/3``: ``pad_mask.ObservedMaskWrapper``: NaN / inf and left
  padding filled with 0.0 and unobserved), never the host's env default;
* a report stamped with another method fails the sweep (the gate holds).

Torch-free: the sidecar is a stand-in; the canonical model's attention source
is checked by hash (the hook refuses an unknown one).
"""

from __future__ import annotations

import json

import pytest

from . import helpers as h


def test_materialise_writes_the_releases_code_not_the_entrys(tmp_path):
    m = h.sweep_mod()
    from cascade.miner.lane_d import repo_code

    src = tmp_path / "entry"
    src.mkdir()
    (src / "config.json").write_text(json.dumps({"context_length": 4096, "patch_size": 32}))
    (src / "weights.safetensors").write_bytes(b"w" * 64)
    (src / "forecast_wrapper.py").write_bytes(b"# an older wrapper that refuses NaN\n")
    (src / "model.py").write_bytes(b"# an older model\n")
    d = m.materialise(src, tmp_path / "work", digest="d" * 64, context=8192)
    code = repo_code()
    assert (d / "forecast_wrapper.py").read_bytes() == code["forecast_wrapper.py"], (
        "the bench must run the release's canonical wrapper for every entry")
    assert (d / "model.py").read_bytes() == code["model.py"]
    assert (d / "weights.safetensors").read_bytes() == b"w" * 64, "the entry's weights"
    assert json.loads((d / "config.json").read_text())["context_length"] == 8192


def test_the_sidecar_pass_is_pinned_to_the_masked_method(monkeypatch):
    from cascade.eval import benchmarks, pad_mask
    from cascade.miner.lane_d import repo_code

    m = h.sweep_mod()
    seen = {}

    def fake(dirs, **kw):
        seen.update(kw)
        return [None for _ in dirs]

    monkeypatch.setattr(benchmarks, "run_bench_reports", fake)
    monkeypatch.setenv("CASCADE_BENCH_METHOD", "impute/0")
    run = m._default_sidecar("cpu")
    run(["x"], ("gift-eval",), dict(h.SETTINGS))
    assert seen.get("bench_method") == benchmarks.BENCH_METHOD == "observed_mask/3", (
        "the lane D sweep passes the masked bench method explicitly")
    assert benchmarks.bench_method_arg(seen["bench_method"]) == [
        "--bench-method", "observed_mask/3"], "so the host's env cannot pick impute/0"
    sha = pad_mask.attention_source_sha256(repo_code()["model.py"].decode("utf-8"))
    assert sha in pad_mask.KNOWN_ATTENTION_SHA256, (
        "the canonical model.py is one the leading-pad key hook knows")


def test_a_report_of_another_method_fails_the_sweep(tmp_path):
    m = h.sweep_mod()
    assert callable(getattr(m, "canonical_code", None)), (
        "the lane D sweep runs the release's canonical code and checks the bench method")
    e = h.Entry(41)
    cache = h.cache(tmp_path, e)
    rep = dict(h.report_for(41), bench_method="impute/0")
    with pytest.raises(m.LaneDBenchSweepError) as ei:
        m.serve_sweep(h.request([e.digest]), cache=cache, work_dir=tmp_path / "work",
                      sidecar=h.Sidecar({e.digest: rep}), fingerprint=dict(h.FINGERPRINT))
    assert ei.value.code == "sweep_failed"
    ok = dict(h.report_for(41), bench_method="observed_mask/3")
    got = m.serve_sweep(h.request([e.digest]), cache=cache, work_dir=tmp_path / "work",
                        sidecar=h.Sidecar({e.digest: ok}), fingerprint=dict(h.FINGERPRINT))
    assert got["rows"][e.digest], "a masked report is used"
