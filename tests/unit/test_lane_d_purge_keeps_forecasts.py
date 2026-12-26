"""2026-12-26 (settlement 9809100): the private-checkpoint purge (#1129) keeps
the forecasts, and a digest whose forecasts are cached is never fetched.

Live: the validator restarted onto the purge release at 20:07 and re-called
settlement 9809100, already published at 20:06. The re-call had no forecast
plan (the state was settled), so the public half was asked for all nine
needed digests. Each private one was re-fetched from the vault (2.3 GB)
because the purge had just removed it, and the step took 43 min.

* the purge removes model files only (weights, model code, config); the
  B6 forecast caches (numbers only) are outside the checkpoint cache root
  and stay, and so do the guard bundle, KING_D and the house;
* the eval host's forecast cache defaults to ``lane_d_score_cache`` beside
  ``eval_cache_dir``; a digest whose forecasts it holds triggers no host
  forecast call, so no checkpoint fetch, after a purge too;
* a re-call at a settled boundary forecasts nothing, live or public.

Torch-free: no model, no GPU, no pod.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from cascade.eval.lane_d_cache import PrefetchCache
from cascade.lane_d.intake import manifest_digest
from cascade.validator import lane_d_inputs as m
from cascade.validator.lane_d_score_cache import ScoreCache, namespace

HORIZON, CONTEXT = 4, 32


def _entry(seed: str) -> tuple[str, dict]:
    """A checkpoint as the eval host caches it: weights, model code, config."""
    files = {"config.json": json.dumps({"seed": seed}).encode(),
             "forecast_wrapper.py": f"# wrapper {seed}\n".encode(),
             "model.py": f"# model {seed}\n".encode(),
             "weights.safetensors": hashlib.sha256(seed.encode()).digest() * 4}
    man = {"files": {n: {"sha256": hashlib.sha256(d).hexdigest(), "size": len(d)}
                     for n, d in files.items()}}
    return manifest_digest(man), files


KING, KING_F = _entry("king")
HOUSE, HOUSE_F = _entry("house")
CHAL, CHAL_F = _entry("challenger")
OTHER, OTHER_F = _entry("other")
PUBLIC = frozenset({KING, HOUSE})
NS = namespace("a" * 64, "b" * 64)


def _cache(root: Path, *which) -> PrefetchCache:
    cache = PrefetchCache(root, budget_bytes=1 << 24)
    for dg, files in which:
        def fill(d, files=files):
            for n, b in files.items():
                (Path(d) / n).write_bytes(b)
        cache.put(dg, fill)
    return cache


def _windows(n: int = 3) -> list[dict]:
    rng = np.random.default_rng(20261226)
    return [{"window_id": f"w{i}", "history": rng.normal(size=CONTEXT + 8)} for i in range(n)]


def _quantiles(digest: str, n: int) -> np.ndarray:
    seed = int(hashlib.sha256(digest.encode()).hexdigest()[:8], 16)
    return np.random.default_rng(seed).normal(size=(n, HORIZON, 9))


def test_default_eval_forecast_cache_is_beside_the_checkpoint_cache():
    assert m.default_eval_score_cache_dir("/root/lane_d_cache") == "/root/lane_d_score_cache"
    assert m.default_eval_score_cache_dir("/root/lane_d_cache/") == "/root/lane_d_score_cache"
    assert m.default_eval_score_cache_dir("/workspace/c") == "/workspace/lane_d_score_cache"


def test_inputs_file_defaults_the_eval_hosts_forecast_cache(tmp_path):
    from tests.accept.w8b import helpers as w8b

    def toml(**extra) -> Path:
        keys = {"intake_state_dir": "/i", "pool_pins": "/p.json", "house_pointer": "/h.json",
                "house_signer_ss58": "5x", "eval_hosts": "/e.toml",
                "eval_cache_dir": "/root/lane_d_cache", "readiness": "/r.json",
                "t7": "/t.json", "eval_pool_root": "/root/pd", **extra}
        p = tmp_path / "inputs.toml"
        p.write_text("\n".join(f'{k} = "{v}"' for k, v in keys.items())
                     + "\neval_cache_budget_bytes = 10\n", encoding="utf-8")
        return p

    cfg = w8b.chain_cfg(tmp_path / "v")
    got = m.load_inputs_services(cfg, toml())["eval_host"]
    assert got.score_cache_dir == "/root/lane_d_score_cache"
    over = m.load_inputs_services(cfg, toml(eval_score_cache_dir="/x/sc"))["eval_host"]
    assert over.score_cache_dir == "/x/sc", "an explicit eval_score_cache_dir wins"


def test_purge_removes_model_files_and_keeps_the_forecasts(tmp_path):
    """Weights, model code and config of a private challenger go; its
    cached forecasts and public scores, the guard bundle, KING_D and the
    house stay."""
    root = tmp_path / "lane_d_cache"
    cache = _cache(root, (KING, KING_F), (HOUSE, HOUSE_F), (CHAL, CHAL_F))
    guard = root / "guard"
    guard.mkdir()
    (guard / ("f" * 64 + ".npz")).write_bytes(b"public guard windows")
    sc = ScoreCache(m.default_eval_score_cache_dir(str(root)))
    wins = _windows()
    keys = m._row_keys(wins, [1] * len(wins))
    for dg in (KING, CHAL):
        sc.put(NS, dg, context=CONTEXT, horizon=HORIZON, window_ids=keys,
               quantiles=_quantiles(dg, len(wins)))
    sc.put_public(NS, CHAL, context=CONTEXT, horizon=HORIZON, key="c" * 64,
                  reply={"scores": {"s": [0.5]}, "dropped": {}})
    before = sorted(p.relative_to(sc.root) for p in sc.root.rglob("*") if p.is_file())

    got = cache.purge(PUBLIC)

    assert got["removed"] == [CHAL]
    assert not (root / CHAL).exists(), "the challenger's weights, code and config are gone"
    for dg, files in ((KING, KING_F), (HOUSE, HOUSE_F)):
        assert cache.get(dg) is not None, "KING_D and the house still verify"
        assert sorted(p.name for p in (root / dg).iterdir()) == sorted(files)
    assert (guard / ("f" * 64 + ".npz")).read_bytes() == b"public guard windows"
    assert sorted(p.relative_to(sc.root) for p in sc.root.rglob("*") if p.is_file()) == before
    hit = sc.get(NS, CHAL, context=CONTEXT, horizon=HORIZON, window_ids=keys)
    assert hit is not None and np.array_equal(hit, _quantiles(CHAL, len(wins)))
    assert sc.get_public(NS, CHAL, context=CONTEXT, horizon=HORIZON, key="c" * 64) is not None


def test_a_fully_cached_digest_is_never_fetched_after_the_purge(tmp_path, monkeypatch):
    """The eval host's settle path (``forecast_windows`` over its B6 cache
    with :class:`LocalForecaster`): every host forecast call may ingest the
    checkpoint. After a purge, a digest whose forecasts are cached makes no
    call at all; only a digest needing a live forecast does."""
    from cascade.eval import lane_d_forecasts
    from cascade.eval.lane_d_settle import LocalForecaster

    calls: list[str] = []

    def forecast_on_host(digest, windows, **kw):
        calls.append(digest)          # cache lookup, then ingest on a miss
        return _quantiles(digest, len(windows))

    monkeypatch.setattr(lane_d_forecasts, "forecast_on_host", forecast_on_host)
    root = tmp_path / "lane_d_cache"
    cache = _cache(root, (KING, KING_F), (HOUSE, HOUSE_F), (CHAL, CHAL_F))
    sc = ScoreCache(m.default_eval_score_cache_dir(str(root)))
    fc = LocalForecaster(cache_dir=root, budget_bytes=1 << 24, device="cpu")
    fc.grants = {CHAL: {"grant": "presigned"}, OTHER: {"grant": "presigned"}}
    wins = _windows()
    need = {KING: CONTEXT, CHAL: CONTEXT}

    first = m.forecast_windows(fc, dict(need), frozenset({KING}), wins, HORIZON, NS, sc)
    assert sorted(calls) == sorted(need)
    cache.purge(PUBLIC)
    assert not (root / CHAL).exists()

    calls.clear()
    again = m.forecast_windows(fc, dict(need), frozenset({KING}), wins, HORIZON, NS, sc)
    assert calls == [], f"cached digests were asked of the host (and fetched): {calls}"
    for dg in need:
        for wid in first[dg]:
            assert np.array_equal(first[dg][wid], again[dg][wid])
    assert not (root / CHAL).exists(), "the purged challenger was not fetched again"

    calls.clear()
    m.forecast_windows(fc, {**need, OTHER: CONTEXT}, frozenset({KING}), wins, HORIZON, NS, sc)
    assert calls == [OTHER], "only the digest needing a live forecast reaches the host"


# ── a re-call at a settled boundary forecasts nothing ────────────────────────


def _settled_twice(tmp_path, *, offload: bool):
    from tests.accept.w7a import pub
    from tests.accept.w8c.test_w8c_public import PublicHost
    from tests.accept.w_offbox import helpers as h
    from tests.accept.w_offbox import test_w_offbox_judged_only as jo

    root = tmp_path / "public"

    def public(fx):
        if not root.exists():
            public.indexes = pub.index_only(root)
        return PublicHost(fx, public.indexes)

    fx = jo._fixture(tmp_path / "fx")
    rig, host = jo._rig(tmp_path / "v", fx, offload=offload,
                        public=None if offload else public)
    store = h.w8b.Store()
    step = h.step(rig, store)
    rig.bench_host.down = True
    assert step(jo.B1) is not None
    report = h.report_bytes(rig, jo.B1)
    state = rig.state_path.read_bytes()
    seen = (len(rig.eval_host.calls), len(getattr(rig.eval_host, "public_calls", ())),
            0 if host is None else len(host.requests))
    s = h.step(rig, store)(jo.B1)        # a restart re-calls the published boundary
    assert s is not None
    assert h.report_bytes(rig, jo.B1) == report and rig.state_path.read_bytes() == state
    return rig, host, seen


def test_a_recall_at_a_settled_boundary_forecasts_nothing_in_process(tmp_path):
    rig, _, (n_live, n_public, _) = _settled_twice(tmp_path, offload=False)
    assert n_live > 0 and n_public > 0, "the first call forecast (the fixture duels)"
    assert len(rig.eval_host.calls) == n_live, "the re-call asked live forecasts"
    assert len(rig.eval_host.public_calls) == n_public, "the re-call asked public scores"


def test_a_recall_at_a_settled_boundary_settles_nothing_on_the_host(tmp_path):
    rig, host, (_, _, n_req) = _settled_twice(tmp_path, offload=True)
    assert n_req > 0
    assert len(host.requests) == n_req, "the re-call sent a settle request"


def test_judged_plan_is_empty_once_the_state_is_settled():
    src = m.LaneDInputsSource.__new__(m.LaneDInputsSource)
    need = {KING: 4096, CHAL: 4096}
    assert src._judged(100, need, [], {"boundary": 100}, {}, 0, {}, {}) == ({}, {})
    assert src._judged(100, need, [], {"boundary": 101}, {}, 0, {}, {}) == ({}, {})
    assert m.already_settled({"boundary": 100}, 100)
    assert not m.already_settled({"boundary": 99}, 100)


def test_an_unwritable_forecast_cache_never_fails_the_forecasts(tmp_path, caplog):
    """The eval host's cache is on by default now: a cache dir it cannot
    write (here a file in the way) costs the cache, never the settlement."""
    blocker = tmp_path / "lane_d_score_cache"
    blocker.write_bytes(b"not a directory")
    sc = ScoreCache(blocker)

    class Host:
        def forecast(self, digest, *, context, horizon, windows):
            return _quantiles(digest, len(windows))

    wins = _windows()
    with caplog.at_level("WARNING"):
        got = m.forecast_windows(Host(), {KING: CONTEXT}, frozenset({KING}), wins, HORIZON,
                                 NS, sc)
    assert sorted(got[KING]) == [w["window_id"] for w in wins]
    assert "lane_d_score_cache_write_failed" in caplog.text
