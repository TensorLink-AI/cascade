"""Lane B augmentation guard windows (owner 2026-12-26; owner 2026-12-28:
the 2026-12-26 memorisation test v2 design, cascade.laneb_arch.augment over
cascade.shared.aug_transforms) and the pod's fresh launch. Covered here:
deterministic per settlement and different per block hash; ONE family per
copy (tsmix / tirex / mvmix), no stacking and no affine; each copy is exactly
the 12-26 transform of the parent's history + target with the copy's own
seeded stream; tsmix partners are other public series of the same dataset;
mvmix only on multivariate parents; NaN kept; the redraw rules; and the aug
/ audit windows in a FRESH sandbox launch (numpy only; a fake sandbox plays
the models)."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from cascade.laneb_arch import augment as A
from cascade.laneb_arch.augment import FAMILIES, aug_seed, augment_windows
from cascade.shared import aug_transforms as T

BH = "0x" + "ab" * 32


def _pub(n=30, L=600, h=24, seed=0, nan=False, datasets=3):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        hist = 10 + np.sin(np.arange(L) / 7.0) + rng.normal(0, 0.1, L)
        tgt = 10 + np.sin(np.arange(L, L + h) / 7.0) + rng.normal(0, 0.1, h)
        if nan:
            hist[[200, 201, 450]] = np.nan
            tgt[[3, 10]] = np.nan
        out.append({"window_id": f"gift:d{i % datasets}#{i}:{L}:h{h}", "source": "gift",
                    "family": f"d{i % datasets}", "series_id": f"d{i % datasets}#{i}",
                    "pool_series_id": f"gift:d{i % datasets}#{i}", "freq": "H",
                    "seasonal_period": 1, "h": h, "history": hist, "target": tgt})
    return out


def _mv(n=8, C=3, L=500, h=48, seed=1):
    rng = np.random.default_rng(seed)
    return [{"window_id": f"boom:m#{i}:{L}:h{h}", "source": "boom", "family": "m",
             "series_id": f"m#{i}", "pool_series_id": f"boom:m#{i}", "seasonal_period": 1,
             "h": h, "history": 5 + rng.normal(0, 1, (C, L)),
             "target": 5 + rng.normal(0, 1, (C, h))} for i in range(n)]


def _same(a, b):
    return len(a) == len(b) and all(
        x["window_id"] == y["window_id"]
        and np.array_equal(x["history"], y["history"], equal_nan=True)
        and np.array_equal(x["target"], y["target"], equal_nan=True)
        for x, y in zip(a, b, strict=True))


def _aug(pub, **kw):
    return augment_windows(pub, pub, block_hash=kw.pop("block_hash", BH),
                           settlement=kw.pop("settlement", 9680400),
                           families=kw.pop("families", FAMILIES), **kw)


# ── determinism, seeds, one family per copy ─────────────────────────────────


def test_the_seed_is_the_tagged_sha256_of_the_parent_and_family():
    want = int.from_bytes(hashlib.sha256(
        f"laneb-arch-aug/2:{BH}:9680400:p7:tirex".encode()).digest()[:8], "big")
    assert aug_seed(BH, 9680400, "p7", "tirex") == want
    assert A.FAMILIES == T.FAMILIES == ("tsmix", "tirex", "mvmix")


def test_deterministic_per_settlement_and_different_per_block_hash():
    pub = _pub() + _mv()
    a, b = _aug(pub), _aug(pub)
    assert len(a) == len(pub) and _same(a, b)
    c = _aug(pub, block_hash="0x" + "cd" * 32)
    assert [w["parent"] for w in a] == [w["parent"] for w in c]
    assert sum(not np.allclose(x["target"], y["target"], equal_nan=True)
               for x, y in zip(a, c, strict=True)) == len(a)
    assert len({w["window_id"] for w in a}) == len(a)
    for w in a:
        assert w["window_id"] == f"aug|{w['parent']}|{w['aug_family']}"
        assert w["aug_family"] in FAMILIES and "+" not in w["aug_family"]


def test_every_family_is_used_on_its_own_and_mvmix_only_on_multivariate():
    pub = _pub(n=60) + _mv(n=30)
    out = _aug(pub)
    fams = {f: [w for w in out if w["aug_family"] == f] for f in FAMILIES}
    assert all(fams.values()), {f: len(v) for f, v in fams.items()}
    assert all(np.ndim(w["history"]) == 2 for w in fams["mvmix"])
    for f in FAMILIES:
        only = _aug(pub, families=(f,))
        assert {w["aug_family"] for w in only} == {f}
    assert len(_aug(_pub(n=10), families=("mvmix",))) == 0       # univariate: no copy
    assert len(_aug(pub, limit=7)) == 7
    with pytest.raises(ValueError):
        _aug(pub, families=("mix_live",))


@pytest.mark.parametrize("fam", ["tsmix", "tirex", "mvmix"])
def test_each_copy_is_the_1226_transform_of_history_and_target_together(fam):
    """Parameter- and bit-identical: the copy is the shared 12-26 function
    on concat(history, target) with the copy's own seeded stream (redraws
    continue it), split at the cut, every level from the history (owner
    2026-12-29: ``levels="history"``, no target leakage)."""
    pub = _pub(n=12) + _mv(n=12)
    out = _aug(pub, families=(fam,))
    assert out
    by = {w["window_id"]: w for w in pub}
    for w in out:
        p = by[w["parent"]]
        S, L = T.window_series(p, p["h"])
        pool = [T.window_series(q)[0] for q in sorted(pub, key=lambda q: q["window_id"])
                if A.dataset_key(q) == A.dataset_key(p) and q["window_id"] != p["window_id"]
                and np.ndim(q["history"]) == np.ndim(p["history"])]
        rng = np.random.default_rng(aug_seed(BH, 9680400, p["window_id"], fam))
        assert A.LEVELS == "history"
        for _ in range(A.MAX_DRAWS):
            X, _r = T.apply(fam, S, rng, pool, L)
            bad = T.copy_problem(X, S, L, A.MIN_FINITE_HISTORY, "history")
            assert bad is None or bad[0] == "redraw"            # a drop gives no copy
            if bad is None:
                break
        hist, tgt = np.atleast_2d(w["history"]), np.atleast_2d(w["target"])
        assert np.array_equal(tgt, X[:, L:], equal_nan=True)
        assert np.array_equal(hist, X[:, L - hist.shape[1]:L], equal_nan=True)
        assert np.isnan(X[:, :L - hist.shape[1]]).all()


def test_tsmix_partners_are_other_series_of_the_same_dataset(monkeypatch):
    seen = []
    real = T.tsmix

    def spy(a, pool, rng, hist_len=None):
        seen.append((a, list(pool)))
        return real(a, pool, rng, hist_len)

    monkeypatch.setattr(T, "tsmix", spy)
    pub = _pub(n=30, datasets=3)
    other = _pub(n=6, seed=9)
    for w in other:                                      # another suite's series
        w["source"] = "time"
    out = augment_windows(pub, pub + other, block_hash=BH, settlement=1,
                          families=("tsmix",))
    assert out and seen
    ser = {T.window_series(w)[0].tobytes(): w for w in pub + other}
    for a, pool in seen:
        parent = next(w for w in pub if np.array_equal(T.window_series(w, w["h"])[0], a))
        assert pool and all(ser[x.tobytes()]["family"] == parent["family"]
                            and ser[x.tobytes()]["source"] == parent["source"]
                            and ser[x.tobytes()]["series_id"] != parent["series_id"]
                            for x in pool)
    # no partner in the parent's dataset: no tsmix copy (tirex takes over)
    lone = _pub(n=3, datasets=3)
    got = augment_windows(lone, lone, block_hash=BH, settlement=1, families=FAMILIES)
    assert got and all(w["aug_family"] != "tsmix" for w in got)


def test_shape_and_h_are_kept():
    pub = _pub(h=24) + _mv(h=48)
    by = {w["window_id"]: w for w in pub}
    for w in _aug(pub):
        p = by[w["parent"]]
        assert np.shape(w["target"]) == np.shape(p["target"]) and w["h"] == p["h"]
        assert np.ndim(w["history"]) == np.ndim(p["history"])


def test_nan_stays_nan():
    hit = set()
    for fam in FAMILIES:
        pub = _pub(n=10, nan=True, datasets=1) + _mv(n=4)
        for w in pub:
            for c in (w["history"], w["target"]):
                if np.ndim(c) == 2:
                    c[1, [5, 6]] = np.nan
        by = {w["window_id"]: w for w in pub}
        for w in _aug(pub, families=(fam,)):
            p = by[w["parent"]]
            hit.add(fam)
            h0 = np.atleast_2d(p["history"])[:, -np.shape(np.atleast_2d(w["history"]))[1]:]
            assert np.isnan(np.atleast_2d(w["history"])[np.isnan(h0)]).all()
            assert np.isnan(np.atleast_2d(w["target"])[np.isnan(np.atleast_2d(p["target"]))]
                            ).all()
    assert hit == set(FAMILIES)


def test_leading_all_nan_history_is_trimmed():
    w = _pub(n=1)[0]
    w["history"][:50] = np.nan
    (got,) = _aug([w], families=("tirex",))
    assert got["history"].size == w["history"].size - 50 and np.isfinite(got["history"][0])


def test_redraw_rules():
    L = 200
    S = np.atleast_2d(np.r_[np.linspace(1, 2, L), np.linspace(2, 3, 10)])

    def prob(c, s=S):
        return T.aug_problem(c, s, L, A.MIN_FINITE_HISTORY)

    assert prob(S.copy()) == "unchanged"
    c = S * 1.1
    c[0, L:] = 5.0
    assert prob(c) == "target_constant"
    c = S * 1.1
    c[0, L:] = np.nan
    assert prob(c) == "target_unscorable"
    c = S * 1.1
    c[0, L:] = 0.0
    assert prob(c) == "target_unscorable"
    c = S * 1.1
    c[0, L - 100] = np.nan                                # finite suffix 99 < 128
    assert prob(c) == "history_short"
    assert prob(S * 1.1) is None
    M = np.vstack([S, S + 1])
    m = M * 1.1
    m[1, L:] = np.nan                                     # a dead target channel
    assert prob(m, M) == "target_unscorable"


def test_every_aug_window_is_scorable_and_changed():
    pub = _pub(nan=True) + _mv()
    by = {w["window_id"]: w for w in pub}
    out = _aug(pub)
    assert len(out) == len(pub)
    for w in out:
        t = np.atleast_2d(w["target"])
        # scorable (lane D's public data rules); since 2026-12-29 a constant
        # target is kept (redrawing on it would make the copy depend on the
        # target: aug_transforms "THE LEVELS")
        assert np.isfinite(t).any() and np.nanmax(np.abs(t)) > 0
        h = np.atleast_2d(w["history"])
        assert np.isfinite(h[:, -A.MIN_FINITE_HISTORY:]).all()
        p = by[w["parent"]]                               # changed: the whole series (12-26)
        n = np.shape(w["history"])[-1]
        assert not (np.allclose(w["target"], p["target"], equal_nan=True)
                    and np.allclose(w["history"], np.asarray(p["history"])[..., -n:],
                                    equal_nan=True))


def test_the_statistic_is_affine_invariant():
    """The affine map is never undone: the base-skill x (CRPS ratio over the
    same sum |y|, MASE scale-free) does not move under a x + b."""
    from cascade.laneb_arch.stats import score_half

    rng = np.random.default_rng(0)
    H = 16
    lv = np.linspace(0.1, 0.9, 9)
    ws = [{"window_id": f"w{i}", "source": "s", "family": "f", "seasonal_period": 1,
           "history": 10 + rng.normal(0, 1, 200), "target": 10 + rng.normal(0, 1, H)}
          for i in range(20)]

    def fc(noise, seed):
        r = np.random.default_rng(seed)
        return np.stack([(np.asarray(w["target"]) + r.normal(0, noise, H))[:, None]
                         + (lv - .5) * .5 for w in ws])
    q0, q1, qb = fc(0.6, 1), fc(0.1, 2), fc(0.3, 3)
    kw = {"public": True, "floor": 0.5, "horizon": H, "statistic": "base_skill"}
    x = score_half(ws, q0, q1, fc_base=qb, **kw).x
    a, b = 3.7, 25.0
    ws2 = [{**w, "history": a * w["history"] + b, "target": a * w["target"] + b} for w in ws]
    x2 = score_half(ws2, a * q0 + b, a * q1 + b, fc_base=a * qb + b, **kw).x
    assert np.allclose(x, x2, atol=1e-9)


# ── the pod's fresh launch ──────────────────────────────────────────────────


class _Model:
    """Plays a sandboxed model. ``coupled``: a window's forecast leans on its
    batch mean (batch-coupled) but is CACHED by input hash inside a launch,
    so a same-launch singleton re-run returns the cached value."""

    launches: list = []

    def __init__(self, spec, coupled=False):
        self.spec, self.coupled, self.cache = spec, coupled, {}
        self.walls, self.peak_mb, self.audit_max_rel = [], 10, None
        self.calls = []
        self.report = {"unique_params": 1} if spec["which"] != "verify" else {
            "consistency": 0.0, "graph_state_elements": 1, "ablate": {}}
        _Model.launches.append(self)

    def forecast(self, hists, horizon, *, timeout=None, side=None, record_wall=True):
        self.calls.append(([float(np.nanmean(h)) for h in hists], record_wall))
        if record_wall:
            self.walls.append(0.01)
        mb = float(np.mean([np.nanmean(h) for h in hists]))
        rows = []
        for h in hists:
            k = hashlib.sha256(np.asarray(h).tobytes()).hexdigest()
            v = float(np.nanmean(h)) + (0.3 * mb if self.coupled else 0.0)
            v = self.cache.setdefault(k, v) if self.coupled else v
            rows.append(np.full((int(horizon), 9), v))
        return np.stack(rows)

    def export(self, hists, horizon, side=None):
        return b"{}", {}

    def close(self):
        return 0


def _fresh_request(tmp_path):
    from cascade.laneb_arch import pod_job

    hists = [np.arange(40.0) + 10 * i for i in range(8)]
    req, out = tmp_path / "req", tmp_path / "out"
    (req / "entry").mkdir(parents=True)
    (req / "entry" / "weights.safetensors").write_bytes(b"w")
    np.savez(req / "histories.npz", **{f"h{i}": h for i, h in enumerate(hists)})
    # windows 6, 7 are aug: only in the fresh pass; 1, 3 are decoys
    spec = {"schema": pod_job.REQUEST_SCHEMA, "job_key": "k1", "n": 8, "horizons": [32] * 8,
            "order": [[0, 1, 2], [3, 4, 5]], "smoke": [0, 2], "smoke_horizon": 32,
            "audit": [], "audit_tol": 1e-3, "host_mem_cap_mb": 1024,
            "fresh": {"order": [[1, 6], [3, 7]], "decoys": [1, 3], "audit": [0, 4, 6]},
            "pyramid_sha256": "e" * 64, "base_moe": {}, "contexts": [512], "param_cap": 1,
            "ref": {"context": 512}, "king": None, "entry": {"context": 512, "side_inputs": []},
            "k_arch": 2.0, "batch_slack": 2.0, "min_batch_timeout": 60, "gpu_mem_cap_mb": 1,
            "verify": {"consistency_tol": 1e-3, "ablate_all_min": 0.1, "ablate_layer_min": 0.01,
                       "ablate_seed": 1}, "base": None}
    (req / "request.json").write_text(json.dumps(spec))
    return req, out, hists


def test_split_orders_validates_the_fresh_layout(tmp_path):
    from cascade.laneb_arch.pod_job import split_orders

    req, _, _ = _fresh_request(tmp_path)
    spec = json.loads((req / "request.json").read_text())
    main, fresh = split_orders(spec, 8, spec["horizons"])
    assert main == spec["order"] and fresh["aug"] == [6, 7] and fresh["audit"] == [0, 4, 6]
    for bad in ({"decoys": [6]}, {"order": [[1, 6]]}, {"order": [[1, 6, 6], [3, 7]]},
                {"audit": [9]}):
        with pytest.raises(ValueError):
            split_orders({**spec, "fresh": {**spec["fresh"], **bad}}, 8, spec["horizons"])
    off = {k: v for k, v in spec.items() if k != "fresh"}
    with pytest.raises(ValueError):                       # without fresh: cover every window
        split_orders(off, 8, spec["horizons"])
    assert split_orders({**off, "order": [[0, 1, 2], [3, 4, 5], [6, 7]]}, 8,
                        spec["horizons"])[1] is None


def test_aug_and_audit_windows_run_in_a_fresh_launch(tmp_path, monkeypatch):
    from cascade.laneb_arch import pod_job, sandbox

    req, out, hists = _fresh_request(tmp_path)
    _Model.launches = []
    monkeypatch.setattr(sandbox, "launch", lambda work, **kw: _Model(kw["spec"]))
    reply = pod_job.run_job(req, out, code_root=tmp_path)
    assert reply["entry"]["ok"] is True and "infra" not in reply, reply
    ent = [m for m in _Model.launches if m.spec["which"] == "entry"]
    assert len(ent) == 2 and ent[0] is not ent[1]         # two separate launches
    means = {float(np.nanmean(h)): i for i, h in enumerate(hists)}
    seen0 = {means[v] for c, _w in ent[0].calls for v in c}
    batched1 = {means[v] for c, w in ent[1].calls if w for v in c}
    single1 = [means[c[0]] for c, w in ent[1].calls if not w]
    assert seen0 == {0, 1, 2, 3, 4, 5}                    # no aug window in the main pass
    assert not any(not w for _c, w in ent[0].calls)       # and no audit there
    assert batched1 == {1, 3, 6, 7} and single1 == [0, 4, 6]
    # the trusted ref forecasts main + fresh batches; the walls line up
    ref = [m for m in _Model.launches if m.spec["which"] == "king"]
    assert len(ref) == 1 and len(ref[0].walls) == len(reply["entry"]["walls"]) == 4
    assert reply["entry"]["fresh_walls"] == [0.01, 0.01]


def test_a_hash_caching_batch_coupled_model_is_caught_by_the_fresh_launch(tmp_path,
                                                                          monkeypatch):
    from cascade.laneb_arch import pod_job, sandbox

    req, out, _ = _fresh_request(tmp_path)
    monkeypatch.setattr(sandbox, "launch",
                        lambda work, **kw: _Model(kw["spec"],
                                                  coupled=kw["spec"]["which"] == "entry"))
    reply = pod_job.run_job(req, out, code_root=tmp_path)
    assert reply["entry"]["ok"] is False and reply["entry"]["code"] == "batch_coupled"
    # the same model under a same-launch audit (the old layout) passes: its cache answers
    spec = json.loads((req / "request.json").read_text())
    spec.pop("fresh")
    spec.update(order=[[0, 1, 2], [3, 4, 5], [6, 7]], audit=[0, 4, 6])
    (req / "request.json").write_text(json.dumps(spec))
    out2 = tmp_path / "out2"
    reply = pod_job.run_job(req, out2, code_root=tmp_path)
    assert reply["entry"]["ok"] is True
