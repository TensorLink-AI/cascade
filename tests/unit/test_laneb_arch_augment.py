"""Lane B augmentation guard windows (owner 2026-12-26 + red team,
cascade.laneb_arch.augment) and the pod's fresh launch: deterministic per
settlement and different per block hash, continuous seed-drawn parameters,
stacked transforms (mix_live always with fresh partners, cut-aligned),
history and target transformed together, NaN kept, >= 3 envelope knots in
the target, the redraw rules, and the aug / audit windows in a FRESH
sandbox launch (numpy only; a fake sandbox plays the models)."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from cascade.laneb_arch import augment as A
from cascade.laneb_arch.augment import (
    FAMILIES,
    aug_problem,
    aug_seed,
    augment_windows,
    cut_align,
    stack,
    transform,
)

BH = "0x" + "ab" * 32


def _pub(n=30, L=600, h=24, seed=0, nan=False):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        hist = 10 + np.sin(np.arange(L) / 7.0) + rng.normal(0, 0.1, L)
        tgt = 10 + np.sin(np.arange(L, L + h) / 7.0) + rng.normal(0, 0.1, h)
        if nan:
            hist[[200, 201, 450]] = np.nan
            tgt[[3, 10]] = np.nan
        out.append({"window_id": f"p{i}", "source": f"s{i % 5}", "family": "f", "freq": "H",
                    "seasonal_period": 1, "h": h, "history": hist, "target": tgt})
    return out


def _mv(n=8, C=3, L=500, h=48, seed=1):
    rng = np.random.default_rng(seed)
    return [{"window_id": f"m{i}", "source": "m", "family": "g", "seasonal_period": 1, "h": h,
             "history": 5 + rng.normal(0, 1, (C, L)), "target": 5 + rng.normal(0, 1, (C, h))}
            for i in range(n)]


def _live(n=20, L=800, hs=(64,), seed=2):
    rng = np.random.default_rng(seed)
    return [{"window_id": f"l{i}", "source": f"live{i}",
             "history": 3 + rng.normal(0, 1, L), "target": 3 + rng.normal(0, 1, hs[i % len(hs)])}
            for i in range(n)]


def _same(a, b):
    return len(a) == len(b) and all(
        x["window_id"] == y["window_id"]
        and np.array_equal(x["history"], y["history"], equal_nan=True)
        and np.array_equal(x["target"], y["target"], equal_nan=True)
        for x, y in zip(a, b, strict=True))


def _no_affine(monkeypatch):
    monkeypatch.setattr(A, "AFFINE_LOG_SCALE", (0.0, 0.0))
    monkeypatch.setattr(A, "AFFINE_SHIFT", (0.0, 0.0))


# ── determinism, seeds, continuous parameters ───────────────────────────────


def test_the_seed_is_the_tagged_sha256_of_the_parent():
    want = int.from_bytes(hashlib.sha256(
        f"laneb-arch-aug/1:{BH}:9680400:p7".encode()).digest()[:8], "big")
    assert aug_seed(BH, 9680400, "p7") == want


def test_deterministic_per_settlement_and_different_per_block_hash():
    pub, live = _pub() + _mv(), _live()
    a = augment_windows(pub, live, block_hash=BH, settlement=9680400, families=FAMILIES)
    b = augment_windows(pub, live, block_hash=BH, settlement=9680400, families=FAMILIES)
    assert len(a) == len(pub) and _same(a, b)
    c = augment_windows(pub, live, block_hash="0x" + "cd" * 32, settlement=9680400,
                        families=FAMILIES)
    for x, y in zip(a, c, strict=True):                   # the same parent, another copy
        assert x["parent"] == y["parent"]
        assert not np.allclose(x["target"], y["target"], equal_nan=True)
    assert len({w["window_id"] for w in a}) == len(a)
    for w in a:
        assert w["window_id"] == f"aug|{w['parent']}|{w['aug_family']}"


class _Rec:
    """A Generator proxy recording every continuous and discrete draw."""

    def __init__(self, seed):
        self.g = np.random.default_rng(seed)
        self.cont, self.disc = [], []

    def uniform(self, *a, **k):
        v = self.g.uniform(*a, **k)
        self.cont += list(np.atleast_1d(v))
        return v

    def integers(self, *a, **k):
        v = self.g.integers(*a, **k)
        self.disc += list(np.atleast_1d(v))
        return v

    def permutation(self, n):
        return self.g.permutation(n)


def test_every_transform_parameter_is_continuous():
    w = _pub(n=1)[0]
    live = _live()
    vals = []
    for s in range(40):
        r = _Rec(s)
        got = transform(["tirex", "spikes", "mix_live"], w, 24, r, live)
        if got is None:
            continue
        vals += r.cont
        # discrete draws only: knot / spike / partner COUNTS and partner picks
        assert len(r.disc) <= 2 + 1 + 3
    vals = np.asarray(vals)
    assert vals.size > 400 and np.unique(vals).size == vals.size     # never a menu
    assert not np.allclose(vals * 100, np.round(vals * 100))        # not on a 1 % grid


def test_the_stack_is_1_to_3_transforms_with_mix_live_always_when_partners_exist():
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(300):
        st = stack(FAMILIES, 5, rng)
        assert 1 <= len(st) <= 3 and "mix_live" in st and len(set(st)) == len(st)
        seen.add(tuple(st))
    assert len(seen) == 1 + 2 * 2 + 6                     # every subset and order occurs
    for _ in range(100):
        st = stack(FAMILIES, 0, rng)                      # no fresh partner pool
        assert st and "mix_live" not in st
    assert stack(("tirex",), 5, rng) == ["tirex"]
    assert stack(("mix_live",), 0, rng) == []


def test_memorisation_capacity_is_large():
    bits = A.memorisation_bits(n_partners=2000, h=48, n=4096)
    assert bits["min_copy"] >= 30 and bits["tirex"] > bits["spikes"] > bits["affine"]


# ── the transforms ──────────────────────────────────────────────────────────


def test_shape_and_h_are_kept():
    pub = _pub() + _mv()
    by = {w["window_id"]: w for w in pub}
    for w in augment_windows(pub, _live(), block_hash=BH, settlement=1, families=FAMILIES):
        p = by[w["parent"]]
        ph, wh = np.asarray(p["history"]), np.asarray(w["history"])
        assert wh.ndim == ph.ndim and w["h"] == p["h"]
        assert np.shape(w["target"]) == np.shape(p["target"])
        assert wh.shape[:-1] == ph.shape[:-1] and wh.shape[-1] <= ph.shape[-1]
        assert w["source"] == p["source"] and w["family"] == p["family"]


def test_history_and_target_are_transformed_concatenated_then_split(monkeypatch):
    seen = []
    for name in ("_tirex", "_spikes", "_mix_live"):
        real = getattr(A, name)

        def spy(S, L, *a, _real=real, _name=name, **k):
            out = _real(S, L, *a, **k)
            seen.append((_name, S.copy(), L, None if out is None else out.copy()))
            return out
        monkeypatch.setattr(A, name, spy)
    monkeypatch.setitem(A._FN, "tirex", A._tirex)
    monkeypatch.setitem(A._FN, "spikes", A._spikes)
    rng = np.random.default_rng(5)
    live = _live()
    for w in _pub(n=4) + _mv(n=2):
        for fam in FAMILIES:
            got = transform([fam], w, w["h"], rng, live)
            name, S, L, out = seen[-1]
            h0 = np.atleast_2d(np.asarray(w["history"], dtype=np.float64))
            assert S.shape == (h0.shape[0], h0.shape[1] + w["h"]) and h0.shape[1] == L
            if got is None:
                continue
            gh, gt = np.atleast_2d(got[0]), np.atleast_2d(got[1])
            assert np.array_equal(gt, out[:, L:], equal_nan=True)
            assert np.array_equal(gh, out[:, L - gh.shape[1]:L], equal_nan=True)
    assert {s[0] for s in seen} == {"_tirex", "_spikes", "_mix_live"}


def test_partners_are_aligned_at_the_cut():
    p = {"window_id": "l", "history": np.arange(10.0), "target": np.arange(100.0, 130.0)}
    a = cut_align(p, 2, 6, 4)                             # partner history LONGER than L
    assert np.array_equal(a[0], [4, 5, 6, 7, 8, 9, 100, 101, 102, 103])
    b = cut_align(p, 1, 14, 4)                            # SHORTER: left NaN padding
    assert np.isnan(b[0, :4]).all() and np.array_equal(b[0, 4:14], np.arange(10.0))
    assert np.array_equal(b[0, 14:], [100, 101, 102, 103])


def test_no_partner_target_point_reaches_the_history():
    w = _pub(n=1)[0]
    live = _live(n=3)
    moved = [{**x, "target": x["target"] + 1000.0} for x in live]
    for s in range(10):
        a = transform(["mix_live"], w, 24, np.random.default_rng(s), live)
        b = transform(["mix_live"], w, 24, np.random.default_rng(s), moved)
        assert a is not None and b is not None
        assert np.array_equal(a[0], b[0])                 # the history ignores their future
        assert not np.allclose(a[1], b[1])                # the target carries it


def test_the_partners_hold_at_least_half_of_the_mix(monkeypatch):
    _no_affine(monkeypatch)
    L, h = 300, 20
    rng = np.random.default_rng(1)
    hist = 1 + 0.01 * rng.normal(size=L)
    s_pub = float(np.mean(np.abs(hist)))
    w = {"window_id": "p", "h": h, "history": hist, "target": np.r_[np.full(h - 1, s_pub), 0.0]}
    # a partner with an all-zero target: the mix target is lambda x the public
    # target (rescaled), so the marker's drop reads lambda off
    partner = {"window_id": "l", "history": 1 + 0.01 * rng.normal(size=L), "target": np.zeros(h)}
    for s in range(30):
        got = transform(["mix_live"], w, h, np.random.default_rng(s), [partner])
        mixed_hist = got[0]
        scale = float(np.mean(np.abs(mixed_hist)))        # = s_pub by construction
        lam = got[1][0] / scale
        assert abs(scale - s_pub) < 1e-9 and 0.2 - 1e-6 <= lam <= 0.5 + 1e-6


def test_nan_stays_nan():
    rng = np.random.default_rng(3)
    live = _live(L=2000)                                  # partners cover the whole history
    hit = set()
    for w in _pub(n=10, nan=True):
        for fams in (["tirex"], ["spikes"], ["mix_live"], ["spikes", "mix_live", "tirex"]):
            got = transform(fams, w, w["h"], rng, live)
            if got is None:
                continue
            hit.add(tuple(fams))
            assert got[0].size == w["history"].size       # nothing trimmed here
            assert np.isnan(got[0][np.isnan(w["history"])]).all()
            assert np.isnan(got[1][np.isnan(w["target"])]).all()
    assert len(hit) == 4


def test_leading_all_nan_history_is_trimmed():
    w = _pub(n=1)[0]
    w["history"][:50] = np.nan
    got = transform(["tirex"], w, w["h"], np.random.default_rng(0))
    assert got is not None and got[0].size == w["history"].size - 50
    assert np.isfinite(got[0][0])


def test_mix_partners_have_a_target_at_least_h_long(monkeypatch):
    used = []
    real = A.cut_align

    def spy(p, C, L, h):
        used.append((str(p.get("window_id")), h))
        return real(p, C, L, h)
    monkeypatch.setattr(A, "cut_align", spy)
    live = _live(n=30, hs=(8, 64))                        # half too short for h = 24
    tl = {w["window_id"]: np.size(w["target"]) for w in live}
    out = augment_windows(_pub(), live, block_hash=BH, settlement=3, families=FAMILIES)
    assert len(out) == 30 and all("mix_live" in w["aug_family"] for w in out)
    assert used and all(tl[i] >= h for i, h in used)
    short = augment_windows(_pub(), _live(n=10, hs=(8,)), block_hash=BH, settlement=3,
                            families=FAMILIES)
    assert short and not any("mix_live" in w["aug_family"] for w in short)


def test_at_least_three_envelope_knots_lie_inside_the_target(monkeypatch):
    _no_affine(monkeypatch)
    monkeypatch.setattr(A, "CENSOR_P", 0.0)
    monkeypatch.setattr(A, "ENV_EXTRA_KNOTS", (0, 0))     # knots: 0, N - 1, the forced ones
    L, h = 300, 40
    w = {"window_id": "p", "h": h, "history": np.full(L, 4.0), "target": np.full(h, 4.0)}
    many = 0
    for s in range(60):
        got = transform(["tirex"], w, h, np.random.default_rng(s))
        assert got is not None
        r = np.concatenate([got[0], got[1]]) / 4.0       # the envelope itself
        at = np.flatnonzero(np.abs(np.diff(r, 2)) > 1e-9) + 1
        assert (at >= L).all()                            # the history is ONE segment
        many += at.size >= 4                              # >= 2 knots resolved apart
    assert many > 30


def test_censoring_clips_at_most_a_quarter_of_the_history(monkeypatch):
    _no_affine(monkeypatch)
    monkeypatch.setattr(A, "CENSOR_P", 1.0)
    monkeypatch.setattr(A, "ENV_LEVELS", (1.0, 1.0 + 1e-9))
    w = _pub(n=1)[0]
    for s in range(40):
        got = transform(["tirex"], w, w["h"], np.random.default_rng(s))
        hst = got[0]
        top = np.sum(hst >= hst.max() - 1e-9)
        bot = np.sum(hst <= hst.min() + 1e-9)
        assert max(top, bot) <= A.CENSOR_MAX_FRACTION * hst.size + 1


def test_redraw_rules():
    L = 200
    S = np.atleast_2d(np.r_[np.linspace(1, 2, L), np.linspace(2, 3, 10)])
    assert aug_problem(S.copy(), S, L) == "unchanged"
    c = S * 1.1
    c[0, L:] = 5.0
    assert aug_problem(c, S, L) == "target_constant"
    c = S * 1.1
    c[0, L:] = np.nan
    assert aug_problem(c, S, L) == "target_unscorable"
    c = S * 1.1
    c[0, L:] = 0.0
    assert aug_problem(c, S, L) == "target_unscorable"
    c = S * 1.1
    c[0, L - 100] = np.nan                                # finite suffix 99 < 128
    assert aug_problem(c, S, L) == "history_short"
    assert aug_problem(S * 1.1, S, L) is None
    M = np.vstack([S, S + 1])
    m = M * 1.1
    m[1, L:] = np.nan                                     # a dead target channel
    assert aug_problem(m, M, L) == "target_unscorable"


def test_every_aug_window_is_scorable_and_changed():
    pub = _pub(nan=True) + _mv()
    by = {w["window_id"]: w for w in pub}
    out = augment_windows(pub, _live(), block_hash=BH, settlement=5, families=FAMILIES)
    assert len(out) == len(pub)
    for w in out:
        t = np.atleast_2d(w["target"])
        assert np.isfinite(t).any() and np.nanmax(np.abs(t)) > 0 and np.nanstd(t) > 0
        h = np.atleast_2d(w["history"])
        assert np.isfinite(h[:, -A.MIN_FINITE_HISTORY:]).all()
        assert not np.allclose(np.asarray(w["target"]), np.asarray(by[w["parent"]]["target"]),
                               equal_nan=True)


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
