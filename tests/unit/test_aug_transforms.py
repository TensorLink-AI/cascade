"""The augmentation guard's transforms are the owner's 2026-12-26 design
(owner 2026-12-28, cascade/shared/aug_transforms.py).

The fixture holds three small GIFT-Eval 30841734 configs (apache-2.0) and
the 12-26 memorisation test v2 manifest records for them: every draw of
tsmix / tirex / mvmix, the finite point counts and the changed-series
counts. The configs are us_births/M (univariate, single series), ett1/W
(7 variates, single series) and M_DENSE/D (30 series: tsmix partners, a
tirex spike). Replaying the manifests' own seeds through the NEW functions
gives the same parameters, bit for bit. The lane B and lane D guards then
apply exactly these functions, on one generator per copy, to the whole
window (history + target). Numpy only."""

from __future__ import annotations

import base64
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from cascade.shared import aug_transforms as T

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "aug_1226_memtest.json.gz"
BH = "0x" + "ab" * 32


@pytest.fixture(scope="module")
def fix() -> dict:
    return json.loads(gzip.decompress(FIX.read_bytes()))


def _rows(c: dict) -> list[np.ndarray]:
    return [np.frombuffer(base64.b64decode(r["f32le"]), dtype="<f4").reshape(r["shape"])
            .astype(np.float64) for r in c["rows"]]


def _g6(x: float) -> float:
    return float(f"{x:.6g}")


def _as_manifest(mode: str, i: int, rec, pool_rows=None) -> list:
    """One series' record in the 12-26 manifest's own rounding / layout."""
    if mode == "tsmix":
        if rec.get("no_partner"):
            return [i, 1, [], [1.0], "no_partner"]
        return [i, rec["k"], [pool_rows[p] for p in rec["partners"]],
                [round(w, 6) for w in rec["weights"]]]
    if mode == "mvmix":
        if isinstance(rec, str):
            return [i, rec]
        return [i, [[round(x, 6) for x in row] for row in rec["A"]], rec["nonlin"]]
    out = []
    for ops in rec:
        o = {}
        if "amp" in ops:
            o["amp"] = {"knots": ops["amp"]["knots"],
                        "amps": [round(a, 6) for a in ops["amp"]["amps"]]}
        if "censor" in ops:
            c = ops["censor"]
            o["censor"] = {"q": c["q"], "upper": c["upper"], "thr": None} if c["thr"] is None \
                else {"q": round(c["q"], 6), "upper": c["upper"], "thr": _g6(c["thr"])}
        if "spike" in ops:
            s = ops["spike"]
            o["spike"] = {"P": s["P"], "off": s["off"], "kernel": s["kernel"],
                          "width": round(s["width"], 6), "height": _g6(s["height"])}
        out.append(o)
    return [i, out]


def _replay(mode: str, rows: list[np.ndarray], seed: int) -> tuple[list, list]:
    """The 12-26 builder's config loop (one stream per config, rows in
    order, tsmix partners = the config's other rows of the same dimension)
    over the NEW per-series functions."""
    rng = np.random.default_rng(seed)
    by_dim: dict[int, list[int]] = {}
    for i, r in enumerate(rows):
        by_dim.setdefault(r.shape[0], []).append(i)
    out, recs = [], []
    for i, a in enumerate(rows):
        if mode == "tsmix":
            pool_rows = [j for j in by_dim[a.shape[0]] if j != i]
            y, rec = T.tsmix(a, [rows[j] for j in pool_rows], rng)
            recs.append(_as_manifest(mode, i, rec, pool_rows))
        elif mode == "tirex":
            y, rec = T.tirex(a, rng)
            recs.append(_as_manifest(mode, i, rec))
        else:
            y, rec = T.mvmix(a, rng)
            recs.append(_as_manifest(mode, i, rec))
        out.append(y)
    return out, json.loads(json.dumps(recs))


def test_the_families_params_and_source_are_the_1226_manifests(fix):
    assert T.FAMILIES == ("tsmix", "tirex", "mvmix")
    for mode in T.FAMILIES:
        fam = fix["families"][mode]
        assert T.PARAMS[mode] == fam["params"], mode
        assert fam["script_sha256"] == T.SOURCE_SCRIPT_SHA256 and fam["seed"] == 20261226
        assert fam["source"]["revision"] == "30841734ac5cfddbd0c3bad6d09d2b6b32becbb0"
    assert fix["families"]["tsmix"]["label"].startswith("disguised-tsmix-9daf6b22")
    assert fix["families"]["tirex"]["label"].startswith("disguised-tirex-f582d6b6")
    assert fix["families"]["mvmix"]["label"].startswith("disguised-mvmix-8f5b3dc8")
    assert (T.K_MAX, T.ALPHA) == (3, 1.5)
    assert (T.TIREX_P_AMP, T.TIREX_P_CENSOR, T.TIREX_P_SPIKE) == (0.5, 0.5, 0.05)


@pytest.mark.parametrize("mode", ["tsmix", "tirex", "mvmix"])
@pytest.mark.parametrize("rel", ["us_births/M", "ett1/W", "M_DENSE/D"])
def test_the_new_functions_replay_the_1226_manifest_bit_for_bit(fix, mode, rel):
    c = fix["configs"][rel]
    rows = _rows(c)
    want = c[mode]
    assert len(rows) == want["n"] and rows[0].shape[0] == want["dim"]
    assert int(sum(int(np.isfinite(r).sum()) for r in rows)) == want["finite_points_src"]
    out, recs = _replay(mode, rows, want["rng_seed"])
    assert recs == want["series"]
    assert int(sum(int(np.isfinite(o).sum()) for o in out)) == want["finite_points_dst"]
    changed = sum(1 for o, r in zip(out, rows, strict=True) if not np.array_equal(
        np.nan_to_num(o.astype(np.float32), nan=1e30), np.nan_to_num(r.astype(np.float32),
                                                                      nan=1e30)))
    assert changed == want["series_changed"]


def test_the_fixture_covers_every_kind_of_draw(fix):
    """The replay above is not vacuous: it covers a partnered tsmix with k
    = 2 and 3, a k = 1 control, a no-partner series, each tirex op incl. a
    spike, and a mvmix with and without the nonlinearity."""
    ts = [r for c in fix["configs"].values() for r in c["tsmix"]["series"]]
    assert {r[1] for r in ts if len(r) == 4} >= {1, 2, 3} and any(len(r) == 5 for r in ts)
    ops = {k for c in fix["configs"].values() for r in c["tirex"]["series"] for o in r[1]
           for k in o}
    assert ops == {"amp", "censor", "spike"}
    mv = [r for c in fix["configs"].values() for r in c["mvmix"]["series"] if len(r) == 3]
    assert mv and all(len(r[1]) == 7 for r in mv)


# ── the guard applies exactly these functions to the whole window ──────────


def _window(C: int, L: int, h: int, seed: int, src="gift", fam="ds") -> dict:
    rng = np.random.default_rng(seed)
    t = np.arange(L + h, dtype=np.float64)
    y = 10 + np.sin(2 * np.pi * t / 24.0)[None, :] * np.arange(1, C + 1)[:, None] \
        + rng.normal(0, 0.3, (C, L + h))
    hist, tgt = (y[0, :L], y[0, L:]) if C == 1 else (y[:, :L], y[:, L:])
    return {"window_id": f"{src}:{fam}#{seed}:{L}:h{h}", "series_id": f"{fam}#{seed}",
            "source": src, "family": fam, "seasonal_period": 24, "h": h,
            "history": hist, "target": tgt}


@pytest.mark.parametrize("fam,C", [("tsmix", 1), ("tirex", 1), ("tirex", 3), ("mvmix", 3)])
def test_make_copy_is_the_1226_transform_of_history_and_target_together(fam, C):
    w = _window(C, 300, 48, 1)
    pool = [T.window_series(_window(C, 280 + 10 * i, 48, 10 + i))[0] for i in range(4)]
    S, L = T.window_series(w, 48)
    seed = 1234
    got = T.make_copy(fam, S, L, np.random.default_rng(seed), pool, min_finite_history=32,
                      max_draws=16, levels="whole")
    assert got is not None
    hist, tgt, rec = got
    rng = np.random.default_rng(seed)
    fn = {"tsmix": lambda: T.tsmix(S, pool, rng), "tirex": lambda: T.tirex(S, rng),
          "mvmix": lambda: T.mvmix(S, rng)}[fam]
    for _ in range(16):                         # the guard's redraws: the same stream
        X, want = fn()                          # (the per-family functions, called directly)
        if T.aug_problem(X, S, L, 32) is None:
            break
    assert json.dumps(rec, sort_keys=True) == json.dumps(want, sort_keys=True)
    cut = L - hist.shape[1]                     # leading all-NaN columns, trimmed
    assert np.isnan(X[:, :cut]).all()
    assert np.array_equal(hist, X[:, cut:L], equal_nan=True)
    assert np.array_equal(tgt, X[:, L:], equal_nan=True) and tgt.shape == (C, 48)


def test_an_unchanged_draw_is_redrawn_never_returned():
    """tsmix k = 1 (Chronos' unchanged series) and a tirex draw with no op
    are redrawn: a copy equal to its parent is not a disguise."""
    S, L = T.window_series(_window(1, 300, 48, 2), 48)
    pool = [T.window_series(_window(1, 300, 48, 3))[0]]
    made = 0
    for seed in range(40):
        for fam in ("tsmix", "tirex"):
            for levels in ("whole", "history"):
                got = T.make_copy(fam, S, L, np.random.default_rng(seed), pool,
                                  min_finite_history=32, max_draws=16, levels=levels)
                if levels == "history" and got is None:
                    continue                    # dropped on its target (never redrawn)
                assert got is not None
                made += levels == "history"
                assert not np.allclose(np.concatenate(got[:2], axis=1), S, equal_nan=True)
                if levels == "history":         # the history itself is disguised
                    assert not np.allclose(got[0], S[:, -got[0].shape[1]:], equal_nan=True)
                if fam == "tsmix":
                    assert got[2]["k"] >= 2
    assert made >= 60


def test_which_families_apply():
    uni, multi = np.zeros((1, 10)), np.zeros((3, 10))
    assert T.applies("tirex", uni, 0) and not T.applies("tsmix", uni, 0)
    assert T.applies("tsmix", uni, 1) and not T.applies("mvmix", uni, 5)
    assert T.applies("mvmix", multi, 0)
    with pytest.raises(ValueError):
        T.applies("mix_live", uni, 1)
    assert T.make_copy("mvmix", np.ones((1, 300)), 250, np.random.default_rng(0),
                       min_finite_history=32, max_draws=16) is None
    assert T.make_copy("tsmix", np.ones((1, 300)), 250, np.random.default_rng(0), (),
                       min_finite_history=32, max_draws=16) is None


# ── owner 2026-12-29: every level from the HISTORY (the target-leakage fix) ──


def _with_target(w: dict, tgt) -> dict:
    return {**w, "target": np.asarray(tgt, dtype=np.float64)}


def _targets(w: dict, n: int = 6) -> list:
    """``n`` very different targets for ``w`` (same shape): rescaled,
    shifted, reversed, noisy, a spike, a trend."""
    t = np.asarray(w["target"], dtype=np.float64)
    rng = np.random.default_rng(99)
    ramp = np.linspace(0.0, 1.0, t.shape[-1])
    return [t * 50.0, t - 1e3, t[..., ::-1], t + rng.normal(0, 5.0, t.shape),
            np.where(ramp > 0.5, t * 20.0, t), t + 200.0 * ramp][:n]


@pytest.mark.parametrize("fam,C", [("tsmix", 1), ("tsmix", 3), ("tirex", 1), ("tirex", 3),
                                   ("mvmix", 3)])
def test_the_disguised_history_is_identical_when_only_the_target_changes(fam, C):
    """levels="history" (the scorers' default): the copy's history is a
    function of the parent's history (and the partners' history-side points)
    alone. Changing ONLY the parent's target never changes it."""
    made = 0
    for seed in range(30):
        w = _window(C, 300, 48, seed)
        pool = [T.window_series(_window(C, 280 + 10 * i, 48, 100 + i))[0] for i in range(4)]
        S, L = T.window_series(w, 48)
        base = T.make_copy(fam, S, L, np.random.default_rng(seed), pool,
                           min_finite_history=32, max_draws=16)
        for tgt in _targets(w):
            S2, L2 = T.window_series(_with_target(w, tgt), 48)
            assert L2 == L and np.array_equal(S2[:, :L], S[:, :L])
            got = T.make_copy(fam, S2, L2, np.random.default_rng(seed), pool,
                              min_finite_history=32, max_draws=16)
            if base is None or got is None:
                continue                         # dropped on a target rule: no copy
            made += 1
            assert np.array_equal(got[0], base[0], equal_nan=True), (fam, C, seed)
            assert json.dumps(got[2], sort_keys=True) == json.dumps(base[2], sort_keys=True)
    assert made >= 100                           # not vacuous


@pytest.mark.parametrize("fam,C", [("tsmix", 1), ("tirex", 1), ("mvmix", 3)])
def test_whole_window_levels_leak_the_target_into_the_history(fam, C):
    """The bug the history levels fix: with the 12-26 whole-window levels
    the copy's history moves when only the target changes."""
    moved = 0
    for seed in range(30):
        w = _window(C, 300, 48, seed)
        pool = [T.window_series(_window(C, 280 + 10 * i, 48, 100 + i))[0] for i in range(4)]
        S, L = T.window_series(w, 48)
        base = T.make_copy(fam, S, L, np.random.default_rng(seed), pool,
                           min_finite_history=32, max_draws=16, levels="whole")
        S2, _ = T.window_series(_with_target(w, np.asarray(w["target"]) * 50.0), 48)
        got = T.make_copy(fam, S2, L, np.random.default_rng(seed), pool,
                          min_finite_history=32, max_draws=16, levels="whole")
        if base is not None and got is not None and base[0].shape == got[0].shape \
                and not np.allclose(base[0], got[0], equal_nan=True):
            moved += 1
    assert moved >= 5


def test_the_history_levels_use_only_the_history_side_points():
    """tsmix: the parent's scale is its history's mean |x| and a partner's the
    mean |x| of its points that land in the history (end-aligned); tirex: the
    censor threshold is the history's quantile; mvmix: the z-score is the
    history's. hist_len=None is the 12-26 function exactly."""
    S, L = T.window_series(_window(1, 300, 48, 4), 48)
    part = T.window_series(_window(1, 260, 30, 5))[0]       # 290 points, end-aligned
    seed = next(s for s in range(200)
                if int(np.random.default_rng(s).integers(1, T.K_MAX + 1)) == 2)
    y, rec = T.tsmix(S, [part], np.random.default_rng(seed), hist_len=L)
    w0, w1 = rec["weights"]
    h = S.shape[1] - L
    want = (w0 * S[0, -290:] / T.mean_abs(S[:, :L])[0]
            + w1 * part[0] / T.mean_abs(part[:, :part.shape[1] - h])[0]) \
        * T.mean_abs(S[:, :L])[0]
    assert np.allclose(y[0, -290:], want)
    x = S[0].copy()
    got, r = T.censor(x, np.random.default_rng(3), hist_len=L)
    assert r["thr"] == float(np.quantile(x[:L], r["q"]))
    ya, _ = T.tsmix(S, [part], np.random.default_rng(seed))
    yb, _ = T.tsmix(S, [part], np.random.default_rng(seed), hist_len=None)
    assert np.array_equal(ya, yb, equal_nan=True)
    with pytest.raises(ValueError):
        T.make_copy("tirex", S, L, np.random.default_rng(0), min_finite_history=32,
                    max_draws=16, levels="target")


def test_a_history_copy_is_dropped_not_redrawn_on_its_target():
    """levels="history": a draw whose TARGET breaks a scoring rule gives no
    copy (a redraw would make the kept history depend on the target); a
    draw whose history equals the parent's is redrawn."""
    S, L = T.window_series(_window(1, 300, 48, 6), 48)
    X = S.copy()
    X[:, :L] = X[:, :L] * 1.1
    X[:, L:] = 7.0                                            # a constant target
    assert T.copy_problem(X, S, L, 32, "history") is None     # kept (a censored truth)
    assert T.copy_problem(X, S, L, 32, "whole") == ("redraw", "target_constant")
    X[:, L:] = np.nan                                         # no finite target point
    assert T.copy_problem(X, S, L, 32, "history") == ("drop", "target_unscorable")
    assert T.copy_problem(X, S, L, 32, "whole") == ("redraw", "target_unscorable")
    Y = S.copy()
    Y[:, L:] = Y[:, L:] * 2.0                                # history unchanged
    assert T.copy_problem(Y, S, L, 32, "history") == ("redraw", "unchanged")
    assert T.copy_problem(Y, S, L, 32, "whole") is None
