"""W5k (plan rev6.18 A1, A2, A4; F3): the per-settlement public draw, the
reading of the drawn series and their per-window scores. Contract:
README.md. The draw rule is re-stated here from the spec (never read back
from the producer) and compared with `cascade.validator.lane_d_public`.
"""

from __future__ import annotations

import hashlib
import importlib
import inspect

import numpy as np
import pytest

from .f3_fixture import fx

GIFT, RMISC = "gift_eval_pretrain", "rmisc"
H = 64


def _pub():
    return importlib.import_module("cascade.validator.lane_d_public")


def _H(seed: str, kind: str, o: int, r: int) -> int:
    return int(hashlib.sha256(f"{seed}:{kind}:{o}:{r}".encode()).hexdigest(), 16)


def spec_quota(caps: dict, total: int) -> dict:
    """The W5j even split, re-stated: smallest capacity first (ties by key),
    scarce cells whole, the surplus re-split."""
    quota, rem, want = {k: 0 for k in caps}, dict(sorted(caps.items())), int(total)
    while rem and want > 0:
        share = max(1, want // len(rem))
        key = min(rem, key=lambda k: (rem[k], k))
        cap = rem.pop(key)
        quota[key] = min(cap, share if rem else want)
        want -= quota[key]
    return quota


def spec_draw(rows, *, source, block_hash, n, h=H, m=128, multi):
    seed = f"{block_hash}:lane_d_public:{source}"
    slots = {r["ordinal"]: max(0, (r["length"] - m) // h) for r in rows}
    cells = {}
    for r in rows:
        if slots[r["ordinal"]] >= 1:
            cells.setdefault(f"{r['family']}|{r['freq']}", []).append(r)
    caps = {k: (sum(slots[r["ordinal"]] for r in v) if multi else len(v)) for k, v in cells.items()}
    quota = spec_quota(caps, n)
    cuts = {}
    for k in sorted(cells):
        left, rnd = quota[k], 1
        while left > 0:
            pool = sorted((r for r in cells[k] if len(cuts.get(r["ordinal"], [])) == rnd - 1
                           and slots[r["ordinal"]] >= rnd),
                          key=lambda r: (_H(seed, "pick", r["ordinal"], rnd), r["ordinal"]))
            if not pool:
                break
            for r in pool[:left]:
                o, L = r["ordinal"], r["length"]
                if not multi:
                    c = m + _H(seed, "cut", o, 1) % (L - h - m + 1)
                else:
                    kk = slots[o]
                    off = _H(seed, "offset", o, 0) % (L - m - kk * h + 1)
                    free = [m + off + j * h for j in range(kk)
                            if m + off + j * h not in cuts.get(o, [])]
                    c = free[_H(seed, "slot", o, rnd) % len(free)]
                cuts.setdefault(o, []).append(c)
                left -= 1
            if not multi:
                break
            rnd += 1
    by = {r["ordinal"]: r for r in rows}
    ids = sorted(f"{source}:{by[o]['series_id']}:{c}:h{h}" for o, cs in cuts.items() for c in cs)
    return caps, quota, ids


def _rows(b):
    from cascade.eval.lane_d_public_index import iter_index

    return list(iter_index(b["index"]))


def _draw(b, source, block_hash=None, n=40):
    return _pub().draw_public(b["index"], source=source,
                              boundary_block_hash=block_hash or fx.BLOCK_HASH,
                              horizon=H, n_windows=n)


@pytest.mark.parametrize("source", [GIFT, RMISC])
def test_the_draw_is_the_spec_rule_and_bound_to_the_block_hash(tmp_path, source):
    pub = _pub()
    b = fx.build(tmp_path, source)
    d = _draw(b, source)
    caps, quota, ids = spec_draw(_rows(b), source=source, block_hash=fx.BLOCK_HASH, n=40,
                                 multi=source == RMISC)
    assert d["capacity"] == caps and d["quota"] == quota
    assert [w["window_id"] for w in d["windows"]] == ids
    assert d["seed"] == f"{fx.BLOCK_HASH}:lane_d_public:{source}"
    assert d == _draw(b, source)
    other = _draw(b, source, fx.OTHER_BLOCK_HASH)
    assert [w["window_id"] for w in other["windows"]] != ids
    assert pub.PUBLIC_MIN_HISTORY == d["min_history"] == 128 and d["horizon"] == H


def test_budget_is_5000_windows_per_source(tmp_path):
    pub = _pub()
    assert pub.PUBLIC_WINDOWS_PER_SOURCE == 5000
    assert inspect.signature(pub.draw_public).parameters["n_windows"].default == 5000
    b = fx.build(tmp_path, GIFT)
    d = pub.draw_public(b["index"], source=GIFT, boundary_block_hash=fx.BLOCK_HASH, horizon=H)
    assert d["n_windows"] == 5000
    assert len(d["windows"]) == sum(d["capacity"].values())          # all of a small source
    assert len(_draw(b, GIFT, n=10)["windows"]) == 10


def test_equal_share_per_family_and_frequency_reuses_the_live_rule(tmp_path):
    from cascade.validator.lane_d_draw import split_quota

    b = fx.build(tmp_path, GIFT)
    d = _draw(b, GIFT, n=20)
    assert d["quota"] == split_quota(d["capacity"], 20)
    # cmip6_1850 + cmip6_1855 are one family; scarce cells are taken whole
    assert "cmip6|6H" in d["capacity"] and d["capacity"]["cmip6|6H"] == 12
    assert not any(k.startswith("cmip6_") for k in d["capacity"])
    assert d["quota"]["scarce_hourly|H"] == 2
    assert d["quota"] == spec_quota(d["capacity"], 20)
    count = {}
    for w in d["windows"]:
        count[f"{w['family']}|{w['freq']}"] = count.get(f"{w['family']}|{w['freq']}", 0) + 1
    assert count == {k: v for k, v in d["quota"].items() if v}


def test_one_window_per_series_with_the_cut_inside_the_series(tmp_path):
    b = fx.build(tmp_path, GIFT)
    d = _draw(b, GIFT)
    sids = [w["series_id"] for w in d["windows"]]
    assert len(sids) == len(set(sids))
    for w in d["windows"]:
        assert 128 <= w["cut"] <= w["length"] - H
        assert w["window_id"] == f"{GIFT}:{w['series_id']}:{w['cut']}:h{H}"
    assert not any(w["dataset"] == "too_short" for w in d["windows"])
    assert len({w["cut"] for w in d["windows"]}) > 3                  # cuts vary


def test_small_rmisc_folders_give_several_non_overlapping_windows_per_series(tmp_path):
    b = fx.build(tmp_path, RMISC)
    d = _draw(b, RMISC)
    few = [w for w in d["windows"] if w["dataset"] == "FewLong"]
    assert len(few) == d["quota"]["FewLong|h"] > 2
    by = {}
    for w in few:
        by.setdefault(w["series_id"], []).append(w["cut"])
    assert set(by) == {"FewLong/s0", "FewLong/s1"}
    for cuts in by.values():
        cuts = sorted(cuts)
        assert all(b2 - a >= H for a, b2 in zip(cuts, cuts[1:], strict=False))
        assert len(cuts) >= 2


def test_reads_only_the_drawn_series(tmp_path, monkeypatch):
    pub = _pub()
    b = fx.build(tmp_path, GIFT)
    d = _draw(b, GIFT, n=6)
    seen = []
    orig = pub.read_series

    def spy(root, row, **kw):
        seen.append(row["series_id"])
        return orig(root, row, **kw)

    monkeypatch.setattr(pub, "read_series", spy)
    ws, dropped = pub.read_public_windows(d, index_dir=b["index"], data_root=b["root"],
                                          block_hash=fx.BLOCK_HASH, max_channels=32)
    assert sorted(seen) == sorted({w["series_id"] for w in d["windows"]})
    assert len(seen) == 6 < len(_rows(b))
    assert [w["window_id"] for w in ws] == [w["window_id"] for w in d["windows"]] and not dropped
    w0 = ws[0]
    src = next(x for x in d["windows"] if x["window_id"] == w0["window_id"])
    full = fx.series_values(src["dataset"], int(src["series_id"].rsplit("#", 1)[1]),
                            src["length"]).astype(np.float32).astype(np.float64)[0]
    assert np.array_equal(w0["history"], full[:src["cut"]])
    assert np.array_equal(w0["target"], full[src["cut"]:src["cut"] + H])


def _spec_pick(block_hash, series_id, candidates, cap):
    cand = sorted(candidates)
    if len(cand) <= cap:
        return cand
    seed = hashlib.sha256(f"{block_hash}{series_id}lane_d_channels".encode()).hexdigest()
    return sorted(sorted(cand, key=lambda c: hashlib.sha256(f"{seed}:{c}".encode())
                         .hexdigest())[:cap])


def test_multichannel_windows_follow_the_f2_channel_rule(tmp_path):
    pub = _pub()
    b = fx.build(tmp_path, RMISC)
    d = _draw(b, RMISC)
    ws, _ = pub.read_public_windows(d, index_dir=b["index"], data_root=b["root"],
                                    block_hash=fx.BLOCK_HASH, max_channels=32)
    wide = [w for w in ws if w["series_id"].startswith("WideSensors/")]
    assert wide
    for w in wide:
        empty = [5, 6] if w["series_id"] == "WideSensors/w1" else []
        want = _spec_pick(fx.BLOCK_HASH, w["series_id"],
                          [c for c in range(40) if c not in empty], 32)
        assert w["channels"]["channels"] == want and w["channels"]["empty_channels"] == empty
        assert w["history"].shape[0] == 32 and w["target"].shape == (32, H)
    few = next(w for w in ws if w["series_id"] == "FewLong/s0")
    assert few["history"].shape[0] == 2 and few["channels"]["n_channels"] == 2


def test_unscorable_windows_are_dropped_for_every_model(tmp_path):
    """Owner 2026-11-30: a missing target point is masked and a short history
    is used at its own length; only a window nothing can be scored on leaves."""
    pub = _pub()
    base = {"window_id": "gift_eval_pretrain:x/y#0:200:h64", "series_id": "x/y#0",
            "family": "x", "freq": "H", "cut": 200, "h": H}
    good = np.arange(1.0, 401.0)

    def build(a):
        return pub.build_window(a, base, block_hash=fx.BLOCK_HASH, max_channels=32)

    win, why = build(good)
    assert why is None and win["history"].shape == (200,) and win["target"].shape == (H,)
    a = good.copy()
    a[210] = np.nan                                       # one missing target point: masked
    win, why = build(a)
    assert why is None, "a target with a missing point is judged on the points it has"
    assert np.isnan(win["target"][10]) and np.isfinite(win["target"]).sum() == H - 1
    a = good.copy()
    a[150] = np.nan                                       # finite suffix 49: kept, masked
    win, why = build(a)
    assert why is None, "a finite suffix of one patch or more keeps the window"
    assert win["history"].shape == (200,) and np.isnan(win["history"][150]), (
        "owner 2026-12-01: the whole history reaches the model, the NaN masked")
    assert pub.PUBLIC_MIN_FINITE_HISTORY == 32, "the floor is one model patch"
    a = good.copy()
    a[180] = np.nan                                       # finite suffix 19 < one patch
    assert build(a) == (None, "public_short_history")
    a = good.copy()
    a[200:264] = np.nan                                   # no target point at all
    assert build(a) == (None, "public_nonfinite_target")
    assert build(good[:230]) == (None, "public_nonfinite_target")      # the series ends early
    a = good.copy()
    a[200:264] = 0.0
    assert build(a) == (None, "public_no_scale")
    a[205] = np.nan                                       # zeros and a gap: still no scale
    assert build(a) == (None, "public_no_scale")
    a = np.full((3, 400), np.nan)
    assert build(a) == (None, "public_no_channel")
    assert set(pub.DROP_REASONS) == {"public_nonfinite_target", "public_short_history",
                                     "public_no_channel", "public_no_scale"}


def test_a_channel_with_no_target_point_leaves_the_window(tmp_path):
    """A multichannel window keeps the channels that have a target; one whose
    target is entirely missing leaves with the empty channels."""
    pub = _pub()
    base = {"window_id": "rmisc:x/y#0:200:h64", "series_id": "x/y#0",
            "family": "x", "freq": "H", "cut": 200, "h": H}
    a = np.vstack([np.arange(1.0, 401.0), np.arange(2.0, 402.0), np.arange(3.0, 403.0)])
    a[1, 200:264] = np.nan
    a[2, 230] = np.nan
    win, why = pub.build_window(a, base, block_hash=fx.BLOCK_HASH, max_channels=32)
    assert why is None, "the window is judged on the channels that have a target"
    assert win["channels"]["channels"] == [0, 2] and win["channels"]["empty_channels"] == [1]
    assert win["history"].shape == (2, 200) and win["target"].shape == (2, H)
    assert np.isfinite(win["history"]).all() and np.isnan(win["target"]).sum() == 1
    a[0, 200:264] = np.nan
    a[2, 200:264] = np.nan
    assert pub.build_window(a, base, block_hash=fx.BLOCK_HASH,
                            max_channels=32) == (None, "public_nonfinite_target")


def test_a_masked_target_scores_on_the_points_it_has(tmp_path):
    pub = _pub()
    from cascade.eval.lane_d_scorer import score_window

    base = {"window_id": "gift_eval_pretrain:x/y#0:200:h64", "series_id": "x/y#0",
            "family": "x", "freq": "H", "cut": 200, "h": H}
    a = 50.0 + np.sin(np.arange(400) / 5.0)
    a[[205, 206, 240]] = np.nan
    win, why = pub.build_window(a, base, block_hash=fx.BLOCK_HASH, max_channels=32)
    assert why is None, "a target with missing points is kept"
    seen = np.isfinite(win["target"])
    q = _quantiles(np.where(seen, win["target"], 0.0) + 0.2, 0.5)
    (row,) = pub.score_public_windows([win], {"m": {win["window_id"]: q}})["m"][GIFT]
    want = score_window(q[seen], win["target"][seen], win["history"], win["seasonal_period"])
    assert np.isfinite([row["crps"], row["mase"]]).all()
    assert np.allclose((row["crps"], row["mase"]), want)


def _quantiles(target, spread):
    z = np.array([-1.2816, -0.8416, -0.5244, -0.2533, 0.0, 0.2533, 0.5244, 0.8416, 1.2816])
    t = np.asarray(target, dtype=np.float64)
    return t[..., None] + spread * z


def test_public_windows_score_through_the_f2_per_window_api(tmp_path):
    pub = _pub()
    from cascade.eval.lane_d_scorer import score_window

    out = {}
    for source in (GIFT, RMISC):
        b = fx.build(tmp_path / source, source)
        d = _draw(b, source, n=8)
        ws, _ = pub.read_public_windows(d, index_dir=b["index"], data_root=b["root"],
                                        block_hash=fx.BLOCK_HASH, max_channels=32)
        out[source] = ws
    ws = out[GIFT] + out[RMISC]
    fc = {"king": {w["window_id"]: _quantiles(w["target"], 0.5) for w in ws},
          "chall": {w["window_id"]: _quantiles(w["target"] + 0.3, 0.5) for w in ws}}
    s = pub.score_public_windows(ws, fc)
    assert set(s) == {"king", "chall"} and set(s["king"]) == {GIFT, RMISC}
    for dg in s:
        for source in (GIFT, RMISC):
            got = s[dg][source]
            assert [x["window_id"] for x in got] == sorted(w["window_id"] for w in out[source])
            for x in got:
                w = next(y for y in ws if y["window_id"] == x["window_id"])
                c, m = score_window(fc[dg][w["window_id"]], w["target"], w["history"],
                                    w["seasonal_period"])
                assert (x["crps"], x["mase"]) == (c, m) and x["family"] == w["family"]
    assert s["king"][GIFT][0]["crps"] < s["chall"][GIFT][0]["crps"]
    del fc["chall"][ws[0]["window_id"]]
    with pytest.raises(ValueError):
        pub.score_public_windows(ws, fc)


def test_one_draw_serves_the_king_the_house_and_every_challenger():
    pub = _pub()
    params = set(inspect.signature(pub.draw_public).parameters)
    # owner 2026-11-27: the band rule (``bands``, ``max_horizon``) is config,
    # never a per-entry input: still one draw for every model.
    assert params == {"index_dir", "source", "boundary_block_hash", "horizon", "n_windows",
                      "min_history", "bands", "max_horizon"}


def test_a_kept_window_carries_its_whole_masked_history_with_drops_unchanged(tmp_path):
    """Owner 2026-12-01 ("it's meant to mask NaN"): a kept public window's
    history is everything before the cut (leading all-missing columns
    trimmed), its NaN left for the scorer to mask, instead of the finite
    suffix. The drop decision still reads the finite suffix (``public.dropped``
    and the judged set the checker re-derives are unchanged) and so does the
    MASE scale."""
    pub = _pub()
    from cascade.eval.lane_d_scorer import score_window

    base = {"window_id": "gift_eval_pretrain:x/y#0:300:h64", "series_id": "x/y#0",
            "family": "x", "freq": "H", "cut": 300, "h": H}
    a = 50.0 + np.sin(np.arange(500) / 5.0)
    a[:20] = np.nan                                       # leading missing: trimmed
    a[[100, 101, 160]] = np.nan                           # gaps: kept, masked
    win, why = pub.build_window(a, base, block_hash=fx.BLOCK_HASH, max_channels=32)
    assert why is None
    assert win["history"].shape == (280,), "the whole history, not the 139-point suffix"
    assert np.isfinite(win["history"][0]) and np.isnan(win["history"][[80, 81, 140]]).all()
    assert np.array_equal(pub.scale_history(win["history"]), a[161:300]), (
        "the MASE scale is still the finite suffix")
    q = _quantiles(win["target"] + 0.1, 0.5)
    (row,) = pub.score_public_windows([win], {"m": {win["window_id"]: q}})["m"][GIFT]
    want = score_window(q, win["target"], a[161:300], win["seasonal_period"])
    assert np.allclose((row["crps"], row["mase"]), want) and np.isfinite(row["mase"])
    a[290] = np.nan                                       # suffix 9 < one patch: dropped as before
    assert pub.build_window(a, base, block_hash=fx.BLOCK_HASH,
                            max_channels=32) == (None, "public_short_history")
    m = np.vstack([50.0 + np.sin(np.arange(500) / 5.0), 60.0 + np.cos(np.arange(500) / 7.0)])
    m[1, 50] = np.nan
    win, why = pub.build_window(m, {**base, "window_id": "rmisc:x/y#0:300:h64"},
                                block_hash=fx.BLOCK_HASH, max_channels=32)
    assert why is None and win["history"].shape == (2, 300) and np.isnan(win["history"][1, 50])
    assert pub.scale_history(win["history"]).shape == (2, 249)
