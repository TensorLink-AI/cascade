"""Lane D's balanced storage draw (owner 2027-01-01; ``[lane_d]
public_freq_floor`` / ``public_floor_min_values``, both default 0 = off; cascade/validator/lane_d_public.py ``balanced_inclusion``),
on top of the storage-weighted draw (``public_min_values_per_window``). Lane B's
``public_source = "lane_d_cut"`` reuses it.

* the knobs: parsed, default off, round-trip through the chain config loader,
  refused without the storage draw, release-only, left out of the judge request;
* the rule: floors met exactly, bounded by the class's stored supply at one
  window per ``Vf`` values, independent of class order; with the knobs off the storage draw is byte for byte #1186's;
* our audit re-derives it from the index rows (its own re-statement) and reads
  the logged knobs;
* the signed report keeps its shape: every satellite checker (the frozen
  09f19baa, 890fe6d1, 0445a442) re-derives the settlement with no burn and no
  finding the rule-off settlement does not also get.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np
import pytest

from tests.accept.w_hz.helpers import HASH_A
from tests.accept.w_hz.test_lane_d_disguise import SATELLITE_RELEASES, _old_at
from tests.accept.w_hz.test_lane_d_public_storage import V_FIXTURE, _chain, _codes

BANDS = ("short", "medium", "long")
KNOBS = {"freq_floor": 0.05, "floor_min_values": 400}


# ── the knobs ───────────────────────────────────────────────────────────────


def test_knobs_parse_default_off_and_round_trip():
    import tomllib
    from pathlib import Path

    from cascade.shared.config import load_chain_config
    from cascade.shared.config.lane_d import LaneDConfig, parse_lane_d
    from tests.accept.w_hz.helpers import REPO

    d = LaneDConfig()
    assert (d.public_freq_floor, d.public_floor_min_values) == (0.0, 0)
    on = {"public_min_values_per_window": 400_000, "public_freq_floor": 0.01,
          "public_floor_min_values": 10_000}
    got = parse_lane_d(on)
    assert (got.public_freq_floor, got.public_floor_min_values) == (0.01, 10_000)
    bad = [{"public_freq_floor": 0.01, "public_floor_min_values": 10},        # no storage draw
           {"public_min_values_per_window": 400_000, "public_freq_floor": 0.01},  # no Vf
           {"public_min_values_per_window": 400_000, "public_floor_min_values": 10},  # Vf, no f
           {**on, "public_floor_min_values": 500_000},                          # Vf > V
           {**on, "public_freq_floor": 0.2}, {**on, "public_freq_floor": -0.01},
           {**on, "public_freq_floor": "0.01"}, {**on, "public_freq_floor": True},
           {**on, "public_floor_min_values": 1.5}]
    for b in bad:
        with pytest.raises(ValueError, match=r"public_(freq_floor|floor_min)"):
            parse_lane_d(b)
    raw = tomllib.loads((Path(REPO) / "chain.toml").read_text())
    cfg = load_chain_config(raw=raw).lane_d
    assert (cfg.public_freq_floor, cfg.public_floor_min_values) == (0.0, 0)
    raw.setdefault("lane_d", {}).update(on)
    cfg = load_chain_config(raw=raw).lane_d
    assert (cfg.public_min_values_per_window, cfg.public_freq_floor,
            cfg.public_floor_min_values) == (400_000, 0.01, 10_000)


def test_knobs_are_release_only_and_not_in_the_judge_request():
    from cascade.shared.config.lane_d import parse_lane_d
    from cascade.shared.netconfig_bounds import RELEASE_ONLY_KEYS
    from cascade.validator.lane_d import lane_d_config_record

    for k in ("public_freq_floor", "public_floor_min_values"):
        assert ("lane_d", k) in RELEASE_ONLY_KEYS
    on = parse_lane_d({"public_min_values_per_window": 400_000, "public_freq_floor": 0.01,
                       "public_floor_min_values": 10_000})
    rec = lane_d_config_record(on)
    for k in ("public_freq_floor", "public_floor_min_values"):
        assert k not in rec
    assert rec == lane_d_config_record(parse_lane_d({}))


# ── the rule ────────────────────────────────────────────────────────────────


def _inputs(seed=5):
    rng = np.random.default_rng(seed)
    n = 900
    klass = np.repeat([0, 1, 2, 3, 4], [300, 300, 200, 80, 20])
    size = np.select([klass == 4, klass == 3], [rng.integers(100, 500, n), rng.integers(200, 1500, n)],
                     rng.integers(5_000, 400_000, n)).astype(float)
    base = rng.uniform(0.05, 0.5, n)
    w = np.ones(n)
    return base, w, size, klass


@pytest.mark.parametrize("multi", [False, True])
def test_balanced_inclusion_meets_floors_within_supply(multi):
    from cascade.validator.lane_d_public import balanced_inclusion, class_floors

    base, w, size, klass = _inputs()
    v, vf, n, f = 50_000, 2_000, 120.0, 0.05
    most = np.where(np.arange(len(w)) % 3 == 0, 3.0, 1.0) if multi else w
    ceiling = np.minimum(most, size / v)
    pi, lam, floors = balanced_inclusion(base, ceiling, size, most, klass, n, floor_share=f,
                                         floor_min_values=vf)
    assert math.isclose(float(pi.sum()), n, rel_tol=1e-9)
    want = class_floors(klass, most, size, n, floor_share=f, floor_min_values=vf)
    assert set(floors) >= {3, 4}                       # the tiny classes are under without a floor
    for c, fc in want.items():
        got = float(pi[klass == c].sum())
        assert got >= fc * (1 - 1e-9), (c, got, fc)
        if c in floors:
            assert math.isclose(got, fc, rel_tol=1e-9)
            # never denser than one window per Vf stored values, never above w
            assert np.all(pi[klass == c] <= size[klass == c] / vf + 1e-12)
    # the 4th class's floor is its supply (f * n is more than it can hold at Vf)
    assert math.isclose(want[4], float(np.minimum(most, size / vf)[klass == 4].sum()))
    # unfloored classes keep the storage cap
    free = ~np.isin(klass, list(floors))
    assert np.all(pi[free] <= ceiling[free] + 1e-12)
    assert np.all(pi <= most + 1e-12)
    # relabelling the classes changes nothing (floored together, order-free)
    perm = np.array([4, 2, 0, 3, 1])
    pi2, _l, fl2 = balanced_inclusion(base, ceiling, size, most, perm[klass], n, floor_share=f,
                                      floor_min_values=vf)
    assert np.allclose(pi, pi2, rtol=0, atol=1e-12)
    assert {int(perm[c]) for c in floors} == set(fl2)


def _synthetic_rows() -> list[dict]:
    """An hourly bulk, a daily cell and two small cells (weekly, monthly) the
    storage draw alone almost never reaches."""
    rows = []
    spec = [("hourly", "H", 200, 6_000, 1), ("daily", "D", 120, 2_000, 1),
            ("weekly", "W", 25, 300, 1), ("monthly", "M", 15, 220, 1),
            ("long", "H", 20, 60_000, 2)]
    for fam, freq, n, length, ch in spec:
        for i in range(n):
            o = len(rows)
            rows.append({"ordinal": o, "series_id": f"{fam}#{i}", "dataset": fam, "family": fam,
                         "freq": freq, "length": length + 3 * i, "n_channels": ch})
    return rows


def _draw(monkeypatch, rows, source, block_hash, v, n_windows=80, **kn):
    import cascade.validator.lane_d_public as lp

    monkeypatch.setattr(lp, "iter_index", lambda _d: iter(rows))
    monkeypatch.setattr(lp, "load_manifest", lambda d: {"source": source, "index_sha256": "a" * 64,
                                                        "files_sha256": "b" * 64})
    return lp.draw_public("idx", source=source, boundary_block_hash=block_hash, horizon=64,
                          n_windows=n_windows, bands=BANDS, max_horizon=2048,
                          min_values_per_window=v, **kn)


def test_knobs_off_is_the_storage_draw_byte_for_byte(monkeypatch):
    rows = _synthetic_rows()
    a = _draw(monkeypatch, rows, "gift_eval_pretrain", HASH_A, 20_000)
    b = _draw(monkeypatch, rows, "gift_eval_pretrain", HASH_A, 20_000, freq_floor=0.0,
              floor_min_values=0)
    assert a == b and a["storage"]["rule"] == "storage_cap/1"
    assert set(a["storage"]) == {"rule", "min_values_per_window", "target", "drawn", "capped",
                                 "lambda"}


def test_balanced_draw_needs_the_storage_draw(monkeypatch):
    with pytest.raises(ValueError, match="min_values_per_window"):
        _draw(monkeypatch, _synthetic_rows(), "gift_eval_pretrain", HASH_A, 0, freq_floor=0.05,
              floor_min_values=400)
    with pytest.raises(ValueError, match="floor_min_values"):
        _draw(monkeypatch, _synthetic_rows(), "gift_eval_pretrain", HASH_A, 20_000, freq_floor=0.05)


@pytest.mark.parametrize("source", ["gift_eval_pretrain", "rmisc"])
def test_floors_hold_over_many_settlements(monkeypatch, source):
    from cascade.validator.lane_d_public import FREQ_CLASSES, freq_class_id

    rows = _synthetic_rows()
    v, n_draws, n_windows = 20_000, 150, 80
    cls_tot = {c: 0 for c in FREQ_CLASSES}
    off_tot = {c: 0 for c in FREQ_CLASSES}
    for j in range(n_draws):
        bh = "0x" + hashlib.sha256(f"balance {j}".encode()).hexdigest()
        d = _draw(monkeypatch, rows, source, bh, v, n_windows=n_windows, **KNOBS)
        st = d["storage"]
        assert st["rule"] == "storage_balance/1"
        assert {k: st[k] for k in KNOBS} == KNOBS
        assert st["drawn"] == len(d["windows"]) == sum(d["quota"].values()) == n_windows
        assert math.isclose(sum(st["expected_by_class"].values()), n_windows, rel_tol=1e-9)
        for c, fc in st["floors"].items():
            assert st["expected_by_class"][c] == pytest.approx(fc, rel=1e-6)
        for w in d["windows"]:
            cls_tot[FREQ_CLASSES[freq_class_id(w["freq"])]] += 1
        off = _draw(monkeypatch, rows, source, bh, v, n_windows=n_windows)
        for w in off["windows"]:
            off_tot[FREQ_CLASSES[freq_class_id(w["freq"])]] += 1
    floor = KNOBS["freq_floor"] * n_windows                    # 4 windows per settlement
    for c in ("weekly", "monthly"):
        supply = sum(min(1.0, r["length"] / KNOBS["floor_min_values"])
                     for r in rows if r["freq"] == c[0].upper())
        want = min(floor, supply)
        got = cls_tot[c] / n_draws
        assert abs(got - want) <= 4 * math.sqrt(want / n_draws) + 0.05, (c, got, want)
        assert off_tot[c] / n_draws < 0.5 * want, (c, off_tot[c] / n_draws)


@pytest.mark.parametrize("source", ["gift_eval_pretrain", "rmisc"])
def test_our_audit_rederives_the_balanced_draw(monkeypatch, source):
    from cascade.audit.lane_d import public_redraw

    rows = _synthetic_rows()
    keys = ("window_id", "ordinal", "family", "freq", "cut", "h", "length", "band")
    for j, kn in enumerate(({}, KNOBS, {"freq_floor": 0.08, "floor_min_values": 150},
                            {"freq_floor": 0.01, "floor_min_values": 20_000})):
        for i in range(4):
            bh = "0x" + hashlib.sha256(f"audit {j} {i}".encode()).hexdigest()
            d = _draw(monkeypatch, rows, source, bh, 20_000, **kn)
            got = public_redraw(rows, source=source, block_hash=bh, horizon=64, n_windows=80,
                                bands=BANDS, max_horizon=2048, min_values_per_window=20_000, **kn)
            assert got["capacity"] == d["capacity"]
            assert got["quota"] == d["quota"]
            assert got["windows"] == [{k: w[k] for k in keys} for w in d["windows"]]


def test_audit_reads_the_logged_knobs_and_the_config():
    from cascade.audit.lane_d import _public_balance_rule, _public_draw_rule
    from cascade.shared.config.lane_d import parse_lane_d

    on = parse_lane_d({"public_min_values_per_window": 400_000, "public_freq_floor": 0.01,
                       "public_floor_min_values": 10_000})
    plain = parse_lane_d({"public_min_values_per_window": 400_000})
    rec = {"schema": "lane-d-public-draw/1", "rule": "storage_balance/1",
           "min_values_per_window": 400_000, "sources": {}, "freq_floor": 0.01,
           "floor_min_values": 10_000}
    rep = {"extensions": {"public_draw": rec}}
    assert _public_draw_rule(rep, on) == (400_000, None)
    assert _public_balance_rule(rep, on) == ({"freq_floor": 0.01, "floor_min_values": 10_000}, None)
    assert _public_balance_rule(rep, plain)[1] is not None        # logged, not configured
    storage = {"extensions": {"public_draw": {**rec, "rule": "storage_cap/1"}}}
    assert _public_balance_rule(storage, plain)[1] is None
    assert _public_balance_rule(storage, on)[1] is not None       # configured, not logged
    broken = {"extensions": {"public_draw": {**rec, "freq_floor": "x"}}}
    assert _public_balance_rule(broken, on)[1] is not None


def test_public_draws_carries_the_knobs_for_every_caller(monkeypatch):
    import cascade.validator.lane_d_public as lp
    from cascade.eval.lane_d_public_index import PUBLIC_SOURCES
    from cascade.validator.lane_d import public_draws
    from tests.accept.w_hz.helpers import band_cfg

    rows = _synthetic_rows()
    monkeypatch.setattr(lp, "iter_index", lambda d: iter(rows))
    monkeypatch.setattr(lp, "load_manifest", lambda d: {"source": str(d), "index_sha256": "a" * 64,
                                                        "files_sha256": "b" * 64})
    idx = {src: src for src in PUBLIC_SOURCES}
    on = public_draws(band_cfg(public_min_values_per_window=20_000, public_freq_floor=0.05,
                               public_floor_min_values=400), idx, HASH_A)
    rec = lp.draw_rule_record(on)
    assert rec["rule"] == "storage_balance/1" and {k: rec[k] for k in KNOBS} == KNOBS
    plain = public_draws(band_cfg(public_min_values_per_window=20_000), idx, HASH_A)
    assert lp.draw_rule_record(plain)["rule"] == "storage_cap/1"
    assert "freq_floor" not in lp.draw_rule_record(plain)


# ── the signed report and every satellite checker ───────────────────────────


def _balance_on(monkeypatch) -> None:
    import cascade.validator.lane_d_public as lp

    orig = lp.draw_public

    def draw(*a, **kw):
        kw.setdefault("min_values_per_window", V_FIXTURE)
        for k, x in KNOBS.items():
            kw.setdefault(k, x)
        return orig(*a, **kw)

    monkeypatch.setattr(lp, "draw_public", draw)


@pytest.mark.parametrize("mode", ["off", "enforce"])
def test_signed_report_keeps_its_shape_and_every_satellite_rederives_it(
        tmp_path, monkeypatch, mode):
    offs = _chain(tmp_path / "off", monkeypatch, mode)
    with monkeypatch.context() as mp:
        _balance_on(mp)
        ons = _chain(tmp_path / "on", mp, mode, public_min_values_per_window=V_FIXTURE,
                     public_freq_floor=KNOBS["freq_floor"],
                     public_floor_min_values=KNOBS["floor_min_values"])
    from cascade.validator.lane_d_report import validate_report

    for n, (r_off, r_on) in enumerate(zip(offs, ons, strict=True)):
        ws_on = {w["window_id"] for s in r_on["public"]["sources"] for w in s["windows"]}
        ws_off = {w["window_id"] for s in r_off["public"]["sources"] for w in s["windows"]}
        assert ws_on != ws_off and ws_on
        for s_on, s_off in zip(r_on["public"]["sources"], r_off["public"]["sources"], strict=True):
            assert set(s_on) == set(s_off)
            for k in ("seed", "n_windows", "horizon", "min_history", "multi_window",
                      "capacity", "index_sha256", "files_sha256", "repo", "revision"):
                assert s_on[k] == s_off[k], k
        assert set(r_on) == set(r_off)
        assert r_on["params"] == r_off["params"]
        ext = r_on["extensions"]["public_draw"]
        assert ext["rule"] == "storage_balance/1" and {k: ext[k] for k in KNOBS} == KNOBS
        assert (set(r_on["extensions"]) - {"public_draw"}) == set(r_off.get("extensions", {}))
        validate_report(r_on)
        for release in SATELLITE_RELEASES:
            got = _old_at(tmp_path / f"o{n}-{release}", r_on, release)
            ref = _old_at(tmp_path / f"r{n}-{release}", r_off, release)
            assert got["transient"] == "" and ref["transient"] == "", (release, got, ref)
            assert (got["burn"] or [None])[0] == (ref["burn"] or [None])[0], (release, got, ref)
            if n == len(offs) - 1:
                assert got["burn"] is None, (release, got)
            assert _codes(got) <= _codes(ref), (release, got, ref)
            print(f"satellite {release} mode={mode} report={n}: balanced {sorted(_codes(got))} "
                  f"burn={(got['burn'] or [None])[0]}; rule off {sorted(_codes(ref))}")
            if mode == "off":
                assert "ld_draw" not in _codes(got), (release, got)
