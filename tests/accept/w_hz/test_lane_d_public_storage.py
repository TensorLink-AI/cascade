"""Lane D's storage-weighted public draw (owner 2027-01-01;
``[lane_d] public_min_values_per_window``, default 0 = off;
cascade/validator/lane_d_public.py ``_storage_picks``). Lane B's
``public_source = "lane_d_cut"`` reuses this draw.

* the knob: parsed, default 0, round-trips through the chain config loader,
  release-only (never an overlay), left out of the judge request;
* the rule: each series' expected windows ``pi = min(lam * b, w, L * C / V)``
  sum to the split quota, no series is drawn more often than once per ``V``
  of its stored values (checked empirically over many block hashes), and
  off is the draw byte for byte;
* our audit re-derives it from the index rows (its own re-statement);
* the signed report keeps its shape: every satellite checker (the frozen
  09f19baa, 890fe6d1, 0445a442) re-derives the settlement with no burn and
  no finding the same settlement does not also get with the rule off.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np
import pytest

from tests.accept.w_hz.helpers import HASH_A
from tests.accept.w_hz.test_lane_d_disguise import SATELLITE_RELEASES, _old_at, _run

V_FIXTURE = 4000          # the disguise fixture's series hold 3000-4443 points


# ── the knob ────────────────────────────────────────────────────────────────


def test_knob_parses_defaults_off_and_round_trips():
    from cascade.shared.config import load_chain_config
    from cascade.shared.config.lane_d import LaneDConfig, parse_lane_d

    assert LaneDConfig().public_min_values_per_window == 0
    assert parse_lane_d({}).public_min_values_per_window == 0
    assert parse_lane_d({"public_min_values_per_window": 300_000}
                        ).public_min_values_per_window == 300_000
    for bad in (-1, 1.5, True, "300000"):
        with pytest.raises(ValueError, match="public_min_values_per_window"):
            parse_lane_d({"public_min_values_per_window": bad})
    import tomllib
    from pathlib import Path

    from tests.accept.w_hz.helpers import REPO

    raw = tomllib.loads((Path(REPO) / "chain.toml").read_text())
    assert load_chain_config(raw=raw).lane_d.public_min_values_per_window == 0
    raw.setdefault("lane_d", {})["public_min_values_per_window"] = 300_000
    assert load_chain_config(raw=raw).lane_d.public_min_values_per_window == 300_000


def test_knob_is_release_only_and_not_in_the_judge_request():
    from cascade.shared.config.lane_d import parse_lane_d
    from cascade.shared.netconfig_bounds import RELEASE_ONLY_KEYS
    from cascade.validator.lane_d import lane_d_config_from_record, lane_d_config_record

    assert ("lane_d", "public_min_values_per_window") in RELEASE_ONLY_KEYS
    on = parse_lane_d({"public_min_values_per_window": 300_000})
    rec = lane_d_config_record(on)
    assert "public_min_values_per_window" not in rec          # an older eval host parses it
    assert rec == lane_d_config_record(parse_lane_d({}))
    assert lane_d_config_from_record(rec).public_min_values_per_window == 0


# ── the rule ────────────────────────────────────────────────────────────────


def test_storage_inclusion_solves_the_capped_split():
    from cascade.validator.lane_d_public import storage_inclusion

    rng = np.random.default_rng(3)
    base = rng.uniform(0.01, 1.0, 500)
    ceiling = rng.uniform(0.0, 0.5, 500)
    pi, lam = storage_inclusion(base, ceiling, 60.0)
    assert lam is not None and lam > 0
    assert math.isclose(float(pi.sum()), 60.0, rel_tol=1e-12)
    assert np.all(pi <= ceiling + 1e-15)
    assert np.allclose(pi, np.minimum(lam * base, ceiling))
    # every ceiling when they cannot hold the target
    pi2, lam2 = storage_inclusion(base, ceiling, 1e9)
    assert lam2 is None and np.array_equal(pi2, ceiling)


def test_systematic_hits_are_the_expected_counts():
    from cascade.validator.lane_d_public import systematic_hits

    pi = np.array([0.5, 0.25, 0.25, 1.0, 2.5, 0.5])
    keys = np.arange(6, dtype=np.uint64)[::-1].copy()
    ords = np.arange(6)
    most = np.array([1, 1, 1, 1, 3, 1])
    totals = []
    freq = np.zeros(6)
    for u in np.linspace(0.0, 0.999, 400):
        k = systematic_hits(pi, keys, ords, float(u), most)
        assert np.all(k <= most) and np.all(k >= np.floor(pi)) and np.all(k <= np.ceil(pi))
        totals.append(int(k.sum()))
        freq += k
    assert set(totals) == {5}
    assert np.allclose(freq / 400, pi, atol=0.01)


def _index(rows):
    def it(_d):
        return iter(rows)
    return it


def _synthetic_rows(source: str) -> list[dict]:
    """Three cells: a small cheap one (taken whole by the even split), a
    middling one and a few long series (multichannel)."""
    rows = []
    spec = [("cheap", 6, 400, 1), ("mid", 120, 2500, 1), ("long", 30, 40_000, 2)]
    for fam, n, length, ch in spec:
        for i in range(n):
            o = len(rows)
            rows.append({"ordinal": o, "series_id": f"{fam}#{i}", "dataset": fam,
                         "family": fam, "freq": "H", "length": length + 7 * i,
                         "n_channels": ch})
    return rows


def _cap_sum(rows, v, source, block_hash) -> float:
    """sum over the drawable series of min(w, L * C / V) at this block hash's bands."""
    from cascade.validator.lane_d_public import public_seed, series_band, series_slots

    seed = public_seed(block_hash, source)
    tot = 0.0
    for r in rows:
        got = series_band(seed, r, ("short", "medium", "long"), min_history=128, max_horizon=2048)
        if got is None:
            continue
        k = series_slots(r["length"], got[1], 128)
        if k < 1:
            continue
        w = k if source == "rmisc" else 1
        tot += min(float(w), r["length"] * r["n_channels"] / v)
    return tot


def _draw(monkeypatch, rows, source, block_hash, v, n_windows=60):
    import cascade.validator.lane_d_public as lp

    monkeypatch.setattr(lp, "iter_index", _index(rows))
    monkeypatch.setattr(lp, "load_manifest", lambda d: {"source": source,
                                                        "index_sha256": "a" * 64,
                                                        "files_sha256": "b" * 64})
    return lp.draw_public("idx", source=source, boundary_block_hash=block_hash, horizon=64,
                          n_windows=n_windows, bands=("short", "medium", "long"),
                          max_horizon=2048, min_values_per_window=v)


def test_off_is_the_even_split_byte_for_byte(monkeypatch):
    import cascade.validator.lane_d_public as lp

    rows = _synthetic_rows("gift_eval_pretrain")
    a = _draw(monkeypatch, rows, "gift_eval_pretrain", HASH_A, 0)
    b = lp.draw_public("idx", source="gift_eval_pretrain", boundary_block_hash=HASH_A,
                       horizon=64, n_windows=60, bands=("short", "medium", "long"),
                       max_horizon=2048)
    assert a == b and "storage" not in a
    assert lp.draw_rule_record([a]) is None


@pytest.mark.parametrize("source", ["gift_eval_pretrain", "rmisc"])
def test_no_series_is_drawn_more_often_than_its_storage_allows(monkeypatch, source):
    rows = _synthetic_rows(source)
    v = 20_000
    counts = {r["ordinal"]: 0 for r in rows}
    n_draws = 120
    drawn_total, caps_sum = [], []
    for j in range(n_draws):
        bh = "0x" + hashlib.sha256(f"storage {j}".encode()).hexdigest()
        d = _draw(monkeypatch, rows, source, bh, v)
        st = d["storage"]
        assert st["rule"] == "storage_cap/1" and st["min_values_per_window"] == v
        caps_sum.append(_cap_sum(rows, v, source, bh))
        assert st["drawn"] == len(d["windows"]) == sum(d["quota"].values())
        drawn_total.append(len(d["windows"]))
        for w in d["windows"]:
            counts[w["ordinal"]] += 1
        # the cheap cell the even split takes whole is now at its storage cap
        assert d["quota"].get("cheap|H", 0) <= 2
    by = {r["ordinal"]: r for r in rows}
    for o, c in counts.items():
        cap = by[o]["length"] * by[o]["n_channels"] / v
        assert c / n_draws <= cap + 4 * math.sqrt(max(cap, 1e-3) / n_draws) + 1e-9, (o, c, cap)
    # the split quota is drawn (60 per settlement) whenever the caps can hold
    # it, every cap otherwise (the expected count, within one)
    want = min(60.0, float(np.mean(caps_sum)))
    assert abs(np.mean(drawn_total) - want) <= 1, (np.mean(drawn_total), want)


@pytest.mark.parametrize("source", ["gift_eval_pretrain", "rmisc"])
def test_our_audit_rederives_the_storage_draw(monkeypatch, source):
    from cascade.audit.lane_d import public_redraw

    rows = _synthetic_rows(source)
    for j, v in enumerate((0, 20_000, 300_000)):
        bh = "0x" + hashlib.sha256(f"audit {j}".encode()).hexdigest()
        d = _draw(monkeypatch, rows, source, bh, v)
        got = public_redraw(rows, source=source, block_hash=bh, horizon=64, n_windows=60,
                            bands=("short", "medium", "long"), max_horizon=2048,
                            min_values_per_window=v)
        keys = ("window_id", "ordinal", "family", "freq", "cut", "h", "length", "band")
        assert got["capacity"] == d["capacity"]
        assert got["quota"] == d["quota"]
        assert got["windows"] == [{k: w[k] for k in keys} for w in d["windows"]]


def test_audit_reads_the_logged_rule_and_the_config():
    from cascade.audit.lane_d import _public_draw_rule
    from cascade.shared.config.lane_d import parse_lane_d

    on, off = parse_lane_d({"public_min_values_per_window": 300_000}), parse_lane_d({})
    rec = {"schema": "lane-d-public-draw/1", "rule": "storage_cap/1",
           "min_values_per_window": 300_000, "sources": {}}
    assert _public_draw_rule({"extensions": {"public_draw": rec}}, on) == (300_000, None)
    assert _public_draw_rule({}, off) == (0, None)
    assert _public_draw_rule({}, on)[1] is not None
    assert _public_draw_rule({"extensions": {"public_draw": rec}}, off)[1] is not None
    bad = {**rec, "min_values_per_window": "x"}
    assert _public_draw_rule({"extensions": {"public_draw": bad}}, on)[1] is not None


def test_public_draws_carries_the_knob_for_every_caller(monkeypatch):
    """The one function lane D's settlement, its inputs source and lane B's
    ``public_source = "lane_d_cut"`` dispatch call."""
    import cascade.validator.lane_d_public as lp
    from cascade.eval.lane_d_public_index import PUBLIC_SOURCES
    from cascade.validator.lane_d import public_draws
    from tests.accept.w_hz.helpers import band_cfg

    rows = {src: _synthetic_rows(src) for src in PUBLIC_SOURCES}
    monkeypatch.setattr(lp, "iter_index", lambda d: iter(rows[str(d)]))
    monkeypatch.setattr(lp, "load_manifest", lambda d: {"source": str(d),
                                                        "index_sha256": "a" * 64,
                                                        "files_sha256": "b" * 64})
    idx = {src: src for src in PUBLIC_SOURCES}
    on = public_draws(band_cfg(public_min_values_per_window=20_000), idx, HASH_A)
    assert [d["storage"]["min_values_per_window"] for d in on] == [20_000] * len(on)
    rec = lp.draw_rule_record(on)
    assert rec["schema"] == "lane-d-public-draw/1" and sorted(rec["sources"]) == sorted(idx)
    off = public_draws(band_cfg(), idx, HASH_A)
    assert all("storage" not in d for d in off)
    assert [d["windows"] for d in on] != [d["windows"] for d in off]


# ── the signed report and every satellite checker ───────────────────────────

OLD_VALIDATE = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
import cascade
assert cascade.__file__.startswith(sys.argv[1]), cascade.__file__
from cascade.validator.lane_d_report import validate_report
validate_report(json.loads(open(sys.argv[2]).read()))
print("ok")
"""


def _old_schema_ok(tmp, report, release: str) -> bool:
    import json
    import subprocess
    import sys
    from pathlib import Path

    from tests.accept.w_hz.helpers import old_tree

    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    tree = old_tree(tmp, release)
    path = tmp / "report.json"
    path.write_text(json.dumps(report))
    out = subprocess.run([sys.executable, "-I", "-c", OLD_VALIDATE, str(tree), str(path)],
                         capture_output=True, text=True, cwd=str(tmp))
    return out.returncode == 0 and out.stdout.strip().endswith("ok")


def _storage_on(monkeypatch, v: int) -> None:
    """The disguise fixture draws with ``lp.draw_public`` directly: give its
    calls the same rule the settlement's ``public_draws`` passes."""
    import cascade.validator.lane_d_public as lp

    orig = lp.draw_public

    def draw(*a, **kw):
        kw.setdefault("min_values_per_window", v)
        return orig(*a, **kw)

    monkeypatch.setattr(lp, "draw_public", draw)


def _codes(got: dict) -> set:
    return {c for c, _ in got["findings"]} | {c for c, _ in got["alerts"]}


def _chain(tmp, mp, mode: str, **over) -> list[dict]:
    """The settlement (under ``enforce`` the one-time retro swap, which fails
    a released checker's crown rule once by design, with or without this
    rule) and, under ``enforce``, the next settlement."""
    from tests.accept.w_hz.helpers import BOUNDARY_1, HASH_B, SETTLEMENT

    s0, _st, _e = _run(tmp, mp, mode=mode, **over)
    if mode == "off":
        return [s0.report]
    s1, _st, _e = _run(tmp, mp, mode=mode, court=("king",), boundary=BOUNDARY_1 + SETTLEMENT,
                       block_hash=HASH_B, write_state=False,
                       dis_level={"king": 1.0, "alice": 0.9}, **over)
    return [s0.report, s1.report]


@pytest.mark.parametrize("mode", ["off", "enforce"])
def test_signed_report_keeps_its_shape_and_every_satellite_rederives_it(
        tmp_path, monkeypatch, mode):
    offs = _chain(tmp_path / "off", monkeypatch, mode)
    with monkeypatch.context() as mp:
        _storage_on(mp, V_FIXTURE)
        ons = _chain(tmp_path / "on", mp, mode, public_min_values_per_window=V_FIXTURE)
    from cascade.validator.lane_d_report import validate_report

    for n, (r_off, r_on) in enumerate(zip(offs, ons, strict=True)):
        # the draw changed, and only through the drawn windows and their counts
        ws_on = {w["window_id"] for s in r_on["public"]["sources"] for w in s["windows"]}
        ws_off = {w["window_id"] for s in r_off["public"]["sources"] for w in s["windows"]}
        assert ws_on != ws_off and ws_on
        for s_on, s_off in zip(r_on["public"]["sources"], r_off["public"]["sources"],
                               strict=True):
            assert set(s_on) == set(s_off)
            for k in ("seed", "n_windows", "horizon", "min_history", "multi_window",
                      "capacity", "index_sha256", "files_sha256", "repo", "revision"):
                assert s_on[k] == s_off[k], k
        assert set(r_on) == set(r_off)
        assert r_on["params"] == r_off["params"]
        ext = r_on["extensions"]["public_draw"]
        assert ext["schema"] == "lane-d-public-draw/1"
        assert ext["min_values_per_window"] == V_FIXTURE
        assert "public_draw" not in r_off.get("extensions", {})
        assert (set(r_on["extensions"]) - {"public_draw"}) == set(r_off.get("extensions", {}))
        validate_report(r_on)
        for release in SATELLITE_RELEASES:
            got = _old_at(tmp_path / f"o{n}-{release}", r_on, release)
            ref = _old_at(tmp_path / f"r{n}-{release}", r_off, release)
            assert got["transient"] == "" and ref["transient"] == "", (release, got, ref)
            # never a burn the rule-off settlement does not also get (the
            # retro swap's one-time ld_crown is the same both ways)
            assert (got["burn"] or [None])[0] == (ref["burn"] or [None])[0], (release, got, ref)
            if n == len(offs) - 1:
                assert got["burn"] is None, (release, got)
            assert _codes(got) <= _codes(ref), (release, got, ref)
            print(f"satellite {release} mode={mode} report={n}: rule on {sorted(_codes(got))} "
                  f"burn={(got['burn'] or [None])[0]}; rule off {sorted(_codes(ref))}")
            if mode == "off":
                # the public draw and keep checks pass outright: the windows
                # are not re-derived without the index, the keep rule is the same
                assert "ld_draw" not in _codes(got), (release, got)
        if mode == "off":
            # the released report schema reads it too (the band releases)
            for release in SATELLITE_RELEASES[1:]:
                assert _old_schema_ok(tmp_path / f"s{n}-{release}-off", r_off, release), release
                assert _old_schema_ok(tmp_path / f"s{n}-{release}-on", r_on, release), release
