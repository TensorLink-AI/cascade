"""Lane D extra historical public sources (owner 2027-01-02, corpus expansion
phase 2; ``[lane_d] public_extra_sources`` / ``public_extra_from_block`` /
``public_extra_share`` / caps, default OFF; cascade/eval/lane_d_public_extra.py).

* off (no list, block 0, or a boundary before the block): the draw, the keep
  rule and its record are byte for byte main's (golden hashes computed on
  main 0d5fc741 before this change), and a configured extra index is ignored;
* the knobs: parsed, default off, round-trip through the chain config loader,
  release-only (never an overlay), left out of the judge request; names must
  be licence-clear registry sources;
* allocation: the extras get floor(share x 5000), split evenly, each capped
  (2%, small sources 1%), the rest to the base sources by series;
* arming (block > 0) is refused by the loader: the frozen signed report
  schema lane-d-report/1 cannot carry a third public source (source enum, a
  40-hex revision, verdict source names), and a settlement with one in force
  fails closed at the box's own report validation (nothing signed, so no
  satellite ever sees it); the draw, keep rule and quotas run before that;
* rollback: emptying the list restores the base set at the next boundary.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from cascade.eval import lane_d_public_extra as EX

GOLDEN = {  # tests/accept/w7a/pub.index_only at block 0xab.., keep total 20 (main 0d5fc741)
    (): ("42fbf16323f3ebefc2ebaf42cb4672f260e219e11d1cf5c688819b8a0a1bd174",
         "0c7bf388cc06911a30c3b64c58d049cfa6317636a1a664971c225a0a2890e9ca",
         "04aefee7236288e84fc2ee9e8cc864e925ce787cde4e36bcb7afbd8dad6f706d"),
    ("short", "medium", "long"): (
        "4a8e1292d0b1ad2c909fca147cf459ce58c87c0f74217f593792f3044a3a1a78",
        "b1af8cea5e9fd4bcbcfcb2a8db017cb123b288fdb56f08b75ed1cf34ed0f601f",
        "04aefee7236288e84fc2ee9e8cc864e925ce787cde4e36bcb7afbd8dad6f706d"),
}
BH = "0x" + "ab" * 32
EXT = "ext_fixture"
CLEAR = {"name": "Public domain", "verdict": "clear",
         "collection": {"answer": "yes", "evidence": "fixture"},
         "commercial_eval": {"answer": "yes", "evidence": "fixture"},
         "derived": {"answer": "yes", "evidence": "fixture"},
         "redistribution": {"answer": "no", "evidence": "fixture"}}


def _canon(o) -> bytes:
    return json.dumps(o, sort_keys=True, separators=(",", ":")).encode()


def _registry_text(entries) -> str:
    out = ['schema = "lane-d-public-extra/1"']
    for name, idx_sha, files_sha, n, vals in entries:
        out += ["", "[[source]]", f'name = "{name}"', f'repo = "private:{name}"',
                f'revision = "{files_sha}"', 'layout = "f64_concat"',
                f'index_sha256 = "{idx_sha}"', f'files_sha256 = "{files_sha}"',
                f"n_series = {n}", f"total_values = {vals}", 'domains = { ds0 = "health" }',
                "", "[source.licence]", 'name = "Public domain"', 'verdict = "clear"']
        out += [f'{c} = {{ answer = "{"no" if c == "redistribution" else "yes"}", '
                f'evidence = "fixture" }}' for c in EX.LICENCE_COLUMNS]
        out += ["", "[source.contamination]",
                'chronos3 = { status = "unknown", evidence = "agency row", cutoff = "2025-01-15" }']
    return "\n".join(out) + "\n"


@pytest.fixture
def registry(tmp_path, monkeypatch):
    def put(entries):
        p = tmp_path / f"reg{len(entries)}-{hashlib.sha1(_canon(entries)).hexdigest()[:8]}.toml"
        p.write_text(_registry_text(entries))
        monkeypatch.setattr(EX, "REGISTRY_PATH", p)
        return p
    return put


# ── off is main, byte for byte ─────────────────────────────────────────────
@pytest.mark.parametrize("bands", [(), ("short", "medium", "long")])
@pytest.mark.parametrize("over", [{}, {"public_extra_sources": (EXT,), "public_extra_from_block": 0},
                                  {"public_extra_sources": (), "public_extra_from_block": 1},
                                  {"public_extra_sources": (EXT,), "public_extra_from_block": 10**9},
                                  # owner 2027-01-02: publisher balancing set, no extra in force
                                  {"public_extra_publisher_balance_from_block": 1}])
def test_off_is_main_byte_for_byte_and_ignores_a_configured_extra_index(bands, over, registry):
    from cascade.eval.lane_d_public_extra import public_plan
    from cascade.validator.lane_d import public_draws
    from cascade.validator.lane_d_public import draw_series, keep_public, keep_record
    from tests.accept.w7a.pub import index_only

    registry([(EXT, "a" * 64, "b" * 64, 5, 10**6)])
    with tempfile.TemporaryDirectory() as t:
        idx = index_only(Path(t))
        cfg = SimpleNamespace(horizon=64, horizon_bands=bands, max_horizon=2048,
                              public_min_values_per_window=0, public_extra_share=0.05, **over)
        got, fixed = public_plan(cfg, 1000, {**idx, EXT: "/nonexistent"}, total=20)
        assert fixed is None and sorted(got) == sorted(idx)
        d = public_draws(cfg, got, BH)
        wins = [{"window_id": w["window_id"]} for x in d for w in x["windows"]]
        s = draw_series(d)
        k, g = keep_public(wins, boundary_block_hash=BH, series=s, total=20, fixed=fixed)
        rec = keep_record(boundary_block_hash=BH, series=s, kept=k, total=20, fixed=fixed)
        assert (hashlib.sha256(_canon(d)).hexdigest(), hashlib.sha256(_canon([k, g])).hexdigest(),
                hashlib.sha256(_canon(rec)).hexdigest()) == GOLDEN[bands]


# ── the knobs ─────────────────────────────────────────────────────────────
def test_knobs_parse_default_off_round_trip_and_are_release_only(registry):
    from cascade.shared.config.lane_d import LaneDConfig, parse_lane_d
    from cascade.shared.netconfig_bounds import RELEASE_ONLY_KEYS
    from tests.accept.w_hz.helpers import BAND_RAW

    keys = ("public_extra_sources", "public_extra_from_block", "public_extra_share",
            "public_extra_source_cap", "public_extra_small_cap", "public_extra_small_values")
    off = parse_lane_d(dict(BAND_RAW), era_blocks_at=lambda _b: 3600)
    assert (off.public_extra_sources, off.public_extra_from_block, off.public_extra_share) == \
        ((), 0, 0.0)
    assert LaneDConfig().public_extra_source_cap == 0.02
    registry([(EXT, "a" * 64, "b" * 64, 5, 10**6)])
    listed = parse_lane_d({**BAND_RAW, "public_extra_sources": [EXT], "public_extra_share": 0.05},
                          era_blocks_at=lambda _b: 3600)
    assert (listed.public_extra_sources, listed.public_extra_from_block) == ((EXT,), 0)
    # arming is refused until the signed report can carry an extra source
    from cascade.shared.config.lane_d import EXTRA_ARMING_BLOCKED
    with pytest.raises(ValueError, match="cannot carry an extra public source"):
        parse_lane_d({**BAND_RAW, "public_extra_sources": [EXT], "public_extra_from_block": 7,
                      "public_extra_share": 0.05}, era_blocks_at=lambda _b: 3600)
    assert "lane-d-report/1" in EXTRA_ARMING_BLOCKED
    for bad in ({"public_extra_sources": ["nope"]}, {"public_extra_share": 0.31},
                {"public_extra_small_cap": 0.05, "public_extra_source_cap": 0.02},
                {"public_extra_sources": [EXT], "public_extra_from_block": 7}):
        with pytest.raises(ValueError):
            parse_lane_d({**BAND_RAW, **bad}, era_blocks_at=lambda _b: 3600)
    for k in keys:
        assert ("lane_d", k) in RELEASE_ONLY_KEYS, k
    import inspect

    from cascade.validator import lane_d as LD
    src = inspect.getsource(LD)
    for k in keys:
        assert f'"{k}"' in src, k     # listed in the judge request's box-side keys


# ── allocation ────────────────────────────────────────────────────────────
@pytest.mark.parametrize("share,values,want", [
    (0.05, {"a": 10**9, "b": 10**9, "c": 10**9}, {"a": 84, "b": 83, "c": 83}),
    (0.05, {"a": 10**9, "b": 10**5}, {"a": 100, "b": 50}),          # b small: 1% cap
    (0.30, {"a": 10**9, "b": 10**9, "c": 10**5}, {"a": 100, "b": 100, "c": 50}),   # caps bind
    (0.0, {"a": 10**9}, {"a": 0}),
])
def test_extra_quotas_are_even_and_capped(share, values, want):
    cfg = SimpleNamespace(public_extra_share=share, public_extra_source_cap=0.02,
                          public_extra_small_cap=0.01, public_extra_small_values=20_700_000)
    assert EX.extra_fixed_quotas(cfg, values, 5000) == want


def test_keep_quotas_with_fixed_sources_split_the_rest_by_series():
    from cascade.audit.lane_d import public_keep_quotas
    from cascade.validator.lane_d_public import keep_quotas

    series = {"gift_eval_pretrain": 3_356_339, "rmisc": 241_950, "x": 1000, "y": 10}
    fixed = {"x": 100, "y": 50}
    q = keep_quotas(series, 5000, fixed)
    assert q["x"] == 100 and q["y"] == 50 and sum(q.values()) == 5000
    assert {k: q[k] for k in ("gift_eval_pretrain", "rmisc")} == \
        keep_quotas({"gift_eval_pretrain": 3_356_339, "rmisc": 241_950}, 4850)
    assert public_keep_quotas(series, 5000, fixed) == q      # the audit's re-statement
    assert keep_quotas(series, 5000) == public_keep_quotas(series, 5000)


def test_in_force_gating_and_rollback(registry):
    registry([(EXT, "a" * 64, "b" * 64, 5, 10**6)])
    base = sorted(EX.sources_in_force(SimpleNamespace(), 100))
    on = SimpleNamespace(public_extra_sources=(EXT,), public_extra_from_block=100)
    assert sorted(EX.sources_in_force(on, 99)) == base
    assert sorted(EX.sources_in_force(on, 100)) == sorted(base + [EXT])
    assert sorted(EX.sources_in_force(replace_ns(on, public_extra_sources=()), 200)) == base
    assert sorted(EX.sources_in_force(replace_ns(on, public_extra_from_block=0), 200)) == base
    with pytest.raises(EX.ExtraRegistryError):
        EX.sources_in_force(replace_ns(on, public_extra_sources=("ghost",)), 200)
    with pytest.raises(ValueError, match="not"):
        EX.public_plan(on, 200, {"gift_eval_pretrain": "x", "rmisc": "y"}, total=5000)


def replace_ns(ns, **kw):
    return SimpleNamespace(**{**vars(ns), **kw})


# ── the signed report and every satellite checker ───────────────────────────
def _with_extra(monkeypatch, n_series: int = 12):
    """Wrap the disguise fixture's in-memory public half with one more
    source (``EXT``): its rows, its draw and the eval host's scores."""
    import cascade.validator.lane_d_public as lp
    import tests.accept.w_hz.test_lane_d_disguise as TD

    orig = TD._public
    rows = [{"ordinal": i, "series_id": f"{EXT}-s{i}", "dataset": f"x{i % 2}",
             "family": f"x{i % 2}", "freq": "W-MON", "length": 900 + 11 * i, "n_channels": 1}
            for i in range(n_series)]

    def wrapped(mp, block_hash, level, dis, cfg, **kw):
        out = orig(mp, block_hash, level, dis, cfg, **kw)
        it, lm = lp.iter_index, lp.load_manifest
        mp.setattr(lp, "iter_index", lambda d: iter(rows) if str(d) == EXT else it(d))
        mp.setattr(lp, "load_manifest", lambda d: {"source": EXT, "index_sha256": "a" * 64,
                                                   "files_sha256": "b" * 64}
                   if str(d) == EXT else lm(d))
        d = lp.draw_public(EXT, source=EXT, boundary_block_hash=block_hash, horizon=64,
                           bands=cfg.horizon_bands, max_horizon=cfg.max_horizon)
        base = TD._base
        for dg, lv in level.items():
            out["public_scores"]["scores"][dg][EXT] = [
                {"window_id": w["window_id"], "family": w["family"],
                 "crps": base(w["window_id"]) * lv, "mase": base(w["window_id"]) * lv}
                for w in d["windows"]]
        out["public_scores"]["dropped"][EXT] = []
        out["public_indexes"][EXT] = EXT
        return out

    monkeypatch.setattr(TD, "_public", wrapped)
    return rows


def test_an_extra_source_in_force_fails_closed_at_the_frozen_report_schema(
        tmp_path, monkeypatch, registry):
    """Why arming is refused (config guard): lane-d-report/1, which every
    released satellite validates (ld_schema = burn), has no room for a third
    public source, so the box's own report validation refuses the settlement
    (nothing is signed, nothing reaches a satellite). With the guard lifted
    in-process only, the draw, the keep rule and the quotas are all applied
    before that point."""
    import cascade.shared.config.lane_d as CL
    from cascade.validator.lane_d_report import ReportSchemaError
    from tests.accept.w_hz.helpers import BOUNDARY_1
    from tests.accept.w_hz.test_lane_d_disguise import _run

    registry([(EXT, "a" * 64, "b" * 64, 12, 9_000)])       # small: the 1% cap
    with monkeypatch.context() as mp:
        mp.setattr(CL, "_extra_activation_guard", lambda _start: None)
        _with_extra(mp)
        seen = {}
        import cascade.validator.lane_d_public as LP
        orig = LP.keep_record

        def spy(**kw):
            seen.update(kw)
            return orig(**kw)

        mp.setattr(LP, "keep_record", spy)
        with pytest.raises(ReportSchemaError, match="not in the enum"):
            _run(tmp_path / "on", mp, mode="off", public_extra_sources=(EXT,),
                 public_extra_from_block=BOUNDARY_1, public_extra_share=0.05)
    assert seen.get("fixed") == {EXT: 50} and EXT in seen["series"]


def test_a_released_config_without_extras_settles_as_before(tmp_path, monkeypatch):
    from tests.accept.w_hz.test_lane_d_disguise import _run

    a, _s, _e = _run(tmp_path / "a", monkeypatch, mode="off")
    b, _s, _e = _run(tmp_path / "b", monkeypatch, mode="off", public_extra_sources=(),
                     public_extra_from_block=0)
    assert a.report["public"] == b.report["public"]
    assert a.report["extensions"] == b.report["extensions"]


def test_lane_d_config_dataclass_carries_the_knobs():
    from cascade.shared.config.lane_d import LaneDConfig

    c = replace(LaneDConfig(), public_extra_sources=("a",), public_extra_from_block=5)
    assert c.public_extra_sources == ("a",) and c.public_extra_small_values == 20_700_000


def test_a_fixed_source_never_fills_another_sources_shortfall():
    """Owner 2027-01-02 caps are hard: when a base source is short, the spare
    windows come from the other BASE sources only; the audit agrees. And the
    base sources are displaced in proportion to their keep with the extras
    off (60 / 40 -> 48 / 32; the series split before gave RMISC 20)."""
    from cascade.audit.lane_d import public_rekeep
    from cascade.validator.lane_d_public import keep_public

    series = {"gift_eval_pretrain": 900, "rmisc": 100, "x": 50}
    wins = ([{"window_id": f"gift_eval_pretrain:g{i}"} for i in range(60)]      # short of its 72
            + [{"window_id": f"rmisc:r{i}"} for i in range(40)]
            + [{"window_id": f"x:e{i}"} for i in range(40)])
    kept, _ = keep_public(wins, boundary_block_hash=BH, series=series, total=100, fixed={"x": 20})
    by = {}
    for w in kept:
        by[w["window_id"].split(":", 1)[0]] = by.get(w["window_id"].split(":", 1)[0], 0) + 1
    assert by["x"] == 20 and by["gift_eval_pretrain"] == 48 and by["rmisc"] == 32
    alive = {s: [w["window_id"] for w in wins if w["window_id"].startswith(s + ":")] for s in series}
    assert public_rekeep(alive, block_hash=BH, series=series, total=100, fixed={"x": 20}) == \
        {w["window_id"] for w in kept}

