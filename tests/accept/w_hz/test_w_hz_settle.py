"""W-HZ: a band settlement end to end, its report, our audit, and the OLD
checker other validators run (owner 2026-11-27 consensus constraint: only
our main validator scores lane D; every other validator follows the signed
report through the deployed release's ``lane_d_findings``). Contract:
README.md."""

from __future__ import annotations

import subprocess

import numpy as np
import pytest

from .helpers import (
    BOUNDARY_1,
    CHALLENGER_UID,
    HASH_A,
    HOUR,
    MINUTE,
    OLD_RELEASES,
    REPO,
    T0,
    band_cfg,
    band_series,
    entry,
    feeds_for,
    fixture_key,
    forecasts,
    house,
    minute_fleet,
    need,
    old_raw,
    old_tree,
    run_old_checker,
    settle,
    write_band_pool,
)

BOUND = T0 + 7 * HOUR


def _settled(tmp_path, cfg, **kw):
    return _settle_out(tmp_path, cfg, **kw).report


def _settle_out(tmp_path, cfg, **kw):
    lane_d = need("cascade.validator.lane_d", "load_pool_for")
    fleet = minute_fleet(bound=BOUND, sources=4, per_source=6)
    d = write_band_pool(tmp_path / "pool", fleet, feeds=feeds_for(fleet))
    e, h = entry("alice"), house()
    fc = forecasts([lane_d.load_pool_for(d, cfg)], [e["digest"]], h["digest"])
    out = settle(cfg, BOUNDARY_1, d, [e], h, fc, {e["hotkey"]: CHALLENGER_UID},
                 tmp_path / "state.json", HASH_A, **kw)
    assert out.report is not None
    return out


def test_a_band_report_judges_windows_at_their_band_horizons(tmp_path):
    cfg = band_cfg()
    rep = _settled(tmp_path, cfg)
    assert rep["windows"], "fixture: the cohort judged windows"
    table = rep["horizon_bands"]["table"]
    assert table["T"] == {"short": 64, "medium": 480, "long": 736}
    for w in rep["windows"]:
        assert w["h"] == table["T"][w["band"]] and w["window_id"].endswith(f":h{w['h']}")
    (c,) = rep["cohorts"]
    (v,) = rep["verdicts"]
    assert {k: x["n"] for k, x in v["cells"].items()} == _live_cells(rep, c)
    assert set(v["cells"]) == {f"live|subdaily|{b}" for b in ("short", "medium", "long")}
    assert sum(x["n"] for x in v["cells"].values()) == len(c["window_ids"])
    # the config echo is the pre-band one: no band key in params
    assert rep["params"]["horizon"] == 64 and rep["params"]["horizons"] == [64]
    assert not {"horizon_bands", "max_horizon", "band_slots", "min_cell_windows"} & set(
        rep["params"])


def _live_cells(rep, cohort) -> dict:
    """The cohort's judged windows per ``live|<class>|<band>`` cell, counted
    from the report's window rows (the fixtures are minutely: subdaily)."""
    band = {w["window_id"]: w["band"] for w in rep["windows"]}
    out: dict[str, int] = {}
    for x in cohort["window_ids"]:
        k = f"live|subdaily|{band[x]}"
        out[k] = out.get(k, 0) + 1
    return out


def _short_only(tag: str, n: int, *, sources: int = 4) -> list[dict]:
    """``n`` minutely series whose region (100 points) holds the short band
    only."""
    return [band_series(f"hz-{tag}-s{i % sources}-{i}", f"src{i % sources}", freq="min",
                        step=MINUTE, region=100, start=BOUND + HOUR + i * 7, bound=BOUND)
            for i in range(n)]


def _unequal(tmp_path, cfg, **kw):
    """A settlement whose live cells are unequal: 12 series with every band
    and 8 with the short band only (5 per source). Every candidate of a
    series ends at its newest point, so a series gives one judged window."""
    lane_d = need("cascade.validator.lane_d", "load_pool_for")
    fleet = [*minute_fleet(bound=BOUND, sources=4, per_source=3), *_short_only("sh", 8)]
    d = write_band_pool(tmp_path / "pool", fleet, feeds=feeds_for(fleet))
    e, h = entry("alice"), house()
    fc = forecasts([lane_d.load_pool_for(d, cfg)], [e["digest"]], h["digest"])
    out = settle(cfg, BOUNDARY_1, d, [e], h, fc, {e["hotkey"]: CHALLENGER_UID},
                 tmp_path / "state.json", HASH_A, **kw)
    assert out.report is not None
    return out.report, len(fleet)


def test_every_live_cell_keeps_what_it_drew(tmp_path):
    """Owner 2026-11-30: no cut to equal counts and no cell left out on the
    live half. One window per series is judged (no source is over its share,
    no embargo window), whatever its cell."""
    rep, n_series = _unequal(tmp_path, band_cfg())
    (c,), (v,) = rep["cohorts"], rep["verdicts"]
    assert len(c["window_ids"]) == n_series == 20
    cells = _live_cells(rep, c)
    assert len(set(cells.values())) > 1, "fixture: the cells are unequal"
    assert {k: x["n"] for k, x in v["cells"].items()} == cells
    assert v["halves"]["live"]["n"] == n_series
    # a pre-2026-11-30 checker reads a cohort ``cells`` as equal counts: the
    # cohort carries none (the count per cell is the verdict's)
    assert "cells" not in c and "cells_dropped" not in c


def test_the_live_gain_is_the_unweighted_mean_over_the_judged_windows(tmp_path):
    from cascade.eval.bootstrap import clamped_log_ratios, log_gain

    rep, _ = _unequal(tmp_path, band_cfg())
    (c,), (v,) = rep["cohorts"], rep["verdicts"]
    rows = {(r["window_id"], r["digest"]): r for r in rep["rows"]}
    kd, m = c["king_digest"], v["digest"]
    x = clamped_log_ratios(*[np.asarray([rows[(w, d)][k] for w in c["window_ids"]])
                             for d in (kd, m) for k in ("crps", "mase")], floor=1e-9)
    assert len(set(_live_cells(rep, c).values())) > 1, "fixture: the cells are unequal"
    assert np.isclose(v["halves"]["live"]["gain"], log_gain(float(np.mean(x))))


def test_our_audit_passes_a_band_report_clean(tmp_path):
    cfg = band_cfg()
    rep = _settled(tmp_path, cfg)
    from cascade.audit.lane_d import lane_d_findings

    f = lane_d_findings(rep, cfg, signer_hotkey=fixture_key("signer").ss58_address)
    assert f.findings == [] and not f.transient


def test_our_chain_replay_matches_a_band_settlement(tmp_path):
    from cascade.audit.lane_d_chain import MATCH, replay_chain

    cfg = band_cfg()
    out = _settle_out(tmp_path, cfg)
    assert out.receipt is not None
    (res,) = replay_chain({BOUNDARY_1: out.report}, [out.receipt], cfg,
                          signer_ss58=fixture_key("signer").ss58_address)
    assert res.mismatches == () and res.status == MATCH, res.mismatches


def _deployed_checker_blobs() -> set[str]:
    """The three deployed releases' ``cascade/audit/lane_d.py`` blobs (one
    blob: one of them stands for all; re-checked, not assumed)."""
    blobs = set()
    for rel in OLD_RELEASES:
        out = subprocess.run(["git", "-C", str(REPO), "rev-parse",
                              f"{rel}:cascade/audit/lane_d.py"],
                             capture_output=True, text=True)
        assert out.returncode == 0, f"release {rel} is not in this checkout: {out.stderr}"
        blobs.add(out.stdout.strip())
    return blobs


@pytest.mark.parametrize("public", [False, True])
def test_the_old_checker_pays_a_band_report(tmp_path, monkeypatch, public):
    """Backward compatibility: the pre-band checker (deployed release
    09f19baa) verifies a NEW band report under its own config (no band keys):
    no burn-class finding, so lane D's signed court is followed. Its only
    finding is the alert-class ``ld_embargo`` (it expects h = 64 on every
    window), which never stops pay."""
    over = {}
    extra = {}
    if public:
        over = {"public_weight": 0.5, "window_ratio_floor": 0.5}
        extra = _public_inputs(monkeypatch)
    cfg = band_cfg(**over)
    rep = _settled(tmp_path, cfg, **extra)
    assert any(w["h"] != 64 for w in rep["windows"]), "fixture: band horizons in the report"
    if public:
        assert any(w.get("band") for s in rep["public"]["sources"] for w in s["windows"])
    signer = fixture_key("signer").ss58_address
    assert len(_deployed_checker_blobs()) == 1, "the deployed lane D checkers differ"
    tree = old_tree(tmp_path)
    got = run_old_checker(tree, rep, old_raw(**over), signer, tmp_path)
    assert got["transient"] == "", got
    assert got["burn"] is None, got
    assert {code for code, _ in got["findings"]} <= {"ld_embargo"}, got
    assert got["n_rows"] == len(rep["rows"]) and got["n_cohorts"] == len(rep["cohorts"])


def _public_inputs(monkeypatch) -> dict:
    """Two public sources served from in-memory index rows (the draw reads
    the index alone) and every digest's per-window scores."""
    import cascade.validator.lane_d_public as lp
    from cascade.eval.lane_d_public_index import PUBLIC_SOURCES

    rows = {src: [{"ordinal": i, "series_id": f"{src}-s{i}", "dataset": f"ds{i % 3}",
                   "family": f"fam{i % 3}", "freq": "H", "length": 3000 + 37 * i,
                   "n_channels": 1} for i in range(40)] for src in PUBLIC_SOURCES}
    monkeypatch.setattr(lp, "iter_index", lambda d: iter(rows[str(d)]))
    monkeypatch.setattr(lp, "load_manifest", lambda d: {"source": str(d),
                                                        "index_sha256": "a" * 64,
                                                        "files_sha256": "b" * 64})
    from cascade.validator.lane_d_public import draw_public

    cfg = band_cfg(public_weight=0.5, window_ratio_floor=0.5)
    draws = [draw_public(src, source=src, boundary_block_hash=HASH_A, horizon=64,
                         bands=cfg.horizon_bands, max_horizon=cfg.max_horizon)
             for src in sorted(PUBLIC_SOURCES)]
    scores = {}
    for dg, crps in ((entry("alice")["digest"], 1.0), (house()["digest"], 1.3)):
        scores[dg] = {d["source"]: [{"window_id": w["window_id"], "family": w["family"],
                                     "crps": crps, "mase": crps} for w in d["windows"]]
                      for d in draws}
    return {"public_indexes": {src: src for src in PUBLIC_SOURCES},
            "public_scores": {"scores": scores, "dropped": {d["source"]: [] for d in draws}}}


# ── the public half's size rule (owner 2026-11-30) ──────────────────────────

KEEP_TOTAL = 20
# The checker every deployed validator release carries today (release
# d88c55db's cascade/audit/lane_d.py; unchanged on main since #981).
DEPLOYED_CHECKER = ("75310262", "b944dc276f337638d4ed3403586060e44213a0cf")


def _keep_inputs(tmp_path, monkeypatch, *, host_applies_rule: bool = False):
    """``(cfg, settle kwargs, draws)`` of a public half whose size rule cuts:
    the two W6p index-only sources (22 and 9 series) at a total of 20. The
    eval host's scores name every surviving window (a host on the release
    before the rule) or, with ``host_applies_rule``, the kept windows only."""
    import hashlib

    import cascade.validator.lane_d_public as lp

    assert hasattr(lp, "keep_public"), "the public half has no size rule (owner 2026-11-30)"
    from tests.accept.w7a.pub import index_only

    monkeypatch.setattr(lp, "PUBLIC_KEEP_TOTAL", KEEP_TOTAL)
    indexes = index_only(tmp_path / "public")
    cfg = band_cfg(public_weight=0.5, window_ratio_floor=0.5)
    draws = [lp.draw_public(indexes[src], source=src, boundary_block_hash=HASH_A, horizon=64,
                            bands=cfg.horizon_bands, max_horizon=cfg.max_horizon)
             for src in sorted(indexes)]
    ids = None
    if host_applies_rule:
        kept, _ = lp.keep_public([{"window_id": w["window_id"]} for d in draws
                                  for w in d["windows"]], boundary_block_hash=HASH_A,
                                 series=lp.draw_series(draws), total=KEEP_TOTAL)
        ids = {w["window_id"] for w in kept}

    def unit(*parts) -> float:
        h = hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()
        return int(h[:8], 16) / 2 ** 32

    scores = {}
    for dg, level in ((entry("alice")["digest"], 1.0), (house()["digest"], 1.3)):
        scores[dg] = {d["source"]: [
            {"window_id": w["window_id"], "family": w["family"],
             "crps": level * (0.5 + unit(w["window_id"])) * (1.0 + 0.1 * unit(dg, w["window_id"])),
             "mase": level * (0.5 + unit("m", w["window_id"]))}
            for w in d["windows"] if ids is None or w["window_id"] in ids] for d in draws}
    kw = {"public_indexes": indexes,
          "public_scores": {"scores": scores, "dropped": {d["source"]: [] for d in draws}}}
    return cfg, kw, draws


def test_the_public_half_judges_exactly_the_total_split_by_series(tmp_path, monkeypatch):
    cfg, kw, draws = _keep_inputs(tmp_path, monkeypatch)
    rep = _settled(tmp_path, cfg, **kw)
    srcs = {s["source"]: s for s in rep["public"]["sources"]}
    drawn = {k: len(s["windows"]) for k, s in srcs.items()}
    assert sum(drawn.values()) > KEEP_TOTAL, "fixture: the size rule cuts"
    left = [d for s in srcs.values() for d in s["dropped"]]
    assert left and {d["reason"] for d in left} == {"public_cell_balance"}, \
        "a window the size rule leaves out is a drop the deployed schema knows"
    judged = {k: drawn[k] - len(srcs[k]["dropped"]) for k in srcs}
    assert sum(judged.values()) == KEEP_TOTAL
    rec = rep["extensions"]["public_keep"]
    series = {d["source"]: d["n_series"] for d in draws}
    assert series == {"gift_eval_pretrain": 22, "rmisc": 9}
    assert rec["schema"] == "lane-d-public-keep/1" and rec["total"] == KEEP_TOTAL
    assert rec["series"] == series and rec["seed"] == f"{HASH_A}:lane_d_public:keep"
    assert rec["quota"] == {"gift_eval_pretrain": 14, "rmisc": 6}
    assert rec["kept"] == judged and rec["reason"] == "public_cell_balance"
    for k in srcs:                                   # a source short of its share is filled
        assert judged[k] == min(drawn[k], rec["quota"][k]) or sum(
            min(drawn[x], rec["quota"][x]) for x in srcs) < KEEP_TOTAL
    (v,) = rep["verdicts"]
    assert v["halves"]["public"]["n"] == KEEP_TOTAL
    pub_cells = {k: x["n"] for k, x in v["cells"].items() if k.startswith("public|")}
    assert sum(pub_cells.values()) == KEEP_TOTAL, "no equal-count cut on the public half"
    # nor on the live half: the cohort carries no equal-count cells
    (c,) = rep["cohorts"]
    assert "cells" not in c and "cells_dropped" not in c
    # the signed public block carries no field the deployed schema lacks
    assert all("n_series" not in s for s in srcs.values())


def test_a_host_that_applied_the_size_rule_gives_the_same_settlement(tmp_path, monkeypatch):
    """Two-way compatible rollout: an eval host on the release before the
    rule scores every surviving window and the box skips the ones left out;
    a host that applies the rule scores the kept windows only."""
    cfg, old_host, _ = _keep_inputs(tmp_path / "a", monkeypatch)
    _, new_host, _ = _keep_inputs(tmp_path / "b", monkeypatch, host_applies_rule=True)
    n_old = sum(len(r) for per in old_host["public_scores"]["scores"].values()
                for r in per.values())
    n_new = sum(len(r) for per in new_host["public_scores"]["scores"].values()
                for r in per.values())
    assert n_new == 2 * KEEP_TOTAL < n_old
    a = _settled(tmp_path / "a", cfg, **{**old_host, "public_indexes": new_host["public_indexes"]})
    b = _settled(tmp_path / "b", cfg, **new_host)
    assert a["public"] == b["public"] and a["verdicts"] == b["verdicts"]
    assert a["extensions"]["public_keep"] == b["extensions"]["public_keep"]


def _keep_findings(rep, cfg, indexes=None) -> list[str]:
    from cascade.audit.lane_d import lane_d_findings

    f = lane_d_findings(rep, cfg, signer_hotkey=fixture_key("signer").ss58_address,
                        public_indexes=indexes)
    return [why for code, why in f.findings if code == "ld_draw" and "public keep" in why]


def test_our_audit_rederives_the_public_judged_set(tmp_path, monkeypatch):
    import copy

    import cascade.audit.lane_d as audit

    cfg, kw, _ = _keep_inputs(tmp_path, monkeypatch)
    assert hasattr(audit, "public_rekeep"), "the audit does not re-derive the size rule"
    monkeypatch.setattr(audit, "PUBLIC_KEEP_TOTAL", KEEP_TOTAL)
    rep = _settled(tmp_path, cfg, **kw)
    f = audit.lane_d_findings(rep, cfg, signer_hotkey=fixture_key("signer").ss58_address,
                              public_indexes=kw["public_indexes"])
    assert f.findings == [] and not f.transient, f.findings

    def tampered(fn):
        from cascade.validator.lane_d_report import sign_report

        out = copy.deepcopy(rep)
        fn(out)
        return sign_report(out, fixture_key("signer"))     # only the size rule is off

    def series(r):                   # a share computed from other series counts
        r["extensions"]["public_keep"]["series"]["rmisc"] += 500

    def seed(r):
        r["extensions"]["public_keep"]["seed"] = "0x" + "11" * 32 + ":lane_d_public:keep"

    def total(r):
        r["extensions"]["public_keep"]["total"] = KEEP_TOTAL + 1

    for fn in (series, seed, total):
        assert _keep_findings(tampered(fn), cfg, kw["public_indexes"]), fn.__name__
    # the series counts are the index's (checked when the auditor holds it)
    assert _keep_findings(tampered(lambda r: r["extensions"]["public_keep"]["series"].update(
        gift_eval_pretrain=23)), cfg, kw["public_indexes"])
    # a report from before the rule records none and is not checked against it
    assert _keep_findings(tampered(lambda r: r["extensions"].pop("public_keep")), cfg) == []

    # A signer that judges another set of the same size (rows, verdicts and
    # signature all consistent with it) is named: nothing else in the report
    # is wrong, so only the re-derivation can see it.
    import cascade.validator.lane_d_public as lp

    honest = lp.keep_public

    def other_set(windows, *, boundary_block_hash, series, total):
        return honest(windows, boundary_block_hash="0x" + "b2" * 32, series=series, total=total)

    monkeypatch.setattr(lp, "keep_public", other_set)
    bent = _settled(tmp_path / "bent", cfg, **kw)
    monkeypatch.setattr(lp, "keep_public", honest)
    assert bent["public"]["sources"] != rep["public"]["sources"], "fixture: another set"
    assert bent["extensions"]["public_keep"]["kept"] == rep["extensions"]["public_keep"]["kept"]
    f = audit.lane_d_findings(bent, cfg, signer_hotkey=fixture_key("signer").ss58_address,
                              public_indexes=kw["public_indexes"])
    assert f.burn is None and [c for c, _ in f.findings] == ["ld_draw"], f.findings
    assert "public keep" in f.findings[0][1]


@pytest.mark.parametrize("release", ["pre-band", "deployed"])
def test_a_deployed_checker_pays_a_report_under_the_size_rule(tmp_path, monkeypatch, release):
    """No other validator needs an update: the checker of the pre-band
    release and the one every release carries today (blob pinned) both follow
    a report whose public half was cut by the size rule. They take the judged
    public windows as drawn minus dropped, which is the kept set."""
    cfg, kw, _ = _keep_inputs(tmp_path, monkeypatch)
    rep = _settled(tmp_path, cfg, **kw)
    assert any(d["reason"] == "public_cell_balance" for s in rep["public"]["sources"]
               for d in s["dropped"]), "fixture: the size rule cuts"
    over = {"public_weight": 0.5, "window_ratio_floor": 0.5}
    signer = fixture_key("signer").ss58_address
    if release == "pre-band":
        tree, raw, allowed = old_tree(tmp_path), old_raw(**over), {"ld_embargo"}
    else:
        rel, blob = DEPLOYED_CHECKER
        got = subprocess.run(["git", "-C", str(REPO), "rev-parse",
                              f"{rel}:cascade/audit/lane_d.py"], capture_output=True, text=True)
        assert got.returncode == 0 and got.stdout.strip() == blob, (
            f"release {rel} does not carry the deployed checker: {got.stdout} {got.stderr}")
        from .helpers import BAND_RAW, LIVE_ONLY

        tree, raw, allowed = old_tree(tmp_path, rel), {**BAND_RAW, **LIVE_ONLY, **over}, set()
    got = run_old_checker(tree, rep, raw, signer, tmp_path)
    assert got["transient"] == "", got
    assert got["burn"] is None, got
    assert {code for code, _ in got["findings"]} <= allowed, got
    assert got["n_rows"] == len(rep["rows"]) and got["n_cohorts"] == len(rep["cohorts"])


# ── the live half: no cut to equal counts ───────────────────────────────────
# (owner 2026-11-30)


@pytest.mark.parametrize("release", ["pre-band", "deployed"])
def test_a_deployed_checker_pays_a_report_with_unequal_live_cells(tmp_path, release):
    """No other validator needs an update: the pre-band checker and the one
    every release carries today (blob pinned) both follow a report whose live
    cells are unequal. The deployed one reads a cohort ``cells`` as equal
    counts, so the report carries none."""
    rep, _ = _unequal(tmp_path, band_cfg())
    (c,) = rep["cohorts"]
    assert len(set(_live_cells(rep, c).values())) > 1, "fixture: the cells are unequal"
    signer = fixture_key("signer").ss58_address
    if release == "pre-band":
        tree, raw, allowed = old_tree(tmp_path), old_raw(), {"ld_embargo"}
    else:
        rel, blob = DEPLOYED_CHECKER
        got = subprocess.run(["git", "-C", str(REPO), "rev-parse",
                              f"{rel}:cascade/audit/lane_d.py"], capture_output=True, text=True)
        assert got.returncode == 0 and got.stdout.strip() == blob, (
            f"release {rel} does not carry the deployed checker: {got.stdout} {got.stderr}")
        from .helpers import BAND_RAW, LIVE_ONLY

        tree, raw, allowed = old_tree(tmp_path, rel), {**BAND_RAW, **LIVE_ONLY}, set()
    got = run_old_checker(tree, rep, raw, signer, tmp_path)
    assert got["transient"] == "", got
    assert got["burn"] is None, got
    assert {code for code, _ in got["findings"]} <= allowed, got
    assert got["n_rows"] == len(rep["rows"]) and got["n_cohorts"] == len(rep["cohorts"])


def test_our_audit_binds_a_cohorts_cells_to_its_judged_windows(tmp_path):
    """Our audit passes a report with unequal live cells, and a cohort
    ``cells`` (a report signed before 2026-11-30 carries one) must be the
    judged windows per cell, equal or not."""
    import copy

    from cascade.audit.lane_d import lane_d_findings
    from cascade.validator.lane_d_report import sign_report

    cfg = band_cfg()
    rep, _ = _unequal(tmp_path, cfg)
    signer = fixture_key("signer")
    f = lane_d_findings(rep, cfg, signer_hotkey=signer.ss58_address)
    assert f.findings == [] and not f.transient, f.findings
    (c,) = rep["cohorts"]
    counts = {k.removeprefix("live|"): n for k, n in _live_cells(rep, c).items()}

    def with_cells(cells):
        out = copy.deepcopy(rep)
        out["cohorts"][0]["cells"] = cells
        return lane_d_findings(sign_report(out, signer), cfg, signer_hotkey=signer.ss58_address)

    assert with_cells(counts).findings == []
    low = min(counts.values())
    f = with_cells({k: low for k in counts})          # the retired equal-count claim
    assert [code for code, _ in f.findings] == ["ld_draw"], f.findings
    assert "cells" in f.findings[0][1]


# ── the live half like lane A: windows over every series, with a guaranteed
#    unseen share (owner 2026-11-30) ─────────────────────────────────────────


def _seen_fleet(n: int, *, sources: int = 4) -> list[dict]:
    """``n`` minutely series (every band) whose whole region is OLDER than
    the entry: the forward rule turns every window of theirs away."""
    return [band_series(f"hz-old-s{i % sources}-{i}", f"src{i % sources}", freq="min",
                        step=MINUTE, region=736, start=T0 - 3 * 24 * HOUR + i * 7, bound=BOUND)
            for i in range(n)]


def _mixed(tmp_path, cfg, *, unseen_per_source=6, n_seen=40, state="state.json"):
    lane_d = need("cascade.validator.lane_d", "load_pool_for")
    new = minute_fleet(bound=BOUND, sources=4, per_source=unseen_per_source)
    fleet = [*new, *_seen_fleet(n_seen)]
    d = write_band_pool(tmp_path / "pool", fleet, feeds=feeds_for(fleet))
    e, h = entry("alice"), house()
    fc = forecasts([lane_d.load_pool_for(d, cfg)], [e["digest"]], h["digest"])
    out = settle(cfg, BOUNDARY_1, d, [e], h, fc, {e["hotkey"]: CHALLENGER_UID},
                 tmp_path / state, HASH_A)
    assert out.report is not None
    return out, {s["rec"]["series_id"] for s in new}


def _sid(w: dict) -> str:
    return w["window_id"].split(":")[0]


def _seen_ids(rep: dict, cfg) -> set[str]:
    """The judged windows the report's signed clocks call seen."""
    from cascade.shared.lane_d_horizons import signed_seen_ids

    return {wid for _, wid in signed_seen_ids(rep, cfg)}


def test_the_live_half_fills_to_the_budget_with_a_guaranteed_unseen_share(tmp_path):
    """Owner 2026-11-30: like lane A the live half judges windows drawn over
    every series of the pool, in the short / medium / long mix, and at least
    ``min_unseen_window_share`` of them are unseen (newer than the entry).
    Here 24 series are newer than the entry and 40 are older: all 24 are
    judged, and seen windows fill the settlement's budget (60)."""
    cfg = band_cfg(min_unseen_window_share=0.2)
    out, new = _mixed(tmp_path, cfg)
    rep = out.report
    (c,), (v,) = rep["cohorts"], rep["verdicts"]
    by_id = {w["window_id"]: w for w in rep["windows"]}
    judged = [by_id[x] for x in c["window_ids"]]
    sids = _seen_ids(rep, cfg)
    seen = [w for w in judged if w["window_id"] in sids]
    unseen = [w for w in judged if w["window_id"] not in sids]
    assert len(judged) == 60 and len(seen) == 36 and len(unseen) == 24
    assert {_sid(w) for w in unseen} == new
    assert not {_sid(w) for w in seen} & new
    assert len({_sid(w) for w in judged}) == 60, "one judged window per series"
    assert {w["band"] for w in seen} == {"short", "medium", "long"}
    assert all(w["embargo_window"] is False for w in seen)
    assert len(unseen) >= 0.2 * len(judged)
    # the released report format: no new label, key or count. A seen window
    # is signed as not an embargo window and counted with the fresh ones.
    assert {w["rule"] for w in judged} <= {"embargo", "embargo0"}
    assert c["fresh_windows"] == 60 and c["embargo_windows"] == 0
    assert v["halves"]["live"]["n"] == 60
    assert "min_unseen_window_share" not in rep["params"]
    # every judged window has a row for the entry and the king
    rows = {(r["window_id"], r["digest"]) for r in rep["rows"]}
    assert {(w["window_id"], d) for w in judged for d in (c["king_digest"], v["digest"])} <= rows


def test_few_unseen_windows_bound_the_seen_fill(tmp_path):
    """At a share of 0.5, 12 unseen windows carry at most 12 seen ones: the fill never
    takes the unseen share under its floor."""
    cfg = band_cfg(min_unseen_window_share=0.5)
    out, new = _mixed(tmp_path, cfg, unseen_per_source=3)
    (c,) = out.report["cohorts"]
    by_id = {w["window_id"]: w for w in out.report["windows"]}
    judged = [by_id[x] for x in c["window_ids"]]
    sids = _seen_ids(out.report, cfg)
    assert sum(1 for w in judged if w["window_id"] not in sids) == 12
    assert sum(1 for w in judged if w["window_id"] in sids) == 12


def test_a_report_with_seen_windows_passes_our_checkers(tmp_path):
    import copy

    from cascade.audit.lane_d import lane_d_findings
    from cascade.audit.lane_d_chain import MATCH, replay_chain
    from cascade.validator.lane_d_report import sign_report

    cfg = band_cfg(min_unseen_window_share=0.2)
    out, _ = _mixed(tmp_path, cfg)
    signer = fixture_key("signer")
    f = lane_d_findings(out.report, cfg, signer_hotkey=signer.ss58_address)
    assert f.findings == [] and not f.transient, f.findings
    assert out.receipt is not None
    (res,) = replay_chain({BOUNDARY_1: out.report}, [out.receipt], cfg,
                          signer_ss58=signer.ss58_address)
    assert res.mismatches == () and res.status == MATCH, res.mismatches
    # a report judged under the unseen share is refused: the same report
    # against a config asking a larger share
    f = lane_d_findings(out.report, band_cfg(min_unseen_window_share=0.6),
                        signer_hotkey=signer.ss58_address)
    assert any("unseen_share_short" in why for _, why in f.findings), f.findings
    (res,) = replay_chain({BOUNDARY_1: out.report}, [out.receipt],
                          band_cfg(min_unseen_window_share=0.6),
                          signer_ss58=signer.ss58_address)
    assert res.mismatches, "a report under the unseen share passed the chain check"
    # a seen window signed as an embargo window is refused
    bad = copy.deepcopy(out.report)
    wid = sorted(_seen_ids(bad, cfg))[0]
    next(w for w in bad["windows"] if w["window_id"] == wid)["embargo_window"] = True
    f = lane_d_findings(sign_report(bad, signer), cfg, signer_hotkey=signer.ss58_address)
    assert f.findings, "a seen window signed as an embargo window passed the audit"
    # and a checker whose config has no seen rule refuses a seen window
    f = lane_d_findings(out.report, band_cfg(), signer_hotkey=signer.ss58_address)
    assert f.findings, "a seen window passed a checker that judges unseen windows only"


def _old_checker(tmp_path, rep, release):
    signer = fixture_key("signer").ss58_address
    if release == "pre-band":
        tree, raw = old_tree(tmp_path), old_raw()
    else:
        rel, blob = DEPLOYED_CHECKER
        got = subprocess.run(["git", "-C", str(REPO), "rev-parse",
                              f"{rel}:cascade/audit/lane_d.py"], capture_output=True, text=True)
        assert got.returncode == 0 and got.stdout.strip() == blob, (
            f"release {rel} does not carry the deployed checker: {got.stdout} {got.stderr}")
        from .helpers import BAND_RAW, LIVE_ONLY

        tree, raw = old_tree(tmp_path, rel), {**BAND_RAW, **LIVE_ONLY}
    return run_old_checker(tree, rep, raw, signer, tmp_path)


@pytest.mark.parametrize("release", ["pre-band", "deployed"])
def test_a_deployed_checker_burns_a_report_with_seen_windows(tmp_path, release):
    """Why ``min_unseen_window_share`` stays 1 (owner 2026-11-30, option 1):
    the released checker re-checks every cohort window against its signed
    clocks (``_cohort_problems``: forward-only at max(T) under its embargo)
    and BURNS the lane D share (``ld_cohort``) on a seen window. Seen windows
    therefore need every validator on a release that knows them; until then
    the live half judges unseen windows only."""
    cfg = band_cfg(min_unseen_window_share=0.2)
    out, _ = _mixed(tmp_path, cfg)
    assert len(_seen_ids(out.report, cfg)) == 36, "fixture: seen windows are judged"
    got = _old_checker(tmp_path, out.report, release)
    assert got["transient"] == "", got
    assert got["burn"] is not None and got["burn"][0] == "ld_cohort", got


@pytest.mark.parametrize("release", ["pre-band", "deployed"])
def test_a_deployed_checker_pays_the_shipped_unseen_only_report(tmp_path, release):
    """The shipped rule (``min_unseen_window_share`` absent = 1) on the same
    pool with seen candidates: no seen window is judged and the released
    checkers do not burn (owner 2026-11-30: no other validator updates)."""
    cfg = band_cfg()
    assert getattr(cfg, "min_unseen_window_share", None) == 1.0
    out, _ = _mixed(tmp_path, cfg)
    rep = out.report
    assert _seen_ids(rep, band_cfg(min_unseen_window_share=0.2)) == set()
    got = _old_checker(tmp_path, rep, release)
    assert got["transient"] == "", got
    assert got["burn"] is None, got
    assert got["n_rows"] == len(rep["rows"]) and got["n_cohorts"] == len(rep["cohorts"])


def test_the_shipped_files_keep_seen_windows_off():
    """No shipped config turns seen windows on (they burn on released
    satellites, see above)."""
    import tomllib

    from cascade.shared.config.lane_d import parse_lane_d

    from .helpers import ERA

    for name in ("chain.toml", "chain.testnet.toml"):
        ld = tomllib.loads((REPO / name).read_text())["lane_d"]
        cfg = parse_lane_d(ld, era_blocks_at=lambda _b: ERA)
        assert getattr(cfg, "min_unseen_window_share", None) == 1.0, (
            f"{name}: the parsed shipped [lane_d] does not keep seen windows off")


def test_without_the_unseen_share_the_same_pool_judges_unseen_windows_only(tmp_path):
    """``min_unseen_window_share = 1`` (the default): the settlement as it
    was, with no new report field."""
    out, new = _mixed(tmp_path, band_cfg())
    rep = out.report
    (c,) = rep["cohorts"]
    by_id = {w["window_id"]: w for w in rep["windows"]}
    assert {_sid(by_id[x]) for x in c["window_ids"]} == new
    assert _seen_ids(rep, band_cfg(min_unseen_window_share=0.2)) == set()
    assert "min_unseen_window_share" not in rep["params"]


def test_the_eval_host_forecasts_the_seen_candidates(tmp_path):
    """The eval host's window list (``pinned_windows``) holds the seen
    candidates of the newest snapshot, one per series, so the settlement has
    their forecasts."""
    inputs = need("cascade.validator.lane_d_inputs", "pinned_windows")
    fwd = need("cascade.validator.lane_d_forward", "seen_pick_ids")
    lane_d = need("cascade.validator.lane_d", "load_pool_for")
    cfg = band_cfg(min_unseen_window_share=0.2)
    new = minute_fleet(bound=BOUND, sources=4, per_source=6)
    old = _seen_fleet(40)
    fleet = [*new, *old]
    d = write_band_pool(tmp_path / "pool", fleet, feeds=feeds_for(fleet))
    pool = lane_d.load_pool_for(d, cfg)
    picked = fwd.seen_pick_ids(pool)
    by_series: dict[str, int] = {}
    for w in pool["windows"]:
        if w["window_id"] in picked:
            by_series[w["series_id"]] = by_series.get(w["series_id"], 0) + 1
    assert set(by_series.values()) == {1} and len(by_series) == len(fleet)
    assert fwd.seen_pick_ids(pool) == picked, "the pick is not a function of the pool"
    # among: the pick is made over the given ids only, so a series whose
    # first-ranked band is unseen still gives a seen window from another band.
    rest = {w["window_id"] for w in pool["windows"]} - picked
    second = fwd.seen_pick_ids(pool, rest)
    assert second <= rest and second
    assert len({w["series_id"] for w in pool["windows"] if w["window_id"] in second}) == len(second)
    assert fwd.seen_pick_ids(pool, set()) == set()
    new_ids = {s["rec"]["series_id"] for s in new}
    unseen = {w["window_id"] for w in pool["windows"] if w["series_id"] in new_ids}
    seen = {w["window_id"] for w in pool["windows"]
            if w["series_id"] not in new_ids and w["window_id"] in picked}
    assert len(unseen) == 72 and len(seen) == 40
    wins, _ = inputs.pinned_windows([pool], cfg, 1, None, bound_lo=float(BOUND))
    assert {w["window_id"] for w in wins} == unseen | seen
    wins, _ = inputs.pinned_windows([pool], band_cfg(), 1, None, bound_lo=float(BOUND))
    assert {w["window_id"] for w in wins} == unseen, "the default rule forecasts a seen window"
