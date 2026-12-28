"""Lane D augmentation guard, the 2026-12-26 design (owner 2026-12-28), and
consensus. Satellites never update: the guard is shadow-only and box-side,
so a band settlement with the guard in ``shadow`` must sign the same report
as with it ``off``, and the OLD checker other validators run (release
09f19baa's ``lane_d_findings``) must pass that report exactly as it passes
the unguarded one.

The aug scores are made by the NEW code end to end. ``build_aug_windows``
makes real tsmix / tirex / mvmix copies of the settlement's drawn public
windows; a fake forecaster forecasts them and the eval host's own
``_score_rows`` scores them. Numpy only."""

from __future__ import annotations

import json

import numpy as np

from .helpers import (
    BOUNDARY_1,
    CHALLENGER_UID,
    HASH_A,
    HOUR,
    T0,
    band_cfg,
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
PUB = {"public_weight": 0.5, "window_ratio_floor": 0.5}


def _public(monkeypatch):
    """Two public sources from in-memory index rows (as test_w_hz_settle's
    ``_public_inputs``; 2-channel series in one dataset of each source so
    mvmix applies) and their draws."""
    import cascade.validator.lane_d_public as lp
    from cascade.eval.lane_d_public_index import PUBLIC_SOURCES

    rows = {src: [{"ordinal": i, "series_id": f"{src}-s{i}", "dataset": f"ds{i % 3}",
                   "family": f"fam{i % 3}", "freq": "H", "length": 3000 + 37 * i,
                   "n_channels": 2 if i % 3 == 2 else 1} for i in range(40)]
            for src in PUBLIC_SOURCES}
    monkeypatch.setattr(lp, "iter_index", lambda d: iter(rows[str(d)]))
    monkeypatch.setattr(lp, "load_manifest", lambda d: {"source": str(d),
                                                        "index_sha256": "a" * 64,
                                                        "files_sha256": "b" * 64})
    cfg = band_cfg(**PUB)
    draws = [lp.draw_public(src, source=src, boundary_block_hash=HASH_A, horizon=64,
                            bands=cfg.horizon_bands, max_horizon=cfg.max_horizon)
             for src in sorted(PUBLIC_SOURCES)]
    return {src: src for src in PUBLIC_SOURCES}, draws


def _parents(draws) -> list[dict]:
    """The kept public windows as the eval host's cut holds them (synthetic
    values; the source / family / series ids are the draw's own)."""
    out = []
    for d in draws:
        for w in d["windows"]:
            i = int(w["ordinal"])
            C = int(w["n_channels"])
            rng = np.random.default_rng(i * 7 + len(d["source"]))
            t = np.arange(400 + int(w["h"]), dtype=np.float64)
            y = 20 + 3 * np.sin(2 * np.pi * t / 24.0)[None, :] * np.arange(1, C + 1)[:, None] \
                + rng.normal(0, 0.5, (C, t.size))
            hist, tgt = (y[0, :400], y[0, 400:]) if C == 1 else (y[:, :400], y[:, 400:])
            out.append({"window_id": w["window_id"], "series_id": w["series_id"],
                        "source": d["source"], "family": w["family"], "freq": "H",
                        "seasonal_period": 24, "history": hist, "target": tgt})
    return out


def _aug_record(draws, digests: dict[str, float]) -> dict:
    """Every digest's aug reply from REAL copies: forecast = the copy's
    last history value plus ``noise[digest]`` x a fixed offset grid."""
    from cascade.validator import lane_d_aug as A

    wins = A.build_aug_windows(_parents(draws), block_hash=HASH_A, n=40,
                               families=list(A.FAMILIES), max_history=4096)
    assert len(wins) == 40 and {w["aug_family"] for w in wins} == set(A.FAMILIES)
    lv = np.linspace(-1.0, 1.0, 9)
    replies = {}
    for dg, noise in digests.items():
        fc = {}
        for w in wins:
            last = np.atleast_2d(w["history"])[:, -1]
            q = last[:, None, None] + noise * lv[None, None, :] \
                + np.zeros((1, np.shape(w["target"])[-1], 1))
            fc[w["window_id"]] = q[0] if np.ndim(w["history"]) == 1 else q
        rows = A._score_rows(wins, fc)
        assert all(r["crps"] is not None for r in rows)
        replies[dg] = {"schema": A.AUG_REPLY_SCHEMA, "ok": True, "tag": A.AUG_TAG,
                       "windows": len(rows), "rows": rows,
                       "seconds": {"build": 0.1, "forecast": 0.1},
                       "info": {"families": {}, "parents": 0}}
    return {"spec": {"schema": A.AUG_REQUEST_SCHEMA, "tag": A.AUG_TAG}, "replies": replies,
            "errors": {}}


def _scores(draws, *, aug: bool) -> dict:
    e, h = entry("alice")["digest"], house()["digest"]
    scores = {dg: {d["source"]: [{"window_id": w["window_id"], "family": w["family"],
                                  "crps": c, "mase": c} for w in d["windows"]] for d in draws}
              for dg, c in ((e, 1.0), (h, 1.3))}
    out = {"scores": scores, "dropped": {d["source"]: [] for d in draws}}
    if aug:
        out["aug"] = _aug_record(draws, {e: 0.6, h: 0.9})
    return out


def _run(tmp, cfg, indexes, scores):
    lane_d = need("cascade.validator.lane_d", "load_pool_for")
    fleet = minute_fleet(bound=BOUND, sources=4, per_source=6)
    d = write_band_pool(tmp / "pool", fleet, feeds=feeds_for(fleet))
    e, h = entry("alice"), house()
    fc = forecasts([lane_d.load_pool_for(d, cfg)], [e["digest"]], h["digest"])
    out = settle(cfg, BOUNDARY_1, d, [e], h, fc, {e["hotkey"]: CHALLENGER_UID},
                 tmp / "state.json", HASH_A, public_indexes=indexes, public_scores=scores)
    assert out.report is not None
    return out


def _unsigned(obj):
    if isinstance(obj, dict):
        return {k: _unsigned(v) for k, v in obj.items() if k != "signature"}
    if isinstance(obj, list):
        return [_unsigned(v) for v in obj]
    return json.loads(json.dumps(obj, sort_keys=True, default=str))


def test_a_shadow_guarded_report_is_the_unguarded_one_and_the_old_checker_passes_it(
        tmp_path, monkeypatch):
    from cascade.validator import lane_d_aug_guard as G

    indexes, draws = _public(monkeypatch)
    off = _run(tmp_path / "off", band_cfg(**PUB), indexes, _scores(draws, aug=False))
    sh = _run(tmp_path / "shadow", band_cfg(**PUB, aug_guard_mode="shadow", aug_windows=40,
                                            aug_min_windows=10),
              indexes, _scores(draws, aug=True))
    # nothing signed changed: the report body, the receipt, every verdict
    assert _unsigned(off.report) == _unsigned(sh.report)
    assert _unsigned(off.receipt) == _unsigned(sh.receipt)
    assert not any("aug" in k for k in sh.report)
    # the shadow record exists, keyed by the 2026-12-26 families
    rec = json.loads((G.record_dir(tmp_path / "shadow" / "state.json")
                      / f"{sh.report['boundary']}.json").read_text())
    assert rec["mode"] == "shadow" and rec["tag"] == "lane-d-aug/2"
    fams = next(iter(rec["models"].values()))["families"]
    assert set(fams) == {"all", "tsmix", "tirex", "mvmix"}
    assert all(fams[f]["n"] > 0 for f in ("tsmix", "tirex", "mvmix"))
    # the frozen lane D checker (09f19baa) on the shadow report: as unguarded
    signer = fixture_key("signer").ss58_address
    tree = old_tree(tmp_path)
    for k in ("off", "shadow"):
        (tmp_path / k).mkdir(exist_ok=True)
    got = {k: run_old_checker(tree, r.report, old_raw(**PUB), signer, tmp_path / k)
           for k, r in (("off", off), ("shadow", sh))}
    for k, g in got.items():
        assert g["transient"] == "" and g["burn"] is None, (k, g)
        assert {code for code, _ in g["findings"]} <= {"ld_embargo"}, (k, g)
    assert got["off"] == got["shadow"]
    assert got["shadow"]["n_rows"] == len(sh.report["rows"])
