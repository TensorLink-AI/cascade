"""The ADAPTIVE augmentation guard (owner 2026-12-28, "Build this") and
consensus. Satellites never update: the adaptive guard is shadow-only and
box-side, so a band settlement with it in ``shadow`` (and the 12-26 guard in
shadow beside it) must sign the same report as with both ``off``, and the OLD
checker other validators run (release 09f19baa's ``lane_d_findings``) must
pass that report exactly as it passes the unguarded one.

The adaptive scores are made by the NEW code end to end: a test-only private
transform directory, the salted request (``adaptive_request``), the eval
host's copy builder (``build_adaptive_windows``) and its scorer. Numpy only."""

from __future__ import annotations

import json

import numpy as np

from tests.unit.aug_private_fixture import SALT, write_private

from .helpers import HASH_A, band_cfg, fixture_key, old_raw, old_tree, run_old_checker
from .test_w_hz_aug_guard import PUB, _parents, _public, _run, _scores, _unsigned


def _adaptive(cfg, state, draws, digests: dict[str, float]) -> dict:
    from cascade.shared.aug_registry import SALT_ENV
    from cascade.validator import lane_d_aug as A
    from cascade.validator import lane_d_aug_adaptive as X

    spec, info = X.adaptive_request(cfg, state_path=state, block_hash=HASH_A, boundary=1,
                                    king=None, contexts=[4096], env={SALT_ENV: SALT})
    assert spec is not None, info
    wins = X.build_adaptive_windows(_parents(draws), spec)
    assert wins and {w["aug_family"] for w in wins} <= {t["name"] for t in spec["transforms"]}
    lv = np.linspace(-1.0, 1.0, 9)
    replies = {}
    for dg, noise in digests.items():
        fc = {}
        for w in wins:
            last = np.atleast_2d(w["history"])[:, -1]
            q = last[:, None, None] + noise * lv[None, None, :] \
                + np.zeros((1, np.shape(w["target"])[-1], 1))
            fc[w["window_id"]] = q[0] if np.ndim(w["history"]) == 1 else q
        rows = [{**r, "aug_set": w["aug_set"]}
                for r, w in zip(A._score_rows(wins, fc), wins, strict=True)]
        replies[dg] = {"schema": A.AUG_REPLY_SCHEMA, "ok": True, "tag": X.AUGX_TAG,
                       "windows": len(rows), "rows": rows, "info": {}}
    return {"spec": spec, "replies": replies, "errors": {}, "info": info}


def test_a_shadow_adaptive_report_is_the_unguarded_one_and_the_old_checker_passes_it(
        tmp_path, monkeypatch):
    from cascade.validator import lane_d_aug_adaptive as X

    from .helpers import entry, house

    priv = write_private(tmp_path / "private")
    indexes, draws = _public(monkeypatch)
    off = _run(tmp_path / "off", band_cfg(**PUB), indexes, _scores(draws, aug=False))
    cfg = band_cfg(**PUB, aug_guard_mode="shadow", aug_windows=40, aug_min_windows=10,
                   aug_adaptive_mode="shadow", aug_private_dir=str(priv), aug_adaptive_draw=2,
                   aug_adaptive_windows=30, aug_heldback_size=2)
    state = tmp_path / "shadow" / "state.json"
    state.parent.mkdir(parents=True)
    scores = _scores(draws, aug=True)
    scores["aug_adaptive"] = _adaptive(cfg, state, draws, {entry("alice")["digest"]: 0.6,
                                                           house()["digest"]: 0.9})
    sh = _run(tmp_path / "shadow", cfg, indexes, scores)
    # nothing signed changed: the report body, the receipt, every verdict
    assert _unsigned(off.report) == _unsigned(sh.report)
    assert _unsigned(off.receipt) == _unsigned(sh.receipt)
    assert not any("aug" in k for k in sh.report)
    # the adaptive record and the pool exist beside the state
    rec = json.loads((X.record_dir(state) / f"{sh.report['boundary']}.json").read_text())
    assert rec["mode"] == "shadow" and rec["tag"] == "lane-d-augx/1" and rec["models"]
    assert (state.parent / "state_aug_pool.json").exists()
    assert SALT not in json.dumps(rec)
    # the frozen lane D checker (09f19baa) on the shadow report: as unguarded
    signer = fixture_key("signer").ss58_address
    tree = old_tree(tmp_path)
    got = {k: run_old_checker(tree, r.report, old_raw(**PUB), signer, tmp_path / k)
           for k, r in (("off", off), ("shadow", sh))}
    for k, g in got.items():
        assert g["transient"] == "" and g["burn"] is None, (k, g)
        assert {code for code, _ in g["findings"]} <= {"ld_embargo"}, (k, g)
    assert got["off"] == got["shadow"]
    assert got["shadow"]["n_rows"] == len(sh.report["rows"])
