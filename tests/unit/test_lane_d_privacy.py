"""Unit: lane D report privacy (cascade/validator/lane_d_privacy.py) and its
``[lane_d] report_privacy_from_block`` knob (parse, release-only, never in the
judge record). No settlement, no torch."""

from __future__ import annotations

import copy
import json

import pytest

SALT = bytes.fromhex("cd" * 32)
BH = "0x" + "ab" * 32


def _report(ids=("aug|s:a:1:h64|h0.0", "aug|s:b:1:h64|h0.1", "aug|s:c:1:h64|tsmix")):
    from cascade.validator.lane_d_report import rows_sha256

    wins = [{"window_id": "s:a:1:h64", "family": "f", "freq": "H"},
            {"window_id": "s:b:1:h64", "family": "f", "freq": "H"},
            {"window_id": "s:c:1:h64", "family": "f", "freq": "H"}]
    wins += [{"window_id": i, "family": "f", "freq": "H"} for i in ids]
    wins.sort(key=lambda w: w["window_id"])
    rows = sorted(({"window_id": i, "digest": d, "crps": 1.0, "mase": 1.0}
                   for i in ids for d in ("a" * 64, "b" * 64)),
                  key=lambda r: (r["window_id"], r["digest"]))
    return {"boundary": 900, "draw": {"boundary_block_hash": BH},
            "public": {"sources": [{"source": "s", "seed": f"{BH}:lane_d_public:s",
                                    "windows": wins, "dropped": []}],
                       "rows": rows, "rows_sha256": rows_sha256(rows)},
            "extensions": {"prior_state_sha256": "0" * 64,
                           "disguise": {"schema": "lane-d-disguise/2", "mode": "enforce",
                                        "families": {"h0.0": 1, "h0.1": 1, "tsmix": 1},
                                        "per_family": 1, "id_form": "old",
                                        "real": {"window_ids": list(ids)},
                                        "rule": {"margin": 0.03}},
                           "disguise_retro": {"schema": "lane-d-disguise-retro/1", "outcome": {
                               "steps": [{"seeds": [{"public_by_family": {
                                   "h0.0": 0.1, "h1.2": 0.2, "tirex": 0.3}}]}]}},
                           "some_new_diag": {"per_copy": [1, 2]}}}


def test_privatize_redacts_and_commits():
    import hashlib

    from cascade.validator import lane_d_privacy as P
    from cascade.validator.lane_d_report import canonical_json

    rep = _report()
    src = copy.deepcopy(rep)
    out, side = P.privatize(rep, boundary=900, block_hash=BH, salt=SALT)
    assert rep == src                                          # never mutated
    text = json.dumps(out)
    assert not P._is_label("x") and "h0.0" not in text and "h1.2" not in text
    ext = out["extensions"]
    assert set(ext) == {"prior_state_sha256", "disguise", "disguise_retro", "report_privacy"}
    assert ext["disguise"]["families"] == {"tsmix": 1}
    assert ext["disguise"]["hidden"] == {"groups": 2, "per_group": 1}
    assert "real" not in ext["disguise"] and ext["disguise"]["id_form"] == P.ID_FORM
    assert ext["disguise_retro"]["outcome"]["steps"][0]["seeds"][0]["public_by_family"] == \
        {"tirex": 0.3}
    assert side["moved"]["some_new_diag"] == {"per_copy": [1, 2]}
    assert ext["report_privacy"]["sidecar_sha256"] == hashlib.sha256(
        canonical_json(side)).hexdigest()
    assert sorted(ext["report_privacy"]["moved"]) == ["disguise", "disguise_retro",
                                                      "some_new_diag"]
    ids = [w["window_id"] for w in out["public"]["sources"][0]["windows"]]
    assert ids == sorted(ids) and "aug|s:c:1:h64|tsmix" in ids
    hid = [i for i in ids if i.startswith("aug|") and P.OPAQUE_RE.match(i.rsplit("|", 1)[1])]
    assert len(hid) == 2 and {i.split("|")[1] for i in hid} == {"s:a:1:h64", "s:b:1:h64"}
    assert side["moved"]["disguise"]["real"]["window_ids"][:2] == \
        sorted(hid, key=lambda i: i.split("|")[1])
    # deterministic (a recovery re-signs the same body)
    assert P.privatize(rep, boundary=900, block_hash=BH, salt=SALT) == (out, side)


def test_tokens_are_per_settlement_and_per_copy():
    from cascade.validator.lane_d_privacy import privatize

    a, _ = privatize(_report(), boundary=900, block_hash=BH, salt=SALT)
    b, _ = privatize(_report(), boundary=1800, block_hash="0x" + "cd" * 32, salt=SALT)
    ta = {w["window_id"] for w in a["public"]["sources"][0]["windows"]}
    tb = {w["window_id"] for w in b["public"]["sources"][0]["windows"]}
    assert {i for i in ta & tb if i.startswith("aug|")} == {"aug|s:c:1:h64|tsmix"}


def test_a_reordering_rename_is_refused(monkeypatch):
    from cascade.validator import lane_d_privacy as P

    # two hidden copies of ONE parent (never in a signed half): a token order
    # other than the labels' would reorder the rows, so it is refused
    rep = _report(ids=("aug|s:a:1:h64|h0.0", "aug|s:a:1:h64|h1.0"))
    seq = iter(["hx" + "f" * 16, "hx" + "0" * 16])
    monkeypatch.setattr(P, "opaque_token", lambda *a, **k: next(seq))
    with pytest.raises(P.PrivacyError):
        P.privatize(rep, boundary=900, block_hash=BH, salt=SALT)


def test_hidden_copies_need_the_salt_and_the_block_hash(monkeypatch):
    from cascade.validator import lane_d_privacy as P

    monkeypatch.delenv("CASCADE_AUG_SALT", raising=False)
    with pytest.raises(P.PrivacyError):
        P.privatize(_report(), boundary=900, block_hash=BH)
    with pytest.raises(P.PrivacyError):
        P.privatize(_report(), boundary=900, block_hash=None, salt=SALT)
    # no hidden copy: no salt needed
    out, _ = P.privatize(_report(ids=("aug|s:c:1:h64|tsmix",)), boundary=900, block_hash=None)
    assert "report_privacy" in out["extensions"]


def test_verify_checks_commitment_ids_and_tokens(tmp_path):
    from cascade.validator import lane_d_privacy as P

    rep = _report()
    del rep["extensions"]["disguise"]["real"]       # the encoding check: acceptance tests
    out, side = P.privatize(rep, boundary=900, block_hash=BH, salt=SALT)
    raw = P.sidecar_bytes(side)
    assert P.verify(out, raw, salt=SALT) == []
    assert P.verify(out, raw + b" ")                       # commitment
    assert P.verify(out, raw, salt=bytes.fromhex("ef" * 32))
    path = P.save_sidecar(tmp_path / "lane_d_state.json", 900, side)
    assert oct(path.stat().st_mode & 0o777) == "0o600"
    assert oct(path.parent.stat().st_mode & 0o777) == "0o700"
    assert P.save_sidecar(tmp_path / "lane_d_state.json", 900, side) == path   # identical
    with pytest.raises(P.PrivacyError):
        P.save_sidecar(tmp_path / "lane_d_state.json", 900, {**side, "boundary": 1})


def test_active_only_from_the_boundary():
    from types import SimpleNamespace as NS

    from cascade.validator.lane_d_privacy import privacy_active

    assert not privacy_active(NS(report_privacy_from_block=0), 10**9)
    assert not privacy_active(NS(report_privacy_from_block=900), 899)
    assert privacy_active(NS(report_privacy_from_block=900), 900)


def test_the_knob_parses_is_release_only_and_never_reaches_the_judge():
    from cascade.shared.config.lane_d import LaneDConfig, parse_lane_d
    from cascade.shared.netconfig_bounds import RELEASE_ONLY_KEYS
    from cascade.validator.lane_d import lane_d_config_from_record, lane_d_config_record

    assert LaneDConfig().report_privacy_from_block == 0
    from tests.accept.w_hz.helpers import BAND_RAW, ERA, LIVE_ONLY

    raw = {**BAND_RAW, **LIVE_ONLY}
    cfg = parse_lane_d({**raw, "report_privacy_from_block": 9_850_000},
                       era_blocks_at=lambda _b: ERA)
    assert cfg.report_privacy_from_block == 9_850_000
    with pytest.raises(ValueError):
        parse_lane_d({**raw, "report_privacy_from_block": -1}, era_blocks_at=lambda _b: ERA)
    assert ("lane_d", "report_privacy_from_block") in RELEASE_ONLY_KEYS
    rec = lane_d_config_record(cfg)
    assert "report_privacy_from_block" not in rec
    back = lane_d_config_from_record(rec)
    assert back.report_privacy_from_block == 0
