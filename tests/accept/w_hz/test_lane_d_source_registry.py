"""Lane D source-registry migration (owner 2027-01-02; activation DISABLED):
the dual-read checker, lane-d-report/2 behind ``[lane_d]
report_registry_from_block`` (default 0, refused by the loader unless
explicitly acknowledged), the content-addressed registry and the commitment
check, on the w_hz band settlement with the gate mocked, against every
released satellite checker (09f19baa, 890fe6d1, 0445a442) and the new one.

* knob off: every report is lane-d-report/1 byte for byte (golden body
  digests computed on main a44dbd01 BEFORE this change), also with the
  registry ref / sha256 configured (inert data keys);
* the released checkers on those reports: no burn, nothing beyond the
  fixture's usual ``ld_embargo`` note (unchanged);
* the new checker on /1: the same verdicts, and it never reads the store;
* the new checker on /2 (base sources; base + an extra source): ordinary
  verdicts, a crown, a blocked crown, malformed reports burning with the
  right codes (the /1 codes for the /1 faults; ``ld_params`` for a
  commitment that is not the config's; ``ld_registry`` for a report off its
  registry), tampered registry bytes or sha (never paid: transient or burn),
  and an independent replay in a fresh process;
* the released checkers on /2: ``ld_schema`` burn (the documented cost of
  arming early), and they are never shown /2 while the knob is off.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

import tests.accept.w_hz.test_lane_d_disguise as TD
from tests.accept.w_hz.helpers import (
    BAND_RAW,
    BOUNDARY_1,
    LIVE_ONLY,
    REPO,
    band_cfg,
    entry,
    fixture_key,
    run_old_checker,
)

RELEASES = ("09f19baa", "890fe6d1", "0445a442")
# main a44dbd01, before this change (the unsigned body's canonical sha256)
GOLDEN = {"pass": "a1e354cbca2e1d2469646b9dee4017c174d8ca589d151fc6658324d54affb0bd",
          "regression": "b089947f3af84fdc9c613da88c2183b46210542fd87cc051b61c259f457096fc"}
SCHEMA_1_SHA = "833c2b0fcf72be678347e7cca44fad9c29ce2e3f9a38973ea8ae6f8b1b12c1a5"
EXT = "ext_fixture"
REF = "tensorlink-fixture/lane-d-registry@" + "c" * 40
FIX_VALUES = 40 * 3000 + 37 * sum(range(40))         # TD._public's rows (length x 1 channel)


# ── fixtures ───────────────────────────────────────────────────────────────
def _alice():
    return entry("alice")["digest"]


def _better_public(mp, factor=0.8):
    """alice beats KING_D on the public half too (so she can clear)."""
    orig = TD._public

    def wrapped(m, block_hash, level, dis, cfg, **kw):
        lv = dict(level)
        lv[_alice()] = lv.get(_alice(), 1.0) * factor
        return orig(m, block_hash, lv, dis, cfg, **kw)

    mp.setattr(TD, "_public", wrapped)


def _gate(mp, outcome):
    import cascade.validator.lane_d as L

    if outcome == "pass":
        res = {"outcome": "pass", "session": "s1", "blocked_by": [],
               "lcb": {r: {"crps": 0.02, "mase": 0.02} for r in ("king_d", "house")}}
    else:
        res = {"outcome": "gate_regression", "session": "s1", "blocked_by": ["king_d"],
               "lcb": {"king_d": {"crps": -0.2, "mase": -0.2},
                       "house": {"crps": 0.02, "mase": 0.02}}}
    mp.setattr(L, "paired_gate", lambda *a, **k: dict(res))
    mp.setattr(L, "sweep_record_text", lambda rec: json.dumps(rec, sort_keys=True))


def _doc(extra: bool = False) -> dict:
    from cascade.eval.lane_d_public_index import PUBLIC_SOURCES

    srcs = []
    for n in sorted(PUBLIC_SOURCES):
        sp = PUBLIC_SOURCES[n]
        srcs.append({"name": n, "provenance": {"kind": "hf", "repo": sp.repo,
                                               "revision": sp.revision,
                                               "publication": f"hf://datasets/{sp.repo}@"
                                                              f"{sp.revision}"},
                     "index_sha256": "a" * 64, "files_sha256": "b" * 64, "n_series": 40,
                     "total_values": FIX_VALUES,
                     "licence": {"class": "per_item" if n == "rmisc" else "redistributable",
                                 "name": sp.licence},
                     "draw": {"n_windows": 5000, "min_history": 128,
                              "multi_window": bool(sp.multi_window)},
                     "quota": {"rule": "series"}})
    if extra:
        srcs.append({"name": EXT, "provenance": {"kind": "snapshot", "repo": f"private:{EXT}",
                                                 "revision": "b" * 64,
                                                 "publication": "withheld"},
                     "index_sha256": "a" * 64, "files_sha256": "b" * 64, "n_series": 12,
                     "total_values": 9000,
                     "licence": {"class": "eval_only", "name": "Public domain"},
                     "draw": {"n_windows": 5000, "min_history": 128, "multi_window": False},
                     "quota": {"rule": "fixed"}})
    srcs.sort(key=lambda s: s["name"])
    return {"schema": "lane-d-source-registry/1", "sources": srcs,
            "keep": {"total": 5000, "extra_share": 0.05 if extra else 0.0,
                     "source_cap": 0.02, "small_cap": 0.01, "small_values": 20_700_000}}


def _store(tmp: Path, doc: dict, monkeypatch) -> tuple[str, bytes]:
    """The registry's canonical bytes in the local cache the box and the
    checker read (``$CASCADE_LANE_D_REGISTRY_DIR``)."""
    from cascade.shared.lane_d_source_registry import STORE_ENV, canonical, sha256_hex

    data = canonical(doc)
    sha = sha256_hex(data)
    d = tmp / "registry-cache"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{sha}.json").write_bytes(data)
    monkeypatch.setenv(STORE_ENV, str(d))
    return sha, data


def _armed(sha: str) -> dict:
    from cascade.shared.config.lane_d import REGISTRY_ACK

    return {"report_registry_from_block": BOUNDARY_1, "public_registry_ref": REF,
            "public_registry_sha256": sha, "report_registry_ack": REGISTRY_ACK}


def _extras_release_registry(tmp: Path, monkeypatch) -> None:
    """The release's extra-source registry holding EXT (the box draws it)."""
    from cascade.eval import lane_d_public_extra as EX
    from tests.accept.w_hz.test_lane_d_public_extra import _registry_text

    tmp.mkdir(parents=True, exist_ok=True)
    p = tmp / "extras.toml"
    p.write_text(_registry_text([(EXT, "a" * 64, "b" * 64, 12, 9000)]))
    monkeypatch.setattr(EX, "REGISTRY_PATH", p)


def _settle(tmp: Path, mp, *, gate: str = "pass", over: dict | None = None,
            extra: bool = False) -> dict:
    _better_public(mp)
    _gate(mp, gate)
    if extra:
        from tests.accept.w_hz.test_lane_d_public_extra import _with_extra

        _extras_release_registry(tmp, mp)
        _with_extra(mp)
    out, _st, _e = TD._run(tmp, mp, mode="off", court=("king",), bench=TD._PassBench(),
                           live_level={"alice": 0.2}, **(over or {}))
    return out.report


def _body(rep: dict) -> str:
    b = {k: v for k, v in rep.items() if k != "signature"}
    return hashlib.sha256(json.dumps(b, sort_keys=True, separators=(",", ":")).encode()
                          ).hexdigest()


def _new_cfg(sha: str | None = None, ref: str = REF):
    reg = {} if sha is None else {"public_registry_ref": ref, "public_registry_sha256": sha}
    return band_cfg(**TD.PUB, **reg)


def _new(rep: dict, cfg, registries=None):
    from cascade.audit.lane_d import lane_d_findings

    return lane_d_findings(rep, cfg, signer_hotkey=fixture_key("signer").ss58_address,
                           registries=registries)


def _old(tmp: Path, rep: dict, release: str) -> dict:
    return TD._old_at(tmp, rep, release)


def _resign(rep: dict) -> dict:
    from cascade.validator.lane_d_report import sign_report

    return sign_report(rep, fixture_key("signer"))


class _NoStore:
    """A store that fails the test if a /1 report ever reads it."""

    def get(self, *_a, **_k):
        raise AssertionError("a lane-d-report/1 check read the registry store")


# ── knob off: /1 byte for byte, unchanged on every checker ──────────────────
@pytest.mark.parametrize("gate", ["pass", "regression"])
@pytest.mark.parametrize("configured", [False, True])
def test_off_is_v1_byte_for_byte_with_or_without_the_registry_data_keys(
        tmp_path, monkeypatch, gate, configured):
    from cascade.validator.lane_d_report import SCHEMA_PATH

    over = {"public_registry_ref": REF, "public_registry_sha256": "d" * 64} if configured else {}
    rep = _settle(tmp_path, monkeypatch, gate=gate, over=over)
    assert rep["schema"] == "lane-d-report/1" and "registry" not in rep["public"]
    assert _body(rep) == GOLDEN[gate]
    assert hashlib.sha256(SCHEMA_PATH.read_bytes()).hexdigest() == SCHEMA_1_SHA


@pytest.mark.parametrize("release", RELEASES)
@pytest.mark.parametrize("gate", ["pass", "regression"])
def test_released_checkers_on_v1_are_unchanged(tmp_path, monkeypatch, release, gate):
    rep = _settle(tmp_path, monkeypatch, gate=gate)
    got = _old(tmp_path / f"o-{release}", rep, release)
    assert got["burn"] is None and got["transient"] == "", got
    assert {c for c, _ in got["findings"]} <= {"ld_embargo"}, got


@pytest.mark.parametrize("gate", ["pass", "regression"])
def test_new_checker_on_v1_is_the_old_verdict_and_never_reads_the_store(
        tmp_path, monkeypatch, gate):
    rep = _settle(tmp_path, monkeypatch, gate=gate)
    f = _new(rep, _new_cfg(), registries=_NoStore())
    assert f.burn is None and f.transient == "", f.findings
    assert {c for c, _ in f.findings} <= {"ld_embargo"}, f.findings
    assert (rep["crowned"] == _alice()) == (gate == "pass")
    # the new checker with the ref configured pays the same /1 report
    f2 = _new(rep, _new_cfg("d" * 64), registries=_NoStore())
    assert f2.findings == f.findings and f2.burn is None


# ── lane-d-report/2: ordinary verdicts, crowns, blocked crowns ──────────────
@pytest.mark.parametrize("extra", [False, True])
@pytest.mark.parametrize("gate", ["pass", "regression"])
def test_v2_pays_on_the_new_checker_crown_and_blocked_crown(tmp_path, monkeypatch, gate,
                                                            extra):
    from cascade.validator.lane_d_report import validate_report

    sha, data = _store(tmp_path, _doc(extra), monkeypatch)
    rep = _settle(tmp_path, monkeypatch, gate=gate, over=_armed(sha), extra=extra)
    assert rep["schema"] == "lane-d-report/2"
    assert rep["public"]["registry"] == {"schema": "lane-d-source-registry/1", "ref": REF,
                                         "sha256": sha}
    validate_report(rep)
    names = [s["source"] for s in rep["public"]["sources"]]
    assert names == sorted(["gift_eval_pretrain", "rmisc"] + ([EXT] if extra else []))
    f = _new(rep, _new_cfg(sha), registries={sha: data})
    assert f.burn is None and f.transient == "", f.findings
    assert {c for c, _ in f.findings} <= {"ld_embargo"}, f.findings
    assert (rep["crowned"] == _alice()) == (gate == "pass")
    keep = rep["extensions"]["public_keep"]
    if extra:
        assert keep["fixed"] == {EXT: 50}
        assert EXT in rep["verdicts"][0]["sources"]       # truthful attribution
        assert sum(1 for r in rep["public"]["rows"]
                   if r["window_id"].startswith(f"{EXT}:")) > 0
    else:
        assert "fixed" not in keep


def test_v2_with_base_sources_only_is_v1_plus_the_commitment(tmp_path, monkeypatch):
    with monkeypatch.context() as m:
        v1 = _settle(tmp_path / "v1", m)
    with monkeypatch.context() as m:
        sha, _ = _store(tmp_path, _doc(), m)
        v2 = _settle(tmp_path / "v2", m, over=_armed(sha))
    a, b = TD._unsigned(v1), TD._unsigned(v2)
    b["schema"] = a["schema"]
    del b["public"]["registry"]
    a.pop("signer", None), b.pop("signer", None)
    assert a == b


# ── malformed / tampered: burn with the right code, or retry; never pay ─────
def _v2(tmp_path, monkeypatch, extra=True):
    sha, data = _store(tmp_path, _doc(extra), monkeypatch)
    rep = _settle(tmp_path, monkeypatch, over=_armed(sha), extra=extra)
    assert rep["crowned"] == _alice()
    return rep, sha, data


def _tamper(rep: dict, how: str) -> dict:
    rep = copy.deepcopy(rep)
    if how == "verdict_lcb":
        rep["verdicts"][0]["lcb"] = float(rep["verdicts"][0]["lcb"]) + 0.05
    elif how == "public_row":
        rep["public"]["rows"][0]["crps"] = float(rep["public"]["rows"][0]["crps"]) * 0.5
    elif how == "gate_flip":
        g = rep["gate"]["results"][0]
        g["outcome"] = "gate_regression" if g["outcome"] == "pass" else "pass"
    elif how == "registry_sha":
        rep["public"]["registry"]["sha256"] = "e" * 64
    elif how == "registry_ref":
        rep["public"]["registry"]["ref"] = "someone/else@" + "f" * 40
    elif how == "registry_missing":
        del rep["public"]["registry"]
    elif how == "registry_schema":
        rep["public"]["registry"]["schema"] = "lane-d-source-registry/9"
    elif how == "source_revision":
        rep["public"]["sources"][0]["revision"] = "0" * 40
    elif how == "source_index":
        rep["public"]["sources"][-1]["index_sha256"] = "9" * 64
    elif how == "source_multi_window":
        s = rep["public"]["sources"][-1]
        s["multi_window"] = not s["multi_window"]
    elif how == "source_renamed":
        # the extra source's windows relabelled as a base source (mislabelling)
        s = rep["public"]["sources"]
        s[-1]["source"] = "zz_not_in_registry"
    else:
        raise AssertionError(how)
    return rep


@pytest.mark.parametrize("how,code", [
    ("verdict_lcb", "ld_cohort"), ("public_row", "ld_rows_sha256"), ("gate_flip", "ld_crown"),
    ("registry_sha", "ld_params"), ("registry_ref", "ld_params"),
    ("registry_missing", "ld_registry"), ("registry_schema", "ld_registry"),
    ("source_revision", "ld_registry"), ("source_index", "ld_registry"),
    ("source_multi_window", "ld_registry"), ("source_renamed", "ld_registry")])
def test_v2_malformed_reports_burn_with_the_right_code(tmp_path, monkeypatch, how, code):
    rep, sha, data = _v2(tmp_path, monkeypatch)
    bad = _resign(_tamper(rep, how))
    f = _new(bad, _new_cfg(sha), registries={sha: data, "e" * 64: data})
    assert f.burn is not None and f.burn[0] == code, (how, f.findings, f.transient)


def test_v2_an_unsigned_tamper_is_a_signature_burn(tmp_path, monkeypatch):
    rep, sha, data = _v2(tmp_path, monkeypatch)
    bad = _tamper(rep, "source_index")                   # not re-signed
    f = _new(bad, _new_cfg(sha), registries={sha: data})
    assert f.burn is not None and f.burn[0] == "ld_signature"


def test_v2_on_a_satellite_that_has_not_adopted_the_registry_burns_ld_params(
        tmp_path, monkeypatch):
    rep, sha, data = _v2(tmp_path, monkeypatch)
    f = _new(rep, _new_cfg(), registries={sha: data})
    assert f.burn is not None and f.burn[0] == "ld_params"


@pytest.mark.parametrize("store", ["missing", "tampered_bytes"])
def test_v2_registry_bytes_unavailable_or_tampered_are_retried_never_paid(
        tmp_path, monkeypatch, store):
    from cascade.shared.lane_d_source_registry import RegistryStore, canonical

    rep, sha, data = _v2(tmp_path, monkeypatch)
    if store == "missing":
        reg = RegistryStore({}, dirs=[tmp_path / "empty"])
    else:
        forged = _doc(True)
        forged["sources"][0]["index_sha256"] = "9" * 64  # other bytes filed under the sha
        d = tmp_path / "forged"
        d.mkdir()
        (d / f"{sha}.json").write_bytes(canonical(forged))
        reg = RegistryStore({}, dirs=[d])
    f = _new(rep, _new_cfg(sha), registries=reg)
    assert f.burn is None and f.transient and "registry" in f.transient, (f.findings, f.transient)
    assert not any(c == "ld_registry" for c, _ in f.findings)


def test_v2_a_committed_malformed_registry_burns_ld_registry(tmp_path, monkeypatch):
    """The box's own check refuses to sign it; a report that commits one
    anyway (the signer is at fault) burns."""
    from cascade.shared.lane_d_source_registry import sha256_hex

    rep, _sha, _data = _v2(tmp_path, monkeypatch)
    bad_bytes = json.dumps(_doc(True), indent=1).encode()   # not canonical
    bsha = sha256_hex(bad_bytes)
    rep = copy.deepcopy(rep)
    rep["public"]["registry"]["sha256"] = bsha
    f = _new(_resign(rep), _new_cfg(bsha), registries={bsha: bad_bytes})
    assert f.burn is not None and f.burn[0] == "ld_registry", f.findings


def test_v2_fixed_quotas_off_the_registry_are_the_keep_rule_alert(tmp_path, monkeypatch):
    """Same fault, same code as /1: the keep rule is ``ld_draw`` (alert)."""
    rep, sha, data = _v2(tmp_path, monkeypatch)
    rep = copy.deepcopy(rep)
    rep["extensions"]["public_keep"]["fixed"] = {EXT: 49}
    f = _new(_resign(rep), _new_cfg(sha), registries={sha: data})
    assert f.burn is None
    assert any(c == "ld_draw" and "registry" in d for c, d in f.findings), f.findings


def test_the_box_never_signs_a_report_off_its_registry(tmp_path, monkeypatch):
    """A registry whose pins are not the draw's is refused before signing
    (nothing signed; no satellite sees it)."""
    from cascade.validator.lane_d import LaneDPublicError

    doc = _doc(False)
    doc["sources"][0]["index_sha256"] = "9" * 64
    sha, _ = _store(tmp_path, doc, monkeypatch)
    with pytest.raises(LaneDPublicError, match="registry"):
        _settle(tmp_path, monkeypatch, over=_armed(sha))


# ── the released checkers: /2 is ld_schema (the cost), never shown while off ─
@pytest.mark.parametrize("release", RELEASES)
def test_released_checkers_burn_v2_with_ld_schema(tmp_path, monkeypatch, release):
    rep, _sha, _data = _v2(tmp_path, monkeypatch, extra=False)
    got = _old(tmp_path / f"o2-{release}", rep, release)
    assert got["burn"] is not None and got["burn"][0] == "ld_schema", got


def test_old_checkers_are_never_shown_v2_while_activation_is_off():
    import tomllib

    from cascade.shared.config.lane_d import REGISTRY_ACK, parse_lane_d
    from cascade.shared.netconfig_bounds import PINNED_REF_KEYS, RELEASE_ONLY_KEYS, key_refusals

    def p(**over):
        return parse_lane_d({**BAND_RAW, **over}, era_blocks_at=lambda _b: 3600)

    assert p().report_registry_from_block == 0
    ok = {"public_registry_ref": REF, "public_registry_sha256": "d" * 64,
          "report_registry_ack": REGISTRY_ACK}
    for miss in ok:
        with pytest.raises(ValueError):
            p(report_registry_from_block=BOUNDARY_1,
              **{k: v for k, v in ok.items() if k != miss})
    with pytest.raises(ValueError, match="report_registry_from_block"):
        p(report_registry_from_block=BOUNDARY_1, report_registry_ack=REGISTRY_ACK)
    with pytest.raises(ValueError, match="report_registry_from_block"):
        p(report_registry_from_block=BOUNDARY_1, **{**ok, "report_registry_ack": "yes"})
    assert p(report_registry_from_block=BOUNDARY_1, **ok).report_registry_from_block == BOUNDARY_1
    for bad in ({"public_registry_ref": "no-at-sign"}, {"public_registry_sha256": "XY"},
                {"public_registry_ref": REF}):
        with pytest.raises(ValueError):
            p(**bad)
    # the switch is box-local (never an overlay); the registry ref is a
    # content-addressed data key
    for k in ("report_registry_from_block", "report_registry_ack"):
        assert ("lane_d", k) in RELEASE_ONLY_KEYS
        assert key_refusals({"lane_d": {k: 1}})
    assert ("lane_d", "public_registry_ref") in PINNED_REF_KEYS
    # the shipped configs leave it off
    for f in ("chain.toml", "chain.testnet.toml"):
        ld = tomllib.loads((REPO / f).read_text())["lane_d"]
        assert int(ld.get("report_registry_from_block", 0)) == 0, f
        assert not ld.get("report_registry_ack"), f


# ── independent replay ──────────────────────────────────────────────────────
OLD_RAW = {**BAND_RAW, **LIVE_ONLY}


def test_v2_replay_is_deterministic_and_rederives_in_a_fresh_process(tmp_path, monkeypatch):
    sha, _data = _store(tmp_path, _doc(True), monkeypatch)
    with monkeypatch.context() as m:
        a = _settle(tmp_path / "a", m, over=_armed(sha), extra=True)
    with monkeypatch.context() as m:
        b = _settle(tmp_path / "b", m, over=_armed(sha), extra=True)
    assert TD._unsigned(a) == TD._unsigned(b)
    # the dual-read checker of this tree, isolated (-I), the registry read from
    # the local cache by its sha256, as a satellite's lane_d_pay runs it
    raw = {**OLD_RAW, **TD.PUB, "public_registry_ref": REF, "public_registry_sha256": sha}
    got = run_old_checker(REPO, a, raw, fixture_key("signer").ss58_address, tmp_path)
    assert got["burn"] is None and got["transient"] == "", got
    assert {c for c, _ in got["findings"]} <= {"ld_embargo"}, got
