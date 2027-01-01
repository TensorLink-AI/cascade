"""Lane D report privacy (owner 2027-01-01; cascade/validator/lane_d_privacy.py):
``[lane_d] report_privacy_from_block`` (default 0 = off).

On the real settlement path (``settle_lane_d``, the disguised enforce half with
one public family and six hidden groups, as armed live):

* off, and before the activation boundary: the signed body byte for byte as
  without the key, and no sidecar is written;
* on: every signed value a satellite re-derives is unchanged (verdicts, LCBs,
  the gate, the court, the pay, the live rows; the public rows' numbers and
  order); only the hidden copies' ids, the public rows' sha256 and the
  redacted extensions differ, and mapping the ids back through the private
  sidecar restores the off report's public half exactly;
* the FROZEN satellite checkers (09f19baa / 890fe6d1 / 0445a442) pay the on
  reports exactly as the off ones (same findings, no burn), and still burn a
  bad signature and a tampered row;
* opaque ids: one form and length, sorted in the parents' order, no token
  shared across settlements (the same parent, the same group index), no
  hidden label anywhere in the report, the receipt or status/lane_d.json;
* the sidecar: 0600 in a 0700 dir, its sha256 signed, ``verify`` (and the
  CLI) pass, a tampered sidecar or report fails, the encoding check runs on
  it, a re-call at the settled boundary leaves it byte-identical;
* the PRIVACY ALLOWLIST (permanent regression): every extension path of a
  published report is on the list below, an extension nobody listed is
  private by default (moved to the sidecar), and no private transform name,
  parameter or hidden label reaches the report, the receipt, the status
  document or the logs.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import re
import stat
from pathlib import Path

import pytest

import tests.accept.w_hz.test_lane_d_disguise as T
from tests.accept.w_hz.helpers import BOUNDARY_1, HASH_A, HASH_B, fixture_key

SALT = "cd" * 32
B2 = T.B2
LABEL = re.compile(r"\bh\d+\.\d+\b")
OPAQUE = re.compile(r"\|hx[0-9a-f]{16}$")
K = 6
# the toy private transform names and parameter keys the fixture draws
PRIVATE_TOKENS = tuple(f"tx{j}" for j in range(K)) + ("/nonexistent/private",)

# ── the permanent allowlist: every extension path a PUBLISHED report may carry
# (list indices as [], digest / hex keys as <hex>). A new diagnostic is private
# by default: add it here only when public verification needs it.
PUBLIC_EXTENSION_PATHS = frozenset({
    "prior_state_sha256",
    "public_keep", "public_keep.*",
    "public_draw", "public_draw.*",
    "eval_pool_guard", "eval_pool_guard.*",
    "eval_image", "eval_image.*",
    "confirm_state_migration", "confirm_state_migration.*",
    "disguise.schema", "disguise.mode", "disguise.families.tsmix", "disguise.families.tirex",
    "disguise.hidden.groups", "disguise.hidden.per_group", "disguise.per_family",
    "disguise.parents", "disguise.parents_dropped_as", "disguise.rule.statistic",
    "disguise.rule.reference", "disguise.rule.ratio_cap", "disguise.rule.ref_floor",
    "disguise.rule.clip", "disguise.rule.margin", "disguise.encoding", "disguise.id_form",
    "disguise_retro.*",
    "report_privacy.schema", "report_privacy.sidecar_sha256", "report_privacy.id_rule",
    "report_privacy.moved[]",
})


def _ext_paths(obj, path=""):
    out = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            kk = "<hex>" if re.fullmatch(r"[0-9a-f]{16,}", str(k)) else str(k)
            p = f"{path}.{kk}" if path else kk
            sub = _ext_paths(v, p)
            out |= sub or {p}
    elif isinstance(obj, list):
        for v in obj:
            out |= _ext_paths(v, path + "[]") or {path + "[]"}
    return out


def _allowed(p: str) -> bool:
    return p in PUBLIC_EXTENSION_PATHS or any(
        a.endswith(".*") and (p == a[:-2] or p.startswith(a[:-1])) for a in PUBLIC_EXTENSION_PATHS)


def _one_hidden_copy_per_parent(monkeypatch):
    """The eval host's builder gives each parent at most ONE hidden copy per
    seed (cascade.shared.aug_registry.build_copies; the live 9836100 report:
    4000 hidden copies on 4000 parents); the shared fixture gives every
    parent every group, so keep parent i's copy of group i mod K only."""
    import zlib

    orig = T._public

    def one(*a, **kw):
        out = orig(*a, **kw)
        for key in ("disguise", "disguise_retro"):
            d = out["public_scores"].get(key)
            for rep in ((d or {}).get("replies") or {}).values():
                keep = []
                for r in rep["rows"]:
                    m = re.fullmatch(r"h(\d+)\.(\d+)", str(r.get("aug_family")))
                    if m is None or zlib.crc32(f"{r['parent']}#{m.group(1)}".encode()) % K \
                            == int(m.group(2)):
                        keep.append(r)
                rep["rows"], rep["windows"] = keep, len(keep)
        return out

    monkeypatch.setattr(T, "_public", one)


def _pair(tmp, monkeypatch, **over):
    """The flip (3 hidden seeds) then the next settlement (1 seed), K hidden
    groups and one drawn public family: ``[(settlement, state)]`` x 2."""
    monkeypatch.setenv("CASCADE_AUG_SALT", SALT)
    _one_hidden_copy_per_parent(monkeypatch)
    lv = {"king": 1.0, "alice": 1.0}
    base = {"disguise_public_k": 1, "disguise_hidden_k": K, **over}
    s0, st0, _e = T._run(tmp, monkeypatch, dis_level=lv, hidden=T._hidden_spec(3, k=K), **base)
    s1, st1, e = T._run(tmp, monkeypatch, court=("king",), boundary=B2, block_hash=HASH_B,
                        write_state=False, dis_level={"king": 1.0, "alice": 0.9},
                        hidden=T._hidden_spec(1, k=K), **base)
    return [(s0, st0), (s1, st1)], Path(tmp) / "state.json"


def _body(rep):
    from cascade.validator.lane_d_report import canonical_body

    return canonical_body(rep)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    try:
        off, _ = _pair(tmp_path_factory.mktemp("off"), mp)
        on, sp = _pair(tmp_path_factory.mktemp("on"), mp, report_privacy_from_block=BOUNDARY_1)
        return {"off": off, "on": on, "state": sp}
    finally:
        mp.undo()


def test_off_and_before_activation_sign_the_same_body(tmp_path, monkeypatch, runs):
    late, sp = _pair(tmp_path / "late", monkeypatch, report_privacy_from_block=B2 + 900)
    for (a, _), (b, _) in zip(runs["off"], late, strict=True):
        assert _body(a.report) == _body(b.report)
        assert "report_privacy" not in a.report["extensions"]
    from cascade.validator.lane_d_privacy import sidecar_dir

    assert not sidecar_dir(sp).exists()


def _unmap(rep, side):
    """The on report with its opaque ids mapped back through the sidecar."""
    from cascade.validator.lane_d_report import rows_sha256

    back = {a: b for a, b in side["ids"]}
    r = copy.deepcopy(rep)
    for s in r["public"]["sources"]:
        for w in s["windows"]:
            w["window_id"] = back.get(w["window_id"], w["window_id"])
    for row in r["public"]["rows"]:
        row["window_id"] = back.get(row["window_id"], row["window_id"])
    r["public"]["rows_sha256"] = rows_sha256(r["public"]["rows"])
    return r


def _side(sp, b):
    from cascade.validator.lane_d_privacy import sidecar_path

    return json.loads(sidecar_path(sp, b).read_text())


def test_on_changes_no_signed_value(runs):
    for (off, st_off), (on, st_on) in zip(runs["off"], runs["on"], strict=True):
        a, b = off.report, on.report
        for k in sorted(set(a) | set(b)):
            if k in ("signature", "public", "extensions"):
                continue
            assert a.get(k) == b.get(k), k              # verdicts, rows, gate, pay, court ...
        assert off.pay == on.pay and off.receipt.keys() == on.receipt.keys()
        assert st_off["king"] == st_on["king"] and st_off["entries"] == st_on["entries"]
        if "public" in a:
            un = _unmap(b, _side(runs["state"], a["boundary"]))
            assert un["public"] == a["public"]          # ids, numbers, order, sha256
            assert [r["crps"] for r in a["public"]["rows"]] == \
                [r["crps"] for r in b["public"]["rows"]]


@pytest.mark.parametrize("release", T.SATELLITE_RELEASES)
def test_frozen_satellites_pay_on_exactly_as_off(tmp_path, runs, release):
    from cascade.validator.lane_d_report import sign_report

    for i, ((off, _), (on, _)) in enumerate(zip(runs["off"], runs["on"], strict=True)):
        ref = T._old_at(tmp_path / f"off{i}", off.report, release)
        got = T._old_at(tmp_path / f"on{i}", on.report, release)
        assert got["burn"] == ref["burn"] and got["transient"] == ref["transient"], (got, ref)
        assert sorted(got["findings"]) == sorted(ref["findings"]), (got, ref)
        assert sorted(got["alerts"]) == sorted(ref["alerts"]), (got, ref)
    on = runs["on"][1][0].report
    bad = dict(on, signature="00" * 64)
    assert T._old_at(tmp_path / "bad", bad, release)["burn"] is not None
    tam = copy.deepcopy(on)
    tam["public"]["rows"][0]["crps"] *= 1.5
    assert T._old_at(tmp_path / "tam", tam, release)["burn"] is not None
    # and a re-signed tampered row is caught by the re-derivation / rows sha
    tam2 = copy.deepcopy(on)
    tam2.pop("signature")
    tam2["public"]["rows"][0]["crps"] *= 1.5
    got = T._old_at(tmp_path / "tam2", sign_report(tam2, fixture_key("signer")), release)
    assert got["burn"] is not None


def test_opaque_ids_are_unlinkable_and_carry_no_group(runs, monkeypatch):
    from cascade.validator.lane_d_privacy import opaque_token

    toks, by_parent = [], []
    for s, _st in runs["on"]:
        rep = s.report
        text = json.dumps(rep)
        assert not LABEL.search(text), LABEL.search(text).group(0)
        assert not any(t in text for t in PRIVATE_TOKENS)
        assert not LABEL.search(json.dumps(s.receipt))
        if "public" not in rep:
            continue
        for src in rep["public"]["sources"]:
            ids = [w["window_id"] for w in src["windows"]]
            assert ids == sorted(ids)
            hid = [i for i in ids if OPAQUE.search(i)]
            assert hid and len({len(i.rsplit("|", 1)[1]) for i in hid}) == 1
            # the copies sit in their PARENTS' order: no position or run by group
            parents = [i.split("|")[1] for i in hid]
            assert parents == sorted(parents)
            toks += [i.rsplit("|", 1)[1] for i in hid]
            by_parent.append({i.split("|")[1]: i.rsplit("|", 1)[1] for i in hid})
        side = _side(runs["state"], rep["boundary"])
        assert len({b.rsplit("|", 1)[1] for _a, b in side["ids"]}) == K   # K groups, inside
    assert len(toks) == len(set(toks))                # no token twice, across settlements
    # the same internal copy (parent + group index) at two boundaries: two tokens
    a = opaque_token(bytes.fromhex(SALT), boundary=BOUNDARY_1, block_hash=HASH_A,
                     internal_id="aug|p|h0.0")
    b = opaque_token(bytes.fromhex(SALT), boundary=B2, block_hash=HASH_B,
                     internal_id="aug|p|h0.0")
    c = opaque_token(bytes.fromhex(SALT), boundary=B2, block_hash=HASH_B,
                     internal_id="aug|p|h0.1")
    assert len({a, b, c}) == 3
    doc = T._status_doc(runs["on"][1][1], runs["on"][1][0].report)
    assert doc is not None and not LABEL.search(json.dumps(doc))


def test_sidecar_is_private_committed_and_verifiable(runs, tmp_path, capsys):
    from cascade.validator import lane_d_privacy as P

    sp = runs["state"]
    d = P.sidecar_dir(sp)
    assert stat.S_IMODE(os.stat(d).st_mode) == 0o700
    for s, _ in runs["on"]:
        rep = s.report
        path = P.sidecar_path(sp, rep["boundary"])
        assert path.name == f"lane_d_private_{rep['boundary']}.json"
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
        raw = path.read_bytes()
        assert P.verify(rep, raw, salt=bytes.fromhex(SALT)) == []
        rp = tmp_path / f"r{rep['boundary']}.json"
        rp.write_text(json.dumps(rep))
        assert P.main(["verify", "--report", str(rp), "--state", str(sp)]) == 0
        side = json.loads(raw)
        if (rep.get("public") or {}).get("rows"):
            real = side["moved"]["disguise"]["real"]
            assert set(real["window_ids"]) <= {w["window_id"] for src in
                                               rep["public"]["sources"] for w in src["windows"]}
            bad = copy.deepcopy(side)
            bad["moved"]["disguise"]["real"]["reference"]["crps"][0] *= 2
            from cascade.validator.lane_d_report import canonical_json

            assert P.verify(rep, canonical_json(bad))       # commitment AND encoding fail
            tam = copy.deepcopy(rep)
            tam["public"]["rows"][0]["crps"] *= 1.5
            assert P.verify(tam, raw)
            assert P.verify(rep, raw, salt=bytes.fromhex("ef" * 32))   # wrong salt: tokens
    capsys.readouterr()


def test_a_recall_at_the_settled_boundary_keeps_report_and_sidecar(runs, monkeypatch, tmp_path):
    from cascade.validator import lane_d_privacy as P

    sp = runs["state"]
    s1 = runs["on"][1][0]
    before = P.sidecar_path(sp, B2).read_bytes()
    again, _st, _e = T._run(sp.parent, monkeypatch, court=("king",), boundary=B2,
                            block_hash=HASH_B, write_state=False,
                            dis_level={"king": 1.0, "alice": 0.9},
                            hidden=T._hidden_spec(1, k=K), disguise_public_k=1,
                            disguise_hidden_k=K, report_privacy_from_block=BOUNDARY_1)
    assert _body(again.report) == _body(s1.report)
    assert P.sidecar_path(sp, B2).read_bytes() == before


def test_privacy_allowlist_private_by_default(runs, monkeypatch, tmp_path, caplog):
    """The permanent regression: every extension path of every published
    report is on PUBLIC_EXTENSION_PATHS; an unlisted new diagnostic (here a
    new field inside ``disguise`` and a new top-level extension) goes to the
    sidecar, never the report; no private name, parameter or hidden label in
    the report, the receipt, the status document or the logs."""
    from cascade.validator import lane_d_disguise as LD
    from cascade.validator import lane_d_privacy as P

    for s, _ in runs["on"]:
        bad = sorted(p for p in _ext_paths(s.report.get("extensions") or {}) if not _allowed(p))
        assert not bad, bad
    orig = LD.extension_record

    def noisy(dpub, cfg):
        rec = orig(dpub, cfg)
        rec["future_per_copy_diag"] = {"h0.0": [1.0, 2.0]}
        return rec

    monkeypatch.setattr(LD, "extension_record", noisy)
    with caplog.at_level(logging.INFO):
        got, sp = _pair(tmp_path / "noisy", monkeypatch, report_privacy_from_block=BOUNDARY_1)
    rep = got[1][0].report
    assert "future_per_copy_diag" not in json.dumps(rep)
    assert "future_per_copy_diag" in _side(sp, rep["boundary"])["moved"]["disguise"]
    # a new top-level extension: private by default
    rep2, side2 = P.privatize(dict(rep, extensions={**rep["extensions"],
                                                    "brand_new": {"x": 1}}),
                              boundary=rep["boundary"], block_hash=HASH_B,
                              salt=bytes.fromhex(SALT))
    assert "brand_new" not in rep2["extensions"] and side2["moved"]["brand_new"] == {"x": 1}
    logs = caplog.text
    assert not any(t in logs for t in PRIVATE_TOKENS)
    assert not OPAQUE.search(logs) and "|hx" not in logs     # no public id beside a label
    for s, _st in got:
        for obj in (s.report, s.receipt):
            assert not LABEL.search(json.dumps(obj))
            assert not any(t in json.dumps(obj) for t in PRIVATE_TOKENS)
