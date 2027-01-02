"""Lane D source registry (owner 2027-01-02, the migration; activation off):
the registry format and content addressing, the store, the builder from
verified indexes, the /2 schema derivation, the box's registry plan, an
independent re-draw of the public half from the registry pins on the
auditor's own index, and the adoption tally. Stdlib + numpy (no torch).
The settlement-level matrix against every released checker is
tests/accept/w_hz/test_lane_d_source_registry.py."""

from __future__ import annotations

import hashlib
import json
import re
from types import SimpleNamespace

import pytest

from cascade.shared import lane_d_source_registry as SR

BH = "0x" + "ab" * 32
REF = "fixture/lane-d-registry@" + "c" * 40


def _src(name, **over):
    s = {"name": name,
         "provenance": {"kind": "hf", "repo": "org/repo", "revision": "1" * 40,
                        "publication": "hf://datasets/org/repo@" + "1" * 40},
         "index_sha256": "a" * 64, "files_sha256": "b" * 64, "n_series": 3,
         "total_values": 100, "licence": {"class": "redistributable", "name": "CC BY 4.0"},
         "draw": {"n_windows": 5000, "min_history": 128, "multi_window": False},
         "quota": {"rule": "series"}}
    s.update(over)
    return s


def _doc(*srcs, **keep):
    return {"schema": SR.REGISTRY_SCHEMA, "sources": list(srcs) or [_src("base_a")],
            "keep": {"total": 5000, "extra_share": 0.0, "source_cap": 0.02, "small_cap": 0.01,
                     "small_values": 20_700_000, **keep}}


def _snap(name, **over):
    return _src(name, provenance={"kind": "snapshot", "repo": f"private:{name}",
                                  "revision": "b" * 64, "publication": "withheld"},
                quota={"rule": "fixed"}, licence={"class": "eval_only", "name": "OGL"}, **over)


# ── format ────────────────────────────────────────────────────────────────
def test_a_canonical_registry_parses_and_is_content_addressed():
    doc = _doc(_src("base_a"), _snap("ext_b"), extra_share=0.05)
    data = SR.canonical(doc)
    assert SR.parse_registry(data) == doc
    assert SR.commitment(doc, REF) == {"schema": SR.REGISTRY_SCHEMA, "ref": REF,
                                       "sha256": hashlib.sha256(data).hexdigest()}
    with pytest.raises(SR.RegistryError, match="canonical"):
        SR.parse_registry(json.dumps(doc, indent=1).encode())


@pytest.mark.parametrize("bad,match", [
    (lambda d: d["sources"].append(_src("aaa")), "sorted"),
    (lambda d: d["sources"][0].update(name="Live"), "name"),
    (lambda d: d["sources"][0].update(name="live"), "reserved"),
    (lambda d: d["sources"][0]["provenance"].update(revision="1" * 64), "40-hex"),
    (lambda d: d["sources"][0]["licence"].update({"class": "unknown"}), "licence"),
    (lambda d: d["sources"][0].update(quota={"rule": "fixed"}), "series"),
    (lambda d: d["keep"].update(extra_share=0.05), "fixed-quota"),
    (lambda d: d["keep"].update(small_cap=0.05), "small_cap"),
    (lambda d: d["sources"][0].update(extra_key=1), "keys"),
    (lambda d: d["sources"][0].update(index_sha256="A" * 64), "hex"),
    (lambda d: d.update(schema="lane-d-source-registry/2"), "schema"),
])
def test_b_malformed_registries_are_refused(bad, match):
    doc = _doc(_src("base_a"))
    bad(doc)
    with pytest.raises(SR.RegistryError, match=match):
        SR.parse_registry(SR.canonical(doc))


def test_c_a_snapshot_is_pinned_by_its_content_hash():
    doc = _doc(_src("base_a"), _snap("ext_b", files_sha256="c" * 64), extra_share=0.05)
    with pytest.raises(SR.RegistryError, match="content-addressed"):
        SR.parse_registry(SR.canonical(doc))
    doc = _doc(_src("base_a"), _snap("ext_b"), extra_share=0.05)
    doc["sources"][1]["provenance"]["repo"] = "private:other"
    with pytest.raises(SR.RegistryError, match="content-addressed"):
        SR.parse_registry(SR.canonical(doc))


@pytest.mark.parametrize("share,values", [
    (0.05, {"a": 10**9, "b": 10**9, "c": 10**9}), (0.05, {"a": 10**9, "b": 10**5}),
    (0.30, {"a": 10**9, "b": 10**9, "c": 10**5}), (0.0, {"a": 10**9}), (0.01, {"x": 1})])
def test_d_fixed_quotas_restate_the_extra_source_rule(share, values):
    from cascade.eval.lane_d_public_extra import extra_fixed_quotas

    doc = _doc(_src("base_a"), *[_snap(f"ext_{k}", total_values=v) for k, v in values.items()],
               extra_share=share)
    if share > 0:
        SR.parse_registry(SR.canonical(doc))
    cfg = SimpleNamespace(public_extra_share=share, public_extra_source_cap=0.02,
                          public_extra_small_cap=0.01, public_extra_small_values=20_700_000)
    want = extra_fixed_quotas(cfg, {f"ext_{k}": v for k, v in values.items()}, 5000)
    assert SR.fixed_quotas(doc) == want
    assert SR.fixed_quotas(_doc(_src("base_a"))) is None


# ── the store ─────────────────────────────────────────────────────────────
def test_e_the_store_returns_only_bytes_that_hash_to_the_commitment(tmp_path):
    data = SR.canonical(_doc())
    sha = SR.sha256_hex(data)
    assert SR.RegistryStore({sha: data}, dirs=[]).get(sha) == data
    (tmp_path / f"{sha}.json").write_bytes(data + b" ")
    with pytest.raises(SR.RegistryUnavailable, match="does not hash"):
        SR.RegistryStore(dirs=[tmp_path]).get(sha)
    got = []
    cache = tmp_path / "cache"
    st = SR.RegistryStore(dirs=[tmp_path / "rel", cache],
                          fetch=lambda ref: got.append(ref) or data)
    assert st.get(sha, REF) == data and got == [REF]
    assert (cache / f"{sha}.json").read_bytes() == data          # cached once verified
    bad = SR.RegistryStore(dirs=[tmp_path / "none"], fetch=lambda ref: b"{}")
    with pytest.raises(SR.RegistryUnavailable, match="does not hash"):
        bad.get(sha, REF)
    with pytest.raises(SR.RegistryUnavailable, match="not in the local store"):
        SR.RegistryStore(dirs=[tmp_path / "none"]).get(sha, REF)


# ── the /2 schema ─────────────────────────────────────────────────────────
def test_f_the_v2_schema_file_is_derived_from_v1():
    from cascade.validator import lane_d_report as R

    assert R.load_schema(R.REPORT_SCHEMA_2) == R.derive_schema_2(R.load_schema())
    s2 = R.load_schema(R.REPORT_SCHEMA_2)
    assert s2["properties"]["schema"]["const"] == "lane-d-report/2"
    assert "registry" in s2["$defs"]["public"]["required"]
    assert R.load_schema()["properties"]["schema"]["const"] == "lane-d-report/1"


def test_g_the_refusal_codes():
    from cascade.audit.lane_d import BURN, REFUSAL_CODES

    assert REFUSAL_CODES["ld_registry"] == BURN
    for c in ("ld_schema", "ld_params", "ld_cohort", "ld_rows_sha256", "ld_crown"):
        assert REFUSAL_CODES[c] == BURN
    assert REFUSAL_CODES["ld_draw"] != BURN and REFUSAL_CODES["ld_public_index"] != BURN


# ── the box's plan and an independent re-draw from the registry pins ────────
def _indexes(tmp_path):
    from tests.accept.w7a.pub import index_only

    return index_only(tmp_path)


def _built(idx):
    from cascade.eval.lane_d_public_extra import build_registry

    return build_registry(idx, publications={})


def test_h_the_builder_reads_every_pin_from_the_release_and_the_index(tmp_path):
    from cascade.eval.lane_d_public_index import PUBLIC_SOURCES, load_manifest

    idx = _indexes(tmp_path)
    doc = _built(idx)
    for s in doc["sources"]:
        m, spec = load_manifest(idx[s["name"]]), PUBLIC_SOURCES[s["name"]]
        assert (s["index_sha256"], s["files_sha256"], s["n_series"]) == \
            (m["index_sha256"], m["files_sha256"], m["n_series"])
        assert (s["provenance"]["repo"], s["provenance"]["revision"]) == (spec.repo, spec.revision)
        assert s["draw"]["multi_window"] == spec.multi_window and s["quota"]["rule"] == "series"
        assert s["provenance"]["publication"] == "withheld"



def test_h2_both_base_sources_are_per_item_pending_verification(tmp_path):
    """Owner 2027-01-02: "Classify both GIFT and RMISC licences per item
    pending verification." The builder gives both base sources ``per_item``
    and refuses any other class for them (text may be restated)."""
    from cascade.eval import lane_d_public_extra as EX
    from cascade.eval.lane_d_public_index import PUBLIC_SOURCES

    assert set(EX.BASE_LICENCES) == set(PUBLIC_SOURCES) == {"gift_eval_pretrain", "rmisc"}
    assert EX.BASE_LICENCE_CLASS == "per_item"
    idx = _indexes(tmp_path)
    doc = _built(idx)
    assert {s["name"]: s["licence"]["class"] for s in doc["sources"]} == \
        {"gift_eval_pretrain": "per_item", "rmisc": "per_item"}
    for s in doc["sources"]:
        assert "pending verification" in s["licence"]["name"]
    for name in ("gift_eval_pretrain", "rmisc"):
        for cls in ("redistributable", "eval_only"):
            with pytest.raises(ValueError, match="per_item"):
                EX.build_registry(idx, licences={name: (cls, "x")}, publications={})
    same = EX.build_registry(idx, licences={"rmisc": ("per_item", "restated")}, publications={})
    assert {s["name"]: s["licence"]["name"] for s in same["sources"]}["rmisc"] == "restated"


def _armed(sha):
    return SimpleNamespace(report_registry_from_block=100, public_registry_ref=REF,
                           public_registry_sha256=sha, public_extra_sources=(),
                           public_extra_from_block=0, horizon=64, horizon_bands=(),
                           max_horizon=2048, public_min_values_per_window=0)


def test_i_the_box_plan_draws_the_registry_and_an_auditor_redraws_it(tmp_path):
    from cascade.audit.lane_d import (
        SCHEMA_2,
        _public_draw_problems,
        _public_index_problems,
        _registry_of,
    )
    from cascade.eval.lane_d_public_extra import public_plan, registry_active
    from cascade.validator.lane_d import public_draws
    from cascade.validator.lane_d_public import public_record

    idx = _indexes(tmp_path)
    doc = _built(idx)
    data = SR.canonical(doc)
    sha = SR.sha256_hex(data)
    store = {sha: data}
    cfg = _armed(sha)
    assert not registry_active(cfg, 99) and registry_active(cfg, 100)
    got, fixed = public_plan(cfg, 100, idx, total=5000, store=store)
    assert sorted(got) == sorted(idx) and fixed is None
    with pytest.raises(ValueError, match="indexes for"):
        public_plan(cfg, 100, {"rmisc": idx["rmisc"]}, total=5000, store=store)
    with pytest.raises(ValueError, match="unavailable"):
        public_plan(cfg, 100, idx, total=5000, store={})
    # off before the block: the base plan, as before
    assert public_plan(cfg, 99, idx, total=5000, store={})[1] is None
    draws = public_draws(cfg, got, BH)
    report = {"schema": SCHEMA_2, "draw": {"boundary_block_hash": BH},
              "public": {**public_record(draws), "rows": [], "rows_sha256": "0" * 64,
                         "registry": SR.commitment(doc, REF)}}
    audit_cfg = SimpleNamespace(horizon=64, horizon_bands=(), max_horizon=2048,
                                public_min_values_per_window=0, public_freq_floor=0.0,
                                public_floor_min_values=0, public_registry_ref=REF,
                                public_registry_sha256=sha)
    reg, fault = _registry_of(report, audit_cfg, store)
    assert fault is None, reg
    assert _public_index_problems(report, idx, reg) == []
    assert _public_draw_problems(report, audit_cfg, idx, reg) == []
    # a report whose windows are not the draw its pins give is caught
    report["public"]["sources"][0]["windows"] = report["public"]["sources"][0]["windows"][1:]
    assert any("re-derived" in p for p in _public_draw_problems(report, audit_cfg, idx, reg))


def test_j_a_registry_the_release_cannot_draw_is_refused_by_the_box(tmp_path):
    from cascade.eval.lane_d_public_extra import registry_document

    idx = _indexes(tmp_path)
    doc = _built(idx)
    doc["sources"][0]["provenance"]["revision"] = "2" * 40
    data = SR.canonical(doc)
    with pytest.raises(ValueError, match="not this release's pin"):
        registry_document(_armed(SR.sha256_hex(data)), {SR.sha256_hex(data): data})
    doc = _built(idx)
    doc["sources"][0]["provenance"] = {"kind": "snapshot", "repo": "private:gift_eval_pretrain",
                                       "revision": doc["sources"][0]["files_sha256"],
                                       "publication": "withheld"}
    data = SR.canonical(doc)
    with pytest.raises(ValueError):
        registry_document(_armed(SR.sha256_hex(data)), {SR.sha256_hex(data): data})


# ── config ────────────────────────────────────────────────────────────────
def test_k_the_knobs_default_off_and_stay_out_of_the_judge_request():
    from cascade.shared.config.lane_d import LaneDConfig
    from cascade.validator.lane_d import _JUDGE_SKIP_FIELDS

    c = LaneDConfig()
    assert (c.report_registry_from_block, c.public_registry_ref, c.public_registry_sha256,
            c.report_registry_ack) == (0, "", "", "")
    for k in ("public_registry_ref", "public_registry_sha256", "report_registry_from_block",
              "report_registry_ack"):
        assert k in _JUDGE_SKIP_FIELDS


# ── adoption (read-only) ──────────────────────────────────────────────────
def test_l_adoption_is_the_attested_share_of_eligible_permit_stake(tmp_path):
    from cascade.laned import registry_adoption as RA
    from cascade.shared.activation import ValidatorStake as V

    vs = [V("main", 500.0, True, 1000), V("sat1", 300.0, True, 1000),
          V("sat2", 150.0, True, 1000), V("sat3", 50.0, True, 10), V("miner", 900.0, False)]
    att = {"schema": RA.SCHEMA, "dual_read": ["abcdef12"],
           "hotkeys": {"main": {"release": "abcdef12", "how": "owner"},
                       "sat1": {"release": "abcdef1234", "how": "operator confirmed"},
                       "sat2": {"release": "0445a442", "how": "operator confirmed"}}}
    dual, hk = RA.parse_attestations(att)
    out = RA.adoption(vs, hk, dual, block=1000, threshold=0.9)
    assert out["total_stake"] == 1000.0 and out["adopted_stake"] == 800.0
    assert out["ratio"] == 0.8 and not out["meets_threshold"]
    assert [x["hotkey"] for x in out["laggards"]] == ["sat2", "sat3"]
    # a dormant validator (no weights within the window) is not counted
    out = RA.adoption(vs, hk, dual, block=1000, threshold=0.8, dormant_after_blocks=100)
    assert out["total_stake"] == 950.0 and out["meets_threshold"]
    mg = tmp_path / "mg.json"
    mg.write_text(json.dumps({v.hotkey: {"stake": v.stake, "validator_permit": v.permit,
                                         "last_update": v.last_update} for v in vs}))
    a = tmp_path / "att.json"
    a.write_text(json.dumps(att))
    assert RA.main(["--attestations", str(a), "--metagraph", str(mg), "--block", "1000"]) == 1
    with pytest.raises(RA.InputError):
        RA.parse_attestations({**att, "dual_read": []})


def _vs(adopted_share: float, last_update: int = 10_000):
    from cascade.shared.activation import ValidatorStake as V

    a, lu = round(1000.0 * adopted_share, 6), int(last_update)
    return [V("main", a, True, lu), V("lag_big", (1000.0 - a) * 0.75, True, lu),
            V("lag_small", (1000.0 - a) * 0.25, True, lu), V("miner", 900.0, False)]


_ATT = {"schema": "lane-d-registry-adoption/1", "dual_read": ["abcdef12"],
        "hotkeys": {"main": {"release": "abcdef12", "how": "owner"},
                    "lag_small": {"release": "0445a442", "how": "operator confirmed"}}}


def test_n_the_policy_constants_are_the_owners():
    """Owner 2027-01-02: 90% at two era boundaries = readiness notification
    only; 95% before activation is considered; never automatic."""
    from cascade.laned import registry_adoption as RA

    assert (RA.READINESS_THRESHOLD, RA.READINESS_BOUNDARIES, RA.CONSIDERATION_THRESHOLD) == \
        (0.90, 2, 0.95)
    assert RA.ACTIVATION == "manual_only" and RA.DEFAULT_ERA_BLOCKS == 3600
    assert RA.ACTIVE_AFTER_BLOCKS == 7200


def test_o_residual_burn_exposure_is_the_unattested_active_permit_stake_per_hotkey():
    from cascade.laned import registry_adoption as RA
    from cascade.shared.activation import ValidatorStake as V

    dual, hk = RA.parse_attestations(_ATT)
    vs = [V("main", 600.0, True, 10_000), V("lag_big", 300.0, True, 10_000),
          V("lag_small", 100.0, True, 10_000), V("dormant", 5000.0, True, 1),
          V("miner", 900.0, False, 10_000)]
    out = RA.adoption(vs, hk, dual, block=10_800, dormant_after_blocks=7200)
    r = out["residual_burn_exposure"]
    assert out["total_stake"] == 1000.0 and out["ratio"] == 0.6 and out["pct"] == 60.0
    assert r["stake_tao"] == 400.0 and r["share"] == pytest.approx(0.4) and r["pct"] == 40.0
    assert [(v["hotkey"], v["stake_tao"], v["pct"]) for v in r["validators"]] == \
        [("lag_big", 300.0, 30.0), ("lag_small", 100.0, 10.0)]   # dormant + no-permit excluded
    assert out["burn_exposure"] == pytest.approx(r["share"])
    assert out["activation"] == "manual_only" and out["automatic_activation"] is False
    assert not out["consideration_threshold_met"]


def test_p_readiness_needs_two_consecutive_era_boundaries_and_never_activates(tmp_path):
    from cascade.laned import registry_adoption as RA

    dual, hk = RA.parse_attestations(_ATT)

    def obs(block, share):
        return RA.adoption(_vs(share), hk, dual, block=block)

    b0 = 9_856_800                                    # an era boundary (3600 grid)
    one = obs(b0 + 10, 0.92)
    assert one["era_boundary"] == b0 and one["meets_threshold"]
    assert not RA.readiness([], one)["readiness_notification"]          # one boundary only
    two = obs(b0 + 3600 + 5, 0.91)
    r = RA.readiness([one], two)
    assert r["readiness_notification"] and r["boundaries"] == [b0 + 3600, b0]
    assert r["activation"] == "manual_only" and r["automatic_activation"] is False
    assert not two["consideration_threshold_met"]                       # 91% < 95%
    # a missed boundary restarts the count
    assert not RA.readiness([one], obs(b0 + 7200, 0.99))["readiness_notification"]
    # a dip below 90% at the previous boundary restarts it too
    assert not RA.readiness([obs(b0, 0.89)], two)["readiness_notification"]
    # the latest observation of a boundary is the one that counts
    assert not RA.readiness([one, obs(b0 + 20, 0.5)], two)["readiness_notification"]
    # 95%+: the consideration level is reported, activation still manual
    hi = obs(b0 + 3600, 0.96)
    assert hi["consideration_threshold_met"] and hi["activation"] == "manual_only"

    # CLI: a --history log across two boundaries; exit 0 = notification due
    def mg(share, path, block):
        path.write_text(json.dumps({v.hotkey: {"stake": v.stake, "validator_permit": v.permit,
                                               "last_update": v.last_update}
                                    for v in _vs(share, block - 100)}))
        return str(path)

    a = tmp_path / "att.json"
    a.write_text(json.dumps(_ATT))
    h = tmp_path / "hist.jsonl"
    base = ["--attestations", str(a), "--history", str(h)]
    assert RA.main([*base, "--metagraph", mg(0.93, tmp_path / "m1.json", b0 + 1),
                    "--block", str(b0 + 1)]) == 1
    assert RA.main([*base, "--metagraph", mg(0.93, tmp_path / "m2.json", b0 + 3601),
                    "--block", str(b0 + 3601)]) == 0
    assert len(h.read_text().splitlines()) == 2
    h.write_text("{\"not\": 1}\n")
    assert RA.main([*base, "--metagraph", mg(0.93, tmp_path / "m3.json", b0 + 1),
                    "--block", str(b0 + 1)]) == 2


def test_q_the_adoption_tool_cannot_activate_or_sign():
    """Structural: the tally never writes config, never signs and never
    touches the arming knobs; its only chain calls are reads."""
    import inspect

    from cascade.laned import registry_adoption as RA

    src = inspect.getsource(RA)
    code = src.split('"""', 2)[2]                     # past the module docstring
    for banned in ("set_weights", "set_reveal_commitment", "set_plain_commitment", "wallet",
                   "report_registry_from_block", "report_registry_ack", "REGISTRY_ACK",
                   "chain.toml", "transfer", "add_stake"):
        assert banned not in code, banned
    calls = set(re.findall(r"client\.(\w+)\(", code))
    assert calls == {"current_block", "validator_stakes"}, calls


def test_m_the_restated_draw_constants_are_the_validators():
    from cascade.eval import lane_d_public_extra as EX
    from cascade.validator import lane_d_public as LP

    assert (EX.PUBLIC_WINDOWS_PER_SOURCE, EX.PUBLIC_MIN_HISTORY, EX.PUBLIC_KEEP_TOTAL) == \
        (LP.PUBLIC_WINDOWS_PER_SOURCE, LP.PUBLIC_MIN_HISTORY, LP.PUBLIC_KEEP_TOTAL)
