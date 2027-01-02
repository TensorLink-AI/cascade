"""Corpus expansion phase 2 (owner 2027-01-02): the extra historical public
sources' builder tools. Snapshot format and reader (numpy only), the
registry, the adapters, the admission checks (licence gate, name screen,
exact + near-duplicate compare, within-source dedup, extension id matching,
contamination metadata). No pyarrow, no torch."""

from __future__ import annotations

import importlib.util
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from cascade.eval import lane_d_public_admit as AD
from cascade.eval import lane_d_public_extra as EX
from cascade.eval import lane_d_public_index as IDX
from cascade.eval.lane_d_public_snapshot import Series, write_snapshot

CLEAR = {"name": "Public domain",
         "collection": {"answer": "yes", "evidence": "bulk files, no key"},
         "commercial_eval": {"answer": "yes", "evidence": "public domain"},
         "derived": {"answer": "yes", "evidence": "public domain"},
         "redistribution": {"answer": "no", "evidence": "we never redistribute"},
         "verdict": "clear"}
CONT = {"chronos3": {"status": "unknown", "evidence": "agency row only", "cutoff": "2025-01-15"}}


def _series(n=6, length=400, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        v = np.cumsum(rng.normal(size=length)) + 100.0
        v[5] = np.nan
        out.append(Series(native_id=f"s{i:02d}", freq="D", start="2000-01-01", values=v))
    return out


def _snapshot(tmp: Path, name="ext_a", **kw) -> tuple[Path, dict]:
    d = tmp / name
    out = write_snapshot(d, source=name, datasets={"dsA": _series(**kw), "dsB": _series(3, 500, 1)},
                         meta={"licence": CLEAR, "contamination": CONT,
                               "domains": {"dsA": "nature", "dsB": "industry"}})
    return d, out


def _registry(tmp: Path, entries: list[dict]) -> Path:
    lines = ['schema = "lane-d-public-extra/1"']
    for e in entries:
        lines += ["", "[[source]]"]
        for k in ("name", "repo", "revision", "layout", "index_sha256", "files_sha256"):
            lines.append(f"{k} = {json.dumps(e[k])}")
        lines += [f"n_series = {e['n_series']}", f"total_values = {e['total_values']}",
                  f"domains = {{ {', '.join(f'{json.dumps(k)} = {json.dumps(v)}' for k, v in e['domains'].items())} }}"]
        lines += ["", "[source.licence]", f"name = {json.dumps(e['licence']['name'])}",
                  f"verdict = {json.dumps(e['licence']['verdict'])}"]
        for c in EX.LICENCE_COLUMNS:
            cell = e["licence"][c]
            lines.append(f"{c} = {{ answer = {json.dumps(cell['answer'])}, "
                         f"evidence = {json.dumps(cell['evidence'])} }}")
        lines += ["", "[source.contamination]"]
        for m, r in e["contamination"].items():
            lines.append(f"{m} = {{ status = {json.dumps(r['status'])}, "
                         f"evidence = {json.dumps(r['evidence'])}, cutoff = {json.dumps(r['cutoff'])} }}")
    p = tmp / "public_extra_sources.toml"
    p.write_text("\n".join(lines) + "\n")
    return p


def entry_for(snap: Path, out: dict, name="ext_a", licence=None) -> dict:
    return {"name": name, "repo": f"private:{name}", "revision": out["files_sha256"],
            "layout": "f64_concat", "index_sha256": out["manifest"]["index_sha256"],
            "files_sha256": out["files_sha256"], "n_series": out["n_series"],
            "total_values": out["total_values"], "domains": {"dsA": "nature"},
            "licence": licence or CLEAR, "contamination": CONT}


@pytest.fixture
def registered(tmp_path, monkeypatch):
    snap, out = _snapshot(tmp_path)
    reg = _registry(tmp_path, [entry_for(snap, out)])
    monkeypatch.setattr(EX, "REGISTRY_PATH", reg)
    return snap, out


# ── snapshot + registry ───────────────────────────────────────────────────
def test_snapshot_is_content_addressed_and_reproducible(tmp_path):
    a, oa = _snapshot(tmp_path / "1")
    b, ob = _snapshot(tmp_path / "2")
    assert oa["files_sha256"] == ob["files_sha256"]
    assert oa["manifest"]["index_sha256"] == ob["manifest"]["index_sha256"]
    assert oa["manifest"]["revision"] == oa["files_sha256"]
    c, oc = _snapshot(tmp_path / "3", seed=9)
    assert oc["files_sha256"] != oa["files_sha256"]
    with pytest.raises(ValueError, match="empty directory"):
        write_snapshot(a, source="ext_a", datasets={"x": _series()}, meta={})


def test_registered_snapshot_reads_through_the_pinned_reader(registered):
    snap, out = registered
    assert IDX.get_source("ext_a").layout == "f64_concat"
    rows = list(IDX.iter_index(snap / "index"))
    assert len(rows) == out["n_series"] == 9
    src = _series()[0].values
    got = IDX.read_series(snap, rows[0], source="ext_a")
    assert got.shape == (1, src.size)
    assert np.array_equal(np.isnan(got[0]), np.isnan(src))
    assert np.allclose(got[0][np.isfinite(src)], src[np.isfinite(src)])


def test_a_snapshot_that_is_not_the_pinned_one_is_refused(tmp_path, monkeypatch):
    snap, out = _snapshot(tmp_path)
    e = entry_for(snap, out)
    e["index_sha256"] = "0" * 64
    monkeypatch.setattr(EX, "REGISTRY_PATH", _registry(tmp_path, [e]))
    with pytest.raises(ValueError, match="pinned snapshot"):
        list(IDX.iter_index(snap / "index"))


def test_registry_rejects_bad_entries(tmp_path):
    snap, out = _snapshot(tmp_path)
    good = entry_for(snap, out)
    EX.parse_registry(_registry(tmp_path, [good]).read_text())
    for bad, msg in ((dict(good, revision="1" * 64), "revision"),
                     (dict(good, name="rmisc"), "name"),
                     (dict(good, repo="hf:x"), "repo"),
                     (dict(good, licence=dict(CLEAR, derived={"answer": "unclear",
                                                              "evidence": "x"})), "clear")):
        with pytest.raises(EX.ExtraRegistryError, match=msg):
            EX.parse_registry(_registry(tmp_path, [bad]).read_text())
    hold = dict(good, licence=dict(CLEAR, verdict="hold",
                                   derived={"answer": "unclear", "evidence": "x"}))
    assert EX.parse_registry(_registry(tmp_path, [hold]).read_text())["ext_a"].licence[
        "verdict"] == "hold"


def test_the_real_draw_and_window_builder_run_on_a_snapshot(registered):
    from cascade.validator.lane_d_public import build_window, draw_public

    snap, _out = registered
    d = draw_public(snap / "index", source="ext_a", boundary_block_hash="0x" + "cd" * 32,
                    horizon=64, bands=("short", "medium", "long"), max_horizon=2048)
    assert d["windows"] and d["n_series"] == 9
    assert len({w["series_id"] for w in d["windows"]}) == len(d["windows"])   # one per series
    rows = {r["series_id"]: r for r in IDX.iter_index(snap / "index")}
    for w in d["windows"]:
        win, why = build_window(IDX.read_series(snap, rows[w["series_id"]], source="ext_a"), w,
                                block_hash="0x" + "cd" * 32, max_channels=32)
        assert why is None and win["source"] == "ext_a"


# ── adapters ──────────────────────────────────────────────────────────────
def test_statcan_adapter_reads_monthly_vectors_and_drops_constants(tmp_path):
    from cascade.eval.lane_d_public_adapters import statcan_zip

    raw = tmp_path / "raw" / "12345678-eng.zip"
    raw.parent.mkdir()
    rows = ["REF_DATE,GEO,VECTOR,VALUE"]
    for y in range(2000, 2003):
        for m in range(1, 13):
            rows.append(f"{y}-{m:02d},Canada,v1,{y * 12 + m}")
            rows.append(f"{y}-{m:02d},Canada,v2,5")
    rows.append("2003-01,Canada,v1,")
    with zipfile.ZipFile(raw, "w") as z:
        z.writestr("12345678.csv", "\n".join(rows) + "\n")
    got, dropped = statcan_zip([raw])
    ss = got["statcan_12345678"]
    assert [s.native_id for s in ss] == ["v1"] and ss[0].start == "2000-01-01"
    assert ss[0].values.size == 36 and dropped["statcan_12345678"]["constant"] == 1


def test_eurostat_adapter_drops_excluded_countries(tmp_path):
    from cascade.eval.lane_d_public_adapters import eurostat_weekly_tsv

    p = tmp_path / "demo_r_mwk_ts.tsv"
    head = "freq,sex,unit,geo\\TIME_PERIOD\t" + "\t".join(f"2020-W{w:02d} " for w in range(1, 6))
    p.write_text(head + "\nW,T,NR,FR\t1 \t2 p\t: \t4 \t5 \nW,T,NR,UK\t1 \t2 \t3 \t4 \t5 \n")
    got, dropped = eurostat_weekly_tsv([p])
    ss = got["eurostat_demo_r_mwk_ts"]
    assert [s.native_id for s in ss] == ["W.T.NR.FR"]
    assert np.isnan(ss[0].values[2]) and ss[0].values[1] == 2.0 and ss[0].start == "2019-12-30"
    assert dropped["eurostat_demo_r_mwk_ts"]["excluded_geo_rows"] == 1


def test_neso_adapter_maps_gb_local_days_to_a_utc_half_hour_grid(tmp_path):
    from cascade.eval.lane_d_public_adapters import neso_demand_csv

    p = tmp_path / "demand.csv"
    lines = ["SETTLEMENT_DATE,SETTLEMENT_PERIOD,ND"]
    # 2024-03-31 (spring forward: 46 periods) then 2024-04-01 (48)
    lines += [f"2024-03-31,{sp},{1000 + sp}" for sp in range(1, 47)]
    lines += [f"2024-04-01,{sp},{2000 + sp}" for sp in range(1, 49)]
    p.write_text("\n".join(lines) + "\n")
    got, _ = neso_demand_csv([p])
    s = got["neso_historic_demand"][0]
    assert s.values.size == 46 + 48 and np.isfinite(s.values).all()   # contiguous in UTC
    assert s.start == "2024-03-31T00:00Z"


# ── admission checks ──────────────────────────────────────────────────────
def test_licence_gate_needs_the_first_three_columns():
    assert AD.licence_gate(CLEAR) == ("clear", [])
    v, why = AD.licence_gate(dict(CLEAR, commercial_eval={"answer": "conditional",
                                                           "evidence": "EU rows only"}))
    assert v == "hold" and "commercial_eval" in why[0]


def test_name_screen_matches_tokens_not_substrings():
    hits = AD.name_screen(["cdc_fluview_ilinet", "usgs_dv_discharge", "statcan_16100047"],
                          {"gift": ["cdc_fluview_ilinet", "saugeenday"], "lotsa": ["us_births"]})
    assert [(h["name"], h["corpus"]) for h in hits] == [("cdc_fluview_ilinet", "gift")]


def _script_module():
    p = Path(__file__).resolve().parents[2] / "scripts" / "laned_rmisc_allowlist.py"
    spec = importlib.util.spec_from_file_location("laned_rmisc_allowlist", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_exact_hashes_are_the_rmisc_allow_list_hashes():
    x = np.cumsum(np.random.default_rng(3).normal(size=2000))
    assert np.array_equal(AD.exact_hashes(x), _script_module().kgram_hashes(x, 16, 32))


def test_near_compare_finds_rescaled_and_resampled_copies_but_not_strangers():
    rng = np.random.default_rng(5)
    base = np.cumsum(rng.normal(size=3000)) + 50.0
    daily = base.reshape(-1, 24).sum(axis=1)
    cand = {"scaled": base * 0.0283168 + 7.0,          # cfs -> m3/s plus an offset
            "resampled": daily,                          # a daily copy of an hourly series
            "stranger": np.cumsum(rng.normal(size=3000))}
    res = AD.compare(cand, {"orig": base})["series"]
    assert res["scaled"]["overlap"] and res["scaled"]["exact_hit"] == 0.0
    assert res["resampled"]["overlap"]
    assert not res["stranger"]["overlap"]


def test_self_dedup_drops_exact_and_near_duplicates():
    rng = np.random.default_rng(7)
    a = np.cumsum(rng.normal(size=1500))
    got = AD.self_dedup({"a": a, "b": a.copy(), "c": 2.0 * a + 1.0,
                         "d": np.cumsum(rng.normal(size=1500))})
    assert got["keep"] == ["a", "d"] and got["exact"] == {"b": "a"} and got["near"] == {"c": "a"}


def test_extension_match_confirms_the_common_period():
    old = np.arange(100.0)
    new = np.concatenate([np.arange(50.0, 100.0), np.arange(100.0, 130.0)])
    got = AD.extension_match({"n1": (50, new), "n2": (0, new)},
                             {"o1": (0, old)}, {"n1": "o1", "n2": "o1", "n3": "o9"})
    assert got["n1"]["verdict"] == "matched" and got["n1"]["new_after"] == 30
    assert got["n2"]["verdict"] == "mismatch" and got["n3"]["verdict"] == "missing"


def test_contamination_records_need_status_and_evidence():
    assert AD.check_contamination(CONT) == []
    assert AD.check_contamination({"m": {"status": "clean", "evidence": "x"}})


def test_low_information_windows_never_make_an_overlap():
    rng = np.random.default_rng(11)
    zeros = np.concatenate([np.zeros(300), rng.poisson(3, 200).astype(float)])
    steps = np.repeat(np.round(rng.normal(5, 1, 40), 1), 8)            # a rounded step series
    other = np.concatenate([np.zeros(250), rng.poisson(2, 250).astype(float)])
    res = AD.compare({"zeros": zeros, "steps": steps},
                     {"other": other, "steps2": np.repeat(np.round(rng.normal(5, 1, 40), 1), 8)})
    assert not res["series"]["zeros"]["overlap"] and not res["series"]["steps"]["overlap"]


# ── phase 3 (owner 2027-01-02): repairs never fill; USGS OGC files ─────────
def _script():
    p = Path(__file__).resolve().parents[2] / "scripts" / "laned_public_admit.py"
    spec = importlib.util.spec_from_file_location("laned_public_admit", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_repairs_cut_and_never_fill():
    from types import SimpleNamespace

    sc = _script()
    v = np.array([0, 0, 0, 5, 6, np.nan, 7, 8, 9, 10, np.nan, 1.0])
    s = Series(native_id="x", freq="D", start="2020-01-01", values=v)
    both = sc._repair(s, SimpleNamespace(trim_leading_zeros=True, longest_run=True))
    assert both.values.tolist() == [7, 8, 9, 10] and both.start == "2020-01-07"
    z = sc._repair(s, SimpleNamespace(trim_leading_zeros=True, longest_run=False))
    assert z.start == "2020-01-04" and np.isnan(z.values[2]) and z.values.size == 9   # kept as NaN
    m = Series(native_id="m", freq="M", start="2019-11-01", values=np.array([np.nan, 1.0, 2.0]))
    assert sc._repair(m, SimpleNamespace(trim_leading_zeros=False, longest_run=True)).start == \
        "2019-12-01"
    h = Series(native_id="h", freq="30min", start="2024-03-31T23:30Z", values=np.array([np.nan, 1.0, 2.0]))
    assert sc._repair(h, SimpleNamespace(trim_leading_zeros=False, longest_run=True)).start == \
        "2024-04-01T00:00Z"
    assert sc._repair(Series("n", "D", "2020-01-01", np.array([np.nan])),
                      SimpleNamespace(trim_leading_zeros=False, longest_run=True)) is None


def test_usgs_adapter_reads_ogc_csv_and_gz_rdb_and_prefers_rdb(tmp_path):
    import gzip

    from cascade.eval.lane_d_public_adapters import usgs_dv_rdb

    rdb = ("#\nagency_cd\tsite_no\tdatetime\t1_00060_00003\t1_00060_00003_cd\n5s\t15s\t20d\t14n\t10s\n"
           "USGS\t01\t2020-01-01\t5\tA\nUSGS\t01\t2020-01-03\t7\tP\n")
    with gzip.open(tmp_path / "b.rdb.gz", "wt") as fh:
        fh.write(rdb)
    (tmp_path / "USGS-01.csv").write_text("x,y,time,value,approval_status\n,,2020-01-01,99,Approved\n")
    (tmp_path / "USGS-02.csv").write_text("x,y,time,value,approval_status,qualifier\n"
                                          ",,2020-01-02,3,Approved,\n,,2020-01-01,2,Provisional,\n")
    got, dropped = usgs_dv_rdb(sorted(tmp_path.iterdir()))
    ss = {s.native_id: s for s in got["usgs_dv_discharge"]}
    assert ss["USGS-01"].values.tolist()[0] == 5.0 and np.isnan(ss["USGS-01"].values[1])
    assert ss["USGS-02"].values.tolist() == [2.0, 3.0] and ss["USGS-02"].start == "2020-01-01"
    assert dropped["usgs_dv_discharge"]["provisional_points"] == 2


def test_long_csv_spec_adapter_business_days_and_filters(tmp_path):
    from cascade.eval.lane_d_public_adapters import long_csv

    p = tmp_path / "x.csv"
    p.write_text("record_date,account_type,close_today_bal,note\n"
                 "2024-01-05,A,1,x\n2024-01-08,A,2,x\n2024-01-09,A,,x\n2024-01-10,A,4,x\n"
                 "2024-01-05,B,9,x\n2024-01-08,B,8,x\n2024-01-08,B,7,x\n2024-01-06,A,99,x\n")
    spec = {"dataset": "t_ocb", "time_col": "record_date", "time_kind": "iso_date", "freq": "B",
            "id_cols": ["account_type"], "value_cols": ["close_today_bal"], "filters": {"note": ["x"]}}
    got, dropped = long_csv([p], spec)
    ss = {s.native_id: s for s in got["t_ocb"]}
    a = ss["A"]
    assert a.freq == "B" and a.start == "2024-01-05"        # Saturday 2024-01-06 has no business day
    assert a.values.tolist()[:2] == [1.0, 2.0] and np.isnan(a.values[2]) and a.values[3] == 4.0
    assert ss["B"].values.tolist() == [9.0, 8.0] and dropped["t_ocb"]["repeated_keys"] == 1


def test_rba_fed_ons_adapters(tmp_path):
    from cascade.eval.lane_d_public_adapters import fed_ipdisk, ons_dataset_csv, rba_wide_csv

    (tmp_path / "d2-data.csv").write_text(
        "Title,Credit,Other\nFrequency,Monthly,Monthly\nSource,RBA,ABS\nSeries ID,DLCACS,XOTHER\n"
        "31-Jan-2020,1.5,9\n29-Feb-2020,1.6,9\n31-Mar-2020,1.8,9\n")
    got, dr = rba_wide_csv([tmp_path / "d2-data.csv"])
    assert [s.native_id for s in got["rba_d2"]] == ["DLCACS"] and dr["rba_d2"]["third_party_columns"] == 1
    assert got["rba_d2"][0].start == "2020-01-01" and got["rba_d2"][0].values.tolist() == [1.5, 1.6, 1.8]
    (tmp_path / "ip_nsa.txt").write_text('"B50001" 2019 1 2 3 4 5 6 7 8 9 10 11 12\n'
                                         '"B50001" 2020 13 14\n')
    f = fed_ipdisk([tmp_path / "ip_nsa.txt"])[0]["fed_g17_ip_nsa"][0]
    assert f.values.size == 14 and f.values[-1] == 14.0 and f.start == "2019-01-01"
    (tmp_path / "diop.csv").write_text('"Title","IoP"\n"CDID","K222"\n"1948","50"\n'
                                       '"1948 JAN","1.0"\n"1948 FEB","2.0"\n"1948 Q1","3"\n')
    o = ons_dataset_csv([tmp_path / "diop.csv"])[0]["ons_diop"][0]
    assert o.native_id == "K222" and o.values.tolist() == [1.0, 2.0] and o.start == "1948-01-01"


def test_eurostat_allowlist_and_monthly(tmp_path):
    from cascade.eval.lane_d_public_adapters import eurostat_weekly_tsv

    p = tmp_path / "sts_trtu_m.tsv"
    p.write_text("freq,indic_bt,nace_r2,s_adj,unit,geo\\TIME_PERIOD\t2020-01 \t2020-02 \t2020-03 \n"
                 "M,VOL,G47,SCA,I21,DE\t1 \t2 p\t3 \nM,VOL,G47,SCA,I21,US\t1 \t2 \t3 \n"
                 "M,VOL,G47,SCA,I21,EU27_2020\t4 \t5 \t6 \n")
    got, dr = eurostat_weekly_tsv([p])
    ss = {s.native_id: s for s in got["eurostat_sts_trtu_m"]}
    assert sorted(ss) == ["M.VOL.G47.SCA.I21.DE", "M.VOL.G47.SCA.I21.EU27_2020"]
    assert ss["M.VOL.G47.SCA.I21.DE"].freq == "M" and ss["M.VOL.G47.SCA.I21.DE"].start == "2020-01-01"
    assert dr["eurostat_sts_trtu_m"]["excluded_geo_rows"] == 1


# ── owner 2027-01-02: reserved holdout + per_item licences ─────────────────
def test_a_reserved_holdout_dataset_is_refused_by_registry_and_builder(tmp_path, monkeypatch):
    """A holdout dataset (its name's sha256 or its snapshot pins listed in
    data/lane_d/holdout_reserve.toml) never enters ordinary scoring: the
    registry parser refuses it and the builder will not build or register it."""
    import hashlib
    import subprocess
    import sys

    snap, out = _snapshot(tmp_path, name="ext_held")
    reserve = tmp_path / "holdout_reserve.toml"
    head = 'schema = "lane-d-holdout-reserve/1"\n'
    reserve.write_text(head + f'sha256 = ["{hashlib.sha256(b"ext_held").hexdigest()}"]\n')
    monkeypatch.setattr(EX, "HOLDOUT_PATH", reserve)
    e = entry_for(snap, out, name="ext_held")
    with pytest.raises(EX.ExtraRegistryError, match="reserved holdout"):
        EX.parse_registry(_registry(tmp_path, [e]).read_text())
    # by pin too, under any name
    reserve.write_text(head + f'sha256 = ["{out["files_sha256"]}"]\n')
    with pytest.raises(EX.ExtraRegistryError, match="reserved holdout"):
        EX.parse_registry(_registry(tmp_path, [e]).read_text())
    # the release's reserve parses and blocks none of the release's registry sources
    release = Path(EX.__file__).resolve().parents[2] / "data" / "lane_d" / "holdout_reserve.toml"
    assert EX.holdout_hashes(release)
    assert not any(EX.holdout_reserved(n, x.files_sha256, x.index_sha256, path=release)
                   for n, x in EX.parse_registry((release.parent / "public_extra_sources.toml")
                                                 .read_text()).items())
    # the builder CLI refuses a reserved source name (the real release reserve)
    script = Path(EX.__file__).resolve().parents[2] / "scripts" / "laned_public_admit.py"
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps({"licence": CLEAR, "contamination": CONT}))
    r = subprocess.run([sys.executable, str(script), "build", "--adapter", "noaa_monthly_csv",
                        "--source", "hold_rki_are", "--meta", str(meta), "--out",
                        str(tmp_path / "o"), "--raw", str(tmp_path)],
                       capture_output=True, text=True)
    assert r.returncode == 2 and "reserved holdout" in r.stderr
    assert not (tmp_path / "o").exists()


def test_extra_sources_enter_a_source_registry_per_item(registered):
    """Owner 2027-01-02: licences stay per_item while unverified."""
    from tests.accept.w7a.pub import index_only

    snap, _out = registered
    idx = {**index_only(snap.parent / "base"), "ext_a": str(snap / "index")}
    doc = EX.build_registry(idx, publications={})
    lic = {s["name"]: s["licence"] for s in doc["sources"]}
    assert {k: v["class"] for k, v in lic.items()} == \
        {"gift_eval_pretrain": "per_item", "rmisc": "per_item", "ext_a": "per_item"}
    assert "pending owner verification" in lic["ext_a"]["name"]
    with pytest.raises(ValueError, match="licence class"):
        EX.build_registry(idx, licences={"ext_a": ("per_item", "x")}, publications={})
