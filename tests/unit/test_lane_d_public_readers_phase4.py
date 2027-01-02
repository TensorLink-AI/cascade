"""Phase-4 publisher readers (owner 2027-01-02, corpus expansion towards 20
independent publishers; builder side only, nothing reward-affecting):
``jsonstat2`` (PxWeb: Statistics Sweden / Finland / Norway / Slovenia),
``insee_sdmx_xml`` (INSEE BDM), ``ine_tempus_json`` (INE Spain),
``cbs_odata_json`` (Statistics Netherlands) and ``sdmx_csv`` (ECB).

Each reader gives exactly the series ``long_csv`` gives for the same points
(the shared tail), keeps genuine missingness (null / NaN stay NaN, never
filled), and only reads the files its spec names (fetch metadata is never
parsed). The 19 registry sources built from the private raw files with these
readers have byte-identical ``values.f64`` / ``series.json`` to their earlier
``long_csv`` builds (checked on the builder, OPSLOG 2027-01-02)."""

from __future__ import annotations

import csv
import json
import math

import numpy as np
import pytest

from cascade.eval import lane_d_public_adapters as A


def _by_id(res, ds):
    return {s.native_id: s for s in res[0][ds]}


def _long_csv(tmp_path, rows, freq="M", ds="d"):
    p = tmp_path / "long.csv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["entity", "date", "value"])
        w.writerows(rows)
    return A.long_csv([p], {"dataset": ds, "time_col": "date", "time_kind": "iso_date",
                            "freq": freq, "id_cols": ["entity"], "value_cols": ["value"]})


def _same(a, b):
    assert sorted(a) == sorted(b)
    for k in a:
        assert a[k].start == b[k].start and a[k].freq == b[k].freq
        assert np.array_equal(a[k].values, b[k].values, equal_nan=True)


# ── json-stat 2 ───────────────────────────────────────────────────────────
def _jsonstat(tmp_path, value, name="t.json"):
    d = {"version": "2.0", "class": "dataset", "id": ["Ind", "Tid"], "size": [2, 4],
         "dimension": {"Ind": {"category": {"index": {"A|x": 0, "B": 1}}},
                       "Tid": {"category": {"index": {"2020M11": 0, "2020M12": 1,
                                                      "2021M01": 2, "2021M02": 3}}}},
         "value": value}
    (tmp_path / name).write_text(json.dumps(d))
    (tmp_path / (name[:-5] + ".meta.json")).write_text('{"url": "x"}')
    return tmp_path / name


def test_jsonstat2_matches_long_csv_and_keeps_nulls(tmp_path):
    p = _jsonstat(tmp_path, [1.0, None, 3.0, 4.0, 5.0, 6.0, 7.0, 9.0])
    got = A.jsonstat2([p, tmp_path / "t.meta.json"],
                      {"dataset": "d", "freq": "M", "time_dim": "Tid", "files": "t.json"})
    s = _by_id(got, "d")
    assert sorted(s) == ["A_x", "B"]
    assert s["A_x"].start == "2020-11-01" and math.isnan(s["A_x"].values[1])
    ref = _long_csv(tmp_path, [["A|x", "2020-11-01", "1.0"], ["A|x", "2020-12-01", ""],
                               ["A|x", "2021-01-01", "3.0"], ["A|x", "2021-02-01", "4.0"],
                               ["B", "2020-11-01", "5.0"], ["B", "2020-12-01", "6.0"],
                               ["B", "2021-01-01", "7.0"], ["B", "2021-02-01", "9.0"]])
    _same(s, _by_id(ref, "d"))


def test_jsonstat2_sparse_values_and_bad_time_code(tmp_path):
    p = _jsonstat(tmp_path, {"0": 1.0, "2": 2.0, "3": 5.0, "4": 1.0, "5": 2.0})
    s = _by_id(A.jsonstat2([p], {"dataset": "d", "freq": "M", "time_dim": "Tid"}), "d")
    assert math.isnan(s["A_x"].values[1]) and s["B"].values.size == 2
    with pytest.raises(ValueError):
        A.jsonstat2([p], {"dataset": "d", "freq": "M", "time_dim": "Ind"})


# ── INSEE SDMX XML ────────────────────────────────────────────────────────
XML = """<?xml version='1.0' encoding='UTF-8'?>
<message:StructureSpecificData xmlns:message="http://www.sdmx.org/resources/sdmxml/schemas/v2_1/message">
<message:DataSet>
<Series IDBANK="001" FREQ="M" CORRECTION="BRUT"><Obs TIME_PERIOD="2024-03" OBS_VALUE="3.5"/>
<Obs TIME_PERIOD="2024-02" OBS_VALUE="NaN"/><Obs TIME_PERIOD="2024-01" OBS_VALUE="1.5"/></Series>
<Series IDBANK="002" FREQ="M" CORRECTION="CVS-CJO"><Obs TIME_PERIOD="2024-01" OBS_VALUE="9"/>
<Obs TIME_PERIOD="2024-02" OBS_VALUE="8"/></Series>
<Series IDBANK="003" FREQ="A" CORRECTION="BRUT"><Obs TIME_PERIOD="2024" OBS_VALUE="9"/></Series>
</message:DataSet></message:StructureSpecificData>
"""


def test_insee_filters_and_nan_stays_missing(tmp_path):
    p = tmp_path / "IPI.xml"
    p.write_text(XML)
    s = _by_id(A.insee_sdmx_xml([p], {"dataset": "d", "freq": "M",
                                      "filters": {"FREQ": "M", "CORRECTION": "BRUT"}}), "d")
    assert list(s) == ["001"]
    assert s["001"].start == "2024-01-01" and s["001"].values[0] == 1.5
    assert math.isnan(s["001"].values[1]) and s["001"].values[2] == 3.5


# ── INE Spain ─────────────────────────────────────────────────────────────
def _ine(tmp_path):
    rows = [{"COD": "IPI1", "Nombre": "National. Industry total. Index. ",
             "Data": [{"Anyo": 2024, "T3_Periodo": "M01", "Valor": 1.0},
                      {"Anyo": 2024, "T3_Periodo": "M03", "Valor": 3.0},
                      {"Anyo": 2024, "T3_Periodo": "M02", "Valor": None}]},
            {"COD": "IPI2", "Nombre": "National. Industry total. Annual variation rate. ",
             "Data": [{"Anyo": 2024, "T3_Periodo": "M01", "Valor": 9.0},
                      {"Anyo": 2024, "T3_Periodo": "M02", "Valor": 8.0}]},
            {"COD": "TV1", "Nombre": "Bus. Ceuta. Passengers transported. ",
             "Data": [{"Anyo": 2024, "T3_Periodo": "M01", "Valor": 5.0},
                      {"Anyo": 2024, "T3_Periodo": "M02", "Valor": 6.0}]},
            {"COD": "TV2", "Nombre": "Bus. Ceuta. Annual variation. ",
             "Data": [{"Anyo": 2024, "T3_Periodo": "M01", "Valor": 5.0},
                      {"Anyo": 2024, "T3_Periodo": "M02", "Valor": 7.0}]}]
    p = tmp_path / "t1.json"
    p.write_text(json.dumps(rows))
    return p


def test_ine_keeps_levels_drops_variation_rates(tmp_path):
    spec = {"dataset": "d", "freq": "M", "keep_suffix": ["Index"],
            "keep_contains": ["Passengers transported"], "drop_contains_ci": ["variation"]}
    s = _by_id(A.ine_tempus_json([_ine(tmp_path)], spec), "d")
    assert sorted(s) == ["IPI1", "TV1"]
    assert s["IPI1"].start == "2024-01-01" and math.isnan(s["IPI1"].values[1])


# ── CBS OData ─────────────────────────────────────────────────────────────
def test_cbs_monthly_rows_only_one_series_per_measure(tmp_path):
    d = {"columns": "Branch,Periods,Production_1,Turnover_4",
         "rows": [{"Branch": " 305700", "Periods": "2005MM01", "Production_1": 1.0, "Turnover_4": 2.0},
                  {"Branch": " 305700", "Periods": "2005MM02", "Production_1": None, "Turnover_4": 3.0},
                  {"Branch": " 305700", "Periods": "2005MM03", "Production_1": 4.0, "Turnover_4": 5.0},
                  {"Branch": " 305700", "Periods": "2005KW01", "Production_1": 99.0, "Turnover_4": 99.0}]}
    p = tmp_path / "85806ENG.json"
    p.write_text(json.dumps(d))
    s = _by_id(A.cbs_odata_json([p], {"dataset": "d", "freq": "M"}), "d")
    assert sorted(s) == ["305700_Production_1", "305700_Turnover_4"]
    assert math.isnan(s["305700_Production_1"].values[1])
    assert 99.0 not in s["305700_Turnover_4"].values


# ── SDMX-CSV (ECB) ────────────────────────────────────────────────────────
def test_sdmx_csv_weekly_iso_monday_grid_matches_long_csv(tmp_path):
    p = tmp_path / "ilm.csv"
    p.write_text("KEY,FREQ,TIME_PERIOD,OBS_VALUE\n"
                 "ILM.W.X,W,2020-W53,1\nILM.W.X,W,2021-W01,\nILM.W.X,W,2021-W02,3\n"
                 "ILM.W.Y,W,2021-W01,4\nILM.W.Y,W,2021-W02,5\n")
    s = _by_id(A.sdmx_csv([p], {"dataset": "d", "freq": "W"}), "d")
    assert s["ILM.W.X"].start == "2020-12-28" and math.isnan(s["ILM.W.X"].values[1])
    ref = _long_csv(tmp_path, [["ILM.W.X", "2020-12-28", "1"], ["ILM.W.X", "2021-01-04", ""],
                               ["ILM.W.X", "2021-01-11", "3"], ["ILM.W.Y", "2021-01-04", "4"],
                               ["ILM.W.Y", "2021-01-11", "5"]], freq="W")
    _same(s, _by_id(ref, "d"))
    with pytest.raises(ValueError):
        A.sdmx_csv([p], {"dataset": "d", "freq": "M"})


def test_readers_are_registered_as_spec_adapters():
    for k in ("jsonstat2", "insee_sdmx_xml", "ine_tempus_json", "cbs_odata_json", "sdmx_csv"):
        assert k in A.SPEC_ADAPTERS and k in A.__all__
