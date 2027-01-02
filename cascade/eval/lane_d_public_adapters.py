"""Parsers from publishers' download files to snapshot series (owner
2027-01-02, corpus expansion phase 2). Builder side, stdlib + numpy.

Downloaded files are untrusted DATA: every adapter only parses text (csv /
tsv / zip members); nothing is imported or executed from them. Each adapter
returns ``{dataset: [Series]}`` on a regular grid (missing = NaN, leading /
trailing missing trimmed, all-missing and constant series dropped by
:func:`finish`) plus a per-dataset count of what it dropped.

Adapters (``ADAPTERS``):

- ``statcan_zip``: a Statistics Canada full-table CSV zip (WDS
  ``getFullTableDownloadCSV``); monthly ``REF_DATE`` only; series =
  ``VECTOR``; one dataset per table (``statcan_<pid>``).
- ``usgs_dv_rdb``: USGS daily values (RDB), parameter 00060 statistic 00003;
  series = ``USGS-<site>``; one dataset ``usgs_dv_discharge``. Points with a
  provisional (``P``) qualifier are kept as values but counted.
- ``eurostat_weekly_tsv``: an Eurostat SDMX-TSV weekly table (``demo_r_mwk_*``);
  series = the dimension key; ISO-week grid; rows of countries whose data
  Eurostat excludes from reuse (:data:`EUROSTAT_EXCLUDED_GEO`) are dropped.
- ``neso_demand_csv``: NESO historic demand CSVs (half-hourly settlement
  periods, GB local days mapped to a UTC half-hour grid); one series per
  value column.
- ``melbourne_hourly_csv``: City of Melbourne pedestrian counting system
  export (``location_id, sensing_date, hourday, pedestriancount``); series =
  location; local wall-clock hour grid.
- ``noaa_monthly_csv``: NOAA CO-OPS ``monthly_mean`` CSVs, one file per
  station named ``<station>.csv``; series = the MSL column.
"""

from __future__ import annotations

import csv
import io
import math
import re
import zipfile
from collections.abc import Callable, Iterable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np

from .lane_d_public_snapshot import Series, trim_missing

# Eurostat copyright notice: data of countries other than EU Member States,
# EFTA, acceding and candidate countries cannot be reused commercially; the
# weekly-deaths tables carry these (demomwk metadata). Aggregates (EU27_2020
# etc.) are Eurostat's own.
EUROSTAT_EXCLUDED_GEO = ("UK", "AM", "AD", "GE")


def _num(x: str) -> float:
    x = (x or "").strip()
    if not x:
        return math.nan
    try:
        return float(x)
    except ValueError:
        return math.nan


def finish(found: dict[str, dict[str, Series]]) -> tuple[dict[str, list[Series]], dict]:
    """Drop constant series; ``({dataset: [Series]}, {dataset: {constant}})``."""
    out, dropped = {}, {}
    for ds, ss in sorted(found.items()):
        keep, const = [], 0
        for s in ss.values():
            f = s.values[np.isfinite(s.values)]
            if f.size == 0 or float(f.max()) == float(f.min()):
                const += 1
                continue
            keep.append(s)
        out[ds] = keep
        dropped[ds] = {"constant": const}
    return out, dropped


def _grid(points: dict[int, float], step_start: Callable[[int], str], native: str,
          freq: str) -> Series | None:
    a, b = min(points), max(points)
    v = np.full(b - a + 1, np.nan)
    for k, x in points.items():
        v[k - a] = x
    t = trim_missing(v)
    if t is None:
        return None
    i0, arr = t
    return Series(native_id=native, freq=freq, start=step_start(a + i0), values=arr[0])


# ── Statistics Canada ──────────────────────────────────────────────────────
def statcan_zip(paths: Iterable[Path]) -> tuple[dict, dict]:
    found: dict[str, dict[str, Series]] = {}
    for p in paths:
        pid = re.sub(r"\D", "", Path(p).stem)[:8]
        ser: dict[str, dict[int, float]] = {}
        with zipfile.ZipFile(p) as z, z.open(f"{pid}.csv") as fh:
            for r in csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8-sig")):
                v, ref = r.get("VECTOR"), r.get("REF_DATE") or ""
                if not v or len(ref) != 7 or ref[4] != "-":
                    continue
                k = int(ref[:4]) * 12 + int(ref[5:7]) - 1
                ser.setdefault(v, {})[k] = _num(r.get("VALUE", ""))
        ds = f"statcan_{pid}"
        out = {}
        for vec, pts in ser.items():
            s = _grid(pts, lambda k: f"{k // 12:04d}-{k % 12 + 1:02d}-01", vec, "M")
            if s is not None:
                out[vec] = s
        found[ds] = out
    return finish(found)


# ── USGS daily values ──────────────────────────────────────────────────────
def usgs_dv_rdb(paths: Iterable[Path]) -> tuple[dict, dict]:
    out: dict[str, Series] = {}
    prov: dict[str, int] = {}
    for p in paths:     # a site's block sits in one file: each file is gridded on its own (memory)
        ser: dict[str, dict[int, float]] = {}
        cols, skip = None, False
        with open(p, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.startswith("#"):
                    continue
                f = line.rstrip("\n").split("\t")
                if f[0] == "agency_cd":
                    cols, skip = f, True
                    continue
                if skip:
                    skip = False
                    continue
                if cols is None or len(f) != len(cols):
                    continue
                vi = [i for i, c in enumerate(cols) if c.endswith("_00060_00003")]
                if not vi:
                    continue
                site = f[1]
                try:
                    k = date.fromisoformat(f[2]).toordinal()
                except ValueError:
                    continue       # a truncated last line
                ser.setdefault(site, {})[k] = _num(f[vi[0]])
                q = f[vi[0] + 1] if vi[0] + 1 < len(f) else ""
                if q.startswith("P"):
                    prov[site] = prov.get(site, 0) + 1
        for site, pts in ser.items():
            s = _grid(pts, lambda k: date.fromordinal(k).isoformat(), f"USGS-{site}", "D")
            if s is not None:
                out[site] = s
        del ser
    res, dropped = finish({"usgs_dv_discharge": out})
    dropped["usgs_dv_discharge"]["provisional_points"] = int(sum(prov.values()))
    return res, dropped


# ── Eurostat weekly (SDMX-TSV) ─────────────────────────────────────────────
def _isoweek_index(label: str) -> int | None:
    m = re.fullmatch(r"(\d{4})-W(\d{2})", label.strip())
    if not m:
        return None
    try:
        d = date.fromisocalendar(int(m.group(1)), int(m.group(2)), 1)
    except ValueError:
        return None
    return (d.toordinal() - 1) // 7     # ordinal 1 (0001-01-01) is a Monday


def eurostat_weekly_tsv(paths: Iterable[Path]) -> tuple[dict, dict]:
    found: dict[str, dict[str, Series]] = {}
    excl: dict[str, int] = {}
    for p in paths:
        ds = "eurostat_" + Path(p).stem.lower()
        out: dict[str, Series] = {}
        excl[ds] = 0
        with open(p, encoding="utf-8") as fh:
            head = fh.readline().rstrip("\n").split("\t")
            dims = head[0].split("\\")[0].split(",")
            weeks = [_isoweek_index(h) for h in head[1:]]
            gi = dims.index("geo") if "geo" in dims else None
            for line in fh:
                f = line.rstrip("\n").split("\t")
                key = f[0].split(",")
                if gi is not None and key[gi] in EUROSTAT_EXCLUDED_GEO:
                    excl[ds] += 1
                    continue
                pts = {}
                for w, cell in zip(weeks, f[1:], strict=False):
                    if w is not None:
                        pts[w] = _num(cell.strip().split(" ")[0].replace(":", ""))
                if not pts:
                    continue
                native = ".".join(key)
                s = _grid(pts, lambda k: date.fromordinal(k * 7 + 1).isoformat(), native, "W-MON")
                if s is not None:
                    out[native] = s
        found[ds] = out
    res, dropped = finish(found)
    for ds in dropped:
        dropped[ds]["excluded_geo_rows"] = excl.get(ds, 0)
    return res, dropped


# ── NESO historic demand ───────────────────────────────────────────────────
def _uk_offset_hours(d: date) -> int:
    """BST (+1) at local midnight of ``d``: from the last Sunday of March to
    the day before the last Sunday of October."""
    def last_sunday(y, m):
        x = date(y, m + 1, 1) - timedelta(days=1) if m < 12 else date(y, 12, 31)
        return x - timedelta(days=(x.weekday() + 1) % 7)
    return 1 if last_sunday(d.year, 3) < d <= last_sunday(d.year, 10) else 0


def neso_demand_csv(paths: Iterable[Path]) -> tuple[dict, dict]:
    ser: dict[str, dict[int, float]] = {}
    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    for p in paths:
        with open(p, encoding="utf-8-sig") as fh:
            rd = csv.DictReader(fh)
            cols = [c for c in (rd.fieldnames or [])
                    if c.upper() not in ("SETTLEMENT_DATE", "SETTLEMENT_PERIOD", "_ID")]
            for r in rd:
                raw = (r.get("SETTLEMENT_DATE") or r.get("settlement_date") or "").strip()
                try:
                    d = (datetime.strptime(raw[:11], "%d-%b-%Y").date() if raw[2:3] == "-"
                         else date.fromisoformat(raw[:10]))
                    sp = int(float(r.get("SETTLEMENT_PERIOD") or r.get("settlement_period")))
                except (ValueError, TypeError):
                    continue
                mid = datetime(d.year, d.month, d.day, tzinfo=UTC) \
                    - timedelta(hours=_uk_offset_hours(d))
                k = int((mid - epoch).total_seconds() // 1800) + sp - 1
                for c in cols:
                    ser.setdefault(c.upper(), {})[k] = _num(r.get(c, ""))
    out = {}
    for c, pts in ser.items():
        s = _grid(pts, lambda k: (epoch + timedelta(minutes=30 * k)).strftime("%Y-%m-%dT%H:%MZ"),
                  c, "30min")
        if s is not None:
            out[c] = s
    return finish({"neso_historic_demand": out})


# ── City of Melbourne pedestrians ──────────────────────────────────────────
def melbourne_hourly_csv(paths: Iterable[Path]) -> tuple[dict, dict]:
    ser: dict[str, dict[int, float]] = {}
    for p in paths:
        with open(p, encoding="utf-8-sig") as fh:
            sample = fh.readline()
            fh.seek(0)
            rd = csv.DictReader(fh, delimiter=";" if sample.count(";") > sample.count(",")
                                else ",")
            for r in rd:
                try:
                    d = date.fromisoformat((r.get("sensing_date") or "")[:10])
                    h = int(r.get("hourday"))
                    loc = str(int(r.get("location_id")))
                except (ValueError, TypeError):
                    continue
                k = d.toordinal() * 24 + h
                x = _num(r.get("pedestriancount", ""))
                cur = ser.setdefault(loc, {})
                if not math.isfinite(x):
                    cur.setdefault(k, math.nan)
                else:   # a repeated local hour (DST) sums
                    cur[k] = x + (cur[k] if math.isfinite(cur.get(k, math.nan)) else 0.0)
    out = {}
    for loc, pts in ser.items():
        s = _grid(pts, lambda k: f"{date.fromordinal(k // 24).isoformat()}T{k % 24:02d}:00",
                  f"location-{loc}", "h")
        if s is not None:
            out[loc] = s
    return finish({"melbourne_pedestrian_hourly": out})


# ── NOAA CO-OPS monthly means ──────────────────────────────────────────────
def noaa_monthly_csv(paths: Iterable[Path]) -> tuple[dict, dict]:
    out = {}
    for p in paths:
        st = Path(p).stem
        pts = {}
        with open(p, encoding="utf-8") as fh:
            rd = csv.reader(fh)
            head = [h.strip() for h in next(rd, [])]
            if "MSL" not in head or "Year" not in head:
                continue
            yi, mi, vi = head.index("Year"), head.index("Month"), head.index("MSL")
            for r in rd:
                try:
                    k = int(r[yi]) * 12 + int(r[mi]) - 1
                except (ValueError, IndexError):
                    continue
                pts[k] = _num(r[vi] if vi < len(r) else "")
        if pts:
            s = _grid(pts, lambda k: f"{k // 12:04d}-{k % 12 + 1:02d}-01", f"NOAA-{st}", "M")
            if s is not None:
                out[st] = s
    return finish({"noaa_coops_monthly_msl": out})


# ── Hugging Face datasets-server rows (exclusion corpora) ──────────────────
def hf_rows_json(paths: Iterable[Path]) -> tuple[dict, dict]:
    """``/rows`` pages of the HF datasets-server (``{"rows": [{"row": {"id",
    "target"}}]}``), one file per page named ``<config>.<offset>.json``; one
    dataset per config. For EXCLUSION snapshots (the data compare), so the
    series keep their own grid and an ``unknown`` frequency."""
    import json

    found: dict[str, dict[str, Series]] = {}
    for p in paths:
        cfg = Path(p).name.split(".", 1)[0]
        doc = json.loads(Path(p).read_text(encoding="utf-8"))
        for i, r in enumerate(doc.get("rows", [])):
            row = r.get("row", {})
            tgt = row.get("target")
            if not isinstance(tgt, list) or not tgt or isinstance(tgt[0], list):
                continue
            v = np.asarray([math.nan if x is None else float(x) for x in tgt])
            t = trim_missing(v)
            if t is None:
                continue
            sid = str(row.get("id", r.get("row_idx", i)))
            found.setdefault(cfg, {})[sid] = Series(native_id=sid, freq="unknown", start="",
                                                    values=t[1][0])
    return finish(found)


ADAPTERS: dict[str, Callable[[Iterable[Path]], tuple[dict, dict]]] = {
    "hf_rows_json": hf_rows_json,
    "statcan_zip": statcan_zip,
    "usgs_dv_rdb": usgs_dv_rdb,
    "eurostat_weekly_tsv": eurostat_weekly_tsv,
    "neso_demand_csv": neso_demand_csv,
    "melbourne_hourly_csv": melbourne_hourly_csv,
    "noaa_monthly_csv": noaa_monthly_csv,
}

__all__ = ["ADAPTERS", "EUROSTAT_EXCLUDED_GEO", "eurostat_weekly_tsv", "finish", "hf_rows_json",
           "melbourne_hourly_csv", "neso_demand_csv", "noaa_monthly_csv", "statcan_zip",
           "usgs_dv_rdb"]
