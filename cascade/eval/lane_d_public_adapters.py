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

Spec-driven readers (``SPEC_ADAPTERS``, ``--adapter-spec``): ``long_csv`` and,
phase 4 (owner 2027-01-02), ``jsonstat2`` (PxWeb JSON-stat 2.0),
``insee_sdmx_xml`` (INSEE BDM), ``ine_tempus_json`` (INE Spain),
``cbs_odata_json`` (Statistics Netherlands) and ``sdmx_csv`` (ECB). They all
end in long_csv's tail, so the same points give the same series; XML is
streamed with ``iterparse`` (no entity expansion is used by these files).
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
# owner 2027-01-02 (phase 3): an ALLOWLIST instead (the notice's reusable
# countries: EU Member States, EFTA, candidates; Eurostat's own EU / euro-area
# aggregates); every other geo (US, JP, UK, AM, AD, GE, XK, ...) is dropped.
EUROSTAT_REUSABLE_GEO = frozenset(
    ["AT", "BE", "BG", "CY", "CZ", "DE", "DK", "EE", "EL", "ES", "FI", "FR", "HR", "HU", "IE", "IT", "LT", "LU", "LV", "MT", "NL", "PL", "PT", "RO", "SE", "SI", "SK", "IS", "LI", "NO", "CH", "AL", "BA", "ME", "MK", "RS", "TR", "UA", "MD"])


def _eurostat_geo_ok(geo: str) -> bool:
    g = str(geo).strip()
    return g.startswith(("EU", "EA")) or g[:2] in EUROSTAT_REUSABLE_GEO


def _open_text(p, encoding: str = "utf-8"):
    """A text handle on ``p``, transparently gunzipped for ``*.gz`` (builders
    keep raw downloads compressed)."""
    import gzip

    p = Path(p)
    if p.suffix == ".gz":
        return gzip.open(p, "rt", encoding=encoding, errors="replace", newline="")
    return open(p, encoding=encoding, errors="replace", newline="")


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
def _usgs_ogc_csv(p: Path, ser: dict, prov: dict) -> None:
    """One OGC API ``daily`` CSV (one site, file ``USGS-<site>.csv[.gz]``;
    columns ``time, value, approval_status[, qualifier]``, rows unordered)."""
    site = Path(p).name.split(".", 1)[0].split("-", 1)[1]
    pts = ser.setdefault(site, {})
    with _open_text(p) as fh:
        for r in csv.DictReader(fh):
            try:
                k = date.fromisoformat((r.get("time") or "")[:10]).toordinal()
            except ValueError:
                continue
            pts[k] = _num(r.get("value", ""))
            if str(r.get("approval_status", "")).startswith("Prov"):
                prov[site] = prov.get(site, 0) + 1


def usgs_dv_rdb(paths: Iterable[Path]) -> tuple[dict, dict]:
    """USGS daily values from legacy RDB files (``*.rdb[.gz]``, many sites a
    file) and / or OGC API CSVs (``USGS-<site>.csv[.gz]``, one site a file).
    A site found in both keeps the RDB series (the OGC file is skipped)."""
    out: dict[str, Series] = {}
    prov: dict[str, int] = {}
    paths = sorted(paths, key=lambda p: (".csv" in Path(p).name, str(p)))    # RDB first
    for p in paths:     # a site's block sits in one file: each file is gridded on its own (memory)
        ser: dict[str, dict[int, float]] = {}
        if ".csv" in Path(p).name:
            site = Path(p).name.split(".", 1)[0].split("-", 1)[-1]
            if site in out:
                continue
            _usgs_ogc_csv(p, ser, prov)
            for site, pts in ser.items():
                if pts:
                    s = _grid(pts, lambda k: date.fromordinal(k).isoformat(), f"USGS-{site}", "D")
                    if s is not None:
                        out[site] = s
            continue
        cols, skip = None, False
        with _open_text(p) as fh:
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
            if s is not None and site not in out:
                out[site] = s
        del ser
    res, dropped = finish({"usgs_dv_discharge": out})
    dropped["usgs_dv_discharge"]["provisional_points"] = int(sum(prov.values()))
    return res, dropped


# ── Eurostat weekly (SDMX-TSV) ─────────────────────────────────────────────
def _month_index(label: str) -> int | None:
    m = re.fullmatch(r"(\d{4})-(\d{2})", label.strip())
    return int(m.group(1)) * 12 + int(m.group(2)) - 1 if m else None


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
            monthly = not any(w is not None for w in weeks)
            if monthly:
                weeks = [_month_index(h) for h in head[1:]]
            gi = dims.index("geo") if "geo" in dims else None
            for line in fh:
                f = line.rstrip("\n").split("\t")
                key = f[0].split(",")
                if gi is not None and not _eurostat_geo_ok(key[gi]):
                    excl[ds] += 1
                    continue
                pts = {}
                for w, cell in zip(weeks, f[1:], strict=False):
                    if w is not None:
                        pts[w] = _num(cell.strip().split(" ")[0].replace(":", ""))
                if not pts:
                    continue
                native = ".".join(key)
                if monthly:
                    s = _grid(pts, lambda k: f"{k // 12:04d}-{k % 12 + 1:02d}-01", native, "M")
                else:
                    s = _grid(pts, lambda k: date.fromordinal(k * 7 + 1).isoformat(), native,
                              "W-MON")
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


# ── phase 3 (owner 2027-01-02): generic long CSV + publisher formats ───────
_MON = {m: i for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"])}
_GRID_START = {
    "D": lambda k: date.fromordinal(k).isoformat(),
    "W": lambda k: date.fromordinal(k * 7 + 1).isoformat(),
    "M": lambda k: f"{k // 12:04d}-{k % 12 + 1:02d}-01",
    "h": lambda k: f"{date.fromordinal(k // 24).isoformat()}T{k % 24:02d}:00Z",
    "B": lambda k: _bday_date(k).isoformat(),
}
_FREQ_NAME = {"D": "D", "W": "W-MON", "M": "M", "h": "h", "B": "B"}


def _bday_index(d: date) -> int | None:
    """Business-day grid index (Mon-Fri; a weekend date has none)."""
    o = d.toordinal() - 1           # ordinal 1 (0001-01-01) is a Monday
    w, r = divmod(o, 7)
    return None if r >= 5 else w * 5 + r


def _bday_date(k: int) -> date:
    w, r = divmod(int(k), 5)
    return date.fromordinal(w * 7 + r + 1)


def _parse_time(raw: str, kind: str):
    raw = (raw or "").strip()
    if kind == "yyyymmdd":
        return date(int(raw[:4]), int(raw[4:6]), int(raw[6:8]))
    if kind == "dmy_mon":      # 30-Sep-1976
        return datetime.strptime(raw[:11], "%d-%b-%Y").date()
    if kind == "datetime_utc":
        t = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        return t.astimezone(UTC) if t.tzinfo else t.replace(tzinfo=UTC)
    return date.fromisoformat(raw[:10])


def _grid_key(t, freq: str) -> int | None:
    d = t.date() if isinstance(t, datetime) else t
    if freq == "D":
        return d.toordinal()
    if freq == "W":
        return (d.toordinal() - 1) // 7
    if freq == "M":
        return d.year * 12 + d.month - 1
    if freq == "B":
        return _bday_index(d)
    if freq == "h":
        return d.toordinal() * 24 + (t.hour if isinstance(t, datetime) else 0)
    raise ValueError(f"freq {freq!r}")


def long_csv(paths: Iterable[Path], spec: dict) -> tuple[dict, dict]:
    """A long CSV: one row per (entity, time) with one or more value columns.
    ``spec``: ``dataset``, ``time_col``, ``time_kind`` (iso_date | yyyymmdd |
    dmy_mon | datetime_utc), ``freq`` (D | B | W | M | h), ``id_cols`` (the
    entity key), ``value_cols`` (list, or "numeric": every other column that
    parses as a number in the first rows), optional ``filters`` ({col:
    [allowed values]}), ``exclude_cols``, ``delimiter`` and ``decimal_comma``
    (``"600,98"`` = 600.98). A repeated (entity, column, time)
    keeps its first value (counted)."""
    freq = spec["freq"]
    found: dict[str, dict[int, float]] = {}
    dup = 0
    for p in paths:
        with _open_text(p, "utf-8-sig") as fh:
            rd = csv.DictReader(fh, delimiter=spec.get("delimiter", ","))
            cols = rd.fieldnames or []
            comma = bool(spec.get("decimal_comma"))
            vc = spec["value_cols"]
            if vc == "numeric":
                vc = [c for c in cols if c not in (spec["time_col"], *spec.get("id_cols", ()),
                                                   *spec.get("exclude_cols", ()))]
            flt = {k: set(v) for k, v in (spec.get("filters") or {}).items()}
            for r in rd:
                if any(r.get(k) not in v for k, v in flt.items()):
                    continue
                try:
                    k = _grid_key(_parse_time(r.get(spec["time_col"], ""), spec["time_kind"]), freq)
                except (ValueError, TypeError, IndexError):
                    continue
                if k is None:
                    continue
                ent = ".".join(str(r.get(c, "")).strip() for c in spec.get("id_cols", ())) or "all"
                for c in vc:
                    raw = r.get(c, "") or ""
                    x = _num(raw.replace(",", ".") if comma else raw)
                    key = f"{ent}.{c}" if len(vc) > 1 or not spec.get("id_cols") else ent
                    pts = found.setdefault(key, {})
                    if k in pts:
                        dup += 1
                        continue
                    pts[k] = x
    return _points_result(found, spec, dup)


def _points_result(found: dict[str, dict[int, float]], spec: dict, dup: int) -> tuple[dict, dict]:
    """``{entity: {grid key: value}}`` -> the adapter result (long_csv's tail,
    shared by the phase-4 readers so their series are exactly what long_csv
    gives for the same points): entity names sanitised to ``[A-Za-z0-9._-]``,
    regular grid, missing = NaN (never filled), all-missing / constant
    dropped."""
    freq = spec["freq"]
    out = {}
    for sid, pts in found.items():
        if pts and any(math.isfinite(v) for v in pts.values()):
            s = _grid(pts, _GRID_START[freq], re.sub(r"[^A-Za-z0-9._-]+", "_", sid),
                      _FREQ_NAME[freq])
            if s is not None:
                out[s.native_id] = s
    res, dropped = finish({spec["dataset"]: out})
    dropped[spec["dataset"]]["repeated_keys"] = dup
    return res, dropped


def _put(found: dict, ent: str, k: int, x: float) -> int:
    pts = found.setdefault(ent, {})
    if k in pts:
        return 1
    pts[k] = x
    return 0


def _num_or_nan(v) -> float:
    if v is None:
        return math.nan
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def _month_key(y: int, m: int) -> int:
    if not 1 <= m <= 12:
        raise ValueError(f"month {m}")
    return y * 12 + m - 1


def _data_files(paths: Iterable[Path], spec: dict) -> list[Path]:
    """The raw files a reader parses: ``spec["files"]`` (a glob or a list of
    globs, default ``*.json``) matched on the file name; fetch-side metadata
    files (``*.meta.json``) never are."""
    pats = spec.get("files", "*.json")
    pats = [pats] if isinstance(pats, str) else list(pats)
    return sorted(p for p in map(Path, paths)
                  if any(p.match(x) for x in pats) and not p.name.endswith(".meta.json"))


# ── phase 4 (owner 2027-01-02): statistics-office API readers ──────────────
def jsonstat2(paths: Iterable[Path], spec: dict) -> tuple[dict, dict]:
    """PxWeb / JSON-stat 2.0 datasets (Statistics Sweden, Finland, Norway,
    Slovenia ...): ``spec``: ``dataset``, ``freq`` (M), ``time_dim`` (the
    dimension whose codes are ``YYYYMmm``). One series per combination of the
    other dimensions' category codes (joined by ``|``, in dimension order);
    a ``null`` cell stays missing."""
    import itertools
    import json

    found: dict[str, dict[int, float]] = {}
    dup = 0
    for p in _data_files(paths, spec):
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        ids, size = list(d["id"]), [int(x) for x in d["size"]]
        cats = [[c for c, _ in sorted(d["dimension"][k]["category"]["index"].items(),
                                      key=lambda kv: kv[1])] for k in ids]
        val = d["value"]
        if isinstance(val, dict):       # the sparse form
            n = int(np.prod(size))
            val = [val.get(str(i)) for i in range(n)]
        ti = ids.index(spec["time_dim"])
        for flat, combo in enumerate(itertools.product(*cats)):
            m = re.fullmatch(r"(\d{4})M(\d{2})", combo[ti])
            if not m:
                raise ValueError(f"jsonstat2: time code {combo[ti]!r}")
            ent = "|".join(c for j, c in enumerate(combo) if j != ti)
            dup += _put(found, ent, _month_key(int(m[1]), int(m[2])), _num_or_nan(val[flat]))
    return _points_result(found, spec, dup)


def insee_sdmx_xml(paths: Iterable[Path], spec: dict) -> tuple[dict, dict]:
    """INSEE BDM SDMX 2.1 structure-specific XML (``/series/sdmx/data/<flow>``):
    ``spec``: ``dataset``, ``freq`` (M), ``filters`` ({series attribute:
    value}, e.g. ``FREQ = M, CORRECTION = BRUT``); series = ``IDBANK``;
    ``OBS_VALUE`` NaN / absent stays missing. Streamed (iterparse)."""
    import xml.etree.ElementTree as ET

    flt = dict(spec.get("filters") or {})
    found: dict[str, dict[int, float]] = {}
    dup = 0
    for p in _data_files(paths, {"files": "*.xml", **spec}):
        for _ev, el in ET.iterparse(p, events=("end",)):
            if el.tag.rsplit("}", 1)[-1] != "Series":
                continue
            a = el.attrib
            if all(a.get(k) == v for k, v in flt.items()):
                for o in el:
                    m = re.fullmatch(r"(\d{4})-(\d{2})", o.attrib.get("TIME_PERIOD", ""))
                    if not m:
                        raise ValueError(f"insee_sdmx_xml: time {o.attrib.get('TIME_PERIOD')!r}")
                    dup += _put(found, a["IDBANK"], _month_key(int(m[1]), int(m[2])),
                                _num_or_nan(o.attrib.get("OBS_VALUE")))
            el.clear()
    return _points_result(found, spec, dup)


def ine_tempus_json(paths: Iterable[Path], spec: dict) -> tuple[dict, dict]:
    """INE Spain wstempus ``DATOS_TABLA`` JSON: ``spec``: ``dataset``,
    ``freq`` (M), ``keep_suffix`` / ``keep_contains`` (a series is kept when
    its ``Nombre`` ends with a suffix or contains a phrase) and
    ``drop_contains_ci`` (case-insensitive phrases that drop it: derived
    variation rates); series = ``COD``; ``Valor`` null stays missing."""
    import json

    suf = tuple(spec.get("keep_suffix") or ())
    con = tuple(spec.get("keep_contains") or ())
    drop = tuple(x.lower() for x in spec.get("drop_contains_ci") or ())
    found: dict[str, dict[int, float]] = {}
    dup = 0
    for p in _data_files(paths, spec):
        for s in json.loads(Path(p).read_text(encoding="utf-8")):
            name = str(s["Nombre"]).strip()
            keep = (bool(suf) and name.rstrip(". ").endswith(suf)) or any(x in name for x in con)
            if not keep or any(x in name.lower() for x in drop):
                continue
            for o in s["Data"]:
                m = re.fullmatch(r"M(\d{2})", str(o.get("T3_Periodo") or ""))
                if not m:
                    raise ValueError(f"ine_tempus_json: period {o.get('T3_Periodo')!r}")
                dup += _put(found, str(s["COD"]), _month_key(int(o["Anyo"]), int(m[1])),
                            _num_or_nan(o.get("Valor")))
    return _points_result(found, spec, dup)


def cbs_odata_json(paths: Iterable[Path], spec: dict) -> tuple[dict, dict]:
    """Statistics Netherlands OData ``TypedDataSet`` rows saved as
    ``{"columns": "<comma list>", "rows": [...]}``: ``spec``: ``dataset``,
    ``freq`` (M). Monthly ``Periods`` (``YYYYMMmm``) only; series =
    ``<dimension values>|<measure column>`` (measure columns end ``_<n>``);
    null stays missing."""
    import json

    found: dict[str, dict[int, float]] = {}
    dup = 0
    for p in _data_files(paths, spec):
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        cols = str(d["columns"]).split(",")
        meas = [c for c in cols if re.search(r"_\d+$", c)]
        dims = [c for c in cols if c != "Periods" and c not in meas]
        for r in d["rows"]:
            m = re.fullmatch(r"(\d{4})MM(\d{2})", str(r["Periods"]).strip())
            if not m:
                continue
            k = _month_key(int(m[1]), int(m[2]))
            for c in meas:
                ent = "|".join([str(r[x]).strip() for x in dims] + [c])
                dup += _put(found, ent, k, _num_or_nan(r.get(c)))
    return _points_result(found, spec, dup)


def sdmx_csv(paths: Iterable[Path], spec: dict) -> tuple[dict, dict]:
    """SDMX-CSV (ECB data portal ``format=csvdata``): ``spec``: ``dataset``,
    ``freq`` (W | M), ``key_col`` (default ``KEY``); ``TIME_PERIOD``
    ``YYYY-Www`` (the ISO week's Monday) or ``YYYY-MM``; empty / NaN
    ``OBS_VALUE`` stays missing."""
    freq, key = spec["freq"], spec.get("key_col", "KEY")
    found: dict[str, dict[int, float]] = {}
    dup = 0
    for p in _data_files(paths, {"files": "*.csv", **spec}):
        with _open_text(p, "utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                t = str(r.get("TIME_PERIOD") or "")
                mw, mm = re.fullmatch(r"(\d{4})-W(\d{2})", t), re.fullmatch(r"(\d{4})-(\d{2})", t)
                if freq == "W" and mw:
                    k = _grid_key(date.fromisocalendar(int(mw[1]), int(mw[2]), 1), "W")
                elif freq == "M" and mm:
                    k = _month_key(int(mm[1]), int(mm[2]))
                else:
                    raise ValueError(f"sdmx_csv: time {t!r} for freq {freq}")
                dup += _put(found, str(r[key]), k, _num(r.get("OBS_VALUE") or ""))
    return _points_result(found, spec, dup)


def rba_wide_csv(paths: Iterable[Path]) -> tuple[dict, dict]:
    """RBA statistical tables (``<table>-data.csv``): metadata rows (Title, ...,
    Frequency, ..., Source, ..., Series ID) then one row per date
    (``dd-Mon-yyyy``). Only columns whose Source is exactly ``RBA`` are kept
    (third-party columns are excluded from the RBA licence). Daily tables use
    the business-day grid."""
    found: dict[str, dict[str, Series]] = {}
    excl = {}
    for p in paths:
        ds = "rba_" + Path(p).name.split("-data", 1)[0].replace(".", "_").lower()
        rows = list(csv.reader(_open_text(p, "utf-8-sig")))
        meta = {r[0].strip(): r for r in rows if r and r[0].strip() in
                ("Frequency", "Source", "Series ID")}
        if "Series ID" not in meta:
            continue
        sid, src, fq = meta["Series ID"], meta.get("Source", []), meta.get("Frequency", [])
        start = next(i for i, r in enumerate(rows) if r and r[0].strip() == "Series ID") + 1
        cols = {}
        for j in range(1, len(sid)):
            if j < len(src) and src[j].strip() == "RBA" and sid[j].strip():
                f = (fq[j].strip().lower() if j < len(fq) else "")
                cols[j] = ("B" if f.startswith("daily") else "M" if f.startswith("month") else None)
        excl[ds] = sum(1 for j in range(1, len(sid)) if sid[j].strip()) - len(cols)
        pts: dict[int, dict[int, float]] = {j: {} for j, f in cols.items() if f}
        for r in rows[start:]:
            d = _rba_date(r[0] if r else "")
            if d is None:
                continue
            for j in pts:
                k = _grid_key(d, cols[j])
                if k is not None and j < len(r):
                    pts[j][k] = _num(r[j])
        out = {}
        for j, pp in pts.items():
            if pp:
                s = _grid(pp, _GRID_START[cols[j]], sid[j].strip(), _FREQ_NAME[cols[j]])
                if s is not None:
                    out[s.native_id] = s
        found[ds] = out
    res, dropped = finish(found)
    for ds in dropped:
        dropped[ds]["third_party_columns"] = excl.get(ds, 0)
    return res, dropped


def _rba_date(raw: str):
    """RBA tables date their rows ``30-Sep-1976`` or ``30/09/1976``."""
    for fmt in ("%d-%b-%Y", "%d/%m/%Y"):
        try:
            return datetime.strptime(str(raw).strip(), fmt).date()
        except ValueError:
            continue
    return None


def fed_ipdisk(paths: Iterable[Path]) -> tuple[dict, dict]:
    """Federal Reserve G.17 ``ipdisk`` text (``"CODE" YEAR v1 .. v12`` a line,
    monthly); one dataset per file (``fed_g17_<file stem>``)."""
    found = {}
    for p in paths:
        ds = "fed_g17_" + Path(p).stem.lower()
        ser: dict[str, dict[int, float]] = {}
        for line in _open_text(p):
            tok = line.split()
            if len(tok) < 3 or not tok[0].startswith('"') or not tok[1].isdigit():
                continue
            code, y = tok[0].strip('"'), int(tok[1])
            for m, x in enumerate(tok[2:14]):
                ser.setdefault(code, {})[y * 12 + m] = _num(x)
        out = {}
        for code, pts in ser.items():
            s = _grid(pts, _GRID_START["M"], code, "M")
            if s is not None:
                out[code] = s
        found[ds] = out
    return finish(found)


def bls_flat(paths: Iterable[Path]) -> tuple[dict, dict]:
    """BLS LABSTAT ``*.data.*`` (tab-separated ``series_id, year, period,
    value, footnote_codes``); monthly periods M01-M12 (M13 annual averages
    and other periods skipped); one dataset per file."""
    found = {}
    for p in paths:
        stem = Path(p).name.split(".tsv", 1)[0]
        ds = "bls_" + re.sub(r"[^a-z0-9]+", "_", stem.lower()).strip("_")
        ser: dict[str, dict[int, float]] = {}
        for line in _open_text(p):
            f = [x.strip() for x in line.split("\t")]
            if len(f) < 4 or not f[1].isdigit() or not re.fullmatch(r"M(0[1-9]|1[0-2])", f[2]):
                continue
            ser.setdefault(f[0], {})[int(f[1]) * 12 + int(f[2][1:]) - 1] = _num(f[3])
        out = {}
        for sid, pts in ser.items():
            s = _grid(pts, _GRID_START["M"], sid, "M")
            if s is not None:
                out[sid] = s
        found[ds] = out
    return finish(found)


def ons_dataset_csv(paths: Iterable[Path]) -> tuple[dict, dict]:
    """ONS time-series dataset CSV (``diop.csv``, ``drsi.csv``): a CDID row,
    metadata rows, then one row per period; only monthly periods
    (``YYYY MON``) are read; series = CDID."""
    found = {}
    for p in paths:
        ds = "ons_" + Path(p).stem.lower()
        rows = list(csv.reader(_open_text(p, "utf-8-sig")))
        cd = next((r for r in rows if r and r[0].strip().upper() == "CDID"), None)
        if cd is None:
            continue
        ser: dict[str, dict[int, float]] = {}
        for r in rows:
            m = re.fullmatch(r"(\d{4}) ([A-Z]{3})", r[0].strip()) if r else None
            if not m or m.group(2) not in _MON:
                continue
            k = int(m.group(1)) * 12 + _MON[m.group(2)]
            for j in range(1, min(len(r), len(cd))):
                if cd[j].strip():
                    ser.setdefault(cd[j].strip(), {})[k] = _num(r[j])
        out = {}
        for c, pts in ser.items():
            s = _grid(pts, _GRID_START["M"], c, "M")
            if s is not None:
                out[c] = s
        found[ds] = out
    return finish(found)


ADAPTERS: dict[str, Callable[[Iterable[Path]], tuple[dict, dict]]] = {
    "rba_wide_csv": rba_wide_csv,
    "fed_ipdisk": fed_ipdisk,
    "bls_flat": bls_flat,
    "ons_dataset_csv": ons_dataset_csv,
    "hf_rows_json": hf_rows_json,
    "statcan_zip": statcan_zip,
    "usgs_dv_rdb": usgs_dv_rdb,
    "eurostat_weekly_tsv": eurostat_weekly_tsv,
    "neso_demand_csv": neso_demand_csv,
    "melbourne_hourly_csv": melbourne_hourly_csv,
    "noaa_monthly_csv": noaa_monthly_csv,
}

# spec-driven adapters (``--adapter-spec FILE.json``)
SPEC_ADAPTERS = {"long_csv": long_csv, "jsonstat2": jsonstat2, "insee_sdmx_xml": insee_sdmx_xml,
                 "ine_tempus_json": ine_tempus_json, "cbs_odata_json": cbs_odata_json,
                 "sdmx_csv": sdmx_csv}

__all__ = ["ADAPTERS", "EUROSTAT_EXCLUDED_GEO", "EUROSTAT_REUSABLE_GEO", "SPEC_ADAPTERS",
           "bls_flat", "cbs_odata_json", "eurostat_weekly_tsv", "ine_tempus_json",
           "insee_sdmx_xml", "jsonstat2", "sdmx_csv", "fed_ipdisk", "finish", "hf_rows_json", "long_csv",
           "ons_dataset_csv", "rba_wide_csv",
           "melbourne_hourly_csv", "neso_demand_csv", "noaa_monthly_csv", "statcan_zip",
           "usgs_dv_rdb"]
