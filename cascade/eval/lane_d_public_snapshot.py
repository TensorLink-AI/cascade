"""Extra historical public sources: the private, versioned, fingerprinted
snapshot format and its writer (owner 2027-01-02, corpus expansion phase 2).

A snapshot is what ``data/lane_d/public_extra_sources.toml`` pins
(:mod:`cascade.eval.lane_d_public_extra`). Layout under ``out_dir``::

    <dataset>/values.f64     raw little-endian float64, the dataset's series
                             concatenated in series_id order, each stored
                             channel-major (C x L), NaN = missing
    <dataset>/series.json    canonical JSON: per series {series_id,
                             native_id, freq, start, length, n_channels}
    snapshot.json            canonical JSON: source, built_by, inputs (raw
                             file sha256s), licence row, contamination,
                             domains, parameters (no wall-clock time unless
                             the caller passes one)
    index/index.jsonl.gz     the W6p index (lane_d_public_index), one row per
    index/manifest.json      series, ``file`` = <dataset>/values.f64,
                             ``rows`` = [[start, stop)] in values

The manifest's ``revision`` is the snapshot's own ``files_sha256`` (the
sha256 of the canonical ``{path, size, sha256}`` list of every file above
except the index), so a snapshot is content-addressed: the same inputs and
parameters give the same bytes and the same pin (reproducible), and any
change gives a new version. Stdlib + numpy; the box can build, index and
draw from a snapshot without pyarrow.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .lane_d_public_extra import F64_LAYOUT
from .lane_d_public_index import (
    PublicSource,
    assign_ordinals,
    canonical_json,
    family_of,
    file_sha256,
    files_sha256,
    write_index,
)

SNAPSHOT_SCHEMA = "lane-d-public-snapshot/1"
SERIES_SCHEMA = "lane-d-public-snapshot-series/1"
VALUES_FILE = "values.f64"
SERIES_FILE = "series.json"
SNAPSHOT_FILE = "snapshot.json"
INDEX_DIR = "index"


@dataclass(frozen=True)
class Series:
    """One series for a snapshot. ``values`` ``(L,)`` or ``(C, L)`` float64 on
    a regular grid (NaN = missing); ``start`` the first grid point (ISO
    string); ``native_id`` the publisher's stable id."""

    native_id: str
    freq: str
    start: str
    values: np.ndarray


def _as_2d(v) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64)
    return a.reshape(1, -1) if a.ndim == 1 else a


def trim_missing(values) -> tuple[int, np.ndarray] | None:
    """``(i0, values[..., i0:i1])`` with the leading and trailing all-missing
    columns removed, or ``None`` when nothing is finite. Adapters shift the
    series' start by ``i0`` grid steps."""
    a = _as_2d(values)
    fin = np.isfinite(a).any(axis=0)
    if not fin.any():
        return None
    i0, i1 = int(np.argmax(fin)), a.shape[1] - int(np.argmax(fin[::-1]))
    return i0, a[:, i0:i1]


def shift_start(start: str, freq: str, steps: int) -> str:
    """``start`` moved ``steps`` grid points on (the adapters' ISO forms: a
    date for D / W / M, ``YYYY-MM-DDTHH:MM[Z]`` for hourly and finer)."""
    from datetime import date, datetime, timedelta

    from ..shared.lane_d_horizons import gift_base_freq

    n = int(steps)
    if n == 0 or not start:
        return start
    base = gift_base_freq(freq)
    if base == "M":
        y, m = int(start[:4]), int(start[5:7]) - 1 + n
        return f"{y + m // 12:04d}-{m % 12 + 1:02d}-01"
    if base in ("D", "W"):
        return (date.fromisoformat(start[:10]) + timedelta(days=n * (7 if base == "W" else 1))
                ).isoformat()
    z = start.endswith("Z")
    t = datetime.fromisoformat(start.rstrip("Z"))
    m = {"30min": 30, "15min": 15, "5min": 5, "10min": 10, "h": 60, "H": 60}.get(str(freq), 60)
    t += timedelta(minutes=m * n)
    return t.strftime("%Y-%m-%dT%H:%M") + ("Z" if z else "")


def write_snapshot(out_dir, *, source: str, datasets: Mapping[str, Sequence[Series]],
                   meta: Mapping) -> dict:
    """Write the snapshot (module docstring); return ``{manifest, files_sha256,
    n_series, total_values, datasets: {name: {n_series, values}}}``.
    Deterministic in its inputs."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"{out}: a snapshot is written into an empty directory")
    rows, summary = [], {}
    for ds in sorted(datasets):
        if not ds or "/" in ds or ds in (INDEX_DIR, SNAPSHOT_FILE):
            raise ValueError(f"bad dataset name {ds!r}")
        (out / ds).mkdir()
        recs, off, nval = [], 0, 0
        ordered = sorted(datasets[ds], key=lambda s: s.native_id)
        ids = [s.native_id for s in ordered]
        if len(set(ids)) != len(ids):
            raise ValueError(f"{ds}: duplicate native ids")
        with open(out / ds / VALUES_FILE, "wb") as fh:
            for s in ordered:
                a = _as_2d(s.values)
                c, length = a.shape
                if length < 1 or not np.isfinite(a).any():
                    raise ValueError(f"{ds}/{s.native_id}: empty series")
                fh.write(np.ascontiguousarray(a, dtype="<f8").tobytes())
                sid = f"{ds}/{s.native_id}"
                rows.append({"ordinal": -1, "series_id": sid, "dataset": ds,
                             "family": family_of(ds), "freq": str(s.freq), "length": int(length),
                             "n_channels": int(c), "file": f"{ds}/{VALUES_FILE}",
                             "rows": [[off, off + c * length]]})
                recs.append({"series_id": sid, "native_id": s.native_id, "freq": str(s.freq),
                             "start": str(s.start), "length": int(length),
                             "n_channels": int(c)})
                off += c * length
                nval += c * length
        (out / ds / SERIES_FILE).write_bytes(
            canonical_json({"schema": SERIES_SCHEMA, "dataset": ds, "series": recs}) + b"\n")
        summary[ds] = {"n_series": len(recs), "values": nval}
    (out / SNAPSHOT_FILE).write_bytes(canonical_json({"schema": SNAPSHOT_SCHEMA,
                                                      "source": source, **dict(meta)}) + b"\n")
    files = sorted(p for p in out.rglob("*") if p.is_file())
    recs = [{"path": p.relative_to(out).as_posix(), "size": p.stat().st_size,
             "sha256": file_sha256(p)} for p in files]
    fsha = files_sha256(recs)
    spec = PublicSource(name=source, repo=f"private:{source}", revision=fsha,
                        layout=F64_LAYOUT, multi_window=False,
                        licence=str((meta.get("licence") or {}).get("name", "")))
    manifest = write_index(out / INDEX_DIR, source=source, rows=assign_ordinals(rows),
                           files=recs, spec=spec)
    return {"manifest": manifest, "files_sha256": fsha, "n_series": len(rows),
            "total_values": int(sum(d["values"] for d in summary.values())),
            "datasets": summary}


def read_snapshot_series(root, row: Mapping) -> np.ndarray:
    """A series of a snapshot (index ``row``) as ``(C, L)`` float64."""
    (a, b), = row["rows"]
    c = max(1, int(row.get("n_channels", 1) or 1))
    v = np.fromfile(Path(root) / row["file"], dtype="<f8", count=int(b) - int(a),
                    offset=8 * int(a))
    return v.reshape(c, -1)


def load_snapshot_meta(root) -> dict:
    m = json.loads((Path(root) / SNAPSHOT_FILE).read_text(encoding="utf-8"))
    if m.get("schema") != SNAPSHOT_SCHEMA:
        raise ValueError(f"{root}: snapshot schema {m.get('schema')!r}")
    return m


__all__ = ["INDEX_DIR", "SERIES_FILE", "SNAPSHOT_FILE", "SNAPSHOT_SCHEMA", "Series",
           "VALUES_FILE", "load_snapshot_meta", "read_snapshot_series", "shift_start", "trim_missing",
           "write_snapshot"]
