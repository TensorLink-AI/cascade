"""Lane B v2 Track A: the public half drawn from the real benchmark suites.

Owner 2026-12-23: the public half was lane D's public draw from the
PRETRAINING corpora (GiftEvalPretrain + RMISC); an entry that ships its own
weights scored near-perfect there (memorisation). With ``[lane_b_arch]
public_suites`` set, each settlement instead draws a rotating set of windows
from the benchmark suites themselves (``gift`` = GIFT-Eval, ``boom`` = BOOM,
``time`` = TIME, ``fev`` = fev-bench), pinned at the revisions the bench gate
uses, on the lane D eval host under ``public_bench_root`` (``/data/bench``;
the layout of ``cascade-benchmark-download``).

Only WHICH windows are judged changed. Every window is built by lane D's
public window rule (:func:`cascade.validator.lane_d_public.build_window`:
history before the cut, at most ``PUBLIC_MAX_HISTORY`` points, NaN masked,
the channel pick at ``max_channels``, the drop reasons), carries its own
GIFT band ``h`` (``[lane_d] horizon_bands``; bands off = ``[lane_d]
horizon``), and is scored, clustered (``<suite>|<dataset>``), guarded
(public LCB ``>= -tau_public``) and combined exactly as before. The signed
row and report format are untouched.

**The draw** (a pure function of the suites' data and the boundary block
hash; :func:`draw_bench`):

1. **Series.** Per suite every series of every dataset, in a fixed order
   (datasets by relative path, rows in file order); its ordinal is its
   position in that order. Its band is uniform over the bands of its
   frequency that fit after ``PUBLIC_MIN_HISTORY`` points
   (:func:`~cascade.validator.lane_d_public.series_band`), with seed
   ``"<block hash>:laneb-arch-bench/1:<suite>"``.
2. **One suite per settlement** (owner 2026-12-24 "rotate between the 4",
   like lane D's bench gate drawing its suite from the boundary block hash):
   :func:`drawn_suite` picks ONE of the configured suites from
   ``sha256("laneb-arch-bench/1:suite:<block hash>")``; the whole ``n_keep``
   (lane B's ``public_windows``) comes from it, drawn at twice that so data
   drops do not shrink the half. Every configured suite's data is still
   checked (:func:`suite_revisions`) so a missing suite fails closed on every
   settlement, not only on its own. (:func:`bench_windows` /
   :func:`suite_shares` still split ``n_keep`` across several suites when
   given more than one.)
3. **Balance inside a suite.** Cells are the suite's datasets; lane D's even
   split (:func:`~cascade.validator.lane_d_draw.split_quota`) spreads the
   suite's draw over them; inside a cell the series are ranked by
   ``H(":pick:", ordinal, 1)`` and each drawn series gets one cut, uniform in
   ``[PUBLIC_MIN_HISTORY, L - h]`` (lane D's one-window-per-series cut,
   :func:`~cascade.validator.lane_d_public.pick_cut`).
4. **Keep.** The windows that survive the data rules are ranked per suite by
   ``sha256("<block hash>:laneb-arch-bench/1:keep:<window_id>")`` and the
   first share kept; a suite short of its share is filled from the other
   suites' next windows in the same order.
5. **Aug parents** (owner 2026-12-27). The public half takes the whole
   drawn suite, so the augmentation guard's parents come from OUTSIDE it:
   :func:`aug_windows_from_suites` runs the same rule over the configured
   suites the settlement did not draw (:func:`aug_suites`), seeded by
   ``"<block hash>:laneb-arch-bench-aug/1"``. The scored half is unchanged.

The files are read with ``pyarrow`` only (GIFT-Eval / BOOM / TIME: the
Hugging Face ``save_to_disk`` Arrow files; fev: the parquet files of
``fev/tasks.yaml``), on the eval host, never the box. A suite whose data is
missing, incomplete or unpinned refuses (:func:`suite_revisions`): the eval
host's failure is infra, retried and never charged.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np

SEED_TAG = "laneb-arch-bench/1"
# the augmentation guard's parents (owner 2026-12-27, :func:`aug_windows_from_suites`)
AUG_SEED_TAG = "laneb-arch-bench-aug/1"
# suite name in laneb_arch.toml -> its directory under public_bench_root
SUITES: dict[str, str] = {"boom": "boom", "fev": "fev", "gift": "gift-eval", "time": "time"}
DEFAULT_BENCH_ROOT = "/data/bench"
# each suite draws OVERSAMPLE x its share, so data drops never shrink the half
OVERSAMPLE = 2
FEV_TASKS = "tasks.yaml"


def suite_seed(block_hash: str, suite: str) -> str:
    return f"{block_hash}:{SEED_TAG}:{suite}"


def drawn_suite(block_hash: str, suites: Sequence[str]) -> str:
    """The settlement's one benchmark suite (owner 2026-12-24 "rotate between
    the 4"): uniform over the configured suites in name order, by
    ``sha256("laneb-arch-bench/1:suite:<block hash>")``."""
    names = sorted(set(str(s) for s in suites))
    if not names:
        raise ValueError("drawn_suite: no suites configured")
    h = hashlib.sha256(f"{SEED_TAG}:suite:{block_hash}".encode()).hexdigest()
    return names[int(h, 16) % len(names)]


def suite_shares(suites: Sequence[str], total: int) -> dict[str, int]:
    """``total`` split equally between ``suites`` (largest remainder: the
    first suites in name order get the extra window)."""
    names = sorted(set(str(s) for s in suites))
    if not names or int(total) < 0:
        raise ValueError(f"suite_shares: suites {list(suites)!r} / total {total!r} invalid")
    base, extra = divmod(int(total), len(names))
    return {s: base + (1 if i < extra else 0) for i, s in enumerate(names)}


# ── the pure draw ────────────────────────────────────────────────────────────


def draw_bench(index: Mapping[str, Sequence[Mapping]], *, block_hash: str,
               shares: Mapping[str, int], horizon: int, bands=None,
               max_horizon: int = 2048, min_history: int | None = None) -> list[dict]:
    """The settlement's drawn windows (``window_id`` order) from ``index``
    (``{suite: [{dataset, row, length, n_channels, freq}]}`` in the suite's
    fixed series order, :func:`scan_suite`): ``OVERSAMPLE x shares[suite]``
    per suite, balanced over its datasets (module docstring)."""
    from ..validator.lane_d_draw import split_quota
    from ..validator.lane_d_public import (
        PUBLIC_MIN_HISTORY,
        _hint,
        pick_cut,
        series_band,
        series_slots,
    )

    m = int(PUBLIC_MIN_HISTORY if min_history is None else min_history)
    out: list[dict] = []
    for suite in sorted(shares):
        seed = suite_seed(str(block_hash), suite)
        cells: dict[str, list[tuple[int, dict, str | None, int]]] = {}
        for o, s in enumerate(index.get(suite) or ()):
            row = {"ordinal": o, "length": int(s["length"]), "freq": str(s["freq"])}
            if bands:
                got = series_band(seed, row, bands, min_history=m, max_horizon=int(max_horizon))
                if got is None:
                    continue
                band, h = got
            else:
                band, h = None, int(horizon)
            if series_slots(row["length"], h, m) >= 1:
                cells.setdefault(str(s["dataset"]), []).append((o, s, band, h))
        quota = split_quota({c: len(v) for c, v in cells.items()},
                            OVERSAMPLE * int(shares[suite]))
        for cell in sorted(cells):
            ranked = sorted(cells[cell], key=lambda t: (_hint(seed, "pick", t[0], 1), t[0]))
            for o, s, band, h in ranked[:int(quota.get(cell, 0))]:
                cut = pick_cut(seed, o, 1, int(s["length"]), h, m, False, [])
                sid = f"{s['dataset']}#{int(s['row'])}"
                out.append({"window_id": f"{suite}:{sid}:{cut}:h{h}", "suite": suite,
                            "ordinal": o, "series_id": sid, "dataset": str(s["dataset"]),
                            "row": int(s["row"]), "family": str(s["dataset"]),
                            "freq": str(s["freq"]), "cut": int(cut), "h": int(h),
                            "length": int(s["length"]),
                            **({"band": band} if band else {})})
    out.sort(key=lambda w: w["window_id"])
    return out


def keep_bench(windows: Sequence[Mapping], *, block_hash: str,
               shares: Mapping[str, int]) -> list[dict]:
    """Each suite's share of the surviving windows by the keep rank; a
    suite's shortfall is filled from the other suites' next windows in the
    same order. ``window_id`` order."""
    seed = f"{block_hash}:{SEED_TAG}:keep"

    def rank(i: str) -> tuple[str, str]:
        return hashlib.sha256(f"{seed}:{i}".encode()).hexdigest(), i

    by: dict[str, list[str]] = {}
    for w in windows:
        by.setdefault(str(w["window_id"]).split(":", 1)[0], []).append(str(w["window_id"]))
    keep: set[str] = set()
    spare: list[str] = []
    for suite in sorted(by):
        ranked = sorted(by[suite], key=rank)
        q = int(shares.get(suite, 0))
        keep.update(ranked[:q])
        spare += ranked[q:]
    short = sum(int(v) for v in shares.values()) - len(keep)
    if short > 0:
        keep.update(sorted(spare, key=rank)[:short])
    return sorted((dict(w) for w in windows if w["window_id"] in keep),
                  key=lambda w: w["window_id"])


def bench_windows(index: Mapping[str, Sequence[Mapping]], read: Callable, *, block_hash: str,
                  suites: Sequence[str], n_keep: int, lane_d_cfg,
                  max_channels: int) -> list[dict]:
    """The settlement's public candidates: :func:`draw_bench`, each window
    built by lane D's public rule from ``read(suite, dataset, rows) ->
    {row: (C, L) array}``, then :func:`keep_bench` to ``n_keep``. Each record
    carries ``h`` / ``band`` and ``pool_series_id = <suite>:<series_id>``
    (lane B's one-window-per-series key), like the lane D public records."""
    from ..shared.lane_d_horizons import bands_on
    from ..validator.lane_d_public import build_window

    if int(n_keep) <= 0:
        return []
    shares = suite_shares(suites, int(n_keep))
    extra = ({"bands": tuple(lane_d_cfg.horizon_bands),
              "max_horizon": int(lane_d_cfg.max_horizon)} if bands_on(lane_d_cfg) else {})
    drawn = draw_bench(index, block_hash=str(block_hash), shares=shares,
                       horizon=int(lane_d_cfg.horizon), **extra)
    need: dict[tuple[str, str], set[int]] = {}
    for w in drawn:
        need.setdefault((w["suite"], w["dataset"]), set()).add(int(w["row"]))
    got: list[dict] = []
    by_key = {}
    for w in drawn:
        by_key.setdefault((w["suite"], w["dataset"]), []).append(w)
    for key in sorted(by_key):
        series = read(key[0], key[1], sorted(need[key]))
        for w in by_key[key]:
            win, _why = build_window(series[int(w["row"])], w, block_hash=str(block_hash),
                                     max_channels=int(max_channels))
            if win is not None:
                got.append({**win, "h": int(w["h"]),
                            **({"band": str(w["band"])} if w.get("band") else {}),
                            "pool_series_id": f"{win['source']}:{win['series_id']}"})
    return keep_bench(got, block_hash=str(block_hash), shares=shares)


# ── the data (pyarrow; the eval host only) ───────────────────────────────────


def suite_revisions(root, suites: Sequence[str]) -> dict:
    """``{suite: pinned revision}`` of the bench data at ``root``; raises when
    a configured suite is missing, incomplete or unpinned. GIFT-Eval / BOOM /
    TIME: the bench gate's own marker rule
    (:func:`cascade.validator.bench_identity.current_revisions`: a full,
    named revision whose recorded listing still matches); fev: the sha256 of
    its ``manifest.json`` (the bench gate's fev identity), every parquet file
    it lists re-hashed."""
    import json

    from ..validator.bench_identity import MARKER, listing_digest

    bad = sorted(set(suites) - set(SUITES))
    if bad:
        raise ValueError(f"unknown benchmark suites {bad} (known {sorted(SUITES)})")
    out = {}
    for s in sorted(set(suites)):
        d = Path(root) / SUITES[s]
        try:
            if s == "fev":
                manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
                for f in manifest["datasets"]:
                    raw = str(f["path"])
                    p = d / (raw.split("/fev/", 1)[1] if "/fev/" in raw else raw.lstrip("/"))
                    h = hashlib.sha256()
                    with open(p, "rb") as fh:
                        for chunk in iter(lambda fh=fh: fh.read(1 << 22), b""):
                            h.update(chunk)
                    if h.hexdigest() != str(f["sha256"]):
                        raise ValueError(f"{p.name}: sha256 is not the manifest's")
                blob = json.dumps(manifest, sort_keys=True, separators=(",", ":"),
                                  allow_nan=False)
                out[s] = hashlib.sha256(blob.encode()).hexdigest()
                continue
            marker = json.loads((d / MARKER).read_text(encoding="utf-8"))
            rev = marker["revision"]
            if (not isinstance(rev, str) or not rev or marker.get("patterns")
                    or "unknown" in rev or "partial" in rev):
                raise ValueError(f"revision {rev!r} is not a full pinned revision")
            if "listing_sha256" in marker and listing_digest(d) != (
                    marker.get("n_files"), marker["listing_sha256"]):
                raise ValueError("files do not match the recorded listing")
            out[s] = rev
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise ValueError(f"{d}: benchmark suite {s!r} missing, incomplete or unpinned "
                             f"({type(e).__name__}: {e})") from e
    return out


def _hf_units(suite_dir: Path) -> list[tuple[str, list[Path]]]:
    """``[(dataset, arrow files)]``: every ``save_to_disk`` directory (a
    ``dataset_info.json`` next to ``data-*.arrow``), by relative path."""
    out = []
    for info in sorted(suite_dir.rglob("dataset_info.json")):
        d = info.parent
        rel = d.relative_to(suite_dir).as_posix()
        if rel.split("/", 1)[0] == ".cache":
            continue
        files = sorted(d.glob("data-*.arrow"))
        if files:
            out.append((rel.replace(":", "_"), files))
    return out


def _read_arrow(path: Path):
    import pyarrow as pa

    src = pa.memory_map(str(path), "r")
    try:
        return pa.ipc.open_stream(src).read_all()
    except pa.ArrowInvalid:
        src.seek(0)
        return pa.ipc.open_file(src).read_all()


def _list_shape(col) -> tuple[np.ndarray, np.ndarray]:
    """``(lengths, n_channels)`` per row of a ``list<float>`` or
    ``list<list<float>>`` column (a channel-ragged row gets length 0)."""
    import pyarrow as pa
    import pyarrow.compute as pc

    lens, chans = [], []
    for chunk in col.chunks:
        if pa.types.is_list(chunk.type.value_type) or \
                pa.types.is_large_list(chunk.type.value_type):
            c = pc.fill_null(chunk.value_lengths(), 0).to_numpy(zero_copy_only=False)
            inner = pc.fill_null(chunk.flatten().value_lengths(), 0).to_numpy(
                zero_copy_only=False)
            starts = np.concatenate([[0], np.cumsum(c)[:-1]]).astype(np.int64)
            ln = np.zeros(len(c), dtype=np.int64)
            for i in np.flatnonzero(c > 0):
                seg = inner[starts[i]:starts[i] + c[i]]
                ln[i] = int(seg[0]) if (seg == seg[0]).all() else 0
            lens.append(ln)
            chans.append(c.astype(np.int64))
        else:
            ln = pc.fill_null(chunk.value_lengths(), 0).to_numpy(zero_copy_only=False)
            lens.append(ln.astype(np.int64))
            chans.append(np.ones(len(ln), dtype=np.int64))
    if not lens:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    return np.concatenate(lens), np.concatenate(chans)


def _row_array(col, row: int) -> np.ndarray:
    """Row ``row`` of a list column as a float64 ``(C, L)`` array (nulls NaN)."""
    import pyarrow as pa

    v = col[int(row)].values
    if v is None:
        return np.zeros((1, 0))
    if pa.types.is_list(v.type) or pa.types.is_large_list(v.type):
        chans = [np.asarray(v[i].values.to_numpy(zero_copy_only=False), dtype=np.float64)
                 for i in range(len(v))]
        return np.stack(chans) if chans else np.zeros((1, 0))
    return np.asarray(v.to_numpy(zero_copy_only=False), dtype=np.float64).reshape(1, -1)


def _fev_freq(ts) -> str:
    """A pandas-style frequency from a series' timestamps (the median step)."""
    t = np.asarray(ts, dtype="datetime64[s]").astype(np.int64)
    if t.size < 2:
        return ""
    s = int(np.median(np.diff(t)))
    if s <= 0:
        return ""
    if s % 86400 == 0 or s >= 27 * 86400:
        d = round(s / 86400)
        if d == 1:
            return "D"
        if d == 7:
            return "W"
        if 28 <= d <= 31:
            return "M"
        if 89 <= d <= 92:
            return "Q"
        if 365 <= d <= 366:
            return "A"
        return f"{d}D"
    if s % 3600 == 0:
        return f"{s // 3600}H"
    if s % 60 == 0:
        return f"{s // 60}T"
    return f"{s}S"


def _fev_units(fev_dir: Path) -> list[tuple[str, Path, list[str]]]:
    """``[(dataset, parquet, target columns)]`` of ``fev/tasks.yaml``: one
    unit per distinct (file, targets), named by its first task. The task's
    absolute ``dataset_path`` is resolved under ``fev_dir`` (the part after
    ``/fev/``), so the data may live under any bench root."""
    import yaml

    doc = yaml.safe_load((fev_dir / FEV_TASKS).read_text(encoding="utf-8")) or {}
    seen: dict[tuple[str, tuple[str, ...]], str] = {}
    out = []
    for t in doc.get("tasks") or []:
        raw = str(t["dataset_path"])
        rel = raw.split("/fev/", 1)[1] if "/fev/" in raw else raw.lstrip("/")
        tgt = t.get("target", "target")
        cols = [str(tgt)] if isinstance(tgt, str) else [str(c) for c in tgt]
        key = (rel, tuple(cols))
        if key in seen:
            continue
        name = str(t.get("task_name") or rel).replace(":", "_")
        seen[key] = name
        out.append((name, fev_dir / rel, cols))
    return sorted(out)


def suite_units(root, suite: str) -> list[tuple]:
    """The dataset units of ``suite`` under ``root``, in their fixed order:
    ``(dataset, arrow files)`` (GIFT-Eval / BOOM / TIME) or ``(dataset,
    parquet, target columns)`` (fev)."""
    sdir = Path(root) / SUITES[suite]
    return _fev_units(sdir) if suite == "fev" else _hf_units(sdir)


def _fev_first_freq(path: Path) -> str:
    """The frequency of a fev file from its first multi-point series' own
    timestamps (one record batch read, never the whole column)."""
    import pyarrow.parquet as pq

    for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=["timestamp"]):
        col = batch.column(0)
        for i in range(len(col)):
            v = col[i].values
            if v is not None and len(v) > 1:
                return _fev_freq(v.to_numpy(zero_copy_only=False))
        break
    return ""


def scan_suite(root, suite: str, units: Sequence[tuple] | None = None) -> list[dict]:
    """Every series of ``suite`` under ``root`` in its fixed order:
    ``[{dataset, row, length, n_channels, freq}]`` (lengths from the list
    offsets; no values are read)."""
    import pyarrow.compute as pc

    units = suite_units(root, suite) if units is None else units
    out: list[dict] = []
    if suite == "fev":
        import pyarrow.parquet as pq

        for name, path, cols in units:
            tab = pq.read_table(path, columns=list(cols))
            lens = [_list_shape(tab.column(c))[0] for c in cols]
            ln = lens[0].copy()
            for other in lens[1:]:
                ln[other != ln] = 0          # channel-ragged rows are never drawn
            freq = _fev_first_freq(path)
            out += [{"dataset": name, "row": i, "length": int(ln[i]), "n_channels": len(cols),
                     "freq": freq} for i in range(tab.num_rows)]
            del tab
        return out
    for name, files in units:
        row0 = 0
        for f in files:
            tab = _read_arrow(f)
            ln, ch = _list_shape(tab.column("target"))
            freqs = (pc.fill_null(tab.column("freq"), "").to_pylist()
                     if "freq" in tab.column_names else [""] * tab.num_rows)
            out += [{"dataset": name, "row": row0 + i, "length": int(ln[i]),
                     "n_channels": int(ch[i]), "freq": str(freqs[i])}
                    for i in range(tab.num_rows)]
            row0 += tab.num_rows
    return out


def read_rows(root, suite: str, dataset: str, rows: Sequence[int],
              units: Sequence[tuple] | None = None) -> dict[int, np.ndarray]:
    """``{row: (C, L) float64}`` for ``rows`` of one dataset of ``suite``."""
    want = sorted(set(int(r) for r in rows))
    out: dict[int, np.ndarray] = {}
    units = suite_units(root, suite) if units is None else units
    unit = next((u for u in units if u[0] == dataset), None)
    if unit is None:
        raise ValueError(f"{suite}: no dataset {dataset!r}")
    if suite == "fev":
        import pyarrow.parquet as pq

        _name, path, cols = unit
        tab = pq.read_table(path, columns=list(cols))
        for r in want:
            if not 0 <= r < tab.num_rows:
                continue
            out[r] = np.concatenate([_row_array(tab.column(c), r) for c in cols], axis=0)
    else:
        row0 = 0
        for f in unit[1]:
            tab = _read_arrow(f)
            col = tab.column("target")
            for r in want:
                if row0 <= r < row0 + tab.num_rows:
                    out[r] = _row_array(col, r - row0)
            row0 += tab.num_rows
    missing = sorted(set(want) - set(out))
    if missing:
        raise ValueError(f"{suite}/{dataset}: rows {missing[:5]} out of range")
    return out


def public_windows_from_suites(root, suites: Sequence[str], *, block_hash: str, lane_d_cfg,
                               max_channels: int, n_keep: int) -> tuple[list[dict], dict]:
    """The eval host's entry point: ``(candidates, revisions)`` of the
    benchmark-suite public half at ``root`` -- the settlement's ONE drawn
    suite (:func:`drawn_suite`) through :func:`bench_windows` over
    :func:`scan_suite` / :func:`read_rows`. ``revisions`` names only the
    drawn suite (so the dispatcher's log line says which suite was judged);
    every configured suite's data is checked first."""
    names = sorted(set(str(s) for s in suites))
    revs = suite_revisions(root, names)          # every configured suite: fail closed
    pick = drawn_suite(str(block_hash), names)
    units = {pick: suite_units(root, pick)}
    index = {pick: scan_suite(root, pick, units[pick])}
    ws = bench_windows(index, lambda s, d, r: read_rows(root, s, d, r, units[s]),
                       block_hash=str(block_hash), suites=[pick], n_keep=int(n_keep),
                       lane_d_cfg=lane_d_cfg, max_channels=int(max_channels))
    return ws, {pick: revs[pick]}


# ── the augmentation guard's parents (owner 2026-12-27) ─────────────────────


def aug_suites(block_hash: str, suites: Sequence[str]) -> list[str]:
    """The configured suites the settlement did NOT draw for its public half
    (name order): where the augmentation guard's parents come from. Empty
    with fewer than two suites configured."""
    names = sorted(set(str(s) for s in suites))
    if len(names) < 2:
        return []
    pick = drawn_suite(str(block_hash), names)
    return [s for s in names if s != pick]


def aug_block_seed(block_hash: str) -> str:
    """The seed string the aug parents' draw uses in place of the block hash
    (its own stream, so the parents never correlate with a public-half draw
    of the same suite under the same hash)."""
    return f"{block_hash}:{AUG_SEED_TAG}"


def aug_windows_from_suites(root, suites: Sequence[str], *, block_hash: str, lane_d_cfg,
                            max_channels: int, n_keep: int) -> tuple[list[dict], dict]:
    """The eval host's aug-parent candidates (owner 2026-12-27; the guard of
    #1134 had none: the public half takes the WHOLE drawn suite): ``n_keep``
    windows from the configured suites the settlement did not draw
    (:func:`aug_suites`), through the same :func:`bench_windows` rule (split
    equally between them, a short suite filled from the others), seeded by
    :func:`aug_block_seed` of the boundary block hash. ``(candidates,
    revisions of those suites)``; empty when there is no other suite or
    ``n_keep <= 0``. The scored public half is untouched."""
    others = aug_suites(str(block_hash), suites)
    if not others or int(n_keep) <= 0:
        return [], {}
    revs = suite_revisions(root, others)
    units = {s: suite_units(root, s) for s in others}
    index = {s: scan_suite(root, s, units[s]) for s in others}
    ws = bench_windows(index, lambda s, d, r: read_rows(root, s, d, r, units[s]),
                       block_hash=aug_block_seed(str(block_hash)), suites=others,
                       n_keep=int(n_keep), lane_d_cfg=lane_d_cfg,
                       max_channels=int(max_channels))
    return ws, {s: revs[s] for s in others}


__all__ = ["AUG_SEED_TAG", "DEFAULT_BENCH_ROOT", "SEED_TAG", "SUITES", "aug_block_seed",
           "aug_suites", "aug_windows_from_suites", "bench_windows", "draw_bench",
           "drawn_suite", "keep_bench", "public_windows_from_suites", "read_rows", "scan_suite",
           "suite_revisions", "suite_shares", "suite_units"]
