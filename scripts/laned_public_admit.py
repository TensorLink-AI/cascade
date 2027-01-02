#!/usr/bin/env python3
"""Lane D extra historical public sources: snapshot build + admission
(owner 2027-01-02, corpus expansion phase 2; cascade/eval/lane_d_public_extra.py).

Builder side; stdlib + numpy; nothing here runs in a settlement and nothing
downloads (the owner / operator fetches the publisher files into their own
empty directories first, recording the commands in the meta file). Steps:

1. ``build --adapter A --raw DIR [--raw DIR ...] --source NAME --meta META.json
   --out SNAPDIR``: parse the downloaded files (untrusted data: parsed only,
   never executed) with adapter ``A`` (cascade.eval.lane_d_public_adapters),
   drop what cannot be drawn (shorter than the lane D minimum for its
   frequency: 128 history points + the short band), dedup within the source
   (exact + near), then write the content-addressed snapshot
   (cascade.eval.lane_d_public_snapshot). META carries the licence matrix row,
   per-model contamination, the dataset -> domain map and the raw inputs'
   fetch recipe; the raw files' sha256 are added here.
2. ``admit --snapshot SNAPDIR [--exclude NAME=SNAPDIR ...] [--corpus-names
   FILE.json] --out ADMIT.json``: the licence gate, the name screen against
   the corpus name lists, the exact + near data compare against every
   ``--exclude`` snapshot, the contamination check; verdict ``admit`` or
   ``hold`` with reasons.
3. ``registry-entry --snapshot SNAPDIR --admit ADMIT.json``: prints the
   ``[[source]]`` TOML block for data/lane_d/public_extra_sources.toml.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

BUILD_SCHEMA = "lane-d-public-build/1"


def _min_length(freq: str) -> int:
    from cascade.shared.lane_d_horizons import bands_for
    from cascade.validator.lane_d_public import PUBLIC_MIN_HISTORY

    b = bands_for(freq, ["short"], max_horizon=2048)
    return PUBLIC_MIN_HISTORY + int(b["short"]) if b else 10**18


def cmd_build(a) -> int:
    import numpy as np

    from cascade.eval.lane_d_public_adapters import ADAPTERS
    from cascade.eval.lane_d_public_admit import licence_gate, self_dedup
    from cascade.eval.lane_d_public_extra import holdout_reserved
    from cascade.eval.lane_d_public_index import canonical_json, file_sha256
    from cascade.eval.lane_d_public_snapshot import write_snapshot

    if holdout_reserved(a.source) and not a.exclusion:
        print(f"build: {a.source} is a reserved holdout dataset (never scored)", file=sys.stderr)
        return 2
    meta = json.loads(Path(a.meta).read_text(encoding="utf-8"))
    raw = sorted(p for d in a.raw for p in Path(d).rglob("*") if p.is_file())
    if a.adapter_spec:
        from cascade.eval.lane_d_public_adapters import SPEC_ADAPTERS

        spec = json.loads(Path(a.adapter_spec).read_text(encoding="utf-8"))
        found, dropped = SPEC_ADAPTERS[a.adapter](raw, spec)
        meta = {**meta, "adapter_spec": spec}
    else:
        found, dropped = ADAPTERS[a.adapter](raw)
    report = {"schema": BUILD_SCHEMA, "adapter": a.adapter, "datasets": {}}
    keep_sets = {}
    for ds, ss in sorted(found.items()):
        if a.exclusion:      # an exclusion corpus for the data compare: kept whole
            keep_sets[ds] = list(ss)
            report["datasets"][ds] = {**dropped.get(ds, {}), "parsed": len(ss),
                                      "kept": len(ss)}
            continue
        if a.trim_leading_zeros or a.longest_run:
            ss = [t for t in (_repair(s, a) for s in ss) if t is not None]
        short = [s for s in ss if np.asarray(s.values).shape[-1] < _min_length(s.freq)]
        ok = [s for s in ss if np.asarray(s.values).shape[-1] >= _min_length(s.freq)]
        # data hygiene (recorded in the snapshot): a series too gappy or too
        # often zero cannot hold its windows (build_window drops them)
        sparse = [s for s in ok if _finite_share(s.values) < a.min_finite]
        zero = [s for s in ok if s not in sparse and _zero_share(s.values) > a.max_zero_share]
        ok = [s for s in ok if s not in sparse and s not in zero]
        dd = self_dedup({s.native_id: np.asarray(s.values) for s in ok})
        keep = set(dd["keep"])
        keep_sets[ds] = [s for s in ok if s.native_id in keep]
        report["datasets"][ds] = {**dropped.get(ds, {}), "parsed": len(ss),
                                  "too_short": len(short), "too_sparse": len(sparse),
                                  "mostly_zero": len(zero), "dup_exact": len(dd["exact"]),
                                  "dup_near": len(dd["near"]), "kept": len(keep_sets[ds])}
    keep_sets = {k: v for k, v in keep_sets.items() if v}
    verdict, why = licence_gate(meta.get("licence", {}))
    meta = {**meta, "inputs": [{"path": p.name, "size": p.stat().st_size,
                                "sha256": file_sha256(p)} for p in raw],
            "build": {"adapter": a.adapter, "licence_gate": verdict, "licence_why": why,
                      "min_finite": a.min_finite, "max_zero_share": a.max_zero_share,
                      "trim_leading_zeros": a.trim_leading_zeros, "longest_run": a.longest_run,
                      "datasets": report["datasets"]}}
    out = write_snapshot(a.out, source=a.source, datasets=keep_sets, meta=meta)
    report.update({k: out[k] for k in ("files_sha256", "n_series", "total_values")})
    report["index_sha256"] = out["manifest"]["index_sha256"]
    sys.stdout.write(canonical_json(report).decode() + "\n")
    return 0


def _repair(s, a):
    """Owner 2027-01-02 (phase 3): no value is ever filled. ``trim_leading_zeros``
    drops a leading run of exact zeros (an entity that did not exist yet, e.g. an
    interconnector before commissioning, reported as 0); ``longest_run`` keeps
    the longest run of fully observed points (every channel finite), so the
    missing points are left out rather than filled. The series' start moves to
    the kept run's first point."""
    import dataclasses

    import numpy as np

    from cascade.eval.lane_d_public_snapshot import shift_start

    v = np.asarray(s.values, dtype=np.float64)
    v2 = v.reshape(1, -1) if v.ndim == 1 else v
    i0, i1 = 0, v2.shape[1]
    if a.trim_leading_zeros:
        nz = np.flatnonzero((np.isfinite(v2) & (v2 != 0)).any(axis=0))
        if nz.size == 0:
            return None
        i0 = int(nz[0])
    if a.longest_run:
        ok = np.isfinite(v2[:, i0:]).all(axis=0)
        if not ok.any():
            return None
        d = np.diff(np.concatenate([[0], ok.astype(np.int8), [0]]))
        starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        j = int(np.argmax(ends - starts))
        i0, i1 = i0 + int(starts[j]), i0 + int(ends[j])
    if (i0, i1) == (0, v2.shape[1]):
        return s
    nv = v2[:, i0:i1] if v.ndim > 1 else v2[0, i0:i1]
    return dataclasses.replace(s, values=nv, start=shift_start(s.start, s.freq, i0))


def _finite_share(v) -> float:
    import numpy as np

    a = np.asarray(v, dtype=np.float64)
    return float(np.isfinite(a).mean()) if a.size else 0.0


def _zero_share(v) -> float:
    import numpy as np

    a = np.asarray(v, dtype=np.float64)
    f = a[np.isfinite(a)]
    return float((f == 0).mean()) if f.size else 1.0


def _series_of(snap: Path) -> dict:
    from cascade.eval.lane_d_public_index import iter_index_unpinned
    from cascade.eval.lane_d_public_snapshot import INDEX_DIR, read_snapshot_series

    return {r["series_id"]: read_snapshot_series(snap, r)[0]
            for r in iter_index_unpinned(snap / INDEX_DIR)}


def cmd_admit(a) -> int:
    from cascade.eval.lane_d_public_admit import (
        ADMIT_SCHEMA,
        FOLDER_THRESHOLD,
        check_contamination,
        compare,
        licence_gate,
        name_screen,
    )
    from cascade.eval.lane_d_public_index import canonical_json
    from cascade.eval.lane_d_public_snapshot import load_snapshot_meta

    snap = Path(a.snapshot)
    meta = load_snapshot_meta(snap)
    verdict, why = licence_gate(meta.get("licence", {}))
    reasons = [f"licence: {w}" for w in why]
    cont = meta.get("contamination") or {}
    reasons += [f"contamination: {w}" for w in check_contamination(cont)]
    if not cont:
        reasons.append("contamination: no per-model record")
    corpora = json.loads(Path(a.corpus_names).read_text(encoding="utf-8")) \
        if a.corpus_names else {}
    names = sorted({ds for ds in (meta.get("build") or {}).get("datasets", {})})
    hits = name_screen(names, corpora)
    cand = _series_of(snap)
    data = {}
    for spec in a.exclude:
        name, _, d = spec.partition("=")
        res = compare(cand, _series_of(Path(d)))
        data[name] = {"n_series": res["n_series"], "overlap_share": res["overlap_share"],
                      "overlapping": sorted(k for k, v in res["series"].items()
                                            if v["overlap"])[:50]}
        if res["overlap_share"] >= FOLDER_THRESHOLD:
            reasons.append(f"data: {res['overlap_share']:.4f} of series overlap {name}")
    rep = {"schema": ADMIT_SCHEMA, "source": meta.get("source"),
           "licence_verdict": verdict, "name_hits": hits, "data_compare": data,
           "contamination": cont, "verdict": "hold" if reasons else "admit",
           "reasons": reasons}
    Path(a.out).write_bytes(canonical_json(rep) + b"\n")
    print(rep["verdict"], *reasons, sep="\n  ")
    return 0


def _toml(x) -> str:
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, (int, float)):
        return repr(x)
    if isinstance(x, str):
        return json.dumps(x, ensure_ascii=False)
    if isinstance(x, dict):
        return "{ " + ", ".join(f"{json.dumps(k)} = {_toml(v)}" for k, v in x.items()) + " }"
    raise TypeError(type(x))


def cmd_registry_entry(a) -> int:
    from cascade.eval.lane_d_public_snapshot import INDEX_DIR, load_snapshot_meta

    snap = Path(a.snapshot)
    meta = load_snapshot_meta(snap)
    admit = json.loads(Path(a.admit).read_text(encoding="utf-8"))
    if admit.get("verdict") != "admit":
        print("registry-entry: the admit report is not 'admit'", file=sys.stderr)
        return 1
    man = json.loads((snap / INDEX_DIR / "manifest.json").read_text(encoding="utf-8"))
    from cascade.eval.lane_d_public_extra import holdout_reserved

    if holdout_reserved(meta["source"], man["files_sha256"], man["index_sha256"]):
        print("registry-entry: a reserved holdout dataset never enters the registry",
              file=sys.stderr)
        return 2
    total = sum(int(r["length"]) * int(r["n_channels"])
                for r in _iter_rows(snap / INDEX_DIR))
    src = meta["source"]
    lines = ["[[source]]", f"name = {_toml(src)}", f"repo = {_toml('private:' + src)}",
             f"revision = {_toml(man['files_sha256'])}", 'layout = "f64_concat"',
             f"index_sha256 = {_toml(man['index_sha256'])}",
             f"files_sha256 = {_toml(man['files_sha256'])}",
             f"n_series = {man['n_series']}", f"total_values = {total}",
             f"domains = {_toml(dict(sorted((meta.get('domains') or {}).items())))}"]
    if meta.get("publisher"):
        lines.append(f"publisher = {_toml(str(meta['publisher']))}")
    lic = meta["licence"]
    lines += ["", "[source.licence]"]
    lines += [f"{k} = {_toml(v)}" for k, v in lic.items()]
    lines += ["", "[source.contamination]"]
    lines += [f"{json.dumps(m)} = {_toml(v)}" for m, v in sorted(meta["contamination"].items())]
    print("\n".join(lines))
    return 0


def _iter_rows(index_dir: Path):
    from cascade.eval.lane_d_public_index import iter_index_unpinned

    return iter_index_unpinned(index_dir)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--adapter", required=True)
    b.add_argument("--raw", action="append", required=True)
    b.add_argument("--source", required=True)
    b.add_argument("--meta", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--min-finite", type=float, default=0.0,
                   help="drop series with a smaller finite share of their grid (0 = keep all)")
    b.add_argument("--max-zero-share", type=float, default=1.0,
                   help="drop series whose finite values are zero more often (1 = keep all)")
    b.add_argument("--adapter-spec", help="JSON spec for a spec-driven adapter (long_csv)")
    b.add_argument("--trim-leading-zeros", action="store_true",
                   help="drop a leading run of exact zeros (an entity not existing yet)")
    b.add_argument("--longest-run", action="store_true",
                   help="keep each series' longest fully observed run (never fill)")
    b.add_argument("--exclusion", action="store_true",
                   help="an exclusion corpus for admit --exclude: no length rule, no dedup")
    m = sub.add_parser("admit")
    m.add_argument("--snapshot", required=True)
    m.add_argument("--exclude", action="append", default=[], metavar="NAME=SNAPDIR")
    m.add_argument("--corpus-names")
    m.add_argument("--out", required=True)
    r = sub.add_parser("registry-entry")
    r.add_argument("--snapshot", required=True)
    r.add_argument("--admit", required=True)
    a = p.parse_args(argv)
    return {"build": cmd_build, "admit": cmd_admit,
            "registry-entry": cmd_registry_entry}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
