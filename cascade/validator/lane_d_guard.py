"""Lane D guard on the prior cascade eval pool (owner 2026-12-07).

Owner: "a guard on prior cascade eval pool (from beginning to up to 2 weeks
ago) and it must be better on average and not regressed on the lcb".

Why: settlement 9668700 crowned 537ba5ab on live windows whose targets were
observed before its reveal. The live score is now post-reveal targets only
(``[lane_d] embargo_hours = 0``, overlay keys). The guard checks the
challenger against KING_D on the eval pool history the subnet has built
from the first snapshot up to 25 Nov 2026 (owner 22:2x: "we use cascade eval
pools up to 25 Nov"), i.e. before lane D went live at block 9590400.

Source: the cascade eval pool snapshots (``<root>/snapshot-<block>-<sha12>/``:
one ``<series>.npy`` per series, its last ``horizon`` points the target,
everything before the history, and a ``metadata.json`` with each series'
``source`` and ``seasonal_period``), rebuilt on the archive host with each
snapshot's own provenance config, as_of and selection seed but the longest
history the forge archive holds up to that as_of (no context cap).
Every snapshot from the first one to the FIXED block ``guard_pool_max_block``
is eligible (default 9587260, the last block of 25 Nov 2026 UTC by the
chain's own Timestamp.Now: 2026-11-25T23:59:48Z; 9587261 is
2026-11-26T00:00:00Z). The draw ranks every
``(snapshot, series)`` by ``sha256(seed, snapshot, series)`` (``seed`` holds
the settlement and its block hash) and keeps the lowest, at most
``guard_per_feed`` per feed and ``guard_windows`` in all (a bounded heap:
the box streams the listing, ~5 s and well under 100 MB).

Archive and transfer (owner 2026-12-08): the snapshots are rebuilt with the
LONGEST history the forge archive holds up to each snapshot's as_of and kept
on the pool_d builder VM (the box has no room). Per settlement the box asks
the VM to draw and pack the bundle there (:func:`pack_main`; each window cut
to its last ``max(armed contexts) + horizon`` points, so the bundle scales
with the armed contexts, not the archive), then relays the bytes VM -> box
-> eval host as one OS pipe into ``guard-put`` (nothing held in box memory),
where it is cached by its sha256 under ``<cache_dir>/guard/`` and refused
unless the bytes hash to it. The settle request names the sha256 and each
window's id, feed, seasonal period and length. Each model is then forecast
at its own declared context.

Rule, per crowning candidate against KING_D on the windows both score:

* better on average: the mean clipped log ratio (the verdict's own
  per-window statistic, ``clamped_log_ratios`` at ``window_ratio_floor``)
  is > 0;
* not regressed on the LCB: the paired LCB per metric (``crps``, ``mase``;
  the §1.3b gate's statistic) is >= ``-tau_public``.

How it reaches the signed report (owner 2026-12-07: "no satellite
updates"): per metric the guard's FOLDED value is

    g_m = min(LCB_m, mean_gain - tau_public - 1e-9)

with ``mean_gain = 1 - exp(-mean clipped log ratio)`` (+ = the challenger is
better). ``g_m < -tau_public`` exactly when ``LCB_m < -tau_public`` (regressed
on the LCB) or ``mean_gain <= 0`` (not better on average). ``g`` folds into
the gate's signed ``king_d`` LCBs (elementwise minimum), so the frozen
satellites' released ``paired_gate`` rule ("any LCB below -tau blocks that
reference") re-derives the block from the signed numbers. The signed
``king_d`` value is therefore the guard's folded value, not a bare LCB, when
the guard binds; the bare LCBs, the mean and the folded values are all
recorded separately in ``extensions.eval_pool_guard``. A candidate the guard
cannot score is ``bench_hold``.

Main validator only: ``guard_*`` are not signed parameters and not overlay
keys. ``guard_windows = 0`` (the default) is off.
"""

from __future__ import annotations

import hashlib
import heapq
import io
import json
import logging
import math
import os
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np

log = logging.getLogger("cascade.validator.lane_d_guard")

GUARD_METRICS = ("crps", "mase")
GUARD_EXTENSION = "eval_pool_guard"
GUARD_SUBDIR = "guard"
MIN_HISTORY = 256             # the eval pool builder's min_context
_SEED_TAG = "cascade|lane_d|eval_pool_guard|v1"
_SNAPSHOT_RE = re.compile(r"^snapshot-(\d+)-([0-9a-f]{12})$")
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")


def guard_on(cfg) -> bool:
    return int(getattr(cfg, "guard_windows", 0) or 0) > 0


def guard_seed(boundary: int, block_hash: str) -> str:
    return f"lane-d/1:guard:{int(boundary)}:{block_hash}"


def max_guard_block(boundary: int, cfg) -> int:
    """The newest snapshot block the guard may draw from: the fixed
    ``guard_pool_max_block`` (never later than the boundary itself)."""
    return min(int(cfg.guard_pool_max_block), int(boundary))


def _feed(stem: str) -> str:
    """The series' feed from its file name (``tsforge__<feed>__...``)."""
    if stem.startswith("tsforge__"):
        return stem[len("tsforge__"):].split("__", 1)[0]
    return stem


def _rank(seed: str, snap: str, stem: str) -> str:
    return hashlib.sha256(f"{_SEED_TAG}\n{seed}\n{snap}\n{stem}".encode()).hexdigest()


def guard_snapshots(root, max_block: int) -> list[str]:
    """The eval pool snapshot directory names at or before ``max_block``,
    oldest first."""
    out = []
    try:
        names = os.listdir(root)
    except OSError:
        return []
    for n in names:
        m = _SNAPSHOT_RE.match(n)
        if m and int(m.group(1)) <= int(max_block) and (Path(root) / n).is_dir():
            out.append((int(m.group(1)), n))
    return [n for _, n in sorted(out)]


def draw_guard_set(root, *, boundary: int, block_hash: str, cfg, slack: int = 8
                   ) -> list[tuple[str, str, str]]:
    """``[(snapshot, series stem, feed)]`` in rank order: the
    ``slack * guard_windows`` lowest-ranked candidates (the per-feed cap and
    unscoreable arrays are applied by :func:`build_guard_bundle`), streamed
    through one bounded heap so the box never holds the whole listing."""
    seed = guard_seed(boundary, block_hash)
    cap = max(1, int(cfg.guard_windows)) * max(1, int(slack))
    heap: list = []
    for snap in guard_snapshots(root, max_guard_block(boundary, cfg)):
        try:
            it = os.scandir(Path(root) / snap)
        except OSError:
            continue
        with it:
            for e in it:
                if not e.name.endswith(".npy"):
                    continue
                stem = e.name[:-4]
                # a max-heap of the cap lowest ranks (the rank's hex inverted)
                item = (_neg(_rank(seed, snap, stem)), snap, stem)
                if len(heap) < cap:
                    heapq.heappush(heap, item)
                elif item > heap[0]:
                    heapq.heapreplace(heap, item)
    out = sorted((_neg(neg), snap, stem) for neg, snap, stem in heap)
    return [(snap, stem, _feed(stem)) for _, snap, stem in out]


def _neg(hexstr: str) -> str:
    return hexstr.translate(str.maketrans("0123456789abcdef", "fedcba9876543210"))


def _picked_meta(root, picks: Sequence[tuple[str, str, str]]) -> dict[tuple[str, str], dict]:
    """``{(snapshot, stem): its metadata record}`` for the picks only: each
    snapshot's ``metadata.json`` is parsed once and dropped (the box never
    holds a hundred of them)."""
    want: dict[str, set[str]] = {}
    for snap, stem, _ in picks:
        want.setdefault(snap, set()).add(stem)
    out = {}
    for snap, stems in want.items():
        try:
            meta = json.loads((Path(root) / snap / "metadata.json").read_text("utf-8"))
        except (OSError, ValueError):
            continue
        for stem in stems:
            rec = meta.get(stem) if isinstance(meta, dict) else None
            if isinstance(rec, dict):
                out[(snap, stem)] = {"source": rec.get("source"),
                                     "seasonal_period": rec.get("seasonal_period")}
        del meta
    return out


def build_guard_bundle(root, picks: Sequence[tuple[str, str, str]], cfg,
                       max_points: int | None = None) -> tuple[bytes, list[dict]]:
    """``(npz bytes, windows)``: up to ``guard_windows`` scoreable 1-D series
    from ``picks`` (rank order), at most ``guard_per_feed`` per feed, each
    kept to its last ``max_points`` points (the longest armed context plus
    the horizon: the bundle scales with the armed contexts, never with the
    archive). Array ``w<i>`` is window ``i``; ``windows[i]`` is ``{"id",
    "feed", "sp", "n"}`` (``n`` = the points the bundle holds)."""
    h = int(cfg.horizon)
    n_max, per = int(cfg.guard_windows), int(cfg.guard_per_feed)
    arrays, wins, feeds = {}, [], {}
    metas = _picked_meta(root, picks)
    for snap, stem, f in picks:
        if len(wins) >= n_max:
            break
        if feeds.get(f, 0) >= per:
            continue
        try:
            # incident-ok: IR010 one drawn series, memory-mapped and cut to max_points
            a = np.load(Path(root) / snap / f"{stem}.npy", mmap_mode="r", allow_pickle=False)
        except (OSError, ValueError):
            continue
        if a.ndim != 1 or a.size < MIN_HISTORY + h:
            continue
        tgt = np.asarray(a[-h:], dtype=np.float64)
        if not np.isfinite(tgt).all() or float(np.abs(tgt).sum()) <= 0.0:
            continue
        rec = metas.get((snap, stem)) or {}
        keep = np.asarray(a if max_points is None else a[-int(max_points):], dtype=np.float32)
        arrays[f"w{len(wins)}"] = keep
        wins.append({"id": f"{snap}/{stem}", "feed": str(rec.get("source") or f),
                     "sp": int(rec.get("seasonal_period") or 1), "n": int(keep.size)})
        feeds[f] = feeds.get(f, 0) + 1
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue(), wins


def prepare_guard(*, pack: Callable[[], Mapping] | None,
                  relay: Callable[[Mapping], None] | None) -> dict:
    """Box: the settle request's ``guard`` record ``{"sha256", "windows"}``.
    ``pack()`` draws and packs the bundle ON the archive host (the builder VM,
    :func:`pack_main`) and returns its ``{"sha256", "windows", "path"}``;
    ``relay(meta)`` streams those bytes to the eval host's ``guard-put``
    (sha-checked there). Any failure, or no archive host, is ``{"error"}``:
    the eval host then holds every candidate (never crowns)."""
    if pack is None or relay is None:
        return {"error": "no guard archive host or no guard upload on this eval host"}
    try:
        meta = dict(pack())
        if not meta.get("windows"):
            return {"error": "no scoreable eval pool window at or before the cutoff block"}
        if not _SHA_RE.match(str(meta.get("sha256") or "")):
            return {"error": "the archive host named no bundle sha256"}
        relay(meta)
    except Exception as e:  # noqa: BLE001 — infrastructure: hold, never crown
        log.warning("lane_d_guard_prepare_failed %s", e)
        return {"error": str(e)[:300]}
    return {"sha256": str(meta["sha256"]), "windows": list(meta["windows"])}


def pack_bundle(root, out_dir, *, boundary: int, block_hash: str, cfg,
                max_points: int, keep: int = 8) -> dict:
    """Archive host: draw, pack and write ``<out_dir>/<sha256>.npz`` (atomic;
    the ``keep`` newest kept); ``{"sha256", "bytes", "windows", "path"}``."""
    picks = draw_guard_set(root, boundary=boundary, block_hash=block_hash, cfg=cfg)
    data, wins = build_guard_bundle(root, picks, cfg, max_points=max_points)
    sha = hashlib.sha256(data).hexdigest()
    path = store_bundle(out_dir, data, sha, keep=keep) if wins else None
    return {"sha256": sha, "bytes": len(data), "windows": wins,
            "path": None if path is None else str(path)}


def pack_main(argv: Sequence[str] | None = None) -> int:
    """``python -P -m cascade.validator.lane_d_guard pack ...`` on the archive
    host: one JSON line (:func:`pack_bundle`) on stdout."""
    import argparse
    from types import SimpleNamespace

    p = argparse.ArgumentParser(prog="lane_d_guard")
    sub = p.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("pack", help="draw + pack one settlement's guard bundle")
    k.add_argument("--root", type=Path, required=True, help="the guard eval pool archive")
    k.add_argument("--out-dir", type=Path, required=True)
    k.add_argument("--boundary", type=int, required=True)
    k.add_argument("--block-hash", required=True)
    k.add_argument("--windows", type=int, required=True)
    k.add_argument("--per-feed", type=int, required=True)
    k.add_argument("--max-block", type=int, required=True)
    k.add_argument("--horizon", type=int, required=True)
    k.add_argument("--max-points", type=int, required=True)
    a = p.parse_args(argv)
    cfg = SimpleNamespace(guard_windows=a.windows, guard_per_feed=a.per_feed,
                          guard_pool_max_block=a.max_block, horizon=a.horizon)
    out = pack_bundle(a.root, a.out_dir, boundary=a.boundary, block_hash=a.block_hash,
                      cfg=cfg, max_points=a.max_points)
    print(json.dumps(out, sort_keys=True))
    return 0 if out["path"] else 3


def store_bundle(guard_dir, data: bytes, sha: str, keep: int = 8) -> Path:
    """Eval host: write a bundle under ``guard_dir/<sha>.npz`` (refused unless
    the bytes hash to ``sha``), keeping the ``keep`` newest."""
    if not _SHA_RE.match(str(sha)) or hashlib.sha256(data).hexdigest() != sha:
        raise ValueError("guard bundle bytes do not hash to the named sha256")
    d = Path(guard_dir)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{sha}.npz"
    if not path.exists():
        tmp = d / f".{sha}.tmp"
        tmp.write_bytes(data)
        os.replace(tmp, path)
    olds = sorted(d.glob("*.npz"), key=lambda p: p.stat().st_mtime, reverse=True)
    for p in olds[keep:]:
        if p != path:
            p.unlink(missing_ok=True)
    return path


MAX_BUNDLE_BYTES = 256 * 1024 * 1024     # audit 2026-12-08: guard-put byte cap


def store_bundle_stream(guard_dir, stream, sha: str, *, max_bytes: int = MAX_BUNDLE_BYTES,
                        keep: int = 8, chunk: int = 1 << 20) -> tuple[Path, int]:
    """Eval host: hash and write ``stream`` in chunks to ``guard_dir/<sha>.npz``
    (never held whole in memory); refused (nothing kept) above ``max_bytes``
    or unless the bytes hash to ``sha``. ``(path, bytes)``."""
    if not _SHA_RE.match(str(sha)):
        raise ValueError("guard bundle sha256 is not 64 lowercase hex digits")
    d = Path(guard_dir)
    d.mkdir(parents=True, exist_ok=True)
    path, tmp = d / f"{sha}.npz", d / f".{sha}.{os.getpid()}.tmp"
    h, n = hashlib.sha256(), 0
    try:
        with open(tmp, "wb") as f:
            while True:
                b = stream.read(chunk)
                if not b:
                    break
                n += len(b)
                if n > int(max_bytes):
                    raise ValueError(f"guard bundle over the {int(max_bytes)} byte cap")
                h.update(b)
                f.write(b)
        if h.hexdigest() != sha:
            raise ValueError("guard bundle bytes do not hash to the named sha256")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    olds = sorted(d.glob("*.npz"), key=lambda p: p.stat().st_mtime, reverse=True)
    for p in olds[keep:]:
        if p != path:
            p.unlink(missing_ok=True)
    return path, n


def load_guard_windows(guard_dir, guard: Mapping, horizon: int) -> list[dict]:
    """Eval host: the request's guard windows from the cached bundle
    (``ValueError`` when it is absent or does not hash to its sha256)."""
    sha = str(guard.get("sha256") or "")
    path = Path(guard_dir) / f"{sha}.npz"
    if not _SHA_RE.match(sha) or not path.is_file():
        raise ValueError(f"guard bundle {sha[:12]} is not cached on this host")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"guard bundle {sha[:12]} does not hash to its name")
    h = int(horizon)
    out = []
    # incident-ok: IR010 the eval host (lane_d_settle), one ~9 MB guard bundle
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        for i, w in enumerate(guard["windows"]):
            a = np.asarray(z[f"w{i}"], dtype=np.float64)
            out.append({"window_id": str(w["id"]), "feed": str(w["feed"]),
                        "seasonal_period": int(w["sp"]), "history": a[:-h], "target": a[-h:]})
    return out


def guard_scores(forecaster, digests: Sequence[str], need: Mapping[str, int],
                 windows: Sequence[Mapping], horizon: int,
                 errors: dict[str, str] | None = None) -> dict[str, tuple[list, list]]:
    """``{digest: (crps list, mase list)}`` on ``windows`` (``nan`` where a
    window does not score). A digest without a context in ``need`` is left
    out. Audit 2026-12-08: a forecaster failure (or a malformed forecast) is
    that digest's alone: it is left out and its reason goes in ``errors``,
    never failing the other digests."""
    from ..eval.lane_d_scorer import score_window

    out = {}
    for dg in dict.fromkeys(digests):
        if dg not in need or not windows:
            continue
        try:
            arr = np.asarray(forecaster.forecast(
                dg, context=int(need[dg]), horizon=int(horizon),
                windows=[{"window_id": w["window_id"], "history": w["history"]}
                         for w in windows]), dtype=np.float64)
            if arr.ndim < 1 or arr.shape[0] != len(windows):
                raise ValueError(f"{arr.shape[0] if arr.ndim else 0} rows for "
                                 f"{len(windows)} windows")
        except Exception as e:  # noqa: BLE001 — this digest's own failure
            if errors is not None:
                errors[dg] = f"guard forecast of {dg[:12]} failed: {str(e)[:200]}"
            log.warning("lane_d_guard_forecast_failed %s %s", dg[:16], str(e)[:200])
            continue
        crps, mase = [], []
        for k, w in enumerate(windows):
            try:
                c, m = score_window(arr[k], w["target"], w["history"], w["seasonal_period"])
            except ValueError:
                c, m = float("nan"), float("nan")
            crps.append(float(c))
            mase.append(float(m))
        out[dg] = (crps, mase)
    return out


def guard_result(scores: Mapping[str, tuple], candidate: str, king: str, feeds: Sequence[str],
                 cfg, seed: str) -> dict | None:
    """``{"n", "feeds", "mean_log_ratio", "mean_gain", "better_on_average",
    "lcb": {metric}, "lcb_ok"}`` of ``candidate`` against KING_D on the
    windows both score (finite, positive), or ``None`` (nothing shared)."""
    from ..eval.bootstrap import clamped_log_ratios, log_gain
    from ..eval.expert_lane import paired_geomean_lcb

    if candidate not in scores or king not in scores:
        return None
    c = np.asarray(scores[candidate], dtype=np.float64)
    k = np.asarray(scores[king], dtype=np.float64)
    ok = (np.isfinite(c).all(axis=0) & (c > 0).all(axis=0)
          & np.isfinite(k).all(axis=0) & (k > 0).all(axis=0))
    n = int(ok.sum())
    if n == 0:
        return None
    x = clamped_log_ratios(k[0][ok], k[1][ok], c[0][ok], c[1][ok],
                           floor=float(cfg.window_ratio_floor))
    mean = float(np.mean(x))
    lcb = {m: float(paired_geomean_lcb(k[j][ok], c[j][ok], alpha=float(cfg.alpha),
                                       B=int(cfg.bootstrap_B), seed=f"{_SEED_TAG}|{seed}|{m}"))
           for j, m in enumerate(GUARD_METRICS)}
    tau = float(cfg.tau_public)
    gain = log_gain(mean)
    if not all(math.isfinite(v) for v in (mean, gain, *lcb.values())):
        return None        # audit 2026-12-08: a non-finite statistic holds, never passes
    return {"n": n, "feeds": len({f for f, o in zip(feeds, ok, strict=True) if o}),
            "mean_log_ratio": mean, "mean_gain": gain,
            "better_on_average": bool(mean > 0.0), "lcb": lcb,
            "lcb_ok": bool(all(v >= -tau for v in lcb.values())),
            "folded": folded_values(lcb, gain, tau)}


def folded_values(lcb: Mapping[str, float], mean_gain: float, tau: float) -> dict[str, float]:
    """Per metric ``min(LCB_m, mean_gain - tau - 1e-9)`` (module docstring):
    below ``-tau`` exactly when the LCB regressed or the mean gain is <= 0.
    ``ValueError`` on any non-finite input (``min(x, nan)`` is ``x``)."""
    vals = [float(mean_gain), float(tau), *(float(lcb[m]) for m in GUARD_METRICS)]
    if not all(math.isfinite(v) for v in vals):
        raise ValueError("guard statistic is not finite")
    return {m: float(min(float(lcb[m]), float(mean_gain) - float(tau) - 1e-9))
            for m in GUARD_METRICS}


def guard_usable(g) -> bool:
    """A guard result the gate may fold: present, with finite folded values
    (audit 2026-12-08: anything else holds)."""
    try:
        return isinstance(g, Mapping) and all(
            math.isfinite(float(g["folded"][m])) for m in GUARD_METRICS)
    except (KeyError, TypeError, ValueError):
        return False


def compute_guard(forecaster, *, guard_dir, guard: Mapping | None, cfg, seed: str,
                  candidates: Sequence[str], king_d: str, need: Mapping[str, int]
                  ) -> dict | None:
    """Eval host: the settlement's guard record (plain JSON) ``{"sha256",
    "windows", "feeds", "results": {digest: guard_result | None}}``;
    ``None`` when the guard is off. A missing or failed bundle gives every
    candidate ``None`` (the box holds it), with the reason in ``error``."""
    if not guard_on(cfg):
        return None
    cands = list(dict.fromkeys(candidates))
    empty = {"sha256": None, "windows": 0, "feeds": 0, "results": {d: None for d in cands}}
    if not cands:
        return {**empty, "results": {}}
    if not isinstance(guard, Mapping) or "sha256" not in guard:
        why = guard.get("error") if isinstance(guard, Mapping) else None
        return {**empty, "error": str(why or "the settle request carries no guard bundle")}
    try:
        wins = load_guard_windows(guard_dir, guard, int(cfg.horizon))
    except Exception as e:  # noqa: BLE001 — infrastructure: the box holds, never crowns
        log.warning("lane_d_guard_failed %s", e)
        return {**empty, "sha256": guard.get("sha256"), "error": str(e)[:300]}
    errors: dict[str, str] = {}
    # KING_D first: without its scores no candidate can be compared
    scores = guard_scores(forecaster, [king_d, *cands], need, wins, int(cfg.horizon),
                          errors=errors)
    feeds = [w["feed"] for w in wins]
    out = {"sha256": guard["sha256"], "windows": len(wins), "feeds": len(set(feeds))}
    if king_d not in scores:
        why = errors.get(king_d) or f"KING_D {king_d[:12]} has no guard context or scores"
        return {**out, "results": {d: None for d in cands}, "king_error": why,
                "errors": errors}
    res = {}
    for d in cands:
        r = guard_result(scores, d, king_d, feeds, cfg, seed) if d in scores else None
        if r is None and d not in errors:
            errors[d] = (f"guard statistic of {d[:12]} is missing or not finite"
                         if d in scores else f"no guard scores for {d[:12]}")
        res[d] = r
    return {**out, "results": res, **({"errors": errors} if errors else {})}


def merge_into_gate(result: dict, guard: Mapping | None, tau: float) -> dict:
    """One signed ``gate.results[]`` item with the guard's folded KING_D
    values (:func:`folded_values`: the LCB and "better on average" rules in
    one number) folded in (elementwise minimum); outcome and ``blocked_by``
    re-derived by the released rule (any value below ``-tau`` blocks that
    reference). ``bench_hold`` / ``checkpoint_fault`` results and a missing
    guard come back unchanged."""
    if guard is None or result.get("outcome") not in ("pass", "gate_regression") \
            or not isinstance(result.get("lcb"), dict):
        return result
    if not guard_usable(guard):
        raise ValueError("an unusable guard result reached the gate fold")
    lcb = {r: dict(v) for r, v in result["lcb"].items()}
    lcb["king_d"] = {m: float(min(float(lcb["king_d"][m]), float(guard["folded"][m])))
                     for m in GUARD_METRICS}
    below = sorted(r for r in lcb if any(float(lcb[r][m]) < -float(tau) for m in GUARD_METRICS))
    return {**result, "lcb": lcb, "outcome": "gate_regression" if below else "pass",
            "blocked_by": below}


if __name__ == "__main__":
    import sys

    raise SystemExit(pack_main(sys.argv[1:]))


__all__ = ["GUARD_EXTENSION", "GUARD_METRICS", "GUARD_SUBDIR", "build_guard_bundle",
           "compute_guard", "draw_guard_set", "folded_values", "guard_on", "guard_usable",
           "store_bundle_stream", "MAX_BUNDLE_BYTES", "guard_result", "guard_scores",
           "guard_seed", "guard_snapshots", "load_guard_windows", "max_guard_block",
           "merge_into_gate", "pack_bundle", "pack_main", "prepare_guard", "store_bundle"]
