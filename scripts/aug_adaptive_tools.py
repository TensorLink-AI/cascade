#!/usr/bin/env python3
"""Report-only tools for the adaptive augmentation guard (owner 2026-12-28;
docs/LANE_D.md "Adaptive augmentation guard"). Main-only; nothing here writes
a production cache or the live pool state.

    prep       a window set: N parents + their copies under every transform
               (lane D: a public-half cut on the eval host; lane B: a pickle
               of windows). Numpy only.
    score      one model's CRPS / MASE on the parents and every copy, through
               the guard's own scorer (cascade.eval.lane_d_scorer.score_window):
               a lane D digest (--model, the eval host's sandboxed prefetch
               path), Timestral (--timestral) or any forecaster callable
               (--forecaster pkg.mod:fn, e.g. in the lane B judge image).
    entry      the ENTRY TEST per transform from the OUTSIDE honest panel's
               scores on one or more public cuts (Chronos-3 from the lane B
               judge image, Timestral-209M from the lane D eval host; owner
               2026-12-28 21:40), optionally written into the private
               manifest (cascade.shared.aug_honest.entry_verdict).
    retention  per model and transform, retention against a reference model
               (edge on the copies / edge on the same parents), torch-free.
    replay     the pool lifecycle over past settlements (block hashes, or a
               block range read from the lane D reports), from a COPY of the
               pool state: the transforms drawn, their settings (a probe
               draw), and every held_back -> main -> retired transition.
               Never writes the state it reads.

Typical entry test (one window set per public cut; Timestral on the lane D
eval host, Chronos-3 in the lane B judge image, then anywhere)::

    aug_adaptive_tools.py prep --cut-dir /workspace/lane_d_public_cache/cut --cut KEY \\
        --private-dir /root/cascade-aug-private --parents 300 --out wins.pkl
    aug_adaptive_tools.py score --wins wins.pkl --timestral SNAPSHOT --name timestral --out out
    aug_adaptive_tools.py score --wins wins.pkl --forecaster MOD:FN --name chronos3 --out out
    aug_adaptive_tools.py entry --cut 36b222d9=outA --cut 99dd07ce=outB \\
        [--manifest M --write]

The entry statistics (cascade/shared/aug_honest.py; every one a per-window
clamped log-ratio of the lane D window score sqrt(crps * mase), +- log 2,
never a mean CRPS): per cut, each panel model's robust move parents -> copies
and the pair's edge (Chronos-3 over Timestral) on the parents and on the
copies, on the copies both scored. A transform PASSES when the pair's edge
moves by at most --edge-move and the order holds on every cut both were
scored on, every model's robust move agrees across its cuts within
--stability, and at least --min-cuts cuts (--min-full-cuts with both) count.
Calibration 2026-12-28 (cut 36b222d9 both, 99dd07ce Timestral): max |pair
edge move| 0.036, max cross-cut spread 0.070; the hard structure-breaking
disguises move both models 13-23% and keep their order.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np

CONTEXTS = (4096, 8192, 16384, 32768, 65536, 131072)
SCHEMA = "cascade-aug-entry-test/1"
MIN_COPIES = 50


def _registry():
    try:
        from cascade.shared import aug_registry as R
    except ImportError:          # an eval host on an older release: an overlay copy
        from cascade_aug import aug_registry as R  # type: ignore[no-redef]
    return R


def _lifecycle():
    try:
        from cascade.shared import aug_lifecycle as LC
    except ImportError:
        from cascade_aug import aug_lifecycle as LC  # type: ignore[no-redef]
    return LC


def _rank(seed: str, wid: str) -> str:
    return hashlib.sha256(f"{seed}:{wid}".encode()).hexdigest()


def _read_cut(cut_dir: Path, key: str):
    from cascade.eval.lane_d_public_cut import CutCache

    with open(cut_dir / f"{key}.cut", "rb") as f:   # no LRU touch (CutCache.load utimes)
        return CutCache._read(f, key)


def _own(w):
    return {k: (np.array(v) if isinstance(v, np.ndarray) else v) for k, v in w.items()}


def _series(w) -> str:
    return str(w.get("pool_series_id") or w.get("series_id") or w["window_id"]).split("~", 1)[0]


# ── prep ────────────────────────────────────────────────────────────────────


def build_set(wins, *, private_dir, parents: int, seed: str, exclude=(), only=(),
              max_history: int = 4096, min_finite_history: int = 32) -> dict:
    """The window set: the first ``parents`` windows in ``sha256(seed:id)``
    order (``exclude`` substrings of the id left out) and, per transform,
    one copy of each parent it applies to (``copy_rng(seed, parent,
    transform)``, the guard's copy builder). Pool transforms take partners
    from the other windows of the parent's dataset and channel count."""
    R = _registry()
    pool = [w for w in wins if not any(s in str(w["window_id"]) for s in exclude)]
    chosen = sorted(pool, key=lambda w: _rank(seed, str(w["window_id"])))[:int(parents)]
    reg = R.registry(private_dir)
    names = list(only) or sorted(reg)
    groups: dict = {}
    for w in sorted(pool, key=lambda w: str(w["window_id"])):
        c = R.T.channels(w)
        if c is not None:
            groups.setdefault((str(w.get("source")), str(w.get("family")), int(c)), []).append(w)
    copies: dict[str, list] = {}
    for name in names:
        t = reg[name]
        out = []
        for p in chosen:
            h = int(p["h"]) if p.get("h") else None
            got = R.T.window_series(p, h, int(max_history))
            if got is None:
                continue
            S, L = got
            mates = [q for q in groups.get((str(p.get("source")), str(p.get("family")),
                                            int(S.shape[0])), ()) if _series(q) != _series(p)]
            pl = R.T.WindowPool(mates, int(max_history)) if t.needs_pool else ()
            made = R.make_copy(t, S, L, R.copy_rng(seed, str(p["window_id"]), name), pl,
                               min_finite_history=int(min_finite_history), max_draws=16)
            if made is None:
                continue
            hist, tgt, _rec = made
            if np.ndim(p["history"]) == 1:
                hist, tgt = hist[0], tgt[0]
            keep = {k: v for k, v in p.items() if k not in ("window_id", "history", "target")}
            out.append({**keep, "window_id": f"x|{p['window_id']}|{name}",
                        "parent": p["window_id"], "aug_family": name, "history": hist,
                        "target": tgt})
        copies[name] = out
    return {"schema": SCHEMA, "seed": seed, "exclude": list(exclude),
            "registry_sha256": R.load_private(private_dir).sha256 if private_dir else None,
            "parents": [_own(w) for w in chosen], "copies": copies}


def prep(a) -> None:
    if a.windows_pkl:
        with open(a.windows_pkl, "rb") as f:
            wins = pickle.load(f)
        src = {"windows_pkl": a.windows_pkl}
    else:
        wins, _info = _read_cut(Path(a.cut_dir), a.cut)
        src = {"cut": a.cut}
    t0 = time.time()
    ws = build_set(wins, private_dir=a.private_dir, parents=a.parents, seed=a.seed,
                   exclude=[s for s in (a.exclude or "").split(",") if s],
                   only=[n for n in (a.only or "").split(",") if n], max_history=a.max_history,
                   min_finite_history=a.min_finite_history)
    ws.update(src)
    for n, v in ws["copies"].items():
        print(f"{n}: {len(v)} copies", flush=True)
    print(f"{len(ws['parents'])} parents, {round(time.time() - t0, 1)} s", flush=True)
    with open(a.out, "wb") as f:
        pickle.dump(ws, f)


# ── score ───────────────────────────────────────────────────────────────────


def _groups_h(wins):
    by_h: dict = {}
    for w in wins:
        by_h.setdefault(int(np.shape(w["target"])[-1]), []).append(w)
    return by_h


def _rows_of(w):
    h = np.asarray(w["history"], dtype=np.float64)
    return [h] if h.ndim == 1 else [h[c] for c in range(h.shape[0])]


def score_rows(wins, fc) -> list[dict]:
    """The guard's per-window scores (``score_window`` on the scale history),
    ``None`` where a window does not score."""
    from cascade.eval.lane_d_scorer import score_window
    from cascade.validator.lane_d_public import scale_history

    rows = []
    for w in wins:
        try:
            c, m = score_window(np.asarray(fc[w["window_id"]], dtype=np.float64), w["target"],
                                scale_history(w["history"]), int(w["seasonal_period"]))
            c, m = float(c), float(m)
            if not (math.isfinite(c) and math.isfinite(m)):
                c = m = None
        except (ValueError, KeyError):
            c = m = None
        rows.append({"window_id": w["window_id"], "parent": w.get("parent", w["window_id"]),
                     "aug_family": w.get("aug_family"), "crps": c, "mase": m})
    return rows


def _forecaster(a):
    """``(name, forecast(windows, horizon) -> {window_id: (h, 9) | (C, h, 9)})``."""
    ctx = int(a.context)
    if a.forecaster:
        mod, _, fn = a.forecaster.partition(":")
        f = getattr(importlib.import_module(mod), fn)
        return a.name or fn, lambda ws, hz: f([{**w, "history": np.asarray(
            w["history"])[..., -ctx:]} for w in ws], hz, ctx)
    if a.timestral:
        from cascade.eval.lane_d_scorer import SCORING_LEVELS
        from cascade.eval.timestral_adapter import TimestralQuantileForecaster, batched_forecasts

        f = TimestralQuantileForecaster.from_dir(a.timestral, device=a.device)

        def fc(ws, hz):
            q = batched_forecasts(f, [r[-ctx:] for w in ws for r in _rows_of(w)], hz,
                                  batch=32, levels=SCORING_LEVELS)
            res, i = {}, 0
            for w in ws:
                k = len(_rows_of(w))
                res[w["window_id"]] = q[i] if np.ndim(w["history"]) == 1 else q[i:i + k]
                i += k
            return res
        return a.name or "timestral", fc
    from cascade.eval.lane_d_cache import PrefetchCache
    from cascade.eval.lane_d_forecasts import _split_rows, forecast_entry

    cache = PrefetchCache(a.cache, budget_bytes=40 * 2 ** 30)

    def fc(ws, hz):
        cut = [{"window_id": w["window_id"], "history": np.asarray(w["history"])[..., -ctx:]}
               for w in ws]
        return _split_rows(forecast_entry(cache, a.model, cut, context=ctx, horizon=hz,
                                          contexts=CONTEXTS, device=a.device), cut)
    return a.name or a.model[:8], fc


def score(a) -> None:
    with open(a.wins, "rb") as f:
        W = pickle.load(f)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name, forecast = _forecaster(a)
    sets = {"parents": W["parents"], **{f"copy:{k}": v for k, v in W["copies"].items()}}
    res, secs = {}, {}
    for part, wins in sets.items():
        t = time.time()
        fc: dict = {}
        for hz, ws in sorted(_groups_h(wins).items()):
            fc.update(forecast(ws, hz))
        res[part] = score_rows(wins, fc)
        secs[part] = round(time.time() - t, 1)
        print(name, part, len(wins), secs[part], "s", flush=True)
    with open(out / f"{name}.json", "w") as f:
        json.dump({"schema": SCHEMA, "model": a.model or name, "seconds": secs,
                   "context": int(a.context), **res}, f)


# ── entry / retention (numpy only) ──────────────────────────────────────────


def _ok(r) -> bool:
    c, m = r.get("crps"), r.get("mase")
    return c is not None and m is not None and math.isfinite(c) and math.isfinite(m) \
        and c >= 0 and m >= 0


def load_scores(d: Path) -> dict[str, dict]:
    out = {}
    for f in sorted(Path(d).glob("*.json")):
        j = json.loads(f.read_text())
        if j.get("schema") == SCHEMA:
            out[f.stem] = j
    return out


def _paired(j: dict, part: str) -> dict[str, tuple]:
    """``{copy id: (parent crps, parent mase, copy crps, copy mase)}``."""
    par = {r["window_id"]: r for r in j["parents"] if _ok(r)}
    return {r["window_id"]: (par[r["parent"]]["crps"], par[r["parent"]]["mase"], r["crps"],
                             r["mase"])
            for r in j.get(part) or [] if _ok(r) and r["parent"] in par}


def entry_cut(scores: dict[str, dict], panel=None) -> dict[str, dict]:
    """One cut's entry-test records ``{transform: cut record}``
    (:func:`cascade.shared.aug_honest.cut_record`) from the score files of
    that cut. Only OUTSIDE panel models' files count: a file whose stem is a
    ``panel`` model's name or alias (:func:`cascade.shared.aug_panel.stems`;
    default the built-in pins). Every model is taken on the copies ALL
    present panel models scored."""
    from cascade.shared import aug_honest as H
    from cascade.shared import aug_panel as AP

    st = AP.stems(AP.BUILTIN.values() if panel is None else panel)
    panel = {st[k]: j for k, j in scores.items() if k in st}
    parts = sorted({p for j in panel.values() for p in j if p.startswith("copy:")})
    out = {}
    for part in parts:
        P = {n: _paired(j, part) for n, j in panel.items()}
        ids = sorted(set.intersection(*[set(v) for v in P.values()])) if P else []
        if not ids:
            continue
        per = {}
        for n, v in P.items():
            a = np.asarray([v[i] for i in ids], dtype=np.float64)
            per[n] = {"pc": a[:, 0], "pm": a[:, 1], "cc": a[:, 2], "cm": a[:, 3]}
        out[part[5:]] = H.cut_record(per)
    return out


def entry_table(cuts: dict[str, dict[str, dict]], rule, known=None) -> dict:
    """``{transform: {"schema", "panel", "cuts": {cut: record}, "verdict"}}``
    over the cuts' score files (``{cut: {stem: score file}}``). The record
    keeps EVERY known outside model that has scores (``known``: pinned
    models, default the built-ins), so a later panel change re-judges it;
    the verdict counts ``rule.panel`` only."""
    from cascade.shared import aug_honest as H

    recs = {c: entry_cut(sc, known) for c, sc in sorted(cuts.items())}
    out = {}
    for name in sorted({t for r in recs.values() for t in r}):
        test = {"schema": H.ENTRY_SCHEMA, "panel": list(rule.panel),
                "cuts": {c: r[name] for c, r in recs.items() if name in r}}
        test["verdict"] = H.entry_verdict(test, rule)
        out[name] = test
    return out


def _known(a):
    """The pinned outside models the tool knows: the built-ins plus
    ``--panel-file`` (a JSON list of pin tables, ``aug_honest_panel``
    items)."""
    from cascade.shared import aug_panel as AP

    extra = json.loads(Path(a.panel_file).read_text()) if getattr(a, "panel_file", "") else []
    out = {m.name: m for m in AP.BUILTIN.values()}
    for item in extra:
        m = AP._model(item)
        out[m.name] = m
    return tuple(out.values())


def _rule(a):
    from cascade.shared.aug_honest import EntryRule
    from cascade.shared.aug_panel import resolve

    known = {m.name: m for m in _known(a)}
    names = [n for n in (a.panel or "").split(",") if n] or ["chronos-3", "timestral-209m"]
    missing = [n for n in names if n not in known]
    if missing:
        raise SystemExit(f"--panel names unknown models {missing}; add their pins with "
                         f"--panel-file")
    panel = resolve([known[n] for n in names])
    return EntryRule(edge_move=float(a.edge_move), stability=float(a.stability),
                     min_cuts=int(a.min_cuts), min_full_cuts=int(a.min_full_cuts),
                     min_copies=MIN_COPIES, panel=tuple(m.name for m in panel))


def entry(a) -> None:
    cuts = {}
    for spec in a.cut:
        name, _, d = spec.partition("=")
        if not name or not d:
            raise SystemExit(f"--cut must be NAME=DIR; got {spec!r}")
        cuts[name] = load_scores(Path(d))
    res = entry_table(cuts, _rule(a), _known(a))
    for name in sorted(res):
        v = res[name]
        cells = []
        for c, r in sorted(v["cuts"].items()):
            ms = " ".join(f"{m}:{x['move']:+.3f}" for m, x in sorted(r["models"].items()))
            prs = " ".join(f"{k} {p['edge_parent']:+.4f}->{p['edge_copy']:+.4f}"
                           for k, p in sorted((r.get("pairs") or {}).items()))
            cells.append(f"{c}[{ms}" + (f" | {prs}" if prs else "") + "]")
        vd = v["verdict"]
        print(f"{'PASS' if vd['pass'] else 'FAIL'} {name:18s} " + " ".join(cells)
              + ("" if vd["pass"] else f"  why: {'; '.join(vd['why'])}"))
    if a.manifest and a.write:
        p = Path(a.manifest)
        man = json.loads(p.read_text())
        for name, v in res.items():
            if name not in man["transforms"]:
                continue
            rule = dict(vars(_rule(a)))
            rule["panel"] = list(rule["panel"])
            man["transforms"][name]["entry_test"] = {
                **v, "date": a.date, "windows": a.note, "rule": rule,
                "pins": {m.name: m.pin() for m in _known(a)
                         if any(m.name in (c.get("models") or {}) for c in v["cuts"].values())}}
        tmp = p.parent / f".{p.name}.tmp"
        tmp.write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
        tmp.chmod(0o600)
        tmp.replace(p)
        print("manifest updated:", p)


def retention_table(scores: dict[str, dict], reference: str, floor: float = 0.5) -> dict:
    """``{model: {transform: {n, edge_parent, edge_aug, retention}}}`` of
    every model against ``reference`` (the guard's statistic: clamped
    log-ratios, positive = the model is better; retention = mean x on the
    copies / mean x on the same parents, None unless the model beats the
    reference on the parents)."""
    from cascade.eval.bootstrap import clamped_log_ratios, log_gain

    ref = scores[reference]
    rpar = {r["window_id"]: r for r in ref["parents"] if _ok(r)}
    out: dict = {}
    for model, j in sorted(scores.items()):
        if model == reference:
            continue
        mpar = {r["window_id"]: r for r in j["parents"] if _ok(r)}
        for part, rows in j.items():
            if not part.startswith("copy:"):
                continue
            rc = {r["window_id"]: r for r in ref.get(part) or [] if _ok(r)}
            ids = [r for r in rows if _ok(r) and r["window_id"] in rc and r["parent"] in mpar
                   and r["parent"] in rpar]
            if not ids:
                continue
            P = np.asarray([(rpar[r["parent"]]["crps"], rpar[r["parent"]]["mase"],
                             mpar[r["parent"]]["crps"], mpar[r["parent"]]["mase"],
                             rc[r["window_id"]]["crps"], rc[r["window_id"]]["mase"],
                             r["crps"], r["mase"]) for r in ids], dtype=np.float64)
            xp = clamped_log_ratios(P[:, 0], P[:, 1], P[:, 2], P[:, 3], floor=floor)
            xa = clamped_log_ratios(P[:, 4], P[:, 5], P[:, 6], P[:, 7], floor=floor)
            mp, ma = float(xp.mean()), float(xa.mean())
            out.setdefault(model, {})[part[5:]] = {
                "n": len(ids), "edge_parent": log_gain(mp), "edge_aug": log_gain(ma),
                "retention": (ma / mp) if mp > 0 else None}
    return out


def retention(a) -> None:
    res = retention_table(load_scores(Path(a.dir)), a.reference, float(a.floor))
    if a.json:
        print(json.dumps(res, indent=1, sort_keys=True))
        return
    for model, ts in sorted(res.items()):
        for name, v in sorted(ts.items()):
            r = v["retention"]
            print(f"{model:12s} {name:18s} n={v['n']:4d} edge_parent={v['edge_parent']:+.4f} "
                  f"edge_aug={v['edge_aug']:+.4f} retention="
                  f"{'-' if r is None else f'{r:.3f}'}")


# ── replay ──────────────────────────────────────────────────────────────────


def probe_settings(t, seed_hex: str) -> object:
    """A transform's drawn settings on a fixed probe series (what a copy of
    parent ``probe`` would get this settlement)."""
    R = _registry()
    n = 256
    x = np.sin(np.arange(n) * 2 * np.pi / 24.0)[None, :] + 0.01 * np.arange(n)[None, :]
    S = np.concatenate([x, 0.5 * x[:, ::-1]]) if t.min_channels > 1 else x
    pool = [S * 1.1] if t.needs_pool else ()
    _X, rec = R.apply_checked(t, S, R.copy_rng(seed_hex, "probe", t.name), pool)
    return rec


def settlements(a) -> list[tuple[int, str, str | None]]:
    """``[(boundary, block hash, KING_D before)]`` in boundary order."""
    if a.reports:
        out = []
        for f in sorted(Path(a.reports).glob("lane_d_report_*.json")):
            b = int(f.stem.rsplit("_", 1)[1])
            if (a.from_block and b < a.from_block) or (a.to_block and b > a.to_block):
                continue
            j = json.loads(f.read_text())
            bh = (j.get("gate") or {}).get("block_hash")
            if bh:
                out.append((b, str(bh), (j.get("king_before") or {}).get("digest")))
        return sorted(out)
    hs = [h for h in (a.block_hashes or "").split(",") if h]
    if a.hashes_file:
        hs += [ln.strip() for ln in Path(a.hashes_file).read_text().splitlines() if ln.strip()]
    return [(i, h, a.king or None) for i, h in enumerate(hs)]


def replay_run(a, *, env=None, emit=print) -> dict:
    """The replay (module docstring); returns the final in-memory pool."""
    import os

    R, LC = _registry(), _lifecycle()
    src = Path(a.state)
    if a.out:
        o = Path(a.out)
        if o.exists() or o.resolve() == src.resolve():
            raise SystemExit("--out must be a NEW file (the replay never writes its input)")
    pool = LC.read_pool(src, a.lane) if src.exists() else LC.new_pool(a.lane)
    reg = R.load_private(a.private_dir)
    adm = R.admitted(reg, _rule(a))
    allreg = R.registry(a.private_dir)
    salt = R.load_salt({R.SALT_ENV: (os.environ if env is None else env).get(a.salt_env, "")})
    tag = a.tag
    recs = Path(a.records) if a.records else None
    for b, bh, king in settlements(a):
        evs = LC.sync(pool, admitted=adm, salt=salt, boundary=b,
                      heldback_size=int(a.heldback), main_min=int(a.draw),
                      reserve_size=int(a.reserve), now=b)
        pl = LC.plan(pool, salt=salt, tag=tag, block_hash=bh, k=int(a.draw), king=king,
                     present=adm)
        if pl["surprise"] and king:
            evs += LC.mark_surprise(pool, king=king, held=pl["held"], boundary=b, now=b)
        drawn = [{"name": t["name"], "set": t["set"], "seed": t["seed"][:12],
                  "settings": probe_settings(allreg[t["name"]], t["seed"])}
                 for t in pl["transforms"]]
        rec = None
        if recs is not None and (recs / f"{b}.json").exists():
            rec = json.loads((recs / f"{b}.json").read_text())
        if rec is not None:
            LC.observe(pool, boundary=b, king=king or None,
                       retention=rec.get("king_vs_ref") or {} if king else {},
                       honest=rec.get("honest") or {}, live_edge=rec.get("live_edge"))
            if isinstance(rec.get("surprise"), dict) and LC.surprise_pending(pool, king):
                held = [t["name"] for t in pl["transforms"] if t["set"] == "held_back"]
                evs += LC.apply_surprise(pool, king=king, result=rec["surprise"], held=held,
                                         boundary=b, heldback_size=int(a.heldback),
                                         present=adm, gaming_alert=float(a.gaming_alert),
                                         now=b)
        elif a.assume_surprise and LC.surprise_pending(pool, king):
            held = [t["name"] for t in pl["transforms"] if t["set"] == "held_back"]
            evs += LC.apply_surprise(pool, king=king, result={
                "status": "judged", "gaming": 0.0, "edge_main": None, "edge_held": None,
                "n_main": 0, "n_held": 0, "assumed": True}, held=held, boundary=b,
                heldback_size=int(a.heldback), present=adm, gaming_alert=1.0, now=b)
        flags = LC.evaluate(pool, learned_rise=float(a.learned_rise),
                            broken_retention=float(a.broken_retention),
                            broken_settlements=int(a.broken_settlements))
        evs += LC.act(pool, flags, boundary=b, heldback_size=int(a.heldback), present=adm,
                      now=b)
        emit(json.dumps({"boundary": b, "block_hash": bh, "king": (king or "")[:16],
                         "surprise": pl["surprise"], "drawn": drawn, "reason": pl["reason"],
                         "flags": flags,
                         "transitions": [{"transform": e["transform"], "from": e["old"],
                                          "to": e["new"], "reason": e["reason"]}
                                         for e in evs if e.get("kind") == "status"],
                         "alerts": [e.get("alert") for e in evs if e.get("kind") == "alert"],
                         "counts": {s: len(LC.names(pool, s)) for s in LC.STATUSES}},
                        sort_keys=True, default=str))
    if a.out:
        LC.save_pool(a.out, pool)
    return pool


def replay(a) -> None:
    replay_run(a)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--cut-dir")
    p.add_argument("--cut")
    p.add_argument("--windows-pkl", default="")
    p.add_argument("--private-dir", default=None)
    p.add_argument("--parents", type=int, default=300)
    p.add_argument("--seed", default="aug-entry-test/1")
    p.add_argument("--exclude", default="WADI")
    p.add_argument("--only", default="")
    p.add_argument("--max-history", type=int, default=4096)
    p.add_argument("--min-finite-history", type=int, default=32,
                   help="32 = lane D's public rule, 128 = lane B's")
    p.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--wins", required=True)
    s.add_argument("--model", default="")
    s.add_argument("--cache", default="")
    s.add_argument("--timestral", default="")
    s.add_argument("--forecaster", default="", help="pkg.mod:fn(windows, horizon, context)")
    s.add_argument("--name", default="")
    s.add_argument("--context", type=int, default=4096)
    s.add_argument("--device", default="cuda")
    s.add_argument("--out", required=True)
    def rule_args(q):
        q.add_argument("--panel", default="",
                       help="comma-separated panel model names (default chronos-3,timestral-209m)")
        q.add_argument("--panel-file", default="",
                       help="JSON list of extra pinned outside models (aug_honest_panel tables)")
        q.add_argument("--edge-move", type=float, default=0.05)
        q.add_argument("--stability", type=float, default=0.10)
        q.add_argument("--min-cuts", type=int, default=2)
        q.add_argument("--min-full-cuts", type=int, default=1)

    n = sub.add_parser("entry")
    n.add_argument("--cut", action="append", required=True,
                   help="NAME=DIR: one public cut's score files (repeat per cut)")
    rule_args(n)
    n.add_argument("--manifest", default="")
    n.add_argument("--write", action="store_true")
    n.add_argument("--date", default="")
    n.add_argument("--note", default="")
    r = sub.add_parser("retention")
    r.add_argument("--dir", required=True)
    r.add_argument("--reference", required=True, help="the reference's score file stem")
    r.add_argument("--floor", type=float, default=0.5)
    r.add_argument("--json", action="store_true")
    y = sub.add_parser("replay")
    y.add_argument("--state", required=True, help="a COPY of <stem>_aug_pool.json (read only)")
    y.add_argument("--out", default="", help="write the replayed pool to this NEW file")
    y.add_argument("--lane", default="lane_d")
    y.add_argument("--tag", default="lane-d-augx/1", help="laneb-arch-augx/1 for lane B")
    y.add_argument("--private-dir", required=True)
    y.add_argument("--salt-env", default="CASCADE_AUG_SALT")
    y.add_argument("--reports", default="", help="lane D reports dir (lane_d_report_*.json)")
    y.add_argument("--from-block", type=int, default=0)
    y.add_argument("--to-block", type=int, default=0)
    y.add_argument("--block-hashes", default="")
    y.add_argument("--hashes-file", default="")
    y.add_argument("--king", default="", help="KING_D for --block-hashes")
    y.add_argument("--records", default="", help="<stem>_aug_adaptive record dir")
    y.add_argument("--assume-surprise", action="store_true",
                   help="without records: each new king's surprise check counts as judged")
    y.add_argument("--draw", type=int, default=4)
    y.add_argument("--heldback", type=int, default=3)
    y.add_argument("--reserve", type=int, default=6)
    rule_args(y)
    y.add_argument("--learned-rise", type=float, default=0.25)
    y.add_argument("--broken-retention", type=float, default=0.25)
    y.add_argument("--broken-settlements", type=int, default=3)
    y.add_argument("--gaming-alert", type=float, default=0.05)
    a = ap.parse_args(argv)
    {"prep": prep, "score": score, "entry": entry, "retention": retention,
     "replay": replay}[a.cmd](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
