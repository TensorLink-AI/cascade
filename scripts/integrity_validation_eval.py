#!/usr/bin/env python3
"""Offline evaluator of the crown-integrity rules (owner 2027-01-01, the
mandatory GPU validation before any enforcement): applies the EXISTING duel
rule and the PROPOSED one (the duel rule plus :mod:`cascade.shared.
crown_integrity` and the #1166 real-data guard) to STORED per-window scores
and writes the owner's report items. Numpy only; no model, no GPU.

    integrity_validation_eval.py lock --config CFG.json --out LOCK.json
    integrity_validation_eval.py run --scores DIR --groups GROUPS.json --lock LOCK.json \\
        --subjects SUBJECTS.json --out REPORT.json [--heldout]

``lock`` writes the thresholds and the validation plan with a UTC timestamp
(and their sha256); ``run`` refuses a held-out set (``--heldout``) without a
lock written BEFORE the run, and records the lock's sha256 in the report.
The thresholds are read only from the lock (fixed during the run).

Scores (``--scores``, searched recursively): one JSON per (cut, subject) in
the entry tool's format (``cascade-aug-entry-test/*``: ``model``,
``seconds``, ``parents`` rows and ``copy:<label>`` rows, each row
``{window_id, parent, crps, mase}``; an optional ``live`` list of fresh
undisguised rows), the subject id its ``subject`` field or the file stem, the
cut its ``cut`` field or the parent directory name. ``--groups``: the cut's
copy groups ``{"groups": {label: {"set", "j", "transform", "public"}}}``
(the transform names are compared in memory only and never written).

Per (cut, subject, set) the statistic is the duel rule's
(:func:`cascade.shared.disguise.timestral_x`: the subject against the BAR in
the reference's units, clipped at +-log 2) on the set's copies; the
disguised half is the mean over its groups of the group means, its LCB the
studentised cluster bootstrap (clusters ``source|dataset``) at
``alpha``; the combined statistic adds the fresh live rows when present
(weight ``1 - public_weight``). A subject clears when the LCB >= the bar.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # `python -P` drops the repo

from cascade.laneb_arch.disguise import _combined, _fam_replicates  # noqa: E402
from cascade.laneb_arch.stats import HalfScores, studentised_lcb  # noqa: E402
from cascade.shared import crown_integrity as CI  # noqa: E402
from cascade.shared import disguise as D  # noqa: E402
from cascade.shared import disguise_diag as DG  # noqa: E402

LOCK_SCHEMA = "cascade-integrity-validation-lock/1"
REPORT_SCHEMA = "cascade-integrity-validation/1"
_WID = re.compile(r"^(?P<src>[^:]+):(?P<ds>[^/#:]+)[^:]*:\d+:h(?P<h>\d+)$")
DEFAULTS = {"bar": 0.03, "alpha": 0.05, "B": 10_000, "public_weight": 0.5,
            "real_guard_tau": 0.05, "integrity": {}}


# ── inputs ─────────────────────────────────────────────────────────────────


def _meta(wid: str) -> tuple[str, str, str]:
    """``(source, source|dataset, h<H>)`` of a window id, or of the raw window
    nested in a copy id (``aug|<window id>|<group>``)."""
    for part in str(wid).split("|"):
        m = _WID.match(part)
        if m:
            return m["src"], f"{m['src']}|{m['ds']}", f"h{m['h']}"
    return "?", "?", "-"


def load_scores(root: Path) -> dict[str, dict[str, dict]]:
    """``{cut: {subject: {"parents": {pid: (crps, mase)}, "copies": {label:
    {parent: (crps, mase)}}, "live": {wid: (c, m)}, "seconds": float}}}``."""
    out: dict[str, dict[str, dict]] = defaultdict(dict)
    for f in sorted(Path(root).rglob("*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(d, dict) or not str(d.get("schema", "")).startswith(
                "cascade-aug-entry-test/"):
            continue
        cut = str(d.get("cut") or f.parent.name)
        subj = str(d.get("subject") or f.stem)
        rec = {"parents": {}, "copies": {}, "live": {},
               "seconds": float(sum(float(v) for v in (d.get("seconds") or {}).values()
                                    if isinstance(v, (int, float))))}
        for r in d.get("parents") or ():
            # a copy's parent names the parent ROW by its window id
            rec["parents"][str(r["window_id"])] = (r.get("crps"), r.get("mase"))
        for r in d.get("live") or ():
            rec["live"][str(r["window_id"])] = (r.get("crps"), r.get("mase"))
        for k, rows in d.items():
            if k.startswith("copy:"):
                rec["copies"][k[5:]] = {str(r["parent"]): (r.get("crps"), r.get("mase"))
                                        for r in rows or ()}
        out[cut][subj] = rec
    return dict(out)


def _ok(v) -> bool:
    try:
        return all(math.isfinite(float(x)) and float(x) >= 0 for x in v)
    except (TypeError, ValueError):
        return False


# ── the statistic ──────────────────────────────────────────────────────────


def group_half(bar: dict, sub: dict, ref: dict, label: str) -> tuple[HalfScores, list[dict]]:
    """The duel statistic on one group's copies (parents every side scored;
    a reference score that is not usable drops the copy, as the verdicts do)."""
    b, s, r = (x["copies"].get(label) or {} for x in (bar, sub, ref))
    ps = sorted(p for p in b if p in s and p in r and _ok(r[p]) and _ok(b[p]))
    if not ps:
        return HalfScores(np.zeros(0), [], 0, 0, "timestral"), []
    arr = {k: (np.asarray([float(m[p][0]) for p in ps]), np.asarray([float(m[p][1]) for p in ps]))
           for k, m in (("b", b), ("r", r))}
    sub_s = (np.asarray([float(s[p][0]) if _ok(s[p]) else np.nan for p in ps]),
             np.asarray([float(s[p][1]) if _ok(s[p]) else np.nan for p in ps]))
    x = D.timestral_x(arr["b"], sub_s, arr["r"])
    x = np.where(np.isfinite(x), x, -D.X_CLIP)              # the subject's unscored: its loss
    rows = [{"parent": p, "source": _meta(p)[0], "cluster": _meta(p)[1], "band": _meta(p)[2]}
            for p in ps]
    return HalfScores(np.asarray(x, dtype=np.float64), [q["cluster"] for q in rows], 0, 0,
                      "timestral"), rows


def live_half(bar: dict, sub: dict, ref: dict) -> HalfScores | None:
    b, s, r = bar.get("live") or {}, sub.get("live") or {}, ref.get("live") or {}
    ws = sorted(w for w in b if w in s and w in r and _ok(r[w]) and _ok(b[w]) and _ok(s[w]))
    if not ws:
        return None
    arr = {k: (np.asarray([float(m[w][0]) for w in ws]), np.asarray([float(m[w][1]) for w in ws]))
           for k, m in (("b", b), ("s", s), ("r", r))}
    x = D.timestral_x(arr["b"], arr["s"], arr["r"])
    return HalfScores(np.asarray(x, dtype=np.float64), [_meta(w)[0] for w in ws], 0, 0,
                      "timestral")


def stat(live: HalfScores | None, fams: dict, *, cfg: dict, seed: str) -> dict:
    fams = {g: h for g, h in fams.items() if h.x.size}
    if not fams:
        return {"lcb": None, "point": None}
    if live is None:
        t, T, _by = _fam_replicates(fams, B=int(cfg["B"]), seed=seed)
    else:
        t, T, _tl = _combined(live, fams, w=float(cfg["public_weight"]), B=int(cfg["B"]),
                              seed=seed)
    return {"lcb": float(studentised_lcb(t, T, float(cfg["alpha"]))), "point": float(t)}


def real_guard(sub: dict, ref: dict, labels, *, cfg: dict, seed: str) -> dict | None:
    """#1166: the subject's edge over the reference on the copies minus on
    their raw parents, per parent; block iff its LCB > tau (a memoriser)."""
    d, cl = [], []
    for p in sorted(sub.get("parents") or {}):
        raw_s, raw_r = sub["parents"].get(p), (ref.get("parents") or {}).get(p)
        cs = [(sub["copies"][g].get(p), ref["copies"].get(g, {}).get(p)) for g in labels
              if p in (sub["copies"].get(g) or {})]
        cs = [(a, b) for a, b in cs if a is not None and b is not None and _ok(a) and _ok(b)]
        if not cs or raw_s is None or raw_r is None or not (_ok(raw_s) and _ok(raw_r)):
            continue
        xc = float(np.mean([D.timestral_x((np.array([b[0]]), np.array([b[1]])),
                                          (np.array([a[0]]), np.array([a[1]])),
                                          (np.array([b[0]]), np.array([b[1]])))[0]
                            for a, b in cs]))
        xr = float(D.timestral_x((np.array([raw_r[0]]), np.array([raw_r[1]])),
                                 (np.array([raw_s[0]]), np.array([raw_s[1]])),
                                 (np.array([raw_r[0]]), np.array([raw_r[1]])))[0])
        d.append(xc - xr)
        cl.append(_meta(p)[1])
    if len(d) < 20:
        return None
    h = HalfScores(np.asarray(d), cl, 0, 0, "timestral")
    t, T, _ = _fam_replicates({"d": h}, B=int(cfg["B"]), seed=seed)
    lcb = float(studentised_lcb(t, T, float(cfg["alpha"])))
    return {"n": len(d), "point": float(t), "lcb": lcb,
            "blocks": bool(lcb > float(cfg["real_guard_tau"]))}


# ── one verdict ────────────────────────────────────────────────────────────


def evaluate(bar, sub, ref, *, labels, confirm_labels, same_transform, cfg, ic, seed,
             proposed: bool) -> dict:
    fams, rows = {}, {}
    for g in labels:
        fams[g], rows[g] = group_half(bar, sub, ref, g)
    live = live_half(bar, sub, ref)
    v = stat(live, fams, cfg=cfg, seed=f"{seed}|verdict")
    bar_v = float(cfg["bar"])
    passed = v["lcb"] is not None and v["lcb"] >= bar_v and v["point"] > 0
    out = {"lcb": v["lcb"], "point": v["point"], "passed": bool(passed),
           "copies": {g: int(h.x.size) for g, h in fams.items()}}
    if not proposed:
        out["disposition"] = "crown" if passed else "no_crown"
        return out
    t0 = time.process_time()
    cov = DG.coverage(rows, rows, list(labels), equalised=False)
    exp = CI.exposure([r for g in labels for r in rows[g]])
    lofo = adv = None
    if passed:
        def without(kept):
            s_ = stat(live, {g: fams[g] for g in kept}, cfg={**cfg, "B": DG.DIAG_B},
                      seed=f"{seed}|lofo")
            return s_["lcb"], s_["point"]

        lofo = DG.lofo(list(labels), without, bar=bar_v, base=lambda: without(list(labels)))
        a, x, src, cl = [], [], [], []
        ng = len([g for g in labels if fams[g].x.size])
        w = 1.0 if live is None else float(cfg["public_weight"])
        if live is not None:
            a += [(1 - w) / live.x.size] * live.x.size
            x += live.x.tolist()
            src += ["live"] * live.x.size
            cl += [f"live|{c}" for c in live.clusters]
        for g in labels:
            n = fams[g].x.size
            if n:
                a += [w / (ng * n)] * n
                x += fams[g].x.tolist()
                src += [r["source"] for r in rows[g]]
                cl += [r["cluster"] for r in rows[g]]
        adv = {"source": CI.edge_shares(np.asarray(a), np.asarray(x), src),
               "cluster": CI.edge_shares(np.asarray(a), np.asarray(x), cl)}
    asmt = CI.assess(ic, settlement=10**12, bar=bar_v, passed=bool(passed), coverage=cov,
                     exposure_=exp, lofo=lofo, advantage=adv)
    conf = None
    if CI.CONFIRM in (asmt["action"], asmt["would"]):
        verdict_parents = {r["parent"] for g in labels for r in rows[g]}
        bad = {same_transform.get(g) for g in asmt["implicated"]} - {None}
        keep = [g for g in confirm_labels if same_transform.get(g) not in bad]
        cf = {}
        for g in keep:
            h, rr = group_half(bar, sub, ref, g)
            m = np.asarray([r["parent"] not in verdict_parents for r in rr], dtype=bool)
            if m.any():
                cf[g] = HalfScores(h.x[m], [c for c, k in zip(h.clusters, m, strict=True) if k],
                                   0, 0, "timestral")
        cf = {g: h for g, h in cf.items() if h.x.size >= ic.confirm_min_per_group}
        if cf:
            s_ = stat(live, cf, cfg=cfg, seed=f"{seed}|confirm")
            conf = {"lcb": s_["lcb"], "point": s_["point"], "groups": len(cf),
                    "excluded": len(confirm_labels) - len(keep)}
        else:
            conf = {"error": "no confirmation group", "groups": 0}
        asmt = CI.confirm_outcome(ic, asmt, settlement=10**12, confirm=conf, bar=bar_v)
    rg = real_guard(sub, ref, labels, cfg=cfg, seed=f"{seed}|guard")
    action = asmt["action"]
    if passed and rg is not None and rg["blocks"]:
        action = CI._worse(action, CI.BLOCK)
    out.update(
        disposition=("crown" if passed and action == CI.PASS else
                     "blocked" if action == CI.BLOCK else
                     "inconclusive" if action == CI.INCONCLUSIVE else
                     "no_crown" if not passed else action),
        action=action, checks={m: x["status"] for m, x in asmt["checks"].items()},
        lofo_kinds=(asmt["checks"].get("lofo") or {}).get("kinds"),
        confirm=(asmt.get("confirm") or {}).get("status"), real_guard=rg,
        box_seconds=round(time.process_time() - t0, 3))
    return out


# ── the run ────────────────────────────────────────────────────────────────


def _ic(cfg: dict) -> CI.IntegrityConfig:
    """The thresholds under test (this run IS the validation, so the loader's
    validation record is stood in for)."""
    return CI.parse_integrity({"validation_sha256": "0" * 64, **(cfg.get("integrity") or {})},
                              "validation")


def lock(cfg_path: Path, out: Path) -> dict:
    cfg = {**DEFAULTS, **json.loads(Path(cfg_path).read_text())}
    _ic(cfg)                                                            # refuses a bad table
    body = {"schema": LOCK_SCHEMA, "locked_at": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                              time.gmtime()),
            "config": cfg}
    text = json.dumps(body, sort_keys=True, indent=1)
    out.write_text(text, encoding="utf-8")
    return {**body, "sha256": hashlib.sha256(text.encode()).hexdigest()}


def run(args) -> dict:
    lk_text = Path(args.lock).read_text(encoding="utf-8")
    lk = json.loads(lk_text)
    if lk.get("schema") != LOCK_SCHEMA:
        raise SystemExit("not a threshold lock")
    run_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if args.heldout and not str(lk.get("locked_at") or "9") <= run_at:
        raise SystemExit("the held-out run needs a lock written before it")
    cfg = lk["config"]
    ic = CI.with_(_ic(cfg), **{f"{m}_from": 0 for m in CI.MECHANISMS})
    gdoc = json.loads(Path(args.groups).read_text())
    groups = gdoc["groups"]
    alias = {str(k): str(v) for k, v in (gdoc.get("alias") or {}).items()}
    by_set: dict[str, list[str]] = defaultdict(list)
    for lab, g in sorted(groups.items()):
        by_set[str(g["set"])].append(lab)
    tf = {lab: str(g.get("transform")) for lab, g in groups.items()}
    subjects = json.loads(Path(args.subjects).read_text())
    scores = load_scores(Path(args.scores))
    for subs in scores.values():
        for sub in subs.values():
            # a group scored once under another label (the groups' "alias")
            for lab, src in alias.items():
                if lab not in sub["copies"] and src in sub["copies"]:
                    sub["copies"][lab] = sub["copies"][src]
    plan = cfg.get("plan") or {}
    existing, proposed = plan.get("existing", []), plan.get("proposed", [])
    confirm_of = plan.get("confirm_of", {})
    if args.heldout:
        existing, proposed = plan.get("heldout_existing", []), plan.get("heldout_proposed", [])
    ref_id, bar_id = str(cfg.get("reference", "timestral")), str(cfg.get("bar", "timestral"))
    rows = []
    for cut, subs in sorted(scores.items()):
        if ref_id not in subs:
            continue
        ref = subs[ref_id]
        bar = subs.get(str(cfg.get("bar_subject", ref_id)), ref)
        for sid, sub in sorted(subs.items()):
            if sid == ref_id:
                continue
            for kind, sets in (("existing", existing), ("proposed", proposed)):
                for s in sets:
                    labs = [g for g in by_set.get(s, []) if g in sub["copies"]]
                    if not labs:
                        continue
                    conf = by_set.get(confirm_of.get(s, ""), [])
                    r = evaluate(bar, sub, ref, labels=labs, confirm_labels=conf,
                                 same_transform=tf, cfg=cfg, ic=ic,
                                 seed=f"{cut}|{sid}|{s}", proposed=kind == "proposed")
                    rows.append({"cut": cut, "subject": sid, "set": s, "rule": kind, **r,
                                 "gpu_seconds": sub["seconds"]})
    rep = {"schema": REPORT_SCHEMA, "lock_sha256": hashlib.sha256(lk_text.encode()).hexdigest(),
           "locked_at": lk.get("locked_at"), "run_at": run_at, "heldout": bool(args.heldout),
           "bar": bar_id,
           "reference": ref_id, "rows": rows,
           "summary": summarise(rows, subjects, float(cfg.get("gpu_usd_per_hour", 0.0) or 0.0))}
    Path(args.out).write_text(json.dumps(rep, indent=1, sort_keys=True, default=str))
    return rep


def _category(subjects: dict, sid: str) -> str:
    for cat, v in subjects.items():
        text = json.dumps(v)
        if sid[:8] in text:
            return cat
    return "other"


def summarise(rows: list[dict], subjects: dict, usd_h: float) -> dict:
    """The owner's report items from the rows (rankings, crown changes,
    false-positive and catch rates, LOFO / confirmation / inconclusive rates,
    GPU and box cost)."""
    by = defaultdict(list)
    for r in rows:
        by[(r["subject"], r["rule"])].append(r)
    rank = {}
    for rule in ("existing", "proposed"):
        pts = {s: float(np.mean([x["point"] for x in v if x["point"] is not None]))
               for (s, ru), v in by.items() if ru == rule and any(
                   x["point"] is not None for x in v)}
        rank[rule] = [s for s, _p in sorted(pts.items(), key=lambda kv: -kv[1])]
    changes = {s: (rank["existing"].index(s) - rank["proposed"].index(s))
               for s in rank["existing"] if s in rank["proposed"]}
    per = {}
    for (s, rule), v in sorted(by.items()):
        cnt = defaultdict(int)
        for x in v:
            cnt[x["disposition"]] += 1
        per.setdefault(s, {"category": _category(subjects, s)})[rule] = dict(cnt)
    prop = [r for r in rows if r["rule"] == "proposed"]
    tsfm = [r for r in prop if _category(subjects, r["subject"]) == "tsfm" and r["passed"]]
    fp = sum(1 for r in tsfm if r["action"] in (CI.BLOCK, CI.CONFIRM, CI.INCONCLUSIVE)
             or r["disposition"] == "blocked")
    near = [r for r in prop if r["passed"]]
    lofo_pt = sum(1 for r in near if (r.get("lofo_kinds") or {}).get("point_reversal"))
    lofo_cf = sum(1 for r in near if (r.get("lofo_kinds") or {}).get("confidence")
                  and not (r.get("lofo_kinds") or {}).get("point_reversal"))
    confs = [r for r in near if r.get("confirm")]
    gpu = defaultdict(float)
    for r in rows:
        gpu[r["subject"]] = max(gpu[r["subject"]], float(r.get("gpu_seconds") or 0.0))
    return {"ranking": rank, "rank_change": changes, "per_subject": per,
            "tsfm_false_positive": {"n_clearing": len(tsfm), "blocked_or_confirm": fp},
            "lofo": {"n_clearing": len(near), "point_reversal": lofo_pt,
                     "confidence_only": lofo_cf},
            "confirmation": {"n": len(confs),
                             "passed": sum(1 for r in confs if r["confirm"] == "passed")},
            "inconclusive": sum(1 for r in prop if r["disposition"] == "inconclusive"),
            "n_proposed": len(prop),
            "gpu_minutes": {s: round(v / 60.0, 2) for s, v in sorted(gpu.items())},
            "gpu_usd": {s: round(v / 3600.0 * usd_h, 3) for s, v in sorted(gpu.items())},
            "box_seconds_max": max([float(r.get("box_seconds") or 0.0) for r in prop],
                                   default=0.0)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="integrity_validation_eval")
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("lock")
    a.add_argument("--config", required=True)
    a.add_argument("--out", required=True)
    b = sp.add_parser("run")
    for k in ("--scores", "--groups", "--lock", "--subjects", "--out"):
        b.add_argument(k, required=True)
    b.add_argument("--heldout", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "lock":
        got = lock(Path(args.config), Path(args.out))
        print(f"locked {got['locked_at']} sha256 {got['sha256'][:16]}")
        return 0
    rep = run(args)
    print(json.dumps(rep["summary"], indent=1, default=str)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
