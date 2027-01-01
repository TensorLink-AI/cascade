"""Lane D disguised public half + the one-time retro chain replay (owner
2026-12-28 ~23:40 UTC, "we need to get rid of the overfitting kings";
cascade/validator/lane_d_disguise.py) on band settlements, with the FROZEN
satellite checker (release 09f19baa) on every report:

* ``enforce``: the verdicts' public half is the equal-count disguised copies,
  signed as the public rows; the old checker re-derives the same verdicts
  from them (no burn);
* the retro replay: KING_D's crown falls under the rule, the king it beat
  stands, so that king takes the throne back (the swap report: ``ld_crown``
  on the old checker, that report only), the fallen king's slot burns as
  ``uid None`` / ``"deregistered"``, and the next report verifies;
* ``shadow``: the signed report and receipt are byte for byte ``off``'s, the
  record beside the state holds the would-be verdicts, the floor diagnostic
  and the retro outcome (who would be king, who would burn);
* what cannot be computed (a chain king's scores missing) retries;
* (dry run 2026-12-29) while the retro is pending nothing is duelled or
  crowned: the queue waits ``pending_floor`` and a held old-rule clear goes
  back to the queue uncharged, judged afresh against the SURVIVOR at the next
  settlement; a settlement that duels nobody keeps the drawn public half, on
  the real offloaded path too (the eval host judges, the box forecasts only
  the duelled digests), and a pre-fix eval host that ignores the deferral is
  refused.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from tests.accept.w_hz.helpers import (
    BOUNDARY_1,
    HASH_A,
    HASH_B,
    HOUR,
    REPO,
    SETTLEMENT,
    T0,
    _quantiles,
    band_cfg,
    entry,
    feeds_for,
    fixture_key,
    house,
    minute_fleet,
    old_raw,
    old_tree,
    run_old_checker,
    settle,
    write_band_pool,
)

DAY = 24 * HOUR
BOUND = T0 + 7 * HOUR
B2 = BOUNDARY_1 + SETTLEMENT
# owner 2026-12-29 ~13:00 (the duel rule): a flat 3% crown bar (the deployed
# overlays' d_margin = d_margin_start = 0.03), the bar the rule signs
PUB = {"public_weight": 0.5, "window_ratio_floor": 0.5, "d_margin": 0.03,
       "d_margin_start": 0.03}
DIS = {"disguise_windows_per_family": 200, "disguise_min_per_family": 5,
       "disguise_hidden_k": 0}
UID = {"alice": 6, "king": 7, "p0": 8, "p1": 9}
FAMS = ("tsmix", "tirex")             # owner 2026-12-29: the default (mvmix dropped)


def _has(release: str) -> None:
    import subprocess

    got = subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", f"{release}^{{commit}}"],
                         capture_output=True, text=True)
    assert got.returncode == 0, f"release {release} is not in this clone"


def _ents():
    e = {"alice": entry("alice")}
    for i, name in enumerate(("king", "p0", "p1")):
        e[name] = entry(name, reveal_ts=T0 - (i + 1) * DAY)
    return e


def _floor() -> str:
    from cascade.validator.lane_d_disguise import floor_digest

    return floor_digest(band_cfg(**PUB, disguise_mode="shadow"))


def _prior_state(path: Path, court: list[str], held: dict | None = None) -> None:
    """KING_D ``court[0]``, its prior kings the rest (each beat the next).
    ``held``: ``{name: lcb}`` open entries holding an (old-rule) first clear
    against KING_D (``gate_hold``, a ``bench_hold``)."""
    from cascade.validator.lane_d_state import STATE_SCHEMA, save_state

    e, h = _ents(), house()

    def rec(x):
        return {"coldkey_at_ready": x["coldkey_at_ready"], "confirm": None, "context": 4096,
                "hotkey": x["hotkey"], "ready_block": x["ready_block"], "reason": "crowned",
                "reveal_block": x["reveal_block"], "reveal_ts": x["reveal_ts"],
                "status": "crowned", "used_windows": [], "frozen_set": None}

    def king(x):
        return {"digest": x["digest"], "hotkey": x["hotkey"], "house": False,
                "reveal_ts": x["reveal_ts"]}

    st = {"schema": STATE_SCHEMA, "boundary": BOUNDARY_1 - SETTLEMENT,
          "house": {"digest": h["digest"], "reveal_ts": h["reveal_ts"]},
          "king": {**king(e[court[0]]), "since_boundary": BOUNDARY_1 - 4 * SETTLEMENT},
          "prior_kings": [king(e[n]) for n in court[1:]],
          "entries": {e[n]["digest"]: rec(e[n]) for n in court}, "king_tenure": 3}
    for n, lcb in (held or {}).items():
        st["entries"][e[n]["digest"]] = {
            **rec(e[n]), "status": "hold", "reason": "bench_hold",
            "gate_hold": {"boundary": BOUNDARY_1 - SETTLEMENT, "king_d": e[court[0]]["digest"],
                          "lcb": float(lcb), "set_sha256": "c" * 64, "holds": 1,
                          "report_sha256": "d" * 64}}
    path.parent.mkdir(parents=True, exist_ok=True)
    save_state(path, st)


def _crowns(state_path: Path) -> None:
    """The crown chain house -> p1 -> p0 -> king as the crown index caches it
    (each duel's live rows: the challenger ~10 % better on 300 windows of 20
    sources, crown bar 0.03)."""
    from cascade.validator import lane_d_disguise as LD

    e, h = _ents(), house()
    rng = np.random.default_rng(5)

    def crown(ch, op, block, house_op=False):
        bar = rng.uniform(1.0, 2.0, 300)
        chal = bar * rng.uniform(0.86, 0.94, 300)
        return {"challenger": ch, "opponent": op, "opponent_house": house_op,
                "hotkey": None, "reveal_ts": None, "block": block, "duel": block,
                "margin": 0.03, "signed_lcb": 0.05, "w0": 0.5,
                "window_ids": [f"w{i}" for i in range(300)],
                "clusters": [f"src{i % 20}" for i in range(300)],
                "bar": [bar.tolist(), bar.tolist()], "chal": [chal.tolist(), chal.tolist()]}

    idx = {"schema": LD.CROWNS_SCHEMA, "through": BOUNDARY_1 - SETTLEMENT,
           "genesis": h["digest"], "unreadable": [],
           "crowns": [crown(e["p1"]["digest"], h["digest"], BOUNDARY_1 - 30 * SETTLEMENT, True),
                      crown(e["p0"]["digest"], e["p1"]["digest"], BOUNDARY_1 - 20 * SETTLEMENT),
                      crown(e["king"]["digest"], e["p0"]["digest"],
                            BOUNDARY_1 - 4 * SETTLEMENT)]}
    d = LD.record_dir(state_path)
    d.mkdir(parents=True, exist_ok=True)
    (d / "crowns.json").write_text(json.dumps(idx))
    # the report directory exists (empty: nothing newer to scan)
    (state_path.parent / f"{state_path.stem}_reports").mkdir(parents=True, exist_ok=True)


def _forecasts(pools, noise: dict, h: str) -> dict:
    fc = {d: {} for d in [*noise, h]}
    rng = np.random.default_rng(11)
    for p in pools:
        for w in p["windows"]:
            y = np.asarray(w["target"], dtype=np.float64)
            sd = float(np.std(y)) or 1.0
            for d, k in noise.items():
                fc[d][w["window_id"]] = _quantiles(y + rng.normal(0, k * sd, y.size), 0.3 * sd)
            fc[h][w["window_id"]] = _quantiles(y + 3.0 * sd, 0.3 * sd)
    return fc


def _base(wid: str) -> float:
    return 0.5 + (sum(map(ord, wid)) % 97) / 97.0


def _hidden_spec(seeds: int, k: int = 2) -> dict:
    """A hidden spec as the box sends it (synthetic: no private dir is read
    on the box side of these tests; the copies' rows are played below)."""
    return {"private_dir": "/nonexistent/private", "registry_sha256": "ab" * 32, "k": k,
            "seeds": [{"index": i, "seed": f"{i:064x}",
                       "transforms": [{"name": f"tx{j}", "seed": f"{j:064x}", "set": "main"}
                                      for j in range(k)]} for i in range(seeds)]}


def _public(monkeypatch, block_hash: str, level: dict, dis: dict | None, cfg,
            hidden: dict | None = None, hidden_level: dict | None = None,
            raw_level: dict | None = None) -> dict:
    """The public half (two in-memory sources) at ``level[digest]`` x a
    per-window base and, with ``dis``, every digest's disguised copies (one
    per parent and family) at ``dis[digest]`` x the parent's base.
    ``raw_level`` (owner 2026-12-31, the real-data guard): ``{digest: level}``
    of the digests (the reference) whose reply also holds every parent's raw
    window ``aug|<parent>|raw`` at that level x the parent's base."""
    import cascade.validator.lane_d_public as lp
    from cascade.eval.lane_d_public_index import PUBLIC_SOURCES
    from cascade.validator import lane_d_aug as A
    from cascade.validator import lane_d_disguise as LD

    rows = {src: [{"ordinal": i, "series_id": f"{src}-s{i}", "dataset": f"ds{i % 3}",
                   "family": f"fam{i % 3}", "freq": "H", "length": 3000 + 37 * i,
                   "n_channels": 1} for i in range(40)] for src in PUBLIC_SOURCES}
    monkeypatch.setattr(lp, "iter_index", lambda d: iter(rows[str(d)]))
    monkeypatch.setattr(lp, "load_manifest", lambda d: {"source": str(d),
                                                        "index_sha256": "a" * 64,
                                                        "files_sha256": "b" * 64})
    draws = [lp.draw_public(src, source=src, boundary_block_hash=block_hash, horizon=64,
                            bands=cfg.horizon_bands, max_horizon=cfg.max_horizon)
             for src in sorted(PUBLIC_SOURCES)]
    scores = {dg: {d["source"]: [{"window_id": w["window_id"], "family": w["family"],
                                  "crps": _base(w["window_id"]) * lv,
                                  "mase": _base(w["window_id"]) * lv}
                                 for w in d["windows"]] for d in draws}
              for dg, lv in level.items()}
    out = {"scores": scores, "dropped": {d["source"]: [] for d in draws}}
    if dis is not None:
        from cascade.shared.disguise_hidden import labels

        replies = {}
        labs = labels(hidden)
        # the box's own spec (owner 2026-12-31: disguise_public_k of the
        # families, drawn from the block hash; 0 = every family): the eval
        # host builds only these families' copies
        fams = LD.public_families(cfg, block_hash)
        for dg, f in dis.items():
            rr = [{"window_id": LD.copy_id(w["window_id"], fam), "parent": w["window_id"],
                   "source": d["source"], "family": w["family"], "aug_family": fam,
                   "crps": None if f is None else _base(w["window_id"]) * f,
                   "mase": None if f is None else _base(w["window_id"]) * f}
                  for d in draws for w in d["windows"] for fam in fams]
            from cascade.shared.disguise_hidden import confirm_labels

            for lab in labs:
                hf = (hidden_level or {}).get(dg, {}).get(lab, f)
                rr += [{"window_id": LD.copy_id(w["window_id"], lab),
                        "parent": w["window_id"], "source": d["source"],
                        "family": w["family"], "aug_family": lab,
                        "crps": _base(w["window_id"]) * hf, "mase": _base(w["window_id"]) * hf}
                       for d in draws for w in d["windows"]]
            # owner 2027-01-01 (#1175 follow-up): the confirmation draw's copies
            # (when asked) on the draw's SPARE windows only, as the eval host
            # builds them (crown_integrity.spare_ids over the draws + kept cut)
            sp = _spare_of(draws, block_hash) if confirm_labels(hidden) else []
            for lab in confirm_labels(hidden):
                hf = (hidden_level or {}).get(dg, {}).get(lab, f)
                rr += [{"window_id": LD.copy_id(w["window_id"], lab),
                        "parent": w["window_id"], "source": w["window_id"].split(":", 1)[0],
                        "family": w["family"], "aug_family": lab,
                        "crps": _base(w["window_id"]) * hf, "mase": _base(w["window_id"]) * hf}
                       for w in sp]
            if dg in (raw_level or {}):
                rf = raw_level[dg]
                rr += [{"window_id": LD.copy_id(w["window_id"], "raw"),
                        "parent": w["window_id"], "source": d["source"],
                        "family": w["family"], "aug_family": "raw",
                        "crps": _base(w["window_id"]) * rf, "mase": _base(w["window_id"]) * rf}
                       for d in draws for w in d["windows"]]
            replies[dg] = {"schema": A.AUG_REPLY_SCHEMA, "ok": True, "windows": len(rr),
                           "rows": rr}
        from cascade.shared.disguise_hidden import confirm_seed

        out["disguise"] = {"spec": {"schema": LD.REQUEST_SCHEMA, "families": list(fams),
                                    "hidden": hidden,
                                    **({"confirm_parents": {"rule": "spare/1", "n": 4000}}
                                       if confirm_seed(hidden) is not None else {})},
                           "replies": replies, "errors": {}, "codes": {}}
        # re-audit N3: the retro's own pinned, fully scored copies (here the
        # same copy set, as the box's resumable _retro_half hands it over)
        out["disguise_retro"] = {"spec": {"schema": LD.REQUEST_SCHEMA, "families": list(fams),
                                          "hidden": hidden},
                                 "replies": replies, "errors": {}, "codes": {},
                                 "complete": True, "pending": [], "absent": {},
                                 "pin": {"boundary": 0, "block_hash": block_hash}}
    return {"public_indexes": {src: src for src in PUBLIC_SOURCES}, "public_scores": out}


def _spare_of(draws, block_hash: str) -> list[dict]:
    """The draw's spare windows (owner 2027-01-01, #1175 follow-up): what the
    eval host builds the confirmation on (no data-rule drop in this fixture)."""
    import cascade.validator.lane_d_public as lp
    from cascade.shared.crown_integrity import spare_ids

    alive = sorted((w for d in draws for w in d["windows"]), key=lambda w: w["window_id"])
    kept, _ = lp.keep_public(alive, boundary_block_hash=block_hash,
                             series=lp.draw_series(draws), total=int(lp.PUBLIC_KEEP_TOTAL))
    ids = set(spare_ids(alive, [w["window_id"] for w in kept], block_hash=block_hash, n=4000))
    return [w for w in alive if w["window_id"] in ids]


# the copies' levels (lower = better): the king is a memoriser that keeps no
# edge over p0 once disguised; everyone beats the house; Timestral sits mid
DIS_LEVEL = {"house": 2.0, "p1": 1.5, "p0": 1.2, "king": 1.4, "alice": 1.4}


def _run(tmp, monkeypatch, *, mode="enforce", court=("king", "p0", "p1"), boundary=BOUNDARY_1,
         block_hash=HASH_A, write_state=True, dis_level=None, drop=(), entries=("alice",),
         held=None, offloaded=False, host_defers=True, hidden=None, hidden_level=None,
         raw_ref=None, bench=None, live_level=None, **over):
    from cascade.validator.lane_d import load_pool_for

    cfg = band_cfg(**{**PUB, **DIS, **over}, disguise_mode=mode)
    state = Path(tmp) / "state.json"
    if write_state:
        _prior_state(state, list(court), held)
        _crowns(state)
    e, h = _ents(), house()
    fleet = minute_fleet(bound=BOUND, sources=4, per_source=6)
    d = write_band_pool(Path(tmp) / f"pool{boundary}", fleet, feeds=feeds_for(fleet))
    noise = {e["alice"]["digest"]: 0.05 if live_level is None else
             0.05 * float((live_level or {}).get("alice", 1.0)),
             e[court[0]]["digest"]: 0.05}
    level = {e["alice"]["digest"]: 1.0, e[court[0]]["digest"]: 1.0, h["digest"]: 2.0}
    fc = _forecasts([load_pool_for(d, cfg)], noise, h["digest"])
    lv = {**DIS_LEVEL, **(dis_level or {})}
    dis = None
    if mode != "off":
        dis = {(h["digest"] if n == "house" else e[n]["digest"]): f for n, f in lv.items()
               if n not in drop}
        dis[_floor()] = 1.3
    hl = None
    if hidden_level:
        hl = {(h["digest"] if n == "house" else e[n]["digest"]): v
              for n, v in hidden_level.items()}
    kw = _public(monkeypatch, block_hash, level, dis, cfg, hidden=hidden, hidden_level=hl,
                 raw_level=None if raw_ref is None or dis is None else {_floor(): raw_ref})
    if dis is not None and hidden is None:
        # re-audit 2 (L5): the retro's record through the box's own resumable
        # _retro_half (a fake eval host answering from the same replies)
        kw["public_scores"]["disguise_retro"] = _retro_record(
            cfg, state, kw["public_scores"]["disguise"]["replies"], boundary, block_hash)
    uid_of = {e[n]["hotkey"]: u for n, u in UID.items()}
    ents = [e[n] for n in entries]
    if bench is not None:
        kw["bench"] = bench
    if offloaded:
        fc, kw["pool_phase"] = _host(cfg, boundary, d, ents, h, fc, uid_of, state, host_defers)
    out = settle(cfg, boundary, d, ents, h, fc, uid_of, state, block_hash, **kw)
    assert out.report is not None
    return out, json.loads(state.read_text()), e


class _RetroHost:
    def __init__(self, replies):
        self.replies = replies

    def aug_scores(self, dg, **kw):
        rep = self.replies.get(dg)
        if rep is None:
            return {"ok": False, "code": "aug_failed", "detail": "no forecast"}
        want = set(kw["aug"]["score_groups"])
        rows = [r for r in rep["rows"] if r["aug_family"] in want]
        return {"ok": True, "rows": rows, "windows": len(rows)}


def _retro_record(cfg, state, replies, boundary, block_hash):
    from types import SimpleNamespace

    from cascade.validator import lane_d_disguise as LD
    from cascade.validator.lane_d_inputs import LaneDInputsSource

    src = LaneDInputsSource.__new__(LaneDInputsSource)
    src.cfg = SimpleNamespace(lane_d=cfg)
    src.state_path = str(state)
    src._eval_host = _RetroHost(replies)
    models = {d: 4096 for d in LD.chain_digests(LD.crown_index(state))}
    return src._retro_half((models, {}), boundary=int(boundary), block_hash=block_hash,
                           draws=[], keep=None, cap=4, horizon=64, armed=[4096])


def _host(cfg, boundary, pool_dir, ents, h, fc_all, uid_of, state, defers=True):
    """The REAL offloaded path (W-OFFBOX): the box forecasts only what its
    plan duels (lane_d_inputs._judged: judged_digests' duel + KING_D when any
    is duelled) and the eval host judges from the JSON judge request
    (judge_phase_of -> _judge_pools -> judged_record), both ways through
    JSON. ``defers=False`` is a pre-fix eval host: it drops the request's
    deferral flag and judges as before."""
    from cascade.validator.lane_d import (
        RETRO_DEFER_KEY,
        _judge_pools,
        judge_phase_of,
        judged_digests,
        judged_record,
        load_pool_for,
    )

    pools = [load_pool_for(pool_dir, cfg)]
    plan = judged_digests(cfg=cfg, boundary=boundary, boundary_ts=2_000_000_000 + 12 * boundary,
                          state=json.loads(Path(state).read_text()), house=dict(h),
                          entries=[dict(x) for x in ents], uid_of=dict(uid_of), armed=None)
    live = set(plan["duel"]) | ({plan["king_d"]} if plan["duel"] else set())
    seen = []

    def pool_phase(request):
        req = json.loads(json.dumps(request))
        seen.append(bool(req.get(RETRO_DEFER_KEY)))
        if not defers:
            req.pop(RETRO_DEFER_KEY, None)
        judged = _judge_pools(forecasts=fc_all, pools=pools, **judge_phase_of(req))
        return json.loads(json.dumps(judged_record(judged)))

    pool_phase.seen = seen
    return {dg: fc_all[dg] for dg in sorted(live)}, pool_phase


def _old(tmp, report) -> dict:
    _has("09f19baa")
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    tree = old_tree(tmp)
    return run_old_checker(tree, report, old_raw(**PUB), fixture_key("signer").ss58_address,
                           tmp)


def _court(report):
    return [(s["digest"], s["uid"], s["burn_reason"]) for s in report["pay"]["court"]]


def _unsigned(obj):
    if isinstance(obj, dict):
        return {k: _unsigned(v) for k, v in obj.items() if k != "signature"}
    if isinstance(obj, list):
        return [_unsigned(v) for v in obj]
    return json.loads(json.dumps(obj, sort_keys=True, default=str))


def test_a_enforce_signs_the_copies_as_the_public_rows_and_the_old_checker_rederives_them(
        tmp_path, monkeypatch):
    # the king keeps its edge on the copies: its crown stands, no swap. The
    # flip (the retro pending) duels nobody: alice waits pending_floor,
    # uncharged, and is judged at the next settlement on the copies
    lv = {"king": 1.0, "alice": 1.0}
    s0, st0, e = _run(tmp_path, monkeypatch, dis_level=lv)
    A = e["alice"]["digest"]
    assert s0.report["verdicts"] == [] and s0.report["crowned"] is None
    assert {"digest": A, "reason": "pending_floor"} in s0.report["skipped"]
    assert st0["entries"][A]["status"] == "pending"
    rr = s0.report["extensions"]["disguise_retro"]
    assert rr["state"] == "applied" and rr["swap"] is None and rr["burned"] == {}
    assert rr["outcome"]["survivor"] == e["king"]["digest"]
    got = _old(tmp_path / "o0", s0.report)
    assert got["burn"] is None and got["transient"] == "", got
    s1, st, e = _run(tmp_path, monkeypatch, court=("king",), boundary=B2, block_hash=HASH_B,
                     write_state=False, dis_level=lv)
    rep = s1.report
    pub = rep["public"]
    kept = []
    for s in pub["sources"]:
        gone = {x["window_id"] for x in s["dropped"]}
        kept += [w["window_id"] for w in s["windows"] if w["window_id"] not in gone]
    assert kept and all(k.startswith("aug|") for k in kept)
    fam_n = {f: sum(1 for k in kept if k.endswith("|" + f)) for f in FAMS}
    assert len(set(fam_n.values())) == 1                        # equal counts per family
    assert {r["window_id"] for r in pub["rows"]} == set(kept)
    ext = rep["extensions"]["disguise"]
    assert ext["families"] == fam_n and ext["per_family"] == fam_n["tsmix"]
    v = rep["verdicts"][0]
    assert v["digest"] == A and v["king_digest"] == e["king"]["digest"]
    assert v["halves"]["public"]["n"] == len(kept)
    assert rep["extensions"]["disguise_retro"]["applied_at"] == BOUNDARY_1   # once
    got = _old(tmp_path / "o", rep)
    assert got["burn"] is None and got["transient"] == "", got
    assert {c for c, _ in got["findings"]} <= {"ld_embargo"}, got


def test_b_retro_swap_report_burns_once_on_satellites_and_the_next_verifies(tmp_path,
                                                                           monkeypatch):
    s1, st, e = _run(tmp_path, monkeypatch)
    rep = s1.report
    K, P0, P1 = e["king"]["digest"], e["p0"]["digest"], e["p1"]["digest"]
    rr = rep["extensions"]["disguise_retro"]
    out = rr["outcome"]
    assert out["state"] == "complete" and out["survivor"] == P0
    assert out["failed"] == [K] and out["passed"] == [P1, P0]
    steps = {s["challenger"]: s for s in out["steps"]}
    assert steps[K]["wins"] is False and steps[K]["live"] == "exact"
    assert steps[P0]["wins"] is True and steps[P1]["wins"] is True
    assert rr["swap"] == {"from": K, "to": P0} and rr["burned"] == {K: "disguise_retro_failed"}
    assert rep["king_before"]["digest"] == K and rep["king_after"]["digest"] == P0
    assert rep["crowned"] is None
    assert [p["digest"] for p in rep["prior_kings"]] == [K, P1]
    assert _court(rep) == [(P0, UID["p0"], None), (K, None, "deregistered"),
                           (P1, UID["p1"], None)]
    assert s1.pay["court_uids"] == [UID["p0"], None, UID["p1"]]
    got = _old(tmp_path / "o1", rep)
    assert got["burn"] is not None and got["burn"][0] == "ld_crown", got   # this report only
    # the next settlement continues from the new KING_D and verifies; run once
    s2, st2, _ = _run(tmp_path, monkeypatch, court=("p0",), boundary=B2, block_hash=HASH_B,
                      write_state=False, entries=())
    rep2 = s2.report
    assert rep2["king_before"]["digest"] == P0 == rep2["king_after"]["digest"]
    assert _court(rep2) == _court(rep)                  # the slot stays burned, same label
    assert st2["disguise_retro"]["state"] == "applied"
    assert st2["disguise_retro"]["applied_at"] == BOUNDARY_1
    got = _old(tmp_path / "o2", rep2)
    assert got["burn"] is None and got["transient"] == "", got


def test_c_a_failed_prior_king_burns_its_slot_and_the_throne_stays(tmp_path, monkeypatch):
    # p0 falls (no edge over p1 on the copies); the king, chained over p1, stands
    s1, _st, e = _run(tmp_path, monkeypatch, dis_level={"p0": 1.6, "king": 1.0, "alice": 1.0})
    rep = s1.report
    K, P0, P1 = e["king"]["digest"], e["p0"]["digest"], e["p1"]["digest"]
    out = rep["extensions"]["disguise_retro"]["outcome"]
    steps = {s["challenger"]: s for s in out["steps"]}
    assert steps[P0]["wins"] is False
    assert steps[K]["vs"] == P1 and steps[K]["live"] == "chained" and steps[K]["wins"] is True
    assert out["survivor"] == K and out["failed"] == [P0]
    assert rep["king_after"]["digest"] == K and rep["extensions"]["disguise_retro"]["swap"] \
        is None
    assert _court(rep) == [(K, UID["king"], None), (P0, None, "deregistered"),
                           (P1, UID["p1"], None)]
    got = _old(tmp_path / "o", rep)
    assert got["burn"] is None and got["transient"] == "", got


def test_d_shadow_signs_what_off_signs_and_records_the_outcome(tmp_path, monkeypatch):
    from cascade.validator import lane_d_disguise as LD

    off, st_off, _ = _run(tmp_path / "off", monkeypatch, mode="off")
    sh, st_sh, e = _run(tmp_path / "sh", monkeypatch, mode="shadow")
    assert _unsigned(off.report) == _unsigned(sh.report)
    assert _unsigned(off.receipt) == _unsigned(sh.receipt)
    assert "disguise_retro" not in st_sh and "disguise" not in sh.report["extensions"]
    assert all(s["uid"] is not None for s in sh.report["pay"]["court"])
    rec = json.loads((LD.record_dir(tmp_path / "sh" / "state.json")
                      / f"{sh.report['boundary']}.json").read_text())
    assert rec["mode"] == "shadow" and rec["copies"]["per_family"] > 0
    A = e["alice"]["digest"]
    v = rec["verdicts"][A]
    assert v["status"] == "judged" and set(v["public_by_family"]) == set(FAMS)
    assert v["signed_cleared"] == bool(sh.report["verdicts"][0]["cleared"])
    fl = rec["floor"]
    assert fl["status"] == "judged" and fl["reference"] == _floor()
    assert fl["models"][A]["status"] == "judged" and fl["models"][A]["live"] == "not_scored"
    assert rec["retro"]["survivor"] == e["p0"]["digest"]
    assert rec["retro_would"]["king"] == e["p0"]["digest"]
    assert rec["retro_would"]["burned"] == [e["king"]["digest"]]
    # the old checker passes the shadow report exactly as the off one
    g_off, g_sh = _old(tmp_path / "o_off", off.report), _old(tmp_path / "o_sh", sh.report)
    assert g_sh["burn"] is None and g_off == g_sh


def test_e_a_missing_chain_king_leaves_the_replay_incomplete_and_retried(tmp_path, monkeypatch):
    s1, st, e = _run(tmp_path, monkeypatch, drop=("p1",))
    rr = st["disguise_retro"]
    assert rr["state"] == "testing" and rr["outcome"] is None
    # re-audit N2: a king missing once everything else is scored counts a try
    assert rr["attempts"][-1]["state"] == "incomplete" and "unscored" in \
        rr["attempts"][-1]["why"]
    assert rr["counters"]["king_tries"] == {e["p1"]["digest"]: 1}
    assert rep_court_paid(s1.report)
    got = _old(tmp_path / "o", s1.report)
    assert got["burn"] is None, got


def rep_court_paid(report) -> bool:
    return all(s["uid"] is not None for s in report["pay"]["court"])


def test_f_the_main_follows_its_own_swap_report_after_a_restart(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from cascade.audit.lane_d import lane_d_findings
    from cascade.shared.config.lane_d import parse_lane_d
    from cascade.validator.lane_d_wiring import _own_retro_swap
    from tests.accept.w_hz.helpers import BAND_RAW, ERA, LIVE_ONLY

    s1, _st, _e = _run(tmp_path, monkeypatch)
    rep = s1.report
    cfg = parse_lane_d({**BAND_RAW, **LIVE_ONLY, **PUB}, era_blocks_at=lambda _b: ERA)
    f = lane_d_findings(rep, cfg, signer_hotkey=fixture_key("signer").ss58_address)
    assert f.burn is not None and f.burn[0] == "ld_crown", f.findings
    pay = SimpleNamespace(court=[1], transient="", code="lane_d_report_unverified",
                          detail=f"{f.burn[0]}: {f.burn[1]}")
    assert _own_retro_swap(pay, rep, BOUNDARY_1)
    assert not _own_retro_swap(pay, rep, B2)
    other = SimpleNamespace(**{**vars(pay), "detail": "ld_signature: bad"})
    assert not _own_retro_swap(other, rep, BOUNDARY_1)


def test_g_the_judge_record_takes_the_floor_rows_optionally():
    import cascade.validator.lane_d as L

    base = {"state": {}, "skipped": [], "held": [], "house_held": False, "seed": "s",
            "rows": [], "windows_out": {}, "cohorts": [], "verdicts": [], "draws": [],
            "candidates": [], "pub_scored": [], "pool_rec": {}}
    assert set(base) == set(L.JUDGE_RECORD_KEYS)
    real = L.judge_request
    L.judge_request = lambda phase: {}
    try:
        assert L.remote_judge(lambda req: dict(base), {}) == base          # an older host
        assert L.remote_judge(lambda req: {**base, "floor_rows": []}, {})["floor_rows"] == []
        with pytest.raises(ValueError):
            L.remote_judge(lambda req: {**base, "floor_rows": {}}, {})
        with pytest.raises(ValueError):
            L.remote_judge(lambda req: {**base, "surprise": 1}, {})
    finally:
        L.judge_request = real


# ── dry run 2026-12-29: the flip on the real offloaded path ────────────────


def test_h_a_flip_that_duels_nobody_applies_the_retro_on_the_offloaded_path(tmp_path,
                                                                           monkeypatch,
                                                                           caplog):
    """The dry run's blocker: production judges on the eval host and the box
    forecasts only the duelled digests, so a settlement with no duel had no
    digest to score the disguised half for and was refused public_missing on
    every retry. It now keeps the drawn half, applies the retro (the swap
    report: ld_crown on 09f19baa, that report only) and the next no-duel
    settlement passes, with no "no judged model; retro" warning."""
    import logging

    s1, st, e = _run(tmp_path, monkeypatch, entries=(), offloaded=True)
    rep = s1.report
    K, P0, P1 = e["king"]["digest"], e["p0"]["digest"], e["p1"]["digest"]
    rr = rep["extensions"]["disguise_retro"]
    assert rr["state"] == "applied" and rr["swap"] == {"from": K, "to": P0}
    assert rep["king_after"]["digest"] == P0 and rep["verdicts"] == []
    assert "disguise" not in rep["extensions"]           # the drawn half, signed as off signs it
    assert not any(w["window_id"].startswith("aug|") for s in rep["public"]["sources"]
                   for w in s["windows"])
    assert _court(rep) == [(P0, UID["p0"], None), (K, None, "deregistered"),
                           (P1, UID["p1"], None)]
    got = _old(tmp_path / "o1", rep)
    assert got["burn"] is not None and got["burn"][0] == "ld_crown", got
    caplog.set_level(logging.INFO, logger="cascade.validator.lane_d_disguise")
    caplog.clear()
    s2, st2, _ = _run(tmp_path, monkeypatch, court=("p0",), boundary=B2, block_hash=HASH_B,
                      write_state=False, entries=(), offloaded=True)
    assert s2.report["king_after"]["digest"] == P0 and _court(s2.report) == _court(rep)
    assert st2["disguise_retro"]["applied_at"] == BOUNDARY_1
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING
                and "no judged model" in r.getMessage()]
    got = _old(tmp_path / "o2", s2.report)
    assert got["burn"] is None and got["transient"] == "", got


def test_i_a_held_old_rule_clear_goes_back_to_the_queue_and_meets_the_survivor(tmp_path,
                                                                              monkeypatch):
    """The dry run's 3a6d6bcc case (a clear held under the OLD rule against
    the king the retro deposes): at the flip it is NOT re-gated (it could
    crown, and the swap would then be skipped); it goes back to the queue
    unjudged and uncharged with everyone else, the retro swaps, and the next
    settlement judges it afresh on the disguised half against the SURVIVOR.
    The real offloaded path: the eval host acknowledges the deferral."""
    s1, st, e = _run(tmp_path, monkeypatch, held={"alice": 0.08}, offloaded=True)
    rep = s1.report
    A, K, P0 = e["alice"]["digest"], e["king"]["digest"], e["p0"]["digest"]
    assert rep["crowned"] is None and rep["verdicts"] == [] and "gate" not in rep
    assert rep["king_after"]["digest"] == P0
    assert rep["extensions"]["disguise_retro"]["swap"] == {"from": K, "to": P0}
    ent = st["entries"][A]
    assert ent["status"] == "pending" and ent["reason"] == "pending_floor"
    assert "gate_hold" not in ent
    assert {"digest": A, "reason": "pending_floor"} in rep["skipped"]
    got = _old(tmp_path / "o1", rep)
    assert got["burn"] is not None and got["burn"][0] == "ld_crown", got
    # beside the swap's ld_crown, only what an OFF settlement that duels
    # nobody already raises (the ld_draw / ld_embargo alerts: no cohort, so
    # no draw record names the block hash)
    off, _st, _e = _run(tmp_path / "off", monkeypatch, mode="off", entries=())
    assert off.report["verdicts"] == []
    g_off = _old(tmp_path / "o_off", off.report)
    assert g_off["burn"] is None
    assert {c for c, _ in got["findings"]} <= {c for c, _ in g_off["findings"]} | {"ld_crown"}
    # next settlement: judged against the survivor p0 (never charged vs K)
    s2, st2, _ = _run(tmp_path, monkeypatch, court=("p0",), boundary=B2, block_hash=HASH_B,
                      write_state=False, offloaded=True)
    (v,) = s2.report["verdicts"]
    assert v["digest"] == A and v["king_digest"] == P0
    assert s2.report["extensions"]["disguise"]["families"]   # on the copies
    got = _old(tmp_path / "o2", s2.report)
    assert got["burn"] is None and got["transient"] == "", got


def test_j_a_pre_fix_eval_host_that_ignores_the_deferral_is_refused(tmp_path, monkeypatch):
    """A host on the pre-fix code drops the deferral flag and would duel the
    king the retro deposes: the box refuses its reply (infrastructure,
    retried) before anything is written."""
    from cascade.validator.lane_d import LaneDPublicError

    with pytest.raises(LaneDPublicError, match="did not defer"):
        _run(tmp_path, monkeypatch, held={"alice": 0.08}, offloaded=True, host_defers=False)
    st = json.loads((Path(tmp_path) / "state.json").read_text())
    assert st["boundary"] == BOUNDARY_1 - SETTLEMENT and "disguise_retro" not in st


def test_k_shadow_and_off_never_defer(tmp_path, monkeypatch):
    """The deferral exists only while an ENFORCE retro is pending: shadow and
    off judge the queue and re-gate a held clear exactly as before (the
    judge request carries no flag)."""
    from cascade.validator.lane_d import RETRO_DEFER_KEY, judge_request

    for mode in ("off", "shadow"):
        s1, st, e = _run(tmp_path / mode, monkeypatch, mode=mode)
        assert [v["digest"] for v in s1.report["verdicts"]] == [e["alice"]["digest"]], mode
    phase = {"cfg": band_cfg(**PUB), "boundary": 1, "boundary_ts": None,
             "boundary_block_hash": None, "max_channels": None, "armed_fields": None,
             "state": {}, "entries": [], "uid_of": {}, "pub": None, "crown_bar": 0.03}
    assert RETRO_DEFER_KEY not in judge_request(phase)
    assert judge_request({**phase, RETRO_DEFER_KEY: True})[RETRO_DEFER_KEY] is True


# ── owner 2026-12-29 ~13:00: the duel rule (Timestral units, 3%, hidden, majority) ──


def _labels(seeds, k=2):
    from cascade.shared.disguise_hidden import labels

    return labels(_hidden_spec(seeds, k))


@pytest.mark.parametrize("bad_seeds, stands", [((2,), True), ((1, 2), False)])
def test_l_the_retro_crown_stands_on_a_majority_of_hidden_seeds(tmp_path, monkeypatch,
                                                                bad_seeds, stands):
    """Three seeds at the flip, each = the public copies + that seed's hidden
    draw: KING_D keeps its crown over p0 only when it wins on >= 2 of 3."""
    labs = _labels(3)
    bad = {lab: 3.0 for lab in labs if int(lab[1:].split(".")[0]) in bad_seeds}
    s1, st, e = _run(tmp_path, monkeypatch, dis_level={"king": 1.0, "alice": 1.0},
                     disguise_hidden_k=2, hidden=_hidden_spec(3),
                     hidden_level={"king": bad})
    rr = s1.report["extensions"]["disguise_retro"]
    out = rr["outcome"]
    K, P0 = e["king"]["digest"], e["p0"]["digest"]
    step = next(x for x in out["steps"] if x["challenger"] == K)
    assert step["n_seeds"] == 3 and step["seeds_won"] == 3 - len(bad_seeds)
    assert step["wins"] is stands and step["margin"] == pytest.approx(0.03)
    assert out["survivor"] == (K if stands else P0)
    assert rr["registry_sha256"] == "ab" * 32 and out["draw_commitment"]
    got = _old(tmp_path / "o", s1.report)
    if stands:
        assert got["burn"] is None, got
    else:
        assert got["burn"] is not None and got["burn"][0] == "ld_crown", got


def test_m_hidden_copies_in_the_signed_rows_rederive_on_the_frozen_checker(tmp_path,
                                                                          monkeypatch):
    """After the flip one seed per settlement: the public rows are the public
    families' AND the hidden transforms' copies (opaque h<seed>.<j> ids, the
    same count each), ENCODED in Timestral units; 09f19baa re-derives every
    verdict from them; our own audit decodes them back to the real scores."""
    from cascade.shared.disguise import encoded_rows_problems

    lv = {"king": 1.0, "alice": 1.0}
    _run(tmp_path, monkeypatch, dis_level=lv, disguise_hidden_k=2, hidden=_hidden_spec(3))
    s1, st, e = _run(tmp_path, monkeypatch, court=("king",), boundary=B2, block_hash=HASH_B,
                     write_state=False, dis_level={"king": 1.0, "alice": 0.9},
                     disguise_hidden_k=2, hidden=_hidden_spec(1))
    rep = s1.report
    ext = rep["extensions"]["disguise"]
    assert set(ext["families"]) == {"tsmix", "tirex", "h0.0", "h0.1"}
    assert len(set(ext["families"].values())) == 1
    ids = {r["window_id"] for r in rep["public"]["rows"]}
    assert any(i.endswith("|h0.0") for i in ids) and not any("tx" in i for i in ids)
    # the rows are the encoded units, not CRPS: alice at 0.9 of Timestral's 1.3
    a = next(r for r in rep["public"]["rows"] if r["digest"] == e["alice"]["digest"])
    assert a["crps"] == a["mase"] == pytest.approx(np.exp(0.9 / 1.3 - 1.0))
    assert encoded_rows_problems(rep) == []
    v = rep["verdicts"][0]
    # (1.0 - 0.9) / 1.3 per copy: the public half favours alice (the live half
    # is a coin flip here, so the clear itself is the old checker's to re-derive)
    assert v["halves"]["public"]["gain"] > 0.05
    got = _old(tmp_path / "o", rep)
    assert got["burn"] is None and got["transient"] == "", got
    assert {c for c, _ in got["findings"]} <= {"ld_embargo"}, got
    bad = json.loads(json.dumps(rep))
    bad["public"]["rows"][0]["crps"] *= 1.01
    assert encoded_rows_problems(bad)


def test_n_a_king_that_cannot_score_its_copies_loses_them_and_never_stops_the_lane(
        tmp_path, monkeypatch):
    """Owner review 2026-12-29: KING_D's unscored copies are signed as its
    loss (the clip), the settlement verifies, alice is judged, a strike is
    kept."""
    lv = {"king": 1.0, "alice": 1.0}
    _run(tmp_path, monkeypatch, dis_level=lv)
    s1, st, e = _run(tmp_path, monkeypatch, court=("king",), boundary=B2, block_hash=HASH_B,
                     write_state=False, dis_level={"king": None, "alice": 1.0})
    rep = s1.report
    (v,) = rep["verdicts"]
    assert v["halves"]["public"]["gain"] > 0.3            # every copy won at the clip
    assert rep["extensions"]["disguise"]["real"]["blamed"]
    assert st["disguise_bar_faults"][e["king"]["digest"]] == 1
    got = _old(tmp_path / "o", rep)
    assert got["burn"] is None, got


def test_o_a_bar_that_is_not_the_rules_holds_the_duels_and_keeps_paying(tmp_path,
                                                                         monkeypatch):
    """Re-audit N5: the EFFECTIVE crown bar must be disguise_margin at the
    report's tenure, else a released checker would re-derive other clears.
    The settlement HOLDS: nobody is duelled (uncharged), a normal no-duel
    report is signed, the court is paid as it stands; never an abandoned
    boundary that would burn lane D."""
    lv = {"king": 1.0, "alice": 1.0}
    s0, _st0, e = _run(tmp_path, monkeypatch, dis_level=lv)
    s1, st, _ = _run(tmp_path, monkeypatch, court=("king",), boundary=B2, block_hash=HASH_B,
                     write_state=False, dis_level=lv, d_margin=0.01)
    rep = s1.report
    A = e["alice"]["digest"]
    assert rep["verdicts"] == [] and rep["crowned"] is None
    assert {"digest": A, "reason": "pending_floor"} in rep["skipped"]
    assert st["entries"][A]["status"] == "pending"
    assert rep["king_after"]["digest"] == s0.report["king_after"]["digest"]
    assert all(s["uid"] is not None for s in rep["pay"]["court"])
    # re-audit 2 (L5): the frozen checker on the held report (its own config
    # carries the same d_margin, as a satellite's would)
    _has("09f19baa")
    tree = old_tree(tmp_path / "o")
    got = run_old_checker(tree, rep, old_raw(**{**PUB, "d_margin": 0.01}),
                          fixture_key("signer").ss58_address, tmp_path / "o")
    assert got["burn"] is None and got["transient"] == "", got


# ── owner 2026-12-31: the real-data guard (shadow only in lane D) ───────────


def _guard_rec(tmp, boundary) -> dict:
    from cascade.validator import lane_d_disguise as LD

    return json.loads((LD.record_dir(Path(tmp) / "state.json") / f"{boundary}.json")
                      .read_text())


def test_r_the_real_data_guard_in_shadow_signs_what_off_signs(tmp_path, monkeypatch):
    """``disguise_real_guard = "shadow"`` under the shadow disguise: the signed
    report and receipt are byte for byte the guard-off ones; the record
    beside the state holds the guard of the judged model AND KING_D (each
    against itself, Timestral the yardstick); the old checker is unmoved."""
    # the fixture's public half holds 6 <source>|<family> clusters (2 x 3):
    # the guard's cluster floor (10, tests/unit/test_disguise_real_guard.py)
    # is lowered so the guard computes here
    from cascade.shared import disguise_real_guard as RG

    monkeypatch.setattr(RG, "REAL_GUARD_MIN_CLUSTERS", 2)
    lv = {"alice": 0.9}
    off, _st, e = _run(tmp_path / "off", monkeypatch, mode="shadow", dis_level=lv, raw_ref=1.3)
    sh, _st, _ = _run(tmp_path / "sh", monkeypatch, mode="shadow", dis_level=lv, raw_ref=1.3,
                      disguise_real_guard="shadow")
    assert _unsigned(off.report) == _unsigned(sh.report)
    assert _unsigned(off.receipt) == _unsigned(sh.receipt)
    assert "real_guard" not in _guard_rec(tmp_path / "off", off.report["boundary"])
    g = _guard_rec(tmp_path / "sh", sh.report["boundary"])["real_guard"]
    A, K = e["alice"]["digest"], e["king"]["digest"]
    assert g["status"] == "judged" and g["mode"] == "shadow" and g["reference"] == _floor()
    assert set(g["models"]) == {A, K} and g["models"][K]["king"] is True
    # alice: 1 - 0.9 / 1.3 on the copies, 1 - 1.0 / 1.3 on the real windows
    a = g["models"][A]
    assert a["delta"] == pytest.approx(0.1 / 1.3, abs=1e-9) and a["would_block"] is True
    assert a["n"] == g["parents"] > 0
    assert g["models"][K]["would_block"] is False      # 1.4 / 1.3 on the copies: no gain
    g_off, g_sh = _old(tmp_path / "o_off", off.report), _old(tmp_path / "o_sh", sh.report)
    assert g_sh["burn"] is None and g_off == g_sh


def test_s_the_real_data_guard_beside_the_enforced_disguise_keeps_the_signed_half(
        tmp_path, monkeypatch):
    """Under the ENFORCED disguise the guard (shadow) adds nothing to the
    signed report: the copies' rows, the verdict and the crown are the
    guard-off ones, and the frozen 09f19baa checker re-derives them (no
    burn); the guard's would-be block of the judged challenger is recorded
    only."""
    # the fixture's public half holds 6 <source>|<family> clusters (2 x 3):
    # the guard's cluster floor (10, tests/unit/test_disguise_real_guard.py)
    # is lowered so the guard computes here
    from cascade.shared import disguise_real_guard as RG

    monkeypatch.setattr(RG, "REAL_GUARD_MIN_CLUSTERS", 2)
    reps = {}
    for name, guard in (("off", "off"), ("sh", "shadow")):
        lv = {"king": 1.0, "alice": 1.0}
        _run(tmp_path / name, monkeypatch, dis_level=lv, raw_ref=1.3,
             disguise_real_guard=guard)
        s1, _st, e = _run(tmp_path / name, monkeypatch, court=("king",), boundary=B2,
                          block_hash=HASH_B, write_state=False,
                          dis_level={"king": 1.0, "alice": 0.9}, raw_ref=1.3,
                          disguise_real_guard=guard)
        reps[name] = s1
    off, sh = reps["off"], reps["sh"]
    assert _unsigned(off.report) == _unsigned(sh.report)
    assert _unsigned(off.receipt) == _unsigned(sh.receipt)
    v = sh.report["verdicts"][0]
    A, K = e["alice"]["digest"], e["king"]["digest"]
    assert v["digest"] == A
    g = _guard_rec(tmp_path / "sh", B2)["real_guard"]
    assert g["models"][A]["would_block"] is True and g["models"][K]["would_block"] is False
    assert "real_guard" not in json.dumps(sh.report)
    got = _old(tmp_path / "o", sh.report)
    assert got["burn"] is None and got["transient"] == "", got
    assert {c for c, _ in got["findings"]} <= {"ld_embargo"}, got


# ── owner 2026-12-31: 1 public family drawn + 6 hidden, and all hidden ─────

# every lane D checker a satellite may run (the frozen 09f19baa first)
SATELLITE_RELEASES = ("09f19baa", "890fe6d1", "0445a442")


def _old_at(tmp, report, release: str) -> dict:
    _has(release)
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    tree = old_tree(tmp, release)
    from tests.accept.w_hz.helpers import BAND_RAW, LIVE_ONLY

    raw = old_raw(**PUB) if release == "09f19baa" else {**BAND_RAW, **LIVE_ONLY, **PUB}
    return run_old_checker(tree, report, raw, fixture_key("signer").ss58_address, tmp)


def _groups_run(tmp_path, monkeypatch, k: int = 6, **over):
    """The flip (3 hidden seeds of ``k``) then the next settlement (1 seed of
    ``k``) under ``over``; both signed reports."""
    lv = {"king": 1.0, "alice": 1.0}
    s0, _st0, _e = _run(tmp_path, monkeypatch, dis_level=lv, disguise_hidden_k=k,
                        hidden=_hidden_spec(3, k=k), **over)
    s1, st, e = _run(tmp_path, monkeypatch, court=("king",), boundary=B2, block_hash=HASH_B,
                     write_state=False, dis_level={"king": 1.0, "alice": 0.9},
                     disguise_hidden_k=k, hidden=_hidden_spec(1, k=k), **over)
    return s0.report, s1.report, st, e


def _check_signed(tmp_path, monkeypatch, reports, want_pub: tuple, release: str) -> None:
    """The signed reports' shape, then every released checker: no burn, no
    transient, and no finding the LIVE arming's reports (tsmix + tirex, 4
    hidden, every family) do not also get (the flip's public half is the
    drawn one as is, so its findings are the harness's, the same both ways)."""
    from cascade.shared.disguise import encoded_rows_problems

    rep0, rep1 = reports
    base = _groups_run(tmp_path / "live", monkeypatch, k=4)[:2]
    hid = {f"h0.{j}" for j in range(6)}
    ext = rep1["extensions"]["disguise"]
    assert set(ext["families"]) == set(want_pub) | hid
    assert len(set(ext["families"].values())) == 1               # every group the same count
    ids = {r["window_id"] for r in rep1["public"]["rows"]}
    got_pub = {i.rsplit("|", 1)[1] for i in ids} - hid
    assert got_pub == set(want_pub)
    assert not any("tx" in i for i in ids)                       # opaque labels only
    assert encoded_rows_problems(rep1) == []
    assert rep1["verdicts"] and rep1["verdicts"][0]["halves"]["public"]["gain"] > 0.05
    assert rep1["extensions"]["disguise_retro"]["applied_at"] == BOUNDARY_1   # once
    for name, rep, live in (("flip", rep0, base[0]), ("next", rep1, base[1])):
        got = _old_at(tmp_path / f"o-{release}-{name}", rep, release)
        ref = _old_at(tmp_path / f"r-{release}-{name}", live, release)
        assert ref["burn"] is None and ref["transient"] == "", (release, name, ref)
        assert got["burn"] is None and got["transient"] == "", (release, name, got)
        codes = {c for c, _ in got["findings"]} | {c for c, _ in got["alerts"]}
        live_codes = {c for c, _ in ref["findings"]} | {c for c, _ in ref["alerts"]}
        assert codes <= live_codes | {"ld_embargo"}, (release, name, got, ref)
        if name == "next" and release == "09f19baa":
            # the frozen checker: nothing but the fixture's embargo note (the
            # later releases also alert ld_draw on the live arming's report:
            # the copies are not the public keep draw; an alert, never a burn)
            assert {c for c, _ in got["findings"]} <= {"ld_embargo"}, (release, name, got)


@pytest.mark.parametrize("release", SATELLITE_RELEASES)
def test_p_one_drawn_public_family_and_six_hidden_rederive_on_every_satellite(
        tmp_path, monkeypatch, release):
    """The arming target (owner 2026-12-31): disguise_families tsmix + tirex,
    disguise_public_k = 1, disguise_hidden_k = 6: each settlement's copies are
    ONE public family (the block hash's public draw) + six hidden groups, the
    same count each; every released satellite checker re-derives both signed
    reports (the flip and the next) with no burn."""
    from cascade.validator import lane_d_disguise as LD

    over = {"disguise_public_k": 1}
    reps = _groups_run(tmp_path, monkeypatch, **over)
    cfg = band_cfg(**{**PUB, **DIS, **over, "disguise_hidden_k": 6}, disguise_mode="enforce")
    want = LD.public_families(cfg, HASH_B)
    assert len(want) == 1 and want[0] in FAMS
    _check_signed(tmp_path, monkeypatch, reps[:2], want, release)


@pytest.mark.parametrize("release", SATELLITE_RELEASES)
def test_q_all_hidden_rederives_on_every_satellite(tmp_path, monkeypatch, release):
    """``disguise_families = []`` with disguise_hidden_k = 6 (owner 2026-12-31
    "all hidden"): only the six hidden groups, signed and re-derived with no
    burn on every released satellite checker."""
    reps = _groups_run(tmp_path, monkeypatch, disguise_families=[])
    _check_signed(tmp_path, monkeypatch, reps[:2], (), release)


# ── owner 2026-12-31 / 2027-01-01: the category-stratified hidden draw ─────

STRATA = ["value", "temporal", "regime", "memory", "blend", "any"]


def _strata_specs(tmp_path, monkeypatch, **over) -> tuple[dict, dict]:
    """The REAL box draw (cascade.shared.disguise_hidden.plan) with
    ``disguise_hidden_strata`` set, on the toy categorised private pool: the
    flip's 3 seeds (HASH_A) and the next settlement's 1 seed (HASH_B)."""
    from cascade.shared import aug_registry as R
    from cascade.shared import disguise_hidden as HD
    from tests.unit.aug_private_fixture import SALT, TOY_CATEGORIES, write_private_strata

    priv = write_private_strata(Path(tmp_path) / "private").resolve()
    cfg = band_cfg(**{**PUB, **DIS, **over, "disguise_hidden_k": 6,
                      "disguise_hidden_strata": STRATA, "aug_private_dir": str(priv)},
                   disguise_mode="enforce")
    assert cfg.disguise_hidden_strata == tuple(STRATA)
    env = {R.SALT_ENV: SALT}
    out = []
    for h, seeds in ((HASH_A, 3), (HASH_B, 1)):
        spec, why = HD.plan(cfg, block_hash=h, seeds=seeds, lane="lane_d", env=env)
        assert why == "" and len(spec["seeds"]) == seeds
        for s in spec["seeds"]:
            cats = {TOY_CATEGORIES.get(t["name"], "") for t in s["transforms"]}
            assert cats >= {"value", "temporal", "regime", "memory", "blend"}, cats
        out.append(spec)
    return out[0], out[1]


def _strata_run(tmp_path, monkeypatch, **over):
    """:func:`_groups_run` with the stratified draw: the settlement config
    carries ``disguise_hidden_strata`` (parsed), the copies the real
    stratified specs; both signed reports."""
    h3, h1 = _strata_specs(tmp_path, monkeypatch, **over)
    lv = {"king": 1.0, "alice": 1.0}
    kw = {"disguise_hidden_k": 6, "disguise_hidden_strata": STRATA, **over}
    s0, _st0, _e = _run(tmp_path, monkeypatch, dis_level=lv, hidden=h3, **kw)
    s1, st, e = _run(tmp_path, monkeypatch, court=("king",), boundary=B2, block_hash=HASH_B,
                     write_state=False, dis_level={"king": 1.0, "alice": 0.9}, hidden=h1, **kw)
    names = {t["name"] for h in (h3, h1) for s in h["seeds"] for t in s["transforms"]}
    for rep in (s0.report, s1.report):
        text = json.dumps(rep)
        assert "disguise_category" not in text and "strata" not in text
        assert not [n for n in names if f'"{n}"' in text or f"|{n}" in text]
    return s0.report, s1.report, st, e


@pytest.mark.parametrize("release", SATELLITE_RELEASES)
def test_r_the_stratified_hidden_draw_rederives_on_every_satellite(
        tmp_path, monkeypatch, release):
    """The stratified hidden draw (owner 2026-12-31 / 2027-01-01) beside the
    arming target (tsmix + tirex, disguise_public_k = 1, disguise_hidden_k =
    6, disguise_hidden_strata = value / temporal / regime / memory / blend /
    any): the signed reports keep the opaque h<seed>.<j> groups at equal
    counts, and every released satellite checker re-derives the flip and the
    next settlement with no burn and no finding the live arming lacks."""
    from cascade.validator import lane_d_disguise as LD

    over = {"disguise_public_k": 1}
    reps = _strata_run(tmp_path, monkeypatch, **over)
    cfg = band_cfg(**{**PUB, **DIS, **over, "disguise_hidden_k": 6}, disguise_mode="enforce")
    want = LD.public_families(cfg, HASH_B)
    _check_signed(tmp_path, monkeypatch, reps[:2], want, release)


@pytest.mark.parametrize("release", SATELLITE_RELEASES)
def test_r_the_stratified_all_hidden_draw_rederives_on_every_satellite(
        tmp_path, monkeypatch, release):
    """``disguise_families = []`` with the stratified six: only the hidden
    groups, re-derived with no burn on every released satellite checker."""
    reps = _strata_run(tmp_path, monkeypatch, disguise_families=[])
    _check_signed(tmp_path, monkeypatch, reps[:2], (), release)


# ── owner 2027-01-01 (review P0): the hidden draw's eligibility pools ──────


def _pools_run(tmp_path, monkeypatch, strata=(), **over):
    """:func:`_strata_run` with the toy pool's ``"disguise_pool"`` tags
    (challenge + reserve held out): the REAL box draw (main only) for the
    flip's 3 seeds and the next settlement's 1, both signed reports."""
    from cascade.shared import aug_registry as R
    from cascade.shared import disguise_hidden as HD
    from tests.unit.aug_private_fixture import SALT, TOY_MAIN, TOY_POOLS, write_private_pools

    priv = write_private_pools(Path(tmp_path) / "private").resolve()
    kw = {"disguise_hidden_k": 6, **({"disguise_hidden_strata": list(strata)} if strata
                                     else {}), **over}
    cfg = band_cfg(**{**PUB, **DIS, **kw, "aug_private_dir": str(priv)},
                   disguise_mode="enforce")
    env = {R.SALT_ENV: SALT}
    specs = []
    for h, seeds in ((HASH_A, 3), (HASH_B, 1)):
        spec, why = HD.plan(cfg, block_hash=h, seeds=seeds, lane="lane_d", env=env)
        assert why == "" and len(spec["seeds"]) == seeds and HD.pool_of(spec) is not None
        for s in spec["seeds"]:
            names = {t["name"] for t in s["transforms"]}
            assert names <= set(TOY_MAIN) and not names & set(TOY_POOLS), names
        specs.append(spec)
    h3, h1 = specs
    lv = {"king": 1.0, "alice": 1.0}
    s0, _st0, _e = _run(tmp_path, monkeypatch, dis_level=lv, hidden=h3, **kw)
    s1, st, e = _run(tmp_path, monkeypatch, court=("king",), boundary=B2, block_hash=HASH_B,
                     write_state=False, dis_level={"king": 1.0, "alice": 0.9}, hidden=h1, **kw)
    names = {t["name"] for h in (h3, h1) for s in h["seeds"] for t in s["transforms"]}
    for rep in (s0.report, s1.report):
        text = json.dumps(rep)
        # a pool name as a value, the tag, the rule or the commitment: none
        hit = re.findall(r'"(?:challenge|reserve|main-only/1)"|disguise_pool|'
                         + h3["pool"]["commitment"], text)
        assert hit == []
        assert not [n for n in names if f'"{n}"' in text or f"|{n}" in text]
    return s0.report, s1.report, st, e


@pytest.mark.parametrize("strata", [(), tuple(STRATA)])
@pytest.mark.parametrize("release", SATELLITE_RELEASES)
def test_s_the_main_pool_draw_rederives_on_every_satellite(tmp_path, monkeypatch, release,
                                                           strata):
    """The eligibility pools (owner 2027-01-01, review P0) beside the arming
    target (tsmix + tirex, disguise_public_k = 1, disguise_hidden_k = 6,
    uniform or stratified): the draw is main-only, the signed reports keep
    the opaque h<seed>.<j> groups at equal counts with no pool name or
    commitment, and every released satellite checker re-derives the flip and
    the next settlement with no burn and no finding the live arming lacks."""
    from cascade.validator import lane_d_disguise as LD

    over = {"disguise_public_k": 1}
    reps = _pools_run(tmp_path, monkeypatch, strata=strata, **over)
    cfg = band_cfg(**{**PUB, **DIS, **over, "disguise_hidden_k": 6}, disguise_mode="enforce")
    _check_signed(tmp_path, monkeypatch, reps[:2], LD.public_families(cfg, HASH_B), release)


@pytest.mark.parametrize("release", SATELLITE_RELEASES)
def test_s_the_main_pool_all_hidden_draw_rederives_on_every_satellite(tmp_path, monkeypatch,
                                                                      release):
    """``disguise_families = []`` with six main-only hidden transforms: no
    burn on every released satellite checker."""
    reps = _pools_run(tmp_path, monkeypatch, disguise_families=[])
    _check_signed(tmp_path, monkeypatch, reps[:2], (), release)


# ── owner 2027-01-01 (review P0): crown diagnostics, record only ───────────


def _diag_records(tmp_path) -> dict[int, dict]:
    from cascade.validator import lane_d_disguise as LD

    d = LD.record_dir(Path(tmp_path) / "state.json")
    return {int(p.stem): json.loads(p.read_text()) for p in d.glob("*.json") if p.stem.isdigit()}


@pytest.mark.parametrize("release", SATELLITE_RELEASES)
def test_t_crown_diagnostics_are_record_only_on_every_satellite(tmp_path, monkeypatch, release):
    """Leave-one-family-out and settlement coverage (owner 2027-01-01): the
    unsigned per-settlement record carries ``coverage`` (every group trimmed
    to the smallest, the discard share) and, for a verdict that passes or is
    within one point of the bar, ``lofo`` (each group left out, the live
    half kept, B 2000); the signed reports carry neither, and every released
    satellite checker re-derives them with no burn and no finding the live
    arming lacks."""
    from cascade.shared import disguise_diag as DG
    from cascade.validator import lane_d_disguise as LD

    over = {"disguise_public_k": 1, "integrity": {}}      # a table: the LOFO record runs
    reps = _groups_run(tmp_path, monkeypatch, **over)
    over.pop("integrity")
    for rep in reps[:2]:
        text = json.dumps(rep)
        assert "lofo" not in text and "coverage" not in text and "discard_pct" not in text
    recs = _diag_records(tmp_path)
    rec = recs[B2]
    cov = rec["coverage"]
    assert cov["schema"] == DG.SCHEMA_COVERAGE and cov["equalised"] is True
    g = cov["groups"]
    assert len({x["retained"] for x in g.values()}) == 1                # trimmed to the smallest
    assert cov["min_retained"] == min(x["retained"] for x in g.values()) > 0
    assert all(x["valid"] >= x["retained"] and x["parents"] >= 1 and x["clusters"] >= 1
               for x in g.values())
    assert cov["usable"] == sum(x["valid"] for x in g.values())
    assert cov["discard_pct"] == round(100 * (cov["usable"] - cov["retained"]) / cov["usable"], 2)
    assert set(g) == set(rep_groups := reps[1]["extensions"]["disguise"]["families"])
    lofo = rec.get("lofo") or {}
    near = {dg for dg, v in rec["verdicts"].items() if v.get("status") == "judged"
            and DG.near(v["lcb"], float(rec["rule_margin"]), bool(v["would_clear"]))}
    assert near and set(lofo) == near
    for dg, x in lofo.items():
        assert x["schema"] == DG.SCHEMA_LOFO and x["B"] == DG.DIAG_B
        assert set(x["by_group"]) == set(rep_groups)                   # seed 0's groups
        assert all(v is not None for v in x["by_group"].values())
        assert x["min_lcb"] == min(x["by_group"].values())
        # the B-2000 base is close to the verdict's own (B 10000) LCB
        assert abs(x["base_lcb"] - rec["verdicts"][dg]["lcb"]) < 0.02
        assert x["seconds"] < 30.0
        print(f"lane D lofo {dg[:8]}: {len(x['by_group'])} groups, {x['seconds']} s")
    cfg = band_cfg(**{**PUB, **DIS, **over, "disguise_hidden_k": 6}, disguise_mode="enforce")
    _check_signed(tmp_path, monkeypatch, reps[:2], LD.public_families(cfg, HASH_B), release)



# ── owner 2027-01-01 (spec change): crown integrity ENFORCED (lane D) ──────

LOWD = {"min_retained": 5, "min_parents": 5, "min_clusters": 1, "confirm_min_per_group": 3,
        "confirm_min_groups": 1}
# owner 2027-01-01 (#1175 follow-up): the confirmation's parents are the draw's
# SPARE windows; this fixture's draw (882 windows) is kept whole at the live
# total, so the confirmation runs keep 120 (19 spare series-disjoint windows)
KEEP_CONF = 120


def _confirm_spec(k: int = 6, kc: int = 3) -> dict:
    """The next settlement's spec with a confirmation seed (index 1) whose
    transforms reuse seed 0's first ``kc`` names (so an implicated group's
    transform is excluded from the confirmation)."""
    h = _hidden_spec(1, k=k)
    h["seeds"].append({"index": 1, "seed": "c" * 64,
                       "transforms": [{"name": f"tx{j}", "seed": f"{j + 50:064x}",
                                       "set": "main"} for j in range(kc)]})
    h["confirm_seed"] = 1
    return h


def _integ_run(tmp_path, monkeypatch, table: dict | None, *, confirm: bool = False,
               hidden_level=None, live_alice: float = 0.2, keep_total: int | None = None,
               **extra):
    """The flip then the next settlement (alice clears the king on the
    copies) with ``[lane_d.integrity]`` = ``table`` (None: no table).
    ``keep_total``: the public keep rule's total (spare windows exist below
    the draw's size)."""
    import cascade.validator.lane_d as L
    import cascade.validator.lane_d_public as lp

    if keep_total is not None:
        monkeypatch.setattr(lp, "PUBLIC_KEEP_TOTAL", int(keep_total))

    # a bench that passes every clear (the gate then decides on integrity)
    monkeypatch.setattr(L, "paired_gate", lambda *a, **k: {
        "outcome": "pass", "session": "s1", "blocked_by": [],
        "lcb": {r: {"crps": 0.02, "mase": 0.02} for r in ("king_d", "house")}})
    monkeypatch.setattr(L, "sweep_record_text", lambda rec: json.dumps(rec, sort_keys=True))
    lv = {"king": 1.0, "alice": 1.0}
    kw = {"disguise_hidden_k": 6, "disguise_public_k": 1, "bench": _PassBench(),
          **({} if table is None else {"integrity": {"validation_sha256": "ab" * 32,
                                                     **table}}), **extra}
    s0, _st0, _e = _run(tmp_path, monkeypatch, dis_level=lv, hidden=_hidden_spec(3, k=6), **kw)
    s1, st, e = _run(tmp_path, monkeypatch, court=("king",), boundary=B2, block_hash=HASH_B,
                     write_state=False, dis_level={"king": 1.0, "alice": 0.8},
                     live_level={"alice": live_alice},
                     hidden=_confirm_spec() if confirm else _hidden_spec(1, k=6),
                     hidden_level=hidden_level, **kw)
    f = LD_record_dir(tmp_path) / f"integrity-{B2}.json"
    rec = json.loads(f.read_text()) if f.exists() else None
    return (s0.report, s1.report), st, e, rec


# alice's disguised edge rests on one hidden group (h0.0 = transform tx0):
# leaving it out drops the LCB (LOFO fires)
CARRIED = {"alice": {"h0.0": 0.2, **{f"h0.{j}": 0.95 for j in range(1, 6)}}}


class _PassBench:
    session_id = "s1"

    def paired(self, dg, king, house_d, *, suites):
        return {"r": dg}, {"r": king}, {"r": house_d}


def LD_record_dir(tmp_path):
    from cascade.validator import lane_d_disguise as LD

    return LD.record_dir(Path(tmp_path) / "state.json")


def _no_integrity_in(reports) -> None:
    for rep in reports:
        text = json.dumps(rep)
        assert "integrity" not in text and "lofo" not in text and "confirm_seed" not in text


def _gate_of(rep, dg):
    return next(r for r in (rep.get("gate") or {}).get("results") or [] if r["digest"] == dg)


def _pub_want():
    from cascade.validator import lane_d_disguise as LD

    cfg = band_cfg(**{**PUB, **DIS, "disguise_public_k": 1, "disguise_hidden_k": 6},
                   disguise_mode="enforce")
    return LD.public_families(cfg, HASH_B)


@pytest.mark.parametrize("release", SATELLITE_RELEASES)
def test_u_integrity_block_is_a_gate_regression_on_every_satellite(tmp_path, monkeypatch,
                                                                   release):
    """ADVANTAGE enforced at a 0 share: alice's clear is BLOCKED through the
    gate (a folded regression, the signed state the frozen checkers accept):
    no crown, alice lost; every released satellite re-derives it, no burn."""
    t = {"advantage_mode": "enforce", "max_source_edge_share": 0.0,
         "max_cluster_edge_share": 0.0, "advantage_action": "block"}
    reps, st, e, rec = _integ_run(tmp_path, monkeypatch, t)
    dg = e["alice"]["digest"]
    assert rec["candidates"][dg]["applied"] == "block: gate_regression"
    g = _gate_of(reps[1], dg)
    assert g["outcome"] == "gate_regression" and "king_d" in g["blocked_by"]
    assert reps[1]["crowned"] is None and st["entries"][dg]["status"] == "lost"
    _no_integrity_in(reps)
    _check_signed(tmp_path, monkeypatch, reps, _pub_want(), release)


@pytest.mark.parametrize("release", SATELLITE_RELEASES)
def test_u_integrity_inconclusive_is_a_bench_hold_requeue_on_every_satellite(
        tmp_path, monkeypatch, release):
    """COVERAGE enforced above the copies' reach: alice's clear is
    INCONCLUSIVE: a signed bench_hold, the entry re-queued unjudged (judged
    afresh next settlement), counted; no crown; no burn on any satellite."""
    t = {**LOWD, "coverage_mode": "enforce", "min_clusters": 10_000}
    reps, st, e, rec = _integ_run(tmp_path, monkeypatch, t)
    dg = e["alice"]["digest"]
    assert rec["candidates"][dg]["action"] == "inconclusive"
    assert _gate_of(reps[1], dg)["outcome"] == "bench_hold" and reps[1]["crowned"] is None
    ent = st["entries"][dg]
    assert ent["status"] == "pending" and ent["integrity_holds"] == 1
    assert "gate_hold" not in ent
    _no_integrity_in(reps)
    _check_signed(tmp_path, monkeypatch, reps, _pub_want(), release)


@pytest.mark.parametrize("release", SATELLITE_RELEASES)
def test_u_integrity_confirmation_crowns_on_every_satellite(tmp_path, monkeypatch, release):
    """LOFO sends the clear to CONFIRMATION (a drop threshold that always
    fires): the same settlement's confirmation seed (own HMAC draw, on the
    draw's SPARE windows: additional parents disjoint from the verdict's, the
    implicated transforms left out) confirms; alice crowns; the signed
    reports are byte for byte the ones without any integrity table; no burn
    on any satellite."""
    t = {**LOWD, "lofo_mode": "enforce", "lofo_max_drop_frac": 0.05,
         "lofo_drop_action": "confirm", "confirm_mode": "enforce", "confirm_k": 3}
    reps, st, e, rec = _integ_run(tmp_path, monkeypatch, t, confirm=True,
                                  hidden_level=CARRIED, keep_total=KEEP_CONF)
    dg = e["alice"]["digest"]
    c = rec["candidates"][dg]
    assert c["checks"]["lofo"]["status"] == "fail" and c["confirm"]["status"] == "passed", c
    assert c["action"] == "pass" and reps[1]["crowned"] is not None
    # the implicated hidden groups' transforms never enter the confirmation
    assert "h0.0" in c["implicated"] and "h1.0" in c["confirm"]["excluded"]
    assert c["confirm"]["parents"] > 0 and c["confirm"]["verdict_overlap"] == 0, c
    base = _integ_run(tmp_path / "base", monkeypatch, None, hidden_level=CARRIED,
                      keep_total=KEEP_CONF)[0]
    for a, b in zip(base, reps, strict=True):
        assert json.dumps(_unsigned(a), sort_keys=True) == json.dumps(_unsigned(b),
                                                                      sort_keys=True)
    _no_integrity_in(reps)
    _check_signed(tmp_path, monkeypatch, reps, _pub_want(), release)


@pytest.mark.parametrize("release", SATELLITE_RELEASES)
def test_u_integrity_failed_confirmation_blocks_on_every_satellite(tmp_path, monkeypatch,
                                                                   release):
    """The confirmation copies show alice no better than the king: the
    confirmation FAILS, its result stands: a block (gate regression), no
    crown, no burn on any satellite."""
    t = {**LOWD, "lofo_mode": "enforce", "lofo_max_drop_frac": 0.05,
         "lofo_drop_action": "confirm", "confirm_mode": "enforce", "confirm_k": 3}
    worse = {"alice": {"h0.0": 0.05, **{f"h0.{j}": 0.7 for j in range(1, 6)},
                       **{f"h1.{j}": 1.6 for j in range(3)}}}
    reps, st, e, rec = _integ_run(tmp_path, monkeypatch, t, confirm=True, hidden_level=worse,
                                  live_alice=0.9, keep_total=KEEP_CONF)
    c = rec["candidates"][e["alice"]["digest"]]
    assert c["confirm"]["status"] == "failed" and c["action"] == "block", c
    assert _gate_of(reps[1], e["alice"]["digest"])["outcome"] == "gate_regression"
    assert reps[1]["crowned"] is None
    _check_signed(tmp_path, monkeypatch, reps, _pub_want(), release)


def test_u_integrity_off_and_shadow_keep_the_report_byte_identical(tmp_path, monkeypatch):
    """No table / an all-shadow table: the signed reports equal the ones
    without integrity (shadow only records and logs)."""
    base, _b, _e, none = _integ_run(tmp_path / "base", monkeypatch, None)
    assert none is None and base[1]["crowned"] is not None
    t = {"coverage_mode": "shadow", "exposure_mode": "shadow", "lofo_mode": "shadow",
         "advantage_mode": "shadow"}
    reps, _st, e, rec = _integ_run(tmp_path / "sh", monkeypatch, t)
    assert rec["candidates"][e["alice"]["digest"]]["action"] == "pass"
    for a, b in zip(base, reps, strict=True):
        assert json.dumps(_unsigned(a), sort_keys=True) == json.dumps(_unsigned(b),
                                                                      sort_keys=True)


def test_u_integrity_dispositions_replay_identically(tmp_path, monkeypatch):
    """The same inputs (config, signed rows, block hash, the recorded draw)
    give the same signed report and the same integrity record on a replay,
    for a block, an inconclusive and a confirmation."""
    for name, t, kw in (
            ("block", {"advantage_mode": "enforce", "max_source_edge_share": 0.0,
                       "max_cluster_edge_share": 0.0, "advantage_action": "block"}, {}),
            ("inc", {**LOWD, "coverage_mode": "enforce", "min_clusters": 10_000}, {}),
            ("conf", {**LOWD, "lofo_mode": "enforce", "lofo_max_drop_frac": 0.05,
                      "lofo_drop_action": "confirm", "confirm_mode": "enforce",
                      "confirm_k": 3}, {"confirm": True, "hidden_level": CARRIED,
                                        "keep_total": KEEP_CONF})):
        a = _integ_run(tmp_path / f"{name}-1", monkeypatch, t, **kw)
        b = _integ_run(tmp_path / f"{name}-2", monkeypatch, t, **kw)
        for ra, rb in zip(a[0], b[0], strict=True):
            assert json.dumps(_unsigned(ra), sort_keys=True) == \
                json.dumps(_unsigned(rb), sort_keys=True), name
        drop = ("seconds",)

        def clean(o, drop=drop):
            if isinstance(o, dict):
                return {k: clean(v) for k, v in o.items() if k not in drop}
            if isinstance(o, list):
                return [clean(v) for v in o]
            return o

        assert clean(a[3]) == clean(b[3]), name



# ── owner 2027-01-01 (#1175 follow-up): the confirmation is ADDITIONAL ─────


def _verdict_side(rep) -> str:
    """The signed verdict evidence of a report: its public rows, verdicts
    (their statistic: the disposition ``outcome`` left out) and the disguise
    extension (the copy counts and real scores)."""
    verdicts = [{k: v for k, v in x.items() if k != "outcome"} for x in rep["verdicts"]]
    return json.dumps(_unsigned({"public": rep["public"], "verdicts": verdicts,
                                 "disguise": rep["extensions"].get("disguise")}),
                      sort_keys=True)


def test_u_confirm_on_keeps_the_verdict_s_copies_parents_groups_and_statistic_identical(
        tmp_path, monkeypatch):
    """The confirmation in SHADOW beside LOFO / coverage / exposure /
    advantage in shadow (LOFO would confirm): the signed reports are byte for
    byte the ones with no integrity table and no confirmation seed (the
    verdict's copies, parents, groups, rows and LCB); the confirmation ran on
    the draw's spare windows, sharing no window and no series with the
    verdict's parents; the verdict's coverage record is identical."""
    base, _b, e, none = _integ_run(tmp_path / "base", monkeypatch, None, hidden_level=CARRIED,
                                   keep_total=KEEP_CONF)
    assert none is None and base[1]["crowned"] is not None
    t = {**LOWD, "coverage_mode": "shadow", "exposure_mode": "shadow",
         "max_source_copy_share": 1.0, "max_cluster_copy_share": 1.0, "lofo_mode": "shadow",
         "lofo_max_drop_frac": 0.05, "advantage_mode": "shadow", "confirm_mode": "shadow",
         "confirm_k": 3}
    reps, _st, e, rec = _integ_run(tmp_path / "on", monkeypatch, t, confirm=True,
                                   hidden_level=CARRIED, keep_total=KEEP_CONF)
    off, _s, _e, rec_off = _integ_run(tmp_path / "off", monkeypatch,
                                      {k: v for k, v in t.items()
                                       if not k.startswith("confirm_")
                                       or k in ("confirm_min_per_group", "confirm_min_groups")},
                                      hidden_level=CARRIED, keep_total=KEEP_CONF)
    for a, b, c in zip(base, reps, off, strict=True):
        assert json.dumps(_unsigned(a), sort_keys=True) == json.dumps(_unsigned(b),
                                                                      sort_keys=True)
        assert json.dumps(_unsigned(c), sort_keys=True) == json.dumps(_unsigned(b),
                                                                      sort_keys=True)
    dg = e["alice"]["digest"]
    c = rec["candidates"][dg]
    assert c["would"] == "pass" and c["confirm"]["status"] == "passed", c
    assert c["confirm"]["parents"] > 0 and c["confirm"]["groups"] >= 1
    assert c["confirm"]["verdict_overlap"] == 0 and c["confirm"]["series_overlap"] == 0
    # the verdict's coverage (its copies, parents, clusters per group) and
    # LOFO are the confirmation-off run's
    m_on, m_off = c["measures"], rec_off["candidates"][dg]["measures"]

    def timeless(o):
        return {k: v for k, v in (o or {}).items() if k != "seconds"}

    assert m_on["coverage"] == m_off["coverage"]
    assert timeless(m_on["lofo"]) == timeless(m_off["lofo"])
    _no_integrity_in(reps)


@pytest.mark.parametrize("release", SATELLITE_RELEASES)
def test_u_confirm_unavailable_never_shrinks_the_verdict_on_every_satellite(
        tmp_path, monkeypatch, release):
    """No spare window (the whole draw kept): the confirmation cannot run.
    The crown that needed it takes confirm_unavailable_action (a signed
    bench_hold, the entry re-queued); the verdict's rows, copies and LCB are
    byte for byte the no-integrity run's; no burn on any satellite."""
    base = _integ_run(tmp_path / "base", monkeypatch, None, hidden_level=CARRIED)[0]
    t = {**LOWD, "lofo_mode": "enforce", "lofo_max_drop_frac": 0.05,
         "lofo_drop_action": "confirm", "confirm_mode": "enforce", "confirm_k": 3}
    reps, st, e, rec = _integ_run(tmp_path, monkeypatch, t, confirm=True, hidden_level=CARRIED)
    dg = e["alice"]["digest"]
    c = rec["candidates"][dg]
    assert c["confirm"]["status"] == "unavailable" and c["action"] == "inconclusive", c
    assert "no spare public window" in c["confirm"]["why"]
    assert _gate_of(reps[1], dg)["outcome"] == "bench_hold" and reps[1]["crowned"] is None
    assert st["entries"][dg]["status"] == "pending"
    for a, b in zip(base, reps, strict=True):
        assert _verdict_side(a) == _verdict_side(b)
    _no_integrity_in(reps)
    _check_signed(tmp_path, monkeypatch, reps, _pub_want(), release)


@pytest.mark.parametrize("release", SATELLITE_RELEASES)
def test_u_the_real_data_guard_enforced_in_lane_d_is_a_gate_regression(tmp_path, monkeypatch,
                                                                      release):
    """Owner 2027-01-01: the #1166 real-data guard ENFORCED in lane D
    ([lane_d.integrity] real_guard_mode, disguise_real_guard = "shadow"
    computes it): alice is better on the copies than on their raw parents
    (a disguise gamer): the guard's would-be block is a BLOCK through the
    gate (a signed gate_regression); every released satellite checker
    re-derives it with no burn."""
    from cascade.shared import disguise_real_guard as RG

    monkeypatch.setattr(RG, "REAL_GUARD_MIN_CLUSTERS", 2)
    t = {"real_guard_mode": "enforce"}
    reps, st, e, rec = _integ_run(tmp_path, monkeypatch, t, raw_ref=1.3,
                                  disguise_real_guard="shadow")
    dg = e["alice"]["digest"]
    c = rec["candidates"][dg]
    assert c["checks"]["real_guard"]["status"] == "fail", c
    assert c["applied"] == "block: gate_regression"
    assert _gate_of(reps[1], dg)["outcome"] == "gate_regression" and reps[1]["crowned"] is None
    _no_integrity_in(reps)
    _check_signed(tmp_path, monkeypatch, reps, _pub_want(), release)


# ── owner 2027-01-01 (leak fix): no hidden label enters a signed / published field ──

_LABEL = re.compile(r"h\d+\.\d+")


def _label_paths(obj, path="") -> set[str]:
    """Every JSON path (list indices as ``[]``) whose key or string value
    carries a hidden group label."""
    out: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}.{k}"
            if _LABEL.search(str(k)):
                out.add(f"{p}#key")
            out |= _label_paths(v, p)
    elif isinstance(obj, list):
        for v in obj:
            out |= _label_paths(v, f"{path}[]")
    elif isinstance(obj, str) and _LABEL.search(obj):
        out.add(path)
    return out


def _status_doc(st, rep):
    from dataclasses import replace

    from cascade.shared.config import load_chain_config
    from cascade.validator.lane_d_status import build_lane_d_status

    root = Path(__file__).resolve().parents[3]
    full = load_chain_config(root / "chain.toml")
    cfg = band_cfg(**{**PUB, **DIS, "disguise_public_k": 1, "disguise_hidden_k": 6},
                   disguise_mode="enforce")
    full = replace(full, lane_d=replace(cfg, from_block=1, until_block=0))
    return build_lane_d_status(full, state=st, report=rep, block=int(rep["boundary"]))


@pytest.mark.parametrize("case", ("block", "inconclusive", "failed_confirmation"))
def test_u_integrity_actions_write_no_hidden_label_into_signed_or_published_fields(
        tmp_path, monkeypatch, case):
    """An ENFORCED integrity action (block, inconclusive re-queue, a failed
    confirmation) whose unsigned record names hidden groups: the signed
    report gains no hidden label anywhere (its only label carriers are the
    disguise's own, the public rows and ``extensions.disguise``, exactly as
    with no integrity table); the disposition fields (gate, entries,
    skipped, verdicts, crowned) and the published ``status/lane_d.json``
    carry none."""
    t, kw = {
        "block": ({"advantage_mode": "enforce", "max_source_edge_share": 0.0,
                   "max_cluster_edge_share": 0.0, "advantage_action": "block"}, {}),
        "inconclusive": ({**LOWD, "coverage_mode": "enforce", "min_clusters": 10_000}, {}),
        "failed_confirmation": (
            {**LOWD, "lofo_mode": "enforce", "lofo_max_drop_frac": 0.05,
             "lofo_drop_action": "confirm", "confirm_mode": "enforce", "confirm_k": 3},
            {"confirm": True, "live_alice": 0.9, "keep_total": KEEP_CONF,
             "hidden_level": {"alice": {"h0.0": 0.05, **{f"h0.{j}": 0.7 for j in range(1, 6)},
                                        **{f"h1.{j}": 1.6 for j in range(3)}}}})}[case]
    reps, st, e, rec = _integ_run(tmp_path, monkeypatch, t, **kw)
    dg = e["alice"]["digest"]
    c = rec["candidates"][dg]
    assert c["action"] in ("block", "inconclusive") and reps[1]["crowned"] is None, c
    if case != "block":
        # the unsigned box-side record keeps the detail (hidden groups named)
        assert _LABEL.search(json.dumps(c["reasons"])), c["reasons"]
    base = _integ_run(tmp_path / "base", monkeypatch, None,
                      **{k: v for k, v in kw.items() if k != "confirm"})[0]
    carriers = set().union(*(_label_paths(_unsigned(b)) for b in base))
    for rep in reps:
        got = _label_paths(_unsigned(rep))
        assert got <= carriers, sorted(got - carriers)
        assert all(p.startswith((".public", ".extensions.disguise")) for p in got), sorted(got)
        for k in ("gate", "entries", "skipped", "verdicts", "crowned", "king_after"):
            assert not _label_paths(rep.get(k)), (k, rep.get(k))
    _no_integrity_in(reps)
    doc = _status_doc(st, reps[1])
    assert doc is not None and not _label_paths(doc), sorted(_label_paths(doc))
    assert "integrity" not in json.dumps(doc)
