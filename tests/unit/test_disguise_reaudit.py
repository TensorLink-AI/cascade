"""Re-audit of #1159 (2026-12-29, owner "fix audit issues"): the bars-only
floor (N1), the retro's stuck paths and attempt cap (N2), the pinned,
resumable retro (N3), no genesis never burns KING_D (N4), holds instead of
refusals and k strictly (N5), lane B exits by rule and chunked reference
calls (N6), the LOW items (N7). Torch-free; synthetic data."""

from __future__ import annotations

import json
import logging

import numpy as np
import pytest

from cascade.eval.bootstrap import clamped_log_ratios
from cascade.shared import disguise as D
from cascade.validator import lane_d_disguise as LD

from .test_disguise_duel_rule import HASH, _cfg, _dis, _pub

H, A, B, K = "h" * 64, "a" * 64, "b" * 64, "k" * 64


# ── N1: the floor's scale is the bars' ──────────────────────────────────────


def test_a_third_model_never_moves_the_pairs_verdict():
    """A 10^4x-worse third entrant (finite, huge) leaves the bar's and the
    challenger's signed rows, so their verdict, bit for bit unchanged."""
    from cascade.validator.lane_d import _public_arrays

    pub = _pub()
    base = LD.disguised_pub(pub, _dis(pub, {"k": 1.0, "e": 0.9}), cfg=_cfg(),
                            block_hash=HASH, digests=["e", "k"], bars=("k",))
    grief = LD.disguised_pub(pub, _dis(pub, {"k": 1.0, "e": 0.9, "g": 1e4}), cfg=_cfg(),
                             block_hash=HASH, digests=["e", "g", "k"], bars=("k",))
    for dg in ("e", "k"):
        a, b = _public_arrays(base, dg), _public_arrays(grief, dg)
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    x0 = clamped_log_ratios(*_public_arrays(base, "k"), *_public_arrays(base, "e"), floor=0.5)
    x1 = clamped_log_ratios(*_public_arrays(grief, "k"), *_public_arrays(grief, "e"),
                            floor=0.5)
    assert np.array_equal(x0, x1) and float(np.mean(x0)) > 0.05
    # our audit re-derives the same encoding from the bars recorded in the extension
    ext = LD.extension_record(grief, _cfg())
    assert ext["real"]["bars"] == ["k"]
    rows = [{"digest": dg, "window_id": r["window_id"], "crps": r["crps"], "mase": r["mase"]}
            for dg, per in grief["scores"].items() for rs in per.values() for r in rs]
    assert LD.decode_problems({"public": {"rows": rows}, "extensions": {"disguise": ext}}) == []
    # the duel statistic uses the bar alone (lane B and the retro too)
    bar = (np.full(5, 1.0), np.full(5, 1.0))
    mem = (np.full(5, 0.9), np.full(5, 0.9))
    ref = (np.full(5, 1e-6), np.full(5, 1e-6))
    assert np.array_equal(D.timestral_x(bar, mem, ref),
                          D.timestral_x(bar, mem, ref, D.score_of(*bar)))


# ── N2 / N4: every stuck path is alerted; the cap fails only an absent king ──


def _write_chain(tmp_path, crowns, genesis):
    state = tmp_path / "lane_d_state.json"
    d = LD.record_dir(state)
    d.mkdir(parents=True, exist_ok=True)
    (d / "crowns.json").write_text(json.dumps(
        {"schema": LD.CROWNS_SCHEMA, "through": 10 ** 9, "genesis": genesis,
         "unreadable": [], "crowns": crowns}))
    (tmp_path / "lane_d_state_reports").mkdir(exist_ok=True)
    return state


def _crown(ch, op, block):
    rng = np.random.default_rng(block)
    bar = rng.uniform(1.0, 2.0, 120)
    return {"challenger": ch, "opponent": op, "opponent_house": op == H, "hotkey": "hk",
            "reveal_ts": 1, "block": block, "duel": block, "margin": 0.03,
            "signed_lcb": 0.05, "w0": 0.5, "window_ids": [f"w{i}" for i in range(120)],
            "clusters": [f"c{i % 12}" for i in range(120)],
            "bar": [bar.tolist()] * 2, "chal": [(bar * 0.8).tolist()] * 2}


def _retro_in(pub, levels, *, drop=(), complete=True):
    cfg = _cfg(disguise_hidden_k=0)
    dis = _dis(pub, levels, labels=(), hidden={})
    dis["replies"] = {d: v for d, v in dis["replies"].items() if d not in drop}
    return cfg, {"disguise_retro": {"spec": {}, "replies": dis["replies"], "errors": {},
                                    "codes": {}, "complete": complete, "pending": [],
                                    "absent": {}, "pin": {"boundary": 7,
                                                          "block_hash": HASH}}}


def _state(king=B):
    return {"king": {"digest": king, "house": False, "hotkey": "hk", "reveal_ts": 1},
            "prior_kings": [], "entries": {}, "house": {"digest": H}}


def test_every_stuck_retro_path_is_alerted_and_never_fails_a_crown(tmp_path, caplog):
    caplog.set_level(logging.ERROR, logger="cascade.validator.lane_d_disguise")
    pub = _pub(30)
    state_path = _write_chain(tmp_path, [_crown(A, H, 1), _crown(B, A, 2)], H)
    cfg, ps = _retro_in(pub, {H: 1.0, A: 0.9, B: 0.8})
    st = _state()
    LD.begin(st, cfg, 9)

    def run(ps_, king=B, state=st):
        return LD.run_retro(cfg=cfg, state=state, mode="enforce", boundary=9,
                            public_scores=ps_, king_d=king, state_path=state_path)

    def alerted(cause):
        return any("lane_d_disguise_retro_stuck" in r.getMessage() and cause in
                   r.getMessage() for r in caplog.records)

    # nothing asked / a pin error
    assert run({})["cause"] == "no retro scores asked" and alerted("no retro scores")
    assert run({"disguise_retro": {"error": "no hidden draw (x)"}})["cause"] == "pin"
    # KING_D off the chain (N4 family)
    out = run(ps, king="z" * 64)
    assert out["state"] == D.INCOMPLETE and out["cause"] == "chain" and alerted("not in")
    # a frozen-registry change (the hidden draw case)
    cfg_h = _cfg()
    st_h = _state()
    LD.begin(st_h, cfg_h, 9)
    LD.freeze_problem(st_h, cfg_h, {"hidden": {"registry_sha256": "a" * 64}})
    got = LD.run_retro(cfg=cfg_h, state=st_h, mode="enforce", boundary=9,
                       public_scores={"disguise_retro": {"spec": {"hidden": {
                           "registry_sha256": "b" * 64}}, "replies": {}}},
                       king_d=B, state_path=state_path)
    assert got["cause"] == "registry" and alerted("registry")
    # scoring in progress: not stuck, never a try
    ps2 = _retro_in(pub, {H: 1.0, A: 0.9, B: 0.8}, drop=(A,), complete=False)[1]
    ps2["disguise_retro"]["pending"] = [A]                 # not reached yet, no failure
    out = run(ps2)
    assert out["cause"] == "progress"
    # infra never counted a king's try
    assert not (LD.record(st).get("counters") or {}).get("king_tries")


def test_an_unscorable_chain_king_keeps_its_original_verdict_past_the_cap(tmp_path, caplog):
    """Coordinator policy 2026-12-29: a king that is absent or that the eval
    host keeps failing to score (not its own fault) counts a try per step;
    past the cap the retro COMPLETES with that crown's ORIGINAL verdict and a
    CRIT alert; it never fails the crown, never stalls."""
    caplog.set_level(logging.ERROR, logger="cascade.validator.lane_d_disguise")
    pub = _pub(30)
    state_path = _write_chain(tmp_path, [_crown(A, H, 1), _crown(B, A, 2)], H)
    cfg = _cfg(disguise_hidden_k=0, disguise_retro_max_attempts=3, bootstrap_B=200)
    for case in ("absent", "host_fails"):
        _cfg_, ps = _retro_in(pub, {H: 1.0, A: 0.9, B: 0.8}, drop=(A,),
                              complete=case == "absent")
        if case == "absent":
            ps["disguise_retro"]["absent"] = {A: "no armed context <= its 2048"}
        else:
            ps["disguise_retro"].update(pending=[A], errors={A: "checkpoint_unavailable: x"})
        st = _state()
        LD.begin(st, cfg, 9)
        for n in (1, 2):
            out = LD.run_retro(cfg=cfg, state=st, mode="enforce", boundary=9,
                               public_scores=ps, king_d=B, state_path=state_path)
            assert out["state"] == D.INCOMPLETE and out["cause"] == "unscored", case
            assert LD.record(st)["counters"]["king_tries"] == {A: n}
        out = LD.run_retro(cfg=cfg, state=st, mode="enforce", boundary=9, public_scores=ps,
                           king_d=B, state_path=state_path)
        assert out["state"] == D.COMPLETE and A not in out["failed"], case
        assert out["kept_unscorable"] == [A]
        step = next(x for x in out["steps"] if x["challenger"] == A)
        assert step["wins"] is True and step["kept"]
        assert any("cause=cap" in r.getMessage() for r in caplog.records)


def test_a_house_king_with_no_crown_store_completes_at_once(tmp_path):
    state_path = _write_chain(tmp_path, [], None)
    st = _state(king=H)
    st["king"]["house"] = True
    out = LD.run_retro(cfg=_cfg(), state=st, mode="enforce", boundary=9, public_scores={},
                       king_d=H, state_path=state_path)
    assert out["state"] == D.COMPLETE and out["failed"] == [] and out["steps"] == []


def test_infra_repins_after_two_and_completes_with_the_status_quo_past_the_cap(tmp_path):
    state_path = _write_chain(tmp_path, [_crown(A, H, 1), _crown(B, A, 2)], H)
    cfg = _cfg(disguise_hidden_k=0, disguise_retro_max_attempts=3)
    st = _state()
    LD.begin(st, cfg, 9)
    pin = LD.record_dir(state_path) / "retro_pin.json"
    pin.write_text("{}")
    outs = []
    for _ in range(3):
        outs.append(LD.run_retro(cfg=cfg, state=st, mode="enforce", boundary=9,
                                 public_scores={"disguise_retro": {"error": "no hidden draw"}},
                                 king_d=B, state_path=state_path))
        if len(outs) == 1:
            assert pin.exists()                       # one failure: kept
    assert not pin.exists()                           # two in a row: re-pinned
    assert [o["state"] for o in outs] == [D.INCOMPLETE, D.INCOMPLETE, D.COMPLETE]
    sq = outs[-1]
    assert sq["survivor"] == B and sq["failed"] == [] and sq["status_quo"]
    # applied, nothing moves and nothing burns
    LD.evaluate(st, outcome=sq, boundary=9)
    assert LD.apply(st, boundary=9, crowned=False, reward_prior_kings=2) is None
    assert LD.burned(st) == {} and st["king"]["digest"] == B


def test_a_chain_king_with_no_armed_context_is_recorded_absent(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from cascade.validator.lane_d_inputs import LaneDInputsSource

    monkeypatch.setattr(LD, "crown_index", lambda _p: {"genesis": H, "crowns": [
        {"challenger": A, "opponent": H}]})
    monkeypatch.setattr(LD, "retro_runs", lambda *a, **k: True)
    src = LaneDInputsSource.__new__(LaneDInputsSource)
    src.cfg = SimpleNamespace(lane_d=_cfg())
    src.state_path = str(tmp_path / "lane_d_state.json")
    state = {"boundary": 100, "house": {"digest": H},
             "entries": {A: {"context": 2048}}}
    models, absent, _tries = src._retro_models(state, {"digest": H}, [4096], 101)
    assert H in models and A not in models and "no armed context" in absent[A]


def test_no_house_genesis_or_no_chain_for_a_miner_king_never_burns_kd():
    """Re-audit N4: a pruned / rebuilt report store must never "complete"
    by burning KING_D."""
    assert "no house genesis" in LD.replay_problem({"crowns": [{"challenger": A}],
                                                    "genesis": None}, A)
    assert "no crown chain" in LD.replay_problem({"crowns": [], "genesis": None}, K)
    assert LD.replay_problem({"crowns": [], "genesis": None}, H, king_house=True) is None


# ── N3: the retro is pinned and resumable ───────────────────────────────────


class _Host:
    def __init__(self, parents, levels, clock):
        self.parents, self.levels, self.clock = parents, levels, clock
        self.calls = []
        self.lose_cut = False

    def aug_scores(self, dg, **kw):
        self.calls.append((dg, tuple(kw["aug"]["score_groups"]), kw["block_hash"]))
        self.clock[0] += 50.0
        if self.lose_cut:
            return {"ok": False, "code": "aug_failed", "detail": "RuntimeError: aug_no_cut"}
        rows = [{"window_id": LD.copy_id(p, g), "parent": p, "source": "rmisc",
                 "family": "f", "aug_family": g, "crps": self.levels[dg],
                 "mase": self.levels[dg]}
                for p in self.parents for g in kw["aug"]["score_groups"]]
        return {"ok": True, "rows": rows, "windows": len(rows)}


def test_the_retro_scores_in_time_boxed_chunks_from_a_pinned_copy_set(tmp_path,
                                                                     monkeypatch):
    import time as _time
    from types import SimpleNamespace

    from cascade.validator.lane_d_inputs import LaneDInputsSource

    clock = [0.0]
    monkeypatch.setattr(_time, "monotonic", lambda: clock[0])
    cfg = _cfg(disguise_hidden_k=0, disguise_retro_chunk_groups=1,
               disguise_retro_step_seconds=60)
    ref = LD.floor_digest(cfg)
    host = _Host([f"p{i}" for i in range(4)], {H: 1.0, A: 0.9, ref: 1.0}, clock)
    src = LaneDInputsSource.__new__(LaneDInputsSource)
    src.cfg = SimpleNamespace(lane_d=cfg)
    src.state_path = str(tmp_path / "lane_d_state.json")
    src._eval_host = host
    kw = dict(draws=[{"source": "rmisc"}], keep=None, cap=4, horizon=64, armed=[4096])
    seen = []
    for step, bh in enumerate(("0x" + "11" * 32, "0x" + "22" * 32, "0x" + "33" * 32,
                               "0x" + "44" * 32, "0x" + "55" * 32, "0x" + "66" * 32)):
        rec = src._retro_half(({H: 4096, A: 4096}, {}), boundary=100 + step, block_hash=bh,
                              **kw)
        seen.append(len(host.calls))
        if rec["complete"]:
            break
    # 3 models x 2 groups = 6 calls, ONE per step (the 60 s budget), all on the
    # FIRST step's pinned block hash, never a call twice
    assert rec["complete"] and seen == [1, 2, 3, 4, 5, 6]
    assert {c[2] for c in host.calls} == {"0x" + "11" * 32}
    assert len(set(host.calls)) == 6
    assert rec["pin"] == {"boundary": 100, "block_hash": "0x" + "11" * 32}
    assert all(len(r["rows"]) == 8 for r in rec["replies"].values())
    # a lost pinned cut re-pins on fresh copies (never mixes two copy sets)
    LD.clear_retro_pin(src.state_path)
    host.calls.clear()
    host.lose_cut = True
    src._retro_half(({H: 4096}, {}), boundary=200, block_hash="0x" + "77" * 32, **kw)
    assert not (LD.record_dir(src.state_path) / "retro_pin.json").exists()


def test_the_retro_cache_key_carries_the_code_version(monkeypatch):
    pin = {"boundary": 1, "block_hash": HASH, "spec": {"a": 1}}
    k1 = LD.retro_cache_key(pin, "d", 4096, ["tsmix"])
    monkeypatch.setattr(LD, "_CODE_VERSION", ["other"])
    assert LD.retro_cache_key(pin, "d", 4096, ["tsmix"]) != k1


# ── N5: holds, k strictly, nothing scored without the hidden draw ────────────


def test_an_enforce_settlement_holds_when_the_rule_cannot_be_signed():
    from cascade.shared.config.lane_d import parse_lane_d

    flat = {"public_weight": 0.5, "d_margin": 0.03, "d_margin_start": 0.03,
            "disguise_mode": "enforce"}
    ok = parse_lane_d({**flat, "disguise_hidden_k": 0})
    assert LD.hold_problem(ok, 5, {"spec": {}}) is None
    assert "crown bar" in LD.hold_problem(parse_lane_d({**flat, "d_margin": 0.01,
                                                        "disguise_hidden_k": 0}), 5, {})
    need = parse_lane_d(flat)                                  # hidden_k > 0
    assert "no hidden draw" in LD.hold_problem(need, 5, {"spec": {"hidden": None},
                                                         "skipped": "salt_unavailable"})
    assert LD.hold_problem(parse_lane_d({**flat, "disguise_mode": "shadow"}), 5, {}) is None


def test_the_signed_extension_carries_no_hidden_count():
    pub = _pub()
    dp = LD.disguised_pub(pub, _dis(pub, {"k": 1.0, "e": 0.9}), cfg=_cfg(), block_hash=HASH,
                          digests=["e", "k"], bars=("k",))
    ext = LD.extension_record(dp, _cfg())
    assert "hidden_k" not in ext["rule"] and "hidden_k" not in json.dumps(ext["rule"])


# ── N6: lane B exits by rule; the reference goes in chunks ──────────────────


def test_lane_b_past_the_cap_the_status_quo_stands():
    """Re-audit 2 (M4): an undecidable survivor (our missing record) or a
    retro that infrastructure keeps stopping completes with the STATUS QUO:
    nothing fails, nothing reopens."""
    from cascade.laneb_arch import disguise as DR
    from cascade.shared.lane_b import LaneBState

    st = LaneBState()
    DR.begin(st, settlement=900, genesis="r" * 64)
    with pytest.raises(ValueError):
        DR.decide(st, settlement=900, outcome={"survivor": "x" * 64, "failed": [],
                                              "passed": ["x" * 64], "steps": []})
    rec = DR.decide(st, settlement=900, outcome={"survivor": "x" * 64, "failed": ["y" * 64],
                                                "passed": ["x" * 64], "steps": []},
                    status_quo=True)
    assert rec["state"] == DR.DECIDED and rec["failed"] == [] and rec["reinstate"] == ""
    assert rec["survivor"] == "r" * 64                 # a vacant slot stays vacant


def test_lane_b_a_kept_king_keeps_its_crown_in_the_walk():
    from cascade.laneb_arch import disguise as DR

    from .test_laneb_arch_disguise import RCFG, TERMS, _chain, _copies, _fc, _forecasts

    st, A_, B_, C_ = _chain()
    wins = _copies()
    fc = _forecasts(wins, A_, B_, C_)
    fc.pop(B_)                                         # B (the memoriser) not scorable
    out = DR.replay(st, cfg=RCFG, terms=TERMS, genesis="f" * 64, windows=wins, forecasts=fc,
                    base_q=_fc(wins, 0.5, 9), horizon=16, seed="t", ref_q=_fc(wins, 0.5, 19),
                    keep={B_})
    assert out["state"] == D.COMPLETE and B_ in out["passed"] and B_ not in out["failed"]


def test_lane_b_reference_calls_go_in_chunks(monkeypatch):
    from types import SimpleNamespace

    from cascade.laneb_arch import dispatch as Dp

    hw = Dp.HostWindows.__new__(Dp.HostWindows)
    sizes = []

    def chunk(wins, horizon, reference="timestral-209m"):
        sizes.append(len(wins))
        return [np.full((2, 9), i) for i in range(len(wins))]

    monkeypatch.setattr(hw, "_reference_chunk", chunk)
    wins = [SimpleNamespace() for _ in range(2500)]
    q = hw.reference(wins, 16)
    assert sizes == [Dp.REFERENCE_CHUNK, Dp.REFERENCE_CHUNK, 500] and len(q) == 2500
    assert float(q[1001][0, 0]) == 1.0 and len(q[2:5]) == 3


# ── N7 ──────────────────────────────────────────────────────────────────────


def test_the_chained_variance_clusters_windows_by_source():
    rng = np.random.default_rng(0)
    shift = np.repeat(rng.normal(0, 1, 10), 20)              # a shared shift per source
    x = shift + rng.normal(0, 0.1, 200)
    cl = np.repeat([f"s{i}" for i in range(10)], 20)
    iid = float(np.var(x, ddof=1) / x.size)
    assert D.cluster_var_of_mean(x, cl) > 5 * iid
    assert D.cluster_var_of_mean(x, [f"w{i}" for i in range(200)]) == pytest.approx(
        iid * (199 / 200), rel=1e-9)


def test_lane_b_counts_a_kings_own_retro_failures_per_king(tmp_path):
    """Re-audit N2/N6: a king-specific failure (a rule refusal) adds a try for
    THAT king (enforce: in the run record; shadow: beside the state); past
    the cap the dispatcher fails that crown by rule. Infrastructure is never
    counted (the vault, the pod, the reference)."""
    from cascade.laneb_arch import disguise as DR

    from .test_laneb_arch_disguise import REF, _disp

    v, d, (A_, B_, _C) = _disp(tmp_path / "e", "enforce")
    DR.begin(v.state, settlement=900, genesis=REF)
    assert [d._retro_king_try(A_, "artifact_refused:static_guard") for _ in range(3)] == [
        1, 2, 3]
    assert d._retro_king_try(B_, "x") == 1
    rec = DR.run_record(v.state)
    assert rec["king_tries"] == {A_: 3, B_: 1} and "static_guard" in rec["king_why"][A_]
    _v, ds, (A2, _b, _c) = _disp(tmp_path / "s", "shadow")
    assert ds._retro_king_try(A2, "x") == 1 and ds._retro_king_try(A2, "x") == 2


# ── re-audit 3 ──────────────────────────────────────────────────────────────


def test_a_slow_failing_king_never_starves_the_others_and_the_retro_completes(
        tmp_path, monkeypatch):
    """H1-r: the reference first, a failing king LAST and at most to the cap;
    a transport timeout (one call ~ the whole step budget) counts a try; the
    retro completes with that king's original verdict."""
    import time as _time
    from types import SimpleNamespace

    from cascade.validator.lane_d_inputs import LaneDInputsSource

    clock = [0.0]
    monkeypatch.setattr(_time, "monotonic", lambda: clock[0])

    class Host:
        def __init__(self):
            self.asked = []

        def aug_scores(self, dg, **kw):
            self.asked.append(dg)
            if dg == A:
                clock[0] += 3570
                return {"ok": False, "code": "transport", "detail": "timeout"}
            clock[0] += 30
            rows = [{"window_id": LD.copy_id(p, g), "parent": p, "source": "rmisc",
                     "family": "f", "aug_family": g, "crps": 1.0, "mase": 1.0}
                    for p in [f"p{i}" for i in range(8)] for g in kw["aug"]["score_groups"]]
            return {"ok": True, "rows": rows, "windows": len(rows)}

    sp = _write_chain(tmp_path, [_crown(A, H, 1), _crown(B, A, 2)], H)
    cfg = _cfg(disguise_hidden_k=0, disguise_retro_max_attempts=3,
               disguise_retro_step_seconds=3600, bootstrap_B=200)
    src = LaneDInputsSource.__new__(LaneDInputsSource)
    src.cfg = SimpleNamespace(lane_d=cfg)
    src.state_path = str(sp)
    src._eval_host = Host()
    st = _state()
    LD.begin(st, cfg, 9)
    for step in range(6):
        tries = LD.retro_tries(st, cfg, sp)
        rec = src._retro_half(({H: 4096, A: 4096, B: 4096}, {}, tries), boundary=100 + step,
                              block_hash="0x" + f"{step:02x}" * 32, draws=[{"source": "rmisc"}],
                              keep=None, cap=4, horizon=64, armed=[4096])
        out = LD.run_retro(cfg=cfg, state=st, mode="enforce", boundary=100 + step,
                           public_scores={"disguise_retro": rec}, king_d=B, state_path=sp)
        assert max((LD.record(st).get("counters") or {}).get("king_tries", {0: 0}).values()) <= 3
        if out["state"] == D.COMPLETE:
            break
    assert out["state"] == D.COMPLETE and out["kept_unscorable"] == [A]
    assert src._eval_host.asked.count(A) == 3                  # never asked past the cap
    assert src._eval_host.asked[0] == LD.floor_digest(cfg)     # the reference first


def test_an_ingest_refusal_under_todays_contract_is_not_a_kings_own_fault():
    from cascade.validator.lane_d_inputs import RETRO_OWN_FAULT_CODES

    assert "checkpoint_refused" not in RETRO_OWN_FAULT_CODES
    assert "forecast_malformed" in RETRO_OWN_FAULT_CODES


def test_lane_b_retro_kings_get_their_own_deadline_inside_the_pods_bound():
    """H-A: a king's total wall is its own (retro_deadline, its fault); the box
    bound is above every king's deadline plus the reference, so a box-side
    timeout can only be a dead pod."""
    from types import SimpleNamespace

    from cascade.laneb_arch import disguise as DR
    from cascade.laneb_arch import pod_job as PJ
    from cascade.laneb_arch.sandbox import EntryFault

    cfg = SimpleNamespace(job_timeout_seconds=5400, live_windows=2000)
    # re-audit 4 (L-1): 1.5x the crown job's allowance
    assert DR.king_deadline_s(cfg, 3000) == 1.5 * 5400.0
    assert DR.king_deadline_s(cfg, 14000) == pytest.approx(1.5 * 5400 * 2.0)
    assert DR.retro_pod_timeout_s(cfg, 14000, 5) > 5 * DR.king_deadline_s(cfg, 14000) + 5400
    import time as _time

    with pytest.raises(EntryFault) as e:
        PJ._left(_time.monotonic() - 1.0, 100.0)
    assert e.value.code == "retro_deadline"
    assert PJ._left(None, 7.0) == 7.0
    assert PJ._left(_time.monotonic() + 3.0, 100.0) <= 3.0


def test_lane_b_retro_exceptions_count_infra_tries_and_end_in_the_status_quo():
    """H-C: an exception out of the lane B retro is an infra try; past the
    cap the retro completes with the status quo (challengers un-held)."""
    from types import SimpleNamespace

    from cascade.laneb_arch import disguise as DR
    from cascade.laneb_arch.dispatch import _retro_infra
    from cascade.shared.lane_b import LaneBState

    st = LaneBState()
    DR.begin(st, settlement=900, genesis="r" * 64)
    cfg = SimpleNamespace(disguise_retro_max_attempts=3)
    for _ in range(2):
        _retro_infra(st, 900, "DispatchError: eval host windows: rc=124", cfg)
        assert DR.run_record(st)["state"] == DR.TESTING
    _retro_infra(st, 900, "DispatchError: eval host windows: rc=124", cfg)
    rec = DR.run_record(st)
    assert rec["state"] == DR.DECIDED and rec["failed"] == [] and rec["infra_tries"] == 3


def test_lane_b_waits_out_a_whole_lane_d_step_from_its_config():
    from cascade.laneb_arch import dispatch as Dp

    assert Dp.lane_d_wait_s(3600) == 2 * 3600 + 3600 + 600
    hw = Dp.HostWindows.__new__(Dp.HostWindows)
    hw.lane_d_step_s = 3600.0
    assert hw._wait() == 11400
