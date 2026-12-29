"""Re-audit 4 of #1159 (2026-12-29): the GLOBAL BACKSTOP (a retro is decided
within ``disguise_retro_max_boundaries`` settlements of its first, whatever
the counters say), N1 (a king is skipped on ``king_tries`` only; a mode
change starts a fresh run), N2 (every ``_confirm`` call and boot inside a
retro king's deadline), N3 (re-pins counted, capped), L-1 (1.5x deadline),
L-2 (the lane B retro pod off the dispatcher thread). Torch-free;
synthetic data."""

from __future__ import annotations

import threading
import time as _time
from types import SimpleNamespace

import numpy as np
import pytest

from cascade.shared import disguise as D
from cascade.validator import lane_d_disguise as LD

from .test_disguise_duel_rule import _cfg
from .test_disguise_reaudit import A, B, H, _crown, _state, _write_chain

# ── lane D: every probe case completes at the wall ──────────────────────────


def _rows(kw):
    return [{"window_id": LD.copy_id(p, g), "parent": p, "source": "rmisc", "family": "f",
             "aug_family": g, "crps": 1.0, "mase": 1.0}
            for p in [f"p{i}" for i in range(8)] for g in kw["aug"]["score_groups"]]


class _Host:
    """The re-audit 4 probe's eval host (a fake clock, the 20 s yield)."""

    def __init__(self, mode, clock):
        self.mode, self.clock, self.step, self.calls, self.asked = mode, clock, 0, 0, []

    def aug_scores(self, dg, **kw):
        self.asked.append(dg)
        first = self.calls == 0
        self.calls += 1
        m, c = self.mode, self.clock
        if m == "exception":
            c[0] += 5
            raise RuntimeError("eval host down")
        if m == "churn" and self.step % 3 == 2 and first:
            c[0] += 5
            return {"ok": False, "code": "aug_failed", "detail": "RuntimeError: aug_no_cut: x"}
        if m == "churn":
            c[0] += 3000
            return {"ok": True, "rows": _rows(kw), "windows": 1}
        if dg == A:
            if m == "slow":
                c[0] += 3570
                return {"ok": False, "code": "transport", "detail": "timeout"}
            if m == "nocut":
                c[0] += 5
                return {"ok": False, "code": "aug_failed",
                        "detail": "RuntimeError: aug_no_cut: x"}
            if m == "flip_carry":
                c[0] += 5
                return {"ok": False, "code": "checkpoint_unavailable", "detail": "no grant"}
        c[0] += 30
        return {"ok": True, "rows": _rows(kw), "windows": 1}


def _drive(tmp_path, monkeypatch, mode, *, steps=12, wall=4, cap=50, pre=None):
    from cascade.validator.lane_d_inputs import LaneDInputsSource

    clock = [0.0]
    monkeypatch.setattr(_time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(_time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    sp = _write_chain(tmp_path, [_crown(A, H, 1), _crown(B, A, 2)], H)
    cfg = _cfg(disguise_hidden_k=0, disguise_retro_max_attempts=cap,
               disguise_retro_step_seconds=4200, disguise_retro_max_boundaries=wall,
               bootstrap_B=200)
    src = LaneDInputsSource.__new__(LaneDInputsSource)
    src.cfg = SimpleNamespace(lane_d=cfg)
    src.state_path = str(sp)
    host = _Host(mode, clock)
    src._eval_host = host
    src._retro_yield_s = 20.0
    st = _state()
    LD.begin(st, cfg, 9)
    if pre is not None:
        pre(sp)
    hist = []
    for step in range(steps):
        host.step, host.calls = step, 0
        rec = src._retro_half(({H: 4096, A: 4096, B: 4096}, {}, LD.retro_tries(st, cfg, sp)),
                              boundary=100 + step, block_hash="0x" + f"{step:02x}" * 32,
                              draws=[{"source": "rmisc"}], keep=None, cap=4, horizon=64,
                              armed=[4096])
        out = LD.run_retro(cfg=cfg, state=st, mode="enforce", boundary=100 + step,
                           public_scores={"disguise_retro": rec}, king_d=B, state_path=sp)
        hist.append(out)
        if out["state"] == D.COMPLETE:
            break
    return hist, host


@pytest.mark.parametrize("mode", ["flip_carry", "churn", "slow", "nocut", "exception"])
def test_every_probe_case_completes_by_the_wall_with_the_status_quo(tmp_path, monkeypatch,
                                                                    caplog, mode):
    """The coordinator's backstop: with the attempt cap out of reach (50),
    every probe case still COMPLETES no later than 4 settlements after the
    run's first, every undecided crown keeping its original verdict."""
    pre = (lambda sp: LD.retro_fails_store(sp, {A: 50})) if mode == "flip_carry" else None
    with caplog.at_level("ERROR"):
        hist, _host = _drive(tmp_path, monkeypatch, mode, pre=pre)
    last = hist[-1]
    assert last["state"] == D.COMPLETE and len(hist) <= 5
    if len(hist) == 5:                                   # decided by the wall itself
        assert str(last.get("status_quo", "")).startswith("wall")
        assert last["failed"] == [] and last["survivor"] == B
        assert any("cause=wall" in r.getMessage() for r in caplog.records)
    else:
        # decided before it (a kept or replayed king): never a crown failed
        # for a cause that is not the king's own
        assert last.get("failed") == [] or last.get("status_quo") is None


def test_the_wall_ignores_counter_resets_and_repins(tmp_path):
    """The wall is the run's boundary list, apart from ``counters``: wiping
    the counters and the pin every step never extends it."""
    sp = _write_chain(tmp_path, [_crown(A, H, 1)], H)
    cfg = _cfg(disguise_hidden_k=0, disguise_retro_max_boundaries=3)
    st = _state(A)
    LD.begin(st, cfg, 50)
    outs = []
    for b in (50, 51, 52, 53):
        LD.record(st)["counters"] = {}                   # a counter reset
        LD.clear_retro_pin(sp)                          # and a re-pin
        outs.append(LD.wall_outcome(cfg=cfg, state=st, state_path=sp, mode="enforce",
                                    boundary=b, king_d=A))
    assert outs[:3] == [None, None, None]
    assert outs[3]["state"] == D.COMPLETE and outs[3]["survivor"] == A
    assert outs[3]["passed"] == [A] and outs[3]["failed"] == []
    # a re-call of the same boundary never counts twice
    assert LD.wall_steps(st, sp, "enforce", 53) == 3


def test_an_enforce_settlement_un_holds_at_the_wall_even_when_it_raises(tmp_path):
    """settlement_step's own paths (no public half; an exception) reach the
    wall too: the run record is decided with the status quo."""
    sp = _write_chain(tmp_path, [_crown(A, H, 1), _crown(B, A, 2)], H)
    cfg = _cfg(disguise_hidden_k=0, disguise_retro_max_boundaries=2)
    st = _state()
    for b, pub in ((100, None), (101, object()), (102, object())):
        LD.settlement_step(cfg=cfg, state=st, boundary=b, block_hash="0x" + "ab" * 32,
                           judged={}, pub=pub, public_scores=None, crown_bar=0.03,
                           king_d=B, state_path=sp)
    rec = LD.record(st)
    assert rec["outcome"]["state"] == D.COMPLETE
    assert str(rec["outcome"]["status_quo"]).startswith("wall")
    assert not LD.pending(st, cfg) or rec["outcome"] is not None


def test_a_shadow_wall_ends_the_shadow_run_and_the_next_run_starts_fresh(tmp_path):
    sp = _write_chain(tmp_path, [_crown(A, H, 1)], H)
    cfg = _cfg(disguise_hidden_k=0, disguise_mode="shadow", disguise_retro_max_boundaries=2)
    assert [LD.wall_steps(None, sp, "shadow", b) for b in (7, 8, 9)] == [0, 1, 2]
    LD.retro_fails_store(sp, {A: 2})
    LD.shadow_retro_mark(sp, 9, complete=True)
    assert LD.wall_steps(None, sp, "shadow", 10) == 0
    assert LD.retro_fails(sp) == {}                     # N1: fails.json went with it
    assert cfg.disguise_retro_max_boundaries == 2


# ── N1 / L-4 / N3 ───────────────────────────────────────────────────────────


def test_a_stale_fails_json_never_skips_a_king(tmp_path, monkeypatch):
    """N1: fails.json at the cap (carried from another run) only orders the
    asks: the king is asked, and the run completes on its scores."""
    hist, host = _drive(tmp_path, monkeypatch, "ok", cap=3,
                        pre=lambda sp: LD.retro_fails_store(sp, {A: 3}))
    assert A in host.asked
    assert hist[-1]["state"] == D.COMPLETE and hist[-1].get("kept_unscorable") == []


def test_a_mode_change_repins_fresh(tmp_path):
    """L-4: enforce never inherits the shadow run's pin, replies or fails."""
    sp = tmp_path / "lane_d_state.json"
    sh = _cfg(disguise_hidden_k=0, disguise_mode="shadow")
    en = _cfg(disguise_hidden_k=0)
    kw = dict(draws=[{"source": "rmisc"}], keep=None, cap=4, horizon=64, armed=[4096])
    p1 = LD.retro_pin(sp, sh, boundary=7, block_hash="0x" + "01" * 32, **kw)
    LD.retro_fails_store(sp, {A: 2})
    assert LD.retro_pin(sp, sh, boundary=8, block_hash="0x" + "02" * 32, **kw) == p1
    p2 = LD.retro_pin(sp, en, boundary=9, block_hash="0x" + "03" * 32, **kw)
    assert p2["boundary"] == 9 and p2["mode"] == "enforce" and LD.retro_fails(sp) == {}


def test_nothing_scored_is_infra_and_repins_are_capped(tmp_path):
    """N1 (belt): a step that scored nothing is infra, never progress; N3:
    past 2 re-pins the run completes with the status quo."""
    sp = _write_chain(tmp_path, [_crown(A, H, 1), _crown(B, A, 2)], H)
    cfg = _cfg(disguise_hidden_k=0, disguise_retro_max_attempts=50,
               disguise_retro_max_boundaries=50)
    st = _state()
    LD.begin(st, cfg, 9)

    def dis(i, fresh):
        return {"disguise_retro": {"spec": {}, "replies": {}, "errors": {}, "codes": {},
                                   "complete": False, "pending": [], "absent": {},
                                   "fresh": fresh,
                                   "pin": {"boundary": 7 + i, "block_hash": f"0x{i:02x}"}}}

    out = LD.run_retro(cfg=cfg, state=st, mode="enforce", boundary=10,
                       public_scores=dis(0, 0), king_d=B, state_path=sp)
    assert out["state"] == D.INCOMPLETE and out["cause"] == "unasked"
    for i in (1, 2):
        out = LD.run_retro(cfg=cfg, state=st, mode="enforce", boundary=10 + i,
                           public_scores=dis(i, 1), king_d=B, state_path=sp)
        assert out["cause"] == "progress"
    assert LD.record(st)["counters"]["infra_total"] == 1      # re-pinned: never reset
    out = LD.run_retro(cfg=cfg, state=st, mode="enforce", boundary=13,
                       public_scores=dis(3, 1), king_d=B, state_path=sp)
    assert out["state"] == D.COMPLETE and "re-pinned 3" in out["status_quo"]
    assert out["failed"] == []


# ── lane B ──────────────────────────────────────────────────────────────────


def test_lane_b_wall_decides_the_status_quo_and_the_fold_changes_nothing():
    from cascade.laneb_arch import disguise as DR
    from cascade.laneb_arch.config import ArchConfig
    from cascade.shared.lane_b import LaneBState

    st = LaneBState()
    run = DR.begin(st, settlement=900, genesis="r" * 64)
    run["infra_tries"] = 0                              # counters never move the wall
    assert [DR.wall_steps(run, b) for b in (900, 1800, 1800, 2700)] == [0, 1, 1, 2]
    DR.wall_decide(st, settlement=2700, why="wall")
    rec = DR.run_record(st)
    assert rec["state"] == DR.DECIDED and rec["failed"] == [] and rec["reinstate"] == ""
    rows = DR.apply_in_fold(st, 3600)
    assert all(not r.get("vacated") for r in rows) and DR.run_record(st)["state"] == DR.APPLIED
    assert ArchConfig().disguise_retro_max_boundaries == 4
    with pytest.raises(ValueError, match="disguise_retro_max_boundaries"):
        ArchConfig(disguise_retro_max_boundaries=0)


def test_lane_b_shadow_wall_resets_when_the_run_completes(tmp_path):
    from cascade.laneb_arch import disguise as DR

    assert [DR.shadow_wall_steps(tmp_path, b) for b in (1, 2, 3)] == [0, 1, 2]
    DR.shadow_retro_done(tmp_path, 3)
    assert DR.shadow_wall_steps(tmp_path, 4) == 0


def test_lane_b_retro_pod_runs_off_the_dispatcher_thread():
    """L-2: the first call starts the retro and returns ``running``; it
    stays ``running`` while the pod works; its outcome comes back once."""
    from cascade.laneb_arch.dispatch import Dispatcher

    d = Dispatcher.__new__(Dispatcher)
    d._retro_async = True
    d._retro_bg = None
    go = threading.Event()

    def run(p, snap, crowns, ref):
        go.wait(5)
        return {"state": D.COMPLETE, "survivor": ref}

    d._retro_run = run
    assert d._retro_call(None, None, [], "r", "enforce")["cause"] == "running"
    assert d._retro_call(None, None, [], "r", "enforce")["cause"] == "running"
    go.set()
    d._retro_bg["thread"].join(5)
    assert d._retro_call(None, None, [], "r", "enforce") == {"state": D.COMPLETE,
                                                             "survivor": "r"}
    assert d._retro_bg is None
    # shadow (and tests' dispatchers) stay synchronous
    d._retro_async = False
    assert d._retro_call(None, None, [], "r", "enforce")["state"] == D.COMPLETE


def test_a_king_slow_walking_its_confirm_calls_gets_retro_deadline(tmp_path, monkeypatch):
    """N2: a king answering every confirm call just under its timeout runs
    out of its OWN deadline (``retro_deadline``), and each confirm boot is
    bounded by the time left."""
    from cascade.laneb_arch import pod_job as PJ
    from cascade.laneb_arch import sandbox as SB

    clock = [1000.0]
    monkeypatch.setattr(PJ.time, "monotonic", lambda: clock[0])
    boots: list[float] = []

    class Sess:
        def forecast(self, hists, h, *, timeout, record_wall, side):
            if float(timeout) <= 239.0:                 # the sandbox stops it at its timeout
                clock[0] += float(timeout)
                raise SB.EntryFault("timeout", "no reply")
            clock[0] += 239.0                           # just under every full timeout
            return np.zeros((len(hists), h, 9))

        def close(self):
            pass

    def launch(work, **kw):
        boots.append(float(kw["limits"].boot_seconds))
        return Sess()

    monkeypatch.setattr(SB, "launch", launch)
    n = 40
    hists = [np.ones(32) for _ in range(n)]
    horizons = [4] * n
    q = [np.zeros((4, 9)) for _ in range(n)]
    flags = [{"i": i, "d1": 1.0} for i in range(n)]
    batches = [list(range(i, i + 4)) for i in range(0, n, 4)]
    with pytest.raises(SB.EntryFault) as e:
        PJ._confirm(tmp_path, tmp_path, tmp_path, {}, hists, horizons, flags, batches, q, {},
                    limits=SB.Limits(), gpu_mem_cap_mb=0, side_arrays=None, timeout=240.0,
                    audit_n=n, tol=1e-3, gross_tol=1e-1, max_fraction=0.5, min_windows=1,
                    deadline_at=clock[0] + 1000.0)
    assert e.value.code in ("retro_deadline", "timeout")     # its own fault either way
    assert clock[0] <= 1000.0 + 1000.0 + 1e-6           # never past its own deadline
    assert boots and boots[0] <= 1000.0


def test_lane_b_king_deadline_is_one_and_a_half_crown_allowances():
    from cascade.laneb_arch import disguise as DR

    cfg = SimpleNamespace(job_timeout_seconds=5400, live_windows=2000)
    assert DR.king_deadline_s(cfg, 7000) == pytest.approx(1.5 * 5400)


# ── re-audit 5 ──────────────────────────────────────────────────────────────


def test_a_complete_step_at_the_wall_is_replayed_not_discarded(tmp_path):
    """M1 (lane D): the wall's status quo replaces only an INCOMPLETE step."""
    from .test_disguise_duel_rule import _pub
    from .test_disguise_reaudit import _retro_in

    sp = _write_chain(tmp_path, [_crown(A, H, 1), _crown(B, A, 2)], H)
    cfg, ps = _retro_in(_pub(30), {H: 1.0, A: 0.9, B: 0.8})
    cfg = _cfg(disguise_hidden_k=0, disguise_retro_max_boundaries=2, bootstrap_B=200)
    st = _state()
    LD.begin(st, cfg, 9)
    LD.record(st)["wall"] = [1, 2]
    out = LD.run_retro(cfg=cfg, state=st, mode="enforce", boundary=3, public_scores=ps,
                       king_d=B, state_path=sp)
    assert out["state"] == D.COMPLETE and not str(out.get("status_quo") or "").startswith("wall")
    inc = {"disguise_retro": {**ps["disguise_retro"], "complete": False, "replies": {}}}
    out = LD.run_retro(cfg=cfg, state=st, mode="enforce", boundary=4, public_scores=inc,
                       king_d=B, state_path=sp)
    assert str(out.get("status_quo")).startswith("wall")


def _lane_b_dispatcher(tmp_path, st, monkeypatch, *, cap=3, wall=4, run=None):
    from cascade.laneb_arch import disguise as DR
    from cascade.laneb_arch.dispatch import Dispatcher

    d = Dispatcher.__new__(Dispatcher)
    d.rt = SimpleNamespace(cfg=SimpleNamespace(
        disguise_mode="enforce", disguise_retro_max_boundaries=wall,
        disguise_retro_max_attempts=cap, disguise_retro_shadow_every=0), state_dir=tmp_path)
    d.access = SimpleNamespace(lock=threading.RLock(), state=lambda: st)
    d.v = SimpleNamespace(_persist_lane_b=lambda: None)
    d._reference_digest = lambda: "r" * 64
    d.prepare = lambda b, chain, force=False: SimpleNamespace(boundary=b)
    d.terminated = []
    d.provider = SimpleNamespace(terminate=lambda pid: d.terminated.append(pid))
    monkeypatch.setattr(DR, "crown_chain", lambda snap, genesis: [{"challenger": A,
                                                                   "hotkey": "x"}])
    d._retro_async, d._retro_bg = True, None
    d._retro_run = run
    return d


def test_lane_b_reads_a_finished_retro_before_the_wall(tmp_path, monkeypatch):
    """H1: a thread finishing COMPLETE with failed=[A] just before the wall
    boundary decides failed=[A] (a king's own fault is never discarded)."""
    from cascade.laneb_arch import disguise as DR
    from cascade.shared.lane_b import LaneBState

    st = LaneBState()
    go = threading.Event()

    def run(p, snap, crowns, ref):
        go.wait(10)
        return {"state": D.COMPLETE, "survivor": ref, "steps": [], "passed": [],
                "failed": [A], "crowns": [A], "vacates": [], "genesis": ref}

    d = _lane_b_dispatcher(tmp_path, st, monkeypatch, run=run)
    for b in (900, 1800, 2700, 3600):
        assert d.disguise_retro(b, None, None)["cause"] == "running"
    go.set()
    d._retro_bg["thread"].join(5)
    d.disguise_retro(4500, None, None)
    rec = DR.run_record(st)
    assert rec["state"] == DR.DECIDED and rec["failed"] == [A]


def test_lane_b_wall_waits_for_a_live_pod_then_stops_it(tmp_path, monkeypatch):
    """H1/M3: the wall never fires while the retro pod is inside its own
    bound; past it the pod is terminated and the thread cancelled and
    joined, then the status quo. The wall is sized so the attempt cap is
    reachable (max(wall, cap + 1))."""
    from cascade.laneb_arch import disguise as DR
    from cascade.shared.lane_b import LaneBState

    st = LaneBState()
    box: dict = {}

    def run(p, snap, crowns, ref):
        box["bg"] = d._my_bg()
        box["bg"]["cancel"].wait(10)                      # the pod job, until cancelled
        return {"state": D.INCOMPLETE, "why": "cancelled", "survivor": None, "steps": [],
                "passed": [], "failed": [], "genesis": ref}

    d = _lane_b_dispatcher(tmp_path, st, monkeypatch, cap=5, wall=2, run=run)
    for b in range(1, 8):                                # wall = max(2, 5 + 1) = 6
        assert d.disguise_retro(b, None, None)["cause"] == "running"
    assert DR.run_record(st)["state"] == DR.TESTING     # live inside its bound: waits
    DR.run_record(st)["pod"] = {"pod_id": "pod-r", "terminated": False}
    d._retro_bg["bound_at"] = _time.monotonic() - 1.0    # past its own bound
    thread = d._retro_bg["thread"]
    d.disguise_retro(8, None, None)
    rec = DR.run_record(st)
    assert rec["state"] == DR.DECIDED and rec["failed"] == [] and rec["status_quo"]
    assert d.terminated == ["pod-r"] and d._retro_bg is None and not thread.is_alive()
    assert box["bg"]["cancel"].is_set()


def test_the_pause_sweep_spares_the_retro_pod_and_freezes_the_wall():
    """M2: only the startup sweep terminates a recorded retro pod; a paused
    boundary reads the wall without moving it."""
    from cascade.laneb_arch import disguise as DR
    from cascade.laneb_arch.service import terminate_leftovers
    from cascade.shared.lane_b import LaneBState

    st = LaneBState()
    run = DR.begin(st, settlement=900, genesis="r" * 64)
    run["pod"] = {"pod_id": "pod-r", "terminated": False}
    killed: list[str] = []
    prov = SimpleNamespace(terminate=killed.append)
    assert terminate_leftovers(st, prov, lambda: None) == 0 and killed == []
    assert terminate_leftovers(st, prov, lambda: None, spare_retro=False) == 1
    assert killed == ["pod-r"]
    assert DR.wall_steps(run, 1800, record=False) == 0 and DR.wall_steps(run, 1800) == 1


def test_the_retro_rental_carries_its_own_ttl():
    import inspect

    from cascade.laneb_arch.dispatch import LiumJudgeProvider

    assert "ttl_s" in inspect.signature(LiumJudgeProvider.rent).parameters
    assert "ttl_s" in inspect.signature(LiumJudgeProvider._launch_first).parameters


def test_lane_b_off_thread_tries_one_per_boundary(tmp_path, monkeypatch):
    """A finished infra attempt is counted and the next attempt starts at the
    same boundary, so the attempt cap fits inside the wall."""
    from cascade.laneb_arch import disguise as DR
    from cascade.shared.lane_b import LaneBState

    st = LaneBState()

    def run(p, snap, crowns, ref):
        return {"state": D.INCOMPLETE, "why": "rent: PodInfraError", "survivor": None,
                "steps": [], "passed": [], "failed": [], "genesis": ref}

    d = _lane_b_dispatcher(tmp_path, st, monkeypatch, cap=3, wall=2, run=run)
    d.disguise_retro(1, None, None)
    for b in (2, 3):
        d._retro_bg["thread"].join(5)
        d.disguise_retro(b, None, None)
        assert d._retro_bg is not None                   # the next try is already running
    d._retro_bg["thread"].join(5)
    d.disguise_retro(4, None, None)
    rec = DR.run_record(st)
    assert rec["infra_tries"] == 3 and rec["state"] == DR.DECIDED and rec["failed"] == []
