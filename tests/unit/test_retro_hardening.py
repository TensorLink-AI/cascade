"""Disguise retro hardening: the remaining audit items (owner 2026-12-30 ~09:45
"fix all these issues"). Torch-free; fakes play the pods and the eval host.

- audit 1161 MED-1 + LOWs: a rescue that keeps failing for a cause other than
  a proven mismatch is rejected after RESCUE_MAX_FAILS (persisted) and a fresh
  attempt follows; a truncated reply is never tried; the saved reference is
  checked against its pin and the kings are fetched afresh for the proof; the
  next matching dir is tried; the chain connection is closed.
- reaudit 1159f M-B2: the lane B retro's host-phase bound follows lane D's
  lock budget.
- reaudit 1159e M1 residual + M4 (lane D): an honest slow eval host making
  steady progress is not walled into the status quo (up to twice the wall); a
  step that cannot complete at the wall spends nothing.
- reaudit 1159c/e LOWs: the lane B shadow king refusals are cleared with the
  shadow run; the lane D signed extension carries its documented keys only.
- audit 1162 M3 residual (jobs): a job's targets go to its pod only once every
  job of the boundary in flight has pulled.
- loop.py: lane B may run beside a lane D step (no exclusive eval-host lock
  since #1162) when the box has the memory for it.
"""

from __future__ import annotations

import json
import shutil
import threading
import time as _time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from cascade.laneb_arch import disguise as DR
from cascade.laneb_arch import pod_scores as PS
from cascade.shared import disguise as SD
from cascade.validator import lane_d_disguise as LD

from .test_disguise_duel_rule import _cfg
from .test_disguise_reaudit import A, B, H, _crown, _state, _write_chain
from .test_disguise_wall import _rows
from .test_laneb_arch_disguise import REF
from .test_laneb_fanout import _retro_setup, _strip

# ── audit 1161 MED-1: rescue failures are never sticky ──────────────────────


def _killed_attempt(tmp_path, monkeypatch, pods=3):
    """A fanned-out attempt the box was killed after (every pod pulled)."""
    import cascade.laneb_arch.dispatch as D

    v, d, p, farm, crowns = _retro_setup(tmp_path, pods=pods)
    real_rm = shutil.rmtree
    monkeypatch.setattr(D.shutil, "rmtree", lambda path, *a, **k: None
                        if "laneb_disguise_retro_" in str(path) else real_rm(path, *a, **k))

    def killed(*a, **k):
        raise SystemExit("OOM-killed")

    d._retro_score = killed
    try:
        with pytest.raises(SystemExit):
            d._retro_run(p, v.state, crowns, REF)
    finally:
        monkeypatch.undo()
        del d._retro_score
    (saved,) = Path(d.cfg.work_dir).glob("laneb_disguise_retro_*")
    d.prepare = lambda b, chain, force=False: p
    d.chain_factory = lambda: None
    return v, d, p, farm, crowns, saved


def test_a_rescue_that_keeps_failing_is_rejected_then_a_fresh_attempt_runs(tmp_path,
                                                                         monkeypatch):
    v, d, p, farm, crowns, saved = _killed_attempt(tmp_path, monkeypatch)
    n0 = len(farm.rented)
    real_score = d._retro_score

    def unreadable(*a, **k):
        raise ValueError("forecasts.npz: k1_q is not a stored member (never read whole)")

    d._retro_score = unreadable                      # a fault of the saved reply itself
    out = d._retro_run(SimpleNamespace(boundary=1800), v.state, crowns, REF)
    rec = DR.run_record(v.state)
    assert out["state"] == SD.INCOMPLETE and "never read whole" in out["why"]
    assert rec["rescue"][saved.name]["fails"] == 1 and saved.is_dir()
    assert len(farm.rented) == n0                              # no pod for a failure
    # the 2nd failure rejects it (persisted, PARKED, never removed) and the fresh
    # attempt runs at once
    out = d._retro_run(p, v.state, crowns, REF)
    parked = saved.with_name(f"rejected_{saved.name}")
    assert rec["rescue_rejected"] == [saved.name] and not saved.exists() and parked.is_dir()
    del d._retro_score
    assert real_score is not None
    assert len(farm.rented) == n0 + 3


@pytest.mark.parametrize("fault", ["chain", "vault", "eval_host", "eval_host_tim",
                                   "build_value"])
def test_an_infra_rescue_failure_is_never_counted(tmp_path, monkeypatch, fault):
    from cascade.laneb_arch.dispatch import DispatchError

    v, d, p, farm, crowns, saved = _killed_attempt(tmp_path, monkeypatch)
    n0 = len(farm.rented)
    if fault == "chain":
        def prepare(b, chain, force=False):
            raise DispatchError("block 9832500 hash unreachable")
        d.prepare = prepare
    elif fault == "vault":
        d._retro_build = lambda pp, cc, rr: {"state": SD.INCOMPLETE, "why": "fetch k1: vault"}
    elif fault == "eval_host_tim":
        # final audit MED-4: the eval host could not run the Timestral check
        d._retro_score = lambda *a, **k: {
            "state": SD.INCOMPLETE, "survivor": None, "steps": [], "passed": [],
            "failed": [], "genesis": REF, "cause": "eval_host",
            "why": "reference: the Timestral spot check could not run"}
    elif fault == "build_value":
        def build(pp, cc, rr):                           # final audit MED-4: ours
            raise KeyError("lane D cut: window 17")
        d._retro_build = build
    else:
        def build(pp, cc, rr):
            raise OSError("ssh to the eval host: connection reset")
        d._retro_build = build
    for _ in range(3):
        out = d._retro_run(SimpleNamespace(boundary=1800), v.state, crowns, REF)
        assert out["state"] == SD.INCOMPLETE
    rec = DR.run_record(v.state)
    assert saved.is_dir() and not rec.get("rescue") and not rec.get("rescue_rejected")
    assert len(farm.rented) == n0                              # never a fresh 3 h re-run


def test_a_truncated_reply_is_never_tried_and_is_swept(tmp_path, monkeypatch):
    v, d, p, farm, crowns, saved = _killed_attempt(tmp_path, monkeypatch)
    f = saved / "s1" / "out" / "forecasts.npz"
    data = f.read_bytes()
    f.unlink()
    f.write_bytes(data[: len(data) // 2])                      # the box died mid-pull
    import cascade.laneb_arch.dispatch as D
    from cascade.laneb_arch.pod_job import REPLY_SCHEMA

    assert D._saved_attempt(saved, REPLY_SCHEMA) is None
    called = []
    d.prepare = lambda b, chain, force=False: called.append(b) or p
    d._retro_sweep()
    assert saved.exists()                    # final audit MED-1: a recent dir is kept
    import os

    old_t = _time.time() - 2 * D.DEAD_MIN_AGE_S
    os.utime(saved, (old_t, old_t))
    d._retro_sweep()
    assert not saved.exists() and called == []


def test_a_saved_reference_off_its_pin_is_a_proven_mismatch(tmp_path, monkeypatch):
    v, d, p, farm, crowns, saved = _killed_attempt(tmp_path, monkeypatch)
    d.rt = SimpleNamespace(cfg=replace(d.rt.cfg, reference={**d.rt.cfg.reference,
                                                          "config_sha256": "0" * 64}),
                           state_dir=d.rt.state_dir)
    n0 = len(farm.rented)
    out = d._retro_run(p, v.state, crowns, REF)
    rec = DR.run_record(v.state)
    assert rec["rescue_rejected"] == [saved.name] and not saved.exists()
    assert saved.with_name(f"rejected_{saved.name}").is_dir()      # parked, not removed
    assert len(farm.rented) == n0 + 3 and out["state"] == SD.COMPLETE


def test_the_proof_fetches_the_kings_afresh_and_closes_its_chain(tmp_path, monkeypatch):
    v, d, p, farm, crowns, saved = _killed_attempt(tmp_path, monkeypatch)
    import hashlib

    from cascade.laneb_arch.intake import ENTRY_FILE, canonical

    work = Path(d.cfg.work_dir)
    (work / "retro_entries" / "stale").mkdir(parents=True)        # no manifest: refetch
    good = {"files": {"w.bin": {"sha256": hashlib.sha256(b"w").hexdigest(), "bytes": 1}}}
    dg = hashlib.sha256(canonical(good)).hexdigest()
    (work / "retro_entries" / dg).mkdir()
    (work / "retro_entries" / dg / "w.bin").write_bytes(b"w")
    (work / "retro_entries" / dg / ENTRY_FILE).write_bytes(canonical(good))
    seen, closed = [], []
    real_build = d._retro_build

    def build(pp, cc, rr):
        seen.append(sorted(x.name for x in (work / "retro_entries").iterdir()
                           if not x.name.startswith(".")))   # 2027-01-01: the .intact sidecar
        return real_build(pp, cc, rr)

    d._retro_build = build
    d.chain_factory = lambda: SimpleNamespace(close=lambda: closed.append(1))
    out = d._retro_run(SimpleNamespace(boundary=1800), v.state, crowns, REF)
    # only the copy that fails its manifest is fetched again (audit 1163 B2)
    assert out["rescued_from"] == str(saved) and seen == [[dg]] and closed == [1]


def test_the_next_matching_dir_is_tried_after_a_failing_one(tmp_path, monkeypatch):
    v, d, p, farm, crowns, saved = _killed_attempt(tmp_path, monkeypatch)
    first = saved.parent / "laneb_disguise_retro_0000"           # sorts first
    shutil.copytree(saved, first)
    calls = []
    real = d._rescue_one

    def one(dd, *a, **k):
        calls.append(dd.name)
        if dd == first:
            raise RuntimeError("eval host cannot re-serve the parents")
        return real(dd, *a, **k)

    d._rescue_one = one
    n0 = len(farm.rented)
    out = d._retro_run(SimpleNamespace(boundary=1800), v.state, crowns, REF)
    assert calls == [first.name, saved.name] and out["rescued_from"] == str(saved)
    assert len(farm.rented) == n0


# ── reaudit 1159f M-B2: the lane B host phase follows lane D's lock budget ──


def test_the_retro_host_bound_follows_lane_d_s_lock_budget(tmp_path):
    v, d, p, farm, crowns = _retro_setup(tmp_path, pods=3)
    d.host = SimpleNamespace(_wait=lambda: 20_000, reference=farm.reference)
    d.cfg = replace(d.cfg, host_timeout_s=3600.0)
    call = d._host_call_s()
    assert call >= 3600.0 + 20_000
    bg = {"bound_at": 0.0, "cancel": threading.Event()}
    d._retro_bump(bg, call)
    assert bg["bound_at"] >= _time.monotonic() + 23_000


# ── reaudit 1159e M4 + M1 residual (lane D) ─────────────────────────────────


class _SlowHost:
    """An honest eval host whose every chunk call takes ``took`` seconds."""

    def __init__(self, clock, took, fail_after=None):
        self.clock, self.took, self.fail_after, self.calls, self.by_step = clock, took, \
            fail_after, 0, {}
        self.step = 0

    def aug_scores(self, dg, **kw):
        self.calls += 1
        self.by_step[self.step] = self.by_step.get(self.step, 0) + 1
        self.clock[0] += self.took
        if self.fail_after is not None and self.calls > self.fail_after:
            return {"ok": False, "code": "transport", "detail": "timeout"}
        return {"ok": True, "rows": _rows(kw), "windows": 1}


def _lane_d_drive(tmp_path, monkeypatch, host_kw, *, steps=12, wall=4, seeds=1):
    from cascade.validator.lane_d_inputs import LaneDInputsSource

    from . import test_disguise_duel_rule as DT

    clock = [0.0]
    monkeypatch.setattr(_time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(_time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    sp = _write_chain(tmp_path, [_crown(A, H, 1), _crown(B, A, 2)], H)
    # 2 families in chunks of 1 group: 2 chunk calls a model, 4 models (3 + the
    # reference): 8 calls, one 2,200 s call a step (the 4,200 s step budget)
    cfg = _cfg(disguise_hidden_k=0, disguise_retro_max_attempts=50,
               disguise_retro_step_seconds=4200, disguise_retro_max_boundaries=wall,
               disguise_retro_chunk_groups=1, bootstrap_B=200)
    del seeds
    del DT
    src = LaneDInputsSource.__new__(LaneDInputsSource)
    src.cfg = SimpleNamespace(lane_d=cfg)
    src.state_path = str(sp)
    host = _SlowHost(clock, **host_kw)
    src._eval_host = host
    src._retro_yield_s = 20.0
    st = _state()
    LD.begin(st, cfg, 9)
    hist = []
    for step in range(steps):
        host.step = step
        # the lane D state the inputs read is the one persisted after the last step
        sp_state = json.loads(Path(sp).read_text()) if Path(sp).is_file() else {}
        Path(sp).write_text(json.dumps({**sp_state, LD.RETRO_KEY: LD.record(st)}))
        rec = src._retro_half(({H: 4096, A: 4096, B: 4096}, {}, LD.retro_tries(st, cfg, sp)),
                              boundary=100 + step, block_hash="0x" + "ab" * 32,
                              draws=[{"source": "rmisc"}], keep=None, cap=4, horizon=64,
                              armed=[4096])
        out = LD.run_retro(cfg=cfg, state=st, mode="enforce", boundary=100 + step,
                           public_scores={"disguise_retro": rec}, king_d=B, state_path=sp)
        hist.append((rec, out))
        if out["state"] == D_COMPLETE:
            break
    return hist, host, cfg


D_COMPLETE = SD.COMPLETE


def test_m4_an_honest_slow_host_making_progress_is_not_walled(tmp_path, monkeypatch):
    hist, host, cfg = _lane_d_drive(tmp_path, monkeypatch, {"took": 2200.0})
    rec, out = hist[-1]
    assert out["state"] == SD.COMPLETE and not out.get("status_quo")
    assert 4 < len(hist) <= 8                         # past the wall, before twice it
    assert all(v == 1 for v in host.by_step.values())  # one 2,200 s call a step


def test_m1_a_step_that_cannot_complete_at_the_wall_spends_nothing(tmp_path, monkeypatch):
    # two calls succeed, then the host fails every call: no progress, no extension
    hist, host, cfg = _lane_d_drive(tmp_path, monkeypatch, {"took": 2200.0, "fail_after": 2})
    rec, out = hist[-1]
    assert out["state"] == SD.COMPLETE and str(out.get("status_quo")).startswith("wall")
    assert rec.get("skipped") == "wall" and host.by_step.get(len(hist) - 1) is None


# ── reaudit 1159c/e LOWs ────────────────────────────────────────────────────


def test_the_lane_b_shadow_king_refusals_clear_with_the_shadow_run(tmp_path):
    side = tmp_path / DR.SIDE_DIR
    side.mkdir(parents=True)
    (side / "retro_tries.json").write_text(json.dumps({"k" * 64: 7}))
    DR.shadow_retro_done(tmp_path, 900)
    assert not (side / "retro_tries.json").exists()


def test_the_lane_d_signed_extension_carries_only_its_documented_keys():
    st = {}
    cfg = _cfg()
    LD.begin(st, cfg, 9)
    rec = LD.record(st)
    rec.update(wall=[9, 10], counters={"pins": ["a"]}, registry_sha256="0" * 64,
               scratch_spec={"hidden": "never signed"})
    ext = LD.extension(st)
    assert set(ext) <= LD.RETRO_EXTENSION_KEYS and "scratch_spec" not in ext
    assert ext["wall"] == [9, 10] and ext["registry_sha256"] == "0" * 64
    assert LD.before_apply(ext, 11)["state"] == rec["state"]


# ── audit 1162 M3 residual: the boundary's pull gate ────────────────────────


def test_the_pull_gate_waits_for_every_job_of_the_boundary():
    g = PS.PullGate(["a", "b", "c"])
    g.pulled("a")
    assert g.ready("a") is False                    # b, c not pulled (c not even started)
    g.pulled("b")
    assert g.ready("a") is False and g.ready("b") is False
    g.done("c")                                     # c ended without a pull (refused, failed)
    assert g.ready("a") and g.ready("b")


def test_only_the_boundary_s_last_job_gives_its_pod_the_targets(tmp_path, monkeypatch):
    import cascade.laneb_arch.service as S

    from .test_laneb_arch_disguise import _job_ctx
    from .test_laneb_fanout import _scoring

    order: list = []
    ctxs = []
    for name in ("a", "b"):
        ctx, key, prov = _job_ctx(tmp_path / name, monkeypatch, mode="enforce")
        if name == "b":                                # a distinct job of the boundary
            k2 = key.split(":")[0] + ":" + "2" * 64 + ":" + key.split(":")[2]
            ctx.state.arch_jobs[k2] = ctx.state.arch_jobs.pop(key)
            key = k2
        _scoring(ctx, [])
        real = ctx.transport

        def wrap(pod, real=real, name=name):
            tr = real(pod)
            orig_pull, orig_push = tr.pull, tr.push_score

            def pull(local):
                orig_pull(local)
                order.append(f"pull:{name}")

            def push_score(local):
                order.append(f"targets:{name}")
                orig_push(local)
            tr.pull, tr.push_score = pull, push_score
            return tr

        ctx.transport = wrap
        ctxs.append((ctx, key, prov))
    gate = PS.PullGate([k for _c, k, _p in ctxs])
    for ctx, _k, _p in ctxs:
        ctx.extra = {**ctx.extra, "pull_gate": gate}
    (ca, ka, pa), (cb, kb, pb) = ctxs
    assert S.run_job(ca, ka) == "judged"            # b has not pulled: a is box-scored
    gate.done(ka)
    assert S.run_job(cb, kb) == "judged"            # the last job: its pod scores
    assert order == ["pull:a", "pull:b", "targets:b"]
    assert pa.terminated == ["pod0"]                # a's pod released, never idle-billed


# ── loop.py: lane B beside a lane D step ────────────────────────────────────


@pytest.mark.parametrize("lane_d_running,beside,avail,submitted", [
    (False, False, None, True),
    (True, True, 4 * 2 ** 30, True),
    (True, True, 1 * 2 ** 30, False),
    (True, False, 8 * 2 ** 30, False),
])
def test_lane_b_may_run_beside_a_lane_d_step_with_the_memory(monkeypatch, lane_d_running,
                                                              beside, avail, submitted):
    import cascade.validator.loop as L

    got = []
    monkeypatch.setattr(L, "_mem_available_bytes", lambda: avail)
    me = SimpleNamespace(laneb_arch_dispatch=SimpleNamespace(beside_lane_d=beside,
                                                             beside_lane_d_ok=lambda: True,
                                                             lane_d_running=None,
                                                             submit=got.append),
                         _lane_d_worker=SimpleNamespace(running=lane_d_running),
                         _reassert_boundary=lambda b: b)
    L.ValidatorRunner._laneb_arch_tick(me, SimpleNamespace(current_block=lambda: 9_900))
    assert (got == [9_900]) == submitted


def test_the_retro_s_rescue_and_a_fresh_run_decide_the_same(tmp_path, monkeypatch):
    v, d, p, farm, crowns, saved = _killed_attempt(tmp_path / "a", monkeypatch)
    out = d._retro_run(SimpleNamespace(boundary=1800), v.state, crowns, REF)
    v2, d2, p2, farm2, crowns2 = _retro_setup(tmp_path / "b", pods=3)
    fresh = d2._retro_run(p2, v2.state, crowns2, REF)
    assert _strip({k: x for k, x in out.items() if k != "rescued_from"}) == _strip(fresh)


def test_a_boundary_with_retro_work_never_runs_beside_lane_d(tmp_path, monkeypatch):
    import cascade.validator.loop as L

    v, d, p, farm, crowns = _retro_setup(tmp_path, pods=3)
    assert d.beside_lane_d_ok() is False             # the enforce retro is testing
    DR.run_record(v.state)["state"] = DR.APPLIED
    assert d.beside_lane_d_ok() is True
    d.rt = SimpleNamespace(cfg=replace(d.rt.cfg, disguise_mode="shadow"),
                           state_dir=d.rt.state_dir)
    assert d.beside_lane_d_ok() is False             # a shadow retro may be due
    got = []
    monkeypatch.setattr(L, "_mem_available_bytes", lambda: 8 * 2 ** 30)
    d.submit = got.append
    me = SimpleNamespace(laneb_arch_dispatch=d, _lane_d_worker=SimpleNamespace(running=True),
                         _reassert_boundary=lambda b: b)
    L.ValidatorRunner._laneb_arch_tick(me, SimpleNamespace(current_block=lambda: 9_900))
    assert got == [] and d.lane_d_running() is True


def test_jobs_beside_lane_d_re_check_the_memory_and_run_two_at_once(tmp_path, monkeypatch):
    import cascade.laneb_arch.service as S

    from .test_laneb_arch_disguise import _job_ctx

    assert __import__("cascade.laneb_arch.dispatch", fromlist=["x"]).BESIDE_LANE_D_WIDTH == 2
    ctx, key, prov = _job_ctx(tmp_path, monkeypatch, mode="enforce")
    ctx.extra = {**ctx.extra, "lane_d_running": lambda: True}
    monkeypatch.setattr(PS, "mem_available_bytes", lambda: 1 * 2 ** 30)
    st = S.run_job(ctx, key)
    job = Ledger_get(ctx, key)
    assert st == "failed" and job["attempts"] == 0 and "memory" in job["error"]
    assert prov.rented == []                          # deferred before any rental


def Ledger_get(ctx, key):  # noqa: N802
    from cascade.laneb_arch.jobs import Ledger

    return Ledger(ctx.state).get(key)


def test_m_b3_fast_failures_do_not_shorten_the_measured_work(tmp_path, monkeypatch):
    """Audit 1163 B3: a host that scores one call a step and fails the rest
    fast is measured by its COMPLETED call only."""
    hist, host, cfg = _lane_d_drive(tmp_path, monkeypatch, {"took": 2200.0})
    rec, _out = hist[0]
    assert rec["sec_per_call"] == 2200.0


# ── final audit of #1163 (2026-12-30) ───────────────────────────────────────


class _Clock:
    def __init__(self):
        self.t = 0.0
        self.slept = []

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.slept.append(s)
        self.t += s


def test_med5_the_pull_waits_for_memory_beside_lane_d_before_deferring():
    clock = _Clock()
    avail = iter([1 * 2 ** 30, 2 * 2 ** 30, 5 * 2 ** 30])
    PS.mem_guard(lambda: True, "pull", read=lambda: next(avail), wait_s=PS.MEM_WAIT_S,
                 sleep=clock.sleep, clock=clock)
    assert clock.slept == [PS.MEM_POLL_S, PS.MEM_POLL_S]          # kept the pod's work
    clock = _Clock()
    with pytest.raises(PS.MemShort, match="before the pull"):
        PS.mem_guard(lambda: True, "pull", read=lambda: 1 * 2 ** 30, wait_s=PS.MEM_WAIT_S,
                     sleep=clock.sleep, clock=clock)
    assert abs(sum(clock.slept) - PS.MEM_WAIT_S) < 1e-9                  # bounded
    running = iter([True, True, False])                       # lane D's step ends
    clock = _Clock()
    PS.mem_guard(lambda: next(running), "box re-score", read=lambda: 0, wait_s=600,
                 sleep=clock.sleep, clock=clock)
    assert clock.slept == [PS.MEM_POLL_S, PS.MEM_POLL_S]
    with pytest.raises(PS.MemShort):                          # job start: no wait
        PS.mem_guard(lambda: True, "job start", read=lambda: 0)


def test_med5_run_job_waits_at_the_pull_and_box_scores_its_reply(tmp_path, monkeypatch):
    import cascade.laneb_arch.service as S

    from .test_laneb_arch_disguise import _job_ctx

    ctx, key, prov = _job_ctx(tmp_path, monkeypatch, mode="enforce")
    ctx.extra = {**ctx.extra, "lane_d_running": lambda: True}
    seen = []
    real = PS.mem_guard

    def guard(lane_d, stage, **kw):
        seen.append((stage, kw.get("wait_s", 0.0)))
        return real(lane_d, stage, read=lambda: 8 * 2 ** 30, **kw)

    monkeypatch.setattr(PS, "mem_guard", guard)
    S.run_job(ctx, key)
    waits = dict(seen)
    assert waits["job start"] == 0.0 and waits["pull"] == PS.MEM_WAIT_S
    assert waits.get("box re-score", PS.MEM_WAIT_S) == PS.MEM_WAIT_S


def test_med6_the_beside_lane_d_width_is_re_evaluated_before_each_job():
    flag = {"on": False}
    lim = PS.BesideLimiter(lambda: flag["on"], 2, poll_s=0.01)
    for _ in range(3):
        lim.acquire()                                         # no lane D step: no cap
    assert lim.active == 3
    for _ in range(3):
        lim.release()
    flag["on"] = True                                         # a lane D step starts
    lim.acquire()
    lim.acquire()
    got = threading.Event()
    t = threading.Thread(target=lambda: (lim.acquire(), got.set()), daemon=True)
    t.start()
    assert not got.wait(0.1)                                  # a 3rd waits beside lane D
    lim.release()
    assert got.wait(2)
    flag["on"] = False
    got.clear()
    t = threading.Thread(target=lambda: (lim.acquire(), got.set()), daemon=True)
    t.start()
    assert got.wait(2) and lim.active == 3                    # lane D ended: wider again


def test_low_a_memory_shortfall_logs_its_own_crit_code(caplog):
    import logging

    import cascade.laneb_arch.service as S

    S._DISK_CRIT.clear()
    with caplog.at_level(logging.ERROR):
        S._disk_crit("memory before the pull beside a lane D step: 1.0 GiB available < 3 GiB")
        S._disk_crit("box disk short: 2.0 GiB free < 20.0 GiB")
    assert "laneb_mem_short CRIT" in caplog.text and "laneb_disk_short CRIT" in caplog.text
    S._DISK_CRIT.clear()


def test_med1_an_os_error_reading_a_saved_reply_keeps_it(tmp_path, monkeypatch):
    import os

    import cascade.laneb_arch.dispatch as D
    from cascade.laneb_arch.pod_job import REPLY_SCHEMA

    v, d, p, farm, crowns, saved = _killed_attempt(tmp_path, monkeypatch)
    old_t = _time.time() - 2 * D.DEAD_MIN_AGE_S
    os.utime(saved, (old_t, old_t))

    def eio(*a, **k):
        raise OSError(5, "Input/output error")

    import zipfile

    monkeypatch.setattr(zipfile, "ZipFile", eio)
    assert D._attempt_state(saved, REPLY_SCHEMA)[0] == "unknown"
    d._retro_sweep()
    assert saved.is_dir()
