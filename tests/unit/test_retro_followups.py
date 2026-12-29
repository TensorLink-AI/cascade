"""Re-audit 6 of #1159 follow-ups (2026-12-29/30): H-D1 (a retro king at a
context nothing judged at the pin boundary still finds the pinned cut), with
a fake eval host that refuses an unknown (context, max_channels) pair, the
blind spot that also hid the max_channels bug; M-B1 (one liveness read; a
result finished inside the wall's join is read); M-B3 (a finished lane B
retro result is persisted and survives a restart). Torch-free; synthetic."""

from __future__ import annotations

import json
import threading
import time as _time
from types import SimpleNamespace

import pytest

from cascade.shared import disguise as D
from cascade.validator import lane_d_disguise as LD

from .test_disguise_duel_rule import HASH, _cfg
from .test_disguise_reaudit import A, B, H, _crown, _state, _write_chain
from .test_disguise_wall import _lane_b_dispatcher, _rows
from .test_lane_d_disguise import _fake, _parents

# ── H-D1: the host's cut lookup is context-free ─────────────────────────────


def _aug_meta(cfg, *, context, max_channels, contexts):
    from cascade.validator import lane_d_aug as A_

    spec = LD.host_spec(LD.disguise_request(cfg, contexts=list(contexts)))
    return {"schema": A_.AUG_COMMAND_SCHEMA, "digest": LD.floor_digest(cfg),
            "context": int(context), "horizon": 64, "contexts": list(contexts),
            "max_channels": int(max_channels), "block_hash": HASH,
            "draws": [{"source": "rmisc", "windows": []}], "pinned": {}, "grant": None,
            "aug": spec}


@pytest.mark.parametrize("context, max_channels, found", [
    (4096, 32, True), (8192, 32, True), (8192, 3, False)])
def test_the_eval_host_serves_the_pinned_cut_at_any_armed_context(tmp_path, context,
                                                                  max_channels, found):
    """The public half cut at 4096 (the only judged context); a retro king
    at 8192 gets the same cut; a different max_channels is still refused."""
    from cascade.eval.lane_d_forecasts import serve_aug
    from cascade.eval.lane_d_public_cut import CutCache, cut_key

    cfg = _cfg(disguise_mode="shadow", disguise_windows_per_family=6,
               disguise_min_per_family=2)
    contexts = [4096, 8192]
    cache = CutCache(tmp_path / "cut", budget_bytes=2 ** 30, min_free_bytes=0)
    draws = [{"source": "rmisc", "windows": []}]
    assert cache.store(cut_key(draws, block_hash=HASH, max_channels=32, context=4096,
                               horizon=64, contexts=contexts, keep=None), _parents(30), {})
    meta = _aug_meta(cfg, context=context, max_channels=max_channels, contexts=contexts)
    got = serve_aug(json.dumps(meta).encode(), cache_dir=tmp_path / "ckpt",
                    budget_bytes=2 ** 30, device="cpu", cut_cache=cache,
                    honest_forecast=_fake)
    assert ("aug_no_cut" not in str(got.get("detail"))) is found
    if found:
        assert got["ok"] is True


# ── the validator against a host that checks (context, max_channels) ────────


class _StrictHost:
    """A fake eval host with the real host's cut rule: the public half cut
    ONE (max_channels) at the judged contexts; an aug request whose
    max_channels differs, or (``exact``: the pre-fix host) whose context was
    not judged, is refused ``aug_no_cut``."""

    def __init__(self, *, max_channels, judged, exact, clock):
        self.max_channels, self.judged, self.exact, self.clock = max_channels, set(judged), \
            exact, clock
        self.asked: list = []

    def aug_scores(self, dg, **kw):
        self.asked.append((dg, kw["context"], kw["max_channels"]))
        self.clock[0] += 30
        ok_ctx = kw["context"] in self.judged if self.exact else bool(self.judged)
        if kw["max_channels"] != self.max_channels or not ok_ctx:
            return {"ok": False, "code": "aug_failed",
                    "detail": "RuntimeError: aug_no_cut: not in the cut cache"}
        return {"ok": True, "rows": _rows(kw), "windows": 1}


@pytest.mark.parametrize("exact", [False, True])
def test_a_retro_king_at_an_unjudged_context_is_scored(tmp_path, monkeypatch, exact):
    from cascade.validator.lane_d_inputs import LaneDInputsSource

    clock = [0.0]
    monkeypatch.setattr(_time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(_time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    sp = _write_chain(tmp_path, [_crown(A, H, 1), _crown(B, A, 2)], H)
    cfg = _cfg(disguise_hidden_k=0, disguise_retro_step_seconds=4200, bootstrap_B=200)
    src = LaneDInputsSource.__new__(LaneDInputsSource)
    src.cfg = SimpleNamespace(lane_d=cfg)
    src.state_path = str(sp)
    host = _StrictHost(max_channels=32, judged={4096}, exact=exact, clock=clock)
    src._eval_host, src._retro_yield_s = host, 0.0
    st = _state()
    LD.begin(st, cfg, 9)
    rec = src._retro_half(({H: 4096, A: 8192, B: 4096}, {}, {}), boundary=100,
                          block_hash="0x" + "01" * 32, draws=[{"source": "rmisc"}], keep=None,
                          cap=32, horizon=64, armed=[4096, 8192])
    assert all(mc == 32 for _d, _c, mc in host.asked)     # max_channels passed through
    if exact:
        # the pre-fix host: the 8192 king loses the cut and the step re-pins
        assert "cut lost" in str(rec.get("error"))
        return
    assert rec["complete"] and set(rec["replies"]) >= {H, A, B}
    out = LD.run_retro(cfg=cfg, state=st, mode="enforce", boundary=100,
                       public_scores={"disguise_retro": rec}, king_d=B, state_path=sp)
    assert out["state"] == D.COMPLETE and not out.get("status_quo")


# ── lane B: M-B1, M-B3 ──────────────────────────────────────────────────────


def _done(ref):
    return {"state": D.COMPLETE, "survivor": ref, "steps": [], "passed": [], "failed": [A],
            "crowns": [A], "vacates": [], "genesis": ref}


def test_a_result_finished_inside_the_walls_join_is_decided(tmp_path, monkeypatch):
    """M-B1: an overdue thread that finishes once cancelled (inside the
    join) is read: its king's own fault fails that crown."""
    from cascade.laneb_arch import disguise as DR
    from cascade.shared.lane_b import LaneBState

    st = LaneBState()

    def run(p, snap, crowns, ref):
        d._my_bg()["cancel"].wait(10)
        return _done(ref)

    d = _lane_b_dispatcher(tmp_path, st, monkeypatch, cap=3, wall=4, run=run)
    for b in (1, 2, 3, 4):
        d.disguise_retro(b, None, None)
    d._retro_bg["bound_at"] = _time.monotonic() - 1.0
    d.disguise_retro(5, None, None)
    rec = DR.run_record(st)
    assert rec["state"] == DR.DECIDED and rec["failed"] == [A]


def test_one_liveness_read_never_sends_a_finished_result_to_the_wall(tmp_path, monkeypatch):
    """M-B1: the thread ends between what used to be two is_alive() reads."""
    from cascade.laneb_arch import disguise as DR
    from cascade.shared.lane_b import LaneBState

    st = LaneBState()
    d = _lane_b_dispatcher(tmp_path, st, monkeypatch, cap=3, wall=2, run=None)
    DR.begin(st, settlement=1, genesis="r" * 64)

    class Flip:
        def __init__(self):
            self.reads = 0

        def is_alive(self):
            self.reads += 1
            return self.reads == 1                       # alive once, then finished

        def join(self, t=None):
            pass

    d._retro_bg = {"thread": Flip(), "out": _done("r" * 64), "cancel": threading.Event(),
                   "bound_at": _time.monotonic() + 3600}
    for b in (2, 3):
        DR.wall_steps(DR.run_record(st), b)
    d.disguise_retro(4, None, None)
    rec = DR.run_record(st)
    assert rec["state"] == DR.DECIDED and rec["failed"] == [A]


def test_a_finished_lane_b_result_survives_a_restart(tmp_path, monkeypatch):
    """M-B3: the thread writes its COMPLETE result to the run record; a new
    dispatcher (a restart) decides it at the wall boundary."""
    from cascade.laneb_arch import disguise as DR
    from cascade.shared.lane_b import LaneBState

    st = LaneBState()
    d = _lane_b_dispatcher(tmp_path, st, monkeypatch, cap=3, wall=4,
                           run=lambda p, snap, crowns, ref: _done(ref))
    d.disguise_retro(1, None, None)
    d._retro_bg["thread"].join(5)
    assert DR.run_record(st)["finished_out"]["failed"] == [A]
    d2 = _lane_b_dispatcher(tmp_path, st, monkeypatch, cap=3, wall=4, run=None)
    for b in (2, 3, 4):
        DR.wall_steps(DR.run_record(st), b)
    d2.disguise_retro(5, None, None)
    rec = DR.run_record(st)
    assert rec["state"] == DR.DECIDED and rec["failed"] == [A]
    assert "finished_out" not in rec
