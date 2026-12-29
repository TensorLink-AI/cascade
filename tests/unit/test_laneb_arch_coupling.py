"""Lane B window independence, fixed (owner 2026-12-29 ~04:15 "fix the
check", :mod:`cascade.laneb_arch.coupling`): a singleton-audit mismatch only
flags a window; the pod confirms it in two new launches; routing-flip noise
is ``flip`` (no fault, no strike), ``systematic`` / ``gross`` is
``batch_coupled``; a sitting king's non-gross batch_coupled is a SOFT
strike. Torch-free (a fake sandbox plays the models)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cascade.laneb_arch import SLOT
from cascade.laneb_arch import coupling as C
from cascade.laneb_arch.config import ArchConfig, load_arch_config
from cascade.laneb_arch.crown import fold, vacate_reason
from cascade.laneb_arch.jobs import Ledger, job_key
from cascade.shared.lane_b import DomainWin, LaneBState

KA, E1, REF = "a" * 64, "1" * 64, "9" * 64


# ── the verdict (pure) ──────────────────────────────────────────────────────


def test_threshold_is_three_or_one_percent_of_the_audited():
    assert C.threshold(0) == C.threshold(45) == C.threshold(300) == 3
    assert C.threshold(301) == 4 and C.threshold(700) == 7


def test_clean_and_one_flip_are_not_coupled():
    assert C.classify([], audit_n=45, tol=1e-3)["verdict"] == C.CLEAN
    # a routing flip: the window differs once (2.4e-2, the honest max) and is
    # identical alone and in another composition
    rec = C.classify([{"i": 3, "d1": 2.4e-2, "d2": 0.0, "s_rel": 0.0}], audit_n=45, tol=1e-3)
    assert rec["verdict"] == C.FLIP and not C.coupled(rec)
    assert rec["windows"][0]["confirmed"] and not rec["windows"][0]["reproduced"]
    # even a flip that reproduces once, below gross_tol, is within the allowance
    rec = C.classify([{"i": 3, "d1": 2.4e-2, "d2": 2.4e-2, "s_rel": 0.0}], audit_n=45, tol=1e-3)
    assert rec["verdict"] == C.FLIP and rec["reproduced"] == 1 and rec["threshold"] == 3
    # two reproduced flips at ~700 audited windows: still noise (threshold 7)
    two = [{"i": i, "d1": 2e-2, "d2": 2e-2} for i in range(2)]
    assert C.classify(two, audit_n=700, tol=1e-3)["verdict"] == C.FLIP


def test_systematic_is_more_reproduced_windows_than_allowed():
    flags = [{"i": i, "d1": 0.05, "d2": 0.03, "s_rel": 0.0} for i in range(3)]
    rec = C.classify(flags, audit_n=45, tol=1e-3)
    assert rec["verdict"] == C.SYSTEMATIC and C.coupled(rec)
    # windows past the confirm cap count at the confirmed windows' rate
    flags = [{"i": i, "d1": 0.05, "d2": 0.03 if i == 0 else None} for i in range(4)]
    rec = C.classify(flags, audit_n=45, tol=1e-3)
    assert rec["confirmed"] == 1 and rec["reproduced_est"] == 4.0
    assert rec["verdict"] == C.SYSTEMATIC


def test_gross_is_a_reproduced_window_beyond_gross_tol_or_a_pattern_change():
    rec = C.classify([{"i": 0, "d1": 0.2, "d2": 0.15}], audit_n=45, tol=1e-3)
    assert rec["verdict"] == C.GROSS
    rec = C.classify([{"i": 0, "d1": 0.2, "d2": float("inf")}], audit_n=45, tol=1e-3)
    assert rec["verdict"] == C.GROSS and rec["windows"][0]["d2"] == "inf"
    json.dumps(rec, allow_nan=False)                   # the reply is written without NaN
    assert C.classify([], audit_n=0, tol=0, gross_reason="pattern")["verdict"] == C.GROSS
    # a large FIRST difference that does not reproduce is still a flip
    rec = C.classify([{"i": 0, "d1": 0.5, "d2": 0.0}], audit_n=45, tol=1e-3)
    assert rec["verdict"] == C.FLIP


def test_soft_king_fault_only_for_a_systematic_batch_coupled():
    sysrec = C.classify([{"i": i, "d1": .05, "d2": .03} for i in range(3)], audit_n=9, tol=1e-3)
    assert C.soft_king_fault({"ok": False, "code": "batch_coupled", "coupling": sysrec})
    gross = C.classify([], audit_n=0, tol=0, gross_reason="pattern")
    assert not C.soft_king_fault({"ok": False, "code": "batch_coupled", "coupling": gross})
    assert not C.soft_king_fault({"ok": False, "code": "batch_coupled"})     # legacy: hard
    assert not C.soft_king_fault({"ok": False, "code": "child_died", "coupling": sysrec})
    assert not C.soft_king_fault({"ok": True, "coupling": sysrec})


def test_window_ids_are_added_on_the_box():
    rec = C.classify([{"i": 1, "d1": 0.01, "d2": 0.0}], audit_n=9, tol=1e-3)
    out = C.with_window_ids(rec, [("live", {"window_id": "w0"}), ("public", {"window_id": "w1"})])
    assert out["windows"][0]["window_id"] == "w1" and out["windows"][0]["half"] == "public"
    assert C.with_window_ids(C.classify([], audit_n=9, tol=1e-3), []) is None


def test_other_batch_is_a_different_composition_of_the_same_horizon():
    from cascade.laneb_arch.pod_job import other_batch

    hz = [32] * 6 + [16] * 2
    batches = [[0, 1, 2], [3, 4, 5], [6, 7]]
    b = other_batch(1, batches, hz)
    assert 1 in b and set(b) != {0, 1, 2} and len(b) == 3 and all(hz[j] == 32 for j in b)
    b = other_batch(6, batches, hz)                       # no other batch of h=16
    assert b == [6, 7] or b == [7, 6]
    assert other_batch(0, [[0]], [32]) == [0]


# ── the pod (fake sandbox) ──────────────────────────────────────────────────


class _Model:
    """A sandboxed model. ``flip``: window ``w`` moves by 2 % whenever it is
    batched with exactly ``mates`` (a routing near-tie); ``coupled``: every
    batched window leans on its batch mean by this factor; ``nan_batched``: window ``w`` is NaN in
    a batch, finite alone (a finite-pattern change)."""

    launches: list = []

    def __init__(self, spec, *, flip=None, coupled=0.0, nan_batched=None):
        self.spec, self.flip, self.coupled, self.nan = spec, flip, coupled, nan_batched
        self.walls, self.peak_mb, self.audit_max_rel = [], 10, None
        self.report = {"unique_params": 1} if spec["which"] != "verify" else {
            "consistency": 0.0, "graph_state_elements": 1, "ablate": {}}
        _Model.launches.append(self)

    def forecast(self, hists, horizon, *, timeout=None, side=None, record_wall=True):
        if record_wall:
            self.walls.append(0.01)
        ids = [int(round(float(np.mean(h)) - 19.5)) // 10 for h in hists]
        mb = float(np.mean([np.mean(h) for h in hists]))
        rows = []
        for i, h in zip(ids, hists, strict=True):
            v = float(np.mean(h))
            if self.coupled and len(hists) > 1:
                v += float(self.coupled) * mb
            if self.flip and i == self.flip[0] and set(ids) == set(self.flip[1]):
                v *= 1.02
            r = np.full((int(horizon), 9), v)
            if self.nan is not None and i == self.nan and len(hists) > 1:
                r[0, 0] = np.nan
            rows.append(r)
        return np.stack(rows)

    def export(self, hists, horizon, side=None):
        return b"{}", {}

    def close(self):
        return 0


def _request(tmp_path, *, king=False, name="out"):
    from cascade.laneb_arch import pod_job

    hists = [np.arange(40.0) + 10 * i for i in range(8)]
    req = tmp_path / "req"
    for d in ("entry", "king") if king else ("entry",):
        (req / d).mkdir(parents=True, exist_ok=True)
        (req / d / "weights.safetensors").write_bytes(b"w")
    np.savez(req / "histories.npz", **{f"h{i}": h for i, h in enumerate(hists)})
    spec = {"schema": pod_job.REQUEST_SCHEMA, "job_key": "k1", "n": 8, "horizons": [32] * 8,
            "order": [[0, 1, 2], [3, 4, 5], [6, 7]], "smoke": [0, 2], "smoke_horizon": 32,
            "audit": [0, 4, 6], "audit_tol": 1e-3, "host_mem_cap_mb": 1024,
            "pyramid_sha256": "e" * 64, "base_moe": {}, "contexts": [512], "param_cap": 1,
            "ref": {"context": 512},
            "king": {"context": 512, "side_inputs": []} if king else None,
            "entry": {"context": 512, "side_inputs": []},
            "k_arch": 2.0, "batch_slack": 2.0, "min_batch_timeout": 60, "gpu_mem_cap_mb": 1,
            "verify": {"consistency_tol": 1e-3, "ablate_all_min": 0.1, "ablate_layer_min": 0.01,
                       "ablate_seed": 1}, "base": None}
    (req / "request.json").write_text(json.dumps(spec))
    return req, tmp_path / name


def _patch(monkeypatch, who, **kw):
    from cascade.laneb_arch import sandbox

    _Model.launches = []

    def launch(work, **k):
        spec = k["spec"]
        mine = spec["which"] == "entry" and (who == "entry") == (
            Path(k["model_dir"]).name == "entry")
        return _Model(spec, **(kw if mine else {}))

    monkeypatch.setattr(sandbox, "launch", launch)


def test_a_routing_flip_is_recorded_never_charged(tmp_path, monkeypatch):
    from cascade.laneb_arch import pod_job

    req, out = _request(tmp_path)
    _patch(monkeypatch, "entry", flip=(0, (0, 1, 2)))
    reply = pod_job.run_job(req, out, code_root=tmp_path)
    ent = reply["entry"]
    assert ent["ok"] is True, ent
    rec = ent["coupling"]
    assert rec["verdict"] == C.FLIP and rec["flagged"] == 1 and rec["reproduced"] == 0
    w = rec["windows"][0]
    assert w["i"] == 0 and w["kind"] == "audit" and w["phase"] == "main"
    assert w["d1"] > 1e-3 and w["d2"] == 0.0
    assert w["s_rel"] == 0.0 and w["b2_n"] == 3
    # main launch + the two confirm launches (+ the trusted ref)
    assert len([m for m in _Model.launches if m.spec["which"] == "entry"]) == 3
    json.loads((out / "reply.json").read_text())


def test_a_clean_entry_gets_no_confirm_launch(tmp_path, monkeypatch):
    from cascade.laneb_arch import pod_job

    req, out = _request(tmp_path)
    _patch(monkeypatch, "entry")
    reply = pod_job.run_job(req, out, code_root=tmp_path)
    assert reply["entry"]["ok"] and reply["entry"]["coupling"]["verdict"] == C.CLEAN
    assert len([m for m in _Model.launches if m.spec["which"] == "entry"]) == 1


def test_a_really_coupled_entry_is_still_a_charged_batch_coupled(tmp_path, monkeypatch):
    from cascade.laneb_arch import pod_job

    req, out = _request(tmp_path)
    _patch(monkeypatch, "entry", coupled=0.3)
    reply = pod_job.run_job(req, out, code_root=tmp_path)
    ent = reply["entry"]
    assert ent["ok"] is False and ent["code"] == "batch_coupled"
    assert ent["coupling"]["verdict"] in (C.SYSTEMATIC, C.GROSS)
    assert ent["coupling"]["reproduced"] == 3


def test_a_finite_pattern_change_is_gross_at_once(tmp_path, monkeypatch):
    from cascade.laneb_arch import pod_job

    req, out = _request(tmp_path)
    _patch(monkeypatch, "entry", nan_batched=4)
    reply = pod_job.run_job(req, out, code_root=tmp_path)
    ent = reply["entry"]
    assert ent["ok"] is False and ent["code"] == "batch_coupled"
    assert ent["coupling"]["verdict"] == C.GROSS and ent["coupling"]["gross_reason"]


def test_a_king_flip_keeps_the_king_as_the_bar(tmp_path, monkeypatch):
    from cascade.laneb_arch import pod_job

    req, out = _request(tmp_path, king=True)
    _patch(monkeypatch, "king", flip=(4, (3, 4, 5)))
    reply = pod_job.run_job(req, out, code_root=tmp_path)
    assert reply["king"]["ok"] is True and reply["king"]["coupling"]["verdict"] == C.FLIP
    assert reply["entry"]["ok"] is True                  # the job goes on: judged as usual


def test_a_systematic_king_is_a_soft_fault_a_gross_one_hard(tmp_path, monkeypatch):
    from cascade.laneb_arch import pod_job

    req, out = _request(tmp_path, king=True)
    _patch(monkeypatch, "king", coupled=0.005)          # mild: 5e-3 .. 8e-3 on every window
    reply = pod_job.run_job(req, out, code_root=tmp_path)
    assert reply["king"]["ok"] is False and C.soft_king_fault(reply["king"])
    assert reply["king"]["coupling"]["verdict"] == C.SYSTEMATIC
    req, out = _request(tmp_path, king=True, name="out2")
    _patch(monkeypatch, "king", nan_batched=0)
    reply = pod_job.run_job(req, out, code_root=tmp_path)
    assert reply["king"]["ok"] is False and not C.soft_king_fault(reply["king"])


# ── the box: strikes, the job record ────────────────────────────────────────


def _king_state():
    st = LaneBState()
    st.record(DomainWin(domain=SLOT, hotkey="hkA", uid=209, round_id="r", merge_block=100,
                        gen_ref="c", target_lcb=0.16, rebased_pointer=KA, king_pointer=REF,
                        targets=(SLOT,)))
    return st


def _fault(st, settlement, entry, *, soft, code="batch_coupled"):
    led = Ledger(st)
    k = job_key(settlement, entry, KA)
    led.ensure(k, hotkey="hk" + entry[0], uid=9, reveal_ts=5, king_kind="arch")
    led.start(k, max_attempts=3)
    led.bar_faulted(k, code, soft=soft, detail="d", coupling={"king": {"verdict": "x"}})
    return k


def test_soft_strikes_count_toward_bar_fault_strikes_hard_vacates_at_once():
    st = _king_state()
    k = _fault(st, 200, "2" * 64, soft=True)
    j = st.arch_jobs[k]
    assert j["status"] == "bar_fault" and j["soft"] and j["detail"] == "d" and j["coupling"]
    assert Ledger(st).bar_strikes(KA) == (0, 1)
    assert vacate_reason(st, strikes=3, recheck=False) is None      # one soft strike: held
    _fault(st, 300, "3" * 64, soft=True)
    _fault(st, 400, "4" * 64, soft=True)
    assert vacate_reason(st, strikes=3, recheck=False) == "king_window_faults_in_3_jobs"
    st = _king_state()
    _fault(st, 200, "2" * 64, soft=False)
    assert vacate_reason(st, strikes=3, recheck=False) == "king_could_not_run"


def test_the_box_keeps_the_numbers_window_ids_and_gpu_on_a_bar_fault():
    from cascade.laneb_arch.service import _bar_fault

    st = _king_state()
    led = Ledger(st)
    k = job_key(200, "2" * 64, KA)
    led.ensure(k, hotkey="hk2", uid=9, reveal_ts=5, king_kind="arch")
    led.start(k, max_attempts=3)
    st.arch_jobs[k]["pod"] = {"sku": "A6000"}
    rec = C.classify([{"i": i, "d1": .05, "d2": .03, "s_rel": 0.0} for i in range(3)],
                     audit_n=9, tol=1e-3)
    king = {"ok": False, "code": "batch_coupled", "detail": C.detail(rec), "coupling": rec}
    ordered = [("live", {"window_id": f"w{i}"}) for i in range(4)]
    assert _bar_fault(None, led, k, st.arch_jobs[k], king, ordered=ordered,
                      ident={"pod_gpu": "NVIDIA RTX A6000"}, outcome="bar_fault",
                      reply={"king": king}, slot="king") == "bar_fault"
    j = st.arch_jobs[k]
    assert j["status"] == "bar_fault" and j["error"] == "batch_coupled" and j["soft"] is True
    assert "systematic" in j["detail"]
    assert j["coupling"]["gpu"] == "NVIDIA RTX A6000" and j["coupling"]["sku"] == "A6000"
    assert [w["window_id"] for w in j["coupling"]["king"]["windows"]] == ["w0", "w1", "w2"]
    assert j["coupling"]["king"]["windows"][0]["d2"] == 0.03
    assert Ledger(st).bar_strikes(KA) == (0, 1)


def test_the_request_carries_the_thresholds_and_the_knobs_round_trip(tmp_path):
    c = ArchConfig()
    assert (c.coupled_gross_tol, c.coupled_max_fraction, c.coupled_min_windows) == (
        0.1, 0.01, 3)
    p = tmp_path / "laneb_arch.toml"
    p.write_text("[lane_b_arch]\ncoupled_gross_tol = 0.2\ncoupled_max_fraction = 0.1\n"
                 "coupled_min_windows = 5\n")
    got = load_arch_config(p)
    assert (got.coupled_gross_tol, got.coupled_max_fraction, got.coupled_min_windows) == (
        0.2, 0.1, 5)
    p.write_text(f"[lane_b_arch]\ncoupled_gross_tol = {got.coupled_gross_tol}\n"
                 f"coupled_max_fraction = {got.coupled_max_fraction}\n"
                 f"coupled_min_windows = {got.coupled_min_windows}\n")
    assert load_arch_config(p) == got
    for bad in ("coupled_gross_tol = 1e-4", "coupled_gross_tol = 2.0",
                "coupled_max_fraction = 0.9", 'coupled_max_fraction = "x"',
                "coupled_min_windows = 0", "coupled_min_windows = 2.5"):
        p.write_text(f"[lane_b_arch]\n{bad}\n")
        with pytest.raises(ValueError, match="coupled_"):
            load_arch_config(p)
    from cascade.laneb_arch.pod_job import coupling_terms

    assert coupling_terms({"audit_tol": 1e-3}) == {"tol": 1e-3, "gross_tol": 0.1,
                                                   "max_fraction": 0.01, "min_windows": 3}
    assert coupling_terms({"audit_tol": 1e-3, "coupled_gross_tol": 0.2,
                           "coupled_max_fraction": 0.1})["gross_tol"] == 0.2


def test_fold_with_a_soft_strike_keeps_the_king(tmp_path):
    from tests.unit.test_laneb_arch_reference import TERMS

    st = _king_state()
    _fault(st, 200, "2" * 64, soft=True)
    rows = fold(st, boundary=300, round_id="r2", lane_d_king_digest="", terms=TERMS,
                reference_digest=REF)
    assert rows == [] and st.wins[SLOT].rebased_pointer == KA


def test_a_faulted_or_flagged_reply_is_kept_beside_the_state(tmp_path):
    from types import SimpleNamespace

    from cascade.laneb_arch.service import _keep_reply, keep_reply_wanted

    clean = {"entry": {"ok": True, "coupling": {"verdict": "clean"}}, "king": None}
    assert not keep_reply_wanted(clean)
    flip = {"entry": {"ok": True, "coupling": {"verdict": "flip"}}}
    fault = {"king": {"ok": False, "code": "batch_coupled"}, "entry": {"ok": True}}
    assert keep_reply_wanted(flip) and keep_reply_wanted(fault)
    out = tmp_path / "out"
    out.mkdir()
    (out / "reply.json").write_text(json.dumps(fault))
    ctx = SimpleNamespace(extra={"reply_dir": str(tmp_path / "replies")})
    key = job_key(200, "2" * 64, KA)
    dest = _keep_reply(ctx, key, out)
    assert dest == tmp_path / "replies" / "200" / (key.replace(":", "_") + ".json")
    assert json.loads(dest.read_text()) == fault
    (out / "reply.json").write_text(json.dumps(clean))
    assert _keep_reply(ctx, job_key(300, "2" * 64, KA), out) is None
    assert _keep_reply(SimpleNamespace(extra={}), key, out) is None
