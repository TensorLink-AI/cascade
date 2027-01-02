"""Lane B v2 Track A job driver on fakes: the pod is always terminated, pod
faults are retried then abandoned, entry faults are charged losses, a bar
that cannot run is struck, a judged job re-attaches without a pod, planning
honours the eval delay, floors and the rate limit (torch-free, no network)."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import threading
from pathlib import Path

import numpy as np
import pytest

from cascade.laneb_arch import SLOT
from cascade.laneb_arch.artifact import write_entry_manifest
from cascade.laneb_arch.config import ArchConfig, ConsensusTerms
from cascade.laneb_arch.handshake import HELLO_SCHEMA
from cascade.laneb_arch.jobs import Ledger, defence_key, job_key
from cascade.laneb_arch.pod import PodHandle, PodInfraError
from cascade.laneb_arch.pod_job import REPLY_SCHEMA
from cascade.laneb_arch.service import ArchEntry, Bar, JobContext, plan_jobs, run_job
from cascade.laneb_arch.stats import pack
from cascade.shared.lane_b import LaneBState

H = 16
LEVELS = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
KD = "d" * 64
TERMS = ConsensusTerms(gain_margin=0.03, alpha=0.05, tau_domain=0.01, tau_public=0.01,
                       min_target_windows=20, min_target_clusters=4, bootstrap_B=300)
CFG = ArchConfig(live_windows=60, public_windows=24, batch_windows=16, smoke_windows=4,
                 max_attempts=2)
GIT, PKG = "a" * 40, "b" * 64


def _win(i: int, n: int, rng, public=False):
    hist = 10 + np.sin(np.arange(n) / 7.0) + rng.normal(0, 0.1, n)
    tgt = 10 + np.sin(np.arange(n, n + H) / 7.0) + rng.normal(0, 0.1, H)
    w = {"window_id": f"{'p' if public else 'l'}{i}", "source": f"s{i % 6}", "history": hist,
         "target": tgt, "seasonal_period": 1}
    if public:
        w["family"] = "f"
    return w


def _data():
    rng = np.random.default_rng(0)
    live = [_win(i, 256, rng) for i in range(60)]
    pub = [_win(i, 4100, rng, public=True) for i in range(24)]
    return live, pub


def _entry(root: Path) -> Path:
    (root / "model").mkdir(parents=True)
    (root / "model" / "__init__.py").write_text("def build_model(config, pyramid):\n"
                                                "    return None\n")
    (root / "config.json").write_text("{}")
    raw = json.dumps({"w": {"dtype": "BF16", "shape": [4], "data_offsets": [0, 8]}}).encode()
    (root / "weights.safetensors").write_bytes(len(raw).to_bytes(8, "little") + raw + b"\0" * 8)
    write_entry_manifest(root, context=4096, weights_dtype="BF16")
    return root


class FakeProvider:
    def __init__(self, fail_rent=False):
        self.rented, self.terminated, self.fail_rent = [], [], fail_rent

    def rent(self, *, sku, image, label):
        if self.fail_rent:
            raise RuntimeError("no capacity")
        h = PodHandle(pod_id=f"pod{len(self.rented)}", host="10.0.0.1", port=22)
        self.rented.append(h)
        return h

    def terminate(self, pod_id):
        self.terminated.append(pod_id)


class FakeTransport:
    """Plays the pod: forecasts from the pushed histories (bar noisy,
    entry near the truth), or the configured fault."""

    def __init__(self, pod, targets, mode):
        self.pod, self.targets, self.mode = pod, targets, mode
        self.req = None

    def push_code(self, bundle, head):
        pass

    def hello(self):
        if self.mode == "unreachable":
            raise PodInfraError("ssh rc=255")
        return {"schema": HELLO_SCHEMA, "git_head": GIT, "package_hash": PKG,
                "torch_build": "2.4.1+cu124/cuda-12.4", "gpu_model": "NVIDIA L40S",
                "n_gpus": 1, "credentials": [], "sandbox": "",
                "mem_limit_mb": 26624 if self.mode == "lowmem" else 65536}

    def push_dir(self, local, name):
        self.req = Path(local)

    def run_job(self, *, timeout):
        if self.mode == "ssh":
            raise PodInfraError("ssh rc=255")
        if self.mode == "pod_crash":
            # 2027-01-02 ceb8d7e7 dry run 2: the pod job died writing the
            # verifier's stage (an OSError on the pod's disk): run rc=1
            raise PodInfraError("run rc=1")

    def pull(self, local):
        spec = json.loads((self.req / "request.json").read_text())
        local.mkdir(parents=True, exist_ok=True)
        if self.mode == "box_enospc":
            raise OSError(28, "No space left on device")
        if self.mode == "no_reply":
            return
        reply = {"schema": REPLY_SCHEMA, "job_key": spec["job_key"]}
        arrays = {}
        if self.mode == "infra":
            reply["infra"] = "ref: sandbox_isolation_unavailable"
        elif self.mode == "infra_long":
            reply["infra"] = "ref: sandbox_isolation_unavailable: boot: " + "x" * 200 + " TAIL"
        elif self.mode == "bar_fault":
            reply["king"] = {"ok": False, "code": "child_died"}
        else:
            with np.load(self.req / "histories.npz") as z:
                hs = [z[f"h{i}"] for i in range(spec["n"])]
            self.hists = hs
            rng = np.random.default_rng(1)
            # every window at its own h (spec["horizons"]), (C, h) for a (C, L) one
            tg = [np.asarray(self.targets[hashlib.sha256(h.tobytes()).hexdigest()],
                             dtype=np.float64)[..., :hz]
                  for h, hz in zip(hs, spec["horizons"], strict=True)]

            def fc(noise, r):
                return [(np.where(np.isfinite(t), t, 10.0) + r.normal(0, noise, t.shape))[..., None]
                        + (LEVELS - .5) * .5 for t in tg]

            bar = fc(0.6, rng)
            ent = fc(0.05, rng)
            if self.mode == "entry_nan":
                ent[2][..., 3, 4] = np.nan
            reply["ref"] = {"ok": True, "walls": [1.0]}
            self.spec = spec
            if spec.get("king"):
                # the lane D king (ref): by default as noisy as the bar
                refn = 0.6 if self.mode != "beats_king_not_lane_d" else 0.02
                arrays_ref = pack(fc(refn, np.random.default_rng(2)))
            if spec.get("defence"):
                # entry slot = the arch king; bar = the lane D king
                kn = 0.6 if self.mode == "defence_lost" else 0.05
                ent = fc(kn, rng)
                bar = fc(0.2, rng)
            reply["entry"] = {"ok": self.mode not in ("entry_fault", "mixed"),
                              "code": "moe_immaterial",
                              "wall_ratio": 1.2, "worst_batch_ratio": 1.4, "peak_mb": 900,
                              "report": {"unique_params": 123}}
            if self.mode == "entry_nocode":
                reply["entry"] = {"ok": False}
            elif self.mode == "entry_infra_code":
                reply["entry"] = {"ok": False, "code": "sandbox_isolation_unavailable"}
            elif self.mode == "mixed":
                reply["infra"] = "entry: verifier: OSError: [Errno 28] No space left on device"
            reply["verify"] = {"consistency": 1e-4, "graph_state_elements": 120,
                               "ablate": {"all_experts_zero": 0.3,
                                          "blocks.1.ffn": {"experts_permuted": 0.01,
                                                           "router_zero": 0.02}}}
            arrays = {"bar_q": pack(bar), "entry_q": pack(ent)}
            if self.mode != "no_base":
                # the pinned base model (owner 2026-12-09 base-model score)
                arrays["base_q"] = pack(fc(0.3, np.random.default_rng(3)))
            if spec.get("king"):
                arrays["ref_q"] = arrays_ref
        (local / "reply.json").write_text(json.dumps(reply))
        if arrays:
            np.savez(local / "forecasts.npz", **arrays)


def _ctx(tmp_path, mode="ok", provider=None, king_kind="lane_d", defence=False):
    live, pub = _data()
    targets = {hashlib.sha256(np.asarray(w["history"], dtype=np.float64).tobytes()).hexdigest():
               w["target"] for w in live + pub}
    state = LaneBState()
    ref = tmp_path / "ref"
    ref.mkdir(parents=True, exist_ok=True)
    (ref / "config.json").write_text("{}")
    entry = _entry(tmp_path / "entry")
    bar = Bar(lane_d_digest=KD, lane_d_dir=ref, lane_d_context=4096, lane_d_reveal_ts=0)
    if king_kind == "arch":
        bar.arch_dir, bar.arch_context = _entry(tmp_path / "king"), 4096
    prov = provider or FakeProvider()
    ctx = JobContext(state=state, persist=lambda: None, cfg=CFG, terms=TERMS, bar=bar,
                     contexts=(4096,), horizon=H, base_moe={}, param_cap=10 ** 6,
                     pyramid_sha256="e" * 64, expected_git_head=GIT,
                     expected_package_hash=PKG, provider=prov,
                     transport=lambda pod: FakeTransport(pod, targets, mode),
                     code_bundle=lambda: (b"bundle", GIT), live=live, public=pub,
                     block_hash="0x" + "f" * 64, work=tmp_path,
                     extra={"entry_dir": entry})
    if defence:
        bar.arch_dir, bar.arch_context = _entry(tmp_path / "king"), 4096
        key = defence_key(9680400, "9" * 64, KD)
        Ledger(state).ensure(key, hotkey="hkK", uid=4, reveal_ts=100, king_kind="lane_d")
        return ctx, key, prov
    king = ("9" * 64) if king_kind == "arch" else KD
    key = job_key(9680400, "1" * 64, king)
    Ledger(state).ensure(key, hotkey="hk", uid=5, reveal_ts=100, king_kind=king_kind)
    return ctx, key, prov


def test_a_good_entry_is_judged_and_the_pod_terminated(tmp_path):
    ctx, key, prov = _ctx(tmp_path)
    assert run_job(ctx, key) == "judged"
    row = Ledger(ctx.state).get(key)["row"]
    assert row["domain"] == SLOT and row["passed"] is True and row["target_lcb"] >= 0.03
    assert row["pod_code_hash"] == PKG and row["image_digest"] == CFG.pod_image
    assert row["moe_verify"]["ablate_layer_min"] == 0.01 and row["code_hash"]
    assert prov.terminated == ["pod0"]
    assert Ledger(ctx.state).get(key)["pod"]["terminated"] is True


def test_an_entry_fault_is_a_charged_loss(tmp_path):
    for mode in ("entry_fault", "entry_nan"):
        ctx, key, prov = _ctx(tmp_path / mode, mode=mode)
        assert run_job(ctx, key) == "judged"
        row = Ledger(ctx.state).get(key)["row"]
        assert row["passed"] is False and row["guard_reason"].startswith("entry_fault:")
        assert prov.terminated == ["pod0"]
        assert run_job(ctx, key) == "judged"            # never re-run
        assert len(prov.rented) == 1


def _armed(ctx):
    """The hardened materialised external screen armed (enforce)."""
    ctx.cfg = dataclasses.replace(ctx.cfg, external_screen="enforce",
                                  external_screen_materialised=True)
    return ctx


def test_an_entry_fault_stays_a_charged_loss_with_the_materialised_screen_armed(tmp_path,
                                                                                monkeypatch):
    # 2027-01-02 dry run of ceb8d7e7: a faulted entry has no verifier report;
    # the screen ran first and failed it as infrastructure on every attempt
    from cascade.laneb_arch import service as S

    # the real screen: it would raise "no materialised report" for this reply
    ctx, key, prov = _ctx(tmp_path / "real", mode="entry_fault")
    _armed(ctx)
    assert run_job(ctx, key) == "judged"
    row = Ledger(ctx.state).get(key)["row"]
    assert row["passed"] is False and row["guard_reason"].startswith("entry_fault:")
    assert prov.terminated == ["pod0"] and len(prov.rented) == 1
    assert "external_screen_materialised" not in Ledger(ctx.state).get(key)
    # and it is never consulted for a faulted entry
    seen = []
    monkeypatch.setattr(S, "_materialised_screen",
                        lambda ctx, led, key, job, out: seen.append(key) or False)
    ctx, key, prov = _ctx(tmp_path / "spy", mode="entry_fault")
    _armed(ctx)
    assert run_job(ctx, key) == "judged" and seen == []


def test_a_clean_entry_still_goes_through_the_materialised_screen(tmp_path, monkeypatch):
    from cascade.laneb_arch import service as S

    seen = []
    monkeypatch.setattr(S, "_materialised_screen",
                        lambda ctx, led, key, job, out: seen.append(key) or False)
    ctx, key, prov = _ctx(tmp_path / "clear")
    _armed(ctx)
    assert run_job(ctx, key) == "judged" and seen == [key]
    assert Ledger(ctx.state).get(key)["row"]["passed"] is True
    # unchanged: a clean entry whose reply has no materialised report is ours
    monkeypatch.undo()
    ctx, key, prov = _ctx(tmp_path / "missing")
    _armed(ctx)
    assert run_job(ctx, key) == "failed"
    assert "materialised" in Ledger(ctx.state).get(key)["error"]


def test_entry_ran_clean_reads_the_reply(tmp_path):
    from cascade.laneb_arch.service import _entry_ran_clean

    def rep(d):
        (tmp_path / "reply.json").write_text(json.dumps(d))
        return _entry_ran_clean(tmp_path)

    assert rep({"entry": {"ok": True}}) is True
    assert rep({"entry": {"ok": True}, "king": {"ok": True}}) is True
    assert rep({"entry": {"ok": False, "code": "export_failed"}}) is False
    assert rep({"entry": {"ok": True}, "king": {"ok": False}}) is False
    assert rep({"infra": "entry: boot"}) is True               # the screen / _reply fail it
    (tmp_path / "reply.json").write_text("{")
    assert _entry_ran_clean(tmp_path) is True


# ── retry attribution (owner 2027-01-02): proven miner faults are charged,
# everything else is an uncharged infrastructure retry ─────────────────────


def _no_row(ctx, key):
    job = Ledger(ctx.state).get(key)
    return job.get("row") is None and Ledger(ctx.state).to_fold(10 ** 9) == []


def test_a_recorded_miner_fault_code_is_a_charged_loss(tmp_path):
    ctx, key, prov = _ctx(tmp_path, mode="entry_fault")        # entry.ok false + its code
    assert run_job(ctx, key) == "judged"
    row = Ledger(ctx.state).get(key)["row"]
    assert row["passed"] is False and row["guard_reason"] == "entry_fault:moe_immaterial"


def test_infrastructure_failures_are_uncharged_retries(tmp_path):
    # pod crash (incl. an OSError on the pod's disk), the box's own disk full
    # mid-pull, no reply at all, a pod infra reply: never a verdict row
    for mode in ("pod_crash", "box_enospc", "no_reply", "infra"):
        ctx, key, prov = _ctx(tmp_path / mode, mode=mode)
        assert run_job(ctx, key) == "failed", mode
        assert _no_row(ctx, key), mode
        assert prov.terminated == ["pod0"], mode
        assert run_job(ctx, key) == "abandoned", mode          # retried, then abandoned
        assert _no_row(ctx, key), mode


def test_a_missing_materialised_report_is_an_uncharged_retry(tmp_path):
    ctx, key, prov = _ctx(tmp_path, mode="ok")
    _armed(ctx)                          # a clean entry, the screen armed, no report
    assert run_job(ctx, key) == "failed"
    assert _no_row(ctx, key)


def test_ambiguous_or_mixed_replies_are_uncharged(tmp_path):
    # not ok without a recorded code; not ok with an infrastructure code; an
    # entry fault beside a pod infra record: none of them proves a miner fault
    for mode in ("entry_nocode", "entry_infra_code", "mixed"):
        ctx, key, prov = _ctx(tmp_path / mode, mode=mode)
        _armed(ctx)
        assert run_job(ctx, key) == "failed", mode
        assert _no_row(ctx, key), mode
    for mode in ("entry_nocode", "mixed"):                     # screen off: the same
        ctx, key, prov = _ctx(tmp_path / f"off_{mode}", mode=mode)
        assert run_job(ctx, key) == "failed", mode
        assert _no_row(ctx, key), mode


def test_proven_fault_code_reads_only_recorded_miner_codes():
    from cascade.laneb_arch.service import _proven_fault_code

    assert _proven_fault_code({"ok": False, "code": "too_slow"}) == "too_slow"
    assert _proven_fault_code({"ok": False, "code": " export_malformed "}) == "export_malformed"
    for ent in ({"ok": False}, {"ok": False, "code": ""}, {"ok": False, "code": None},
                {"ok": False, "code": 3}, {"ok": False, "code": "infra_pyramid"},
                {"ok": False, "code": "sandbox_isolation_unavailable"}):
        assert _proven_fault_code(ent) is None, ent


def test_an_already_judged_row_is_never_re_read(tmp_path):
    # no back-charging: a job judged before this change keeps its row as is
    ctx, key, prov = _ctx(tmp_path, mode="entry_fault")
    assert run_job(ctx, key) == "judged"
    before = json.dumps(Ledger(ctx.state).get(key)["row"], sort_keys=True)
    assert run_job(ctx, key) == "judged" and len(prov.rented) == 1
    assert json.dumps(Ledger(ctx.state).get(key)["row"], sort_keys=True) == before


# ── the judge pod's work-dir disk preflight (2027-01-02) ──────────────────


class _DiskTransport(FakeTransport):
    def __init__(self, pod, targets, mode, free, seen):
        super().__init__(pod, targets, mode)
        self.free, self.seen = free, seen

    def free_bytes(self):
        self.seen.append(self.pod.pod_id)
        return self.free

    def push_dir(self, local, name):
        self.seen.append(f"push:{name}")
        super().push_dir(local, name)


class _QuarantiningProvider(FakeProvider):
    def __init__(self):
        super().__init__()
        self.quarantined = []

    def quarantine(self, pod, why):
        self.quarantined.append((pod.pod_id, why))


def _disk_ctx(tmp_path, free, provider=None):
    ctx, key, prov = _ctx(tmp_path, provider=provider)
    targets, seen = ctx.transport(None).targets, []
    ctx.transport = lambda pod: _DiskTransport(pod, targets, "ok", free, seen)
    return ctx, key, prov, seen


def test_a_pod_whose_work_dir_cannot_hold_the_job_is_released_as_infra(tmp_path):
    prov = _QuarantiningProvider()
    ctx, key, _, seen = _disk_ctx(tmp_path, free=6 * 2 ** 30 // 1000, provider=prov)
    assert run_job(ctx, key) == "failed"
    job = Ledger(ctx.state).get(key)
    assert job.get("row") is None and "disk preflight" in job["error"]
    assert seen == ["pod0"]                              # nothing was pushed
    assert prov.terminated == ["pod0"] and prov.quarantined[0][0] == "pod0"
    assert "GiB free <" in prov.quarantined[0][1]
    # the next attempt rents another pod (an uncharged retry)
    assert run_job(ctx, key) == "abandoned" and len(prov.rented) == 2


def test_a_short_work_dir_without_a_quarantining_provider_marks_the_executor_bad(tmp_path):
    prov = MarkingProvider()
    ctx, key, _, seen = _disk_ctx(tmp_path, free=1, provider=prov)
    assert run_job(ctx, key) == "failed"
    assert prov.bad == ["pod0"] and prov.terminated == ["pod0"]


def test_a_work_dir_with_room_is_judged_as_before(tmp_path):
    ctx, key, prov, seen = _disk_ctx(tmp_path, free=1 << 40)
    assert run_job(ctx, key) == "judged"
    assert seen[0] == "pod0" and "push:req" in seen
    assert Ledger(ctx.state).get(key)["row"]["passed"] is True


def test_a_reattached_pod_is_not_preflighted(tmp_path):
    ctx, key, prov, seen = _disk_ctx(tmp_path, free=1)
    led = Ledger(ctx.state)
    led.start(key, max_attempts=2)
    led.stage(key, "run", **PodHandle(pod_id="old", host="h", port=22).record())
    assert run_job(ctx, key) == "judged"
    assert "old" not in seen and prov.rented == []


def test_workdir_need_is_twice_the_request_reply_and_code(tmp_path):
    from cascade.laneb_arch import service as S

    ctx, key, prov, seen = _disk_ctx(tmp_path, free=1 << 40)
    assert run_job(ctx, key) == "judged"
    req = tmp_path / "req_copy"
    req.mkdir()
    np.savez(req / "histories.npz", h0=np.zeros((1, 4096)), h1=np.zeros(300))
    (req / "request.json").write_text(json.dumps({"horizons": [64, 16]}))
    req_b = sum(f.stat().st_size for f in req.rglob("*") if f.is_file())
    assert S.workdir_need_bytes(req) == int(2.0 * (req_b + S.job_reply_bytes(req)
                                                   + S.WORKDIR_CODE_BYTES))


def test_pod_faults_are_retried_then_abandoned_every_pod_terminated(tmp_path):
    for mode in ("infra", "ssh"):
        ctx, key, prov = _ctx(tmp_path / mode, mode=mode)
        assert run_job(ctx, key) == "failed"
        assert run_job(ctx, key) == "abandoned"
        assert prov.terminated == ["pod0", "pod1"]
        assert Ledger(ctx.state).to_fold(10 ** 9) == []


def test_a_pod_failure_logs_its_full_reason(tmp_path, caplog):
    # 2026-12-13 dry run: the event line cut the boot error at 120 chars, so
    # WHICH mount failed was unreadable; the warning carries the whole reason
    ctx, key, prov = _ctx(tmp_path, mode="infra_long")
    with caplog.at_level(logging.WARNING, logger="cascade.laneb_arch"):
        assert run_job(ctx, key) == "failed"
    assert any("TAIL" in r.getMessage() for r in caplog.records)


class MarkingProvider(FakeProvider):
    def __init__(self):
        super().__init__()
        self.bad = []

    def mark_bad(self, pod_id):
        self.bad.append(pod_id)


def test_a_pod_refused_or_unreachable_before_work_marks_its_executor_bad(tmp_path):
    """2026-12-22 dry run: host_memory refusals on cheap A100s; the retry must
    not land on the same executor."""
    for mode in ("lowmem", "unreachable"):
        prov = MarkingProvider()
        ctx, key, _ = _ctx(tmp_path / mode, mode=mode, provider=prov)
        assert run_job(ctx, key) == "failed"
        assert prov.bad == ["pod0"] and prov.terminated == ["pod0"]
    prov = MarkingProvider()                                 # a job-level fault is not the host's
    ctx, key, _ = _ctx(tmp_path / "ssh", mode="ssh", provider=prov)
    assert run_job(ctx, key) == "failed" and prov.bad == []


def test_a_rental_failure_rents_nothing_to_terminate(tmp_path):
    ctx, key, prov = _ctx(tmp_path, provider=FakeProvider(fail_rent=True))
    assert run_job(ctx, key) == "failed"
    assert prov.terminated == []


def test_an_arch_king_that_cannot_run_is_a_bar_fault(tmp_path):
    ctx, key, prov = _ctx(tmp_path, mode="bar_fault", king_kind="arch")
    assert run_job(ctx, key) == "bar_fault"
    assert prov.terminated == ["pod0"]


def test_a_refused_artifact_rents_no_pod(tmp_path):
    ctx, key, prov = _ctx(tmp_path)
    (ctx.extra["entry_dir"] / "config.json").write_text('{"tampered": 1}')
    assert run_job(ctx, key) == "refused"
    assert prov.rented == []


def test_a_restart_reattaches_to_the_recorded_pod(tmp_path):
    ctx, key, prov = _ctx(tmp_path)
    led = Ledger(ctx.state)
    led.start(key, max_attempts=2)
    led.stage(key, "run", **PodHandle(pod_id="old", host="h", port=22).record())
    assert run_job(ctx, key) == "judged"
    assert prov.rented == [] and prov.terminated == ["old"]


def test_plan_honours_delay_floors_and_rate_limit(tmp_path):
    live, _ = _data()
    st = LaneBState()
    bar = Bar(lane_d_digest=KD, lane_d_dir=tmp_path, lane_d_context=4096, lane_d_reveal_ts=0)
    e1 = ArchEntry("h1", "c1", 1, 1000, tmp_path, "1" * 64)
    e2 = ArchEntry("h1", "c1", 1, 1001, tmp_path, "2" * 64)          # same hotkey
    e3 = ArchEntry("h3", "c3", 3, 10 ** 9, tmp_path, "3" * 64)       # too fresh
    keys = plan_jobs(st, [e1, e2, e3], settlement=9680400, boundary_ts=1000 + 25 * 3600,
                     block_hash="0x1", bar=bar, cfg=CFG, terms=TERMS,
                     live_for=lambda e, t: live)
    assert keys == [job_key(9680400, "1" * 64, KD)]
    few = plan_jobs(LaneBState(), [e1], settlement=9680400, boundary_ts=1000 + 25 * 3600,
                    block_hash="0x1", bar=bar, cfg=CFG, terms=TERMS,
                    live_for=lambda e, t: live[:5])
    assert few == []
    no_bond = plan_jobs(LaneBState(), [e1], settlement=9680400, boundary_ts=1000 + 25 * 3600,
                        block_hash="0x1", bar=bar, cfg=CFG, terms=TERMS,
                        live_for=lambda e, t: live, bond_ok=lambda e: False)
    assert no_bond == []


# ── owner decisions 2026-12-09 ──────────────────────────────────────────────


def test_an_entry_against_the_arch_king_must_also_beat_the_lane_d_king(tmp_path):
    ctx, key, _ = _ctx(tmp_path / "a", king_kind="arch")
    assert run_job(ctx, key) == "judged"
    row = Ledger(ctx.state).get(key)["row"]
    assert row["passed"] and row["lcb_vs_arch"] >= 0.03 and row["lcb_vs_lane_d"] >= 0.03
    assert row["target_lcb"] == min(row["lcb_vs_arch"], row["lcb_vs_lane_d"])
    assert row["lane_d_digest"] == KD
    ctx, key, _ = _ctx(tmp_path / "b", mode="beats_king_not_lane_d", king_kind="arch")
    assert run_job(ctx, key) == "judged"
    row = Ledger(ctx.state).get(key)["row"]
    assert row["lcb_vs_arch"] >= 0.03 and not row["passed"]


def test_the_defence_job_rechecks_the_king_against_lane_d(tmp_path):
    for mode, lost in (("ok", False), ("defence_lost", True)):
        ctx, key, prov = _ctx(tmp_path / mode, mode=mode, defence=True)
        assert run_job(ctx, key) == "judged"
        job = Ledger(ctx.state).get(key)
        assert job["role"] == "defence" and job["row"]["lost"] is lost
        assert prov.terminated == ["pod0"]


def test_request_carries_audit_and_one_window_per_series_and_no_targets(tmp_path):
    ctx, key, _ = _ctx(tmp_path)
    seen = {}
    real = ctx.transport

    def spy(pod):
        tr = real(pod)
        orig = tr.push_dir

        def push_dir(local, name):
            spec = json.loads((Path(local) / "request.json").read_text())
            seen["spec"] = spec
            seen["files"] = sorted(p.name for p in Path(local).iterdir())
            with np.load(Path(local) / "histories.npz") as z:
                seen["hists"] = [z[k] for k in z.files]
            orig(local, name)
        tr.push_dir = push_dir
        return tr

    ctx.transport = spy
    assert run_job(ctx, key) == "judged"
    spec = seen["spec"]
    assert spec["audit"] and spec["audit_tol"] == CFG.singleton_tol
    assert "side.json" not in seen["files"]                 # a /1 entry: no side request
    targets = [np.asarray(w["target"]) for w in ctx.live + ctx.public]
    for h in seen["hists"]:
        for t in targets:
            assert not (h.size >= t.size and np.allclose(h[-t.size:], t))
    row = Ledger(ctx.state).get(key)["row"]
    assert row["audit_n"] == len(spec["audit"]) and row["pool_sha256"] == ""


def test_request_carries_the_pinned_base_model_for_the_pod(tmp_path):
    """Owner 2026-12-10 (option A): the pod runs the base model in its own
    pinned runtime, so the request carries the base_model pin."""
    from dataclasses import replace

    base = {"repo": "amazon/chronos-3-tiny", "files": {"config.json": "a" * 64,
                                                      "model.safetensors": "b" * 64},
            "runtime": "ghcr.io/x/laneb-base@sha256:" + "c" * 64, "license": "Apache-2.0"}
    ctx, key, _ = _ctx(tmp_path)
    ctx.cfg = replace(CFG, base_model=base)
    seen = {}
    real = ctx.transport

    def spy(pod):
        tr = real(pod)
        orig = tr.push_dir

        def push_dir(local, name):
            seen["spec"] = json.loads((Path(local) / "request.json").read_text())
            orig(local, name)
        tr.push_dir = push_dir
        return tr

    ctx.transport = spy
    assert run_job(ctx, key) == "judged"
    assert seen["spec"]["base"] == base
    ctx2, key2, _ = _ctx(tmp_path / "b")
    ctx2.cfg = replace(CFG, statistic="log_ratio", base_model=base)
    seen.clear()
    real2 = ctx2.transport

    def spy2(pod):
        tr = real2(pod)
        orig = tr.push_dir

        def push_dir(local, name):
            seen["spec"] = json.loads((Path(local) / "request.json").read_text())
            orig(local, name)
        tr.push_dir = push_dir
        return tr

    ctx2.transport = spy2
    run_job(ctx2, key2)
    assert seen["spec"]["base"] is None                   # old statistic: no base run


def test_a_drifted_draw_is_a_hard_fail_never_a_verdict(tmp_path):
    ctx, key, prov = _ctx(tmp_path)
    Ledger(ctx.state).get(key)["pins"] = {"window_ids_sha256": "0" * 64, "pool_sha256": ""}
    assert run_job(ctx, key) == "failed"
    assert prov.rented == []


def test_a_side_entry_ships_a_leak_safe_side_request(tmp_path):
    ctx, key, _ = _ctx(tmp_path)
    e = ctx.extra["entry_dir"]
    write_entry_manifest(e, context=4096, weights_dtype="BF16", fmt="laneb-arch/2",
                         side_inputs=["calendar/1", "graph/1"])
    for i, w in enumerate(ctx.live):
        w.update(freq="H", min_target_ts=1_796_547_600 + 3600 * (i % 3), pool_series_id=f"ps{i}")
    got = {}
    real = ctx.transport

    def spy(pod):
        tr = real(pod)
        orig = tr.push_dir

        def push_dir(local, name):
            got["side"] = json.loads((Path(local) / "side.json").read_text())
            got["spec"] = json.loads((Path(local) / "request.json").read_text())
            orig(local, name)
        tr.push_dir = push_dir
        return tr

    ctx.transport = spy
    assert run_job(ctx, key) == "judged"
    side, spec = got["side"], got["spec"]
    assert side["channels"] == ["calendar/1", "graph/1"]
    assert spec["entry"]["side_inputs"] == ["calendar/1", "graph/1"]
    by = {}
    for c, a in zip(side["cohort"], side["anchor_ts"], strict=True):
        if c >= 0:
            by.setdefault(c, set()).add(a)
    assert by and all(len(v) == 1 for v in by.values())      # aligned cuts only
    row = Ledger(ctx.state).get(key)["row"]
    assert row["side_schema"] == "laneb-side/1" and row["side_pins_sha256"]


def test_plan_pins_the_draw_and_plans_the_defence(tmp_path):
    from cascade.shared.lane_b import DomainWin

    live, _ = _data()
    st = LaneBState()
    st.record(DomainWin(domain=SLOT, hotkey="hkK", uid=4, round_id="r", merge_block=1,
                        gen_ref="c", target_lcb=0.05, rebased_pointer="9" * 64,
                        king_pointer=KD, targets=(SLOT,)))
    bar = Bar(lane_d_digest=KD, lane_d_dir=tmp_path, lane_d_context=4096, lane_d_reveal_ts=0,
              arch_dir=tmp_path, arch_context=4096, arch_reveal_ts=500)
    e1 = ArchEntry("h1", "c1", 1, 1000, tmp_path, "1" * 64)
    keys = plan_jobs(st, [e1], settlement=9680400, boundary_ts=1000 + 25 * 3600,
                     block_hash="0x1", bar=bar, cfg=CFG, terms=TERMS,
                     live_for=lambda e, t: live, pool_sha256="p" * 64, param_cap=777,
                     lane_d_params=700, defence_live=live, king_hotkey="hkK", king_uid=4)
    dk = defence_key(9680400, "9" * 64, KD)
    assert keys == [dk, job_key(9680400, "1" * 64, "9" * 64)]
    led = Ledger(st)
    pins = led.get(keys[1])["pins"]
    assert pins["pool_sha256"] == "p" * 64 and pins["param_cap"] == 777
    assert pins["window_ids_sha256"] and isinstance(pins["draw_seed"], int)
    assert led.get(dk)["role"] == "defence" and led.open_for(hotkey="hkK") == 0


def test_base_skill_rows_name_the_statistic_and_a_missing_base_is_retried(tmp_path):
    """Owner 2026-12-09: rows are scored in base-model units and say so; a pod
    that returns no base forecasts is our fault (retried), never the old
    statistic and never a charged loss."""
    ctx, key, prov = _ctx(tmp_path / "ok")
    assert run_job(ctx, key) == "judged"
    row = Ledger(ctx.state).get(key)["row"]
    assert row["statistic"] == "base_skill"
    ctx, key, prov = _ctx(tmp_path / "nb", mode="no_base")
    assert run_job(ctx, key) != "judged"
    j = Ledger(ctx.state).get(key)
    assert "row" not in j or j.get("row") is None
    assert "base_q" in str(j.get("last_error") or j.get("error") or j)


def test_push_dir_streams_tar_into_ssh_never_buffers(tmp_path):
    """A job dir holds two ~2.5 GB weight files: push_dir pipes tar into ssh
    (one bash pipeline) instead of reading the tar into box memory."""
    import subprocess

    from cascade.laneb_arch.pod import PodInfraError, Transport

    (tmp_path / "w.bin").write_bytes(b"x")
    seen = []

    def run(argv, **kw):
        seen.append((argv, kw))
        return subprocess.CompletedProcess(argv, 0, b"", b"")

    tr = Transport(PodHandle(pod_id="p", host="h", port=22), run=run)
    tr.push_dir(tmp_path, "req")
    (argv, kw), = seen
    assert argv[:2] == ["bash", "-c"]
    assert "pipefail" in argv[2] and "tar -C" in argv[2] and "| ssh " in argv[2]
    assert "tar -C /" in argv[2].split("| ssh ", 1)[1].replace("'", "")
    assert kw.get("input") is None

    def bad(argv, **kw):
        return subprocess.CompletedProcess(argv, 1, b"", b"")

    with pytest.raises(PodInfraError):
        Transport(PodHandle(pod_id="p", host="h", port=22), run=bad).push_dir(tmp_path, "req")


def test_job_staging_hardlinks_weights(tmp_path):
    from cascade.laneb_arch.service import _place

    src = tmp_path / "a"
    src.write_bytes(b"w")
    _place(src, tmp_path / "b")
    assert (tmp_path / "b").read_bytes() == b"w"
    assert os.stat(src).st_ino == os.stat(tmp_path / "b").st_ino


# ── owner 2026-12-11: windows judged like lane D (per-window h, (C, L)) ──────


def _band_win(i: int, n: int, rng, public=False):
    h, c = (32, 64, 480)[i % 3], (1, 1, 2, 3)[i % 4]
    t = np.arange(n + h) / 7.0
    rows = np.stack([10 + k + np.sin(t + k) + rng.normal(0, 0.1, t.size) for k in range(c)])
    hist, tgt = (rows[0, :n], rows[0, n:]) if c == 1 else (rows[:, :n], rows[:, n:])
    w = {"window_id": f"{'p' if public else 'l'}{i}", "source": f"s{i % 6}", "history": hist,
         "target": tgt, "h": h, "band": ("short", "medium", "long")[i % 3],
         "seasonal_period": 1}
    if public:
        w.update(family="f", pool_series_id=f"pub:{i}")
    return w


def test_a_ragged_multichannel_job_is_judged_like_lane_d(tmp_path):
    ctx, key, prov = _ctx(tmp_path)
    rng = np.random.default_rng(5)
    ctx.live = [_band_win(i, 512, rng) for i in range(60)]
    ctx.public = [_band_win(i, 4100, rng, public=True) for i in range(24)]
    targets = {hashlib.sha256(np.asarray(w["history"], dtype=np.float64).tobytes()).hexdigest():
               w["target"] for w in ctx.live + ctx.public}
    seen = {}

    def transport(pod):
        tr = FakeTransport(pod, targets, "ok")
        orig = tr.push_dir

        def push_dir(local, name):
            seen["spec"] = json.loads((Path(local) / "request.json").read_text())
            with np.load(Path(local) / "histories.npz") as z:
                seen["hists"] = [z[f"h{i}"] for i in range(seen["spec"]["n"])]
            orig(local, name)
        tr.push_dir = push_dir
        return tr

    ctx.transport = transport
    assert run_job(ctx, key) == "judged"
    row = Ledger(ctx.state).get(key)["row"]
    assert row["passed"] is True and row["n_public"] == 24 and row["n_live"] >= 20
    spec, hs = seen["spec"], seen["hists"]
    hz = spec["horizons"]
    assert sorted(set(hz)) == [32, 64, 480] and "horizon" not in spec
    assert all(len({hz[i] for i in b}) == 1 and len(b) <= CFG.batch_windows
               for b in spec["order"])
    assert sorted(i for b in spec["order"] for i in b) == list(range(spec["n"]))
    assert any(h.ndim == 2 for h in hs)                      # (C, L) windows travel 2-D
    sm = spec["smoke"]
    assert len(sm) == CFG.smoke_windows
    assert all(hs[i].ndim == 1 and hz[i] == spec["smoke_horizon"] for i in sm)


def test_multichannel_public_windows_are_drawn():
    """The old ``ndim == 1`` public filter is gone: lane D's public half is
    multichannel."""
    from cascade.laneb_arch.windows import draw

    rng = np.random.default_rng(0)
    pub = [_band_win(i, 300, rng, public=True) for i in range(24)]
    got = draw(pub, 24, seed=1, per_source_cap=1.0)
    assert len(got) == 24 and any(np.ndim(w["history"]) == 2 for w in got)


def test_h_batches_and_smoke_windows():
    from cascade.laneb_arch.service import h_batches, smoke_windows

    hz = [64, 32, 64, 32, 32, 480, 64]
    assert h_batches(hz, 2) == [[1, 3], [4], [0, 2], [6], [5]]
    uni, two = np.zeros(10), np.zeros((2, 10))
    ordered = [("public", {"history": uni}), ("public", {"history": two}),
               ("live", {"history": uni}), ("public", {"history": uni}),
               ("public", {"history": np.zeros(4)}), ("public", {"history": uni})]
    sm, h = smoke_windows(ordered, [32, 32, 32, 64, 64, 64], context=8, k=4)
    assert (sm, h) == ([3, 5], 64)                            # most windows at one h
    assert smoke_windows(ordered[:3], [32, 32, 32], context=8, k=4) == ([0], 32)
    assert smoke_windows([("live", {"history": uni})], [32], context=8, k=4) == ([], None)


class _TrackingLock:
    """The box lock: records how many jobs hold it at once."""

    def __init__(self):
        self._lock = threading.Lock()
        self.holders = self.peak = self.entered = 0

    def __enter__(self):
        self._lock.acquire()
        self.holders += 1
        self.entered += 1
        self.peak = max(self.peak, self.holders)
        return self

    def __exit__(self, *exc):
        self.holders -= 1
        self._lock.release()
        return False


def test_parallel_jobs_run_pods_together_but_score_one_at_a_time(tmp_path):
    """2026-12-23: a boundary's jobs run in parallel on their own pods; the
    box-side request build and the scoring hold one box lock (4 cores /
    7 GB), so N pods never multiply the box's RSS. Owner 2026-12-30: the pull
    is streamed to disk and every reply is read per window, so pulls run
    together OUTSIDE the lock (a slow pull never queues the others)."""
    box = _TrackingLock()
    on_pod = threading.Barrier(3, timeout=20)
    seen_locked = []

    class PodSide(FakeTransport):
        def run_job(self, *, timeout):
            on_pod.wait()                      # all three pods run at the same time
            super().run_job(timeout=timeout)

        def pull(self, local):
            seen_locked.append(box.holders == 1)
            super().pull(local)

    runs = []
    for i in range(3):
        ctx, key, prov = _ctx(tmp_path / f"j{i}")
        targets = ctx.transport(None).targets
        ctx.transport = lambda pod, t=targets: PodSide(pod, t, "ok")
        ctx.box_lock = box
        runs.append((ctx, key, prov))
    out = [None] * 3

    def go(i):
        ctx, key, _p = runs[i]
        out[i] = run_job(ctx, key)

    ts = [threading.Thread(target=go, args=(i,)) for i in range(3)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(60)
    assert out == ["judged"] * 3
    assert box.peak == 1 and box.entered == 6           # request + score, per job
    assert seen_locked == [False] * 3
    assert all(p.terminated == ["pod0"] for _c, _k, p in runs)


def _scrub_order(ctx, prov, *, fail=False):
    """Record scrub / terminate calls in order (owner 2026-12-26)."""
    order = []
    base = ctx.transport

    def transport(pod):
        t = base(pod)

        def scrub():
            order.append(("scrub", pod.pod_id))
            if fail:
                raise PodInfraError("ssh rc=255")
        t.scrub = scrub
        return t

    ctx.transport = transport
    orig = prov.terminate

    def terminate(pod_id):
        order.append(("terminate", pod_id))
        orig(pod_id)
    prov.terminate = terminate
    return order


@pytest.mark.parametrize("mode", ["ok", "ssh", "infra"])
def test_the_judge_pod_is_scrubbed_after_the_pull_before_terminate(tmp_path, mode):
    """Owner 2026-12-26: the entry and any private king files leave the judge
    pod before it is terminated, whatever the job's outcome."""
    ctx, key, prov = _ctx(tmp_path, mode=mode)
    order = _scrub_order(ctx, prov)
    run_job(ctx, key)
    assert order == [("scrub", "pod0"), ("terminate", "pod0")]


def test_a_failed_scrub_never_blocks_the_terminate(tmp_path, caplog):
    ctx, key, prov = _ctx(tmp_path)
    order = _scrub_order(ctx, prov, fail=True)
    with caplog.at_level("WARNING", logger="cascade.laneb_arch"):
        assert run_job(ctx, key) == "judged"
    assert order == [("scrub", "pod0"), ("terminate", "pod0")]
    assert prov.terminated == ["pod0"]
    assert any("stage=scrub status=fail" in r.getMessage() for r in caplog.records)


def test_the_scrub_command_removes_the_entry_king_and_stages(tmp_path):
    import subprocess

    from cascade.laneb_arch.pod import Transport

    seen = []

    def run(argv, **kw):
        seen.append(argv)
        return subprocess.CompletedProcess(argv, 0, b"", b"")

    Transport(PodHandle(pod_id="p", host="h", port=22), run=run).scrub()
    (argv,) = seen
    assert argv[0] == "ssh" and argv[-1] == (
        "rm -rf /workspace/laneb_arch/req /workspace/laneb_arch/out "
        "/workspace/laneb_arch/bench /workspace/laneb_arch/score "
        "/workspace/laneb_arch/score_out /workspace/laneb_arch/run "
        "/tmp/_laneb_arch_* /tmp/laneb-base-*")


# ── augmentation guard ("edge retention", owner 2026-12-26 + red team) ─────

AUG_KW = {"aug_windows": 40, "aug_min_windows": 20, "public_suites": ("gift",)}


def _hk(a) -> str:
    return hashlib.sha256(np.asarray(a, dtype=np.float64).tobytes()).hexdigest()


def _aug_ctx(tmp_path, monkeypatch, *, mode, memoriser=False, king_kind="lane_d", **kw):
    """A job with the guard in ``mode`` and 60 extra public candidates (the
    withheld twins come from them). The fake pod forecasts every window
    around its true target; a ``memoriser`` entry is near-perfect on the
    public half only (it memorised it) and exactly the bar elsewhere (live
    and aug windows), so its edge does not survive the augmentation."""
    from dataclasses import replace

    import cascade.laneb_arch.config as C
    import cascade.laneb_arch.service as S

    monkeypatch.setattr(C, "AUG_MIN_PUBLIC", 16)        # the test suite is small
    ctx, key, prov = _ctx(tmp_path, king_kind=king_kind)
    ctx.cfg = replace(CFG, aug_guard_mode=mode, **{**AUG_KW, **kw})
    rng = np.random.default_rng(7)
    extra = [_win(100 + i, 4100, rng, public=True) for i in range(60)]
    ctx.public = list(ctx.public) + extra
    targets = ctx.transport(None).targets
    for w in extra:
        targets[_hk(w["history"])] = w["target"]
    seen = {"made": [], "parents": [], "partners": []}
    real = S.augment_windows

    def spy(parents, partners, **k):
        out = real(parents, partners, **k)
        seen["parents"] = [w["window_id"] for w in parents]
        seen["partners"] = [w["window_id"] for w in partners]
        for w in out:
            targets[_hk(w["history"])] = w["target"]
            seen["made"].append({"id": w["window_id"], "history": np.array(w["history"]),
                                 "target": np.array(w["target"]), "parent": w["parent"]})
        return out

    monkeypatch.setattr(S, "augment_windows", spy)
    if memoriser:
        _memorise(ctx, {_hk(w["history"]) for w in ctx.public})
    return ctx, key, prov, seen


def _memorise(ctx, public_hashes):
    """The entry's forecasts = the bar's on every window that is not a
    (memorised) public original."""
    from cascade.laneb_arch.stats import unpack, window_shapes

    real = ctx.transport

    def spy(pod):
        tr = real(pod)
        orig = tr.pull

        def pull(local):
            orig(local)
            spec = tr.spec
            hs = tr.hists
            shapes = window_shapes([{"history": h, "h": z}
                                    for h, z in zip(hs, spec["horizons"], strict=True)])
            with np.load(local / "forecasts.npz") as z:
                arrays = {k: np.array(z[k]) for k in z.files}
            bar, ent = unpack(arrays["bar_q"], shapes), unpack(arrays["entry_q"], shapes)
            for i, h in enumerate(hs):
                if _hk(h) not in public_hashes:
                    ent[i] = bar[i]
            arrays["entry_q"] = pack(ent)
            np.savez(local / "forecasts.npz", **arrays)
        tr.pull = pull
        return tr

    ctx.transport = spy


def _spy_request(ctx, seen):
    real = ctx.transport

    def spy(pod):
        tr = real(pod)
        orig = tr.push_dir

        def push_dir(local, name):
            seen["spec"] = json.loads((Path(local) / "request.json").read_text())
            with np.load(Path(local) / "histories.npz") as z:
                seen["hists"] = [z[k] for k in z.files]
            orig(local, name)
        tr.push_dir = push_dir
        return tr

    ctx.transport = spy


def test_off_adds_no_aug_window_and_no_row_field(tmp_path):
    ctx, key, _ = _ctx(tmp_path)
    assert ctx.cfg.aug_guard_mode == "off"
    seen = {}
    _spy_request(ctx, seen)
    assert run_job(ctx, key) == "judged"
    assert "fresh" not in seen["spec"] and seen["spec"]["audit"]
    row = Ledger(ctx.state).get(key)["row"]
    assert not [k for k in row if k.startswith("aug") or k == "king_aug_guard"]


def test_shadow_never_changes_passed(tmp_path, monkeypatch):
    from cascade.laneb_arch.stats import frozen_row_problem

    ctx, key, _, seen = _aug_ctx(tmp_path, monkeypatch, mode="shadow", memoriser=True)
    assert run_job(ctx, key) == "judged"
    row = Ledger(ctx.state).get(key)["row"]
    g = row["aug_guard"]
    assert g["mode"] == "shadow" and g["ok"] is False
    assert g["aug_combined_lcb"] < 0.03 <= row["target_lcb"]
    assert row["passed"] is True and "aug" not in row["guard_reason"]
    assert row["king_aug_guard"] is None                  # the slot is vacant
    assert row["aug_n"] == len(seen["made"]) == 40 == g["n_aug"]
    assert g["credit"] == min(g["x_public"], g["x_aug"] / 0.85)
    assert set(g["by_family"]) <= {"tsmix", "tirex", "mvmix"} and g["by_family"]
    assert g["by_transform"] == g["by_family"]            # one family per copy (2026-12-28)
    assert frozen_row_problem(row, TERMS) is None
    json.dumps(row, allow_nan=False)


def test_enforce_turns_a_memoriser_pass_into_a_fail(tmp_path, monkeypatch):
    from cascade.laneb_arch.stats import frozen_row_problem

    ctx, key, prov, _ = _aug_ctx(tmp_path / "m", monkeypatch, mode="enforce", memoriser=True)
    assert run_job(ctx, key) == "judged"
    row = Ledger(ctx.state).get(key)["row"]
    assert row["aug_guard"]["ok"] is False and row["passed"] is False
    assert "aug combined LCB" in row["guard_reason"] and row["target_lcb"] >= 0.03
    assert frozen_row_problem(row, TERMS) is None and prov.terminated == ["pod0"]
    ctx, key, _, _ = _aug_ctx(tmp_path / "h", monkeypatch, mode="enforce")
    assert run_job(ctx, key) == "judged"
    row = Ledger(ctx.state).get(key)["row"]
    assert row["aug_guard"]["ok"] is True and row["passed"] is True
    assert row["aug_combined_lcb"] >= 0.03 and frozen_row_problem(row, TERMS) is None


def test_the_sitting_king_gets_its_own_retention(tmp_path, monkeypatch):
    ctx, key, _, _ = _aug_ctx(tmp_path, monkeypatch, mode="shadow", king_kind="arch")
    assert run_job(ctx, key) == "judged"
    row = Ledger(ctx.state).get(key)["row"]
    k = row["king_aug_guard"]
    assert k["schema"] == "laneb-arch-aug/1" and k["n_aug"] == 40
    for f in ("aug_combined_lcb", "x_public", "x_aug", "credit", "d", "by_family"):
        assert f in k and f in row["aug_guard"]
    assert "aug_guard_lane_d" in row                     # both kings: one guard per bar


def test_twins_withheld_partners_public_and_a_fresh_launch_layout(tmp_path, monkeypatch):
    ctx, key, _, seen = _aug_ctx(tmp_path, monkeypatch, mode="shadow")
    _spy_request(ctx, seen)
    assert run_job(ctx, key) == "judged"
    spec, hists = seen["spec"], seen["hists"]
    assert spec["n"] == len(hists) == len(spec["ids"]) and len(set(spec["ids"])) == spec["n"]
    aug_at = {_hk(m["history"]): m for m in seen["made"]}
    idx = [i for i, h in enumerate(hists) if _hk(h) in aug_at]
    assert len(idx) == 40
    # twins withheld: no parent series is a window of the request
    parents = {w["window_id"]: w for w in ctx.public if w["window_id"] in seen["parents"]}
    assert len(parents) == 40
    req_hashes = {_hk(h) for h in hists}
    assert not {_hk(w["history"]) for w in parents.values()} & req_hashes
    # tsmix partners (owner 2026-12-28): withheld PUBLIC candidates, never a
    # live-pool series and never a series the job scores
    live_ids = {w["window_id"] for w in ctx.live}
    pub_ids = {w["window_id"] for w in ctx.public}
    scored = {w["window_id"] for w in ctx.public if _hk(w["history"]) in req_hashes}
    assert seen["partners"] and set(seen["partners"]) <= pub_ids
    assert not set(seen["partners"]) & (live_ids | scored)
    # never an aug target in histories.npz (a censored point sits at a history
    # quantile; since 2026-12-29 the censor level is a HISTORY quantile, so a
    # fully censored target may hold only history values)
    checked = 0
    for i in idx:
        t = aug_at[_hk(hists[i])]["target"]
        own = t[np.isfinite(t) & ~np.isin(t, hists[i])]
        if not own.size:
            continue
        checked += 1
        for h in hists:
            assert not np.isin(own, h).any()
    assert checked >= len(idx) // 2
    # the fresh launch: aug windows only there (with decoys), every audit there
    fresh = spec["fresh"]
    main = {i for b in spec["order"] for i in b}
    f = {i for b in fresh["order"] for i in b}
    assert set(idx) == f - set(fresh["decoys"]) and not set(idx) & main
    assert set(fresh["decoys"]) <= main and len(fresh["decoys"]) == 20
    assert spec["audit"] == [] and len(set(fresh["audit"]) & set(idx)) == 8   # ceil(0.2 x 40)
    assert not set(idx) & set(spec["smoke"])
    from cascade.laneb_arch.pod_job import split_orders
    split_orders(spec, spec["n"], spec["horizons"])      # the pod accepts the layout


def test_too_few_aug_windows_is_ours_and_rents_nothing_under_enforce(tmp_path, monkeypatch):
    # every candidate taken: zero parents
    ctx, key, prov, _ = _aug_ctx(tmp_path / "e", monkeypatch, mode="enforce",
                                 aug_windows=40, aug_min_windows=40)
    ctx.public = ctx.public[:24]                          # nothing left to withhold
    assert run_job(ctx, key) == "failed"
    job = Ledger(ctx.state).get(key)
    assert job["error"].startswith("aug_short") and prov.rented == []
    ctx, key, _, _ = _aug_ctx(tmp_path / "s", monkeypatch, mode="shadow")
    ctx.public = ctx.public[:24]
    assert run_job(ctx, key) == "judged"
    row = Ledger(ctx.state).get(key)["row"]
    assert row["passed"] is True and row["aug_guard"]["reason"].startswith("aug_short")


def test_dispatch_asks_the_host_for_the_withheld_twins_too():
    from dataclasses import replace

    from cascade.laneb_arch.config import public_keep

    assert public_keep(CFG) == CFG.public_windows
    import cascade.laneb_arch.config as C
    old = C.AUG_MIN_PUBLIC
    try:
        C.AUG_MIN_PUBLIC = 16
        c = replace(CFG, aug_guard_mode="shadow", aug_windows=40, aug_min_windows=20)
    finally:
        C.AUG_MIN_PUBLIC = old
    assert public_keep(c) == CFG.public_windows + 40


# ── aug parents from outside the scored suite; shadow is log-only (2026-12-27) ──


def _outside(ctx):
    """The whole-suite case: the public half takes EVERY public candidate
    (24 of 24), the 60 extra ones arrive as ``aug_public`` (another suite)."""
    extra = list(ctx.public[24:])
    for w in extra:
        w["window_id"] = "q" + w["window_id"]
    ctx.public, ctx.aug_public = list(ctx.public[:24]), extra
    return extra


def test_aug_parents_come_from_outside_the_whole_scored_suite(tmp_path, monkeypatch):
    ctx, key, _, seen = _aug_ctx(tmp_path, monkeypatch, mode="shadow")
    extra = _outside(ctx)
    _spy_request(ctx, seen)
    assert run_job(ctx, key) == "judged"
    row = Ledger(ctx.state).get(key)["row"]
    assert row["passed"] is True and row["aug_n"] == 40 == row["aug_guard"]["n_aug"]
    assert row["aug_guard"]["ok"] in (True, False)          # a real guard, not aug_short
    assert set(seen["parents"]) <= {w["window_id"] for w in extra}
    # the scored public half is the whole suite, unchanged
    req = {_hk(h) for h in seen["hists"]}
    assert {_hk(w["history"]) for w in ctx.public} <= req
    assert not {_hk(w["history"]) for w in extra} & req       # twins still withheld
    json.dumps(row, allow_nan=False)
    # without aug_public (an old eval host) the whole-suite half leaves no parent
    ctx, key, _, _ = _aug_ctx(tmp_path / "old", monkeypatch, mode="shadow")
    ctx.public = ctx.public[:24]
    assert run_job(ctx, key) == "judged"
    assert Ledger(ctx.state).get(key)["row"]["aug_guard"]["reason"].startswith("aug_short")


def test_the_aug_draw_is_deterministic_per_job(tmp_path, monkeypatch):
    got = []
    for sub in ("a", "b"):
        ctx, key, _, seen = _aug_ctx(tmp_path / sub, monkeypatch, mode="shadow")
        _outside(ctx)
        assert run_job(ctx, key) == "judged"
        got.append(list(seen["parents"]))
    assert got[0] == got[1] and len(got[0]) == 40


@pytest.mark.parametrize("err", ["aug_unscorable", "runtime"])
def test_shadow_never_fails_a_job_on_a_guard_error(tmp_path, monkeypatch, err):
    import cascade.laneb_arch.service as S
    from cascade.laneb_arch.stats import JobFailed, frozen_row_problem

    def boom(*a, **k):
        if err == "runtime":
            raise RuntimeError("bootstrap blew up")
        raise JobFailed("aug_unscorable", "3 aug windows without scale")

    ctx, key, _, _ = _aug_ctx(tmp_path / "s", monkeypatch, mode="shadow", king_kind="arch")
    monkeypatch.setattr(S, "aug_guard", boom)
    assert run_job(ctx, key) == "judged"
    row = Ledger(ctx.state).get(key)["row"]
    want = "aug_unscorable" if err != "runtime" else "RuntimeError"
    assert row["aug_guard"]["ok"] is None and row["aug_guard"]["reason"].startswith(want)
    assert row["king_aug_guard"]["reason"].startswith(want)
    assert "aug_combined_lcb" not in row and "aug" not in row["guard_reason"]
    assert frozen_row_problem(row, TERMS) is None
    json.dumps(row, allow_nan=False)
    # enforce still refuses to judge without its guard
    ctx, key, _, _ = _aug_ctx(tmp_path / "e", monkeypatch, mode="enforce")
    monkeypatch.setattr(S, "aug_guard", boom)
    assert run_job(ctx, key) != "judged"


def test_shadow_never_fails_a_job_on_an_aug_draw_error(tmp_path, monkeypatch):
    import cascade.laneb_arch.service as S

    ctx, key, prov, _ = _aug_ctx(tmp_path, monkeypatch, mode="shadow")

    def boom(*a, **k):
        raise ValueError("no transform fits")

    monkeypatch.setattr(S, "augment_windows", boom)
    assert run_job(ctx, key) == "judged"
    row = Ledger(ctx.state).get(key)["row"]
    assert row["passed"] is True and row["aug_guard"]["reason"].startswith("aug_short")
    assert prov.terminated == ["pod0"]


def test_aug_combined_lcb_is_never_nan(tmp_path, monkeypatch):
    from dataclasses import replace
    from types import SimpleNamespace as NS

    import cascade.laneb_arch.service as S
    from cascade.laneb_arch.service import combined_lcb

    nan = float("nan")
    assert combined_lcb([NS(aug_combined_lcb=0.1), NS(aug_combined_lcb=0.05)]) == 0.05
    for vals in ([0.1, nan], [nan, 0.1], [nan], [0.1, None], [0.1, float("inf")]):
        assert combined_lcb([NS(aug_combined_lcb=v) for v in vals]) is None
    assert combined_lcb([]) is None
    # both kings: a NaN bound on the lane D guard never reaches the row
    real = S.aug_guard

    def lane_d_nan(*a, **k):
        g = real(*a, **k)
        return replace(g, aug_combined_lcb=nan) if k["seed"].endswith("|lane_d") else g

    ctx, key, _, _ = _aug_ctx(tmp_path, monkeypatch, mode="shadow", king_kind="arch")
    monkeypatch.setattr(S, "aug_guard", lane_d_nan)
    assert run_job(ctx, key) == "judged"
    row = Ledger(ctx.state).get(key)["row"]
    assert "aug_guard_lane_d" in row and row["aug_guard_lane_d"]["aug_combined_lcb"] is None
    assert row["aug_combined_lcb"] is None
    json.dumps(row, allow_nan=False)


def test_two_suites_ask_the_host_for_parents_from_the_suite_not_drawn():
    from dataclasses import replace

    import cascade.laneb_arch.config as C
    from cascade.laneb_arch.config import aug_from_other_suites, public_keep

    old = C.AUG_MIN_PUBLIC
    try:
        C.AUG_MIN_PUBLIC = 16
        two = replace(CFG, aug_guard_mode="shadow", aug_windows=40, aug_min_windows=20,
                      public_suites=("boom", "time"))
        one = replace(two, public_suites=("boom",))
    finally:
        C.AUG_MIN_PUBLIC = old
    assert aug_from_other_suites(two) and public_keep(two) == CFG.public_windows
    assert not aug_from_other_suites(one) and public_keep(one) == CFG.public_windows + 40
    assert not aug_from_other_suites(replace(two, aug_guard_mode="off"))


# ── per-job window fetch (2026-12-28, box memory) ───────────────────────────


def _stubbed(ctx, *, fetch=None):
    """``ctx`` as the dispatcher builds it now: ``live`` = the planning stubs
    only, the full list fetched by the job itself (counted in ``calls``)."""
    from cascade.laneb_arch.host_windows import stub

    full = list(ctx.live)
    calls = []

    def fetch_live():
        calls.append(1)
        return fetch(full) if fetch is not None else full

    ctx.live = [stub(w) for w in full]
    ctx.fetch_live = fetch_live
    return calls


def _no_times(row):
    return {k: v for k, v in row.items() if not str(k).endswith(("_s", "_ts", "_at"))}


def test_a_fetched_job_judges_exactly_as_the_full_list_did(tmp_path):
    """The verdict row from per-job fetched windows is the row from the full
    candidate list (nothing a signed row carries changes); the job fetches
    once per attempt, and planning held stubs only."""
    ctx0, key0, _ = _ctx(tmp_path / "full")
    assert run_job(ctx0, key0) == "judged"
    ctx, key, prov = _ctx(tmp_path / "fetch")
    calls = _stubbed(ctx)
    assert all("history" not in w and "target" not in w for w in ctx.live)
    assert run_job(ctx, key) == "judged"
    assert calls == [1] and prov.terminated == ["pod0"]
    r0, r1 = Ledger(ctx0.state).get(key0)["row"], Ledger(ctx.state).get(key)["row"]
    assert json.dumps(_no_times(r0), sort_keys=True, default=str) == \
        json.dumps(_no_times(r1), sort_keys=True, default=str)


def test_a_fetched_job_keeps_its_aug_windows(tmp_path, monkeypatch):
    """The aug guard's parents, partners and copies are the ones the full
    list gave."""
    ctx0, key0, _, seen0 = _aug_ctx(tmp_path / "full", monkeypatch, mode="shadow")
    assert run_job(ctx0, key0) == "judged"
    # snapshot first: the second _aug_ctx's spy wraps the first one
    want = (list(seen0["partners"]), list(seen0["parents"]),
            [m["id"] for m in seen0["made"]])
    assert want[0] and want[2]
    ctx, key, _, seen = _aug_ctx(tmp_path / "fetch", monkeypatch, mode="shadow")
    _stubbed(ctx)
    assert run_job(ctx, key) == "judged"
    assert (seen["partners"], seen["parents"], [m["id"] for m in seen["made"]]) == want
    g0 = Ledger(ctx0.state).get(key0)["row"]["aug_guard"]
    g1 = Ledger(ctx.state).get(key)["row"]["aug_guard"]
    assert json.dumps(g0, sort_keys=True, default=str) == json.dumps(g1, sort_keys=True,
                                                                     default=str)


def test_a_failed_fetch_is_infra_retried_never_charged(tmp_path):
    def boom(full):
        raise RuntimeError("eval host windows: rc=255")

    ctx, key, prov = _ctx(tmp_path)
    calls = _stubbed(ctx, fetch=boom)
    assert run_job(ctx, key) == "failed"
    assert Ledger(ctx.state).get(key)["error"].startswith("infra: windows fetch")
    assert run_job(ctx, key) == "abandoned"
    assert calls == [1, 1] and prov.rented == []                # nothing rented
    assert Ledger(ctx.state).to_fold(10 ** 9) == []


def test_a_fetch_missing_a_drawn_windows_arrays_is_infra(tmp_path):
    from cascade.laneb_arch.host_windows import stub

    ctx, key, prov = _ctx(tmp_path)
    _stubbed(ctx, fetch=lambda full: [stub(full[0])] + full[1:])
    assert run_job(ctx, key) == "failed"
    assert "without arrays" in Ledger(ctx.state).get(key)["error"]
    assert prov.rented == []


def test_a_fetched_draw_that_differs_from_the_plan_is_refused(tmp_path):
    """The fetched windows must be the PLANNED ones: the box re-draws from
    the fetched list and checks the plan-time window_ids_sha256."""
    from cascade.laneb_arch.service import draw_pins, live_draw

    ctx, key, prov = _ctx(tmp_path)
    job = Ledger(ctx.state).get(key)
    planned = live_draw(ctx.live, ctx.cfg, settlement=job["settlement"],
                        block_hash=ctx.block_hash, entry_digest=job["entry_digest"],
                        king_digest=job["king_digest"])
    job["pins"] = draw_pins(planned, settlement=job["settlement"], block_hash=ctx.block_hash,
                            entry_digest=job["entry_digest"], king_digest=job["king_digest"],
                            pool_sha256=ctx.pool_sha256)
    _stubbed(ctx, fetch=lambda full: full[1:])                # one candidate gone
    assert run_job(ctx, key) == "failed"
    assert Ledger(ctx.state).get(key)["error"].startswith("draw_drift")
    assert prov.rented == []


def test_a_jobs_fetched_arrays_are_dropped_when_it_returns(tmp_path):
    """Box memory: nothing keeps a job's fetched windows once it is judged."""
    import gc
    import weakref

    refs = []

    def fresh(full):
        out = []
        for w in full:
            w = {**w, "history": np.array(w["history"], copy=True),
                 "target": np.array(w["target"], copy=True)}
            refs.extend((weakref.ref(w["history"]), weakref.ref(w["target"])))
            out.append(w)
        return out

    ctx, key, _ = _ctx(tmp_path)
    _stubbed(ctx, fetch=fresh)
    assert run_job(ctx, key) == "judged"
    gc.collect()
    assert refs and all(r() is None for r in refs)


# ── judge-pod transport hardening (2026-12-31) ────────────────────────────

class WirePod:
    """The fake pod, but its reply reaches the box over the REAL
    :meth:`~cascade.laneb_arch.pod.Transport.pull`: the pod writes into a
    local pod dir, the box fetches it through ``bash``-played ssh with the
    injected ``fault`` (``(cmd, kw) -> CompletedProcess | None``)."""

    def __init__(self, inner, root: Path, fault):
        import subprocess

        from cascade.laneb_arch.pod import Transport

        self.inner, self.root = inner, root

        def run(argv, **kw):
            if argv[0] == "ssh":
                r = fault(argv[-1], kw)
                if r is not None:
                    return r
                argv = ["bash", "-c", argv[-1]]
            kw.pop("input", None)
            return subprocess.run(argv, **kw)

        self.real = Transport(inner.pod, run=run, remote_root=str(root), sleep=lambda s: None)

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def run_job(self, *, timeout):
        self.inner.run_job(timeout=timeout)
        self.inner.pull(self.root / "out")       # the pod's job writes its reply

    def pull(self, local):
        self.real.pull(local)


def _wired(ctx, tmp_path, fault):
    base = ctx.transport
    seen = []

    def make(pod):
        t = WirePod(base(pod), tmp_path / "podfs" / pod.pod_id, fault)
        seen.append(t)
        return t

    ctx.transport = make
    return seen


def test_dropped_pull_chunks_are_retried_on_the_same_pod_and_the_job_judged(tmp_path):
    import subprocess

    ctx, key, prov = _ctx(tmp_path)
    drops = {"n": 0}

    def fault(cmd, kw):
        if cmd.startswith("tail -c +") and "forecasts.npz" in cmd and drops["n"] < 2:
            drops["n"] += 1
            return subprocess.CompletedProcess(["ssh"], 255, b"", b"")
        return None

    _wired(ctx, tmp_path, fault)
    assert run_job(ctx, key) == "judged"
    assert drops["n"] == 2 and len(prov.rented) == 1 and prov.terminated == ["pod0"]


def test_a_pull_that_never_recovers_still_fails_as_infra_and_terminates(tmp_path):
    import subprocess

    from cascade.laneb_arch import pod as P

    ctx, key, prov = _ctx(tmp_path)
    chunks = []

    def fault(cmd, kw):
        if cmd.startswith("tail -c +") and "forecasts.npz" in cmd:
            chunks.append(cmd)
            return subprocess.CompletedProcess(["ssh"], 255, b"", b"")
        return None

    _wired(ctx, tmp_path, fault)
    assert run_job(ctx, key) == "failed"
    job = Ledger(ctx.state).get(key)
    assert job["error"].startswith("infra: pull: forecasts.npz rc=255")
    assert int(job["attempts"]) == 1 and len(chunks) == P.PULL_TRIES
    assert prov.terminated == ["pod0"]


def test_a_reattached_pod_with_a_live_run_is_never_pushed_over(tmp_path):
    ctx, key, prov = _ctx(tmp_path)
    led = Ledger(ctx.state)
    assert led.start(key, max_attempts=5)
    led.stage(key, "run", **PodHandle(pod_id="podA", host="10.0.0.9", port=22).record())
    led.fail(key, "infra: box restart", max_attempts=5)
    calls = []
    base = ctx.transport

    class Live:
        def __init__(self, inner):
            self.inner = inner

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def run_state(self):
            return "running"

        def push_code(self, bundle, head):
            calls.append("push_code")

        def push_dir(self, local, name):
            calls.append("push_dir")
            self.inner.push_dir(local, name)

        def run_job(self, *, timeout):
            calls.append("run_job")
            # the pod already holds this job's request: the fake reads the box copy
            self.inner.req = next(Path(ctx.work).glob("laneb_arch_job_*/req"))

    ctx.transport = lambda pod: Live(base(pod))
    assert run_job(ctx, key) == "judged"
    assert calls == ["run_job"] and prov.rented == [] and prov.terminated == ["podA"]
