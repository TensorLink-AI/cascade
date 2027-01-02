"""Owner 2026-12-30 ~07:10 UTC ("why is so fucking slow", "can we have 14 eval
pods to clear the deck", "i mean on more pods"): lane B judging scales across
rented pods.

1. The disguise retro scores each past king on its OWN pod in parallel (up to
   ``max_parallel_pods``), with the one-pod run's copies, order, batches,
   hidden audit and per-king deadline; the outcome is the one-pod outcome.
2. The Timestral reference runs on the judge pod (never the shared lane D
   eval host lock), and the per-window row scoring runs on the pod after the
   box pulled every forecast; the box verifies a secret sample and only
   aggregates (:mod:`cascade.laneb_arch.pod_scores`). A job in flight holds
   its windows on the box disk, not in memory.

Torch-free; fakes play the pods.
"""

from __future__ import annotations

import json
import random
import shutil
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cascade.laneb_arch import disguise as DR
from cascade.laneb_arch import pod_scores as PS
from cascade.laneb_arch.jobs import Ledger
from cascade.laneb_arch.pod import PodHandle, PodInfraError
from cascade.laneb_arch.service import savez_streamed
from cascade.laneb_arch.stats import (
    TIMESTRAL,
    LazyRows,
    pack,
    score_half,
    window_shapes,
)
from cascade.shared import disguise as SD

from .test_laneb_arch_disguise import REF, TERMS
from .test_laneb_arch_service import LEVELS

# ── the pod's row scores, verified by the box ───────────────────────────────


def _windows(n_live=30, n_pub=30, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n_live):
        hist = 10 + np.sin(np.arange(96) / 7.0) + rng.normal(0, .1, 96)
        tgt = 10 + np.sin(np.arange(96, 112) / 7.0) + rng.normal(0, .1, 16)
        out.append(("live", {"window_id": f"l{i}", "source": f"s{i % 5}", "h": 16,
                             "history": hist, "target": tgt, "seasonal_period": 1}))
    for i in range(n_pub):
        c = 3 if i % 4 == 0 else 1
        hist = 5 + rng.normal(0, 1, (c, 200)) if c > 1 else 5 + rng.normal(0, 1, 200)
        hist[..., :20] = np.nan                       # a scaled (finite-suffix) history
        tgt = 5 + rng.normal(0, 1, (c, 16) if c > 1 else 16)
        if i == 5:
            tgt = np.zeros(16)                        # no scale: unscorable for everyone
        out.append(("public", {"window_id": f"p{i}", "source": "gift", "family": f"d{i % 3}",
                               "h": 16, "history": hist, "target": tgt,
                               "seasonal_period": 4}))
    return out


def _fc(ws, noise, seed, nan_at=()):
    r = np.random.default_rng(seed)
    out = []
    for i, (_h, w) in enumerate(ws):
        t = np.asarray(w["target"], dtype=np.float64)
        q = (t + r.normal(0, noise, t.shape))[..., None] + (LEVELS - .5) * .5
        if i in nan_at:
            q = q.copy()
            q[..., 2, 3] = np.nan
        out.append(q)
    return out


def _pod_dirs(tmp: Path, ws, models: dict):
    """A pulled job on the box: ``req/histories.npz``, ``out/forecasts.npz``
    (each model flat), the windows spilled (``score/targets.npz``)."""
    req, out, sd = tmp / "req", tmp / "out", tmp / "score"
    for d in (req, out, sd):
        d.mkdir(parents=True)
    savez_streamed(req / "histories.npz",
                   ((f"h{i}", np.asarray(w["history"], dtype=np.float64))
                    for i, (_h, w) in enumerate(ws)))
    savez_streamed(out / "forecasts.npz", ((k, pack(v)) for k, v in models.items()))
    recs = PS.spill([w for _h, w in ws], hist_npz=req / "histories.npz",
                    tgt_npz=sd / "targets.npz", set_name="main")
    return req, out, sd, recs


def _score(tmp, ws, models, *, workers=1):
    req, out, sd, recs = _pod_dirs(tmp, ws, models)
    shapes = window_shapes(recs, 16)
    sets = [PS.score_set("main", hist="histories.npz", targets="targets.npz",
                         forecasts="forecasts.npz", windows=recs,
                         horizons=[s[-2] for s in shapes],
                         models=[{"key": k} for k in models],
                         scaled=[h != "live" for h, _w in ws])]
    PS.write_request(sd, key="job", sets=sets)
    PS.score_rows(req, out, sd, tmp / "score_out", workers=workers, chunk=16)
    req_doc = json.loads((sd / "request.json").read_text())
    table = PS.load(tmp / "score_out" / "scores.npz", req_doc)
    fcs = {("main", k): LazyRows.open(out / "forecasts.npz", k, shapes) for k in models}
    return table, recs, fcs


def _halves(ws, recs, models, **kw):
    li = [i for i, (h, _w) in enumerate(ws) if h == "live"]
    pi = [i for i, (h, _w) in enumerate(ws) if h != "live"]
    bar, ent, base = models["bar_q"], models["entry_q"], models["base_q"]
    return [score_half([recs[i] for i in ix], [bar[i] for i in ix], [ent[i] for i in ix],
                       public=pub, floor=0.05, horizon=16, **kw,
                       **({"fc_base": [base[i] for i in ix]} if kw else {}))
            for ix, pub in ((li, False), (pi, True))] + [
        score_half([recs[i] for i in pi], [bar[i] for i in pi], [ent[i] for i in pi],
                   public=True, floor=0.05, horizon=16, statistic=TIMESTRAL,
                   fc_base=[models["tim_q"][i] for i in pi])]


def _same(a, b):
    assert np.array_equal(a.x, b.x) and a.clusters == b.clusters
    assert (a.dropped, a.bar_faults, a.statistic) == (b.dropped, b.bar_faults, b.statistic)


@pytest.mark.parametrize("workers", [1, 2])
def test_pod_scores_aggregate_exactly_as_the_box_and_never_read_a_window(tmp_path,
                                                                          monkeypatch,
                                                                          workers):
    ws = _windows()
    models = {"bar_q": _fc(ws, 0.6, 1, nan_at=(3, 40)), "entry_q": _fc(ws, 0.1, 2),
              "base_q": _fc(ws, 0.3, 3), "tim_q": _fc(ws, 0.4, 4)}
    table, recs, fcs = _score(tmp_path, ws, models, workers=workers)
    assert len(table) == 4 * len(ws)
    assert PS.verify(table, windows={"main": recs}, forecasts=fcs) == ""
    box = [_halves(ws, recs, models), _halves(ws, recs, models, statistic="base_skill")]
    reads = []
    real = PS._Store.read
    monkeypatch.setattr(PS._Store, "read", lambda self, n: reads.append(n) or real(self, n))
    with PS.active(table):
        pod = [_halves(ws, recs, models), _halves(ws, recs, models, statistic="base_skill")]
    for a, b in zip(sum(box, []), sum(pod, []), strict=True):
        _same(a, b)
    assert reads == []                     # every (crps, mase) came from the pod's table
    assert table.used > 0


def test_a_forged_or_foreign_score_table_is_never_used(tmp_path):
    ws = _windows(12, 12)
    models = {"bar_q": _fc(ws, 0.6, 1), "entry_q": _fc(ws, 0.1, 2)}
    table, recs, fcs = _score(tmp_path, ws, models)
    # a pod that shifts its entry's scores on a third of the windows
    forged = PS.PodScores()
    for i, (s, mo, j, pos, sc, d) in enumerate(table.entries):
        code, c, m = table.value(i)
        if mo == "entry_q" and pos % 3 == 0 and code == PS.OK:
            c *= 0.9
        forged.add(s, mo, j, pos, sc, d, code, c, m)
    assert "score" in PS.verify(forged, windows={"main": recs}, forecasts=fcs,
                                rng=random.Random(0))
    # scores of forecasts the box does not hold (the pod scored something else)
    other = {("main", "bar_q"): _fc(ws, 0.6, 9), ("main", "entry_q"): fcs[("main", "entry_q")]}
    assert "not the forecast" in PS.verify(table, windows={"main": recs}, forecasts=other,
                                           rng=random.Random(0))
    # a forecast the table never saw is a miss: scored on the box as before
    with PS.active(table):
        h = score_half(recs[:12], _fc(ws[:12], 0.6, 7), models["entry_q"][:12], public=False,
                       floor=0.05, horizon=16)
    _same(h, score_half(recs[:12], _fc(ws[:12], 0.6, 7), models["entry_q"][:12], public=False,
                        floor=0.05, horizon=16))


def test_the_sample_is_the_documented_share_and_never_the_whole_table():
    t = PS.PodScores()
    for i in range(50_000):
        t.add("main", "m", i, i, True, i.to_bytes(16, "little"), PS.OK, 1.0, 1.0)
    seen = []

    class R:
        def sample(self, pop, k):
            seen.append(k)
            return []

    assert PS.verify(t, windows={}, forecasts={}, rng=R()) == ""
    assert seen == [10_000]                # 20 % of 50k (min 400, max 50k)


def test_spilled_windows_hold_no_arrays_and_read_back_the_same(tmp_path):
    import tracemalloc

    rng = np.random.default_rng(1)
    ws = [(h, {**w, "history": np.concatenate([rng.normal(0, 1, np.shape(w["history"])[:-1]
                                                          + (4000,)), w["history"]], axis=-1)})
          for h, w in _windows(100, 100)]             # long histories: arrays dominate
    req = tmp_path / "req"
    req.mkdir()
    savez_streamed(req / "histories.npz",
                   ((f"h{i}", np.asarray(w["history"], dtype=np.float64))
                    for i, (_h, w) in enumerate(ws)))
    tracemalloc.start()
    recs = PS.spill([w for _h, w in ws], hist_npz=req / "histories.npz",
                    tgt_npz=tmp_path / "t.npz", set_name="main")
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    for (_h, w), r in zip(ws, recs, strict=True):
        assert np.array_equal(r["history"], w["history"], equal_nan=True)
        assert np.array_equal(r["target"], w["target"]) and r["window_id"] == w["window_id"]
        assert r.get("family") == w.get("family") and "target" in r
    assert window_shapes(recs, 16) == window_shapes([w for _h, w in ws], 16)
    whole = sum(np.asarray(w["history"]).nbytes + np.asarray(w["target"]).nbytes
                for _h, w in ws)
    assert peak < whole / 20               # one window at a time, never the set


# ── jobs: the pod scores, the box verifies (end to end) ─────────────────────


def _scoring(ctx, log):
    """Give the job's (fake) pod the score step: push_score / run_score /
    fetch_file, run by the real :func:`pod_scores.score_rows` on the dirs the
    pod holds."""
    real = ctx.transport

    def wrap(pod):
        tr = real(pod)
        orig_pull, orig_push = tr.pull, tr.push_dir
        st: dict = {}

        def push_dir(local, name):
            st["req"] = Path(local)
            orig_push(local, name)

        def pull(local):
            orig_pull(local)
            st["out"] = Path(local)
            log.append("pull")

        def push_score(local):
            log.append("push_score")
            st["score"] = Path(local)

        def run_score(*, timeout):
            PS.score_rows(st["req"], st["out"], st["score"], st["out"].parent / "pod_score",
                          workers=1)

        def fetch_file(remote, local):
            assert remote == "score_out/scores.npz"
            shutil.copyfile(st["out"].parent / "pod_score" / "scores.npz", local)

        tr.push_dir, tr.pull = push_dir, pull
        tr.push_score, tr.run_score, tr.fetch_file = push_score, run_score, fetch_file
        return tr

    ctx.transport = wrap


@pytest.mark.parametrize("mode", ["off", "enforce", "shadow"])
def test_a_job_scored_on_its_pod_signs_the_row_the_box_would(tmp_path, monkeypatch, mode):
    import cascade.laneb_arch.service as S

    from .test_laneb_arch_disguise import _job_ctx

    rows, used = {}, []
    real = S._pod_scores
    monkeypatch.setattr(S, "_pod_scores", lambda *a: used.append(real(*a)) or used[-1])
    for pod_scores in (False, True):
        ctx, key, _ = _job_ctx(tmp_path / f"{mode}{pod_scores}", monkeypatch,
                               mode=mode if mode != "off" else "off")
        log: list = []
        if pod_scores:
            _scoring(ctx, log)
        assert S.run_job(ctx, key) == "judged"
        rows[pod_scores] = Ledger(ctx.state).get(key)["row"]
        if pod_scores:
            assert log == ["pull", "push_score"]          # targets only after the pull
    assert used[0] is None and isinstance(used[1], PS.PodScores) and used[1].used > 0
    assert rows[True] == rows[False]


def test_the_job_request_asks_the_pod_for_timestral_on_the_copies(tmp_path, monkeypatch):
    from cascade.laneb_arch.service import run_job

    from .test_laneb_arch_disguise import _job_ctx
    from .test_laneb_arch_service import _spy_request

    specs = {}
    for mode in ("off", "shadow", "enforce"):
        ctx, key, _ = _job_ctx(tmp_path / mode, monkeypatch, mode=mode)
        seen: dict = {}
        _spy_request(ctx, seen)
        assert run_job(ctx, key) == "judged"
        specs[mode] = seen["spec"]
    assert "timestral" not in specs["off"] and "timestral" not in specs["shadow"]
    assert specs["shadow"]["shadow_dis"]["timestral"]["name"] == "timestral-209m"
    t = specs["enforce"]["timestral"]
    assert t["repo"] == "mistralai/Timestral-209M" and len(t["revision"]) == 40
    assert set(t["files"]) == {"config.json", "model.safetensors"}
    assert t["idx"] == list(range(specs["enforce"]["n"] - len(t["idx"]),
                                  specs["enforce"]["n"]))           # the copies, appended


def test_an_enforce_job_without_the_pod_s_timestral_is_ours(tmp_path, monkeypatch):
    from cascade.laneb_arch.service import run_job

    from .test_laneb_arch_disguise import _job_ctx

    ctx, key, prov = _job_ctx(tmp_path, monkeypatch, mode="enforce")
    real = ctx.transport

    def drop(pod):
        tr = real(pod)
        orig = tr.pull

        def pull(local):
            orig(local)
            with np.load(local / "forecasts.npz") as z:
                arrays = {k: np.array(z[k]) for k in z.files if k != "tim_q"}
            np.savez(local / "forecasts.npz", **arrays)
        tr.pull = pull
        return tr

    ctx.transport = drop
    st = run_job(ctx, key)
    job = Ledger(ctx.state).get(key)
    assert st != "judged" and job.get("row") is None
    assert "reference_unavailable" in job["error"]


# ── Timestral on the pod ────────────────────────────────────────────────────


def test_compute_timestral_runs_host_reference_over_the_pinned_local_snapshot(tmp_path):
    import hashlib

    from cascade.laneb_arch import host_reference as HR
    from cascade.laneb_arch import pod_job as PJ

    cache = tmp_path / "cache"
    snap = cache / "org__Tim"
    snap.mkdir(parents=True)
    files = {}
    for f in ("config.json", "model.safetensors"):
        (snap / f).write_bytes(f.encode() * 3)
        files[f] = hashlib.sha256((snap / f).read_bytes()).hexdigest()
    tspec = {"name": "timestral-209m", "repo": "org/Tim", "revision": "a" * 40, "files": files}
    hists = [np.arange(50.0), np.ones((3, 40))]
    seen = {}

    def run(argv, **kw):
        seen["argv"] = argv
        rep = HR.forecast_file(Path(argv[argv.index("--in") + 1]),
                               Path(argv[argv.index("--out") + 1]), device="cpu",
                               forecast=lambda rows, h: np.stack(
                                   [np.full((h, 9), float(r[-1])) for r in rows]),
                               snapshot=argv[argv.index("--snapshot") + 1])
        return SimpleNamespace(returncode=0, stdout=(json.dumps(rep) + "\n").encode(),
                               stderr=b"")

    q = PJ.compute_timestral(tmp_path / "w", tspec, hists, [8, 5], run=run, cache=cache)
    assert q.shape == (8 + 3 * 5, 9) and q[0, 0] == 49.0 and q[-1, 0] == 1.0
    assert seen["argv"][seen["argv"].index("--snapshot") + 1] == str(snap)
    assert "cascade.laneb_arch.host_reference" in seen["argv"]
    # a pin the cache cannot meet (and no fetch) is ours, never a model's
    bad = {**tspec, "files": {**files, "config.json": "0" * 64}}
    PJ_fetch = PJ.FETCH_PINNED
    try:
        PJ.FETCH_PINNED = False
        with pytest.raises(PJ.TimestralError, match="pin"):
            PJ.compute_timestral(tmp_path / "w", bad, hists, [8, 5], run=run, cache=cache)
    finally:
        PJ.FETCH_PINNED = PJ_fetch


def test_host_reference_takes_the_local_snapshot(tmp_path, monkeypatch):
    import cascade.validator.lane_d_aug_adaptive as A
    from cascade.laneb_arch import host_reference as HR

    got = {}
    real = A.honest_forecaster

    def spy(model, **kw):
        got["repo"], got["runs_on"] = model.repo, model.runs_on
        return real(model, **kw)

    monkeypatch.setattr(A, "honest_forecaster", spy)
    inp = tmp_path / "in.npz"
    savez_streamed(inp, HR.request_items([{"history": np.arange(10.0)}], [4], "timestral-209m"))
    rep = HR.forecast_file(inp, tmp_path / "out.npz", device="cpu", snapshot="/snap/x",
                           forecast=lambda rows, h: np.zeros((len(rows), h, 9)))
    assert rep["ok"] and got == {"repo": "/snap/x", "runs_on": "lane_d_eval_host"}


# ── the retro fan-out ───────────────────────────────────────────────────────


class _RetroPods:
    """Lium + the judge pods of a retro, played: each pod forecasts its
    request's windows per (window, king slot) from the true targets (so a
    king's forecasts never depend on which pod ran it), the reference as
    ``ref_q`` and, when asked, Timestral as ``tim_q``; then scores them
    (``score_rows``) when the box pushes the targets."""

    NOISE = {"ref": 0.8, "k0": 0.4, "k1": 1.5, "k2": 0.15, "k3": 0.3, "tim": 0.5}

    def __init__(self, targets, *, fail_push=None, barrier=None, fail_rent=()):
        self.targets, self.fail_push, self.barrier = targets, fail_push, barrier
        self.fail_rent = list(fail_rent)           # one entry per failed rent call
        self.rented, self.terminated, self.reqs, self.spot, self.events = [], [], [], [], []
        self.alive = self.peak = 0
        self.lock = threading.Lock()

    # provider
    def rent(self, *, sku, image, label, ttl_s=None):
        with self.lock:
            if self.fail_rent:
                self.fail_rent.pop(0)
                raise PodInfraError("no offer")
            h = PodHandle(pod_id=f"pod{len(self.rented)}", host="10.0.0.1", port=22)
            self.rented.append((h.pod_id, ttl_s))
            self.alive += 1
            self.peak = max(self.peak, self.alive)
        return h

    def terminate(self, pod_id):
        with self.lock:
            if pod_id not in self.terminated:
                self.terminated.append(pod_id)
                self.alive -= 1

    def forecast(self, h, hz, name):
        """One model's forecast of one copy: its true target plus noise drawn
        from (the copy, the model): never from which pod ran it."""
        t = np.asarray(self.targets[_hk(h)], dtype=np.float64)[..., :hz]
        r = np.random.default_rng(int(_hk(h)[:8], 16) + sum(map(ord, name)))
        return (t + r.normal(0, self.NOISE[name], t.shape))[..., None] + (LEVELS - .5) * .5

    def reference(self, wins, h, ref="", *, timeout_s=None):
        """The eval host's Timestral (audit M5 spot check): the pods' own."""
        self.spot.append(len(wins))
        return [self.tim_host(np.asarray(w["history"]), int(w.get("h") or h))
                for w in wins]

    def tim_host(self, h, hz):
        return self.forecast(h, hz, "tim")

    # transport
    def transport(self, pod):
        return _RetroPod(self, pod)


def _hk(h):
    import hashlib

    return hashlib.sha256(np.asarray(h, dtype=np.float64).tobytes()).hexdigest()


class _RetroPod:
    def __init__(self, farm, pod):
        self.farm, self.pod, self.st = farm, pod, {}

    def push_code(self, bundle, head):
        if self.farm.fail_push == self.pod.pod_id:
            raise PodInfraError("push_code rc=255")

    def hello(self):
        from .test_laneb_arch_service import FakeTransport

        return FakeTransport(self.pod, {}, "ok").hello()

    def push_dir(self, local, name):
        self.st["req"] = Path(local)
        self.farm.reqs.append(json.loads((Path(local) / "request.json").read_text()))

    def run_job(self, *, timeout):
        if self.farm.barrier is not None:
            self.farm.barrier.wait()

    def pull(self, local):
        req = self.st["req"]
        spec = json.loads((req / "request.json").read_text())
        with np.load(req / "histories.npz") as z:
            hs = [np.array(z[f"h{i}"]) for i in range(spec["n"])]

        def fc(name):
            return pack([self.farm.forecast(h, hz, name)
                         for h, hz in zip(hs, spec["horizons"], strict=True)])

        # audit H1: only the first pod returns the reference's forecasts
        arrays = {"ref_q": fc("ref")} if spec["retro"].get("ref_out", True) else {}
        kings = {}
        for k in spec["retro"]["kings"]:
            arrays[f"{k['slot']}_q"] = fc(k["slot"])
            kings[k["slot"]] = {"ok": True, "audit_n": len(spec["retro"]["audit"])}
        if spec.get("timestral"):
            arrays["tim_q"] = fc("tim")
        local.mkdir(parents=True, exist_ok=True)
        np.savez(local / "forecasts.npz", **arrays)
        (local / "reply.json").write_text(json.dumps(
            {"schema": "laneb-arch-reply/2", "job_key": spec["job_key"], "kings": kings,
             "ref": {"ok": True, "walls": [1.0]}}))
        self.st["out"] = Path(local)
        self.farm.events.append(("pull", self.pod.pod_id))

    def push_score(self, local):
        self.farm.events.append(("push_score", self.pod.pod_id))
        self.st["score"] = Path(local)

    def run_score(self, *, timeout):
        PS.score_rows(self.st["req"], self.st["out"], self.st["score"],
                      self.st["out"].parent / "pod_score", workers=1)

    def fetch_file(self, remote, local):
        shutil.copyfile(self.st["out"].parent / "pod_score" / "scores.npz", local)

    def scrub(self):
        pass


def _retro_setup(tmp_path, *, pods, fail_push=None, barrier=None, n_kings=3, fail_rent=()):
    from cascade.laneb_arch.artifact import check_entry

    from .test_laneb_arch_disguise import _copies, _disp
    from .test_laneb_arch_service import CFG, _entry
    from .test_laneb_arch_service import _ctx as _svc_ctx

    v, d, (A, B, C) = _disp(tmp_path / "v", "enforce")
    d.rt = SimpleNamespace(cfg=replace(d.rt.cfg, disguise_min_per_family=20,
                                       max_parallel_pods=pods), state_dir=d.rt.state_dir)
    DR.begin(v.state, settlement=900, genesis=REF)
    wins = _copies(40)
    targets = {_hk(w["history"]): w["target"] for w in wins}
    farm = _RetroPods(targets, fail_push=fail_push, barrier=barrier, fail_rent=fail_rent)
    digests = [A, B, C, "e" * 64][:n_kings]
    kings = []
    for i, dg in enumerate(digests):
        kd = _entry(tmp_path / "kings" / f"e{i}")
        kings.append((f"k{i}", dg, kd, check_entry(kd, CFG, param_cap=10 ** 12,
                                                   contexts=(4096,))))
    ctx, _key, _ = _svc_ctx(tmp_path / "svc")
    # audit 1161 LOW-3: the saved reference is checked against the pin
    import hashlib

    pin = {**d.rt.cfg.reference, "config_sha256": hashlib.sha256(
        (ctx.bar.lane_d_dir / "config.json").read_bytes()).hexdigest()}
    d.rt = SimpleNamespace(cfg=replace(d.rt.cfg, reference=pin), state_dir=d.rt.state_dir)
    ctx.transport = farm.transport
    d.provider = farm
    d.job_context = lambda *a, **k: ctx
    d._retro_build = lambda p, crowns, ref: {"wins": wins, "hidden": None, "commitment": None,
                                            "kings": kings, "crash": {}, "keep": set()}
    d.host = farm                     # the eval host: only the Timestral spot check
    p = SimpleNamespace(boundary=900, block_hash="0x" + "a" * 64, terms=TERMS,
                        lane_d_cfg=SimpleNamespace(horizon=16, contexts=(4096,)),
                        bar=SimpleNamespace(lane_d_dir=ctx.bar.lane_d_dir))
    return v, d, p, farm, DR.crown_chain(v.state, genesis=REF)


def _strip(out):
    return {k: v for k, v in out.items() if k not in ("pods",)}


def test_the_retro_runs_one_king_per_pod_and_decides_as_one_pod_does(tmp_path):
    one = _retro_setup(tmp_path / "one", pods=1)
    fan = _retro_setup(tmp_path / "fan", pods=3, barrier=threading.Barrier(3, timeout=20))
    outs = {}
    for name, (v, d, p, farm, crowns) in (("one", one), ("fan", fan)):
        outs[name] = d._retro_run(p, v.state, crowns, REF)
        assert outs[name]["state"] == SD.COMPLETE
        assert sorted(farm.terminated) == sorted(pid for pid, _t in farm.rented)
    assert _strip(outs["one"]) == _strip(outs["fan"])
    farm = fan[3]
    assert len(farm.rented) == 3 and farm.peak == 3          # three pods at once
    by_pod = sorted(farm.reqs, key=lambda r: r["retro"]["shard"])
    assert [[k["slot"] for k in r["retro"]["kings"]] for r in by_pod] == [["k0"], ["k1"],
                                                                          ["k2"]]
    assert [bool(r.get("timestral")) for r in by_pod] == [False, False, True]
    assert all(r["base"] is None for r in by_pod)            # the replay never reads it
    # every pod the same copies, order, batches, audit and per-king deadline
    same = ("n", "horizons", "order", "ids")
    assert all({k: r[k] for k in same} == {k: by_pod[0][k] for k in same} for r in by_pod)
    assert len({json.dumps({k: v for k, v in r["retro"].items() if k not in
                            ("kings", "shard", "ref_out")}, sort_keys=True)
                for r in by_pod}) == 1
    assert [r["retro"]["ref_out"] for r in by_pod] == [True, False, False]   # audit H1
    assert farm.spot and max(farm.spot) <= 64                # the M5 sample, never every copy
    # audit M3: no pod got the targets before every pod's forecasts were pulled
    kinds = [k for k, _p in farm.events]
    assert kinds.index("push_score") > max(i for i, k in enumerate(kinds) if k == "pull")
    assert [x["pod_scores"] for x in outs["fan"]["pods"]] == [True, True, True]
    assert one[3].peak == 1 and len(one[3].rented) == 1
    rec = DR.run_record(fan[0].state)
    assert len(rec["pods"]) == 3 and all(r["terminated"] for r in rec["pods"].values())


def test_a_failed_pod_makes_the_attempt_incomplete_and_stops_its_siblings(tmp_path):
    v, d, p, farm, crowns = _retro_setup(tmp_path, pods=3, fail_push="pod1")
    out = d._retro_run(p, v.state, crowns, REF)
    assert out["state"] == SD.INCOMPLETE and "push_code" in out["why"]
    assert sorted(farm.terminated) == sorted(pid for pid, _t in farm.rented)
    assert farm.alive == 0


def test_every_retro_pod_is_terminated_at_the_wall_and_by_the_startup_sweep(tmp_path):
    from cascade.laneb_arch.service import terminate_leftovers

    v, d, p, farm, crowns = _retro_setup(tmp_path, pods=3)
    rec = DR.run_record(v.state)
    rec["pods"] = {f"x{i}": {"pod_id": f"x{i}", "host": "h", "port": 22,
                             "terminated": i == 2} for i in range(3)}
    rec["pod"] = dict(rec["pods"]["x1"])
    d._retro_stop()
    assert sorted(farm.terminated) == ["x0", "x1"]
    assert all(r["terminated"] for r in rec["pods"].values()) and rec["pod"]["terminated"]
    farm.terminated.clear()
    for r in rec["pods"].values():
        r["terminated"] = False
    assert terminate_leftovers(v.state, farm, lambda: None, spare_retro=True) == 0
    assert terminate_leftovers(v.state, farm, lambda: None, spare_retro=False) == 3
    assert sorted(farm.terminated) == ["x0", "x1", "x2"]


def test_each_retro_pod_rental_carries_its_own_bound(tmp_path):
    v, d, p, farm, crowns = _retro_setup(tmp_path, pods=3)
    assert d._retro_run(p, v.state, crowns, REF)["state"] == SD.COMPLETE
    cfg = d.rt.cfg
    from cascade.laneb_arch.dispatch import (
        OFFER_WAIT_S,
        RETRO_BOUND_MARGIN_S,
        RETRO_RENT_TRIES,
        retro_ttl_s,
    )
    from cascade.laneb_arch.service import TIMESTRAL_POD_MARGIN_S, timestral_allowance_s

    # audit M1: every pod's TTL covers a shrink to half the pods (2 kings a pod);
    # re-audit N5: and the rent phase, the slowest sibling, the score step
    want = retro_ttl_s(cfg, d.cfg, 80, 2, timestral_allowance_s(80) + TIMESTRAL_POD_MARGIN_S,
                       PS.SCORE_TIMEOUT_S)
    assert [t for _p, t in farm.rented] == [want] * 3
    assert want >= (DR.retro_pod_timeout_s(cfg, 80, 2) + RETRO_BOUND_MARGIN_S
                    + RETRO_RENT_TRIES * OFFER_WAIT_S + PS.SCORE_TIMEOUT_S)
    # the pod stops its own Timestral run before the box's bound
    (tim,) = [r["timestral"] for r in farm.reqs if r.get("timestral")]
    assert tim["timeout_s"] < timestral_allowance_s(80)


def test_a_fanned_out_attempt_a_killed_box_pulled_is_rescued_without_a_pod(tmp_path,
                                                                          monkeypatch):
    import cascade.laneb_arch.dispatch as D

    v, d, p, farm, crowns = _retro_setup(tmp_path, pods=3)
    first = d._retro_run(p, v.state, crowns, REF)
    # the same attempt, the box killed after every pull (its dir survives)
    v2, d2, p2, farm2, crowns2 = _retro_setup(tmp_path / "again", pods=3)
    real_rm = shutil.rmtree

    def keep(path, *a, **k):
        if "laneb_disguise_retro_" in str(path):
            return None
        return real_rm(path, *a, **k)

    def killed(*a, **k):
        raise SystemExit("OOM-killed")

    monkeypatch.setattr(D.shutil, "rmtree", keep)
    d2._retro_score = killed
    try:
        with pytest.raises(SystemExit):
            d2._retro_run(p2, v2.state, crowns2, REF)
    finally:
        monkeypatch.undo()
        del d2._retro_score
    saved = sorted(Path(d2.cfg.work_dir).glob("laneb_disguise_retro_*"))
    assert len(saved) == 1 and (saved[0] / "s2" / "scores.npz").is_file()
    n_rented = len(farm2.rented)
    d2.prepare = lambda b, chain, force=False: p2
    d2.chain_factory = lambda: None
    out = d2._retro_run(SimpleNamespace(boundary=1800), v2.state, crowns2, REF)
    assert out["rescued_from"] == str(saved[0]) and len(farm2.rented) == n_rented
    assert _strip({k: v for k, v in out.items() if k != "rescued_from"}) == _strip(first)
    assert [x["pod_scores"] for x in out["pods"]] == [True, True, True]


def test_the_shard_rule():
    assert [DR.shard_count(k, 6) for k in (0, 1, 6, 7)] == [1, 1, 6, 6]
    assert DR.shard_kings(list("abcdefg"), 3) == [["a", "d", "g"], ["b", "e"], ["c", "f"]]
    assert DR.TIMESTRAL_SHARD(3) == 2                # the pod with the fewest kings


# ── audit of #1162 (2026-12-30) ─────────────────────────────────────────────


def test_m2_the_check_is_bit_exact(tmp_path):
    ws = _windows(12, 12)
    table, recs, fcs = _score(tmp_path, ws, {"bar_q": _fc(ws, 0.6, 1),
                                             "entry_q": _fc(ws, 0.1, 2)})
    assert PS.verify(table, windows={"main": recs}, forecasts=fcs) == ""
    one = PS.PodScores()
    for i, (s, mo, j, pos, sc, d) in enumerate(table.entries):
        code, c, m = table.value(i)
        if i == 5 and code == PS.OK:
            c = float(np.nextafter(c, np.inf))           # one ULP
        one.add(s, mo, j, pos, sc, d, code, c, m)
    # rejected either way (bit-equal or nothing); one ULP is never forgery (A3)
    assert PS.verify(one, windows={"main": recs}, forecasts=fcs).startswith("ulp ")


class _ScorePod:
    """The score step of one pod, played on the dirs the box built."""

    def __init__(self, req, out, forge=False):
        self.req, self.out, self.forge = req, out, forge

    def push_score(self, local):
        self.score = Path(local)

    def run_score(self, *, timeout):
        PS.score_rows(self.req, self.out, self.score, self.out.parent / "pod_score", workers=1)
        if self.forge:
            f = self.out.parent / "pod_score" / "scores.npz"
            with np.load(f) as z:
                arrays = {k: np.array(z[k]) for k in z.files}
            for k in arrays:
                if k.endswith("|c"):
                    arrays[k] = arrays[k] * 0.5
            np.savez(f, **arrays)

    def fetch_file(self, remote, local):
        shutil.copyfile(self.out.parent / "pod_score" / "scores.npz", local)


def test_m8_a_rejected_table_is_deleted_and_a_verified_one_is_marked(tmp_path):
    from cascade.laneb_arch.service import pod_score_phase

    ws = _windows(10, 10)
    models = {"bar_q": _fc(ws, 0.6, 1), "entry_q": _fc(ws, 0.1, 2)}
    req, out, sd, recs = _pod_dirs(tmp_path, ws, models)
    shapes = window_shapes(recs, 16)
    sets = [PS.score_set("main", hist="histories.npz", targets="targets.npz",
                         forecasts="forecasts.npz", windows=recs,
                         horizons=[x[-2] for x in shapes], models=[{"key": k} for k in models],
                         scaled=[h != "live" for h, _w in ws])]
    fcs = {("main", k): LazyRows.open(out / "forecasts.npz", k, shapes) for k in models}
    with pytest.raises(ValueError, match="verification"):
        pod_score_phase(_ScorePod(req, out, forge=True), "job", tmp_path, sets, fcs,
                        {"main": recs})
    assert not (tmp_path / "scores.npz").exists() and not (tmp_path / "scores.verified").exists()
    table = pod_score_phase(_ScorePod(req, out), "job", tmp_path, sets, fcs, {"main": recs})
    assert len(table) and (tmp_path / "scores.verified").is_file()


def test_m4_the_near_threshold_rule():
    from cascade.laneb_arch.config import ArchConfig

    from .test_laneb_arch_service import TERMS as T

    cfg = replace(ArchConfig(), disguise_margin=0.03, live_guard_tau=0.01)
    far = {"target_lcb": 0.2, "public_lcbs": {"public": 0.2}, "live_lcb": 0.2,
           "aug_combined_lcb": None}
    assert PS.near_threshold(far, terms=T, cfg=cfg) == ""
    for k, v in (("target_lcb", 0.05), ("live_lcb", 0.0), ("aug_combined_lcb", 0.01)):
        assert PS.near_threshold({**far, k: v}, terms=T, cfg=cfg)
    assert PS.near_threshold({**far, "public_lcbs": {"public": -0.02}}, terms=T, cfg=cfg)
    out = {"steps": [{"seeds": [{"lcb": 0.2, "disguised": {"lcb": 0.2}}]}]}
    assert PS.near_steps(out, margin=0.03, tau_public=0.01) == ""
    out["steps"][0]["seeds"].append({"lcb": 0.04, "disguised": {"lcb": 0.2}})
    assert PS.near_steps(out, margin=0.03, tau_public=0.01)


def test_m4_a_job_near_a_threshold_takes_no_pod_number(tmp_path, monkeypatch):
    import cascade.laneb_arch.service as S

    from .test_laneb_arch_disguise import _job_ctx

    calls = []
    real = S._decide

    def spy(*a, **k):
        calls.append((k.get("near_check", False), PS.current() is not None))
        return real(*a, **k)

    rows = {}
    for near in (False, True):
        monkeypatch.setattr(PS, "NEAR_BAND", 100.0 if near else -1.0)
        monkeypatch.setattr(S, "_decide", spy)
        ctx, key, _ = _job_ctx(tmp_path / str(near), monkeypatch, mode="enforce")
        _scoring(ctx, [])
        calls.clear()
        assert S.run_job(ctx, key) == "judged"
        rows[near] = Ledger(ctx.state).get(key)["row"]
        assert calls == ([(True, True), (False, False)] if near else [(True, True)])
    assert rows[True] == rows[False]


def test_m4_a_retro_step_near_its_bar_is_replayed_on_the_box(tmp_path, monkeypatch):
    v, d, p, farm, crowns = _retro_setup(tmp_path / "a", pods=3)
    base = d._retro_run(p, v.state, crowns, REF)
    monkeypatch.setattr(PS, "NEAR_BAND", 100.0)
    v2, d2, p2, farm2, crowns2 = _retro_setup(tmp_path / "b", pods=3)
    out = d2._retro_run(p2, v2.state, crowns2, REF)
    assert _strip(out) == _strip(base)
    assert [x["pod_scores"] for x in out["pods"]] == [False] * 3


def test_m5_a_pod_timestral_the_eval_host_disagrees_with_is_replaced(tmp_path, monkeypatch,
                                                                   caplog):
    import logging

    from cascade.laneb_arch.service import run_job

    from .test_laneb_arch_disguise import _fake_reference, _job_ctx

    results = {}
    for case in ("same", "differs", "down"):
        ctx, key, _ = _job_ctx(tmp_path / case, monkeypatch, mode="enforce")
        targets = ctx.transport(None).targets
        host = _fake_reference(targets, noise=0.5 if case == "same" else 3.0)
        asked: list = []

        def check(wins, host=host, asked=asked, case=case):
            asked.append(len(wins))
            if case == "down":
                raise PS.TimCheckUnavailable("eval host busy")
            return host(wins)

        ctx.extra = {**ctx.extra, "tim_check": check}
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            st = run_job(ctx, key)
        job = Ledger(ctx.state).get(key)
        assert (st == "judged") == (case != "down")
        results[case] = (job.get("row"), list(asked), caplog.text + str(job.get("error")))
    row_same, asked, text = results["same"]
    assert len(asked) == 1 and asked[0] <= 64 and "timestral_mismatch" not in text
    row_diff, asked, text = results["differs"]
    assert len(asked) == 2 and asked[1] >= asked[0] and "laneb_pod_timestral_mismatch" in text
    assert row_diff["target_lcb"] != row_same["target_lcb"]      # the eval host's numbers
    # re-audit N2: never fail open under enforce: ours, retried, never charged
    row_down, asked, text = results["down"]
    assert row_down is None and "reference_unavailable" in text


def test_m5_the_retro_takes_the_eval_host_s_timestral_after_a_mismatch(tmp_path, caplog):
    import logging

    v, d, p, farm, crowns = _retro_setup(tmp_path, pods=3)
    farm.tim_host = lambda h, hz: farm.forecast(h, hz, "k1")       # not the pods' Timestral
    with caplog.at_level(logging.ERROR):
        out = d._retro_run(p, v.state, crowns, REF)
    assert out["state"] == SD.COMPLETE and "laneb_pod_timestral_mismatch retro" in caplog.text
    assert farm.spot[-1] == 80                                    # every copy from the host


def test_m6_and_l3_a_job_pod_s_ttl_covers_its_bound_and_it_dies_before_the_verdict(
        tmp_path, monkeypatch):
    import cascade.laneb_arch.service as S

    from .test_laneb_arch_disguise import _job_ctx

    ctx, key, prov = _job_ctx(tmp_path, monkeypatch, mode="enforce")
    seen = {}

    def rent(*, sku, image, label, ttl_s=None):
        seen["ttl"] = ttl_s
        return PodHandle(pod_id="pod0", host="10.0.0.1", port=22)

    prov.rent = rent
    real = S._decide

    def spy(*a, **k):
        seen["terminated_before_verdict"] = list(prov.terminated)
        return real(*a, **k)

    monkeypatch.setattr(S, "_decide", spy)
    assert S.run_job(ctx, key) == "judged"
    assert seen["ttl"] >= ctx.cfg.job_timeout_seconds + PS.SCORE_TIMEOUT_S + 3600.0
    assert seen["terminated_before_verdict"] == ["pod0"] and prov.terminated == ["pod0"]


def _disk(monkeypatch, free_gib):
    import shutil as sh

    real = sh.disk_usage
    monkeypatch.setattr(sh, "disk_usage", lambda p: real(p)._replace(
        free=int(free_gib * 2 ** 30)))


def test_h1_reservations_add_up_and_refuse_as_infra(tmp_path, monkeypatch):
    _disk(monkeypatch, 10)
    a = PS.DiskReservation(tmp_path, "a", 3 * 2 ** 30)
    with pytest.raises(PodInfraError, match="disk"):
        PS.DiskReservation(tmp_path, "b", 2 * 2 ** 30)        # 3 + 2 + 6 margin > 10
    a.release()
    PS.DiskReservation(tmp_path, "b", 2 * 2 ** 30).release()
    with pytest.raises(PodInfraError, match="disk before the pull"):
        PS.check_free(tmp_path, 5 * 2 ** 30, "pull")


def test_h1_a_job_without_disk_for_its_reply_is_ours_and_rents_nothing(tmp_path, monkeypatch):
    from cascade.laneb_arch.service import run_job

    from .test_laneb_arch_disguise import _job_ctx

    ctx, key, prov = _job_ctx(tmp_path, monkeypatch, mode="enforce")
    _disk(monkeypatch, 1)
    st = run_job(ctx, key)
    job = Ledger(ctx.state).get(key)
    assert st != "judged" and "disk" in job["error"] and prov.rented == []


def test_h1_a_retro_without_disk_for_its_replies_rents_nothing(tmp_path, monkeypatch):
    v, d, p, farm, crowns = _retro_setup(tmp_path, pods=3)
    _disk(monkeypatch, 1)
    out = d._retro_run(p, v.state, crowns, REF)
    assert out["state"] == SD.INCOMPLETE and "disk" in out["why"] and farm.rented == []


def _rent_label(j):
    import hashlib

    return f"laneb-dretro-{hashlib.sha256(f'disguise_retro:900|{j}'.encode()).hexdigest()[:10]}"


@pytest.mark.parametrize("fails,pods_used,state", [({1: 1}, 3, SD.COMPLETE),
                                                    ({1: 2}, 2, SD.COMPLETE),
                                                    ({1: 2, 2: 2}, 0, SD.INCOMPLETE)])
def test_m1_a_failed_rent_is_retried_then_the_kings_are_dealt_to_the_pods_obtained(
        tmp_path, fails, pods_used, state):
    one = _retro_setup(tmp_path / "one", pods=1)
    base = one[1]._retro_run(one[2], one[0].state, one[4], REF)
    v, d, p, farm, crowns = _retro_setup(tmp_path / "fan", pods=3)
    left = {_rent_label(j): n for j, n in fails.items()}
    real = farm.rent

    def rent(*, sku, image, label, ttl_s=None):
        if left.get(label):
            left[label] -= 1
            raise PodInfraError("no offer")
        return real(sku=sku, image=image, label=label, ttl_s=ttl_s)

    farm.rent = rent
    out = d._retro_run(p, v.state, crowns, REF)
    assert out["state"] == state
    assert sorted(farm.terminated) == sorted(pid for pid, _t in farm.rented)
    if state == SD.COMPLETE:
        assert _strip(out) == _strip(base) and len(out["pods"]) == pods_used
        assert sorted(s for x in out["pods"] for s in x["kings"]) == ["k0", "k1", "k2"]
    else:
        assert "rent: 1 of 3 pods" in out["why"] and len(farm.rented) == 1


def test_m7_the_sweep_removes_what_can_never_be_rescued(tmp_path, monkeypatch):
    import cascade.laneb_arch.dispatch as D

    v, d, p, farm, crowns = _retro_setup(tmp_path, pods=3)
    work = Path(d.cfg.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    partial = work / "laneb_disguise_retro_partial"
    (partial / "s0" / "req").mkdir(parents=True)
    (partial / "s0" / "req" / "request.json").write_text("{}")
    scratch = work / "laneb_retro_rescue_check_x"
    scratch.mkdir()
    keep = work / "laneb_disguise_retro_keep"
    stale = work / "laneb_disguise_retro_stale"
    for dd in (keep, stale):
        dd.mkdir()
    found = {str(keep): (900, []), str(stale): (0, [])}
    monkeypatch.setattr(D, "_saved_attempt", lambda dd, schema: found.get(str(dd)))
    import os

    old_t = _time_now() - 2 * D.DEAD_MIN_AGE_S             # final audit MED-1: not recent
    for dd in (partial, stale, keep):
        os.utime(dd, (old_t, old_t))
    d._retro_sweep()
    assert keep.is_dir() and not partial.exists() and not scratch.exists()
    assert not stale.exists()                     # older than this run's start (900)


def test_m8_the_rescue_reloads_only_a_verified_table(tmp_path, monkeypatch):
    import cascade.laneb_arch.dispatch as D

    v2, d2, p2, farm2, crowns2 = _retro_setup(tmp_path, pods=3)
    real_rm = shutil.rmtree
    monkeypatch.setattr(D.shutil, "rmtree", lambda path, *a, **k: None
                        if "laneb_disguise_retro_" in str(path) else real_rm(path, *a, **k))
    def killed(*a, **k):
        raise SystemExit("OOM-killed")

    d2._retro_score = killed
    try:
        with pytest.raises(SystemExit):
            d2._retro_run(p2, v2.state, crowns2, REF)
    finally:
        monkeypatch.undo()
        del d2._retro_score
    (saved,) = Path(d2.cfg.work_dir).glob("laneb_disguise_retro_*")
    (saved / "s1" / "scores.verified").unlink()
    d2.prepare = lambda b, chain, force=False: p2
    d2.chain_factory = lambda: None
    out = d2._retro_run(SimpleNamespace(boundary=1800), v2.state, crowns2, REF)
    assert [x["pod_scores"] for x in out["pods"]] == [True, False, True]


# ── re-audit of 66b57fd4 (2026-12-30) ───────────────────────────────────────


def test_n1_a_near_verdict_after_a_timestral_mismatch_keeps_the_eval_host_s(tmp_path,
                                                                           monkeypatch):
    """The re-audit probe, inverted: every load of the reference after a
    mismatch is the eval host's, the near re-decide signs the far row, and the
    disguise record is written once."""
    import cascade.laneb_arch.service as S

    from .test_laneb_arch_disguise import _fake_reference, _job_ctx

    real_load, real_rec = S._Disguise._load_reference, S._Disguise.record

    def run(tmp, near):
        monkeypatch.setattr(PS, "NEAR_BAND", 100.0 if near else -1.0)
        ctx, key, _ = _job_ctx(tmp, monkeypatch, mode="enforce")
        _scoring(ctx, [])
        host = _fake_reference(ctx.transport(None).targets, noise=3.0)
        used, records = [], []

        def load(self, out):
            over = ((self.ctx.extra or {}).get("dis_ref_q") or {}).get(self.key)
            used.append("eval_host" if over is not None else "pod")
            return real_load(self, out)

        def rec(self, v):
            records.append(1)
            return real_rec(self, v)

        monkeypatch.setattr(S._Disguise, "_load_reference", load)
        monkeypatch.setattr(S._Disguise, "record", rec)
        ctx.extra = {**ctx.extra, "tim_check": lambda wins: host(wins)}
        assert S.run_job(ctx, key) == "judged"
        assert "dis_ref_q" not in ctx.extra or key not in ctx.extra["dis_ref_q"]
        return Ledger(ctx.state).get(key)["row"], used, records

    row_far, used_far, rec_far = run(tmp_path / "far", False)
    row_near, used_near, rec_near = run(tmp_path / "near", True)
    assert used_far == ["eval_host"] and used_near == ["eval_host", "eval_host"]
    assert row_near == row_far and rec_far == [1] and rec_near == [1]


def test_n2_a_caught_pod_is_quarantined_and_the_tolerance_follows_the_spread(tmp_path,
                                                                            monkeypatch):
    from cascade.laneb_arch.service import run_job

    from .test_laneb_arch_disguise import _fake_reference, _job_ctx

    ctx, key, prov = _job_ctx(tmp_path, monkeypatch, mode="enforce")
    ctx.cfg = replace(ctx.cfg, laneb_quarantine_on_mismatch=True)     # final audit: the knob
    host = _fake_reference(ctx.transport(None).targets, noise=3.0)
    ctx.extra = {**ctx.extra, "tim_check": lambda wins: host(wins)}
    got = []
    prov.quarantine = lambda pod, why: got.append((pod.pod_id, why))
    assert run_job(ctx, key) == "judged"
    assert got and got[0][0] == "pod0" and "Timestral mismatch" in got[0][1]
    # a forged score table quarantines its pod too
    ctx2, key2, prov2 = _job_ctx(tmp_path / "b", monkeypatch, mode="enforce")
    ctx2.cfg = replace(ctx2.cfg, laneb_quarantine_on_mismatch=True)
    log: list = []
    _scoring(ctx2, log)
    q2 = []
    prov2.quarantine = lambda pod, why: q2.append(why)
    import cascade.laneb_arch.service as S

    monkeypatch.setattr(PS, "verify", lambda *a, **k: "main|entry_q[0]: score forged")
    assert S.run_job(ctx2, key2) == "judged"
    assert q2 and "score table rejected" in q2[0]
    # the tolerance: 2 % of the spread / naive change, never 1 % of a big level
    level = np.full((16, 9), 1000.0) + np.linspace(-1, 1, 9)
    tol = PS.spot_tolerance(level, 1000.0 + np.sin(np.arange(64)))
    assert tol < 1.0 < 0.01 * 1000.0


def test_n3_a_disk_refusal_spends_no_attempt_and_is_crit_once(tmp_path, monkeypatch, caplog):
    import logging

    import cascade.laneb_arch.service as S

    from .test_laneb_arch_disguise import _job_ctx

    S._DISK_CRIT.clear()
    with caplog.at_level(logging.WARNING):
        for i in range(2):
            ctx, key, prov = _job_ctx(tmp_path / str(i), monkeypatch, mode="enforce")
            _disk(monkeypatch, 1)
            S.run_job(ctx, key)
            job = Ledger(ctx.state).get(key)
            assert job["status"] == "failed" and job["attempts"] == 0 and prov.rented == []
            monkeypatch.undo()
    assert caplog.text.count("laneb_disk_short CRIT") == 1


def test_n3_a_retro_disk_refusal_is_not_a_try(tmp_path, monkeypatch):
    v, d, p, farm, crowns = _retro_setup(tmp_path, pods=3)
    _disk(monkeypatch, 1)
    out = d._retro_run(p, v.state, crowns, REF)
    assert out["cause"] == "disk" and farm.rented == []


def test_n3_decided_and_rejected_attempt_dirs_are_swept(tmp_path, monkeypatch):
    import cascade.laneb_arch.dispatch as D

    v, d, p, farm, crowns = _retro_setup(tmp_path, pods=3)
    work = Path(d.cfg.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    saved = work / "laneb_disguise_retro_saved"
    saved.mkdir()
    monkeypatch.setattr(D, "_saved_attempt", lambda dd, schema: (900, []))
    d._retro_sweep()
    assert saved.is_dir()                                # the testing run may rescue it
    rejected = work / "rejected_laneb_disguise_retro_x"
    rejected.mkdir()
    DR.run_record(v.state)["state"] = DR.DECIDED
    d._retro_sweep(1800)
    assert saved.is_dir() and rejected.is_dir()          # kept until applied + 1 boundary
    DR.run_record(v.state).update(state=DR.APPLIED, applied_at=1800)
    d._retro_sweep(1800)
    assert saved.is_dir() and rejected.is_dir()          # the applying boundary itself
    d._retro_sweep(2700)
    assert not saved.exists() and not rejected.exists()  # one boundary after: disk only


def test_n3_the_boundary_sweeps_job_dirs_and_bounds_the_entries_cache(tmp_path, monkeypatch):
    import os

    import cascade.laneb_arch.dispatch as D

    v, d, p, farm, crowns = _retro_setup(tmp_path, pods=3)
    work = Path(d.cfg.work_dir)
    (work / "laneb_arch_job_old" / "req").mkdir(parents=True)
    ent = work / "entries"
    # 1 open (the intake's revealed queue), c the sitting king (the chain), 2 and 3 neither
    names = {"1": "1" * 64, "2": "2" * 64, "3": "3" * 64, "c": "c" * 64}
    for i, k in enumerate(("1", "2", "3", "c")):
        (ent / names[k]).mkdir(parents=True)
        (ent / names[k] / "weights.safetensors").write_bytes(b"\0" * 1000)
        os.utime(ent / names[k], (1000 + i, 1000 + i))
    monkeypatch.setattr(D, "ENTRIES_BUDGET_BYTES", 3500)
    d.cfg = replace(d.cfg, intake_state_dir=tmp_path / "intake")
    (tmp_path / "intake").mkdir()
    from cascade.laneb_arch.intake import QUEUE_FILENAME, REVEALED

    (tmp_path / "intake" / QUEUE_FILENAME).write_text(json.dumps(
        {"entries": [{"digest": names["1"], "state": REVEALED}]}))
    (ent / ("d" * 64 + ".part")).mkdir()                  # a download in flight
    (ent / ("d" * 64 + ".part") / "w").write_bytes(b"\0" * 5000)
    d._disk_hygiene()
    assert not (work / "laneb_arch_job_old").exists()
    # least recently used first, never the king; 2027-01-02: an OPEN entry is
    # no longer kept past the budget (75 open entries held 20 GiB): 1 goes and
    # is fetched again, lazily, when a boundary needs it
    assert sorted(x.name[0] for x in ent.iterdir()) == ["2", "3", "c", "d"]
    # audit 1163 LOW: by last USE, not creation: 1 used now outlives 2
    (ent / names["1"]).mkdir()
    (ent / names["1"] / "weights.safetensors").write_bytes(b"\0" * 1000)
    os.utime(ent / names["1"], (900, 900))
    D._touch_used(ent / names["1"])
    assert not (ent / names["1"] / D.ENTRY_USED).exists()   # 2027-01-01: beside, never in
    d._disk_hygiene()
    assert sorted(x.name[0] for x in ent.iterdir() if not x.name.startswith(".")) \
        == ["1", "3", "c", "d"]


def test_n4_a_reservation_shrinks_as_its_bytes_land(tmp_path, monkeypatch):
    _disk(monkeypatch, 10)
    a = PS.DiskReservation(tmp_path, "a", 3 * 2 ** 30)
    with pytest.raises(PodInfraError):
        PS.DiskReservation(tmp_path, "b", 2 * 2 ** 30)
    a.reduce(3 * 2 ** 30)                                # pulled: in the free space now
    PS.DiskReservation(tmp_path, "b", 2 * 2 ** 30).release()
    a.release()


def test_n5_a_pod_waits_for_the_slowest_sibling_s_deadline_not_a_fixed_time(monkeypatch):
    import cascade.laneb_arch.dispatch as D

    lock, stop, ev = threading.Lock(), threading.Event(), threading.Event()
    now = [1000.0]
    monkeypatch.setattr(D.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(ev, "wait", lambda t=None: now.__setitem__(0, now[0] + 600.0))
    pulled = {"deadlines": {0: 1000.0, 1: 9000.0}, "of": 2}
    assert D._wait_all_pulled(ev, stop, pulled, lock) is False
    assert now[0] > 9000.0 + D.RETRO_SCORE_SLACK_S       # waited past the slowest's deadline
    ev2 = threading.Event()
    ev2.set()
    assert D._wait_all_pulled(ev2, stop, {"deadlines": {}, "of": 2}, lock) is True


def test_n6_a_non_binding_verdict_s_live_guard_counts():
    from cascade.laneb_arch.config import ArchConfig
    from cascade.laneb_arch.stats import Verdict

    from .test_laneb_arch_service import TERMS as T

    cfg = replace(ArchConfig(), live_guard_tau=0.01)
    v = Verdict(passed=False, target_lcb=0.3, live_gain=0.0, public_lcb=0.3, public_gain=0.3,
                n_live=10, n_live_clusters=5, n_public=10, inconclusive="", guard_reason="",
                live_lcb=-0.011)
    assert "live lcb" in PS.near_verdict(v, terms=T, cfg=cfg)


def test_low_a_rent_whose_record_fails_still_returns_its_pod(tmp_path, monkeypatch):
    v, d, p, farm, crowns = _retro_setup(tmp_path, pods=3)
    real = d._retro_pod
    calls = []

    def flaky(pod, *, alive):
        calls.append(alive)
        if alive and len(calls) == 1:
            raise OSError("state write")
        return real(pod, alive=alive)

    d._retro_pod = flaky
    out = d._retro_run(p, v.state, crowns, REF)
    assert out["state"] == SD.COMPLETE and len(farm.rented) == 3
    assert sorted(farm.terminated) == sorted(pid for pid, _t in farm.rented)


# ── audit 1163 (2026-12-30) ─────────────────────────────────────────────────


def test_a1_the_quarantine_is_lane_b_s_own_24_h_record_never_the_shared_lium_one(
        tmp_path, monkeypatch):
    import cascade.laneb_arch.dispatch as D
    import cascade.provision.core as core
    import cascade.provision.lium_identity as LI

    shared = []
    monkeypatch.setattr(core, "record_host_quarantine", lambda *a, **k: shared.append(a))
    monkeypatch.setattr(LI, "mark_executor_bad", lambda *a, **k: shared.append(a))
    prov = D.LiumJudgeProvider.__new__(D.LiumJudgeProvider)
    prov._lock, prov._bad, prov._bad_hosts = threading.Lock(), set(), set()
    prov._executor_of = {"pod9": "exec-123"}
    prov.cfg = SimpleNamespace(work_dir=tmp_path)
    prov.quarantine(PodHandle(pod_id="pod9", host="91.224.44.222", port=22), "tim mismatch")
    assert shared == []                                 # never the shared Lium records
    ids, hosts = D._quarantine_load(tmp_path)
    assert ids == {"exec-123"} and hosts == {"91.224.44.222"}
    doc = json.loads((tmp_path / D.QUARANTINE_FILE).read_text())
    assert abs(doc["executors"]["exec-123"]["until"] - _time_now() - D.QUARANTINE_S) < 60


def _time_now():
    import time

    return time.time()


def test_a1_the_mismatch_quarantine_is_log_only_unless_the_knob_is_on(tmp_path, caplog):
    import logging

    from cascade.laneb_arch.config import ArchConfig, config_problems, load_arch_config
    from cascade.laneb_arch.service import quarantine

    got = []
    prov = SimpleNamespace(quarantine=lambda pod, why: got.append(why))
    pod = PodHandle(pod_id="p", host="h", port=22)
    with caplog.at_level(logging.ERROR):
        quarantine(prov, pod, "Timestral mismatch", ArchConfig())
    assert got == [] and "laneb_pod_mismatch" in caplog.text
    quarantine(prov, pod, "Timestral mismatch",
               replace(ArchConfig(), laneb_quarantine_on_mismatch=True))
    assert got == ["Timestral mismatch"]
    f = tmp_path / "laneb_arch.toml"
    f.write_text("[lane_b_arch]\nlaneb_quarantine_on_mismatch = true\n")
    assert load_arch_config(f).laneb_quarantine_on_mismatch is True
    with pytest.raises(ValueError, match="laneb_quarantine_on_mismatch must be true or false"):
        replace(ArchConfig(), laneb_quarantine_on_mismatch="yes")
    assert config_problems(ArchConfig()) == [] or all(
        "laneb_quarantine" not in x for x in config_problems(ArchConfig()))


def test_a3_only_a_mismatch_beyond_rounding_is_forgery():
    assert not PS.is_forgery("verification: ulp main|bar_q[0]: (0, 1.0, 1.0) != box ...")
    assert PS.is_forgery("verification: score main|bar_q[0]: (0, 1.0, 1.0) != box ...")
    assert PS.is_forgery("verification: main|bar_q[0]: not the forecast the box pulled")


def test_a3_a_last_bit_score_difference_is_ulp_not_forgery(tmp_path):
    ws = _windows(12, 12)
    table, recs, fcs = _score(tmp_path, ws, {"bar_q": _fc(ws, 0.6, 1)})
    t = PS.PodScores()
    for i, (s_, mo, j, pos, sc, d) in enumerate(table.entries):
        code, c, m = table.value(i)
        if code == PS.OK:
            c = float(np.nextafter(c, np.inf))
        t.add(s_, mo, j, pos, sc, d, code, c, m)
    why = PS.verify(t, windows={"main": recs}, forecasts=fcs)
    assert why.startswith("ulp ") and not PS.is_forgery(f"verification: {why}")


def test_a2_the_spot_sample_is_five_percent_at_least_64_at_most_600():
    seen = []

    class R:
        def sample(self, pop, k):
            seen.append(k)
            return list(range(k))

    wins = [{"history": np.ones(8), "h": 4} for _ in range(20_000)]
    q = [np.zeros((4, 9))] * 20_000
    PS.tim_spot_check(q, wins, lambda ws: [np.zeros((4, 9))] * len(ws), rng=R())
    PS.tim_spot_check(q[:100], wins[:100], lambda ws: [np.zeros((4, 9))] * len(ws), rng=R())
    PS.tim_spot_check(q[:4000], wins[:4000], lambda ws: [np.zeros((4, 9))] * len(ws), rng=R())
    assert seen == [600, 64, 200]
    with pytest.raises(PS.TimCheckUnavailable, match="returned"):
        PS.tim_spot_check(q[:100], wins[:100], lambda ws: [], rng=R())


def test_a2_a_near_verdict_takes_the_eval_host_s_timestral_for_every_copy(tmp_path,
                                                                        monkeypatch):
    import cascade.laneb_arch.service as S

    from .test_laneb_arch_disguise import _fake_reference, _job_ctx

    monkeypatch.setattr(PS, "NEAR_BAND", 100.0)
    ctx, key, _ = _job_ctx(tmp_path, monkeypatch, mode="enforce")
    _scoring(ctx, [])
    host = _fake_reference(ctx.transport(None).targets)
    asked = []
    ctx.extra = {**ctx.extra, "tim_check": lambda w: asked.append(len(w)) or host(w)}
    assert S.run_job(ctx, key) == "judged"
    n_dis = len([1 for _ in range(asked[-1])])
    assert len(asked) == 2 and asked[1] == n_dis and asked[1] >= asked[0]


def test_low_an_override_of_the_wrong_length_is_reference_unavailable(tmp_path, monkeypatch):
    import cascade.laneb_arch.service as S

    from .test_laneb_arch_disguise import _job_ctx

    ctx, key, _ = _job_ctx(tmp_path, monkeypatch, mode="enforce")
    ctx.extra = {**ctx.extra, "dis_ref_q": {key: [np.zeros((16, 9))]}}
    real = S._tim_spot_check
    monkeypatch.setattr(S, "_tim_spot_check", lambda *a, **k: None)
    st = S.run_job(ctx, key)
    assert st != "judged" and "reference_unavailable" in Ledger(ctx.state).get(key)["error"]
    del real


# ── final audit of #1163 (2026-12-30) ───────────────────────────────────────


def test_high1_a_background_retro_s_dirs_survive_the_boundary_sweep(tmp_path):
    import os

    import cascade.laneb_arch.dispatch as D

    v, d, p, farm, crowns = _retro_setup(tmp_path, pods=3)
    work = Path(d.cfg.work_dir)
    inflight = work / "laneb_disguise_retro_inflight"            # its pods still forecast
    (inflight / "s0" / "req").mkdir(parents=True)
    scratch = work / "laneb_retro_rescue_t_x"                    # a running rescue's targets
    scratch.mkdir()
    old_t = _time_now() - 10 * D.DEAD_MIN_AGE_S
    for dd in (inflight, scratch):
        os.utime(dd, (old_t, old_t))
    stop = threading.Event()
    t = threading.Thread(target=stop.wait, name="laneb-disguise-retro", daemon=True)
    t.start()
    d._retro_bg = {"thread": t, "cancel": threading.Event(), "bound_at": 0.0}
    try:
        d._disk_hygiene(9_000)                                   # a boundary spans the retro
        d._retro_sweep(9_000)
        assert inflight.is_dir() and scratch.is_dir()
    finally:
        stop.set()
        t.join(5)
    d._disk_hygiene(9_900)                                       # the thread is gone
    assert not inflight.exists() and not scratch.exists()


def test_med1_a_read_error_or_a_recent_dir_is_kept_never_deleted(tmp_path, monkeypatch):
    import os

    import cascade.laneb_arch.dispatch as D

    v, d, p, farm, crowns = _retro_setup(tmp_path, pods=3)
    work = Path(d.cfg.work_dir)
    flaky = work / "laneb_disguise_retro_flaky"
    (flaky / "req").mkdir(parents=True)
    young = work / "laneb_disguise_retro_young"
    (young / "s0" / "req").mkdir(parents=True)
    old_t = _time_now() - 10 * D.DEAD_MIN_AGE_S
    os.utime(flaky, (old_t, old_t))

    def flaky_read(dd, schema):
        if Path(dd) == flaky:
            raise OSError("EIO")
        return None

    monkeypatch.setattr(D, "_saved_attempt", flaky_read)
    d._retro_sweep()
    assert flaky.is_dir() and young.is_dir()
    assert D._attempt_state(flaky, "x")[0] == "unknown"
    assert D._attempt_state(young, "x") == ("unknown", "too recent")
