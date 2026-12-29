"""Box memory of lane B's live windows: one boundary of N waiting jobs.

Torch-free. Measures the box side of :meth:`cascade.laneb_arch.dispatch.
Dispatcher.run_boundary` against a synthetic eval host, for whatever
``cascade`` is on ``PYTHONPATH`` (run it once with the release before the
per-job fetch and once with this one to compare):

* the eval host is a SEPARATE process (``host`` mode: the real
  :func:`cascade.laneb_arch.host_windows.serve` over a synthetic pool, with
  the pool loader and the eligibility rule patched to hand it the
  candidates), so its arrays never count against the box;
* the box (``box`` mode) runs the real ``run_boundary``: the real
  :class:`~cascade.laneb_arch.dispatch.HostWindows` reply / npz parsing (the
  ssh calls replaced by the host process and a file read), the real
  ``plan_jobs`` and the real ``_run_parallel`` / ``_run_one``; each job's
  ``run_job`` re-draws, touches every drawn history and target (the request
  build and the scoring) and is judged. Peak RSS is ``ru_maxrss`` of the box
  process (and the tracemalloc peak of what Python allocated).

Sizes: ``--history`` float64 points + ``--target`` points per window (default
5700 + 64 = ~46 KB, the measured lane B average), ``--cands`` eligible
candidates per job (default 2600, one per series, 26 sources), the release's
``live_windows`` (2000) drawn per job, ``max_parallel_pods`` = 1 (deployed).

    PYTHONPATH=<release> nice -n 19 python -P scripts/laneb_window_memory.py box --jobs 4

Output: one JSON line (jobs, windows drawn, peak RSS MB, tracemalloc peak MB).
Keep the "before" runs small on the 7.9 GB box: it holds every job's windows
twice (the npz bytes and the arrays), ~190 MB a job.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path
from types import SimpleNamespace

SHA = "f" * 64
KD = "d" * 64
BH = "0x" + "ab" * 32


def _cands(n: int, history: int, target: int, sources: int):
    import numpy as np

    rng = np.random.default_rng(0)
    return [{"window_id": f"w{i:05d}", "source": f"s{i % sources}", "series_id": f"ser{i}",
             "pool_series_id": f"p{i}", "history": rng.normal(size=history),
             "target": rng.normal(size=target), "h": int(target),
             "min_target_ts": 10 ** 9 + i, "channels": None, "seasonal_period": 24}
            for i in range(n)]


def host(argv) -> int:
    """The eval host: the real ``serve`` over a synthetic pool."""
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--cands", type=int, required=True)
    p.add_argument("--history", type=int, required=True)
    p.add_argument("--target", type=int, required=True)
    p.add_argument("--sources", type=int, required=True)
    a = p.parse_args(argv)
    import cascade.validator.lane_d as LD
    from cascade.laneb_arch import host_windows as H
    from cascade.laneb_arch import windows as W

    cands = _cands(a.cands, a.history, a.target, a.sources)
    W.load_live_pool = lambda pool_dir, cfg, **kw: ({"sha256": SHA}, {})
    W.series_meta = lambda pool_dir: {}
    W.eligible_live = lambda pool, **kw: cands
    LD.lane_d_config_from_record = lambda rec: None
    root = Path(tempfile.mkdtemp(prefix="lbmem_pool_"))
    reply = H.serve(sys.stdin.buffer.read(), pool_root=root, out=Path(a.out))
    sys.stdout.write(json.dumps(reply, sort_keys=True) + "\n")
    return 0


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def box(argv) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=11)
    p.add_argument("--cands", type=int, default=2600)
    p.add_argument("--history", type=int, default=5700)
    p.add_argument("--target", type=int, default=64)
    p.add_argument("--sources", type=int, default=26)
    p.add_argument("--min-windows", type=int, default=400, help="the floor (terms)")
    p.add_argument("--host-pythonpath", default=None,
                   help="the eval host's release (default: the box's PYTHONPATH)")
    p.add_argument("--no-tracemalloc", action="store_true")
    a = p.parse_args(argv)

    from cascade.laneb_arch import dispatch as D
    from cascade.laneb_arch import service as S
    from cascade.laneb_arch.config import ArchConfig, ConsensusTerms, Timing
    from cascade.laneb_arch.jobs import Ledger
    from cascade.laneb_arch.service import ArchEntry, live_draw
    from cascade.laneb_arch.windows import window_ids_sha256
    from cascade.shared.lane_b import LaneBState

    work = Path(tempfile.mkdtemp(prefix="lbmem_"))
    me = str(Path(__file__).resolve())
    env = dict(os.environ)
    if a.host_pythonpath:
        env["PYTHONPATH"] = a.host_pythonpath
    host_args = ["--cands", str(a.cands), "--history", str(a.history), "--target",
                 str(a.target), "--sources", str(a.sources)]
    served = {"requests": 0, "npz_bytes": 0}

    def ssh(_host, cmd, *, payload, timeout):
        if "cascade.laneb_arch.host_windows" in cmd:
            out = cmd.split("--out ")[1].split()[0]
            local = work / Path(out).name
            served["requests"] += 1
            proc = subprocess.run([sys.executable, "-P", me, "host", "--out", str(local),
                                   *host_args], input=payload, capture_output=True, env=env,
                                  timeout=timeout, check=False)
            served["last"] = local
            return SimpleNamespace(returncode=proc.returncode, stdout=proc.stdout,
                                   stderr=proc.stderr)
        local = served.pop("last")
        data = local.read_bytes()                                 # ssh cat
        local.unlink()
        served["npz_bytes"] = max(served["npz_bytes"], len(data))
        return SimpleNamespace(returncode=0, stdout=data, stderr=b"")

    class V:
        def __init__(self):
            self.state = LaneBState()
            self.cfg = SimpleNamespace(validator=SimpleNamespace(
                state_db_path=str(work / "validator_state.db")))

        def _lane_b(self):
            return self.state

        def _persist_lane_b(self):
            pass

    key = work / "id.pub"
    key.write_text("ssh-ed25519 AAAA test")
    dcfg = D.DispatchConfig(eval_hosts=work / "h.toml", eval_host_name="", eval_cache_dir="/c",
                            eval_pool_root="/p", pool_pins=work / "pins.json",
                            public_indexes={}, work_dir=work / "work",
                            intake_state_dir=work / "intake", ssh_pubkey_path=key)
    tm = Timing(1.0, 0.0, 0.10, "mem")
    cfg = ArchConfig(max_attempts=1, max_parallel_pods=1)
    terms = ConsensusTerms(gain_margin=0.03, alpha=0.05, tau_domain=0.01, tau_public=0.01,
                           min_target_windows=a.min_windows, min_target_clusters=4, bootstrap_B=100)
    hw = D.HostWindows(dcfg)
    hw._host = lambda: SimpleNamespace(workdir="/w", remote_python="python")
    hw._ssh = ssh                     # the eval host process, then ``ssh cat`` = a file read
    if hasattr(hw, "_ssh_to"):
        # 2026-12-29: the npz is streamed into a box file (``ssh cat > file``)
        def ssh_to(_host, cmd, *, fh, timeout):
            import shutil

            local = served.pop("last")
            served["npz_bytes"] = max(served["npz_bytes"], local.stat().st_size)
            with local.open("rb") as src:
                shutil.copyfileobj(src, fh, 1 << 20)
            local.unlink()
            return SimpleNamespace(returncode=0, stderr=b"")

        hw._ssh_to = ssh_to
    trace = {"job_peak_mb": 0.0, "drawn": []}

    def run_job(ctx, k):
        led = Ledger(ctx.state)
        assert led.start(k, max_attempts=1)
        job = led.get(k)
        cands = (S.job_candidates(ctx, k) if getattr(ctx, "fetch_live", None) is not None
                 else list(ctx.live))
        live = live_draw(cands, cfg, settlement=job["settlement"], block_hash=BH,
                         entry_digest=job["entry_digest"], king_digest=job["king_digest"],
                         timing=tm)
        assert window_ids_sha256(live) == job["pins"]["window_ids_sha256"]
        # the request build (histories) and the scoring (targets) touch all
        acc = sum(float(w["history"][-1]) + float(w["target"][0]) for w in live)
        trace["drawn"].append(len(live))
        trace["job_peak_mb"] = max(trace["job_peak_mb"], _rss_mb())
        led.judged(k, {"verdict": "x", "acc": acc})
        return "judged"

    v = V()
    rt = SimpleNamespace(cfg=cfg, state_dir=work)
    d = D.Dispatcher(v, rt, dcfg, chain_factory=lambda: None, provider=SimpleNamespace(),
                     host=hw, run_job=run_job)
    entries = [ArchEntry(hotkey=f"hk{i}", coldkey=f"ck{i}", uid=i, reveal_ts=1,
                         entry_dir=work / str(i), entry_digest=f"{i:064x}")
               for i in range(a.jobs)]
    bar = SimpleNamespace(lane_d_digest=KD, lane_d_reveal_ts=0, arch_reveal_ts=0,
                          lane_d_dir=work, arch_dir=None)
    prep = D.Prepared(boundary=900, boundary_ts=10 ** 9, block_hash=BH,
                      pin={"snapshot": "pool_d-1", "sha256": SHA}, lane_d_cfg=None,
                      entries=entries, bar=bar, terms=terms, timing=tm, lane_d_params=1,
                      param_cap=2, extra={"kind": "lane_d", "bar_digest": KD,
                                          "max_channels": 4})
    d.prepare = lambda boundary, chain: prep
    d.lineage_king = lambda p_: False
    d.lineage_refuse = lambda p_: []
    d.lineage_shadow = lambda p_: None
    d.candidates = lambda p_: [{"key": f"900:{e.entry_digest}:{KD}", "settlement": 900,
                                "entry_digest": e.entry_digest, "king_digest": KD,
                                "t_entry": 1, "t_king": 0, "forward_margin_hours": 1.0,
                                "per_source_cap": 0.10} for e in entries]
    def host_request(p_, jobs):
        req = {"schema": "laneb-arch-host-windows-request/1", "snapshot": "pool_d-1",
               "pool_sha256": SHA, "lane_d": {}, "max_channels": 4, "block_hash": BH,
               "live_windows": int(cfg.live_windows), "jobs": jobs, "public": None}
        if hasattr(D, "job_stubs"):    # the per-job fetch release's plan request
            req["stubs_only"] = True
        return req

    d.host_request = host_request
    d.job_context = lambda p_, state, live, public, entry_dir: SimpleNamespace(
        state=state, live=live, public=public, persist=None, box_lock=d._box_lock)
    import cascade.laneb_arch.windows as W

    W.live_rules_record = lambda cfg_, ld: {"schema": "laneb-live-rules/1"}
    W.live_rules_needed = lambda rules, ld: False
    D.live_rules_record, D.live_rules_needed = W.live_rules_record, W.live_rules_needed
    if not a.no_tracemalloc:
        tracemalloc.start()
    base = _rss_mb()
    t0 = time.monotonic()
    out = d.run_boundary(900)
    peak_tm = tracemalloc.get_traced_memory()[1] / 2 ** 20 if not a.no_tracemalloc else None
    res = {"jobs": a.jobs, "statuses": sorted(set(out)), "drawn_per_job": sorted(set(
        trace["drawn"])), "window_kb": round((a.history + a.target) * 8 / 1024, 1),
        "host_requests": served["requests"],
        "largest_npz_mb": round(served["npz_bytes"] / 2 ** 20, 1),
        "baseline_rss_mb": round(base, 1), "peak_rss_mb": round(_rss_mb(), 1),
        "peak_over_baseline_mb": round(_rss_mb() - base, 1),
        "tracemalloc_peak_mb": None if peak_tm is None else round(peak_tm, 1),
        "seconds": round(time.monotonic() - t0, 1),
        "per_job_fetch": hasattr(S, "job_candidates")}
    print(json.dumps(res, sort_keys=True))
    return 0


if __name__ == "__main__":
    mode, rest = sys.argv[1], sys.argv[2:]
    sys.exit(host(rest) if mode == "host" else box(rest))
