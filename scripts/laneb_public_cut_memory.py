"""Box memory of a lane B job whose public half is lane D's public cut
(owner 2026-12-29 ~07:45, ``[lane_b_arch] public_source = "lane_d_cut"``):
~5,000 lane D public windows with their WHOLE histories (up to 131,072
points), plus the aug guard copies and the disguised copies built from those
same windows.

Torch-free. Runs, for whatever ``cascade`` is on ``PYTHONPATH``:

1. the REAL :meth:`cascade.laneb_arch.dispatch.Dispatcher.host_request` and
   :class:`~cascade.laneb_arch.dispatch.HostWindows` (reply + npz streamed to
   a box file) against the REAL :func:`cascade.laneb_arch.host_windows.serve`
   in a SEPARATE process, whose lane D reader is patched to hand it synthetic
   kept windows;
2. the REAL :func:`cascade.laneb_arch.service.run_job` on those windows (the
   lazy public half, or ``--eager``: every window joined up front, the
   pre-change reading), with a fake pod in a SEPARATE process that forecasts
   every window from the pushed ``histories.npz`` (one window at a time) and
   writes ``forecasts.npz``; the box then scores the job as in production
   (both halves, the aug guard, the disguised half).

Peak RSS is the box process's ``ru_maxrss`` (the host and pod children are
not counted); ``peak_anon_mb`` samples ``RssAnon`` every 20 ms.

    PYTHONPATH=<tree> nice -n 19 python -P scripts/laneb_public_cut_memory.py box
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

SHA = "f" * 64
BH = "0x" + "cd" * 32
LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
# the history lengths of the synthetic lane D kept cut (share, points): the
# public half keeps whole histories up to PUBLIC_MAX_HISTORY = 131,072
LENGTHS = ((40, 2048), (30, 8192), (20, 32768), (8, 65536), (2, 131072))
HORIZONS = (48, 64, 336, 480, 720)


def _length(i: int) -> int:
    k = i % 100
    for share, n in LENGTHS:
        if k < share:
            return n
        k -= share
    return LENGTHS[-1][1]


def _public(n: int, multi_every: int, channels: int) -> list[dict]:
    """``n`` kept lane D public windows (annotated as host_windows.annotate_public
    leaves them), one per series, two sources, 40 datasets."""
    import numpy as np

    out = []
    for i in range(n):
        rng = np.random.default_rng(i)
        L, h = _length(i), HORIZONS[i % len(HORIZONS)]
        C = channels if multi_every and i % multi_every == 0 else 1
        t = np.arange(L + h, dtype=np.float64)
        s = 10 + np.sin(t / (5 + i % 17))[None, :] + rng.normal(0, 0.2, (C, L + h))
        src = "gift_eval_pretrain" if i % 2 else "rmisc"
        hist, tgt = (s[0, :L], s[0, L:]) if C == 1 else (s[:, :L], s[:, L:])
        out.append({"window_id": f"{src}:s{i:05d}:c{L}:h{h}", "series_id": f"s{i:05d}",
                    "source": src, "family": f"ds{i % 40}", "freq": "H",
                    "seasonal_period": 24, "h": h, "pool_series_id": f"{src}:s{i:05d}",
                    "history": hist, "target": tgt, "channels": None})
    return out


def host(argv) -> int:
    """The eval host: the real ``serve``, lane D's reader patched."""
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--public", type=int, required=True)
    p.add_argument("--multi-every", type=int, required=True)
    p.add_argument("--channels", type=int, required=True)
    a = p.parse_args(argv)
    import cascade.eval.lane_d_forecasts as F
    import cascade.validator.lane_d as LD
    from cascade.laneb_arch import host_windows as H
    from cascade.laneb_arch import windows as W

    W.load_live_pool = lambda pool_dir, cfg, **kw: ({"sha256": SHA}, {})
    W.series_meta = lambda pool_dir: {}
    LD.lane_d_config_from_record = lambda rec: None
    F._cut_public_windows = lambda draws, **kw: (
        _public(min(a.public, int(kw["keep"]["total"])), a.multi_every, a.channels), {})
    H.annotate_public = lambda ws, draws: list(ws)
    root = Path(tempfile.mkdtemp(prefix="lbpc_pool_"))
    try:
        reply = H.serve(sys.stdin.buffer.read(), pool_root=root, out=Path(a.out))
    finally:
        shutil.rmtree(root, ignore_errors=True)
    sys.stdout.write(json.dumps(reply, sort_keys=True) + "\n")
    return 0


def pod(argv) -> int:
    """The judge pod: forecasts of every pushed window (bar / entry / base),
    each model's flat ``(R, 9)`` array written to ``forecasts.npz`` window by
    window (the pod's memory is not what is measured)."""
    import zipfile

    import numpy as np
    from numpy.lib import format as npf

    p = argparse.ArgumentParser()
    p.add_argument("--req", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    req, out = Path(a.req), Path(a.out)
    spec = json.loads((req / "request.json").read_text())
    n, hz = int(spec["n"]), spec["horizons"]
    lv = np.asarray(LEVELS) - 0.5
    shapes = []
    with np.load(req / "histories.npz") as z:
        for i in range(n):
            hist = z[f"h{i}"]
            shapes.append((1 if hist.ndim == 1 else hist.shape[0], int(hz[i])))
    rows = sum(c * h for c, h in shapes)
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out / "forecasts.npz", "w", zipfile.ZIP_STORED,
                         allowZip64=True) as zf, np.load(req / "histories.npz") as z:
        for name, noise in (("bar_q", 0.6), ("entry_q", 0.3), ("base_q", 0.4)):
            with zf.open(f"{name}.npy", "w", force_zip64=True) as fh:
                npf.write_array_header_2_0(fh, {"descr": "<f8", "fortran_order": False,
                                                "shape": (rows, len(LEVELS))})
                for i, (c, h) in enumerate(shapes):
                    hist = np.atleast_2d(z[f"h{i}"])
                    last = np.nan_to_num(hist[:, -1:], nan=10.0)
                    base = np.repeat(last, h, axis=1)[..., None] + noise * lv
                    fh.write(np.ascontiguousarray(base.reshape(c * h, len(LEVELS)),
                                                  dtype=np.float64).tobytes())
        tix = (spec.get("timestral") or {}).get("idx")
        if tix is not None:
            # owner 2026-12-30: the pod's own Timestral run on the copies, faked
            # each window's last finite value with a small spread
            trows = sum(shapes[i][0] * shapes[i][1] for i in tix)
            with zf.open("tim_q.npy", "w", force_zip64=True) as fh:
                npf.write_array_header_2_0(fh, {"descr": "<f8", "fortran_order": False,
                                                "shape": (trows, len(LEVELS))})
                for i in tix:
                    c, h = shapes[i]
                    hist = np.asarray(z[f"h{i}"], dtype=np.float64)
                    last = float(np.nanmean(hist[..., -8:])) if np.isfinite(hist).any() else 0.0
                    q = np.full((c, h, len(LEVELS)), last) + np.linspace(-0.5, 0.5, len(LEVELS))
                    fh.write(np.ascontiguousarray(q.reshape(c * h, len(LEVELS)),
                                                  dtype=np.float64).tobytes())
    reply = {"schema": spec["_reply_schema"], "job_key": spec["job_key"],
             "ref": {"ok": True, "walls": [1.0]},
             "entry": {"ok": True, "wall_ratio": 1.1, "worst_batch_ratio": 1.2, "peak_mb": 900,
                       "report": {"unique_params": 123}},
             "verify": {"consistency": 1e-4, "graph_state_elements": 120,
                        "ablate": {"all_experts_zero": 0.3,
                                   "blocks.1.ffn": {"experts_permuted": 0.01,
                                                    "router_zero": 0.02}}}}
    (out / "reply.json").write_text(json.dumps(reply))
    return 0


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


class _AnonPeak:
    def __init__(self):
        self.peak, self._stop = 0.0, threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _now(self) -> float:
        with open("/proc/self/status") as f:
            for ln in f:
                if ln.startswith("RssAnon:"):
                    return int(ln.split()[1]) / 1024.0
        return 0.0

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self._now())
            time.sleep(0.02)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()
        self.peak = max(self.peak, self._now())


def _entry(root: Path) -> Path:
    from cascade.laneb_arch.artifact import write_entry_manifest

    (root / "model").mkdir(parents=True)
    (root / "model" / "__init__.py").write_text("def build_model(config, pyramid):\n"
                                                "    return None\n")
    (root / "config.json").write_text("{}")
    raw = json.dumps({"w": {"dtype": "BF16", "shape": [4], "data_offsets": [0, 8]}}).encode()
    (root / "weights.safetensors").write_bytes(len(raw).to_bytes(8, "little") + raw + b"\0" * 8)
    write_entry_manifest(root, context=4096, weights_dtype="BF16")
    return root


def _live(n: int, history: int, h: int) -> list[dict]:
    import numpy as np

    rng = np.random.default_rng(99)
    out = []
    for i in range(n):
        s = 10 + np.sin(np.arange(history + h) / 7.0) + rng.normal(0, 0.1, history + h)
        out.append({"window_id": f"l{i:05d}", "source": f"live{i % 40}",
                    "pool_series_id": f"live:{i}", "history": s[:history],
                    "target": s[history:], "seasonal_period": 1, "h": h})
    return out


def box(argv) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--public", type=int, default=5000)
    p.add_argument("--multi-every", type=int, default=10)
    p.add_argument("--channels", type=int, default=4)
    p.add_argument("--live", type=int, default=2000)
    p.add_argument("--live-history", type=int, default=5700)
    p.add_argument("--aug", type=int, default=800)
    p.add_argument("--disguise", default="enforce", choices=("off", "shadow", "enforce"))
    p.add_argument("--eager", action="store_true",
                   help="join every public window up front (the reading before the change)")
    a = p.parse_args(argv)

    import numpy as np

    import cascade.validator.lane_d as LD
    import cascade.validator.lane_d_public as LP
    from cascade.laneb_arch import dispatch as D
    from cascade.laneb_arch.config import ArchConfig, ConsensusTerms
    from cascade.laneb_arch.jobs import Ledger, job_key
    from cascade.laneb_arch.pod import PodHandle
    from cascade.laneb_arch.pod_job import REPLY_SCHEMA
    from cascade.laneb_arch.service import Bar, JobContext, run_job
    from cascade.shared.lane_b import LaneBState

    work = Path(tempfile.mkdtemp(prefix="lbpc_"))
    me = str(Path(__file__).resolve())
    host_args = ["--public", str(a.public), "--multi-every", str(a.multi_every),
                 "--channels", str(a.channels)]
    served = {"npz_bytes": 0}

    def ssh(_host, cmd, *, payload, timeout):
        out = cmd.split("--out ")[1].split()[0]
        local = work / Path(out).name
        proc = subprocess.run([sys.executable, "-P", me, "host", "--out", str(local),
                               *host_args], input=payload, capture_output=True,
                              env=dict(os.environ), timeout=timeout, check=False)
        served["last"] = local
        return SimpleNamespace(returncode=proc.returncode, stdout=proc.stdout,
                               stderr=proc.stderr)

    def ssh_to(_host, cmd, *, fh, timeout):
        local = served.pop("last")
        served["npz_bytes"] = max(served["npz_bytes"], local.stat().st_size)
        with local.open("rb") as src:
            shutil.copyfileobj(src, fh, 1 << 20)
        local.unlink()
        return SimpleNamespace(returncode=0, stderr=b"")

    key_file = work / "id.pub"
    key_file.write_text("ssh-ed25519 AAAA test")
    dcfg = D.DispatchConfig(eval_hosts=work / "h.toml", eval_host_name="", eval_cache_dir="/c",
                            eval_pool_root="/p", pool_pins=work / "pins.json",
                            public_indexes={"gift_eval_pretrain": "/x", "rmisc": "/y"},
                            work_dir=work / "work", intake_state_dir=work / "intake",
                            ssh_pubkey_path=key_file)
    hw = D.HostWindows(dcfg)
    hw._host = lambda: SimpleNamespace(workdir="/w", remote_python="python")
    hw._ssh, hw._ssh_to = ssh, ssh_to
    LD.lane_d_config_record = lambda c: {}
    LD.public_draws = lambda cfg, idx, bh: [{"source": s, "windows": []} for s in sorted(idx)]
    LP.draw_series = lambda draws: {str(d["source"]): 1 for d in draws}
    D.live_rules_record = lambda cfg_, ld: {"schema": "laneb-live-rules/1"}
    D.live_rules_needed = lambda rules, ld: False
    cfg = ArchConfig(public_source="lane_d_cut", aug_guard_mode="shadow", aug_windows=a.aug,
                     aug_min_windows=min(300, a.aug), live_windows=a.live, batch_windows=64, smoke_windows=4, max_attempts=1,
                     disguise_mode=a.disguise, disguise_min_per_family=1,
                     disguise_hidden_k=0)

    class V:
        def __init__(self):
            self.state = LaneBState()
            self.cfg = SimpleNamespace(validator=SimpleNamespace(
                state_db_path=str(work / "validator_state.db")))

        def _lane_b(self):
            return self.state

        def _persist_lane_b(self):
            pass

    d = D.Dispatcher(V(), SimpleNamespace(cfg=cfg, state_dir=work), dcfg,
                     chain_factory=lambda: None, provider=SimpleNamespace(), host=hw,
                     run_job=None)
    prep = SimpleNamespace(boundary=9680400, block_hash=BH,
                           pin={"snapshot": "pool_d-1", "sha256": SHA},
                           lane_d_cfg=SimpleNamespace(horizon=64, contexts=(4096, 8192, 16384)),
                           extra={"max_channels": 32})
    res: dict = {"public_source": cfg.public_source, "eager": bool(a.eager),
                 "disguise_mode": a.disguise, "aug_guard_mode": cfg.aug_guard_mode}
    live = _live(a.live, a.live_history, 64)
    res["baseline_rss_mb"] = round(_rss_mb(), 1)
    t0 = time.time()
    with _AnonPeak() as anon:
        req = d.host_request(prep, [{"key": "j", "settlement": 9680400,
                                     "entry_digest": "1" * 64, "king_digest": "d" * 64,
                                     "t_entry": 0, "t_king": None,
                                     "forward_margin_hours": 1.0, "per_source_cap": 0.1}])
        reply, arrays = hw.windows(req)
        public = (D.public_windows(reply, arrays) if a.eager
                  else D.lazy_public_windows(reply, arrays))
        del reply, arrays
        res["public_windows"] = len(public)
        res["asked_dis_public"] = "dis_public" in req
        res["peak_rss_after_fetch_mb"] = round(_rss_mb(), 1)

        class Provider:
            def rent(self, *, sku, image, label):
                return PodHandle(pod_id="pod0", host="10.0.0.1", port=22)

            def terminate(self, pod_id):
                pass

        class Transport:
            def __init__(self, _pod):
                self.req = None

            def push_code(self, bundle, head):
                pass

            def hello(self):
                from cascade.laneb_arch.handshake import HELLO_SCHEMA

                return {"schema": HELLO_SCHEMA, "git_head": "a" * 40, "package_hash": "b" * 64,
                        "torch_build": "2.4.1+cu124/cuda-12.4", "gpu_model": "NVIDIA L40S",
                        "n_gpus": 1, "credentials": [], "sandbox": "", "mem_limit_mb": 65536}

            def push_dir(self, local, name):
                if name != "req":         # owner 2026-12-30: the score step's targets
                    return
                self.req = Path(local)
                spec = json.loads((self.req / "request.json").read_text())
                spec["_reply_schema"] = REPLY_SCHEMA
                (self.req / "request.json").write_text(json.dumps(spec))
                res["request_npz_mb"] = round((self.req / "histories.npz").stat().st_size
                                              / 2 ** 20, 1)
                res["windows_in_request"] = int(spec["n"])
                res["peak_rss_after_request_mb"] = round(_rss_mb(), 1)

            def run_job(self, *, timeout):
                pass

            def pull(self, local):
                subprocess.run([sys.executable, "-P", me, "pod", "--req", str(self.req),
                                "--out", str(local)], check=True, env=dict(os.environ))
                res["forecasts_npz_mb"] = round((Path(local) / "forecasts.npz").stat().st_size
                                                / 2 ** 20, 1)

        ref = work / "ref"
        ref.mkdir()
        (work / "jobs").mkdir()
        (ref / "config.json").write_text("{}")
        state = LaneBState()
        terms = ConsensusTerms(gain_margin=0.03, alpha=0.05, tau_domain=0.01, tau_public=0.01,
                               min_target_windows=100, min_target_clusters=5,
                               bootstrap_B=2000)
        ctx = JobContext(state=state, persist=lambda: None, cfg=cfg, terms=terms,
                         bar=Bar(lane_d_digest="d" * 64, lane_d_dir=ref, lane_d_context=4096,
                                 lane_d_reveal_ts=0),
                         contexts=(4096, 8192, 16384), horizon=64, base_moe={},
                         param_cap=10 ** 6, pyramid_sha256="e" * 64,
                         expected_git_head="a" * 40, expected_package_hash="b" * 64,
                         provider=Provider(), transport=Transport,
                         code_bundle=lambda: (b"bundle", "a" * 40), live=live, public=public,
                         block_hash=BH, work=work / "jobs",
                         extra={"entry_dir": _entry(work / "entry"),
                                "disguise_dir": str(work / "dis")})
        k = job_key(9680400, "1" * 64, "d" * 64)
        Ledger(state).ensure(k, hotkey="hk", uid=5, reveal_ts=100, king_kind="lane_d")
        status = run_job(ctx, k)
    job = Ledger(state).get(k)
    row = job.get("row") or {}
    res.update(status=status, fail=job.get("last_error") or job.get("error"),
               n_public=row.get("n_public"), n_live=row.get("n_live"),
               aug_n=row.get("aug_n"), passed=row.get("passed"),
               peak_rss_mb=round(_rss_mb(), 1), peak_anon_mb=round(anon.peak, 1),
               seconds=round(time.time() - t0, 1),
               largest_npz_mb=round(served["npz_bytes"] / 2 ** 20, 1),
               public_bytes_mb=round(sum(
                   np.asarray(w["history"]).nbytes + np.asarray(w["target"]).nbytes
                   for w in public) / 2 ** 20, 1))
    with contextlib.suppress(Exception):
        res["disguise_counts"] = json.loads(next((work / "dis").rglob("*.json")).read_text()
                                            ).get("counts")
    shutil.rmtree(work, ignore_errors=True)
    print(json.dumps(res, sort_keys=True))
    return 0


if __name__ == "__main__":
    mode, rest = sys.argv[1], sys.argv[2:]
    sys.exit({"host": host, "pod": pod}.get(mode, box)(rest))
