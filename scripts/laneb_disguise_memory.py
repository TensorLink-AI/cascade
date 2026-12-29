"""Box memory of lane B's disguise retro: the eval-host fetch of its parents
and the copies built from them (2026-12-29 dry run of #1155: the retro pulled
the whole public half, 1.21 GB of npz at ``public_windows`` 3000, and held it
three times over to use only the disguise parents).

Torch-free. Runs the REAL :meth:`cascade.laneb_arch.dispatch.Dispatcher.
_retro_run` (its host request, the real :class:`~cascade.laneb_arch.dispatch.
HostWindows` reply / npz handling and the real
:func:`cascade.laneb_arch.disguise.build_windows`) against a synthetic eval
host in a SEPARATE process (the real :func:`cascade.laneb_arch.host_windows.
serve` with its readers patched to hand it synthetic windows), for whatever
``cascade`` is on ``PYTHONPATH``. Run it once with the release before the fix
and once with this one to compare. The run stops right after the copies are
built (no pod is rented).

* ``--public`` / ``--aug`` windows of ``--history`` points (the BOOM / TIME
  public half and aug parents a release before the fix pulls; its own
  ``dis_n_keep`` parents come from the same suites, also ``--history``);
* ``--dis`` lane D public windows of ``--dis-history`` points (the parents
  this release asks for; the eval host cuts each history to
  ``disguise.PARENT_MAX_HISTORY``).

Output: one JSON line: peak RSS (``ru_maxrss``) after the fetch and after the
copies, the largest npz, the parents and copies per family.

    PYTHONPATH=<tree> nice -n 19 python -P scripts/laneb_disguise_memory.py box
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
from pathlib import Path
from types import SimpleNamespace

SHA = "f" * 64
REF = "e" * 64
BH = "0x" + "ab" * 32


def _wins(n: int, history: int, h: int, source: str, *, prefix: str, datasets: int = 20):
    import numpy as np

    rng = np.random.default_rng(len(prefix) + n)
    out = []
    for i in range(n):
        t = np.arange(history + h, dtype=np.float64)
        s = 10 + np.sin(t / (5 + i % 17)) + rng.normal(0, 0.2, history + h)
        out.append({"window_id": f"{source}:{prefix}{i:05d}:{history}:h{h}", "source": source,
                    "family": f"ds{i % datasets}", "series_id": f"{prefix}{i}",
                    "pool_series_id": f"{source}:{prefix}{i}", "freq": "H",
                    "seasonal_period": 24, "h": h, "history": s[:history],
                    "target": s[history:]})
    return out


def host(argv) -> int:
    """The eval host: the real ``serve`` with synthetic readers."""
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--public", type=int, required=True)
    p.add_argument("--aug", type=int, required=True)
    p.add_argument("--history", type=int, required=True)
    p.add_argument("--dis", type=int, required=True)
    p.add_argument("--dis-history", type=int, required=True)
    p.add_argument("--h", type=int, required=True)
    a = p.parse_args(argv)
    import cascade.validator.lane_d as LD
    from cascade.laneb_arch import bench_public as BP
    from cascade.laneb_arch import host_windows as H
    from cascade.laneb_arch import windows as W

    W.load_live_pool = lambda pool_dir, cfg, **kw: ({"sha256": SHA}, {})
    W.series_meta = lambda pool_dir: {}
    LD.lane_d_config_from_record = lambda rec: None
    BP.public_windows_from_suites = lambda root, suites, **kw: (
        _wins(min(a.public, int(kw["n_keep"])), a.history, a.h, "time", prefix="p"),
        {"time": "c" * 40})
    # the aug parents (n_keep = aug_windows) and, in a release before the fix,
    # the disguise parents from the same suites (dis_n_keep), capped at --dis
    BP.aug_windows_from_suites = lambda root, suites, **kw: (
        _wins(min(a.dis, int(kw["n_keep"])), a.history, a.h, "boom",
              prefix=f"a{int(kw['n_keep'])}_"), {"boom": "c" * 40})
    try:
        import cascade.eval.lane_d_forecasts as F

        F._cut_public_windows = lambda draws, **kw: (
            _wins(min(a.dis, int(kw["keep"]["total"])), a.dis_history, a.h,
                  "gift_eval_pretrain", prefix="d"), {})
        H.annotate_public = lambda ws, draws: list(ws)
    except ImportError:
        pass
    root = Path(tempfile.mkdtemp(prefix="lbdis_pool_"))
    try:
        reply = H.serve(sys.stdin.buffer.read(), pool_root=root, out=Path(a.out))
    finally:
        shutil.rmtree(root, ignore_errors=True)
    sys.stdout.write(json.dumps(reply, sort_keys=True) + "\n")
    return 0


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


class _Stop(Exception):
    pass


def box(argv) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--public", type=int, default=3000)
    p.add_argument("--aug", type=int, default=800)
    p.add_argument("--history", type=int, default=6000)
    p.add_argument("--dis", type=int, default=5000)
    p.add_argument("--dis-history", type=int, default=8192)
    p.add_argument("--h", type=int, default=64)
    a = p.parse_args(argv)

    import cascade.validator.lane_d as LD
    from cascade.laneb_arch import disguise as DR
    from cascade.laneb_arch import dispatch as D
    from cascade.laneb_arch.config import ArchConfig
    from cascade.shared.lane_b import LaneBState

    work = Path(tempfile.mkdtemp(prefix="lbdis_"))
    me = str(Path(__file__).resolve())
    host_args = ["--public", str(a.public), "--aug", str(a.aug), "--history", str(a.history),
                 "--dis", str(a.dis), "--dis-history", str(a.dis_history), "--h", str(a.h)]
    served = {"requests": [], "npz_bytes": 0}

    def ssh(_host, cmd, *, payload, timeout):
        if "cascade.laneb_arch.host_windows" in cmd:
            out = cmd.split("--out ")[1].split()[0]
            local = work / Path(out).name
            served["requests"].append(json.loads(payload))
            proc = subprocess.run([sys.executable, "-P", me, "host", "--out", str(local),
                                   *host_args], input=payload, capture_output=True,
                                  env=dict(os.environ), timeout=timeout, check=False)
            served["last"] = local
            return SimpleNamespace(returncode=proc.returncode, stdout=proc.stdout,
                                   stderr=proc.stderr)
        local = served.pop("last")                        # a release before the fix:
        data = local.read_bytes()                         # ``ssh cat`` into memory
        local.unlink()
        served["npz_bytes"] = max(served["npz_bytes"], len(data))
        return SimpleNamespace(returncode=0, stdout=data, stderr=b"")

    def ssh_to(_host, cmd, *, fh, timeout):               # this release: ``ssh cat > file``
        local = served.pop("last")
        served["npz_bytes"] = max(served["npz_bytes"], local.stat().st_size)
        with local.open("rb") as src:
            shutil.copyfileobj(src, fh, 1 << 20)
        local.unlink()
        return SimpleNamespace(returncode=0, stderr=b"")

    key = work / "id.pub"
    key.write_text("ssh-ed25519 AAAA test")
    dcfg = D.DispatchConfig(eval_hosts=work / "h.toml", eval_host_name="", eval_cache_dir="/c",
                            eval_pool_root="/p", pool_pins=work / "pins.json",
                            public_indexes={"gift_eval_pretrain": "/x", "rmisc": "/y"},
                            work_dir=work / "work", intake_state_dir=work / "intake",
                            ssh_pubkey_path=key)
    hw = D.HostWindows(dcfg)
    hw._host = lambda: SimpleNamespace(workdir="/w", remote_python="python")
    hw._ssh = ssh
    if hasattr(hw, "_ssh_to"):
        hw._ssh_to = ssh_to
    # the lane D config / draw records (their content is not what is measured)
    LD.lane_d_config_record = lambda c: {}
    LD.public_draws = lambda cfg, idx, bh: [{"source": s, "windows": []} for s in sorted(idx)]
    import cascade.validator.lane_d_public as LP

    LP.draw_series = lambda draws: {str(d["source"]): 1 for d in draws}
    D.live_rules_record = lambda cfg_, ld: {"schema": "laneb-live-rules/1"}
    D.live_rules_needed = lambda rules, ld: False
    cfg = ArchConfig()
    for k, v in (("public_suites", ("boom", "time")), ("public_windows", int(a.public)),
                 ("aug_guard_mode", "shadow"), ("aug_windows", int(a.aug)),
                 ("disguise_mode", "enforce"), ("disguise_min_per_family", 1),
                 ("disguise_hidden_k", 0)):
        object.__setattr__(cfg, k, v)        # the deployed shape, any size (no validation)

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
    res: dict = {"release_has_fix": hasattr(D, "dis_request")}
    real_build = DR.build_windows

    def build(pool, **kw):
        res["parents"] = len(pool)
        res["sources"] = sorted({str(w.get("source")) for w in pool})
        res["peak_rss_after_fetch_mb"] = round(_rss_mb(), 1)
        out = real_build(pool, **kw)
        res["copies"] = DR.family_counts(out, tuple(cfg.disguise_families))
        res["copy_history_max"] = max((int(__import__("numpy").shape(w["history"])[-1])
                                       for w in out), default=0)
        res["peak_rss_after_copies_mb"] = round(_rss_mb(), 1)
        raise _Stop

    DR.build_windows = build
    prep = SimpleNamespace(boundary=900, block_hash=BH, pin={"snapshot": "pool_d-1",
                                                             "sha256": SHA},
                           lane_d_cfg=SimpleNamespace(horizon=int(a.h), contexts=(4096,)),
                           extra={"max_channels": 4}, bar=SimpleNamespace(lane_d_dir=work))
    res["baseline_rss_mb"] = round(_rss_mb(), 1)
    with contextlib.suppress(_Stop):
        d._retro_run(prep, d.access.state(), [], REF)
    req = served["requests"][0] if served["requests"] else {}
    res.update(largest_npz_mb=round(served["npz_bytes"] / 2 ** 20, 1),
               asked_public=bool(req.get("public")), asked_dis_public="dis_public" in req,
               families=list(cfg.disguise_families),
               per_family=int(cfg.disguise_windows_per_family))
    shutil.rmtree(work, ignore_errors=True)
    print(json.dumps(res, sort_keys=True))
    return 0


if __name__ == "__main__":
    mode, rest = sys.argv[1], sys.argv[2:]
    sys.exit(host(rest) if mode == "host" else box(rest))
