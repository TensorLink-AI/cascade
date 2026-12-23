"""Pre-job handshake between the box and the Track A judge pod (PLAN §6).

The pod proves, before any job bytes are sent:

* its code identity: the git HEAD and the ``cascade/`` package hash of the
  tree it will run (``cascade.eval.lane_d_handshake.worker_hello``), equal to
  the box's release tree;
* its scoring environment: the pinned torch build ``2.4.1+cu124`` and a GPU
  of the pinned SKU;
* that it holds NO credentials: no credential-shaped environment variable and
  none of the known credential paths exist (the pod is rented bare and gets
  only the code bundle, the artifact and the histories);
* that the sandbox can run (``unshare`` namespaces as root).

The box records the identity (git head, package hash, image digest) on the
verdict row. Any mismatch or unclear field fails closed: nothing is pushed.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

from .config import ALLOWED_SKUS, ArchConfig

HELLO_SCHEMA = "laneb-arch-hello/1"
CRED_ENV_PREFIXES = ("HIPPIUS_", "HF_", "HUGGING", "WANDB_", "AWS_", "R2_", "BT_",
                     "CLOUDFLARE_", "LIUM_", "GH_", "GITHUB_", "OPENAI_", "ANTHROPIC_",
                     "TELEGRAM_", "CASCADE_OPS_")
CRED_ENV_NAMES = ("HF_TOKEN", "WANDB_API_KEY", "BT_WALLET_PASSWORD", "AWS_SECRET_ACCESS_KEY")
# Non-secret names the prefixes would catch (2026-12-10 e2e: every Lium
# template sets LIUM_VOLUME_PATH; HF_HOME is a cache dir). A token under a
# custom HF_HOME is still found: $HF_HOME/token is checked as a path.
CRED_ENV_BENIGN = ("HF_HOME", "HF_HUB_CACHE", "HF_HUB_OFFLINE", "HF_DATASETS_CACHE",
                   "HF_HUB_ENABLE_HF_TRANSFER", "HF_HUB_DISABLE_TELEMETRY", "LIUM_VOLUME_PATH")
CRED_PATHS = ("~/.bittensor", "~/.aws", "~/.cache/huggingface/token", "~/.netrc",
              "~/.config/gh", "~/.lium", "/root/cascade/.env", "/etc/cascade-ops.env",
              "~/.docker/config.json")


class HandshakeRefused(RuntimeError):
    def __init__(self, fields: list[str]):
        super().__init__("laneb_arch handshake refused: " + ", ".join(fields))
        self.fields = fields


def credential_findings(environ: Mapping[str, str] | None = None,
                        paths: tuple[str, ...] = CRED_PATHS) -> list[str]:
    """Names (never values) of credential-shaped env vars and existing
    credential paths on this host."""
    env = os.environ if environ is None else environ
    out = sorted(k for k in env if (k.startswith(CRED_ENV_PREFIXES) or k in CRED_ENV_NAMES)
                 and k not in CRED_ENV_BENIGN)
    found = [p for p in paths if Path(os.path.expanduser(p)).exists()]
    if env.get("HF_HOME") and (Path(env["HF_HOME"]) / "token").exists():
        found.append("$HF_HOME/token")
    return out + sorted(found)


# The pod's real memory must exceed the sandbox child's own cap by this much
# (the trusted parent, the base-model container, page cache). Below it the
# HOST OOM-kills a child before the sandbox's cap can attribute it, and the
# death was charged to the entry (2026-12-10 e2e: an A6000 pod with a 15 GB
# cgroup killed the honest lane D king during export -> "child_died").
POD_MEM_HEADROOM_MB = 8192


def host_mem_limit_mb(cgroup: str = "/sys/fs/cgroup/memory.max",
                      meminfo: str = "/proc/meminfo") -> int:
    """min(cgroup v2 memory.max, MemTotal) in MB; 0 when unreadable."""
    vals = []
    try:
        raw = Path(cgroup).read_text(encoding="utf-8").strip()
        if raw and raw != "max":
            vals.append(int(raw) // 2**20)
    except (OSError, ValueError):
        pass
    try:
        for line in Path(meminfo).read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                vals.append(int(line.split()[1]) // 1024)
    except (OSError, ValueError, IndexError):
        pass
    return min(vals) if vals else 0


def pod_hello(root: str | None = None) -> dict:
    """The pod side (run by ``python -P -m cascade.laneb_arch.pod_job hello``)."""
    from ..eval.lane_d_handshake import _nvidia_smi, _torch_build, worker_hello
    from .sandbox import isolation_problem

    base = worker_hello(root)
    gpus = []
    try:
        gpus = _nvidia_smi()
    except Exception:  # noqa: BLE001 — reported as an empty GPU list (refused box-side)
        gpus = []
    return {"schema": HELLO_SCHEMA, "git_head": base["git_head"],
            "package_hash": base["package_hash"], "torch_build": _torch_build(),
            "gpu_model": gpus[0][0] if gpus else "", "n_gpus": len(gpus),
            "credentials": credential_findings(), "sandbox": isolation_problem(),
            "mem_limit_mb": host_mem_limit_mb()}


def check_hello(hello: object, *, expected_git_head: str, expected_package_hash: str,
                cfg: ArchConfig, expected_sku: str = "") -> dict:
    """Box side: the identity record on success, else :class:`HandshakeRefused`."""
    if not isinstance(hello, dict) or hello.get("schema") != HELLO_SCHEMA:
        raise HandshakeRefused(["schema"])
    bad = []
    for field, want in (("git_head", expected_git_head), ("package_hash", expected_package_hash)):
        got = hello.get(field)
        if not want or not isinstance(got, str) or got != want:
            bad.append(field)
    tb = str(hello.get("torch_build") or "")
    if not tb.startswith(cfg.pod_torch.split("+")[0]) or "cuda-12.4" not in tb:
        bad.append("torch_build")
    # the GPU type the dispatcher rented (its SKU ladder may fall back from
    # ``pod_sku``), never outside the allowed types (torch 2.4.1 kernels)
    sku = str(expected_sku or cfg.pod_sku)
    model = str(hello.get("gpu_model") or "").lower().replace(" ", "")
    if sku not in ALLOWED_SKUS or sku.lower() not in model or "blackwell" in model:
        bad.append("gpu_model")
    if hello.get("credentials"):
        bad.append("credentials_present")
    if hello.get("sandbox"):
        bad.append("sandbox_unavailable")
    mem = hello.get("mem_limit_mb")
    if not isinstance(mem, int) or mem < int(cfg.host_mem_cap_mb) + POD_MEM_HEADROOM_MB:
        bad.append("host_memory")
    if bad:
        raise HandshakeRefused(sorted(bad))
    return {"pod_git_head": hello["git_head"], "pod_code_hash": hello["package_hash"],
            "pod_torch": tb, "pod_gpu": str(hello.get("gpu_model")), "pod_mem_mb": mem}
