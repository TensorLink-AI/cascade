"""``cascade-laned elastic``: elastic hosts for lane D (plan R13, W6d; owner 2026-11-24).

Two roles, each rented only while it has work:

* ``pool-d-builder`` -- the CPU ``pool_d`` builder (plan §1.7 "Build host",
  W6d: one snapshot every 3 h, each build < 3 h). **Shadeform, CPU only**:
  the client refuses any instance type with ``num_gpus > 0`` (owner
  2026-11-24: "GPU is ALWAYS Lium; Shadeform is CPU ONLY"). One VM comes up
  per 3-h build and is deleted after publish unless ``keep_warm``. Or
  (``provider = "lium"``, owner 2026-12-27) a STANDING Lium pod at a fixed
  ``host`` / ``port``: never rented or deleted here (``up`` / ``cycle`` /
  ``down`` refuse), ``bootstrap`` / ``run`` take the same steps, and its host
  key is pinned on first contact and refused if it changes.
* ``lane-d-eval-host`` -- the lane D scoring GPU(s), **Lium only**, through
  the existing Lium adapter (:class:`cascade.provision.core.LiumProvider`:
  the digest-pinned worker image, quarantine of known-bad hosts, lemon
  recording). No GPU is ever rented on Shadeform; when Lium has no
  qualified GPU the controller waits and retries on Lium for
  ``retry_window_minutes`` and alerts. ``ceil(entries / per_host_entries)``
  hosts (capped by ``max_hosts`` and the spend caps) come up for a
  settlement with lane D work and go down when its scoring is done.

Spend guards (both roles): a hard ``max_price_per_hour`` and a
``monthly_cap_usd`` over this controller's own append-only spend ledger;
an offer above either is never rented; every failure after a create
deletes the instance (``try/finally``) and the delete is verified.
``--dry-run`` prints the chosen type and price and rents nothing.

Builder state lives in the private ``pool_d`` bucket (``[lane_d_ops]
pool_d_bucket``) under ``<pool_d_prefix>/_builder/``: the W6fs first-seen log
(``records.jsonl``, ``roots.jsonl``, ``quarantine.jsonl``) and each published
snapshot's ``metadata.json`` (the next build's ``--prior-dir`` frontier
input). A Shadeform volume would pin every build to one cloud and region,
defeating the cheapest-available pick, so object storage it is. The log is
stored INCREMENTALLY (2026-12-27; it is 26.8 GB and every push used to
re-upload all of it): immutable content-addressed segments plus one
sequence-numbered manifest per push (the only commit point; layout notes at
the state section below). ``state-push`` refuses unless the newest manifest is
a byte prefix of the local log (append-only) and is still the one
``state-pull`` saw (no concurrent builder); it uploads only the new bytes.
``state-pull`` fetches only the segments the local copy lacks, each checked
against its sha256.

Multi-host scoring (owner 2026-11-24): :func:`assign_shards` splits a
cohort's entries over the hosts deterministically from the boundary block
hash and the entry ids (anyone re-derives it), and puts KING_D and the house
on EVERY host, so each challenger is paired with the king scored on its own
host in the same run (B6). The signed-report fields and the per-host pairing
inside the verdict are consensus code; they extend F5 (PR #830) and the plan,
not this operator tool (see docs/OPERATOR.md).

Credentials: env names only (``SHADEFORM_API_KEY``, ``SHADEFORM_SSH_KEY_ID``,
``LIUM_API_KEY`` / the Lium CLI's own config, ``HIPPIUS_S3_*``,
``TSFORGE_S3_*``). The builder env file is created by ``env-template`` with
names and empty values at mode 600; the owner fills it; this tool copies it to
the VM (mode 600) and never reads, prints or logs its values.
"""

from __future__ import annotations

import argparse
import calendar
import contextlib
import hashlib
import io
import json
import math
import os
import re
import shlex
import subprocess
import sys
import time
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

SCHEMA = "laned_elastic/1"
STATE_SCHEMA = "laned_elastic_state/1"
PLAN_SCHEMA = "laned_eval_shards/1"
ROLES = ("pool-d-builder", "lane-d-eval-host")
BUILDER, EVAL_HOST = ROLES
BUILDER_PROVIDER = "shadeform"
# A STANDING pool_d builder on a Lium pod (owner 2026-12-27 "Run it on a cheap
# Lium pod instead", after the Shadeform VM was reclaimed and its IP reused):
# fixed host/port/user, rented and deleted by the operator, never by this tool.
STANDING_BUILDER_PROVIDER = "lium"
BUILDER_PROVIDERS = (BUILDER_PROVIDER, STANDING_BUILDER_PROVIDER)
EVAL_PROVIDER = "lium"
NAME_PREFIX = {BUILDER: "cascade-laned-pool-d", EVAL_HOST: "cascade-laned-eval"}
STATE_SUBDIR = "_builder"
DEFAULT_CONFIG = Path("deploy/laned/elastic.toml")

# Builder env file: the key NAMES the owner fills (values never touched here).
BUILDER_ENV_NAMES = ("HIPPIUS_S3_ACCESS_KEY", "HIPPIUS_S3_SECRET_KEY",
                     "TSFORGE_S3_ACCESS_KEY", "TSFORGE_S3_SECRET_KEY",
                     "TSFORGE_BUCKET", "TSFORGE_S3_ENDPOINT")

EXIT = {
    "ok": 0, "usage": 2, "no_capacity": 3, "price_cap": 4, "monthly_cap": 5,
    "gpu_refused": 6, "cohort_open": 7, "not_qualified": 8, "state_conflict": 9,
    "step_failed": 10, "teardown_unverified": 11, "host_mismatch": 12,
}
# the remote build script's exit code for a pool_d_publish stale_data refusal
STALE_SKIP_RC = 75


class ElasticError(RuntimeError):
    """A typed refusal; ``code`` is a key of :data:`EXIT`."""

    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


# ── config ──────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class BuilderConfig:
    provider: str = BUILDER_PROVIDER
    min_vcpus: int = 8
    min_memory_gb: float = 32.0
    min_disk_gb: float = 150.0
    max_price_per_hour: float = 0.50
    monthly_cap_usd: float = 350.0
    build_hours: float = 3.0            # the expected bill per build (W6d wall < 3 h)
    ttl_hours: float = 3.5              # provider-side auto-delete backstop
    keep_warm: bool = False
    # Preferred types, cheapest-available first; [] = any CPU type meeting the spec.
    types: tuple[tuple[str, str], ...] = (("massedcompute", "cpu_medium"),
                                          ("verda", "cpu_16"),
                                          ("massedcompute", "cpu_small"))
    api_key_env: str = "SHADEFORM_API_KEY"
    ssh_key_id_env: str = "SHADEFORM_SSH_KEY_ID"
    ssh_user: str = "shadeform"
    ssh_key_path: str = "~/.ssh/id_ed25519"
    workdir: str = "/home/shadeform/cascade"
    forge_dir: str = "/home/shadeform/tsforge"
    work_root: str = "/home/shadeform/pool_d_work"
    env_file: str = "/etc/cascade-laned-pool-d.env"     # on the box; owner fills
    remote_env_file: str = "/home/shadeform/.cascade-pool-d.env"
    release_dir: str = "/root/cascade"                    # the release the box runs
    chain_toml: str = "/root/cascade/chain.toml"          # the DEPLOYED chain.toml
    # provider = "lium" (standing host) only: where the builder is. No rent and
    # no delete; the host key is pinned on first contact into ``known_hosts``
    # (default <state_dir>/known_hosts/<host_name>) and refused when it changes.
    host: str = ""
    port: int = 22
    host_name: str = ""
    known_hosts: str = ""
    build_args: tuple[str, ...] = ()                       # extra pool_d_build flags
    # Owner 2026-12-28 (lane B: more live target windows): after lane D's build
    # is published and its state pushed, the same run builds a SECOND pool_d/1
    # snapshot for lane B only, with ``laneb_build_args`` and NONE of
    # ``build_args`` (lane D's own build flags, whatever selection or caps
    # they carry: every series the forge selected, still without refused
    # and quarantined series), published under ``laneb_pool_prefix`` in the same private
    # bucket. Its frontier priors are its own (``<work_root>/prior_<prefix>``,
    # the newest ``laneb_prior_keep`` kept on the builder). A lane B failure
    # only warns: lane D's snapshot is already out. "" = off.
    laneb_pool_prefix: str = ""
    laneb_build_args: tuple[str, ...] = ()
    laneb_prior_keep: int = 56


@dataclass(frozen=True)
class EvalCandidate:
    lium_gpu_type: str        # Lium ``gpu_type`` name
    gpu_model: str            # exact ``nvidia-smi --query-gpu=name`` it presents
    vram_gb: float
    profile: str = ""         # R12 profile (scripts/evalhost/profiles/*.toml)


@dataclass(frozen=True)
class EvalConfig:
    provider: str = EVAL_PROVIDER
    min_vram_gb: float = 96.0
    max_price_per_hour: float = 8.0
    monthly_cap_usd: float = 600.0
    settlement_hours: float = 3.0
    ttl_hours: float = 4.0
    per_host_entries: int = 2           # from A9 timing; owner sets it after A9
    max_hosts: int = 4
    retry_window_minutes: float = 180.0  # Lium-first: retry Lium this long, alert, never Shadeform
    retry_interval_seconds: float = 120.0
    boot_timeout_seconds: float = 1200.0
    image: str = ""                      # digest-pinned worker image (deployed provision.toml)
    ssh_pubkey_path: str = "~/.ssh/lium_cascade_ed25519.pub"
    ssh_key_path: str = "~/.ssh/lium_cascade_ed25519"
    ssh_user: str = "root"
    scoring_envs: str = "deploy/laned/scoring_envs.toml"
    # The public-mirror warm cache (owner 2026-11-24, #894): Lium persistent
    # volume HUIDs, host i of a cohort gets volume i (`lium up --volume
    # id:<HUID>`), mounted at public_cache_mount, where
    # deploy/laned/public_mirror.toml's cache_dir lives. A host past the list
    # scores from Hippius with its cache on the container disk (alerted).
    public_cache_volumes: tuple[str, ...] = ()
    public_cache_mount: str = "/workspace"
    # Used ONLY while scoring_envs is absent (F5, PR #830, not merged yet).
    fallback_qualified_gpu_models: tuple[str, ...] = ("NVIDIA H200",)
    candidates: tuple[EvalCandidate, ...] = (
        EvalCandidate("H200", "NVIDIA H200", 141.0,
                      "scripts/evalhost/profiles/elastic_h200.toml"),
        EvalCandidate("Edition", "NVIDIA RTX PRO 6000 Blackwell Workstation Edition", 96.0,
                      "scripts/evalhost/profiles/elastic_rtxpro6000.toml"),
    )


@dataclass(frozen=True)
class ElasticConfig:
    builder: BuilderConfig = field(default_factory=BuilderConfig)
    eval_host: EvalConfig = field(default_factory=EvalConfig)
    state_dir: str = "~/.local/state/cascade-laned-elastic"


_SECRETISH = ("_secret", "_token", "_password", "api_key")


def _refuse_secrets(table: Mapping, where: str) -> None:
    for k, v in table.items():
        lk = str(k).lower()
        if lk.endswith("_env") or lk.endswith("_path") or lk.endswith("_file"):
            continue
        if any(s in lk for s in _SECRETISH):
            raise ElasticError("usage", f"[{where}] secret-shaped key {k!r} refused: "
                                        f"credentials are env-only (value not shown)")
        if isinstance(v, Mapping):
            _refuse_secrets(v, f"{where}.{k}")


def _num(table: Mapping, key: str, default, *, lo: float = 0.0, integer: bool = False):
    v = table.get(key, default)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < lo:
        raise ElasticError("usage", f"{key} must be a number >= {lo}; got {v!r}")
    if integer:
        if int(v) != v:
            raise ElasticError("usage", f"{key} must be an integer; got {v!r}")
        return int(v)
    return float(v)


def _builder_from(t: Mapping) -> BuilderConfig:
    d = BuilderConfig()
    known = set(BuilderConfig.__dataclass_fields__)
    unknown = sorted(set(t) - known)
    if unknown:
        raise ElasticError("usage", f"[pool_d_builder] unknown key(s): {unknown}")
    provider = t.get("provider", d.provider)
    if provider not in BUILDER_PROVIDERS:
        raise ElasticError("usage", "[pool_d_builder] provider must be 'shadeform' (a "
                                    "rented CPU VM) or 'lium' (a standing pod: host, "
                                    "port, host_name)")
    types = t.get("types")
    if types is None:
        types_t = d.types
    else:
        if not isinstance(types, list):
            raise ElasticError("usage", "[pool_d_builder] types must be a list of tables")
        types_t = tuple((str(x["cloud"]), str(x["shade_instance_type"])) for x in types)
    out = replace(
        d,
        min_vcpus=_num(t, "min_vcpus", d.min_vcpus, lo=1, integer=True),
        min_memory_gb=_num(t, "min_memory_gb", d.min_memory_gb),
        min_disk_gb=_num(t, "min_disk_gb", d.min_disk_gb),
        max_price_per_hour=_num(t, "max_price_per_hour", d.max_price_per_hour),
        monthly_cap_usd=_num(t, "monthly_cap_usd", d.monthly_cap_usd),
        build_hours=_num(t, "build_hours", d.build_hours),
        ttl_hours=_num(t, "ttl_hours", d.ttl_hours),
        keep_warm=bool(t.get("keep_warm", d.keep_warm)),
        types=types_t,
        build_args=tuple(str(x) for x in t.get("build_args", d.build_args)),
        laneb_build_args=tuple(str(x) for x in t.get("laneb_build_args", d.laneb_build_args)),
        laneb_prior_keep=_num(t, "laneb_prior_keep", d.laneb_prior_keep, lo=1, integer=True),
        provider=str(provider),
        port=_num(t, "port", d.port, lo=1, integer=True),
        **{k: str(t.get(k, getattr(d, k))) for k in (
            "api_key_env", "ssh_key_id_env", "ssh_user", "ssh_key_path", "workdir",
            "forge_dir", "work_root", "env_file", "remote_env_file", "release_dir",
            "chain_toml", "host", "host_name", "known_hosts", "laneb_pool_prefix")},
    )
    if out.laneb_pool_prefix and (
            not re.fullmatch(r"[a-z][a-z0-9_]{0,31}", out.laneb_pool_prefix)
            or out.laneb_pool_prefix == "pool_d"):
        raise ElasticError("usage", "[pool_d_builder] laneb_pool_prefix must be a plain "
                                    "lowercase name other than lane D's 'pool_d'")
    standing = out.provider == STANDING_BUILDER_PROVIDER
    if standing and not (out.host and out.host_name):
        raise ElasticError("usage", "[pool_d_builder] provider = 'lium' is a standing pod: "
                                    "host and host_name are required")
    if standing and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", out.host_name):
        raise ElasticError("usage", f"[pool_d_builder] host_name {out.host_name!r} must be "
                                    "a plain name (it names the known_hosts file)")
    if not standing and (out.host or out.host_name or out.known_hosts):
        raise ElasticError("usage", "[pool_d_builder] host / host_name / known_hosts are "
                                    "for provider = 'lium' only (Shadeform VMs are rented)")
    if out.max_price_per_hour <= 0 or out.monthly_cap_usd <= 0:
        raise ElasticError("usage", "[pool_d_builder] max_price_per_hour and monthly_cap_usd "
                                    "must be > 0 (a spend cap is never off)")
    if out.min_disk_gb < 150:
        raise ElasticError("usage", "[pool_d_builder] min_disk_gb must be >= 150 (plan R13)")
    if not 0 < out.build_hours < 3.0 + 1e-9:
        raise ElasticError("usage", "[pool_d_builder] build_hours must be in (0, 3] "
                                    "(W6d: a build finishes inside its 3-h period)")
    return out


_VOLUME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")


def _volumes(v) -> tuple[str, ...]:
    if not isinstance(v, (list, tuple)) or not all(isinstance(x, str) and _VOLUME_RE.match(x)
                                                   for x in v):
        raise ElasticError("usage", "[eval_host] public_cache_volumes must be a list of Lium "
                                    f"volume HUIDs; got {v!r}")
    if len(set(v)) != len(v):
        raise ElasticError("usage", "[eval_host] public_cache_volumes repeats a volume "
                                    "(one host per volume)")
    return tuple(v)


def _eval_from(t: Mapping) -> EvalConfig:
    d = EvalConfig()
    known = set(EvalConfig.__dataclass_fields__)
    unknown = sorted(set(t) - known)
    if unknown:
        raise ElasticError("usage", f"[eval_host] unknown key(s): {unknown}")
    if t.get("provider", d.provider) != EVAL_PROVIDER:
        raise ElasticError("usage", "[eval_host] provider must be 'lium' "
                                    "(GPU is always Lium; Shadeform is CPU only)")
    cands = t.get("candidates")
    if cands is None:
        cands_t = d.candidates
    else:
        cands_t = tuple(EvalCandidate(str(c["lium_gpu_type"]), str(c["gpu_model"]),
                                      float(c["vram_gb"]), str(c.get("profile", "")))
                        for c in cands)
    out = replace(
        d,
        min_vram_gb=_num(t, "min_vram_gb", d.min_vram_gb),
        max_price_per_hour=_num(t, "max_price_per_hour", d.max_price_per_hour),
        monthly_cap_usd=_num(t, "monthly_cap_usd", d.monthly_cap_usd),
        settlement_hours=_num(t, "settlement_hours", d.settlement_hours),
        ttl_hours=_num(t, "ttl_hours", d.ttl_hours),
        per_host_entries=_num(t, "per_host_entries", d.per_host_entries, lo=1, integer=True),
        max_hosts=_num(t, "max_hosts", d.max_hosts, lo=1, integer=True),
        retry_window_minutes=_num(t, "retry_window_minutes", d.retry_window_minutes),
        retry_interval_seconds=_num(t, "retry_interval_seconds", d.retry_interval_seconds),
        boot_timeout_seconds=_num(t, "boot_timeout_seconds", d.boot_timeout_seconds),
        fallback_qualified_gpu_models=tuple(
            str(x) for x in t.get("fallback_qualified_gpu_models",
                                  d.fallback_qualified_gpu_models)),
        candidates=cands_t,
        public_cache_volumes=_volumes(t.get("public_cache_volumes", d.public_cache_volumes)),
        **{k: str(t.get(k, getattr(d, k))) for k in (
            "image", "ssh_pubkey_path", "ssh_key_path", "ssh_user", "scoring_envs",
            "public_cache_mount")},
    )
    if not out.public_cache_mount.startswith("/"):
        raise ElasticError("usage", "[eval_host] public_cache_mount must be an absolute path")
    if out.max_price_per_hour <= 0 or out.monthly_cap_usd <= 0:
        raise ElasticError("usage", "[eval_host] max_price_per_hour and monthly_cap_usd "
                                    "must be > 0 (a spend cap is never off)")
    low = [c.lium_gpu_type for c in out.candidates if c.vram_gb < out.min_vram_gb]
    if low:
        raise ElasticError("usage", f"[eval_host] candidates below min_vram_gb "
                                    f"{out.min_vram_gb:g}: {low}")
    return out


def load_config(path: Path | str | None) -> ElasticConfig:
    if path is None:
        return ElasticConfig()
    p = Path(path)
    try:
        raw = tomllib.loads(p.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise ElasticError("usage", f"cannot read {p}: {e}") from None
    if raw.get("schema") != SCHEMA:
        raise ElasticError("usage", f"{p}: schema must be {SCHEMA!r}")
    _refuse_secrets(raw, p.name)
    unknown = sorted(set(raw) - {"schema", "state_dir", "pool_d_builder", "eval_host"})
    if unknown:
        raise ElasticError("usage", f"{p}: unknown table(s)/key(s): {unknown}")
    return ElasticConfig(builder=_builder_from(raw.get("pool_d_builder") or {}),
                         eval_host=_eval_from(raw.get("eval_host") or {}),
                         state_dir=str(raw.get("state_dir", ElasticConfig.state_dir)))


# ── qualified scoring environments (B5; F5's list when present) ────────────


def qualified_gpu_models(cfg: EvalConfig, *, root: Path | None = None) -> tuple[set[str], str]:
    """The GPU models a qualified scoring environment allows, and the source.

    F5's ``deploy/laned/scoring_envs.toml`` is authoritative when present:
    only ``status = "qualified"`` entries count (a ``candidate`` is listed but
    refused). Without it (F5 not merged) the config's
    ``fallback_qualified_gpu_models`` apply. The validator's handshake
    re-checks the booted host against the list at the boundary."""
    path = Path(cfg.scoring_envs)
    if root is not None and not path.is_absolute():
        path = root / path
    if path.is_file():
        try:
            doc = tomllib.loads(path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as e:
            raise ElasticError("usage", f"{path}: {e}") from None
        models = {str(m) for env in doc.get("env") or []
                  if env.get("status") == "qualified" for m in env.get("gpu_models") or []}
        return models, str(path)
    return set(cfg.fallback_qualified_gpu_models), "fallback_qualified_gpu_models"


def qualified_candidates(cfg: EvalConfig, *, root: Path | None = None
                         ) -> tuple[list[EvalCandidate], list[dict]]:
    models, _src = qualified_gpu_models(cfg, root=root)
    keep, refused = [], []
    for c in cfg.candidates:
        if c.vram_gb < cfg.min_vram_gb:
            refused.append({"gpu_type": c.lium_gpu_type, "reason": "vram_low"})
        elif c.gpu_model not in models:
            refused.append({"gpu_type": c.lium_gpu_type, "reason": "not_qualified"})
        else:
            keep.append(c)
    return keep, refused


# ── spend ledger and guards ────────────────────────────────────────────────


def month_start(ts: float) -> int:
    t = time.gmtime(int(ts))
    return calendar.timegm((t.tm_year, t.tm_mon, 1, 0, 0, 0, 0, 0, 0))


class SpendLedger:
    """Append-only JSON lines: one ``open`` and one ``close`` row per instance."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def rows(self) -> list[dict]:
        if not self.path.is_file():
            return []
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()
                if line.strip()]

    def _append(self, row: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def open(self, *, role: str, instance_id: str, provider: str, type_id: str,
             price_per_hour: float, ts: float) -> None:
        self._append({"event": "open", "role": role, "id": instance_id, "provider": provider,
                      "type": type_id, "price_per_hour": float(price_per_hour), "ts": int(ts)})

    def close(self, *, role: str, instance_id: str, ts: float) -> None:
        self._append({"event": "close", "role": role, "id": instance_id, "ts": int(ts)})

    def spent(self, role: str, now: float) -> float:
        """USD billed this UTC month (open instances accrue to ``now``)."""
        m0 = month_start(now)
        opened: dict[str, dict] = {}
        closed: dict[str, int] = {}
        for r in self.rows():
            if r.get("role") != role:
                continue
            if r["event"] == "open":
                opened[r["id"]] = r
            elif r["event"] == "close":
                closed[r["id"]] = int(r["ts"])
        total = 0.0
        for iid, r in opened.items():
            start = max(int(r["ts"]), m0)
            end = closed.get(iid, int(now))
            if end > start:
                total += float(r["price_per_hour"]) * (end - start) / 3600.0
        return total


def check_spend(*, price: float, cap_per_hour: float, ledger: SpendLedger, role: str,
                hours: float, monthly_cap: float, count: int, now: float) -> None:
    """Refuse (``price_cap`` / ``monthly_cap``) before anything is rented."""
    if not (math.isfinite(price) and 0 < price <= cap_per_hour):
        raise ElasticError("price_cap", f"${price:.2f}/h exceeds the ${cap_per_hour:.2f}/h cap")
    spent = ledger.spent(role, now)
    want = price * hours * count
    if spent + want > monthly_cap + 1e-9:
        raise ElasticError("monthly_cap", f"${spent:.2f} spent this month + ${want:.2f} "
                                          f"projected > ${monthly_cap:.2f} cap")


# ── Shadeform: CPU only (the pool_d builder) ───────────────────────────────


@dataclass(frozen=True)
class CpuOffer:
    cloud: str
    region: str
    type_id: str
    vcpus: int
    memory_gb: float
    disk_gb: float
    price_per_hour: float
    num_gpus: int = 0


def shadeform_cpu_offers(types_json: Mapping, cfg: BuilderConfig) -> list[CpuOffer]:
    """Available on-demand Shadeform CPU types meeting the builder spec,
    cheapest first (allowlist order breaks price ties). A type with
    ``num_gpus > 0`` is never an offer (CPU only), at any price."""
    allow = list(cfg.types)
    out: list[tuple[float, int, CpuOffer]] = []
    for t in types_json.get("instance_types", []) or []:
        conf = t.get("configuration") or {}
        try:
            gpus = int(conf.get("num_gpus", 0) or 0)
            price = int(t["hourly_price"]) / 100.0      # Shadeform reports CENTS
            vcpus = int(conf.get("vcpus", 0) or 0)
            mem = float(conf.get("memory_in_gb", 0) or 0)
            disk = float(conf.get("storage_in_gb", 0) or 0)
        except (KeyError, TypeError, ValueError):
            continue
        if gpus > 0:
            continue
        key = (str(t.get("cloud")), str(t.get("shade_instance_type")))
        if allow and key not in allow:
            continue
        if (vcpus < cfg.min_vcpus or mem < cfg.min_memory_gb or disk < cfg.min_disk_gb
                or not 0 < price <= cfg.max_price_per_hour):
            continue
        region = next((a.get("region") for a in t.get("availability") or []
                       if a.get("available") and a.get("rental_type", "on_demand") == "on_demand"
                       and a.get("region")), None)
        if not region:
            continue
        out.append((price, allow.index(key) if allow else 0,
                    CpuOffer(key[0], str(region), key[1], vcpus, mem, disk, price, gpus)))
    out.sort(key=lambda x: (x[0], x[1]))
    return [o for *_, o in out]


def _shadeform_base():
    from ..provision.core import ShadeformProvider

    return ShadeformProvider


class ShadeformCpuOnly:
    """Shadeform for the ``pool_d`` builder: VM mode, CPU types only.

    Wraps :class:`cascade.provision.core.ShadeformProvider` (its HTTP session,
    ``wait_ready``, ``get_ip``, ``terminate``, ``pod_exists``). ``create``
    re-reads the type listing and refuses (``gpu_refused``) any type whose
    ``num_gpus > 0`` -- a GPU is never rented on Shadeform for lane D."""

    name = BUILDER_PROVIDER

    def __init__(self, cfg: BuilderConfig, *, inner=None):
        self.cfg = cfg
        if inner is None:
            key_id = os.environ.get(cfg.ssh_key_id_env, "").strip()
            inner = _shadeform_base()(api_key_env=cfg.api_key_env, ssh_key_id=key_id)
        self.inner = inner

    def types(self) -> dict:
        return self.inner._get("/instances/types", {"available": "true"})

    def offers(self) -> list[CpuOffer]:
        return shadeform_cpu_offers(self.types(), self.cfg)

    def create(self, offer: CpuOffer, *, name: str, ttl_seconds: float,
               spend_threshold_usd: float) -> str:
        if int(offer.num_gpus) > 0:
            raise ElasticError("gpu_refused", f"{offer.cloud}/{offer.type_id} has "
                                              f"{offer.num_gpus} GPU(s): Shadeform is CPU only")
        listed = [t for t in self.types().get("instance_types", []) or []
                  if (str(t.get("cloud")), str(t.get("shade_instance_type")))
                  == (offer.cloud, offer.type_id)]
        if not listed:
            raise ElasticError("no_capacity", f"{offer.cloud}/{offer.type_id} no longer listed")
        if any(int((t.get("configuration") or {}).get("num_gpus", 0) or 0) > 0 for t in listed):
            raise ElasticError("gpu_refused", f"{offer.cloud}/{offer.type_id} lists GPUs: "
                                              f"Shadeform is CPU only")
        key_id = getattr(self.inner, "ssh_key_id", "")
        if not key_id:
            raise ElasticError("usage", f"set ${self.cfg.ssh_key_id_env} (VM mode; the builder "
                                        f"never boots a docker image)")
        from ..provision.core import shadeform_delete_at

        body = {"cloud": offer.cloud, "region": offer.region,
                "shade_instance_type": offer.type_id, "shade_cloud": True, "name": name,
                "ssh_key_id": key_id, "auto_delete": {}}
        delete_at = shadeform_delete_at(ttl_seconds)
        if delete_at:
            body["auto_delete"]["date_threshold"] = delete_at
        thr = math.floor(float(spend_threshold_usd) * 100) / 100.0
        if thr >= 0.01:
            body["auto_delete"]["spend_threshold"] = f"{thr:.2f}"
        resp = self.inner._post("/instances/create", body)
        iid = (resp or {}).get("id")
        if not iid:
            raise ElasticError("step_failed", f"shadeform create returned no id (name {name})")
        return str(iid)

    def wait_ready(self, iid: str, *, timeout: float) -> bool:
        return self.inner.wait_ready(iid, timeout=timeout)

    def address(self, iid: str):
        return self.inner.get_ip(iid)

    def terminate(self, iid: str) -> None:
        self.inner.terminate(iid)

    def gone(self, iid: str) -> bool:
        return not self.inner.pod_exists(iid)


# ── Lium: the eval host GPU(s) ─────────────────────────────────────────────


@dataclass(frozen=True)
class GpuOffer:
    gpu_type: str
    executor_id: str
    price_per_hour: float
    candidate: EvalCandidate


def lium_gpu_offers(lium, cfg: EvalConfig, cands: Sequence[EvalCandidate],
                    exclude_ids: Sequence[str] = ()) -> list[GpuOffer]:
    """Qualified Lium executors under the $/h cap, cheapest first. Unpriced
    listings are dropped (a cap is never dodged by a missing field)."""
    from ..provision.core import executor_price_per_hour

    by_type = {c.lium_gpu_type: c for c in cands}
    if not by_type:
        return []
    out = []
    for sku, ex in lium.list_offers(tuple(by_type), gpus=1, exclude_ids=tuple(exclude_ids)):
        price = executor_price_per_hour(ex, gpu_count=1)
        if price is None or price > cfg.max_price_per_hour or sku not in by_type:
            continue
        out.append(GpuOffer(sku, str(ex.get("id")), float(price), by_type[sku]))
    out.sort(key=lambda o: (o.price_per_hour, o.gpu_type))
    return out


def make_lium(cfg: EvalConfig):
    from ..provision.core import LiumProvider

    return LiumProvider(max_price_per_hour=cfg.max_price_per_hour)


def hosts_needed(n_entries: int, cfg: EvalConfig) -> int:
    """``ceil(entries / per_host_entries)``, capped at ``max_hosts``; 0 = no work."""
    if n_entries <= 0:
        return 0
    return min(int(cfg.max_hosts), math.ceil(int(n_entries) / int(cfg.per_host_entries)))


def affordable_hosts(want: int, *, price: float, cfg: EvalConfig, ledger: SpendLedger,
                     now: float) -> int:
    left = cfg.monthly_cap_usd - ledger.spent(EVAL_HOST, now)
    per = price * cfg.settlement_hours
    return max(0, min(int(want), int(math.floor((left + 1e-9) / per)) if per > 0 else 0))


# ── deterministic cohort sharding (B6 extended to N hosts) ─────────────────


def assign_shards(block_hash: str, entry_ids: Sequence[str], n_hosts: int, *,
                  king: str, house: str | None = None) -> list[dict]:
    """Split the entries over ``n_hosts`` hosts; KING_D (and the house) on every host.

    Entries are ordered by ``sha256(block_hash ‖ "\\0" ‖ entry_id)`` and dealt
    round-robin, so the split depends only on the boundary's block hash and
    the entry ids (satellites re-derive it). Each challenger is then paired
    with the king forecast on its own host, in the same run (B6)."""
    if n_hosts < 1:
        raise ElasticError("usage", "n_hosts must be >= 1")
    ids = list(dict.fromkeys(str(e) for e in entry_ids))
    if len(ids) != len(entry_ids):
        raise ElasticError("usage", "duplicate entry id")
    bh = str(block_hash).lower().removeprefix("0x")
    order = sorted(ids, key=lambda e: (hashlib.sha256(f"{bh}\0{e}".encode()).hexdigest(), e))
    n = min(int(n_hosts), max(1, len(order)))
    shards = [{"shard": i, "entries": [], "anchors": [king] + ([house] if house else [])}
              for i in range(n)]
    for i, e in enumerate(order):
        shards[i % n]["entries"].append(e)
    return shards


def merge_shard_scores(shards: Sequence[Mapping], *, anchors: Sequence[str]) -> dict:
    """Pool per-host rows ``{"host", "rows": {model: {window_id: score}}}``.

    ``anchors`` (KING_D first, then the house) are scored on every host; each
    other model on exactly one host, on the same windows as that host's king.
    Returns ``{"anchors": {model: rows}, "members": {model: rows}, "host_of":
    {model: host}, "anchor_by_host": {model: {host: rows}}}`` -- the per-host
    king scores the signed report would record. When an anchor's rows differ
    between hosts, the per-host paired verdict is consensus work (F5 / a plan
    rev) and this refuses ``host_mismatch`` instead of guessing."""
    if not anchors:
        raise ElasticError("usage", "anchors must name KING_D")
    king = anchors[0]
    by_host: dict[str, dict[str, dict]] = {a: {} for a in anchors}
    members: dict[str, dict] = {}
    host_of: dict[str, str] = {}
    for sh in shards:
        host = str(sh["host"])
        rows = sh["rows"]
        for a in anchors:
            if a not in rows:
                raise ElasticError("host_mismatch", f"host {host} did not score anchor {a}")
            by_host[a][host] = dict(rows[a])
        for model, r in rows.items():
            if model in anchors:
                continue
            if model in members:
                raise ElasticError("host_mismatch", f"{model} scored on two hosts")
            if set(r) != set(rows[king]):
                raise ElasticError("host_mismatch", f"{model} on {host}: windows differ "
                                                    f"from the king's")
            members[model] = dict(r)
            host_of[model] = host
    out = {}
    for a, hosts in by_host.items():
        first = next(iter(hosts.values()))
        if any(v != first for v in hosts.values()):
            raise ElasticError("host_mismatch", f"{a}'s scores differ between hosts: the "
                                                f"per-host paired verdict is not built yet (F5)")
        out[a] = first
    return {"anchors": out, "members": members, "host_of": host_of,
            "anchor_by_host": by_host}


# ── local session state ────────────────────────────────────────────────────


def _state_path(cfg: ElasticConfig, role: str) -> Path:
    return Path(cfg.state_dir).expanduser() / f"{role}.json"


def load_state(cfg: ElasticConfig, role: str) -> dict:
    p = _state_path(cfg, role)
    if not p.is_file():
        return {"schema": STATE_SCHEMA, "role": role, "instances": [], "cohort": None}
    return json.loads(p.read_text(encoding="utf-8"))


def save_state(cfg: ElasticConfig, role: str, state: dict) -> None:
    p = _state_path(cfg, role)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def ledger_of(cfg: ElasticConfig) -> SpendLedger:
    return SpendLedger(Path(cfg.state_dir).expanduser() / "spend.jsonl")


def alert(cfg: ElasticConfig, code: str, detail: str, *, now: float) -> dict:
    row = {"alert": code, "detail": detail, "ts": int(now)}
    p = Path(cfg.state_dir).expanduser() / "alerts.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
    print(json.dumps({"ALERT": row}, sort_keys=True), file=sys.stderr)
    return row


# ── up / down ──────────────────────────────────────────────────────────────


@dataclass
class Clock:
    now: Callable[[], float] = time.time
    sleep: Callable[[float], None] = time.sleep


def _teardown(provider, iid: str, *, ledger: SpendLedger, role: str, clock: Clock,
              tries: int = 3) -> bool:
    """Delete and VERIFY; the ledger row closes only once the instance is gone."""
    for _ in range(tries):
        with contextlib.suppress(Exception):    # verified below, retried
            provider.terminate(iid)
        try:
            if provider.gone(iid):
                ledger.close(role=role, instance_id=iid, ts=clock.now())
                return True
        except Exception:  # noqa: BLE001 -- treat an unreadable listing as not gone
            pass
        clock.sleep(5)
    return False


def builder_up(cfg: ElasticConfig, client: ShadeformCpuOnly, *, dry_run: bool,
               clock: Clock | None = None) -> dict:
    clock = clock or Clock()
    b = cfg.builder
    ledger = ledger_of(cfg)
    state = load_state(cfg, BUILDER)
    live = [i for i in state["instances"] if not i.get("closed")]
    if live:
        return {"role": BUILDER, "reused": True, "instance": live[0]}
    offers = client.offers()
    if not offers:
        raise ElasticError("no_capacity", "no available Shadeform CPU type meets the builder "
                                          "spec under the $/h cap")
    offer = offers[0]
    now = clock.now()
    check_spend(price=offer.price_per_hour, cap_per_hour=b.max_price_per_hour, ledger=ledger,
                role=BUILDER, hours=b.build_hours, monthly_cap=b.monthly_cap_usd, count=1,
                now=now)
    plan = {"role": BUILDER, "provider": BUILDER_PROVIDER, "cloud": offer.cloud,
            "region": offer.region, "type": offer.type_id, "vcpus": offer.vcpus,
            "memory_gb": offer.memory_gb, "disk_gb": offer.disk_gb,
            "price_per_hour": offer.price_per_hour,
            "projected_usd": round(offer.price_per_hour * b.build_hours, 4),
            "month_spent_usd": round(ledger.spent(BUILDER, now), 4)}
    if dry_run:
        return {**plan, "dry_run": True}
    name = f"{NAME_PREFIX[BUILDER]}-{int(now)}"
    left = b.monthly_cap_usd - ledger.spent(BUILDER, now)
    iid = client.create(offer, name=name, ttl_seconds=b.ttl_hours * 3600,
                        spend_threshold_usd=min(left, offer.price_per_hour * b.ttl_hours))
    ledger.open(role=BUILDER, instance_id=iid, provider=BUILDER_PROVIDER, type_id=offer.type_id,
                price_per_hour=offer.price_per_hour, ts=now)
    ok = False
    try:
        if not client.wait_ready(iid, timeout=1800):
            raise ElasticError("no_capacity", f"{iid} never became active")
        addr = client.address(iid)
        if addr is None:
            raise ElasticError("no_capacity", f"{iid} has no address")
        inst = {**plan, "id": iid, "name": name, "ip": addr.ip, "port": int(addr.ssh_port),
                "user": b.ssh_user, "started_ts": int(now)}
        state["instances"] = [inst]
        save_state(cfg, BUILDER, state)
        ok = True
        return {"role": BUILDER, "reused": False, "instance": inst}
    finally:
        if not ok and not _teardown(client, iid, ledger=ledger, role=BUILDER, clock=clock):
            alert(cfg, "teardown_unverified", f"builder {iid}", now=clock.now())


def eval_up(cfg: ElasticConfig, lium, *, entries: int, cohort: str, dry_run: bool,
            clock: Clock | None = None, root: Path | None = None) -> dict:
    """Rent ``hosts_needed(entries)`` qualified Lium GPUs for one cohort.

    Same-host rule (B6): a cohort's hosts are fixed for its run. ``up`` for a
    cohort that already has live hosts reuses them; a different cohort while
    one is open refuses ``cohort_open``. Lium only: with no qualified offer it
    retries for ``retry_window_minutes``, alerts, and refuses ``no_capacity``."""
    from ..provision.core import LaunchSpec

    clock = clock or Clock()
    e = cfg.eval_host
    ledger = ledger_of(cfg)
    state = load_state(cfg, EVAL_HOST)
    live = [i for i in state["instances"] if not i.get("closed")]
    if state.get("cohort") and live:
        if state["cohort"] != cohort:
            raise ElasticError("cohort_open", f"cohort {state['cohort']} still has "
                                              f"{len(live)} host(s) up; run down first")
        return {"role": EVAL_HOST, "reused": True, "cohort": cohort, "instances": live}
    want = hosts_needed(entries, e)
    if want == 0:
        return {"role": EVAL_HOST, "cohort": cohort, "hosts": 0, "reason": "no_lane_d_work"}
    cands, refused = qualified_candidates(e, root=root)
    if not cands:
        raise ElasticError("not_qualified", f"no candidate GPU runs a qualified scoring "
                                            f"environment: {refused}")
    if not dry_run and "@sha256:" not in e.image:
        raise ElasticError("usage", "[eval_host] image must be the digest-pinned worker "
                                    "image (source it from the deployed provision.toml)")
    deadline = clock.now() + e.retry_window_minutes * 60
    alerted = False
    while True:
        offers = lium_gpu_offers(lium, e, cands)
        if offers:
            break
        if not alerted:
            alert(cfg, "lane_d_eval_no_lium_gpu",
                  f"no qualified Lium GPU <= ${e.max_price_per_hour:.2f}/h for cohort "
                  f"{cohort}; retrying Lium for {e.retry_window_minutes:g} min (never Shadeform)",
                  now=clock.now())
            alerted = True
        if dry_run or clock.now() + e.retry_interval_seconds > deadline:
            raise ElasticError("no_capacity", "no qualified Lium GPU inside the retry window")
        clock.sleep(e.retry_interval_seconds)
    now = clock.now()
    price = offers[0].price_per_hour
    check_spend(price=price, cap_per_hour=e.max_price_per_hour, ledger=ledger, role=EVAL_HOST,
                hours=e.settlement_hours, monthly_cap=e.monthly_cap_usd, count=1, now=now)
    # Budget n hosts at the dearest of the n cheapest offers (>= 1: the single
    # host already passed check_spend above).
    worst = offers[min(want, len(offers)) - 1].price_per_hour
    n = max(1, affordable_hosts(want, price=worst, cfg=e, ledger=ledger, now=now))
    if n < want:
        alert(cfg, "lane_d_eval_hosts_capped", f"cohort {cohort}: {n} of {want} hosts "
                                               f"within the monthly cap", now=now)
    vols = e.public_cache_volumes
    if n > len(vols):
        alert(cfg, "lane_d_eval_no_volume", f"cohort {cohort}: {n - len(vols)} of {n} host(s) "
              f"without a public-cache Lium volume ([eval_host] public_cache_volumes); they "
              f"fetch every drawn series from Hippius", now=now)
    plan = {"role": EVAL_HOST, "provider": EVAL_PROVIDER, "cohort": cohort, "entries": entries,
            "hosts_wanted": want, "hosts": n,
            "volumes": [vols[i] if i < len(vols) else None for i in range(n)],
            "public_cache_mount": e.public_cache_mount,
            "offers": [{"gpu_type": o.gpu_type, "price_per_hour": o.price_per_hour}
                       for o in offers[:n]], "refused_types": refused,
            "month_spent_usd": round(ledger.spent(EVAL_HOST, now), 4)}
    if dry_run:
        return {**plan, "dry_run": True}
    pub = Path(e.ssh_pubkey_path).expanduser().read_text(encoding="utf-8").strip()
    rented: list[dict] = []
    claimed: list[str] = []
    ok = False
    try:
        for i in range(n):
            offers = lium_gpu_offers(lium, e, cands, exclude_ids=claimed)
            if not offers:
                raise ElasticError("no_capacity", f"Lium capacity gone after {i} host(s)")
            o = offers[0]
            check_spend(price=o.price_per_hour, cap_per_hour=e.max_price_per_hour,
                        ledger=ledger, role=EVAL_HOST, hours=e.settlement_hours,
                        monthly_cap=e.monthly_cap_usd, count=1, now=clock.now())
            name = f"{NAME_PREFIX[EVAL_HOST]}-{cohort}-{i}"
            spec = LaunchSpec(sku=o.gpu_type, count=1, image=e.image, ssh_pubkey=pub,
                              name_prefix=name, sku_choices=(o.gpu_type,),
                              exclude_ids=tuple(claimed), ttl_seconds=e.ttl_hours * 3600,
                              volumes=(vols[i],) if i < len(vols) else ())
            pod = lium.launch(spec)[0]
            landed = lium.price_of(pod)
            ledger.open(role=EVAL_HOST, instance_id=pod, provider=EVAL_PROVIDER,
                        type_id=o.gpu_type, price_per_hour=float(landed or o.price_per_hour),
                        ts=clock.now())
            rented.append({"id": pod, "gpu_type": o.gpu_type, "gpu_model": o.candidate.gpu_model,
                           "profile": o.candidate.profile,
                           "volume": vols[i] if i < len(vols) else None,
                           "price_per_hour": float(landed or o.price_per_hour)})
            claimed.append(o.executor_id)
            if landed is not None and landed > e.max_price_per_hour:
                raise ElasticError("price_cap", f"{pod} landed at ${landed:.2f}/h")
            if not lium.wait_ready(pod, timeout=e.boot_timeout_seconds):
                lium.record_executor_fault(pod, "lane_d_eval_boot_timeout")
                raise ElasticError("no_capacity", f"{pod} never became ready (lemon recorded)")
            addr = lium.get_ip(pod)
            if addr is None:
                lium.record_executor_fault(pod, "lane_d_eval_no_ports")
                raise ElasticError("no_capacity", f"{pod} RUNNING without ports (lemon)")
            rented[-1].update(ip=addr.ip, port=int(addr.ssh_port), user=e.ssh_user,
                              shard=i, started_ts=int(clock.now()))
        state.update(instances=rented, cohort=cohort)
        save_state(cfg, EVAL_HOST, state)
        ok = True
        return {**plan, "instances": rented}
    finally:
        if not ok:
            prov = _LiumTeardown(lium)
            for r in rented:
                if not _teardown(prov, r["id"], ledger=ledger, role=EVAL_HOST, clock=clock):
                    alert(cfg, "teardown_unverified", f"eval host {r['id']}", now=clock.now())


class _LiumTeardown:
    def __init__(self, lium):
        self.lium = lium

    def terminate(self, iid: str) -> None:
        self.lium.terminate(iid)

    def gone(self, iid: str) -> bool:
        exists = getattr(self.lium, "pod_exists", None)
        if exists is not None:
            return not exists(iid)
        return iid not in self.lium.list_tagged(iid)


def down(cfg: ElasticConfig, role: str, provider, *, cohort_done: bool = False,
         dry_run: bool = False, clock: Clock | None = None) -> dict:
    """Delete every live instance of ``role`` and verify each is gone.

    Eval host: refuses ``cohort_open`` unless ``cohort_done`` (B6: a cohort's
    hosts stay up until its scoring is done). Builder: honours ``keep_warm``
    only through :func:`cycle`; an explicit ``down`` always deletes."""
    clock = clock or Clock()
    state = load_state(cfg, role)
    live = [i for i in state["instances"] if not i.get("closed")]
    if role == EVAL_HOST and live and state.get("cohort") and not cohort_done:
        raise ElasticError("cohort_open", f"cohort {state['cohort']} is still scoring; pass "
                                          f"--cohort-done once its settlement has decided")
    if dry_run:
        return {"role": role, "dry_run": True, "would_delete": [i["id"] for i in live]}
    prov = provider if role == BUILDER else _LiumTeardown(provider)
    ledger = ledger_of(cfg)
    failed = []
    for inst in live:
        if _teardown(prov, inst["id"], ledger=ledger, role=role, clock=clock):
            inst["closed"] = int(clock.now())
        else:
            failed.append(inst["id"])
    if not failed and role == EVAL_HOST:
        state["cohort"] = None
    save_state(cfg, role, state)
    if failed:
        alert(cfg, "teardown_unverified", f"{role}: {failed}", now=clock.now())
        raise ElasticError("teardown_unverified", f"{failed} still listed after delete")
    return {"role": role, "deleted": [i["id"] for i in live]}


# ── remote steps (bootstrap / run) ─────────────────────────────────────────


def ssh_argv(inst: Mapping, *, key_path: str, known_hosts: str, remote: str) -> list[str]:
    """Pinned-host-key ssh (StrictHostKeyChecking=yes, per-host known_hosts)."""
    return ["ssh", "-p", str(inst["port"]), "-i", str(Path(key_path).expanduser()),
            "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
            "-o", f"UserKnownHostsFile={known_hosts}",
            f"{inst['user']}@{inst['ip']}", remote]


def scp_argv(inst: Mapping, *, key_path: str, known_hosts: str, src: str, dest: str) -> list[str]:
    return ["scp", "-P", str(inst["port"]), "-i", str(Path(key_path).expanduser()),
            "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
            "-o", f"UserKnownHostsFile={known_hosts}", src,
            f"{inst['user']}@{inst['ip']}:{dest}"]


def known_hosts_for(cfg: ElasticConfig, inst: Mapping) -> str:
    if inst.get("known_hosts"):                       # a standing builder's own file
        return str(Path(str(inst["known_hosts"])).expanduser())
    return str(Path(cfg.state_dir).expanduser() / "known_hosts" / f"{inst['id']}")


def standing_builder(cfg: ElasticConfig) -> dict:
    """The fixed instance of a ``provider = "lium"`` builder (no rent state):
    the same dict shape ``builder_up`` records, so bootstrap / run take the
    same steps (pin on first contact, release sync, env file, build, publish)."""
    b = cfg.builder
    if b.provider != STANDING_BUILDER_PROVIDER:
        raise ElasticError("usage", "standing_builder needs [pool_d_builder] provider = 'lium'")
    inst = {"id": b.host_name, "ip": b.host, "port": int(b.port), "user": b.ssh_user,
            "provider": STANDING_BUILDER_PROVIDER, "standing": True}
    if b.known_hosts:
        inst["known_hosts"] = b.known_hosts
    return inst


def _evalhost_tool(release_dir: str) -> list[str]:
    return [sys.executable, "-P", f"{release_dir}/scripts/evalhost/evalhost.py"]


def pin_steps(cfg: ElasticConfig, inst: Mapping, release_dir: str) -> list[tuple[str, list[str]]]:
    """Scan the new host's key and pin it with R12's ``pin-host-key``."""
    kh = known_hosts_for(cfg, inst)
    scanned = kh + ".scan"
    return [
        ("keyscan", ["bash", "-c", f"ssh-keyscan -p {int(inst['port'])} "
                                   f"{shlex.quote(str(inst['ip']))} > {shlex.quote(scanned)}"]),
        ("pin_host_key", _evalhost_tool(release_dir) + [
            "pin-host-key", "--known-hosts", kh, "--host", str(inst["ip"]),
            "--port", str(inst["port"]), "--scanned", scanned]),
    ]


RELEASE_SHA_FILE = ".release_sha"


def release_sync_script(cfg: ElasticConfig, inst: Mapping, *, force: bool) -> str:
    """The release sync (deploy/pod_bootstrap.sh: rsync of ``release_dir``,
    the deployed chain.toml, ``uv sync --frozen``), then the builder's
    ``.release_sha`` := the release fingerprint (``release_dir`` HEAD, a
    ``+dirty.<diff sha>`` suffix for uncommitted edits, the chain.toml sha).

    ``force`` (bootstrap) always syncs. Otherwise (2026-11-28, before every
    build) it syncs only when the builder's recorded fingerprint differs: a
    ``release_dir`` switch on the box (81cefead -> b1d26efa) never reached a
    warm builder, which built from old code until synced by hand."""
    b = cfg.builder
    kh = known_hosts_for(cfg, inst)
    q = shlex.quote
    env = {"POD_IP": str(inst["ip"]), "POD_PORT": str(inst["port"]), "POD_USER": b.ssh_user,
           "POD_KEY": str(Path(b.ssh_key_path).expanduser()), "POD_WORKDIR": b.workdir,
           "POD_KNOWN_HOSTS": kh, "CASCADE_SRC_ROOT": b.release_dir,
           "CASCADE_CHAIN_TOML": b.chain_toml, "POD_STAGE": "pool_d"}
    bootstrap = shlex.join(["env"] + [f"{k}={v}" for k, v in env.items()]
                           + ["bash", f"{b.release_dir}/deploy/pod_bootstrap.sh"])
    sha_path = q(f"{b.workdir}/{RELEASE_SHA_FILE}")
    read_sha = shlex.join(ssh_argv(inst, key_path=b.ssh_key_path, known_hosts=kh,
                                   remote=f"cat {sha_path} 2>/dev/null || true"))
    write_sha = shlex.join(ssh_argv(inst, key_path=b.ssh_key_path, known_hosts=kh,
                                    remote=f"cat > {sha_path}"))
    # The one release fingerprint implementation (cascade.shared.release_fp,
    # retro P4); the token format is #994's, so warm builders do not re-sync.
    from ..shared.release_fp import ReleaseSyncFailed, builder_token

    try:
        want = f"want={q(builder_token(b.release_dir, b.chain_toml))}"
    except (ReleaseSyncFailed, OSError) as e:      # fails when RUN, as the shell did
        want = f"echo {q(f'release_sync: no release fingerprint ({e})')} >&2; exit 1"
    lines = ["set -euo pipefail", want]
    if not force:
        lines += [
            f"have=\"$({read_sha})\"",
            "if [ \"$have\" = \"$want\" ]; then "
            "echo \"release_sync: builder already on $want\" >&2; exit 0; fi",
            "echo \"release_sync: builder ${have:-<none>} -> $want\" >&2",
        ]
    lines += [bootstrap, f"printf '%s' \"$want\" | {write_sha}"]
    return "\n".join(lines)


def builder_bootstrap_steps(cfg: ElasticConfig, inst: Mapping) -> list[tuple[str, list[str]]]:
    """Idempotent: the release + ``uv sync --frozen`` (deploy/pod_bootstrap.sh),
    the deployed chain.toml, the env file (mode 600). The state restore and the
    forge mirror pull are :func:`builder_refresh_steps`, run before EVERY build
    by :func:`builder_run_steps` (2026-11-27: a warm builder bootstrapped once
    built 3-hourly snapshots from a mirror frozen at 2026-11-25 17:59 with no
    priors, so every snapshot held the same data and an empty ``frontier``)."""
    b = cfg.builder
    kh = known_hosts_for(cfg, inst)
    remote_env = shlex.quote(b.remote_env_file)
    return pin_steps(cfg, inst, b.release_dir) + [
        ("release_sync", ["bash", "-c", release_sync_script(cfg, inst, force=True)]),
        ("env_file", scp_argv(inst, key_path=b.ssh_key_path, known_hosts=kh,
                              src=b.env_file, dest=b.remote_env_file)),
        ("env_mode", ssh_argv(inst, key_path=b.ssh_key_path, known_hosts=kh,
                              remote=f"chmod 600 {remote_env}")),
    ]


def builder_refresh_steps(cfg: ElasticConfig, inst: Mapping) -> list[tuple[str, list[str]]]:
    """The inputs a build reads, refreshed before every build: the first-seen
    log + every published snapshot's metadata (the ``--prior-dir`` set that
    fills ``frontier``), then the forge mirror delta (the live feed data)."""
    b = cfg.builder
    kh = known_hosts_for(cfg, inst)
    return [
        ("state_pull", ssh_argv(inst, key_path=b.ssh_key_path, known_hosts=kh,
                                remote=_remote(b, "state-pull --chain-toml chain.toml "
                                                  f"--forge-dir {shlex.quote(b.forge_dir)} "
                                                  f"--prior-root {shlex.quote(b.work_root)}"
                                                  "/prior"))),
        ("mirror_sync", ssh_argv(inst, key_path=b.ssh_key_path, known_hosts=kh,
                                 remote=_remote(b, "mirror-sync --chain-toml chain.toml "
                                                   f"--forge-dir {shlex.quote(b.forge_dir)}"))),
    ]


def _remote(b: BuilderConfig, cascade_laned_args: str) -> str:
    """A remote command run in the release dir with the env file loaded."""
    return (f"set -euo pipefail; cd {shlex.quote(b.workdir)}; set -a; "
            f". {shlex.quote(b.remote_env_file)}; set +a; "
            f".venv/bin/cascade-laned elastic {cascade_laned_args}")


def builder_run_script(b: BuilderConfig, *, as_of_ts: int, now_ts: int, started_ts: int) -> str:
    """The W6 sequence, verbatim from the W6fs / W6b / W6d READMEs:
    first_seen record, first_seen commit, pool_d_build, pool_d_publish publish
    (with the build wall), then state-push. Lane A's pool is fetched first
    (W6b replays it byte-for-byte)."""
    q = shlex.quote
    fs = f"{b.forge_dir}/first_seen"
    out = f"{b.work_root}/out/{as_of_ts}"
    lanea = f"{b.work_root}/lane_a_pool"
    py = ".venv/bin/python -P -m"
    extra = " ".join(q(x) for x in b.build_args)
    # `pool_d_step <name> <epoch>` on stderr before each step: the run log
    # then carries per-step wall times (2026-11-28: only the total was known).
    return "\n".join([
        "set -euo pipefail",
        "step() { echo \"pool_d_step $1 $(date +%s)\" >&2; }",
        f"cd {q(b.workdir)}",
        f"set -a; . {q(b.remote_env_file)}; set +a",
        f"rm -rf -- {q(lanea)} {q(lanea + '.tar')} {q(lanea + '.ref.json')} {q(out)}",
        "step lane_a",
        f".venv/bin/cascade-laned elastic lane-a-pool --chain-toml chain.toml --out {q(lanea)}",
        "step fs_record",
        f"{py} cascade.pool.first_seen record --forge-dir {q(b.forge_dir)} "
        f"--log-dir {q(fs)} --now-ts {int(now_ts)}",
        "step fs_commit",
        f"{py} cascade.pool.first_seen commit --log-dir {q(fs)} --now-ts {int(now_ts)}",
        "step build",
        "prior=()",
        f"for d in {q(b.work_root)}/prior/*/; do [ -f \"$d/metadata.json\" ] && "
        "prior+=(--prior-dir \"$d\"); done",
        " ".join(x for x in (
            f"{py} cascade.pool.pool_d_build --forge-dir {q(b.forge_dir)} --first-seen-dir {q(fs)}",
            f"--lane-a-pool {q(lanea)} --out {q(out)} --as-of-ts {int(as_of_ts)}",
            "--chain-toml chain.toml", extra, "\"${prior[@]}\"") if x),
        "finished=\"$(date +%s)\"",
        "step publish",
        # a stale_data refusal (no new first-seen data since the last snapshot)
        # exits STALE_SKIP_RC: a skip, not a failure (2026-12-14: the mirror
        # advances every ~3 h, the builder runs hourly)
        "pub_err=\"$(mktemp)\"",
        f"if ! {py} cascade.pool.pool_d_publish publish --pool-d {q(out)} --chain-toml chain.toml "
        f"--started-ts {int(started_ts)} --finished-ts \"$finished\" 2>\"$pub_err\"; then "
        "cat \"$pub_err\" >&2; "
        f"if grep -q '^error: stale_data:' \"$pub_err\"; then exit {STALE_SKIP_RC}; fi; exit 2; fi",
        "cat \"$pub_err\" >&2",
        "step state_push",
        f".venv/bin/cascade-laned elastic state-push --chain-toml chain.toml "
        f"--forge-dir {q(b.forge_dir)} --pool-d {q(out)}",
        *laneb_pool_lines(b, as_of_ts=as_of_ts, fs=fs, lanea=lanea, py=py),
        "step done",
    ])


def laneb_pool_lines(b: BuilderConfig, *, as_of_ts: int, fs: str, lanea: str,
                     py: str) -> list[str]:
    """Owner 2026-12-28: lane B's own unfiltered pool (``laneb_pool_prefix``;
    [] when off). Runs after lane D's publish and state-push, with
    ``laneb_build_args`` only (never lane D's ``build_args``), its own priors, and never fails the run (lane D is already out)."""
    if not b.laneb_pool_prefix:
        return []
    q = shlex.quote
    pre = b.laneb_pool_prefix
    out = f"{b.work_root}/out_{pre}/{as_of_ts}"
    prior = f"{b.work_root}/prior_{pre}"
    snap = f"{prior}/pool_d-{int(as_of_ts)}"
    keep = int(b.laneb_prior_keep)
    extra = " ".join(q(x) for x in b.laneb_build_args)
    build = " ".join(x for x in (
        f"{py} cascade.pool.pool_d_build --forge-dir {q(b.forge_dir)} --first-seen-dir {q(fs)}",
        f"--lane-a-pool {q(lanea)} --out {q(out)} --as-of-ts {int(as_of_ts)}",
        "--chain-toml chain.toml", extra, "\"${bprior[@]}\"") if x)
    publish = (f"{py} cascade.pool.pool_d_publish publish --pool-d {q(out)} "
               f"--chain-toml chain.toml --prefix {q(pre)} "
               "--started-ts \"$lb_started\" --finished-ts \"$lb_finished\"")
    return [
        "step laneb_pool",
        "lb_started=\"$(date +%s)\"",
        f"rm -rf -- {q(out)}",
        f"mkdir -p {q(prior)}",
        "bprior=()",
        f"for d in {q(prior)}/*/; do [ -f \"$d/metadata.json\" ] && "
        "bprior+=(--prior-dir \"$d\"); done",
        f"if {build} && lb_finished=\"$(date +%s)\" && {publish}; then "
        f"mkdir -p {q(snap)} && cp {q(out + '/metadata.json')} {q(snap + '/metadata.json')}; "
        f"ls -1d {q(prior)}/pool_d-*/ | sort -r | tail -n +{keep + 1} | xargs -r rm -rf --; "
        f"echo \"pool_b: lane B pool pool_d-{int(as_of_ts)} published under {pre}\" >&2; "
        "else echo \"pool_b: WARN lane B pool build/publish failed; lane D's snapshot is "
        "unaffected\" >&2; fi",
    ]


def builder_run_steps(cfg: ElasticConfig, inst: Mapping, *, now_ts: int
                      ) -> list[tuple[str, list[str]]]:
    """Every build: the release sync when the builder's ``.release_sha`` is
    not the box's release (:func:`release_sync_script`), the state + mirror
    refresh, then the W6 sequence."""
    from ..pool.pool_d_publish import due_as_of

    b = cfg.builder
    kh = known_hosts_for(cfg, inst)
    script = builder_run_script(b, as_of_ts=due_as_of(now_ts), now_ts=now_ts,
                                started_ts=now_ts)
    return [("release_sync", ["bash", "-c", release_sync_script(cfg, inst, force=False)])] \
        + builder_refresh_steps(cfg, inst) + [
        ("pool_d_build_publish",
         ssh_argv(inst, key_path=b.ssh_key_path, known_hosts=kh,
                  remote=f"bash -c {shlex.quote(script)}"))]


def profile_uv_extras(profile_path: str | Path) -> list[str]:
    """The R12 profile's ``uv_extras`` (pyproject optional-dependencies groups
    the eval host's release venv needs); ``[]`` when the profile has none."""
    data = tomllib.loads(Path(profile_path).read_text(encoding="utf-8"))
    extras = data.get("uv_extras", [])
    if not isinstance(extras, list) or not all(isinstance(e, str) for e in extras):
        raise ElasticError("usage", f"{profile_path}: uv_extras must be a list of names")
    return list(dict.fromkeys(extras))


def eval_bootstrap_steps(cfg: ElasticConfig, inst: Mapping, *, release_dir: str
                         ) -> list[tuple[str, list[str]]]:
    """Per host: pin the key, the R12 on-rent check against the candidate's
    profile (GPU model / VRAM / driver / disk), then R12's release sync with
    the profile's ``uv_extras`` (2026-11-26: a sync without them left the host
    without torch / pyarrow, so the lane D public half failed)."""
    e = cfg.eval_host
    kh = known_hosts_for(cfg, inst)
    cap = known_hosts_for(cfg, inst) + ".smi"
    tool = _evalhost_tool(release_dir)
    probe = ssh_argv(inst, key_path=e.ssh_key_path, known_hosts=kh,
                     remote="nvidia-smi --query-gpu=name,memory.total,driver_version "
                            "--format=csv,noheader")
    return pin_steps(cfg, inst, release_dir) + [
        ("smi_capture", ["bash", "-c", " ".join(shlex.quote(a) for a in probe)
                         + f" > {shlex.quote(cap)}"]),
        ("on_rent_check", tool + ["on-rent-check", "--profile",
                                  f"{release_dir}/{inst['profile']}",
                                  "--nvidia-smi-query", cap]),
        ("venv_sync", tool + ["sync", "--release-dir", release_dir,
                              "--host", f"{inst['user']}@{inst['ip']}",
                              "--port", str(inst["port"]), "--known-hosts", kh,
                              "--dest", "/root/cascade"]
         + [a for e in profile_uv_extras(f"{release_dir}/{inst['profile']}")
            for a in ("--extra", e)]),
    ]


Runner = Callable[[list[str]], int]


def _default_runner(argv: list[str]) -> int:
    return subprocess.run(argv, check=False).returncode


def run_steps(steps: Sequence[tuple[str, list[str]]], *, dry_run: bool,
              runner: Runner | None = None) -> list[dict]:
    """Run each step in order; the first non-zero exit refuses ``step_failed``.
    ``--dry-run`` prints ``PLAN <step> <argv>`` and runs nothing."""
    runner = runner or _default_runner
    out = []
    for name, argv in steps:
        if dry_run:
            print(f"PLAN {name} {shlex.join(argv)}")
            out.append({"step": name, "dry_run": True})
            continue
        rc = runner(list(argv))
        if name == "pool_d_build_publish" and rc == STALE_SKIP_RC:
            out.append({"step": name, "rc": rc, "skipped": "stale_data"})
            print(f"SKIP {name}: no new data since the last pool_d snapshot "
                  "(stale_data refusal); nothing published", file=sys.stderr)
            break
        out.append({"step": name, "rc": rc})
        if rc != 0:
            raise ElasticError("step_failed", f"{name} exited {rc}")
    return out


def cycle(cfg: ElasticConfig, client: ShadeformCpuOnly, *, dry_run: bool,
          runner: Runner | None = None, clock: Clock | None = None) -> dict:
    """One 3-hourly build: up → bootstrap → run → down (finally, unless keep_warm)."""
    clock = clock or Clock()
    up = builder_up(cfg, client, dry_run=dry_run, clock=clock)
    if dry_run:
        fake = {"id": "DRY-RUN", "ip": "0.0.0.0", "port": 22, "user": cfg.builder.ssh_user}
        steps = builder_bootstrap_steps(cfg, fake) + builder_run_steps(
            cfg, fake, now_ts=int(clock.now()))
        run_steps(steps, dry_run=True)
        return {**up, "keep_warm": cfg.builder.keep_warm}
    inst = up["instance"]
    result = {"up": up}
    try:
        result["bootstrap"] = run_steps(builder_bootstrap_steps(cfg, inst), dry_run=False,
                                        runner=runner)
        result["run"] = run_steps(builder_run_steps(cfg, inst, now_ts=int(clock.now())),
                                  dry_run=False, runner=runner)
    finally:
        if not cfg.builder.keep_warm or "run" not in result:
            result["down"] = down(cfg, BUILDER, client, clock=clock)
    return result


def eval_shard_plan(cfg: ElasticConfig, *, block_hash: str, entry_ids: Sequence[str],
                    king: str, house: str | None) -> dict:
    """``run`` for the eval host: the shard → host plan the validator consumes."""
    state = load_state(cfg, EVAL_HOST)
    live = sorted((i for i in state["instances"] if not i.get("closed")),
                  key=lambda i: int(i.get("shard", 0)))
    if not live:
        raise ElasticError("usage", "no eval host is up; run up first")
    shards = assign_shards(block_hash, entry_ids, len(live), king=king, house=house)
    for sh in shards:
        inst = live[sh["shard"]]
        sh.update(host=f"{inst['ip']}:{inst['port']}", instance=inst["id"],
                  gpu_model=inst["gpu_model"])
    return {"schema": PLAN_SCHEMA, "cohort": state.get("cohort"), "block_hash": block_hash,
            "shards": shards}


# ── builder-side state on object storage (runs ON the builder) ─────────────
#
# The first-seen log (records / roots / quarantine) is append-only, so the
# bucket holds it as immutable, content-addressed SEGMENTS plus a sequence of
# MANIFESTS (owner 2026-12-27 "fix the build for the log file so it's more
# efficient": every push re-uploaded the whole 26.8 GB records.jsonl).
#
#   first_seen/seg/<file>/<offset:015d>-<sha256>   write-once segment bytes
#   first_seen/manifest/<seq:012d>.json            the ONLY commit point
#   first_seen/<file>, first_seen/HEAD.json        the legacy single objects
#
# A manifest lists, per file, ``segments`` = [[key, offset, size, sha256], ...]
# (contiguous from 0, in log order), the total ``size`` and ``chain``, a hash
# chained over every segment's (offset, size, sha256), so a reordered, missing,
# swapped or duplicated segment is refused (the Merkle roots do not catch a
# reorder across periods). The three files commit together in ONE manifest
# (quarantine never lands behind records). A push uploads only the bytes past
# the newest manifest (one segment per <= MULTIPART_CHUNK_BYTES, one PUT each)
# and creates manifest seq+1 with If-None-Match (a racing builder is refused);
# a pull downloads only the segments the local copy lacks, each checked
# against its sha256. Orphan segments (a push that died before its manifest)
# are ignored and reused by content address.
#
# Migration: the first push on a legacy HEAD.json writes manifest 1 whose
# segment 0 of each file IS the legacy object, referenced in place with the
# HEAD sha256 and size (nothing re-uploaded); HEAD.json and the legacy objects
# are left untouched, and the manifest records HEAD.json's sha256. When
# HEAD.json changes later (an older release pushed: a rollback) the legacy
# layout is newer and the next push migrates again. ``state-materialise``
# (rollback) rewrites the single objects + HEAD.json from the local log.

FIRST_SEEN_FILES = ("records.jsonl", "roots.jsonl", "quarantine.jsonl")
# quarantine first: a partial restore never leaves quarantine behind records
RESTORE_ORDER = ("quarantine.jsonl", "roots.jsonl", "records.jsonl")
PULLED_MARK = ".elastic_pulled.json"
PULLED_SCHEMA = "laned_elastic_pulled/2"          # the legacy mark (older releases read it)
MARK_SCHEMA = "laned_elastic_pulled/3"
MANIFEST_SCHEMA = "laned_first_seen_manifest/1"
MANIFEST_KEEP = 24                  # manifests kept behind the newest (older pruned, not 1)
STATE_FULL_VERIFY_SECONDS = 86_400  # a pull re-hashes the whole local log once a day
_EMPTY_SHA = hashlib.sha256(b"").hexdigest()
_SCAN_CHUNK = 1 << 20
_FP_BYTES = 1 << 16
_HEX64 = re.compile(r"[0-9a-f]{64}")
_MANIFEST_RE = re.compile(r".*/(\d{12})\.json")


def _state_key(prefix: str, *parts: str) -> str:
    return "/".join([prefix.strip("/"), STATE_SUBDIR, *parts])


def _legacy_key(prefix: str, name: str) -> str:
    return _state_key(prefix, "first_seen", name)


def _head_key(prefix: str) -> str:
    return _state_key(prefix, "first_seen", "HEAD.json")


def _seg_key(prefix: str, name: str, offset: int, sha: str) -> str:
    return _state_key(prefix, "first_seen", "seg", name, f"{int(offset):015d}-{sha}")


def _manifest_dir(prefix: str) -> str:
    return _state_key(prefix, "first_seen", "manifest") + "/"


def _manifest_key(prefix: str, seq: int) -> str:
    return f"{_manifest_dir(prefix)}{int(seq):012d}.json"


def _get_or_none(store, key: str) -> bytes | None:
    from ..shared.hippius import ObjectNotFound

    try:
        return store.get_bytes(key)
    except ObjectNotFound:
        return None


def _head(store, prefix: str) -> dict | None:
    from ..pool.pool_d_publish import _get_json

    return _get_json(store, _head_key(prefix))


def _scan(path: Path, prefix_len: int = 0) -> tuple[str | None, str, int]:
    """One streaming pass over ``path`` (a missing file reads as empty):
    ``(sha256 of its first prefix_len bytes or None when shorter, sha256 of
    the whole file, size)``. Never holds more than one chunk."""
    h = hashlib.sha256()
    n = 0
    pre = _EMPTY_SHA if prefix_len <= 0 else None
    if path.is_file():
        with open(path, "rb") as f:
            while True:
                want = _SCAN_CHUNK
                if pre is None:
                    want = min(want, prefix_len - n)
                chunk = f.read(want)
                if not chunk:
                    break
                h.update(chunk)
                n += len(chunk)
                if pre is None and n == prefix_len:
                    pre = h.copy().hexdigest()
    return pre, h.hexdigest(), n


def _range_sha(f, offset: int, length: int) -> tuple[str, int]:
    """sha256 and byte count of ``f[offset:offset + length]`` (an open file)."""
    h = hashlib.sha256()
    f.seek(int(offset))
    left, n = int(length), 0
    while left > 0:
        chunk = f.read(min(_SCAN_CHUNK, left))
        if not chunk:
            break
        h.update(chunk)
        n += len(chunk)
        left -= len(chunk)
    return h.hexdigest(), n


def _fingerprint(path: Path, size: int) -> str:
    """sha256 over the size and the first / last 64 KiB of ``path[:size]``
    (the W6fs scan cache's rule: an append keeps both, a rewrite or a
    truncation changes them)."""
    h = hashlib.sha256(str(int(size)).encode())
    if size and path.is_file():
        with open(path, "rb") as f:
            h.update(f.read(min(_FP_BYTES, size)))
            f.seek(max(0, size - _FP_BYTES))
            h.update(f.read(size - max(0, size - _FP_BYTES)))
    return h.hexdigest()


def _chain(segs: Sequence) -> str:
    """The cumulative hash over segments in order: h_i = sha256(h_{i-1} ||
    offset || size || sha256_i), h_0 = 32 zero bytes."""
    h = bytes(32)
    for _key, off, size, sha in segs:
        h = hashlib.sha256(h + int(off).to_bytes(8, "big") + int(size).to_bytes(8, "big")
                           + bytes.fromhex(sha)).digest()
    return h.hex()


def _head_sizes(head: Mapping | None) -> Mapping:
    sizes = (head or {}).get("sizes")
    return sizes if isinstance(sizes, Mapping) else {}


def _object_size_or_none(store, key: str) -> int | None:
    from ..shared.hippius import ObjectNotFound

    try:
        return int(store.object_size(key))
    except ObjectNotFound:
        return None


def _seg_bytes() -> int:
    from ..pool import pool_d_publish

    return int(pool_d_publish.MULTIPART_CHUNK_BYTES)   # one PUT per segment


def _check_manifest(doc, *, prefix: str, seq: int) -> dict:
    """A manifest exactly as :func:`state_push` writes it, or ``state_conflict``."""
    def bad(why: str) -> ElasticError:
        return ElasticError("state_conflict", f"first_seen manifest {seq}: {why}")

    if not isinstance(doc, dict) or doc.get("schema") != MANIFEST_SCHEMA:
        raise bad("not a manifest")
    if doc.get("seq") != seq:
        raise bad(f"names seq {doc.get('seq')!r}")
    files = doc.get("files")
    if not isinstance(files, dict) or set(files) != set(FIRST_SEEN_FILES):
        raise bad("must list exactly the first-seen files")
    for name in FIRST_SEEN_FILES:
        f = files[name]
        segs = f.get("segments") if isinstance(f, dict) else None
        if not isinstance(segs, list):
            raise bad(f"{name}: no segment list")
        off = 0
        for i, s in enumerate(segs):
            if not (isinstance(s, list) and len(s) == 4 and isinstance(s[0], str)
                    and type(s[1]) is int and type(s[2]) is int and isinstance(s[3], str)
                    and _HEX64.fullmatch(s[3])):
                raise bad(f"{name}: segment {i} is malformed")
            key, o, n, sha = s
            if o != off or n <= 0:
                raise bad(f"{name}: segment {i} is not contiguous (offset {o}, expected {off})")
            if key != _seg_key(prefix, name, o, sha) and not (i == 0 and
                                                               key == _legacy_key(prefix, name)):
                raise bad(f"{name}: segment {i} key {key!r} is not its content address")
            off += n
        if f.get("size") != off:
            raise bad(f"{name}: size {f.get('size')!r} is not the segments' {off}")
        if f.get("chain") != _chain(segs):
            raise bad(f"{name}: the chained hash does not match its segments")
    return doc


@dataclass
class _Layout:
    mode: str                     # "segmented" | "legacy"
    head: dict | None             # the legacy HEAD.json (parsed)
    head_sha: str | None          # sha256 of HEAD.json's bytes
    seq: int | None               # the newest manifest's seq (either mode)
    manifest: dict | None
    manifest_sha: str | None


def _latest_key(prefix: str) -> str:
    return f"{_manifest_dir(prefix)}LATEST"


def _latest_manifest(store, prefix: str, hint) -> tuple[int | None, bytes | None]:
    """The newest manifest. Start from the pull mark's seq, else the
    ``manifest/LATEST`` hint (written after each commit, never trusted
    alone), and probe upward one GET past the newest. With neither, manifest
    1 (never pruned) decides: absent = no manifest yet (no LIST before the
    migration); present = list ``manifest/`` (a lost hint, rare)."""
    def get(seq):
        return _get_or_none(store, _manifest_key(prefix, seq))

    seq = raw = None
    starts = [hint] if isinstance(hint, int) and hint > 0 else []
    with contextlib.suppress(ValueError):
        starts.append(int(_get_or_none(store, _latest_key(prefix)) or b"0"))
    for s in starts:
        if s > 0 and (raw := get(s)) is not None:
            seq = s
            break
    if seq is None:
        if (raw := get(1)) is None:
            return None, None
        seq = 1
        seqs = sorted({int(mt.group(1)) for k in store.list_keys(_manifest_dir(prefix))
                       if (mt := _MANIFEST_RE.fullmatch(k))})
        for s in reversed(seqs):
            if s > 1 and (got := get(s)) is not None:
                seq, raw = s, got
                break
    while (nxt := get(seq + 1)) is not None:
        seq, raw = seq + 1, nxt
    return seq, raw


def _layout(store, prefix: str, *, hint=None) -> _Layout:
    raw_head = _get_or_none(store, _head_key(prefix))
    head = head_sha = None
    if raw_head is not None:
        head_sha = hashlib.sha256(raw_head).hexdigest()
        try:
            head = json.loads(raw_head) or None
        except ValueError:
            raise ElasticError("state_conflict", "HEAD.json is not JSON") from None
    seq, raw = _latest_manifest(store, prefix, hint)
    doc = msha = None
    if seq is not None:
        try:
            doc = json.loads(raw)
        except ValueError:
            raise ElasticError("state_conflict", f"first_seen manifest {seq} is not JSON") \
                from None
        _check_manifest(doc, prefix=prefix, seq=seq)
        msha = hashlib.sha256(raw).hexdigest()
    segmented = (doc is not None and not doc.get("retired")
                 and doc.get("legacy_head_sha256") == head_sha)
    return _Layout("segmented" if segmented else "legacy", head, head_sha, seq, doc, msha)


def _read_mark(mark: Path) -> dict:
    """The layout ``state-pull`` saw. A ``/2`` mark (or the bare HEAD before
    it) is a legacy mark with no manifest and no verified prefix."""
    doc = json.loads(mark.read_text(encoding="utf-8"))
    if isinstance(doc, dict) and doc.get("schema") == MARK_SCHEMA:
        return doc
    if isinstance(doc, dict) and doc.get("schema") == PULLED_SCHEMA:
        sizes = doc.get("sizes")
        return {"layout": "legacy", "head": doc.get("head") or None, "seq": None,
                "sizes": dict(sizes) if isinstance(sizes, Mapping) else {}}
    return {"layout": "legacy", "head": doc or None, "seq": None, "sizes": {}}


def _write_mark(mark: Path, doc: Mapping) -> None:
    tmp = mark.with_name(mark.name + ".tmp")
    tmp.write_text(json.dumps({"schema": MARK_SCHEMA, **doc}, sort_keys=True), encoding="utf-8")
    os.replace(tmp, mark)


def _segs_of(lay: _Layout, name: str) -> list:
    return [list(s) for s in lay.manifest["files"][name]["segments"]]


def _verified(path: Path, segs: Sequence) -> dict:
    size = sum(int(s[2]) for s in segs)
    return {"size": size, "fp": _fingerprint(path, size), "nseg": len(segs),
            "chain": _chain(segs)}


def _trusted_segments(path: Path, segs: Sequence, prev) -> int:
    """How many leading segments the local file is known to hold without
    re-hashing them: the ones a previous pull/push verified, when the
    manifest still starts with exactly them and the local file's size and
    first/last 64 KiB of that prefix are unchanged. 0 = verify everything."""
    if not isinstance(prev, Mapping):
        return 0
    k, size = prev.get("nseg"), prev.get("size")
    if not (type(k) is int and type(size) is int and 0 <= k <= len(segs)):
        return 0
    if sum(int(s[2]) for s in segs[:k]) != size or _chain(segs[:k]) != prev.get("chain"):
        return 0
    have = path.stat().st_size if path.is_file() else 0
    if have < size or _fingerprint(path, size) != prev.get("fp"):
        return 0
    return k


def _verify_local(path: Path, segs: Sequence, start: int) -> int:
    """Check every segment from ``start`` that the local file fully holds
    against its sha256; the index of the first segment it does not hold
    (``len(segs)``: it holds them all). A mismatch is ``state_conflict``."""
    have = path.stat().st_size if path.is_file() else 0
    i = start
    if i >= len(segs) or not path.is_file():
        return i
    with open(path, "rb") as f:
        while i < len(segs) and segs[i][1] + segs[i][2] <= have:
            _key, off, n, sha = segs[i]
            if _range_sha(f, off, n)[0] != sha:
                raise ElasticError("state_conflict", f"local {path.name} is not a prefix of "
                                                     f"the bucket copy (append-only; segment "
                                                     f"{i} at {off} differs)")
            i += 1
    return i


def _drop_scan_cache(log_dir: Path) -> None:
    """A reassembled ``records.jsonl`` invalidates the W6fs scan cache (its
    fingerprint check would force a full scan anyway): drop it."""
    from ..pool import first_seen as fs

    (fs.default_cache_dir(log_dir) / fs.CACHE_META_FILE).unlink(missing_ok=True)


def _restore_segments(store, *, path: Path, segs: Sequence, first: int) -> int:
    """Fetch segments ``first..`` (each checked against its sha256 and size),
    then put them in place: a missing / empty local file is replaced by the
    reassembled file (``os.replace``), a shorter verified prefix is extended
    by an append of verified bytes only. Returns the bytes downloaded."""
    from ..shared.hippius import ObjectNotFound

    name = path.name
    have = path.stat().st_size if path.is_file() else 0
    tail = path.with_name(f".{name}.pull.tmp")
    part = path.with_name(f".{name}.seg.tmp")
    got_bytes = 0
    try:
        tail.unlink(missing_ok=True)
        for j in range(first, len(segs)):
            key, off, n, sha = segs[j]
            skip = have - off if (j == first and have > off) else 0
            direct = j == first and have == 0 and off == 0
            dest = tail if direct else part
            try:
                got = store.get_file_sha(key, dest)
            except ObjectNotFound:
                raise ElasticError("state_conflict", f"{name}: segment {key} named by the "
                                                     f"manifest is missing") from None
            got_bytes += int(got["size"])
            if got["sha256"] != sha or int(got["size"]) != n:
                raise ElasticError("state_conflict", f"{name}: segment {key} does not match "
                                                     f"the manifest")
            if direct:
                continue
            with open(part, "rb") as src:
                if skip:
                    with open(path, "rb") as f:
                        local = _range_sha(f, off, skip)[0]
                    if local != _range_sha(src, 0, skip)[0]:
                        raise ElasticError("state_conflict", f"local {name} is not a prefix "
                                                             f"of the bucket copy (append-only)")
                src.seek(skip)
                with open(tail, "ab") as out:
                    for chunk in iter(lambda: src.read(_SCAN_CHUNK), b""):
                        out.write(chunk)
            part.unlink(missing_ok=True)
        if not tail.exists():
            tail.write_bytes(b"")
        with open(tail, "rb+") as f:
            os.fsync(f.fileno())
        want = sum(int(s[2]) for s in segs)
        if have + tail.stat().st_size != want:
            raise ElasticError("state_conflict", f"{name}: reassembled "
                                                 f"{have + tail.stat().st_size} bytes, the "
                                                 f"manifest names {want}")
        if have == 0:
            os.replace(tail, path)
            if name == "records.jsonl":
                _drop_scan_cache(path.parent)
        else:
            if (path.stat().st_size if path.is_file() else 0) != have:
                raise ElasticError("state_conflict", f"local {name} changed during state-pull")
            with open(tail, "rb") as src, open(path, "ab") as out:
                for chunk in iter(lambda: src.read(_SCAN_CHUNK), b""):
                    out.write(chunk)
                out.flush()
                os.fsync(out.fileno())
    finally:
        tail.unlink(missing_ok=True)
        part.unlink(missing_ok=True)
    return got_bytes


def _legacy_pull_logs(store, *, prefix: str, head: dict | None, log_dir: Path
                      ) -> tuple[dict, list, list]:
    """The pre-segment restore of the single legacy objects (unchanged): each
    file streams to a temp file, is checked against HEAD.json's sha256 (and
    size), must extend any local copy, and only then replaces it; a local
    copy equal to HEAD, or ahead of it with HEAD its byte prefix, is kept."""
    from ..shared.hippius import ObjectNotFound

    hsizes = _head_sizes(head)
    sizes: dict[str, int] = {}
    restored: list[str] = []
    kept: list[str] = []
    for name in FIRST_SEEN_FILES:
        local = log_dir / name
        key = _legacy_key(prefix, name)
        named = head is not None and name in head
        local_sha = local_size = local_pre = None
        hsize = hsizes.get(name) if named else None
        if local.is_file():
            local_pre, local_sha, local_size = _scan(local, int(hsize or 0))
        if (named and local_sha == head.get(name)
                and hsizes.get(name, local_size) == local_size
                and _object_size_or_none(store, key) == local_size):
            sizes[name] = int(local_size)
            kept.append(name)
            continue
        # A warm builder whose last build failed between `first_seen record`
        # and state-push holds a log AHEAD of HEAD (HEAD is its byte prefix):
        # keep it, the next state-push uploads the extension.
        if (hsize is not None and local_size is not None and local_size > int(hsize)
                and local_pre == head.get(name)
                and _object_size_or_none(store, key) == int(hsize)):
            sizes[name] = int(hsize)
            kept.append(name)
            continue
        tmp = log_dir / f".{name}.pull.tmp"
        try:
            try:
                got = store.get_file_sha(key, tmp)
            except ObjectNotFound:
                if named:
                    raise ElasticError("state_conflict",
                                       f"HEAD names {name} but it is missing") from None
                tmp.write_bytes(b"")
                got = {"sha256": _EMPTY_SHA, "size": 0}
            if head is not None and not named:
                if got["size"]:
                    raise ElasticError("state_conflict", f"{name} is in the bucket but "
                                                         f"HEAD.json does not name it")
            elif named and (got["sha256"] != head.get(name)
                            or hsizes.get(name, got["size"]) != got["size"]):
                raise ElasticError("state_conflict", f"{name} does not match HEAD.json")
            if local_size is not None:
                pre, _, _ = _scan(tmp, local_size)
                if pre != local_sha:
                    raise ElasticError("state_conflict", f"local {name} is not a prefix of "
                                                         f"the bucket copy (append-only)")
            os.replace(tmp, local)
            if name == "records.jsonl":
                _drop_scan_cache(log_dir)
        finally:
            tmp.unlink(missing_ok=True)
        sizes[name] = int(got["size"])
        restored.append(name)
    return sizes, restored, kept


def state_pull(store, *, prefix: str, log_dir: Path, prior_root: Path,
               now: float | None = None) -> dict:
    """Restore the first-seen log and every indexed snapshot's metadata.

    Segmented layout: per file, the leading segments a previous pull/push
    verified are trusted while the local prefix's size and first/last 64 KiB
    are unchanged (a full re-hash once every ``STATE_FULL_VERIFY_SECONDS``);
    every other segment the local copy holds is re-hashed against the
    manifest; the segments it lacks are fetched, each checked against its
    sha256 and size, and appended (or reassembled, then ``os.replace``). A
    local copy ahead of the manifest (a build that recorded but never pushed)
    is kept. Legacy layout (no manifest yet, or HEAD.json newer than it): the
    single-object restore, unchanged."""
    now = time.time() if now is None else float(now)
    log_dir.mkdir(parents=True, exist_ok=True)
    mark = log_dir / PULLED_MARK
    prev = _read_mark(mark) if mark.is_file() else {}
    lay = _layout(store, prefix, hint=prev.get("seq"))
    out: dict = {"layout": lay.mode, "head": lay.head, "manifest": lay.seq}
    if lay.mode == "legacy":
        sizes, restored, kept = _legacy_pull_logs(store, prefix=prefix, head=lay.head,
                                                  log_dir=log_dir)
        _write_mark(mark, {"layout": "legacy", "head": lay.head, "head_sha": lay.head_sha,
                           "sizes": sizes, "seq": lay.seq, "manifest_sha": lay.manifest_sha})
    else:
        full_ts = prev.get("full_verify_ts") if prev.get("layout") == "segmented" else None
        full = not isinstance(full_ts, (int, float)) or now - full_ts >= STATE_FULL_VERIFY_SECONDS
        pverified = {} if full else (prev.get("verified") or {})
        restored, kept, verified = [], [], {}
        downloaded = 0
        for name in RESTORE_ORDER:
            path = log_dir / name
            segs = _segs_of(lay, name)
            first = _verify_local(path, segs, _trusted_segments(path, segs,
                                                                pverified.get(name)))
            if first == len(segs):
                if not path.is_file():
                    path.write_bytes(b"")
                kept.append(name)
            else:
                downloaded += _restore_segments(store, path=path, segs=segs, first=first)
                restored.append(name)
            verified[name] = _verified(path, segs)
        _write_mark(mark, {"layout": "segmented", "seq": lay.seq,
                           "manifest_sha": lay.manifest_sha, "head_sha": lay.head_sha,
                           "verified": verified,
                           "full_verify_ts": now if full else full_ts})
        out["bytes_downloaded"] = downloaded
        out["full_verify"] = full
    from ..pool.pool_d_publish import _get_json, _index_key
    from ..shared.hippius import ObjectNotFound

    index = _get_json(store, _index_key(prefix)) or {"snapshots": []}
    got = []
    for ent in index.get("snapshots") or []:
        snap = str(ent["snapshot"])
        d = prior_root / snap
        dest = d / "metadata.json"
        if dest.is_file():          # a snapshot name never changes bytes (W6d)
            got.append(snap)
            continue
        try:
            data = store.get_bytes(_state_key(prefix, "prior", snap, "metadata.json"))
        except ObjectNotFound:
            continue
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / ".metadata.json.pull.tmp"
        tmp.write_bytes(data)
        os.replace(tmp, dest)       # never a torn file that a later pull would keep
        got.append(snap)
    out.update({"prior": got, "restored": restored, "kept": kept})
    return out


def _legacy_base(store, *, prefix: str, name: str, lay: _Layout, mark: Mapping,
                 path: Path) -> list:
    """Migration: the legacy object as segment 0, referenced in place. Its
    sha256 is HEAD.json's; the local log must start with exactly those bytes
    (one local pass) and the object must hold that many bytes."""
    head = lay.head
    if head is None or name not in head:
        size = _object_size_or_none(store, _legacy_key(prefix, name))
        if size:
            raise ElasticError("state_conflict", f"{name} is in the bucket but HEAD.json "
                                                 f"does not name it")
        return []
    sha = str(head[name])
    size = (mark.get("sizes") or {}).get(name, _head_sizes(head).get(name))
    stored = _object_size_or_none(store, _legacy_key(prefix, name))
    if size is None:
        size = stored
    if size is None or stored != int(size):
        raise ElasticError("state_conflict", f"HEAD names {name} ({size} bytes) but the "
                                             f"bucket holds {stored}")
    pre, _, _ = _scan(path, int(size))
    if pre != sha:
        raise ElasticError("state_conflict", f"{name}: the bucket copy is not a prefix of "
                                             f"the local log (append-only)")
    if int(size) == 0:
        return []
    return [[_legacy_key(prefix, name), 0, int(size), sha]]


def _tail_chunks(path: Path, start: int, end: int, seg: int) -> list[tuple[int, int, str]]:
    """``[(offset, size, sha256)]`` of ``path[start:end]`` cut every ``seg`` bytes."""
    out: list[tuple[int, int, str]] = []
    if end <= start:
        return out
    with open(path, "rb") as f:
        off = start
        while off < end:
            n = min(seg, end - off)
            sha, got = _range_sha(f, off, n)
            if got != n:
                raise ElasticError("state_conflict", f"{path.name} shrank during state-push")
            out.append((off, n, sha))
            off += n
    return out


def _cas(lay: _Layout, mark: Mapping) -> None:
    if mark.get("layout") == "segmented":
        ok = (lay.mode == "segmented" and lay.seq == mark.get("seq")
              and lay.manifest_sha == mark.get("manifest_sha"))
    else:
        ok = (lay.mode == "legacy" and (lay.head or None) == (mark.get("head") or None)
              and lay.seq == mark.get("seq"))
    if not ok:
        raise ElasticError("state_conflict", "the bucket state moved since state-pull "
                                             "(another builder?)")


def _create_manifest(store, *, prefix: str, seq: int, doc: Mapping) -> str:
    """Write manifest ``seq`` once (If-None-Match) and read it back."""
    raw = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()
    key = _manifest_key(prefix, seq)
    if not store.put_bytes_if_absent(key, raw):
        raise ElasticError("state_conflict", f"first_seen manifest {seq} already exists "
                                             f"(another builder pushed first)")
    if _get_or_none(store, key) != raw:
        raise ElasticError("state_conflict", f"first_seen manifest {seq} read back different "
                                             f"bytes (a racing builder?)")
    return hashlib.sha256(raw).hexdigest()


def state_push(store, *, prefix: str, log_dir: Path, pool_d: Path | None) -> dict:
    """Upload the grown first-seen log and the new snapshot's metadata.json.

    Append-only: the local log must start with exactly the newest manifest's
    bytes (the prefix ``state-pull`` verified, re-checked by size and first /
    last 64 KiB; else re-hashed segment by segment). Only the bytes past it go
    up, as new content-addressed segments of <= ``MULTIPART_CHUNK_BYTES`` (one
    PUT each, sha256 and stored size checked; a segment already in the bucket
    is reused). Then manifest seq+1 is created once (If-None-Match: a racing
    builder is refused) and read back; it is the only commit point, so a push
    that dies earlier leaves the previous manifest and orphan segments that
    the retry reuses. Nothing new: no manifest is written. The first push on
    a legacy HEAD.json is the migration (:func:`_legacy_base`)."""
    mark_path = log_dir / PULLED_MARK
    if not mark_path.is_file():
        raise ElasticError("state_conflict", "state-pull never ran on this builder")
    mark = _read_mark(mark_path)
    lay = _layout(store, prefix, hint=mark.get("seq"))
    _cas(lay, mark)
    seg = _seg_bytes()
    files: dict = {}
    new: list[tuple[str, str, int, int, str]] = []
    uploaded, skipped = [], []
    for name in RESTORE_ORDER:
        path = log_dir / name
        if lay.mode == "segmented":
            base = _segs_of(lay, name)
            held = _verify_local(path, base, _trusted_segments(
                path, base, (mark.get("verified") or {}).get(name)))
            if held != len(base):
                raise ElasticError("state_conflict", f"{name}: the local log is shorter than "
                                                     f"the bucket copy (append-only)")
        else:
            base = _legacy_base(store, prefix=prefix, name=name, lay=lay, mark=mark, path=path)
        start = sum(int(s[2]) for s in base)
        end = path.stat().st_size if path.is_file() else 0
        if end < start:
            raise ElasticError("state_conflict", f"{name}: the local log is shorter than the "
                                                 f"bucket copy (append-only)")
        segs = list(base)
        for off, n, sha in _tail_chunks(path, start, end, seg):
            key = _seg_key(prefix, name, off, sha)
            segs.append([key, off, n, sha])
            new.append((name, key, off, n, sha))
        (uploaded if end > start else skipped).append(name)
        files[name] = {"size": end, "chain": _chain(segs), "segments": segs}
    sent = reused = nbytes = 0
    for name, key, off, n, sha in new:
        if _object_size_or_none(store, key) == n:       # an orphan of a failed push
            reused += 1
            continue
        got = store.put_file_sha(key, log_dir / name, offset=off, length=n)
        if got["sha256"] != sha or int(got["size"]) != n:
            raise ElasticError("state_conflict", f"{name} changed during state-push "
                                                 f"(segment at {off}: scanned {n} bytes, "
                                                 f"uploaded {got['size']})")
        stored = _object_size_or_none(store, key)
        if stored != n:
            raise ElasticError("state_conflict", f"{key}: the bucket holds {stored} bytes "
                                                 f"after uploading {n}")
        sent += 1
        nbytes += n
    out = {"layout": "segmented", "migrated": lay.mode == "legacy",
           "uploaded": [n for n in FIRST_SEEN_FILES if n in uploaded],
           "skipped": [n for n in FIRST_SEEN_FILES if n in skipped],
           "segments_uploaded": sent, "segments_reused": reused, "bytes_uploaded": nbytes,
           "sizes": {n: files[n]["size"] for n in FIRST_SEEN_FILES}}
    if pool_d is not None:
        meta = json.loads((pool_d / "metadata.json").read_text(encoding="utf-8"))
        snap = str(meta["snapshot"])
        store.put_bytes(_state_key(prefix, "prior", snap, "metadata.json"),
                        (pool_d / "metadata.json").read_bytes())
        out["prior"] = snap
    seq, msha = lay.seq, lay.manifest_sha
    if new or lay.mode == "legacy":
        seq = (lay.seq or 0) + 1
        doc = {"schema": MANIFEST_SCHEMA, "seq": seq, "prev_seq": lay.seq,
               "prev_sha256": lay.manifest_sha, "legacy_head_sha256": lay.head_sha,
               "created_ts": int(time.time()), "files": files}
        msha = _create_manifest(store, prefix=prefix, seq=seq, doc=doc)
        from ..shared.hippius import StorageError

        with contextlib.suppress(StorageError):         # hints / pruning: best effort
            store.put_bytes(_latest_key(prefix), str(seq).encode())
            old = seq - MANIFEST_KEEP
            if old > 1:                                 # manifest 1 is never pruned
                store.delete(_manifest_key(prefix, old))
    out["manifest"] = seq
    verified = {n: _verified(log_dir / n, files[n]["segments"]) for n in FIRST_SEEN_FILES}
    _write_mark(mark_path, {"layout": "segmented", "seq": seq, "manifest_sha": msha,
                            "head_sha": lay.head_sha, "verified": verified,
                            "full_verify_ts": mark.get("full_verify_ts")
                            if mark.get("layout") == "segmented" else None})
    return out


def state_materialise(store, *, prefix: str, log_dir: Path) -> dict:
    """ROLLBACK to a release without segments: rewrite the single legacy
    objects and HEAD.json from the local log, after checking it against the
    newest manifest byte for byte (one full local pass). First a ``retired``
    copy of that manifest is committed, so a crash part-way leaves the legacy
    layout in charge (re-run to finish) and never a half-overwritten segment 0
    under a live manifest. Uploads the whole log once (multipart)."""
    mark_path = log_dir / PULLED_MARK
    mark = _read_mark(mark_path) if mark_path.is_file() else {}
    lay = _layout(store, prefix, hint=mark.get("seq"))
    doc = lay.manifest
    resume = (doc is not None and bool(doc.get("retired"))
              and doc.get("legacy_head_sha256") == lay.head_sha)
    if lay.mode != "segmented" and not resume:
        raise ElasticError("usage", "state-materialise: the bucket is not in the segmented "
                                    "layout (nothing to materialise)")
    if not resume:
        _cas(lay, mark)
    shas: dict[str, str] = {}
    sizes: dict[str, int] = {}
    for name in FIRST_SEEN_FILES:
        path = log_dir / name
        segs = doc["files"][name]["segments"]
        h = hashlib.sha256()
        if segs and not path.is_file():
            raise ElasticError("state_conflict", f"local {name} is missing")
        with open(path, "rb") if path.is_file() else contextlib.nullcontext(io.BytesIO()) as f:
            for i, (_key, off, n, sha) in enumerate(segs):
                f.seek(off)
                seg_h = hashlib.sha256()
                left = n
                while left > 0:
                    chunk = f.read(min(_SCAN_CHUNK, left))
                    if not chunk:
                        break
                    seg_h.update(chunk)
                    h.update(chunk)
                    left -= len(chunk)
                if left or seg_h.hexdigest() != sha:
                    raise ElasticError("state_conflict", f"local {name} does not hold "
                                                         f"segment {i} of the manifest")
        shas[name], sizes[name] = h.hexdigest(), int(doc["files"][name]["size"])
    if not resume:
        seq = int(lay.seq) + 1
        _create_manifest(store, prefix=prefix, seq=seq, doc={
            **doc, "seq": seq, "prev_seq": lay.seq, "prev_sha256": lay.manifest_sha,
            "retired": True, "created_ts": int(time.time())})
    for name in FIRST_SEEN_FILES:
        key = _legacy_key(prefix, name)
        if sizes[name]:
            got = store.put_file_sha(key, log_dir / name, offset=0, length=sizes[name])
            if got["sha256"] != shas[name] or int(got["size"]) != sizes[name]:
                raise ElasticError("state_conflict", f"{name} changed during materialise")
        else:
            store.put_bytes(key, b"")
        if _object_size_or_none(store, key) != sizes[name]:
            raise ElasticError("state_conflict", f"{key}: wrong size after materialise")
    head = {**shas, "sizes": sizes}
    store.put_bytes(_head_key(prefix), json.dumps(head, sort_keys=True).encode())
    # the /2 mark older releases read (their state-pull rewrites it anyway)
    mark_path.write_text(json.dumps({"schema": PULLED_SCHEMA, "head": head, "sizes": sizes},
                                    sort_keys=True), encoding="utf-8")
    return {"materialised": list(FIRST_SEEN_FILES), "head": head, "resumed": resume}


MIRROR_SYNC_WORKERS = 16


def mirror_sync(client, *, bucket: str, forge_dir: Path,
                workers: int = MIRROR_SYNC_WORKERS) -> dict:
    """Delta-pull the forge mirror, never touching ``first_seen/`` (our own
    append-only log lives there). Download when missing or the size differs.

    Downloads run on ``workers`` threads: the forge is ~650k small objects and
    a serial pull (~2.5 obj/s) takes ~3 days on a fresh builder, so the
    2026-12-19 first build hit the unit's 3 h TimeoutStartSec. Any download
    error still fails the step."""
    from concurrent.futures import ThreadPoolExecutor

    todo: list[tuple[str, Path]] = []
    n_keep = 0
    pager = client.get_paginator("list_objects_v2")
    for page in pager.paginate(Bucket=bucket):
        for obj in page.get("Contents") or []:
            key = str(obj["Key"])
            parts = [p for p in key.split("/") if p]
            if not parts or parts[0] == "first_seen" or any(p in (".", "..") for p in parts):
                continue
            dest = forge_dir.joinpath(*parts)
            if dest.is_file() and dest.stat().st_size == int(obj.get("Size", -1)):
                n_keep += 1
                continue
            todo.append((key, dest))

    def _get(item: tuple[str, Path]) -> None:
        key, dest = item
        dest.parent.mkdir(parents=True, exist_ok=True)
        client.download_file(bucket, key, str(dest))

    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        for _ in ex.map(_get, todo):
            pass
    return {"downloaded": len(todo), "unchanged": n_keep}


def _pool_d_store(chain_toml: Path):
    from ..pool.pool_d_publish import open_pool_store

    store = open_pool_store(chain_toml)
    return store, store.prefix


def _forge_client():
    from ..shared.hippius import S3Config, _s3_client

    endpoint = os.environ.get("TSFORGE_S3_ENDPOINT", "")
    bucket = os.environ.get("TSFORGE_BUCKET", "")
    if not endpoint or not bucket:
        raise ElasticError("usage", "TSFORGE_S3_ENDPOINT / TSFORGE_BUCKET not set in the "
                                    "builder env file")
    cfg = S3Config(endpoint=endpoint, region="decentralized", bucket=bucket,
                   access_key_env="TSFORGE_S3_ACCESS_KEY",
                   secret_key_env="TSFORGE_S3_SECRET_KEY")
    return _s3_client(cfg), bucket


def select_lane_a_snapshot(index: Sequence):
    """The newest REAL lane A index entry: smoke-test sentinels
    (``effective_block >= POOL_SENTINEL_MIN_BLOCK``, e.g. the 999999999999
    workflow_dispatch default of publish-pool.yml) are never a validator's
    pool, so W6b must never replay one (2026-11-25: the 2026-09-29 sentinel
    was picked and the replay refused with 4586 mismatching files)."""
    from ..shared.hippius import POOL_SENTINEL_MIN_BLOCK

    real = [s for s in index if int(s.effective_block) < POOL_SENTINEL_MIN_BLOCK]
    if not real:
        raise ElasticError("usage", "lane A pool index has no real (non-sentinel) snapshot")
    return max(real, key=lambda s: s.effective_block)


def lane_a_pool(chain_toml: Path, out: Path) -> dict:
    """Fetch the newest real lane A pool snapshot (sha-checked against the
    index) for W6b. Besides the unpacked ``out`` it keeps the verified tar
    (``<out>.tar``) and the index entry it resolved (``<out>.ref.json``), which
    ``pool_d_build``'s default snapshot mode re-verifies before it takes the
    selection from the snapshot."""
    from ..shared.config import load_chain_config
    from ..shared.hippius import (
        StorageError,
        pool_s3_store,
        read_pool_index,
        tar_cid_digest,
        unpack_tar_to_dir,
    )

    cfg = load_chain_config(chain_toml)
    store = pool_s3_store(cfg.storage)
    index = read_pool_index(store)
    if not index:
        raise ElasticError("usage", "lane A pool index is empty")
    meta = select_lane_a_snapshot(index)
    data = store.get_bytes(meta.key)
    got = tar_cid_digest(data)
    if got != meta.sha256:
        raise StorageError(f"pool_snapshot_digest_mismatch: {got} != {meta.sha256}")
    unpack_tar_to_dir(data, out)
    out = Path(out)
    tar = out.with_name(out.name + ".tar")
    tar.write_bytes(data)
    ref = {"effective_block": int(meta.effective_block), "sha256": meta.sha256,
           "key": meta.key, "tar": tar.name}
    out.with_name(out.name + ".ref.json").write_text(
        json.dumps(ref, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"effective_block": meta.effective_block, "sha256": meta.sha256, "out": str(out)}


def env_template(path: Path) -> dict:
    """Create the builder env file with key NAMES only (mode 600); never overwrite."""
    if path.exists():
        mode = path.stat().st_mode & 0o777
        if mode != 0o600:
            raise ElasticError("usage", f"{path} has mode {mode:o}; it must be 600")
        return {"path": str(path), "created": False}
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write("# lane D pool_d builder credentials (owner fills; mode 600; never commit)\n")
        for name in BUILDER_ENV_NAMES:
            f.write(f"{name}=\n")
    return {"path": str(path), "created": True, "names": list(BUILDER_ENV_NAMES)}


def check_env_file(path: Path) -> None:
    if not path.is_file():
        raise ElasticError("usage", f"{path} missing; run `cascade-laned elastic env-template` "
                                    f"and fill it")
    mode = path.stat().st_mode & 0o777
    if mode != 0o600:
        raise ElasticError("usage", f"{path} has mode {mode:o}; it must be 600")


# ── CLI ────────────────────────────────────────────────────────────────────


def _emit(doc) -> None:
    print(json.dumps(doc, indent=2, sort_keys=True, default=str))


def _cmd(args) -> int:
    try:
        return _dispatch(args)
    except ElasticError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT[e.code]


def _dispatch(args) -> int:
    act = args.action
    if act == "state-pull":
        store, prefix = _pool_d_store(args.chain_toml)
        _emit(state_pull(store, prefix=prefix, log_dir=args.forge_dir / "first_seen",
                         prior_root=args.prior_root))
        return 0
    if act == "state-push":
        store, prefix = _pool_d_store(args.chain_toml)
        _emit(state_push(store, prefix=prefix, log_dir=args.forge_dir / "first_seen",
                         pool_d=args.pool_d))
        return 0
    if act == "state-materialise":
        store, prefix = _pool_d_store(args.chain_toml)
        _emit(state_materialise(store, prefix=prefix, log_dir=args.forge_dir / "first_seen"))
        return 0
    if act == "mirror-sync":
        client, bucket = _forge_client()
        _emit(mirror_sync(client, bucket=bucket, forge_dir=args.forge_dir))
        return 0
    if act == "lane-a-pool":
        _emit(lane_a_pool(args.chain_toml, args.out))
        return 0
    if act == "env-template":
        _emit(env_template(args.path))
        return 0
    cfg = load_config(args.config)
    role = args.role
    dry = bool(getattr(args, "dry_run", False)) or act == "quote"
    if role == BUILDER:
        if act in ("up", "cycle", "bootstrap") and not dry:
            check_env_file(Path(cfg.builder.env_file))
        if cfg.builder.provider == STANDING_BUILDER_PROVIDER:
            if act not in ("bootstrap", "run"):
                raise ElasticError("usage", f"{act}: the lium pool_d builder is a standing "
                                            "pod; renting and deleting it is an operator "
                                            "action (only bootstrap / run here)")
            inst = standing_builder(cfg)
            steps = (builder_bootstrap_steps(cfg, inst) if act == "bootstrap"
                     else builder_run_steps(cfg, inst, now_ts=int(time.time())))
            _emit(run_steps(steps, dry_run=dry))
            return 0
        client = ShadeformCpuOnly(cfg.builder)
        if act in ("quote", "up"):
            _emit(builder_up(cfg, client, dry_run=dry))
        elif act == "cycle":
            _emit(cycle(cfg, client, dry_run=dry))
        elif act == "down":
            _emit(down(cfg, BUILDER, client, dry_run=dry))
        else:
            inst = _one_live(cfg, BUILDER)
            steps = (builder_bootstrap_steps(cfg, inst) if act == "bootstrap"
                     else builder_run_steps(cfg, inst, now_ts=int(time.time())))
            _emit(run_steps(steps, dry_run=dry))
        return 0
    lium = make_lium(cfg.eval_host)
    if act in ("quote", "up"):
        _emit(eval_up(cfg, lium, entries=int(args.entries), cohort=str(args.cohort),
                      dry_run=dry))
    elif act == "down":
        _emit(down(cfg, EVAL_HOST, lium, cohort_done=bool(args.cohort_done), dry_run=dry))
    elif act == "bootstrap":
        state = load_state(cfg, EVAL_HOST)
        steps = [s for i in state["instances"] if not i.get("closed")
                 for s in eval_bootstrap_steps(cfg, i, release_dir=cfg.builder.release_dir)]
        _emit(run_steps(steps, dry_run=dry))
    elif act == "run":
        plan = eval_shard_plan(cfg, block_hash=args.block_hash, entry_ids=args.entry_id or [],
                               king=args.king, house=args.house)
        if args.out and not dry:
            args.out.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n",
                                encoding="utf-8")
        _emit(plan)
    else:
        raise ElasticError("usage", f"{act} is a builder action")
    return 0


def _one_live(cfg: ElasticConfig, role: str) -> dict:
    live = [i for i in load_state(cfg, role)["instances"] if not i.get("closed")]
    if not live:
        raise ElasticError("usage", f"no {role} is up; run up first")
    return live[0]


def add_parser(subparsers) -> argparse.ArgumentParser:
    """Register ``elastic`` on the ``cascade-laned`` parser."""
    p = subparsers.add_parser("elastic", help="elastic lane D hosts (pool_d builder on "
                                              "Shadeform CPU; eval hosts on Lium)")
    acts = p.add_subparsers(dest="action", required=True)
    for name, hlp in (("quote", "print the chosen type and price; rents nothing"),
                      ("up", "rent (spend-capped; deleted on any failure)"),
                      ("bootstrap", "idempotent host setup"),
                      ("run", "builder: build + publish; eval host: write the shard plan"),
                      ("down", "delete and verify"),
                      ("cycle", "builder: up, bootstrap, run, down (the 3-hourly timer)")):
        a = acts.add_parser(name, help=hlp)
        a.add_argument("--role", choices=ROLES, required=True)
        a.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        a.add_argument("--dry-run", action="store_true")
        if name in ("quote", "up"):
            a.add_argument("--entries", type=int, default=0,
                           help="eval host: entries needing scoring this settlement")
            a.add_argument("--cohort", default="",
                           help="eval host: the settlement boundary / cohort id")
        if name == "down":
            a.add_argument("--cohort-done", action="store_true",
                           help="eval host: the settlement's scoring has decided")
        if name == "run":
            a.add_argument("--block-hash", default="")
            a.add_argument("--entry-id", action="append")
            a.add_argument("--king", default="")
            a.add_argument("--house", default=None)
            a.add_argument("--out", type=Path, default=None)
    a = acts.add_parser("state-pull", help="(on the builder) restore first_seen + priors")
    a.add_argument("--chain-toml", type=Path, required=True)
    a.add_argument("--forge-dir", type=Path, required=True)
    a.add_argument("--prior-root", type=Path, required=True)
    a = acts.add_parser("state-push", help="(on the builder) append-only upload of the new "
                                           "first_seen segments + one manifest")
    a.add_argument("--chain-toml", type=Path, required=True)
    a.add_argument("--forge-dir", type=Path, required=True)
    a.add_argument("--pool-d", type=Path, default=None)
    a = acts.add_parser("state-materialise",
                        help="(on the builder, ROLLBACK only) rewrite the single first_seen "
                             "objects + HEAD.json from the local log for an older release")
    a.add_argument("--chain-toml", type=Path, required=True)
    a.add_argument("--forge-dir", type=Path, required=True)
    a = acts.add_parser("mirror-sync", help="(on the builder) forge delta pull, no first_seen/")
    a.add_argument("--chain-toml", type=Path, required=True)
    a.add_argument("--forge-dir", type=Path, required=True)
    a = acts.add_parser("lane-a-pool", help="(on the builder) fetch the newest lane A pool")
    a.add_argument("--chain-toml", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a = acts.add_parser("env-template", help="create the builder env file (names, mode 600)")
    a.add_argument("--path", type=Path, required=True)
    p.set_defaults(func=_cmd)
    return p


__all__ = [
    "EXIT", "ROLES", "BuilderConfig", "Clock", "CpuOffer", "ElasticConfig", "ElasticError",
    "EvalCandidate", "EvalConfig", "GpuOffer", "ShadeformCpuOnly", "SpendLedger",
    "add_parser", "assign_shards", "builder_run_script", "builder_up", "check_spend",
    "cycle", "down", "eval_shard_plan", "eval_up", "hosts_needed", "lium_gpu_offers",
    "load_config", "merge_shard_scores", "mirror_sync", "qualified_candidates",
    "qualified_gpu_models", "shadeform_cpu_offers", "standing_builder",
    "state_materialise", "state_pull", "state_push",
]
