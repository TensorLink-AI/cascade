"""Lane B v2 Track A: the per-settlement judge dispatcher (box side).

Once per lane B settlement boundary, on its own thread (never the
poll / weight thread), :meth:`Dispatcher.run_boundary`:

1. reads the REVEALED entries of the private arch intake (its queue file)
   and fetches each from the private vault into the box cache, streamed to
   disk and re-hashed (never a whole weights file in memory);
2. fetches the CURRENT lane D king (``lane_d_state.json``) from the lane D
   vault the same way (the judge pod's wall reference and, while the arch
   slot is vacant, the bar), and the sitting arch king when one sits. With a
   pinned reference (owner 2026-12-21, ``[lane_b_arch.reference]``) it
   fetches the reference instead (:func:`fetch_reference`: a key in the lane
   D vault or a Hub repo at a pinned revision, every file sha256-checked)
   and never reads the lane D king;
3. asks the lane D eval host for the windows (:mod:`.host_windows`): every
   candidate job's lane B live candidates as STUBS only (``stubs_only``: the
   draw keys, no histories or targets) from the latest pinned ``pool_d``
   snapshot, and the public half: with ``[lane_b_arch] public_suites`` the
   benchmark suites' rotating draw (:mod:`.bench_public`, owner 2026-12-23),
   else lane D's public draw read from the host's mirror; with ``public_source
   = "lane_d_cut"`` (owner 2026-12-29 ~07:45) every window lane D keeps and
   scores at the boundary block hash, read LAZILY from the reply's npz
   (:func:`lazy_public_windows`). The box never loads a snapshot (W-OFFBOX);
4. plans the jobs (:func:`.service.plan_jobs`: eval delay, one open job per
   hotkey / coldkey, floors, the arch king's defence) from the stubs and runs
   them IN PARALLEL (``max_parallel_pods`` at once), each on its OWN
   on-demand Lium judge pod (:func:`.service.run_job`) rented from the pinned
   image only when an entry is due, ALWAYS terminated after its job. Each job
   fetches its OWN drawn windows from the eval host right before it runs
   (:meth:`Dispatcher.fetch_job_windows`, under the box lock) and drops them
   when it ends, so box memory holds one job's windows (~46 KB a window, up
   to ``live_windows`` a job), never every waiting entry's (2026-12-28, after
   #1147 raised ``live_windows`` to 2000; the box is 7.9 GB). Owner 2026-12-23:
   at 9785700 three jobs ran one after another; only the first finished
   before the fold, the other two folded stale and had to be re-judged.
   Parallel jobs finish together, so the fold sees every verdict.

Disguise retro (owner 2026-12-28 ~23:40, :meth:`Dispatcher.disguise_retro`,
:mod:`.disguise`): after a boundary's jobs (or with none), ``enforce`` runs the
one-time crown-chain replay on ONE judge pod until it is complete and records
it ``decided`` (the next fold restores the survivor); ``shadow`` runs it at the first
shadow settlement (then every ``disguise_retro_shadow_every`` when > 0) and
only writes / logs it. It is
not a challenger job and is exempt from ``judging_paused``
(:meth:`Dispatcher.retro_while_paused`).

Verdicts land in the job ledger inside lane B's state file; the validator
folds them at the next settlement commit (``LaneBMixin._laneb_arch_fold``).

Blame: anything on our side (rental, ssh, the eval host, the vault) is
infra: retried up to ``max_attempts`` (``run_job``), never charged. A job is
run on a SHADOW copy of its ledger record and merged back under the
validator's lane B lock at every transition (``persist``), so the poll
thread's serialisation and fold never race a running job; a merge never
overwrites a job the fold already marked ``folded`` (never pay twice).

Pods: Lium only, the operator's account, the SKU ladder
(:data:`SKU_LADDER`, ``pod_sku`` first) with a VRAM floor and a price cap,
the balance checked before every rent, a Lium TTL as the backstop, and
:func:`.service.terminate_leftovers` at startup (no orphan pods).

Parallel jobs: an executor is CLAIMED under the provider's lock before its
launch (one launch at a time) and released when its pod is terminated, so two
sibling rents never pick the same executor; every ledger merge holds the lane
B lock; the box-heavy steps (request build, pull + score) hold one box lock,
one job at a time; after every job of the boundary has returned (or raised)
any pod still recorded alive is terminated (:meth:`Dispatcher._sweep_pods`).
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import inspect
import json
import logging
import os
import shlex
import shutil
import subprocess
import threading
import time
import tomllib
from collections.abc import Callable, Collection, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from dataclasses import replace as dc_replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .config import aug_from_other_suites, public_keep
from .events import emit
from .pod import PodHandle, PodInfraError
from .windows import live_rules_needed, live_rules_record

log = logging.getLogger("cascade.laneb_arch.dispatch")

# Every single-GPU, >= 44 GB, non-Blackwell type Lium lists (torch 2.4.1+cu124
# kernels: sm_80 A100, sm_86 A6000/A40, sm_89 L40S/L40/RTX6000 Ada, sm_90 H100).
# 2026-12-23: the four-type ladder left ~1 rentable host (L40/L40S had no
# 1-GPU rows, most A6000/A100 hosts are under the RAM floor). Lane B scores an
# entry and its bar on the SAME pod (live/public LCBs and the wall ratio), so
# the type never biases a verdict. Rentals go cheapest $/h first.
SKU_LADDER = ("L40S", "L40", "RTX6000", "A6000", "A40", "A100", "H100")
MIN_VRAM_GB = 44.0          # the entry's gpu_mem_cap_mb (40 GB) + the parent's headroom
# Lium lists the RTX PRO 6000 (Blackwell, sm_120: no torch 2.4.1 kernels) under
# "RTX6000" too (84-96 GB); the Ada card is 48 GB. Anything above this for that
# type is never rented (the handshake would refuse it anyway, after a paid boot).
RTX6000_ADA_MAX_VRAM_GB = 50.0
# no fitting offer: Lium capacity swings 0 <-> a few within minutes, so the
# rent re-lists for up to OFFER_WAIT_S before it burns an attempt
OFFER_WAIT_S = 900.0
OFFER_POLL_S = 60.0
# final audit of #1163 (MED-2): how long a mismatching executor / NAT IP is
# excluded from lane B rentals (with laneb_quarantine_on_mismatch on)
QUARANTINE_S = 24 * 3600.0
QUARANTINE_FILE = "laneb_quarantine.json"
# a launch that loses the race for its executor (another renter took it between
# the listing and `lium up`) moves to the next fitting offer, up to this many
LAUNCH_CANDIDATES = 4
# Lium gives a pod a cgroup below the host's listed RAM (2026-12-22 dry run: a
# 34 GB-listed A100 gave memory.max 26.0 GiB, ~76%, and every cheap A100 was
# refused at the handshake). The rent filter scales the pod floor by this, so
# a host that passes it also passes the handshake's host_memory check.
LIUM_POD_RAM_FRACTION = 0.75
HOST_LOCK_NAME = ".lane_d_eval.lock"   # the lane D eval host's request lock (shared)
# re-audit N6: the lane B reference forecasts go to the lane D eval host in
# chunks of this many windows, the shared request lock released between them
REFERENCE_CHUNK = 1000
REFERENCE_LOCK_POLL_S = 15
# re-audit 2/3 (M3, M-c): a lane B call may wait out a whole lane D step for
# the lock: lane D's retro step budget (disguise_retro_step_seconds;
# HostWindows.lane_d_step_s, set from the lane D config every boundary) plus a
# normal lane D step allowance of the same size, one lane D call's worst case
# (eval_timeout 3600) and a margin. Lane D yields the lock between its retro
# chunk calls (lane_d_inputs.RETRO_YIELD_S > the 15 s poll), so lane B gets a
# chunk in between and usually waits far less
LANE_D_CALL_MAX_S = 3600
LANE_D_WAIT_MARGIN_S = 600


def lane_d_wait_s(step_s: float) -> float:
    return 2.0 * float(step_s) + LANE_D_CALL_MAX_S + LANE_D_WAIT_MARGIN_S


def _priority_poll(lock: str, argv: Sequence[str]) -> str:
    """``argv`` under the shared eval-host lock with lane D's PRIORITY: a
    non-blocking poll (``flock -n``, exit 75 = busy) every
    :data:`REFERENCE_LOCK_POLL_S`, so a waiting lane D call always goes first."""
    run = " ".join(shlex.quote(a) for a in ["flock", "-n", "-E", "75", lock, *argv])
    return (f"while :; do {run}; rc=$?; [ $rc -ne 75 ] && break; "
            f"sleep {REFERENCE_LOCK_POLL_S}; done; exit $rc")


class _Chunks(Sequence):
    """Per-window arrays over several chunks' (lazy) sequences, in order.
    Lazy itself (2026-12-30, the box OOM at the retro's scoring): ``take``
    and the scorers' shape check never materialise it (:class:`.stats.LazyPick`)."""

    lazy_rows = True

    def __init__(self, parts) -> None:
        self._parts = list(parts)
        self._at = []
        for k, part in enumerate(self._parts):
            self._at += [(k, j) for j in range(len(part))]

    def __len__(self) -> int:
        return len(self._at)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        k, j = self._at[int(i)]
        return self._parts[k][j]

    def shapes(self) -> list[tuple[int, ...]]:
        out: list = []
        for part in self._parts:
            out += (list(part.shapes()) if hasattr(part, "shapes")
                    else [tuple(np.shape(a)) for a in part])
        return out

    def take(self, idx):
        from .stats import LazyPick

        return LazyPick(self, idx)


# owner review 2026-12-29: the artifact refusals that mean a past king CANNOT
# RUN (a retro crash: its crown fails); any other refusal is a rule that may
# have changed since its crown (retried and alerted, never a failed crown)
RETRO_CANNOT_RUN = frozenset({"missing_file", "files_mismatch", "weights_malformed",
                              "weights_dtype", "config_malformed", "entry_malformed",
                              "no_build_model", "unknown_format"})
REMOTE_KILL_GRACE_S = 30
STATE_FILE = "laneb_arch_dispatch.json"
MAX_BOUNDARY_FAILURES = 3
RETRY_SECONDS = 300


class DispatchError(RuntimeError):
    """Our side could not prepare a settlement (eval host, vault, chain)."""


# ── configuration ───────────────────────────────────────────────────────────


@dataclass(frozen=True)
class DispatchConfig:
    """Where the dispatcher reads and runs. The eval host / pool / public
    fields are the lane D inputs file's (``--lane-d-inputs``), so lane B
    judges from exactly the host and pins lane D uses."""

    eval_hosts: Path
    eval_host_name: str
    eval_cache_dir: str
    eval_pool_root: str
    pool_pins: Path
    public_indexes: dict
    work_dir: Path
    intake_state_dir: Path
    eval_public_cache_dir: str = ""
    eval_public_cache_budget_bytes: int = 0
    host_timeout_s: float = 3600.0
    sku_ladder: tuple = SKU_LADDER
    min_vram_gb: float = MIN_VRAM_GB
    # host RAM floor: the pod handshake refuses a pod whose memory limit is
    # below ``host_mem_cap_mb`` + ``POD_MEM_HEADROOM_MB`` (2026-12-13 dry run:
    # a 31 GB A6000 host was rented, then refused — never rent one)
    min_host_ram_mb: int = 24_000 + 8192
    max_price_per_hour: float = 2.0
    min_balance_usd: float = 5.0
    ready_timeout_s: float = 1500.0
    ttl_hours: float = 3.0
    ssh_pubkey_path: Path = Path("/root/.ssh/id_ed25519.pub")


def load_dispatch_config(lane_d_inputs: str | Path, *, state_dir: str | Path,
                         intake_state_dir: str | Path | None = None,
                         overrides: Mapping | None = None) -> DispatchConfig:
    raw = tomllib.loads(Path(lane_d_inputs).read_text(encoding="utf-8"))
    need = ("eval_hosts", "eval_cache_dir", "eval_pool_root", "pool_pins")
    missing = [k for k in need if not raw.get(k)]
    if missing:
        raise DispatchError(f"{lane_d_inputs}: lane B dispatch needs {missing}")
    sd = Path(state_dir)
    kw = dict(eval_hosts=Path(raw["eval_hosts"]),
              eval_host_name=str(raw.get("eval_host_name") or ""),
              eval_cache_dir=str(raw["eval_cache_dir"]),
              eval_pool_root=str(raw["eval_pool_root"]),
              pool_pins=Path(raw["pool_pins"]),
              public_indexes={str(k): str(v) for k, v in (raw.get("public_indexes") or {}).items()},
              eval_public_cache_dir=str(raw.get("eval_public_cache_dir") or ""),
              eval_public_cache_budget_bytes=int(raw.get("eval_public_cache_budget_bytes") or 0),
              host_timeout_s=float(raw.get("eval_timeout_seconds") or 3600.0),
              work_dir=sd / "laneb_arch_work",
              intake_state_dir=Path(intake_state_dir) if intake_state_dir
              else Path("/root/cascade-state/laneb-arch-intake"))
    kw.update(dict(overrides or {}))
    return DispatchConfig(**kw)


def latest_pin(pins_path: Path, boundary: int) -> dict:
    """The newest pinned ``pool_d`` snapshot in force at ``boundary``."""
    doc = json.loads(Path(pins_path).read_text(encoding="utf-8"))
    pins = [p for p in doc.get("pins") or []
            if int(p.get("from_block") or 0) <= int(boundary) and p.get("snapshot")]
    if not pins:
        raise DispatchError(f"{pins_path}: no pool_d pin in force at {boundary}")
    return max(pins, key=lambda p: (int(p["from_block"]), str(p["snapshot"])))


# ── Lium judge pods ─────────────────────────────────────────────────────────


class LiumJudgeProvider:
    """:class:`.pod.PodProvider` over the operator's Lium account
    (:class:`cascade.provision.core.LiumProvider`). One single-GPU pod per
    job; the ladder is tried cheapest-first among offers that fit."""

    def __init__(self, cfg: DispatchConfig, *, provider=None,
                 balance: Callable[[], float | None] | None = None,
                 sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.cfg = cfg
        self._sleep = sleep
        self._clock = clock
        if provider is None:
            from ..provision.core import LiumProvider

            provider = LiumProvider(max_price_per_hour=cfg.max_price_per_hour)
        self.provider = provider
        if balance is None:
            def balance():
                from ..trainer.operator_health import lium_balance

                return lium_balance()
        self._balance = balance
        # executors whose pod never readied or failed the handshake: never
        # re-rented by this process (2026-12-22 dry run: the retry re-picked
        # the same cheap host that had just been refused)
        self._bad: set[str] = set()
        self._bad_hosts: set[str] = set()      # re-audit N2: quarantined addresses
        self._executor_of: dict[str, str] = {}
        # executors held by an in-flight launch or a live pod of THIS process
        # (parallel jobs of one boundary): never offered to a sibling rent.
        # Taken under ``_lock`` right before the launch, released when the pod
        # is terminated or the launch is lost.
        self._claimed: set[str] = set()
        # one listing pick + ``lium up`` at a time (the claim and the launch
        # are one step; the provider's template / launch records are shared)
        self._lock = threading.Lock()

    def mark_bad(self, pod_id: str) -> None:
        with self._lock:
            ex = self._executor_of.get(str(pod_id))
            if ex:
                self._bad.add(ex)
        if ex:
            log.warning("lane B arch: executor %s (pod %s) excluded from rentals", ex, pod_id)

    def quarantine(self, pod, why: str) -> None:
        """Final audit of #1163 (MED-2/3), called only with
        ``laneb_quarantine_on_mismatch`` on (:func:`.service.quarantine`): the
        pod's executor id and NAT IP are excluded from LANE B rentals for
        :data:`QUARANTINE_S` (24 h), in this process and in lane B's own file
        beside the work dir (a restart keeps it). Never the shared Lium
        records and never the executor's GPU / site identity: other lanes and
        other executors on that site are untouched."""
        host = str(getattr(pod, "host", "") or "")
        with self._lock:
            ex = self._executor_of.get(str(pod.pod_id))
            if ex:
                self._bad.add(ex)
            if host:
                self._bad_hosts.add(host)
        _quarantine_store(Path(self.cfg.work_dir), ex, host, why)
        log.error("laneb_pod_quarantined pod=%s executor=%s host=%s (24 h, lane B only): %s",
                  pod.pod_id, ex, host, str(why)[:200])

    def claimed(self) -> set[str]:
        with self._lock:
            return set(self._claimed)

    def _fits(self, e: Mapping, sku: str = "") -> bool:
        from ..provision.core import executor_price_per_hour

        try:
            vram = float(e.get("vram_gb") or 0)
            ram = e.get("ram_gb")
            ram_mb = None if ram is None else float(ram) * 1024.0
        except (TypeError, ValueError):
            return False
        if "blackwell" in str(e.get("gpu_type") or e.get("machine_name") or "").lower():
            return False
        if sku == "RTX6000" and vram > RTX6000_ADA_MAX_VRAM_GB:
            return False
        if ram_mb is not None and \
                ram_mb * LIUM_POD_RAM_FRACTION < float(self.cfg.min_host_ram_mb):
            return False
        price = executor_price_per_hour(e)
        return vram >= self.cfg.min_vram_gb and price is not None \
            and price <= self.cfg.max_price_per_hour

    def _fitting(self, ladder: list[str]) -> tuple[list[tuple[str, dict]],
                                                   list[tuple[str, dict]]]:
        """``(every listed offer, the fitting not-excluded ones)``; the fitting
        ones cheapest $/h first (ties in ladder order). The provider's own
        cross-type order is ladder order whenever no leg wall is known, which
        is always the case here."""
        from ..provision.core import executor_price_per_hour

        try:
            offers = list(self.provider.list_offers(ladder, gpus=1))
        except Exception as e:  # noqa: BLE001 — a failed listing is "nothing yet"
            log.warning("lane B arch: offer listing failed (%s: %s)", type(e).__name__, e)
            return [], []
        ids_q, hosts_q = _quarantine_load(Path(self.cfg.work_dir))
        with self._lock:
            skip = self._bad | self._claimed | ids_q
            hosts = set(self._bad_hosts) | hosts_q
        fit = [(s, e) for s, e in offers
               if self._fits(e, s) and str(e.get("id")) not in skip
               and not ({str(e.get(k) or "") for k in ("ip", "host", "ip_address",
                                                       "executor_ip_address")} & hosts)]
        rank = {s: i for i, s in enumerate(ladder)}
        fit.sort(key=lambda se: (executor_price_per_hour(se[1]) or 0.0, rank.get(se[0], 99)))
        return offers, fit

    def _launch_first(self, fit, offers, *, image: str, label: str, pubkey: str,
                      ttl_s: float | None = None):
        """Claim + launch the first fitting offer no sibling job holds, up to
        :data:`LAUNCH_CANDIDATES` launches. ``(names, sku, lost, tried)``;
        ``names`` empty when nothing launched (``tried`` 0 = every offer was
        claimed by a sibling since the listing)."""
        from ..provision.core import LaunchSpec, ProvisionError

        lost: list[str] = []
        tried = 0
        for pick, chosen in fit:
            if tried >= LAUNCH_CANDIDATES:
                break
            want = str(chosen.get("id"))
            # launch exactly the chosen executor: every other LISTED executor of
            # the type (fitting or not) is excluded, because the launch path
            # re-lists the type in its own order and takes the first
            others = tuple(str(e.get("id")) for s, e in offers
                           if s == pick and str(e.get("id")) != want)
            spec = LaunchSpec(sku=pick, count=1, image=image, ssh_pubkey=pubkey,
                              name_prefix=label, gpus_per_pod=1, exclude_ids=others,
                              ttl_seconds=float(ttl_s) if ttl_s else self.cfg.ttl_hours * 3600.0)
            # the claim and the launch are one step under the lock: a sibling
            # rent never launches the same executor
            with self._lock:
                if want in self._claimed or want in self._bad:
                    continue
                self._claimed.add(want)
                tried += 1
                try:
                    names = list(self.provider.launch(spec) or [])
                except ProvisionError as e:
                    # lost the race for this executor (gone between listing and
                    # launch): the next fitting offer, never a burned attempt
                    self._claimed.discard(want)
                    lost.append(f"{pick}:{want[:8]}")
                    log.warning("lane B arch: launch of %s %s failed (%s); next offer",
                                pick, want[:8], e)
                    continue
                except BaseException:
                    self._claimed.discard(want)
                    raise
                if not names:
                    self._claimed.discard(want)
                    lost.append(f"{pick}:{want[:8]}")
                    continue
                self._executor_of[str(names[0])] = want
                return names, pick, lost, tried
        return [], "", lost, tried

    def rent(self, *, sku: str, image: str, label: str,
             ttl_s: float | None = None) -> PodHandle:
        """``ttl_s`` (re-audit 5): the disguise retro's own TTL (its pod's
        bound); every judge job keeps ``ttl_hours``."""
        try:
            bal = self._balance()
        except Exception:  # noqa: BLE001 — unknown is not zero; Lium refuses itself
            bal = None
        if bal is not None and float(bal) < self.cfg.min_balance_usd:
            raise PodInfraError(f"lium balance ${float(bal):.2f} < "
                                f"${self.cfg.min_balance_usd:.2f} floor")
        ladder = [sku] + [s for s in self.cfg.sku_ladder if s != sku]
        deadline = self._clock() + OFFER_WAIT_S
        pubkey = Path(self.cfg.ssh_pubkey_path).read_text().strip()
        while True:
            offers, fit = self._fitting(ladder)
            if fit:
                names, pick, lost, tried = self._launch_first(fit, offers, image=image,
                                                              label=label, pubkey=pubkey,
                                                              ttl_s=ttl_s)
                if names:
                    break
                if tried:
                    raise PodInfraError(f"every fitting offer was lost at launch "
                                        f"({', '.join(lost)})")
                # every fitting offer was claimed by a sibling job after the
                # listing: re-list (not a burned attempt)
            if self._clock() >= deadline:
                with self._lock:
                    nb, nc = len(self._bad), len(self._claimed)
                raise PodInfraError(f"no {'/'.join(ladder)} offer with >= "
                                    f"{self.cfg.min_vram_gb:g} GB at <= "
                                    f"${self.cfg.max_price_per_hour:.2f}/h after "
                                    f"{OFFER_WAIT_S:g}s ({nb} executor(s) excluded, "
                                    f"{nc} claimed by sibling jobs)")
            log.info("lane B arch: no fitting %s offer yet; re-listing in %gs",
                     "/".join(ladder), OFFER_POLL_S)
            self._sleep(OFFER_POLL_S)
        pod = names[0]
        try:
            if not self.provider.wait_ready(pod, timeout=self.cfg.ready_timeout_s):
                raise PodInfraError("pod never became ready")
            addr = self.provider.get_ip(pod)
            if addr is None:
                raise PodInfraError("pod has no address")
        except Exception:
            self.mark_bad(pod)
            self.terminate(pod)
            raise
        log.info("lane B arch: rented %s (%s) at %s:%s", pod, pick, addr.ip, addr.ssh_port)
        return PodHandle(pod_id=str(pod), host=str(addr.ip), port=int(addr.ssh_port), sku=pick)

    def terminate(self, pod_id: str) -> None:
        self.provider.terminate(pod_id)
        with self._lock:
            ex = self._executor_of.get(str(pod_id))
            if ex:
                self._claimed.discard(ex)          # free for a later rent
        log.info("lane B arch: terminated %s", pod_id)


# ── the eval host (windows) ─────────────────────────────────────────────────


# re-audit 5 (H1/M3): a live retro thread's bound before its pod job starts
# (the windows build, the reference, the rental), the margin over the box
# bound once it runs, and how long the wall waits for a cancelled thread
RETRO_HOST_BOUND_S = 6 * 3600.0       # the floor of a retro's first host phase
# reaudit 1159f M-B2: one eval-host call of the retro's host phase may wait out
# lane D's lock (HostWindows._wait: 2 x lane D's step + one lane D call + margin)
# on top of its own bound; the retro's bound is moved past each such call
RETRO_BOUND_MARGIN_S = 1800.0
RETRO_STOP_JOIN_S = 120
# audit M1: a retro pod's rent is tried this many times (each with the
# provider's own offer wait) before the kings are dealt to fewer pods
RETRO_RENT_TRIES = 2
# audit M3 / re-audit N5: a pod that has pulled waits for its siblings' pulls
# until the slowest sibling's own deadline (its run bound + the pull) plus this
# slack, then it is given the targets (else the box scores its forecasts)
RETRO_SCORE_SLACK_S = 600.0
# audit 1163: lane B jobs at once while a lane D step runs on the box
BESIDE_LANE_D_WIDTH = 2
# audit 1161 MED-1: a saved retro attempt that fails this many rescues (for a
# cause other than a proven mismatch) is rejected and a fresh attempt follows
RESCUE_MAX_FAILS = 2
# re-audit N3: the entries/ cache budget (the least recently used entries no
# open entry or king needs are removed past it; a removed one is fetched again)
ENTRIES_BUDGET_BYTES = 6 * 2 ** 30
RETRO_PULL_ALLOWANCE_S = 1800.0
RETRO_OUT_KEY = "finished_out"     # re-audit 6 (M-B3): a finished result, persisted


def _retro_infra(st, boundary, why: str, cfg) -> None:
    """One infra try of the enforce lane B retro (re-audits 2 and 3): alerted;
    past ``disguise_retro_max_attempts`` the retro completes with the STATUS
    QUO (nothing fails, nothing reopens; challengers are no longer held)."""
    from . import disguise as DR

    rec_ = DR.run_record(st)
    if rec_ is None or rec_.get("state") != DR.TESTING:
        return
    n = int(rec_.get("infra_tries") or 0) + 1
    rec_["infra_tries"] = n
    cap = int(getattr(cfg, "disguise_retro_max_attempts", 8))
    log.error("laneb_disguise_retro_stuck boundary=%s cause=%s tries=%d cap=%d", boundary,
              str(why)[:200], n, cap)
    if n >= cap:
        DR.decide(st, settlement=int(boundary), outcome={
            "survivor": str(rec_["genesis"]), "failed": [], "passed": [], "steps": []},
            status_quo=True)
        log.error("laneb_disguise_retro_stuck cause=cap: the retro completes with the "
                  "status quo")
    else:
        DR.note_try(st, settlement=int(boundary), why=str(why))


class HostWindows:
    """Runs :mod:`.host_windows` on the lane D eval host under its request
    lock and timeout, then streams the npz back (``ssh cat``)."""

    def __init__(self, cfg: DispatchConfig, *, run: Callable = subprocess.run) -> None:
        self.cfg = cfg
        self._run = run
        self.lane_d_step_s = 3600.0          # lane D's disguise_retro_step_seconds

    def _host(self):
        from ..trainer.remote import load_hosts

        hosts = load_hosts(self.cfg.eval_hosts)
        if self.cfg.eval_host_name:
            hosts = [h for h in hosts if h.name == self.cfg.eval_host_name]
        if not hosts:
            raise DispatchError(f"{self.cfg.eval_hosts}: no lane D eval host "
                                f"{self.cfg.eval_host_name!r}")
        return hosts[0]

    def _ssh(self, host, cmd: str, *, payload: bytes, timeout: float):
        from ..trainer.remote import build_ssh_argv

        proc = self._run(build_ssh_argv(host, cmd), input=payload, capture_output=True,
                         timeout=timeout, check=False)
        return proc

    def _ssh_to(self, host, cmd: str, *, fh, timeout: float):
        """``cmd`` on the host with its stdout written straight into ``fh``."""
        from ..trainer.remote import build_ssh_argv

        return self._run(build_ssh_argv(host, cmd), input=b"", stdout=fh,
                         stderr=subprocess.PIPE, timeout=timeout, check=False)

    def windows(self, request: Mapping) -> tuple[dict, Mapping]:
        host = self._host()
        tag = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()[:16]
        out = f"{self.cfg.eval_cache_dir.rstrip('/')}/laneb_arch/{tag}.npz"
        bound = max(60, int(self.cfg.host_timeout_s) - REMOTE_KILL_GRACE_S)
        lock = f"{self.cfg.eval_cache_dir.rstrip('/')}/{HOST_LOCK_NAME}"
        args = ["--pool-root", self.cfg.eval_pool_root, "--out", out]
        if self.cfg.eval_public_cache_dir:
            args += ["--public-cache-dir", self.cfg.eval_public_cache_dir]
        if self.cfg.eval_public_cache_budget_bytes:
            args += ["--public-cache-budget-bytes", str(self.cfg.eval_public_cache_budget_bytes)]
        # re-audit 2 (M3): lane D's priority on the shared lock here too
        argv = ["timeout", "-k", str(REMOTE_KILL_GRACE_S), str(bound + self._wait()),
                "sh", "-c", _priority_poll(lock, [host.remote_python, "-m",
                                                  "cascade.laneb_arch.host_windows", *args])]
        cmd = (f"cd {shlex.quote(host.workdir)} && mkdir -p "
               f"{shlex.quote(self.cfg.eval_cache_dir.rstrip('/') + '/laneb_arch')} && "
               + " ".join(shlex.quote(a) for a in argv))
        proc = self._ssh(host, cmd, payload=json.dumps(request, sort_keys=True).encode(),
                         timeout=float(self.cfg.host_timeout_s) + self._wait())
        lines = [ln for ln in (proc.stdout or b"").decode("utf-8", "replace").splitlines()
                 if ln.strip()]
        try:
            reply = json.loads(lines[-1])
        except (IndexError, ValueError):
            err = (proc.stderr or b"")[-400:].decode("utf-8", "replace")
            raise DispatchError(f"eval host windows: rc={proc.returncode} {err}") from None
        if not reply.get("ok"):
            raise DispatchError(f"eval host windows: {reply.get('error')}")
        arrays = self._fetch_npz(host, out)
        if len(arrays.files) != int(reply.get("arrays", -1)):
            arrays.close()
            raise DispatchError("eval host windows: npz does not match the reply")
        return reply, arrays

    def reference(self, windows: Sequence[Mapping], horizon: int | None,
                  reference: str = "timestral-209m", *, timeout_s: float | None = None):
        """:meth:`_reference_chunk` over chunks of :data:`REFERENCE_CHUNK`
        windows (re-audit N6): each chunk takes and releases the eval host's
        shared lock, so a lane D step waits at most one chunk (~2 min), never
        a whole job's copies."""
        wins = list(windows)
        kw = {} if timeout_s is None else {"timeout_s": timeout_s}
        parts = [self._reference_chunk(wins[i:i + REFERENCE_CHUNK], horizon, reference, **kw)
                 for i in range(0, len(wins), REFERENCE_CHUNK)]
        return _Chunks(parts)

    def _reference_chunk(self, windows: Sequence[Mapping], horizon: int | None,
                         reference: str = "timestral-209m", *,
                         timeout_s: float | None = None):
        """Owner 2026-12-29 ~13:00 (the duel rule): the pinned reference's
        forecasts on ``windows`` (the disguised copies), from the lane D eval
        host (:mod:`.host_reference`; histories only go out, one at a time
        from a box file). Returns per-window arrays read lazily
        (:class:`.stats.LazyRows`). Raises :class:`DispatchError`
        (infrastructure: ours, retried)."""
        import tempfile

        from .host_reference import request_items
        from .service import savez_streamed
        from .stats import LazyRows, window_h, window_shapes

        host = self._host()
        shapes = window_shapes(list(windows), horizon)
        horizons = [window_h(w, horizon) for w in windows]
        d = Path(self.cfg.work_dir)
        d.mkdir(parents=True, exist_ok=True)
        fd, req = tempfile.mkstemp(prefix="laneb_ref_req_", suffix=".npz", dir=str(d))
        os.close(fd)
        try:
            savez_streamed(Path(req), request_items(windows, horizons, reference))
            tag = hashlib.sha256(Path(req).name.encode()).hexdigest()[:16]
            base = f"{self.cfg.eval_cache_dir.rstrip('/')}/laneb_arch"
            rin, rout = f"{base}/ref_{tag}_in.npz", f"{base}/ref_{tag}_out.npz"
            bound = max(60, int(self.cfg.host_timeout_s) - REMOTE_KILL_GRACE_S)
            wait = self._wait()
            if timeout_s is not None:
                # audit M5: a spot check never waits out a lane D step
                bound, wait = max(60, int(timeout_s) - REMOTE_KILL_GRACE_S), 0
            lock = f"{self.cfg.eval_cache_dir.rstrip('/')}/{HOST_LOCK_NAME}"
            # lane D has PRIORITY on the shared lock (lanes B and D flip at the
            # same boundary): lane B never waits in the lock's queue; it polls
            # it NON-blocking (flock -n, exit 75 = busy) every 15 s, so a lane D
            # call that is waiting always gets the lock first; the whole wait
            # stays inside ``bound``
            loop = _priority_poll(lock, [host.remote_python, "-P", "-m",
                                         "cascade.laneb_arch.host_reference", "--in", rin,
                                         "--out", rout])
            argv = ["timeout", "-k", str(REMOTE_KILL_GRACE_S), str(bound + wait),
                    "sh", "-c", loop]
            cmd = (f"cd {shlex.quote(host.workdir)} && mkdir -p {shlex.quote(base)} && "
                   f"cat > {shlex.quote(rin)} && "
                   + " ".join(shlex.quote(a) for a in argv)
                   + f"; rc=$?; rm -f {shlex.quote(rin)}; exit $rc")
            from ..trainer.remote import build_ssh_argv

            with open(req, "rb") as fh:
                proc = self._run(build_ssh_argv(host, cmd), stdin=fh, capture_output=True,
                                 timeout=(float(timeout_s) if timeout_s is not None else
                                          float(self.cfg.host_timeout_s) + wait),
                                 check=False)
        finally:
            with contextlib.suppress(OSError):
                os.unlink(req)
        lines = [ln for ln in (proc.stdout or b"").decode("utf-8", "replace").splitlines()
                 if ln.strip()]
        try:
            rep = json.loads(lines[-1])
        except (IndexError, ValueError):
            err = (proc.stderr or b"")[-400:].decode("utf-8", "replace")
            raise DispatchError(f"eval host reference: rc={proc.returncode} {err}") from None
        if not rep.get("ok") or int(rep.get("windows", -1)) != len(horizons):
            raise DispatchError(f"eval host reference: {rep.get('error') or 'window count'}")
        fd, name = tempfile.mkstemp(prefix="laneb_ref_", suffix=".npz", dir=str(d))
        try:
            with os.fdopen(fd, "wb") as fh:
                got = self._ssh_to(host, f"cat {shlex.quote(rout)} && rm -f {shlex.quote(rout)}",
                                   fh=fh, timeout=1800.0)
            if got.returncode != 0:
                raise DispatchError(f"eval host reference: npz fetch rc={got.returncode}")
            q = LazyRows.open(name, "ref_q", shapes)
            if q is None:
                # audit 1161 LOW-1: never read whole (ours: retried)
                raise DispatchError("eval host reference: forecasts are not a stored member "
                                    "of these windows")
            return q
        finally:
            with contextlib.suppress(OSError):
                os.unlink(name)

    def _wait(self) -> int:
        return int(lane_d_wait_s(getattr(self, "lane_d_step_s", 3600.0)))

    def _fetch_npz(self, host, remote: str):
        """The reply's npz streamed into a box file (``ssh cat > file``) and
        opened LAZILY (2026-12-29 dry run, box memory: the reply was held
        three times over, as stdout bytes, a BytesIO and a dict of every
        array, ~2.5-3 GB for a 1.21 GB npz). Each array is read from the file
        only when a window is joined (:func:`.host_windows.join_record`), so
        a caller that keeps one part of the reply reads only that part. The
        file is unlinked as soon as it is open (Linux keeps the bytes until
        the returned ``NpzFile`` is closed or collected)."""
        import tempfile

        d = Path(self.cfg.work_dir)
        d.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix="laneb_host_", suffix=".npz", dir=str(d))
        try:
            with os.fdopen(fd, "wb") as fh:
                got = self._ssh_to(host, f"cat {shlex.quote(remote)} && "
                                         f"rm -f {shlex.quote(remote)}", fh=fh, timeout=1800.0)
            if got.returncode != 0:
                raise DispatchError(f"eval host windows: npz fetch rc={got.returncode}")
            return np.load(name, allow_pickle=False)
        finally:
            with contextlib.suppress(OSError):
                os.unlink(name)


def check_live_rules_echo(request: Mapping, reply: Mapping) -> None:
    """Owner 2026-12-28: a request carrying lane B's live rules needs the
    eval host to echo exactly them; a host whose release predates them
    ignores the key (and would cut lane D's windows), so it is refused."""
    if "live_rules" in request and reply.get("live_rules") != request["live_rules"]:
        raise DispatchError("eval host did not apply lane B's live rules "
                            f"(echo {reply.get('live_rules')!r}): sync its code")


def job_stubs(reply: Mapping, key: str) -> list[dict]:
    """A job's live candidates as stubs only (the draw keys): what planning
    needs (floors, the draw). The drawn windows' arrays are fetched per job
    (:meth:`Dispatcher.fetch_job_windows`)."""
    from .host_windows import stub

    j = (reply.get("jobs") or {}).get(key)
    return [] if j is None else [stub(s) for s in j["stubs"]]


def job_fetch_request(request: Mapping, key: str) -> dict:
    """The plan request narrowed to ONE job's drawn windows: the same
    snapshot, pins, block hash and live rules, ``jobs`` = that job, no public
    half, no ``stubs_only`` (a host one release behind answers it the same)."""
    one = [dict(j) for j in request.get("jobs") or [] if str(j.get("key")) == str(key)]
    if not one:
        raise DispatchError(f"job {key} is not in this boundary's host request")
    out = {k: v for k, v in request.items() if k not in ("stubs_only", "dis_public")}
    out.update(jobs=one, public=None)
    return out


def job_windows(reply: Mapping, arrays: Mapping, key: str) -> list[dict]:
    """A job's live candidate list for the box: every eligible stub, the
    drawn ones with their arrays (``run_job`` re-draws the same set)."""
    from .host_windows import join_record

    j = (reply.get("jobs") or {}).get(key)
    if j is None:
        return []
    full = {r["window_id"]: join_record(r, arrays) for r in j["drawn"]}
    return [full.get(s["window_id"], dict(s)) for s in j["stubs"]]


def public_windows(reply: Mapping, arrays: Mapping) -> list[dict]:
    from .host_windows import join_record

    return [join_record(r, arrays) for r in reply.get("public") or []]


def lazy_public_windows(reply: Mapping, arrays) -> list:
    """The public half read LAZILY (owner 2026-12-29, ``public_source =
    "lane_d_cut"``): one :class:`~.host_windows.LazyRecord` per window, its
    history and target left in the reply's npz until a job reads them (the
    lane D cut is ~5,000 windows with whole histories; the box never holds
    them all at once). The records keep the npz open until they are dropped."""
    from .host_windows import lazy_records

    return lazy_records(list(reply.get("public") or []), arrays)


def aug_public_windows(reply: Mapping, arrays: Mapping) -> list[dict]:
    """The augmentation guard's parent candidates (owner 2026-12-27: from
    the suites the settlement did not draw); [] from a host without them."""
    from .host_windows import join_record

    return [join_record(r, arrays) for r in reply.get("aug_public") or []]


def confirm_spare_n(cfg) -> int | None:
    """Owner 2027-01-01 (#1175 follow-up): the spare parents to ask the eval
    host for (``[lane_b_arch.integrity] confirm_max_parents``) when the
    confirmation draw is on; None when it is off."""
    from ..shared import disguise_hidden as HD

    if HD.confirm_k(cfg) <= 0:
        return None
    from ..shared import crown_integrity as CI

    return int(CI.of(cfg).confirm_max_parents)


def confirm_public_windows(req: Mapping, reply: Mapping, arrays,
                           public: Sequence[Mapping]) -> tuple[list, str]:
    """``(windows, why)``: the eval host's ``confirm_public`` (lazily read)
    when every one of them is a spare window of the request's own draw
    (:func:`cascade.shared.crown_integrity.spare_ids` over its draws and the
    served kept cut ``public``, at most the asked count), else ``([], why)``:
    a host without the code, or one that served another set (the
    confirmation is then unavailable; the verdict is never touched)."""
    from ..shared.crown_integrity import spare_ids
    from .host_windows import lazy_records

    if reply.get("confirm_public") is None:
        return [], "host_without_confirm_public"
    pub = req.get("public") or {}
    want = set(spare_ids([w for d in pub.get("draws") or () for w in d["windows"]],
                         [str(w["window_id"]) for w in public],
                         block_hash=str(req.get("block_hash")),
                         n=int(pub.get("confirm_spare") or 0)))
    recs = list(reply.get("confirm_public") or [])
    got = [str(r.get("window_id")) for r in recs]
    if len(set(got)) != len(got) or not set(got) <= want:
        return [], "confirm_public_not_the_spare_rule"
    return lazy_records(recs, arrays), ""


def dis_public_windows(reply: Mapping, arrays: Mapping) -> list[dict]:
    """The disguised copies' parent candidates (owner 2026-12-28 ~23:40);
    [] from a host without them."""
    from .host_windows import join_record

    return [join_record(r, arrays) for r in reply.get("dis_public") or []]


def dis_request(cfg, dcfg: DispatchConfig, p) -> dict | None:
    """The disguised copies' parents (owner 2026-12-29: ONLY lane D's
    public eval, GIFT-Eval pretrain + rmisc, never BOOM / TIME): lane D's
    own public draw at the boundary block hash from the box's lane D
    public indexes (:func:`~cascade.validator.lane_d.public_draws`, the
    draw the lane D settlement makes), cut on the eval host from its
    mirror to lane D's kept set (``n_keep`` =
    :data:`~cascade.validator.lane_d_public.PUBLIC_KEEP_TOTAL`, lane D's
    keep rule), each history cut to the newest ``max_history`` points.
    ``None`` when the disguise is off or the box has no lane D public
    indexes (logged: under enforce every job is then ``disguise_short``,
    ours)."""
    from .config import disguise_parent_keep
    from .disguise import PARENT_MAX_HISTORY

    n = disguise_parent_keep(cfg)
    if n <= 0:
        return None
    if not dcfg.public_indexes:
        log.warning("lane B arch: disguise on but no lane D public indexes in the lane D "
                    "inputs file: no disguised parents")
        return None
    draws, series, fixed = lane_d_public(p, dcfg.public_indexes, total=int(n))
    out = {"draws": draws, "series": series, "n_keep": int(n),
           "max_history": int(PARENT_MAX_HISTORY)}
    if fixed:
        out["fixed"] = fixed
    return out


def lane_d_public(p, public_indexes: Mapping, *, total: int):
    """Owner 2027-01-02: lane B's draw from the lane D public indexes it
    shares with lane D through the inputs file, selected by lane D's own
    source rule at this boundary (:func:`.windows.lane_d_public_draw`:
    ``public_plan``, the extra-source list, ``public_extra_from_block`` and the
    fixed quotas), so lane B draws exactly lane D's kept cut. ``(draws,
    series, fixed)``; ``fixed`` ``None`` = no extra source in force (the
    request byte for byte as before). A test double without ``boundary``
    has no extra source in force."""
    from .windows import lane_d_public_draw

    try:
        return lane_d_public_draw(p.lane_d_cfg, getattr(p, "boundary", None), public_indexes,
                                  p.block_hash, total=int(total))
    except ValueError as e:
        raise DispatchError(f"lane D public indexes: {e}") from e


def public_fixed_problem(request: Mapping, reply: Mapping) -> str | None:
    """Owner 2027-01-02: a request carrying lane D's fixed keep quotas (an
    extra public source in force) needs the eval host to echo exactly them
    (``public_fixed`` / ``dis_fixed``); a host whose release predates them
    ignores the key and would cut a different set than lane D keeps. No
    quotas asked = nothing checked (as before). The host also echoes the
    displacement rule its keep applied (owner 2027-01-02, proportional): a
    host on the earlier series-split rule cuts a different set."""
    for key, echo, rule in (("public", "public_fixed", "public_displacement"),
                            ("dis_public", "dis_fixed", "dis_displacement")):
        want = (request.get(key) or {}).get("fixed")
        if not want:
            continue
        if reply.get(echo) != want:
            return (f"eval host did not apply lane D's fixed keep quotas on {key} "
                    f"(echo {reply.get(echo)!r}): sync its code")
        from ..validator.lane_d_public import KEEP_DISPLACEMENT

        if reply.get(rule) != KEEP_DISPLACEMENT:
            return (f"eval host did not apply lane D's {KEEP_DISPLACEMENT} displacement on "
                    f"{key} (echo {reply.get(rule)!r}): sync its code")
    return None


# ── vault fetches (streamed, re-hashed) ─────────────────────────────────────


class _HashWriter:
    def __init__(self, f) -> None:
        self.f, self.h, self.n = f, hashlib.sha256(), 0

    def write(self, b) -> int:
        self.h.update(b)
        self.n += len(b)
        return self.f.write(b)


def _get_file(storage, key: str, dest: Path, *, sha256: str, size: int | None) -> None:
    """Stream ``key`` to ``dest`` and re-hash it; ``size`` None = the sha256
    alone is the pin (the pinned reference names no sizes)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "wb") as f:
        w = _HashWriter(f)
        if hasattr(storage, "get_to"):
            storage.get_to(key, w)
        else:
            w.write(bytes(storage.get(key)))
    if (size is not None and w.n != int(size)) or w.h.hexdigest() != str(sha256):
        raise DispatchError(f"{key}: bytes do not match the manifest")


def fetch_lane_d_checkpoint(storage, *, vault_prefix: str, hotkey: str, digest: str,
                            dest: Path) -> Path:
    """The lane D king's ``config.json`` + ``weights.safetensors`` (what the
    judge pod's trusted loader reads), checked against its manifest, which
    is checked against the digest."""
    from ..lane_d.intake import MANIFEST_OBJECT, manifest_digest
    from ..lane_d.service import entry_prefix

    dest = Path(dest)
    if (dest / ".complete").is_file():
        return dest
    prefix = entry_prefix(vault_prefix, hotkey, digest)
    m = json.loads(bytes(storage.get(prefix + MANIFEST_OBJECT)).decode("utf-8"))
    if manifest_digest(m) != digest:
        raise DispatchError(f"lane D {digest[:12]}: manifest does not hash to its digest")
    part = dest.with_name(dest.name + ".part")
    shutil.rmtree(part, ignore_errors=True)
    for name in ("config.json", "weights.safetensors"):
        rec = m["files"].get(name)
        if rec is None:
            raise DispatchError(f"lane D {digest[:12]}: no {name}")
        _get_file(storage, prefix + name, part / name, sha256=rec["sha256"], size=rec["size"])
    (part / ".complete").write_text(digest)
    shutil.rmtree(dest, ignore_errors=True)
    part.replace(dest)
    return dest


def fetch_reference(storage, ref: Mapping, *, dest: Path, opener=None) -> Path:
    """The pinned lane B reference's ``config.json`` + ``weights.safetensors``
    (owner 2026-12-21, ``[lane_b_arch.reference]``) into ``dest``, the same
    way as :func:`fetch_lane_d_checkpoint`: streamed, every file re-hashed
    against its pinned sha256, staged in ``<dest>.part`` and moved into
    place with a ``.complete`` marker. The source is an object ``key``
    prefix in ``storage`` (the lane D vault), or a Hugging Face ``repo`` at
    its pinned ``revision`` (:func:`.pod_job.ensure_pinned`, no credential).
    The config must be a lane D checkpoint config (``base_arch`` +
    ``moe``; :func:`cascade.lane_d.entry_config.check_entry_config`)."""
    from ..lane_d.entry_config import check_entry_config
    from ..lane_d.intake import IntakeError
    from .config import reference_digest, reference_files

    digest = reference_digest(ref)
    dest = Path(dest)
    if (dest / ".complete").is_file():
        return dest
    pins = reference_files(ref)
    part = dest.with_name(dest.name + ".part")
    shutil.rmtree(part, ignore_errors=True)
    if ref.get("key"):
        prefix = str(ref["key"]).rstrip("/") + "/"
        for name, sha in sorted(pins.items()):
            _get_file(storage, prefix + name, part / name, sha256=sha, size=None)
    else:
        from .pod_job import ensure_pinned

        hub = dest.with_name(dest.name + ".hub")
        shutil.rmtree(hub, ignore_errors=True)
        try:
            ensure_pinned(str(ref["repo"]), str(ref["revision"]), pins, hub, fetch=True,
                          opener=opener)
        except ValueError as e:
            shutil.rmtree(hub, ignore_errors=True)
            raise DispatchError(f"reference {digest[:12]}: {e}") from e
        part.mkdir(parents=True)
        src = hub / str(ref["repo"]).replace("/", "__")
        for name in pins:
            (src / name).replace(part / name)
        shutil.rmtree(hub, ignore_errors=True)
    try:
        check_entry_config((part / "config.json").read_bytes())
    except IntakeError as e:
        shutil.rmtree(part, ignore_errors=True)
        raise DispatchError(f"reference {digest[:12]}: config.json is not a lane D "
                            f"checkpoint config ({e})") from e
    (part / ".complete").write_text(digest)
    shutil.rmtree(dest, ignore_errors=True)
    part.replace(dest)
    return dest


def reference_context(ref_dir: Path) -> int:
    """The reference's forecast context: its ``moe.context_length``."""
    conf = json.loads((Path(ref_dir) / "config.json").read_text(encoding="utf-8"))
    return int(conf["moe"]["context_length"])


# ── shared lane B state (the validator's) ───────────────────────────────────


def _quarantine_load(work: Path) -> tuple[set, set]:
    """Lane B's own persisted rental exclusions still in force: ``(executor
    ids, host IPs)``."""
    try:
        doc = json.loads((Path(work) / QUARANTINE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set(), set()
    now = time.time()
    ids = {str(k) for k, v in (doc.get("executors") or {}).items()
           if float((v or {}).get("until") or 0) > now}
    hosts = {str(k) for k, v in (doc.get("hosts") or {}).items()
             if float((v or {}).get("until") or 0) > now}
    return ids, hosts


def _quarantine_store(work: Path, executor: str | None, host: str, why: str) -> None:
    p = Path(work) / QUARANTINE_FILE
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        doc = {}
    now = time.time()
    until = now + QUARANTINE_S
    for kind, key in (("executors", executor), ("hosts", host)):
        if key:
            d = {k: v for k, v in (doc.get(kind) or {}).items()
                 if float((v or {}).get("until") or 0) > now}
            d[str(key)] = {"until": until, "why": str(why)[:200]}
            doc[kind] = d
    with contextlib.suppress(OSError):
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(doc, sort_keys=True), encoding="utf-8")
        os.replace(tmp, p)


def retro_ttl_s(cfg, dcfg, n_windows: int, kings_a_pod: int, timestral_s: float,
                score_s: float) -> float:
    """Re-audit N5: a retro pod's Lium TTL from its rent: the rent phase (its
    siblings' second tries), the slowest pod's own bound (``kings_a_pod``
    kings + Timestral), the pull, the wait for the slowest sibling, its own
    score step, and the bound / ready margins."""
    from . import disguise as DR

    rent_phase = RETRO_RENT_TRIES * (OFFER_WAIT_S + float(getattr(dcfg, "ready_timeout_s",
                                                                  1500.0)))
    return (rent_phase + DR.retro_pod_timeout_s(cfg, n_windows, kings_a_pod) + timestral_s
            + RETRO_PULL_ALLOWANCE_S + RETRO_SCORE_SLACK_S + float(score_s)
            + RETRO_BOUND_MARGIN_S + 3600.0)


def _wait_all_pulled(all_pulled, stop, pulled: dict | None, lock) -> bool:
    """Re-audit N5: wait for every sibling's pull, at most until the slowest
    sibling's own deadline (set when it starts its run) + the slack. True
    when every pod pulled (and nothing stopped the attempt)."""
    if pulled is None:
        return all_pulled.wait(RETRO_SCORE_SLACK_S)
    while not all_pulled.is_set() and not stop.is_set():
        with lock:
            dl = dict(pulled["deadlines"])
        if len(dl) >= int(pulled["of"]) and \
                time.monotonic() > max(dl.values()) + RETRO_SCORE_SLACK_S:
            return False
        all_pulled.wait(5.0)
    return all_pulled.is_set() and not stop.is_set()


def _ref_pin_problem(d: Path, layout, pinned) -> str:
    """Audit 1161 LOW-3: the saved request's reference files must be the
    pinned reference (each re-hashed against its pinned sha256), never just
    the same inode as the rebuilt one."""
    import hashlib

    if not pinned:
        return ""
    want = {"config.json": str(pinned.get("config_sha256") or ""),
            "weights.safetensors": str(pinned.get("weights_sha256") or "")}
    # audit 1163 LOW: checked once per saved dir (a marker naming the pins)
    mark = Path(d) / ".laneb_ref_pin_ok"
    tag = json.dumps(want, sort_keys=True)
    with contextlib.suppress(OSError):
        if mark.read_text(encoding="utf-8") == tag:
            return ""
    for lay in layout:
        ref = Path(lay["dir"]) / "req" / "ref"
        for name, sha in want.items():
            f = ref / name
            if not sha or not f.is_file():
                continue
            h = hashlib.sha256()
            with f.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 22), b""):
                    h.update(chunk)
            if h.hexdigest() != sha:
                return f"saved reference {name} is not the pinned sha256"
    with contextlib.suppress(OSError):
        mark.write_text(tag, encoding="utf-8")
    return ""


def _reply_complete(sd: Path, spec: Mapping) -> bool:
    """Audit 1161 MED-1: the pulled ``forecasts.npz`` is a whole zip (its
    central directory is at the end, so a truncated pull fails here) whose
    every member is stored, lies inside the file and is a ``(rows, 9)``
    float64 array of exactly the request's windows."""
    import zipfile

    from numpy.lib import format as npf

    from .service import _rows_of

    f = sd / "out" / "forecasts.npz"
    try:
        rows = sum(_rows_of(sd / "req" / "histories.npz", spec["horizons"]))
        size = f.stat().st_size
        with zipfile.ZipFile(f) as zf:
            infos = zf.infolist()
            if not infos:
                return False
            for zi in infos:
                if zi.compress_type != zipfile.ZIP_STORED \
                        or zi.header_offset + zi.compress_size > size:
                    return False
                with zf.open(zi) as fh:
                    ver = npf.read_magic(fh)
                    read = npf.read_array_header_1_0 if ver == (1, 0) \
                        else npf.read_array_header_2_0
                    shape, fortran, dtype = read(fh)
                if fortran or np.dtype(dtype) != np.dtype("<f8") or len(shape) != 2 \
                        or int(shape[1]) != 9:
                    return False
                tim = spec.get("timestral") or {}
                if zi.filename == "tim_q.npy" and tim.get("idx"):
                    continue                     # a subset (jobs only; the retro has none)
                if int(shape[0]) != rows or zi.file_size < rows * 72:
                    return False
    except (ValueError, KeyError, zipfile.BadZipFile, EOFError):
        return False                     # final audit MED-1: an OSError is raised (kept)
    return True


# the LEGACY in-dir marker (#1163): never written again, removed on sight
ENTRY_USED = ".laneb_last_used"
# incident 2027-01-01: the box's cache markers live BESIDE the entry dirs,
# never inside one (an in-dir file is an unlisted file to check_entry:
# 15 entries were refused files_mismatch). ``<root>/.used/<digest>`` is the
# LRU mark, ``<root>/.intact/<digest>`` a verified retro king copy.
USED_DIR = ".used"
INTACT_DIR = ".intact"
LEGACY_INTACT = ".laneb_intact"


def _sidecar(d: Path, kind: str) -> Path:
    return Path(d).parent / kind / Path(d).name


def _drop_legacy_marker(d: Path, name: str) -> bool:
    """Remove a legacy in-dir marker; True when there was one."""
    f = Path(d) / name
    try:
        if f.is_file() and not f.is_symlink():
            f.unlink()
            return True
    except OSError:
        pass
    return False


def _touch_used(d: Path) -> None:
    """Audit 1163 LOW: the entries cache's LRU is by LAST USE (the sidecar
    ``<root>/.used/<digest>``'s mtime, touched each time the dispatcher uses
    the entry). Never a file inside the entry dir: a legacy one is removed."""
    _drop_legacy_marker(d, ENTRY_USED)
    with contextlib.suppress(OSError):
        f = _sidecar(d, USED_DIR)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.touch()


def _last_used(d: Path) -> float:
    for f in (_sidecar(d, USED_DIR), Path(d) / ENTRY_USED):
        with contextlib.suppress(OSError):
            return f.stat().st_mtime
    with contextlib.suppress(OSError):
        return Path(d).stat().st_mtime
    return 0.0


# ── the entries/ cache budget (2027-01-02) ──────────────────────────────────
# Incident 2027-01-01/02: rel0101d's external screen (enforce) made every
# boundary fetch EVERY revealed entry into entries/ and the LRU sweep kept
# every open one: 6 -> 20 GiB over ENTRIES_BUDGET_BYTES, the box at 10 GB free.
# Every writer now stages through :func:`stage_entry`: the LRU sweep first,
# then the budget and the box disk (pod_scores.DiskReservation semantics);
# a stage that would pass either is DEFERRED (ours: the entry is held this
# boundary, never judged, never screened clear, never charged; retried at the
# next). Entries are staged lazily: only what this boundary needs.


def _king_digests(st, strikes, reference_digest: str) -> set[str]:
    """The sitting and the restored (effective) arch king: never swept."""
    from . import SLOT
    from .crown import effective_win

    keep: set[str] = set()
    sit = (getattr(st, "wins", None) or {}).get(SLOT)
    if sit is not None:
        keep.add(str(sit.rebased_pointer))
    with contextlib.suppress(Exception):
        win = effective_win(st, strikes=strikes, reference_digest=reference_digest)
        if win is not None:
            keep.add(str(win.rebased_pointer))
    return keep


class EntryDeferred(Exception):
    """Staging an entry would pass :data:`ENTRIES_BUDGET_BYTES` or the box
    disk floor (ours, never the miner's): the entry waits a boundary."""

    def __init__(self, digest: str, why: str) -> None:
        super().__init__(f"{str(digest)[:16]}: {why}")
        self.digest, self.why = str(digest), str(why)


def _tree_bytes(d: Path) -> int:
    n = 0
    for f in Path(d).rglob("*"):
        with contextlib.suppress(OSError):
            if f.is_file() and not f.is_symlink():
                n += f.stat().st_size
    return n


def entries_make_room(root: Path, need: int, protect: Collection[str],
                      budget: int | None = None) -> int:
    """The LRU sweep of the ``entries/`` cache: remove the least recently
    used entry dirs not in ``protect`` until ``total + need <= budget``
    (default :data:`ENTRIES_BUDGET_BYTES`). Never a download in flight
    (``<digest>.part``), a refusal marker or the markers' sidecar dirs.
    Returns the cache's bytes afterwards (a removed entry is fetched again)."""
    budget = ENTRIES_BUDGET_BYTES if budget is None else int(budget)
    root = Path(root)
    if not root.is_dir():
        return 0
    dirs = []
    for d in root.iterdir():
        # audit 1163 LOW: never a download in flight (``<digest>.part``);
        # 2027-01-01: never the markers' own sidecar dirs (``.used``)
        if not d.is_dir() or ".part" in d.name or d.name.startswith("."):
            continue
        dirs.append((_last_used(d), d, _tree_bytes(d)))
    total = sum(sz for _t, _d, sz in dirs)
    for _t, d, size in sorted(dirs):
        if total + int(need) <= budget:
            break
        if d.name in protect:
            continue
        shutil.rmtree(d, ignore_errors=True)
        with contextlib.suppress(OSError):
            _sidecar(d, USED_DIR).unlink()
        total -= size
        log.warning("lane B arch: entries cache over budget: removed %s (%.2f GiB)",
                    d.name[:16], size / 2 ** 30)
    return total


def entry_need_bytes(vault, hotkey: str, digest: str) -> int:
    """The entry's bytes on disk, from its vault manifest (``entry.json``,
    checked against the digest; one small read, nothing is downloaded)."""
    from .intake import ENTRY_FILE, IntakeError, canonical, entry_prefix

    raw = bytes(vault.get(entry_prefix(hotkey, digest) + ENTRY_FILE))
    m = json.loads(raw.decode("utf-8"))
    if hashlib.sha256(canonical(m)).hexdigest() != str(digest):
        raise IntakeError("digest_mismatch", "entry.json")
    return len(raw) + sum(int(rec["bytes"]) for rec in (m.get("files") or {}).values())


def stage_entry(vault, hotkey: str, digest: str, dest: Path, *,
                protect: Collection[str] = (), lock: threading.Lock | None = None,
                budget: int | None = None) -> Path:
    """The entry's cached dir, fetched (streamed) only if absent and only
    when it fits: the LRU sweep (``protect`` + this entry are never removed),
    then :data:`ENTRIES_BUDGET_BYTES` and the box disk
    (:class:`.pod_scores.DiskReservation`: this entry's bytes + the margin
    beside every pull in flight). Raises :class:`EntryDeferred` when it does
    not fit; a vault / refusal error propagates as before."""
    from . import pod_scores as PS
    from .intake import ENTRY_FILE, REFUSED_SUFFIX, fetch_entry

    dest = Path(dest)
    budget = ENTRIES_BUDGET_BYTES if budget is None else int(budget)
    with lock if lock is not None else contextlib.nullcontext():
        if (dest / ENTRY_FILE).is_file() or \
                dest.with_name(dest.name + REFUSED_SUFFIX).is_file():
            path = fetch_entry(vault, hotkey, digest, dest)    # cached, or its refusal
            _touch_used(path)
            return path
        need = entry_need_bytes(vault, hotkey, digest)
        root = dest.parent
        root.mkdir(parents=True, exist_ok=True)
        total = entries_make_room(root, need, {*protect, str(digest)}, budget)
        if total + need > budget:
            raise EntryDeferred(digest, f"entries cache {total / 2 ** 30:.2f} GiB + "
                                        f"{need / 2 ** 30:.2f} GiB > budget "
                                        f"{budget / 2 ** 30:.1f} GiB")
        try:
            res = PS.DiskReservation(root, f"entry:{str(digest)[:12]}", need)
        except PS.DiskShort as e:
            raise EntryDeferred(digest, str(e)) from None
        try:
            path = fetch_entry(vault, hotkey, digest, dest)
        finally:
            res.release()
        _touch_used(path)
        return path


class _RescueInfra(Exception):
    """Audit 1163 B2: a rescue stopped by OUR side (an incomplete build, the
    eval host's reference): retried, never counted against the saved dir."""

    def __init__(self, outcome: Mapping) -> None:
        super().__init__(str(outcome.get("why") or "infra"))
        self.outcome = dict(outcome)


def _entry_intact(d: Path, digest: str) -> bool:
    """A cached entry dir matches its vault manifest: ``entry.json``'s
    canonical sha256 is the digest and every listed file has its sha256 and
    size (:func:`.intake._fetch_entry`'s own checks)."""
    import hashlib

    from .intake import ENTRY_FILE, canonical

    try:
        m = json.loads((Path(d) / ENTRY_FILE).read_text(encoding="utf-8"))
        if hashlib.sha256(canonical(m)).hexdigest() != str(digest):
            return False
        for rel, rec in (m.get("files") or {}).items():
            f = Path(d) / rel
            h = hashlib.sha256()
            n = 0
            with f.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 22), b""):
                    h.update(chunk)
                    n += len(chunk)
            if n != int(rec["bytes"]) or h.hexdigest() != rec["sha256"]:
                return False
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return True


def _drop_unverified_entries(root: Path) -> None:
    """Audit 1163 B2: every cached retro king copy that fails its manifest is
    removed (so it is fetched again); intact ones are kept (marked once)."""
    if not Path(root).is_dir():
        return
    for sub in Path(root).iterdir():
        if not sub.is_dir() or ".part" in sub.name or sub.name.startswith("."):
            continue
        mark = _sidecar(sub, INTACT_DIR)
        legacy = _drop_legacy_marker(sub, LEGACY_INTACT)    # 2027-01-01: out of the dir
        if mark.is_file():
            continue
        if legacy or _entry_intact(sub, sub.name):
            with contextlib.suppress(OSError):
                mark.parent.mkdir(parents=True, exist_ok=True)
                mark.write_text("1", encoding="ascii")
        else:
            log.warning("lane B arch: retro king copy %s failed its manifest; fetched again",
                        sub.name[:16])
            shutil.rmtree(sub, ignore_errors=True)
            with contextlib.suppress(OSError):
                mark.unlink()


def _saved_attempt(d: Path, reply_schema: str) -> tuple[int, list[dict]] | None:
    """A complete pulled retro attempt in ``d`` (:meth:`Dispatcher._retro_rescue`):
    ``(B, [{"dir", "rep", "legacy"}] per pod in order)``, or None. Every pod's
    ``out/reply.json`` must carry its ``req/request.json`` key, the reply
    schema and no ``infra``, beside its ``out/forecasts.npz``."""
    import re

    def one(sd: Path) -> dict | None:
        files = (sd / "out" / "reply.json", sd / "out" / "forecasts.npz",
                 sd / "req" / "request.json", sd / "req" / "histories.npz")
        if not all(f.is_file() for f in files):
            return None
        try:
            rep = json.loads(files[0].read_text(encoding="utf-8"))
            spec = json.loads(files[2].read_text(encoding="utf-8"))
        except ValueError:
            return None
        # final audit MED-1: an OSError is raised (the caller keeps the dir)
        if rep.get("job_key") != spec.get("job_key") or rep.get("schema") != reply_schema \
                or rep.get("infra") or not _reply_complete(sd, spec):
            return None
        return {"dir": sd, "rep": rep, "key": str(rep.get("job_key") or "")}

    d = Path(d)
    if (d / "req").is_dir():
        got = one(d)
        m = re.fullmatch(r"disguise_retro:(\d+)", got["key"]) if got else None
        return (int(m.group(1)), [{**got, "legacy": True}]) if m else None
    pods = sorted((p for p in d.glob("s*") if re.fullmatch(r"s\d+", p.name)),
                  key=lambda p: int(p.name[1:]))
    if not pods:
        return None
    out, B = [], None
    for j, sd in enumerate(pods):
        got = one(sd)
        m = re.fullmatch(r"disguise_retro:(\d+)\|s(\d+)of(\d+)", got["key"]) if got else None
        if m is None or int(m.group(2)) != j or int(m.group(3)) != len(pods) \
                or (B is not None and int(m.group(1)) != B) or sd.name != f"s{j}":
            return None
        B = int(m.group(1))
        out.append({**got, "legacy": False})
    return B, out


# final audit MED-1: an attempt dir younger than this is never classed dead
DEAD_MIN_AGE_S = 900.0


def _attempt_state(d: Path, reply_schema: str) -> tuple[str, object]:
    """Final audit MED-1: ``("ok", (B, layout))`` for a rescuable attempt,
    ``("dead", why)`` only on a POSITIVE, deterministic proof that it can never
    be rescued (a pod never pulled, an unreadable / foreign / infra reply), and
    ``("unknown", why)`` on any read error or for a dir younger than
    :data:`DEAD_MIN_AGE_S`: the sweep keeps it."""
    import re

    try:
        found = _saved_attempt(d, reply_schema)
        if found is not None:
            return "ok", found
        if time.time() - Path(d).stat().st_mtime < DEAD_MIN_AGE_S:
            return "unknown", "too recent"
        pods = [Path(d)] if (Path(d) / "req").is_dir() else sorted(
            p for p in Path(d).glob("s*") if re.fullmatch(r"s\d+", p.name))
        if not pods:
            return "dead", "no pod dir"
        for sd in pods:
            r = sd / "out" / "reply.json"
            if not r.is_file():
                return "dead", "never pulled"
            json.loads(r.read_text(encoding="utf-8"))
        return "dead", "a foreign / infra / incomplete reply"
    except ValueError:
        return "dead", "unreadable reply.json"
    except OSError as e:
        return "unknown", f"{type(e).__name__}"


def _rescue_built(ref: str, build, *args, **kw):
    """Final audit MED-4: rebuilding OUR request for a saved dir (the copies,
    the kings, the reference) is never that dir's fault: a ValueError /
    KeyError / IndexError there is :class:`_RescueInfra` (not counted)."""
    from ..shared import disguise as SD

    try:
        return build(*args, **kw)
    except (ValueError, KeyError, IndexError) as e:
        raise _RescueInfra({"state": SD.INCOMPLETE, "survivor": None, "steps": [],
                            "passed": [], "failed": [], "genesis": ref,
                            "why": f"rescue rebuild: {type(e).__name__}: {e}"[:300]}) from e


def _params_sha(params) -> str:
    """A short digest of the screen's params (a changed private threshold
    re-screens every entry)."""
    return hashlib.sha256(json.dumps(params.__dict__, sort_keys=True,
                                     default=list).encode()).hexdigest()[:16]


class LaneBStateAccess:
    """The validator's lane B state under its lock. ``state()`` is re-read
    on every use (a settlement rollback may replace the object)."""

    def __init__(self, validator) -> None:
        self.v = validator
        self.lock = validator.__dict__.setdefault("_laneb_arch_lock", threading.RLock())

    def state(self):
        return self.v._lane_b()

    def persist(self) -> None:
        with self.lock:
            self.v._persist_lane_b()

    def merge_job(self, key: str, job: Mapping) -> None:
        """Copy a shadow job record into the real ledger: never over a job
        the fold already marked ``folded`` (only its pod record is taken)."""
        with self.lock:
            jobs = self.state().arch_jobs
            cur = jobs.get(key)
            if cur is not None and cur.get("status") == "folded":
                if job.get("pod"):
                    cur["pod"] = copy.deepcopy(dict(job["pod"]))
            else:
                jobs[key] = copy.deepcopy(dict(job))
            self.v._persist_lane_b()


# ── the dispatcher ──────────────────────────────────────────────────────────


@dataclass
class Prepared:
    """What one boundary's planning needs from outside."""

    boundary: int
    boundary_ts: int
    block_hash: str
    pin: dict
    lane_d_cfg: object
    entries: list
    bar: object
    terms: object
    timing: object
    lane_d_params: int
    param_cap: int
    king_hotkey: str = ""
    king_uid: int = 0
    extra: dict = field(default_factory=dict)


# lineage_shadow.jsonl verdicts that are final for an entry (checked once)
FINAL_VERDICTS = ("refused", "shadow_refuse", "shadow_private", "shadow_public_finetune",
                  "clear")
# the sitting king's retrospective check (lineage_king): logged once per verdict
KING_VERDICTS = ("vacate", "would_vacate", "king_clear")


class Dispatcher:
    """One validator's Track A dispatcher. Built only when the track is
    enabled (``laneb_arch.toml``) on the MAIN validator."""

    def __init__(self, validator, rt, cfg: DispatchConfig, *, chain_factory: Callable,
                 vault: object = None, arch_vault: object = None, provider=None,
                 host: HostWindows | None = None, run_job: Callable | None = None,
                 lane_d_vault_prefix: str = "") -> None:
        self.v, self.rt, self.cfg = validator, rt, cfg
        self.chain_factory = chain_factory
        self.vault = vault                    # lane D entries (S3VaultStorage)
        self.arch_vault = arch_vault if arch_vault is not None else vault
        self.lane_d_vault_prefix = lane_d_vault_prefix
        self.provider = provider or LiumJudgeProvider(cfg)
        self.host = host or HostWindows(cfg)
        if run_job is None:
            from .service import run_job as _rj

            run_job = _rj
        self._run_job = run_job
        self.access = LaneBStateAccess(validator)
        # the box-heavy steps of parallel jobs, one job at a time
        # (service.JobContext.box_lock)
        self._box_lock = threading.Lock()
        self._bundle_cache: dict = {}
        self._bundle_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._failures: dict[int, int] = {}
        self._lineage_thread: threading.Thread | None = None   # the shadow pass
        # 2027-01-02: every write into entries/ goes through _stage (budget)
        self._stage_lock = threading.Lock()
        self._stage_keep: set[str] = set()      # needed for the rest of the boundary
        self._stage_pins: set[str] = set()      # in use by the step running now
        self._stage_deferred: dict[str, str] = {}
        self._stage_held: set[str] = set()      # not judged this boundary (deferred)
        self._done_path = Path(validator.cfg.validator.state_db_path).parent / STATE_FILE
        self.cfg.work_dir.mkdir(parents=True, exist_ok=True)

    # ── loop glue ──

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def last_done(self) -> int:
        try:
            return int(json.loads(self._done_path.read_text())["boundary"])
        except (OSError, ValueError, KeyError, TypeError):
            return 0

    def _mark_done(self, boundary: int) -> None:
        tmp = self._done_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"boundary": int(boundary), "ts": int(time.time())}))
        tmp.replace(self._done_path)

    def submit(self, boundary: int) -> bool:
        """Start ``boundary`` on the dispatcher thread unless it is done or
        a run is in flight. Never raises."""
        if self.running or int(boundary) <= self.last_done():
            return False
        self._thread = threading.Thread(target=self._safe_run, args=(int(boundary),),
                                        name=f"laneb-arch-{boundary}", daemon=True)
        self._thread.start()
        return True

    def _safe_run(self, boundary: int) -> None:
        try:
            self.run_boundary(boundary)
            self._mark_done(boundary)
        except Exception as e:  # noqa: BLE001 — retried at the next tick (infra), bounded
            n = self._failures[boundary] = self._failures.get(boundary, 0) + 1
            emit("dispatch", "fail", "", boundary=boundary, err=type(e).__name__, n=n)
            if n >= MAX_BOUNDARY_FAILURES:
                log.error("lane B arch: dispatch at %d failed %d times (%s: %s); giving up "
                          "on this boundary (the entries wait for the next one)",
                          boundary, n, type(e).__name__, e)
                self._mark_done(boundary)
            else:
                log.error("lane B arch: dispatch at %d failed (%s: %s); retried in %ds",
                          boundary, type(e).__name__, e, RETRY_SECONDS)
                time.sleep(RETRY_SECONDS)

    def abandon_stale(self, boundary: int) -> list[str]:
        """Jobs of an EARLIER settlement still queued / failed (a restart cut
        their run): abandoned, never paid, never charged. Their draw was
        pinned to that settlement, so they cannot be resumed here; the entry
        stays open and gets a fresh job (and is no longer rate-limited)."""
        out = []
        with self.access.lock:
            for k, j in sorted(self.access.state().arch_jobs.items()):
                if j["status"] in ("queued", "failed") and int(j["settlement"]) < int(boundary):
                    j.update(status="abandoned", stage="",
                             error=(j.get("error") or "") + " | stale: settlement passed")
                    out.append(k)
            if out:
                self.v._persist_lane_b()
        for k in out:
            emit("dispatch", "info", k, reason="stale_abandoned")
        return out

    def reconcile(self) -> int:
        """Startup: terminate every pod the ledger records alive whose job is
        not running (a restart killed its run)."""
        from .jobs import Ledger
        from .service import terminate_leftovers

        with self.access.lock:
            st = self.access.state()
            for _k, j in Ledger(st).open_pods():
                if j["status"] == "running":
                    j["status"] = "failed"        # the run died with the process: infra
                    j["error"] = "internal: validator restarted mid-job"
            self.reopen_marker_refusals(st)         # incident 2027-01-01 (#1163)
            paused = self._pause_abandon(st)
            n = terminate_leftovers(st, self.provider, self.access.v._persist_lane_b,
                                    spare_retro=False)
        if n:
            log.warning("lane B arch: terminated %d leftover judge pod(s) at startup", n)
        if self.paused:
            log.warning("lane B arch: judging_paused: no job is planned and nothing is "
                        "crowned; %d open job(s) abandoned as infra at startup", len(paused))
        return n

    def reopen_marker_refusals(self, st) -> list[str]:
        """Incident 2027-01-01 (#1163), at startup (caller holds the lock):
        every entry refused ``files_mismatch`` by the box's own in-dir cache
        marker is reopened as OUR fault (:meth:`.jobs.Ledger.reopen_marker_refusals`:
        abandoned, uncharged, no entry fault; the intake reopens the entry
        and it gets a fresh job at the next boundary). Persisted at once;
        each key is logged. Idempotent."""
        from .jobs import Ledger

        out = Ledger(st).reopen_marker_refusals()
        if out:
            self.v._persist_lane_b()
        for k in out:
            emit("dispatch", "info", k, reason="marker_refusal_reopened")
            log.warning("lane B arch: reopened %s (refused files_mismatch by the box's own "
                        "#1163 cache marker: ours, uncharged, re-judged at the next boundary)",
                        k)
        return out

    @property
    def paused(self) -> bool:
        """``[lane_b_arch] judging_paused`` (owner 2026-12-28)."""
        return bool(getattr(self.rt.cfg, "judging_paused", False))

    def _pause_abandon(self, st) -> list[str]:
        """While paused: abandon every open job as infra (caller holds the
        lock; nothing is in flight). [] when not paused."""
        from .jobs import Ledger

        if not self.paused:
            return []
        out = Ledger(st).pause_abandon()
        for k in out:
            emit("dispatch", "info", k, reason="judging_paused_abandoned")
        return out

    def pause_boundary(self, boundary: int) -> list[str]:
        """A paused boundary: no plan, no rental, no eval-host call. Any
        open job is abandoned as infra and any pod still recorded alive is
        terminated (only the ledger's own pod ids)."""
        from .service import terminate_leftovers

        with self.access.lock:
            st = self.access.state()
            out = self._pause_abandon(st)
            terminate_leftovers(st, self.provider, self.v._persist_lane_b)
        emit("dispatch", "info", "", boundary=boundary, reason="judging_paused",
             abandoned=len(out))
        log.warning("lane B arch: judging_paused: nothing planned at %d (%d open job(s) "
                    "abandoned as infra)", boundary, len(out))
        return []

    # ── one boundary ──

    # ── the entries/ cache (budget, 2027-01-02) ──

    def _stage_reset(self) -> None:
        """A boundary's staging starts empty: nothing is held for it yet."""
        self._stage_keep, self._stage_pins, self._stage_deferred = set(), set(), {}
        self._stage_held: set[str] = set()

    def _entries_protected(self) -> set[str]:
        with self.access.lock:
            kings = _king_digests(self.access.state(), self.rt.cfg.bar_fault_strikes,
                                  self._reference_digest())
        return kings | set(getattr(self, "_stage_keep", ()) or ()) | \
            set(getattr(self, "_stage_pins", ()) or ())

    def _stage(self, hotkey: str, digest: str, dest: Path, *, keep: bool = True) -> Path:
        """:func:`stage_entry` with this dispatcher's protected set (the kings
        + what this boundary still needs); ``keep`` = needed for the rest of
        the boundary (a candidate), else only while its step runs (a screen /
        lineage read). Raises :class:`EntryDeferred` (recorded and logged).
        Only the ``entries/`` cache is staged: a dir given from elsewhere (an
        operator's ``--entry-dir``, a test fixture) is used as it is."""
        dest = Path(dest)
        root = Path(self.cfg.work_dir) / "entries"
        if dest.parent.resolve() != root.resolve():
            return dest
        try:
            path = stage_entry(self.arch_vault, hotkey, digest, dest,
                               protect=self._entries_protected(),
                               lock=getattr(self, "_stage_lock", None))
        except EntryDeferred as e:
            if digest not in self._stage_deferred:
                emit("dispatch", "info", digest[:16], reason="entry_deferred", why=e.why)
                log.warning("lane B arch: entry %s deferred (%s): held this boundary, "
                            "uncharged, staged again at the next", digest[:12], e.why)
            self._stage_deferred[str(digest)] = e.why
            raise
        if keep:
            self._stage_keep.add(str(digest))
        return path

    def _arch_entries(self, chain) -> list:
        """The intake's revealed entries. NOT fetched here (2027-01-02: a
        restart or an armed screen fetched every one at once): each is staged
        lazily, within the budget, by the step that needs its files
        (:meth:`_stage`); ``entry_dir`` is where it is, or will be, cached."""
        from .intake import QUEUE_FILENAME, REFUSED_SUFFIX, REVEALED
        from .service import ArchEntry

        qp = self.cfg.intake_state_dir / QUEUE_FILENAME
        if not qp.is_file():
            return []
        doc = json.loads(qp.read_text(encoding="utf-8"))
        uids = self._uids(chain)
        out = []
        for r in doc.get("entries") or []:
            if r.get("state") != REVEALED:
                continue
            hk, d = str(r["hotkey"]), str(r["digest"])
            uid = uids.get(hk)
            if uid is None:
                continue
            path = self.cfg.work_dir / "entries" / d
            if path.with_name(path.name + REFUSED_SUFFIX).is_file():
                log.warning("lane B arch: entry %s fetch skipped (refused at fetch)", d[:12])
                continue
            out.append(ArchEntry(hotkey=hk, coldkey=str(r.get("coldkey_at_ready") or ""),
                                 uid=int(uid), reveal_ts=int(r["reveal_ts"]), entry_dir=path,
                                 entry_digest=d))
        return out

    @staticmethod
    def _uids(chain) -> dict:
        mg = chain._metagraph()
        return {str(n.hotkey): int(n.uid) for n in mg.neurons}

    def prepare(self, boundary: int, chain, *, force: bool = False) -> Prepared | None:
        from .config import consensus_terms, lane_d_param_cap, timing_in_force
        from .crown import sitting_bar
        from .service import Bar

        # the config IN FORCE at the boundary, read without touching the
        # validator's ``self.cfg`` (``_settlement_cfg`` swaps it: never from
        # this thread)
        view = self.v.cfg_at(int(boundary))
        lane_d_cfg = view.lane_d
        terms = consensus_terms(view.lane_b)
        max_channels = int(getattr(getattr(view, "generator", None), "max_channels", 1) or 1)
        pinned = self.rt.cfg.reference
        if pinned:
            # owner 2026-12-21: the pinned reference replaces the lane D king
            # (lane_d_state.json is not read; the lane D king plays no role)
            from .config import reference_digest

            kd, khk, king = reference_digest(pinned), "", {}
        else:
            st = json.loads((self.rt.state_dir / "lane_d_state.json").read_text(
                encoding="utf-8"))
            king = st.get("king") or {}
            kd, khk = str(king.get("digest") or ""), str(king.get("hotkey") or "")
            if not kd or not khk:
                raise DispatchError("lane D king unreadable")
        entries = self._arch_entries(chain)
        from .crown import effective_win

        with self.access.lock:
            lb = self.access.state()
            bar_digest, kind = sitting_bar(lb, kd, strikes=self.rt.cfg.bar_fault_strikes,
                                           reference_digest=kd if pinned else "")
            # the sitting win, or the survivor a decided disguise retro puts back
            win = effective_win(lb, strikes=self.rt.cfg.bar_fault_strikes,
                                reference_digest=kd if pinned else "")
        if not entries and kind != "arch" and not force:
            return None                       # nothing to judge: no pod, no host call
        if pinned:
            ref = fetch_reference(self.vault, pinned, dest=self.cfg.work_dir / "reference" / kd)
            lane_d_params, cap = lane_d_param_cap(self.rt.cfg, ref / "weights.safetensors")
            bar = Bar(lane_d_digest="", lane_d_dir=ref, lane_d_context=reference_context(ref),
                      lane_d_reveal_ts=0, reference_digest=kd,
                      reference_label=str(pinned.get("label") or ""))
        else:
            ref = fetch_lane_d_checkpoint(self.vault, vault_prefix=self.lane_d_vault_prefix,
                                          hotkey=khk, digest=kd,
                                          dest=self.cfg.work_dir / "lane_d" / kd)
            lane_d_params, cap = lane_d_param_cap(self.rt.cfg, ref / "weights.safetensors")
            bar = Bar(lane_d_digest=kd, lane_d_dir=ref,
                      lane_d_context=int(king.get("context") or 4096),
                      lane_d_reveal_ts=int(king["reveal_ts"]))
        king_hk, king_uid = "", 0
        if kind == "arch" and win is not None:
            try:
                king_dir = self._stage(win.hotkey, bar_digest,
                                       self.cfg.work_dir / "entries" / bar_digest)
            except EntryDeferred:
                # the bar's files do not fit: nothing is judged this boundary
                # (ours, uncharged; every entry waits for the next one)
                emit("dispatch", "info", "", boundary=boundary, reason="king_deferred")
                return None
            ej = json.loads((king_dir / "entry.json").read_text(encoding="utf-8"))
            bar.arch_dir = king_dir
            bar.arch_context = int(ej.get("context") or 0)
            bar.arch_reveal_ts = int(ej.get("reveal_ts") or 0) or self._arch_reveal(bar_digest)
            king_hk, king_uid = str(win.hotkey), int(win.uid)
        return Prepared(boundary=int(boundary), boundary_ts=int(chain.block_timestamp(boundary)),
                        block_hash=str(chain.block_hash(boundary)),
                        pin=latest_pin(self.cfg.pool_pins, boundary), lane_d_cfg=lane_d_cfg,
                        entries=entries, bar=bar, terms=terms,
                        timing=timing_in_force(self.rt.cfg, lane_d_cfg),
                        lane_d_params=lane_d_params, param_cap=cap, king_hotkey=king_hk,
                        king_uid=king_uid, extra={"max_channels": max_channels,
                                                  "bar_digest": bar_digest, "kind": kind})

    def _arch_reveal(self, digest: str) -> int:
        """The arch king's reveal ts from the intake queue (its T_K)."""
        from .intake import QUEUE_FILENAME

        try:
            doc = json.loads((self.cfg.intake_state_dir / QUEUE_FILENAME).read_text())
            for r in doc.get("entries") or []:
                if r.get("digest") == digest and r.get("reveal_ts"):
                    return int(r["reveal_ts"])
        except (OSError, ValueError):
            pass
        return 0

    def candidates(self, p: Prepared) -> list[dict]:
        """The jobs ``plan_jobs`` may create this boundary (pre-filtered the
        same way), as host-window job requests."""
        from .jobs import Ledger, defence_key, job_key
        from .windows import judging_open

        tm = p.timing
        kind, king = p.extra["kind"], p.extra["bar_digest"]
        t_king = p.bar.arch_reveal_ts if kind == "arch" else p.bar.lane_d_reveal_ts
        out = []
        # a pinned reference (owner 2026-12-21) turns the defence off
        recheck = not getattr(p.bar, "reference_digest", "")
        with self.access.lock:
            led = Ledger(self.access.state())
            if kind == "arch" and recheck and judging_open(
                    p.boundary_ts, p.bar.arch_reveal_ts, p.bar.lane_d_reveal_ts,
                    tm.eval_delay_hours):
                dk = defence_key(p.boundary, king, p.bar.lane_d_digest)
                out.append({"key": dk, "settlement": p.boundary, "entry_digest": king,
                            "king_digest": p.bar.lane_d_digest,
                            "t_entry": int(p.bar.arch_reveal_ts),
                            "t_king": int(p.bar.lane_d_reveal_ts),
                            "forward_margin_hours": tm.forward_margin_hours,
                            "per_source_cap": tm.per_source_cap, "defence": True})
            for e in p.entries:
                if e.entry_digest == king or led.entry_done(e.entry_digest, king):
                    continue
                if not judging_open(p.boundary_ts, e.reveal_ts, t_king, tm.eval_delay_hours):
                    continue
                out.append({"key": job_key(p.boundary, e.entry_digest, king),
                            "settlement": p.boundary, "entry_digest": e.entry_digest,
                            "king_digest": king, "t_entry": int(e.reveal_ts),
                            "t_king": int(t_king),
                            "forward_margin_hours": tm.forward_margin_hours,
                            "per_source_cap": tm.per_source_cap})
            # owner 2026-12-26: a lineage-vacate victim is judged first and
            # alone; every other entry waits (bounded by the hold knob).
            victims = led.pending_victims(
                p.boundary, hold_blocks=int(getattr(self.rt.cfg, "lineage_victim_hold_blocks", 0)))
        self._victim_hold = bool(victims)
        if victims:
            held = [c["entry_digest"][:12] for c in out
                    if c["entry_digest"] not in victims and not c.get("defence")]
            out = [c for c in out if c["entry_digest"] in victims or c.get("defence")]
            log.info("lane B arch: lineage victim(s) %s judged first and alone at %d; held %s",
                     sorted(v[:12] for v in victims), p.boundary, held)
        return out

    # ── the external-weights intake screen (2027-01-01 design audit) ────────

    def _external_registry(self):
        """The packaged registry, merged with the PRIVATE params file's extra
        registries (``external_screen_private``); cached."""
        from .external_screen import load_registry, merge_registries

        reg = getattr(self, "_ext_registry", None)
        if reg is None:
            if self._external_hardened():
                reg = self._external_setup().registry
            else:
                _prm, extra = self._external_params()
                reg = load_registry()
                if extra:
                    reg = merge_registries([reg, *(load_registry(x) for x in extra)])
            self._ext_registry = reg
        return reg

    def _external_hardened(self) -> bool:
        return bool(getattr(self.rt.cfg, "external_screen_hardened", False))

    def _external_setup(self):
        """The hardened screen's setup (:func:`.external_screen.screen_setup`:
        the extended registry, the hardening params, the stream index);
        cached. A missing or stale stream index is logged (entries stay
        ``incomplete``: held under enforce)."""
        from .external_screen import screen_setup

        got = getattr(self, "_ext_setup", None)
        if got is None:
            path = str(getattr(self.rt.cfg, "external_screen_private", "") or "")
            got = screen_setup(path, hardened=True)
            if got.index_error:
                log.warning("lane B arch: external screen hardening: %s", got.index_error)
            self._ext_setup = got
        return got

    def _external_sha(self) -> str:
        """The screen identity of the once-per-entry log reuse."""
        if self._external_hardened():
            return self._external_setup().sha()
        return _params_sha(self._external_params()[0])

    def _external_params(self):
        """``(Params, extra registry paths)`` from the private params file;
        the public defaults when unset or unreadable (logged)."""
        from .external_screen import Params, load_params

        path = str(getattr(self.rt.cfg, "external_screen_private", "") or "")
        if not path:
            return Params(), []
        try:
            return load_params(path)
        except (OSError, ValueError, TypeError) as e:
            log.warning("lane B arch: external screen private params unreadable (%s); "
                        "public defaults", type(e).__name__)
            return Params(), []

    def _external_logged(self, registry_sha256: str, params=None) -> dict[str, dict]:
        """``{digest: record}`` of the FINAL screen lines (verdict not
        ``incomplete``) written with this registry: the verdict is fixed
        (the entry's files and the registry are content-addressed), so each
        entry is screened once."""
        from .external_screen import SHADOW_LOG

        out: dict[str, dict] = {}
        try:
            with open(self.cfg.work_dir / SHADOW_LOG, encoding="utf-8") as f:
                for ln in f:
                    try:
                        r = json.loads(ln)
                    except ValueError:
                        continue
                    rec = r.get("record") or {}
                    if params is not None and rec.get("params_sha") != self._external_sha():
                        continue
                    if rec.get("registry_sha256") == registry_sha256 and \
                            rec.get("verdict") in ("clear", "external_weights"):
                        out[str(r.get("digest"))] = rec
        except OSError:
            pass
        return out

    def _external_log(self, boundary: int, mode: str, e, rec: dict | None, why: str = "") -> None:
        if rec:
            rec = {**rec, "params_sha": self._external_sha()}
        """One line per screened entry in ``<work>/external_screen.jsonl``
        (the operator's record; never read by judging)."""
        from .external_screen import SHADOW_LOG

        row = {"ts": int(time.time()), "boundary": int(boundary), "mode": mode,
               "digest": e.entry_digest, "hotkey": e.hotkey, "reason": why,
               "record": rec or {}}
        try:
            path = self.cfg.work_dir / SHADOW_LOG
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, sort_keys=True) + "\n")
        except OSError as ex:
            log.warning("lane B arch: external screen log not written (%s)", type(ex).__name__)

    def external_screen(self, p: Prepared) -> list[str]:
        """The intake screen for EXTERNAL pretrained weights
        (:mod:`.external_screen`, ``[lane_b_arch] external_screen``; default
        ``off``: nothing runs). Every open entry (not the sitting king, no
        conclusive verdict) is screened ONCE per registry (the log's final
        line is reused). ``enforce`` at settlements >= ``external_screen_from``:
        a RULE 1 flag is refused here, before any eval-host call or pod (a
        ``refused`` ledger job, code :data:`.external_screen.CODE`, the record
        under ``external_screen``; uncharged unless ``external_screen_charged``)
        and the intake closes it. Otherwise (``shadow``, ``enforce`` before
        its ``*_from``, rules 2-3, a clear entry) the record is only attached
        to the entry's planned job (its unsigned ledger record, never a row).
        A timeout or fault never blocks the boundary: logged, the entry is
        judged as normal and screened again next boundary. Returns the
        refused job keys."""
        self._external_records = {}
        self._external_held = set()
        cfg = self.rt.cfg
        if str(getattr(cfg, "external_screen", "off") or "off") == "off" or (
                not p.entries and str(p.extra.get("kind")) != "arch"):
            return []
        from . import external_screen as X
        from .jobs import Ledger, job_key

        mode = X.mode_in_force(cfg, p.boundary)
        king, kind = str(p.extra["bar_digest"]), str(p.extra["kind"])
        try:
            reg = self._external_registry()
        except (OSError, ValueError) as ex:
            log.warning("lane B arch: external screen skipped (registry: %s)", type(ex).__name__)
            return []
        with self.access.lock:
            led = Ledger(self.access.state())
            refused = led.external_refused()
            # every revealed entry but the sitting king, INCLUDING ones with a
            # verdict not folded yet (owner 2027-01-01: "we don't want anyone
            # who has done this to be crowned"); each is screened once per
            # registry (the log's final line), so this costs nothing after
            todo = [e for e in p.entries
                    if e.entry_digest != king and e.entry_digest not in refused]
        king_dir = getattr(p.bar, "arch_dir", None) if kind == "arch" else None
        if not todo and king_dir is None:
            return []
        reveal = self._reveal_blocks()
        since = int(getattr(cfg, "external_screen_from", 0) or 0)
        done = self._external_logged(reg.sha256, self._external_params()[0])
        cache = str(getattr(cfg, "external_screen_cache_dir", "") or "") or \
            str(self.cfg.work_dir / X.CACHE_DIR)
        store = X.TensorStore(cache, max_bytes=int(getattr(cfg, "external_screen_cache_mb",
                                                           1536)) << 20)
        cap = float(getattr(cfg, "external_screen_entry_timeout_seconds", 300.0))
        prm, _extra = self._external_params()
        hk = {}
        if self._external_hardened():
            su = self._external_setup()
            hk = {"harden": su.harden, "stream_index": su.index}
        charged = bool(getattr(cfg, "external_screen_charged", False))
        out = []
        for e in todo:
            key = job_key(p.boundary, e.entry_digest, king)
            rec = done.get(e.entry_digest)
            if rec is None:
                # 2027-01-02: staged lazily within the entries budget; a stage
                # that does not fit is HELD (never screened clear, never judged,
                # uncharged) and staged again next boundary
                try:
                    self._stage(e.hotkey, e.entry_digest, e.entry_dir, keep=False)
                except Exception as ex:  # noqa: BLE001 — EntryDeferred or the vault
                    if not isinstance(ex, EntryDeferred):
                        log.warning("lane B arch: entry %s fetch skipped (%s)",
                                    e.entry_digest[:12], type(ex).__name__)
                    emit("external", "info", key, reason="entry_deferred", mode=mode)
                    self._external_held.add(e.entry_digest)
                    continue
                self._stage_pins = {e.entry_digest}
                try:
                    v = X.screen_entry(e.entry_dir, reg, store, digest=e.entry_digest,
                                       deadline=time.monotonic() + cap, params=prm, **hk)
                except X.ScreenTimeout:
                    why = "timeout"
                except Exception as ex:  # noqa: BLE001 — never blocks judging
                    log.warning("lane B arch: external screen of %s failed (%s: %s); judged "
                                "as normal", e.entry_digest[:12], type(ex).__name__, ex)
                    why = "error"
                else:
                    why = ""
                    rec = v.record(mode=mode)
                    self._external_log(p.boundary, mode, e, rec)
                finally:
                    self._stage_pins = set()
                if rec is None:
                    emit("external", "info", key, reason=why, mode=mode)
                    self._external_log(p.boundary, mode, e, None, why)
                    if hk and mode == "enforce":
                        # hardened: an unscreened entry is HELD (not judged this
                        # boundary; screened again at the next)
                        self._external_held.add(e.entry_digest)
                    continue
            rec = {**rec, "mode": mode}
            r1 = rec.get("rule1") or {}
            nums = {"verdict": rec.get("verdict", ""), "why": "+".join(r1.get("why") or []) or "-",
                    "matched": r1.get("matched_entry_elems", 0),
                    "rule2": int(bool((rec.get("rule2") or {}).get("flagged"))),
                    "rule3": int(bool((rec.get("rule3") or {}).get("flagged")))}
            if hk and mode == "enforce" and not r1.get("flagged") and \
                    rec.get("verdict") == "incomplete":
                self._external_held.add(e.entry_digest)
            if not (mode == "enforce" and r1.get("flagged")):
                self._external_records[e.entry_digest] = rec
                flagged = r1.get("flagged") or nums["rule2"] or nums["rule3"]
                emit("external", "shadow" if flagged else "ok", key, mode=mode, **nums)
                continue
            # charged only when the knob is on AND the entry was revealed at or
            # after the activation boundary (an unknown reveal block: uncharged)
            rb = int(reveal.get(e.entry_digest) or 0)
            ch = bool(charged and rb and rb >= since)
            rec = {**rec, "code": X.CODE, "refused": True, "charged": ch, "reveal_block": rb}
            with self.access.lock:
                led = Ledger(self.access.state())
                keys = self._external_bar(led, e, key, kind, rec, X.CODE)
                if keys:
                    self.v._persist_lane_b()
            if not keys:
                continue
            emit("external", "fail", key, code=X.CODE, charged=int(ch), barred=len(keys), **nums)
            log.warning("lane B arch: %s REFUSED (%s, %s): %s", e.entry_digest[:12], X.CODE,
                        "charged" if ch else "uncharged", nums["why"])
            out.extend(keys)
        if king_dir is not None:
            self._external_king(p, X, reg, store, prm, king, king_dir, mode, done, cap)
        return out

    def _external_king(self, p, X, reg, store, prm, king: str, king_dir, mode: str,
                       done: Mapping, cap: float) -> None:
        """The SITTING arch king, screened once (record only: a flagged king
        is a CRIT line for the owner; vacating it is the owner's decision)."""
        rec = done.get(king)
        e = SimpleNamespace(entry_digest=king, hotkey=str(getattr(p, "king_hotkey", "") or ""))
        if rec is None:
            try:
                hk = {}
                if self._external_hardened():
                    su = self._external_setup()
                    hk = {"harden": su.harden, "stream_index": su.index}
                v = X.screen_entry(king_dir, reg, store, digest=king,
                                   deadline=time.monotonic() + cap, params=prm, **hk)
            except Exception as ex:  # noqa: BLE001 — never blocks judging
                log.warning("lane B arch: external screen of the king failed (%s)",
                            type(ex).__name__)
                return
            rec = v.record(mode=mode)
            self._external_log(p.boundary, mode, e, rec, "king")
        if (rec.get("rule1") or {}).get("flagged"):
            emit("external", "fail", f"king:{king[:16]}", role="king", code=X.CODE)
            log.critical("lane B arch: the SITTING king %s carries external pretrained weights "
                         "(%s); not vacated automatically: owner decision", king[:12], X.CODE)

    @staticmethod
    def _external_bar(led, e, key: str, kind: str, rec: dict, code: str) -> list:
        """Close EVERY challenger job of ``e`` (called under the lane B lock):
        a judged, not yet folded verdict is barred (it never folds, so it is
        never crowned or paid), a queued / failed job is refused, and when
        none of its jobs is refused this boundary's job is created refused.
        A running job is left to finish: its verdict is barred at the fold
        (:meth:`.jobs.Ledger.to_fold`). Returns the keys closed."""
        from .jobs import LedgerError

        out = []
        for k2, j2 in sorted(led.jobs.items()):
            if j2.get("role") or j2.get("entry_digest") != e.entry_digest:
                continue
            try:
                if j2["status"] == "judged":
                    led.bar_external(k2, code)
                elif j2["status"] in ("queued", "failed"):
                    led.refuse(k2, code)            # the typed code only, no numbers
                else:
                    continue
            except LedgerError:
                continue
            j2["external_screen"] = dict(rec)
            out.append(k2)
        if not any(j.get("status") == "refused" and (j.get("external_screen") or {})
                   .get("refused") for j in led.jobs.values()
                   if j.get("entry_digest") == e.entry_digest and not j.get("role")):
            job = led.ensure(key, hotkey=e.hotkey, coldkey=e.coldkey, uid=e.uid,
                             reveal_ts=e.reveal_ts, king_kind=kind)
            if job["status"] in ("queued", "failed"):
                led.refuse(key, code)
                job["external_screen"] = dict(rec)
                out.append(key)
            else:
                log.warning("lane B arch: %s carries external weights; its job %s is %s "
                            "(barred at the fold)", e.entry_digest[:12], key[:24], job["status"])
        return out

    def _reveal_blocks(self) -> dict[str, int]:
        """``{digest: reveal block}`` from the intake queue ({} unreadable)."""
        from .intake import QUEUE_FILENAME

        try:
            doc = json.loads((self.cfg.intake_state_dir / QUEUE_FILENAME).read_text(
                encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return {str(r.get("digest")): int(r.get("reveal_block") or 0)
                for r in doc.get("entries") or [] if r.get("digest")}

    def _stage_candidates(self, p: Prepared, jobs: list) -> tuple[list, Prepared]:
        """2027-01-02: each candidate's files, staged now within the entries
        budget (kept for the rest of the boundary: its job reads them). A
        candidate that does not fit is DEFERRED: no job, no host call, never
        charged; it is planned again next boundary. Returns the jobs + the
        Prepared without the deferred entries."""
        by = {e.entry_digest: e for e in p.entries}
        want = [c["entry_digest"] for c in jobs if not c.get("defence")]
        # every candidate already cached is protected before any stage evicts
        self._stage_keep |= {d for d in want
                             if d in by and (Path(by[d].entry_dir) / "entry.json").is_file()}
        drop: set[str] = set()
        for d in want:
            e = by.get(d)
            if e is None:
                continue
            try:
                self._stage(e.hotkey, d, e.entry_dir)
            except EntryDeferred:
                drop.add(d)
            except Exception as ex:  # noqa: BLE001 — this settlement only (as before)
                log.warning("lane B arch: entry %s fetch skipped (%s)", d[:12],
                            type(ex).__name__)
                drop.add(d)
        if not drop:
            return jobs, p
        emit("dispatch", "info", "", boundary=p.boundary, reason="entries_deferred",
             deferred=len(drop))
        self._stage_held |= drop
        return ([c for c in jobs if c.get("defence") or c["entry_digest"] not in drop],
                dc_replace(p, entries=[e for e in p.entries if e.entry_digest not in drop]))

    def external_while_paused(self, boundary: int) -> list[str]:
        """``judging_paused`` does not hold the screen (owner 2027-01-01: the
        screen is the precondition for unpausing): the boundary's entries are
        prepared (vault fetches only: no pod, no eval-host call) and screened,
        so a refusal is in the ledger BEFORE the first unpaused planning. Any
        fault is logged; the pause path never fails on it."""
        if str(getattr(self.rt.cfg, "external_screen", "off") or "off") == "off":
            return []
        try:
            self._stage_reset()
            p = self.prepare(boundary, self.chain_factory())
            return self.external_screen(p) if p is not None else []
        except Exception as ex:  # noqa: BLE001 — the pause path never fails
            log.warning("lane B arch: external screen while paused skipped (%s: %s)",
                        type(ex).__name__, ex)
            return []

    def _external_attach(self, st, keys: Sequence[str]) -> None:
        """The screen's record on each planned challenger job (its unsigned
        ledger record; never a row, a receipt or a signed field). Called
        under the lane B lock."""
        recs = getattr(self, "_external_records", None) or {}
        if not recs:
            return
        for k in keys:
            j = st.arch_jobs.get(k)
            if j is None or j.get("role"):
                continue
            rec = recs.get(str(j.get("entry_digest")))
            if rec is not None:
                j["external_screen"] = dict(rec)

    def _lineage_ensure(self, m) -> bool:
        """The lineage rule's file hook: a cached entry, else fetched from
        the private vault (streamed); False = not available (that model is
        listed ``unchecked``, never flagged on)."""
        if m.weights.is_file():
            return True
        if m.role != "entry" or not m.hotkey or self.arch_vault is None:
            return False
        try:
            self._stage(m.hotkey, m.digest, m.dir, keep=False)
        except EntryDeferred:
            return False               # recorded: the entry under check is held
        except Exception as e:  # noqa: BLE001 — this settlement only
            log.warning("lane B arch: lineage fetch of %s skipped (%s)", m.digest[:12],
                        type(e).__name__)
            return False
        return m.weights.is_file()

    def lineage_mode(self) -> str:
        from .config import lineage_mode_in_force

        return lineage_mode_in_force(self.rt.cfg)

    def _lineage_inputs(self, p: Prepared, entries) -> tuple | None:
        """``(pool by digest, pool, base, kings, todo)`` for the lineage
        rule, or None (no queue / nothing to check). ``todo`` = the entries
        of ``entries`` that are open (not the sitting king, no conclusive
        verdict, in the intake queue)."""
        from . import lineage as L
        from .intake import QUEUE_FILENAME
        from .jobs import Ledger

        try:
            pool = L.pool_from_queue(self.cfg.intake_state_dir / QUEUE_FILENAME,
                                     self.cfg.work_dir / "entries")
        except (OSError, ValueError) as e:
            log.warning("lane B arch: lineage skipped (queue unreadable: %s)", type(e).__name__)
            return None
        if not pool:
            return None
        by_digest = {m.digest: m for m in pool}
        king = str(p.extra["bar_digest"])
        base_digest = str(getattr(p.bar, "reference_digest", "") or p.bar.lane_d_digest or "")
        base = [L.Model(digest=base_digest, dir=Path(p.bar.lane_d_dir), role="reference",
                        label=str(getattr(p.bar, "reference_label", "") or "base"))] \
            if base_digest and p.bar.lane_d_dir else []
        with self.access.lock:
            st = self.access.state()
            led = Ledger(st)
            kings = L.kings_from_state(st)
            todo = [e for e in entries
                    if e.entry_digest != king and not led.entry_done(e.entry_digest, king)
                    and e.entry_digest in by_digest]
        return (by_digest, pool, base, kings, todo) if todo else None

    def _lineage_check(self, L, model, pool, base, kings, cache):
        """One entry's pass under the per-entry time cap; ``(verdict, "")``
        or ``(None, reason)`` on a timeout / error (logged; the entry is
        judged as normal). Kings vacated as derived from private are private
        to the entry they copied (owner 2026-12-27, ``vacated``)."""
        cfg = self.rt.cfg
        cap = float(getattr(cfg, "lineage_entry_timeout_seconds", 300.0))
        try:
            with self.access.lock:
                vacated = L.vacated_from_state(self.access.state())
            return L.check_lineage(model, pool, base, kings, vacated=vacated,
                                   max_rel_l2=float(cfg.lineage_max_rel_l2),
                                   ratio=float(cfg.lineage_ratio), cache=cache,
                                   ensure=self._lineage_ensure,
                                   deadline=time.monotonic() + cap,
                                   design_match=str(getattr(cfg, "lineage_design_match",
                                                            "all"))), ""
        except L.LineageTimeout:
            log.warning("lane B arch: lineage pass of %s hit its %gs cap; judged as normal",
                        model.digest[:12], cap)
            return None, "timeout"
        except Exception as ex:  # noqa: BLE001 — never blocks judging
            log.warning("lane B arch: lineage check of %s failed (%s: %s); judged as normal",
                        model.digest[:12], type(ex).__name__, ex)
            return None, "error"
        finally:
            with contextlib.suppress(OSError):
                cache.save()

    @staticmethod
    def _lineage_nums(v) -> dict:
        return {"d": "-" if v.distance is None else f"{v.distance:.4f}",
                "d_public": "-" if v.public_distance is None else f"{v.public_distance:.4f}",
                "public": v.public[:16], "public_finetune": int(v.public_finetune),
                "max_rel_l2": v.max_rel_l2, "ratio": v.ratio, "unchecked": len(v.unchecked)}

    def _lineage_log(self, boundary: int, mode: str, e, v, verdict: str) -> None:
        """One line per checked entry in ``<work>/lineage_shadow.jsonl`` (the
        operator's record of what the rule saw; never read by judging)."""
        from . import lineage as L

        row = {"ts": int(time.time()), "boundary": int(boundary), "mode": mode,
               "digest": e.entry_digest, "hotkey": e.hotkey, "coldkey": e.coldkey,
               "verdict": verdict}
        if v is not None:
            row.update(parent=v.parent, via=v.via, parent_d=v.distance, public=v.public,
                       public_d=v.public_distance, public_finetune=v.public_finetune,
                       design_match=list(v.design_match), design_shared=list(v.design_shared),
                       init_sha=v.design_files.get("model/__init__.py", ""),
                       config_sha=v.design_files.get("config.json", ""),
                       max_rel_l2=v.max_rel_l2, ratio=v.ratio, unchecked=len(v.unchecked))
        try:
            path = self.cfg.work_dir / L.SHADOW_LOG
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, sort_keys=True) + "\n")
        except OSError as ex:
            log.warning("lane B arch: lineage log not written (%s)", type(ex).__name__)

    def _lineage_logged(self) -> set[str]:
        """Digests that already have a final line (any verdict, nothing
        unchecked) in the shadow log: the verdict cannot change (the earlier
        entries and the kings crowned by its reveal are fixed), so each entry
        is checked once, not every settlement. One exception (owner
        2026-12-27): a line whose nearest public model is a king vacated as
        derived from private is not final when it was written before this
        rule (no ``via`` field: it read the vacated king as public; the live
        f94f4ce3 line) or at / before the vacate (its ``settlement``): the
        entry is checked again, once. A later line naming such a king is
        final (the king is public only once its victim is)."""
        from . import lineage as L
        from .jobs import lineage_key

        with self.access.lock:
            st = self.access.state()
            vacated_at = {k: int((st.arch_jobs.get(lineage_key(k)) or {}).get("settlement") or 0)
                          for k in L.vacated_from_state(st)}
        out: set[str] = set()
        try:
            with open(self.cfg.work_dir / L.SHADOW_LOG, encoding="utf-8") as f:
                for ln in f:
                    try:
                        r = json.loads(ln)
                    except ValueError:
                        continue
                    pub = str(r.get("public") or "")
                    if pub in vacated_at and ("via" not in r or int(r.get("boundary") or 0)
                                              <= vacated_at[pub]):
                        continue                  # it read a vacated king as public
                    if r.get("verdict") in FINAL_VERDICTS and not r.get("unchecked"):
                        out.add(str(r.get("digest")))
        except OSError:
            pass
        return out

    def _lineage_report(self, p: Prepared, mode: str, e, key: str, v) -> None:
        """Log a verdict that is not acted on (event + shadow log)."""
        verdict = v.verdict
        if verdict == "refuse":
            verdict = "shadow_refuse"                 # shadow mode: what enforce would do
        nums = self._lineage_nums(v)
        if verdict == "clear":
            emit("lineage", "ok", key, mode=mode, **nums)
        else:
            emit("lineage", "shadow", key, mode=mode, verdict=verdict, parent=v.parent[:16],
                 design_match="+".join(v.design_match) or "-", **nums)
        self._lineage_log(p.boundary, mode, e, v, verdict)

    def lineage_refuse(self, p: Prepared) -> list[str]:
        """``enforce`` mode (owner 2026-12-26, rule B): refuse every open
        entry DERIVED from an earlier, other-coldkey entry that was not public
        at its reveal AND carrying that entry's PRIVATE ``config.json`` or
        ``model/__init__.py`` (:func:`.lineage.check_lineage`,
        ``Verdict.enforce``). A refused entry gets a ``refused`` ledger job
        (code :data:`.lineage.CODE`, the numbers under ``lineage``): it is
        never planned, rented for, judged or paid, and the intake closes it.
        Every other verdict (``shadow_private``, ``shadow_public_finetune``,
        ``clear``) is only logged. Runs before any eval-host call; each entry
        is checked once (its verdict is fixed) under the per-entry time cap,
        and a timeout or fault never blocks the boundary (the entry is judged
        as normal). Returns the refused job keys. Not ``enforce``: nothing."""
        if self.lineage_mode() != "enforce" or not p.entries:
            return []
        from . import lineage as L
        from .jobs import Ledger, LedgerError, job_key

        got = self._lineage_inputs(p, p.entries)
        if got is None:
            return []
        by_digest, pool, base, kings, todo = got
        done = self._lineage_logged()
        todo = [e for e in todo if e.entry_digest not in done]
        king, kind = str(p.extra["bar_digest"]), str(p.extra["kind"])
        cache = L.PairCache(self.cfg.work_dir / L.CACHE_FILE)
        out = []
        for e in todo:
            key = job_key(p.boundary, e.entry_digest, king)
            self._stage_pins = {e.entry_digest}
            try:
                v, why = self._lineage_check(L, by_digest[e.entry_digest], pool, base, kings,
                                             cache)
            finally:
                self._stage_pins = set()
            short = sorted(set(getattr(v, "unchecked", None) or ()) & set(self._stage_deferred))
            if short:
                # 2027-01-02: a model the check needs did not fit the entries
                # budget: never a verdict (it would read as clear); the entry
                # is held this boundary, uncharged, and checked again next
                self._stage_held.add(e.entry_digest)
                emit("lineage", "info", key, reason="entry_deferred", mode="enforce",
                     deferred=len(short))
                continue
            if v is None:
                emit("lineage", "info", key, reason=why, mode="enforce")
                self._lineage_log(p.boundary, "enforce", e, None, why)
                continue
            if not v.enforce:
                self._lineage_report(p, "enforce", e, key, v)
                continue
            nums = self._lineage_nums(v)
            rec = v.record()
            with self.access.lock:
                led = Ledger(self.access.state())
                job = led.ensure(key, hotkey=e.hotkey, coldkey=e.coldkey, uid=e.uid,
                                 reveal_ts=e.reveal_ts, king_kind=kind)
                if job["status"] not in ("queued", "failed"):
                    log.warning("lane B arch: %s is derived from %s but its job is %s; "
                                "left as it is", e.entry_digest[:12], v.parent[:12],
                                job["status"])
                    continue
                try:
                    led.refuse(key, L.CODE)
                except LedgerError:
                    continue
                job["lineage"] = rec
                self.v._persist_lane_b()
            emit("lineage", "fail", key, code=L.CODE, parent=v.parent[:16],
                 design_match="+".join(v.design_match),
                 identical_tensors=rec["evidence"].get("identical_tensors"), **nums)
            self._lineage_log(p.boundary, "enforce", e, v, "refused")
            log.warning("lane B arch: %s REFUSED (%s): d %.4f to private %s (its %s), nearest "
                        "public %s d %s", e.entry_digest[:12], L.CODE, v.distance,
                        v.parent[:12], "+".join(v.design_match), v.public[:12] or "none",
                        nums["d_public"])
            out.append(key)
        return out

    def lineage_king(self, p: Prepared) -> bool:
        """Owner 2026-12-26 (rule B, retrospective): the SITTING arch king
        judged at its own reveal (parents revealed before it that were
        private then, :func:`.lineage.check_lineage`). Refused under rule B
        and ``enforce`` + ``lineage_vacate_king``: the vacate is RECORDED in
        the ledger (:meth:`.jobs.Ledger.record_lineage_vacate`); the next fold
        reads it (:func:`.crown.vacate_reason` ``derived_from_private``),
        pops the slot through the existing vacate path and voids the parent's
        verdicts against this king (:func:`.crown.void_victim`). Otherwise it
        is only logged (``would_vacate``). Returns True when a vacate was
        recorded now (the caller re-prepares: the bar is then the reference).
        Never raises; a timeout / fault leaves the king as it is."""
        mode = self.lineage_mode()
        if mode == "off" or p.extra.get("kind") != "arch":
            return False
        from . import lineage as L
        from .jobs import Ledger, lineage_key

        king = str(p.extra["bar_digest"])
        with self.access.lock:
            st = self.access.state()
            if lineage_key(king) in st.arch_jobs:
                return False                          # already recorded
            win = st.wins.get("arch")
        try:
            from .intake import QUEUE_FILENAME

            pool = L.pool_from_queue(self.cfg.intake_state_dir / QUEUE_FILENAME,
                                     self.cfg.work_dir / "entries")
        except (OSError, ValueError):
            return False
        model = next((m for m in pool if m.digest == king), None)
        if model is None or win is None:
            return False
        base_digest = str(getattr(p.bar, "reference_digest", "") or p.bar.lane_d_digest or "")
        base = [L.Model(digest=base_digest, dir=Path(p.bar.lane_d_dir), role="reference",
                        label=str(getattr(p.bar, "reference_label", "") or "base"))] \
            if base_digest and p.bar.lane_d_dir else []
        with self.access.lock:
            kings = L.kings_from_state(self.access.state())
        cache = L.PairCache(self.cfg.work_dir / L.CACHE_FILE)
        v, why = self._lineage_check(L, model, pool, base, kings, cache)
        key = lineage_key(king)
        who = SimpleNamespace(entry_digest=king, hotkey=model.hotkey, coldkey=model.coldkey)
        if v is None:
            emit("lineage", "info", key, reason=why, role="king")
            return False
        logged = self._lineage_king_logged()
        if not v.enforce:
            if (king, "king_clear") not in logged:
                emit("lineage", "ok", key, role="king", **self._lineage_nums(v))
                self._lineage_log(p.boundary, mode, who, v, "king_clear")
            return False
        nums = self._lineage_nums(v)
        act = mode == "enforce" and bool(getattr(self.rt.cfg, "lineage_vacate_king", False))
        if not act:
            if (king, "would_vacate") not in logged:
                emit("lineage", "shadow", key, role="king", verdict="would_vacate",
                     parent=v.parent[:16], design_match="+".join(v.design_match), **nums)
                self._lineage_log(p.boundary, mode, who, v, "would_vacate")
                log.warning("lane B arch: sitting king %s WOULD be vacated (derived from "
                            "private %s, its %s); lineage_vacate_king is off", king[:12],
                            v.parent[:12], "+".join(v.design_match))
            return False
        with self.access.lock:
            led = Ledger(self.access.state())
            led.record_lineage_vacate(king, settlement=p.boundary, hotkey=model.hotkey,
                                      coldkey=model.coldkey, uid=int(win.uid),
                                      reveal_ts=model.reveal_ts, record=v.record())
            self.v._persist_lane_b()
        emit("lineage", "fail", key, role="king", verdict="vacate", code=L.CODE,
             parent=v.parent[:16], design_match="+".join(v.design_match), **nums)
        self._lineage_log(p.boundary, mode, who, v, "vacate")
        log.warning("lane B arch: sitting king %s is VACATED at the next fold (derived from "
                    "private %s, its %s, d %.4f); the bar is the reference", king[:12],
                    v.parent[:12], "+".join(v.design_match), v.distance)
        return True

    def _lineage_king_logged(self) -> set[tuple[str, str]]:
        from . import lineage as L

        out: set[tuple[str, str]] = set()
        try:
            with open(self.cfg.work_dir / L.SHADOW_LOG, encoding="utf-8") as f:
                for ln in f:
                    try:
                        r = json.loads(ln)
                    except ValueError:
                        continue
                    if r.get("verdict") in KING_VERDICTS:
                        out.add((str(r.get("digest")), str(r.get("verdict"))))
        except OSError:
            pass
        return out

    def lineage_shadow(self, p: Prepared) -> threading.Thread | None:
        """``shadow`` mode (owner 2026-12-26 "let's shadow it a few days"):
        the same pass as ``enforce`` on the open entries, on its OWN low-priority thread
        (never the dispatcher's, so it never blocks or delays a duel), one
        at a time, each under the per-entry time cap. It only logs: event
        ``stage=lineage status=shadow`` with the full numbers (verdict
        ``shadow_refuse`` = what ``enforce`` would refuse) and one line in
        ``<work>/lineage_shadow.jsonl`` per entry (each entry once). It never
        writes the ledger: every entry is judged as normal. Returns
        the thread (None = nothing to do or a pass still running)."""
        if self.lineage_mode() != "shadow" or not p.entries:
            return None
        if self._lineage_thread is not None and self._lineage_thread.is_alive():
            return None                            # the previous pass is still going
        got = self._lineage_inputs(p, p.entries)
        if got is None:
            return None
        by_digest, pool, base, kings, todo = got
        done = self._lineage_logged()
        todo = [e for e in todo if e.entry_digest not in done]
        if not todo:
            return None
        king = str(p.extra["bar_digest"])

        def run() -> None:
            from . import lineage as L
            from .jobs import job_key

            with contextlib.suppress(OSError, AttributeError):
                os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 19)
            cache = L.PairCache(self.cfg.work_dir / L.CACHE_FILE)
            for e in todo:
                key = job_key(p.boundary, e.entry_digest, king)
                v, why = self._lineage_check(L, by_digest[e.entry_digest], pool, base, kings,
                                             cache)
                if v is None:
                    emit("lineage", "info", key, reason=why, mode="shadow")
                    self._lineage_log(p.boundary, "shadow", e, None, why)
                    continue
                self._lineage_report(p, "shadow", e, key, v)

        def safe() -> None:
            try:
                run()
            except Exception as ex:  # noqa: BLE001 — a shadow pass never matters to judging
                log.warning("lane B arch: lineage shadow pass failed (%s: %s)",
                            type(ex).__name__, ex)

        t = threading.Thread(target=safe, name=f"laneb-lineage-{p.boundary}", daemon=True)
        self._lineage_thread = t
        t.start()
        return t

    # ── the disguise retro replay (owner 2026-12-28 ~23:40, .disguise) ──

    def _reference_digest(self) -> str:
        from .config import reference_digest

        pinned = getattr(self.rt.cfg, "reference", None)
        return reference_digest(pinned) if pinned else ""

    def disguise_retro(self, boundary: int, chain, p: Prepared | None, *,
                       paused: bool = False) -> dict | None:
        """The retro replay at this boundary (:mod:`.disguise`). ``enforce``:
        the run record is written at the first enforce boundary and, while it
        is ``testing``, the replay runs (ONE judge pod) until it is complete;
        the complete outcome is ``decided`` (the next fold applies it).
        ``shadow``: once (then every ``disguise_retro_shadow_every``), the
        outcome is only logged and written beside the state. Never raises;
        returns the record written (None when nothing ran)."""
        from ..shared import disguise as SD
        from . import disguise as DR

        cfg = self.rt.cfg
        m = DR.mode(cfg)
        if m == "off":
            return None
        rec = None
        at_wall, n, wall = False, 0, 0
        saved = pre_out = None
        try:
            ref = self._reference_digest()
            if not ref:
                log.warning("lane B arch: disguise retro needs a pinned reference (the genesis "
                            "bar); not run")
                return None
            # re-audit 5: the wall is sized so the attempt cap is reachable
            # (one try per boundary), and never fires while a live retro pod
            # is inside its own bound (H1)
            wall = max(int(getattr(cfg, "disguise_retro_max_boundaries", 4) or 4),
                       int(getattr(cfg, "disguise_retro_max_attempts", 8) or 8) + 1)
            if m == "enforce":
                with self.access.lock:
                    st = self.access.state()
                    run = DR.begin(st, settlement=int(boundary), genesis=ref)
                    if run.get("state") != DR.TESTING:
                        self.v._persist_lane_b()
                        return None
                    # re-audit 4: the global backstop, apart from every counter;
                    # re-audit 5 (M2): a paused boundary never moves it
                    n = DR.wall_steps(run, int(boundary), record=not paused)
                    self.v._persist_lane_b()
                    # re-audit 6 (M-B3): a finished result persisted by its
                    # thread survives a restart
                    saved = run.get(RETRO_OUT_KEY) if self._retro_bg is None else None
                at_wall = n >= wall
                bg = self._retro_bg
                # re-audit 6 (M-B1): ONE liveness read (a thread ending between
                # two reads never sends a finished result to the wall)
                alive = bg is not None and bg["thread"].is_alive()
                finished = (bg is not None and not alive) or isinstance(saved, Mapping)
                # re-audit 5 (H1): a finished result is always read first (a
                # king's own fault in it is applied)
                live = alive and not self._retro_overdue(bg)
                if at_wall and not finished and not live:
                    # re-audit 6 (M-B1): a result the stopped thread finished
                    # inside the join is read, never discarded
                    late = self._retro_stop()
                    if not (isinstance(late, Mapping) and late.get("state") == SD.COMPLETE):
                        return self._retro_wall(int(boundary), n, wall)
                    pre_out = dict(late)
            elif not DR.shadow_retro_due(self.rt.state_dir, int(boundary),
                                         int(cfg.disguise_retro_shadow_every)):
                return None
            elif DR.shadow_wall_steps(self.rt.state_dir, int(boundary)) >= wall:
                log.error("laneb_disguise_retro_stuck boundary=%s cause=wall (shadow): the "
                          "shadow run ends with every original verdict", boundary)
                DR.shadow_retro_done(self.rt.state_dir, int(boundary))
                return None
            with self.access.lock:
                snap = copy.deepcopy(self.access.state())
            crowns = DR.crown_chain(snap, genesis=ref)
            if not crowns:
                out = {"state": SD.COMPLETE, "survivor": ref, "steps": [], "passed": [],
                       "failed": [], "crowns": [], "vacates": [], "genesis": ref}
            elif pre_out is not None:
                out = pre_out
            elif isinstance(saved, Mapping):
                out = dict(saved)               # re-audit 6 (M-B3): after a restart
            else:
                if p is None and not self._retro_bg_alive():
                    p = self.prepare(int(boundary), chain, force=True)
                out = self._retro_call(p, snap, crowns, ref, m)
            rec = {"schema": DR.RETRO_SCHEMA, "mode": m, "boundary": int(boundary), **out}
            try:
                DR.log_retro(int(boundary), m, out)
            except Exception as e:  # noqa: BLE001 — re-audit 5: a log never drops a result
                log.warning("lane B arch: disguise retro log failed: %s", type(e).__name__)
            DR.write_retro_record(self.rt.state_dir, int(boundary), rec)
            if m == "shadow" and out.get("state") == SD.COMPLETE:
                # 2026-12-29 dry run: only a complete run counts (a failed first
                # shadow retro is retried at the next boundary)
                DR.shadow_retro_done(self.rt.state_dir, int(boundary))
            if m == "enforce":
                with self.access.lock:
                    st = self.access.state()
                    if out.get("cause") != "running":
                        (DR.run_record(st) or {}).pop(RETRO_OUT_KEY, None)   # read once
                    if out.get("state") == SD.COMPLETE:
                        try:
                            DR.decide(st, settlement=int(boundary), outcome=out)
                            emit("dispatch", "info", DR.RUN_KEY, retro="decided",
                                 survivor=str(out["survivor"])[:16],
                                 failed=len(out["failed"]))
                        except ValueError as e:
                            # owner review 2026-12-29: nothing to restore: retried;
                            # re-audit N6: past the cap the slot REOPENS by rule
                            # (the survivor's crown cannot be restored), alerted
                            rec_ = DR.run_record(st) or {}
                            nu = int(rec_.get("undecidable_tries") or 0) + 1
                            rec_["undecidable_tries"] = nu
                            cap = int(getattr(self.rt.cfg, "disguise_retro_max_attempts", 8))
                            log.error("laneb_disguise_retro_undecidable %s tries=%d cap=%d",
                                      e, nu, cap)
                            if nu >= cap:
                                # re-audit 2 (M4): the record gap is ours: past the
                                # cap the STATUS QUO stands (the sitting king keeps
                                # the slot; nothing fails, nothing reopens)
                                DR.decide(st, settlement=int(boundary), outcome=out,
                                          status_quo=True)
                                log.error("laneb_disguise_retro_stuck cause=cap: survivor "
                                          "not restorable; the status quo stands")
                            else:
                                DR.note_try(st, settlement=int(boundary), why=str(e))
                    elif out.get("cause") == "running":
                        # re-audit 4 (L-2): the retro pod runs off the dispatcher
                        # thread; not a try (the wall bounds it; info, never a page)
                        log.info("lane B arch: disguise retro pod still running at %s",
                                 boundary)
                    elif out.get("cause") == "disk":
                        # re-audit N3 (#1162): the box disk is never a try (the
                        # wall still bounds the run); CRIT once per shortfall
                        from .service import _disk_crit

                        _disk_crit(str(out.get("why")))
                    else:
                        # re-audit N2: every incomplete retro is alerted; re-audit 2:
                        # past the cap the retro completes with the STATUS QUO
                        _retro_infra(st, boundary, str(out.get("why")), self.rt.cfg)
                    self.v._persist_lane_b()
                    still = (DR.run_record(st) or {}).get("state") == DR.TESTING
                if not still and m == "enforce":
                    # re-audit N3: a decided run's saved attempts are disk only
                    with contextlib.suppress(Exception):
                        self._retro_sweep()
                if still and out.get("cause") not in ("running", "disk"):
                    if at_wall:
                        # re-audit 5 (H1): the finished result was read and did
                        # not decide: the wall decides (no new run past it)
                        return self._retro_wall(int(boundary), n, wall)
                    if self._retro_async and crowns and p is not None:
                        # one try per boundary: the next attempt starts now
                        self._retro_call(p, snap, crowns, ref, m)
        except Exception as e:  # noqa: BLE001 — retried at the next boundary
            # re-audit 3 (H-C): an exception out of the retro is an infra try too
            # (the cap, the status quo, the alert), never a silent endless retry
            log.error("laneb_disguise_retro_stuck boundary=%s cause=exception %s: %s",
                      boundary, type(e).__name__, str(e)[:200])
            if m == "enforce":
                with contextlib.suppress(Exception), self.access.lock:
                    _retro_infra(self.access.state(), boundary,
                                 f"{type(e).__name__}: {e}", self.rt.cfg)
                    self.v._persist_lane_b()
                if at_wall:
                    with contextlib.suppress(Exception):
                        return self._retro_wall(int(boundary), n, wall)
        return rec

    def retro_hold(self) -> str | None:
        """``enforce`` with a pinned reference: why challenger jobs wait for
        the disguise retro (its run record's state: ``testing`` / ``decided``,
        ``testing`` before the first enforce boundary wrote it), or ``None``
        once a fold has APPLIED it (and always under off / shadow)."""
        from . import disguise as DR

        if DR.mode(self.rt.cfg) != "enforce" or not self._reference_digest():
            return None
        with self.access.lock:
            rec = DR.run_record(self.access.state())
        if rec is not None and rec.get("state") == DR.APPLIED:
            return None
        return DR.TESTING if rec is None else str(rec.get("state"))

    def retro_while_paused(self, boundary: int) -> dict | None:
        """The retro replay is EXEMPT from ``[lane_b_arch] judging_paused``
        (#1154): it is not a challenger job (no entry is judged, nothing is
        crowned by it; its outcome is applied by the fold, which a pause
        never blocks for a vacate / restore). The paused boundary calls this
        after :meth:`pause_boundary`; with the disguise off it reads nothing
        (a paused boundary still plans, rents and reads nothing)."""
        from . import disguise as DR

        if DR.mode(self.rt.cfg) == "off":
            return None
        return self.disguise_retro(int(boundary), self.chain_factory(), None, paused=True)

    def _retro_run(self, p: Prepared, snap, crowns: Sequence[Mapping], ref: str) -> dict:
        """Score every past king and the reference on fresh disguised copies
        and walk the chain (:func:`.disguise.replay`). Owner 2026-12-30 (lane
        B judging scales across pods): each king on its OWN judge pod, in
        parallel, up to ``max_parallel_pods`` pods (same copies, order,
        batches, hidden audit and per-king deadline on every pod, so each
        king's run is the one-pod run); the Timestral reference is forecast
        by the last pod. The box disk must hold every pod's reply before
        anything is rented (audit H1); the pods are rented first, the kings
        dealt to the pods obtained (audit M1, :meth:`_retro_rent`). An infra
        problem on ANY pod is ``{"state": "incomplete", "why"}`` (its siblings
        are terminated: one try, as before)."""
        import tempfile

        from ..shared import disguise as SD
        from . import disguise as DR
        from . import pod_scores as PS
        from .service import timestral_spec

        def incomplete(why: str) -> dict:
            return {"state": SD.INCOMPLETE, "survivor": None, "steps": [], "passed": [],
                    "failed": [], "why": why, "genesis": ref}

        # audit M7: an attempt a killed box left half-pulled can never be
        # rescued: its directory (up to ~20 GB) is removed first
        self._retro_sweep()
        # 2026-12-30 07:43 (the box OOM while scoring a finished retro reply):
        # a reply a killed box already pulled is scored, never re-run
        # (an exception is an infra try: the saved reply is tried again next
        # boundary; only a PROVEN mismatch falls through to a fresh pod run)
        try:
            rescued = self._retro_rescue(snap, crowns, ref)
        except PS.DiskShort as e:
            return {**incomplete(f"rescue disk: {e}"[:300]), "cause": "disk"}
        except Exception as e:  # noqa: BLE001 — ours: retried, the saved reply stays
            log.error("laneb_disguise_retro_rescue failed (%s: %s); retried next boundary",
                      type(e).__name__, str(e)[:200])
            return incomplete(f"rescue: {type(e).__name__}: {e}"[:300])
        if rescued is not None:
            return rescued
        b = self._retro_build(p, crowns, ref)
        if "state" in b:
            return b
        kings, crash, keep = b["kings"], b["crash"], b["keep"]
        hidden, commitment = b["hidden"], b["commitment"]
        key = f"disguise_retro:{p.boundary}"
        ctx = self.job_context(p, snap, [], [], None)
        tmp = Path(tempfile.mkdtemp(prefix="laneb_disguise_retro_", dir=str(self.cfg.work_dir)))
        disk = None
        pods: list = []
        try:
            kt = [(s, kd, a) for s, _d, kd, a in kings]
            seed = DR.seed_of(p.block_hash, p.boundary, "retro_order")
            common = DR.retro_common(tmp, windows=b["wins"], kings=kt, ctx=ctx, seed=seed)
            del b
            # owner 2026-12-30 (box memory): the copies live on the box disk
            # from here (the request's histories, their targets beside them)
            ordered = self._retro_spill(tmp / "common", common.pop("order"))
            hz = int(p.lane_d_cfg.horizon)
            # audit H1: every model the pods return (each king, the genesis
            # reference once, Timestral once) must fit on the box disk
            rows = DR.retro_rows(ordered, hz)
            disk = PS.DiskReservation(self.cfg.work_dir, key,
                                      PS.reply_bytes(rows, len(kings) + 2))
            if self._retro_cancelled() or not self._retro_testing():
                # re-audit 5 (M3): never rent after the wall decided
                return incomplete("cancelled: the retro is no longer testing")
            n = self._width(max(1, len(kings)))
            pods, why = self._retro_rent(p, key, n, kings, len(ordered))
            if why:
                return incomplete(why)
            shards = DR.retro_shard_requests(tmp, common, key=key, kings=kt, ctx=ctx,
                                             ref_dir=p.bar.lane_d_dir, seed=seed,
                                             shards=len(pods),
                                             timestral=timestral_spec(self.rt.cfg))
            res = self._retro_fanout(p, shards, pods, kings, ctx, ordered, rows)
            pods = []                                  # every pod's own finally ran
            if isinstance(res, str):
                return {**incomplete(res), "cause": "disk"} if res.startswith("disk") \
                    else incomplete(res)
            return self._retro_score(p, snap, crowns, ref, res, ordered, kings, crash, keep,
                                     hidden, commitment)
        except PS.DiskShort as e:
            # re-audit N3: the box disk is not a try (the wall still bounds the run)
            return {**incomplete(f"disk: {e}"[:300]), "cause": "disk"}
        except (PodInfraError, ValueError, OSError) as e:
            return incomplete(f"{type(e).__name__}: {e}"[:300])
        finally:
            for pod in pods:                           # rented, never handed to a shard
                self._retro_drop(pod, key)
            if disk is not None:
                disk.release()
            shutil.rmtree(tmp, ignore_errors=True)
            shutil.rmtree(self.cfg.work_dir / "retro_entries", ignore_errors=True)

    @staticmethod
    def _retro_spill(common: Path, order: Sequence[Mapping]) -> list:
        from . import pod_scores as PS

        return PS.spill(list(order), hist_npz=Path(common) / "histories.npz",
                        tgt_npz=Path(common) / "targets.npz", set_name="main")

    def _retro_sweep(self, boundary: int | None = None) -> None:
        """Audit M7 / re-audit N3 / audit 1163 LOW: remove the retro attempt
        dirs nothing can use any more: one a killed box left half-pulled (never
        rescuable), one older than the testing run's start, the rescue's
        scratch dirs, and, once the run's outcome has been APPLIED and at least
        one boundary has passed since (``boundary`` > ``applied_at``), every
        saved and every rejected (``rejected_*``) attempt dir. While a run is
        testing or decided-not-applied, a rescuable or rejected dir is kept."""
        from . import disguise as DR
        from .pod_job import REPLY_SCHEMA

        if self._retro_bg_alive() and self._my_bg() is None:
            # final audit HIGH-1: a background retro attempt (or rescue) is in
            # flight: its dir and its scratch are never swept under it
            return
        work = Path(self.cfg.work_dir)
        started = done = None
        with self.access.lock:
            rec = DR.run_record(self.access.state())
            if rec is not None and rec.get("state") == DR.TESTING:
                started = int(rec.get("started_at") or 0)
            elif rec is not None and rec.get("state") == DR.APPLIED:
                done = int(rec.get("applied_at") or 0)
        over = rec is None or (done is not None and boundary is not None
                               and int(boundary) > done)
        for d in sorted([*work.glob("laneb_disguise_retro_*"),
                         *work.glob("rejected_laneb_disguise_retro_*"),
                         *work.glob("laneb_retro_rescue_check_*"),
                         *work.glob("laneb_retro_rescue_t_*")]):
            if not d.is_dir():
                continue
            if d.name.startswith("laneb_retro_rescue_"):
                why = "rescue scratch"
            elif d.name.startswith("rejected_"):
                if not over:
                    continue                     # removed one boundary after the outcome
                why = "rejected"
            else:
                state, found = _attempt_state(d, REPLY_SCHEMA)
                if state == "unknown":
                    continue                     # final audit MED-1: never on a read error
                if state == "dead":
                    why = f"never rescuable ({found})"
                elif over:
                    why = "the run is applied"
                elif started is not None and found[0] < started:
                    why = "stale"                # a run that began after it cannot use it
                else:
                    continue                     # rescuable / kept until applied + 1
            size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
            shutil.rmtree(d, ignore_errors=True)
            log.warning("laneb_disguise_retro_sweep removed %s (%.1f GiB, %s)", d,
                        size / 2 ** 30, why)

    def _disk_hygiene(self, boundary: int | None = None) -> None:
        """Re-audit N3: at a boundary's start (no job of this process in
        flight): every ``laneb_arch_job_*`` temp dir a killed box left is
        removed, and the ``entries/`` cache is kept under
        :data:`ENTRIES_BUDGET_BYTES` by removing the least recently used
        entries but the sitting / restored king (:func:`entries_make_room`;
        a removed one is fetched again when a boundary needs it)."""
        work = Path(self.cfg.work_dir)
        for d in work.glob("laneb_arch_job_*"):
            if d.is_dir():
                shutil.rmtree(d, ignore_errors=True)
                log.warning("lane B arch: removed a stale job dir %s", d.name)
        if boundary is not None and not self._retro_bg_alive():
            # audit 1163 LOW: saved retro dirs go one boundary after the outcome;
            # final audit HIGH-1: never while a background retro is in flight
            with contextlib.suppress(Exception):
                self._retro_sweep(boundary)
        root = work / "entries"
        if not root.is_dir():
            return
        # 2027-01-02: an open entry is no longer kept past the budget (75 open
        # entries held 20 GiB): it is fetched again, lazily, when a boundary
        # needs it. The sitting / restored king never goes.
        with self.access.lock:
            keep = _king_digests(self.access.state(), self.rt.cfg.bar_fault_strikes,
                                 self._reference_digest())
        entries_make_room(root, 0, keep)

    def _retro_rent(self, p: Prepared, key: str, n: int, kings, n_windows: int
                    ) -> tuple[list, str]:
        """Audit M1: rent ``n`` retro pods at once; a failed rent is retried
        (:data:`RETRO_RENT_TRIES`, each with the provider's own offer wait).
        Fewer pods than ``n`` but at least half of them: the kings are dealt
        to the pods obtained (their TTL covers that many kings a pod); fewer
        than that: the pods obtained are terminated and the attempt is
        incomplete (one try). Returns ``(pods, why)``."""
        from . import pod_scores as PS
        from .service import TIMESTRAL_POD_MARGIN_S, timestral_allowance_s

        cfg = self.rt.cfg
        floor = max(1, -(-int(n) // 2))
        per = -(-max(1, len(kings)) // floor)          # kings a pod after a shrink
        ttl = retro_ttl_s(cfg, self.cfg, n_windows, per,
                          timestral_allowance_s(n_windows) + TIMESTRAL_POD_MARGIN_S,
                          PS.SCORE_TIMEOUT_S)
        kw = {"ttl_s": ttl} if "ttl_s" in inspect.signature(self.provider.rent).parameters \
            else {}
        errors: list[str] = []
        bg = self._my_bg()

        def cancelled() -> bool:
            # re-audit LOW: the wall's cancel reaches the rent threads too
            return (bg is not None and bg["cancel"].is_set()) or self._retro_cancelled() \
                or not self._retro_testing()

        def one(j: int):
            label = f"laneb-dretro-{hashlib.sha256(f'{key}|{j}'.encode()).hexdigest()[:10]}"
            for t in range(RETRO_RENT_TRIES):
                if cancelled():
                    return None
                try:
                    pod = self.provider.rent(sku=cfg.pod_sku, image=cfg.pod_image, label=label,
                                             **kw)
                except Exception as e:  # noqa: BLE001 — ours: retried, then fewer pods
                    errors.append(f"rent {j + 1}/{n} try {t + 1}: {type(e).__name__}")
                    continue
                try:
                    self._retro_pod(pod, alive=True)
                    emit("rent", "ok", key, sku=getattr(pod, "sku", "") or cfg.pod_sku, pod=j)
                except Exception as e:  # noqa: BLE001 — re-audit LOW: the pod is still ours
                    errors.append(f"record {j + 1}/{n}: {type(e).__name__}")
                return pod
            return None

        with ThreadPoolExecutor(max_workers=max(1, n),
                                thread_name_prefix="laneb-dretro-rent") as ex:
            got = [pod for pod in ex.map(one, range(n)) if pod is not None]
        if len(got) >= floor:
            if len(got) < n:
                log.warning("laneb_disguise_retro_pods %d of %d rented (%s): the kings are "
                            "dealt to %d pods", len(got), n, "; ".join(errors[-3:]), len(got))
            return got, ""
        for pod in got:
            self._retro_drop(pod, key)
        return [], (f"rent: {len(got)} of {n} pods (at least {floor}): "
                    + "; ".join(errors[-3:]))[:300]

    def _retro_drop(self, pod, key: str) -> None:
        try:
            self.provider.terminate(pod.pod_id)
            self._retro_pod(pod, alive=False)
            emit("terminate", "ok", key)
        except Exception as e:  # noqa: BLE001 — the startup sweep retries it
            emit("terminate", "fail", key, err=type(e).__name__)

    def _retro_fanout(self, p: Prepared, shards: Sequence[Mapping], pods: Sequence, kings, ctx,
                      ordered, rows: int) -> list[dict] | str:
        """Every shard on its rented pod at once (:meth:`_retro_shard`).
        Returns the shards' results in order, or why the attempt is
        incomplete: the first shard that failed (infra, a key mismatch, a
        cancel); the other shards' pods are then terminated at once (their
        results cannot complete this attempt). Audit M3: no pod gets the
        targets before EVERY pod's forecasts are pulled."""
        from . import disguise as DR

        bg = self._my_bg()
        stop = threading.Event()
        live = {pod.pod_id: pod for pod in pods}
        lock = threading.Lock()
        pulled = {"n": 0, "all": threading.Event(), "deadlines": {}, "of": len(shards)}

        def cancelled() -> bool:
            return stop.is_set() or (bg is not None and bg["cancel"].is_set()) \
                or (bg is None and self._retro_cancelled()) or not self._retro_testing()

        def on_pulled() -> None:
            with lock:
                pulled["n"] += 1
                if pulled["n"] == len(shards):
                    pulled["all"].set()

        digest_of = {s: d for s, d, _kd, _a in kings}
        emit("dispatch", "info", DR.RUN_KEY, boundary=p.boundary, retro_pods=len(shards),
             kings=len(kings))
        results: dict[int, dict] = {}
        errors: list[str] = []
        with ThreadPoolExecutor(max_workers=max(1, len(shards)),
                                thread_name_prefix="laneb-dretro-shard") as ex:
            futs = {ex.submit(self._retro_shard, p, sh, pod, ctx, ordered, digest_of, rows,
                              cancelled=cancelled, bg=bg, live=live, lock=lock,
                              on_pulled=on_pulled, all_pulled=pulled["all"],
                              stop=stop, pulled=pulled): sh["j"]
                    for sh, pod in zip(shards, pods, strict=True)}
            for f in as_completed(futs):
                j = futs[f]
                try:
                    results[j] = f.result()
                except Exception as e:  # noqa: BLE001 — ours: the attempt is incomplete
                    from .pod_scores import DiskShort

                    tag = "disk: " if isinstance(e, DiskShort) else ""
                    errors.append(f"{tag}pod {j + 1}/{len(shards)}: {type(e).__name__}: "
                                  f"{e}"[:300])
                    if not stop.is_set():
                        stop.set()
                        pulled["all"].set()           # release the waiters (no scoring)
                        self._retro_kill(live, lock)
        if errors:
            return errors[0]
        return [results[j] for j in sorted(results)]

    def _retro_kill(self, live: Mapping, lock) -> None:
        from . import disguise as DR

        with lock:
            pods = list(live.values())
        for pod in pods:
            try:
                self.provider.terminate(pod.pod_id)
                emit("terminate", "ok", DR.RUN_KEY, reason="retro_sibling_failed")
            except Exception as e:  # noqa: BLE001 — the shard's own finally retries it
                emit("terminate", "fail", DR.RUN_KEY, err=type(e).__name__)

    def _retro_shard(self, p: Prepared, sh: Mapping, pod, ctx, ordered, digest_of: Mapping,
                     rows: int, *, cancelled: Callable[[], bool], bg, live: dict, lock,
                     on_pulled: Callable[[], None], all_pulled, stop,
                     pulled: dict | None = None) -> dict:
        """One retro pod (rented by :meth:`_retro_rent`): push the release +
        its request, run (the reference, its kings; Timestral on the last
        pod), pull; then, once EVERY pod has pulled (audit M3; at most until
        the slowest sibling's deadline + :data:`RETRO_SCORE_SLACK_S`, re-audit
        N5), the pod scores its forecasts
        (:mod:`.pod_scores`, verified; best effort); scrub and terminate.
        Raises on anything that leaves it without a usable reply (ours: the
        attempt is incomplete)."""
        from . import disguise as DR
        from . import pod_scores as PS
        from .handshake import check_hello
        from .service import TIMESTRAL_POD_MARGIN_S

        cfg = self.rt.cfg
        d = Path(sh["dir"])
        key = str(sh["key"])
        box_s = DR.retro_pod_timeout_s(cfg, len(ordered), len(sh["kings"])) \
            + (float(sh["timestral"]["timeout_s"]) + TIMESTRAL_POD_MARGIN_S
               if sh["timestral"] else 0.0)
        tr = None
        try:
            if cancelled():
                raise RuntimeError("cancelled after the rental")
            tr = ctx.transport(pod)
            bundle, head = ctx.code_bundle()
            tr.push_code(bundle, head)
            check_hello(tr.hello(), expected_git_head=ctx.expected_git_head,
                        expected_package_hash=ctx.expected_package_hash, cfg=cfg,
                        expected_sku=getattr(pod, "sku", ""))
            tr.push_dir(d / "req", "req")
            if cancelled():
                raise RuntimeError("cancelled at the wall")
            # re-audit 3 (H-A) / 5 (H1): above every king's own deadline + the
            # reference (+ Timestral); the wall waits for a live pod inside it
            self._retro_bump(bg, box_s + RETRO_BOUND_MARGIN_S)
            if pulled is not None:
                with lock:            # re-audit N5: when this pod's reply is due at the latest
                    pulled["deadlines"][int(sh["j"])] = (time.monotonic() + box_s
                                                         + RETRO_PULL_ALLOWANCE_S)
            tr.run_job(timeout=box_s)
            # audit H1: this pod's reply still fits on the box disk
            n_models = len(sh["kings"]) + (int(sh["j"]) == 0) + bool(sh["timestral"])
            PS.check_free(self.cfg.work_dir, PS.reply_bytes(rows, n_models), f"pull {key}")
            tr.pull(d / "out")
            emit("pull", "ok", key)
            rep = json.loads((d / "out" / "reply.json").read_text(encoding="utf-8"))
            if rep.get("job_key") != key:
                raise ValueError("reply key mismatch")
            if rep.get("infra"):
                raise PodInfraError(f"pod infra: {str(rep['infra'])[:200]}")
            kings = [(s, str(digest_of[s])) for s, _kd, _a in sh["kings"]]
            on_pulled()
            scores = None
            # audit M3: the targets reach a pod only when no pod still forecasts
            if _wait_all_pulled(all_pulled, stop, pulled, lock) and not stop.is_set():
                scores = self._retro_pod_scores(tr, sh, d, ordered, kings,
                                                int(p.lane_d_cfg.horizon), pod)
            return {"j": int(sh["j"]), "out": d / "out", "rep": rep, "kings": kings,
                    "timestral": bool(sh["timestral"]), "scores": scores,
                    "sku": str(getattr(pod, "sku", "") or ""), "pod": pod}
        finally:
            # 2026-12-29 dry run: scrubbed first like every judge job (a failed
            # scrub never blocks the terminate)
            try:
                (tr if tr is not None else ctx.transport(pod)).scrub()
                emit("scrub", "ok", key)
            except Exception as e:  # noqa: BLE001 — the terminate still runs
                emit("scrub", "fail", key, err=type(e).__name__)
            self._retro_drop(pod, key)
            with lock:
                live.pop(pod.pod_id, None)

    def _retro_pod_scores(self, tr, sh: Mapping, d: Path, ordered, kings, horizon: int,
                          pod=None):
        """The shard's verified pod score table (its kings, the genesis
        reference on the first pod, Timestral on the last), or None (the box
        scores those forecasts itself, as before)."""
        from . import pod_scores as PS
        from .service import _place, pod_score_phase
        from .stats import LazyRows, window_shapes

        try:
            out = d / "out"
            shapes = window_shapes(ordered, horizon)
            keys = [f"{s}_q" for s, _d in kings]
            if int(sh["j"]) == 0:
                keys.append("ref_q")
            if sh["timestral"]:
                keys.append("tim_q")
            fcs, models = {}, []
            for k in keys:
                q = LazyRows.open(out / "forecasts.npz", k, shapes)
                if q is not None:
                    fcs[("main", k)] = q
                    models.append({"key": k})
            if not models:
                return None
            sd = d / "score"
            sd.mkdir(parents=True, exist_ok=True)
            _place(d.parent / "common" / "targets.npz", sd / "targets.npz")
            spec = json.loads((d / "req" / "request.json").read_text(encoding="utf-8"))
            sets = [PS.score_set("main", hist="histories.npz", targets="targets.npz",
                                 forecasts="forecasts.npz", windows=ordered,
                                 horizons=spec["horizons"], models=models,
                                 scaled=[True] * len(ordered))]
            table = pod_score_phase(tr, str(sh["key"]), d, sets, fcs, {"main": ordered})
        except Exception as e:  # noqa: BLE001 — never a verdict change: the box scores
            log.warning("laneb_pod_scores_rejected %s (%s: %s): the box scores it",
                        sh.get("key"), type(e).__name__, str(e)[:200])
            if pod is not None and str(e).startswith("verification") \
                    and PS.is_forgery(str(e)):
                from .service import quarantine

                quarantine(self.provider, pod, f"score table rejected: {e}", self.rt.cfg)
            return None
        emit("score", "ok", str(sh["key"]), vs="pod", entries=len(table))
        return table

    def _retro_bump(self, bg, seconds: float) -> None:
        """Re-audit 5 (H1): the retro's bound is the LATEST of its pods' own
        bounds (the wall waits for a live pod inside it)."""
        if bg is not None:
            with self._retro_lock:
                bg["bound_at"] = max(float(bg.get("bound_at") or 0.0),
                                     time.monotonic() + float(seconds))
        else:
            self._retro_bound(seconds)

    def _retro_build(self, p: Prepared, crowns: Sequence[Mapping], ref: str) -> dict:
        """The retro's disguised copies and its kings at ``p`` (deterministic in
        the boundary's block hash, the pinned registry and the crown chain):
        ``{"wins", "hidden", "commitment", "kings", "crash", "keep"}``, or an
        incomplete outcome (has ``"state"``)."""
        from ..shared import disguise as SD
        from . import disguise as DR
        from .artifact import ArtifactRefused, check_entry
        from .intake import fetch_entry

        cfg = self.rt.cfg

        def incomplete(why: str) -> dict:
            return {"state": SD.INCOMPLETE, "survivor": None, "steps": [], "passed": [],
                    "failed": [], "why": why, "genesis": ref}

        # owner 2026-12-29: the parents are ONLY lane D's public eval cut; the
        # request asks nothing else (2026-12-29 dry run, box memory: it pulled
        # the whole public half, 1.21 GB at public_windows 3000, to use none of it)
        req = self.host_request(p, [], public=False)
        if "dis_public" not in req:
            return incomplete("no lane D public parents (no lane D public indexes)")
        # reaudit 1159f M-B2: the bound covers this host call's own lock wait
        self._retro_bump(self._my_bg(), self._host_call_s())
        reply, arrays = self.host.windows(req)
        if reply.get("dis_public") is None:
            return incomplete("the eval host served no dis_public (sync its code)")
        why = public_fixed_problem(req, reply)
        if why:
            return incomplete(why)
        pool = dis_public_windows(reply, arrays)
        del reply, arrays
        # owner 2026-12-31: disguise_public_k of the families (the boundary's draw)
        fams = DR.job_families(cfg, p.block_hash)
        # owner 2026-12-29 ~13:00: disguise_retro_seeds salted seeds of private
        # transforms; the registry is FROZEN for the retro (owner review)
        from ..shared import disguise_hidden as HD

        hidden, why = HD.plan(cfg, block_hash=str(p.block_hash),
                              seeds=int(cfg.disguise_retro_seeds), lane="lane_b")
        if int(cfg.disguise_hidden_k) > 0:
            if hidden is None:
                return incomplete(f"no hidden draw ({why})")
            frozen = self._retro_registry(str(hidden["registry_sha256"]))
            if frozen:
                return incomplete(f"retro refused: {frozen}")
        try:
            wins = DR.build_windows(pool, taken=set(),
                                    seed=DR.seed_of(p.block_hash, p.boundary, "retro"),
                                    block_hash=p.block_hash, settlement=p.boundary,
                                    families=fams,
                                    per_family=int(cfg.disguise_windows_per_family),
                                    horizon=int(p.lane_d_cfg.horizon), hidden=hidden)
        except HD.HiddenBuildError as e:
            return incomplete(str(e))
        del pool
        groups = DR.groups_of(wins, fams)
        short = DR.short_families(wins, groups, int(cfg.disguise_min_per_family))
        if short:
            return incomplete(f"disguise_short {DR.family_counts(wins, groups)}")
        commitment = HD.commitment(hidden)
        kings, crash, keep = [], {}, set()
        for c in crowns:
            d = str(c["challenger"])
            if any(k[1] == d for k in kings) or d in crash or d in keep:
                continue
            try:
                # re-audit 5 (M3): its own dir, never a judge job's (the
                # sitting king is also every job's bar)
                kdir = fetch_entry(self.arch_vault, str(c["hotkey"]), d,
                                   self.cfg.work_dir / "retro_entries" / d)
            except Exception as e:  # noqa: BLE001 — ours (the vault): retried
                # re-audit N2: infrastructure (never a failed crown), alerted
                log.error("laneb_disguise_retro_stuck cause=fetch king=%s %s", d[:16],
                          type(e).__name__)
                return incomplete(f"fetch {d[:16]}: {type(e).__name__}")
            try:
                # the caps were checked at its crown: never re-capped here
                art = check_entry(kdir, cfg, param_cap=10 ** 12,
                                  contexts=tuple(int(x) for x in p.lane_d_cfg.contexts))
            except ArtifactRefused as e:
                if str(e.code) not in RETRO_CANNOT_RUN:
                    # owner review 2026-12-29: a refusal under TODAY's rules (a rule
                    # change since its crown) is retried and alerted; re-audit N6:
                    # past the attempt cap it fails that crown by rule
                    n = self._retro_king_try(d, f"artifact_refused:{e.code}")
                    cap = int(getattr(cfg, "disguise_retro_max_attempts", 8))
                    log.error("laneb_disguise_retro_refusal king=%s code=%s tries=%d cap=%d",
                              d[:16], e.code, n, cap)
                    if n < cap:
                        return incomplete(f"artifact_refused:{e.code} for {d[:16]} (retry)")
                    # re-audit 2 (M4): a rule changed since its crown is never a
                    # failed crown: past the cap that crown keeps its original
                    # verdict (CRIT)
                    log.error("laneb_disguise_retro_stuck cause=cap king=%s keeps its original "
                              "verdict (refused under today's rules)", d[:16])
                    keep.add(d)
                    continue
                crash[d] = {"crash": f"artifact_refused:{e.code}"}
                continue
            kings.append((f"k{len(kings)}", d, kdir, art))
        return {"wins": wins, "hidden": hidden, "commitment": commitment, "kings": kings,
                "crash": crash, "keep": keep}

    def _retro_score(self, p: Prepared, snap, crowns, ref: str, shards: Sequence[Mapping],
                     ordered, kings, crash, keep, hidden, commitment, ref_q=None) -> dict:
        """The pulled retro replies scored and the chain walked. ``shards``:
        ``[{"out", "rep", "kings": [(slot, digest)], "timestral", "scores"}]``
        (the first holds the genesis reference's forecasts, the Timestral one
        ``tim_q``; ``ref_q`` = Timestral forecasts from elsewhere, the rescue
        of a pre-fan-out reply). Every model's forecasts are read per window
        from its reply's stored npz (2026-12-30: an 11.3 GB reply read whole
        OOM-killed the validator); the pods' verified score tables give each
        window's (crps, mase) (:mod:`.pod_scores`), any other forecast is
        scored here as before."""
        from ..shared import disguise as SD
        from . import disguise as DR
        from . import pod_scores as PS
        from .service import _forecasts
        from .stats import window_shapes

        cfg = self.rt.cfg
        hz = int(p.lane_d_cfg.horizon)
        fc: dict = {}
        checks: dict = {}
        tim = ref_q
        table = None
        info = []
        for k, r in enumerate(shards):
            f, _base_q = DR.retro_forecasts(Path(r["out"]), r["rep"], ordered, r["kings"],
                                            horizon=hz, genesis=ref, need_ref=k == 0)
            if k == 0:
                fc[str(ref)] = f[str(ref)]
            for _s, d in r["kings"]:
                fc[d] = f[d]
            checks.update(DR.run_checks(r["rep"], r["kings"], f))
            if r.get("timestral"):
                (tim,) = _forecasts(Path(r["out"]), window_shapes(ordered, hz), "tim_q",
                                    lazy="strict")
            if r.get("scores") is not None:
                if table is None:
                    table = PS.PodScores()
                table.merge(r["scores"])
            info.append({"pod": k, "kings": [s for s, _d in r["kings"]],
                         "sku": r.get("sku", ""), "timestral": bool(r.get("timestral")),
                         "pod_scores": r.get("scores") is not None})
        if not tim:
            return {"state": SD.INCOMPLETE, "survivor": None, "steps": [], "passed": [],
                    "failed": [], "genesis": ref,
                    "why": "reference: no Timestral forecasts (tim_q) in the pod replies"}
        # audit M5: a secret sample of the pod's Timestral copies re-forecast on
        # the eval host; a mismatch takes the eval host's forecasts for every copy
        host_tim = ref_q is not None
        if ref_q is None:
            tim_pod = next((r.get("pod") for r in shards if r.get("timestral")), None)
            pod_tim = tim
            tim = self._retro_tim_check(tim, ordered, hz, tim_pod)
            host_tim = tim is not pod_tim               # a mismatch: the eval host's
            if tim is None:
                return {"state": SD.INCOMPLETE, "survivor": None, "steps": [], "passed": [],
                        "failed": [], "genesis": ref, "cause": "eval_host",
                        "why": "reference: the Timestral spot check could not run"}
        fc.update(crash)
        checks.update({d: {"ok": False, "code": c["crash"], "slot": None, "audit_n": None,
                           "audit_max_rel": None} for d, c in crash.items()})

        def walk(t):
            with PS.active(t):
                return DR.replay(snap, cfg=cfg, terms=p.terms, genesis=ref, windows=ordered,
                                 forecasts=fc, base_q=None, horizon=hz,
                                 seed=f"laneb-arch-disguise-retro|{p.boundary}",
                                 crowns=crowns, ref_q=tim, keep=keep)

        out = walk(table)
        near = PS.near_steps(out, margin=float(out.get("margin") or 0.0),
                             tau_public=float(p.terms.tau_public))
        if near and (table is not None or not host_tim):
            # audit M4: a step near its bar never takes the pod's numbers; audit
            # 1163 MED-A2: nor the pod's Timestral (the eval host forecasts
            # every copy)
            log.warning("lane B arch: disguise retro step near its bar (%s): every copy "
                        "re-scored on the box with the eval host's Timestral", near)
            if not host_tim:                    # final audit LOW: reuse, never twice
                try:
                    tim = self._tim_check(hz)(list(ordered))
                except PS.TimCheckUnavailable as e:
                    return {"state": SD.INCOMPLETE, "survivor": None, "steps": [],
                            "passed": [], "failed": [], "genesis": ref, "cause": "eval_host",
                            "why": f"reference: eval host Timestral for a near step: {e}"[:300]}
            out = walk(None)
            for x in info:
                x["pod_scores"] = False
        out["run_checks"] = checks
        out["registry_sha256"] = (hidden or {}).get("registry_sha256")
        out["draw_commitment"] = commitment
        out["pods"] = info
        return out

    def _host_call_s(self) -> float:
        """Reaudit 1159f M-B2: one eval-host call's worst case (its own bound
        and lane D's lock wait, :meth:`HostWindows._wait`)."""
        wait = getattr(getattr(self, "host", None), "_wait", None)
        try:
            lock = float(wait()) if callable(wait) else lane_d_wait_s(3600.0)
        except (TypeError, ValueError, AttributeError):
            lock = lane_d_wait_s(3600.0)
        cfg = getattr(self, "cfg", None)
        return float(getattr(cfg, "host_timeout_s", 3600.0)) + lock + RETRO_BOUND_MARGIN_S

    def _retro_tim_check(self, tim, ordered, hz: int, pod=None):
        """Audit M5 (:func:`.pod_scores.tim_spot_check`): the pod's Timestral
        forecasts, or the eval host's for every copy after a mismatch (the
        pod's host quarantined). Re-audit N2: the check unavailable is None
        under enforce (an infra try, never a pass); shadow keeps the pod's."""
        from . import disguise as DR
        from . import pod_scores as PS
        from .service import quarantine

        n_calls = 2 + len(ordered) // REFERENCE_CHUNK      # the sample, then maybe every copy
        self._retro_bump(self._my_bg(), n_calls * self._host_call_s())
        try:
            why = PS.tim_spot_check(tim, ordered, self._tim_check(hz))
        except PS.TimCheckUnavailable as e:
            log.warning("lane B arch: retro Timestral spot check unavailable (%s)",
                        str(e)[:160])
            return None if DR.mode(self.rt.cfg) == "enforce" else tim
        if not why:
            return tim
        log.error("laneb_pod_timestral_mismatch retro: %s; the eval host forecasts every copy",
                  why)
        if pod is not None:
            quarantine(self.provider, pod, f"Timestral mismatch: {why}", self.rt.cfg)
        try:
            return self._tim_check(hz)(list(ordered))
        except PS.TimCheckUnavailable:
            return None

    def _retro_rescue(self, snap, crowns: Sequence[Mapping], ref: str) -> dict | None:
        """2026-12-30 07:43: the live validator was OOM-killed while scoring a
        FINISHED retro reply it had already pulled; the attempt's directory
        (``<work_dir>/laneb_disguise_retro_*/``) survived. Enforce only, while
        the run record is TESTING: a complete pulled attempt of a boundary
        ``B >= started_at`` of this run is scored instead of renting again,
        once its requests are PROVEN to be the ones this code builds at ``B``
        (:meth:`prepare` at ``B``, :meth:`_retro_build`: ``B``'s block hash,
        the eval host's lane D cut, the run record's pinned registry; then
        :func:`.disguise.same_request`: ``request.json`` and ``side.json``
        byte for byte, every ``histories.npz`` member, the reference's and
        every king's files by sha256). Two layouts: the one-pod attempt
        before the fan-out (``req/`` + ``out/``, key ``disguise_retro:<B>``;
        its Timestral forecasts are asked of the eval host as that attempt
        asked them) and the fan-out's (``s<j>/req`` + ``s<j>/out`` for every
        pod, keys ``disguise_retro:<B>|s<j>of<n>``; ``tim_q`` in the last
        pod's reply; a pod score table it fetched is re-verified). A mismatch
        is logged (``laneb_disguise_retro_rescue_rejected``) and that
        directory is removed; None = nothing to rescue.

        Audit 1161 MED-1: a rescue failure other than a proven mismatch (a
        truncated reply, the boundary's inputs no longer reproducible, the
        eval host) is counted per saved directory in the run record
        (``rescue``); past :data:`RESCUE_MAX_FAILS` the directory is rejected
        like a mismatch (persisted in ``rescue_rejected``, removed) and the
        next matching directory, or a fresh attempt, follows. A directory
        whose reply is not a complete stored npz of its request's windows is
        never tried (:func:`_saved_attempt`)."""
        from ..shared import disguise as SD
        from . import disguise as DR

        cfg = self.rt.cfg
        if DR.mode(cfg) != "enforce":
            return None
        with self.access.lock:
            rec = DR.run_record(self.access.state())
            if rec is None or rec.get("state") != DR.TESTING:
                return None
            started = int(rec.get("started_at") or 0)
            rejected = set(rec.get("rescue_rejected") or ())
        from .pod_job import REPLY_SCHEMA

        work = Path(self.cfg.work_dir)
        last = None
        for d in sorted(work.glob("laneb_disguise_retro_*")):
            if d.name in rejected:
                self._rescue_park(d)                       # never removed on the spot
                continue
            try:
                found = _saved_attempt(d, REPLY_SCHEMA)
            except OSError:
                continue                          # unreadable now: kept, tried next time
            if found is None:
                continue
            B, layout = found
            if started > B:
                continue
            why = ""
            infra = False
            try:
                res, why = self._rescue_one(d, B, layout, snap, crowns, ref)
            except _RescueInfra as e:
                # audit 1163 B2: the chain, the eval host, the vault, a king's
                # refusal retry: never this dir's fault, never counted
                res, infra, fail = e.outcome, True, str(e.outcome.get("why") or "infra")
            except (PodInfraError, DispatchError, OSError, TimeoutError,
                    subprocess.SubprocessError) as e:
                from .pod_scores import DiskShort

                if isinstance(e, DiskShort):
                    raise                                  # not this dir's failure
                res, infra, fail = None, True, f"{type(e).__name__}: {e}"
            except (ValueError, KeyError, IndexError) as e:
                # the saved reply itself cannot be read / scored: deterministic
                res, fail = None, f"{type(e).__name__}: {e}"
            except Exception as e:  # noqa: BLE001 — unknown: infra, never counted
                res, infra, fail = None, True, f"{type(e).__name__}: {e}"
            else:
                fail = "" if res is None or res.get("state") == SD.COMPLETE \
                    else str(res.get("why") or "incomplete")
                # final audit MED-4: the eval host's fault, never this dir's
                infra = bool(fail) and isinstance(res, Mapping) \
                    and res.get("cause") == "eval_host"
            if why:
                self._rescue_reject(d, B, why)
                continue
            if not fail:
                return res
            if infra:
                log.error("laneb_disguise_retro_rescue_infra boundary=%d dir=%s (not counted; "
                          "retried): %s", B, d, fail[:200])
                last = res if isinstance(res, Mapping) else {
                    "state": SD.INCOMPLETE, "survivor": None, "steps": [], "passed": [],
                    "failed": [], "genesis": ref, "why": f"rescue: {fail}"[:300]}
                continue
            n = self._rescue_failed(d, fail)
            log.error("laneb_disguise_retro_rescue_failed boundary=%d dir=%s try=%d/%d: %s", B,
                      d, n, RESCUE_MAX_FAILS, fail[:200])
            if n >= RESCUE_MAX_FAILS:
                self._rescue_reject(d, B, f"{n} failures: {fail}")
                continue
            last = res if isinstance(res, Mapping) else {
                "state": SD.INCOMPLETE, "survivor": None, "steps": [], "passed": [],
                "failed": [], "genesis": ref, "why": f"rescue: {fail}"[:300]}
        return last

    def _rescue_failed(self, d: Path, why: str) -> int:
        from . import disguise as DR

        with self.access.lock:
            rec = DR.run_record(self.access.state())
            if rec is None:
                return 0                 # final audit LOW: no record, nothing counted
            r = rec.setdefault("rescue", {})
            e = r.setdefault(d.name, {"fails": 0})
            e["fails"] = int(e.get("fails") or 0) + 1
            e["why"] = str(why)[:200]
            self.v._persist_lane_b()
            return int(e["fails"])

    def _rescue_reject(self, d: Path, B: int, why: str) -> None:
        """Audit 1161 LOW-4: a rejected saved dir is persisted in the run
        record (a restart never re-proves it) and parked (:meth:`_rescue_park`)."""
        from . import disguise as DR

        with self.access.lock:
            rec = DR.run_record(self.access.state())
            if rec is not None:
                rec["rescue_rejected"] = sorted({*(rec.get("rescue_rejected") or ()), d.name})
                self.v._persist_lane_b()
        self.__dict__.setdefault("_rescue_rejected", set()).add(str(d))
        to = self._rescue_park(d)
        log.error("laneb_disguise_retro_rescue_rejected boundary=%d dir=%s: %s; kept as %s "
                  "until one boundary after the run is applied", B, d, str(why)[:200],
                  getattr(to, "name", "?"))

    @staticmethod
    def _rescue_park(d: Path) -> Path | None:
        """Audit 1163 B2: a rejected saved dir is never removed on the spot:
        renamed out of the rescue's glob (``rejected_*``); the sweep removes it
        one boundary after the run's outcome is applied."""
        to = d.with_name(f"rejected_{d.name}")
        try:
            d.rename(to)
            return to
        except OSError:
            return None

    def _rescue_one(self, d: Path, B: int, layout, snap, crowns, ref: str):
        """One saved dir: ``(outcome | None, why rejected | "")``
        (:meth:`_retro_rescue`); raises on a failure."""
        import tempfile

        from ..shared import disguise as SD
        from . import disguise as DR
        from . import pod_scores as PS
        from .service import timestral_spec
        from .stats import LazyRows, window_shapes

        cfg = self.rt.cfg
        work = Path(self.cfg.work_dir)
        log.warning("laneb_disguise_retro_rescue boundary=%d dir=%s pods=%d: rebuilding "
                    "the request to prove the saved replies", B, d, len(layout))
        try:
            chain = self.chain_factory()
            try:
                pb = self.prepare(B, chain, force=True)
            finally:
                close = getattr(chain, "close", None)       # audit 1161 LOW-7
                if callable(close):
                    with contextlib.suppress(Exception):
                        close()
            # audit 1161 LOW-3 / 1163 B2: a cached king copy is re-verified against
            # its vault manifest (entry.json: every file's sha256, the manifest's own
            # digest); only one that fails is fetched again, so the proof compares the
            # saved files with VERIFIED bytes without a vault round trip per try
            _drop_unverified_entries(work / "retro_entries")
            b = self._retro_build(pb, crowns, ref)
        except (ValueError, KeyError, IndexError) as e:
            # final audit MED-4: the chain / the boundary's build, never this dir
            raise _RescueInfra({"state": SD.INCOMPLETE, "survivor": None, "steps": [],
                                "passed": [], "failed": [], "genesis": ref,
                                "why": f"rescue build: {type(e).__name__}: {e}"[:300]}) from e
        if "state" in b:
            raise _RescueInfra(b)                  # the eval host, the vault, a king's retry
        kings = b["kings"]
        key = f"disguise_retro:{B}"
        seed = DR.seed_of(pb.block_hash, pb.boundary, "retro_order")
        # audit H1: the rebuilt request (its histories) fits on the box disk
        hist0 = d / "req" / "histories.npz" if layout[0]["legacy"] \
            else d / "s0" / "req" / "histories.npz"
        room = PS.DiskReservation(work, f"rescue {d.name}",
                                  int(hist0.stat().st_size * 1.1))
        scratch = Path(tempfile.mkdtemp(prefix="laneb_retro_rescue_check_", dir=str(work)))
        why = ""
        try:
            ctx = self.job_context(pb, snap, [], [], None)
            kt = [(s_, kd, a) for s_, _d, kd, a in kings]
            if layout[0]["legacy"]:
                got = _rescue_built(ref, DR.retro_request, scratch / "req", key=key,
                                    windows=b["wins"], kings=kt, ctx=ctx,
                                    ref_dir=pb.bar.lane_d_dir, seed=seed)
                why = DR.same_request(d / "req", scratch / "req")
                shard_kings = [kt]
                shard_tim = [False]
            else:
                got = _rescue_built(ref, DR.retro_shards, scratch, key=key,
                                    windows=b["wins"], kings=kt, ctx=ctx,
                                    ref_dir=pb.bar.lane_d_dir, seed=seed,
                                    shards=len(layout), timestral=timestral_spec(cfg))
                shard_kings = [sh["kings"] for sh in got["shards"]]
                shard_tim = [bool(sh["timestral"]) for sh in got["shards"]]
                for sh in got["shards"]:
                    why = why or DR.same_request(d / f"s{sh['j']}" / "req",
                                                 Path(sh["dir"]) / "req")
            order = got["order"]
            why = why or _ref_pin_problem(d, layout, getattr(cfg, "reference", None))
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
            shutil.rmtree(work / "retro_entries", ignore_errors=True)
            room.release()
        if why:
            return None, why
        # the saved histories ARE these copies' (proven): spilled over them
        hist = d / "req" / "histories.npz" if layout[0]["legacy"] \
            else d / "s0" / "req" / "histories.npz"
        tdir = Path(tempfile.mkdtemp(prefix="laneb_retro_rescue_t_", dir=str(work)))
        try:
            ordered = PS.spill(list(order), hist_npz=hist, tgt_npz=tdir / "targets.npz",
                               set_name="main")
            crash, keep = b["crash"], b["keep"]
            hidden, commitment = b["hidden"], b["commitment"]
            del order, b
            ref_q = None
            if layout[0]["legacy"]:
                self._retro_bump(self._my_bg(), (1 + len(ordered) // REFERENCE_CHUNK)
                                 * self._host_call_s())
                try:
                    ref_q = self.host.reference(ordered, int(pb.lane_d_cfg.horizon),
                                                str(cfg.disguise_floor_reference or
                                                    "timestral-209m"))
                except Exception as e:  # noqa: BLE001 — ours: infra (the reply stays)
                    raise _RescueInfra({"state": SD.INCOMPLETE, "survivor": None,
                                        "steps": [], "passed": [], "failed": [],
                                        "genesis": ref,
                                        "why": f"rescue reference: {type(e).__name__}: "
                                               f"{e}"[:300]}) from e
            digest_of = {s_: d_ for s_, d_, _kd, _a in kings}
            shards = []
            for j, (lay, ks) in enumerate(zip(layout, shard_kings, strict=True)):
                scores = None
                sdir = Path(lay["dir"])
                # audit M8: only a table that passed its verify (a rejected
                # one is deleted) is reloaded, and checked again
                if (sdir / "scores.npz").is_file() and (sdir / "scores.verified").is_file() \
                        and (sdir / "score" / "request.json").is_file():
                    try:
                        sreq = json.loads((sdir / "score" / "request.json").read_text(
                            encoding="utf-8"))
                        t = PS.load(sdir / "scores.npz", sreq)
                        shp = window_shapes(ordered, int(pb.lane_d_cfg.horizon))
                        fcs = {("main", m["key"]): LazyRows.open(
                            sdir / "out" / "forecasts.npz", m["key"], shp)
                            for s_ in sreq["sets"] for m in s_["models"]}
                        if not PS.verify(t, windows={"main": ordered}, forecasts=fcs):
                            scores = t
                    except Exception as e:  # noqa: BLE001 — the box scores it
                        log.warning("laneb_pod_scores_rejected rescue %s (%s)", sdir,
                                    type(e).__name__)
                shards.append({"out": sdir / "out", "rep": lay["rep"],
                               "kings": [(s_, str(digest_of[s_])) for s_, _kd, _a in ks],
                               "timestral": shard_tim[j], "scores": scores})
            res = self._retro_score(pb, snap, crowns, ref, shards, ordered, kings, crash,
                                    keep, hidden, commitment, ref_q=ref_q)
        finally:
            shutil.rmtree(tdir, ignore_errors=True)
        res["rescued_from"] = str(d)
        log.warning("laneb_disguise_retro_rescue boundary=%d scored the saved replies "
                    "(state %s); %s may be removed once the run is decided", B,
                    res.get("state"), d)
        return res, ""

    # owner 2026-12-30: no lane B JOB step needs the eval host's lock to itself
    # (the Timestral reference runs on the judge pods; every eval-host call polls
    # the shared lock with lane D's priority), so a boundary may run beside a lane
    # D step (validator loop ``_laneb_arch_tick``) when it holds no retro work
    # (:meth:`beside_lane_d_ok`), with the box memory guard before every heavy
    # job phase and at most BESIDE_LANE_D_WIDTH jobs at once (audit 1163)
    beside_lane_d = True
    lane_d_running: Callable[[], bool] | None = None

    def _lane_d_running(self) -> bool:
        f = self.lane_d_running
        try:
            return bool(f()) if callable(f) else False
        except Exception:  # noqa: BLE001 — unknown: treat as running (guarded)
            return True

    def beside_lane_d_ok(self) -> bool:
        """Audit 1163: a lane B boundary may start beside a lane D step only
        when it holds NO retro work (the build, the rescue, its eval-host
        calls and its copies in memory): the disguise is off, or its enforce
        retro is already applied."""
        from . import disguise as DR

        m = DR.mode(self.rt.cfg)
        if m == "off":
            return True
        if m == "shadow":
            return False
        return self.retro_hold() is None and not self._retro_bg_alive()
    _retro_async = False      # re-audit 4 (L-2): the production dispatcher sets True
    _retro_bg: dict | None = None
    _retro_lock = threading.Lock()   # the retro's pods move its bound concurrently

    def _my_bg(self) -> dict | None:
        """The calling retro thread's holder (None on the dispatcher thread)."""
        import threading

        bg = self._retro_bg
        return bg if bg is not None and bg.get("thread") is threading.current_thread() else None

    def _retro_cancelled(self) -> bool:
        import threading

        bg = self._my_bg()
        if bg is not None:
            return bg["cancel"].is_set()
        # a thread the wall dropped is cancelled too
        return self._retro_async and threading.current_thread() is not threading.main_thread() \
            and getattr(threading.current_thread(), "name", "") == "laneb-disguise-retro"

    def _retro_testing(self) -> bool:
        """Enforce: the run record is still testing (shadow: always True)."""
        from . import disguise as DR

        if DR.mode(self.rt.cfg) != "enforce":
            return True
        with self.access.lock:
            rec = DR.run_record(self.access.state())
        return rec is not None and rec.get("state") == DR.TESTING

    def _retro_bound(self, seconds: float) -> None:
        """Re-audit 5 (H1): the retro pod's own bound from now (the wall
        waits for a live pod inside it)."""
        bg = self._my_bg()
        if bg is not None:
            bg["bound_at"] = time.monotonic() + float(seconds)

    @staticmethod
    def _retro_overdue(bg: Mapping) -> bool:
        return time.monotonic() > float(bg.get("bound_at") or 0.0)

    def _retro_stop(self) -> dict | None:
        """Re-audit 5 (M3): at the wall the running retro is cancelled, the
        recorded retro pod terminated and the thread joined, so no retro pod
        outlives the slot's un-hold. Returns the thread's result when it
        finished inside the join (re-audit 6, M-B1: the caller reads it)."""
        from . import disguise as DR

        bg, self._retro_bg = self._retro_bg, None
        if bg is not None:
            bg["cancel"].set()
        with self.access.lock:
            rec = DR.run_record(self.access.state()) or {}
            # owner 2026-12-30 (the fan-out): EVERY recorded retro pod
            for pod in DR.retro_pods(rec):
                try:
                    self.provider.terminate(pod["pod_id"])
                    DR.mark_retro_pod(rec, pod["pod_id"])
                    emit("terminate", "ok", DR.RUN_KEY, reason="retro_wall")
                except Exception as e:  # noqa: BLE001 — the startup sweep retries it
                    emit("terminate", "fail", DR.RUN_KEY, err=type(e).__name__)
                self.v._persist_lane_b()
        if bg is None:
            return None
        bg["thread"].join(RETRO_STOP_JOIN_S)
        if bg["thread"].is_alive():
            log.error("laneb_disguise_retro_stuck cause=wall: the retro thread did not "
                      "stop within %d s (its pod is terminated)", RETRO_STOP_JOIN_S)
            return None
        return bg.get("out")

    def _retro_wall(self, boundary: int, n: int, wall: int) -> dict | None:
        """The wall (re-audit 4): stop the retro and terminate its pod
        (re-audit 5, M3), then decide the status quo."""
        from . import disguise as DR

        self._retro_stop()
        with self.access.lock:
            st = self.access.state()
            run = DR.run_record(st)
            if run is None or run.get("state") != DR.TESTING:
                return None
            DR.wall_decide(st, settlement=int(boundary),
                           why=f"wall: {n} boundaries (max {wall})")
            self.v._persist_lane_b()
        log.error("laneb_disguise_retro_stuck boundary=%s cause=wall: %d boundaries since the "
                  "run began (wall %d); every past king keeps its original verdict",
                  boundary, n, wall)
        emit("dispatch", "info", DR.RUN_KEY, retro="decided", wall=n)
        return dict(run)

    def _retro_save(self, holder: Mapping) -> None:
        """Re-audit 6 (M-B3): a finished COMPLETE result is written to the
        run record (persisted) by its thread, so a restart before the next
        boundary reads it never loses it. Only the current, uncancelled
        thread of a testing run writes."""
        from ..shared import disguise as SD
        from . import disguise as DR

        out = holder.get("out")
        if not isinstance(out, Mapping) or out.get("state") != SD.COMPLETE \
                or holder["cancel"].is_set():
            return
        try:
            plain = json.loads(json.dumps(dict(out), default=DR._plain, allow_nan=False))
        except (TypeError, ValueError) as e:
            log.warning("lane B arch: disguise retro result not persisted (%s)",
                        type(e).__name__)
            return
        with self.access.lock:
            if self._retro_bg is not holder:
                return
            rec = DR.run_record(self.access.state())
            if rec is None or rec.get("state") != DR.TESTING:
                return
            rec[RETRO_OUT_KEY] = plain
            self.v._persist_lane_b()

    def _retro_bg_alive(self) -> bool:
        bg = self._retro_bg
        return bg is not None and bg["thread"].is_alive()

    def _retro_call(self, p, snap, crowns, ref: str, m: str) -> dict:
        """Re-audit 4 (L-2): under enforce the retro pod runs OFF the
        dispatcher thread (a dead or slow pod never blocks lane B
        boundaries): the first call starts it and returns ``running``; a
        later call returns ``running`` while it is alive, then its outcome
        once. The wall (:func:`.disguise.wall_steps`) bounds the run."""
        import threading

        from ..shared import disguise as SD

        if m != "enforce" or not self._retro_async:
            return self._retro_run(p, snap, crowns, ref)
        running = {"state": SD.INCOMPLETE, "survivor": None, "steps": [], "passed": [],
                   "failed": [], "why": "retro pod running", "cause": "running",
                   "genesis": ref}
        bg = self._retro_bg
        if bg is not None:
            if bg["thread"].is_alive():
                return running
            self._retro_bg = None
            return bg.get("out") or {**running, "cause": "exception",
                                     "why": "the retro thread returned nothing"}
        holder: dict = {"out": None, "cancel": threading.Event(),
                        "bound_at": time.monotonic() + max(RETRO_HOST_BOUND_S,
                                                           2.0 * self._host_call_s())}

        def work() -> None:
            try:
                holder["out"] = self._retro_run(p, snap, crowns, ref)
            except Exception as e:  # noqa: BLE001 — an infra try at the next call
                holder["out"] = {**running, "cause": "exception",
                                 "why": f"{type(e).__name__}: {e}"[:300]}
            try:
                self._retro_save(holder)
            except Exception as e:  # noqa: BLE001 — the in-memory result still stands
                log.warning("lane B arch: disguise retro result not persisted (%s)",
                            type(e).__name__)

        holder["thread"] = threading.Thread(target=work, name="laneb-disguise-retro",
                                            daemon=True)
        self._retro_bg = holder
        holder["thread"].start()
        return running

    def _retro_king_try(self, digest: str, why: str) -> int:
        """Re-audit N2/N6: one more attempt a past king could not be judged for
        a cause of its OWN (``why``); returns its count. Infrastructure never
        counts. Shadow (no run record) counts beside the state."""
        from . import disguise as DR

        with self.access.lock:
            rec = DR.run_record(self.access.state())
            if rec is None:
                p = Path(self.rt.state_dir) / DR.SIDE_DIR / "retro_tries.json"
                try:
                    tries = json.loads(p.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    tries = {}
                tries[str(digest)] = int(tries.get(str(digest), 0)) + 1
                with contextlib.suppress(OSError):
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(json.dumps(tries, sort_keys=True), encoding="utf-8")
                return int(tries[str(digest)])
            t = rec.setdefault("king_tries", {})
            t[str(digest)] = int(t.get(str(digest), 0)) + 1
            rec.setdefault("king_why", {})[str(digest)] = str(why)[:120]
            self.v._persist_lane_b()
            return int(t[str(digest)])

    def _retro_registry(self, sha: str) -> str:
        """Owner review 2026-12-29: the private registry is FROZEN for the
        retro. The enforce run record keeps the registry sha256 of its first
        attempt; a later attempt under another one is refused (``""`` =
        fine). Shadow has no run record: nothing is pinned."""
        from . import disguise as DR

        with self.access.lock:
            rec = DR.run_record(self.access.state())
            if rec is None:
                return ""
            pinned = rec.get("registry_sha256")
            if pinned is None:
                rec["registry_sha256"] = str(sha)
                self.v._persist_lane_b()
                return ""
        if str(pinned) != str(sha):
            return f"private registry changed mid-retro ({str(pinned)[:12]} -> {sha[:12]})"
        return ""

    def _retro_pod(self, pod, *, alive: bool) -> None:
        """Enforce: the retro pod on the run record (the startup sweep
        terminates a pod a restart left alive). Shadow: nothing in state."""
        from . import disguise as DR

        with self.access.lock:
            rec = DR.run_record(self.access.state())
            if rec is None:
                return
            r = {**pod.record(), "terminated": not alive}
            rec["pod"] = r
            # owner 2026-12-30 (the fan-out): every retro pod, so the wall and
            # the startup sweep terminate all of them
            rec.setdefault("pods", {})[str(pod.pod_id)] = r
            self.v._persist_lane_b()

    def host_request(self, p: Prepared, jobs: Sequence[Mapping], *,
                     force_public: bool = False, public: bool = True) -> dict:
        """The boundary's eval host request: the jobs' live stubs, the public
        half (``public`` False: none, the disguise retro's request) and, with
        the disguise on, the disguised copies' parents (:func:`dis_request`)."""
        from ..validator.lane_d import lane_d_config_record
        from .config import lane_d_cut

        with contextlib.suppress(Exception):     # re-audit 3 (M-c): lane D's step cap
            self.host.lane_d_step_s = float(getattr(
                p.lane_d_cfg, "disguise_retro_step_seconds", 3600) or 3600)

        pub = None
        suites = tuple(getattr(self.rt.cfg, "public_suites", ()) or ())
        cut = lane_d_cut(self.rt.cfg)
        want_public = public and (force_public or ((cut or self.rt.cfg.public_windows > 0)
                                                   and any(not j.get("defence") for j in jobs)))
        if cut and want_public:
            # owner 2026-12-29 ~07:45: lane D's public eval itself, EVERY window
            # lane D keeps at this block hash (its draw, its keep total), read
            # by the eval host's existing lane D branch with whole histories
            if not self.cfg.public_indexes:
                raise DispatchError("public_source = \"lane_d_cut\" needs the lane D public "
                                    "indexes in the lane D inputs file")
            n_keep = public_keep(self.rt.cfg)
            draws, series, fixed = lane_d_public(p, self.cfg.public_indexes, total=n_keep)
            pub = {"draws": draws, "series": series, "n_keep": n_keep}
            if fixed:
                pub["fixed"] = fixed        # owner 2027-01-02: lane D's extra-source quotas
            n_spare = confirm_spare_n(self.rt.cfg)
            if n_spare is not None:
                # owner 2027-01-01 (#1175 follow-up): the confirmation's
                # ADDITIONAL parents, the draw's spare windows (no key when the
                # confirmation is off: the request byte for byte as before)
                pub["confirm_spare"] = n_spare
        elif suites and want_public:
            # owner 2026-12-23: the benchmark suites (bench_public), drawn by
            # the eval host from its pinned copy at the settlement block hash
            pub = {"suites": sorted(suites), "root": str(self.rt.cfg.public_bench_root),
                   "n_keep": public_keep(self.rt.cfg)}
            if aug_from_other_suites(self.rt.cfg):
                # owner 2026-12-27: the aug parents from the suites not drawn
                pub["aug_n_keep"] = int(self.rt.cfg.aug_windows)
        elif self.cfg.public_indexes and want_public:
            n_keep = public_keep(self.rt.cfg)
            draws, series, fixed = lane_d_public(p, self.cfg.public_indexes, total=n_keep)
            pub = {"draws": draws, "series": series, "n_keep": n_keep}
            if fixed:
                pub["fixed"] = fixed        # owner 2027-01-02: lane D's extra-source quotas
        req = {"schema": "laneb-arch-host-windows-request/1",
               "snapshot": str(p.pin["snapshot"]), "pool_sha256": str(p.pin["sha256"]),
               "lane_d": lane_d_config_record(p.lane_d_cfg),
               "max_channels": int(p.extra["max_channels"]), "block_hash": p.block_hash,
               "live_windows": int(self.rt.cfg.live_windows),
               "jobs": [{k: v for k, v in j.items() if k != "defence"} for j in jobs],
               "public": pub,
               # 2026-12-28 (box memory): stubs only; each job fetches its
               # own drawn windows right before it runs (fetch_job_windows)
               "stubs_only": True}
        if (any(not j.get("defence") for j in jobs) or not jobs) and not (cut and pub):
            # with the lane D cut as the public half its own windows are the
            # disguise parents (service._dis_windows): never fetched twice
            dis = dis_request(self.rt.cfg, self.cfg, p)
            if dis is not None:
                req["dis_public"] = dis
        # owner 2026-12-28: lane B's own live rules, sent only when they differ
        # from lane D's (so lane D's rules need no eval-host update)
        rules = live_rules_record(self.rt.cfg, p.lane_d_cfg)
        if live_rules_needed(rules, p.lane_d_cfg):
            req["live_rules"] = rules
        return req

    def run_boundary(self, boundary: int) -> list[str]:
        """Plan and run this boundary's jobs; returns their final statuses."""
        from .service import plan_jobs

        # re-audit N3 (#1162): lane B never starves on the box disk
        with contextlib.suppress(Exception):
            self._disk_hygiene(int(boundary))
        self._stage_reset()

        if self.paused:
            out = self.pause_boundary(boundary)
            # 2027-01-01: the external-weights screen runs while paused
            self.external_while_paused(boundary)
            # owner 2026-12-28 ~23:40 / 2026-12-29 00:20: the disguise retro is
            # not a challenger job, so the pause does not hold it (the flip is
            # what restores the surviving king; the queue waits for unpause)
            self.retro_while_paused(boundary)
            return out
        why = self.retro_hold()
        if why is not None:
            # 2026-12-29 dry run: at the flip ~27 queued jobs ran against the
            # reference before the retro and all folded stale. Under enforce no
            # challenger job is planned until the retro's outcome is APPLIED by
            # a fold (the bar is then the survivor): the retro runs (its own
            # pod), the queue waits (an earlier settlement's queued job is
            # abandoned as stale, never charged; the entries stay open)
            self.abandon_stale(boundary)
            self.disguise_retro(boundary, self.chain_factory(), None)
            emit("dispatch", "info", "", boundary=boundary, reason="disguise_retro_pending",
                 retro=why)
            log.warning("lane B arch: disguise retro %s: no challenger job planned at %d "
                        "(the queue waits for the retro's fold)", why, boundary)
            return []
        self.abandon_stale(boundary)
        chain = self.chain_factory()
        p = self.prepare(boundary, chain)
        if p is None:
            emit("dispatch", "info", "", boundary=boundary, reason="nothing_due")
            self.disguise_retro(boundary, chain, None)
            return []
        if self.lineage_king(p):
            # the king's vacate is recorded: the bar is now the reference
            p = self.prepare(boundary, chain)
            if p is None:
                emit("dispatch", "info", "", boundary=boundary, reason="nothing_due")
                return []
        # owner 2026-12-26: an entry derived from another miner's private
        # entry is refused here (enforce), before any eval-host call or
        # rental; in shadow the same pass runs on its own thread, logs only
        self.lineage_refuse(p)
        self.lineage_shadow(p)
        # 2027-01-01 design audit: external pretrained weights (default off)
        self.external_screen(p)
        held = set(getattr(self, "_external_held", None) or ())
        if held:
            # hardened + enforce: an entry the screen could not finish is not
            # planned this boundary (screened again at the next)
            emit("external", "info", "", boundary=boundary, held=len(held))
        held |= set(getattr(self, "_stage_held", None) or ())
        if held:
            p = dc_replace(p, entries=[e for e in p.entries if e.entry_digest not in held])
        jobs = self.candidates(p)
        jobs, p = self._stage_candidates(p, jobs)
        if not jobs:
            emit("dispatch", "info", "", boundary=boundary, reason="none_open")
            self.disguise_retro(boundary, chain, p)
            return []
        req = self.host_request(p, jobs)
        reply, arrays = self.host.windows(req)
        if str(reply.get("pool_sha256")) != str(p.pin["sha256"]):
            raise DispatchError("eval host answered another pool snapshot")
        check_live_rules_echo(req, reply)
        why = public_fixed_problem(req, reply)
        if why:
            raise DispatchError(why)
        rec = {**live_rules_record(self.rt.cfg, p.lane_d_cfg),
               "pool": "lane_b" if getattr(self.rt.cfg, "live_pool_pins", "") else "lane_d"}
        p = dc_replace(p, extra={**p.extra, "live_rules": rec})
        from .config import lane_d_cut

        if lane_d_cut(self.rt.cfg):
            # owner 2026-12-29: lane D's kept cut, read lazily (box memory)
            public = lazy_public_windows(reply, arrays)
            emit("dispatch", "info", "", boundary=boundary, public="lane_d_cut",
                 windows=len(public))
        else:
            public = public_windows(reply, arrays)
        if reply.get("public_revisions"):
            emit("dispatch", "info", "", boundary=boundary, public="bench",
                 revisions="+".join(f"{k}:{str(v)[:8]}" for k, v in
                                    sorted(dict(reply["public_revisions"]).items())),
                 windows=len(public))
        aug_public = aug_public_windows(reply, arrays)
        if reply.get("aug_public") is not None:
            emit("dispatch", "info", "", boundary=boundary, public="aug",
                 revisions="+".join(f"{k}:{str(v)[:8]}" for k, v in
                                    sorted(dict(reply.get("aug_revisions") or {}).items())),
                 windows=len(aug_public))
        if aug_public:
            p = dc_replace(p, extra={**p.extra, "aug_public": aug_public})
        dis_public = dis_public_windows(reply, arrays)
        if "dis_public" in req and reply.get("dis_public") is None:
            # a host whose release predates the lane D parents (owner
            # 2026-12-29): no disguised parents (enforce: disguise_short, ours)
            emit("dispatch", "info", "", boundary=boundary, reason="host_without_dis_public")
            log.warning("lane B arch: the eval host served no lane D disguise parents at %d "
                        "(sync its code)", boundary)
        elif reply.get("dis_public") is not None:
            emit("dispatch", "info", "", boundary=boundary, public="disguise",
                 windows=len(dis_public))
        if dis_public:
            # owner 2026-12-28 ~23:40: the disguised copies' parents
            p = dc_replace(p, extra={**p.extra, "dis_public": dis_public})
        if ((req.get("public") or {}).get("confirm_spare")) is not None:
            # owner 2027-01-01 (#1175 follow-up): the confirmation's spare
            # parents, checked against the rule re-derived from the request's
            # own draws and the served kept cut (never a verdict window)
            conf, why = confirm_public_windows(req, reply, arrays, public)
            emit("dispatch", "info", "", boundary=boundary, public="confirm",
                 windows=len(conf), **({"reason": why} if why else {}))
            if conf:
                p = dc_replace(p, extra={**p.extra, "confirm_public": conf})
        if reply.get("stubs_only") is not True and any(
                (j or {}).get("drawn") for j in (reply.get("jobs") or {}).values()):
            # a host one release behind sends every job's drawn windows: they
            # are dropped here; each job still fetches its own before it runs
            emit("dispatch", "info", "", boundary=boundary, reason="host_sent_drawn")
        # planning needs the stubs only (box memory, 2026-12-28): the drawn
        # arrays are not kept past this point
        live = {j["key"]: job_stubs(reply, j["key"]) for j in jobs}
        del reply, arrays
        by_digest = {j["entry_digest"]: j["key"] for j in jobs if not j.get("defence")}
        defence = next((j["key"] for j in jobs if j.get("defence")), None)
        # owner 2026-12-31: one artifact check per entry per boundary (the
        # plan-time check is reused by run_job while the files are unchanged)
        from .artifact import CheckCache

        p = dc_replace(p, extra={**p.extra, "artifact_cache": CheckCache()})
        mult = self._multiplicity_inputs(p, chain, set(by_digest))
        with self.access.lock:
            # a lineage victim hold plans ONLY the candidates (the victim)
            ents = ([e for e in p.entries if e.entry_digest in by_digest]
                    if getattr(self, "_victim_hold", False) else p.entries)
            keys = plan_jobs(
                self.access.state(), ents, settlement=p.boundary,
                boundary_ts=p.boundary_ts, block_hash=p.block_hash, bar=p.bar,
                cfg=self.rt.cfg, terms=p.terms,
                live_for=lambda e, _tk: live.get(by_digest.get(e.entry_digest, ""), []),
                timing=p.timing, pool_sha256=str(p.pin["sha256"]), param_cap=p.param_cap,
                lane_d_params=p.lane_d_params,
                defence_live=live.get(defence) if defence else None,
                king_hotkey=p.king_hotkey, king_uid=p.king_uid, **mult)
            self._external_attach(self.access.state(), keys)
            self.v._persist_lane_b()
        entries = {e.entry_digest: e for e in p.entries}
        got = self._run_parallel(p, keys, live, public, entries,
                                 fetch=lambda key: self.fetch_job_windows(p, req, key))
        # owner 2026-12-28 ~23:40: the disguise retro replay (its own pod),
        # after the boundary's jobs (one judge pod at a time)
        self.disguise_retro(boundary, chain, p)
        return got

    def _multiplicity_inputs(self, p: Prepared, chain, digests: Collection[str]) -> dict:
        """Owner 2026-12-31 (audit of #1167): the crown multiplicity's count
        inputs for :func:`.service.plan_jobs`, read only when
        ``multiplicity_cap > 1`` (off: ``{}``, no chain read, no check):
        ``registered`` = ``{hotkey: coldkey}`` of the metagraph at plan time,
        ``entry_ok`` = the entry's artifact check (the one ``run_job`` runs;
        a refused entry is not counted), run HERE for the candidate entries
        ``digests``, before the lane B lock is taken (it hashes the files)."""
        if int(getattr(self.rt.cfg, "multiplicity_cap", 1) or 1) <= 1:
            return {}
        from .artifact import ArtifactRefused, CheckCache

        mg = chain._metagraph()
        registered = {str(n.hotkey): str(getattr(n, "coldkey", "") or "") for n in mg.neurons}
        contexts = tuple(int(c) for c in p.lane_d_cfg.contexts)
        # the boundary's cache: run_job reuses these results (no second hash)
        cache = (getattr(p, "extra", None) or {}).get("artifact_cache") or CheckCache()
        ok: set[str] = set()
        for e in p.entries:
            if e.entry_digest not in digests:
                continue
            try:
                cache.check(e.entry_dir, self.rt.cfg, param_cap=p.param_cap, contexts=contexts,
                            digest=e.entry_digest)
            except (ArtifactRefused, OSError):
                continue
            ok.add(e.entry_digest)
        return {"registered": registered, "entry_ok": lambda e: e.entry_digest in ok}

    def fetch_job_windows(self, p: Prepared, request: Mapping, key: str) -> list[dict]:
        """ONE job's live candidates with its drawn windows in full, from the
        eval host, right before the job runs (2026-12-28: box memory is one
        job's windows, not every waiting entry's). The host re-derives the
        candidates and the draw from the same snapshot, pins and rules;
        :func:`.service.run_job` then re-draws from this list and checks the
        plan-time pins (``window_ids_sha256``), so these are the planned
        windows. Any failure here is infra (retried, never charged)."""
        one = job_fetch_request(request, key)
        reply, arrays = self.host.windows(one)
        if str(reply.get("pool_sha256")) != str(p.pin["sha256"]):
            raise DispatchError("eval host answered another pool snapshot")
        check_live_rules_echo(one, reply)
        if key not in (reply.get("jobs") or {}):
            raise DispatchError(f"eval host reply has no job {key}")
        return job_windows(reply, arrays, key)

    def _width(self, n: int) -> int:
        cap = getattr(self.rt.cfg, "max_parallel_pods", 1)
        try:
            cap = int(cap)
        except (TypeError, ValueError):
            cap = 1
        return max(1, min(int(n), cap))

    def _run_parallel(self, p: Prepared, keys: Sequence[str], live, public,
                      entries, *, fetch: Callable[[str], list] | None = None) -> list[str]:
        """Every planned job of the boundary at once (``max_parallel_pods``
        workers), each on its own pod; statuses in plan order. A job that
        raises never stops its siblings: every job runs to its end, every pod
        still recorded alive is then terminated, and only then is the first
        error raised (the boundary is retried, as before)."""
        keys = list(keys)
        if not keys:
            return []
        width = self._width(len(keys))
        emit("dispatch", "info", "", boundary=p.boundary, jobs=len(keys), parallel=width)
        results: dict[str, str] = {}
        errors: list[tuple[str, BaseException]] = []
        shadows: dict[str, object] = {}
        from .pod_scores import BesideLimiter, PullGate

        gate = PullGate(keys)             # audit 1162 M3 / 1163 B1: the boundary's pull gate
        # audit 1163 / final audit MED-6: beside a lane D step at most
        # BESIDE_LANE_D_WIDTH jobs at once, re-evaluated before each attempt
        limiter = BesideLimiter(self._lane_d_running, BESIDE_LANE_D_WIDTH)
        try:
            with ThreadPoolExecutor(max_workers=width,
                                    thread_name_prefix=f"laneb-arch-{p.boundary}") as pool:
                futs = {pool.submit(self._run_one, p, k, live.get(k, []), public, entries,
                                    shadows=shadows, fetch=fetch, gate=gate,
                                    limiter=limiter): k
                        for k in keys}
                for f in as_completed(futs):
                    k = futs[f]
                    try:
                        results[k] = f.result()
                    except Exception as e:  # noqa: BLE001 — raised after the siblings end
                        errors.append((k, e))
                        results[k] = "error"
                        log.error("lane B arch: job %s raised (%s: %s)", k,
                                  type(e).__name__, e)
        finally:
            self._sweep_pods(keys, shadows)
            with self._bundle_lock:
                self._bundle_cache.clear()
        if errors:
            k, e = errors[0]
            raise DispatchError(f"job {k} raised ({type(e).__name__}: {e})") from e
        return [results[k] for k in keys]

    def _sweep_pods(self, keys: Sequence[str], shadows: Mapping) -> list[str]:
        """Backstop once every job of the boundary has returned or raised: a
        pod the ledger (or a job's shadow) still records alive is terminated
        (``run_job``'s own ``finally`` normally already did). ``terminate`` is
        idempotent, so a pod both records name is never a problem."""
        alive: dict[str, str] = {}
        with self.access.lock:
            jobs = self.access.state().arch_jobs
            for k in keys:
                for rec in ((jobs.get(k) or {}).get("pod"),
                            ((getattr(shadows.get(k), "arch_jobs", None) or {})
                             .get(k) or {}).get("pod")):
                    rec = rec or {}
                    if rec.get("pod_id") and not rec.get("terminated"):
                        alive.setdefault(k, str(rec["pod_id"]))
        done = []
        for k, pod_id in alive.items():
            try:
                self.provider.terminate(pod_id)
            except Exception as e:  # noqa: BLE001 — the restart path retries it
                emit("terminate", "fail", k, err=type(e).__name__, reason="sweep")
                continue
            with self.access.lock:
                j = self.access.state().arch_jobs.get(k)
                if j is not None and (j.get("pod") or {}).get("pod_id") == pod_id:
                    j["pod"]["terminated"] = True
                    self.v._persist_lane_b()
            emit("terminate", "ok", k, reason="sweep")
            done.append(k)
        return done

    def job_context(self, p: Prepared, state, live, public, entry_dir):
        from .aug_adaptive import STATE_FILE as AUG_STATE_FILE
        from .moe_rule import pyramid_sha256
        from .pod import Transport
        from .service import REPLY_DIR, JobContext

        root = Path(self.release_root())
        hello = self.release_identity()
        bundle = self._bundle_once(root)
        moe = json.loads((Path(p.bar.lane_d_dir) / "config.json").read_text())["moe"]
        return JobContext(
            state=state, persist=lambda: None, cfg=self.rt.cfg, terms=p.terms, bar=p.bar,
            contexts=tuple(int(c) for c in p.lane_d_cfg.contexts),
            horizon=int(p.lane_d_cfg.horizon), base_moe=moe, param_cap=p.param_cap,
            # the file hash only: the box never imports the torch-backed module
            pyramid_sha256=pyramid_sha256(SimpleNamespace(
                __file__=str(root / "cascade" / "trainer" / "pyramid_model.py"))),
            expected_git_head=hello["git_head"],
            expected_package_hash=hello["package_hash"], provider=self.provider,
            transport=lambda pod: Transport(pod),
            code_bundle=bundle, live=live, public=public,
            aug_public=tuple(p.extra.get("aug_public") or ()),
            block_hash=p.block_hash, work=self.cfg.work_dir,
            extra={"entry_dir": entry_dir,
                   **({"live_rules": p.extra["live_rules"]}
                      if p.extra.get("live_rules") else {}),
                   # owner 2026-12-29 (.coupling): faulted / flagged replies
                   # are kept beside the validator state
                   "reply_dir": str(Path(self.rt.state_dir) / REPLY_DIR),
                   # owner 2026-12-28: the adaptive guard's pool / records
                   # (shadow, main-only; beside the validator state)
                   **({"aug_state_path": str(Path(self.rt.state_dir) / AUG_STATE_FILE)}
                      if getattr(self.rt.cfg, "aug_adaptive_mode", "off") != "off" else {}),
                   # owner 2026-12-28 ~23:40: the disguised half's parents and
                   # records (main-only, beside the validator state)
                   # (owner 2026-12-30: the Timestral reference on the copies is
                   # forecast by each judge pod, never the lane D eval host)
                   # audit M5: the eval host re-forecasts a secret sample of the
                   # pod's Timestral copies (bounded: never a lane D step's wait)
                   **({"dis_public": tuple(p.extra.get("dis_public") or ()),
                       # owner 2027-01-01 (#1175 follow-up): the confirmation's
                       # spare parents (absent unless asked and served)
                       **({"confirm_public": tuple(p.extra["confirm_public"])}
                          if p.extra.get("confirm_public") else {}),
                       "disguise_dir": str(Path(self.rt.state_dir)),
                       "tim_check": self._tim_check(int(p.lane_d_cfg.horizon))}
                      if getattr(self.rt.cfg, "disguise_mode", "off") != "off" else {})},
            pool_sha256=str(p.pin["sha256"]),
            timing=p.timing, lane_d_params=p.lane_d_params, box_lock=self._box_lock,
            artifact_cache=p.extra.get("artifact_cache"))

    def _tim_check(self, horizon: int) -> Callable:
        """Audit M5: the eval host's pinned Timestral on copies (histories
        only), with the normal lane D lock budget (re-audit N2: the pod is
        already released, so waiting costs nothing). The host / ssh / lock
        failing is :class:`.pod_scores.TimCheckUnavailable`."""
        from .pod_scores import TimCheckUnavailable

        ref = str(getattr(self.rt.cfg, "disguise_floor_reference", "") or "timestral-209m")

        def check(wins):
            try:
                return self.host.reference(list(wins), horizon, ref)
            except (DispatchError, OSError, subprocess.SubprocessError, TimeoutError) as e:
                raise TimCheckUnavailable(f"{type(e).__name__}: {e}"[:200]) from e

        return check

    def _bundle_once(self, root: Path) -> Callable[[], tuple[bytes, str]]:
        """The release git bundle, built once per boundary and shared by its
        parallel jobs (one copy in box memory, not one per job); dropped when
        the boundary's jobs end (``_run_parallel``)."""
        from .pod import release_bundle

        def get() -> tuple[bytes, str]:
            with self._bundle_lock:
                got = self._bundle_cache.get(str(root))
                if got is None:
                    got = self._bundle_cache[str(root)] = release_bundle(root)
                return got

        return get

    def release_root(self) -> str:
        import cascade

        return str(Path(cascade.__file__).resolve().parent.parent)

    def release_identity(self) -> dict:
        from ..eval.lane_d_handshake import local_identity

        i = local_identity(self.release_root())
        return {"git_head": i.git_head, "package_hash": i.package_hash}

    def _run_one(self, p: Prepared, key: str, live, public, entries, *,
                 shadows: dict | None = None,
                 fetch: Callable[[str], list] | None = None, gate=None,
                 limiter=None) -> str:
        """Run ``key`` on a SHADOW of its ledger record (merged back at every
        transition) until it is judged or terminal (``max_attempts``). Runs
        on a pool worker beside its sibling jobs; ``shadows`` lets the
        boundary's pod sweep see a pod the real ledger never got. ``live``
        is the job's planning stubs; ``fetch(key)`` gives its drawn windows
        in full (``run_job`` calls it after the attempt starts, so a failed
        fetch is an infra attempt, and drops them when it returns)."""
        from ..shared.lane_b import LaneBState
        from .jobs import TERMINAL

        with self.access.lock:
            job = copy.deepcopy(self.access.state().arch_jobs.get(key) or {})
        if not job:
            return "skip"
        entry = entries.get(job.get("entry_digest"))
        shadow = LaneBState()
        shadow.arch_jobs[key] = job
        if shadows is not None:
            shadows[key] = shadow
        ctx = self.job_context(p, shadow, live, public,
                               None if entry is None else entry.entry_dir)
        ctx.persist = lambda: self.access.merge_job(key, shadow.arch_jobs[key])
        if gate is not None:
            ctx.extra = {**(getattr(ctx, "extra", None) or {}), "pull_gate": gate,
                         "lane_d_running": self._lane_d_running}
        if fetch is not None:
            ctx.fetch_live = lambda: fetch(key)
        status = "skip"
        try:
            for _ in range(max(1, int(self.rt.cfg.max_attempts))):
                if limiter is not None:
                    limiter.acquire()
                try:
                    status = self._run_job(ctx, key)
                finally:
                    if limiter is not None:
                        limiter.release()
                self.access.merge_job(key, shadow.arch_jobs[key])
                if status in TERMINAL or status == "judged":
                    break
        finally:
            if gate is not None:
                gate.done(key)            # audit 1163 B1: this job no longer forecasts
        emit("dispatch", "ok", key, outcome=status)
        return status


def build_dispatcher(validator, *, lane_d_inputs: str | Path | None, chain_factory: Callable,
                     network: str = "finney") -> Dispatcher | None:
    """The validator's dispatcher, or None (track off, not the main
    validator, or no lane D inputs to judge from). Never raises: a missing
    piece is logged and the track runs nothing."""
    rt = validator._laneb_arch_runtime()
    if rt is None:
        return None
    is_main = getattr(validator, "_vbench_is_main", None)
    if callable(is_main) and not is_main():
        log.info("lane B arch: not the main validator; no judge dispatch")
        return None
    if lane_d_inputs is None:
        log.error("lane B arch is enabled but --lane-d-inputs is not set: no judge dispatch")
        return None
    try:
        from ..lane_d.hippius_vault import S3VaultStorage, VaultClient, VaultEndpoint
        from ..shared.config.lane_d_ops import lane_d_ops_config
        from .handshake import POD_MEM_HEADROOM_MB

        over = {"min_host_ram_mb": int(rt.cfg.host_mem_cap_mb) + POD_MEM_HEADROOM_MB}
        if getattr(rt.cfg, "live_pool_pins", ""):
            # owner 2026-12-28: lane B's own unfiltered pool (its pins on the
            # box, its snapshots on the lane D eval host); lane D's untouched
            over.update(pool_pins=Path(rt.cfg.live_pool_pins),
                        eval_pool_root=str(rt.cfg.live_pool_root))
            log.info("lane B arch: live pool = lane B's own (%s on the eval host)",
                     rt.cfg.live_pool_root)
        cfg = load_dispatch_config(lane_d_inputs, state_dir=rt.state_dir, overrides=over)
        ops = lane_d_ops_config(validator.cfg)
        vault = S3VaultStorage(VaultClient(VaultEndpoint.from_storage(
            validator.cfg.storage, bucket=ops.vault_bucket)))
        d = Dispatcher(validator, rt, cfg, chain_factory=chain_factory, vault=vault,
                       lane_d_vault_prefix=ops.vault_prefix)
        d._retro_async = True          # re-audit 4 (L-2): the retro pod off-thread
        d.reconcile()
    except Exception as e:  # noqa: BLE001
        log.error("lane B arch: dispatcher not built (%s: %s); no judge dispatch",
                  type(e).__name__, e)
        return None
    log.info("lane B arch: judge dispatcher armed (pods on demand: %s)",
             "/".join(cfg.sku_ladder))
    return d


__all__ = ["DispatchConfig", "DispatchError", "Dispatcher", "HostWindows",
           "LaneBStateAccess", "LiumJudgeProvider", "SKU_LADDER", "aug_public_windows",
           "build_dispatcher", "check_live_rules_echo", "fetch_lane_d_checkpoint", "fetch_reference",
           "job_fetch_request", "job_stubs", "job_windows",
           "latest_pin", "lazy_public_windows", "load_dispatch_config", "public_windows",
           "reference_context"]
