"""The box's end of the lane D gate sweep (LANE_D_PLAN rev6.13, W3b6a;
``tests/accept/w3b6a/README.md``).

:class:`SSHBenchHost` is W3b2's ``Sweep`` (``sweep(digests, suites) ->
{digest: {suite: entry}}``) for :class:`~cascade.validator.lane_d_bench.
SweepSession`. Each call resolves the first ``final`` / ``any`` ``[[host]]``
of a hosts file re-read at every call (a ``bench_lease``-published file works
unchanged), sends the bench host the digests, suites, each digest's
effective context (set per settlement by the W8c source) and its presigned
GET grant (never weights, histories or targets: D12, §10.2), and runs
``python -m cascade.eval.lane_d_bench_sweep sweep`` there over SSH.

The house (KING_D at genesis) is not in the vault, so it has no grant: the
eval host holds it because the owner's ``house_source build --cache-dir``
step cast it there. The bench host gets the same build instead: for a digest
without a grant that the house pointer's ``.source.json`` sidecar names
(:class:`HouseSidecarSource`), the request carries ``house_sources[digest] =
{"digest", "king_pointer"}`` and the bench host fetches lane A's king from
the Hub, casts it (D47) and admits it only if it hashes to the digest (live
bug 2026-12-01: without it every gate sweep held on
``checkpoint_unavailable``). A digest with neither still holds.

Every failure raises (no host, a digest without a context, a non-zero exit,
a malformed or unexpected reply): ``lane_d._run_gate`` turns it into
``bench_hold``. A row is never guessed.
"""

from __future__ import annotations

import json
import posixpath
import shlex
import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path

REQUEST_SCHEMA = "lane-d-bench-request/1"
REPLY_SCHEMA = "lane-d-bench-reply/1"
DEFAULT_TIMEOUT_S = 6 * 3600
# owner 2026-12-26: the private-checkpoint purge (seconds) and the sweep's
# default work dir beside the cache root (lane_d_bench_sweep main)
PURGE_TIMEOUT_S = 300
BENCH_WORK_DIR = "lane_d_bench"
SETTINGS_KEYS = ("num_samples", "max_series", "batch_size", "workers", "data_dir")
# The sidecar's batch size; lane A's DEC-CA-0063 sweep never overrides it
# (``eval_offload.run_bench_via_host_many`` / ``benchmarks.run_bench_reports``).
LANE_A_BATCH_SIZE = 512


def bench_settings(cfg) -> dict:
    """The sidecar settings lane A's DEC-CA-0063 sweep runs with
    (``validator_bench.ValidatorBenchMixin._vbench_run_sidecar_many``), read
    from ``cfg.eval`` so a lane D and a lane A bench of one checkpoint
    match, plus lane A's per-checkpoint allowance (box-side only)."""
    ec = cfg.eval
    return {"num_samples": int(ec.benchmark_num_samples or ec.num_samples),
            "max_series": int(ec.cascade_bench_max_series),
            "batch_size": LANE_A_BATCH_SIZE,
            "workers": str(getattr(ec, "bench_workers", "1")),
            "data_dir": ec.gift_gate_data_dir or None,
            "timeout_s_per_checkpoint": (int(ec.bench_hold_max_hours * 3600)
                                         if ec.cascade_bench_max_series == 0 else 1800)}


class LaneDBenchHostError(RuntimeError):
    """The bench host cannot answer this sweep (the gate holds)."""


class HouseSidecarSource:
    """``source(digest)``: ``{"digest", "king_pointer"}`` when the house
    pointer's ``laned_house_source/1`` sidecar (``<pointer>.source.json``,
    written by ``ops_jobs house-pointer`` beside the signed pointer) names
    ``digest``, else ``None``. Unsigned, and need not be: the bench host
    admits the build only when it hashes to ``digest``."""

    def __init__(self, house_pointer):
        from ..lane_d.ops_jobs import SIDECAR_SUFFIX

        p = Path(house_pointer)
        self.path = p.with_name(p.name + SIDECAR_SUFFIX)

    def __call__(self, digest: str) -> dict | None:
        from ..lane_d.ops_jobs import HOUSE_SOURCE_SCHEMA

        try:
            doc = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError):
            return None
        if not isinstance(doc, dict) or doc.get("schema") != HOUSE_SOURCE_SCHEMA \
                or doc.get("digest") != digest:
            return None
        kp = doc.get("king_pointer")
        return {"digest": digest, "king_pointer": kp} if isinstance(kp, str) and kp else None


class SSHBenchHost:
    """``host(digests, suites)``: one sweep on the bench host (module
    docstring). ``grants(digest)`` gives a presigned GET grant or ``None``;
    ``house_sources(digest)`` gives ``{"digest", "king_pointer"}`` for a
    digest without a grant that the bench host builds as the house (or
    ``None``); ``run`` is the ``subprocess.run``-shaped runner."""

    def __init__(self, hosts_path, *, cache_dir: str, budget_bytes: int, settings: Mapping,
                 grants: Callable[[str], Mapping | None] | None = None,
                 house_sources: Callable[[str], Mapping | None] | None = None,
                 run: Callable | None = None):
        self.hosts_path = Path(hosts_path)
        self.cache_dir = str(cache_dir)
        self.budget_bytes = int(budget_bytes)
        self.settings = dict(settings)
        missing = [k for k in SETTINGS_KEYS if k not in self.settings]
        if missing:
            raise ValueError(f"SSHBenchHost settings lack {missing}")
        self.timeout_per_checkpoint_s = float(
            self.settings.get("timeout_s_per_checkpoint", DEFAULT_TIMEOUT_S))
        self._grants = grants
        self._house_sources = house_sources
        self._run = run or subprocess.run
        self._contexts: dict[str, int] = {}

    def set_contexts(self, contexts: Mapping[str, int]) -> None:
        """Each digest's effective context for this settlement (W8c source)."""
        self._contexts = {str(d): int(c) for d, c in contexts.items()}

    def context_of(self, digest: str) -> int | None:
        """``digest``'s effective context of the last settlement (``None``:
        not set)."""
        c = self._contexts.get(str(digest))
        return None if c is None else int(c)

    def _resolve(self):
        from ..trainer.remote import load_hosts

        if not self.hosts_path.is_file():
            raise LaneDBenchHostError(f"{self.hosts_path}: no lane D bench hosts file")
        hosts = [h for h in load_hosts(self.hosts_path) if h.stage in ("any", "final")]
        if not hosts:
            raise LaneDBenchHostError(f"{self.hosts_path}: no final/any bench host")
        return hosts[0]

    def _request(self, digests: list[str], suites: list[str],
                 contexts: Mapping[str, int] | None = None) -> dict:
        ctx = self._contexts if contexts is None else {str(d): int(c)
                                                       for d, c in contexts.items()}
        missing = [d for d in digests if d not in ctx]
        if missing:
            raise LaneDBenchHostError(f"no effective context for {[d[:16] for d in missing]}")
        grants = {}
        for d in digests:
            g = None if self._grants is None else self._grants(d)
            grants[d] = None if g is None else dict(g)
        houses = {}
        for d in digests:
            src = None if grants[d] is not None or self._house_sources is None \
                else self._house_sources(d)
            if src is not None and src.get("digest") == d and src.get("king_pointer"):
                houses[d] = {"digest": d, "king_pointer": str(src["king_pointer"])}
        request = {"schema": REQUEST_SCHEMA, "digests": digests, "suites": suites,
                   "contexts": {d: ctx[d] for d in digests}, "grants": grants,
                   "settings": {k: self.settings[k] for k in SETTINGS_KEYS}}
        if houses:
            # optional key: a request without a house is byte-identical to before
            request["house_sources"] = houses
        return request

    @staticmethod
    def _checked(reply, digests: list[str]) -> dict:
        if not isinstance(reply, dict) or reply.get("schema") != REPLY_SCHEMA:
            raise LaneDBenchHostError(f"not a {REPLY_SCHEMA} reply")
        rows = reply.get("rows")
        if not isinstance(rows, dict):
            raise LaneDBenchHostError("reply rows is not an object")
        extra = sorted(set(rows) - set(digests))
        if extra:
            raise LaneDBenchHostError(f"reply names digests it was not asked for: {extra}")
        for dg, per in rows.items():
            if not isinstance(per, dict) or not all(
                    isinstance(s, str) and isinstance(e, dict) for s, e in per.items()):
                raise LaneDBenchHostError(f"reply rows for {dg[:16]} are malformed")
        return rows

    @staticmethod
    def _aggregates(reply: dict, digests: list[str]) -> dict:
        """The reply's optional per-suite aggregates (display only; ``{}``
        from a bench host that predates them)."""
        raw = reply.get("aggregates")
        if not isinstance(raw, dict):
            return {}
        return {dg: {s: dict(a) for s, a in per.items()
                     if isinstance(s, str) and isinstance(a, dict)}
                for dg, per in raw.items() if dg in digests and isinstance(per, dict)}

    def __call__(self, digests, suites, *, contexts: Mapping[str, int] | None = None) -> dict:
        """The gate's sweep. ``contexts`` overrides the settlement's map (the
        held-candidate prefetch, swept before the settlement sets it; owner
        2026-12-01); the rows are the same call's either way."""
        ds = [str(d) for d in digests]
        return self._checked(self._sweep(ds, [str(s) for s in suites], contexts=contexts), ds)

    def sweep_full(self, digests, suites, *, contexts: Mapping[str, int] | None = None,
                   timeout_s: float | None = None) -> dict:
        """One display-only sweep (the lane D king's full public bench): the
        ``__call__`` rows, each suite entry carrying the reply's
        ``aggregate`` (``{"status", "crps", "mase", "partial", …}``) when the
        bench host sent one. ``contexts`` overrides the settlement's map,
        ``timeout_s`` caps the allowance. Raises as ``__call__`` does."""
        ds = [str(d) for d in digests]
        reply = self._sweep(ds, [str(s) for s in suites], contexts=contexts,
                            timeout_s=timeout_s)
        rows = self._checked(reply, ds)
        aggs = self._aggregates(reply, ds)
        return {dg: {s: ({**e, "aggregate": aggs[dg][s]} if s in aggs.get(dg, {}) else e)
                     for s, e in per.items()} for dg, per in rows.items()}

    def purge(self, keep) -> dict:
        """Owner 2026-12-26: delete every checkpoint not in ``keep`` (the
        public digests) from the bench host's cache and its sweep work dir
        (``<cache_dir>/../lane_d_bench``, the sweep's default); live leases
        (a sweep in flight) are kept by the host. Returns the host's
        :data:`~cascade.eval.lane_d_cache.PURGE_SCHEMA` reply; raises when
        the host does not confirm it."""
        from ..eval.lane_d_cache import PURGE_SCHEMA
        from ..trainer.remote import build_ssh_argv

        host = self._resolve()
        work = posixpath.join(posixpath.dirname(self.cache_dir.rstrip("/")) or "/",
                              BENCH_WORK_DIR)
        args = [host.remote_python, "-m", "cascade.eval.lane_d_cache", "purge",
                "--cache-dir", self.cache_dir, "--budget-bytes", str(self.budget_bytes),
                "--work-dir", work]
        for dg in sorted(set(keep)):
            args += ["--keep", str(dg)]
        cmd = (f"cd {shlex.quote(host.workdir)} && timeout -k 30 {PURGE_TIMEOUT_S} "
               + " ".join(shlex.quote(a) for a in args))
        proc = self._run(build_ssh_argv(host, cmd), input=b"", capture_output=True,
                         timeout=PURGE_TIMEOUT_S + 60, check=False)
        err = (proc.stderr or b"").decode("utf-8", "replace")[-600:]
        if proc.returncode != 0:
            raise LaneDBenchHostError(f"{host.name}: lane D cache purge exited "
                                      f"{proc.returncode}: {err}")
        lines = [ln for ln in (proc.stdout or b"").decode("utf-8", "replace").splitlines()
                 if ln.strip()]
        try:
            reply = json.loads(lines[-1]) if lines else None
        except ValueError:
            reply = None
        if not isinstance(reply, dict) or reply.get("schema") != PURGE_SCHEMA:
            raise LaneDBenchHostError(f"{host.name}: not a {PURGE_SCHEMA} reply: {err}")
        return reply

    def _sweep(self, ds: list[str], ss: list[str], *,
               contexts: Mapping[str, int] | None = None,
               timeout_s: float | None = None) -> dict:
        request = self._request(ds, ss, contexts)
        host = self._resolve()
        from ..trainer.remote import build_ssh_argv

        env = ""
        if host.cuda_device is not None:
            env = f"CUDA_VISIBLE_DEVICES={shlex.quote(host.cuda_device)} "
        args = [host.remote_python, "-m", "cascade.eval.lane_d_bench_sweep", "sweep",
                "--cache-dir", self.cache_dir, "--budget-bytes", str(self.budget_bytes)]
        if host.chain_toml:
            args += ["--chain-toml", host.chain_toml]
        timeout = self.timeout_per_checkpoint_s * len(ds)
        if timeout_s is not None:
            timeout = min(timeout, float(timeout_s))
        # IR008: the sweep ends ON the host too (subprocess timeout= kills only
        # the local ssh client; the remote sidecar would keep running)
        cmd = (f"cd {shlex.quote(host.workdir)} && {env}timeout -k 30 {max(1, int(timeout))} "
               + " ".join(shlex.quote(a) for a in args))
        payload = json.dumps(request, sort_keys=True).encode("utf-8")
        proc = self._run(build_ssh_argv(host, cmd), input=payload, capture_output=True,
                         timeout=timeout, check=False)
        err = (proc.stderr or b"").decode("utf-8", "replace")[-600:]
        if proc.returncode != 0:
            raise LaneDBenchHostError(f"{host.name}: lane D bench sweep exited "
                                      f"{proc.returncode}: {err}")
        lines = [ln for ln in (proc.stdout or b"").decode("utf-8", "replace").splitlines()
                 if ln.strip()]
        if not lines:
            raise LaneDBenchHostError(f"{host.name}: lane D bench sweep answered nothing: {err}")
        try:
            reply = json.loads(lines[-1])
        except ValueError as e:
            raise LaneDBenchHostError(f"{host.name}: reply is not JSON ({e})") from e
        if not isinstance(reply, dict):
            raise LaneDBenchHostError(f"not a {REPLY_SCHEMA} reply")
        return reply


__all__ = ["REPLY_SCHEMA", "REQUEST_SCHEMA", "SETTINGS_KEYS", "HouseSidecarSource",
           "LaneDBenchHostError", "SSHBenchHost", "bench_settings"]
