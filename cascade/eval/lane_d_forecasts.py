"""Lane D eval-host forecasts (LANE_D_PLAN W8c, eval-host side;
``tests/accept/w8c/README.md``).

:func:`forecast_entry` computes one checkpoint's ``(n, horizon, 9)`` quantile
forecasts on a settlement's windows with the W5d scorer
(:func:`cascade.eval.lane_d_scorer.forecast_quantiles`, resolved at call
time) over the W15 prefetch cache (:class:`~cascade.eval.lane_d_cache.
PrefetchCache`):

* a verified cache hit is scored in place and makes no vault request;
* a miss with a W4 presigned ``grant`` fills the cache through
  :func:`~cascade.eval.lane_d_cache.prefetch_grant` (every W4 ingest guard
  runs before admission); a miss without one is ``checkpoint_unavailable``
  and nothing is scored.

Every failure is a typed :class:`LaneDForecastError`, so the box can tell the
miner's own fault (:data:`MINER_FAULT_CODES`: the miner's bytes refused at
ingest, or the scorer refusing the checkpoint / returning a malformed array)
from an infrastructure failure (the vault, the host): the box closes a
faulted ENTRY as ``checkpoint_fault`` and refuses the settlement tick on
anything else.

``python -m cascade.eval.lane_d_forecasts`` is the eval host's end of the
box's SSH transport (:class:`cascade.validator.lane_d_inputs.SSHEvalHost`):

* ``hello [--env NAME]`` prints the W4 :func:`~cascade.eval.lane_d_handshake.worker_hello`
  as one JSON line, with (rev6.18 B7) this host's scoring environment
  (:func:`~cascade.eval.lane_d_handshake.probe_environment`);
* ``public --cache-dir D --budget-bytes N [--public-root R]`` (rev6.18 A3,
  F4) reads one JSON :data:`PUBLIC_REQUEST_SCHEMA` request (one digest, the
  settlement's public draws) and prints one :data:`PUBLIC_REPLY_SCHEMA` line:
  the digest's per-window scores on the drawn series, plus the windows
  dropped at read time. Without ``--public-root`` the drawn series come from
  the Hippius mirror (``deploy/laned/public_mirror.toml``, ranged GETs behind
  the Lium-volume blob cache; owner 2026-11-24, #894), else from a local
  mirror at R. The settlement's cut windows are cut by its first digest and
  reused by the rest (live 2026-12-01; ``--cut-cache-dir``,
  :mod:`cascade.eval.lane_d_public_cut`);
* ``forecast --cache-dir D --budget-bytes N`` reads one request (an ``.npz``
  of the window histories plus a JSON ``meta`` record, :data:`REQUEST_SCHEMA`)
  from stdin and prints one :data:`REPLY_SCHEMA` JSON line: the quantiles, or
  the typed refusal. A malformed request exits 2 (a transport failure).

Torch-free at import: the scorer and the W4 finite check import torch
lazily, only when a checkpoint is scored or ingested.

Startup self-check (2026-11-26): ``public`` and ``forecast`` first look up the
third-party modules they will import later (:data:`HOST_MODULES`, by
:func:`importlib.util.find_spec`, nothing imported) and exit
:data:`EXIT_MISSING_MODULES` with one stderr line naming the missing modules
and the ``uv sync`` that installs them, before stdin is read. A fresh eval
host synced with ``--extra train`` only had no ``pyarrow`` and failed the
public half mid-settlement ("mirror read failed (ModuleNotFoundError: ...)").
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import logging
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np

from .lane_d_cache import CacheError, PrefetchCache, prefetch_grant

log = logging.getLogger("cascade.eval.lane_d_forecasts")
_HEX64 = re.compile(r"[0-9a-f]{64}")

FORECAST_ERROR_CODES = (
    "checkpoint_unavailable",   # not cached and no grant, or the vault fetch failed
    "checkpoint_refused",       # W4 ingest refused the miner's bytes
    "forecast_failed",          # the scorer crashed (the host's fault)
    "forecast_malformed",       # the scorer refused the checkpoint, or a bad array
)
# The codes that are the checkpoint's own fault: for an entry, the box records
# them as malformed forecasts and the settlement closes it (checkpoint_fault).
MINER_FAULT_CODES = ("checkpoint_refused", "forecast_malformed")

REQUEST_SCHEMA = "lane-d-forecast-request/1"
REPLY_SCHEMA = "lane-d-forecast-reply/1"
META_KEY = "meta"
HISTORY_KEY = "h{}"
N_LEVELS = 9


# The third-party modules each worker command imports lazily, and the
# pyproject extra that installs each (scripts/evalhost/profiles/*.toml
# uv_extras). ``boto3`` only when the public half reads the Hippius mirror.
# ``Crypto`` (pycryptodome, via the ``chain`` extra's bittensor): every command
# that may ingest through a grant decrypts a sealed entry (cascade.shared.
# entry_crypt, owner 2026-12-26). The live eval pod's venv had no chain extra
# (dry test 2026-12-26): without this every sealed entry failed its ingest as
# ModuleNotFoundError -> checkpoint_unavailable at each settlement.
HOST_MODULES = {
    "forecast": ("torch", "safetensors", "Crypto"),
    # W-OFFBOX: the settlement's pool phase forecasts like `forecast`
    "settle": ("torch", "safetensors", "Crypto"),
    "public": ("torch", "safetensors", "pyarrow", "Crypto"),
    # owner 2026-12-26: the augmentation guard's copies of the public half
    # (built from the public half's cached cut windows: no parquet read)
    "aug": ("torch", "safetensors", "Crypto"),
    # the warm sweep moves bytes only (no decode, no model)
    "warm-public": ("boto3",),
}
MIRROR_MODULES = ("boto3",)
MODULE_EXTRAS = {"torch": "train", "safetensors": "train", "pyarrow": "pool-forge",
                 "boto3": "hippius", "Crypto": "chain"}
EVAL_HOST_SYNC = ("uv sync --frozen --extra train --extra hippius --extra chain "
                  "--extra pool-forge")
EXIT_MISSING_MODULES = 3


def missing_host_modules(cmd: str, *, hippius_mirror: bool = False) -> list[str]:
    """The modules ``cmd`` needs that this interpreter cannot find (sorted).
    Looked up with :func:`importlib.util.find_spec`: nothing is imported."""
    names = list(HOST_MODULES.get(cmd, ()))
    if cmd in ("public", "aug") and hippius_mirror:
        names += MIRROR_MODULES
    missing = []
    for name in names:
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError):
            spec = None
        if spec is None:
            missing.append(name)
    return sorted(set(missing))


def check_host_modules(cmd: str, *, hippius_mirror: bool = False) -> str | None:
    """``None`` when every module ``cmd`` needs is installed, else the one-line
    refusal: the missing modules, the extras that carry them, the sync."""
    missing = missing_host_modules(cmd, hippius_mirror=hippius_mirror)
    if not missing:
        return None
    extras = sorted({MODULE_EXTRAS.get(m, "?") for m in missing})
    return (f"lane D eval host is missing module(s) {', '.join(missing)} needed by "
            f"`{cmd}` (pyproject extra(s): {', '.join(extras)}); run "
            f"`{EVAL_HOST_SYNC}` in the release dir (the eval-host profile's uv_extras)")


class LaneDForecastError(RuntimeError):
    """A typed eval-host refusal; ``code`` is in :data:`FORECAST_ERROR_CODES`.
    The underlying error, if any, is chained as ``__cause__``."""

    def __init__(self, code: str, message: str = ""):
        if code not in FORECAST_ERROR_CODES:
            raise ValueError(f"LaneDForecastError: unknown code {code!r}")
        super().__init__(f"{code}: {message}" if message else code)
        self.code = code
        self.detail = message


def _default_scorer() -> Callable:
    """The W5d scorer, looked up at call time (never bound at import)."""
    from . import lane_d_scorer

    return lane_d_scorer.forecast_quantiles


def _checkpoint(cache: PrefetchCache, digest: str, grant: Mapping | None, *, contract,
                expect) -> Path:
    try:
        hit = cache.get(digest)
    except CacheError as e:
        raise LaneDForecastError("checkpoint_refused", f"{digest!r}: {e}") from e
    if hit is not None:
        return hit
    if grant is None:
        raise LaneDForecastError("checkpoint_unavailable",
                                 f"{digest} is not cached and no grant was given")
    if not isinstance(grant, Mapping) or grant.get("digest") != digest:
        raise LaneDForecastError("checkpoint_unavailable",
                                 f"the grant does not name {digest}")
    from .lane_d_ingest import IngestCode, IngestError

    try:
        return prefetch_grant(cache, dict(grant), contract=contract, expect=expect)
    except IngestError as e:
        code = ("checkpoint_unavailable" if e.code == IngestCode.FETCH_FAILED
                else "checkpoint_refused")
        raise LaneDForecastError(code, f"{digest}: ingest refused ({e})") from e
    except CacheError as e:
        # over_budget is the host's (its pins fill the cache); a fill that
        # does not hash to its digest is the bytes'.
        code = "checkpoint_unavailable" if e.code == "over_budget" else "checkpoint_refused"
        raise LaneDForecastError(code, f"{digest}: cache refused ({e})") from e
    except Exception as e:  # noqa: BLE001 — a vault, disk or contract fault: not the miner's
        raise LaneDForecastError("checkpoint_unavailable",
                                 f"{digest}: prefetch failed ({type(e).__name__}: {e})") from e


def _scoring_lease(cache, digest):
    """``cache.lease(digest)`` (W15 shared-root lease) for a well-formed
    digest; a malformed one is left to :func:`_checkpoint` to refuse."""
    lease = getattr(cache, "lease", None)
    if lease is None or not isinstance(digest, str) or not _HEX64.fullmatch(digest):
        return contextlib.nullcontext()
    return lease(digest)


def forecast_entry(cache: PrefetchCache, digest: str, windows: Sequence[Mapping], *,
                   context: int, horizon: int, contexts, grant: Mapping | None = None,
                   contract=None, expect=None, device: str = "cpu",
                   forecast: Callable | None = None) -> np.ndarray:
    """``(len(windows), horizon, 9)`` forecasts of the checkpoint ``digest``
    on ``windows`` (``[{"window_id", "history"}]``, in that order) at
    ``context``; ``contexts`` is the armed ``[lane_d] contexts``. Raises
    :class:`LaneDForecastError` (see the module docstring)."""
    wins = list(windows)
    # The entry is leased from before the fetch until the forecast is done, so
    # no other process sharing the cache root evicts it mid-score.
    with _scoring_lease(cache, digest):
        ckpt = _checkpoint(cache, digest, grant, contract=contract, expect=expect)
        scorer = _default_scorer() if forecast is None else forecast
        try:
            out = scorer(ckpt, [w["history"] for w in wins], context=context, horizon=horizon,
                         contexts=contexts, device=device)
        except ValueError as e:
            raise LaneDForecastError("forecast_malformed",
                                     f"{digest}: scorer refused ({e})") from e
        except Exception as e:  # noqa: BLE001 — a crash (OOM, driver) is the host's
            raise LaneDForecastError("forecast_failed",
                                     f"{digest}: scorer failed ({type(e).__name__}: {e})") from e
    try:
        arr = np.asarray(out, dtype=np.float64)
    except (TypeError, ValueError) as e:
        raise LaneDForecastError("forecast_malformed",
                                 f"{digest}: the scorer returned no array ({e})") from e
    # rev6.18 A4 (F2): one row per univariate window, C per (C, L) window.
    want = (sum(_forecast_rows([w["history"] for w in wins])), int(horizon), N_LEVELS)
    if arr.shape != want or not np.isfinite(arr).all():
        raise LaneDForecastError("forecast_malformed",
                                 f"{digest}: forecasts {arr.shape} are not a finite {want}")
    return arr


# ── the eval host's end of the SSH transport ─────────────────────────────────


def _forecast_rows(histories) -> list[int]:
    """Rows per window of the scorer's output (numpy only; the scorer's
    :func:`~cascade.eval.lane_d_scorer.forecast_rows` rule)."""
    out = []
    for h in histories:
        shape = np.shape(h)
        out.append(int(shape[0]) if len(shape) == 2 and int(shape[0]) > 1 else 1)
    return out


def _history_array(h) -> np.ndarray:
    """A univariate history flat ``(L,)``; a ``(C, L)`` one (C ≥ 2) kept 2-D."""
    a = np.asarray(h, dtype=np.float64)
    return a if a.ndim == 2 and a.shape[0] > 1 else a.reshape(-1)


def encode_request(meta: Mapping, histories: Sequence) -> bytes:
    """The ``.npz`` request bytes: ``meta`` as JSON bytes, one float64 array
    per window history (``h0``, ``h1``, ...), in window order. A univariate
    history is flat ``(L,)`` as before; a multichannel one is ``(C, L)``
    (rev6.18 A4)."""
    arrays = {HISTORY_KEY.format(i): _history_array(h) for i, h in enumerate(histories)}
    arrays[META_KEY] = np.frombuffer(json.dumps(dict(meta), sort_keys=True).encode("utf-8"),
                                     dtype=np.uint8)
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def decode_request(raw: bytes) -> tuple[dict, list[np.ndarray]]:
    """``(meta, histories)`` of :func:`encode_request` bytes; ``ValueError``
    on anything else."""
    try:
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            meta = json.loads(bytes(z[META_KEY].tobytes()).decode("utf-8"))
            if not isinstance(meta, dict) or meta.get("schema") != REQUEST_SCHEMA:
                raise ValueError(f"not a {REQUEST_SCHEMA} request")
            ids = meta.get("window_ids")
            if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
                raise ValueError("window_ids must be a list of str")
            histories = [np.asarray(z[HISTORY_KEY.format(i)], dtype=np.float64)
                         for i in range(len(ids))]
            if any(h.ndim not in (1, 2) for h in histories):
                raise ValueError("a history is neither (L,) nor (C, L)")
    except (OSError, KeyError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError(f"malformed lane D forecast request ({type(e).__name__}: {e})") from e
    return meta, histories


def _int_field(meta: Mapping, name: str) -> int:
    v = meta.get(name)
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError(f"request {name} must be an int; got {v!r}")
    return v


def _lane_d_contract(chain_toml):
    """The ``cascade_pyramid`` contract this host's chain.toml pins (what W4
    ingest checks an entry against)."""
    from ..shared.config import load_chain_config
    from .lane_d_ingest import LANE_D_ARCH

    cfg = load_chain_config(chain_toml)
    for c in (getattr(cfg.training, "v2_contract", None), cfg.training.primary_size):
        if c is not None and getattr(c, "base_arch", "") == LANE_D_ARCH:
            return c
    raise ValueError(f"the chain.toml pins no {LANE_D_ARCH} contract")


def forecast_on_host(digest: str, windows: Sequence[Mapping], *, cache_dir,
                     budget_bytes: int, device: str, context: int, horizon: int, contexts,
                     pinned: Mapping, grant: Mapping | None, chain_toml=None) -> np.ndarray:
    """One digest's forecasts on this host's prefetch cache (the body of a
    ``forecast`` request, and of each digest of a W-OFFBOX ``settle``
    request); every refusal is a :class:`LaneDForecastError`."""
    cache = PrefetchCache(cache_dir, budget_bytes=int(budget_bytes),
                          king_d=pinned.get("king_d") or None, house=pinned.get("house") or None)
    try:
        contract = None
        if grant is not None and digest not in cache.entries():
            try:
                contract = _lane_d_contract(chain_toml)
            except Exception as e:  # noqa: BLE001 — this host's config, not the miner's bytes
                raise LaneDForecastError("checkpoint_unavailable",
                                         f"no lane D contract to ingest against ({e})") from e
        return forecast_entry(cache, digest, windows, context=context, horizon=horizon,
                              contexts=tuple(contexts), grant=grant, contract=contract,
                              device=device)
    except CacheError as e:
        raise LaneDForecastError("checkpoint_refused", str(e)) from e


def serve_forecast(raw: bytes, *, cache_dir, budget_bytes: int, device: str,
                   chain_toml=None) -> dict:
    """Answer one request: the :data:`REPLY_SCHEMA` record. ``ValueError`` on
    a malformed request (never answered as a checkpoint's fault)."""
    meta, histories = decode_request(raw)
    digest = meta.get("digest")
    if not isinstance(digest, str):
        raise ValueError(f"request digest must be a str; got {digest!r}")
    context, horizon = _int_field(meta, "context"), _int_field(meta, "horizon")
    contexts = meta.get("contexts")
    if not isinstance(contexts, list) or not all(type(c) is int for c in contexts):
        raise ValueError(f"request contexts must be a list of int; got {contexts!r}")
    pinned = meta.get("pinned") or {}
    if not isinstance(pinned, dict):
        raise ValueError("request pinned must be an object")
    grant = meta.get("grant")
    if grant is not None and not isinstance(grant, dict):
        raise ValueError("request grant must be an object or null")
    windows = [{"window_id": wid, "history": h}
               for wid, h in zip(meta["window_ids"], histories, strict=True)]
    try:
        q = forecast_on_host(digest, windows, cache_dir=cache_dir, budget_bytes=budget_bytes,
                             device=device, context=context, horizon=horizon,
                             contexts=contexts, pinned=pinned, grant=grant,
                             chain_toml=chain_toml)
    except LaneDForecastError as e:
        log.warning("lane_d_forecast_refused %s digest=%s detail=%s", e.code, digest, e.detail)
        return {"schema": REPLY_SCHEMA, "ok": False, "code": e.code, "detail": e.detail}
    log.info("lane_d_forecast_ok digest=%s windows=%d context=%d", digest, len(windows), context)
    return {"schema": REPLY_SCHEMA, "ok": True, "quantiles": q.tolist()}


# ── rev6.18 A3 (F4): the public half on the eval host ───────────────────────

PUBLIC_REQUEST_SCHEMA = "lane-d-public-request/1"
PUBLIC_REPLY_SCHEMA = "lane-d-public-reply/1"
PUBLIC_INDEX_DIR = "index"
PUBLIC_DATA_DIR = "data"


def _split_rows(arr: np.ndarray, windows: Sequence[Mapping]) -> dict:
    """``{window_id: (h, 9) | (k, h, 9)}`` of a window-major forecast array."""
    out, i = {}, 0
    for w, k in zip(windows, _forecast_rows([w["history"] for w in windows]), strict=True):
        out[w["window_id"]] = arr[i] if k == 1 else arr[i:i + k]
        i += k
    return out


def public_scores_entry(cache: PrefetchCache, digest: str, draws: Sequence[Mapping], *,
                        public_root, context: int, horizon: int, contexts,
                        block_hash: str | None, max_channels: int,
                        grant: Mapping | None = None, contract=None, expect=None,
                        device: str = "cpu", forecast: Callable | None = None,
                        mirror=None, keep: Mapping | None = None,
                        cut_cache=None) -> dict:
    """One checkpoint's per-window scores on the settlement's public draws
    (rev6.18 A3, F4): each source's drawn series are read from the Hippius
    mirror when ``mirror`` is given (:class:`~cascade.eval.lane_d_public_mirror.
    PublicMirror`: only the drawn series' row groups, volume cache first;
    owner 2026-11-24, #894), else from this host's local mirror
    (``<public_root>/<source>/data``, its index at ``.../index``):
    :func:`~cascade.validator.lane_d_public.read_public_windows`, F2's
    channel rule with ``block_hash`` / ``max_channels``), forecast at
    ``context`` (:func:`forecast_entry`, each history cut to its last
    ``context`` points) and scored by the lane D per-window API
    (:func:`~cascade.validator.lane_d_public.score_public_windows`).
    ``{"scores": {source: [{window_id, family, crps, mase}]}, "dropped":
    {source: [{window_id, reason}]}}``; the drops depend on the data only, so
    they are the same for every digest. Raises :class:`LaneDForecastError`.

    ``keep`` (owner 2026-11-30; ``{"total", "series": {source: n}}`` of the
    request): only the judged set is forecast and scored
    (:func:`~cascade.validator.lane_d_public.keep_public` over the windows
    that survive the data rules, by ``block_hash``); ``dropped`` stays the
    data drops, from which the validator re-derives the same set. Without
    it (a request of an older validator) every surviving window is scored.

    ``cut_cache`` (live 2026-12-01; :class:`~cascade.eval.lane_d_public_cut.
    CutCache`): the settlement's cut windows and drops are read and cut once
    and reused by every later digest of the same draws (and by a retry after
    a restart); the same windows, so the same scores and drops."""
    from ..validator.lane_d_public import score_public_windows

    if mirror is None and public_root is None:
        raise LaneDForecastError("forecast_failed", "no public mirror: neither a Hippius "
                                 "mirror nor a local public root")
    got = None
    if cut_cache is not None:
        from .lane_d_public_cut import cut_key

        key = cut_key(draws, block_hash=block_hash, max_channels=max_channels,
                      context=context, horizon=horizon, contexts=contexts, keep=keep)
        got = cut_cache.load(key)
    if got is None:
        got = _cut_public_windows(draws, public_root=public_root, block_hash=block_hash,
                                  max_channels=max_channels, mirror=mirror, keep=keep)
        if cut_cache is not None:
            cut_cache.store(key, *got)
    windows, dropped = got
    # owner 2026-11-27: each public window is forecast at its own h (its
    # target's length); one forecast per horizon group, windows in id order
    # inside it. Under the fixed rule every window is one group at
    # ``horizon``: the pre-band single call.
    by_h: dict[int, list[dict]] = {}
    for w in windows:
        by_h.setdefault(int(np.shape(w["target"])[-1]), []).append(w)
    fc: dict = {}
    for hz in sorted(by_h):
        cut = [{"window_id": w["window_id"],
                "history": np.asarray(w["history"])[..., -int(context):]} for w in by_h[hz]]
        arr = forecast_entry(cache, digest, cut, context=context, horizon=hz,
                             contexts=contexts, grant=grant, contract=contract, expect=expect,
                             device=device, forecast=forecast)
        fc.update(_split_rows(arr, cut))
    per = score_public_windows(windows, {digest: fc}).get(digest, {})
    return {"scores": {src: per.get(src, []) for src in sorted(dropped)}, "dropped": dropped}


def _cut_public_windows(draws: Sequence[Mapping], *, public_root, block_hash: str | None,
                        max_channels: int, mirror=None,
                        keep: Mapping | None = None) -> tuple[list[dict], dict]:
    """The settlement's judged public windows (``window_id`` order) and the
    data drops per source: every draw's series read and cut, then the size
    rule. The same for every digest of the settlement."""
    from ..validator.lane_d_public import keep_public, read_public_windows

    windows, dropped = [], {}
    for d in draws:
        src = str(d["source"])
        try:
            if mirror is not None:
                index_dir, reader = mirror.reader(dict(d))
                # the mirror's bounded read pool (PublicMirror.workers)
                par = ({"workers": int(mirror.workers)}
                       if getattr(mirror, "workers", None) else {})
                ws, drops = read_public_windows(dict(d), index_dir=index_dir, reader=reader,
                                                block_hash=block_hash,
                                                max_channels=int(max_channels), **par)
            else:
                root = Path(public_root)
                ws, drops = read_public_windows(dict(d), index_dir=root / src / PUBLIC_INDEX_DIR,
                                                data_root=root / src / PUBLIC_DATA_DIR,
                                                block_hash=block_hash,
                                                max_channels=int(max_channels))
        except Exception as e:  # noqa: BLE001 — this host's mirror, never the miner's bytes
            raise LaneDForecastError("forecast_failed",
                                     f"public {src}: mirror read failed ({type(e).__name__}: "
                                     f"{e})") from e
        windows += ws
        dropped[src] = drops
    windows.sort(key=lambda w: w["window_id"])
    if keep is not None:
        windows, _ = keep_public(windows, boundary_block_hash=str(block_hash),
                                 series=keep["series"], total=int(keep["total"]))
    return windows, dropped


def spare_windows(draws: Sequence[Mapping], kept: Sequence[Mapping], rule: Mapping, *,
                  public_root, block_hash: str | None, max_channels: int,
                  mirror=None) -> list[dict]:
    """Owner 2027-01-01 (#1175 follow-up): the confirmation draw's parents on
    this host: :func:`cascade.shared.crown_integrity.spare_ids` over the
    draws' windows (metadata) and the kept cut ``kept`` (the verdict's
    parents), at most ``rule["n"]``, then ONLY those series read and cut
    (:func:`_cut_public_windows` without the size rule; the data rules drop a
    window that cannot be scored, as the box's signed drops do). Disjoint
    from the kept cut by window and by series."""
    from ..shared import crown_integrity as CI

    if rule.get("rule") != CI.CONFIRM_PARENTS_RULE:
        raise ValueError(f"confirm_parents rule {rule.get('rule')!r} is not "
                         f"{CI.CONFIRM_PARENTS_RULE!r}")
    meta = [w for d in draws for w in d["windows"]]
    ids = set(CI.spare_ids(meta, [w["window_id"] for w in kept], block_hash=block_hash,
                           n=int(rule["n"])))
    if not ids:
        return []
    sub = [{**d, "windows": [w for w in d["windows"] if w["window_id"] in ids]} for d in draws]
    sub = [d for d in sub if d["windows"]]
    windows, _drops = _cut_public_windows(sub, public_root=public_root, block_hash=block_hash,
                                          max_channels=max_channels, mirror=mirror, keep=None)
    return windows


def public_mirror(*, mirror_config=None, cache_dir=None, budget_bytes: int | None = None,
                  workers: int | None = None):
    """The Hippius mirror of ``deploy/laned/public_mirror.toml`` (or
    ``mirror_config``): its stores in order (Hippius, then R2) behind the
    volume cache at ``cache_dir`` (default: the config's, the Lium volume),
    reading ``workers`` series at once (default: the config's
    ``read_workers``)."""
    from .lane_d_public_mirror import load_mirror_config, mirror_from_config

    return mirror_from_config(load_mirror_config(mirror_config), cache_dir=cache_dir,
                              budget_bytes=budget_bytes, workers=workers)


def warm_public(mirror, sources: Mapping[str, str], *, workers: int,
                budget_bytes: int | None = None, dry_run: bool = False,
                out=None) -> int:
    """``warm-public``: fill ``mirror``'s volume cache with each source's
    whole mirror (``{source: index_sha256}``,
    :meth:`~cascade.eval.lane_d_public_mirror.PublicMirror.warm`). Prints
    ``WARM`` progress lines and one ``WARMED`` (or ``PLAN`` with
    ``dry_run``) line per source to ``out`` (stdout); exit 0, or 1 when a
    span failed (rerun the same command: it resumes)."""
    out = out or sys.stdout
    gib = 2**30

    def line(tag: str, st: Mapping) -> None:
        rate = st.get("fetched_bytes", 0) / max(st.get("seconds", 0.0), 1e-9) / 2**20
        left = max(0, st.get("planned_bytes", 0) - st.get("fetched_bytes", 0))
        eta = left / max(rate * 2**20, 1e-9) if st.get("fetched_bytes") else float("nan")
        print(f"{tag} source={st['source']} blobs={st['blobs']} cached={st['cached']} "
              f"cached_gib={st['cached_bytes'] / gib:.2f} "
              f"missing_gib={st['missing_bytes'] / gib:.2f} "
              f"planned_gib={st['planned_bytes'] / gib:.2f} fits={st['fits']}"
              + ("" if tag == "PLAN" else
                 f" spans={st['done_spans']}/{st['spans']} "
                 f"fetched_gib={st['fetched_bytes'] / gib:.2f} rate_mib_s={rate:.1f} "
                 f"eta_s={eta:.0f} failed={st['failed_spans']} seconds={st['seconds']:.0f}"),
              file=out, flush=True)

    rc = 0
    for src in sorted(sources):
        if dry_run:
            plan = mirror.warm_plan(src, sources[src], budget_bytes=budget_bytes)
            plan["spans"] = len(plan["spans"])
            line("PLAN", plan)
            continue
        st = mirror.warm(src, sources[src], workers=int(workers), budget_bytes=budget_bytes,
                         progress=lambda x: line("WARM", x))
        line("WARMED", st)
        if st["failed_spans"]:
            rc = 1
    return rc


def _keep_field(meta: Mapping, draws: Sequence[Mapping]) -> dict | None:
    """The request's optional ``keep`` (owner 2026-11-30): ``{"schema":
    "lane-d-public-keep/1", "total": int >= 1, "series": {source: int}}``
    naming every drawn source, or ``None`` when the request has none (an
    older validator). ``ValueError`` on anything else."""
    from ..validator.lane_d_public import PUBLIC_KEEP_SCHEMA

    keep = meta.get("keep")
    if keep is None:
        return None
    series = keep.get("series") if isinstance(keep, dict) else None
    if (not isinstance(keep, dict) or keep.get("schema") != PUBLIC_KEEP_SCHEMA
            or type(keep.get("total")) is not int or keep["total"] < 1
            or not isinstance(series, dict)
            or sorted(series) != sorted(str(d.get("source")) for d in draws)
            or any(type(v) is not int or v < 0 for v in series.values())
            or sum(series.values()) < 1 or not isinstance(meta.get("block_hash"), str)):
        raise ValueError(f"request keep is not a {PUBLIC_KEEP_SCHEMA} rule over the drawn "
                         "sources")
    return {"total": keep["total"], "series": dict(series)}


def serve_public(raw: bytes, *, cache_dir, budget_bytes: int, device: str, public_root=None,
                 chain_toml=None, mirror=None, cut_cache=None) -> dict:
    """Answer one :data:`PUBLIC_REQUEST_SCHEMA` request (JSON): the
    :data:`PUBLIC_REPLY_SCHEMA` record. ``ValueError`` on a malformed request.
    Without ``public_root`` the series come from ``mirror`` (default: the
    release's Hippius mirror config, :func:`public_mirror`). ``cut_cache``
    (:class:`~cascade.eval.lane_d_public_cut.CutCache`): the settlement's cut
    windows, cut by the first digest and reused by the rest."""
    try:
        meta = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError(f"malformed lane D public request ({e})") from e
    if not isinstance(meta, dict) or meta.get("schema") != PUBLIC_REQUEST_SCHEMA:
        raise ValueError(f"not a {PUBLIC_REQUEST_SCHEMA} request")
    digest = meta.get("digest")
    if not isinstance(digest, str):
        raise ValueError(f"request digest must be a str; got {digest!r}")
    context, horizon = _int_field(meta, "context"), _int_field(meta, "horizon")
    max_channels = _int_field(meta, "max_channels")
    contexts = meta.get("contexts")
    if not isinstance(contexts, list) or not all(type(c) is int for c in contexts):
        raise ValueError(f"request contexts must be a list of int; got {contexts!r}")
    draws = meta.get("draws")
    if not isinstance(draws, list) or not all(isinstance(d, dict) for d in draws):
        raise ValueError("request draws must be a list of objects")
    pinned = meta.get("pinned") or {}
    grant = meta.get("grant")
    if not isinstance(pinned, dict) or (grant is not None and not isinstance(grant, dict)):
        raise ValueError("request pinned / grant must be objects")
    keep = _keep_field(meta, draws)
    cache = PrefetchCache(cache_dir, budget_bytes=int(budget_bytes),
                          king_d=pinned.get("king_d") or None, house=pinned.get("house") or None)
    try:
        contract = None
        if grant is not None and digest not in cache.entries():
            try:
                contract = _lane_d_contract(chain_toml)
            except Exception as e:  # noqa: BLE001 — this host's config, not the miner's bytes
                raise LaneDForecastError("checkpoint_unavailable",
                                         f"no lane D contract to ingest against ({e})") from e
        if public_root is None and mirror is None:
            try:
                mirror = public_mirror()
            except Exception as e:  # noqa: BLE001 — this host's config, not the miner's bytes
                raise LaneDForecastError("forecast_failed",
                                         f"no public mirror config ({e})") from e
        got = public_scores_entry(cache, digest, draws, public_root=public_root,
                                  context=context, horizon=horizon, contexts=tuple(contexts),
                                  block_hash=meta.get("block_hash"),
                                  max_channels=max_channels, grant=grant, contract=contract,
                                  device=device, mirror=None if public_root is not None
                                  else mirror, keep=keep, cut_cache=cut_cache)
    except LaneDForecastError as e:
        log.warning("lane_d_public_refused %s digest=%s detail=%s", e.code, digest, e.detail)
        return {"schema": PUBLIC_REPLY_SCHEMA, "ok": False, "code": e.code, "detail": e.detail}
    except CacheError as e:
        return {"schema": PUBLIC_REPLY_SCHEMA, "ok": False, "code": "checkpoint_refused",
                "detail": str(e)}
    log.info("lane_d_public_ok digest=%s context=%d", digest, context)
    return {"schema": PUBLIC_REPLY_SCHEMA, "ok": True, **got}


def serve_aug(raw: bytes, *, cache_dir, budget_bytes: int, device: str, chain_toml=None,
              cut_cache=None, pool_root=None, forecast: Callable | None = None,
              honest_forecast: Callable | None = None, mirror=None, public_root=None) -> dict:
    """Answer one ``aug`` request (owner 2026-12-26, the augmentation guard;
    :mod:`cascade.validator.lane_d_aug`): a public request's fields (the
    same digest, draws, context and keep rule the public half was scored on)
    under :data:`~cascade.validator.lane_d_aug.AUG_COMMAND_SCHEMA` plus the
    box's ``aug`` spec. The settlement's aug windows are built once from the
    kept public windows alone (ONLY from ``cut_cache``, as the public half cut
    them: a miss is a refusal, never a second cut; owner 2026-12-28: the
    ``tsmix`` partners are other kept public windows, never live pool data,
    so ``pool_root`` is accepted and unused), then
    forecast and scored for this digest. The reply is
    :data:`~cascade.validator.lane_d_aug.AUG_REPLY_SCHEMA`: the per-window
    rows, or ``ok: false`` with the reason. Nothing here reads or writes the
    public half's reply. ``ValueError`` on a malformed request.

    Owner 2026-12-28 21:40: on the ADAPTIVE command the digest may name an
    OUTSIDE honest panel model (:func:`cascade.shared.aug_honest.panel_id`,
    Timestral-209M): it is forecast from its pinned snapshot
    (:func:`~cascade.validator.lane_d_aug_adaptive.honest_forecaster`;
    ``honest_forecast`` in tests) and the copies' parents are scored too.

    Owner 2027-01-01 (#1175 follow-up): a disguise spec's confirmation seed
    is built on the draw's SPARE windows (:func:`spare_windows`, read from
    ``mirror`` / ``public_root``: only those series), never on the kept cut."""
    from ..shared.aug_panel import panel_of_id
    from ..validator.lane_d_aug import (
        AUG_COMMAND_SCHEMA,
        AUG_REPLY_SCHEMA,
        aug_key,
        aug_scores_entry,
        check_aug_request,
    )
    from ..validator.lane_d_aug_adaptive import (
        AUGX_REQUEST_SCHEMA,
        adaptive_scores_entry,
        check_adaptive_request,
    )

    try:
        meta = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError(f"malformed lane D aug request ({e})") from e
    if not isinstance(meta, dict) or meta.get("schema") != AUG_COMMAND_SCHEMA:
        raise ValueError(f"not a {AUG_COMMAND_SCHEMA} request")
    digest = meta.get("digest")
    if not isinstance(digest, str):
        raise ValueError(f"request digest must be a str; got {digest!r}")
    context, horizon = _int_field(meta, "context"), _int_field(meta, "horizon")
    max_channels = _int_field(meta, "max_channels")
    contexts = meta.get("contexts")
    if not isinstance(contexts, list) or not all(type(c) is int for c in contexts):
        raise ValueError(f"request contexts must be a list of int; got {contexts!r}")
    draws = meta.get("draws")
    if not isinstance(draws, list) or not all(isinstance(d, dict) for d in draws):
        raise ValueError("request draws must be a list of objects")
    pinned = meta.get("pinned") or {}
    grant = meta.get("grant")
    if not isinstance(pinned, dict) or (grant is not None and not isinstance(grant, dict)):
        raise ValueError("request pinned / grant must be objects")
    block_hash = meta.get("block_hash")
    if not isinstance(block_hash, str):
        raise ValueError("an aug request needs the boundary block hash")
    keep = _keep_field(meta, draws)
    # owner 2026-12-28: the adaptive guard's spec rides the same command
    # (lane_d_aug_adaptive; its copies come from the host's private dir)
    raw_spec = meta.get("aug")
    adaptive = isinstance(raw_spec, dict) and raw_spec.get("schema") == AUGX_REQUEST_SCHEMA
    # owner 2026-12-28 ~23:40: the disguised public half's per-family copies
    # (cascade/validator/lane_d_disguise.py) ride the same command
    from ..validator.lane_d_disguise import REQUEST_SCHEMA as DISGUISE_REQUEST_SCHEMA
    from ..validator.lane_d_disguise import check_disguise_request

    disguise = isinstance(raw_spec, dict) and raw_spec.get("schema") == DISGUISE_REQUEST_SCHEMA
    spec = (check_adaptive_request(raw_spec) if adaptive
            else check_disguise_request(raw_spec) if disguise else check_aug_request(raw_spec))
    cache = PrefetchCache(cache_dir, budget_bytes=int(budget_bytes),
                          king_d=pinned.get("king_d") or None, house=pinned.get("house") or None)
    # re-audit N3: ``score_groups`` picks what one call scores, never the copies
    key = aug_key(draws=draws, block_hash=block_hash, max_channels=max_channels,
                  contexts=contexts, keep=keep,
                  spec={k: v for k, v in spec.items() if k != "score_groups"})
    try:
        contract = None
        if grant is not None and digest not in cache.entries():
            try:
                contract = _lane_d_contract(chain_toml)
            except Exception as e:  # noqa: BLE001 — this host's config, not the miner's bytes
                raise LaneDForecastError("checkpoint_unavailable",
                                         f"no lane D contract to ingest against ({e})") from e

        def parents_of() -> list[dict]:
            # Only the public half's own cut (bounded time): re-cutting the
            # draws here would add ~12 min of CPU to a settlement for a
            # shadow check, so a missing cut is this digest's refusal.
            # Re-audit 6 (H-D1): the cut windows do not depend on the context
            # (only its key does), so a cut the public half made at ANY of
            # the armed contexts serves this digest (a retro king at a
            # context nothing judged at the pin boundary)
            got = None
            if cut_cache is not None:
                from .lane_d_public_cut import cut_key

                for c in dict.fromkeys([int(context), *[int(x) for x in contexts]]):
                    ck = cut_key(draws, block_hash=block_hash, max_channels=max_channels,
                                 context=c, horizon=horizon, contexts=contexts, keep=keep)
                    got = cut_cache.load(ck)
                    if got is not None:
                        break
            if got is None:
                raise RuntimeError("aug_no_cut: the public half's cut windows are not in the "
                                   "cut cache (no aug copies without them)")
            return got[0]

        def spare_of(parents, rule) -> list[dict]:
            # owner 2027-01-01 (#1175 follow-up): the confirmation's ADDITIONAL
            # parents: the draw's spare windows (crown_integrity.spare_ids over
            # the draws' metadata and the kept cut), read from the mirror (only
            # these series; the data rules drop what cannot be scored)
            if mirror is None and public_root is None:
                raise RuntimeError("no public mirror for the confirmation's spare parents")
            return spare_windows(draws, parents, rule, public_root=public_root,
                                 block_hash=block_hash, max_channels=max_channels,
                                 mirror=mirror)

        def fc(cut, hz):
            return forecast_entry(cache, digest, cut, context=context, horizon=hz,
                                  contexts=tuple(contexts), grant=grant, contract=contract,
                                  device=device, forecast=forecast)

        honest = None
        if str(digest).startswith("honest:"):
            if not adaptive and not disguise:
                raise LaneDForecastError("forecast_failed",
                                         "honest_unavailable: an honest panel model is scored "
                                         "on the adaptive or disguised copies only")
            from ..validator.lane_d_aug_adaptive import honest_forecaster, spec_panel
            from ..validator.lane_d_disguise import spec_panel as disguise_panel

            honest = panel_of_id(digest, spec_panel(spec) if adaptive else disguise_panel(spec))
            if honest is None:
                raise LaneDForecastError("forecast_failed",
                                         f"honest_unavailable: {digest} is not in the spec's "
                                         f"panel")

            try:
                fc = honest_forecaster(honest, device=device, forecast=honest_forecast)
            except Exception as e:  # noqa: BLE001 — this host's install, never a miner's
                raise LaneDForecastError("forecast_failed",
                                         f"honest_unavailable: {honest.name}: "
                                         f"{type(e).__name__}: {e}"[:300]) from e
            if adaptive:
                body = adaptive_scores_entry(fc, parents_of=parents_of, spec=spec,
                                             block_hash=block_hash, key=key, context=context,
                                             cut_cache=cut_cache, score_parents=True)
            else:
                body = aug_scores_entry(fc, parents_of=parents_of, spec=spec,
                                        block_hash=block_hash, key=key, context=context,
                                        cut_cache=cut_cache, spare_of=spare_of)
        elif adaptive:
            body = adaptive_scores_entry(fc, parents_of=parents_of, spec=spec,
                                         block_hash=block_hash, key=key, context=context,
                                         cut_cache=cut_cache)
        else:
            body = aug_scores_entry(fc, parents_of=parents_of, spec=spec, block_hash=block_hash,
                                    key=key, context=context, cut_cache=cut_cache,
                                    spare_of=spare_of)
    except LaneDForecastError as e:
        log.warning("lane_d_aug_refused %s digest=%s detail=%s", e.code, digest, e.detail)
        return {"schema": AUG_REPLY_SCHEMA, "ok": False, "code": e.code, "detail": e.detail}
    except Exception as e:  # noqa: BLE001 — shadow: any failure is reported, never raised
        log.warning("lane_d_aug_failed digest=%s %s: %s", digest, type(e).__name__, e)
        return {"schema": AUG_REPLY_SCHEMA, "ok": False, "code": "aug_failed",
                "detail": f"{type(e).__name__}: {e}"[:300]}
    log.info("lane_d_aug_ok digest=%s context=%d windows=%d build_s=%.1f forecast_s=%.1f",
             digest, context, body["windows"], body["seconds"]["build"],
             body["seconds"]["forecast"])
    return body


def _public_args(q) -> None:
    """The ``public`` command's options (the ``aug`` command takes the same)."""
    q.add_argument("--cache-dir", type=Path, required=True, help="the W15 prefetch cache root")
    q.add_argument("--budget-bytes", type=int, required=True, help="the cache byte budget")
    q.add_argument("--device", default="cuda")
    q.add_argument("--public-root", type=Path, default=None,
                   help="a LOCAL public mirror root <root>/<source>/{index,data}; without it "
                        "the drawn series come from the Hippius mirror (--mirror-config)")
    q.add_argument("--mirror-config", type=Path, default=None,
                   help="the Hippius mirror config (default: the release's "
                        "deploy/laned/public_mirror.toml)")
    q.add_argument("--public-cache-dir", type=Path, default=None,
                   help="the public blob cache (default: the config's cache_dir, the Lium "
                        "volume)")
    q.add_argument("--public-cache-budget-bytes", type=int, default=None,
                   help="the public blob cache byte budget (default: the config's)")
    q.add_argument("--chain-toml", type=Path, default=None,
                   help="this host's chain.toml (the contract a cache miss ingests against)")
    q.add_argument("--public-workers", type=int, default=None,
                   help="series read at once (default: the mirror config's read_workers)")
    q.add_argument("--cut-cache-dir", type=Path, default=None,
                   help="the settlement's cut public windows, cut once and reused by every "
                        "digest (default: <public cache dir>/cut; none with --public-root)")
    q.add_argument("--cut-cache-budget-bytes", type=int, default=None,
                   help="the cut-window cache byte budget (default 16 GiB; 0 disables it)")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m cascade.eval.lane_d_forecasts",
                                description="lane D eval host: handshake and forecasts")
    sub = p.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("hello", help="print the W4 worker hello as JSON")
    h.add_argument("--root", type=Path, default=None,
                   help="release root (default: the imported cascade package's)")
    h.add_argument("--env", default=None,
                   help="this host's scoring environment (deploy/laned/scoring_envs.toml; "
                        "default $CASCADE_LANE_D_SCORING_ENV, else the one entry that fits)")
    f = sub.add_parser("forecast", help="answer one forecast request read from stdin")
    f.add_argument("--cache-dir", type=Path, required=True, help="the W15 prefetch cache root")
    f.add_argument("--budget-bytes", type=int, required=True, help="the cache byte budget")
    f.add_argument("--device", default="cuda")
    f.add_argument("--chain-toml", type=Path, default=None,
                   help="this host's chain.toml (the contract a cache miss ingests against)")
    q = sub.add_parser("public", help="answer one public-half scoring request read from stdin")
    _public_args(q)
    a = sub.add_parser("aug", help="owner 2026-12-26: score one digest on the augmentation "
                       "guard's copies of the public half (request read from stdin)")
    _public_args(a)
    a.add_argument("--pool-root", type=Path, default=None,
                   help="accepted and unused since lane-d-aug/2 (owner 2026-12-28: the "
                        "copies' mix partners are public windows, never live pool data)")
    s = sub.add_parser("settle", help="W-OFFBOX: one settlement's pool phase (pins, windows, "
                       "forecasts, scores) read as JSON from stdin")
    s.add_argument("--cache-dir", type=Path, required=True, help="the W15 prefetch cache root")
    s.add_argument("--budget-bytes", type=int, required=True, help="the cache byte budget")
    s.add_argument("--device", default="cuda")
    s.add_argument("--pool-root", type=Path, required=True,
                   help="this host's copy of the pinned pool_d snapshots (<root>/<snapshot>/)")
    s.add_argument("--score-cache-dir", type=Path, default=None,
                   help="this host's B6 score cache (default: none)")
    s.add_argument("--chain-toml", type=Path, default=None,
                   help="this host's chain.toml (the contract a cache miss ingests against)")
    g = sub.add_parser("guard-put", help="cache one eval pool guard bundle read from stdin "
                       "under <cache-dir>/guard/ (owner 2026-12-07)")
    g.add_argument("--cache-dir", type=Path, required=True, help="the W15 prefetch cache root")
    g.add_argument("--sha256", required=True, help="the bundle's sha256 (refused otherwise)")
    w = sub.add_parser("warm-public", help="fill the public blob cache with whole source "
                       "mirrors ahead of a settlement (resumable)")
    w.add_argument("--index", action="append", required=True, metavar="SOURCE=INDEX_SHA256",
                   help="a source and the index_sha256 its draws are made from (repeat per "
                        "source; the box's public_indexes manifests carry it)")
    w.add_argument("--mirror-config", type=Path, default=None,
                   help="the Hippius mirror config (default: the release's "
                        "deploy/laned/public_mirror.toml)")
    w.add_argument("--public-cache-dir", type=Path, default=None,
                   help="the public blob cache (default: the config's cache_dir)")
    w.add_argument("--public-cache-budget-bytes", type=int, default=None,
                   help="the cache's byte budget (default: the config's)")
    w.add_argument("--fill-bytes", type=int, default=None,
                   help="stop filling at this many cached bytes (default: the budget)")
    w.add_argument("--workers", type=int, default=8, help="ranged GETs at once")
    w.add_argument("--dry-run", action="store_true",
                   help="print the PLAN (cached / missing / fits) and fetch nothing")
    return p


def _parse_indexes(items: Sequence[str]) -> dict[str, str]:
    from .lane_d_public_index import PUBLIC_SOURCES

    out = {}
    for it in items:
        src, _, sha = str(it).partition("=")
        if src not in PUBLIC_SOURCES or len(sha) != 64 \
                or any(c not in "0123456789abcdef" for c in sha):
            raise ValueError(f"--index {it!r}: want SOURCE=<64 hex>, SOURCE one of "
                             f"{sorted(PUBLIC_SOURCES)}")
        out[src] = sha
    return out


def _cut_cache(args, mirror):
    """The ``public`` command's :class:`~cascade.eval.lane_d_public_cut.
    CutCache`: ``--cut-cache-dir``, else ``cut/`` beside the mirror's blob
    cache; ``None`` (cut per digest, as before) with a budget of 0 or no
    directory."""
    from .lane_d_public_cut import CUT_SUBDIR, DEFAULT_BUDGET_BYTES, CutCache

    budget = args.cut_cache_budget_bytes
    budget = DEFAULT_BUDGET_BYTES if budget is None else int(budget)
    root = args.cut_cache_dir
    if root is None and mirror is not None and getattr(mirror, "cache", None) is not None:
        root = Path(mirror.cache.root) / CUT_SUBDIR
    if root is None or budget <= 0:
        return None
    return CutCache(root, budget_bytes=budget)


def main(argv: list[str] | None = None) -> int:
    # A crash in native code (the 2026-11-28 allocator segfault under the
    # public read) would otherwise exit 139 with an EMPTY stderr: the box got
    # "exited 139:" and nothing to diagnose it with. With this the Python
    # frames of every thread go to stderr, and the box's _ssh keeps them.
    import faulthandler

    with contextlib.suppress(OSError, ValueError):      # a stderr with no file descriptor
        faulthandler.enable(file=sys.stderr, all_threads=True)
    args = _build_parser().parse_args(argv)
    # stdout carries exactly one JSON line; every log line goes to stderr.
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.cmd == "warm-public":
        refusal = check_host_modules(args.cmd)
        if refusal:
            print(refusal, file=sys.stderr)
            return EXIT_MISSING_MODULES
        try:
            sources = _parse_indexes(args.index)
            mirror = public_mirror(mirror_config=args.mirror_config,
                                   cache_dir=args.public_cache_dir,
                                   budget_bytes=args.public_cache_budget_bytes)
        except (OSError, ValueError, KeyError) as e:
            print(f"lane D warm-public refused: {e}", file=sys.stderr)
            return 2
        return warm_public(mirror, sources, workers=int(args.workers),
                           budget_bytes=args.fill_bytes, dry_run=bool(args.dry_run))
    if args.cmd == "guard-put":
        from ..validator.lane_d_guard import GUARD_SUBDIR, store_bundle

        data = sys.stdin.buffer.read()
        try:
            store_bundle(Path(args.cache_dir) / GUARD_SUBDIR, data, str(args.sha256))
        except (OSError, ValueError) as e:
            print(f"lane D guard-put refused: {e}", file=sys.stderr)
            return 2
        print(json.dumps({"sha256": str(args.sha256), "bytes": len(data)}, sort_keys=True))
        return 0
    if args.cmd == "hello":
        from .lane_d_handshake import probe_environment, worker_hello

        hello = worker_hello(args.root, environment=probe_environment(args.env))
        print(json.dumps(hello, sort_keys=True))
        return 0
    refusal = check_host_modules(args.cmd, hippius_mirror=(
        args.cmd in ("public", "aug") and args.public_root is None))
    if refusal:
        print(refusal, file=sys.stderr)
        return EXIT_MISSING_MODULES
    try:
        if args.cmd == "settle":
            from .lane_d_settle import LocalForecaster, serve_settle

            score_cache = None
            if args.score_cache_dir is not None:
                from ..validator.lane_d_score_cache import ScoreCache

                score_cache = ScoreCache(args.score_cache_dir)
            reply = serve_settle(sys.stdin.buffer.read(), pool_root=args.pool_root,
                                 forecaster=LocalForecaster(
                                     cache_dir=args.cache_dir, budget_bytes=args.budget_bytes,
                                     device=args.device, chain_toml=args.chain_toml),
                                 score_cache=score_cache)
        elif args.cmd == "aug":
            mirror = None
            if args.public_root is None:
                try:
                    mirror = public_mirror(mirror_config=args.mirror_config,
                                           cache_dir=args.public_cache_dir,
                                           budget_bytes=args.public_cache_budget_bytes,
                                           workers=args.public_workers)
                except (OSError, ValueError, KeyError) as e:
                    print(f"lane D public mirror config refused: {e}", file=sys.stderr)
                    return 2
            # the mirror locates the cut cache (the copies' parents are the
            # public half's own cut windows, never re-read) and reads only the
            # confirmation's spare parents (owner 2027-01-01, when asked)
            reply = serve_aug(sys.stdin.buffer.read(), cache_dir=args.cache_dir,
                              budget_bytes=args.budget_bytes, device=args.device,
                              chain_toml=args.chain_toml, cut_cache=_cut_cache(args, mirror),
                              pool_root=args.pool_root, mirror=mirror,
                              public_root=args.public_root)
        elif args.cmd == "public":
            mirror = None
            if args.public_root is None:
                try:
                    mirror = public_mirror(mirror_config=args.mirror_config,
                                           cache_dir=args.public_cache_dir,
                                           budget_bytes=args.public_cache_budget_bytes,
                                           workers=args.public_workers)
                except (OSError, ValueError, KeyError) as e:
                    print(f"lane D public mirror config refused: {e}", file=sys.stderr)
                    return 2
            reply = serve_public(sys.stdin.buffer.read(), cache_dir=args.cache_dir,
                                 budget_bytes=args.budget_bytes, device=args.device,
                                 public_root=args.public_root, chain_toml=args.chain_toml,
                                 mirror=mirror, cut_cache=_cut_cache(args, mirror))
        else:
            reply = serve_forecast(sys.stdin.buffer.read(), cache_dir=args.cache_dir,
                                   budget_bytes=args.budget_bytes, device=args.device,
                                   chain_toml=args.chain_toml)
    except ValueError as e:
        print(f"lane D forecast request refused: {e}", file=sys.stderr)
        return 2
    sys.stdout.write(json.dumps(reply, sort_keys=True) + "\n")
    sys.stdout.flush()
    return 0


__all__ = ["EXIT_MISSING_MODULES", "FORECAST_ERROR_CODES", "HOST_MODULES",
           "MINER_FAULT_CODES", "PUBLIC_REPLY_SCHEMA", "PUBLIC_REQUEST_SCHEMA",
           "REPLY_SCHEMA", "REQUEST_SCHEMA", "LaneDForecastError", "check_host_modules",
           "decode_request", "encode_request", "forecast_entry", "forecast_on_host", "main",
           "missing_host_modules", "public_scores_entry", "serve_aug", "serve_forecast",
           "serve_public", "warm_public"]


if __name__ == "__main__":
    raise SystemExit(main())
