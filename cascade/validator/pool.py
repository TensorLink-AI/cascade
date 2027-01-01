"""Private eval-window **pool loader** — the integrator boundary, now wired to
Hippius.

:mod:`cascade.validator.windows` owns the deterministic, validator-agreeing
*selection and rotation* of windows; this module owns the other half: pulling the
owner-controlled, held-out series pool and slicing it into :class:`EvalWindow` s.

The pool is referenced by ``[eval] window_pool`` as a Hippius Hub **ref**
(``repo@digest``) — the owner uploads the held-out corpus to the registry with
``upload_dir_to_hub`` and pins the ref here. It is private (not a public
benchmark) and refreshed periodically so it stays contamination-resistant. The
directory behind the ref holds one or more array files:

* ``*.npy``            — a single ``(L,)`` or ``(C, L)`` series each.
* ``*.npz``            — many arrays under arbitrary keys, each a series.
* ``metadata.json``    — optional ``{series_id: {freq / seasonal_period: ...}}``
  used to drive MASE seasonality (matched to a window by its source filename/key).

Every series contributes one window (last ``horizon`` steps = target, up to
``context_length`` before = history) via the pure cutter
:func:`cascade.validator.windows.build_windows_from_series`, so the resulting
pool is byte-identical for every validator that fetches the same ref.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from ..shared.config import ChainConfig
from ..shared.hippius import HubConfig, HubRef, fetch_from_hub, is_hub_ref
from .windows import MixParams, RotatingWindowSource, build_windows_from_series


def mix_params_from_config(cfg: ChainConfig) -> MixParams | None:
    """The jittered-mix knobs from ``[eval]``, or ``None`` when disabled
    (``mix_from_block = 0``) so a legacy config carries zero new state."""
    e = cfg.eval
    if not getattr(e, "mix_from_block", 0):
        return None
    return MixParams(
        from_block=int(e.mix_from_block),
        jitter_alpha=float(e.mix_jitter_alpha),
        block_slots=int(e.mix_block_slots),
        class_keep_frac=float(e.mix_class_keep_frac),
        series_bag_frac=float(e.mix_series_bag_frac),
        target_windows=int(e.mix_target_windows),
        tier_from_block=int(getattr(e, "mix_tier_from_block", 0)),
        tier_jitter_alpha=float(getattr(e, "mix_tier_jitter_alpha", 75.0)),
    )

log = logging.getLogger("cascade.validator")


class PoolError(RuntimeError):
    """The eval pool could not be loaded or sliced."""


def _load_series_dir(d: Path) -> tuple[list[np.ndarray], list[str]]:
    """Load every ``*.npy`` / ``*.npz`` array under ``d`` into a series list.

    Returns ``(series, source_ids)`` in a **stable sorted order** (by filename,
    then by key within an ``.npz``) so the pool is identical across validators.
    """
    series: list[np.ndarray] = []
    ids: list[str] = []
    for p in sorted(d.rglob("*.npy")):
        # incident-ok: IR010 baseline 2026-11-28: the lane A pool loader (one snapshot)
        arr = np.load(p, allow_pickle=False)
        series.append(np.asarray(arr, dtype=np.float64))
        ids.append(p.stem)
    for p in sorted(d.rglob("*.npz")):
        # incident-ok: IR010 baseline 2026-11-28: the lane A pool loader (one snapshot)
        with np.load(p, allow_pickle=False) as npz:
            for key in sorted(npz.files):
                series.append(np.asarray(npz[key], dtype=np.float64))
                ids.append(f"{p.stem}:{key}")
    return series, ids


def load_pool(
    cfg: ChainConfig,
    *,
    cache_dir: Path | str | None = None,
    hub: HubConfig | None = None,
) -> RotatingWindowSource:
    """Fetch the private pool ref from the Hippius Hub registry and build the
    window source. Raises :class:`PoolError` on a missing/empty/malformed pool.

    Window geometry comes from ``[eval]`` (``context_length`` / ``horizon``),
    which the config pins equal to ``[training]`` so trained models fit the
    windows.
    """
    ref = cfg.eval.window_pool
    if not ref or not is_hub_ref(ref):
        raise PoolError(
            f"[eval] window_pool must be a Hippius Hub ref (repo@digest); got {ref!r}. "
            "Upload the held-out pool with upload_dir_to_hub and pin its ref."
        )
    hub = hub or HubConfig.from_storage(cfg.storage)
    dest = Path(cache_dir or "./_eval_pool") / HubRef.parse(ref).digest.replace(":", "-")
    try:
        fetch_from_hub(ref, dest, hub)
    except Exception as e:  # noqa: BLE001
        raise PoolError(f"pool_fetch_failed: {e}") from e

    return window_source_from_dir(
        dest, cfg, label=f"ref={ref}", provenance=(ref, HubRef.parse(ref).digest)
    )


def window_source_from_dir(
    dest: Path, cfg: ChainConfig, *, label: str, provenance: tuple[str, str] = ("", "")
) -> RotatingWindowSource:
    """Load a pool directory (``.npy``/``.npz`` + optional ``metadata.json``) into
    a :class:`RotatingWindowSource`. Shared by the static-CID and bucket loaders.
    ``provenance`` is the ``(ref, digest)`` recorded in round receipts."""
    series, ids = _load_series_dir(dest)
    if not series:
        raise PoolError(f"pool {label} contained no .npy/.npz series under {dest}")

    metadata_p = dest / "metadata.json"
    md_map: dict = {}
    if metadata_p.is_file():
        try:
            md_map = json.loads(metadata_p.read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            log.warning("ignoring unreadable pool metadata.json: %s", e)
    metadata = [md_map.get(sid, {}) for sid in ids]

    windows = build_windows_from_series(
        series,
        context_length=cfg.eval.context_length,
        horizon=cfg.eval.horizon,
        metadata=metadata,
        id_prefix="",
    )
    if not windows:
        raise PoolError(
            f"pool {label} had {len(series)} series but none were long enough for "
            f"horizon={cfg.eval.horizon}+context (need >= horizon+1 steps)"
        )
    log.info("loaded eval pool %s series=%d windows=%d", label, len(series), len(windows))
    return RotatingWindowSource(
        pool=tuple(windows), provenance=provenance, mix=mix_params_from_config(cfg),
        source_dir=str(dest),
    )


# ───────────────────────── daily bucket-published pool ──────────────────────


class BucketWindowSource:
    """A :class:`~cascade.validator.windows.WindowSource` backed by the daily
    snapshot bucket (``[storage] pool_bucket`` + ``pool/index.json``).

    Per round it (re-)reads the owner-controlled index and selects the snapshot
    whose ``effective_block`` is the greatest ``<=`` the round's epoch-boundary
    block — the **same** deterministic choice on every validator, so async
    polling cannot diverge. The chosen snapshot is fetched once (sha256-verified),
    cached, and reused; its :class:`RotatingWindowSource` then draws the rotating
    slice for the round.

    Two keys, two jobs: the ``block`` (epoch-boundary block number, monotonic)
    selects *which daily snapshot*; ``round_seed`` (the block-hash round id,
    random) seeds *which windows* within it rotate in. The live loop passes both.
    ``block=None`` (a caller that can't supply it) falls back to the newest
    snapshot rather than the retired, broken round-id comparison.
    """

    def __init__(self, cfg: ChainConfig, store: object, *, cache_dir: Path | str | None = None,
                 max_cached: int = 3, prefix: str = "pool") -> None:
        self.cfg = cfg
        self.store = store
        # ``prefix``: the pool's key prefix in the bucket ("pool" = lane A)
        self.prefix = str(prefix)
        base = Path(cache_dir or "./_eval_pool")
        self.cache_dir = base if self.prefix == "pool" else base / self.prefix
        self.max_cached = max_cached
        self._cache: dict[str, RotatingWindowSource] = {}

    def _ensure_snapshot(self, meta) -> RotatingWindowSource:
        src = self._cache.get(meta.sha256)
        if src is not None:
            return src
        from ..shared.hippius import SNAPSHOT_CACHE_KEEP, fetch_pool_snapshot

        dest = self.cache_dir / f"snapshot-{meta.effective_block}-{meta.sha256[:12]}"
        try:
            fetch_pool_snapshot(self.store, meta, dest, prune_keep=SNAPSHOT_CACHE_KEEP)
        except Exception as e:  # noqa: BLE001
            raise PoolError(f"snapshot_fetch_failed (block>={meta.effective_block}): {e}") from e
        src = window_source_from_dir(
            dest, self.cfg, label=f"snapshot@block-{meta.effective_block}",
            provenance=(meta.key, meta.sha256),
        )
        if len(self._cache) >= self.max_cached:
            self._cache.pop(next(iter(self._cache)))  # evict oldest inserted
        self._cache[meta.sha256] = src
        return src

    def _select(self, block):
        """The snapshot active for a round at epoch ``block`` (None → newest)."""
        from ..shared.hippius import read_pool_index, select_snapshot

        index = read_pool_index(self.store, self.prefix)
        if not index:
            return None
        if block is None:
            # No epoch block supplied: the newest snapshot is the only safe,
            # deterministic choice (never the retired round-id comparison).
            return max(index, key=lambda s: s.effective_block)
        return select_snapshot(index, int(block))

    def windows_for_round(self, round_seed, n_windows, *, block=None):
        meta = self._select(block)
        if meta is None:
            raise PoolError(
                f"no eval-pool snapshot published in {self.cfg.storage.pool_bucket}; "
                "run `cascade-pool publish` from the owner orchestrator"
            )
        # Forward the epoch block: it selected the snapshot above AND gates the
        # jittered mix inside the snapshot's RotatingWindowSource.
        return self._ensure_snapshot(meta).windows_for_round(round_seed, n_windows, block=block)

    def windows_for_verdict(self, round_seed, n_windows, *, block=None):
        meta = self._select(block)
        if meta is None:
            raise PoolError("no eval-pool snapshot published for the v2 verdict")
        return self._ensure_snapshot(meta).windows_for_verdict(round_seed, n_windows, block=block)

    def snapshot_dir_for_round(self, *, block=None):
        """Local directory of the snapshot serving a round at epoch ``block``,
        or ``None`` when no snapshot is published. Fetches (and caches) the
        snapshot exactly like the round draw, so the calibration pass reads
        the same series the verdict windows were cut from."""
        meta = self._select(block)
        if meta is None:
            return None
        self._ensure_snapshot(meta)
        return self.cache_dir / f"snapshot-{meta.effective_block}-{meta.sha256[:12]}"

    def provenance_for_round(self, round_seed, *, block=None) -> tuple[str, str]:
        """``(snapshot_key, tar_sha256)`` of the snapshot active for the round —
        the pool provenance recorded in the round receipt.

        Returns ``("", "")`` only when the index is genuinely ABSENT (no
        snapshot published yet → the receipt carries no pool pin, legacy
        behaviour). A read FAILURE propagates: the pin gate must reject it as an
        unverifiable read (``provenance lookup failed``), never swallow it into
        ``("", "")`` — which reads as "resolved no snapshot" and rejects a valid
        trainer-pinned round for the wrong reason."""
        meta = self._select(block)
        return (meta.key, meta.sha256) if meta is not None else ("", "")


def load_bucket_pool(
    cfg: ChainConfig, *, cache_dir: Path | str | None = None, store: object | None = None,
    prefix: str = "pool",
) -> BucketWindowSource:
    """Build a :class:`BucketWindowSource` for ``[storage] pool_bucket``
    (``prefix`` selects the pool inside it: "pool" = lane A)."""
    if not cfg.storage.pool_bucket:
        raise PoolError("[storage] pool_bucket is empty; cannot load a bucket pool")
    if store is None:
        from ..shared.hippius import pool_s3_store

        store = pool_s3_store(cfg.storage)
    return BucketWindowSource(cfg, store, cache_dir=cache_dir, prefix=prefix)
