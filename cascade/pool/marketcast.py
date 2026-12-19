"""MarketCast pool (DEC-CA-0064): the signed, content-addressed snapshot of
realized 1-minute bars that every MarketCast verdict is cut from.

Validators never call a market feed. The owner orchestrator (``cascade-pool
publish --lane mkt``) fetches the last ``[marketcast] snapshot_days`` of bars
for every configured asset from the class's primary source (cross-checks
reported), writes them onto one UTC-minute grid and signs the snapshot with
the main validator's hotkey (``[netconfig] owner_hotkey``). The tar goes to
``<pool_prefix>/snapshots/block-<N>.tar`` + ``<pool_prefix>/index.json`` in
the pool bucket (the lane-C publish path) and retired snapshots are mirrored
by ``cascade-pool reveal --lane mkt``.

Layout of a snapshot directory::

    snapshot.json                       signed body (below) + signature
    bars/<class>/<asset>/<field>.npy    float64, length ``minutes`` (NaN = missing)
    coarse/<class>/<asset>/<field>.npy  float64 HOURLY bars, length ``coarse.steps``
    n<iv>/<class>/<asset>/<field>.npy   float64 native ``<iv>`` (5m / 15m) candles,
                                        length ``native.<iv>.steps`` (2026-11-10)

Native banks (owner 2026-11-10): Hyperliquid's own 5m / 15m candles, with
``[marketcast] native_history_days`` of history (the API keeps ~17 / ~52
days), so a 5m / 15m series needs no 1-minute history. The body's ``native``
record (``{iv: {t0, steps, bar_minutes}}``) is present only when a native bank
is. A series is cut from the coarsest bank whose interval divides its
frequency (:meth:`~cascade.shared.config.marketcast.MarketCastConfig.
bank_minutes`, :meth:`MktSnapshot.bank`).

The coarse (hourly) bank (review 2026-10-19) carries ``[marketcast]
coarse_history_days`` of history for the series forecast at >= 1h
(:func:`~cascade.shared.config.marketcast.coarse_frequency`): Hyperliquid
serves only its most recent ~5000 candles per interval (measured 2026-10-19:
1m ≈ 3.6 days, 1h ≈ 208 days), so a 1d series cut from 21 days of minute
bars could never hold a scorable window. The body's ``coarse`` record
(``t0``, ``steps``, ``bar_minutes``) is present only when the bank is.

``snapshot.json`` body: ``version``, ``t0`` (unix seconds, a UTC day
boundary), ``minutes``, ``end`` (= ``t0 + 60·minutes``, the last observed
instant), ``anchor_block`` / ``anchor_time`` / ``block_seconds`` (the block →
time map the forward-only rule uses), ``sources`` (class → source spec),
``assets`` (class → symbols present), ``files`` (relative path → sha256),
``cross_check`` (per asset, a report), ``signer``. The digest is the sha256 of
the canonical body; the signature covers the same bytes.

Windows (:func:`snapshot_windows`) are cut with the pure rule in
:mod:`cascade.eval.marketcast`. The validator and the audit cut them by an
entry's signed DRAW (DEC-CA-0074, :func:`embargo_draw`): per (asset, series,
horizon) the ``backtest_windows_per_cell`` best-ranked windows by the round
block's hash lying wholly in the ``embargo_eval_days`` before the leg's
dispatch (the embargo no leg reads), in the phase's half of a fixed window
partition, plus the closed forward windows of the ``forward_horizons``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..eval.marketcast import MktWindow, build_covariates, cut_windows, suite_series
from ..eval.marketcast import window_geometry as _geometry
from ..shared.config.marketcast import (
    BLOCK_SECONDS,
    COARSE_BAR_MINUTES,
    MarketCastConfig,
    base_suite,
    coarse_frequency,
    duration_minutes,
)

log = logging.getLogger("cascade.pool.marketcast")

MKT_SNAPSHOT_VERSION = 1
SNAPSHOT_FILE = "snapshot.json"
DAY = 86400


class SnapshotError(ValueError):
    """A MarketCast snapshot is malformed, tampered or unsigned."""


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_body(meta: dict) -> bytes:
    """The signed bytes: the snapshot body without ``signature``."""
    d = {k: v for k, v in meta.items() if k != "signature"}
    return json.dumps(d, sort_keys=True, separators=(",", ":")).encode("utf-8")


def snapshot_digest(meta: dict) -> str:
    return hashlib.sha256(canonical_body(meta)).hexdigest()


def sign_snapshot_meta(meta: dict, wallet) -> dict:
    hotkey = getattr(wallet, "hotkey", wallet)
    sig = hotkey.sign(canonical_body(meta))
    return {**meta, "signature": sig.hex() if isinstance(sig, (bytes, bytearray)) else str(sig)}


def verify_snapshot_signature(meta: dict, signer_hotkey: str) -> bool:
    sig = str(meta.get("signature", "") or "")
    if not sig or not signer_hotkey:
        return False
    from ..shared.sr25519 import verify_hotkey

    return verify_hotkey(signer_hotkey, canonical_body(meta), sig)


# ── writing ──────────────────────────────────────────────────────────────────


def native_dir(interval: str) -> str:
    """The snapshot directory of a native bank (``"5m"`` → ``"n5m"``)."""
    return f"n{interval}"


def write_snapshot(out_dir: Path | str, *, t0: int, minutes: int,
                   bars: dict[tuple[str, str], dict[str, np.ndarray]],
                   sources: dict[str, str], anchor_block: int, anchor_time: float,
                   cross: dict | None = None, signer: str = "", wallet=None,
                   block_seconds: float = BLOCK_SECONDS,
                   coarse: dict[tuple[str, str], dict[str, np.ndarray]] | None = None,
                   coarse_t0: int = 0, coarse_steps: int = 0,
                   native: dict[str, tuple[int, int, dict]] | None = None) -> dict:
    """Write a snapshot directory from ``bars`` (``{(class, asset): {field:
    array}}``, every array of length ``minutes`` on the grid at ``t0``) and,
    optionally, the coarse hourly bank ``coarse`` (arrays of length
    ``coarse_steps`` on the hourly grid at ``coarse_t0``, a UTC day
    boundary), and return its (signed when ``wallet`` is given) meta.
    Deterministic: the same arrays give the same bytes (``np.save`` of
    float64); without ``coarse`` the body is exactly the pre-bank one.
    ``native`` = ``{interval: (t0, steps, {(class, asset): {field: array}})}``
    adds the native banks (each ``t0`` a UTC day boundary); without it the
    body is exactly the pre-2026-11-10 one."""
    out = Path(out_dir)
    if int(t0) % 60:
        raise SnapshotError(f"t0 {t0} is not a minute boundary")
    if coarse and int(coarse_t0) % 86400:
        raise SnapshotError(f"coarse t0 {coarse_t0} is not a UTC day boundary")
    out.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}
    assets: dict[str, list[str]] = {}
    nat = {iv: v for iv, v in sorted((native or {}).items()) if v[2]}
    for iv, (nt0, _n, _d) in nat.items():
        if int(nt0) % 86400:
            raise SnapshotError(f"native {iv} t0 {nt0} is not a UTC day boundary")
    banks = [("bars", int(minutes), bars), ("coarse", int(coarse_steps), coarse or {})]
    banks += [(native_dir(iv), int(n_), d) for iv, (_t, n_, d) in nat.items()]
    for bank, n, data in banks:
        for (cls, asset), fields_ in sorted(data.items()):
            for name, arr in sorted(fields_.items()):
                a = np.asarray(arr, dtype=np.float64)
                if a.shape != (n,):
                    raise SnapshotError(f"{bank}/{cls}/{asset}/{name}: shape {a.shape} != "
                                        f"({n},)")
                rel = f"{bank}/{cls}/{asset}/{name}.npy"
                p = out / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                np.save(p, a, allow_pickle=False)
                files[rel] = _sha256_file(p)
            if bank == "bars" or asset not in assets.get(cls, ()):
                assets.setdefault(cls, []).append(asset)
    meta = {"version": MKT_SNAPSHOT_VERSION, "t0": int(t0), "minutes": int(minutes),
            "end": int(t0) + 60 * int(minutes), "anchor_block": int(anchor_block),
            "anchor_time": float(anchor_time), "block_seconds": float(block_seconds),
            "sources": dict(sorted(sources.items())),
            "assets": {c: sorted(v) for c, v in sorted(assets.items())},
            "files": dict(sorted(files.items())), "cross_check": dict(cross or {}),
            "signer": str(signer or "")}
    if coarse:
        meta["coarse"] = {"t0": int(coarse_t0), "steps": int(coarse_steps),
                          "bar_minutes": COARSE_BAR_MINUTES}
    if nat:
        meta["native"] = {iv: {"t0": int(t), "steps": int(n_),
                               "bar_minutes": duration_minutes(iv)}
                          for iv, (t, n_, _d) in nat.items()}
    if wallet is not None:
        meta = sign_snapshot_meta(meta, wallet)
    (out / SNAPSHOT_FILE).write_text(json.dumps(meta, sort_keys=True, indent=1),
                                     encoding="utf-8")
    return meta


def snapshot_grid(end_time: float, days: int) -> tuple[int, int]:
    """``(t0, minutes)`` of an eval snapshot ending at the last full minute
    at or before ``end_time``, starting on the UTC day boundary ``days``
    days earlier."""
    end_min = int(end_time) // 60 * 60
    t0 = (end_min - int(days) * DAY) // DAY * DAY
    return t0, (end_min - t0) // 60


def coarse_grid(end_time: float, days: int) -> tuple[int, int]:
    """``(t0, hours)`` of the coarse bank: complete hours up to the last
    full hour at or before ``end_time``, from the UTC day boundary ``days``
    days earlier (an in-progress candle never lands on the grid)."""
    end_h = int(end_time) // 3600 * 3600
    t0 = (end_h - int(days) * DAY) // DAY * DAY
    return t0, (end_h - t0) // 3600


def native_grid(end_time: float, days: int, bar_minutes: int) -> tuple[int, int]:
    """``(t0, steps)`` of a native bank of ``bar_minutes`` candles: complete
    candles up to the last closed one at or before ``end_time``, from the
    UTC day boundary ``days`` days earlier."""
    step = 60 * int(bar_minutes)
    end = int(end_time) // step * step
    t0 = (end - int(days) * DAY) // DAY * DAY
    return t0, (end - t0) // step


def fetch_coarse_bars(cls: str, asset: str, sources: tuple[str, ...], t0: int, steps: int, *,
                      post, alpha_rows=None, store=None, interval: str = "1h"
                      ) -> dict[str, np.ndarray]:
    """``interval`` bars (the hourly coarse bank, or a native 5m / 15m bank)
    of one asset from its class's PRIMARY source: Hyperliquid candles at
    that interval (+ funding / premium for a perp), or the recorded alpha
    rows bucketed. With ``store`` (the forward recording) a Hyperliquid
    primary's missing steps are filled from what was recorded (the API keeps
    only its last ~5000 candles of an interval; the API wins where both
    have a bar). Binance is a 1-minute cross-check only and has no leg here."""
    from . import marketcast_feeds as F

    if not sources:
        raise SnapshotError(f"{cls}: no data source configured")
    hm = duration_minutes(interval)
    start_ms, end_ms = int(t0) * 1000, (int(t0) + 60 * hm * int(steps)) * 1000
    primary = sources[0]
    if primary in ("hyperliquid", "hyperliquid_xyz"):
        coin = F.hl_coin(primary, asset)
        bars = F.bars_on_grid(F.fetch_hl_candles(post, coin, start_ms, end_ms,
                                                 interval=interval),
                              t0, steps, step_minutes=hm)
        if store is not None:
            rec = store.read(cls, asset, t0, steps, interval=interval)
            for k in F.FIELDS:
                miss = ~np.isfinite(bars[k])
                bars[k][miss] = rec[k][miss]
        fu, pr = F.funding_on_grid(F.fetch_hl_funding(post, coin, start_ms, end_ms),
                                   t0, steps, step_minutes=hm)
        bars["funding"], bars["premium"] = fu, pr
        return bars
    if primary == "bittensor_alpha":
        rows = [r for r in (alpha_rows or {}).get(F.alpha_netuid(asset), ())]
        return F.alpha_on_grid(rows, t0, steps, step_minutes=hm)
    raise SnapshotError(f"{cls}/{asset}: source {primary!r} has no coarse adapter")


def needed_banks(mc: MarketCastConfig) -> set[int]:
    """The bar intervals (minutes) the enabled (suite, horizon)s are cut
    from (:meth:`~cascade.shared.config.marketcast.MarketCastConfig.
    bank_minutes`)."""
    out: set[int] = set()
    for s in mc.suites:
        for h in mc.horizons_map.get(s, ()):
            try:
                f, _steps = _geometry(mc.frequencies_map.get(s, ()), h)
            except ValueError:
                continue
            out.add(int(mc.bank_minutes(f)))
    return out


def needs_coarse(mc: MarketCastConfig) -> bool:
    """Whether any enabled (suite, horizon) is forecast from the coarse bank."""
    return COARSE_BAR_MINUTES in needed_banks(mc)


def fetch_class_bars(cls: str, asset: str, sources: tuple[str, ...], t0: int, minutes: int, *,
                     post, get, alpha_rows=None, store=None) -> tuple[dict[str, np.ndarray], dict]:
    """Bars of one asset from its class's PRIMARY source (funding / premium
    too for a Hyperliquid perp), plus a cross-check report against each
    further source that can serve it. Network calls are ``post`` / ``get``.
    With ``store`` (a :class:`~cascade.pool.marketcast_store.MktBarStore`,
    review M15) a Hyperliquid primary's minute bars come from the forward
    recording instead — the API serves only its last ~3.6 days of 1m."""
    from . import marketcast_feeds as F

    if not sources:
        raise SnapshotError(f"{cls}: no data source configured")
    start_ms, end_ms = int(t0) * 1000, (int(t0) + 60 * int(minutes)) * 1000
    primary = sources[0]
    report: dict = {}
    if primary in ("hyperliquid", "hyperliquid_xyz") and store is not None:
        bars = store.read(cls, asset, t0, minutes)
    elif primary in ("hyperliquid", "hyperliquid_xyz"):
        coin = F.hl_coin(primary, asset)
        bars = F.bars_on_grid(F.fetch_hl_candles(post, coin, start_ms, end_ms), t0, minutes)
        fu, pr = F.funding_on_grid(F.fetch_hl_funding(post, coin, start_ms, end_ms),
                                   t0, minutes)
        bars["funding"], bars["premium"] = fu, pr
    elif primary == "binance_spot":
        bars = F.bars_on_grid(F.fetch_binance_klines(get, F.binance_symbol(asset),
                                                     start_ms, end_ms), t0, minutes)
    elif primary == "bittensor_alpha":
        n = F.alpha_netuid(asset)
        rows = [r for r in (alpha_rows or {}).get(n, ())]
        bars = F.alpha_on_grid(rows, t0, minutes)
    else:
        raise SnapshotError(f"{cls}/{asset}: source {primary!r} has no adapter")
    for extra in sources[1:]:
        try:
            if extra == "binance_spot":
                other = F.bars_on_grid(F.fetch_binance_klines(
                    get, F.binance_symbol(asset), start_ms, end_ms), t0, minutes)
            elif extra in ("hyperliquid", "hyperliquid_xyz"):
                other = F.bars_on_grid(F.fetch_hl_candles(
                    post, F.hl_coin(extra, asset), start_ms, end_ms), t0, minutes)
            else:
                continue
            report[extra] = F.cross_check(bars.get("close", bars.get("price")), other["close"])
        except Exception as e:  # noqa: BLE001 — a cross-check never fails the publish
            report[extra] = {"error": f"{type(e).__name__}: {e}"[:200]}
    return bars, report


def build_snapshot(out_dir: Path | str, mc: MarketCastConfig, *, end_time: float,
                   anchor_block: int, anchor_time: float, post, get, alpha_rows=None,
                   wallet=None, signer: str = "", days: int | None = None,
                   store=None) -> dict:
    """Fetch every configured asset of every class an enabled suite reads
    and write the snapshot. An asset its source does not answer is left
    out (logged); the classes' sources are recorded."""
    t0, minutes = snapshot_grid(end_time, int(days or mc.snapshot_days))
    ct0, csteps = coarse_grid(end_time, int(mc.coarse_history_days))
    want = needed_banks(mc)
    want_coarse = COARSE_BAR_MINUTES in want
    nat_grid = {iv: native_grid(end_time, int(mc.native_history_map.get(iv, 1)),
                                duration_minutes(iv))
                for iv in mc.native_intervals if duration_minutes(iv) in want}
    native: dict = {iv: {} for iv in nat_grid}
    bars: dict = {}
    coarse: dict = {}
    cross: dict = {}
    am = mc.assets_map
    for cls in mc.armed_classes:
        srcs = mc.sources_for(cls)
        for asset in am.get(cls, ()):
            try:
                b, rep = fetch_class_bars(cls, asset, srcs, t0, minutes, post=post, get=get,
                                          alpha_rows=alpha_rows, store=store)
            except Exception as e:  # noqa: BLE001 — one asset never sinks the snapshot
                log.warning("marketcast snapshot: %s/%s skipped (%s)", cls, asset, e)
                continue
            if not any(np.isfinite(v).any() for v in b.values()):
                log.warning("marketcast snapshot: %s/%s has no data in the window", cls, asset)
                continue
            bars[(cls, asset)] = b
            if rep:
                cross[f"{cls}:{asset}"] = rep
            for iv, (nt0, nsteps) in nat_grid.items():
                try:
                    nb = fetch_coarse_bars(cls, asset, srcs, nt0, nsteps, post=post,
                                           alpha_rows=alpha_rows, store=store, interval=iv)
                except Exception as e:  # noqa: BLE001 — its series then go missing
                    log.warning("marketcast snapshot: %s/%s %s bars skipped (%s)", cls, asset,
                                iv, e)
                    continue
                if any(np.isfinite(v).any() for v in nb.values()):
                    native[iv][(cls, asset)] = nb
            if want_coarse:
                try:
                    cb = fetch_coarse_bars(cls, asset, srcs, ct0, csteps, post=post,
                                           alpha_rows=alpha_rows, store=store)
                except Exception as e:  # noqa: BLE001 — its >= 1h series then go missing
                    log.warning("marketcast snapshot: %s/%s coarse bars skipped (%s)", cls,
                                asset, e)
                    continue
                if any(np.isfinite(v).any() for v in cb.values()):
                    coarse[(cls, asset)] = cb
    return write_snapshot(out_dir, t0=t0, minutes=minutes, bars=bars,
                          sources={c: mc.data_sources_map.get(c, "") for c in mc.armed_classes},
                          anchor_block=anchor_block, anchor_time=anchor_time, cross=cross,
                          signer=signer, wallet=wallet, coarse=coarse or None,
                          coarse_t0=ct0, coarse_steps=csteps,
                          native={iv: (nat_grid[iv][0], nat_grid[iv][1], d)
                                  for iv, d in native.items()} or None)


# ── reading ──────────────────────────────────────────────────────────────────


@dataclass
class MktSnapshot:
    """A verified snapshot directory."""
    root: Path
    meta: dict
    digest: str
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def t0(self) -> int:
        return int(self.meta["t0"])

    @property
    def end(self) -> int:
        return int(self.meta["end"])

    def block_time(self, block: int) -> float:
        """Unix time of ``block`` by the snapshot's anchor (the forward-only
        rule's clock; deterministic from the signed body)."""
        m = self.meta
        return float(m["anchor_time"]) + (int(block) - int(m["anchor_block"])) * float(
            m["block_seconds"])

    def assets(self, cls: str) -> list[str]:
        return list(self.meta.get("assets", {}).get(cls, ()))

    def bars(self, cls: str, asset: str, *, bank: str = "bars") -> dict[str, np.ndarray]:
        key = (bank, cls, asset)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        out = {}
        prefix = f"{bank}/{cls}/{asset}/"
        # W-CMP2: a generic standard pool's view names virtual paths (aliases)
        alias = self.meta.get("aliases") or {}
        for rel in self.meta["files"]:
            if rel.startswith(prefix):
                out[rel[len(prefix):-4]] = np.load(self.root / alias.get(rel, rel),
                                                   allow_pickle=False)
        self._cache[key] = out
        return out

    def bank(self, cls: str, asset: str, suite: str, freq_minutes: int
             ) -> tuple[dict[str, np.ndarray], int, int]:
        """``(bars, t0, bar_minutes)`` a suite series at ``freq_minutes`` is
        cut from: the coarse hourly bank for a whole-hour frequency when the
        snapshot carries one, else the coarsest native bank (5m / 15m) whose
        interval divides the frequency, else the 1-minute bars (every suite
        value is a function of the block candle, so this is a depth choice
        only — ``suite`` is kept for the call sites)."""
        f = int(freq_minutes)
        c = self.meta.get("coarse")
        if c and coarse_frequency(suite, f):
            return (self.bars(cls, asset, bank="coarse"), int(c["t0"]),
                    int(c.get("bar_minutes", COARSE_BAR_MINUTES)))
        best = None
        for iv, rec in sorted((self.meta.get("native") or {}).items()):
            bm = int(rec.get("bar_minutes", duration_minutes(iv)))
            if f % bm == 0 and (best is None or bm > best[2]):
                best = (iv, int(rec["t0"]), bm)
        if best is not None:
            got = self.bars(cls, asset, bank=native_dir(best[0]))
            if got:
                return got, best[1], best[2]
        return self.bars(cls, asset), self.t0, 1


def load_snapshot(root: Path | str, *, signer_hotkey: str = "",
                  verify_signature: bool = True, schema: str = "",
                  select: dict | None = None, channels: dict | None = None) -> MktSnapshot:
    """Read + verify a snapshot directory: every listed file's sha256, no
    unlisted bar file, and (``verify_signature``) the body's signature by
    ``signer_hotkey``. Raises :class:`SnapshotError`.

    DEC-CA-0075 (W-CMP): a directory holding a STANDARD POOL (``pool.json``,
    :mod:`cascade.shared.std_pool`) is read by the generic reader and
    projected onto this API (:func:`~cascade.shared.std_pool.mkt_meta_view`):
    same arrays, same windows; the digest is the pool's. ``schema`` (the
    competition spec's ``pool.schema``): ``""`` reads either form (today), a
    standard-pool version reads only that. ``select`` (the spec's tag
    filter; {} = every series) restricts the view to the matching series."""
    root = Path(root)
    from ..shared.std_pool import (
        POOL_FILE,
        StdPoolError,
        load_std_pool,
        pool_mkt_view,
        select_mkt_view,
        std_body_from_mkt_meta,
    )

    is_std = (root / POOL_FILE).is_file() and not (root / SNAPSHOT_FILE).is_file()
    if schema and not is_std:
        raise SnapshotError(f"the competition reads standard pool {schema!r}; {root} holds a "
                            "legacy MarketCast snapshot")
    if is_std:
        try:
            pool = load_std_pool(root, signer_hotkey=signer_hotkey, verify=verify_signature,
                                 **({"schema": schema} if schema else {}))
            meta = pool_mkt_view(pool.body, select, channels)
        except StdPoolError as e:
            raise SnapshotError(f"standard pool refused: {e}") from e
        if int(meta.get("version", 0)) != MKT_SNAPSHOT_VERSION:
            raise SnapshotError("unsupported MarketCast snapshot version in the pool")
        return MktSnapshot(root, meta, pool.digest)
    snap = _load_legacy_snapshot(root, signer_hotkey=signer_hotkey,
                                 verify_signature=verify_signature)
    if select:
        try:
            view = select_mkt_view(snap.meta, std_body_from_mkt_meta(snap.meta), dict(select))
        except StdPoolError as e:
            raise SnapshotError(f"snapshot cannot be selected: {e}") from e
        return MktSnapshot(root, view, snap.digest)
    return snap


def _load_legacy_snapshot(root: Path, *, signer_hotkey: str,
                          verify_signature: bool) -> MktSnapshot:
    """The DEC-CA-0064 ``snapshot.json`` form (the special case)."""
    try:
        meta = json.loads((root / SNAPSHOT_FILE).read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        raise SnapshotError(f"{root}/{SNAPSHOT_FILE} unreadable: {e}") from e
    if not isinstance(meta, dict) or int(meta.get("version", 0)) != MKT_SNAPSHOT_VERSION:
        raise SnapshotError("unsupported MarketCast snapshot version")
    for rel, sha in meta.get("files", {}).items():
        p = root / rel
        if ".." in Path(rel).parts or not p.is_file() or _sha256_file(p) != sha:
            raise SnapshotError(f"snapshot file {rel} missing or sha256 mismatch")
    listed = set(meta.get("files", {}))
    banks = ("bars", "coarse") + tuple(native_dir(iv) for iv in (meta.get("native") or {}))
    extra = sorted(str(p.relative_to(root)) for bank in banks
                   if (root / bank).is_dir() for p in (root / bank).rglob("*")
                   if p.is_file() and str(p.relative_to(root)) not in listed)
    if extra:
        raise SnapshotError(f"unlisted snapshot files {extra[:3]}")
    if verify_signature and not verify_snapshot_signature(meta, signer_hotkey):
        raise SnapshotError("snapshot signature does not verify against the main validator "
                            f"({signer_hotkey or 'owner_hotkey unset'})")
    return MktSnapshot(root, meta, snapshot_digest(meta))


# ── windows ──────────────────────────────────────────────────────────────────


def asset_series(snap: MktSnapshot, cls: str, asset: str, suite: str,
                 freq_minutes: int) -> np.ndarray | None:
    """The suite series of one asset, block 0 at ``snap.bank(...)``'s ``t0``
    (None when the snapshot lacks the fields it needs, e.g. funding for a
    spot-only asset)."""
    from ..shared.config.marketcast import OHLCV_FIELD_NAMES

    b, _t0, bm = snap.bank(cls, asset, suite, freq_minutes)
    if base_suite(suite) == "ohlcv":
        need = (OHLCV_FIELD_NAMES.get(suite.split(".", 1)[-1], "close"),)
    else:
        need = {"returns": ("close",), "vol": ("open", "high", "low", "close"),
                "range": ("open", "high", "low"), "high": ("open", "high", "low"),
                "low": ("open", "high", "low"), "funding": ("funding",),
                "liquidity": ("volume",), "alpha": ("price",)}[suite]
    if not all(k in b for k in need):
        return None
    return suite_series(suite, b, freq_minutes, bar_minutes=bm)


def liquidity_filter(snap: MktSnapshot, mc: MarketCastConfig, cls: str, asset: str, suite: str,
                     freq_minutes: int):
    """Review M13 — the liquidity floor, as ``eligible(start)`` for
    :func:`~cascade.eval.marketcast.cut_windows`: over the 24 h before a
    window (clipped to the bank's start, pro-rated), the share of live bars
    (finite close / price) must reach ``min_bar_coverage`` and the traded
    dollar volume (Σ close × volume) ``min_dollar_volume_24h`` (skipped for a
    series without volume, e.g. dTAO alpha). Read from the same bank the
    series is cut from, so the audit re-derives it from the snapshot."""
    b, t0, bm = snap.bank(cls, asset, suite, freq_minutes)
    px = np.asarray(b.get("close", b.get("price")), dtype=np.float64)
    if px.ndim != 1 or not px.size:
        return lambda _start: False
    live = np.concatenate([[0.0], np.cumsum(np.isfinite(px))])
    vol = b.get("volume")
    dv = None
    if vol is not None and float(mc.min_dollar_volume_24h) > 0:
        x = np.asarray(px) * np.asarray(vol, dtype=np.float64)
        dv = np.concatenate([[0.0], np.cumsum(np.where(np.isfinite(x), x, 0.0))])
    lb = 1440 // int(bm)

    def _ok(start: float) -> bool:
        kb = min(int((float(start) - t0) // (60 * bm)), px.size)
        a = max(0, kb - lb)
        n = kb - a
        if n <= 0:
            return False
        if (live[kb] - live[a]) / n < float(mc.min_bar_coverage):
            return False
        return dv is None or (dv[kb] - dv[a]) * lb / n >= float(mc.min_dollar_volume_24h)

    return _ok


# price-return suites: a window whose recent CONTEXT is exactly flat (the
# market stopped printing) is out — read from the context, never the target
# (red-team F3). Funding changes are legitimately flat for long spans.
STALE_CONTEXT_SUITES = ("returns", "alpha", "ohlcv")


def embargo_span(mc: MarketCastConfig, end: float) -> tuple[float, float]:
    """``(after, end)`` of the embargo before a dispatch at ``end``: windows
    start on or after the first UTC day a recipe can never train on — a
    recipe's ``data.end`` is at most ``embargo_days`` before its commit's UTC
    date (:func:`cascade.shared.marketcast_recipe.parse_marketcast_recipe`;
    the commit is at or before the dispatch) and the leg reads that end day
    whole — and end by the dispatch."""
    day = float(end) // 86400 * 86400
    first = day - (int(mc.embargo_days) - 1) * 86400
    return first - 1.0, float(end)


# ── DEC-CA-0074: the embargo draw ───────────────────────────────────────────

HALF_TAG = "cascade-mkt-embargo-half/1|"
PHASE_HALF = {"judge": 0, "confirm": 1}
_HASH_RE = re.compile(r"^0x[0-9a-f]{64}$")


def window_half(wid: str) -> int:
    """The fixed PUBLIC partition of window ids into a judge half (0) and a
    confirm half (1), so a confirm is always scored on windows its judge never
    saw. Public on purpose: both halves lie in the embargo no leg reads."""
    import hashlib

    return hashlib.sha256((HALF_TAG + str(wid)).encode()).digest()[0] & 1


def draw_rank(block_hash: str, wid: str) -> str:
    """A window's place in the round's draw: sha256 of the rule, the round
    block's hash (unknown while the leg trains) and the window id."""
    import hashlib

    from ..shared.config.marketcast import EMBARGO_RULE

    return hashlib.sha256(f"{EMBARGO_RULE}|{block_hash}|{wid}".encode()).hexdigest()


PICK_NEWEST = "newest"


def newest_rank(wid: str) -> int:
    """A window's place under ``[marketcast] backtest_pick = "newest"`` (owner
    2026-11-29): the later its start (the last field of the id), the earlier
    it is taken — a cell's windows are its latest complete ones before the
    dispatch. No hash: the pick is the same on every node by construction."""
    return -int(str(wid).rsplit("|", 1)[1])


def embargo_draw(mc: MarketCastConfig, *, train_time: float, phase: str, block: int,
                 block_hash: str, after: float) -> dict:
    """The signed draw record of one entry (DEC-CA-0074): every number
    the windows are cut from, re-derivable from the config, the trainer's
    dispatch time ``train_time``, the round ``block`` and its hash. Backtest
    windows lie wholly inside ``(lo, hi]`` = the ``embargo_eval_days`` before
    the dispatch (inside the embargo: :func:`embargo_span`), in the phase's half;
    forward windows (``forward_horizons`` only) start after ``after`` (the
    entry's :func:`~cascade.validator.marketcast.entry_after`) and end by
    ``forward_hi`` = dispatch + ``verdict_wait_blocks``. ``pick`` is in the
    record only under ``backtest_pick = "newest"`` (the hash-ranked draw's
    record is unchanged byte for byte, so a release that does not know the
    rule refuses a ``newest`` report instead of misreading it:
    :func:`draw_problem`). Raises ``ValueError`` for a malformed hash or
    phase."""
    from ..shared.config.marketcast import EMBARGO_RULE

    h = str(block_hash).strip().lower()
    if not _HASH_RE.match(h):
        raise ValueError(f"block hash {block_hash!r} is not 0x + 64 hex digits")
    if phase not in PHASE_HALF:
        raise ValueError(f"unknown phase {phase!r}")
    t = float(train_time)
    lo = max(t - int(mc.embargo_eval_days) * DAY, embargo_span(mc, t)[0])
    out = {"rule": EMBARGO_RULE, "block": int(block), "block_hash": h, "phase": phase,
           "half": PHASE_HALF[phase], "lo": float(lo), "hi": t,
           "eval_days": int(mc.embargo_eval_days), "n": int(mc.backtest_windows_per_cell),
           "forward_after": float(after),
           "forward_hi": t + int(mc.wait_blocks) * BLOCK_SECONDS,
           "forward_horizons": sorted(mc.forward_horizons),
           "forward_n": int(mc.windows_per_cell)}
    if str(getattr(mc, "backtest_pick", "draw")) == PICK_NEWEST:
        out["pick"] = PICK_NEWEST
    return out


def draw_problem(draw: dict, expected: dict) -> str:
    """Why a signed draw is not the one the rule gives (``""`` = it is):
    every field but the hash must equal ``expected`` (:func:`embargo_draw` with
    the recorded hash), the hash well-formed. Judging validators read the
    hash from the signed rows; the audit checks it against the chain."""
    if not isinstance(draw, dict) or not draw:
        return "no draw record"
    for k in sorted(set(expected) | set(draw)):
        a, b = draw.get(k), expected.get(k)
        if isinstance(a, float) or isinstance(b, float):
            try:
                if abs(float(a) - float(b)) <= 1e-6:
                    continue
            except (TypeError, ValueError):
                pass
            return f"draw {k}={a!r}, the rule gives {b!r}"
        if a != b:
            return f"draw {k}={a!r}, the rule gives {b!r}"
    return ""


def window_kind(draw: dict, start: float) -> str:
    """``"forward"`` (started after the dispatch) or ``"backtest"`` (drawn
    from the embargo before it) for a window of a draw."""
    return "forward" if float(start) > float(draw["hi"]) else "backtest"


def snapshot_windows(snap: MktSnapshot, mc: MarketCastConfig, suite: str, *,
                     after: float, draw: dict | None = None) -> list[MktWindow]:
    """Every scorable window of ``suite`` for a submission whose windows
    must start after ``after`` (unix): per configured (class, asset) present
    in the snapshot and per suite horizon, ``windows_per_cell`` forward-only
    windows spread EVENLY over the eligible span (review M10), each past the
    liquidity floor (:func:`liquidity_filter`, read from what is known at the
    window's START). Never filtered on the realised target (red-team F3,
    2026-10-20 — the old ``min_target_abs_bp`` floor conditioned the test set
    on the outcome: a lattice forecaster moving mass off zero gained 18.7 %);
    a zero-scale cell is masked in the verdict instead. Sorted by window id.
    Without ``draw`` this is the plain forward-only cut (``cascade lane-c
    test`` on a held-out snapshot).

    ``draw`` (DEC-CA-0074, :func:`embargo_draw`; every validator / audit
    path): every horizon takes the ``n`` best-ranked (:func:`draw_rank`; under
    ``pick = "newest"`` the ``n`` latest, :func:`newest_rank`)
    eligible windows of the phase's half (:func:`window_half`) lying wholly
    in ``(lo, hi]``, plus — for a ``forward_horizons`` horizon — up to
    ``forward_n`` forward windows in ``(forward_after, min(snapshot end,
    forward_hi)]`` spread evenly (``newest``: the latest); ``after`` is then
    unused."""
    if draw:
        return _drawn_windows(snap, mc, suite, draw)
    out: list[MktWindow] = []
    freqs = mc.frequencies_map[suite]
    labels = mc.series_labels(suite) if hasattr(mc, "series_labels") else (suite,)
    for h in mc.horizons_map[suite]:
        f, steps = _geometry(freqs, h)
        lo, hi = float(after), float(snap.end)
        for cls, asset in mc.suite_assets(suite):
            if asset not in snap.assets(cls):
                continue
            for lab in labels:
                s = asset_series(snap, cls, asset, lab, f)
                if s is None:
                    continue
                out.extend(cut_windows(
                    s, cls=cls, asset=asset, suite=lab, horizon=h, freq_minutes=f,
                    steps=steps, t0=snap.bank(cls, asset, lab, f)[1],
                    context_length=int(mc.eval_context_length), after=lo,
                    now=hi, limit=int(mc.windows_per_cell),
                    eligible=liquidity_filter(snap, mc, cls, asset, lab, f),
                    stale_context=base_suite(lab) in STALE_CONTEXT_SUITES,
                    crps_scale=str(getattr(mc, "crps_scale", "seasonal_naive"))))
    return sorted(out, key=lambda w: w.wid)


def _drawn_windows(snap: MktSnapshot, mc: MarketCastConfig, suite: str,
                   draw: dict) -> list[MktWindow]:
    out: list[MktWindow] = []
    freqs = mc.frequencies_map[suite]
    labels = mc.series_labels(suite) if hasattr(mc, "series_labels") else (suite,)
    fwd = tuple(draw.get("forward_horizons", ()))
    half, bh = int(draw["half"]), str(draw["block_hash"])
    pick = draw.get("pick")
    if pick not in (None, PICK_NEWEST):
        # a rule this release does not know is never cut as the hash draw
        raise ValueError(f"unknown draw pick {pick!r}")
    rank = newest_rank if pick == PICK_NEWEST else (lambda w: draw_rank(bh, w))
    for h in mc.horizons_map[suite]:
        f, steps = _geometry(freqs, h)
        for cls, asset in mc.suite_assets(suite):
            if asset not in snap.assets(cls):
                continue
            for lab in labels:
                s = asset_series(snap, cls, asset, lab, f)
                if s is None:
                    continue
                kw = dict(cls=cls, asset=asset, suite=lab, horizon=h, freq_minutes=f,
                          steps=steps, t0=snap.bank(cls, asset, lab, f)[1],
                          context_length=int(mc.eval_context_length),
                          eligible=liquidity_filter(snap, mc, cls, asset, lab, f),
                          stale_context=base_suite(lab) in STALE_CONTEXT_SUITES,
                          crps_scale=str(getattr(mc, "crps_scale", "seasonal_naive")))
                out.extend(cut_windows(
                    s, after=float(draw["lo"]), now=min(float(draw["hi"]), float(snap.end)),
                    limit=int(draw["n"]), keep=lambda w: window_half(w) == half,
                    rank=rank, **kw))
                if h in fwd:
                    out.extend(cut_windows(
                        s, after=max(float(draw["forward_after"]), float(draw["hi"])),
                        now=min(float(draw["forward_hi"]), float(snap.end)),
                        limit=int(draw["forward_n"]),
                        rank=newest_rank if pick == PICK_NEWEST else None, **kw))
    return sorted(out, key=lambda w: w.wid)


def target_windows(snap: MktSnapshot, mc: MarketCastConfig, name: str, *,
                   after: float, draw: dict | None = None) -> list[MktWindow]:
    """Every scorable window of the lane-C target ``mkt:<name>``: one
    suite's :func:`snapshot_windows`, or — the composite ``mkt:market``
    (owner 2026-11-10) — every enabled suite's, in window-id order (the row
    order of the entry's report and quantile sidecar). ``draw``: see
    :func:`snapshot_windows`."""
    suites = mc.suites_of(name) if hasattr(mc, "suites_of") else (name,)
    if len(suites) == 1 and suites[0] == name:
        return snapshot_windows(snap, mc, name, after=after, draw=draw)
    out = [w for s in suites for w in snapshot_windows(snap, mc, s, after=after, draw=draw)]
    return sorted(out, key=lambda w: w.wid)


CROSS_ASSET = ("crypto", "BTC")


def _derived(snap: MktSnapshot, b: dict, key: tuple, make):
    """A whole-series covariate source of bank ``b`` (``snap.bank``'s dict,
    cached on the snapshot for its lifetime), computed ONCE per snapshot
    (2026-11-28: :func:`window_covariates` rebuilt the asset's whole-history
    volume / funding / cross-market series for EVERY window — the
    ``log_volume`` Python loop over the full bank per window — then sliced
    it). The cached array is the very array the per-window call computed
    (same function, same input), read-only; a window takes a view of it, so
    the rows are bit-identical. A ``make`` that raises is not cached (every
    window raises it again, as before)."""
    cache = getattr(snap, "_cache", None)
    if not isinstance(cache, dict):
        return make()
    k = ("_cov", id(b), *key)
    hit = cache.get(k)
    if hit is None:
        got = make()
        if isinstance(got, np.ndarray):
            got.setflags(write=False)
        # the bank dict stays referenced by the snapshot's own bar cache, so
        # its id is stable for as long as this entry lives
        hit = cache.setdefault(k, (b, got))
    return hit[1]


def _window_past_sources(snap: MktSnapshot, w: MktWindow, names):
    """``(n_ctx, k0, t0, sources)``: what :func:`window_covariates` hands
    :func:`~cascade.eval.marketcast.build_covariates` for window ``w`` — the
    past series sliced to its context (views of the snapshot-cached
    whole-series arrays, :func:`_derived`). Raises exactly what the
    per-window computation raised."""
    n_ctx = int(w.context.size)
    k0 = w.index - n_ctx
    sl = slice(k0, w.index)
    f = w.freq_minutes
    b, t0, bm = snap.bank(w.cls, w.asset, w.suite, f)

    def _past(series):
        return None if series is None else np.asarray(series)[sl]

    vol = (_past(_derived(snap, b, ("liquidity", f, bm),
                          lambda: suite_series("liquidity", b, f, bar_minutes=bm)))
           if "volume" in b else None)
    fund = None
    if "funding" in b:
        from ..eval.marketcast import _block_end, funding_bp

        fund = _past(_derived(snap, b, ("funding", f, bm),
                              lambda: funding_bp(_block_end(np.asarray(b["funding"]), f // bm))))
    from ..eval.marketcast import BP, CROSS_SERIES, _block_end, _lead_nan_diff

    want = set(names)
    extra: dict = {}
    for name, (ccls, ca) in CROSS_SERIES.items():
        # the cross market's returns on the window's OWN block grid (a bank
        # on another grid — or the asset itself absent — is a NaN row)
        if name not in want or ca not in snap.assets(ccls):
            continue
        cb, ct0, cbm = snap.bank(ccls, ca, w.suite, f)
        if "close" in cb and (ct0, cbm) == (t0, bm):
            extra[name] = _past(_derived(snap, cb, ("returns", f, cbm),
                                         lambda cb=cb, cbm=cbm: suite_series(
                                             "returns", cb, f, bar_minutes=cbm)))

    def _oi():
        with np.errstate(divide="ignore", invalid="ignore"):
            oi = _block_end(np.asarray(b["oi"], dtype=np.float64), f // bm)
            return BP * _lead_nan_diff(np.log(np.where(oi > 0, oi, np.nan)))

    def _spread():
        with np.errstate(divide="ignore", invalid="ignore"):
            return _block_end(np.asarray(b["spread"], dtype=np.float64), f // bm)

    if "open_interest" in want and "oi" in b:
        # owner 2026-11-18: the change of log open interest per block, bp
        extra["open_interest"] = _past(_derived(snap, b, ("oi", f, bm), _oi))
    if "spread" in want and "spread" in b:
        extra["spread"] = _past(_derived(snap, b, ("spread", f, bm), _spread))
    return n_ctx, k0, t0, {"volume_series": vol, "funding_series": fund,
                           "cross_series": extra.pop("cross_asset", None), "series": extra}


def window_covariates(snap: MktSnapshot, w: MktWindow, names, *, context_length: int,
                      event_times=()) -> tuple[np.ndarray | None, np.ndarray | None]:
    """The fine-tune's covariate rows for window ``w`` (the order of
    :data:`cascade.eval.marketcast.PAST_COVARIATES` / ``KNOWN_COVARIATES``):
    past rows aligned with ``w.context``, known rows over context + horizon."""
    if not names:
        return None, None
    n_ctx, k0, t0, src = _window_past_sources(snap, w, names)
    starts = t0 + 60.0 * w.freq_minutes * np.arange(k0, w.index + w.steps)
    return build_covariates(names, block_starts=starts, n_context=n_ctx,
                            event_times=event_times, **src)


def window_covariates_check(snap: MktSnapshot, w: MktWindow, names) -> None:
    """Raise exactly what :func:`window_covariates` raises for ``w``'s PAST
    rows (the sources and their shape / name checks), building nothing: the
    MarketCast judge's validation pass over every window before its first
    forecast (the known rows — calendar / session / events of numeric block
    starts — raise for no window)."""
    if not names:
        return
    from ..eval.marketcast import past_covariate_rows

    n_ctx, _k0, _t0, src = _window_past_sources(snap, w, names)
    past_covariate_rows(names, n_context=n_ctx, **src)


# ── the bucket source (validator side) ───────────────────────────────────────


class MktSnapshotSource:
    """The MarketCast snapshot active at a settlement block, fetched from the
    pool bucket under ``prefix`` (greatest ``effective_block <= block``),
    sha256-verified against the index, then verified as a snapshot."""

    def __init__(self, store, *, prefix: str, signer_hotkey: str, cache_dir: Path | str,
                 verify_signature: bool = True, schema: str = "",
                 select: dict | None = None, channels: dict | None = None) -> None:
        self.store, self.prefix = store, str(prefix)
        self.signer, self.verify = str(signer_hotkey or ""), bool(verify_signature)
        # DEC-CA-0075: the competition spec's pool schema, series filter and
        # channel map
        self.schema, self.select_spec = str(schema or ""), dict(select or {})
        self.channels = dict(channels or {})
        self.cache_dir = Path(cache_dir) / self.prefix
        self._cache: dict[str, MktSnapshot] = {}

    def select(self, block: int):
        from ..shared.hippius import read_pool_index, select_snapshot

        index = read_pool_index(self.store, self.prefix)
        return select_snapshot(index, int(block)) if index else None

    def snapshot_for(self, block: int) -> tuple[MktSnapshot, str, str] | None:
        """``(snapshot, key, tar_sha256)`` active at ``block`` or None."""
        meta = self.select(block)
        if meta is None:
            return None
        hit = self._cache.get(meta.sha256)
        if hit is None:
            from ..shared.hippius import SNAPSHOT_CACHE_KEEP, fetch_pool_snapshot

            dest = self.cache_dir / f"snapshot-{meta.effective_block}-{meta.sha256[:12]}"
            fetch_pool_snapshot(self.store, meta, dest, prune_keep=SNAPSHOT_CACHE_KEEP)
            hit = load_snapshot(dest, signer_hotkey=self.signer, verify_signature=self.verify,
                                schema=self.schema, select=self.select_spec,
                                channels=self.channels)
            if len(self._cache) >= 4:
                self._cache.pop(next(iter(self._cache)))
            self._cache[meta.sha256] = hit
        return hit, meta.key, meta.sha256


__all__ = [
    "CROSS_ASSET", "MKT_SNAPSHOT_VERSION", "embargo_span", "STALE_CONTEXT_SUITES", "liquidity_filter", "MktSnapshot", "MktSnapshotSource", "SNAPSHOT_FILE",
    "SnapshotError", "asset_series", "build_snapshot", "canonical_body", "coarse_grid",
    "fetch_class_bars", "fetch_coarse_bars", "needs_coarse",
    "load_snapshot", "sign_snapshot_meta", "snapshot_digest", "snapshot_grid",
    "snapshot_windows", "verify_snapshot_signature", "window_covariates",
    "window_covariates_check", "write_snapshot",
    "native_dir", "native_grid", "needed_banks", "target_windows",
    "PHASE_HALF", "PICK_NEWEST", "draw_problem", "draw_rank", "embargo_draw", "newest_rank",
    "window_half", "window_kind",
]
