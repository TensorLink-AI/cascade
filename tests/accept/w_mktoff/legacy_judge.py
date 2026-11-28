"""The MarketCast judge's row path AS IT WAS before the 2026-11-28 speed-up
(origin/main 4ad95c08), verbatim but for absolute imports and the legacy_*
names: every window's covariate rows built up front (whole-series sources
recomputed per window), the per-element session flags. The reference the
streamed / cached / vectorised judge must match byte for byte."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace

import numpy as np

from cascade.eval.marketcast import (
    KNOWN_COVARIATES,
    PAST_COVARIATES,
    _us_eastern_offset_hours,
    calendar_rows,
    event_rows,
    suite_series,
)
from cascade.shared.lane_c_manifest import LaneCEntry
from cascade.shared.marketcast_report import (
    MktEntryRows,
    MktWindowRow,
    baseline_scores,
    encode_quantiles,
    guard_scores,
    mkt_quantiles_key,
    score_windows,
)
from cascade.validator.marketcast import MktFault, _ft_forward, suite_of


def legacy_session_rows(times) -> np.ndarray:
    """``(3, N)`` known-future session flags at unix ``times`` (block
    starts), US Eastern time with the US DST rule: weekend (Sat / Sun ET),
    the FX rollover hour (17:00–18:00 ET), the US cash-equity session
    (09:30–16:00 ET, Mon–Fri). Exchange holidays are not modelled."""
    out = np.zeros((3, len(times)))
    for j, t in enumerate(np.asarray(times, dtype=np.float64)):
        et = float(t) + 3600.0 * _us_eastern_offset_hours(t)
        dow = int((np.floor(et / 86400.0) + 3) % 7)           # Mon=0 … Sun=6
        mins = (et % 86400.0) / 60.0
        out[0, j] = float(dow >= 5)
        out[1, j] = float(17 * 60 <= mins < 18 * 60)
        out[2, j] = float(dow < 5 and 9 * 60 + 30 <= mins < 16 * 60)
    return out


def legacy_build_covariates(names: Sequence[str], *, block_starts, n_context: int,
                     volume_series=None, funding_series=None,
                     cross_series=None, series: Mapping[str, object] | None = None,
                     event_times: Sequence[float] = ()
                     ) -> tuple[np.ndarray | None, np.ndarray | None]:
    """``(past, known)`` covariate rows for one window: ``past`` is
    ``(C_p, n_context)``, ``known`` ``(C_f, len(block_starts))`` where
    ``block_starts`` are the unix starts of the context + horizon blocks.
    Rows come in the order of :data:`PAST_COVARIATES` / :data:`KNOWN_COVARIATES`
    (never the recipe's order), so a fine-tune reads its rows identically in
    training and eval. A past series missing for the asset is a NaN row
    (missing to the base). ``None`` when no row of that kind is asked.
    ``series`` carries the 2026-11-18 past rows by name (the other cross
    markets, ``open_interest``, ``spread``); ``event_times`` the calendar."""
    want = set(names)
    bad = sorted(want - set(PAST_COVARIATES) - set(KNOWN_COVARIATES))
    if bad:
        raise ValueError(f"unknown covariates {bad}")
    past = []
    srcs = {"cross_asset": cross_series, "funding": funding_series, "volume": volume_series,
            **dict(series or {})}
    for name in PAST_COVARIATES:
        src = srcs.get(name)
        if name in want:
            row = (np.full(n_context, np.nan) if src is None
                   else np.asarray(src, dtype=np.float64))
            if row.shape != (n_context,):
                raise ValueError(f"covariate {name} has {row.shape}, expected ({n_context},)")
            past.append(row)
    known = []
    if "calendar" in want:
        known.append(calendar_rows(block_starts))
    if "session" in want:
        known.append(legacy_session_rows(block_starts))
    if "events" in want:
        known.append(event_rows(block_starts, event_times))
    return (np.stack(past) if past else None,
            np.concatenate(known) if known else None)


def legacy_window_covariates(snap, w, names, *, context_length: int,
                      event_times=()) -> tuple[np.ndarray | None, np.ndarray | None]:
    """The fine-tune's covariate rows for window ``w`` (the order of
    :data:`cascade.eval.marketcast.PAST_COVARIATES` / ``KNOWN_COVARIATES``):
    past rows aligned with ``w.context``, known rows over context + horizon."""
    if not names:
        return None, None
    n_ctx = int(w.context.size)
    k0 = w.index - n_ctx
    sl = slice(k0, w.index)
    f = w.freq_minutes
    b, t0, bm = snap.bank(w.cls, w.asset, w.suite, f)

    def _past(series):
        return None if series is None else np.asarray(series)[sl]

    vol = _past(suite_series("liquidity", b, f, bar_minutes=bm)) if "volume" in b else None
    fund = None
    if "funding" in b:
        from cascade.eval.marketcast import _block_end, funding_bp

        fund = _past(funding_bp(_block_end(np.asarray(b["funding"]), f // bm)))
    from cascade.eval.marketcast import BP, CROSS_SERIES, _block_end, _lead_nan_diff

    want = set(names)
    extra: dict = {}
    for name, (ccls, ca) in CROSS_SERIES.items():
        # the cross market's returns on the window's OWN block grid (a bank
        # on another grid — or the asset itself absent — is a NaN row)
        if name not in want or ca not in snap.assets(ccls):
            continue
        cb, ct0, cbm = snap.bank(ccls, ca, w.suite, f)
        if "close" in cb and (ct0, cbm) == (t0, bm):
            extra[name] = _past(suite_series("returns", cb, f, bar_minutes=cbm))
    with np.errstate(divide="ignore", invalid="ignore"):
        if "open_interest" in want and "oi" in b:
            # owner 2026-11-18: the change of log open interest per block, bp
            oi = _block_end(np.asarray(b["oi"], dtype=np.float64), f // bm)
            extra["open_interest"] = _past(BP * _lead_nan_diff(np.log(np.where(oi > 0, oi,
                                                                              np.nan))))
        if "spread" in want and "spread" in b:
            extra["spread"] = _past(_block_end(np.asarray(b["spread"], dtype=np.float64),
                                               f // bm))
    starts = t0 + 60.0 * f * np.arange(k0, w.index + w.steps)
    return legacy_build_covariates(names, block_starts=starts, n_context=n_ctx, volume_series=vol,
                            funding_series=fund, cross_series=extra.pop("cross_asset", None),
                            series=extra, event_times=event_times)


def legacy_covariate_rows(windows, snap, mc, covs) -> tuple[list, list]:
    """Per window the fine-tune's ``(past, known)`` covariate rows; raises
    ``ValueError`` / ``KeyError`` / ``TypeError`` when the checkpoint's own
    list is outside the allow-list or the windows cannot be given it."""
    from cascade.shared.marketcast_recipe import covariates_problem

    why = covariates_problem(list(covs), mc)
    if why:
        raise ValueError(why)
    past, known = [], []
    for w in windows:
        # incident-ok: IR010 the judge: on the MarketCast pod (mkt_worker), in-process only under MKT_BOX_JUDGE_CAP_BYTES
        p, kn = legacy_window_covariates(snap, w, tuple(covs),
                                  context_length=int(mc.eval_context_length),
                                  event_times=tuple(getattr(mc, "event_times", ())))
        past.append(p)
        known.append(kn)
    return past, known


def legacy_compute_entry_rows(entry: LaneCEntry, *, phase: str, after: float, snap, mc,
                       base_fc, load_ft: Callable, base_cache: dict, round_id: str = "",
                       batch: int = 64, ft_cache: dict | None = None,
                       draw: dict | None = None
                       ) -> tuple[MktEntryRows, bytes | None]:
    """Forecast the base and the fine-tune on EVERY eligible window of the
    entry and return ``(rows, quantile sidecar bytes)``. ``load_ft(pointer)
    -> (forecaster, covariate names)`` raises :class:`MktFault` for a
    deterministic failure; a covariate list outside the allow-list, or one
    the snapshot's windows cannot be given, is a fault too (recorded as the
    entry's ``fault``, sidecar None); so is a ``ValueError`` from the
    fine-tune's forward. A non-infra exception inside the fine-tune's
    forward raises :class:`MktForwardError` (the caller makes it a fault when
    every attempt raises it identically — red-team F7); anything else
    propagates (the caller retries, then marks the entry ``infra_deferred``).
    Base quantiles are cached in ``base_cache`` per ``(snapshot digest,
    window id)``, the fine-tune's in ``ft_cache`` per ``(pointer, snapshot
    digest, window id)`` (the F4 near-duplicate test reuses them). Losses
    come from the float32 quantiles the sidecar publishes
    (:func:`~cascade.shared.marketcast_report.score_windows`). ``draw``
    (DEC-CA-0074, :func:`entry_draw`) is the windows' signed draw; it rides
    the rows (None = the plain forward-only cut after ``after``: tests)."""
    from cascade.eval.marketcast import COVERAGE_GATE_SUITES
    from cascade.eval.timestral_adapter import batched_forecasts
    from cascade.pool.marketcast import target_windows
    from cascade.shared.config.marketcast import base_suite

    knots = tuple(mc.quantile_knots)
    # incident-ok: IR010 the judge: on the MarketCast pod (mkt_worker), in-process only under MKT_BOX_JUDGE_CAP_BYTES
    windows = target_windows(snap, mc, suite_of(entry.target), after=after, draw=draw or None)
    base_rows = MktEntryRows(entry.miner_hotkey, entry.trained_pointer, entry.target, phase,
                             float(after), draw=dict(draw or {}))
    try:
        ft_fc, covs = load_ft(entry.trained_pointer)
    except MktFault as e:
        return replace(base_rows, fault=str(e)[:300]), None
    try:
        # the checkpoint's own covariate list (marketcast_meta.json): checked
        # again HERE, inside the fault path — a bad name is the miner's fault
        # incident-ok: IR010 the judge: on the MarketCast pod (mkt_worker), in-process only under MKT_BOX_JUDGE_CAP_BYTES
        past, known = legacy_covariate_rows(windows, snap, mc, covs)
    except (ValueError, KeyError, TypeError) as e:
        return replace(base_rows, fault=f"fine-tune covariates unusable: {e}"[:300]), None
    by_steps: dict[int, list[int]] = {}
    for i, w in enumerate(windows):
        by_steps.setdefault(int(w.steps), []).append(i)
    qb: list = [None] * len(windows)
    qf: list = [None] * len(windows)
    for steps, idx in sorted(by_steps.items()):
        todo = [i for i in idx if (snap.digest, windows[i].wid) not in base_cache]
        if todo:
            q = batched_forecasts(base_fc, [windows[i].context for i in todo], steps,
                                  batch=batch, levels=knots)
            for i, x in zip(todo, q, strict=True):
                base_cache[(snap.digest, windows[i].wid)] = np.asarray(x, dtype=np.float32)
        for i in idx:
            qb[i] = base_cache[(snap.digest, windows[i].wid)]
        try:
            q = _ft_forward(ft_fc, windows, idx, steps, knots=knots, batch=batch, past=past,
                            known=known)
        except ValueError as e:      # the fine-tune rejects valid input: deterministic
            return replace(base_rows, fault=f"fine-tune forecast failed: {e}"[:300]), None
        for i, x in zip(idx, q, strict=True):
            qf[i] = np.asarray(x, dtype=np.float32)
            if not np.isfinite(qf[i]).all():
                # review M11: never masked — a fine-tune that cannot forecast a
                # valid eligible window loses (deterministic, signed, auditable)
                return replace(base_rows, fault=f"fine-tune produced non-finite quantiles on "
                                                f"{windows[i].wid}"[:300]), None
    if ft_cache is not None:
        for w, x in zip(windows, qf, strict=True):
            ft_cache[(entry.trained_pointer, snap.digest, w.wid)] = x
    bc = [float("nan")] * len(windows)
    if covs:
        # review M13: a SECOND, reported (never gating) baseline — the base
        # given the fine-tune's own covariates
        for steps, idx in sorted(by_steps.items()):
            pp = [past[i] for i in idx]
            kk = [known[i] for i in idx]
            q = batched_forecasts(base_fc, [windows[i].context for i in idx], steps,
                                  batch=batch, levels=knots,
                                  past=pp if any(p is not None for p in pp) else None,
                                  known=kk if any(k is not None for k in kk) else None)
            sc = score_windows([windows[i].target for i in idx], list(q), list(q), knots=knots,
                               coverage_levels=(), gated=False,
                               scales=[windows[i].scale for i in idx])
            for i, row in zip(idx, sc, strict=True):
                bc[i] = row[0]
    scored = score_windows([w.target for w in windows], qb, qf, knots=knots,
                           coverage_levels=tuple(mc.coverage_levels),
                           gated=[base_suite(w.suite) in COVERAGE_GATE_SUITES for w in windows],
                           tail_levels=tuple(mc.tail_levels),
                           scales=[w.scale for w in windows])
    # a non-finite BASE forecast leaves base = null: the window is excluded for
    # everyone (verdict_from_rows) and the row records it
    gs = guard_scores([w.target for w in windows], qb, qf, knots=knots,
                      guards=[mc.guards_of(w.suite) for w in windows],
                      scales=[w.scale for w in windows])
    bls = baseline_scores(windows, knots=knots)
    out = tuple(MktWindowRow(w.wid, b, f, ci, cn, bc[i], tl, **gs[i], bl=bls[i])
                for i, (w, (b, f, ci, cn, tl)) in enumerate(zip(windows, scored, strict=True)))
    data = encode_quantiles(qb, qf)
    import hashlib

    qkey = mkt_quantiles_key(round_id, entry.miner_hotkey, entry.trained_pointer, phase)
    return replace(base_rows, windows=out, quantiles_key=qkey,
                   quantiles_sha256=hashlib.sha256(data).hexdigest()), data


def legacy_reference_quantiles(pointer: str, windows, *, snap, mc, load_ft: Callable,
                        ft_cache: dict, batch: int = 64) -> list[np.ndarray]:
    """Red-team F4: a SENIOR entry's float32 forecasts on ``windows`` (a
    candidate's), from ``ft_cache`` where it already forecast them, else by
    loading and running it (same covariate rules as the candidate). Raises
    on any failure (the caller then skips that reference)."""
    knots = tuple(mc.quantile_knots)
    todo = [i for i, w in enumerate(windows) if (pointer, snap.digest, w.wid) not in ft_cache]
    if todo:
        fc, covs = load_ft(pointer)
        # incident-ok: IR010 the judge: on the MarketCast pod (mkt_worker), in-process only under MKT_BOX_JUDGE_CAP_BYTES
        past, known = legacy_covariate_rows(windows, snap, mc, covs)
        by_steps: dict[int, list[int]] = {}
        for i in todo:
            by_steps.setdefault(int(windows[i].steps), []).append(i)
        for steps, idx in sorted(by_steps.items()):
            q = _ft_forward(fc, windows, idx, steps, knots=knots, batch=batch, past=past,
                            known=known)
            for i, x in zip(idx, q, strict=True):
                ft_cache[(pointer, snap.digest, windows[i].wid)] = np.asarray(x, dtype=np.float32)
    return [ft_cache[(pointer, snap.digest, w.wid)] for w in windows]
