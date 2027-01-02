"""Lane B Track A's OWN window draw (box side, numpy only).

PLAN §5 / §12 hardening: lane D's live targets become public within its
48 h lag, so lane B NEVER reuses lane D's draw or lane D's eligibility clock.

* **Lane B's own live rules** (owner 2026-12-28, ``[lane_b_arch]
  live_short_horizons`` / ``live_max_mirror_lag_hours``): the short band is
  cut shorter per frequency class (:func:`shorten_short_band`; sub-daily 32
  points, lane D's 64) and the ``over_lag`` limit is lane B's own
  (:func:`eligible_live`); every other rule below is lane D's, unchanged.
* **Eligibility** is lane D's full window rule (``lane_d_forward.
  window_reason`` with ``embargo=False``) evaluated at LANE B's own bound
  ``max(T_E, T_K) + forward_margin``, keyed by the lane B entry's own reveal
  timestamp ``T_E`` (and the sitting bar's, ``T_K``): every target point's
  data time AND first-seen time after the bound, no forecast products, no
  over-lag mirror, S0 present, no backfill. A job only runs once the boundary is at least
  ``eval_delay`` after ``max(T_E, T_K)``.
* **The draw** is lane B's own seeded stream:
  ``sha256("laneb-arch-draw/1|<settlement>|<boundary block hash>|<entry
  digest>|<king digest>|<half>")``, a different domain from lane D's
  ``"<hash>:lane_d_windows"``. Candidates are ordered by their window id
  before the shuffle, so the input order never matters. At most
  ``per_source_cap`` windows per source.
* **Public half**: drawn with its own tag from the public candidates; it is
  a GUARD only (never scored as gain).
* **Window independence** (REVIEW 2026-12-09 lesson 1): at most ONE window
  per series per job, across both halves (:func:`series_key`: the pool's
  ``pool_series_id``, so every band of a series and every channel split of a
  panel count as one). A series' short-band window would otherwise carry
  its long-band target in its history. The pod also re-forecasts a hidden
  subset one window at a time (:func:`audit_indices`); any mismatch is a
  charged ``batch_coupled`` loss.

The candidate records are adapter output (:func:`live_candidates_from_pool`
for a lane D ``pool_d/1`` snapshot loaded by :func:`load_live_pool`, i.e.
``cascade.validator.lane_d.load_pool_for``): ``{"window_id", "source",
"history", "target", "h", "band", "channels", "seasonal_period",
"min_target_ts", "min_first_seen_ts"}``.

**Judged like lane D** (owner 2026-12-11), both halves:

* **Per-window horizons**: the live pool is loaded with lane D's GIFT bands
  (``[lane_d] horizon_bands`` / ``max_horizon`` / ``band_slots``,
  :mod:`cascade.shared.lane_d_horizons`), so every window carries its own
  ``h = ceil(mult * base / 32) * 32`` and ``band``; the public half is lane
  D's own band draw. Bands off (``horizon_bands = []``) is lane D's fixed
  ``horizon`` rule: such windows carry no ``h`` and score at the job's
  ``horizon``.
* **Multivariate**: a ``(C, L)`` window keeps lane D's channel pick
  (``cascade.validator.lane_d._pick_channels`` /
  :mod:`cascade.eval.lane_d_channels`: empty channels dropped, at most
  ``[generator] max_channels`` kept by the boundary block hash); one channel
  left is the 1-D window, bit for bit. A channel whose target holds no
  finite point leaves with the empty channels first (lane D's public rule,
  ``lane_d_public.build_window``): missing target POINTS are masked by the
  scorer, never a reason to drop.
* **Public half** (:func:`public_candidates`): with ``[lane_b_arch]
  public_suites`` (owner 2026-12-23) a rotating draw from the benchmark
  suites themselves (GIFT-Eval, BOOM, TIME, fev-bench; :mod:`.bench_public`:
  the settlement block-hash seed, balanced across suites and their
  datasets, lane D's bands + channels + window rule); without it lane D's
  ``draw_public`` / ``read_public_windows`` (GiftEvalPretrain + RMISC, the
  settlement block-hash seed, cell-balanced, bands + channels), cut to
  lane B's ``public_windows`` by lane D's own keep rank (``keep_public``).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence

import numpy as np

DRAW_TAG = "laneb-arch-draw/1"
HOUR = 3600


def draw_seed(*, settlement: int, block_hash: str, entry_digest: str, king_digest: str,
              half: str) -> int:
    s = f"{DRAW_TAG}|{int(settlement)}|{block_hash}|{entry_digest}|{king_digest}|{half}"
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "big")


def judging_open(boundary_ts: int, t_entry: int, t_king: int | None,
                 eval_delay_hours: float) -> bool:
    t = max(int(t_entry), int(t_king)) if t_king is not None else int(t_entry)
    return int(boundary_ts) >= t + eval_delay_hours * HOUR


def lane_b_bound(*, t_entry: int, t_king: int | None, forward_margin_hours: float) -> float:
    """Lane B's OWN forward bound: ``max(T_E, T_K) + margin`` from the lane B
    entry's reveal (and the sitting bar's), never lane D's."""
    t = max(int(t_entry), int(t_king)) if t_king is not None else int(t_entry)
    return float(t) + float(forward_margin_hours) * HOUR


def eligible_live(pool: Mapping, *, t_entry: int, t_king: int | None,
                  forward_margin_hours: float, lane_d_cfg,
                  meta: Mapping | None = None, picks: Mapping | None = None,
                  max_mirror_lag_hours: float | None = None) -> list[dict]:
    """The candidates of a loaded lane D ``pool_d/1`` snapshot that pass
    lane D's FULL §1.3 window rule (``window_reason(..., embargo=False)``:
    missing clocks, unlisted feed, ``forecast_product``, ``over_lag``,
    before-margin / publish-ahead / late-mirror, absent-from-S0 and
    backfill) at LANE B's own bound (security audit 2026-12-08, item 4).
    Lane D's draw and its embargo are not used.

    ``max_mirror_lag_hours`` (owner 2026-12-28, ``[lane_b_arch]
    live_max_mirror_lag_hours``; ``None`` = lane D's ``max_mirror_lag_hours``)
    is the ONLY rule lane B may loosen: the ``over_lag`` limit. Every other
    rule is lane D's, unchanged, above all the per-point clocks: every target
    point's data time AND first-seen time strictly after the bound."""
    from ..validator.lane_d_forward import window_reason

    cfg = lane_d_cfg
    if max_mirror_lag_hours is not None:
        import dataclasses

        cfg = dataclasses.replace(lane_d_cfg, max_mirror_lag_hours=float(max_mirror_lag_hours))
    bound = lane_b_bound(t_entry=t_entry, t_king=t_king,
                         forward_margin_hours=forward_margin_hours)
    feeds = pool.get("feeds") or {}
    keep = [w for w in pool.get("windows", ())
            if w.get("window_id") and window_reason(w, feeds, bound, cfg,
                                                     embargo=False) is None]
    return live_candidates_from_pool({"windows": keep}, meta, picks)


# ── lane B's own live rules (owner 2026-12-28 "lane B: more live target windows") ──

def live_rules_record(arch_cfg, lane_d_cfg) -> dict:
    """Lane B's live window rules in force, as the plain record the eval host
    applies and every verdict row carries: the short band's horizon per
    frequency class (``live_short_horizons``) and the over-lag limit
    (``live_max_mirror_lag_hours``)."""
    from .config import DEFAULT_LIVE_SHORT_HORIZONS, LIVE_RULES_SCHEMA

    short = getattr(arch_cfg, "live_short_horizons", DEFAULT_LIVE_SHORT_HORIZONS)
    lag = getattr(arch_cfg, "live_max_mirror_lag_hours", None)
    if lag is None:
        lag = float(lane_d_cfg.max_mirror_lag_hours)
    return {"schema": LIVE_RULES_SCHEMA,
            "short_horizons": {str(k): int(short[k]) for k in sorted(short)},
            "max_mirror_lag_hours": float(lag)}


def live_rules_needed(rec: Mapping, lane_d_cfg) -> bool:
    """Whether ``rec`` differs from lane D's own rules (no short-band
    override, lane D's lag limit); only then is it sent to the eval host, so
    the lane D rules need no eval-host update."""
    return bool(rec.get("short_horizons")) or \
        float(rec["max_mirror_lag_hours"]) != float(lane_d_cfg.max_mirror_lag_hours)


def parse_live_rules(rec) -> tuple[dict, float]:
    """``(short_horizons, max_mirror_lag_hours)`` of a :func:`live_rules_record`
    (eval-host side); ``ValueError`` on anything else (fail closed)."""
    from .config import LIVE_RULES_SCHEMA, live_short_horizon_problems

    if not isinstance(rec, Mapping) or rec.get("schema") != LIVE_RULES_SCHEMA \
            or set(rec) != {"schema", "short_horizons", "max_mirror_lag_hours"}:
        raise ValueError(f"live_rules is not a {LIVE_RULES_SCHEMA} record")
    short = rec["short_horizons"]
    problems = live_short_horizon_problems(short)
    lag = rec["max_mirror_lag_hours"]
    if isinstance(lag, bool) or not isinstance(lag, (int, float)) or not math.isfinite(lag) \
            or lag <= 0:
        problems.append("live_rules.max_mirror_lag_hours must be a finite number > 0")
    if problems:
        raise ValueError("; ".join(problems))
    return {str(k): int(v) for k, v in short.items()}, float(lag)


def _shortened(w: dict, h: int, history_length: int) -> dict:
    """The newest ``h`` points of a short-band window as their own window:
    exactly the window lane D's band rule cuts at horizon ``h``
    (``band_slots``' newest slot, history every point before the cut, at most
    ``history_length``), its clocks the tail of the window's clocks."""
    from ..validator.lane_d import window_id

    k = int(w["h"]) - int(h)
    hist = np.concatenate([np.asarray(w["history"]), np.asarray(w["target"])[..., :k]],
                          axis=-1)[..., -int(history_length):]
    t_ts, t_seen = w["target_ts"][k:], w["first_seen_ts"][k:]
    return {**w, "window_id": window_id(str(w["series_id"]), t_ts, int(h)), "h": int(h),
            "target_ts": t_ts, "first_seen_ts": t_seen, "end_ts": int(t_ts[-1]),
            "history": hist, "target": np.asarray(w["target"])[..., k:]}


def shorten_short_band(windows, short_horizons: Mapping, *, history_length: int) -> list[dict]:
    """Owner 2026-12-28 (lane B only): every SHORT-band window whose frequency
    class has a ``short_horizons`` entry below its band horizon is replaced by
    its newest ``short_horizons[class]`` points (:func:`_shortened`). Other
    bands, other classes and the fixed-horizon rule (no ``band``) are left as
    they are: the override only ever shortens."""
    from ..shared.lane_d_horizons import cell_class

    out = []
    for w in windows:
        h = short_horizons.get(cell_class(w.get("freq"))) if w.get("band") == "short" else None
        if h is not None and w.get("h") is not None and int(h) < int(w["h"]):
            w = _shortened(w, int(h), history_length)
        out.append(w)
    return out


def series_key(w: Mapping) -> str:
    """The series identity one job may draw at most once: ``pool_series_id``
    (pool metadata), else the ``series_id`` without its ``~<feed>.c<k>``
    channel suffix, else the window id (public windows without a series)."""
    psid = w.get("pool_series_id")
    if psid:
        return f"p:{psid}"
    sid = w.get("series_id")
    if sid:
        return f"p:{str(sid).split('~', 1)[0]}"
    return f"w:{w['window_id']}"


def audit_indices(n: int, *, seed: int, fraction: float) -> list[int]:
    """The hidden singleton re-run subset of a job's ``n`` windows (box
    chosen, seeded, at least one), sorted."""
    if n <= 0:
        return []
    k = min(n, max(1, int(math.ceil(float(fraction) * n))))
    return sorted(int(i) for i in np.random.default_rng(seed).choice(n, size=k, replace=False))


def draw(cands: Sequence[Mapping], n: int, *, seed: int,
         per_source_cap: float = 0.10, taken: set | None = None) -> list[Mapping]:
    """``n`` windows (or fewer) from ``cands``: id-sorted, shuffled by
    ``seed``, at most ``max(1, floor(per_source_cap * n))`` per source and at
    most ONE per series (:func:`series_key`). ``taken`` (series keys already
    drawn for this job, e.g. by the other half) is honoured and updated."""
    taken = set() if taken is None else taken
    if n <= 0 or not cands:
        return []
    ordered = sorted(cands, key=lambda c: str(c["window_id"]))
    ids = [str(c["window_id"]) for c in ordered]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate window ids among the candidates")
    perm = np.random.default_rng(seed).permutation(len(ordered))
    cap = max(1, int(per_source_cap * n))
    per: dict[str, int] = {}
    out = []
    for i in perm:
        c = ordered[int(i)]
        src = str(c.get("source") or "")
        if per.get(src, 0) >= cap:
            continue
        sk = series_key(c)
        if sk in taken:
            continue
        taken.add(sk)
        per[src] = per.get(src, 0) + 1
        out.append(c)
        if len(out) >= n:
            break
    return out


META_FIELDS = ("domain", "column", "feed", "freq", "pool_series_id")


def series_meta(pool_dir) -> dict[str, dict]:
    """``{series_id: {domain, column, feed, freq, pool_series_id}}`` from a
    ``pool_d/1`` snapshot's ``metadata.json`` (names only, no values): the
    series identity of :func:`series_key` and the leak-safe text fields of
    the side channel. ``load_pool`` (lane D's loader) is left untouched. A
    live panel id (``[lane_d] live_multichannel``) maps to its panel's
    fields, its ``column`` the channels' columns in channel order."""
    import json
    from pathlib import Path

    from ..shared.lane_d_panels import panel_candidates

    meta = json.loads((Path(pool_dir) / "metadata.json").read_text(encoding="utf-8"))
    out = {str(s["series_id"]): {k: s.get(k) for k in META_FIELDS if s.get(k) is not None}
           for s in meta.get("series", []) if s.get("series_id")}
    # Owner 2026-12-12 ([lane_d] live_multichannel): a live panel loaded as
    # one (C, L) window has the panel's series id; it keeps its
    # pool_series_id (one draw per series) and names its channels' columns.
    for gid, members in panel_candidates(meta.get("series", [])):
        rec = {k: members[0].get(k) for k in META_FIELDS
               if k != "column" and members[0].get(k) is not None}
        cols = [str(m["column"]) for m in members if m.get("column") is not None]
        if cols:
            rec["column"] = ", ".join(cols)
        out[gid] = rec
    return out


def _dead_target_channels_out(w: dict) -> dict:
    """Lane D's public rule (``lane_d_public.build_window``) on a pool
    window: a channel of a ``(C, L)`` window whose target has NO finite
    point cannot be scored, so its history is blanked and it leaves with the
    empty channels at the pick (unless every channel is dead: then the
    window has no target and the scorer drops it). The arrays are copied
    (band windows are views of one per-series array)."""
    from ..eval.lane_d_channels import is_multichannel

    if not is_multichannel(w["history"]) or np.ndim(w["target"]) != 2:
        return w
    t = np.asarray(w["target"], dtype=np.float64)
    dead = ~np.isfinite(t).any(axis=1)
    if not dead.any() or dead.all() or t.shape[0] != np.shape(w["history"])[0]:
        return w
    h = np.array(w["history"], dtype=np.float64, copy=True)
    h[dead] = np.nan
    return {**w, "history": h}


def load_live_pool(pool_dir, lane_d_cfg, *, block_hash: str | None,
                   max_channels: int, short_horizons: Mapping | None = None
                   ) -> tuple[dict, dict]:
    """One ``pool_d/1`` snapshot loaded exactly as lane D judges it:
    ``load_pool_for`` (the ``[lane_d]`` band rule: every window its own
    ``h`` / ``band``; bands off = the fixed horizon) and lane D's channel
    pick (``_pick_channels`` at the boundary ``block_hash`` and ``[generator]
    max_channels``), after a dead-target channel was moved to the empty ones
    (:func:`_dead_target_channels_out`). Returns ``(pool, picks)``; feed it
    to :func:`eligible_live` (lane B's own bound and draw are unchanged).

    ``short_horizons`` (owner 2026-12-28, ``[lane_b_arch]
    live_short_horizons``; ``None`` / empty = lane D's bands, byte for byte):
    lane B's shorter short-band targets (:func:`shorten_short_band`), cut
    before the dead-channel move and the channel pick."""
    from ..validator.lane_d import _pick_channels, load_pool_for

    pool = load_pool_for(pool_dir, lane_d_cfg)
    if short_horizons:
        import json
        from pathlib import Path

        meta = json.loads((Path(pool_dir) / "metadata.json").read_text(encoding="utf-8"))
        pool["windows"] = shorten_short_band(
            pool["windows"], short_horizons,
            history_length=int(meta.get("history_length") or 16384))
    pool["windows"] = [_dead_target_channels_out(w) for w in pool["windows"]]
    picks = _pick_channels([pool], block_hash, int(max_channels))
    return pool, picks


def live_candidates_from_pool(pool: Mapping, meta: Mapping | None = None,
                              picks: Mapping | None = None) -> list[dict]:
    """Adapter: a loaded lane D ``pool_d/1`` snapshot (:func:`load_live_pool`)
    -> candidate records. Uses the pool's own per-point clocks; lane D's
    draw, eligibility and embargo are NOT consulted. ``meta``
    (:func:`series_meta`) adds the series identity and name fields; ``picks``
    (``{window_id: ChannelPick}``) each multichannel window's lane D
    ``channel_record``. A band window keeps its ``h`` and ``band``."""
    from ..eval.lane_d_channels import channel_record

    out = []
    meta = meta or {}
    picks = picks or {}
    for w in pool.get("windows", ()):
        # band windows carry numpy clocks (lane D's _band_windows): no `or ()`
        ts = [] if w.get("target_ts") is None else list(w["target_ts"])
        seen = [] if w.get("first_seen_ts") is None else list(w["first_seen_ts"])
        if not w.get("window_id") or not ts or not seen:
            continue
        sid = str(w.get("series_id") or "")
        m = dict(meta.get(sid) or {})
        out.append({"window_id": str(w["window_id"]), "source": str(w.get("source") or ""),
                    "series_id": sid, "pool_series_id": m.get("pool_series_id"),
                    "feed": str(w.get("feed") or m.get("feed") or ""),
                    "freq": str(w.get("freq") or m.get("freq") or ""),
                    "domain": m.get("domain"), "column": m.get("column"),
                    "history": w["history"], "target": w["target"],
                    **({"h": int(w["h"])} if w.get("h") is not None else {}),
                    **({"band": str(w["band"])} if w.get("band") else {}),
                    "channels": (channel_record(picks[w["window_id"]])
                                 if w["window_id"] in picks else None),
                    "seasonal_period": int(w.get("seasonal_period") or 1),
                    "min_target_ts": min(int(t) for t in ts),
                    "min_first_seen_ts": min(int(t) for t in seen)})
    return out


def lane_d_public_draw(lane_d_cfg, boundary, public_indexes: Mapping, block_hash: str, *,
                       total: int) -> tuple[list[dict], dict | None, dict[str, int] | None]:
    """Owner 2027-01-02: lane B's draw from lane D's public indexes, selected
    EXACTLY as lane D's public half selects (``lane_d.py`` ``_public_half``,
    ``lane_d_inputs.py`` ``_public``): the configured indexes are first cut to
    the sources lane D has in force at ``boundary``
    (:func:`~cascade.eval.lane_d_public_extra.public_plan`: the base sources,
    plus the ``[lane_d] public_extra_sources`` only from
    ``public_extra_from_block``), then drawn at ``block_hash``. An extra
    source's index in the shared inputs file is ignored until lane D
    activates it, and once active it carries lane D's fixed keep quotas
    (per-source and small-source caps) for a keep total of ``total``.

    ``(draws, series, fixed)``: ``fixed`` is ``None`` when no extra source is
    in force (the keep rule as before, byte for byte). ``boundary`` ``None``
    = no extra source is ever in force. ``ValueError`` when an in-force
    source has no index (lane D refuses the same settlement)."""
    from ..eval.lane_d_public_extra import public_plan
    from ..validator.lane_d import public_draws
    from ..validator.lane_d_public import draw_series

    idx, fixed = public_plan(lane_d_cfg, None if boundary is None else int(boundary),
                             {str(k): v for k, v in public_indexes.items()}, total=int(total))
    draws = public_draws(lane_d_cfg, idx, str(block_hash))
    return draws, draw_series(draws), (dict(fixed) if fixed else None)


def public_candidates(public_indexes: Mapping, *, block_hash: str, lane_d_cfg,
                      max_channels: int, n_keep: int, data_root=None, reader=None,
                      workers: int = 1, suites: Sequence[str] = (),
                      bench_root=None, boundary: int | None = None) -> list[dict]:
    """Adapter (the ``JobContext.public`` wiring point; owner 2026-12-11):
    lane B's public candidates drawn exactly as lane D's public half --
    ``lane_d.public_draws`` (every pinned source, GiftEvalPretrain + RMISC,
    seeded by the settlement ``block_hash``, cell-balanced, the ``[lane_d]``
    bands), each draw read by ``read_public_windows`` (lane D's data rules
    and channel pick at ``max_channels``), then cut to ``n_keep`` (lane B's
    ``public_windows``) by lane D's own deterministic keep rank
    (``keep_public``, sources by their number of series). Each record gets
    its ``h`` / ``band`` from the draw and a ``pool_series_id`` of
    ``<source>:<series_id>`` (the job's one-window-per-series key).

    With ``suites`` (``[lane_b_arch] public_suites``, owner 2026-12-23) the
    candidates are the benchmark suites' rotating draw instead
    (:func:`.bench_public.public_windows_from_suites` at ``bench_root``):
    the same record fields, the same window rule, other series.

    The sources are lane D's in force at ``boundary``
    (:func:`lane_d_public_draw`; ``None`` = the base sources only), with
    lane D's fixed keep quotas for an active extra source.

    Reads series data (pyarrow / the public mirror: ``data_root`` or
    ``reader``): the eval host or builder, never the box."""
    from ..validator.lane_d_public import keep_public, read_public_windows

    if int(n_keep) <= 0:
        return []
    if suites:
        from .bench_public import DEFAULT_BENCH_ROOT, public_windows_from_suites

        return public_windows_from_suites(bench_root or DEFAULT_BENCH_ROOT, list(suites),
                                          block_hash=str(block_hash), lane_d_cfg=lane_d_cfg,
                                          max_channels=int(max_channels),
                                          n_keep=int(n_keep))[0]
    draws, series, fixed = lane_d_public_draw(lane_d_cfg, boundary, public_indexes,
                                              str(block_hash), total=int(n_keep))
    if series is None:
        raise ValueError("a public draw carries no series count")
    meta = {w["window_id"]: w for d in draws for w in d["windows"]}
    got: list[dict] = []
    for d in draws:
        ws, _dropped = read_public_windows(d, index_dir=public_indexes[d["source"]],
                                           data_root=data_root, reader=reader,
                                           block_hash=str(block_hash),
                                           max_channels=int(max_channels), workers=workers)
        got += ws
    kept, _ = keep_public(got, boundary_block_hash=str(block_hash), series=series,
                          total=int(n_keep), fixed=fixed)
    out = []
    for w in kept:
        m = meta[w["window_id"]]
        out.append({**w, "h": int(m["h"]),
                    **({"band": str(m["band"])} if m.get("band") else {}),
                    "pool_series_id": f"{w['source']}:{w['series_id']}"})
    return out


def opaque_ids(windows: Sequence[Mapping], seed: int) -> list[str]:
    """Per-job ids sent to the pod instead of the pool's window ids (the pod
    never learns which series it forecasts)."""
    return [hashlib.sha256(f"{seed}|{w['window_id']}".encode()).hexdigest()[:24]
            for w in windows]


def window_ids_sha256(windows: Sequence[Mapping]) -> str:
    """sha256 over the drawn window ids in draw order (REVIEW 2026-12-09
    lesson 5: replayable provenance; pinned at plan time, re-checked at run
    time, recorded on the row)."""
    h = hashlib.sha256()
    for w in windows:
        h.update(str(w["window_id"]).encode())
        h.update(b"\n")
    return h.hexdigest()
