"""Lane B v2 Track A: cut a settlement's judge windows ON the lane D eval host.

The box never loads a ``pool_d`` snapshot or reads the public mirror
(W-OFFBOX: a 7 GB box, the validator scores on its CPU). The lane D eval host
already holds the pinned snapshots (``eval_pool_root``) and reads the public
mirror for lane D's public half, so the dispatcher
(:mod:`cascade.laneb_arch.dispatch`) asks it for lane B's windows:

* **live, per job**: the candidates of the snapshot that pass lane B's OWN
  forward bound (:func:`.windows.eligible_live`, the full lane D window rule
  at ``max(T_E, T_K) + margin``), then lane B's own draw
  (:func:`.service.live_draw`). The reply carries EVERY eligible candidate as
  a stub (the draw keys only: ``window_id``, ``source``, ``series_id``,
  ``pool_series_id``) and the drawn ones in full (histories + targets), so the
  box re-draws exactly the same windows from the same list
  (:func:`.service.run_job` re-derives the draw and checks its plan-time
  pins) without ever holding the pool.
* **plan, then fetch per job** (2026-12-28, box memory): with ``"stubs_only":
  true`` the reply carries the stubs and ``drawn_n`` only (no drawn arrays)
  and echoes ``stubs_only``. The box plans from the stubs (floors, the draw),
  then fetches ONE job's drawn windows right before that job runs (the same
  request with ``"jobs": [that job]`` and ``"public": null``) and drops them
  after scoring, so its memory is one job's windows, not every waiting
  entry's (~46 KB a window, up to ``live_windows`` 2000 a job). A host
  without this code ignores the key and sends every drawn window as before;
  the box then drops them after planning and still fetches per job.
* **public**: with ``[lane_b_arch] public_suites`` (owner 2026-12-23) the
  benchmark suites' rotating draw at the boundary block hash, read from this
  host's pinned copy under ``public_bench_root`` (:mod:`.bench_public`; the
  reply names the suites' revisions in ``public_revisions``); otherwise lane
  D's public draw (the box sends ``public_draws`` built from its own indexes
  and the boundary block hash, as lane D's ``public`` request does) read
  from this host's mirror, cut to lane B's ``public_windows`` by lane D's
  keep rank (:func:`.windows.public_candidates`'s rule). With ``[lane_b_arch]
  public_source = "lane_d_cut"`` (owner 2026-12-29 ~07:45) the box sends the
  same lane D draw with ``n_keep`` = lane D's own keep total
  (:data:`~cascade.validator.lane_d_public.PUBLIC_KEEP_TOTAL`), so this branch
  serves EXACTLY the windows lane D keeps and scores at that block hash, with
  their whole histories (no new request key: a host one release behind
  answers it the same). The box reads them lazily (:class:`LazyRecord`).

Request (JSON on stdin)::

    {"schema": REQUEST_SCHEMA, "snapshot": "pool_d-...", "pool_sha256": "...",
     "lane_d": <lane_d_config_record>, "max_channels": int,
     "block_hash": "0x...", "live_windows": int,
     "jobs": [{"key", "settlement", "entry_digest", "king_digest", "t_entry",
               "t_king" (int|null), "forward_margin_hours", "per_source_cap"}],
     "stubs_only": bool (optional; true = no drawn arrays, see above),
     "public": null | {"draws": [...], "series": {...}, "n_keep": int,
                       "fixed": {source: int} (optional; below)}
               | {"suites": ["boom", "fev", "gift", "time"], "root": "/data/bench",
                  "n_keep": int, "aug_n_keep": int (optional)},
     "dis_public": {...} (optional; below)}

With ``dis_public`` (the disguised public half on; owner 2026-12-29: the
parents come ONLY from lane D's public eval, GIFT-Eval pretrain + rmisc)::

    "dis_public": {"draws": [...], "series": {...}, "n_keep": int,
                   "max_history": int}

the box sends lane D's own public draw at the boundary block hash (built
from its lane D public indexes, as lane D's ``public`` request is) and this
host cuts it from its mirror to lane D's kept set (lane D's keep rule,
:func:`cascade.eval.lane_d_forecasts._cut_public_windows`), each history cut
to its newest ``max_history`` points (box memory); the reply carries them as
``dis_public``. A host without this code ignores the key; the box then has
no disguised parents (enforce: ``disguise_short``, ours).

With ``fixed`` on ``public`` or ``dis_public`` (owner 2027-01-02: lane D's
extra historical public sources in force at the boundary, selected on the box
by lane D's own ``public_plan``; absent otherwise) the draw is cut with lane
D's fixed keep quotas for those sources, and the reply echoes them
(``public_fixed`` / ``dis_fixed``); a host without this code ignores the key,
and the box then refuses the reply.

With ``live_rules`` (owner 2026-12-28, a ``laneb-live-rules/1`` record:
``{"schema", "short_horizons": {frequency class: h}, "max_mirror_lag_hours"}``)
the live candidates are cut by lane B's own rules (:func:`.windows.
shorten_short_band`, :func:`.windows.eligible_live`'s lag limit) and the reply
echoes the record it applied (``live_rules``); a host without this code
ignores the key, and the box then refuses the reply.

With ``aug_n_keep`` (augmentation guard on, owner 2026-12-27) the reply also
carries ``aug_public``: that many candidates from the configured suites the
settlement did NOT draw (:func:`.bench_public.aug_windows_from_suites`), the
guard's parents, plus their ``aug_revisions``. A host without this code
ignores the key; the box then finds no ``aug_public`` and falls back to the
public candidates the half did not take.

Reply: one JSON line on stdout (``REPLY_SCHEMA``: the records without their
arrays, each array named by its key in the npz) and the arrays in the npz at
``--out`` (``allow_pickle=False`` on both ends).

Run as ``python -P -m cascade.laneb_arch.host_windows --pool-root R --out F``
(the box wraps it in the eval host's lock and timeout, like every lane D
request).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

REQUEST_SCHEMA = "laneb-arch-host-windows-request/1"
REPLY_SCHEMA = "laneb-arch-host-windows-reply/1"
STUB_KEYS = ("window_id", "source", "series_id", "pool_series_id")


def _jsonable(v):
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, Mapping):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return v


def split_record(rec: Mapping, tag: str, arrays: dict) -> dict:
    """``rec`` without its arrays (each moved into ``arrays`` under
    ``<tag>.<field>`` and named in ``_arrays``)."""
    out, names = {}, {}
    for k, v in rec.items():
        if isinstance(v, np.ndarray):
            name = f"{tag}.{k}"
            arrays[name] = np.asarray(v)
            names[k] = name
        else:
            out[k] = _jsonable(v)
    out["_arrays"] = names
    return out


def join_record(rec: Mapping, arrays: Mapping) -> dict:
    """The inverse of :func:`split_record`."""
    out = {k: v for k, v in rec.items() if k != "_arrays"}
    for k, name in (rec.get("_arrays") or {}).items():
        out[k] = np.asarray(arrays[name])
    return out


class NpzStore:
    """A reply npz opened lazily (:meth:`.dispatch.HostWindows._fetch_npz`),
    shared by the windows of one boundary: every read is a fresh array from
    the file, under a lock (a boundary's parallel jobs read it together)."""

    def __init__(self, arrays) -> None:
        import threading

        self._z = arrays
        self._lock = threading.Lock()

    def read(self, name: str) -> np.ndarray:
        with self._lock:
            return np.asarray(self._z[name])


class LazyRecord(Mapping):
    """One reply window whose arrays stay in the reply's npz until a field is
    read (owner 2026-12-29, ``public_source = "lane_d_cut"``: ~5,000 lane D
    public windows with whole histories, up to 131,072 points, never all in
    box memory at once). Reading ``history`` / ``target`` returns a fresh
    array each time (nothing is cached on the record); iterating the keys or
    reading a scalar field touches no array. ``{**rec}`` / ``dict(rec)``
    materialise ONE window, as :func:`join_record` would."""

    __slots__ = ("_meta", "_names", "_store")

    def __init__(self, rec: Mapping, store: NpzStore) -> None:
        self._meta = {k: v for k, v in rec.items() if k != "_arrays"}
        self._names = dict(rec.get("_arrays") or {})
        self._store = store

    def __getitem__(self, k):
        if k in self._names:
            return self._store.read(self._names[k])
        return self._meta[k]

    def __iter__(self):
        yield from self._meta
        yield from (k for k in self._names if k not in self._meta)

    def __len__(self) -> int:
        return len(set(self._meta) | set(self._names))

    def __repr__(self) -> str:
        return f"LazyRecord({self._meta.get('window_id')!r}, arrays={sorted(self._names)})"


class HistoryCut(Mapping):
    """``w`` with its history cut to the newest ``n`` points, read only when
    the history is (a copy of the cut, so the whole history is freed at
    once): :func:`cut_history` without reading ``w`` up front, the same cut
    the eval host makes for ``dis_public`` (:func:`dis_parents`)."""

    __slots__ = ("_w", "_n")

    def __init__(self, w: Mapping, n: int) -> None:
        self._w, self._n = w, int(n)

    def __getitem__(self, k):
        if k == "history":
            hist = np.asarray(self._w["history"])
            return np.array(hist[..., -self._n:]) if hist.shape[-1] > self._n else hist
        return self._w[k]

    def __iter__(self):
        return iter(self._w)

    def __len__(self) -> int:
        return len(self._w)


def lazy_records(recs: Sequence[Mapping], arrays) -> list[LazyRecord]:
    """:func:`join_record` of every record, its arrays left in ``arrays``
    (one shared :class:`NpzStore`) until read."""
    store = NpzStore(arrays)
    return [LazyRecord(r, store) for r in recs]


def stub(rec: Mapping) -> dict:
    return {k: rec.get(k) for k in STUB_KEYS}


def cut_jobs(pool: Mapping, picks: Mapping, meta: Mapping, jobs: Sequence[Mapping], *,
             lane_d_cfg, live_windows: int, block_hash: str, arrays: dict,
             max_mirror_lag_hours: float | None = None, stubs_only: bool = False) -> dict:
    """``{key: {"stubs": [...], "drawn": [...], "drawn_n": int}}`` for every
    job (``max_mirror_lag_hours``: lane B's over-lag limit, ``None`` = lane
    D's; ``stubs_only``: the plan request, ``drawn`` is empty and no array is
    written)."""
    from types import SimpleNamespace

    from .config import Timing
    from .service import live_draw
    from .windows import eligible_live

    out = {}
    for j, job in enumerate(jobs):
        cands = eligible_live(pool, t_entry=int(job["t_entry"]),
                              t_king=None if job.get("t_king") is None else int(job["t_king"]),
                              forward_margin_hours=float(job["forward_margin_hours"]),
                              lane_d_cfg=lane_d_cfg, meta=meta, picks=picks,
                              max_mirror_lag_hours=max_mirror_lag_hours)
        tm = Timing(float(job["forward_margin_hours"]), 0.0, float(job["per_source_cap"]),
                    "host")
        drawn = live_draw(cands, SimpleNamespace(live_windows=int(live_windows)),
                          settlement=int(job["settlement"]), block_hash=str(block_hash),
                          entry_digest=str(job["entry_digest"]),
                          king_digest=str(job["king_digest"]), timing=tm)
        out[str(job["key"])] = {
            "stubs": [stub(c) for c in cands], "drawn_n": len(drawn),
            "drawn": [] if stubs_only else [split_record(w, f"j{j}.{i}", arrays)
                                            for i, w in enumerate(drawn)]}
    return out


def annotate_public(windows: Sequence[Mapping], draws: Sequence[Mapping]) -> list[dict]:
    """Each kept public window with its draw's ``h`` / ``band`` and the
    ``<source>:<series_id>`` series key (:func:`.windows.public_candidates`)."""
    meta = {w["window_id"]: w for d in draws for w in d["windows"]}
    out = []
    for w in windows:
        m = meta[w["window_id"]]
        out.append({**w, "h": int(m["h"]),
                    **({"band": str(m["band"])} if m.get("band") else {}),
                    "pool_series_id": f"{w['source']}:{w['series_id']}"})
    return out


def cut_history(w: Mapping, n: int) -> dict:
    """``w`` with its history cut to the newest ``n`` points (every channel)."""
    hist = np.asarray(w["history"])
    return {**w, "history": hist[..., -int(n):] if hist.shape[-1] > int(n) else hist}


def _displacement() -> str:
    from ..validator.lane_d_public import KEEP_DISPLACEMENT

    return KEEP_DISPLACEMENT


def _keep_rule(req: Mapping, total_key: str) -> dict:
    """Lane D's keep rule for a lane D public draw the box sent: ``series``,
    the keep total, and (owner 2027-01-02) lane D's fixed keep quotas for an
    extra source in force (``"fixed"``; absent = the rule as before, byte for
    byte). :func:`cascade.eval.lane_d_forecasts._cut_public_windows` applies
    them as lane D's eval host does."""
    keep = {"series": req["series"], "total": int(req[total_key])}
    if req.get("fixed"):
        keep["fixed"] = {str(k): int(v) for k, v in dict(req["fixed"]).items()}
    return keep


def dis_parents(dis: Mapping, *, public_root, mirror, block_hash: str,
                max_channels: int) -> list[dict]:
    """The disguised copies' parents (owner 2026-12-29): lane D's kept public
    windows of ``dis["draws"]`` (lane D's public eval: GIFT-Eval pretrain +
    rmisc), read from this host's mirror and cut to lane D's kept set, each
    annotated as lane B's public windows are and its history cut to
    ``dis["max_history"]`` points."""
    from ..eval.lane_d_forecasts import _cut_public_windows

    draws = list(dis["draws"])
    ws, _drops = _cut_public_windows(
        draws, public_root=public_root, block_hash=str(block_hash),
        max_channels=int(max_channels), mirror=mirror,
        keep=_keep_rule(dis, "n_keep"))
    n = int(dis["max_history"])
    return [cut_history(w, n) for w in annotate_public(ws, draws)]


def serve(raw: bytes, *, pool_root: Path, out: Path, mirror=None, public_root=None) -> dict:
    from ..validator.lane_d import lane_d_config_from_record
    from .windows import load_live_pool, parse_live_rules, series_meta

    req = json.loads(raw.decode("utf-8"))
    if not isinstance(req, dict) or req.get("schema") != REQUEST_SCHEMA:
        raise ValueError(f"not a {REQUEST_SCHEMA} request")
    snap = str(req["snapshot"])
    if "/" in snap or not snap.startswith("pool_d-"):
        raise ValueError(f"bad snapshot name {snap!r}")
    lane_d_cfg = lane_d_config_from_record(req["lane_d"])
    # owner 2026-12-28: lane B's own live rules (shorter short band, looser
    # over-lag limit); absent = lane D's rules. Echoed in the reply, so the box
    # refuses a host that ignored them.
    rules = req.get("live_rules")
    short, lag = parse_live_rules(rules) if rules is not None else ({}, None)
    pool_dir = Path(pool_root) / snap
    pool, picks = load_live_pool(pool_dir, lane_d_cfg, block_hash=str(req["block_hash"]),
                                 max_channels=int(req["max_channels"]), short_horizons=short)
    if str(pool.get("sha256")) != str(req["pool_sha256"]):
        raise ValueError(f"{snap}: sha256 {pool.get('sha256')} is not the pinned "
                         f"{req['pool_sha256']}")
    # 2026-12-28 (box memory): the plan request wants the stubs only; each
    # job's drawn windows are fetched on their own right before it runs
    stubs_only = req.get("stubs_only") is True
    arrays: dict = {}
    jobs = cut_jobs(pool, picks, series_meta(pool_dir), req.get("jobs") or [],
                    lane_d_cfg=lane_d_cfg, live_windows=int(req["live_windows"]),
                    block_hash=str(req["block_hash"]), arrays=arrays,
                    max_mirror_lag_hours=lag, stubs_only=stubs_only)
    public = []
    revisions = None
    aug_public = None
    aug_revisions = None
    dis_public = None
    confirm_public = None
    dis = req.get("dis_public")
    if dis:
        dis_public = [split_record(w, f"d.{i}", arrays)
                      for i, w in enumerate(dis_parents(dis, public_root=public_root,
                                                        mirror=mirror,
                                                        block_hash=str(req["block_hash"]),
                                                        max_channels=int(req["max_channels"])))]
    pub = req.get("public")
    if pub and pub.get("suites"):
        # owner 2026-12-23: the benchmark suites (bench_public), read from
        # this host's pinned copy under the request's root
        from .bench_public import public_windows_from_suites

        ws, revisions = public_windows_from_suites(
            Path(str(pub["root"])), list(pub["suites"]), block_hash=str(req["block_hash"]),
            lane_d_cfg=lane_d_cfg, max_channels=int(req["max_channels"]),
            n_keep=int(pub["n_keep"]))
        public = [split_record(w, f"p.{i}", arrays) for i, w in enumerate(ws)]
        if int(pub.get("aug_n_keep") or 0) > 0:
            # owner 2026-12-27: the augmentation guard's parents, from the
            # configured suites this settlement did NOT draw (the public
            # half takes the whole drawn suite)
            from .bench_public import aug_windows_from_suites

            aws, aug_revisions = aug_windows_from_suites(
                Path(str(pub["root"])), list(pub["suites"]),
                block_hash=str(req["block_hash"]), lane_d_cfg=lane_d_cfg,
                max_channels=int(req["max_channels"]), n_keep=int(pub["aug_n_keep"]))
            aug_public = [split_record(w, f"a.{i}", arrays) for i, w in enumerate(aws)]
    elif pub:
        from ..eval.lane_d_forecasts import _cut_public_windows

        draws = list(pub["draws"])
        spare_n = pub.get("confirm_spare")
        keep = _keep_rule(pub, "n_keep")
        if spare_n is None:
            ws, _drops = _cut_public_windows(
                draws, public_root=public_root, block_hash=str(req["block_hash"]),
                max_channels=int(req["max_channels"]), mirror=mirror, keep=keep)
        else:
            # owner 2027-01-01 (#1175 follow-up): the same read, the same kept
            # cut, plus the confirmation's spare parents from it
            ws, confirm_public = _kept_and_spare(draws, keep, int(spare_n), arrays,
                                                 public_root=public_root, mirror=mirror,
                                                 block_hash=str(req["block_hash"]),
                                                 max_channels=int(req["max_channels"]))
        public = [split_record(w, f"p.{i}", arrays)
                  for i, w in enumerate(annotate_public(ws, draws))]
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part.npz")
    np.savez(tmp, **arrays)
    tmp.replace(out)
    reply = {"schema": REPLY_SCHEMA, "ok": True, "pool_sha256": str(pool.get("sha256")),
             "jobs": jobs, "public": public, "arrays": len(arrays)}
    if stubs_only:
        reply["stubs_only"] = True
    if rules is not None:
        reply["live_rules"] = {"schema": rules["schema"], "short_horizons": short,
                               "max_mirror_lag_hours": lag}
    if revisions is not None:
        reply["public_revisions"] = dict(revisions)
    if aug_public is not None:
        reply["aug_public"] = aug_public
        reply["aug_revisions"] = dict(aug_revisions or {})
    if dis_public is not None:
        reply["dis_public"] = dis_public
    # owner 2027-01-02: the fixed keep quotas applied (the box refuses a host
    # that ignored them); absent when none were asked, the reply as before
    # and (owner 2027-01-02) the displacement rule this host's keep applies
    if dis and dis.get("fixed"):
        reply["dis_fixed"] = _keep_rule(dis, "n_keep")["fixed"]
        reply["dis_displacement"] = _displacement()
    if pub and not pub.get("suites") and pub.get("fixed"):
        reply["public_fixed"] = _keep_rule(pub, "n_keep")["fixed"]
        reply["public_displacement"] = _displacement()
    if confirm_public is not None:
        reply["confirm_public"] = confirm_public
    return reply


def _kept_and_spare(draws: Sequence[Mapping], keep: Mapping, n: int, arrays: dict, *,
                    public_root, mirror, block_hash: str, max_channels: int
                    ) -> tuple[list[dict], list[dict]]:
    """Owner 2027-01-01 (#1175 follow-up, ``public["confirm_spare"] = n``):
    the kept cut (exactly what the plain branch serves: every drawn window
    read once, the data rules, lane D's keep rule) and, from the SAME read,
    the confirmation's spare parents (:func:`cascade.shared.crown_integrity.
    spare_ids`: drawn windows the keep rule left out, none of a kept series,
    one per series, ``sha256(block hash | confirm tag | window id)`` rank,
    the first ``n``; the data-rule drops among them left out), annotated
    and cut to :data:`~.disguise.PARENT_MAX_HISTORY` points. A host without
    this code ignores the key (the box: no confirmation parents)."""
    from ..eval.lane_d_forecasts import _cut_public_windows
    from ..shared.crown_integrity import spare_ids
    from ..validator.lane_d_public import keep_public
    from .disguise import PARENT_MAX_HISTORY

    alive, _drops = _cut_public_windows(draws, public_root=public_root, block_hash=block_hash,
                                        max_channels=max_channels, mirror=mirror, keep=None)
    kept, _gone = keep_public(alive, boundary_block_hash=block_hash, series=keep["series"],
                              total=int(keep["total"]), fixed=keep.get("fixed"))
    ids = set(spare_ids([w for d in draws for w in d["windows"]],
                        [w["window_id"] for w in kept], block_hash=block_hash, n=int(n)))
    spare = [w for w in alive if w["window_id"] in ids]
    return kept, [split_record(cut_history(w, PARENT_MAX_HISTORY), f"c.{i}", arrays)
                  for i, w in enumerate(annotate_public(spare, draws))]


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="laneb-arch-host-windows")
    p.add_argument("--pool-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--public-root", type=Path, default=None)
    p.add_argument("--public-cache-dir", default=None)
    p.add_argument("--public-cache-budget-bytes", type=int, default=None)
    p.add_argument("--mirror-config", default=None)
    args = p.parse_args(argv)
    raw = sys.stdin.buffer.read()
    try:
        doc = json.loads(raw.decode("utf-8")) or {}
        pub = doc.get("public")
        need_mirror = (bool(pub) and not (isinstance(pub, dict) and pub.get("suites"))) \
            or bool(doc.get("dis_public"))
        mirror = None
        if need_mirror and args.public_root is None:
            from ..eval.lane_d_forecasts import public_mirror

            mirror = public_mirror(mirror_config=args.mirror_config,
                                   cache_dir=args.public_cache_dir,
                                   budget_bytes=args.public_cache_budget_bytes)
        reply = serve(raw, pool_root=args.pool_root, out=args.out, mirror=mirror,
                      public_root=args.public_root)
    except Exception as e:  # noqa: BLE001 — one typed line; the box treats it as infra
        reply = {"schema": REPLY_SCHEMA, "ok": False,
                 "error": f"{type(e).__name__}: {e}"[:400]}
    sys.stdout.write(json.dumps(reply, sort_keys=True) + "\n")
    sys.stdout.flush()
    return 0 if reply.get("ok") else 3


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["REPLY_SCHEMA", "REQUEST_SCHEMA", "STUB_KEYS", "HistoryCut", "LazyRecord",
           "NpzStore", "annotate_public", "cut_history", "cut_jobs", "dis_parents",
           "join_record", "lazy_records", "main", "serve", "split_record", "stub"]
