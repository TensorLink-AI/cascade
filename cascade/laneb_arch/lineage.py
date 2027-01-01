"""Lane B Track A lineage rule: an entry built from ANOTHER miner's PRIVATE
(unpublished) entry is refused (owner 2026-12-26, "immediately add").

Incident (2026-12-26): the lane B king 3ef32578 (coldkey 5HgaNUYa, revealed
24 Dec 18:46 UTC) is a fine-tune of 6c976064 (coldkey 5G8kZE4S, revealed
24 Dec 10:32 UTC, never public): byte-identical ``config.json`` and
``model/__init__.py``, all seven MoE ``route_bias`` tensors bit-identical and
the weights 0.135 relative L2 apart, while the king is 1.86 from the public
69.02M reference. Nobody but the vault (and its submitter) ever held
6c976064's weights.

The rule, for a candidate entry ``E``:

* the PARENTS are the entries ``P`` revealed before ``E``, of a different
  coldkey (and hotkey), that were NOT public at ``E``'s reveal;
* PUBLIC at ``E``'s reveal = the pinned reference (or, without one, the lane D
  king the dispatcher judges against) plus every lane B king crowned at or
  before ``E``'s reveal block (a king is public from its crown block: the
  lane B state history's ``merge_block`` / the champions index's
  ``crown_block``);
* a lane B king VACATED as derived from private ``V`` (``crown.vacate_reason``
  ``derived_from_private``, the ledger's ``lineage:<king>`` record, owner
  2026-12-27) is NOT public: it is private to ``V`` (the entry it copied),
  so it is a candidate parent with ``V``'s identity and an entry derived from
  it is flagged as derived from ``V`` (``parent`` = ``V``, ``via`` = the
  vacated king) under the same rules below. Once ``V`` itself is public at
  ``E``'s reveal, so is the copy;
* ``d(A, B) = ||A - B|| / ||B||`` over every float tensor both hold under the
  same name and shape (``coverage`` = those elements / ``A``'s float
  elements; a pair below :data:`MIN_COVERAGE` is not comparable);
* ``E`` is FLAGGED as derived from ``P`` when ``d(E, P) <= max_rel_l2`` AND
  ``d(E, P) <= ratio x d(E, nearest public model)``. The ratio guard is what
  keeps honest entries safe: two independent fine-tunes of the public
  reference are close to each other AND to the reference, so the second is
  never flagged as derived from the first.
* Rule B (owner 2026-12-26, option B): a flagged ``E`` is REFUSED only when
  it also carries a PRIVATE design file of ``P``: its ``model/__init__.py``
  or ``config.json`` sha256 equals ``P``'s and differs from the same file of
  every model public at ``E``'s reveal (:data:`DESIGN_FILES`). 3ef32578 is
  6c976064's private code + config; a cluster of entries that share the
  reference's (public) config.json is flagged by distance only, so it is
  logged, never refused.

Verdicts (:attr:`Verdict.verdict`): ``refuse`` (rule B), ``shadow_private``
(flagged, no private design file), ``shadow_public_finetune`` (``d(E,
nearest public) <= max_rel_l2``: a fine-tune of the reference or a published
king; evidence only) or ``clear``. Bit-identical tensors / values are
evidence, never a trigger.

Modes (``lineage_mode`` in ``laneb_arch.toml``, main-only; default
``enforce``): ``off``; ``shadow`` (every verdict logged on a low-priority
thread, nothing refused); ``enforce`` (rule B refuses before any eval-host
call or pod rental: ledger status ``refused``, code :data:`CODE`,
:meth:`Verdict.record` on the job, and the intake closes it; every other
verdict is logged as in shadow). Logged = a ``laneb_arch_event
stage=lineage`` line and one line per entry in ``<work>/`` :data:`SHADOW_LOG`.
A refused job has no verdict row, so nothing reaches a fold, a receipt or the
frozen satellites' checker: the rule can only make the main validator
stricter. Each entry's pass has an overall time cap
(``lineage_entry_timeout_seconds``); a timeout or fault is logged and the
entry is judged as normal.

Box budget (7.9 GB, the validator runs beside it): pure numpy, every tensor
streamed from the safetensors header offsets in :data:`CHUNK_ELEMS` chunks
(never a whole weights file in memory). The dispatcher stops a pair as soon
as its distance provably exceeds ``max_rel_l2`` (``||P_common|| <= ||P||``)
and caches every pair by digest (weights are content-addressed), so each pair
is read at most once.

Operators (read only, nothing is fetched or written)::

    nice -n 19 python -P -m cascade.laneb_arch.lineage --digest <digest or prefix>
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from . import SLOT
from .artifact import (
    CONFIG_FILE,
    ENTRY_FILE,
    MODEL_DIR,
    WEIGHTS_FILE,
    ArtifactRefused,
    code_hash,
    safetensors_header,
)

log = logging.getLogger("cascade.laneb_arch.lineage")

CODE = "derived_from_private"
SCHEMA = "laneb-arch-lineage/1"
CACHE_FILE = "lineage_pairs.json"
SHADOW_LOG = "lineage_shadow.jsonl"     # one line per checked entry (operator record)
# a pair whose shared tensors hold less than this fraction of the candidate's
# float elements is not comparable (shared untrained init values, e.g. norm
# weights at 1.0, must never decide a lineage)
MIN_COVERAGE = 0.5
CHUNK_ELEMS = 1 << 20                 # 8 MB of float64 per side per chunk
DEFAULT_MAX_REL_L2 = 0.30
DEFAULT_RATIO = 0.5

# box defaults (the CLI's; the dispatcher passes its own paths)
DEFAULT_QUEUE = "/root/cascade-state/laneb-arch-intake/laneb_arch_intake_queue.json"
DEFAULT_WORK = "/root/cascade/laneb_arch_work"
DEFAULT_ARCH_CONFIG = "/root/cascade/laneb_arch.toml"
DEFAULT_INDEX = "/root/cascade-state/lane-b/champions/lane_b/index.json"
DEFAULT_STATE = "/root/cascade/validator_state.db.lane_b.json"

MODES = ("off", "shadow", "enforce")


class LineageTimeout(TimeoutError):
    """The per-entry time cap ran out (``lineage_entry_timeout_seconds``):
    the entry is judged as normal, never refused on a partial pass."""


def _check_deadline(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() > deadline:
        raise LineageTimeout("lineage time cap reached")


_DTYPES = {"F64": ("<f8", "<u8"), "F32": ("<f4", "<u4"), "F16": ("<f2", "<u2"),
           "BF16": (None, "<u2")}


# ── models ──────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Model:
    """A checkpoint the rule can compare: a lane B entry (from the intake
    queue) or a public base (the pinned reference / lane D king)."""

    digest: str
    dir: Path
    role: str = "entry"               # "entry" | "reference"
    hotkey: str = ""
    coldkey: str = ""
    reveal_ts: int = 0
    reveal_block: int = 0
    label: str = ""
    copy_of: str = ""                 # a vacated copy king: the private entry it copied


    @property
    def weights(self) -> Path:
        return Path(self.dir) / WEIGHTS_FILE


def pool_from_queue(queue_path: str | Path, entries_dir: str | Path) -> list[Model]:
    """Every REVEALED-at-some-point entry of the intake queue (open or
    closed), with its hotkey, ``coldkey_at_ready`` and reveal block / ts;
    ``entries_dir/<digest>/`` is where its files are (or will be) cached.
    A missing queue is an empty pool."""
    p = Path(queue_path)
    if not p.is_file():
        return []
    doc = json.loads(p.read_text(encoding="utf-8"))
    out = []
    for r in doc.get("entries") or []:
        if not r.get("reveal_ts") or not r.get("digest"):
            continue
        d = str(r["digest"])
        out.append(Model(digest=d, dir=Path(entries_dir) / d, hotkey=str(r.get("hotkey") or ""),
                         coldkey=str(r.get("coldkey_at_ready") or ""),
                         reveal_ts=int(r["reveal_ts"]),
                         reveal_block=int(r.get("reveal_block") or 0)))
    return out


def vacated_from_state(state) -> dict[str, str]:
    """``{vacated king digest: the private entry it was derived from}``: the
    ledger's lineage vacate records (``lineage:<king>``, ``vacate`` True,
    written by the dispatcher; :meth:`.jobs.Ledger.lineage_vacated`)."""
    if getattr(state, "arch_jobs", None) is None:
        return {}
    from .jobs import Ledger

    return Ledger(state).lineage_vacated()


def kings_from_state(state) -> dict[str, int]:
    """``{king digest: first crown block}`` from a ``LaneBState`` (every
    ``arch`` win in the history plus the sitting one; the fold records the
    crown at the win's ``merge_block``). A king vacated as derived from
    private (:func:`vacated_from_state`) is not a public king: left out."""
    vacated = vacated_from_state(state)
    wins = [w for w in getattr(state, "history", []) if w.domain == SLOT]
    sitting = getattr(state, "wins", {}).get(SLOT)
    if sitting is not None:
        wins.append(sitting)
    out: dict[str, int] = {}
    for w in wins:
        d = str(w.rebased_pointer or "")
        if d and d not in vacated:
            out[d] = min(int(w.merge_block), out.get(d, int(w.merge_block)))
    return out


def kings_from_index(index: Mapping) -> dict[str, int]:
    """``{digest: crown_block}`` from a ``champions/lane_b/index.json``
    (a king marked ``vacated`` is not public: left out)."""
    out: dict[str, int] = {}
    for k in index.get("kings") or []:
        if k.get("vacated"):
            continue
        d, b = str(k.get("digest") or ""), k.get("crown_block")
        if d and b is not None:
            out[d] = min(int(b), out.get(d, int(b)))
    return out


def _before(p: Model, e: Model) -> bool:
    """``p`` revealed strictly before ``e`` (blocks when both have one)."""
    if p.reveal_block and e.reveal_block:
        return (p.reveal_block, p.reveal_ts) < (e.reveal_block, e.reveal_ts)
    return p.reveal_ts < e.reveal_ts


def public_at(e: Model, kings: Mapping[str, int]) -> set[str]:
    """The lane B kings public at ``e``'s reveal (crowned at or before its
    reveal block). An entry without a reveal block treats every king as
    public (the rule then flags less, never more)."""
    if not e.reveal_block:
        return set(kings)
    return {d for d, b in kings.items() if int(b) <= int(e.reveal_block)}


def parents_and_publics(e: Model, pool: Sequence[Model], base: Sequence[Model],
                        kings: Mapping[str, int], vacated: Mapping[str, str] | None = None
                        ) -> tuple[list[Model], list[Model]]:
    """``(the private parents P of e, the public models at e's reveal)``.
    ``vacated`` = ``{vacated copy king: the private entry it copied}``
    (:func:`vacated_from_state`): such a king is never public by its own
    crown; it takes its victim's status at ``e``'s reveal (public only once
    the victim is) and, as a parent, its victim's identity (``copy_of``,
    hotkey, coldkey), so the victim may build on it and its copier may not."""
    vac = dict(vacated or {})
    pub = public_at(e, kings) - {e.digest} - set(vac)
    by_digest = {m.digest: m for m in pool}
    parents, publics = [], list(base)
    seen = {m.digest for m in base}
    for m in pool:
        if m.digest == e.digest or m.digest in seen:
            continue
        victim = vac.get(m.digest)
        if victim:
            if victim in pub:                 # the copied entry is public by now: so is the copy
                publics.append(m)
                seen.add(m.digest)
                continue
            v = by_digest.get(victim)
            m = replace(m, copy_of=victim, hotkey=v.hotkey if v else "",
                        coldkey=v.coldkey if v else "",
                        label=m.label or f"copy:{victim[:9]}")
        if m.digest in pub:
            publics.append(m)
            seen.add(m.digest)
            continue
        if not _before(m, e):
            continue
        if (m.coldkey and m.coldkey == e.coldkey) or (m.hotkey and m.hotkey == e.hotkey):
            continue                      # a miner may build on its own entries
        parents.append(m)
        seen.add(m.digest)
    return parents, publics


# ── tensors (streamed) ──────────────────────────────────────────────────────


def tensor_index(path: str | Path) -> dict[str, tuple[str, tuple, int, int]]:
    """``{name: (dtype, shape, absolute byte offset, elements)}`` of every
    float tensor, from the (validated) header only."""
    path = Path(path)
    header, data = safetensors_header(path)
    base = path.stat().st_size - data
    out = {}
    for name, t in header.items():
        if t["dtype"] not in _DTYPES:
            continue
        n = 1
        for x in t["shape"]:
            n *= int(x)
        out[str(name)] = (t["dtype"], tuple(int(x) for x in t["shape"]),
                          base + int(t["data_offsets"][0]), n)
    return out


def _chunk(f, dtype: str, off: int, start: int, count: int) -> tuple[np.ndarray, np.ndarray]:
    """``(float64 values, raw bit patterns)`` of elements ``[start, start +
    count)`` of the tensor at byte ``off``."""
    fdt, bdt = _DTYPES[dtype]
    width = np.dtype(bdt).itemsize
    f.seek(off + start * width)
    buf = f.read(count * width)
    if len(buf) != count * width:
        raise ArtifactRefused("weights_malformed", "short tensor read")
    bits = np.frombuffer(buf, dtype=bdt)
    if fdt is None:                                     # BF16: the top half of an f32
        vals = (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    else:
        vals = bits.view(fdt).astype(np.float64)
    return vals, bits


def _sumsq(x: np.ndarray) -> float:
    """``sum(x * x)`` on ONE core: einsum's plain loop, never a BLAS dot
    (a multi-threaded BLAS would take every core of the validator's box)."""
    return float(np.einsum("i,i->", x, x))


def norm_sq(path: str | Path, *, deadline: float | None = None) -> float:
    """``||W||^2`` over every float tensor (the early-exit bound)."""
    idx = tensor_index(path)
    s = 0.0
    with open(path, "rb") as f:
        for _n, (dt, _sh, off, cnt) in sorted(idx.items()):
            for a in range(0, cnt, CHUNK_ELEMS):
                _check_deadline(deadline)
                v, _ = _chunk(f, dt, off, a, min(CHUNK_ELEMS, cnt - a))
                s += _sumsq(v)
    return s


def compare(a_path: str | Path, b_path: str | Path, *, stop_above: float | None = None,
            b_norm_sq: float | None = None, deadline: float | None = None) -> dict:
    """``d(A, B) = ||A - B|| / ||B||`` over the float tensors both hold under
    the same name and shape, plus the evidence counts. With ``stop_above``
    and ``b_norm_sq`` (``||B||^2`` over ALL its float tensors) the pass stops
    once ``d`` provably exceeds ``stop_above``: then ``far`` is True,
    ``distance`` None and the counts are partial. Past ``deadline``
    (``time.monotonic``) it raises :class:`LineageTimeout`."""
    ia, ib = tensor_index(a_path), tensor_index(b_path)
    common = sorted(n for n in ia if n in ib and ia[n][1] == ib[n][1])
    a_total = sum(v[3] for v in ia.values())
    c_elems = sum(ia[n][3] for n in common)
    rec = {"tensors_a": len(ia), "tensors_b": len(ib), "common_tensors": len(common),
           "common_values": int(c_elems),
           "coverage": (c_elems / a_total) if a_total else 0.0,
           "identical_tensors": 0, "identical_values": 0, "distance": None, "far": False}
    if not common:
        return rec
    limit = None
    if stop_above is not None and b_norm_sq is not None:
        limit = float(stop_above) ** 2 * float(b_norm_sq)
    dd = bn = 0.0
    with open(a_path, "rb") as fa, open(b_path, "rb") as fb:
        for n in common:
            dta, _sh, oa, cnt = ia[n]
            dtb, _sh2, ob, _ = ib[n]
            same = dta == dtb
            whole = cnt > 0 and same
            for s in range(0, cnt, CHUNK_ELEMS):
                _check_deadline(deadline)
                c = min(CHUNK_ELEMS, cnt - s)
                xa, ba = _chunk(fa, dta, oa, s, c)
                xb, bb = _chunk(fb, dtb, ob, s, c)
                k = int(np.count_nonzero(ba == bb)) if same else 0
                rec["identical_values"] += k
                whole = whole and k == c
                diff = xa - xb
                dd += _sumsq(diff)
                bn += _sumsq(xb)
                if limit is not None and dd > limit:
                    rec.update(far=True, bound=float(stop_above))
                    return rec
            if whole:
                rec["identical_tensors"] += 1
    if bn > 0.0 and math.isfinite(dd) and math.isfinite(bn):
        rec["distance"] = math.sqrt(dd / bn)
    return rec


# ── fingerprints (evidence) ─────────────────────────────────────────────────


def fingerprint(m: Model) -> tuple[str, str]:
    """``(config.json sha256, model/ code hash)`` ("" when unknown): from
    ``entry.json`` for an entry, the file itself for a base checkpoint."""
    d = Path(m.dir)
    ej = d / ENTRY_FILE
    if ej.is_file():
        try:
            files = json.loads(ej.read_text(encoding="utf-8")).get("files") or {}
            cfg = str((files.get(CONFIG_FILE) or {}).get("sha256") or "")
            code = {k: (str(v["sha256"]), int(v["bytes"])) for k, v in files.items()
                    if k.startswith(MODEL_DIR + "/")}
            return cfg, (code_hash(code) if code else "")
        except (OSError, ValueError, KeyError, TypeError):
            return "", ""
    cfg = ""
    if (d / CONFIG_FILE).is_file():
        import hashlib

        cfg = hashlib.sha256((d / CONFIG_FILE).read_bytes()).hexdigest()
    return cfg, ""


DESIGN_FILES = (CONFIG_FILE, MODEL_DIR + "/__init__.py")
DESIGN_MATCH = ("all", "any")


def design_files(m: Model) -> dict[str, str]:
    """``{file: sha256}`` of the design files rule B compares
    (:data:`DESIGN_FILES`): from ``entry.json`` for an entry, hashed from
    disk for a base checkpoint (its ``config.json``; it has no ``model/``)."""
    d = Path(m.dir)
    out: dict[str, str] = {}
    ej = d / ENTRY_FILE
    if ej.is_file():
        try:
            files = json.loads(ej.read_text(encoding="utf-8")).get("files") or {}
            for f in DESIGN_FILES:
                sha = str((files.get(f) or {}).get("sha256") or "")
                if sha:
                    out[f] = sha
        except (OSError, ValueError, TypeError, AttributeError):
            return {}
        return out
    import hashlib

    for f in DESIGN_FILES:
        if (d / f).is_file():
            out[f] = hashlib.sha256((d / f).read_bytes()).hexdigest()
    return out


# ── the pair cache ──────────────────────────────────────────────────────────


class PairCache:
    """Pair results and norms by digest (weights are content-addressed, so a
    result never goes stale). ``path`` None = in memory only."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else None
        self.pairs: dict[str, dict] = {}
        self.norms: dict[str, float] = {}
        if self.path is not None and self.path.is_file():
            try:
                doc = json.loads(self.path.read_text(encoding="utf-8"))
                if doc.get("schema") == SCHEMA:
                    self.pairs = dict(doc.get("pairs") or {})
                    self.norms = {str(k): float(v) for k, v in (doc.get("norms") or {}).items()}
            except (OSError, ValueError, TypeError):
                pass
        self.dirty = False

    def norm(self, m: Model, *, deadline: float | None = None) -> float:
        if m.digest not in self.norms:
            self.norms[m.digest] = norm_sq(m.weights, deadline=deadline)
            self.dirty = True
        return self.norms[m.digest]

    def pair(self, a: Model, b: Model, *, stop_above: float | None,
             deadline: float | None = None) -> dict:
        """The cached result when it answers this question (an exact one
        always; a ``far`` one when its bound is >= ``stop_above``)."""
        k = f"{a.digest}:{b.digest}"
        got = self.pairs.get(k)
        if got is not None and (not got.get("far") or (
                stop_above is not None and float(got.get("bound", 0.0)) >= float(stop_above))):
            return dict(got)
        bn = self.norm(b, deadline=deadline) if stop_above is not None else None
        rec = compare(a.weights, b.weights, stop_above=stop_above, b_norm_sq=bn,
                      deadline=deadline)
        self.pairs[k] = rec
        self.dirty = True
        return dict(rec)

    def save(self) -> None:
        if self.path is None or not self.dirty:
            return
        tmp = self.path.with_suffix(".tmp")
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps({"schema": SCHEMA, "pairs": self.pairs, "norms": self.norms},
                                  sort_keys=True))
        os.replace(tmp, self.path)
        self.dirty = False


# ── the rule ────────────────────────────────────────────────────────────────


@dataclass
class Verdict:
    digest: str
    flagged: bool
    max_rel_l2: float
    ratio: float
    parent: str = ""
    distance: float | None = None          # d(E, parent) (the nearest qualifying parent)
    via: str = ""                          # the vacated copy king of ``parent`` E is near
    public: str = ""                       # the nearest comparable public model
    public_distance: float | None = None   # d(E, public); None = no comparable public model
    rows: list = field(default_factory=list)
    unchecked: list = field(default_factory=list)
    # rule B: flagged AND the parent's private design file(s) are carried
    enforce: bool = False
    design_match: list = field(default_factory=list)   # files that are PRIVATE matches of the parent
    design_shared: list = field(default_factory=list)  # files equal to the parent's (public or not)
    design_files: dict = field(default_factory=dict)   # E's {file: sha256} (evidence)

    @property
    def verdict(self) -> str:
        """``refuse`` (rule B), ``shadow_private`` (flagged by distance, no
        private design file: logged only), ``shadow_public_finetune`` (a
        fine-tune of a public model: logged only) or ``clear``."""
        if self.enforce:
            return "refuse"
        if self.flagged:
            return "shadow_private"
        if self.public_finetune:
            return "shadow_public_finetune"
        return "clear"

    @property
    def public_finetune(self) -> bool:
        """The fine-tune signal (owner 2026-12-26, evidence only, never a
        trigger): ``d(E, nearest public) <= max_rel_l2``, i.e. ``E`` is a
        fine-tune of the reference or of a published king."""
        return self.public_distance is not None and self.public_distance <= self.max_rel_l2

    def record(self) -> dict:
        """The job record's ``lineage`` field (compact; no hosts, no text)."""
        hit = self.via or self.parent
        ev = next((r for r in self.rows if r["digest"] == hit), {}) if hit else {}
        return {"schema": SCHEMA, "code": CODE if self.enforce else "", "flagged": self.flagged,
                "enforce": self.enforce, "verdict": self.verdict,
                "design_match": list(self.design_match),
                "design_shared": list(self.design_shared),
                "design_files": dict(self.design_files),
                "parent": self.parent, "via": self.via,
                "parent_coldkey": ev.get("coldkey", ""),
                "parent_reveal_block": ev.get("reveal_block", 0),
                "distance": self.distance, "public": self.public,
                "public_distance": self.public_distance,
                "public_finetune": self.public_finetune, "max_rel_l2": self.max_rel_l2,
                "ratio": self.ratio,
                "evidence": {k: ev.get(k) for k in ("identical_tensors", "identical_values",
                                                    "common_tensors", "common_values",
                                                    "coverage", "config_same", "code_same")},
                "compared": sum(1 for r in self.rows if r["role"] == "private"),
                "unchecked": list(self.unchecked)}


def _row(e: Model, m: Model, role: str, rec: dict, fp_e: tuple[str, str]) -> dict:
    fp = fingerprint(m)
    return {"digest": m.digest, "role": role, "label": m.label, "hotkey": m.hotkey,
            "coldkey": m.coldkey, "reveal_block": m.reveal_block, "reveal_ts": m.reveal_ts,
            "copy_of": m.copy_of, **rec, "config_same": bool(fp[0]) and fp[0] == fp_e[0],
            "code_same": bool(fp[1]) and fp[1] == fp_e[1]}


def _usable(rec: dict) -> bool:
    return rec.get("distance") is not None and float(rec.get("coverage") or 0.0) >= MIN_COVERAGE


def check_lineage(e: Model, pool: Sequence[Model], base: Sequence[Model],
                  kings: Mapping[str, int], *, max_rel_l2: float = DEFAULT_MAX_REL_L2,
                  ratio: float = DEFAULT_RATIO, cache: PairCache | None = None,
                  ensure: Callable[[Model], bool] | None = None,
                  exact: bool = False, deadline: float | None = None,
                  design_match: str = "all",
                  vacated: Mapping[str, str] | None = None) -> Verdict:
    """Apply the rule to ``e``. ``pool`` = every revealed entry (the intake
    queue), ``base`` = the public base checkpoint(s), ``kings`` = ``{digest:
    crown block}``. ``ensure(m)`` makes ``m``'s files available (the
    dispatcher fetches; default: they exist or not); a model it cannot
    provide is listed in ``unchecked`` (never flagged on). ``exact`` = every
    distance in full (the operator table); otherwise a parent stops as soon
    as it is provably beyond ``max_rel_l2``. The public models (a handful)
    are always read in full: the ratio guard and the fine-tune signal
    (:attr:`Verdict.public_finetune`) need their exact distances. Past
    ``deadline`` (``time.monotonic``) it raises :class:`LineageTimeout`.
    ``design_match`` (rule B): ``"all"`` = refused only when EVERY design
    file (:data:`DESIGN_FILES`) is a private match of the parent, ``"any"``
    = when one is. ``vacated`` (:func:`vacated_from_state`): kings vacated as
    derived from private are private to the entry they copied
    (:func:`parents_and_publics`); a flag through one names that entry as
    ``parent`` (``via`` = the copy) and rule B compares ``E`` with that
    entry's design files."""
    if design_match not in DESIGN_MATCH:
        raise ValueError(f"design_match must be one of {DESIGN_MATCH}")
    cache = cache if cache is not None else PairCache()
    have = ensure or (lambda m: m.weights.is_file())
    v = Verdict(digest=e.digest, flagged=False, max_rel_l2=float(max_rel_l2), ratio=float(ratio))
    if not have(e):
        v.unchecked.append(e.digest)
        return v
    fp_e = fingerprint(e)
    parents, publics = parents_and_publics(e, pool, base, kings, vacated)

    def one(m: Model, role: str, stop: float | None) -> dict | None:
        try:
            _check_deadline(deadline)
            if not have(m):
                v.unchecked.append(m.digest)
                return None
            rec = cache.pair(e, m, stop_above=None if exact else stop, deadline=deadline)
        except LineageTimeout:
            raise                          # a TimeoutError is an OSError: never "unchecked"
        except (OSError, ArtifactRefused, ValueError) as ex:
            log.warning("lane B lineage: %s vs %s not compared (%s)", e.digest[:12],
                        m.digest[:12], type(ex).__name__)
            v.unchecked.append(m.digest)
            return None
        row = _row(e, m, role, rec, fp_e)
        v.rows.append(row)
        return row

    close = []
    for m in parents:
        row = one(m, "private", float(max_rel_l2))
        if row is not None and _usable(row) and float(row["distance"]) <= float(max_rel_l2):
            close.append(row)
    best = min(close, key=lambda r: (float(r["distance"]), r["digest"])) if close else None
    # the publics (a handful: the base + the kings), always in full: the ratio
    # guard and the fine-tune signal carry exact numbers
    nearest = None
    for m in publics:
        row = one(m, "public", None)
        if row is None or not _usable(row):
            continue
        if nearest is None or float(row["distance"]) < float(nearest["distance"]):
            nearest = row
    if nearest is not None:
        v.public, v.public_distance = nearest["digest"], float(nearest["distance"])
    if best is None:
        return v
    q = sorted((r for r in close if nearest is None or
                float(r["distance"]) <= float(ratio) * float(nearest["distance"])),
               key=lambda r: (float(r["distance"]), r["digest"]))
    if not q:
        v.distance = float(best["distance"])
        return v
    def name(r: dict) -> tuple[str, str]:
        """``(parent, via)`` of a close row: a vacated copy names its victim."""
        return (r["copy_of"], r["digest"]) if r.get("copy_of") else (r["digest"], "")

    v.flagged, v.distance = True, float(q[0]["distance"])
    v.parent, v.via = name(q[0])
    # rule B (owner 2026-12-26): refused only when E also carries the
    # parent's PRIVATE design files (equal to P's, equal to no model public at
    # E's reveal): every one of them ("all", the default) or one ("any")
    by_digest = {m.digest: m for m in parents}
    pool_by = {m.digest: m for m in pool}
    e_files = design_files(e)
    v.design_files = dict(e_files)
    pub_files = [design_files(m) for m in publics]
    for i, r in enumerate(q):
        pm = by_digest[r["digest"]]
        p_files = design_files(pool_by.get(pm.copy_of, pm))
        shared = [f for f in DESIGN_FILES if e_files.get(f) and e_files[f] == p_files.get(f)]
        private = [f for f in shared if all(e_files[f] != pf.get(f) for pf in pub_files)]
        if i == 0:
            v.design_shared, v.design_match = shared, private
        hit = len(private) == len(DESIGN_FILES) if design_match == "all" else bool(private)
        if hit:
            v.enforce, v.design_shared, v.design_match = True, shared, private
            (v.parent, v.via), v.distance = name(r), float(r["distance"])
            break
    return v


# ── the operator CLI (read only) ────────────────────────────────────────────


def _resolve(prefix: str, pool: Iterable[Model]) -> Model:
    got = [m for m in pool if m.digest.startswith(prefix)]
    if len(got) != 1:
        raise SystemExit(f"--digest {prefix!r}: {len(got)} queue entries match")
    return got[0]


def _fmt(x, nd=3) -> str:
    return "-" if x is None else f"{float(x):.{nd}f}"


def table(e: Model, v: Verdict, kings: Mapping[str, int]) -> str:
    lines = [f"lane B lineage: {e.digest[:12]}  coldkey {e.coldkey[:8]}  revealed block "
             f"{e.reveal_block} ts {e.reveal_ts}",
             f"rule: flagged when d <= {v.max_rel_l2:g} and d <= {v.ratio:g} x d(nearest public);"
             f" refused (rule B) when it also shares a private config.json / model/__init__.py"
             f"  [d(E,P) = ||E-P|| / ||P||, same name+shape float tensors]",
             f"{'model':14} {'role':8} {'coldkey':9} {'reveal':>8} {'crown':>8} {'d(E,P)':>8} "
             f"{'cover':>6} {'ident_t':>8} {'ident_vals':>11} {'cfg=':>4} {'code=':>5}"]
    for r in sorted(v.rows, key=lambda r: (r["role"] != "public",
                                           r["distance"] if r["distance"] is not None else 9e9)):
        name = r["label"][:14] if r["label"] else r["digest"][:12]
        crown = kings.get(r["digest"])
        lines.append(f"{name:14} {r['role']:8} {r['coldkey'][:8]:9} "
                     f"{r['reveal_block'] or '-':>8} {crown if crown is not None else '-':>8} "
                     f"{_fmt(r['distance']):>8} {_fmt(r['coverage'], 2):>6} "
                     f"{r['identical_tensors']:>3}/{r['common_tensors']:<4} "
                     f"{r['identical_values']:>11} {'yes' if r['config_same'] else 'no':>4} "
                     f"{'yes' if r['code_same'] else 'no':>5}")
    if v.unchecked:
        lines.append("unchecked (not cached / unreadable): "
                     + ", ".join(d[:12] for d in v.unchecked))
    if v.via:
        lines.append(f"via: {v.via[:12]} (a king vacated as a copy of {v.parent[:12]}; "
                     f"private to it)")
    if v.enforce:
        lines.append(f"VERDICT: REFUSE (rule B) derived from private {v.parent[:12]} (d "
                     f"{v.distance:.3f} <= {v.max_rel_l2:g}; nearest public "
                     f"{v.public[:12] or 'none'} d {_fmt(v.public_distance)}) carrying its "
                     f"private {' + '.join(v.design_match)} -> {CODE}")
    elif v.flagged:
        lines.append(f"VERDICT: shadow_private: near private {v.parent[:12]} (d "
                     f"{v.distance:.3f}; nearest public {v.public[:12] or 'none'} d "
                     f"{_fmt(v.public_distance)}) but rule B's private design match is not "
                     f"met -> logged only")
    else:
        why = ("no private parent within max_rel_l2" if v.distance is None else
               f"nearest private parent d {v.distance:.3f} but nearest public "
               f"{v.public[:12]} d {_fmt(v.public_distance)} (ratio guard)")
        lines.append(f"VERDICT: not derived ({why})")
    if v.flagged:
        files = ", ".join(f"{k} {h[:12]}" for k, h in v.design_files.items())
        lines.append(f"design files: E {files}; equal to the parent's: "
                     f"{', '.join(v.design_shared) or 'none'}; private matches: "
                     f"{', '.join(v.design_match) or 'none'}")
    lines.append(f"fine-tune of a public model (evidence only): "
                 f"{'yes' if v.public_finetune else 'no'} (nearest public "
                 f"{v.public[:12] or 'none'} d {_fmt(v.public_distance)} vs {v.max_rel_l2:g})")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -P -m cascade.laneb_arch.lineage",
        description="Read-only lane B lineage table: one entry against every earlier "
                    "private entry of another coldkey and every public model at its reveal.")
    ap.add_argument("--digest", required=True, action="append",
                    help="entry digest or unique prefix (repeatable)")
    ap.add_argument("--queue", default=DEFAULT_QUEUE, help="the intake queue json")
    ap.add_argument("--work-dir", default=DEFAULT_WORK,
                    help="the dispatcher work dir (entries/<digest>, reference/<digest>)")
    ap.add_argument("--arch-config", default=DEFAULT_ARCH_CONFIG,
                    help="laneb_arch.toml (reference pin and thresholds)")
    ap.add_argument("--reference-dir", default=None,
                    help="the pinned reference's dir (default <work-dir>/reference/<digest>)")
    ap.add_argument("--index", default=DEFAULT_INDEX,
                    help="champions/lane_b/index.json (kings + crown blocks)")
    ap.add_argument("--lane-b-state", default=DEFAULT_STATE,
                    help="the validator's lane B state (kings + crown blocks)")
    ap.add_argument("--max-rel-l2", type=float, default=None)
    ap.add_argument("--ratio", type=float, default=None)
    ap.add_argument("--design-match", choices=("all", "any"), default=None,
                    help="rule B: every design file (all) or one (any) a private match")
    ap.add_argument("--json", action="store_true", help="one JSON line per digest")
    return ap


def main(argv: list[str] | None = None) -> int:
    """Exit 0 = no entry refused, 1 = rule B refuses at least one, 2 = usage."""
    args = build_arg_parser().parse_args(argv)
    from .config import load_arch_config, reference_digest

    cfg = load_arch_config(args.arch_config if Path(args.arch_config).is_file() else None)
    mx = args.max_rel_l2 if args.max_rel_l2 is not None else cfg.lineage_max_rel_l2
    ratio = args.ratio if args.ratio is not None else cfg.lineage_ratio
    work = Path(args.work_dir)
    pool = pool_from_queue(args.queue, work / "entries")
    if not pool:
        print(f"{args.queue}: no revealed entries", file=sys.stderr)
        return 2
    kings: dict[str, int] = {}
    vacated: dict[str, str] = {}
    if args.index and Path(args.index).is_file():
        kings.update(kings_from_index(json.loads(Path(args.index).read_text(encoding="utf-8"))))
    if args.lane_b_state and Path(args.lane_b_state).is_file():
        from ..shared.lane_b import LaneBState

        st = LaneBState.from_json(Path(args.lane_b_state).read_text(encoding="utf-8"))
        vacated = vacated_from_state(st)
        for d, b in kings_from_state(st).items():
            kings[d] = min(b, kings.get(d, b))
    base = []
    if cfg.reference:
        rd = reference_digest(cfg.reference)
        base.append(Model(digest=rd, dir=Path(args.reference_dir or work / "reference" / rd),
                          role="reference", label=str(cfg.reference.get("label") or "reference")))
    flagged = 0
    for prefix in args.digest:
        e = _resolve(prefix, pool)
        v = check_lineage(e, pool, base, kings, max_rel_l2=mx, ratio=ratio, exact=True,
                          design_match=args.design_match or cfg.lineage_design_match,
                          vacated=vacated)
        flagged += int(v.enforce)
        if args.json:
            print(json.dumps({**v.record(), "digest": e.digest, "rows": v.rows}, sort_keys=True))
        else:
            print(table(e, v, kings))
            print()
    return 1 if flagged else 0


__all__ = ["CODE", "MIN_COVERAGE", "Model", "PairCache", "Verdict", "check_lineage", "compare",
           "kings_from_index", "kings_from_state", "parents_and_publics", "pool_from_queue",
           "public_at", "tensor_index", "vacated_from_state"]


if __name__ == "__main__":
    raise SystemExit(main())
