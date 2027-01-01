"""The adaptive augmentation guard's transform registry (owner 2026-12-28,
"Build this": the adaptive augmentation guard, layer 1). Numpy only.

The 12-26 guard (:mod:`.aug_transforms`) uses three PUBLIC transform
families. A miner can read them and train a model to undo them. The adaptive
guard adds a PRIVATE pool of transforms that miners cannot read or predict:

* the transform CODE lives in a private directory on the main validator box
  and the lane D eval host (``[lane_d]`` / ``[lane_b_arch]``
  ``aug_private_dir``), never in this repository. This module is only the
  framework: the registry, the plugin loader, the salted draw and the copy
  builder. With no private directory configured nothing here is used and the
  guard is exactly the 12-26 one;
* which transforms a settlement uses and their settings come from
  ``HMAC(private salt, block hash)``. The salt is read from the environment
  (:data:`SALT_ENV`, set from a root-only env file); it is never logged,
  written or sent anywhere. Only seeds derived from it (HMAC outputs) leave
  the box, to our own eval host.

A private directory holds ``*.py`` plugin modules and a ``manifest.json``.
Each module defines ``TRANSFORMS``, a list of dicts::

    {"name": "example_warp",                # [a-z][a-z0-9_]*, not a public name
     "fn": fn,                              # fn(S, rng, pool) -> (X, rec)
     "needs_pool": False,                   # True: needs same-dataset partners
     "min_channels": 1, "min_length": 0,
     "history_levels": False}               # True: fn(S, rng, pool, hist_len=L)

A transform NAME never leaves the box and our own eval host: logs and
records name it by :func:`public_label` (the manifest's ``"label"``, a
P-label ``P<dd>``, else an opaque hash id), and :func:`scrub_names`
replaces any name in free text.

``fn`` receives the WHOLE window as one ``(C, N)`` float64 series (history
and target concatenated) and never the cut point, so every transform is one
map over the whole series and the truth is the transformed series (the
level_shift bug class, history shifted but target not, OPSLOG 2026-12-05,
cannot be written against this interface). ``rng`` is the copy's own seeded
generator: every setting must be drawn from it (continuous ranges), so a copy
is deterministic in its seed. ``pool`` holds the same-dataset partner series
(``needs_pool`` transforms only). The framework then enforces the NaN rule of
:mod:`.aug_transforms`: a point missing in the input stays missing (a
transform never invents a value the data does not have), a non-finite output
is a failed draw, and the copy must pass :func:`.aug_transforms.copy_problem`.

THE LEVELS (owner 2026-12-29, the target-leakage fix of
:mod:`.aug_transforms`). The scorers build copies with ``levels="history"``:
a draw is redrawn on its history only and dropped on its target. The PUBLIC
transforms then compute every level from the history (``hist_len``). A
private transform computes its levels itself: one that declares
``"history_levels": True`` is called ``fn(S, rng, pool, hist_len=L)`` and
must take every data-dependent level from ``S[:, :L]``; one that does not is
called as before and its copies' history may still depend on the target
(:attr:`Transform.history_levels` False, recorded by the callers).

``manifest.json`` (schema :data:`MANIFEST_SCHEMA`) records, per transform,
its citation, its parameter ranges and its entry test: the OUTSIDE honest
panel's (:mod:`.aug_honest`) per-window clamped scores on the copies and on
their parents, per public cut (:func:`entry_passes`). Only a transform whose
recorded entry test passes the configured rule may enter the held-back or
main pool (:func:`admitted`). An entry may also carry
``"disguise_category"`` (owner 2026-12-31 / 2027-01-01, the stratified hidden
draw): one of :data:`cascade.shared.disguise.HIDDEN_CATEGORIES`
(:func:`categories`; absent or another value = reachable by an ``"any"`` slot
only). Like the name, a transform's category never leaves the box and our own
eval host.

THE ELIGIBILITY POOLS (owner 2027-01-01, review P0): an entry may carry
``"disguise_pool"`` (:data:`POOL_KEY`), one of :data:`POOLS`: ``"main"`` (the
ordinary duels draw it), ``"challenge"`` or ``"reserve"`` (NEVER drawn into
an ordinary duel: held back for a later challenge check, or not yet
released). Absent = ``"main"``, so an untagged manifest draws exactly what it
drew before. Any other value is a manifest error and fails closed: that
transform is in no pool (:func:`pool_tags` ``""``; :func:`bad_pool_tags`
lists it by public label). :func:`disguise_pool` keeps ``"main"`` only. The
shadow lifecycle (:mod:`.aug_lifecycle`) is a separate, log-only state file
and does not read this tag. Like the name and category, a transform's pool
never leaves the box and our own eval host: a hidden spec carries only a
salted commitment to the eligible set (:func:`pool_commitment`).
"""

from __future__ import annotations

import hashlib
import hmac
import importlib.util
import os
import re
import stat
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import aug_transforms as T

REGISTRY_SCHEMA = "cascade-aug-registry/1"
MANIFEST_SCHEMA = "cascade-aug-private-manifest/1"
MANIFEST_NAME = "manifest.json"
# owner 2026-12-31 / 2027-01-01: a manifest entry's stratum (the stratified
# hidden draw, :func:`hidden_strata_draws`)
CATEGORY_KEY = "disguise_category"
# owner 2027-01-01 (review P0): a manifest entry's eligibility pool (THE
# ELIGIBILITY POOLS); absent = MAIN_POOL
POOL_KEY = "disguise_pool"
MAIN_POOL, CHALLENGE_POOL, RESERVE_POOL = "main", "challenge", "reserve"
POOLS = (MAIN_POOL, CHALLENGE_POOL, RESERVE_POOL)
# what a hidden spec says was in force (the ordinary duels: "main" only)
POOL_RULE = "main-only/1"
POOL_TAG = "cascade-disguise-pool/1"
SALT_ENV = "CASCADE_AUG_SALT"
MIN_SALT_BYTES = 32
NAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,40}$")
ORIGINS = ("public", "private")


class PrivateDirError(ValueError):
    """The private transform directory cannot be used (missing, writable by
    others, a bad plugin, a bad manifest)."""


class SaltError(ValueError):
    """The salt is missing or too short. The message never holds the salt."""


@dataclass(frozen=True)
class Transform:
    """One augmentation transform (module docstring)."""

    name: str
    origin: str
    fn: Callable = field(repr=False, compare=False)
    needs_pool: bool = False
    min_channels: int = 1
    min_length: int = 0
    # owner 2026-12-29: fn takes ``hist_len=`` and computes every level from
    # the history (the public transforms do; a private one declares it)
    history_levels: bool = False

    def applies(self, S: np.ndarray, n_pool: int) -> bool:
        """Whether this transform can disguise the ``(C, N)`` series ``S``."""
        if self.needs_pool and n_pool <= 0:
            return False
        return int(S.shape[0]) >= int(self.min_channels) and int(S.shape[1]) >= int(
            self.min_length)


def _public(name: str) -> Transform:
    def fn(S, rng, pool=(), _n=name, hist_len=None):
        return T.apply(_n, S, rng, pool, hist_len)

    return Transform(name=name, origin="public", fn=fn, needs_pool=(name == "tsmix"),
                     min_channels=2 if name == "mvmix" else 1, history_levels=True)


PUBLIC: dict[str, Transform] = {n: _public(n) for n in T.FAMILIES}


# ── the private directory ───────────────────────────────────────────────────


@dataclass(frozen=True)
class PrivateRegistry:
    """A loaded private directory: its transforms, its manifest and the
    sha256 of its files (box and eval host compare it, so both run the same
    transform code). ``leaky``: transforms that DECLARE history-only levels
    but failed the load-time leak test (:func:`leaks_target`); they are
    loaded with ``history_levels = False``, so every history-level build
    refuses them."""

    root: str
    sha256: str
    transforms: Mapping[str, Transform]
    manifest: Mapping
    leaky: tuple = ()


_CACHE: dict[tuple[str, str], PrivateRegistry] = {}
_LOCK = threading.Lock()
_LABELS: dict[str, str] = {}             # private name -> its public label
_LABEL_RE = re.compile(r"^P\d{2}$")


def public_label(name) -> str:
    """What logs and records call a transform: a public family's own name;
    a private one's manifest ``"label"`` (``P<dd>``) or an opaque id
    ``x<sha256[:8]>`` (never the name)."""
    n = str(name)
    if n in PUBLIC:
        return n
    got = _LABELS.get(n)
    if got:
        return got
    return "x" + hashlib.sha256(f"cascade-aug-label/1:{n}".encode()).hexdigest()[:8]


def scrub_names(text) -> str:
    """``text`` with every loaded private transform name replaced by its
    :func:`public_label`."""
    out = str(text)
    for n in sorted(_LABELS, key=len, reverse=True):
        out = re.sub(rf"\b{re.escape(n)}\b", _LABELS[n], out)
    return out


def _check_private_path(p: Path, *, is_dir: bool) -> None:
    try:
        st = p.lstat()
    except OSError as e:
        raise PrivateDirError(f"{p.name}: not readable ({type(e).__name__})") from e
    if stat.S_ISLNK(st.st_mode):
        raise PrivateDirError(f"{p.name}: a symlink (refused)")
    if is_dir and not stat.S_ISDIR(st.st_mode):
        raise PrivateDirError("aug_private_dir is not a directory")
    if not is_dir and not stat.S_ISREG(st.st_mode):
        raise PrivateDirError(f"{p.name}: not a regular file")
    if st.st_uid != os.geteuid():
        raise PrivateDirError(f"{p.name}: not owned by this user (refused: plugin code)")
    if st.st_mode & 0o022:
        raise PrivateDirError(f"{p.name}: writable by group/others (refused: plugin code)")


def _files(root: Path) -> list[Path]:
    out = [p for p in sorted(root.iterdir()) if p.suffix == ".py" and not p.name.startswith("_")]
    man = root / MANIFEST_NAME
    return out + ([man] if man.exists() else [])


def dir_sha256(root: str | Path) -> str:
    """sha256 over the private directory's plugin files and manifest (name
    and bytes, sorted): what the box and the eval host compare."""
    h = hashlib.sha256(REGISTRY_SCHEMA.encode())
    for p in _files(Path(root)):
        h.update(b"\0" + p.name.encode() + b"\0")
        h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def _load_module(path: Path, tag: str):
    spec = importlib.util.spec_from_file_location(f"_cascade_aug_private_{tag}_{path.stem}",
                                                  str(path))
    if spec is None or spec.loader is None:
        raise PrivateDirError(f"{path.name}: not importable")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _transform_of(d, src: str) -> Transform:
    if not isinstance(d, Mapping):
        raise PrivateDirError(f"{src}: a TRANSFORMS entry is not a dict")
    name = d.get("name")
    if not isinstance(name, str) or not NAME_RE.match(name):
        raise PrivateDirError(f"{src}: bad transform name {name!r}")
    if name in PUBLIC:
        raise PrivateDirError(f"{src}: {name!r} is a public family name")
    fn = d.get("fn")
    if not callable(fn):
        raise PrivateDirError(f"{src}: {name}: fn is not callable")
    mc, ml = d.get("min_channels", 1), d.get("min_length", 0)
    if type(mc) is not int or type(ml) is not int or mc < 1 or ml < 0:
        raise PrivateDirError(f"{src}: {name}: min_channels / min_length must be ints")
    hl = d.get("history_levels", False)
    if type(hl) is not bool:
        raise PrivateDirError(f"{src}: {name}: history_levels must be a bool")
    return Transform(name=name, origin="private", fn=fn, needs_pool=bool(d.get("needs_pool")),
                     min_channels=mc, min_length=ml, history_levels=hl)


def load_private(root: str | Path) -> PrivateRegistry:
    """Load (once per directory content) the private transforms at ``root``
    (module docstring). Raises :class:`PrivateDirError`; never returns a
    partial registry."""
    import json

    p = Path(root)
    _check_private_path(p, is_dir=True)
    files = _files(p)
    for f in files:
        _check_private_path(f, is_dir=False)
    sha = dir_sha256(p)
    key = (str(p.resolve()), sha)
    with _LOCK:
        if key in _CACHE:
            return _CACHE[key]
        man_path = p / MANIFEST_NAME
        try:
            manifest = json.loads(man_path.read_text(encoding="utf-8")) \
                if man_path.exists() else {"schema": MANIFEST_SCHEMA, "transforms": {}}
        except (OSError, ValueError) as e:
            raise PrivateDirError(f"{MANIFEST_NAME}: unreadable ({type(e).__name__})") from e
        if not isinstance(manifest, dict) or manifest.get("schema") != MANIFEST_SCHEMA \
                or not isinstance(manifest.get("transforms"), dict):
            raise PrivateDirError(f"{MANIFEST_NAME}: not a {MANIFEST_SCHEMA}")
        out: dict[str, Transform] = {}
        for f in files:
            if f.suffix != ".py":
                continue
            try:
                mod = _load_module(f, sha[:12])
            except PrivateDirError:
                raise
            except Exception as e:  # noqa: BLE001 — a broken plugin refuses the dir
                raise PrivateDirError(f"{f.name}: import failed ({type(e).__name__}: "
                                      f"{str(e)[:120]})") from e
            items = getattr(mod, "TRANSFORMS", None)
            if not isinstance(items, (list, tuple)):
                raise PrivateDirError(f"{f.name}: no TRANSFORMS list")
            for d in items:
                t = _transform_of(d, f.name)
                if t.name in out:
                    raise PrivateDirError(f"{f.name}: {t.name!r} defined twice")
                out[t.name] = t
        # owner review 2026-12-29: a declared history_levels is TESTED at load
        # (perturb the target, the history must not move); a transform that
        # fails is demoted, so no history-level build ever uses it
        leaky = tuple(sorted(n for n, t in out.items() if t.history_levels
                             and leaks_target(t)))
        for n in leaky:
            out[n] = Transform(name=out[n].name, origin=out[n].origin, fn=out[n].fn,
                               needs_pool=out[n].needs_pool, min_channels=out[n].min_channels,
                               min_length=out[n].min_length, history_levels=False)
        reg = PrivateRegistry(root=str(p), sha256=sha, transforms=dict(sorted(out.items())),
                              manifest=manifest, leaky=leaky)
        man_t = manifest.get("transforms") or {}
        for n in out:
            lab = (man_t.get(n) or {}).get("label") if isinstance(man_t.get(n), dict) else None
            _LABELS[n] = str(lab) if isinstance(lab, str) and _LABEL_RE.match(lab) \
                else public_label(n)
        _CACHE[key] = reg
        return reg


def registry(private_dir: str | None) -> dict[str, Transform]:
    """Every known transform: the public families, plus the private ones
    when ``private_dir`` is set."""
    out = dict(PUBLIC)
    if private_dir:
        out.update(load_private(private_dir).transforms)
    return out


def entry_passes(entry: Mapping | None, rule) -> bool:
    """The entry test (owner 2026-12-28 21:40, "Ok to all"): the OUTSIDE
    honest panel keeps its per-window clamped edge relationship on the
    transform's copies (:func:`.aug_honest.entry_verdict` under ``rule``, an
    :class:`.aug_honest.EntryRule`). A v1 mean-CRPS entry test never passes."""
    from .aug_honest import entry_verdict

    test = entry.get("entry_test") if isinstance(entry, Mapping) else None
    return bool(entry_verdict(test, rule)["pass"])


def leaks_target(t: Transform, *, trials: int = 64, seed: int = 20261229) -> bool:
    """The load-time admission test of a transform that declares
    history-only levels (owner review 2026-12-29; widened by the re-audit,
    N7; END TO END since the 2027-01-01 review P0): :func:`target_invariance`
    over the production copy path (:func:`build_copies` ->
    :func:`make_copy` -> :func:`apply_checked`, redraws included) finds a
    violation. True = it leaks (or the test could not build one copy)."""
    return bool(target_invariance(t, trials=trials, seed=seed, stop_first=True))


# ── the end-to-end target-invariance check (review P0, 2027-01-01) ──────────
#
# The 12-29 leak test compared ONE draw's history and skipped a trial when
# either draw failed. The production builder does not stop there: a failed
# draw (a plugin raise, an inf anywhere in the output) or a history-level
# redraw makes :func:`make_copy` draw AGAIN from the same generator, so a
# transform whose failures, or whose generator consumption, depend on the
# target passed that test while the history of the copy it finally built
# moved with the target. This check runs the whole construction path
# (:func:`build_copies` with a trace) on a parent and its partners, then
# again with every target substituted (the histories, the seed and the
# generator unchanged), and requires the SAME eligibility, the SAME attempt
# decisions and count, the SAME generator draws (method and value), the SAME
# partner accesses, the SAME record and, whenever both copies are kept, the
# SAME history. Only the last attempt may differ, keep against drop: a
# target-validity check may drop a copy, never cause a redraw.

# both lanes' copy rules (lane D :data:`cascade.validator.lane_d_aug.
# MIN_FINITE_HISTORY` 32, lane B :data:`cascade.laneb_arch.augment.
# MIN_FINITE_HISTORY` 128; ``MAX_DRAWS`` 16 in both; a test pins them)
LEAK_TEST_MIN_FINITE_HISTORY = (32, 128)
LEAK_TEST_MAX_DRAWS = 16
# what a violation is called (generic codes: never a name or a value)
INVARIANCE_CODES = ("assignment", "eligibility", "attempts", "draws", "partners", "history",
                    "record", "no_copy")


class _TraceGen(np.random.Generator):
    """A generator over ANOTHER generator's bit generator (the same state:
    every draw advances the caller's generator exactly as a plain call
    would) that records each public method call and its result."""

    def __init__(self, bit_generator, log: list):
        super().__init__(bit_generator)
        self._trace_log = log

    def __getattribute__(self, n):
        a = object.__getattribute__(self, n)
        if n.startswith("_") or n == "bit_generator" or not callable(a):
            return a
        log = object.__getattribute__(self, "_trace_log")

        def call(*args, **kw):
            r = a(*args, **kw)
            log.append((n, _canon_draw(r)))
            return r

        return call


def _canon_draw(r):
    """A draw's value as compared: arrays copied, a spawned generator by its
    state (two runs' generators are equal objects only by state)."""
    if isinstance(r, np.ndarray):
        return np.array(r, copy=True)
    if isinstance(r, np.random.Generator):
        return ("generator", r.bit_generator.state)
    if isinstance(r, (list, tuple)):
        return [_canon_draw(x) for x in r]
    return r


class _TracePool(T.WindowPool):
    """A partner pool that records which partner (window id) a draw read."""

    def __init__(self, pool: T.WindowPool, log: list):
        super().__init__(pool._w, pool._mh)
        self._trace_log = log

    def __getitem__(self, j):
        self._trace_log.append(("get", str(self._w[int(j)]["window_id"])))
        return super().__getitem__(j)

    def series(self, j: int, h: int) -> np.ndarray:
        self._trace_log.append(("series", str(self._w[int(j)]["window_id"]), int(h)))
        return super().series(j, h)


def _same(a, b) -> bool:
    """Value equality for draws and records (NaN equal to NaN, arrays by
    value, containers recursively)."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        try:
            x, y = np.asarray(a), np.asarray(b)
            if x.shape != y.shape:
                return False
            if x.dtype.kind in "fc" or y.dtype.kind in "fc":
                return bool(np.array_equal(x, y, equal_nan=True))
            return bool(np.array_equal(x, y))
        except (TypeError, ValueError):
            return False
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return set(a) == set(b) and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, (float, np.floating)) and isinstance(b, (float, np.floating)):
        return bool(a == b or (np.isnan(a) and np.isnan(b)))
    try:
        return bool(a == b)
    except Exception:  # noqa: BLE001 — an incomparable record is a difference
        return repr(a) == repr(b)


def _traced(t: Transform, L: int, calls: list) -> Transform:
    """``t`` with its fn wrapped: each call appends ``{"draws", "pool",
    "hist", "rec", "raised"}`` (``hist``: the output's history with the
    framework's NaN rule applied, as :func:`apply_checked` keeps it)."""

    def fn(S, rng, pool=(), **kw):
        rec_ = {"draws": [], "pool": [], "hist": None, "rec": None, "raised": None}
        calls.append(rec_)
        g = _TraceGen(rng.bit_generator, rec_["draws"])
        p = _TracePool(pool, rec_["pool"]) if isinstance(pool, T.WindowPool) else pool
        try:
            X, rec = t.fn(S, g, p, **kw)
        except Exception as e:
            rec_["raised"] = type(e).__name__
            raise
        try:
            Xa = np.asarray(X, dtype=np.float64)
            if Xa.shape == np.shape(S):
                if not t.needs_pool:
                    Xa = np.where(np.isfinite(S), Xa, np.nan)
                rec_["hist"] = Xa[:, :int(kw.get("hist_len", L))].copy()
        except (TypeError, ValueError):
            pass
        rec_["rec"] = rec
        return X, rec

    return Transform(name=t.name, origin=t.origin, fn=fn, needs_pool=t.needs_pool,
                     min_channels=t.min_channels, min_length=t.min_length,
                     history_levels=True)


def _leak_series(rng: np.random.Generator, C: int, N: int) -> np.ndarray:
    tt = np.arange(N, dtype=np.float64)
    shape = int(rng.integers(0, 4))
    if shape == 3:                       # count-like: non-negative, with zeros
        lam = 2.0 + 2.0 * np.sin(2 * np.pi * tt / float(rng.integers(5, 60))) ** 2
        return rng.poisson(lam[None, :] * np.arange(1, C + 1)[:, None]).astype(np.float64)
    base = (np.sin(2 * np.pi * tt / float(rng.integers(5, 60))) if shape == 0 else
            np.cumsum(rng.normal(0, 1, N)) if shape == 1 else
            np.exp(np.sin(tt / 17.0)) * (1 + tt / N))
    return (float(rng.uniform(-5, 50)) + float(rng.uniform(0.5, 5.0)) * base[None, :]
            * np.arange(1, C + 1)[:, None] + rng.normal(0, 0.5, (C, N)))


def _substitute(y: np.ndarray, hist: np.ndarray, kind: int, rng: np.random.Generator
                ) -> np.ndarray:
    """A replacement target of ``y``'s shape (plausible magnitudes): 0 the
    12-29 test's reversed / rescaled / shifted one, 1 a fresh random walk at
    another level, 2 the original with zeros, sign flips and missing
    points."""
    C, h = y.shape
    hf = hist[np.isfinite(hist)]
    lvl = float(np.mean(hf)) if hf.size else 0.0
    sd = float(np.std(hf)) if hf.size >= 2 else 1.0
    sd = sd if sd > 0 else 1.0
    if kind == 0:
        return y[:, ::-1] * float(rng.uniform(-3, 3)) + float(rng.uniform(-9, 9)) \
            + rng.normal(0, 2.0, (C, h))
    if kind == 1:
        return lvl + float(rng.uniform(-3, 3)) * sd \
            + np.cumsum(rng.normal(0, sd * float(rng.uniform(0.2, 2.0)), (C, h)), axis=1)
    out = np.array(y, dtype=np.float64, copy=True)
    u = rng.random((C, h))
    out[u < 0.25] = 0.0
    out[(u >= 0.25) & (u < 0.35)] *= -1.0
    out[(u >= 0.35) & (u < 0.45)] = np.nan
    return out


def _window(wid: str, sid: str, Y: np.ndarray, L: int, flat: bool) -> dict:
    hist, tgt = Y[:, :L], Y[:, L:]
    return {"window_id": wid, "series_id": sid, "source": "leaktest", "family": "f",
            "history": hist[0] if flat else hist, "target": tgt[0] if flat else tgt}


def _invariance_diff(a: tuple, b: tuple) -> str | None:
    """The first violated rule between a base build ``a`` and a
    target-substituted build ``b`` (each ``(copies, trace, calls)``), else
    None. The rule order is :data:`INVARIANCE_CODES`'."""
    (ca, ta, fa), (cb, tb, fb) = a, b
    if [(pid, nm) for pid, nm, _ev in ta] != [(pid, nm) for pid, nm, _ev in tb]:
        return "assignment"            # which transform tried which parent, in order
    ea = [(pid, nm, ev[:1]) for pid, nm, ev in ta]
    eb = [(pid, nm, ev[:1]) for pid, nm, ev in tb]
    if ea != eb:
        return "eligibility"
    for (_p, _n, da), (_q, _m, db) in zip(ta, tb, strict=True):
        da, db = da[1:], db[1:]
        if len(da) != len(db) or da[:-1] != db[:-1]:
            return "attempts"
        if da and da[-1] != db[-1] and {da[-1][0], db[-1][0]} != {"keep", "drop"}:
            return "attempts"
    if len(fa) != len(fb):
        return "attempts"
    for x, y in zip(fa, fb, strict=True):
        if x["raised"] != y["raised"]:
            return "attempts"
        if not _same(x["draws"], y["draws"]):
            return "draws"
        if x["pool"] != y["pool"]:
            return "partners"
        if not _same(x["hist"], y["hist"]):
            return "history"
        if not _same(x["rec"], y["rec"]):
            return "record"
    ha = {w["parent"]: w for w in ca}
    for w in cb:
        v = ha.get(w["parent"])
        if v is not None and (v["aug_family"] != w["aug_family"] or not np.array_equal(
                np.asarray(v["history"]), np.asarray(w["history"]), equal_nan=True)):
            return "history"
    return None


def target_invariance(t: Transform, *, trials: int = 64, seed: int = 20261229,
                      min_finite_history: Sequence[int] = LEAK_TEST_MIN_FINITE_HISTORY,
                      max_draws: int = LEAK_TEST_MAX_DRAWS, stop_first: bool = False
                      ) -> list[str]:
    """The END-TO-END target-invariance check of ``t`` (review P0,
    2027-01-01; the comment block above): on synthetic parents of varied
    shape (incl. count-like series with zeros), length, horizon, channel
    count and missing fraction, each with three same-dataset partners, the
    production :func:`build_copies` (history levels, ``max_draws``, each
    ``min_finite_history`` in turn) runs once on the originals and once per
    target substitution (three kinds, :func:`_substitute`; every partner's
    target substituted too). Returns the sorted violated
    :data:`INVARIANCE_CODES` (empty = invariant); ``"no_copy"`` when no
    trial built a copy at all (fail closed). ``stop_first``: return at the
    first violation. Deterministic in its inputs; numpy only."""
    rng = np.random.default_rng(seed)
    mfhs = [int(m) for m in min_finite_history] or [LEAK_TEST_MIN_FINITE_HISTORY[0]]
    found: set[str] = set()
    ran = 0
    for k in range(int(trials)):
        C = max(int(t.min_channels), 1 + int(rng.integers(0, 3)))
        h = int(rng.integers(1, 97))
        N = max(int(rng.integers(128, 1025)), int(t.min_length)) + h
        L = N - h
        flat = C == 1 and bool(rng.integers(0, 2))
        S = _leak_series(rng, C, N)
        miss = rng.random((C, L)) < float(rng.uniform(0.0, 0.3))
        if k % 4 != 3:
            # most trials: gaps in the older history only (a usable recent
            # suffix, so the kept draw is usually the first); every 4th trial
            # scatters them over the whole history (history_short redraws,
            # the redraw path itself under test)
            miss[:, (3 * L) // 4:] = False
        S[:, :L][miss] = np.nan
        parts = [S]
        for _j in range(3):
            hp = int(rng.integers(1, 2 * h + 2))
            parts.append(_leak_series(rng, C, L + hp))
        subs = []
        for kind in range(3):
            subs.append([np.concatenate([Y[:, :L], _substitute(Y[:, L:], Y[:, :L], kind, rng)],
                                        axis=1) for Y in parts])
        mfh = mfhs[(k + k // 4) % len(mfhs)]      # both rules on both gap kinds
        tseed = hmac_hex(b"cascade-aug-leak-test/2", seed, k)

        def run(series, _L=L, _mfh=mfh, _tseed=tseed, _flat=flat):
            ws = [_window(f"leak/{i}", f"s{i}", Y, _L, _flat and i == 0)
                  for i, Y in enumerate(series)]
            calls: list = []
            trace: list = []
            tt = _traced(t, _L, calls)
            out = build_copies([ws[0]], transforms=[{"name": t.name, "seed": _tseed}],
                               registry_of={t.name: tt}, seed=_tseed, n_per=1,
                               horizon_of=lambda w: int(np.shape(w["target"])[-1]),
                               max_history=None, min_finite_history=_mfh,
                               max_draws=int(max_draws), dataset_key=lambda w: ("leaktest",),
                               series_id=lambda w: w["series_id"], partners=ws,
                               label="leak", levels="history", trace=trace)
            return out, trace, calls

        base = run(parts)
        if base[0]:
            ran += 1
        for sub in subs:
            why = _invariance_diff(base, run(sub))
            if why is not None:
                found.add(why)
                if stop_first:
                    return [why]
    if ran == 0:
        found.add("no_copy")
    return sorted(found)


def target_invariance_set(ts: Sequence[Transform], *, trials: int = 32, seed: int = 20270101,
                          n_parents: int = 8,
                          min_finite_history: Sequence[int] = LEAK_TEST_MIN_FINITE_HISTORY,
                          max_draws: int = LEAK_TEST_MAX_DRAWS, stop_first: bool = False
                          ) -> list[str]:
    """:func:`target_invariance` for a MULTI-transform build (review P0
    follow-up, 2027-01-01): one seed's :func:`build_copies` over ``ts``
    together, on ``n_parents`` same-dataset parents (each the others'
    partner), per-transform quota the production one (ceil(parents / k),
    :func:`cascade.shared.disguise_hidden.build`) or 1 (the cap binds), once
    on the originals and once per target substitution of EVERY parent (the
    three :func:`_substitute` kinds, plus all-zero targets on a random
    subset, which target checks drop). The parent-to-transform assignment
    (``"assignment"``) and everything :func:`target_invariance` compares
    must be identical; a target-check drop may only remove a copy.
    Returns the sorted violated :data:`INVARIANCE_CODES` (empty =
    invariant)."""
    ts = list(ts)
    if not ts:
        return []
    names = [t.name for t in ts]
    if len(set(names)) != len(names):
        raise ValueError("target_invariance_set: transform names must be unique")
    rng = np.random.default_rng(seed)
    mfhs = [int(m) for m in min_finite_history] or [LEAK_TEST_MIN_FINITE_HISTORY[0]]
    found: set[str] = set()
    ran = 0
    P = max(2, int(n_parents))
    for k in range(int(trials)):
        C = max(max(int(t.min_channels) for t in ts), 1 + int(rng.integers(0, 3)))
        h = int(rng.integers(1, 97))
        N = max(int(rng.integers(128, 1025)), max(int(t.min_length) for t in ts)) + h
        L = N - h
        parts = []
        for _j in range(P):
            Y = _leak_series(rng, C, N)
            miss = rng.random((C, L)) < float(rng.uniform(0.0, 0.3))
            if k % 4 != 3:
                miss[:, (3 * L) // 4:] = False
            Y[:, :L][miss] = np.nan
            parts.append(Y)
        subs = []
        for kind in range(3):
            subs.append([np.concatenate([Y[:, :L], _substitute(Y[:, L:], Y[:, :L], kind, rng)],
                                        axis=1) for Y in parts])
        zero = rng.random(P) < 0.5
        subs.append([np.concatenate([Y[:, :L], np.zeros_like(Y[:, L:]) if z else Y[:, L:]],
                                    axis=1) for Y, z in zip(parts, zero, strict=True)])
        mfh = mfhs[(k + k // 4) % len(mfhs)]
        n_per = 1 if k % 2 else -(-P // len(ts))
        seed_hex = hmac_hex(b"cascade-aug-leak-test/set", seed, k)
        spec = [{"name": n, "seed": hmac_hex(b"cascade-aug-leak-test/set", seed, k, n)}
                for n in names]

        def run(series, _L=L, _mfh=mfh, _n=n_per, _seed=seed_hex, _spec=spec):
            ws = [_window(f"leak/{i}", f"s{i}", Y, _L, False) for i, Y in enumerate(series)]
            calls: list = []
            trace: list = []
            reg = {t.name: _traced(t, _L, calls) for t in ts}
            out = build_copies(ws, transforms=_spec, registry_of=reg, seed=_seed, n_per=_n,
                               horizon_of=lambda w: int(np.shape(w["target"])[-1]),
                               max_history=None, min_finite_history=_mfh,
                               max_draws=int(max_draws), dataset_key=lambda w: ("leaktest",),
                               series_id=lambda w: w["series_id"], partners=ws,
                               label="leak", levels="history", trace=trace)
            return out, trace, calls

        base = run(parts)
        if base[0]:
            ran += 1
        for sub in subs:
            why = _invariance_diff(base, run(sub))
            if why is not None:
                found.add(why)
                if stop_first:
                    return [why]
    if ran == 0:
        found.add("no_copy")
    return sorted(found)


def _sub_target(w: Mapping, kind: int, rng: np.random.Generator, zero: bool) -> dict:
    hist = np.asarray(w["history"], dtype=np.float64)
    tgt = np.asarray(w["target"], dtype=np.float64)
    flat = tgt.ndim == 1
    H, Y = (hist.reshape(1, -1), tgt.reshape(1, -1)) if flat else (hist, tgt)
    Y2 = np.zeros_like(Y) if zero else _substitute(Y, H, kind, rng)
    return {**w, "target": Y2[0] if flat else Y2}


def builder_invariance(build: Callable[[list], Sequence[Mapping]],
                       make_parents: Callable[[np.random.Generator], list], *,
                       trials: int = 8, seed: int = 20270101, stop_first: bool = False
                       ) -> list[str]:
    """:func:`target_invariance_set`'s rule on ANY copy builder (review P0
    follow-up, 2027-01-01: the public-family paths, lane D disguise families,
    lane D aug guard, lane B augment): ``build(windows)`` returns copies with
    ``"parent"``, ``"aug_family"`` and ``"history"``; ``make_parents(rng)``
    the parents. Each trial builds once on the parents and once per target
    substitution of EVERY parent (the three :func:`_substitute` kinds, and
    all-zero targets on a random subset, which target checks drop). A
    substituted build may only LOSE copies: every (parent, family) copy it
    makes must be one the original build made (``"assignment"``) with the
    same history (``"history"``). ``"no_copy"`` when no trial built any."""
    rng = np.random.default_rng(seed)
    found: set[str] = set()
    ran = 0
    for _k in range(int(trials)):
        ws = make_parents(rng)
        base = {(str(w["parent"]), str(w["aug_family"])): w for w in build(list(ws))}
        ran += bool(base)
        subs = [[_sub_target(w, kind, rng, False) for w in ws] for kind in range(3)]
        zero = rng.random(len(ws)) < 0.5
        subs.append([_sub_target(w, 0, rng, bool(z)) if z else dict(w)
                     for w, z in zip(ws, zero, strict=True)])
        for sub in subs:
            why = None
            for c in build(sub):
                v = base.get((str(c["parent"]), str(c["aug_family"])))
                if v is None:
                    why = "assignment"
                    break
                if not np.array_equal(np.asarray(v["history"]), np.asarray(c["history"]),
                                      equal_nan=True):
                    why = "history"
                    break
            if why is not None:
                found.add(why)
                if stop_first:
                    return [why]
    if ran == 0:
        found.add("no_copy")
    return sorted(found)


def history_only(transforms: Mapping[str, Transform], names: Sequence[str]) -> None:
    """Owner 2026-12-29 (the hidden disguises): refuse any transform that does
    not DECLARE history-only levels (``"history_levels": True``: every
    data-dependent level from the history, so a disguised history never
    carries the target). Raises :class:`PrivateDirError` naming only the
    transform's position (private names never reach a log)."""
    for i, n in enumerate(names):
        t = transforms.get(n)
        if t is None:
            raise PrivateDirError(f"hidden transform #{i} is not in the registry")
        if not t.history_levels:
            raise PrivateDirError(f"hidden transform #{i} does not declare history_levels "
                                  f"(refused: its levels may read the target)")


def pool_tags(reg: PrivateRegistry) -> dict[str, str]:
    """Each private transform's eligibility pool (module docstring, THE
    ELIGIBILITY POOLS): its manifest :data:`POOL_KEY`, :data:`MAIN_POOL`
    when the key is absent (or the transform has no manifest entry), ``""``
    for any value outside :data:`POOLS` (fail closed: in no pool). Box and
    our own eval host only."""
    man = reg.manifest.get("transforms") or {}
    out = {}
    for n in reg.transforms:
        e = man.get(n)
        if not isinstance(e, Mapping) or POOL_KEY not in e:
            out[n] = MAIN_POOL
            continue
        v = e.get(POOL_KEY)
        out[n] = v if isinstance(v, str) and v in POOLS else ""
    return out


def pool_tagged(reg: PrivateRegistry) -> bool:
    """Whether any manifest entry carries :data:`POOL_KEY` (the pools are
    then in force and a hidden spec records it, :func:`pool_commitment`)."""
    man = reg.manifest.get("transforms") or {}
    return any(isinstance(e, Mapping) and POOL_KEY in e for e in man.values())


def bad_pool_tags(reg: PrivateRegistry) -> list[str]:
    """The public labels (never names) of the transforms whose
    :data:`POOL_KEY` is not one of :data:`POOLS` (in no pool)."""
    return sorted(public_label(n) for n, p in pool_tags(reg).items() if p == "")


def disguise_pool(reg: PrivateRegistry, rule) -> list[str]:
    """The private transforms the hidden disguises of an ORDINARY duel may
    draw (owner 2026-12-29): admitted as FAIR (:func:`admitted`, the honest
    panel's entry test) AND declared history-only (a transform that leaks,
    e.g. a whole-window spectrum change, does not declare it and never
    enters) AND (owner 2027-01-01, review P0) in the ``"main"`` pool
    (:func:`pool_tags`; an untagged entry is main): a ``"challenge"`` or
    ``"reserve"`` transform is never drawn here."""
    tags = pool_tags(reg)
    return [n for n in admitted(reg, rule) if reg.transforms[n].history_levels
            and tags.get(n) == MAIN_POOL]


def pool_commitment(salt: bytes, *, lane: str, registry_sha256: str,
                    pool: Sequence[str]) -> str:
    """A salted one-way commitment to the eligible set a draw came from
    (:data:`POOL_RULE`): ``HMAC(salt, POOL_TAG:lane:registry sha:sorted
    names)``. A replay on the box recomputes it; it reveals neither a name
    nor the pool's membership."""
    return hmac_hex(salt, POOL_TAG, lane, registry_sha256,
                    ",".join(sorted(set(str(n) for n in pool))))


def hidden_draws(salt: bytes, *, tag: str, block_hash: str, pool: Sequence[str], k: int,
                 seeds: int) -> list[dict]:
    """``seeds`` independent salted draws of ``k`` transforms each from
    ``pool`` (seed ``i`` uses tag ``<tag>#<i>``; seed 0 is the settlement's
    own): ``[{"index", "seed" (the parent order), "transforms": [{"name",
    "seed", "set"}]}]``. Box only (the salt never leaves it)."""
    out = []
    for i in range(int(seeds)):
        t = f"{tag}#{i}"
        names = draw_transforms(salt, tag=t, block_hash=block_hash, pool=pool, k=k)
        out.append({"index": i, "seed": settlement_seed(salt, tag=t, block_hash=block_hash),
                    "transforms": [{"name": n, "set": "main",
                                    "seed": transform_seed(salt, tag=t, block_hash=block_hash,
                                                           name=n)} for n in names]})
    return out


def categories(reg: PrivateRegistry) -> dict[str, str]:
    """Each private transform's manifest category (:data:`CATEGORY_KEY`;
    ``""`` when absent or not a string). Box and our own eval host only."""
    man = reg.manifest.get("transforms") or {}
    out = {}
    for n in reg.transforms:
        e = man.get(n)
        c = e.get(CATEGORY_KEY) if isinstance(e, Mapping) else None
        out[n] = c if isinstance(c, str) else ""
    return out


def strata_draw(salt: bytes, *, tag: str, block_hash: str, pool: Sequence[str],
                strata: Sequence[str], category_of: Mapping[str, str]
                ) -> tuple[list[str], dict[str, int]]:
    """One seed's stratified draw (owner 2026-12-31 / 2027-01-01): one
    transform per slot of ``strata`` from ``pool`` (sorted first), without
    replacement across slots, from ``HMAC(salt, tag:block_hash:strata)``. The
    slot-to-category assignment is first shuffled by the same generator (the
    mixture's order is not fixed); the named categories' slots then draw in
    slot order, then the ``"any"`` slots and every slot whose category has no
    transform left (the fallback), also in slot order. ``(names in slot
    order, {category: fallback count})``; ``([], {})`` when the pool is too
    small (the caller refuses that first)."""
    from .disguise import ANY_CATEGORY

    names = sorted(set(str(n) for n in pool))
    k = len(strata)
    if k <= 0 or k > len(names):
        return [], {}
    rng = _rng_of_hex(hmac_hex(salt, tag, block_hash, "strata"))
    slots = [str(strata[int(i)]) for i in rng.permutation(k)]
    left = list(names)
    out: list[str] = [""] * k
    fell: dict[str, int] = {}
    rest = []
    for j, c in enumerate(slots):
        cand = [] if c == ANY_CATEGORY else [n for n in left if category_of.get(n) == c]
        if not cand:
            if c != ANY_CATEGORY:
                fell[c] = fell.get(c, 0) + 1
            rest.append(j)
            continue
        out[j] = cand[int(rng.integers(len(cand)))]
        left.remove(out[j])
    for j in rest:
        out[j] = left[int(rng.integers(len(left)))]
        left.remove(out[j])
    return out, fell


def hidden_strata_draws(salt: bytes, *, tag: str, block_hash: str, pool: Sequence[str],
                        strata: Sequence[str], category_of: Mapping[str, str], seeds: int
                        ) -> tuple[list[dict], dict[str, int]]:
    """:func:`hidden_draws` with the stratified draw (:func:`strata_draw`)
    per seed in place of the uniform one: the same seeds, the same
    ``[{"index", "seed", "transforms": [{"name", "seed", "set"}]}]`` shape
    (``k = len(strata)``), plus the fallback counts summed over the seeds
    (categories only, never a name). Box only."""
    out, fell = [], {}
    for i in range(int(seeds)):
        t = f"{tag}#{i}"
        names, f = strata_draw(salt, tag=t, block_hash=block_hash, pool=pool, strata=strata,
                               category_of=category_of)
        for c, n in f.items():
            fell[c] = fell.get(c, 0) + n
        out.append({"index": i, "seed": settlement_seed(salt, tag=t, block_hash=block_hash),
                    "transforms": [{"name": n, "set": "main",
                                    "seed": transform_seed(salt, tag=t, block_hash=block_hash,
                                                           name=n)} for n in names]})
    return out, fell


def admitted(reg: PrivateRegistry, rule) -> list[str]:
    """The private transforms that may enter the held-back / main pool: in
    the directory AND their manifest entry test passes ``rule``."""
    man = reg.manifest.get("transforms") or {}
    return [n for n in sorted(reg.transforms) if entry_passes(man.get(n), rule)]


# ── the salt and the salted draw ────────────────────────────────────────────


def load_salt(env: Mapping[str, str] | None = None) -> bytes:
    """The private salt from :data:`SALT_ENV` (hex of at least
    :data:`MIN_SALT_BYTES` bytes, or a raw string of at least that many
    bytes). :class:`SaltError` (without the value) when missing or short."""
    raw = (os.environ if env is None else env).get(SALT_ENV) or ""
    raw = raw.strip()
    if not raw:
        raise SaltError(f"{SALT_ENV} is not set")
    try:
        b = bytes.fromhex(raw)
    except ValueError:
        b = raw.encode()
    if len(b) < MIN_SALT_BYTES:
        raise SaltError(f"{SALT_ENV} is shorter than {MIN_SALT_BYTES} bytes")
    return b


def salt_id(salt: bytes) -> str:
    """A short one-way id of the salt (which salt a record was drawn with)."""
    return hashlib.sha256(b"cascade-aug-salt-id/1\0" + bytes(salt)).hexdigest()[:12]


def hmac_hex(salt: bytes, *parts) -> str:
    return hmac.new(bytes(salt), ":".join(str(p) for p in parts).encode(),
                    hashlib.sha256).hexdigest()


def _rng_of_hex(h: str) -> np.random.Generator:
    return np.random.default_rng(int(h[:16], 16))


def draw_transforms(salt: bytes, *, tag: str, block_hash: str, pool: Sequence[str], k: int
                    ) -> list[str]:
    """The settlement's ``k`` transforms from ``pool`` (sorted first), drawn
    without replacement from ``HMAC(salt, tag:block_hash:draw)``."""
    names = sorted(set(str(n) for n in pool))
    k = min(int(k), len(names))
    if k <= 0:
        return []
    rng = _rng_of_hex(hmac_hex(salt, tag, block_hash, "draw"))
    return [names[int(i)] for i in rng.choice(len(names), size=k, replace=False)]


def transform_seed(salt: bytes, *, tag: str, block_hash: str, name: str) -> str:
    """The settlement's seed of one transform (hex), ``HMAC(salt,
    tag:block_hash:seed:name)``: the copies' settings come from it."""
    return hmac_hex(salt, tag, block_hash, "seed", name)


def settlement_seed(salt: bytes, *, tag: str, block_hash: str) -> str:
    """The settlement's parent-order seed (hex)."""
    return hmac_hex(salt, tag, block_hash, "parents")


def copy_rng(seed_hex: str, parent_id: str, name: str) -> np.random.Generator:
    """One copy's generator: ``sha256(seed:parent:name)`` (no salt needed:
    the seed is already salted)."""
    h = hashlib.sha256(f"{seed_hex}:{parent_id}:{name}".encode()).hexdigest()
    return _rng_of_hex(h)


# ── one copy, and a settlement's copies ─────────────────────────────────────


def apply_checked(t: Transform, S: np.ndarray, rng: np.random.Generator,
                  pool: Sequence[np.ndarray] = (), hist_len: int | None = None
                  ) -> tuple[np.ndarray | None, object]:
    """One draw of ``t`` on the whole series ``S``, with the framework's NaN
    rule (module docstring). ``(None, why)`` when the draw is unusable.
    ``hist_len`` reaches ``t.fn`` only when ``t.history_levels``."""
    kw = {"hist_len": int(hist_len)} if hist_len is not None and t.history_levels else {}
    try:
        X, rec = t.fn(np.array(S, dtype=np.float64, copy=True), rng, pool, **kw)
    except Exception as e:  # noqa: BLE001 — a plugin fault is a failed draw
        return None, f"raised {type(e).__name__}"
    X = np.asarray(X, dtype=np.float64)
    if X.shape != S.shape:
        return None, "shape"
    if not t.needs_pool:
        X = np.where(np.isfinite(S), X, np.nan)
    if np.isinf(X).any():
        return None, "nonfinite"
    return X, rec


def make_copy(t: Transform, S: np.ndarray, L: int, rng: np.random.Generator,
              pool: Sequence[np.ndarray] = (), *, min_finite_history: int, max_draws: int,
              levels: str = "history", trace: list | None = None
              ) -> tuple[np.ndarray, np.ndarray, object] | None:
    """:func:`.aug_transforms.make_copy` for any registered transform:
    ``(history, target, rec)`` or None after ``max_draws`` failed draws (or
    a ``levels="history"`` draw dropped on its target). ``trace`` (the
    invariance check, :func:`target_invariance`; None in production): gets
    ``("eligible", bool)`` then one ``(action, why)`` per attempt, action
    ``failed`` / ``redraw`` / ``drop`` / ``keep``, and ``("exhausted", "")``
    when the draws ran out. The decisions are the same with or without it."""
    hl = T.level_len(levels, L)
    if not t.applies(S, len(pool)):
        if trace is not None:
            trace.append(("eligible", False))
        return None
    if trace is not None:
        trace.append(("eligible", True))
    for _ in range(int(max_draws)):
        X, rec = apply_checked(t, S, rng, pool, hl)
        if X is None:
            if trace is not None:
                trace.append(("failed", str(rec)))
            continue
        bad = T.copy_problem(X, S, L, min_finite_history, levels)
        if bad is not None:
            if trace is not None:
                trace.append((str(bad[0]), str(bad[1])))
            if bad[0] == "drop":
                return None
            continue
        if trace is not None:
            trace.append(("keep", ""))
        hist = X[:, :L]
        return hist[:, T._first_observed(hist):].copy(), X[:, L:].copy(), rec
    if trace is not None:
        trace.append(("exhausted", ""))
    return None


def parent_rank(seed_hex: str, window_id: str) -> str:
    return hashlib.sha256(f"{seed_hex}:parent:{window_id}".encode()).hexdigest()


def build_copies(parents: Sequence[Mapping], *, transforms: Sequence[Mapping],
                 registry_of: Mapping[str, Transform], seed: str, n_per: int,
                 horizon_of: Callable[[Mapping], int | None], max_history: int | None,
                 min_finite_history: int, max_draws: int, dataset_key: Callable,
                 series_id: Callable, partners: Sequence[Mapping] | None = None,
                 label: str = "augx", levels: str = "history",
                 require_history_levels: bool = False, trace: list | None = None
                 ) -> list[dict]:
    """A settlement's adaptive copies. ``transforms``: ``[{"name", "seed",
    "set"}]`` (the salted draw, :func:`draw_transforms` /
    :func:`transform_seed`). Every parent gives at most ONE copy (no parent
    is shown under two disguises); the parents are taken in
    :func:`parent_rank` order and each goes to the transform with the
    fewest copies so far that can copy it (ties in ``transforms`` order),
    until every transform has ``n_per`` or the parents run out. A parent
    moves on to the next transform only on a history-determined miss (the
    transform does not apply, or its draws ran out); a draw DROPPED on its
    target (:func:`.aug_transforms.target_problem`) ends the parent's copy
    and counts toward that transform's ``n_per`` (review P0 follow-up,
    2027-01-01: the assignment never depends on a target). Pool
    transforms take their partners from ``partners`` (default the parents):
    other series of the same dataset and channel count, never the parent's
    own series. Deterministic in its inputs. Window id
    ``<label>|<parent id>|<name>``. ``levels``: :func:`make_copy`'s.
    ``require_history_levels`` (the hidden disguises): every transform must
    declare history-only levels (:func:`history_only`), else nothing is
    built. ``trace`` (the invariance check; None in production) gets one
    ``(parent id, name, make_copy trace)`` per copy attempt, and ``(parent
    id, None, [("cut", False)])`` for a parent with no usable cut."""
    ts = [(str(d["name"]), str(d["seed"]), str(d.get("set") or "main")) for d in transforms]
    for n, _s, _set in ts:
        if n not in registry_of:
            raise ValueError(f"unknown augmentation transform {n!r}")
    if require_history_levels and levels != "history":
        raise ValueError("history-only transforms need levels=\"history\"")
    if levels == "history":
        # owner review 2026-12-29: a history-level build REFUSES any transform
        # that does not declare (and pass the load test for) history levels
        history_only(registry_of, [n for n, _s, _set in ts])
    groups: dict[tuple, list[Mapping]] = {}
    for w in sorted(partners if partners is not None else parents,
                    key=lambda w: str(w["window_id"])):
        c = T.channels(w)
        if c is not None:
            groups.setdefault((*dataset_key(w), c), []).append(w)
    count = {n: 0 for n, _s, _set in ts}
    out: list[dict] = []
    for p in sorted(parents, key=lambda w: parent_rank(seed, str(w["window_id"]))):
        if all(count[n] >= int(n_per) for n in count):
            break
        pid = str(p["window_id"])
        got = T.window_series(p, horizon_of(p), max_history)
        if got is None:
            if trace is not None:
                trace.append((pid, None, [("cut", False)]))
            continue
        S, L = got
        sid = series_id(p)
        pool = T.WindowPool([q for q in groups.get((*dataset_key(p), int(S.shape[0])), ())
                             if series_id(q) != sid], max_history)
        order = sorted(range(len(ts)), key=lambda i: (count[ts[i][0]], i))
        for i in order:
            name, tseed, tset = ts[i]
            if count[name] >= int(n_per):
                continue
            t = registry_of[name]
            ev: list = []
            made = make_copy(t, S, L, copy_rng(tseed, pid, name),
                             pool if t.needs_pool else (),
                             min_finite_history=min_finite_history, max_draws=max_draws,
                             levels=levels, trace=ev)
            if trace is not None:
                trace.append((pid, name, ev))
            if made is None:
                if ev and ev[-1][0] == "drop":
                    # review P0 follow-up (2027-01-01): a TARGET-check drop
                    # ends this parent's copy for this seed and uses the
                    # transform's slot, so neither which transform disguises
                    # a parent nor the later parents' assignment can depend on
                    # a target; only a history-determined miss (not
                    # applicable, draws exhausted) moves on to the next
                    count[name] += 1
                    break
                continue
            hist, tgt, _rec = made
            if np.ndim(p["history"]) == 1:
                hist, tgt = hist[0], tgt[0]
            keep = {k: v for k, v in p.items() if k not in ("window_id", "history", "target")}
            out.append({**keep, "window_id": f"{label}|{pid}|{name}", "parent": pid,
                        "aug_family": name, "aug_set": tset, "history": hist, "target": tgt})
            count[name] += 1
            break
    out.sort(key=lambda w: w["window_id"])
    return out


__all__ = ["CATEGORY_KEY", "CHALLENGE_POOL", "MAIN_POOL", "MANIFEST_NAME", "MANIFEST_SCHEMA",
           "MIN_SALT_BYTES", "POOLS", "POOL_KEY", "POOL_RULE", "POOL_TAG", "PUBLIC",
           "REGISTRY_SCHEMA", "RESERVE_POOL", "SALT_ENV", "PrivateDirError", "PrivateRegistry",
           "SaltError", "Transform", "admitted", "apply_checked", "bad_pool_tags", "build_copies",
           "categories", "copy_rng", "pool_commitment", "pool_tagged", "pool_tags",
           "dir_sha256", "INVARIANCE_CODES", "LEAK_TEST_MAX_DRAWS",
           "LEAK_TEST_MIN_FINITE_HISTORY", "leaks_target", "target_invariance",
           "target_invariance_set", "builder_invariance", "disguise_pool",
           "draw_transforms", "entry_passes",
           "hidden_draws", "hidden_strata_draws", "history_only", "hmac_hex", "load_private",
           "load_salt", "make_copy", "parent_rank", "public_label", "registry", "salt_id",
           "scrub_names", "settlement_seed", "strata_draw", "transform_seed"]
