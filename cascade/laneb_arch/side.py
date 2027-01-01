"""Lane B Track A side-information channel (owner 2026-12-09), opt-in with the
``laneb-arch/2`` entry format. numpy + stdlib only: the box builds the side
REQUEST, the pod's trusted harness computes the features from it
(:mod:`.encoders` for the pinned text / vision models; :func:`graph_features`
and :func:`calendar_features` here, pure numpy). Miner code never runs an
encoder: it receives the encoders' OUTPUTS next to ``(z, mask)`` as
``model(z, mask=..., with_parameters=True, side={channel: tensor})``, only
for the channels its ``entry.json`` declares. Encoder weights live on the pod
(pinned by sha256) and never count against the miner's parameter cap.

Channels (``SIDE_SCHEMA``):

* ``calendar/1`` — per model-input step ``(B, L_in, 9)``: sin/cos of hour of
  day, day of week, day of year and minute of hour, plus a ``known`` flag.
  A deterministic function of the window's forecast origin ``anchor_ts``
  (its first target timestamp: the cut, no target value) and the step its
  ``freq`` implies; history steps are ``anchor - k * step``, future steps
  ``anchor + k * step`` on the regular grid (the real target timestamps are
  never read). Unknown origin / frequency (the public half) = all zero.
* ``text/1`` — ``(B, D_text)``: a pinned small text encoder over a canonical
  LEAK-SAFE metadata string (:func:`meta_text`): live windows
  ``domain / feed / column / source / freq``; the public half only
  ``domain / freq`` (REVIEW 2026-12-09 §3: names on the public half make
  memorising public targets trivial).
* ``vision/1`` — ``(B, D_vision)``: a pinned small vision encoder over the
  series-as-image of the HISTORY only (:func:`series_image`, a Gramian
  angular summation field of the history tail).
* ``graph/1`` — ``(B, 48)``: a parameter-free graph encoder (SGC
  propagation, :func:`graph_features`) over a cohort of the job's windows
  whose cut times are IDENTICAL (:func:`assign_cohorts`); a cohort with
  misaligned cuts is refused (:class:`SideLeak`), so no member's history
  can carry another member's target period.

Every feature is computed ONCE per job and handed byte-identically to the
arch king and the entry (the lane D king ignores it). Nothing here reads a
window's target: the request is built from ``history``, ``min_target_ts``
(= the cut) and metadata only.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence

import numpy as np

SIDE_SCHEMA = "laneb-side/1"
CALENDAR, TEXT, VISION, GRAPH = "calendar/1", "text/1", "vision/1", "graph/1"
CHANNELS = (CALENDAR, TEXT, VISION, GRAPH)
ENCODED = (TEXT, VISION)                 # channels backed by pinned encoder weights
CALENDAR_DIM = 9
GRAPH_DIM = 48
GRAPH_VERSION = "sgc-paa16-corr-k8/1"
IMAGE_SIZE = 256              # = SigLIP 2 naflex 16 x 16 patches (encoders.siglip_inputs)
TEXT_MAX_CHARS = 256
PLACEHOLDER = "TODO-pin-on-pod"
LIVE_TEXT_FIELDS = ("domain", "feed", "column", "source", "freq")
PUBLIC_TEXT_FIELDS = ("domain", "freq")

# The pinned encoders (owner 2026-12-09: Qwen3-Embedding-0.6B for text,
# SigLIP 2 base / naflex for vision; both Apache-2.0, ungated). The sha256
# of every file is pinned (2026-12-10, lane B e2e pod) — weights are never
# downloaded on the box. Each is a stock ``transformers`` architecture (transformers is pinned
# in uv.lock), loaded with ``local_files_only=True, trust_remote_code=False``
# from the pod cache. ``pooling`` selects the read-out in :mod:`.encoders`.
DEFAULT_ENCODERS: dict[str, dict] = {
    TEXT: {"repo": "Qwen/Qwen3-Embedding-0.6B", "params": "0.6B",
           "license": "Apache-2.0", "dim": 1024, "pooling": "last_token",
           # pinned 2026-12-10 on the lane B e2e pod, HF revision 97b0c614be4d
           "revision": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
           "files": {
               "config.json": "b5bf1f51fc45be473a54718cef92448d90a1be001bf9b9a44b8c7f10a19feaa9",
               "model.safetensors":
                   "0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd",
               "tokenizer.json":
                   "def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a",
               "tokenizer_config.json":
                   "253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0",
               "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
               "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5"}},
    VISION: {"repo": "google/siglip2-base-patch16-naflex", "params": "0.4B (vision tower used)",
             "license": "Apache-2.0", "dim": 768, "pooling": "siglip_image",
             # pinned 2026-12-10 on the lane B e2e pod, HF revision b53b807d3a2d
             "revision": "b53b807d3a2d5e2b3911292f2d69e5341cdc064c",
             "files": {
                 "config.json": "c0b8c2e7f0527b0bea1b1d9abe0381c0f294352df92439c54590b8420e539118",
                 "model.safetensors":
                     "ac5f28bbdf92c0c1696ccbd3ce716426049cd67ad8045b66d0d938b0f9c8bbec",
                 "preprocessor_config.json":
                     "1125703e5446d5b6ff4d5893a33bac128cdd21dc12e3dad2469a648fb0ae3bf7"}},
    GRAPH: {"repo": "", "params": "0 (parameter-free SGC, repo code)", "license": "repo",
            "dim": GRAPH_DIM, "version": GRAPH_VERSION, "files": {}},
}


# Read-outs :mod:`.encoders` implements per encoded channel.
POOLINGS: dict[str, tuple[str, ...]] = {TEXT: ("last_token", "mean"),
                                        VISION: ("siglip_image", "cls")}


class SideLeak(ValueError):
    """A side request that could carry target-period information (refused,
    our fault: the job hard-fails, nothing is judged)."""


_HEX64 = re.compile(r"[0-9a-f]{64}")


def encoder_pin_problems(channel: str, pin: Mapping) -> list[str]:
    """Why ``pin`` (one :data:`DEFAULT_ENCODERS`-shaped record) is not
    usable for ``channel``; ``[]`` when every file is pinned by sha256."""
    if channel not in ENCODED:
        return []
    out = []
    if not str(pin.get("repo") or ""):
        out.append(f"{channel}: no encoder repo")
    files = pin.get("files") or {}
    if not isinstance(files, Mapping) or not files:
        out.append(f"{channel}: no pinned files")
        return out
    for name, sha in files.items():
        if not isinstance(sha, str) or not _HEX64.fullmatch(sha):
            out.append(f"{channel}: {name} is not pinned (sha256 {sha!r}; pod-time TODO)")
    if not isinstance(pin.get("dim"), int) or int(pin["dim"]) <= 0:
        out.append(f"{channel}: dim must be a positive integer")
    allowed = POOLINGS.get(channel, ())
    if str(pin.get("pooling") or "") not in allowed:
        out.append(f"{channel}: pooling {pin.get('pooling')!r} not in {list(allowed)}")
    return out


def pins_digest(pins: Mapping) -> str:
    """sha256 of the canonical encoder pins (recorded on every row that used
    a side channel)."""
    return hashlib.sha256(json.dumps(pins, sort_keys=True, separators=(",", ":"))
                          .encode()).hexdigest()


# ── time grid (calendar/1) ──────────────────────────────────────────────────

_UNIT_SECONDS = {"s": 1, "S": 1, "sec": 1, "min": 60, "T": 60, "h": 3600, "H": 3600,
                 "D": 86400, "d": 86400, "B": 86400, "W": 604800, "M": 2629746,
                 "MS": 2629746, "ME": 2629746, "Q": 7889238, "QS": 7889238, "QE": 7889238,
                 "A": 31556952, "Y": 31556952, "YS": 31556952, "YE": 31556952}
_FREQ = re.compile(r"^\s*(?P<n>[0-9]{0,4})\s*(?P<u>[A-Za-z]{1,4})(?:-[A-Za-z]{3})?\s*$")


def step_seconds(freq: str | None) -> int:
    """Seconds per step of a pandas-style ``freq`` (``"5min"``, ``"H"``,
    ``"D"``, ``"W-SUN"``...); 0 when unknown (the calendar is then off)."""
    m = _FREQ.match(str(freq or ""))
    if not m:
        return 0
    unit = _UNIT_SECONDS.get(m.group("u"))
    if unit is None:
        return 0
    n = int(m.group("n") or 1)
    return n * unit if n > 0 else 0


def calendar_features(anchor_ts: int, step_s: int, n_hist: int, n_future: int) -> np.ndarray:
    """``(n_hist + n_future, 9)`` float32 calendar features on the regular
    grid around the forecast origin ``anchor_ts`` (history step ``i`` is
    ``anchor - (n_hist - i) * step``, future step ``k`` is ``anchor + k *
    step``). Pure function of its four arguments: no value, no real target
    timestamp. ``anchor_ts <= 0`` or ``step_s <= 0`` -> zeros (unknown)."""
    n = int(n_hist) + int(n_future)
    out = np.zeros((n, CALENDAR_DIM), dtype=np.float32)
    if int(anchor_ts) <= 0 or int(step_s) <= 0 or n <= 0:
        return out
    k = np.arange(-int(n_hist), int(n_future), dtype=np.int64)
    t = int(anchor_ts) + k * int(step_s)
    sod = np.mod(t, 86400).astype(np.float64)
    dow = np.mod(t // 86400 + 3, 7).astype(np.float64)          # 1970-01-01 was a Thursday
    doy = np.mod(t, 31556952).astype(np.float64) / 86400.0
    moh = np.mod(t, 3600).astype(np.float64)
    tau = 2.0 * math.pi
    cols = [np.sin(tau * sod / 86400), np.cos(tau * sod / 86400),
            np.sin(tau * dow / 7), np.cos(tau * dow / 7),
            np.sin(tau * doy / 365.2425), np.cos(tau * doy / 365.2425),
            np.sin(tau * moh / 3600), np.cos(tau * moh / 3600), np.ones(n)]
    out[:] = np.stack(cols, axis=1).astype(np.float32)
    return out


# ── text/1 ──────────────────────────────────────────────────────────────────


def _clean(v) -> str:
    s = re.sub(r"\s+", " ", str(v or "")).strip()
    return s[:64]


def meta_text(w: Mapping, *, public: bool) -> str:
    """The canonical metadata string the text encoder sees. Only the
    whitelisted name fields are read (never values, timestamps, panel or
    series ids); the public half keeps ``domain`` and ``freq`` only."""
    fields = PUBLIC_TEXT_FIELDS if public else LIVE_TEXT_FIELDS
    parts = [f"{k}: {_clean(w.get(k))}" for k in fields if _clean(w.get(k))]
    return "; ".join(parts)[:TEXT_MAX_CHARS]


# ── vision/1 ────────────────────────────────────────────────────────────────


def series_image(history, size: int = IMAGE_SIZE) -> np.ndarray:
    """``(3, size, size)`` float32 Gramian angular summation field of the
    HISTORY tail (the last ``size`` points, channel 0 of a multichannel
    window), min-max scaled to [-1, 1]; missing points are carried forward
    (zero before the first finite point). A function of the history only."""
    a = np.asarray(history, dtype=np.float64)
    if a.ndim == 2:
        a = a[0]
    a = a.reshape(-1)[-int(size):]
    x = np.zeros(int(size), dtype=np.float64)
    if a.size:
        v = a.copy()
        fin = np.isfinite(v)
        if fin.any():
            last = 0.0
            for i in range(v.size):
                if fin[i]:
                    last = v[i]
                else:
                    v[i] = last
            lo, hi = float(np.min(v)), float(np.max(v))
            v = (2.0 * (v - lo) / (hi - lo) - 1.0) if hi > lo else np.zeros_like(v)
        else:
            v = np.zeros_like(v)
        x[-v.size:] = np.clip(v, -1.0, 1.0)
    phi = np.arccos(x)
    g = np.cos(phi[:, None] + phi[None, :]).astype(np.float32)
    return np.repeat(g[None], 3, axis=0)


# ── graph/1 ─────────────────────────────────────────────────────────────────


def assign_cohorts(anchors: Sequence[int], steps: Sequence[int]) -> list[int]:
    """Cohort id per window: windows share a cohort iff their cut times AND
    steps are identical and known; everything else is its own singleton
    (``-1``). Ids are dense, in first-appearance order (deterministic)."""
    ids: dict[tuple[int, int], int] = {}
    count: dict[tuple[int, int], int] = {}
    for a, s in zip(anchors, steps, strict=True):
        if int(a) > 0 and int(s) > 0:
            count[(int(a), int(s))] = count.get((int(a), int(s)), 0) + 1
    out = []
    for a, s in zip(anchors, steps, strict=True):
        key = (int(a), int(s))
        if int(a) <= 0 or int(s) <= 0 or count.get(key, 0) < 2:
            out.append(-1)
            continue
        out.append(ids.setdefault(key, len(ids)))
    return out


def check_cohorts(cohort: Sequence[int], anchors: Sequence[int], steps: Sequence[int]) -> None:
    """Refuse (:class:`SideLeak`) any cohort whose members do not share one
    cut time and one step. Run box-side when the request is built AND by the
    pod harness before any graph feature is computed."""
    seen: dict[int, tuple[int, int]] = {}
    for c, a, s in zip(cohort, anchors, steps, strict=True):
        if int(c) < 0:
            continue
        key = (int(a), int(s))
        if key[0] <= 0 or key[1] <= 0:
            raise SideLeak(f"cohort {c}: a member has no known cut time")
        if seen.setdefault(int(c), key) != key:
            raise SideLeak(f"cohort {c}: misaligned cut times {seen[int(c)]} vs {key}")


def _paa(v: np.ndarray, k: int) -> np.ndarray:
    idx = np.array_split(np.arange(v.size), k)
    return np.array([float(v[i].mean()) if i.size else 0.0 for i in idx])


def _node(history, tail: int = 256, k: int = 16) -> np.ndarray:
    a = np.asarray(history, dtype=np.float64)
    if a.ndim == 2:
        a = a[0]
    a = a.reshape(-1)[-tail:]
    a = a[np.isfinite(a)]
    if a.size < 2:
        return np.zeros(k)
    sd = float(a.std())
    z = (a - a.mean()) / sd if sd > 0 else np.zeros_like(a)
    return _paa(z, k)


def graph_features(histories: Sequence, cohort: Sequence[int], anchors: Sequence[int],
                   steps: Sequence[int], *, knn: int = 8) -> np.ndarray:
    """``(n, 48)`` float32: per window ``[X, ÂX, Â²X]`` with ``X`` the
    16-segment PAA of its z-scored history tail and ``Â`` the symmetric
    normalised top-``knn`` positive-correlation graph (plus self loops) of
    its cohort; a singleton gets ``[X, X, X]``. Refuses a misaligned cohort
    (:func:`check_cohorts`). Reads histories only."""
    check_cohorts(cohort, anchors, steps)
    n = len(histories)
    X = np.stack([_node(h) for h in histories]) if n else np.zeros((0, 16))
    out = np.concatenate([X, X, X], axis=1) if n else np.zeros((0, GRAPH_DIM))
    groups: dict[int, list[int]] = {}
    for i, c in enumerate(cohort):
        if int(c) >= 0:
            groups.setdefault(int(c), []).append(i)
    for members in groups.values():
        m = len(members)
        if m < 2:
            continue
        Xm = X[members]
        norm = np.linalg.norm(Xm, axis=1)
        C = (Xm @ Xm.T) / np.maximum(norm[:, None] * norm[None, :], 1e-12)
        np.fill_diagonal(C, -np.inf)
        A = np.zeros((m, m))
        k = min(int(knn), m - 1)
        for i in range(m):
            order = np.argsort(-C[i], kind="stable")[:k]
            for j in order:
                if np.isfinite(C[i, j]) and C[i, j] > 0:
                    A[i, j] = A[j, i] = max(A[i, j], float(C[i, j]))
        A += np.eye(m)
        dinv = 1.0 / np.sqrt(A.sum(axis=1))
        Ah = dinv[:, None] * A * dinv[None, :]
        AX = Ah @ Xm
        out[members] = np.concatenate([Xm, AX, Ah @ AX], axis=1)
    return out.astype(np.float32)


# ── the request (box side) ──────────────────────────────────────────────────


def side_request(ordered: Sequence[tuple[str, Mapping]], channels: Sequence[str],
                 pins: Mapping) -> dict:
    """The side section of the pod request for the job's windows in the
    box's shuffled order (``(half, window)`` pairs). Reads only each
    window's metadata names, ``min_target_ts`` (the cut) and ``freq``;
    never its target. Raises :class:`SideLeak` on a misaligned cohort."""
    chans = sorted(set(channels))
    bad = sorted(set(chans) - set(CHANNELS))
    if bad:
        raise ValueError(f"unknown side channels {bad}")
    anchors, steps, texts = [], [], []
    for half, w in ordered:
        public = half != "live"
        a = 0 if public else int(w.get("min_target_ts") or 0)
        s = 0 if public else step_seconds(w.get("freq"))
        anchors.append(a)
        steps.append(s)
        texts.append(meta_text(w, public=public))
    cohort = assign_cohorts(anchors, steps) if GRAPH in chans else [-1] * len(anchors)
    check_cohorts(cohort, anchors, steps)
    used = {c: dict(pins[c]) for c in chans if c in pins}
    return {"schema": SIDE_SCHEMA, "channels": chans, "anchor_ts": anchors, "step_s": steps,
            "text": texts if TEXT in chans else [], "cohort": cohort,
            "pins": used, "pins_sha256": pins_digest(used)}
