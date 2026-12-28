"""Lane D public half: the settlement's cut public windows, cut ONCE per
settlement on the eval host (live 2026-12-01).

Every digest of a settlement is scored on the SAME public windows: the draws
are fixed by the boundary block hash and the data by each draw's
``index_sha256``. Reading and cutting them
(:func:`~cascade.validator.lane_d_public.read_public_windows` over the
Lium-volume blob cache) took ~12 min of 16 busy cores per digest, then a
short GPU burst; 7 digests re-read and re-cut the same windows for ~90 min.

:class:`CutCache` keeps the cut windows (after the size rule, ``keep``) and
the data drops of one request shape in one file, keyed by
:func:`cut_key` (the draws, the boundary block hash, ``max_channels``,
``context`` / ``horizon`` / ``contexts``, the ``keep`` rule and
:data:`CUT_SCHEMA`, which names the cut code's version). The first digest of a
settlement cuts and writes; every later digest, and a retry of the same
settlement after a validator or host restart, loads the file instead. The
loaded windows are the cut windows bit for bit (the arrays' raw bytes and
dtypes, the records' JSON), so the per-digest scores and ``dropped`` are
unchanged.

On disk (``<root>/<key>.cut``, written to a temporary name then
``os.replace``d)::

    MAGIC | u64 header length (big-endian) | header JSON | payload

The header names every window's fields and its arrays' dtype / shape /
offset into the payload, the drops, and the payload's length and sha256. A
file that is short, not this format, not this key or does not hash is
deleted and the windows are cut again. The cache holds at most
``budget_bytes`` (oldest use first out, by mtime; a hit refreshes it) and
never writes when the volume would keep less than ``min_free_bytes`` free.
A failed write never fails the request: the windows are served uncached.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import shutil
import struct
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

log = logging.getLogger("cascade.eval.lane_d_public_cut")

# Bump when read_public_windows / build_window / keep_public change what a
# cut window holds: old files then stop matching any key.
# /2 (2026-12-01): a kept window's history is its whole masked history.
# /3 (2026-12-28): a target with no channel of scale above float32 denormals
# is dropped public_no_scale (lane_d_scorer.target_has_scale), so a /2 file
# could serve a window the scorer now refuses.
CUT_SCHEMA = "lane-d-public-cut/3"
MAGIC = b"LANEDCUT\x01\n"
SUFFIX = ".cut"
DEFAULT_BUDGET_BYTES = 16 * 2**30
DEFAULT_MIN_FREE_BYTES = 2 * 2**30
CUT_SUBDIR = "cut"
_ARRAY_FIELDS = ("history", "target")
_STALE_TMP_SECONDS = 3600.0
_CHUNK = 64 * 2**20


def _canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _dump(obj) -> bytes:
    """JSON in insertion order (a loaded record keeps every dict's key order)."""
    return json.dumps(obj, separators=(",", ":"), allow_nan=False).encode("utf-8")


def cut_key(draws: Sequence[Mapping], *, block_hash: str | None, max_channels: int,
            context: int, horizon: int, contexts: Sequence[int],
            keep: Mapping | None) -> str:
    """sha256 hex of everything the cut windows depend on (and of the
    request shape they were cut for)."""
    return hashlib.sha256(_canon({
        "schema": CUT_SCHEMA, "draws": [dict(d) for d in draws], "block_hash": block_hash,
        "max_channels": int(max_channels), "context": int(context),
        "horizon": int(horizon), "contexts": [int(c) for c in contexts],
        "keep": None if keep is None else {"total": int(keep["total"]),
                                           "series": dict(keep["series"])},
    })).hexdigest()


class CutCache:
    """The eval host's cut public windows, one file per :func:`cut_key`."""

    def __init__(self, root, *, budget_bytes: int = DEFAULT_BUDGET_BYTES,
                 min_free_bytes: int = DEFAULT_MIN_FREE_BYTES):
        if isinstance(budget_bytes, bool) or not isinstance(budget_bytes, int) \
                or budget_bytes <= 0:
            raise ValueError(f"budget_bytes must be a positive int; got {budget_bytes!r}")
        self.root = Path(root)
        self.budget_bytes = int(budget_bytes)
        self.min_free_bytes = int(min_free_bytes)

    def path(self, key: str) -> Path:
        return self.root / f"{key}{SUFFIX}"

    # -- read ---------------------------------------------------------------
    def load(self, key: str) -> tuple[list[dict], dict] | None:
        """``(windows, dropped)`` cut for ``key``, or ``None`` (absent, or a
        corrupt / partial file, which is deleted)."""
        p = self.path(key)
        try:
            f = p.open("rb")
        except OSError:
            return None
        try:
            with f:
                got = self._read(f, key)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            log.warning("lane_d_public_cut_corrupt %s (%s): dropped, cutting again",
                        key[:16], e)
            with contextlib.suppress(OSError):
                p.unlink()
            return None
        with contextlib.suppress(OSError):
            os.utime(p)
        log.info("lane_d_public_cut_hit %s windows=%d", key[:16], len(got[0]))
        return got

    @staticmethod
    def _read(f, key: str) -> tuple[list[dict], dict]:
        if f.read(len(MAGIC)) != MAGIC:
            raise ValueError("not a cut file")
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError("short header length")
        (n,) = struct.unpack(">Q", raw)
        if n > 2**31:
            raise ValueError("header too large")
        head_raw = f.read(n)
        if len(head_raw) != n:
            raise ValueError("short header")
        head = json.loads(head_raw.decode("utf-8"))
        if head.get("schema") != CUT_SCHEMA or head.get("key") != key:
            raise ValueError("not this key")
        size = int(head["payload_bytes"])
        if size != os.fstat(f.fileno()).st_size - f.tell():
            raise ValueError("partial or oversized payload")
        payload = bytearray(size)
        view, got, h = memoryview(payload), 0, hashlib.sha256()
        while got < size:
            k = f.readinto(view[got:got + _CHUNK])
            if not k:
                raise ValueError(f"short payload ({got} of {size} bytes)")
            h.update(view[got:got + k])
            got += k
        if f.read(1):
            raise ValueError("trailing bytes")
        if h.hexdigest() != head["payload_sha256"]:
            raise ValueError("payload sha256 mismatch")
        windows = []
        for rec in head["windows"]:
            fields, arrs = rec["fields"], {}
            for name, a in rec["arrays"].items():
                dt = np.dtype(a["dtype"])
                count = int(np.prod(a["shape"], dtype=np.int64))
                off, nb = int(a["offset"]), int(a["nbytes"])
                if nb != count * dt.itemsize or off < 0 or off + nb > size:
                    raise ValueError(f"{fields.get('window_id')}: {name} out of range")
                arrs[name] = np.frombuffer(payload, dtype=dt, count=count,
                                           offset=off).reshape(a["shape"])
            order = rec["order"]
            if sorted(order) != sorted([*fields, *arrs]):
                raise ValueError(f"{fields.get('window_id')}: field order mismatch")
            windows.append({k: arrs[k] if k in arrs else fields[k] for k in order})
        dropped = head["dropped"]
        if not isinstance(dropped, dict):
            raise ValueError("dropped is not an object")
        return windows, dropped

    # -- write --------------------------------------------------------------
    def store(self, key: str, windows: Sequence[Mapping], dropped: Mapping) -> bool:
        """Write ``(windows, dropped)`` for ``key``; ``False`` (logged) when
        they cannot round-trip exactly, would leave the budget or the volume's
        free floor, or the write fails."""
        try:
            head, arrays = self._encode(key, windows, dropped)
        except (TypeError, ValueError) as e:
            log.warning("lane_d_public_cut_skip %s: not cacheable (%s)", key[:16], e)
            return False
        head_raw = _dump(head)
        size = len(MAGIC) + 8 + len(head_raw) + head["payload_bytes"]
        if size > self.budget_bytes:
            log.warning("lane_d_public_cut_skip %s: %d bytes > budget %d", key[:16], size,
                        self.budget_bytes)
            return False
        p = self.path(key)
        tmp = p.with_name(f".{p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            self._sweep_tmp()
            self._evict(size, keep=p)
            free = shutil.disk_usage(self.root).free
            if free - size < self.min_free_bytes:
                log.warning("lane_d_public_cut_skip %s: %d bytes would leave %d free (< %d)",
                            key[:16], size, free - size, self.min_free_bytes)
                return False
            with tmp.open("wb") as f:
                f.write(MAGIC)
                f.write(struct.pack(">Q", len(head_raw)))
                f.write(head_raw)
                for a in arrays:
                    f.write(memoryview(a).cast("B"))
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, p)
        except OSError as e:
            log.warning("lane_d_public_cut_write_failed %s (%s): served uncached", key[:16], e)
            with contextlib.suppress(OSError):
                tmp.unlink()
            return False
        log.info("lane_d_public_cut_stored %s windows=%d bytes=%d", key[:16], len(windows),
                 size)
        return True

    @staticmethod
    def _encode(key: str, windows: Sequence[Mapping], dropped: Mapping):
        recs, arrays, off, h = [], [], 0, hashlib.sha256()
        for w in windows:
            fields = {k: v for k, v in w.items() if k not in _ARRAY_FIELDS}
            if json.loads(_dump(fields)) != fields:
                raise ValueError(f"{w.get('window_id')}: fields do not round-trip as JSON")
            meta = {}
            for name in _ARRAY_FIELDS:
                if name not in w:
                    continue
                a = w[name]
                if not isinstance(a, np.ndarray) or a.dtype.kind not in "fiu" \
                        or a.dtype.byteorder not in "=<|":
                    raise ValueError(f"{w.get('window_id')}: {name} is not a little-endian "
                                     "numeric ndarray")
                c = np.ascontiguousarray(a)
                meta[name] = {"dtype": c.dtype.str, "shape": list(c.shape), "offset": off,
                              "nbytes": int(c.nbytes)}
                h.update(memoryview(c).cast("B"))
                arrays.append(c)
                off += int(c.nbytes)
            recs.append({"order": list(w), "fields": fields, "arrays": meta})
        drops = {str(k): [dict(d) for d in v] for k, v in dropped.items()}
        if json.loads(_dump(drops)) != drops:
            raise ValueError("dropped does not round-trip as JSON")
        head = {"schema": CUT_SCHEMA, "key": key, "windows": recs, "dropped": drops,
                "payload_bytes": off, "payload_sha256": h.hexdigest()}
        return head, arrays

    def _entries(self) -> list[tuple[int, int, Path]]:
        out = []
        for p in self.root.glob(f"*{SUFFIX}"):
            with contextlib.suppress(OSError):
                st = p.stat()
                out.append((st.st_mtime_ns, st.st_size, p))
        return sorted(out)

    def total_bytes(self) -> int:
        return sum(s for _m, s, _p in self._entries())

    def _evict(self, incoming: int, *, keep: Path) -> None:
        entries = self._entries()
        total = sum(s for _m, s, p in entries if p != keep)
        for _mt, size, p in entries:
            if total + incoming <= self.budget_bytes:
                break
            if p == keep:
                continue
            with contextlib.suppress(OSError):
                p.unlink()
                total -= size
                log.info("lane_d_public_cut_evict %s bytes=%d", p.name[:16], size)

    def _sweep_tmp(self) -> None:
        now = time.time()
        for p in self.root.glob(f".*{SUFFIX}.*.tmp"):
            with contextlib.suppress(OSError):
                if now - p.stat().st_mtime > _STALE_TMP_SECONDS:
                    p.unlink()


__all__ = ["CUT_SCHEMA", "CUT_SUBDIR", "DEFAULT_BUDGET_BYTES", "DEFAULT_MIN_FREE_BYTES",
           "CutCache", "cut_key"]
