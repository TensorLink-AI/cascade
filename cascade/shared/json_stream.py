"""JSON in chunks, byte for byte what one ``json.dumps`` call writes.

The lane D state is a 100+ MB JSON object (2026-12-26: 177 MB, 71 entries).
Serialised with one ``json.dumps`` call it is a string as large as the file
and, encoded, a bytes copy of it: the validator's lane D step held several of
each at once next to the parsed state and grew by 1.4-2.0 GB per settlement
(``box_budget_exceeded``). :func:`iter_json` yields the same text in pieces
(every dict with string keys is walked; everything else is one
``json.dumps`` call), so a writer or a digest holds one piece at a time.

The output is the single call's, byte for byte, for every input that call
accepts (``tests/unit/test_json_stream.py``): key order (``sort_keys``),
separators, ``ensure_ascii``, ``allow_nan`` and the errors (a non-finite
float under ``allow_nan=False`` and an unserialisable value raise as the
single call does; a reference cycle is a ``ValueError``). A dict with a
non-``str`` key is handed to ``json.dumps`` whole, so the encoder's own key
coercion and sorting apply to it unchanged. Pure stdlib.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator

DEFAULT_SEPARATORS = (", ", ": ")


def iter_json(obj, *, sort_keys: bool = False, separators: tuple[str, str] | None = None,
              ensure_ascii: bool = True, allow_nan: bool = True) -> Iterator[str]:
    """The text of ``json.dumps(obj, sort_keys=..., separators=...,
    ensure_ascii=..., allow_nan=...)`` (no ``indent``, no ``default``) in
    pieces; ``"".join`` of them is that call's result."""
    item_sep, key_sep = DEFAULT_SEPARATORS if separators is None else separators
    opts = {"sort_keys": bool(sort_keys), "separators": (item_sep, key_sep),
            "ensure_ascii": bool(ensure_ascii), "allow_nan": bool(allow_nan)}
    path: set[int] = set()

    def walk(o) -> Iterator[str]:
        if not isinstance(o, dict) or not o or not all(type(k) is str for k in o):
            yield json.dumps(o, **opts)
            return
        if id(o) in path:
            raise ValueError("Circular reference detected")
        path.add(id(o))
        keys = sorted(o) if sort_keys else list(o)
        yield "{"
        for i, k in enumerate(keys):
            yield (item_sep if i else "") + json.dumps(k, ensure_ascii=ensure_ascii) + key_sep
            yield from walk(o[k])
        yield "}"
        path.discard(id(o))

    yield from walk(obj)


def iter_json_bytes(obj, **opts) -> Iterator[bytes]:
    """:func:`iter_json` encoded as UTF-8 (``json.dumps(...).encode("utf-8")``
    in pieces)."""
    for piece in iter_json(obj, **opts):
        yield piece.encode("utf-8")


def sha256_of_chunks(chunks) -> str:
    """sha256 hex of the concatenation of ``chunks`` (bytes)."""
    h = hashlib.sha256()
    for c in chunks:
        h.update(c)
    return h.hexdigest()


def text_equals_chunks(text: str, chunks) -> bool:
    """``text == "".join(chunks)`` without building the join."""
    pos = 0
    for c in chunks:
        if not text.startswith(c, pos):
            return False
        pos += len(c)
    return pos == len(text)


__all__ = ["DEFAULT_SEPARATORS", "iter_json", "iter_json_bytes", "sha256_of_chunks",
           "text_equals_chunks"]
