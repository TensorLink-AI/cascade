"""cascade.shared.json_stream: the pieces are one ``json.dumps`` call's text,
byte for byte, for every option the lane D state and the eval host's settle
request use (2026-12-26, the lane D step's box_budget_exceeded)."""

from __future__ import annotations

import hashlib
import json
import math
import random

import pytest

from cascade.shared.json_stream import (
    iter_json,
    iter_json_bytes,
    sha256_of_chunks,
    text_equals_chunks,
)

OPTS = [
    {"sort_keys": True, "separators": (",", ":"), "ensure_ascii": True, "allow_nan": False},
    {"sort_keys": True},
    {},
    {"sort_keys": False, "separators": (",", ":")},
    {"sort_keys": True, "ensure_ascii": False},
]


def _value(rng: random.Random, depth: int):
    kind = rng.randrange(9 if depth < 4 else 5)
    if kind == 0:
        return rng.choice([None, True, False])
    if kind == 1:
        return rng.randrange(-10**20, 10**20)
    if kind == 2:
        return rng.choice([0.0, -0.0, 1e-300, 1.5, 3.141592653589793, 1e300, -2.5e-7])
    if kind == 3:
        return "".join(rng.choice('ab "\\\n\té \U0001f600:,{}') for _ in range(
            rng.randrange(6)))
    if kind == 4:
        return f"id-{rng.randrange(10**6)}:h{rng.randrange(64)}"
    if kind in (5, 6):
        return {("k" + str(rng.randrange(50)) if rng.random() < 0.9 else "ü\""): _value(
            rng, depth + 1) for _ in range(rng.randrange(6))}
    if kind == 7:
        return [_value(rng, depth + 1) for _ in range(rng.randrange(6))]
    return tuple(_value(rng, depth + 1) for _ in range(rng.randrange(3)))


@pytest.mark.parametrize("opts", OPTS)
def test_pieces_are_one_dumps_call_byte_for_byte(opts):
    rng = random.Random(20261226)
    for _ in range(400):
        obj = {"state": _value(rng, 0), "entries": {str(i): _value(rng, 1) for i in range(3)}}
        want = json.dumps(obj, **opts)
        assert "".join(iter_json(obj, **opts)) == want
        assert b"".join(iter_json_bytes(obj, **opts)) == want.encode("utf-8")


def test_dicts_with_non_str_keys_are_handed_over_whole():
    obj = {"a": {1: "x", "b": 2}, "c": {True: 1, None: 2}, "d": {}}
    for opts in ({"sort_keys": False}, {}):
        assert "".join(iter_json(obj, **opts)) == json.dumps(obj, **opts)
    mixed = {"a": {1: 1, "b": 2}}
    with pytest.raises(TypeError):
        json.dumps(mixed, sort_keys=True)
    with pytest.raises(TypeError):
        "".join(iter_json(mixed, sort_keys=True))


def test_errors_are_the_single_calls():
    for bad in (math.nan, math.inf):
        with pytest.raises(ValueError):
            json.dumps({"a": {"b": bad}}, allow_nan=False)
        with pytest.raises(ValueError):
            "".join(iter_json({"a": {"b": bad}}, allow_nan=False))
        assert "".join(iter_json({"a": bad})) == json.dumps({"a": bad})
    with pytest.raises(TypeError):
        "".join(iter_json({"a": {1, 2}}))
    loop: dict = {"a": {}}
    loop["a"]["b"] = loop
    with pytest.raises(ValueError, match="Circular"):
        "".join(iter_json(loop))
    shared = {"x": 1}
    assert "".join(iter_json({"a": shared, "b": shared})) == json.dumps({"a": shared,
                                                                         "b": shared})


def test_digest_and_compare_need_no_join():
    obj = {"b": [1, 2, {"c": "d"}], "a": {"z": None}}
    text = json.dumps(obj, sort_keys=True)
    assert sha256_of_chunks(iter_json_bytes(obj, sort_keys=True)) == \
        hashlib.sha256(text.encode()).hexdigest()
    assert text_equals_chunks(text, iter_json(obj, sort_keys=True))
    assert not text_equals_chunks(text + " ", iter_json(obj, sort_keys=True))
    assert not text_equals_chunks(text[:-1], iter_json(obj, sort_keys=True))
    assert not text_equals_chunks(text.replace("d", "e"), iter_json(obj, sort_keys=True))
