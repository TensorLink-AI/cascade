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
    shared_strings_hook,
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


# ── shared strings (2027-01-01, the lane D step's box_budget_exceeded) ──────


def _same(a, b) -> bool:
    """``a == b`` with the same types, key order and NaN positions all the way
    down (``==`` alone ignores key order, equates 1 and 1.0, and NaN != NaN)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return list(a) == list(b) and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, float) and math.isnan(a):
        return math.isnan(b)
    return a == b


def test_shared_strings_hook_parses_the_hookless_object():
    rng = random.Random(20270101)
    docs = []
    for _ in range(400):
        obj = {"state": _value(rng, 0), "ids": [f"w{rng.randrange(30)}" for _ in range(20)],
               "mixed": [1, "a", ["b", "a"], None, "a", 2.5],
               "entries": {str(i): _value(rng, 1) for i in range(3)}}
        docs += [json.dumps(obj), json.dumps(obj, sort_keys=True, separators=(",", ":"))]
    # what the hook-less parse does that a hook could change: a repeated key
    # (first position, last value), NaN/Infinity, a non-object top level,
    # empty containers, a list whose first item is not a str
    docs += ['{"a":1,"b":2,"a":3}', '{"x":{"k":"v","k":"w"},"k":"v"}',
             '{"n":NaN,"i":-Infinity,"l":[NaN,"s"]}', '["a","a",{"a":"a"}]', '"a"', '7',
             '{"e":{},"l":[],"s":""}', '{"l":[1,"a","a"],"m":["a",1,"a",[["a"]]]}']
    for text in docs:
        want = json.loads(text)
        got = json.loads(text, object_pairs_hook=shared_strings_hook())
        assert _same(got, want), text
        assert json.dumps(got, sort_keys=True) == json.dumps(want, sort_keys=True)
        assert json.dumps(got) == json.dumps(want), "key order unchanged"


def test_shared_strings_hook_shares_equal_strings():
    text = json.dumps({"a": {"ids": ["w:1:h64", "w:2:h64"], "src": {"w:1:h64": "feed"}},
                       "b": {"ids": ["w:2:h64", "w:1:h64"], "v": "feed"}})
    got = json.loads(text, object_pairs_hook=shared_strings_hook())
    assert got["a"]["ids"][0] is got["b"]["ids"][1]
    assert got["a"]["ids"][1] is got["b"]["ids"][0]
    assert got["a"]["src"]["w:1:h64"] is got["b"]["v"]
    assert next(iter(got["a"]["src"])) is got["a"]["ids"][0], "keys share with values"
    plain = json.loads(text)
    assert plain["a"]["ids"][0] is not plain["b"]["ids"][1]
