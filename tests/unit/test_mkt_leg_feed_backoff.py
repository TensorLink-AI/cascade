"""A training leg waits out a feed rate limit (2026-12-13 05:37: a lane C
make-good died on one Hyperliquid 429 after the ~31 s default budget and its
pod was torn down). The leg budget rides through minutes of 429s; the
publisher's default budget is unchanged."""
from __future__ import annotations

import inspect
import urllib.error

import pytest

from cascade.pool import marketcast_feeds as F


def _rate_limited(n):
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        if calls["n"] <= n:
            raise urllib.error.HTTPError("https://x", 429, "Too Many Requests", None, None)
        return {"ok": True}
    return fn, calls


def test_the_leg_budget_waits_out_minutes_of_429s():
    slept = []
    fn, calls = _rate_limited(F.LEG_RETRY_ATTEMPTS - 1)
    assert F.with_backoff(fn, attempts=F.LEG_RETRY_ATTEMPTS, sleep=slept.append) == {"ok": True}
    assert sum(slept) >= 5 * 60 and max(slept) <= 60


def test_the_default_budget_is_unchanged():
    assert F.RETRY_ATTEMPTS == 6
    fn, _ = _rate_limited(F.RETRY_ATTEMPTS)
    with pytest.raises(urllib.error.HTTPError):
        F.with_backoff(fn, sleep=lambda s: None)


def test_http_helpers_take_the_budget_and_the_leg_uses_it():
    assert "attempts" in inspect.signature(F.http_post_json).parameters
    assert "attempts" in inspect.signature(F.http_get_json).parameters
    from cascade.trainer import worker
    src = inspect.getsource(worker)
    assert "functools.partial(http_post_json, attempts=LEG_RETRY_ATTEMPTS)" in src
    assert "functools.partial(http_get_json, attempts=LEG_RETRY_ATTEMPTS)" in src
