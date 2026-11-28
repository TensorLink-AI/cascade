"""W-MKTOFF: the pod judge's judge_* calls get JUDGE_CALL_TIMEOUT_S, not the
600 s CALL_TIMEOUT_S default (a full round's judge_rows timed out on
2026-11-28 16:48), and that timeout is bounded by the mkt request wait.

Fake session only: no pod, ssh, torch or chain."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from cascade.provision.policy import MKT_BOOT_WORST_S
from cascade.validator import mkt_offload as M


class _Sess:
    def __init__(self):
        self.host = SimpleNamespace(name="fake-mkt-0")
        self.calls: list[tuple[dict, dict]] = []

    def call(self, header, arrays=None, **kw):
        self.calls.append((dict(header), dict(kw)))
        return {"pod_peak_rss_mb": 1}, {}


def _judge():
    sess = _Sess()
    j = M.PodJudge(sess, SimpleNamespace(model="base"), load_ft=None)
    j.snapshot, j.round_id = "snap-x", "7488676168881524362"
    return j, sess


@pytest.mark.parametrize("op", ["judge_rows", "judge_near_dup", "judge_holder"])
def test_judge_calls_use_the_judge_timeout_not_the_call_default(op):
    j, sess = _judge()
    j._call({"op": op})
    (header, kw), = sess.calls
    assert header["op"] == op and header["round_id"] == j.round_id
    assert kw.get("exact") is True
    t = kw.get("timeout_s")
    assert t is not None, "judge call fell back to the 600 s CALL_TIMEOUT_S default"
    assert float(t) > M.CALL_TIMEOUT_S
    assert float(t) == getattr(M, "JUDGE_CALL_TIMEOUT_S", None)


def test_judge_timeout_is_bounded_by_the_mkt_request_wait():
    assert M.CALL_TIMEOUT_S < getattr(M, "JUDGE_CALL_TIMEOUT_S", 0.0) <= MKT_BOOT_WORST_S
