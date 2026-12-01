"""Held first (owner 2026-12-01: "they need to be scored first"; lane D order
= reveal order). A candidate HELD from an earlier settlement (a
``bench_hold``: status ``hold``, its clear in ``gate_hold``) was scored on
that settlement's eval set, so its LCB is never ranked against a new clear.

Superseded the same day by held defers duels (owner 2026-12-01, "we don't
need that"; ``test_w5g_held_defers``): a settlement with a held candidate
duels no new entry at all, so a held candidate and a new clear never meet in
one gate. This file keeps the fixtures those tests share and the no-held
case: every clear is swept and the highest LCB crowns, report bytes
unchanged.
"""

from __future__ import annotations

from pathlib import Path

from .helpers import (
    T_X,
    BenchHost,
    Flow,
    bench_session,
    bench_table,
    block_hash,
    boundary,
    entry,
    entry_of,
    forecasts,
    read_state,
    report_digest,
    settle,
    uids,
)

REPO = Path(__file__).resolve().parents[3]
# The lane D checker the deployed validator releases carry (the band release,
# test_w_hz_settle's DEPLOYED_CHECKER) and the pre-band one (09f19baa, the
# same file as a4600dfe / 00f3139c). Satellites never update.
CHECKERS = {"deployed": ("75310262", "b944dc276f337638d4ed3403586060e44213a0cf"),
            "pre-band": ("09f19baa", "327df328aad9a8474da18c3a4b0b494faaf13e88")}
# test_no_held_candidate_keeps_max_t_order's report body digest on main
# 49ea024c, before this rule: with no held candidate the bytes are unchanged.
NO_HELD_REPORT_SHA256 = "06ace23dfc4ac7dc8d8c353a1f9471d387187189a8dd371cbf0181e97d4a0ab2"


def _need_held_first() -> None:
    """The held-first helpers exist (so every test fails on the code before
    this rule by assertion, not an import error)."""
    import cascade.validator.lane_d as lane_d

    for name in ("_held_crowns", "_held_ranked"):
        assert callable(getattr(lane_d, name, None)), f"lane_d.{name} missing (held first not built)"


def _flow(tmp_path: Path) -> tuple[Flow, dict]:
    """X held at boundary 2 (a lower-quality clear); Y readied after it."""
    f = Flow(tmp_path, mode2="host_down", x_quality="good")
    assert read_state(f.path)["entries"][f.x["digest"]]["status"] == "hold", "fixture: X not held"
    y = entry("y", reveal_ts=T_X + 60, after=2)
    f.models[y["digest"]] = ("sharp", "y")
    f.uid_of = uids(f.x, y)
    return f, y


class _PartDown(BenchHost):
    """The bench pod answers, except for the digests in ``down`` (raises)."""

    def __init__(self, table: dict, down: set[str]):
        super().__init__(table)
        self.down = set(down)

    def __call__(self, digests, suites) -> dict:
        if self.down & set(digests):
            self.calls.append((tuple(digests), tuple(suites)))
            raise ConnectionError("fixture: bench host unreachable for this digest")
        return super().__call__(digests, suites)


def _settle(f: Flow, n: int, snap: int, entries, spec: dict, down=()):
    pool_dir, recs = f.pool(snap)
    host = _PartDown(bench_table(spec), set(down))
    out = settle(f.cfg, boundary(n), pool_dir, entries, f.h0, forecasts(recs, f.models),
                 f.uid_of, f.path, hash_=block_hash(f"b{n}"),
                 bench=bench_session(host, f"sess-b{n}"))
    f.reports[n], f.hosts[n], f.n = out.report, host, n
    return out.report, host


def test_no_held_candidate_keeps_max_t_order(tmp_path):
    """No held candidate: every clear is swept and the highest LCB crowns
    (the order before this rule; its report bytes are unchanged)."""
    _need_held_first()
    from cascade.validator.lane_d import _ranked

    f = Flow(tmp_path, mode2="regress")
    assert read_state(f.path)["king"]["digest"] == f.h0["digest"], "fixture: X must lose"
    y = entry("y", reveal_ts=T_X + 60, after=2)
    z = entry("z", reveal_ts=T_X + 120, after=2)
    f.models.update({y["digest"]: ("sharp", "y"), z["digest"]: ("good", "z")})
    f.uid_of = uids(f.x, y, z)
    yd, zd, h = y["digest"], z["digest"], f.h0["digest"]
    report, host = _settle(f, 3, 3, [f.x, y, z],
                           {yd: 0.85, zd: 0.85, h: 1.0})
    cleared = [v for v in report["verdicts"] if v["cleared"]]
    assert {v["digest"] for v in cleared} <= {yd, zd} and cleared, report["verdicts"]
    order = [c["digest"] for c in _ranked([{"digest": v["digest"], "lcb": v["lcb"],
                                            "reveal_ts": entry_of(report, v["digest"])["reveal_ts"]}
                                           for v in cleared])]
    assert [r["digest"] for r in report["gate"]["results"]] == order
    assert all(r["outcome"] == "pass" for r in report["gate"]["results"])
    assert report["crowned"] == order[0]
    assert host.swept_digests() >= set(order)
    # The report bytes of this settlement on main 49ea024c (before held first).
    assert report_digest(report) == NO_HELD_REPORT_SHA256
