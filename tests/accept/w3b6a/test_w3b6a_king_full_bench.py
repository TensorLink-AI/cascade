"""W3b6a x owner 2026-12-01 (the lane D king's display-only full public
bench): the bench host's reply carries each digest's per-suite AGGREGATE CRPS
/ MASE (the suite-level ``metrics`` lane A's six numbers come from, same
metric aliases and coverage rule as ``extract_bench_scores``) beside the
gate's item ``rows``; the box's ``SSHBenchHost.sweep_full`` returns the rows
with each suite's ``aggregate`` merged in, with a context override and a
capped allowance. The gate's ``__call__`` rows are unchanged. Missing
features on the base fail by assertion. Contract: README.md."""

from __future__ import annotations

from . import helpers as h

A = "a" * 64
FULL = ("gift", "boom", "time", "fev")


def _report(seed: int) -> dict:
    rep = h.report_for(seed, FULL)
    for i, s in enumerate(rep["suites"]):
        s["metrics"] = ({"CRPS": 0.4 + 0.01 * i, "MASE": 0.8 + 0.01 * i} if i % 2 else
                        {"crps": 0.4 + 0.01 * i, "mase": 0.8 + 0.01 * i})
    rep["suites"][3]["metrics"] = {"crps": float("nan"), "mase": 0.9}
    rep["bench_method"] = "observed_mask/3"
    rep["data_revisions"] = {"gift-eval": "rev-g", "boom": "rev-b"}
    return rep


def test_the_reply_carries_suite_aggregates_beside_unchanged_rows(tmp_path):
    from cascade.eval.benchmarks import item_rows_from_report

    m = h.sweep_mod()
    assert hasattr(m, "suite_aggregates"), "no suite_aggregates on the bench host"
    e = h.Entry(5)
    cache = h.cache(tmp_path, e)
    sidecar = h.Sidecar({e.digest: _report(5)})
    got = m.serve_sweep(h.request([e.digest], suites=FULL), cache=cache,
                        work_dir=tmp_path / "work", sidecar=sidecar,
                        fingerprint=dict(h.FINGERPRINT))
    assert got["rows"][e.digest] == item_rows_from_report(_report(5)), "gate rows unchanged"
    agg = got.get("aggregates", {}).get(e.digest)
    assert agg is not None, "the reply carries no aggregates"
    assert agg["gift"] == {"status": "ok", "crps": 0.4, "mase": 0.8, "partial": False,
                           "data_revision": "rev-g", "bench_method": "observed_mask/3"}
    assert agg["boom"]["crps"] == 0.4 + 0.01 and agg["boom"]["mase"] == 0.8 + 0.01
    assert agg["time"]["crps"] == 0.4 + 0.02 and "data_revision" not in agg["time"]
    assert agg["fev"]["crps"] is None and agg["fev"]["mase"] == 0.9, "non-finite is None"


def _host(tmp_path, run):
    host = h.host_mod().SSHBenchHost(h.hosts_file(tmp_path), cache_dir="/root/c",
                                     budget_bytes=10 ** 9, run=run,
                                     settings={**h.SETTINGS, "timeout_s_per_checkpoint": 7200})
    host.set_contexts({A: 4096})
    return host


def test_sweep_full_merges_aggregates_with_a_context_override_and_capped_allowance(tmp_path):
    rows = {A: h.rows_entry(1, FULL)}
    aggs = {A: {"gift": {"status": "ok", "crps": 0.4, "mase": 0.8, "partial": False}}}
    run = h.Run({**h.reply(rows), "aggregates": aggs})
    host = _host(tmp_path, run)
    assert callable(getattr(host, "sweep_full", None)), "SSHBenchHost has no sweep_full"
    got = host.sweep_full((A,), FULL, contexts={A: 16384}, timeout_s=1234.0)
    assert got[A]["gift"] == {**rows[A]["gift"], "aggregate": aggs[A]["gift"]}
    assert got[A]["boom"] == rows[A]["boom"], "no aggregate: the entry as replied"
    assert run.request()["contexts"] == {A: 16384}
    assert run.calls[0]["timeout"] == 1234.0
    assert host.context_of(A) == 4096 and host.context_of("f" * 64) is None
    # the gate's call keeps its rows (aggregates ignored) and lane A's allowance
    assert host((A,), FULL) == rows
    assert run.calls[1]["timeout"] == 7200.0


def test_a_bench_host_without_aggregates_still_answers_the_gate(tmp_path):
    rows = {A: h.rows_entry(2, FULL)}
    host = _host(tmp_path, h.Run(h.reply(rows)))
    assert callable(getattr(host, "sweep_full", None)), "SSHBenchHost has no sweep_full"
    assert host((A,), FULL) == rows
    assert host.sweep_full((A,), FULL) == rows
