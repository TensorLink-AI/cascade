"""W-MKTOFF: the pod judge publishes exactly the in-process path's bytes,
and the box never cuts a window or builds a covariate row."""

from __future__ import annotations

import threading

import pytest

from tests.accept.w_mktoff import helpers as H


def _run(tmp_path, snap, *, on_pod, monkeypatch):
    from cascade.pool import marketcast as P
    from cascade.validator import marketcast as M

    calls = []
    for mod, name in ((P, "target_windows"), (P, "window_covariates"),
                      (M, "_covariate_rows"), (M, "compute_entry_rows")):
        orig = getattr(mod, name)

        def spy(*a, _o=orig, _n=name, **k):
            calls.append((_n, threading.current_thread().name))
            return _o(*a, **k)

        monkeypatch.setattr(mod, name, spy)
    v, store, sess = H.rig(tmp_path, snap, on_pod=on_pod)
    try:
        assert v._mkt_publish_round(H.item(), holders=H.holders()) is True
    finally:
        sess.close()
        monkeypatch.undo()
    return store, calls


def test_pod_judge_report_and_sidecars_are_byte_identical(tmp_path, monkeypatch,
                                                          pod_cov_baseline):
    from cascade.shared.marketcast_report import INFRA_DEFERRED, load_mkt_report

    snap = H.snapshot(tmp_path / "snap")
    old, old_calls = _run(tmp_path / "old", snap, on_pod=False, monkeypatch=monkeypatch)
    new, new_calls = _run(tmp_path / "new", snap, on_pod=True, monkeypatch=monkeypatch)
    key = "marketcast/round-7001.json"
    rep = load_mkt_report(old.objs[key])
    by = {e.hotkey: e for e in rep.entries}
    # the fixture exercises every branch the judge has
    assert by["alice"].windows and by["carol"].windows
    assert by["carol"].near_dup and by["carol"].holder and by["alice"].holder
    assert "not the base architecture" in by["dave"].fault
    assert "fine-tune forward failed identically" in by["frank"].fault
    assert by["gina"].status == INFRA_DEFERRED and "RuntimeError: registry 503" in \
        by["gina"].infra_reason
    # byte identity: the report and every sidecar, in publish order
    assert new.puts == old.puts
    for k in old.puts:
        assert new.objs[k] == old.objs[k], k
    # the reference path cut windows in the validator process; the pod judge never
    assert any(n == "target_windows" for n, _t in old_calls)
    assert new_calls == [], new_calls



def test_pod_judge_skips_only_the_reported_covariate_baseline(tmp_path, monkeypatch):
    """Owner 2026-11-29: by default the pod judge skips the review-M13 pass
    (the base given the fine-tune's covariates — reported, never gating, half
    of a covariate entry's slow forecasts). The report then differs from the
    reference path's in exactly that: no per-window ``bc``, no
    ``gain_vs_base_cov``. Every loss, verdict, gate and sidecar is the same."""
    import json

    from cascade.validator import mkt_offload as O

    assert O.POD_COV_BASELINE is False
    snap = H.snapshot(tmp_path / "snap")
    old, _ = _run(tmp_path / "old", snap, on_pod=False, monkeypatch=monkeypatch)
    new, _ = _run(tmp_path / "new", snap, on_pod=True, monkeypatch=monkeypatch)
    key = "marketcast/round-7001.json"
    assert new.puts == old.puts
    for k in old.puts:
        if k != key:
            assert new.objs[k] == old.objs[k], k          # the sidecars: byte for byte

    def strip(node, seen):
        if isinstance(node, dict):
            for name in ("bc", "gain_vs_base_cov"):
                if name in node:
                    seen.add(name)
                    del node[name]
            for name in ("signature", "sig", "sha256"):
                node.pop(name, None)
            for x in node.values():
                strip(x, seen)
        elif isinstance(node, list):
            for x in node:
                strip(x, seen)
        return node

    ref_had, pod_had = set(), set()
    ref = strip(json.loads(old.objs[key]), ref_had)
    pod = strip(json.loads(new.objs[key]), pod_had)
    assert "bc" in ref_had                          # the fixture has a covariate entry
    assert pod_had == set()                         # the pod made neither
    assert pod == ref


def test_pod_snapshot_view_must_match_the_box(tmp_path, monkeypatch):
    """A pod whose snapshot differs from the box's is refused: the round waits."""
    import shutil

    snap = H.snapshot(tmp_path / "snap")
    v, store, sess = H.rig(tmp_path / "r", snap)
    orig = H.local_run

    from pathlib import Path

    from cascade.validator.mkt_offload import cache_root_of

    tampered = []

    def tamper(argv, timeout):
        got = orig(argv, timeout)
        # the snapshot lands on the pod as one archive, unpacked by the publish
        # step (2026-11-28): change a bar file of the unpacked copy
        if argv[0] != "scp" and "tar -xzf" in argv[-1]:
            snap_dir = next(p for p in Path(cache_root_of(sess.host)).iterdir()
                            if p.name.startswith("snap-"))
            f = next(p for p in sorted(snap_dir.rglob("close.npy")))
            shutil.copy(f.parent / "high.npy", f)          # a changed bar file
            tampered.append(f)
        return got

    sess.run = tamper
    try:
        assert v._mkt_publish_round(H.item(), holders=H.holders()) is False
    finally:
        sess.close()
    assert tampered, "the pod's copy was never changed"
    assert store.puts == []


@pytest.mark.parametrize("op", ["judge_rows", "judge_near_dup", "judge_holder"])
def test_judge_ops_need_a_round(tmp_path, op):
    from cascade.validator.mkt_worker import Worker

    with pytest.raises(ValueError, match="before judge_round"):
        Worker("cpu", tmp_path).handle({"op": op}, {})
