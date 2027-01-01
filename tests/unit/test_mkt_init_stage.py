"""Lane C warm-start inits travel with the leg (2026-12-27, 5CFtBZyT u191).

A lane C pod holds no credential, and the trainer's checkpoints are private
since #1095: the pod's own Hub fetch of ``init_pointer`` 401'd after ~1.5 h
of data download. The trainer now fetches + verifies the init on the box
before renting and pushes it to the worker's fetch dest with its completion
marker, which every worker image reuses as-is. No torch here."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from subprocess import CompletedProcess

import pytest

from cascade.shared.hippius import FETCH_COMPLETE_MARKER
from cascade.trainer import marketcast_runner as M
from cascade.trainer.remote import (
    RECEIPT_SENTINEL,
    RemoteDispatcher,
    RemoteDispatchError,
    RemoteHost,
)

PTR = ("metro-v1:trained:hippius:cascade/ckpt-r1-challenger-mkt-cmkt_market-u191"
       "@hf:" + "0c" * 20)
WEIGHTS = b"weights-bytes"
SHA = hashlib.sha256(WEIGHTS).hexdigest()


def _fake_fetch(calls):
    def fetch(ref, dest):
        calls.append(ref)
        dest = Path(dest)
        if (dest / FETCH_COMPLETE_MARKER).is_file():
            return dest
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "model.safetensors").write_bytes(WEIGHTS)
        (dest / "config.json").write_text("{}")
        (dest / ".cache" / "huggingface").mkdir(parents=True)   # huggingface_hub local_dir
        (dest / FETCH_COMPLETE_MARKER).touch()
        return dest
    return fetch


def _recipe(init=PTR, sha=SHA) -> str:
    return json.dumps({"marketcast": {}, "has_generator": False, "train_time": 1.0,
                       **({"init_pointer": init, "init_sha256": sha} if init else {})})


def test_pod_dest_is_the_worker_fetch_dest():
    # every worker image fetches into Path(--work-root) / "_mkt_init", and the
    # dispatcher never passes --work-root: the staged dir IS what it reads
    from cascade.trainer.worker import _build_parser

    src = (Path(M.__file__).parent / "worker.py").read_text(encoding="utf-8")
    assert 'init_dir = work / "_mkt_init"' in src
    default = _build_parser().get_default("work_root")
    expected = f"{Path(default).as_posix()}/_mkt_init"
    assert expected == M.POD_MKT_INIT_DIR


def test_recipe_init():
    assert M.recipe_init(_recipe()) == (PTR, SHA)
    assert M.recipe_init(_recipe(init="")) == ("", "")
    assert M.recipe_init("not json") == ("", "")
    assert M.recipe_init(None) == ("", "")


def test_fetch_verifies_caches_and_prunes(tmp_path):
    calls = []
    d = M.fetch_mkt_init(None, tmp_path, PTR, SHA, fetch=_fake_fetch(calls))
    assert (d / "model.safetensors").read_bytes() == WEIGHTS
    assert d.parent == tmp_path / M.MKT_INIT_CACHE
    assert calls == [PTR.split("hippius:", 1)[1]]
    # cached: the same dir again
    assert M.fetch_mkt_init(None, tmp_path, PTR, SHA, fetch=_fake_fetch(calls)) == d
    # older cache dirs beyond the keep count are pruned, the used one survives
    for i in range(6):
        old = d.parent / f"old{i}"
        old.mkdir()
        os.utime(old, (i, i))
    M.fetch_mkt_init(None, tmp_path, PTR, SHA, fetch=_fake_fetch(calls))
    left = sorted(p.name for p in d.parent.iterdir())
    assert d.name in left and len(left) == M.MKT_INIT_CACHE_KEEP


def test_fetch_refuses_wrong_bytes_and_bad_pointers(tmp_path):
    with pytest.raises(RuntimeError, match="not the checkpoint the trainer resolved"):
        M.fetch_mkt_init(None, tmp_path, PTR, "f" * 64, fetch=_fake_fetch([]))
    assert not any((tmp_path / M.MKT_INIT_CACHE).iterdir())   # a bad copy is not kept
    with pytest.raises(RuntimeError, match="not a trained pointer"):
        M.fetch_mkt_init(None, tmp_path, "cascade/x@hf:" + "0" * 40, SHA, fetch=_fake_fetch([]))
    with pytest.raises(RuntimeError, match="no checkpoint sha256"):
        M.fetch_mkt_init(None, tmp_path, PTR, "", fetch=_fake_fetch([]))


def test_stage_pushes_top_level_files_then_renames(tmp_path):
    src = M.fetch_mkt_init(None, tmp_path, PTR, SHA, fetch=_fake_fetch([]))
    seen = []

    def run(argv, timeout):
        seen.append(argv)
        return CompletedProcess(argv, 0, stdout="", stderr="")

    host = RemoteHost(name="funded-x", host="1.2.3.4", workdir="/root/cascade")
    out = M.stage_mkt_init_on(host, src, run=run)
    assert out == "/root/cascade/_train_work/_mkt_init"
    assert seen[0][0] == "ssh" and "mkdir -p _train_work/.mkt_init.stage" in seen[0][-1]
    copied = sorted(a[-1].rsplit("/", 1)[1] for a in seen if a[0] == "scp")
    assert copied == sorted([FETCH_COMPLETE_MARKER, "config.json", "model.safetensors"])
    assert all(a[-1].startswith("root@1.2.3.4:/root/cascade/_train_work/.mkt_init.stage/")
               for a in seen if a[0] == "scp")
    assert seen[-1][0] == "ssh" and seen[-1][-1].endswith(
        "rm -rf _train_work/_mkt_init && mv _train_work/.mkt_init.stage _train_work/_mkt_init")


def test_stage_failure_is_a_dispatch_error_keeping_ssh_255(tmp_path):
    src = M.fetch_mkt_init(None, tmp_path, PTR, SHA, fetch=_fake_fetch([]))

    def run(argv, timeout):
        return CompletedProcess(argv, 255 if argv[0] == "scp" else 0, stdout="",
                                stderr="Connection reset")

    with pytest.raises(RemoteDispatchError, match="copy") as ei:
        M.stage_mkt_init_on(RemoteHost(name="p", host="h", workdir="/w"), src, run=run)
    assert ei.value.returncode == 255


def _dispatch(disp, host, recipe):
    return disp.dispatch(host, gen_ref="vault/direct@sha256:" + "a" * 64, uid=190,
                         hotkey="hk", role="mkt_finetune", base_seed=7, block=12,
                         warm_start_ref="mistralai/Timestral-28M@" + "1" * 40,
                         local_checkpoint=True, finetune_recipe=recipe)


def _worker_runner(order):
    receipt = {"miner_hotkey": "hk", "miner_uid": 190, "role": "challenger",
               "gen_ref": "vault/direct@sha256:" + "a" * 64, "corpus_digest": "cd",
               "train_block": 12, "local_checkpoint_dir": "/w/checkpoint"}

    def runner(argv, timeout, stdin=None):
        order.append("worker")
        return CompletedProcess(argv, 0, stdout=RECEIPT_SENTINEL + json.dumps(receipt),
                                stderr="")
    return runner


def test_dispatch_stages_the_init_before_the_worker_starts():
    order = []

    def stage(host, ptr, sha):
        order.append(("stage", host.name, ptr, sha))

    disp = RemoteDispatcher(trainer_spec="m:C", stage_init=stage, _runner=_worker_runner(order))
    host = RemoteHost(name="funded-x", host="h", isolated=True)
    _dispatch(disp, host, _recipe())
    assert order == [("stage", "funded-x", PTR, SHA), "worker"]


def test_dispatch_without_an_init_stages_nothing():
    order = []
    disp = RemoteDispatcher(trainer_spec="m:C", stage_init=lambda *a: order.append("stage"),
                            _runner=_worker_runner(order))
    _dispatch(disp, RemoteHost(name="p", host="h", isolated=True), _recipe(init=""))
    assert order == ["worker"]


def test_isolated_init_without_a_stager_is_refused_before_launch():
    order = []
    disp = RemoteDispatcher(trainer_spec="m:C", _runner=_worker_runner(order))
    with pytest.raises(RemoteDispatchError, match="refusing to launch"):
        _dispatch(disp, RemoteHost(name="p", host="h", isolated=True), _recipe())
    assert order == []


def test_a_failed_stage_never_launches_the_worker():
    order = []

    def stage(host, ptr, sha):
        raise RuntimeError("401 Client Error")

    disp = RemoteDispatcher(trainer_spec="m:C", stage_init=stage, _runner=_worker_runner(order))
    with pytest.raises(RemoteDispatchError, match="staging the warm-start init"):
        _dispatch(disp, RemoteHost(name="p", host="h", isolated=True), _recipe())
    assert order == []


def test_pre_rent_fetch_failure_is_the_operators_never_the_miners(tmp_path):
    from types import SimpleNamespace

    from cascade.trainer.lane_c_driver import LegFailure

    runner = SimpleNamespace(cfg=None, work_root=tmp_path)
    recipe = SimpleNamespace(init_pointer=PTR, init_sha256=SHA)

    def down(ref, dest):
        raise RuntimeError("401 Client Error")

    with pytest.raises(LegFailure) as ei:
        M.mkt_init_pre_rent(runner, "5CFtBZyT", recipe, fetch=down)
    assert ei.value.miner_fault is False and ei.value.burn is False
    assert ei.value.error_class == "operator_transient"
    # no init: nothing fetched
    M.mkt_init_pre_rent(runner, "5CFtBZyT", SimpleNamespace(init_pointer="", init_sha256=""),
                        fetch=down)
    # fetchable: cached for the push
    M.mkt_init_pre_rent(runner, "5CFtBZyT", recipe, fetch=_fake_fetch([]))
    assert any((tmp_path / M.MKT_INIT_CACHE).iterdir())
