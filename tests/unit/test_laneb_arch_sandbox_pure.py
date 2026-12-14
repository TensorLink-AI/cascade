"""Lane B v2 Track A sandbox / verifier / G3 pieces that need no torch and no
pod: the seccomp BPF program (run through a small BPF interpreter), the GPU
device minimum, the frame codec, the trusted verifier's pure checks, the
windows draw and the G3 replay statistic."""

from __future__ import annotations

import io
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from cascade.laneb_arch import sandbox as sb
from cascade.laneb_arch import sandbox_boot as boot
from cascade.laneb_arch.replay import analyse
from cascade.laneb_arch.sandbox import MODEL_SUFFIXES, model_dir_problem
from cascade.laneb_arch.sandbox_child import _reader, decode_frame, encode_frame
from cascade.laneb_arch.verify import moe_triples, op_problems, rel_change, triples_problem
from cascade.laneb_arch.windows import draw, draw_seed, judging_open, lane_b_bound


def run_bpf(prog, *, nr: int, arch: int = boot.AUDIT_ARCH_X86_64, arg0: int = 0) -> int:
    data = {0: nr, 4: arch, 16: arg0}
    a, pc = 0, 0
    while True:
        code, jt, jf, k = prog[pc]
        if code == boot._LD_ABS_W:
            a = data[k]
            pc += 1
        elif code == boot._JEQ_K:
            pc += 1 + (jt if a == k else jf)
        elif code == boot._JGE_K:
            pc += 1 + (jt if a >= k else jf)
        elif code == boot._RET_K:
            return k
        else:
            raise AssertionError(f"unknown opcode {code}")


def test_seccomp_denies_escape_syscalls_and_allows_the_rest():
    prog = boot.seccomp_program()
    for name, nr in boot.DENIED_SYSCALLS.items():
        assert run_bpf(prog, nr=nr) == boot.RET_ERRNO_EPERM, name
    for nr in (0, 1, 2, 3, 9, 56, 57, 59, 231, 435):        # read/write/open/close/mmap/clone/...
        assert run_bpf(prog, nr=nr) == boot.RET_ALLOW, nr


def test_seccomp_kills_foreign_abis():
    prog = boot.seccomp_program()
    assert run_bpf(prog, nr=0, arch=0x40000003) == boot.RET_KILL_PROCESS      # i386
    assert run_bpf(prog, nr=0x40000000 | 1) == boot.RET_KILL_PROCESS          # x32


def test_seccomp_refuses_inet_sockets_only():
    prog = boot.seccomp_program()
    for fam in boot.DENIED_SOCKET_FAMILIES:
        assert run_bpf(prog, nr=boot.SYS_SOCKET, arg0=fam) == boot.RET_ERRNO_EPERM
    assert run_bpf(prog, nr=boot.SYS_SOCKET, arg0=1) == boot.RET_ALLOW        # AF_UNIX


def test_gpu_devices_bind_the_minimum(monkeypatch):
    present = {"/dev/nvidia0", "/dev/nvidia1", "/dev/nvidiactl", "/dev/nvidia-uvm",
               "/dev/nvidia-modeset"}
    monkeypatch.setattr(boot.os.path, "exists", lambda p: p in present)
    assert boot.gpu_devices(0) == ["/dev/nvidia0", "/dev/nvidiactl", "/dev/nvidia-uvm"]


def test_model_dirs_refuse_unexpected_file_types(tmp_path):
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "__init__.py").write_text("x = 1")
    (tmp_path / "weights.safetensors").write_bytes(b"x")
    assert model_dir_problem(tmp_path, "entry") is None
    assert model_dir_problem(tmp_path, "king") is not None          # no .py for the king
    (tmp_path / "model" / "lib.so").write_bytes(b"\x7fELF")
    assert "not allowed" in model_dir_problem(tmp_path, "entry")
    assert ".npz" in MODEL_SUFFIXES["verify"] and ".npz" not in MODEL_SUFFIXES["entry"]


def test_the_stage_is_never_under_the_job_work_dir(tmp_path, monkeypatch):
    # 2026-12-13 dry run: Lium /workspace is gocryptfs (FUSE) and the kernel
    # refuses the root tmpfs mount onto a FUSE dir; the stage (mountpoint +
    # job copy) must sit on SANDBOX_STAGE, a local filesystem, not under work
    code, model, work, local = (tmp_path / n for n in ("code", "model", "work", "local"))
    (code / "cascade").mkdir(parents=True)
    (code / "cascade" / "__init__.py").write_text("")
    model.mkdir()
    (model / "config.json").write_text("{}")
    work.mkdir()
    monkeypatch.setattr(sb, "SANDBOX_STAGE", str(local))
    stage = sb.stage_job(work, code_root=code, model_dir=model, spec={"which": "king"})
    assert stage.parent == local and not stage.is_relative_to(work)
    assert (stage / "job" / "model" / "config.json").is_file()
    other = sb.stage_job(work, code_root=code, model_dir=model, spec={"which": "king"},
                         stage_dir=str(tmp_path / "x"))
    assert other.parent == tmp_path / "x"
    assert sb.SANDBOX_STAGE != "" and list(work.iterdir()) == []


def test_frames_round_trip_without_pickle():
    raw = encode_frame({"op": "forecast", "n": 2}, {"h0": np.arange(3.0), "h1": np.ones(4)})
    header, arrays = decode_frame(_reader(io.BytesIO(raw)))
    assert header == {"n": 2, "op": "forecast"}
    assert np.array_equal(arrays["h1"], np.ones(4))
    obj = np.empty(1, dtype=object)
    with pytest.raises(ValueError):
        encode_frame({"op": "x"}, {"o": obj})
        decode_frame(_reader(io.BytesIO(encode_frame({"op": "x"}, {"o": obj}))))


# ── the trusted verifier's pure checks ──────────────────────────────────────


def _graph(*targets):
    return json.dumps({"graph_module": {"graph": {"nodes": [
        {"target": t, "inputs": [], "outputs": []} for t in targets]}}}).encode()


def test_graph_ops_allow_only_aten_prims_and_operator():
    assert op_problems(_graph("torch.ops.aten.mm.default", "_operator.getitem")) == []
    bad = op_problems(_graph("torch.ops.aten.mm.default", "torch.ops.mylib.evil.default",
                             "torch.ops.higher_order.cond"))
    assert len(bad) == 2
    assert op_problems(b"not json") == ["graph JSON unparseable"]
    assert op_problems(_graph()) == ["graph has no op nodes"]


BASE = SimpleNamespace(d_model=8, expert_hidden=4, moe_blocks=(1, 2),
                       experts_per_layer=(16, 32))


def _shapes(layers):
    out = {}
    for p, e in layers:
        out[f"{p}.router.weight"] = (e, 8)
        out[f"{p}.w_in"] = (e, 8, 4)
        out[f"{p}.w_out"] = (e, 4, 8)
    return out


def test_moe_triples_need_the_base_geometry_and_counts():
    ok = _shapes([("blocks.1.ffn", 16), ("blocks.2.ffn", 32), ("loop.ffn", 32)])
    assert moe_triples(ok, BASE) == ["blocks.1.ffn", "blocks.2.ffn", "loop.ffn"]
    assert triples_problem(ok, BASE) is None
    assert "lack base" in triples_problem(_shapes([("a", 16), ("b", 16)]), BASE)
    tiny = _shapes([("a", 16), ("b", 32)])
    tiny["b.w_in"] = (32, 8, 2)                                    # narrower experts
    assert triples_problem(tiny, BASE) is not None


def test_rel_change():
    a = np.ones((2, 3))
    assert rel_change(a, a) == 0.0
    assert math.isclose(rel_change(a, a * 1.1), 0.1)
    assert rel_change(a, a * np.nan) == math.inf


def test_rel_change_per_window_scale():
    """2026-12-11 dry run: a ~9e6-level window must not swamp the others."""
    a = np.ones((8, 4, 9))
    a[7] *= 9e6
    b = a.copy()
    b[:7] *= 1.1                       # 10 % change on the seven small windows
    assert math.isclose(rel_change(a, b), 0.1 * 7 / 8)
    zero = np.zeros((2, 3))            # an all-zero window cannot divide by zero
    zero[1] = 5.0
    assert math.isfinite(rel_change(zero, zero + 1.0))


# ── lane B's own draw ───────────────────────────────────────────────────────


def test_the_draw_is_lane_bs_own_and_order_free():
    cands = [{"window_id": f"w{i}", "source": f"s{i % 20}"} for i in range(200)]
    s1 = draw_seed(settlement=1, block_hash="0xab", entry_digest="e", king_digest="k",
                   half="live")
    s2 = draw_seed(settlement=1, block_hash="0xab", entry_digest="e2", king_digest="k",
                   half="live")
    a = draw(cands, 50, seed=s1)
    assert [w["window_id"] for w in a] == [w["window_id"] for w in draw(cands[::-1], 50, seed=s1)]
    assert [w["window_id"] for w in a] != [w["window_id"] for w in draw(cands, 50, seed=s2)]
    assert max(sum(1 for w in a if w["source"] == f"s{j}") for j in range(20)) <= 5
    from cascade.validator.lane_d_draw import draw_seed as lane_d_seed

    assert "laneb-arch-draw/1" not in lane_d_seed("0xab")


def test_eligibility_clock_is_the_lane_b_reveal():
    assert lane_b_bound(t_entry=1000, t_king=500, forward_margin_hours=1.0) == 1000 + 3600
    assert lane_b_bound(t_entry=1000, t_king=5000, forward_margin_hours=0.0) == 5000
    assert not judging_open(1000 + 23 * 3600, 1000, None, 24.0)
    assert judging_open(1000 + 24 * 3600, 1000, None, 24.0)


# ── G3 ──────────────────────────────────────────────────────────────────────


def test_g3_report_shapes_and_monotone_se():
    rng = np.random.default_rng(0)
    n = 3000
    base = rng.lognormal(0, 0.5, n)
    data = {"sources": np.array([f"s{i % 60}" for i in range(n)]),
            "bar_crps": base, "bar_mase": base,
            "good__crps": base * 0.9, "good__mase": base * 0.9 * rng.lognormal(0, .05, n),
            "same__crps": base.copy(), "same__mase": base.copy()}
    rep = analyse(data, B=300, budgets=(300, 1000, 3000))
    good = {r["n"]: r for r in rep["challengers"]["good"]}
    assert good[3000]["se"] < good[300]["se"]
    assert good[3000]["clears"] and good[3000]["gain_for_p80"] > good[3000]["gain_for_p50"] > 0.03
    same = rep["challengers"]["same"][-1]
    assert abs(same["gain"]) < 1e-12 and not same["clears"]


def test_the_sandbox_runs_the_venv_at_its_real_path(tmp_path, monkeypatch):
    """2026-12-10 e2e: code under /workspace with .venv -> /opt/cascade/.venv;
    binding the venv at its symlink path exposed /workspace in the sandbox.
    The sandbox binds and runs the venv's REAL path only."""
    import os
    import sys

    from cascade.laneb_arch import sandbox

    real = tmp_path / "opt" / "venv"
    (real / "bin").mkdir(parents=True)
    py = real / "bin" / "python"
    py.write_text("#!/bin/sh\n")
    py.chmod(0o755)
    ws = tmp_path / "workspace" / "code"
    ws.mkdir(parents=True)
    os.symlink(real, ws / ".venv")
    monkeypatch.setattr(sandbox, "_NO_BIND_UNDER", (str(tmp_path / "workspace"),))
    for k in ("prefix", "exec_prefix"):
        monkeypatch.setattr(sys, k, str(ws / ".venv"))
    monkeypatch.setattr(sys, "executable", str(ws / ".venv" / "bin" / "python"))
    assert sandbox.sandbox_python() == str(py)
    dsts = [d for _s, d in sandbox._python_binds()]
    assert str(real) in dsts and not any(d.startswith(str(tmp_path / "workspace")) for d in dsts)


def test_bind_remounts_keep_the_source_mounts_locked_flags(monkeypatch):
    """2026-12-10 e2e (A100 pod in a user namespace): remounting /dev/null
    without the source's noexec was EPERM. locked_flags maps statvfs flags."""
    import os

    from cascade.laneb_arch import sandbox_boot as sb

    class V:
        f_flag = os.ST_NOSUID | os.ST_NOEXEC | os.ST_RELATIME

    monkeypatch.setattr(sb.os, "statvfs", lambda p: V())
    assert sb.locked_flags("/dev/null") == sb.MS_NOSUID | sb.MS_NOEXEC | sb.MS_RELATIME

    def boom(p):
        raise OSError("gone")
    monkeypatch.setattr(sb.os, "statvfs", boom)
    assert sb.locked_flags("/nope") == 0


def test_graph_state_kinds_split_params_buffers_constants():
    from cascade.laneb_arch.verify import graph_state_kinds

    doc = {"graph_module": {"signature": {"input_specs": [
        {"parameter": {"arg": {"name": "p0"}, "parameter_name": "enc.weight"}},
        {"buffer": {"arg": {"name": "b0"}, "buffer_name": "att.inv_freq", "persistent": False}},
        {"buffer": {"arg": {"name": "b1"}, "buffer_name": "norm.running", "persistent": True}},
        {"parameter": {"arg": {"name": "p1"}, "parameter_name": "moe.w_in"}},
    ]}}}
    params, transient = graph_state_kinds(doc)
    assert params == {"enc.weight", "moe.w_in"}
    assert transient == {"att.inv_freq"}     # -> constants table, not the state dict


def test_verifier_crash_is_infra_verdict_is_entry():
    from cascade.laneb_arch.verify import verify_fault_is_entry

    for code in ("moe_immaterial", "graph_unfaithful", "moe_bypassed", "graph_state"):
        assert verify_fault_is_entry(code)
    # the verifier holds no miner code: its own crash/timeout never charges the entry
    for code in ("SpecViolationError", "child_died", "timeout", "host_mem_cap",
                 "infra_pyramid", "build_failed"):
        assert not verify_fault_is_entry(code)
