"""Lane B judge-pod transport hardening (2026-12-31: 5 of 9 jobs lost ~1 h of
finished GPU work each to ``pull: TimeoutExpired`` at 0.7-1.4 MB/s,
``ssh: TimeoutExpired`` on the blocking run ssh and ``ssh rc=255``).

The fake pod is a local directory: every ``ssh`` argv's remote command runs
under the local ``bash`` (real ``tail`` / ``head`` / ``sha256sum`` /
``setsid``), with faults injected around it. Torch-free, no network."""

from __future__ import annotations

import hashlib
import logging
import os
import subprocess
import time
from pathlib import Path

import pytest

from cascade.laneb_arch import pod as P
from cascade.laneb_arch.pod import PodHandle, PodInfraError, Transport

POD = PodHandle(pod_id="pod-x", host="87.203.233.21", port=20100)


class LocalPod:
    """``run`` for :class:`Transport`: ``ssh ... <cmd>`` runs ``<cmd>`` locally.
    ``faults`` is a list of callables ``(cmd, kw) -> CompletedProcess | None``
    consulted (and popped) in order before each ssh; None = run it."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.cmds: list[str] = []
        self.faults: list = []
        self.always = None                      # a fault applied to every ssh

    def __call__(self, argv, **kw):
        if argv[0] != "ssh":
            return subprocess.run(argv, **kw)
        cmd = argv[-1]
        self.cmds.append(cmd)
        for f in ([self.always] if self.always else []) + self.faults[:1]:
            r = f(cmd, kw)
            if f is not self.always:
                self.faults.pop(0)
            if r is not None:
                return r
        kw = dict(kw)
        if kw.get("input") is None:
            kw.pop("input", None)
        return subprocess.run(["bash", "-c", cmd], **kw)


def _pod(tmp_path, files: dict[str, bytes]):
    root = tmp_path / "pod"
    (root / "out").mkdir(parents=True)
    for n, b in files.items():
        (root / "out" / n).write_bytes(b)
    run = LocalPod(root)
    sleeps: list[float] = []
    tr = Transport(POD, run=run, remote_root=str(root), sleep=sleeps.append)
    return tr, run, sleeps


def _blob(n: int, seed: int = 0) -> bytes:
    out, h = bytearray(), hashlib.sha256(str(seed).encode()).digest()
    while len(out) < n:
        h = hashlib.sha256(h).digest()
        out += h
    return bytes(out[:n])


def _rc(code):
    return lambda cmd, kw: subprocess.CompletedProcess(["ssh"], code, b"", b"")


def _chunk(cmd: str) -> bool:
    return cmd.startswith("tail -c +")


# ── the pull ──────────────────────────────────────────────────────────────

def test_a_pull_interrupted_mid_chunk_is_resumed_not_restarted(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "PULL_CHUNK_BYTES", 64 << 10)
    data = _blob(300_000, 1)
    tr, run, sleeps = _pod(tmp_path, {"reply.json": b'{"job_key": "k"}',
                                      "forecasts.npz": data})
    state = {"n": 0}

    def cut(cmd, kw):
        # the 3rd forecasts chunk: half of it arrives, then the link stalls
        if _chunk(cmd) and "forecasts.npz" in cmd:
            state["n"] += 1
            if state["n"] == 3:
                off = int(cmd.split("+", 1)[1].split()[0]) - 1
                kw["stdout"].write(data[off:off + 10_000])
                kw["stdout"].flush()
                raise subprocess.TimeoutExpired(cmd, kw["timeout"])
            if state["n"] == 4:                  # then one connection drop
                return subprocess.CompletedProcess(["ssh"], 255, b"", b"")
        return None

    run.always = cut
    out = tmp_path / "box"
    tr.pull(out)
    assert (out / "forecasts.npz").read_bytes() == data
    assert sorted(p.name for p in out.iterdir()) == ["forecasts.npz", "reply.json"]
    offs = [int(c.split("+", 1)[1].split()[0]) - 1 for c in run.cmds
            if _chunk(c) and "forecasts.npz" in c]
    # chunk 3 started at 128 KiB, kept 10 000 bytes; the retry resumed there
    assert offs[2] == 2 * (64 << 10) and offs[3] == offs[2] + 10_000 and offs[4] == offs[3]
    assert sleeps and all(s <= 60 for s in sleeps)


def test_a_slow_pod_completes_inside_the_size_scaled_bound(tmp_path, monkeypatch, caplog):
    """0.7 MB/s (2026-12-31's slowest pod) against a reply that took longer
    than the old fixed 1800 s: scaled down 1000x (B/s instead of kB/s)."""
    monkeypatch.setattr(P, "PULL_MIN_RATE_BPS", 500)
    monkeypatch.setattr(P, "PULL_CHUNK_BYTES", 64 << 10)
    monkeypatch.setattr(P, "SLOW_PULL_BPS", 5_000)
    speed = 700.0                                     # bytes per simulated second
    data = _blob(2_000_000, 2)                        # 2857 s at 700 B/s (> 1800 s)
    tr, run, _ = _pod(tmp_path, {"reply.json": b"{}", "forecasts.npz": data})
    clock = {"t": 0.0}
    tr._clock = lambda: clock["t"]
    timeouts = []

    def slow(cmd, kw):
        if not _chunk(cmd):
            return None
        r = subprocess.run(["bash", "-c", cmd], capture_output=True)
        dt = len(r.stdout) / speed
        timeouts.append((kw["timeout"], dt))
        if dt > kw["timeout"]:
            raise subprocess.TimeoutExpired(cmd, kw["timeout"])
        clock["t"] += dt
        kw["stdout"].write(r.stdout)
        return subprocess.CompletedProcess(["ssh"], 0, None, b"")

    run.always = slow
    caplog.set_level(logging.WARNING, logger="cascade.laneb_arch.pod")
    tr.pull(tmp_path / "box")
    assert (tmp_path / "box" / "forecasts.npz").read_bytes() == data
    assert clock["t"] > 1800                          # the old bound would have cut it
    assert all(t >= dt for t, dt in timeouts)
    slow_lines = [r.getMessage() for r in caplog.records if "slow pull" in r.getMessage()]
    assert len(slow_lines) == 1 and "87.203.233.21:20100" in slow_lines[0]


def test_a_box_side_ssh_killed_mid_chunk_is_resumed(tmp_path, monkeypatch):
    """2027-01-01 dry judge: the box-side ssh of a chunk SIGKILLed (rc -9, e.g.
    the OOM killer) after part of the chunk landed: the pull resumes from the
    bytes on disk (like rc 255), it never ends the attempt."""
    monkeypatch.setattr(P, "PULL_CHUNK_BYTES", 64 << 10)
    data = _blob(300_000, 3)
    tr, run, _ = _pod(tmp_path, {"reply.json": b"{}", "forecasts.npz": data})
    state = {"n": 0}

    def kill(cmd, kw):
        if _chunk(cmd) and "forecasts.npz" in cmd:
            state["n"] += 1
            if state["n"] == 2:
                off = int(cmd.split("+", 1)[1].split()[0]) - 1
                kw["stdout"].write(data[off:off + 7_000])
                kw["stdout"].flush()
                return subprocess.CompletedProcess(["ssh"], -9, b"", b"")
        return None

    run.always = kill
    out = tmp_path / "box"
    tr.pull(out)
    assert (out / "forecasts.npz").read_bytes() == data
    offs = [int(c.split("+", 1)[1].split()[0]) - 1 for c in run.cmds
            if _chunk(c) and "forecasts.npz" in c]
    assert offs[1] == 64 << 10 and offs[2] == offs[1] + 7_000


def test_a_signal_killed_pull_that_never_progresses_is_still_infra(tmp_path):
    tr, run, sleeps = _pod(tmp_path, {"reply.json": b"{}", "forecasts.npz": _blob(5000)})
    run.always = lambda cmd, kw: (subprocess.CompletedProcess(["ssh"], -9, b"", b"")
                                  if _chunk(cmd) and "forecasts" in cmd else None)
    with pytest.raises(PodInfraError, match="rc=-9"):
        tr.pull(tmp_path / "box")
    assert sum(_chunk(c) and "forecasts" in c for c in run.cmds) == P.PULL_TRIES
    assert not list((tmp_path / "box").glob("*.part"))


def test_a_persistent_pull_failure_is_still_infra_after_the_retries(tmp_path):
    tr, run, sleeps = _pod(tmp_path, {"reply.json": b"{}", "forecasts.npz": _blob(5000)})
    run.always = lambda cmd, kw: (subprocess.CompletedProcess(["ssh"], 255, b"", b"")
                                  if _chunk(cmd) and "forecasts" in cmd else None)
    with pytest.raises(PodInfraError, match="rc=255"):
        tr.pull(tmp_path / "box")
    assert sum(_chunk(c) and "forecasts" in c for c in run.cmds) == P.PULL_TRIES
    assert len(sleeps) == P.PULL_TRIES - 1
    assert not list((tmp_path / "box").glob("*.part"))


def test_the_pull_checks_the_pods_statement_and_the_allowlist(tmp_path):
    data = _blob(4000, 3)
    tr, run, _ = _pod(tmp_path, {"reply.json": b"{}", "forecasts.npz": data,
                                 "evil.sh": b"rm -rf /"})
    tr.pull(tmp_path / "a")
    assert sorted(p.name for p in (tmp_path / "a").iterdir()) == ["forecasts.npz", "reply.json"]
    assert not any("evil" in c for c in run.cmds)     # never even asked for

    # the pod lies about the hash: refetched once, then refused
    tr.manifest = lambda: {"reply.json": (2, hashlib.sha256(b"{}").hexdigest()),
                           "forecasts.npz": (len(data), "0" * 64)}
    with pytest.raises(PodInfraError, match="sha256 differs"):
        tr.pull(tmp_path / "b")
    assert sum(_chunk(c) and "forecasts" in c for c in run.cmds[-2:]) == 2

    tr2, _, _ = _pod(tmp_path / "c", {"forecasts.npz": data})
    with pytest.raises(PodInfraError, match="no reply.json"):
        tr2.pull(tmp_path / "c" / "box")
    with pytest.raises(PodInfraError, match="bad manifest"):
        P._parse_manifest(b"evil.sh 10 " + b"a" * 64)
    with pytest.raises(PodInfraError, match="bad manifest"):
        P._parse_manifest(b"reply.json 10 " + b"a" * 64 + b"\nreply.json 10 " + b"a" * 64)


def test_a_pod_stating_too_many_bytes_is_refused(tmp_path, monkeypatch):
    tr, _, _ = _pod(tmp_path, {"reply.json": b"{}"})
    monkeypatch.setattr(P, "PULL_MAX_BYTES", 1)
    with pytest.raises(PodInfraError, match="states"):
        tr.pull(tmp_path / "box")


# ── single commands: transient retries ────────────────────────────────────

def test_an_ssh_255_on_an_idempotent_command_recovers(tmp_path):
    tr, run, sleeps = _pod(tmp_path, {})
    run.faults = [_rc(255), _rc(255)]
    assert tr.ssh_retry("echo hi", timeout=5, what="t").stdout == b"hi\n"
    assert len(run.cmds) == 3 and sleeps == list(P.SSH_BACKOFF_S)


def test_a_persistent_255_fails_after_the_tries_and_other_rcs_are_final(tmp_path):
    tr, run, sleeps = _pod(tmp_path, {})
    run.always = _rc(255)
    with pytest.raises(PodInfraError, match="ssh rc=255"):
        tr.hello()
    assert len(run.cmds) == P.SSH_TRIES
    run.always, run.cmds = _rc(1), []
    with pytest.raises(PodInfraError, match="ssh rc=1"):
        tr.ssh_retry("x", timeout=5, what="t")
    assert len(run.cmds) == 1


def test_a_timed_out_bulk_push_is_not_repeated_but_a_dropped_one_is(tmp_path):
    calls = []

    def run(argv, **kw):
        calls.append(argv)
        if len(calls) == 1:
            return subprocess.CompletedProcess(argv, 255, b"", b"")
        raise subprocess.TimeoutExpired(argv, kw["timeout"])

    tr = Transport(POD, run=run, sleep=lambda s: None)
    with pytest.raises(PodInfraError, match="TimeoutExpired"):
        tr.push_dir(tmp_path, "req")
    assert len(calls) == 2                            # 255 -> again; timeout -> final


# ── the detached run ──────────────────────────────────────────────────────

def _job_stub(root: Path, *, rc: int = 0, secs: float = 0.3) -> Path:
    """``<root>/code/.venv/bin/python``: counts its launches, writes a reply."""
    count = root / "launches"
    py = root / "code" / ".venv" / "bin" / "python"
    py.parent.mkdir(parents=True, exist_ok=True)
    py.write_text(f"#!/bin/sh\necho $$ > {root}/pid\necho x >> {count}\nsleep {secs}\n"
                  f"mkdir -p {root}/out && echo '{{}}' > {root}/out/reply.json\nexit {rc}\n")
    py.chmod(0o755)
    return count


def _real_sleep(tr):
    tr._sleep = lambda s: time.sleep(0.05)


def test_a_launch_that_drops_after_starting_never_starts_a_second_run(tmp_path):
    tr, run, _ = _pod(tmp_path, {})
    _real_sleep(tr)
    count = _job_stub(tr_root := Path(tr.remote_root))

    def ran_then_dropped(cmd, kw):
        r = subprocess.run(["bash", "-c", cmd], capture_output=True)
        assert r.stdout.strip() == b"started"
        return subprocess.CompletedProcess(["ssh"], 255, b"", b"")   # ambiguous

    run.faults = [ran_then_dropped]
    tr.run_job(timeout=30)
    assert count.read_text().count("x") == 1          # the re-sent launch attached
    assert (tr_root / "run" / "rc").read_text().strip() == "0"
    assert tr.run_state() == 0


def test_poll_drops_are_ridden_out_and_a_lost_pod_is_infra(tmp_path, monkeypatch):
    tr, run, _ = _pod(tmp_path, {})
    _real_sleep(tr)
    _job_stub(Path(tr.remote_root), secs=0.4)
    polls = {"n": 0}

    def flaky(cmd, kw):
        if cmd.startswith("if test -f"):
            polls["n"] += 1
            if polls["n"] <= 3:
                return subprocess.CompletedProcess(["ssh"], 255, b"", b"")
        return None

    run.always = flaky
    tr.run_job(timeout=30)                            # 3 dropped polls, then done
    assert polls["n"] > 3

    tr2, run2, _ = _pod(tmp_path / "b", {})
    _real_sleep(tr2)
    _job_stub(Path(tr2.remote_root), secs=30)
    run2.always = lambda cmd, kw: (subprocess.CompletedProcess(["ssh"], 255, b"", b"")
                                   if cmd.startswith("if test -f") else None)
    with pytest.raises(PodInfraError, match="unreachable for"):
        tr2.run_job(timeout=60)
    _kill_stub(Path(tr2.remote_root))


def _kill_stub(root: Path) -> None:
    """The stub's own session (``setsid``): nothing else is touched."""
    import contextlib
    import signal

    with contextlib.suppress(OSError, ValueError):
        os.killpg(os.getpgid(int((root / "pid").read_text())), signal.SIGKILL)


def test_a_failed_run_is_infra_and_a_long_one_hits_the_bound(tmp_path):
    tr, _, _ = _pod(tmp_path, {})
    _real_sleep(tr)
    _job_stub(Path(tr.remote_root), rc=3, secs=0.1)
    with pytest.raises(PodInfraError, match="run rc=3"):
        tr.run_job(timeout=30)
    # a re-launch after a failed run clears the lock (that run is over)
    _job_stub(Path(tr.remote_root), rc=0, secs=0.1)
    tr.run_job(timeout=30)

    tr2, _, _ = _pod(tmp_path / "b", {})
    _real_sleep(tr2)
    _job_stub(Path(tr2.remote_root), secs=30)
    t = {"t": 0.0}

    def clock():
        t["t"] += 10.0
        return t["t"]
    tr2._clock = clock
    with pytest.raises(PodInfraError, match="still running at the 25 s bound") as e:
        tr2.run_job(timeout=25)
    assert e.value.kind == "deadline"
    _kill_stub(Path(tr2.remote_root))


def test_the_scrub_removes_the_run_dir(tmp_path):
    assert "/workspace/laneb_arch/run " in Transport(POD).scrub_command() + " "
    assert os.path.basename(P.RUN_DIR) == "run"


# ── the work-dir disk preflight's df (2027-01-02) ─────────────────────────

def test_free_bytes_reads_df_of_the_work_dir(tmp_path):
    tr, run, _ = _pod(tmp_path, {})
    free = tr.free_bytes()
    assert free > 0 and any("df -B1 --output=avail" in c for c in run.cmds)
    run.always = lambda cmd, kw: subprocess.CompletedProcess(["ssh"], 0, b"nope\n", b"")
    with pytest.raises(PodInfraError, match="df unparseable"):
        tr.free_bytes()
