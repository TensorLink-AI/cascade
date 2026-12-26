"""Lane B entry full public bench, box side (bench_entry_drive): every check
before a rent, one pod, always terminated, results pulled to a file. Fake
provider / transport; no pod, no network, no torch."""

from __future__ import annotations

import json
import struct
import subprocess
import types
from pathlib import Path

import pytest

from cascade.laneb_arch import bench_entry_drive as D
from cascade.laneb_arch.artifact import write_entry_manifest
from cascade.laneb_arch.bench_entry import RESULT_SCHEMA, pinned_revisions
from cascade.laneb_arch.handshake import HELLO_SCHEMA
from cascade.laneb_arch.pod import PodHandle, PodInfraError, Transport

ROOT = Path(__file__).resolve().parents[2]
GIT, PKG = "a" * 40, "b" * 64
IMAGE = "ghcr.io/x/judge@sha256:" + "c" * 64


def _weights(path: Path, n: int = 16) -> None:
    raw = json.dumps({"w": {"dtype": "F32", "shape": [n], "data_offsets": [0, 4 * n]}}).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * (4 * n))


def _entry(root: Path) -> str:
    (root / "model").mkdir(parents=True)
    (root / "model" / "__init__.py").write_text("def build_model(config, pyramid):\n"
                                                "    return None\n")
    (root / "config.json").write_text(json.dumps({"moe": {"d_model": 8}}))
    _weights(root / "weights.safetensors")
    write_entry_manifest(root, context=4096, weights_dtype="F32")
    from cascade.laneb_arch.artifact import canonical

    return __import__("hashlib").sha256(
        canonical(json.loads((root / "entry.json").read_text()))).hexdigest()


@pytest.fixture
def box(tmp_path):
    work = tmp_path / "work"
    digest = _entry(work / "entries" / "tmp")
    (work / "entries" / "tmp").rename(work / "entries" / digest)
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text(json.dumps({"moe": {"d_model": 8, "patch_size": 32}}))
    _weights(base / "weights.safetensors", 1000)
    arch = tmp_path / "laneb_arch.toml"
    arch.write_text(f'[lane_b_arch]\npod_sku = "L40S"\npod_image = "{IMAGE}"\n')
    data = tmp_path / "bench_data"
    rev = pinned_revisions(ROOT)["gift"]
    (data / "gift-eval").mkdir(parents=True)
    (data / "gift-eval" / "_cascade_revision.json").write_text(json.dumps({"revision": rev}))
    args = D.build_parser().parse_args([
        "--digest", digest, "--hotkey", "5Hk", "--suites", "gift", "--arch-config", str(arch),
        "--work-dir", str(work), "--base-dir", str(base), "--data-src", str(data)])
    return types.SimpleNamespace(args=args, digest=digest, work=work, data=data, tmp=tmp_path)


def _git_clean(argv, **kw):
    assert argv[:3] == ["git", "-C", str(ROOT)] and "status" in argv
    return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")


@pytest.fixture(autouse=True)
def _identity(monkeypatch):
    import cascade.eval.lane_d_handshake as H

    monkeypatch.setattr(H, "local_identity",
                        lambda root=None: types.SimpleNamespace(git_head=GIT, package_hash=PKG))


class FakeProvider:
    def __init__(self):
        self.rented, self.terminated, self.labels = [], [], []

    def rent(self, *, sku, image, label):
        assert image == IMAGE and label.startswith("laneb-bench-")
        self.labels.append(label)
        p = PodHandle(pod_id=f"pod{len(self.rented)}", host="10.0.0.1", port=22, sku="L40S")
        self.rented.append(p)
        return p

    def terminate(self, pod_id):
        self.terminated.append(pod_id)


class FakeTransport:
    remote_root = "/workspace/laneb_arch"

    def __init__(self, pod, *, fail_at=None, result=True):
        self.pod, self.fail_at, self.result = pod, fail_at, result
        self.log, self.request, self.polls = [], None, 0

    def _step(self, name):
        self.log.append(name)
        if self.fail_at == name:
            raise PodInfraError(f"{name} failed")

    def push_code_stream(self, root, head):
        self._step("code")
        assert head == GIT

    def hello(self):
        return {"schema": HELLO_SCHEMA, "git_head": GIT, "package_hash": PKG,
                "torch_build": "2.4.1+cu124/cuda-12.4", "gpu_model": "NVIDIA L40S",
                "n_gpus": 1, "credentials": [], "sandbox": "", "mem_limit_mb": 65536}

    def push_dir(self, local, name):
        self._step(f"dir:{name}")

    def push_stream(self, argv, name):
        self._step(f"stream:{name}")
        assert argv[:2] == ["tar", "-C"]

    def ssh(self, cmd, *, timeout, input_bytes=None):
        if "request.json" in cmd and input_bytes is not None:
            self.request = json.loads(input_bytes)
            self._step("request")
        elif "setsid nohup" in cmd:
            self._step("start")
        elif "exit_code" in cmd:
            self.polls += 1
            line = "RUNNING {}" if self.polls < 2 else "EXIT 0"
            return subprocess.CompletedProcess([], 0, stdout=line.encode())
        return subprocess.CompletedProcess([], 0, stdout=b"")

    def fetch_file(self, rel, local, *, timeout=600):
        self._step(f"fetch:{rel.rsplit('/', 1)[-1]}")
        if rel.endswith("bench.json"):
            if not self.result:
                raise PodInfraError("no file")
            local.write_text(json.dumps({"schema": RESULT_SCHEMA, "complete": True,
                                         "suites": {"gift": {"crps": 0.5, "mase": 0.7}}}))
        elif rel.endswith("status.json"):
            local.write_text(json.dumps({"state": "done"}))
        else:
            local.write_text("{}")


def _drive(box, **kw):
    prov = FakeProvider()
    made = []

    def transport(pod):
        t = FakeTransport(pod, **kw)
        made.append(t)
        return t

    got = D.drive(box.args, provider=prov, transport=transport, root=ROOT, run=_git_clean,
                  sleep=lambda s: None)
    return got, prov, made


def test_a_bench_rents_one_pod_streams_everything_and_terminates_it(box):
    got, prov, made = _drive(box)
    oc = got["outcome"]
    assert "error" not in oc, oc.get("error")
    assert [p.pod_id for p in prov.rented] == ["pod0"] and prov.terminated == ["pod0"]
    assert oc["terminated"] and oc["exit_code"] == "0" and oc["result"]["complete"]
    t = made[0]
    assert t.log[:4] == ["code", "dir:bench/entry", "stream:bench/data/gift-eval", "request"]
    assert "start" in t.log and "fetch:bench.json" in t.log
    req = t.request
    assert req["settings"] == {"num_samples": 100, "batch_size": 512, "max_series": 0,
                               "workers": "1"}
    assert req["suites"] == ["gift"] and req["digest"] == box.digest
    assert req["entry"]["context"] == 4096 and req["param_cap"] == int(1.10 * 1000)
    assert len(req["pyramid_sha256"]) == 64 and req["base_moe"]["d_model"] == 8
    out = box.work / "bench" / f"{box.digest}.json"
    assert json.loads(out.read_text())["schema"] == RESULT_SCHEMA


@pytest.mark.parametrize("step", ["code", "stream:bench/data/gift-eval", "start"])
def test_the_pod_is_terminated_whatever_fails(box, step):
    got, prov, _ = _drive(box, fail_at=step)
    assert prov.terminated == ["pod0"] and got["outcome"]["terminated"]
    assert "failed" in got["outcome"]["error"] and "result" not in got["outcome"]


def test_dry_run_rents_nothing(box):
    box.args.dry_run = True
    got, prov, _ = _drive(box)
    assert prov.rented == [] and "outcome" not in got
    assert got["plan"]["max_series"] == 0 and got["plan"]["pod"]["image"] == IMAGE


def test_refusals_happen_before_any_rent(box):
    prov = FakeProvider()

    def go(**over):
        for k, v in over.items():
            setattr(box.args, k, v)
        with pytest.raises(D.BenchRefused) as e:
            D.drive(box.args, provider=prov, transport=FakeTransport, root=ROOT, run=_git_clean)
        return str(e.value)

    assert "not cached" in go(digest="f" * 64)
    box.args.digest = box.digest
    assert "unknown" in go(suites="gift,nope")
    box.args.suites = "boom"
    assert "no boom data" in go()
    box.args.suites = "gift"
    (box.data / "gift-eval" / "_cascade_revision.json").write_text('{"revision": "old"}')
    assert "not the pinned" in go()
    assert prov.rented == []


def test_a_dirty_release_tree_is_refused(box):
    def dirty(argv, **kw):
        return subprocess.CompletedProcess(argv, 0, stdout=" M cascade/x.py\n", stderr="")

    with pytest.raises(D.BenchRefused, match="uncommitted"):
        D.drive(box.args, provider=FakeProvider(), transport=FakeTransport, root=ROOT, run=dirty)


def test_runner_command_is_detached_and_records_its_exit_code():
    cmd = D.runner_command("/workspace/laneb_arch")
    assert "setsid nohup" in cmd and "cascade.laneb_arch.bench_entry run" in cmd
    assert "/workspace/laneb_arch/bench/exit_code" in cmd and cmd.endswith("echo started")
    # FEV's tasks.yaml names /data/bench/fev/...: the pushed data is linked there
    assert "ln -sfn /workspace/laneb_arch/bench/data /data/bench" in cmd
    assert "--data /data/bench" in cmd


def test_wait_done_tolerates_ssh_blips_and_has_a_deadline():
    class T:
        remote_root = "/r"

        def __init__(self, lines):
            self.lines = list(lines)

        def ssh(self, cmd, *, timeout):
            x = self.lines.pop(0)
            if x is None:
                raise PodInfraError("ssh rc=255")
            return subprocess.CompletedProcess([], 0, stdout=x.encode())

    assert D.wait_done(T([None, "RUNNING {}", "EXIT 3"]), deadline_s=100,
                       sleep=lambda s: None) == "3"
    now = [0.0]

    def clock():
        now[0] += 50.0
        return now[0]

    with pytest.raises(PodInfraError, match="deadline"):
        D.wait_done(T(["RUNNING {}"] * 10), deadline_s=100, sleep=lambda s: None, clock=clock)


def test_transport_streams_never_buffer(tmp_path):
    calls = []

    def run(argv, **kw):
        calls.append((argv, kw))
        if "stdout" in kw:
            kw["stdout"].write(b'{"ok": 1}')
        return subprocess.CompletedProcess(argv, 0, stdout=b"", stderr=b"")

    tr = Transport(PodHandle(pod_id="p", host="h", port=2), run=run)
    tr.push_code_stream(Path("/rel"), GIT)
    tr.push_stream(["tar", "-C", "/d", "-cf", "-", "."], "bench/data/gift-eval")
    tr.fetch_file("bench/out/bench.json", tmp_path / "x.json")
    pipe0, pipe1 = calls[0][0][2], calls[1][0][2]
    assert calls[0][0][:2] == ["bash", "-c"] and "git -C /rel bundle create - HEAD |" in pipe0
    assert "pipefail" in pipe1 and pipe1.startswith("set -o pipefail; tar -C /d -cf - . | ssh")
    assert "input" not in calls[0][1] and json.loads((tmp_path / "x.json").read_text())["ok"]
    src = D.data_source_argv("fev", src=PodHandle(pod_id="d", host="e", port=7),
                             src_root="/data/bench")
    assert src[0] == "ssh" and src[-1] == "tar -C /data/bench/fev -cf - ."


LABEL = "disguised-mix-" + "e" * 64


def test_a_disguised_data_override_is_explicit_checked_and_rides_in_the_request(box):
    box.args.data_revision_override = LABEL
    marker = box.data / "gift-eval" / "_cascade_revision.json"
    # the pinned copy is NOT the disguised one: refused before any rent
    with pytest.raises(D.BenchRefused, match="not the pinned"):
        _drive(box)
    marker.write_text(json.dumps({"revision": LABEL}))
    got, prov, made = _drive(box)
    assert "error" not in got["outcome"] and prov.terminated == ["pod0"]
    assert made[0].request["data_revision_override"] == LABEL
    assert got["plan"]["data_revision_override"] == LABEL
    assert got["plan"]["out"].endswith(f"{box.digest}.{LABEL}.json")
    assert D.summary_lines({"disguised": True, "data_revision_override": LABEL})[0] \
        .startswith("DISGUISED data " + LABEL)


def test_a_bad_override_is_refused_before_any_rent(box):
    prov = FakeProvider()

    def go(label, suites="gift"):
        box.args.data_revision_override, box.args.suites = label, suites
        with pytest.raises(D.BenchRefused) as e:
            D.drive(box.args, provider=prov, transport=FakeTransport, root=ROOT, run=_git_clean)
        return str(e.value)

    assert "must match" in go("x y")
    assert "FEV" in go(LABEL, "gift,fev")
    assert "pinned revision" in go(pinned_revisions(ROOT)["gift"])
    assert prov.rented == []


def test_without_the_override_the_request_has_none(box):
    got, _, made = _drive(box)
    assert "data_revision_override" not in made[0].request
    assert got["plan"]["data_revision_override"] is None


def test_every_run_gets_its_own_pod_name(box):
    # live 2026-12-26: same-digest runs shared one Lium name -> crossed pods
    names = set()
    for _ in range(3):
        _, prov, _ = _drive(box)
        names.add(prov.labels[0])
    assert len(names) == 3 and all(n.startswith(f"laneb-bench-{box.digest[:10]}-") for n in names)
    assert D.pod_label("ab" * 32, token="x1") == "laneb-bench-ababababab-x1"


# ── re-runs: --pod / --keep-pod and the skips (owner 2026-12-26 "do the speed ups") ──


class ReuseProvider(FakeProvider):
    def __init__(self):
        super().__init__()
        self.attached = []

    def attach(self, name):
        self.attached.append(name)
        return PodHandle(pod_id=name, host="10.0.0.2", port=2222)


class PodState(FakeTransport):
    """A pod with state: the release it runs, a running bench, data stamps."""

    def __init__(self, pod, *, head=GIT, busy=False, stamps=None, markers=None, **kw):
        super().__init__(pod, **kw)
        self.head, self.busy = head, busy
        self.stamps = dict(stamps or {})          # suite dir name -> stamp text
        self.markers = dict(markers or {})        # suite dir name -> on-pod marker sha
        self.cmds = []

    def push_code_stream(self, root, head):
        super().push_code_stream(root, head)
        self.head = head

    def hello(self):
        self._step("hello")
        return {**super().hello(), "git_head": self.head}

    def push_stream(self, argv, name):
        super().push_stream(argv, name)
        self.markers[name.rsplit("/", 1)[-1]] = "pushed-marker"

    def ssh(self, cmd, *, timeout, input_bytes=None):
        self.cmds.append(cmd)
        if "pgrep" in cmd:
            self._step("idle-check")
            return subprocess.CompletedProcess([], 0, stdout=b"BUSY\n" if self.busy
                                               else b"IDLE\n")
        if "clean -q -ffdx" in cmd:
            self._step("clean")
        if "sha256sum" in cmd and ".pushed" in cmd:
            name = cmd.split("/data/.", 1)[1].split(".pushed", 1)[0]
            out = f"{self.stamps.get(name, '')}\n{self.markers.get(name, '')}  x\n"
            return subprocess.CompletedProcess([], 0, stdout=out.encode())
        if ".pushed" in cmd and input_bytes is not None:
            name = cmd.split("/data/.", 1)[1].split(".pushed", 1)[0]
            self.stamps[name] = input_bytes.decode()
            self._step(f"stamp:{name}")
            return subprocess.CompletedProcess([], 0, stdout=b"")
        return super().ssh(cmd, timeout=timeout, input_bytes=input_bytes)


def _drive_with(box, prov, **kw):
    made = []

    def transport(pod):
        t = PodState(pod, **kw)
        made.append(t)
        return t

    got = D.drive(box.args, provider=prov, transport=transport, root=ROOT, run=_git_clean,
                  sleep=lambda s: None)
    return got, made[0]


def _marker_sha(box):
    return D.local_marker_sha(box.data / "gift-eval", "gift")


def test_reuse_never_terminates_the_pod_it_did_not_rent(box):
    box.args.pod = "laneb-bench-abc-0"
    prov = ReuseProvider()
    got, t = _drive_with(box, prov)
    oc = got["outcome"]
    assert "error" not in oc, oc.get("error")
    assert prov.attached == ["laneb-bench-abc-0"] and prov.rented == []
    assert prov.terminated == [] and oc["terminated"] is False and oc["kept"]
    assert oc["rented"] is False and oc["result"]["complete"]
    # the handshake ran again; the GPU type came from the pod (attach knows none)
    assert t.log[0] == "idle-check" and "hello" in t.log and oc["pod"]["sku"] == "L40S"


@pytest.mark.parametrize("step", ["hello", "stream:bench/data/gift-eval", "start",
                                  "idle-check"])
def test_reuse_never_terminates_whatever_fails(box, step):
    box.args.pod = "laneb-bench-abc-0"
    prov = ReuseProvider()
    got, _ = _drive_with(box, prov, fail_at=step)
    assert prov.terminated == [] and got["outcome"]["terminated"] is False
    assert "failed" in got["outcome"]["error"]


def test_reuse_refuses_a_busy_pod_and_leaves_it_alone(box):
    box.args.pod = "laneb-bench-abc-0"
    prov = ReuseProvider()
    got, t = _drive_with(box, prov, busy=True)
    assert "already running" in got["outcome"]["error"] and prov.terminated == []
    assert t.log == ["idle-check"]                  # nothing pushed onto a running bench


def test_reuse_accepts_only_this_tools_pods(box):
    prov = ReuseProvider()
    for name in ("cascade-pod-0", "laneb-arch-0123456789-0", "eval-host"):
        box.args.pod = name
        with pytest.raises(D.BenchRefused, match="laneb-bench"):
            D.drive(box.args, provider=prov, transport=PodState, root=ROOT, run=_git_clean)
    assert prov.attached == [] and prov.rented == [] and prov.terminated == []


def test_reuse_skips_code_and_data_already_on_the_pod(box):
    box.args.pod = "laneb-bench-abc-0"
    sha = _marker_sha(box)
    got, t = _drive_with(box, ReuseProvider(), stamps={"gift-eval": sha},
                         markers={"gift-eval": sha})
    assert "error" not in got["outcome"], got["outcome"].get("error")
    assert "code" not in t.log and "clean" not in t.log          # same HEAD + package hash
    assert not any(x.startswith("stream:") for x in t.log)        # same data marker
    assert got["outcome"]["streamed"] == [] and "dir:bench/entry" in t.log


def test_reuse_pushes_and_cleans_an_older_release(box):
    box.args.pod = "laneb-bench-abc-0"
    got, t = _drive_with(box, ReuseProvider(), head="9" * 40)
    assert "error" not in got["outcome"], got["outcome"].get("error")
    i = t.log.index("code")
    assert t.log[i + 1:i + 3] == ["clean", "hello"]               # re-handshake after the push
    clean = next(c for c in t.cmds if "clean -q -ffdx" in c)
    assert "-e /.venv -e /benchmarks/.venv" in clean              # judge link + sidecar venv kept


@pytest.mark.parametrize("stamp,marker", [("", "same"), ("same", "other"), ("old", "old")])
def test_reuse_streams_data_unless_the_complete_push_matches(box, stamp, marker):
    box.args.pod = "laneb-bench-abc-0"
    sha = _marker_sha(box)
    fix = {"same": sha, "": "", "other": "f" * 64, "old": "e" * 64}
    got, t = _drive_with(box, ReuseProvider(), stamps={"gift-eval": fix[stamp]},
                         markers={"gift-eval": fix[marker]})
    assert got["outcome"]["streamed"] == ["gift"]
    # stamp cleared before the stream and written only after it
    i = t.log.index("stream:bench/data/gift-eval")
    assert t.log[i + 1] == "stamp:gift-eval" and t.stamps["gift-eval"] == sha
    rm = [n for n, c in enumerate(t.cmds) if "rm -f" in c and ".gift-eval.pushed" in c]
    wr = [n for n, c in enumerate(t.cmds) if c.startswith("cat > ") and ".pushed" in c]
    assert rm and wr and rm[0] < wr[0]


def test_keep_pod_rents_and_does_not_terminate(box):
    box.args.keep_pod = True
    prov = ReuseProvider()
    got, t = _drive_with(box, prov)
    oc = got["outcome"]
    assert [p.pod_id for p in prov.rented] == ["pod0"] and prov.attached == []
    assert prov.terminated == [] and oc["kept"] and oc["terminated"] is False
    # a fresh pod: no idle check, no clean, everything pushed; the stamp lets
    # the next --pod run skip the data
    assert "idle-check" not in t.log and "clean" not in t.log and "code" in t.log
    assert t.stamps["gift-eval"] == _marker_sha(box)


def test_keep_pod_survives_a_failure_too(box):
    box.args.keep_pod = True
    prov = ReuseProvider()
    got, _ = _drive_with(box, prov, fail_at="start")
    assert prov.terminated == [] and got["outcome"]["kept"]


def test_default_path_is_unchanged_rent_push_all_terminate(box):
    prov = ReuseProvider()
    got, t = _drive_with(box, prov, stamps={"gift-eval": _marker_sha(box)},
                         markers={"gift-eval": _marker_sha(box)})
    oc = got["outcome"]
    assert prov.attached == [] and prov.terminated == ["pod0"] and oc["terminated"]
    assert "kept" not in oc and oc["rented"]
    # never a skip on a pod this run rented: code and data always pushed
    assert t.log[:4] == ["code", "hello", "dir:bench/entry", "stream:bench/data/gift-eval"]
    assert "idle-check" not in t.log and "clean" not in t.log
    assert not any(x.startswith("stamp:") for x in t.log)
    assert not any(".pushed" in c for c in t.cmds)              # no stamp traffic at all
    assert box.args.workers == "1" and t.request["settings"]["workers"] == "1"


def test_dry_run_plan_names_the_pod_mode(box):
    box.args.dry_run, box.args.pod = True, "laneb-bench-abc-0"
    prov = ReuseProvider()
    got = D.drive(box.args, provider=prov, transport=PodState, root=ROOT, run=_git_clean)
    assert got["plan"]["pod"]["reuse"] == "laneb-bench-abc-0" and not got["plan"]["pod"]["keep"]
    assert prov.attached == []


def test_the_runner_clears_a_previous_runs_output():
    cmd = D.runner_command("/w")
    assert "rm -rf /w/bench/exit_code /w/bench/out" in cmd
    assert cmd.index("/w/bench/out") < cmd.index("setsid nohup")


def test_sku_of_a_reused_pod_is_the_allowed_type_it_reports(box):
    cfg = types.SimpleNamespace()
    assert D.sku_of_gpu("NVIDIA L40S", cfg) == "L40S"
    assert D.sku_of_gpu("NVIDIA L40", cfg) == "L40"
    assert D.sku_of_gpu("NVIDIA RTX 6000 Ada Generation", cfg) == "RTX6000"
    assert D.sku_of_gpu("NVIDIA B200", cfg) == ""


def test_attach_resolves_a_running_pod_and_rents_nothing():
    from cascade.laneb_arch.dispatch import LiumJudgeProvider

    class Lium:
        def __init__(self, addr):
            self.addr, self.launched = addr, []

        def live_pod_address(self, name):
            return self.addr

        def launch(self, spec):                       # pragma: no cover — must not run
            self.launched.append(spec)

    jp = LiumJudgeProvider.__new__(LiumJudgeProvider)
    jp.provider = Lium(types.SimpleNamespace(ip="1.2.3.4", ssh_port=4022))
    h = jp.attach("laneb-bench-x-0")
    assert (h.pod_id, h.host, h.port, h.sku) == ("laneb-bench-x-0", "1.2.3.4", 4022, "")
    jp.provider = Lium(None)
    with pytest.raises(PodInfraError, match="not listed RUNNING"):
        jp.attach("laneb-bench-x-0")
