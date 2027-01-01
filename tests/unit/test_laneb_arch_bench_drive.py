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


def test_the_pinned_reference_is_benched_as_the_judge_opens_it(box):
    import hashlib

    from cascade.laneb_arch.config import reference_digest

    base = box.tmp / "base"
    pins = {k: hashlib.sha256((base / f).read_bytes()).hexdigest()
            for k, f in (("config_sha256", "config.json"),
                         ("weights_sha256", "weights.safetensors"))}
    ref = {"label": "ref", "key": "lane-b-arch/reference/x", **pins}
    rd = reference_digest(ref)
    (box.work / "reference").mkdir()
    base.rename(box.work / "reference" / rd)
    (box.work / "reference" / rd / ".complete").write_text("cache bookkeeping")
    arch = box.tmp / "laneb_arch.toml"
    arch.write_text(arch.read_text() + "\n[lane_b_arch.reference]\n" + "".join(
        f'{k} = "{v}"\n' for k, v in ref.items()))
    args = D.build_parser().parse_args([
        "--digest", rd, "--hotkey", "reference", "--suites", "gift", "--reference",
        "--arch-config", str(arch), "--work-dir", str(box.work), "--data-src", str(box.data),
        "--out", str(box.tmp / "ref.json")])
    box.args = args
    got, prov, made = _drive(box)
    assert "error" not in got["outcome"] and prov.terminated == ["pod0"]
    req = made[0].request
    assert req["model"] == "reference" and req["entry"]["context"] == 4096
    assert req["entry"]["format"] == "lane-b-reference"
    staged = box.work / "bench" / f"ref-{rd}"
    assert got["plan"]["entry_dir"] == str(staged)
    # only the judge's two files reach the pod (a cache marker would be refused)
    assert sorted(p.name for p in staged.iterdir()) == ["config.json", "weights.safetensors"]
    # refused: an entry digest, or an explicit base / entry dir
    with pytest.raises(D.BenchRefused, match="not the pinned reference"):
        D.drive(D.build_parser().parse_args([
            "--digest", box.digest, "--hotkey", "x", "--reference", "--arch-config", str(arch),
            "--work-dir", str(box.work), "--data-src", str(box.data)]),
            provider=FakeProvider(), transport=FakeTransport, root=ROOT, run=_git_clean)


def test_an_entry_with_calendar_and_graph_inputs_is_benched_text_is_refused(box):
    work = box.work
    for chans, ok in ((["calendar/1", "graph/1"], True), (["text/1"], False)):
        d = work / "entries" / "side"
        if d.exists():
            import shutil

            shutil.rmtree(d)
        (d / "model").mkdir(parents=True)
        (d / "model" / "__init__.py").write_text("def build_model(config, pyramid):\n"
                                                 "    return None\n")
        (d / "config.json").write_text(json.dumps({"moe": {"d_model": 8}}))
        _weights(d / "weights.safetensors")
        write_entry_manifest(d, context=4096, weights_dtype="F32", fmt="laneb-arch/2",
                             side_inputs=chans)
        from cascade.laneb_arch.artifact import canonical

        dg = __import__("hashlib").sha256(canonical(json.loads((d / "entry.json")
                                                                .read_text()))).hexdigest()
        box.args.digest, box.args.entry_dir = dg, d
        if ok:
            got, prov, made = _drive(box)
            assert "error" not in got["outcome"], got["outcome"].get("error")
            assert made[0].request["entry"]["side_inputs"] == chans
        else:
            with pytest.raises(D.BenchRefused):
                _drive(box)


def test_timestamps_needs_an_entry_that_declares_calendar(box):
    box.args.side_calendar = "timestamps"
    with pytest.raises(D.BenchRefused, match="calendar/1"):
        _drive(box)


@pytest.mark.parametrize("step", [None, "start"])
def test_the_bench_pod_is_scrubbed_before_it_is_terminated(box, step):
    """Owner 2026-12-26: the entry leaves the pod before the terminate, on
    success and on failure."""
    order = []

    class Scrubbing(FakeTransport):
        def scrub(self):
            order.append("scrub")

    class Provider(FakeProvider):
        def terminate(self, pod_id):
            order.append("terminate")
            super().terminate(pod_id)

    prov = Provider()
    got = D.drive(box.args, provider=prov,
                  transport=lambda pod: Scrubbing(pod, fail_at=step), root=ROOT,
                  run=_git_clean, sleep=lambda s: None)
    assert order == ["scrub", "terminate"]
    assert got["outcome"]["scrubbed"] and got["outcome"]["terminated"]
