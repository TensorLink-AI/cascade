"""Lane D king publication in bounded memory, and its trigger folder.

``publish_king`` spools the vault entry to disk (hashed as it streams), sends
each mirror the spooled file and re-hashes every read-back in chunks of
``cascade.lane_d.storage.STREAM_CHUNK_BYTES``; a client without the optional
``put_file`` / ``get_to`` pair is still served through the bytes methods.
``king-check --path-unit`` fails while the installed path unit does not watch
the folder the validator writes publish requests to.

The chunk is patched to 64 bytes and the checkpoint is the 2 KiB W13 fixture:
no large file, no network, no credential. The fakes fail the test when asked
for, or handed, more than one chunk at once.
"""

from __future__ import annotations

import io
import json
import os
import signal
from collections import namedtuple
from pathlib import Path

import pytest

from cascade.lane_d import mirrors as mirrors_mod
from cascade.lane_d import ops_jobs, publish, storage
from cascade.lane_d.hippius_vault import S3VaultStorage
from cascade.lane_d.storage import FilesystemStorage
from tests.accept.w13.helpers import MIRRORS, FakeMirror, every_mirror, vault_with_king

REPO = Path(__file__).resolve().parents[2]
SYSTEMD = REPO / "deploy" / "laned" / "systemd"
CHUNK = 64
MANIFEST = "manifest.json"          # small JSON: read and written whole by design
HOTKEY = "5" + "H" * 47
WEIGHTS = "weights.safetensors"
Usage = namedtuple("Usage", "total used free")


@pytest.fixture(autouse=True)
def small_chunk(monkeypatch):
    monkeypatch.setattr(storage, "STREAM_CHUNK_BYTES", CHUNK)


class Sink:
    """Passes writes on and fails on one larger than a chunk."""

    def __init__(self, out, sizes: list[int]):
        self._out, self._sizes = out, sizes

    def write(self, chunk):
        assert len(chunk) <= CHUNK, f"{len(chunk)} bytes in one write"
        self._sizes.append(len(chunk))
        return self._out.write(chunk)


class StreamVault(FilesystemStorage):
    """The filesystem vault; a whole ``get`` of more than one chunk fails."""

    def __init__(self, root):
        super().__init__(root)
        self.writes: list[int] = []
        self.streamed: list[str] = []

    def get(self, key):
        data = super().get(key)
        assert key.endswith(MANIFEST) or len(data) <= CHUNK, f"whole get of {key}"
        return data

    def get_to(self, key, fileobj):
        self.streamed.append(key)
        super().get_to(key, Sink(fileobj, self.writes))


class BytesVault:
    """A vault with the bytes methods only."""

    def __init__(self, inner):
        self._inner = inner

    def get(self, key):
        return self._inner.get(key)

    def list(self, prefix):
        return self._inner.list(prefix)


class StreamMirror(FakeMirror):
    """A mirror with ``put_file`` / ``get_to``; its bytes methods fail on more
    than one chunk, and it never reads or writes more than a chunk at once."""

    def __init__(self, name):
        super().__init__(name)
        self.sources: list[Path] = []
        self.reads: list[int] = []

    def put(self, key, data):
        assert key.endswith(MANIFEST) or len(data) <= CHUNK, f"whole put of {key}"
        super().put(key, data)

    def get(self, key):
        data = super().get(key)
        assert key.endswith(MANIFEST) or len(data) <= CHUNK, f"whole get of {key}"
        return data

    def put_file(self, key, path):
        self.calls.append(("put_file", key))
        self.sources.append(Path(path))
        buf = bytearray()
        with open(path, "rb") as f:
            while chunk := f.read(CHUNK):
                buf += chunk
        self.objects[key] = bytes(self.transform(key, bytes(buf)))

    def get_to(self, key, fileobj):
        self.calls.append(("get_to", key))
        if key not in self.objects:
            raise KeyError(key)
        data = self.objects[key]
        for i in range(0, len(data), CHUNK):
            self.reads.append(len(data[i:i + CHUNK]))
            fileobj.write(data[i:i + CHUNK])


class CorruptingStreamMirror(StreamMirror):
    def transform(self, key, data):
        return bytes([data[0] ^ 0xFF]) + data[1:] if key.endswith(WEIGHTS) else data


@pytest.fixture
def king(tmp_path):
    vault, digest, files = vault_with_king(tmp_path, HOTKEY)
    spool = tmp_path / "spool"
    spool.mkdir()
    assert len(files[WEIGHTS]) > 4 * CHUNK and len(files["model.py"]) <= CHUNK
    return {"vault": StreamVault(tmp_path / "vault"), "digest": digest, "files": files,
            "spool": spool, "prefix": f"lane-d-kings/{digest}/",
            "vault_file": tmp_path / "vault" / "lane-d" / HOTKEY / digest / WEIGHTS}


def _publish(king, mirrors, alerts=None, vault=None):
    return publish.publish_king(
        hotkey=HOTKEY, digest=king["digest"], vault=vault or king["vault"], mirrors=mirrors,
        alert=(alerts if alerts is not None else []).append, spool_dir=king["spool"],
        **every_mirror(publish.publish_king))


def _writes(mirrors) -> list[tuple[str, str]]:
    return [c for m in mirrors.values() for c in m.calls if c[0] in ("put", "put_file")]


# ── publish_king ─────────────────────────────────────────────────────────────


def test_a_streaming_client_gets_the_spooled_file_and_chunked_reads(king):
    ms = {name: StreamMirror(name) for name in MIRRORS}
    out = _publish(king, ms)
    assert out["mirrors"] == {name: "ok" for name in MIRRORS}
    weights = king["prefix"] + WEIGHTS
    for m in ms.values():
        assert ("put_file", weights) in m.calls and ("put", weights) not in m.calls
        assert ("get_to", weights) in m.calls and ("get", weights) not in m.calls
        assert ("put", king["prefix"] + "model.py") in m.calls, "one chunk or less: bytes put"
        assert {k[len(king["prefix"]):]: v for k, v in m.objects.items()
                if not k.endswith(MANIFEST)} == king["files"]
        assert all(p.parent.parent == king["spool"]
                   and p.parent.name.startswith(publish.SPOOL_PREFIX) for p in m.sources)
    assert publish.verify_mirrors(king["digest"], ms) == {name: "ok" for name in MIRRORS}


def test_no_step_holds_more_than_one_chunk(king):
    """The fakes fail on a whole large object; every stream moved in chunks."""
    ms = {name: StreamMirror(name) for name in MIRRORS}
    _publish(king, ms)
    vault = king["vault"]
    assert any(k.endswith(WEIGHTS) for k in vault.streamed)
    assert vault.writes and max(vault.writes) <= CHUNK
    assert sum(vault.writes) == sum(len(v) for v in king["files"].values())
    for m in ms.values():
        assert m.reads and max(m.reads) <= CHUNK
    # the read-only re-hash (king-check) keeps nothing and streams the same way
    vault.writes.clear()
    _, _, paths = publish._vault_files(vault, HOTKEY, king["digest"])
    assert paths == {} and vault.writes and max(vault.writes) <= CHUNK


def test_a_bytes_only_vault_and_mirrors_still_publish(king):
    ms = {name: FakeMirror(name) for name in MIRRORS}
    out = _publish(king, ms, vault=BytesVault(FilesystemStorage(king["vault"].root)))
    assert out["mirrors"] == {name: "ok" for name in MIRRORS}
    for m in ms.values():
        assert m.objects[king["prefix"] + WEIGHTS] == king["files"][WEIGHTS]
        assert {c[0] for c in m.calls} <= {"put", "get"}
    assert list(king["spool"].iterdir()) == []


@pytest.mark.parametrize("damage", ["flipped", "longer", "shorter"])
def test_a_corrupt_vault_file_writes_no_mirror(king, damage):
    data = king["files"][WEIGHTS]
    king["vault_file"].write_bytes({"flipped": bytes([data[0] ^ 1]) + data[1:],
                                    "longer": data + b"x", "shorter": data[:-1]}[damage])
    ms = {name: StreamMirror(name) for name in MIRRORS}
    alerts: list[dict] = []
    with pytest.raises(publish.PublishError) as e:
        _publish(king, ms, alerts)
    assert e.value.code == "vault_digest_mismatch"
    assert [a["code"] for a in alerts] == ["vault_digest_mismatch"]
    assert _writes(ms) == [] and all(m.objects == {} for m in ms.values())
    assert list(king["spool"].iterdir()) == [], "the spool is removed on a refusal"


def test_a_mirror_that_reads_back_other_bytes_is_refused(king):
    ms = {name: StreamMirror(name) for name in MIRRORS}
    ms["hf"] = CorruptingStreamMirror("hf")
    alerts: list[dict] = []
    with pytest.raises(publish.PublishError) as e:
        _publish(king, ms, alerts)
    assert e.value.code == "mirror_digest_mismatch"
    assert alerts and alerts[-1]["code"] == "mirror_digest_mismatch"
    assert publish.verify_mirrors(king["digest"], ms)["hf"] == "digest_mismatch"
    assert list(king["spool"].iterdir()) == [], "the spool is removed on a failure"


def test_the_spool_is_removed_after_a_publication(king):
    ms = {name: StreamMirror(name) for name in MIRRORS}
    _publish(king, ms)
    assert list(king["spool"].iterdir()) == []
    assert ms["hub"].sources and not any(p.exists() for p in ms["hub"].sources)


def test_a_full_spool_disk_is_refused_before_anything_moves(king, monkeypatch):
    manifest = json.loads(king["vault"].get(
        f"lane-d/{HOTKEY}/{king['digest']}/manifest.json"))
    need = publish.spool_bytes_needed(manifest)
    sizes = [len(v) for v in king["files"].values()]
    assert need == sum(sizes) + max(sizes) + publish.SPOOL_MARGIN_BYTES
    asked: list[Path] = []

    def usage(path, free):
        asked.append(Path(path))
        return Usage(10 * need, 0, free)

    ms = {name: StreamMirror(name) for name in MIRRORS}
    alerts: list[dict] = []
    monkeypatch.setattr(publish.shutil, "disk_usage", lambda p: usage(p, need - 1))
    with pytest.raises(publish.PublishError) as e:
        _publish(king, ms, alerts)
    assert e.value.code == "spool_disk_low" and str(need) in e.value.detail
    assert asked and asked[0].parent == king["spool"]
    assert king["vault"].streamed == [] and _writes(ms) == [] and alerts == []
    assert list(king["spool"].iterdir()) == []
    monkeypatch.setattr(publish.shutil, "disk_usage", lambda p: usage(p, need))
    assert _publish(king, ms)["mirrors"] == {name: "ok" for name in MIRRORS}


# ── the production adapters ──────────────────────────────────────────────────


class ChunkBody:
    """A boto3 ``StreamingBody`` stand-in: sized reads of at most one chunk."""

    def __init__(self, data: bytes, reads: list[int]):
        self._io, self._reads, self.closed = io.BytesIO(data), reads, False

    def read(self, amt=None):
        assert amt is not None and amt <= CHUNK, f"read({amt})"
        self._reads.append(amt)
        return self._io.read(amt)

    def close(self):
        self.closed = True


class ChunkBoto:
    def __init__(self):
        self.objects: dict[str, bytes] = {}
        self.reads: list[int] = []
        self.uploads: list[dict] = []
        self.bodies: list[ChunkBody] = []

    def upload_file(self, Filename, Bucket, Key, ExtraArgs=None, Config=None):
        self.uploads.append({"bucket": Bucket, "key": Key, "extra": ExtraArgs,
                             "threshold": Config.multipart_threshold,
                             "part": Config.multipart_chunksize,
                             "threads": Config.max_concurrency})
        self.objects[Key] = Path(Filename).read_bytes()

    def put_object(self, **kw):
        raise AssertionError("a spooled file goes through upload_file")

    def get_object(self, *, Bucket, Key):
        if Key not in self.objects:
            e = Exception("NoSuchKey")
            e.response = {"Error": {"Code": "NoSuchKey"},
                          "ResponseMetadata": {"HTTPStatusCode": 404}}
            raise e
        self.bodies.append(ChunkBody(self.objects[Key], self.reads))
        return {"Body": self.bodies[-1]}


def test_s3_mirror_uploads_the_file_in_chunk_parts_and_reads_in_chunks(tmp_path):
    boto = ChunkBoto()
    mirror = mirrors_mod.S3Mirror(lambda: boto, bucket="kings")
    src = tmp_path / "blob"
    src.write_bytes(os.urandom(5 * CHUNK + 7))
    mirror.put_file("lane-d-kings/x/blob", src)
    assert boto.uploads == [{"bucket": "kings", "key": "lane-d-kings/x/blob",
                             "extra": {"ContentType": "application/octet-stream"},
                             "threshold": CHUNK, "part": CHUNK,
                             "threads": mirrors_mod.TRANSFER_THREADS}]
    out = io.BytesIO()
    mirror.get_to("lane-d-kings/x/blob", out)
    assert out.getvalue() == src.read_bytes()
    assert max(boto.reads) <= CHUNK and boto.bodies[-1].closed
    with pytest.raises(KeyError):
        mirror.get_to("lane-d-kings/x/absent", io.BytesIO())


def test_s3_vault_reads_in_chunks():
    boto = ChunkBoto()
    boto.objects["lane-d/hk/d/blob"] = os.urandom(3 * CHUNK + 1)

    class Client:
        bucket = "vault"

        def __call__(self):
            return boto

    vault = S3VaultStorage(Client())
    out = io.BytesIO()
    vault.get_to("lane-d/hk/d/blob", out)
    assert out.getvalue() == boto.objects["lane-d/hk/d/blob"]
    assert max(boto.reads) <= CHUNK and boto.bodies[-1].closed
    with pytest.raises(KeyError):
        vault.get_to("lane-d/hk/d/absent", io.BytesIO())


class EntryNotFoundError(Exception):
    pass


class PathRepoApi:
    """An HF-shaped API: uploads by path only, downloads to ``local_dir``."""

    def __init__(self):
        self.files: dict[str, bytes] = {}
        self.sources: list[object] = []
        self.dirs: list[Path] = []

    def create_repo(self, repo_id, *, repo_type, private, exist_ok):
        assert private is False and exist_ok is True

    def upload_file(self, *, path_or_fileobj, path_in_repo, repo_id, repo_type, commit_message):
        self.sources.append(path_or_fileobj)
        self.files[path_in_repo] = (path_or_fileobj if isinstance(path_or_fileobj, bytes)
                                    else Path(path_or_fileobj).read_bytes())

    def hf_hub_download(self, *, repo_id, filename, repo_type, local_dir):
        self.dirs.append(Path(local_dir))
        if filename not in self.files:
            raise EntryNotFoundError(filename)
        p = Path(local_dir) / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(self.files[filename])
        return str(p)


def test_repo_mirror_uploads_by_path_and_downloads_under_tmp_dir(tmp_path):
    api = PathRepoApi()
    work = tmp_path / "work"
    work.mkdir()
    mirror = mirrors_mod.hf_mirror(api, tmp_dir=work)
    src = tmp_path / "blob"
    src.write_bytes(os.urandom(5 * CHUNK + 7))
    key = "lane-d-kings/x/blob"
    mirror.put_file(key, src)
    assert api.sources == [str(src)], "the API reads the file itself"
    sizes: list[int] = []
    out = io.BytesIO()
    mirror.get_to(key, Sink(out, sizes))
    assert out.getvalue() == src.read_bytes() and max(sizes) <= CHUNK
    assert mirror.get(key) == src.read_bytes()
    with pytest.raises(KeyError):
        mirror.get_to("lane-d-kings/x/absent", io.BytesIO())
    assert all(d.parent == work for d in api.dirs) and len(api.dirs) == 3
    assert list(work.iterdir()) == [], "each download dir is removed"
    hub = mirrors_mod.hub_mirror(api, namespace="ns", context=8192, hotkey=HOTKEY,
                                 digest="a" * 64, tmp_dir=work)
    assert hub.tmp_dir == work


def test_filesystem_storage_streams_both_ways(tmp_path):
    fs = FilesystemStorage(tmp_path / "fs")
    src = tmp_path / "blob"
    src.write_bytes(os.urandom(3 * CHUNK + 5))
    fs.put_file("a/b", src)
    assert fs.get("a/b") == src.read_bytes() and fs.list("a/") == ["a/b"]
    sizes: list[int] = []
    out = io.BytesIO()
    fs.get_to("a/b", Sink(out, sizes))
    assert out.getvalue() == src.read_bytes() and max(sizes) <= CHUNK
    with pytest.raises(KeyError):
        fs.get_to("a/absent", io.BytesIO())


# ── the king-publish job ─────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def crowned_run(tmp_path_factory):
    from tests.accept.w17 import helpers as w17

    return w17.crowned(tmp_path_factory.mktemp("king-publish-streaming"))


@pytest.fixture
def rig(tmp_path, monkeypatch, crowned_run):
    import cascade.shared.chain as chain
    from tests.accept.w13 import test_w13_publication_wiring as wiring

    t = wiring._testnet_report(tmp_path, crowned_run)
    monkeypatch.setattr(chain, "open_wallet", lambda *a, **k: t["signer"])
    t["argv"] = ["king-publish", "--state", str(t["state"]), "--intake-state-dir",
                 str(t["intake"]), "--index", str(t["tmp"] / "index.json"),
                 "--signer-ss58", t["signer"].ss58_address, *wiring._fs(t)]
    return t


def _spools(monkeypatch) -> list[Path]:
    made: list[Path] = []
    real = publish.tempfile.mkdtemp

    def mkdtemp(*a, **kw):
        made.append(Path(real(*a, **kw)))
        return str(made[-1])

    monkeypatch.setattr(publish.tempfile, "mkdtemp", mkdtemp)
    return made


def _last(capsys) -> dict:
    return json.loads(capsys.readouterr().out.strip().splitlines()[-1])


def test_the_job_spools_beside_the_state_file_by_default(rig, monkeypatch, capsys):
    made = _spools(monkeypatch)
    before = sorted(p.name for p in rig["state"].parent.iterdir())
    assert ops_jobs.main(rig["argv"]) == 0
    assert _last(capsys)["action"] == "published"
    assert [p.parent for p in made] == [rig["state"].parent]
    assert made[0].name.startswith(publish.SPOOL_PREFIX) and not made[0].exists()
    assert sorted(p.name for p in rig["state"].parent.iterdir()) == before


def test_the_job_spools_under_spool_dir(rig, monkeypatch, capsys):
    made = _spools(monkeypatch)
    spool = rig["tmp"] / "elsewhere"
    spool.mkdir()
    assert ops_jobs.main([*rig["argv"], "--spool-dir", str(spool)]) == 0
    assert [p.parent for p in made] == [spool] and list(spool.iterdir()) == []


def test_the_job_refuses_a_full_spool_disk(rig, monkeypatch, capsys):
    monkeypatch.setattr(publish.shutil, "disk_usage", lambda p: Usage(1 << 40, 0, 1 << 20))
    assert ops_jobs.main(rig["argv"]) == 1
    out = _last(capsys)
    assert out["action"] == "failed" and "spool_disk_low" in out["reason"]
    assert not (rig["tmp"] / "index.json").exists()
    assert not list((rig["tmp"] / "mirrors").rglob("*.safetensors"))
    assert not list(rig["state"].parent.glob(publish.SPOOL_PREFIX + "*"))


def test_sigterm_during_a_publication_still_removes_the_spool(rig, monkeypatch, capsys):
    made = _spools(monkeypatch)
    stray: list[int] = []
    mine = lambda *a: stray.append(1)  # noqa: E731 — a stray SIGTERM must not kill pytest
    prev = signal.signal(signal.SIGTERM, mine)
    try:
        def put(self, key, data):
            assert made and made[0].exists()
            os.kill(os.getpid(), signal.SIGTERM)
            for _ in range(1000):          # the handler runs between bytecodes
                pass
            raise AssertionError("SIGTERM did not end the job")

        monkeypatch.setattr(FilesystemStorage, "put", put)
        with pytest.raises(SystemExit) as e:
            ops_jobs.main(rig["argv"])
        assert e.value.code == 128 + signal.SIGTERM
        assert signal.getsignal(signal.SIGTERM) is mine, "the job restores the handler"
    finally:
        signal.signal(signal.SIGTERM, prev)
    assert stray == [] and made and not made[0].exists()
    assert not (rig["tmp"] / "index.json").exists()


# ── the trigger folder (king-check --path-unit) ──────────────────────────────


def _unit(tmp_path, watched: str) -> Path:
    unit = tmp_path / "cascade-laned-king-publish.path"
    unit.write_text(f"# comment\n[Path]\nPathChanged={watched}\n"
                    "Unit=cascade-laned-king-publish.service\n")
    return unit


def _check(tmp_path, state: Path, *extra: str) -> int:
    return ops_jobs.main(["king-check", "--state", str(state), "--index",
                          str(tmp_path / "index.json"), "--signer-ss58", HOTKEY, *extra])


def test_king_check_passes_a_path_unit_on_the_request_folder(tmp_path, capsys):
    state = tmp_path / "state" / "lane_d_state.json"
    state.parent.mkdir()
    want = publish.publish_request_path(state, 123).parent
    assert want == state.parent / "lane_d_publish_requests"
    assert _check(tmp_path, state, "--path-unit", str(_unit(tmp_path, str(want)))) == 0
    assert _last(capsys)["problems"] == {}
    assert _check(tmp_path, state) == 0, "without --path-unit nothing is read"


def test_king_check_fails_a_path_unit_on_another_folder(tmp_path, capsys):
    state = tmp_path / "state" / "lane_d_state.json"
    state.parent.mkdir()
    other = tmp_path / "cascade-state" / "lane-d" / "lane_d_publish_requests"
    log = tmp_path / "jobs.log"
    assert _check(tmp_path, state, "--path-unit", str(_unit(tmp_path, str(other))),
                  "--log-file", str(log)) == 1
    assert _last(capsys)["problems"] == {"path_unit": ["path_unit_mismatch"]}
    assert "CRITICAL" in log.read_text() and "lane_d_ops_king_unpublished" in log.read_text()


def test_king_check_fails_a_missing_path_unit(tmp_path, capsys):
    state = tmp_path / "state" / "lane_d_state.json"
    state.parent.mkdir()
    assert _check(tmp_path, state, "--path-unit", str(tmp_path / "absent.path")) == 1
    assert _last(capsys)["problems"] == {"path_unit": ["path_unit_unreadable"]}


def test_the_templates_agree_and_the_check_is_wired():
    env = dict(line.split("=", 1) for line in
               (SYSTEMD / "cascade-laned-jobs.env.example").read_text().splitlines()
               if line and not line.startswith("#") and "=" in line)
    path_unit = SYSTEMD / "cascade-laned-king-publish.path"
    assert ops_jobs._path_unit_problem(path_unit, Path(env["LANED_STATE"])) is None
    assert ops_jobs._path_unit_problem(path_unit, Path("/root/cascade/lane_d_state.json")) \
        == "path_unit_mismatch", "a deployment with another state dir must edit the unit"
    assert env["LANED_PUBLISH_PATH_UNIT"].endswith("/cascade-laned-king-publish.path")
    check = (SYSTEMD / "cascade-laned-king-check.service").read_text()
    assert "--path-unit ${LANED_PUBLISH_PATH_UNIT}" in check
    service = (SYSTEMD / "cascade-laned-king-publish.service").read_text()
    assert "MemoryMax=1G" in service


# ── king-check / king-publish read the persisted reports one at a time ──────
# 2026-12-18: 166 reports (491 MB) loaded at once broke king-check's 256 MB
# systemd cap every hour from 06:50 UTC.


def _persist(state: Path, boundary: int, crowned=None) -> Path:
    from cascade.validator.lane_d_state import report_path

    p = report_path(state, boundary)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"boundary": boundary, "crowned": crowned}), encoding="utf-8")
    return p


def test_iter_reports_yields_ascending_one_at_a_time(tmp_path):
    state = tmp_path / "lane_d_state.json"
    for b in (900, 1800, 2700):
        _persist(state, b)
    it = ops_jobs._iter_reports(state)
    assert next(it)["boundary"] == 900
    # lazy: a later report is read only when reached
    (state.parent / "lane_d_state_reports" / "lane_d_report_2700.json").unlink()
    assert next(it)["boundary"] == 1800
    with pytest.raises(ops_jobs.JobError, match="absent"):
        next(it)
    assert [r["boundary"] for r in ops_jobs._reports(tmp_path / "none.json")] == []


def test_king_check_never_holds_every_report(tmp_path, monkeypatch):
    state = tmp_path / "lane_d_state.json"
    for b in (900, 1800):
        _persist(state, b)
    monkeypatch.setattr(ops_jobs, "_reports", lambda *_a, **_k: pytest.fail(
        "king-check loaded every report at once"))
    args = type("A", (), {"index": str(tmp_path / "absent-index.json"), "signer_ss58": HOTKEY,
                          "mirror": [], "vault_dir": None, "state": state,
                          "path_unit": None, "chain_toml": None})()
    out = ops_jobs.king_check(args)
    assert out["crowned_reports"] == 0 and out["problems"] == {}
