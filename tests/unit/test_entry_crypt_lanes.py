"""Sealed lane B / lane D uploads end to end on the box side (owner
2026-12-26): the intakes refuse a plaintext NEW upload (clear "update the
CLI" message) but keep an entry queued before the cutover working; ready
checks every object's header; the validator decrypts on fetch and the digest
is unchanged; the lane D eval pod gets per-file keys only; king publication
writes the decrypted, public model. Torch-free, no network beyond a local
HTTP server on 127.0.0.1, tiny files."""

from __future__ import annotations

import hashlib
import http.server
import json
import re
import threading
from pathlib import Path

import pytest

from cascade.lane_d.storage import (
    FetchError,
    FilesystemStorage,
    fetch_presigned,
    fetch_presigned_bytes,
)
from cascade.shared import entry_crypt as ec


@pytest.fixture(scope="module")
def ekey():
    return ec.EntryKey.generate()


@pytest.fixture
def key_env(tmp_path, ekey, monkeypatch):
    p = tmp_path / "entry.key"
    p.write_text(ekey[1].hex())
    p.chmod(0o600)
    monkeypatch.setenv(ec.KEY_FILE_ENV, str(p))
    return ekey[0]


def _seal_into(store, prefix: str, files: dict[str, bytes], public: bytes) -> None:
    for n, b in files.items():
        store.put(prefix + n, ec.seal_bytes(b, public))


# ── lane D intake ────────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def sr25519_keypair(monkeypatch):
    """bittensor>=11 has ``bittensor.sp_core.Keypair`` (uv.lock); an older SDK
    on a dev box has the same class in ``bittensor_wallet``."""
    try:
        from bittensor.sp_core import Keypair  # noqa: F401
    except ImportError:
        kp = pytest.importorskip("bittensor_wallet").Keypair
        from cascade.shared import sr25519
        from tests.accept.w3 import helpers as h

        monkeypatch.setattr(sr25519, "keypair_class", lambda: kp)
        monkeypatch.setattr(h, "keypair_class", lambda: kp)


def _lane_d_env(tmp_path, policy):
    from tests.accept.w3 import helpers as h

    class Env(h.Env):
        def build(self):
            from cascade.lane_d.service import LaneDIntake

            return LaneDIntake(storage=self.store, reads=self.reads, minter=self.minter,
                               cfg=self.cfg, ops=self.ops, state_dir=self.state_dir,
                               now=self.clock, per_ip_rpm=self.per_ip_rpm,
                               per_hotkey_rpm=self.per_hotkey_rpm, policy=self.policy)

    Env.policy = policy
    env = Env(tmp_path)
    return h, env


def _queue_row(env, digest):
    doc = json.loads((env.state_dir / "lane_d_intake_queue.json").read_text())
    return next(r for r in doc["entries"] if r["digest"] == digest)


def test_lane_d_intake_refuses_plaintext_and_takes_sealed(tmp_path, key_env):
    pol = ec.UploadPolicy(public=key_env.public)
    h, env = _lane_d_env(tmp_path, pol)
    m = h.Miner(env, "a")
    files = h.checkpoint("x")
    r = m.submit(files)
    assert r.status == 400 and r.code == "encryption_required"
    assert "update the cascade CLI" in r.json["message"]
    hv = {ec.UPLOAD_HEADER: ec.header_value(key_env.public)}
    r = m.submit(files, extra={ec.UPLOAD_HEADER: f"{ec.SCHEME}:{'0' * 64}"})
    assert r.status == 409 and r.code == "entry_key_mismatch"
    r = m.submit(files, extra=hv)
    assert r.status == 201, r
    want = {n: ec.sealed_size(len(b)) for n, b in files.items()}
    assert r.json["sealed"]["files"] == want and r.json["sealed"]["key_id"] == key_env.key_id
    assert env.minter.minted[-1][1] == want                  # grants cover the SEALED sizes
    digest = h.digest_of(h.manifest(files))
    assert r.json["digest"] == digest                         # digest over the plaintext
    prefix = f"lane-d/{m.hotkey}/{digest}/"
    m.upload(files)                                          # a plaintext upload: refused
    r = m.ready(files)
    assert r.status == 409 and r.code == "not_encrypted", r
    _seal_into(env.store, prefix, files, key_env.public)
    r = m.ready(files)
    assert r.status == 200, r
    row = _queue_row(env, digest)
    assert set(row["sealed"]["headers"]) == set(files)
    for n, hx in row["sealed"]["headers"].items():
        assert bytes.fromhex(hx) == env.store.head_bytes(prefix + n, ec.HEADER_BYTES)
    # nothing secret in the queue file: no plaintext, no file key, no private key
    text = (env.state_dir / "lane_d_intake_queue.json").read_text()
    assert files["model.py"].decode() not in text


def test_lane_d_ready_without_the_box_key_is_503_and_sealed_to_another_key_409(
        tmp_path, ekey, monkeypatch):
    monkeypatch.delenv(ec.KEY_FILE_ENV, raising=False)
    pol = ec.UploadPolicy(public=ekey[0].public)
    h, env = _lane_d_env(tmp_path, pol)
    m = h.Miner(env, "b")
    files = h.checkpoint("y")
    assert m.submit(files, extra={ec.UPLOAD_HEADER: ec.header_value(ekey[0].public)}).status \
        == 201
    digest = h.digest_of(h.manifest(files))
    prefix = f"lane-d/{m.hotkey}/{digest}/"
    _seal_into(env.store, prefix, files, ekey[0].public)
    r = m.ready(files)
    assert r.status == 503 and r.code == "entry_key_unavailable"
    other = ec.EntryKey.generate()[0]
    _seal_into(env.store, prefix, files, other.public)
    r = m.ready(files)
    assert r.status == 409 and r.code == "entry_key_mismatch"


def test_lane_d_entry_queued_before_the_cutover_stays_plaintext(tmp_path, key_env):
    h, env = _lane_d_env(tmp_path, None)                     # the old intake
    m = h.Miner(env, "c")
    files = h.checkpoint("z")
    assert m.submit(files).status == 201
    m.upload(files)
    env.policy = ec.UploadPolicy(public=key_env.public)      # the cutover (restart)
    type(env).policy = env.policy
    env.restart()
    r = m.ready(files)
    assert r.status == 200, r
    assert "sealed" not in _queue_row(env, h.digest_of(h.manifest(files)))
    # and a NEW plaintext upload from another miner is refused
    r = h.Miner(env, "d").submit(h.checkpoint("w"))
    assert r.code == "encryption_required"


def test_allow_plaintext_uploads_is_the_emergency_override(tmp_path, key_env):
    h, env = _lane_d_env(tmp_path, ec.UploadPolicy(public=key_env.public, allow_plaintext=True))
    m = h.Miner(env, "e")
    files = h.checkpoint("v")
    assert m.submit(files).status == 201
    m.upload(files)
    assert m.ready(files).status == 200


# ── lane B intake + validator fetch ──────────────────────────────────────────


def _lane_b(tmp_path, policy, ekey_obj=None):
    from cascade.laneb_arch.config import ArchConfig
    from cascade.laneb_arch.intake import ArchIntake
    from tests.unit import test_laneb_arch_intake as t

    reads = t.Reads()
    it = ArchIntake(storage=FilesystemStorage(tmp_path / "vault", entry_key=ekey_obj),
                    reads=reads, minter=t.Minter(), cfg=ArchConfig(), contexts=(4096,),
                    state_dir=tmp_path / "state", now=lambda: t.NOW,
                    verify_sig=lambda hk, msg, sig: sig == "ok", policy=policy)
    return t, it, reads


def _entry_files(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*")
            if p.is_file() and p.name != "entry.json"}


def test_lane_b_sealed_flow_fetches_plaintext_with_the_same_digest(tmp_path, ekey):
    from cascade.laneb_arch.artifact import check_entry
    from cascade.laneb_arch.config import ArchConfig
    from cascade.laneb_arch.intake import Refusal, entry_prefix

    k = ekey[0]
    t, it, reads = _lane_b(tmp_path, ec.UploadPolicy(public=k.public), k)
    body, d = t._entry(tmp_path / "e")
    with pytest.raises(Refusal) as e:
        t._sub(it, t.HK, d, body)
    assert e.value.code == "encryption_required" and "update the cascade CLI" in e.value.message
    ans = it.submit(hotkey=t.HK, digest=d, context=4096, timestamp=t.NOW + 1, signature="ok",
                    body=body, sealed_to=ec.header_value(k.public))
    files = _entry_files(tmp_path / "e")
    assert ans["sealed"]["files"] == {n: ec.sealed_size(len(b)) for n, b in files.items()}
    pre = entry_prefix(t.HK, d)
    for n, b in files.items():                              # plaintext: wrong sizes
        it.storage.put(pre + n, b)
    with pytest.raises(Refusal) as e:
        t._ready(it, t.HK, d, ts=t.NOW + 2)
    assert e.value.code == "size_mismatch"
    for n, b in files.items():                              # right sizes, not sealed
        it.storage.put(pre + n, b"\x00" * ec.sealed_size(len(b)))
    with pytest.raises(Refusal) as e:
        t._ready(it, t.HK, d, ts=t.NOW + 3)
    assert e.value.code == "not_encrypted"
    _seal_into(it.storage, pre, files, k.public)
    assert t._ready(it, t.HK, d, ts=t.NOW + 4)["status"] == "ready"
    raw = it.storage.head_bytes(pre + "weights.safetensors", 64)
    assert raw[:6] == ec.MAGIC                              # the vault holds ciphertext
    reads.reveals[(t.HK, d)] = (1010, t.NOW + 600)
    it.refresh()
    ents = it.revealed_entries(tmp_path / "cache")
    assert len(ents) == 1
    assert _entry_files(ents[0].entry_dir) == files         # decrypted on fetch
    art = check_entry(ents[0].entry_dir, ArchConfig(), param_cap=100, contexts=(4096,))
    assert art.entry_digest == d                            # the digest is unchanged


def test_lane_b_fetch_refuses_a_tampered_file_once_and_remembers(tmp_path, ekey):
    from cascade.lane_d.intake import IntakeError
    from cascade.laneb_arch.intake import REFUSED_SUFFIX, entry_prefix, fetch_entry

    k = ekey[0]
    t, it, _ = _lane_b(tmp_path, None, k)
    body, d = t._entry(tmp_path / "e")
    pre = entry_prefix(t.HK, d)
    it.storage.put(pre + "entry.json", body)
    files = _entry_files(tmp_path / "e")
    _seal_into(it.storage, pre, files, k.public)
    w = bytearray(it.storage.head_bytes(pre + "weights.safetensors", 10 ** 6))
    w[-3] ^= 1
    it.storage.put(pre + "weights.safetensors", bytes(w))
    dest = tmp_path / "cache" / d
    with pytest.raises(IntakeError) as e:
        fetch_entry(it.storage, t.HK, d, dest)
    assert e.value.code == "decrypt_failed"
    assert dest.with_name(d + REFUSED_SUFFIX).is_file() and not dest.exists()
    assert not dest.with_name(d + ".part").exists()          # no partial plaintext left
    it.storage.put(pre + "weights.safetensors", b"unreachable")
    with pytest.raises(IntakeError) as e:                    # not downloaded again
        fetch_entry(it.storage, t.HK, d, dest)
    assert e.value.code == "decrypt_failed"


def test_lane_b_fetch_without_the_box_key_is_retryable(tmp_path, ekey, monkeypatch):
    from cascade.lane_d.intake import IntakeError
    from cascade.laneb_arch.intake import REFUSED_SUFFIX, entry_prefix, fetch_entry

    monkeypatch.delenv(ec.KEY_FILE_ENV, raising=False)
    t, it, _ = _lane_b(tmp_path, None, None)
    body, d = t._entry(tmp_path / "e")
    pre = entry_prefix(t.HK, d)
    it.storage.put(pre + "entry.json", body)
    _seal_into(it.storage, pre, _entry_files(tmp_path / "e"), ekey[0].public)
    dest = tmp_path / "cache" / d
    with pytest.raises(IntakeError) as e:
        fetch_entry(it.storage, t.HK, d, dest)
    assert e.value.code == "entry_key_unavailable"
    assert not dest.with_name(d + REFUSED_SUFFIX).exists()


# ── lane D eval pod: per-file keys only ──────────────────────────────────────


@pytest.fixture
def http_root(tmp_path):
    root = tmp_path / "www"
    root.mkdir()

    class H(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(root), **kw)

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield root, f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def test_pod_fetch_decrypts_with_the_file_key_only(http_root, ekey, tmp_path):
    root, base = http_root
    k = ekey[0]
    data = b"W" * (ec.CHUNK_BYTES + 99)
    sealed = ec.seal_bytes(data, k.public)
    (root / "w").write_bytes(sealed)
    fk = k.file_key(ec.Header.parse(sealed))
    sha = hashlib.sha256(data).hexdigest()
    out = fetch_presigned(f"{base}/w", tmp_path / "o" / "w", sha256=sha, size=len(data),
                          file_key=fk)
    assert out.read_bytes() == data
    bad = bytearray(sealed)
    bad[ec.HEADER_BYTES + 1] ^= 1
    (root / "b").write_bytes(bytes(bad))
    with pytest.raises(FetchError) as e:
        fetch_presigned(f"{base}/b", tmp_path / "o" / "b", sha256=sha, size=len(data),
                        file_key=fk)
    assert e.value.code == "decrypt_failed" and fk.hex() not in str(e.value)
    assert not (tmp_path / "o" / "b").exists()
    (root / "p").write_bytes(data)                         # a plaintext object: refused
    with pytest.raises(FetchError) as e:
        fetch_presigned(f"{base}/p", tmp_path / "o" / "p", sha256=sha, size=len(data),
                        file_key=fk)
    assert e.value.code in ("decrypt_failed", "oversize")


def test_sealed_grant_carries_per_file_keys_and_an_old_pod_fails_unavailable(ekey):
    from cascade.validator.lane_d_inputs import SEALED_MANIFEST_MARKER, sealed_grant

    k = ekey[0]
    blobs = {n: ec.seal_bytes(n.encode() * 50, k.public) for n in ("config.json", "model.py")}
    sealed = ec.sealed_record(k.key_id, {n: 100 for n in blobs})
    sealed["headers"] = {n: b[:ec.HEADER_BYTES].hex() for n, b in blobs.items()}
    grant = {"hotkey": "hk", "digest": "d" * 64, "manifest_url": "https://v/m?sig",
             "files": {n: f"https://v/{n}?sig" for n in blobs}}
    g = sealed_grant(grant, sealed, sorted(blobs), entry_key=k)
    assert g["sealed"]["manifest_url"] == "https://v/m?sig"
    for n, b in blobs.items():
        fk = bytes.fromhex(g["sealed"]["keys"][n])
        assert ec.unseal_bytes(b, fk) == n.encode() * 50
    # only per-file keys: no private key material in the grant
    text = json.dumps(g)
    assert ekey[1].hex() not in text and k.public.hex() not in text
    # an eval pod on pre-encryption code reads manifest_url: fetch_failed (never charged)
    assert g["manifest_url"] == SEALED_MANIFEST_MARKER
    with pytest.raises(FetchError) as e:
        fetch_presigned_bytes(g["manifest_url"], max_size=1024)
    assert e.value.code == "fetch_failed"
    with pytest.raises(ec.EntryCryptError):                   # another box key: no grant
        sealed_grant(grant, sealed, sorted(blobs), entry_key=ec.EntryKey.generate()[0])


def test_pod_ingest_refuses_a_sealed_grant_without_keys_as_fetch_failed(tmp_path):
    from cascade.eval.lane_d_ingest import (
        IngestCode,
        IngestError,
        LaneDExpectation,
        ingest_presigned,
    )
    from tests.accept.w3 import helpers as h

    files = h.checkpoint("k")
    exp = LaneDExpectation(code={"model.py": files["model.py"],
                                 "forecast_wrapper.py": files["forecast_wrapper.py"]},
                           config={}, tensors={"w": ("BF16", (4,))},
                           max_weights_bytes=10 ** 6)
    grant = {"hotkey": "hk", "digest": "d" * 64, "manifest_url": "sealed:x",
             "files": {}, "sealed": {"scheme": ec.SCHEME, "manifest_url": "https://v/m"}}
    with pytest.raises(IngestError) as e:
        ingest_presigned(grant, tmp_path, contract=None, expect=exp)
    assert e.value.code == IngestCode.FETCH_FAILED


# ── king publication outputs plaintext ───────────────────────────────────────


def test_lane_d_king_publish_writes_the_decrypted_model(tmp_path, ekey):
    from cascade.lane_d import publish
    from tests.accept.w13.helpers import MIRRORS, FakeMirror, every_mirror, vault_with_king

    k = ekey[0]
    hk = "5" + "H" * 47
    vault, digest, files = vault_with_king(tmp_path, hk)
    prefix = f"lane-d/{hk}/{digest}/"
    _seal_into(vault, prefix, files, k.public)
    assert vault.head_bytes(prefix + "weights.safetensors", 6) == ec.MAGIC
    ms = {n: FakeMirror(n) for n in MIRRORS}
    spool = tmp_path / "spool"
    spool.mkdir()
    out = publish.publish_king(hotkey=hk, digest=digest,
                               vault=FilesystemStorage(tmp_path / "vault", entry_key=k),
                               mirrors=ms, alert=[].append, spool_dir=spool,
                               **every_mirror(publish.publish_king))
    assert out["mirrors"] == {n: "ok" for n in MIRRORS}
    for m in ms.values():
        got = {key[len(f"lane-d-kings/{digest}/"):]: v for key, v in m.objects.items()
               if not key.endswith("manifest.json")}
        assert got == files                                 # public = plaintext


def test_lane_b_king_publish_writes_the_decrypted_model(tmp_path, ekey, monkeypatch, capsys):
    from tests.unit import test_laneb_arch_king_publish as t

    signer = t.keypair("validator")
    k, secret = ekey
    kf = tmp_path / "entry.key"
    kf.write_text(secret.hex())
    kf.chmod(0o600)
    monkeypatch.setenv(ec.KEY_FILE_ENV, str(kf))
    world = t.world.__wrapped__(tmp_path, signer, monkeypatch)
    for d, hk, files in ((world["d1"], t.HK1, world["f1"]), (world["d2"], t.HK2, world["f2"])):
        _seal_into(world["vault"], f"lane-b-arch/{hk}/{d}/", files, k.public)
    code, out = t.run(capsys, t.argv(world))
    assert code == 0 and out["action"] == "published" and out["failed"] == []
    hub = FilesystemStorage(world["mirror"])
    for d, files in ((world["d1"], world["f1"]), (world["d2"], world["f2"])):
        for name, data in files.items():
            raw = (world["mirror"] / f"lane-b-kings/{d}/{name}").read_bytes()
            assert raw == data and not ec.is_sealed(raw)
        assert hub.get(f"lane-b-kings/{d}/entry.json")


# ── the miner CLI ────────────────────────────────────────────────────────────


def test_cli_check_grants_uses_the_sealed_sizes_and_entry_key_prints(tmp_path, ekey, capsys):
    from cascade.miner import lane_d
    from cascade.miner.cli import build_parser

    files = {"a": {"size": 10, "sha256": "0" * 64}}
    big = ec.sealed_size(10)
    grants = {"files": {"a": {"requests": [{"method": "PUT", "url": "https://x/a", "offset": 0,
                                            "length": big}]}}}
    assert lane_d.check_grants(grants, files, sizes={"a": big})
    with pytest.raises(lane_d.LaneDFailure):
        lane_d.check_grants(grants, files)
    with pytest.raises(lane_d.LaneDFailure) as e:
        lane_d.check_sealed_answer({"sealed": {"key_id": "0" * 64, "files": {"a": big}}},
                                   ekey[0].public, {"a": big})
    assert e.value.code == "sealed_upload_not_granted"
    src = (Path(__file__).resolve().parents[2] / "chain.toml").read_text()
    toml = tmp_path / "chain.toml"
    toml.write_text(re.sub(r'^entry_pubkey( +)= "[0-9a-f]*"',
                           lambda m: f'entry_pubkey{m.group(1)}= "{ekey[0].public.hex()}"',
                           src, count=1, flags=re.M))
    from cascade.miner.cli import main

    assert main(["entry-key", "--chain-toml", str(toml), "--json"]) == 0
    doc = next(json.loads(ln) for ln in capsys.readouterr().out.splitlines()
               if ln.startswith("{"))["data"]
    assert doc["key_id"] == ekey[0].key_id and doc["entry_pubkey"] == ekey[0].public.hex()
    args = build_parser().parse_args(["lane-b", "arch-submit", "https://i", str(tmp_path),
                                      "--wallet-name", "w", "--wallet-hotkey", "h"])
    assert args.command == "lane-b arch-submit"


def test_cli_seal_entry_stages_sealed_copies(tmp_path, ekey):
    from cascade.miner.entry_key import drop_staging, seal_entry

    d = tmp_path / "entry"
    (d / "model").mkdir(parents=True)
    (d / "model" / "__init__.py").write_bytes(b"x = 1\n")
    (d / "weights.safetensors").write_bytes(b"w" * 3000)
    staging, sizes = seal_entry(d, ["model/__init__.py", "weights.safetensors"], ekey[0].public)
    try:
        assert sizes == {"model/__init__.py": ec.sealed_size(6),
                         "weights.safetensors": ec.sealed_size(3000)}
        assert ec.unseal_bytes((staging / "weights.safetensors").read_bytes(), ekey[0]) \
            == b"w" * 3000
        assert staging.parent == d.parent and staging.name.startswith(".entry.sealed-")
    finally:
        drop_staging(staging)
    assert not staging.exists()



# ── before the switch-over: no key pinned → the CLI uploads plaintext ───────


def test_cli_key_is_none_while_no_entry_key_is_pinned(ekey, monkeypatch):
    import dataclasses

    from cascade.miner import entry_key
    from cascade.shared.config import lane_d_ops as ops_mod
    from cascade.shared.config import load_chain_config

    cfg = load_chain_config(Path(__file__).resolve().parents[2] / "chain.toml")
    real = ops_mod.lane_d_ops_config
    k, _ = ekey
    for pinned, want in (("", None), (k.public.hex(), k.public)):
        monkeypatch.setattr(ops_mod, "lane_d_ops_config",
                            lambda c, p=pinned: dataclasses.replace(real(c), entry_pubkey=p))
        assert entry_key.pinned_public_key_or_none(cfg) == want
