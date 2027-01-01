"""The second encryption layer of lane B / lane D uploads (owner 2026-12-26):
X25519 + HKDF-SHA256 + chunked AES-256-GCM (cascade.shared.entry_crypt).
Torch-free; the largest file is ~2.5 MiB (three chunks)."""

from __future__ import annotations

import hashlib
import io
import os
import stat

import pytest

from cascade.shared import entry_crypt as ec

CH = ec.CHUNK_BYTES
STEP = CH + ec.TAG_BYTES


@pytest.fixture(scope="module")
def key():
    return ec.EntryKey.generate()[0]


def _stream(sealed: bytes, keys, pieces=(7, 4096, CH + 3)) -> bytes:
    out = io.BytesIO()
    w = ec.UnsealingWriter(out, keys)
    i, k = 0, 0
    while i < len(sealed):
        n = pieces[k % len(pieces)]
        w.write(sealed[i:i + n])
        i, k = i + n, k + 1
    w.close()
    return out.getvalue()


def test_rfc7748_vector_through_the_library():
    # RFC 7748 §6.1: the X25519 the module builds on is the standard one
    a = ec.EntryKey(bytes.fromhex("77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a"))
    assert a.public.hex() == "8520f0098930a754748b7ddcb43ef75a0dbf3a0d26381af4eba4a98eaa9b4e6a"
    bob = bytes.fromhex("de9edb7d7b7dc1b4d35b61c2ece435373f8343c85b78674dadfc7e146f882b4f")
    z = ec._agree(static_priv=a._priv, static_pub=ec._x25519_public(bob))
    assert z.hex() == "4a5d9d5ba4ce2de1728e3bf480350f25e07e21c947d19e3376f09b3c1e161742"
    assert a.key_id == hashlib.sha256(a.public).hexdigest()


@pytest.mark.parametrize("n", [0, 1, CH - 1, CH, CH + 1, 2 * CH + 12345])
def test_round_trip_and_sealed_size(key, n):
    data = os.urandom(n)
    sealed = ec.seal_bytes(data, key.public)
    assert len(sealed) == ec.sealed_size(n)
    assert ec.is_sealed(sealed) and ec.Header.parse(sealed).key_id.hex() == key.key_id
    assert ec.unseal_bytes(sealed, key) == data
    assert _stream(sealed, key) == data                 # arbitrary write boundaries
    # the per-file key alone (what a lane D eval pod is given) opens it too
    assert ec.unseal_bytes(sealed, key.file_key(ec.Header.parse(sealed))) == data


def test_streaming_a_multi_chunk_file_on_disk(key, tmp_path):
    src = tmp_path / "weights.safetensors"
    data = os.urandom(2 * CH + 777)
    src.write_bytes(data)
    dst = tmp_path / "sealed"
    assert ec.seal_file(src, dst, key.public) == ec.sealed_size(len(data))
    raw = dst.read_bytes()
    assert data[:4096] not in raw                           # ciphertext only
    out = tmp_path / "plain"
    ec.unseal_file(dst, out, key)
    assert out.read_bytes() == data
    assert stat.S_IMODE(out.stat().st_mode) == 0o600
    # two seals of one file differ (fresh ephemeral key) but open to the same bytes
    dst2 = tmp_path / "sealed2"
    ec.seal_file(src, dst2, key.public)
    assert dst2.read_bytes() != raw and ec.unseal_bytes(dst2.read_bytes(), key) == data


def _fails(sealed, keys, code="decrypt_failed"):
    with pytest.raises(ec.EntryCryptError) as e:
        ec.unseal_bytes(sealed, keys)
    assert e.value.code == code
    with pytest.raises(ec.EntryCryptError):
        _stream(sealed, keys)


def test_tamper_truncate_reorder_drop_all_fail(key):
    data = os.urandom(3 * CH + 10)
    s = bytearray(ec.seal_bytes(data, key.public))
    h = ec.HEADER_BYTES
    for pos in (h + 5, h + STEP + 9, len(s) - 1):        # flip one bit in a body / tag
        t = bytearray(s)
        t[pos] ^= 1
        _fails(bytes(t), key)
    _fails(bytes(s[:-1]), key)                            # truncated mid-chunk
    _fails(bytes(s[:h + 3 * STEP]), key)                  # dropped final chunk (boundary)
    _fails(bytes(s[:h + 2]), key)                         # truncated header
    c = [bytes(s[h + i * STEP:h + (i + 1) * STEP]) for i in range(3)]
    tail = bytes(s[h + 3 * STEP:])
    _fails(bytes(s[:h]) + c[1] + c[0] + c[2] + tail, key)    # reordered
    _fails(bytes(s[:h]) + c[0] + c[2] + tail, key)            # a middle chunk dropped
    _fails(bytes(s) + b"\x00" * 16, key)                       # bytes appended
    # a header from another seal of the same bytes: the AAD binds it
    other = ec.seal_bytes(data, key.public)
    _fails(other[:h] + bytes(s[h:]), key)


def test_wrong_key_fails(key):
    other = ec.EntryKey.generate()[0]
    sealed = ec.seal_bytes(b"secret model", key.public)
    _fails(sealed, other, "wrong_entry_key")
    # a wrong FILE key (another file's): the tag fails
    wrong = other.file_key(ec.Header.parse(ec.seal_bytes(b"x", other.public)))
    _fails(sealed, wrong)
    # a header naming our key id but another ephemeral key: decrypt_failed
    h = ec.Header.parse(sealed)
    forged = ec.Header(key_id=h.key_id, eph_pub=ec.Header.parse(
        ec.seal_bytes(b"y", key.public)).eph_pub).to_bytes() + sealed[ec.HEADER_BYTES:]
    _fails(forged, key)


def test_plaintext_passes_through_unless_required(key):
    legacy = b'{"a": 1}' * 100
    assert ec.unseal_bytes(legacy, key) == legacy
    assert ec.unseal_bytes(b"abc", key) == b"abc"           # shorter than the magic
    with pytest.raises(ec.EntryCryptError) as e:
        ec.unseal_bytes(legacy, key, passthrough=False)
    assert e.value.code == "not_sealed"
    # a passthrough read never needs the key
    assert ec.unseal_bytes(legacy, None) == legacy


def test_box_key_from_env_file(tmp_path, key, monkeypatch):
    monkeypatch.delenv(ec.KEY_FILE_ENV, raising=False)
    sealed = ec.seal_bytes(b"w" * 10, key.public)
    with pytest.raises(ec.EntryCryptError) as e:
        ec.unseal_bytes(sealed, None)
    assert e.value.code == "entry_key_unavailable"
    k, secret = ec.EntryKey.generate()
    p = tmp_path / "entry.key"
    p.write_text(secret.hex() + "\n")
    p.chmod(0o644)
    with pytest.raises(ec.EntryCryptError) as e:
        ec.load_entry_key(p)
    assert e.value.code == "bad_entry_key" and secret.hex() not in str(e.value)
    p.chmod(0o600)
    monkeypatch.setenv(ec.KEY_FILE_ENV, str(p))
    assert ec.box_entry_key().key_id == k.key_id
    assert ec.unseal_bytes(ec.seal_bytes(b"w" * 10, k.public), None) == b"w" * 10
    assert secret.hex() not in repr(ec.box_entry_key())


def test_keygen_writes_0600_and_prints_only_public(tmp_path, capsys):
    out = tmp_path / "entry.key"
    assert ec.main(["keygen", "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    secret = out.read_text().strip()
    assert stat.S_IMODE(out.stat().st_mode) == 0o600
    assert secret not in printed
    k = ec.load_entry_key(out)
    assert printed.splitlines() == [f'entry_pubkey = "{k.public.hex()}"', f"key_id = {k.key_id}"]
    assert ec.main(["keygen", "--out", str(out)]) == 1           # never overwrites
    assert out.read_text().strip() == secret
    # the operator decrypt CLI
    src, sealed, plain = tmp_path / "f", tmp_path / "f.sealed", tmp_path / "f.plain"
    src.write_bytes(b"model bytes" * 999)
    assert ec.main(["encrypt", "--pubkey", k.public.hex(), str(src), str(sealed)]) == 0
    assert ec.main(["decrypt", "--key", str(out), str(sealed), str(plain)]) == 0
    assert plain.read_bytes() == src.read_bytes()
    assert secret not in capsys.readouterr().out


def test_upload_policy():
    k = ec.EntryKey.generate()[0]
    pol = ec.UploadPolicy(public=k.public)
    assert pol.declared(ec.header_value(k.public)) == k.key_id
    with pytest.raises(ec.PolicyRefusal) as e:
        pol.declared("")
    assert e.value.code == "encryption_required" and "update the cascade CLI" in e.value.message
    with pytest.raises(ec.PolicyRefusal) as e:
        pol.declared(f"{ec.SCHEME}:{'0' * 64}")
    assert e.value.code == "entry_key_mismatch"
    assert ec.UploadPolicy(public=k.public, allow_plaintext=True).declared("") is None
    with pytest.raises(ec.PolicyRefusal) as e:
        ec.UploadPolicy().declared("")                       # no key: fail closed
    assert e.value.code == "entry_key_unconfigured"
    assert set(ec.POLICY_CODES) >= {"encryption_required", "entry_key_mismatch",
                                    "entry_key_unconfigured"}


def test_lane_d_ops_parses_the_knobs():
    from cascade.shared.config.lane_d_ops import parse_lane_d_ops

    k = ec.EntryKey.generate()[0]
    d = parse_lane_d_ops({})
    assert d.entry_pubkey == "" and d.allow_plaintext_uploads is False
    c = parse_lane_d_ops({"entry_pubkey": k.public.hex(), "allow_plaintext_uploads": True})
    assert c.entry_pubkey == k.public.hex() and c.allow_plaintext_uploads is True
    pol = ec.UploadPolicy.from_ops(c)
    assert pol.public == k.public and pol.allow_plaintext
    for bad in ({"entry_pubkey": "zz"}, {"allow_plaintext_uploads": "yes"}):
        with pytest.raises(ValueError):
            parse_lane_d_ops(bad)


def test_repo_chain_toml_parses_the_new_keys():
    from pathlib import Path

    from cascade.shared.config import load_chain_config
    from cascade.shared.config.lane_d_ops import lane_d_ops_config

    cfg = load_chain_config(Path(__file__).resolve().parents[2] / "chain.toml")
    ops = lane_d_ops_config(cfg)
    assert ops.allow_plaintext_uploads is False
    assert ops.entry_pubkey == "" or len(ops.entry_pubkey) == 64
