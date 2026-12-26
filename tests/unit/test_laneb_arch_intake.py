"""Lane B v2 PRIVATE intake (owner 2026-12-09): signed submit / ready into the
private vault (lane D's pattern), digest-only commitment, a public queue view
without files or hashes, reveal -> ArchEntry fetched and re-hashed, closed
from the ledger. Torch-free, no network (filesystem vault, stub chain)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cascade.lane_d.service import GrantMinter
from cascade.lane_d.storage import FilesystemStorage
from cascade.laneb_arch.artifact import canonical, check_entry, write_entry_manifest
from cascade.laneb_arch.config import ArchConfig
from cascade.laneb_arch.intake import (
    ArchIntake,
    ArchReads,
    IntakeApp,
    Refusal,
    commit_payload,
    entry_prefix,
    parse_commit_payload,
)

HK, HK2 = "5" + "F" * 47, "5" + "G" * 47
NOW = 1_800_000_000


class Reads(ArchReads):
    def __init__(self):
        self.block, self.reveals = 1000, {}

    def current_block(self):
        return self.block

    def coldkey_of(self, hotkey):
        return {HK: "ck1", HK2: "ck1"}.get(hotkey)

    def uid_of(self, hotkey):
        return {HK: 7, HK2: 8}.get(hotkey)

    def reveal(self, hotkey, digest):
        return self.reveals.get((hotkey, digest))


class Minter(GrantMinter):
    upload_path = "presigned_multipart"

    def mint(self, prefix, files):
        return {n: f"https://vault.invalid/{prefix}{n}?sig=x" for n in files}

    def finalize(self, prefix, files):
        pass


def _entry(root: Path, seed=0) -> tuple[bytes, str]:
    (root / "model").mkdir(parents=True)
    (root / "model" / "__init__.py").write_text(f"def build_model(config, pyramid):\n"
                                                f"    return {seed}\n")
    (root / "config.json").write_text("{}")
    raw = json.dumps({"w": {"dtype": "BF16", "shape": [4], "data_offsets": [0, 8]}}).encode()
    (root / "weights.safetensors").write_bytes(len(raw).to_bytes(8, "little") + raw
                                               + bytes([seed] * 8))
    m = write_entry_manifest(root, context=4096, weights_dtype="BF16")
    import hashlib

    return canonical(m), hashlib.sha256(canonical(m)).hexdigest()


def _upload(vault, hotkey, digest, root: Path):
    pre = entry_prefix(hotkey, digest)
    for p in root.rglob("*"):
        rel = p.relative_to(root).as_posix()
        if p.is_file() and rel != "entry.json":
            vault.put(pre + rel, p.read_bytes())


def _intake(tmp_path, reads=None):
    return ArchIntake(storage=FilesystemStorage(tmp_path / "vault"), reads=reads or Reads(),
                      minter=Minter(), cfg=ArchConfig(), contexts=(4096,),
                      state_dir=tmp_path / "state", now=lambda: NOW,
                      verify_sig=lambda hk, msg, sig: sig == "ok")


def _sub(it, hk, d, body, ts=NOW, sig="ok"):
    return it.submit(hotkey=hk, digest=d, context=4096, timestamp=ts, signature=sig, body=body)


def _ready(it, hk, d, ts=NOW + 1):
    return it.ready(hotkey=hk, digest=d, context=4096, timestamp=ts, signature="ok")


def test_private_flow_end_to_end(tmp_path):
    reads = Reads()
    it = _intake(tmp_path, reads)
    body, d = _entry(tmp_path / "e")
    ans = _sub(it, HK, d, body)
    assert ans["status"] == "granted" and set(ans["grants"]) == {
        "config.json", "model/__init__.py", "weights.safetensors"}
    _upload(it.storage, HK, d, tmp_path / "e")
    r = _ready(it, HK, d)
    assert r["commit_payload"] == commit_payload(d) == f"cascade-laneb-arch:v1:{d}"
    assert parse_commit_payload(r["commit_payload"]) == d
    # PRIVATE: the public view and the commitment name no file, prefix or hash
    view = json.dumps(it.queue_view())
    for secret in ("weights", "model/", "lane-b-arch/", "sha256", "grants", "vault.invalid"):
        assert secret not in view and secret not in r["commit_payload"]
    assert "vault.invalid" not in (tmp_path / "state" / "laneb_arch_intake_queue.json").read_text()
    reads.reveals[(HK, d)] = (1010, NOW + 600)
    it.refresh()
    ents = it.revealed_entries(tmp_path / "cache")
    assert len(ents) == 1 and ents[0].reveal_ts == NOW + 600 and ents[0].uid == 7
    art = check_entry(ents[0].entry_dir, ArchConfig(), param_cap=100, contexts=(4096,))
    assert art.entry_digest == d == ents[0].entry_digest
    closed = it.sync_from_ledger({"k": {"entry_digest": d, "status": "folded",
                                        "row": {"inconclusive": "", "crowned": False}}})
    assert closed == [d] and it.revealed_entries(tmp_path / "cache") == []


def test_refusals(tmp_path):
    it = _intake(tmp_path)
    body, d = _entry(tmp_path / "e")
    with pytest.raises(Refusal, match="bad_signature"):
        _sub(it, HK, d, body, sig="no")
    with pytest.raises(Refusal, match="stale_timestamp"):
        _sub(it, HK, d, body, ts=NOW - 10_000)
    with pytest.raises(Refusal, match="digest_mismatch"):
        _sub(it, HK, "0" * 64, body, ts=NOW - 2)
    with pytest.raises(Refusal, match="not_registered"):
        _sub(it, "5" + "H" * 47, d, body)
    _sub(it, HK, d, body)
    with pytest.raises(Refusal, match="replayed_timestamp"):
        _sub(it, HK, d, body)
    with pytest.raises(Refusal, match="digest_owned"):
        _sub(it, HK2, d, body, ts=NOW + 5)
    with pytest.raises(Refusal, match="missing_object"):
        _ready(it, HK, d)                               # nothing uploaded yet
    bad = json.loads(body)
    bad["files"]["model/x.so"] = {"sha256": "a" * 64, "bytes": 3}
    with pytest.raises(Refusal, match="file_not_allowed"):
        import hashlib

        b2 = canonical(bad)
        _sub(it, HK, hashlib.sha256(b2).hexdigest(), b2, ts=NOW + 9)


def test_one_open_entry_per_hotkey_and_per_coldkey(tmp_path):
    it = _intake(tmp_path)
    b1, d1 = _entry(tmp_path / "e1", seed=1)
    _sub(it, HK, d1, b1)
    _upload(it.storage, HK, d1, tmp_path / "e1")
    _ready(it, HK, d1)
    b2, d2 = _entry(tmp_path / "e2", seed=2)
    with pytest.raises(Refusal, match="hotkey_entry_open"):
        _sub(it, HK, d2, b2, ts=NOW + 3)
    _sub(it, HK2, d2, b2, ts=NOW + 3)                   # same coldkey ck1, other hotkey
    _upload(it.storage, HK2, d2, tmp_path / "e2")
    with pytest.raises(Refusal, match="coldkey_cap_open"):
        _ready(it, HK2, d2, ts=NOW + 4)


def test_a_stray_object_or_tampered_file_is_refused(tmp_path):
    it = _intake(tmp_path)
    body, d = _entry(tmp_path / "e")
    _sub(it, HK, d, body)
    _upload(it.storage, HK, d, tmp_path / "e")
    it.storage.put(entry_prefix(HK, d) + "model/extra.py", b"x = 1\n")
    with pytest.raises(Refusal, match="stray_object"):
        _ready(it, HK, d)


def test_fetch_rehashes_every_file(tmp_path):
    reads = Reads()
    it = _intake(tmp_path, reads)
    body, d = _entry(tmp_path / "e")
    _sub(it, HK, d, body)
    _upload(it.storage, HK, d, tmp_path / "e")
    _ready(it, HK, d)
    reads.reveals[(HK, d)] = (1001, NOW)
    it.refresh()
    w = entry_prefix(HK, d) + "weights.safetensors"
    raw = bytearray(it.storage.get(w))
    raw[-1] ^= 1                                        # same size, different bytes
    it.storage.put(w, bytes(raw))
    assert it.revealed_entries(tmp_path / "cache") == []    # skipped, never judged


def test_unrevealed_entries_expire_and_restart_keeps_the_queue(tmp_path):
    reads = Reads()
    it = _intake(tmp_path, reads)
    body, d = _entry(tmp_path / "e")
    _sub(it, HK, d, body)
    _upload(it.storage, HK, d, tmp_path / "e")
    _ready(it, HK, d)
    reads.block = 1000 + 7201
    it.refresh()
    again = _intake(tmp_path, reads)
    assert again.queue_view()["entries"][0]["state"] == "ready_expired"
    (tmp_path / "state" / "laneb_arch_intake_queue.json").write_text("{")
    with pytest.raises(RuntimeError, match="refusing to start"):
        _intake(tmp_path, reads)


def test_wsgi_queue_route(tmp_path):
    app = IntakeApp(_intake(tmp_path))
    got = {}

    def start(status, headers):
        got["status"] = status

    out = b"".join(app({"PATH_INFO": "/v1/lane-b-arch/queue", "REQUEST_METHOD": "GET",
                        "REMOTE_ADDR": "127.0.0.1"}, start))
    assert got["status"].startswith("200") and json.loads(out) == {"entries": []}
    np.testing.assert_equal(got["status"][:3], "200")


def _revealed(tmp_path, name="e"):
    """A fresh intake with one revealed entry (the flow above, short)."""
    reads = Reads()
    it = _intake(tmp_path, reads)
    body, d = _entry(tmp_path / name)
    _sub(it, HK, d, body)
    _upload(it.storage, HK, d, tmp_path / name)
    _ready(it, HK, d)
    reads.reveals[(HK, d)] = (1010, NOW + 600)
    it.refresh()
    assert len(it.revealed_entries(tmp_path / "cache")) == 1
    return it, d


def _job(d, *, passed, stale=None, king="k" * 64):
    j = {"entry_digest": d, "king_digest": king, "status": "folded",
         "row": {"inconclusive": "", "passed": passed}}
    if stale:
        j["stale"] = stale
    return j


def test_stale_pass_keeps_entry_open(tmp_path):
    """2026-12-26 (6c976064): a pass folded stale because the king changed
    while it was judged is not a verdict; the entry stays open."""
    it, d = _revealed(tmp_path)
    closed = it.sync_from_ledger({"a": _job(d, passed=True, stale="king changed since judged")})
    assert closed == [] and len(it.revealed_entries(tmp_path / "cache")) == 1


def test_uncrowned_pass_keeps_entry_open_crowned_closes(tmp_path):
    it, d = _revealed(tmp_path)
    assert it.sync_from_ledger({"a": _job(d, passed=True)}) == []          # out-ranked / stale
    assert len(it.revealed_entries(tmp_path / "cache")) == 1
    assert it.sync_from_ledger({"a": _job(d, passed=True)}, crowned=[d]) == [d]
    assert it.revealed_entries(tmp_path / "cache") == []


def test_loss_closes_even_with_an_earlier_uncrowned_pass(tmp_path):
    it, d = _revealed(tmp_path)
    jobs = {"a": _job(d, passed=True, stale="king changed since judged"),
            "b": _job(d, passed=False, king="m" * 64)}
    assert it.sync_from_ledger(jobs) == [d]
    assert it.revealed_entries(tmp_path / "cache") == []


def test_wrongly_closed_entry_is_reopened(tmp_path):
    """An entry the old rule closed on an uncrowned pass is reopened."""
    it, d = _revealed(tmp_path)
    it.close(d, "judged")                                    # what the old rule did
    assert it.revealed_entries(tmp_path / "cache") == []
    assert it.sync_from_ledger({"a": _job(d, passed=True)}) == []
    assert len(it.revealed_entries(tmp_path / "cache")) == 1
    # a refusal or a crown is never reopened
    it.close(d, "refused")
    assert it.sync_from_ledger({"a": _job(d, passed=True)}) == []
    assert it.revealed_entries(tmp_path / "cache") == []
