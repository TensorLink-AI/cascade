"""HFFallbackStore — Hippius S3 primary with a HuggingFace fallback that engages
only when S3 is down. Happy path never touches HF; an S3 outage transparently
reads/writes the HF mirror."""

from __future__ import annotations

from datetime import UTC
from types import SimpleNamespace

import pytest

from cascade.shared.hippius import (
    HFFallbackStore,
    ObjectNotFound,
    S3Store,
    StorageError,
    open_manifest_store,
)


class _FakeS3:
    """S3Store stand-in whose ops can be flipped to raise (simulate an outage)."""

    def __init__(self, up=True):
        self.up = up
        self.objects: dict[str, bytes] = {}

    def put_bytes(self, key, data, *, content_type="application/octet-stream", acl=None):
        if not self.up:
            raise StorageError(f"s3_put_failed: {key}: 500")
        self.objects[key] = data

    def get_bytes(self, key):
        if not self.up:
            raise StorageError(f"s3_get_failed: {key}: 500")
        if key not in self.objects:
            raise StorageError(f"s3_get_failed: {key}: NoSuchKey")
        return self.objects[key]


class _FakeHFApi:
    """Records uploads so the get path can serve them; counts calls."""

    def __init__(self, store):
        self.store = store
        self.uploads = 0

    def create_repo(self, *a, **k):
        pass

    def upload_file(self, *, path_or_fileobj, path_in_repo, **k):
        self.uploads += 1
        self.store[path_in_repo] = path_or_fileobj.read()


@pytest.fixture(autouse=True)
def _reset_degraded():
    HFFallbackStore._degraded = False
    yield
    HFFallbackStore._degraded = False


def _store(primary_up=True):
    s = HFFallbackStore(_FakeS3(up=primary_up), "acct/cascade-mirror")
    hf_objs: dict[str, bytes] = {}
    api = _FakeHFApi(hf_objs)
    s._api = api
    s._ensured = True
    # patch the download to read from the fake HF object store
    s._hf_get = lambda key: hf_objs[key]
    return s, api, hf_objs


def test_happy_path_never_touches_hf():
    s, api, hf = _store(primary_up=True)
    s.put_text("manifests/latest.json", '{"round":1}')
    assert s.get_text("manifests/latest.json") == '{"round":1}'
    assert api.uploads == 0 and hf == {}          # zero HF traffic when S3 is up


def test_write_falls_back_to_hf_when_s3_down():
    s, api, hf = _store(primary_up=False)
    s.put_text("manifests/round-7.json", "payload")
    assert api.uploads == 1
    assert hf["manifests/round-7.json"] == b"payload"    # not lost — landed on HF


def test_read_falls_back_to_hf_when_s3_down():
    s, api, hf = _store(primary_up=False)
    hf["receipts/latest.json"] = b'{"round":"9"}'         # mirror has it
    assert s.get_text("receipts/latest.json") == '{"round":"9"}'


def test_outage_round_trip_end_to_end():
    # trainer writes during the outage → validator reads it back, all via HF
    s, api, hf = _store(primary_up=False)
    s.put_text("manifests/latest.json", "the-manifest")
    assert s.get_text("manifests/latest.json") == "the-manifest"


def test_both_down_raises():
    s, api, hf = _store(primary_up=False)
    def boom(key):
        raise RuntimeError("hf 503")
    s._hf_get = boom
    with pytest.raises(StorageError, match="both S3 and HF"):
        s.get_text("manifests/latest.json")


def test_factory_plain_s3_when_unconfigured():
    storage = SimpleNamespace(manifest_bucket="cascade-manifests", hf_backup_repo="",
                              s3_endpoint="https://s3.hippius.com", s3_region="decentralized")
    assert isinstance(open_manifest_store(storage), S3Store)


def test_factory_hf_backed_when_configured():
    storage = SimpleNamespace(manifest_bucket="cascade-manifests",
                              hf_backup_repo="acct/mirror",
                              s3_endpoint="https://s3.hippius.com", s3_region="decentralized")
    store = open_manifest_store(storage)
    assert isinstance(store, HFFallbackStore) and store.hf_repo == "acct/mirror"


class _MissingS3:
    """Primary that is UP and says the key does not exist."""

    def get_bytes(self, key):
        raise ObjectNotFound(f"s3_get_failed: {key}: NoSuchKey")


class _HFMissing(Exception):
    response = SimpleNamespace(status_code=404)


def test_absent_on_both_layers_reads_as_object_not_found():
    # Absence is a verdict; callers separate it from an outage (retry).
    s = HFFallbackStore(_MissingS3(), "acct/cascade-mirror")

    def hf_missing(key):
        raise _HFMissing("404 Client Error: Entry Not Found")

    s._hf_get = hf_missing
    with pytest.raises(ObjectNotFound):
        s.get_bytes("benchmarks/round-1.json")
    # Primary absent but HF unreachable: existence unknown → plain StorageError.
    def hf_boom(key):
        raise RuntimeError("timeout")

    s._hf_get = hf_boom
    with pytest.raises(StorageError) as ei:
        s.get_bytes("benchmarks/round-1.json")
    assert not isinstance(ei.value, ObjectNotFound)
    # Primary DOWN (not absent) + HF 404: S3 may still hold it → not absence.
    s2 = HFFallbackStore(_FakeS3(up=False), "acct/cascade-mirror")
    s2._hf_get = hf_missing
    with pytest.raises(StorageError) as ei:
        s2.get_bytes("benchmarks/round-1.json")
    assert not isinstance(ei.value, ObjectNotFound)


class _WriteRefusingS3(_FakeS3):
    """S3 that serves reads but refuses writes (2026-12-09: "storage quota or
    payment required") — it keeps returning the OLD copy of a key."""

    def put_bytes(self, key, data, *, content_type="application/octet-stream", acl=None):
        raise StorageError(f"s3_put_failed: {key}: UploadNotPermitted")


def test_write_refused_reads_back_the_newer_hf_copy_not_stale_s3():
    s, api, hf = _store()
    s.primary = _WriteRefusingS3()
    s.primary.objects["lane-d/receipts/latest.json"] = b"old-9680400"
    s.put_text("lane-d/receipts/latest.json", "new-9681300")
    assert hf["lane-d/receipts/latest.json"] == b"new-9681300"
    assert s.get_text("lane-d/receipts/latest.json") == "new-9681300"
    # keys never written to HF still read S3 first (no HF traffic)
    s.primary.objects["other.json"] = b"s3"
    assert s.get_text("other.json") == "s3"


def test_successful_s3_put_makes_s3_authoritative_again():
    s, api, hf = _store()
    s.primary.up = False
    s.put_text("k.json", "hf-copy")
    s.primary.up = True
    s.put_text("k.json", "s3-copy")
    assert s.get_text("k.json") == "s3-copy"


def test_hf_read_failure_for_newer_key_falls_back_to_s3():
    s, api, hf = _store()
    s.primary = _WriteRefusingS3()
    s.primary.objects["k.json"] = b"s3-old"
    s.put_text("k.json", "hf-new")
    def boom(key):
        raise RuntimeError("hf 503")
    s._hf_get = boom
    assert s.get_text("k.json") == "s3-old"


class _MtimeS3(_WriteRefusingS3):
    """Write-refusing S3 that reports LastModified (like boto3's get_object)."""

    def __init__(self):
        super().__init__()
        self.mtimes: dict[str, float] = {}

    def get_bytes(self, key):
        if key not in self.objects:
            raise ObjectNotFound(f"s3_get_missing: {key}")
        return self.objects[key]

    def get_bytes_mtime(self, key):
        return self.get_bytes(key), self.mtimes.get(key, 0.0)


def _with_hf_mtimes(s, mtimes):
    from datetime import datetime

    def get_paths_info(repo, paths, **k):
        return [SimpleNamespace(last_commit=SimpleNamespace(
            date=datetime.fromtimestamp(mtimes[p], tz=UTC)))
            for p in paths if p in mtimes]
    s._api.get_paths_info = get_paths_info


def test_restarted_process_reads_newer_hf_copy_it_never_wrote():
    # S3 latest.json stuck at a pre-outage receipt; HF has the newer one,
    # written by the process before the restart. After one refused put the
    # store compares copies and serves the newer.
    s, api, hf = _store()
    s.primary = _MtimeS3()
    s.primary.objects["lane-d/receipts/latest.json"] = b"9679500"
    s.primary.mtimes["lane-d/receipts/latest.json"] = 100.0
    hf["lane-d/receipts/latest.json"] = b"9681300"
    _with_hf_mtimes(s, {"lane-d/receipts/latest.json": 200.0})
    assert s.get_text("lane-d/receipts/latest.json") == "9679500"   # healthy: S3, no HF
    s.put_text("status/chain.json", "x")                            # refused -> degraded
    assert s.get_text("lane-d/receipts/latest.json") == "9681300"


def test_degraded_keeps_s3_when_its_copy_is_newer_or_hf_absent():
    s, api, hf = _store()
    s.primary = _MtimeS3()
    s.primary.objects.update({"a.json": b"s3-new", "b.json": b"s3-only"})
    s.primary.mtimes.update({"a.json": 300.0, "b.json": 300.0})
    hf["a.json"] = b"hf-old"
    _with_hf_mtimes(s, {"a.json": 200.0})
    s.put_text("status/chain.json", "x")
    assert s.get_text("a.json") == "s3-new"
    assert s.get_text("b.json") == "s3-only"


def test_degraded_hf_check_failure_reads_s3():
    s, api, hf = _store()
    s.primary = _MtimeS3()
    s.primary.objects["a.json"] = b"s3"
    s.put_text("status/chain.json", "x")
    def boom(*a, **k):
        raise RuntimeError("hf 429")
    s._api.get_paths_info = boom
    assert s.get_text("a.json") == "s3"


def test_hf_only_read_latches_compare_mode_for_every_store_in_the_process():
    # 2026-12-09 restart: the lane D store never put before reading latest;
    # another store read a report S3 lacks from HF -> compare mode for all.
    reader, _, hf_a = _store()
    reader.primary = _MtimeS3()
    hf_a["lane-d/reports/r_9681300.json"] = b"report"
    lane_d, _, hf_b = _store()
    lane_d.primary = _MtimeS3()
    lane_d.primary.objects["lane-d/receipts/latest.json"] = b"9679500"
    lane_d.primary.mtimes["lane-d/receipts/latest.json"] = 100.0
    hf_b["lane-d/receipts/latest.json"] = b"9681300"
    _with_hf_mtimes(lane_d, {"lane-d/receipts/latest.json": 200.0})
    assert lane_d.get_text("lane-d/receipts/latest.json") == "9679500"
    assert reader.get_text("lane-d/reports/r_9681300.json") == "report"
    assert lane_d.get_text("lane-d/receipts/latest.json") == "9681300"
