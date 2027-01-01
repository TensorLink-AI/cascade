"""W-LAUNCH pool_d builder state-push (2026-11-26): the first-seen log streams.

Every 3-hourly build cycle exited non-zero at ``cascade-laned elastic
state-push``: ``StorageError: s3_put_failed: pool_d/_builder/first_seen/
records.jsonl: ... (EntityTooLarge) ... PutObject``. The log is 20 GB (7,002
feeds) and grows on every build; the push read it (and the bucket copy) whole
and sent it as one PUT, which Hippius refuses above its single-PUT cap.

Contract, against a fake S3 client whose single PUT is capped (since
2026-12-27 the log is stored as segments + manifests, so only NEW bytes go up):

* the log goes up as content-addressed segments no larger than one part, each
  one PUT; a failed PUT leaves the newest manifest as it was, and the retry
  reuses the segments already in the bucket;
* the append-only check never downloads the bucket copy: the local prefix is
  checked against the manifest's segment sha256s (and trusted, by size and
  first / last 64 KiB, where ``state-pull`` verified it);
* a file equal to the bucket copy uploads nothing and writes no manifest;
* ``state-pull`` streams (bounded reads), verifies every segment's sha256 and
  size before replacing anything, and keeps a warm local copy equal to it;
* a HEAD and pull mark from before ``sizes`` still push (the migration takes
  the legacy object as segment 0 in place).

No torch, no network.
"""

from __future__ import annotations

import hashlib
import io
import json
import os

import pytest

KIB = 1024
PART = 64 * KIB
RECORDS = "pool_d/_builder/first_seen/records.jsonl"
HEAD = "pool_d/_builder/first_seen/HEAD.json"
SEG = "pool_d/_builder/first_seen/seg/"
MANIFESTS = "pool_d/_builder/first_seen/manifest/"


class _Missing(Exception):
    def __init__(self, key):
        super().__init__(f"NoSuchKey: {key}")
        self.response = {"Error": {"Code": "NoSuchKey"},
                         "ResponseMetadata": {"HTTPStatusCode": 404}}


class _Body:
    def __init__(self, key, data, reads):
        self._key, self._f, self._reads = key, io.BytesIO(data), reads

    def read(self, n=-1):
        self._reads.append((self._key, n))
        return self._f.read(n)


class FakeS3:
    """Hippius-like: a single PUT above ``max_put`` is EntityTooLarge."""

    def __init__(self, max_put=PART):
        self.objects, self.uploads, self.calls = {}, {}, []
        self.bodies, self.reads, self.aborted = [], [], []
        self.max_put, self.fail_part, self.fail_put = max_put, None, None

    def reset(self):
        self.calls, self.bodies, self.reads = [], [], []

    def put_object(self, Bucket, Key, Body, ContentType=None, IfNoneMatch=None):
        data = Body if isinstance(Body, bytes) else Body.read()
        self.calls.append(("put_object", Key))
        self.bodies.append(len(data))
        if self.fail_put is not None and Key.startswith(self.fail_put[0]):
            if self.fail_put[1] <= 0:
                raise RuntimeError("connection reset by peer")
            self.fail_put = (self.fail_put[0], self.fail_put[1] - 1)
        if IfNoneMatch == "*" and Key in self.objects:
            e = RuntimeError("PreconditionFailed")
            e.response = {"Error": {"Code": "PreconditionFailed"},
                          "ResponseMetadata": {"HTTPStatusCode": 412}}
            raise e
        if len(data) > self.max_put:
            raise RuntimeError("An error occurred (EntityTooLarge) when calling the PutObject "
                               "operation: Your proposed upload exceeds the maximum allowed size")
        self.objects[Key] = bytes(data)

    def get_object(self, Bucket, Key):
        self.calls.append(("get_object", Key))
        if Key not in self.objects:
            raise _Missing(Key)
        return {"Body": _Body(Key, self.objects[Key], self.reads),
                "ContentLength": len(self.objects[Key])}

    def head_object(self, Bucket, Key):
        self.calls.append(("head_object", Key))
        if Key not in self.objects:
            raise _Missing(Key)
        return {"ContentLength": len(self.objects[Key])}

    def create_multipart_upload(self, Bucket, Key, ContentType=None):
        self.calls.append(("create_multipart_upload", Key))
        uid = f"up{len(self.uploads) + len(self.aborted)}"
        self.uploads[uid] = {}
        return {"UploadId": uid}

    def upload_part(self, Bucket, Key, UploadId, PartNumber, Body):
        self.calls.append(("upload_part", Key))
        self.bodies.append(len(Body))
        if self.fail_part == PartNumber:
            raise RuntimeError("connection reset by peer")
        self.uploads[UploadId][PartNumber] = bytes(Body)
        return {"ETag": hashlib.md5(Body).hexdigest()}

    def complete_multipart_upload(self, Bucket, Key, UploadId, MultipartUpload):
        self.calls.append(("complete_multipart_upload", Key))
        parts = self.uploads.pop(UploadId)
        self.objects[Key] = b"".join(parts[p["PartNumber"]] for p in MultipartUpload["Parts"])

    def abort_multipart_upload(self, Bucket, Key, UploadId):
        self.calls.append(("abort_multipart_upload", Key))
        self.uploads.pop(UploadId, None)
        self.aborted.append(UploadId)

    def delete_object(self, Bucket, Key):
        self.calls.append(("delete_object", Key))
        self.objects.pop(Key, None)

    def get_paginator(self, name):
        assert name == "list_objects_v2"
        fake = self

        class _P:
            def paginate(self, Bucket, Prefix):
                fake.calls.append(("list_objects_v2", Prefix))
                yield {"Contents": [{"Key": k} for k in sorted(fake.objects)
                                    if k.startswith(Prefix)]}
        return _P()

    def ops(self, name, key=None):
        return sum(1 for op, k in self.calls if op == name and (key is None or k == key))

    def seg_ops(self, name):
        return sum(1 for op, k in self.calls if op == name and SEG in k)


@pytest.fixture
def env(monkeypatch):
    import importlib

    pub = importlib.import_module("cascade.pool.pool_d_publish")
    m = importlib.import_module("cascade.laned.elastic")
    from cascade.shared.hippius import S3Config

    monkeypatch.setattr(pub, "MULTIPART_CHUNK_BYTES", PART)
    monkeypatch.setattr(pub, "STREAM_CHUNK_BYTES", 4 * KIB, raising=False)
    fake = FakeS3()
    store = pub.HippiusPoolStore(S3Config(endpoint="https://s3.example", region="r",
                                          bucket="pool-d"), _client=fake)
    return m, store, fake


def _push(m, store, log_dir):
    from cascade.shared.hippius import StorageError

    try:
        return m.state_push(store, prefix="pool_d", log_dir=log_dir, pool_d=None)
    except StorageError as e:
        raise AssertionError(f"state-push failed: {e}") from e


def _pull(m, store, log_dir, tmp_path):
    return m.state_pull(store, prefix="pool_d", log_dir=log_dir,
                        prior_root=tmp_path / "prior")


def _lines(n_bytes):
    out = bytearray()
    i = 0
    while len(out) < n_bytes:
        out += json.dumps({"feed": f"f{i % 7:03d}", "pad": os.urandom(24).hex()}).encode() + b"\n"
        i += 1
    return bytes(out)


def _manifest(fake):
    keys = sorted(k for k in fake.objects if k.startswith(MANIFESTS) and k.endswith(".json"))
    return json.loads(fake.objects[keys[-1]]) if keys else None


def _log(fake, name="records.jsonl"):
    """The bucket copy: the newest manifest's segments, concatenated."""
    return b"".join(fake.objects[s[0]] for s in _manifest(fake)["files"][name]["segments"])


def test_log_above_the_single_put_cap_goes_up_in_segments(env, tmp_path):
    m, store, fake = env
    a = tmp_path / "vm1" / "first_seen"
    _pull(m, store, a, tmp_path)
    data = _lines(6 * PART + 100)
    (a / "records.jsonl").write_bytes(data)
    _push(m, store, a)
    assert _log(fake) == data
    assert fake.ops("create_multipart_upload") == 0 and fake.seg_ops("put_object") == 7
    assert max(fake.bodies) <= PART and not fake.aborted
    doc = _manifest(fake)
    assert doc["seq"] == 1 and doc["files"]["records.jsonl"]["size"] == len(data)
    assert {n: f["size"] for n, f in doc["files"].items()} == {
        "records.jsonl": len(data), "roots.jsonl": 0, "quarantine.jsonl": 0}


def test_push_never_downloads_the_bucket_copy_and_sends_only_new_bytes(env, tmp_path):
    m, store, fake = env
    a = tmp_path / "vm1" / "first_seen"
    _pull(m, store, a, tmp_path)
    first = _lines(3 * PART)
    (a / "records.jsonl").write_bytes(first)
    (a / "roots.jsonl").write_bytes(b'{"p":1}\n')
    _push(m, store, a)
    b = tmp_path / "vm2" / "first_seen"
    _pull(m, store, b, tmp_path)
    grown = (b / "records.jsonl").read_bytes() + _lines(PART // 2)
    (b / "records.jsonl").write_bytes(grown)
    fake.reset()
    out = _push(m, store, b)
    assert fake.seg_ops("get_object") == 0                # prefix proven locally
    assert _log(fake) == grown
    assert out["uploaded"] == ["records.jsonl"] and "roots.jsonl" in out["skipped"]
    assert out["bytes_uploaded"] == len(grown) - len(first)
    assert sum(fake.bodies) < len(first)                   # never the whole log again
    fake.reset()
    out = _push(m, store, b)                              # nothing changed
    assert out["bytes_uploaded"] == 0 and fake.seg_ops("put_object") == 0
    assert fake.ops("put_object") == 0                    # no new manifest either


def test_rewritten_prefix_is_refused_without_download(env, tmp_path):
    m, store, fake = env
    a = tmp_path / "vm1" / "first_seen"
    _pull(m, store, a, tmp_path)
    data = _lines(2 * PART)
    (a / "records.jsonl").write_bytes(data)
    _push(m, store, a)
    (a / "records.jsonl").write_bytes(b"X" + data[1:] + _lines(100))
    fake.reset()
    with pytest.raises(m.ElasticError) as ei:
        m.state_push(store, prefix="pool_d", log_dir=a, pool_d=None)
    assert ei.value.code == "state_conflict"
    assert fake.seg_ops("get_object") == 0 and _log(fake) == data


def test_failed_put_keeps_the_manifest_and_the_retry_reuses_segments(env, tmp_path):
    """A push that dies after some segment PUTs but before its manifest:
    nothing is committed, no later pull wedges, the retry reuses them."""
    m, store, fake = env
    from cascade.shared.hippius import StorageError

    a = tmp_path / "vm1" / "first_seen"
    _pull(m, store, a, tmp_path)
    small = _lines(PART // 2)
    (a / "records.jsonl").write_bytes(small)
    _push(m, store, a)
    before = _manifest(fake)
    (a / "records.jsonl").write_bytes(small + _lines(4 * PART))
    fake.fail_put = (SEG, 2)                              # the third segment PUT fails
    with pytest.raises(StorageError):
        m.state_push(store, prefix="pool_d", log_dir=a, pool_d=None)
    assert _manifest(fake) == before and _log(fake) == small
    fake.fail_put = None
    c = tmp_path / "vm3" / "first_seen"                   # a fresh pull is not wedged
    _pull(m, store, c, tmp_path)
    assert (c / "records.jsonl").read_bytes() == small
    _pull(m, store, a, tmp_path)                          # the next cycle retries
    out = _push(m, store, a)
    assert out["segments_reused"] == 2
    assert _log(fake) == (a / "records.jsonl").read_bytes()


def test_restore_streams_and_verifies(env, tmp_path):
    m, store, fake = env
    a = tmp_path / "vm1" / "first_seen"
    _pull(m, store, a, tmp_path)
    data = _lines(5 * PART)
    (a / "records.jsonl").write_bytes(data)
    _push(m, store, a)
    fake.reset()
    b = tmp_path / "vm2" / "first_seen"
    _pull(m, store, b, tmp_path)
    assert (b / "records.jsonl").read_bytes() == data
    reads = [n for k, n in fake.reads if SEG in k]
    assert reads and all(0 < n <= 4 * KIB for n in reads)          # never read() whole
    # same size, different bytes: refused, nothing replaced, no temp left behind
    seg = _manifest(fake)["files"]["records.jsonl"]["segments"][1][0]
    fake.objects[seg] = b"Y" + fake.objects[seg][1:]
    c = tmp_path / "vm3" / "first_seen"
    with pytest.raises(m.ElasticError) as ei:
        _pull(m, store, c, tmp_path)
    assert ei.value.code == "state_conflict"
    assert not (c / "records.jsonl").exists()
    assert [p.name for p in c.iterdir() if p.name.endswith(".tmp")] == []


def test_warm_builder_equal_to_head_is_not_downloaded(env, tmp_path):
    m, store, fake = env
    a = tmp_path / "vm1" / "first_seen"
    _pull(m, store, a, tmp_path)
    (a / "records.jsonl").write_bytes(_lines(3 * PART))
    _push(m, store, a)
    fake.reset()
    _pull(m, store, a, tmp_path)
    assert fake.seg_ops("get_object") == 0
    _push(m, store, a)
    assert fake.seg_ops("put_object") == 0 and fake.ops("upload_part") == 0


def test_head_and_mark_from_before_sizes_still_push(env, tmp_path):
    m, store, fake = env
    old = _lines(PART // 2)
    fake.objects[RECORDS] = old
    fake.objects["pool_d/_builder/first_seen/roots.jsonl"] = b""
    head = {"records.jsonl": hashlib.sha256(old).hexdigest(),
            "roots.jsonl": hashlib.sha256(b"").hexdigest()}
    fake.objects[HEAD] = json.dumps(head, sort_keys=True).encode()
    a = tmp_path / "vm" / "first_seen"
    a.mkdir(parents=True)
    (a / "records.jsonl").write_bytes(old + _lines(3 * PART))
    (a / ".elastic_pulled.json").write_text(json.dumps(head, sort_keys=True))   # legacy mark
    fake.reset()
    out = _push(m, store, a)
    assert out["migrated"] and fake.ops("put_object", RECORDS) == 0   # segment 0 in place
    assert _manifest(fake)["files"]["records.jsonl"]["segments"][0][0] == RECORDS
    assert _log(fake) == (a / "records.jsonl").read_bytes()
    assert out["bytes_uploaded"] == len(_log(fake)) - len(old)
    assert fake.objects[HEAD] == json.dumps(head, sort_keys=True).encode()   # untouched
