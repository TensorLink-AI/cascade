"""R13: builder state on object storage -- first-seen stays append-only."""

from __future__ import annotations

import hashlib
import json

import pytest

from .helpers import mod


def _store(tmp_path):
    from cascade.pool.pool_d_publish import FsPoolStore

    return FsPoolStore(tmp_path / "bucket")


def _log(store, name, prefix="pool_d"):
    """The bucket's copy of a first-seen file: the newest manifest's segments
    concatenated in order (segment 0 may be the legacy single object)."""
    d = f"{prefix}/_builder/first_seen/manifest/"
    seq = max(int(k.rsplit("/", 1)[1][:-5]) for k in store.list_keys(d) if k.endswith(".json"))
    doc = json.loads(store.get_bytes(f"{d}{seq:012d}.json"))
    return b"".join(store.get_bytes(s[0]) for s in doc["files"][name]["segments"])


def _snapshot(d, name):
    d.mkdir(parents=True, exist_ok=True)
    (d / "metadata.json").write_text(json.dumps({"snapshot": name, "as_of_ts": 1}))


def test_round_trip_and_append_only(tmp_path):
    m = mod()
    store = _store(tmp_path)
    a = tmp_path / "vm1" / "first_seen"
    m.state_pull(store, prefix="pool_d", log_dir=a, prior_root=tmp_path / "vm1" / "prior")
    (a / "records.jsonl").write_text('{"r":1}\n')
    (a / "roots.jsonl").write_text('{"p":1}\n')
    _snapshot(tmp_path / "vm1" / "out", "pool_d_1")
    m.state_push(store, prefix="pool_d", log_dir=a, pool_d=tmp_path / "vm1" / "out")
    store.put_bytes("pool_d/index.json", json.dumps(
        {"snapshots": [{"snapshot": "pool_d_1", "as_of_ts": 1}]}).encode())

    # a fresh VM restores the log and the prior metadata
    b = tmp_path / "vm2" / "first_seen"
    got = m.state_pull(store, prefix="pool_d", log_dir=b, prior_root=tmp_path / "vm2" / "prior")
    assert (b / "records.jsonl").read_text() == '{"r":1}\n'
    assert got["prior"] == ["pool_d_1"]
    assert (tmp_path / "vm2" / "prior" / "pool_d_1" / "metadata.json").is_file()
    (b / "records.jsonl").write_text('{"r":1}\n{"r":2}\n')
    m.state_push(store, prefix="pool_d", log_dir=b, pool_d=None)
    assert _log(store, "records.jsonl") == b'{"r":1}\n{"r":2}\n'


def test_warm_builder_pull_keeps_a_log_ahead_of_head_and_skips_known_priors(tmp_path):
    """state-pull now runs before every build: a build that failed after
    `first_seen record` (log ahead of HEAD) must not wedge the next pull, and
    the prior metadata (15 MB each) is fetched once per snapshot."""
    m = mod()
    store = _store(tmp_path)
    a = tmp_path / "vm" / "first_seen"
    prior = tmp_path / "vm" / "prior"
    m.state_pull(store, prefix="pool_d", log_dir=a, prior_root=prior)
    (a / "records.jsonl").write_text('{"r":1}\n')
    _snapshot(tmp_path / "vm" / "out", "pool_d_1")
    m.state_push(store, prefix="pool_d", log_dir=a, pool_d=tmp_path / "vm" / "out")
    store.put_bytes("pool_d/index.json", json.dumps(
        {"snapshots": [{"snapshot": "pool_d_1", "as_of_ts": 1}]}).encode())
    assert m.state_pull(store, prefix="pool_d", log_dir=a, prior_root=prior)["prior"] \
        == ["pool_d_1"]
    (a / "records.jsonl").write_text('{"r":1}\n{"r":2}\n')     # recorded, push never ran
    store.put_bytes("pool_d/_builder/prior/pool_d_1/metadata.json", b"not refetched")
    try:
        got = m.state_pull(store, prefix="pool_d", log_dir=a, prior_root=prior)
    except m.ElasticError as e:
        raise AssertionError(f"state-pull wedged on a log ahead of HEAD: {e}") from e
    assert "records.jsonl" in got["kept"] and got["prior"] == ["pool_d_1"]
    assert (a / "records.jsonl").read_text() == '{"r":1}\n{"r":2}\n'
    assert json.loads((prior / "pool_d_1" / "metadata.json").read_text())["snapshot"] == "pool_d_1"
    m.state_push(store, prefix="pool_d", log_dir=a, pool_d=None)
    assert _log(store, "records.jsonl") == b'{"r":1}\n{"r":2}\n'
    # a local log that is NOT an extension of HEAD is still refused
    (a / "records.jsonl").write_text('{"r":"forked"}\n{"r":2}\n{"r":3}\n')
    with pytest.raises(m.ElasticError) as ei:
        m.state_pull(store, prefix="pool_d", log_dir=a, prior_root=prior)
    assert ei.value.code == "state_conflict"


def test_rewritten_log_is_refused(tmp_path):
    m = mod()
    store = _store(tmp_path)
    a = tmp_path / "vm" / "first_seen"
    m.state_pull(store, prefix="pool_d", log_dir=a, prior_root=tmp_path / "prior")
    (a / "records.jsonl").write_text('{"r":1}\n')
    m.state_push(store, prefix="pool_d", log_dir=a, pool_d=None)
    (a / "records.jsonl").write_text('{"r":"rewritten"}\n')
    with pytest.raises(m.ElasticError) as ei:
        m.state_push(store, prefix="pool_d", log_dir=a, pool_d=None)
    assert ei.value.code == "state_conflict"
    assert _log(store, "records.jsonl") == b'{"r":1}\n'


def test_concurrent_builder_is_refused(tmp_path):
    m = mod()
    store = _store(tmp_path)
    a, b = tmp_path / "a" / "first_seen", tmp_path / "b" / "first_seen"
    m.state_pull(store, prefix="pool_d", log_dir=a, prior_root=tmp_path / "pa")
    m.state_pull(store, prefix="pool_d", log_dir=b, prior_root=tmp_path / "pb")
    (a / "records.jsonl").write_text('{"r":1}\n')
    m.state_push(store, prefix="pool_d", log_dir=a, pool_d=None)
    (b / "records.jsonl").write_text('{"r":1}\n{"r":9}\n')
    with pytest.raises(m.ElasticError) as ei:
        m.state_push(store, prefix="pool_d", log_dir=b, pool_d=None)
    assert ei.value.code == "state_conflict"


def test_tampered_bucket_copy_is_refused_on_pull(tmp_path):
    m = mod()
    store = _store(tmp_path)
    a = tmp_path / "a" / "first_seen"
    m.state_pull(store, prefix="pool_d", log_dir=a, prior_root=tmp_path / "pa")
    (a / "records.jsonl").write_text('{"r":1}\n')
    m.state_push(store, prefix="pool_d", log_dir=a, pool_d=None)
    seg = json.loads(store.get_bytes("pool_d/_builder/first_seen/manifest/000000000001.json")
                     )["files"]["records.jsonl"]["segments"][0][0]
    store.put_bytes(seg, b'{"r":"x"}\n')             # same size, other bytes
    with pytest.raises(m.ElasticError) as ei:
        m.state_pull(store, prefix="pool_d", log_dir=tmp_path / "c" / "first_seen",
                     prior_root=tmp_path / "pc")
    assert ei.value.code == "state_conflict"


def test_quarantine_round_trips_and_old_head_pulls_empty(tmp_path):
    """W6fs quarantine.jsonl rides the same append-only state; a HEAD written
    before it existed restores it as empty, and a bucket copy HEAD does not
    name is refused."""
    m = mod()
    assert "quarantine.jsonl" in m.FIRST_SEEN_FILES
    store = _store(tmp_path)
    # a HEAD from before the quarantine file existed
    store.put_bytes("pool_d/_builder/first_seen/records.jsonl", b'{"r":1}\n')
    store.put_bytes("pool_d/_builder/first_seen/roots.jsonl", b"")
    store.put_bytes("pool_d/_builder/first_seen/HEAD.json", json.dumps({
        "records.jsonl": hashlib.sha256(b'{"r":1}\n').hexdigest(),
        "roots.jsonl": hashlib.sha256(b"").hexdigest()}, sort_keys=True).encode())
    a = tmp_path / "a" / "first_seen"
    m.state_pull(store, prefix="pool_d", log_dir=a, prior_root=tmp_path / "pa")
    assert (a / "quarantine.jsonl").read_bytes() == b""
    (a / "quarantine.jsonl").write_text('{"q":1}\n')
    m.state_push(store, prefix="pool_d", log_dir=a, pool_d=None)
    assert _log(store, "quarantine.jsonl") == b'{"q":1}\n'
    b = tmp_path / "b" / "first_seen"
    m.state_pull(store, prefix="pool_d", log_dir=b, prior_root=tmp_path / "pb")
    assert (b / "quarantine.jsonl").read_text() == '{"q":1}\n'
    # legacy layout (HEAD.json rewritten by an older release): a quarantine
    # copy the HEAD does not name
    store.put_bytes("pool_d/_builder/first_seen/quarantine.jsonl", b'{"q":1}\n')
    store.put_bytes("pool_d/_builder/first_seen/HEAD.json", json.dumps({
        "records.jsonl": hashlib.sha256(b'{"r":1}\n').hexdigest(),
        "roots.jsonl": hashlib.sha256(b"").hexdigest(),
        "sizes": {"records.jsonl": 8, "roots.jsonl": 0}}, sort_keys=True).encode())
    with pytest.raises(m.ElasticError) as ei:
        m.state_pull(store, prefix="pool_d", log_dir=tmp_path / "c" / "first_seen",
                     prior_root=tmp_path / "pc")
    assert ei.value.code == "state_conflict"


class _Pager:
    def __init__(self, keys):
        self.keys = keys

    def paginate(self, Bucket):
        yield {"Contents": [{"Key": k, "Size": len(v)} for k, v in self.keys.items()]}


class _S3:
    def __init__(self, keys):
        self.keys = keys
        self.got = []

    def get_paginator(self, name):
        assert name == "list_objects_v2"
        return _Pager(self.keys)

    def download_file(self, bucket, key, dest):
        self.got.append(key)
        with open(dest, "wb") as f:
            f.write(self.keys[key])


def test_mirror_sync_never_touches_first_seen(tmp_path):
    m = mod()
    forge = tmp_path / "tsforge"
    (forge / "first_seen").mkdir(parents=True)
    (forge / "first_seen" / "records.jsonl").write_text("ours\n")
    s3 = _S3({"data/f/2026-11-20.parquet": b"abc", "first_seen/records.jsonl": b"theirs",
              "data/f/2026-11-19.parquet": b"xy"})
    (forge / "data" / "f").mkdir(parents=True)
    (forge / "data" / "f" / "2026-11-19.parquet").write_bytes(b"xy")
    out = m.mirror_sync(s3, bucket="b", forge_dir=forge)
    assert s3.got == ["data/f/2026-11-20.parquet"]
    assert out == {"downloaded": 1, "unchanged": 1}
    assert (forge / "first_seen" / "records.jsonl").read_text() == "ours\n"


def test_mirror_sync_downloads_in_parallel_and_fails_on_any_error(tmp_path):
    import threading
    import time

    m = mod()
    forge = tmp_path / "tsforge"
    keys = {f"data/f/{i:03d}.parquet": b"x" * (i + 1) for i in range(40)}
    live, peak, lock = [0], [0], threading.Lock()

    class _Slow(_S3):
        def download_file(self, bucket, key, dest):
            with lock:
                live[0] += 1
                peak[0] = max(peak[0], live[0])
            time.sleep(0.01)
            super().download_file(bucket, key, dest)
            with lock:
                live[0] -= 1

    s3 = _Slow(keys)
    out = m.mirror_sync(s3, bucket="b", forge_dir=forge, workers=8)
    assert out == {"downloaded": 40, "unchanged": 0}
    assert sorted(s3.got) == sorted(keys)
    assert peak[0] > 1
    assert all((forge / k).read_bytes() == v for k, v in keys.items())
    assert m.mirror_sync(_S3(keys), bucket="b", forge_dir=forge) == {"downloaded": 0,
                                                                      "unchanged": 40}

    class _Broken(_S3):
        def download_file(self, bucket, key, dest):
            raise OSError("boom")

    (forge / "data" / "f" / "000.parquet").unlink()
    with pytest.raises(OSError):
        m.mirror_sync(_Broken(keys), bucket="b", forge_dir=forge, workers=4)
