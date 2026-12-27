"""R13: incremental first-seen state transfer (segments + manifests, 2026-12-27).

Owner 2026-12-27, "fix the build for the log file so it's more efficient":
every hourly pool_d build's ``state-push`` re-uploaded the whole first-seen
``records.jsonl`` (26.8 GB) to the Hippius account the validator, the
intakes and the trainer share. The log now goes up as immutable,
content-addressed segments plus one manifest per push; only new bytes move.

The first-seen log is the leak-safety record ("a point is used only after it
was first seen"), so these tests prove the change is invisible to it: the
OLD path (``legacy_state.py``, the pre-change ``state_pull`` / ``state_push``
verbatim) and the NEW path, driven through the same builder runs, give
byte-identical ``records`` / ``roots`` / ``quarantine`` files, the same
``feed_index``, ``roots`` and ``quarantined`` views, and (one end-to-end
test) the same pool_d snapshot files and ``verify_snapshot`` result. Plus:
crash points, tampering, migration, rollback (with and without
``state-materialise``) and two builders racing.

Torch-free. Partitions are JSON stand-ins named ``*.parquet`` (``first_seen``'s
``partition_points`` is stubbed, as in tests/accept/w6fs/test_w6fs_incremental.py),
except the one end-to-end pool_d test, which uses the W6b parquet world.
Stores are local (``FsPoolStore``).
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from tests.accept.r13 import legacy_state as old
from tests.accept.w6fs.helpers import HOUR, PERIOD, T0, day_of, fs_mod, hourly

from .helpers import mod

FILES = ("records.jsonl", "roots.jsonl", "quarantine.jsonl")
CORRUPT = b"PAR1" + b"\x00" * 64          # parquet magic, no footer
FS = "pool_d/_builder/first_seen/"
PANEL = '{"site":"s1"}'


def _points(path: Path):
    doc = json.loads(path.read_text(encoding="utf-8"))   # corrupt bytes raise
    return sorted({(str(pj), int(t)) for pj, t in doc["points"]})


@pytest.fixture(autouse=True)
def json_partitions(request, monkeypatch):
    if not request.node.name.startswith("test_pool_d_snapshot"):     # the parquet world
        monkeypatch.setattr(fs_mod(), "partition_points", _points)


def scrape(root: Path, feed: str, day: str, ts, values=None) -> Path:
    """``data/<feed>/<day>.parquet`` holding ``(PANEL, t)`` points (a JSON
    stand-in; overwriting it is a rewrite)."""
    d = root / "data" / feed
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{day}.parquet"
    path.write_text(json.dumps({"points": [[PANEL, int(t)] for t in ts]}), encoding="utf-8")
    return path


def _store(path):
    from cascade.pool.pool_d_publish import FsPoolStore

    return FsPoolStore(path)


class Builder:
    """One pool_d builder: a log dir, a prior dir, a store, and an
    implementation of state_pull / state_push (``old`` or the new module)."""

    def __init__(self, impl, store, base: Path):
        self.impl, self.store = impl, store
        self.log_dir, self.prior = base / "first_seen", base / "prior"

    def pull(self):
        return self.impl.state_pull(self.store, prefix="pool_d", log_dir=self.log_dir,
                                    prior_root=self.prior)

    def push(self):
        return self.impl.state_push(self.store, prefix="pool_d", log_dir=self.log_dir,
                                    pool_d=None)

    def record_commit(self, forge: Path, now_ts: int):
        log = fs_mod().FirstSeenLog(self.log_dir)
        log.record(forge, now_ts=now_ts)
        log.commit(now_ts=now_ts)

    def build(self, forge: Path, now_ts: int, *, push: bool = True):
        """One timer run: pull, record, commit, then push (a stale_data skip
        exits before state-push: ``push=False``)."""
        self.pull()
        self.record_commit(forge, now_ts)
        if push:
            self.push()


def logs(d: Path) -> dict[str, bytes]:
    return {n: (d / n).read_bytes() if (d / n).is_file() else b"" for n in FILES}


def views(d: Path, until: int) -> dict:
    """Everything pool_d_build / verify_snapshot read from a first-seen dir."""
    fs = fs_mod()
    log = fs.FirstSeenLog(d)
    idx = log.feed_index(until_ts=until, roots="ended")
    points = {f: sorted(idx.feed_points(f).items()) for f in idx.feeds()}
    return {"points": points, "roots": log.roots(), "quarantined": log.quarantined(),
            "index": sorted(log.index(until_ts=until, roots="committed")._entries.items())}


def fresh(impl, store, base: Path) -> Path:
    b = Builder(impl, store, base)
    b.pull()
    return b.log_dir


def _manifest(store, seq=None):
    keys = store.list_keys(FS + "manifest/")
    seq = seq or max(int(k.rsplit("/", 1)[1][:-5]) for k in keys if k.endswith(".json"))
    return json.loads(store.get_bytes(f"{FS}manifest/{seq:012d}.json"))


def _corrupt(root, feed, day):
    d = root / "data" / feed
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{day}.parquet").write_bytes(CORRUPT)


# The scenario: vectors 1-5 of the owner brief, one builder run per step.
#   1. runs over 3+ periods, a push after each
#   2. a duplicate partition (same sha) and a rewritten one (new sha: old + new points)
#   3. out-of-order arrival (an older day lands later); the same point from two feeds
#   4. a quarantine (unreadable), then the readable repair (its old points blocked)
#   5. a stale_data skip (record + commit, no push), then a push
def _scenario():
    def s0(r):
        scrape(r, "good", day_of(T0), hourly(T0 - 24 * HOUR, 24))
        scrape(r, "twin_a", day_of(T0), hourly(T0 - 6 * HOUR, 6), values=[1.0] * 6)
        _corrupt(r, "bad", "2026-07-22")
        scrape(r, "bad", day_of(T0), hourly(T0 - 12 * HOUR, 12))

    def s1(r):
        scrape(r, "twin_b", day_of(T0), hourly(T0 - 6 * HOUR, 6), values=[1.0] * 6)
        p = r / "data" / "good" / f"{day_of(T0)}.parquet"
        shutil.copyfile(p, p.with_name("copy.parquet"))          # same bytes, same sha

    def s2(r):
        scrape(r, "good", day_of(T0), hourly(T0 - 24 * HOUR, 30))  # rewritten: old + new

    def s3(r):
        scrape(r, "good", day_of(T0 - 5 * 86400), hourly(T0 - 5 * 86400, 8))   # late, older

    def s4(r):
        scrape(r, "bad", "2026-07-22", hourly(T0 - 160 * 86400, 5))   # repaired: blocked

    def s5(r):
        scrape(r, "good", day_of(T0 + PERIOD), hourly(T0 + PERIOD, 3))

    def s6(r):
        scrape(r, "twin_a", day_of(T0 + PERIOD), hourly(T0 + PERIOD, 4))

    return [(s0, T0 + 600, True), (s1, T0 + HOUR + 600, True),
            (s2, T0 + PERIOD + 600, True), (s3, T0 + PERIOD + HOUR + 600, False),
            (s4, T0 + 2 * PERIOD + 600, True), (s5, T0 + 2 * PERIOD + HOUR + 600, False),
            (s6, T0 + 3 * PERIOD + 600, True), (None, T0 + 4 * PERIOD + 600, True)]


def test_old_and_new_paths_give_identical_first_seen_state(tmp_path, monkeypatch):
    """Vectors 1-5: after EVERY run, a fresh restore from the old layout and
    one from the new layout are byte-identical to each other and to the warm
    builders' own logs, with identical first-seen views."""
    from cascade.pool import pool_d_publish

    m = mod()
    monkeypatch.setattr(pool_d_publish, "MULTIPART_CHUNK_BYTES", 2048)  # many segments
    forge = tmp_path / "forge"
    forge.mkdir()
    s_old, s_new = _store(tmp_path / "b_old"), _store(tmp_path / "b_new")
    b_old, b_new = Builder(old, s_old, tmp_path / "w_old"), Builder(m, s_new, tmp_path / "w_new")
    saw_quarantine = saw_blocked = False
    for i, (step, now, push) in enumerate(_scenario()):
        if step is not None:
            step(forge)
        b_old.build(forge, now, push=push)
        b_new.build(forge, now, push=push)
        assert logs(b_old.log_dir) == logs(b_new.log_dir)
        r_old = fresh(old, s_old, tmp_path / f"r_old{i}")
        r_new = fresh(m, s_new, tmp_path / f"r_new{i}")
        assert logs(r_old) == logs(r_new), f"run {i}: restores differ"
        assert views(r_old, now) == views(r_new, now)
        if push:
            assert logs(r_new) == logs(b_new.log_dir)
            assert views(r_new, now) == views(b_new.log_dir, now)
        else:
            # stale skip: the warm log is AHEAD of the bucket by exactly the run
            for n in FILES:
                assert logs(b_new.log_dir)[n].startswith(logs(r_new)[n])
        q = logs(b_new.log_dir)["quarantine.jsonl"]
        saw_quarantine |= bool(q)
        saw_blocked |= b"blocked" in q
    assert saw_quarantine and saw_blocked
    assert len(_manifest(s_new)["files"]["records.jsonl"]["segments"]) > 3


def _segmented(tmp_path, monkeypatch, n_runs=3):
    from cascade.pool import pool_d_publish

    m = mod()
    monkeypatch.setattr(pool_d_publish, "MULTIPART_CHUNK_BYTES", 1024)
    forge = tmp_path / "forge"
    forge.mkdir()
    store = _store(tmp_path / "bucket")
    b = Builder(m, store, tmp_path / "warm")
    for i in range(n_runs):
        scrape(forge, f"f{i}", day_of(T0 + i * PERIOD), hourly(T0 + i * PERIOD - 6 * HOUR, 6))
        b.build(forge, T0 + i * PERIOD + 600)
    return m, store, b, forge


# ── 6: crash points ─────────────────────────────────────────────────────────


def test_crash_after_segment_puts_before_the_manifest_never_wedges(tmp_path, monkeypatch):
    """The old bug: a crash after records.jsonl was overwritten but before
    HEAD.json was written wedged every later pull (size != HEAD). Segments are
    write-once and the manifest is the only commit point."""
    m, store, b, forge = _segmented(tmp_path, monkeypatch)
    before = logs(fresh(m, store, tmp_path / "r0"))
    scrape(forge, "late", day_of(T0), hourly(T0 - 3 * HOUR, 3))
    b.pull()
    b.record_commit(forge, T0 + 3 * PERIOD + 600)

    def boom(*a, **k):
        raise RuntimeError("killed before the manifest")

    with monkeypatch.context() as mp:
        mp.setattr(m, "_create_manifest", boom)
        with pytest.raises(RuntimeError):
            b.push()
    assert logs(fresh(m, store, tmp_path / "r1")) == before       # nothing committed
    b.pull()                                                      # the warm builder too
    out = b.push()
    assert out["segments_reused"] >= 1 and out["segments_uploaded"] == 0
    assert logs(fresh(m, store, tmp_path / "r2")) == logs(b.log_dir)


def test_old_layout_crash_before_head_wedged_every_pull(tmp_path):
    """The defect the segments fix, on the old path (evidence only)."""
    store = _store(tmp_path / "bucket")
    a = Builder(old, store, tmp_path / "a")
    a.pull()
    (a.log_dir / "records.jsonl").write_bytes(b'{"r":1}\n')
    a.push()
    (a.log_dir / "records.jsonl").write_bytes(b'{"r":1}\n{"r":2}\n')
    store.put_file_sha(FS + "records.jsonl", a.log_dir / "records.jsonl")   # then killed
    with pytest.raises(Exception, match="state_conflict"):
        fresh(old, store, tmp_path / "c")


def test_crash_after_the_manifest_before_the_mark(tmp_path, monkeypatch):
    m, store, b, forge = _segmented(tmp_path, monkeypatch)
    scrape(forge, "late", day_of(T0), hourly(T0 - 3 * HOUR, 3))
    b.pull()
    b.record_commit(forge, T0 + 3 * PERIOD + 600)
    real = m._write_mark

    def boom(mark, doc):
        raise RuntimeError("killed before the mark")

    monkeypatch.setattr(m, "_write_mark", boom)
    with pytest.raises(RuntimeError):
        b.push()
    monkeypatch.setattr(m, "_write_mark", real)
    with pytest.raises(m.ElasticError, match="moved since state-pull"):
        b.push()                                          # the stale mark is refused
    got = b.pull()                                        # the next run's pull
    assert got["restored"] == [] and got["bytes_downloaded"] == 0
    assert b.push()["bytes_uploaded"] == 0
    assert logs(fresh(m, store, tmp_path / "r")) == logs(b.log_dir)


# ── 7: tampered / missing / swapped / duplicated segments ──────────────────


def _segs(store):
    return _manifest(store)["files"]["records.jsonl"]["segments"]


@pytest.mark.parametrize("how", ["tamper", "missing", "swap_bytes", "dup_entry",
                                 "swap_entries", "tail_tamper"])
def test_bad_segments_are_refused(tmp_path, monkeypatch, how):
    m, store, b, forge = _segmented(tmp_path, monkeypatch)
    segs = _segs(store)
    assert len(segs) >= 3
    path = lambda k: store.root / k  # noqa: E731
    if how == "tamper":
        data = path(segs[1][0]).read_bytes()
        path(segs[1][0]).write_bytes(bytes([data[0] ^ 1]) + data[1:])
    elif how == "missing":
        path(segs[1][0]).unlink()
    elif how == "swap_bytes":                   # two equal-size segments' bytes swapped
        x, y = path(segs[0][0]).read_bytes(), path(segs[1][0]).read_bytes()
        assert len(x) == len(y)
        path(segs[0][0]).write_bytes(y)
        path(segs[1][0]).write_bytes(x)
    elif how == "tail_tamper":                  # the uncommitted current period's bytes
        data = path(segs[-1][0]).read_bytes()
        path(segs[-1][0]).write_bytes(data[:-2] + b"x\n")
    else:
        doc = _manifest(store)
        s = doc["files"]["records.jsonl"]["segments"]
        if how == "dup_entry":
            s.insert(1, s[0])
        else:
            s[0], s[1] = s[1], s[0]
        mkey = f"{FS}manifest/{doc['seq']:012d}.json"
        (store.root / mkey).write_bytes(json.dumps(doc).encode())
    with pytest.raises(m.ElasticError) as ei:
        fresh(m, store, tmp_path / "cold")
    assert ei.value.code == "state_conflict"
    assert not (tmp_path / "cold" / "first_seen" / "records.jsonl").exists()


def test_warm_local_rewrite_is_caught(tmp_path, monkeypatch):
    """A local rewrite inside the trusted prefix: caught at once when it
    touches the size or the first / last 64 KiB (the current period's tail),
    and anywhere by the daily full re-hash (STATE_FULL_VERIFY_SECONDS)."""
    from cascade.pool import pool_d_publish

    m = mod()
    monkeypatch.setattr(pool_d_publish, "MULTIPART_CHUNK_BYTES", 64 * 1024)
    store = _store(tmp_path / "bucket")
    b = Builder(m, store, tmp_path / "warm")
    t0 = 1_800_000_000.0
    m.state_pull(store, prefix="pool_d", log_dir=b.log_dir, prior_root=b.prior, now=t0)
    p = b.log_dir / "records.jsonl"
    data = b"".join(json.dumps({"i": i, "pad": "x" * 40}).encode() + b"\n"
                    for i in range(6000))                       # ~340 KiB
    p.write_bytes(data)
    b.push()

    def pull(now):
        return m.state_pull(store, prefix="pool_d", log_dir=b.log_dir, prior_root=b.prior,
                            now=now)

    assert pull(t0 + 60)["full_verify"] is True          # the first pull after a push
    p.write_bytes(data[:-3] + b"X" + data[-2:])          # the tail: caught at once
    with pytest.raises(m.ElasticError, match="not a prefix"):
        pull(t0 + 120)
    p.write_bytes(data)
    pull(t0 + 180)
    mid = len(data) // 2                                 # outside both 64 KiB windows
    p.write_bytes(data[:mid] + bytes([data[mid] ^ 1]) + data[mid + 1:])
    assert pull(t0 + 240)["full_verify"] is False        # trusted until the daily re-hash
    with pytest.raises(m.ElasticError, match="not a prefix"):
        pull(t0 + 60 + m.STATE_FULL_VERIFY_SECONDS)
    # the push re-checks the same way and never uploads over a bad prefix
    p.write_bytes(data)
    pull(t0 + 2 * m.STATE_FULL_VERIFY_SECONDS)
    assert logs(fresh(m, store, tmp_path / "r"))["records.jsonl"] == data


def test_trusted_prefix_is_not_rehashed(tmp_path, monkeypatch):
    """A warm pull re-hashes only segments it has not verified before."""
    m, store, b, forge = _segmented(tmp_path, monkeypatch)
    calls = []
    real = m._range_sha
    monkeypatch.setattr(m, "_range_sha", lambda f, o, n: calls.append(n) or real(f, o, n))
    b.pull()
    assert calls == []
    scrape(forge, "late", day_of(T0), hourly(T0 - 3 * HOUR, 3))
    b.record_commit(forge, T0 + 3 * PERIOD + 600)
    calls.clear()
    out = b.push()
    assert sum(calls) == out["bytes_uploaded"] > 0        # only the new tail is read


# ── 8 + 9: migration, fresh bootstrap, rollback ─────────────────────────────


def _legacy_world(tmp_path):
    """A bucket written by the OLD release (3 runs), its warm builder."""
    forge = tmp_path / "forge"
    forge.mkdir()
    store = _store(tmp_path / "bucket")
    w = Builder(old, store, tmp_path / "warm")
    for i in range(3):
        scrape(forge, f"f{i}", day_of(T0 + i * PERIOD), hourly(T0 + i * PERIOD - 6 * HOUR, 6))
        w.build(forge, T0 + i * PERIOD + 600)
    return store, w, forge


def test_migration_references_the_legacy_object_in_place(tmp_path):
    m = mod()
    store, w, forge = _legacy_world(tmp_path)
    legacy = {n: (store.root / (FS + n)).read_bytes() for n in FILES}
    head = (store.root / (FS + "HEAD.json")).read_bytes()
    w.impl = m                                   # the deploy: same warm builder, new code
    assert w.pull()["layout"] == "legacy"
    out = w.push()                               # the migration push
    assert out["migrated"] and out["bytes_uploaded"] == 0
    doc = _manifest(store)
    assert doc["seq"] == 1 and doc["legacy_head_sha256"] == hashlib.sha256(head).hexdigest()
    for n in FILES:
        segs = doc["files"][n]["segments"]
        if legacy[n]:
            assert segs == [[FS + n, 0, len(legacy[n]), hashlib.sha256(legacy[n]).hexdigest()]]
        else:
            assert segs == []
    # vector 8: a fresh builder reassembles exactly the legacy objects
    r = fresh(m, store, tmp_path / "r")
    assert logs(r) == legacy
    assert hashlib.sha256(logs(r)["records.jsonl"]).hexdigest() == json.loads(head)[
        "records.jsonl"]
    # HEAD.json and the legacy objects are untouched
    assert (store.root / (FS + "HEAD.json")).read_bytes() == head
    assert {n: (store.root / (FS + n)).read_bytes() for n in FILES} == legacy
    # the next runs move only new bytes; a fresh builder still has everything
    scrape(forge, "g", day_of(T0 + 3 * PERIOD), hourly(T0 + 3 * PERIOD - 3 * HOUR, 3))
    w.build(forge, T0 + 3 * PERIOD + 600)
    assert w.pull()["layout"] == "segmented"
    assert logs(fresh(m, store, tmp_path / "r2")) == logs(w.log_dir)
    assert (store.root / (FS + "records.jsonl")).read_bytes() == legacy["records.jsonl"]


def _migrated(tmp_path):
    m = mod()
    store, w, forge = _legacy_world(tmp_path)
    w.impl = m
    w.pull()
    w.push()
    for i in (3, 4):
        scrape(forge, f"f{i}", day_of(T0 + i * PERIOD), hourly(T0 + i * PERIOD - 6 * HOUR, 6))
        w.build(forge, T0 + i * PERIOD + 600)
    return m, store, w, forge


def test_rollback_without_materialise(tmp_path):
    """The warm builder keeps working on the old release, but a FRESH old
    builder restores the stale legacy object (why materialise exists); rolling
    forward again re-migrates from what the old release pushed."""
    m, store, w, forge = _migrated(tmp_path)
    full = logs(w.log_dir)
    stale = logs(fresh(old, store, tmp_path / "old_cold"))
    assert len(stale["records.jsonl"]) < len(full["records.jsonl"])
    assert full["records.jsonl"].startswith(stale["records.jsonl"])
    w.impl = old                                  # roll the code back
    scrape(forge, "f5", day_of(T0 + 5 * PERIOD), hourly(T0 + 5 * PERIOD - 6 * HOUR, 6))
    w.build(forge, T0 + 5 * PERIOD + 600)         # old pull keeps (ahead), old push: full
    assert logs(fresh(old, store, tmp_path / "old_cold2")) == logs(w.log_dir)
    w.impl = m                                    # roll forward
    assert w.pull()["layout"] == "legacy"         # HEAD.json moved: the legacy layout is newer
    out = w.push()
    assert out["migrated"] and _manifest(store)["seq"] == 4
    assert logs(fresh(m, store, tmp_path / "new_cold")) == logs(w.log_dir)


def test_rollback_with_materialise(tmp_path, monkeypatch):
    m, store, w, forge = _migrated(tmp_path)
    w.pull()
    out = m.state_materialise(store, prefix="pool_d", log_dir=w.log_dir)
    assert out["materialised"] == list(FILES) and not out["resumed"]
    assert _manifest(store).get("retired") is True
    assert logs(fresh(old, store, tmp_path / "old_cold")) == logs(w.log_dir)
    w.impl = old
    scrape(forge, "f5", day_of(T0 + 5 * PERIOD), hourly(T0 + 5 * PERIOD - 6 * HOUR, 6))
    w.build(forge, T0 + 5 * PERIOD + 600)
    assert logs(fresh(old, store, tmp_path / "old_cold2")) == logs(w.log_dir)
    w.impl = m
    w.pull()
    assert w.push()["migrated"]
    assert logs(fresh(m, store, tmp_path / "new_cold")) == logs(w.log_dir)


def test_materialise_crash_resumes(tmp_path, monkeypatch):
    m, store, w, forge = _migrated(tmp_path)
    w.pull()
    real = store.put_bytes

    def no_head(key, data):
        if key.endswith("HEAD.json"):
            raise RuntimeError("killed before HEAD.json")
        return real(key, data)

    monkeypatch.setattr(store, "put_bytes", no_head)
    with pytest.raises(RuntimeError):
        m.state_materialise(store, prefix="pool_d", log_dir=w.log_dir)
    monkeypatch.setattr(store, "put_bytes", real)
    # the retired manifest put the legacy layout in charge: nothing builds on it
    assert m._layout(store, "pool_d").mode == "legacy"
    assert m.state_materialise(store, prefix="pool_d", log_dir=w.log_dir)["resumed"]
    assert logs(fresh(old, store, tmp_path / "old_cold")) == logs(w.log_dir)


# ── 10: two builders racing ─────────────────────────────────────────────────


def test_two_builders_racing_one_is_refused(tmp_path, monkeypatch):
    m, store, a, forge = _segmented(tmp_path, monkeypatch)
    b = Builder(m, store, tmp_path / "other")
    b.pull()
    scrape(forge, "late", day_of(T0), hourly(T0 - 3 * HOUR, 3))
    a.build(forge, T0 + 3 * PERIOD + 600)                 # A commits seq N+1
    b.record_commit(forge, T0 + 3 * PERIOD + 900)
    with pytest.raises(m.ElasticError, match="moved since state-pull"):
        b.push()
    # simultaneous: C passes the state check, A commits first, C's create loses
    c = Builder(m, store, tmp_path / "third")
    c.pull()
    a.pull()
    for w, line in ((a, b'{"a":1}\n'), (c, b'{"c":1}\n')):
        p = w.log_dir / "quarantine.jsonl"
        p.write_bytes(p.read_bytes() + line)
    real = m._create_manifest
    fired = []

    def a_first(store_, **kw):
        if not fired:
            fired.append(1)
            monkeypatch.setattr(m, "_create_manifest", real)
            a.push()
        return real(store_, **kw)

    monkeypatch.setattr(m, "_create_manifest", a_first)
    with pytest.raises(m.ElasticError, match="already exists"):
        c.push()
    assert logs(fresh(m, store, tmp_path / "r")) == logs(a.log_dir)


# ── the pool_d snapshot itself ──────────────────────────────────────────────


def test_pool_d_snapshot_identical_from_old_and_new_restores(tmp_path):
    """End to end: the W6b world's builder runs with its first-seen log
    carried through the OLD store and through a store that starts on the old
    release and is migrated by its second push; pool_d_build over each fresh restore writes identical
    files and both pass verify_snapshot."""
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    from tests.accept.w6b import helpers as w6b

    m = mod()
    b_mod, sel, fs = w6b.mods()
    root = w6b.forge_mirror(tmp_path / "forge")
    s_old, s_new = _store(tmp_path / "b_old"), _store(tmp_path / "b_new")
    # wn starts on the OLD release and is migrated by its second push
    wo, wn = Builder(old, s_old, tmp_path / "wo"), Builder(old, s_new, tmp_path / "wn")
    for w in (wo, wn):
        w.pull()
        log = fs.FirstSeenLog(w.log_dir)
        log.record(root, now_ts=w6b.T0 + 600)
        log.commit(now_ts=w6b.AS1)
        w.push()
    w6b.second_scrape(root)
    wn.impl = m
    for w in (wo, wn):
        w.pull()
        log = fs.FirstSeenLog(w.log_dir)
        log.record(root, now_ts=w6b.AS1 + 600)
        log.commit(now_ts=w6b.AS2)
        w.push()
    r_old = fresh(old, s_old, tmp_path / "ro")
    r_new = fresh(m, s_new, tmp_path / "rn")
    assert _manifest(s_new)["seq"] == 1                  # the migration manifest
    assert logs(r_old) == logs(r_new) == logs(wo.log_dir)
    _s, selection = sel.build_pool_with_selection(
        [w6b.forge_source(root)], tmp_path / "pool", w6b.CTX_A, w6b.LANE_A_CFG,
        fetch=w6b.no_fetch)
    outs = {}
    for tag, d in (("old", r_old), ("new", r_new)):
        out = tmp_path / f"d_{tag}"
        b_mod.build_pool_d(forge_dir=root, selection=selection, first_seen_dir=d,
                           as_of_ts=w6b.AS2, out_dir=out)
        outs[tag] = out
        assert fs.verify_snapshot(w6b.meta(out), d) == []
    assert w6b.tree_sha(outs["old"]) == w6b.tree_sha(outs["new"])
    assert (outs["old"] / "metadata.json").read_bytes() == \
        (outs["new"] / "metadata.json").read_bytes()


def test_manifest_pruning_hint_and_no_list_before_migration(tmp_path, monkeypatch):
    m = mod()
    store = _store(tmp_path / "bucket")

    def no_list(prefix):
        raise AssertionError("LIST before the migration")

    monkeypatch.setattr(store, "list_keys", no_list)
    b = Builder(m, store, tmp_path / "warm")
    assert b.pull()["manifest"] is None                  # no manifest: GETs only
    monkeypatch.setattr(m, "MANIFEST_KEEP", 3)
    p = b.log_dir / "records.jsonl"
    for i in range(8):
        if i:
            b.pull()
        p.write_bytes((p.read_bytes() if p.is_file() else b"")
                      + json.dumps({"i": i}).encode() + b"\n")
        b.push()
    monkeypatch.undo()
    names = sorted(k.rsplit("/", 1)[1] for k in store.list_keys(FS + "manifest/"))
    assert names == ["000000000001.json", "000000000006.json", "000000000007.json",
                     "000000000008.json", "LATEST"]           # 1 is never pruned
    assert fresh(m, store, tmp_path / "c1").joinpath("records.jsonl").read_bytes() \
        == p.read_bytes()                                     # via the LATEST hint
    (store.root / (FS + "manifest/LATEST")).unlink()
    c2 = Builder(m, store, tmp_path / "c2")
    assert c2.pull()["manifest"] == 8                         # via manifest 1 + LIST
    assert (c2.log_dir / "records.jsonl").read_bytes() == p.read_bytes()
