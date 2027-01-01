"""W6-S8: the validator box syncs every snapshot (pin sync: fetch the two
tars, join, re-hash), so the join and the snapshot hash must not hold a long
``hist.npz`` in memory. Contract: README.md "Box memory".

Peak traced memory of the join and of the snapshot hash stays flat as
``hist.npz`` grows from 2.4 MB to 8 MB; reading the same tar whole (the eval
host's ``read_hist``, the pre-W6-S8 join) grows with it, which shows the
measurement sees the bytes.
"""

from __future__ import annotations

import io
import tarfile
import tracemalloc

import pytest

from tests.accept.w6c import helpers as c

SIZES = (600_000, 2_000_000)          # float32 history points: 2.4 MB and 8 MB


def _split(tmp_path, n: int):
    mod = c.split_mod()
    series = (("tsforge__meter~meter.c0", "meter", n),
              ("tsforge__grid__region_r1~grid.c0", "grid", 300))
    pool = c.write_pool_d(tmp_path / f"pool{n}", series=series)
    return mod, pool, mod.split_pool_d(pool, tmp_path / f"tars{n}")


def _peak(fn) -> int:
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        base = tracemalloc.get_traced_memory()[0]
        fn()
        return tracemalloc.get_traced_memory()[1] - base
    finally:
        tracemalloc.stop()


def test_join_and_hash_memory_stay_flat_as_hist_grows(tmp_path):
    from cascade.pool.pool_d_build import snapshot_sha256

    worlds = {n: _split(tmp_path, n) for n in SIZES}
    mod, _pool, res = worlds[SIZES[0]]
    mod.join_split(res.hist_tar, res.tgt_tar, tmp_path / "warm")      # imports, unmeasured
    mod.read_hist(res.hist_tar)
    join, whole, sha = {}, {}, {}
    for n, (_m, pool, res) in worlds.items():
        dest = tmp_path / f"joined{n}"
        join[n] = _peak(lambda r=res, d=dest: mod.join_split(r.hist_tar, r.tgt_tar, d))
        assert snapshot_sha256(dest) == res.snapshot_sha256 == c.snapshot_sha(pool)
        assert (dest / "hist.npz").read_bytes() == (pool / "hist.npz").read_bytes()
        assert not (dest / "hist.npz.part").exists()
        sha[n] = _peak(lambda d=dest: snapshot_sha256(d))
        whole[n] = _peak(lambda r=res: mod.read_hist(r.hist_tar))
    lo, hi = SIZES
    grew = 4 * (hi - lo)                                               # the extra hist bytes
    assert whole[hi] - whole[lo] > grew // 2, f"whole-file read peaks {whole} do not grow"
    for name, peak in (("join", join), ("snapshot_sha256", sha)):
        assert peak[hi] - peak[lo] < 256 * 1024, f"{name} peaks {peak} grow with hist.npz"
        assert peak[hi] < 4 * 1024 * 1024, f"{name} peak {peak[hi]} holds the file"


def _retar(path, members: dict):
    with tarfile.open(path, "w", format=tarfile.USTAR_FORMAT) as tf:
        for name in sorted(members):
            info = tarfile.TarInfo(name)
            info.size = len(members[name])
            tf.addfile(info, io.BytesIO(members[name]))
    return path


def _members(path) -> dict:
    with tarfile.open(path) as tf:
        return {m.name: tf.extractfile(m).read() for m in tf.getmembers()}


def test_a_refused_join_leaves_nothing_behind(tmp_path):
    mod, _pool, res = _split(tmp_path, 5000)
    tgt = _members(res.tgt_tar)
    bad_tgt = _retar(tmp_path / "bad.tgt.tar",
                     {**tgt, "tgt.npz": tgt["tgt.npz"][:-8] + b"\x00" * 8})
    hist = _members(res.hist_tar)
    flipped = bytearray(hist["hist.npz"])
    flipped[-1] ^= 1
    bad_hist = _retar(tmp_path / "bad.hist.tar", {**hist, "hist.npz": bytes(flipped)})
    for i, (h, t) in enumerate(((res.hist_tar, bad_tgt), (bad_hist, res.tgt_tar))):
        dest = tmp_path / f"fresh{i}"
        with pytest.raises(mod.SplitError) as err:
            mod.join_split(h, t, dest)
        assert err.value.code == "digest_mismatch"
        assert not dest.exists()
        kept = tmp_path / f"kept{i}"
        kept.mkdir()
        (kept / "note").write_text("x")
        with pytest.raises(mod.SplitError):
            mod.join_split(h, t, kept)
        assert sorted(p.name for p in kept.iterdir()) == ["note"]
    good = mod.join_split(res.hist_tar, res.tgt_tar, tmp_path / "good")
    assert sorted(p.name for p in good.iterdir()) == ["hist.npz", "metadata.json", "tgt.npz"]
