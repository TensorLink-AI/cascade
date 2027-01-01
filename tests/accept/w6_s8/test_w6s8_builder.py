"""W6-S8 (plan §1.7, amended 2026-11-29): the builder's long history, without
pandas. Contract: README.md "Builder".

Which series a snapshot holds is decided on the newest 16384 history points
plus the target, exactly as a 16384 build decides it; a kept series is then
extended backwards while the stored history still satisfies the missing-data
rule. The end-to-end build (a forge mirror through ``build_pool_d``) is
``tests/unit/test_pool_d_long_history.py``.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from . import helpers as hp


def _cfg(**kw):
    return hp.build().PoolDBuildConfig(**kw)


def _raw(n: int, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return 10.0 + np.cumsum(rng.normal(0, 0.1, n))


def test_constants():
    b = hp.build()
    assert b.HISTORY_LENGTH == 131072
    assert b.MEMBERSHIP_HISTORY == 16384
    assert _cfg().history_length == 131072
    assert b.READINESS_SCHEMA == "laned_readiness/1"
    from cascade.eval.lane_d_scorer import READINESS_SCHEMA
    assert b.READINESS_SCHEMA == READINESS_SCHEMA


# ── membership: the keep / refuse rule reads the newest 16384 + 64 only ──────


@pytest.mark.parametrize("n", [400, 5000, 16384 + 64, 40_000])
def test_membership_cut_is_the_16384_builds(n):
    b = hp.build()
    raw = _raw(n)
    raw[n // 3] = np.nan
    new, old = b._cut(raw, _cfg()), b._cut(raw, _cfg(history_length=16384))
    assert not isinstance(new, str)
    assert new[0].shape == (min(n - 64, 16384),)
    assert new[0].tobytes() == old[0].tobytes() and new[1].tobytes() == old[1].tobytes()


def test_old_gaps_never_refuse_a_series_the_16384_build_keeps():
    b = hp.build()
    raw = _raw(60_000)
    raw[:40_000] = np.nan               # everything before the newest 20,000 is missing
    assert not isinstance(b._cut(raw, _cfg()), str)
    raw = _raw(60_000)
    raw[-3000:-64] = np.nan             # 18% of the newest 16384 is missing: kept by both
    assert not isinstance(b._cut(raw, _cfg()), str)
    raw[-3500:-64] = np.nan             # 21%: refused by both, whatever lies before
    assert b._cut(raw, _cfg()) == b._cut(raw, _cfg(history_length=16384)) == "too_much_missing"


def test_refusals_match_the_16384_build():
    b = hp.build()
    flat = np.full(40_000, 5.0)
    flat[:20_000] = _raw(20_000)        # the newest 16384 are constant
    short = _raw(200)
    gap = _raw(40_000)
    gap[-3] = np.nan
    for raw, want in ((flat, "degenerate"), (short, "too_short"), (gap, "target_gap")):
        assert b._cut(raw, _cfg()) == b._cut(raw, _cfg(history_length=16384)) == want


# ── the extension ───────────────────────────────────────────────────────


def _split(raw: np.ndarray):
    """``(older, kept)``: the raw points before the membership cut, and the
    cut's raw history."""
    body = raw[:-64]
    return body[:-16384], body[-16384:]


def test_extension_takes_every_older_point_up_to_the_room():
    b = hp.build()
    older, kept = _split(_raw(50_000))
    ext = b._extend_back(older, kept, 131072 - 16384, _cfg())
    assert ext.dtype == np.float32
    assert ext.tobytes() == older.astype(np.float32).tobytes()
    capped = b._extend_back(older, kept, 1000, _cfg())
    assert capped.tobytes() == older[-1000:].astype(np.float32).tobytes()


def test_extension_is_empty_without_room_or_older_points():
    b = hp.build()
    older, kept = _split(_raw(50_000))
    for room in (0, -5):
        assert b._extend_back(older, kept, room, _cfg()).size == 0
    assert b._extend_back(older[:0], kept, 1000, _cfg()).size == 0
    assert b._extend_back(np.full(500, np.nan), kept, 1000, _cfg()).size == 0


def test_a_gappy_old_stretch_shortens_the_extension():
    """A dead stretch the stored history could not absorb ends the extension
    at the last real point after it; nothing older is stored."""
    b = hp.build()
    raw = _raw(60_000)
    older, kept = _split(raw)
    dead = slice(older.size - 30_000, older.size - 10_000)      # 20,000 missing points
    older = older.copy()
    older[dead] = np.nan
    ext = b._extend_back(older, kept, 131072 - 16384, _cfg())
    assert ext.size == 10_000                                   # the clean stretch after it
    assert ext.tobytes() == older[-10_000:].astype(np.float32).tobytes()


def test_small_gaps_are_interpolated_between_real_neighbours():
    b = hp.build()
    older, kept = _split(_raw(40_000))
    older = older.copy()
    older[1000:1010] = np.nan
    older[0] = np.nan                   # the oldest point is missing: the extension starts later
    ext = b._extend_back(older, kept, 131072 - 16384, _cfg())
    assert ext.size == older.size - 1 and np.isfinite(ext).all()
    want = np.interp(np.arange(1000, 1010), [999, 1010], [older[999], older[1010]])
    assert np.allclose(ext[999:1009], want.astype(np.float32))
    assert ext[0] == np.float32(older[1])


def test_stored_history_never_exceeds_the_missing_fraction():
    b = hp.build()
    rng = np.random.default_rng(8)
    for trial in range(20):
        raw = _raw(30_000 + 1000 * trial, seed=trial)
        older, kept = _split(raw)
        older, kept = older.copy(), kept.copy()
        older[rng.random(older.size) < 0.05 * trial] = np.nan
        kept[rng.random(kept.size) < 0.15] = np.nan
        ext = b._extend_back(older, kept, 131072 - 16384, _cfg())
        if not ext.size:
            continue
        src = older[-ext.size:]
        assert np.isfinite(src[0]) and np.isfinite(ext).all()
        missing = (~np.isfinite(src)).sum() + (~np.isfinite(kept)).sum()
        assert missing / (ext.size + kept.size) <= 0.2
        real = np.isfinite(src)
        assert ext[real].tobytes() == src[real].astype(np.float32).tobytes()


# ── readiness: counted on the pool ───────────────────────────────────


def _meta(tmp_path, members):
    d = hp.write_pool(tmp_path / "p", members, history_length=hp.LONG)
    return json.loads((d / "metadata.json").read_text())


def _members():
    out = [hp.series(f"long-{i}", hp.LONG + hp.SLACK, source=f"src{i % 3}") for i in range(4)]
    out += [hp.series("mid-0", 40_000, source="src0"),
            hp.series("edge-0", 32_768 + hp.SLACK - 1, source="src9"),
            hp.series("short-0", 16_384, source="src9")]
    return out


def test_long_history_counts_per_context(tmp_path):
    b = hp.build()
    got = b.long_history_counts(_meta(tmp_path, _members()), (131072, 4096, 32768, 16384, 32768))
    assert got == [
        {"context": 4096, "series": 7, "sources": 4},
        # short-0 stores 16384 but its earliest band cut sees 16384 - 672
        {"context": 16384, "series": 6, "sources": 4},
        # edge-0 is one point short at its earliest cut
        {"context": 32768, "series": 5, "sources": 3},
        {"context": 131072, "series": 4, "sources": 3},
    ]


def test_counts_are_what_the_loader_gives(tmp_path):
    """A counted series really receives that many points on every window."""
    b = hp.build()
    d = hp.write_pool(tmp_path / "p", _members(), history_length=hp.LONG)
    pool = hp.load(d)
    meta = json.loads((d / "metadata.json").read_text())
    for rung in b.long_history_counts(meta, hp.CONTEXTS):
        n = sum(1 for s in meta["series"]
                if min(w["history"].shape[-1] for w in hp.by_band(pool, s["series_id"]).values())
                >= rung["context"])
        assert n == rung["series"], rung


def test_readiness_document_is_what_the_arming_gate_reads(tmp_path):
    b = hp.build()
    from cascade.eval.lane_d_scorer import armed_record

    members = [hp.series(f"s{i}", 32_768 + hp.SLACK, source=f"src{i % 25}") for i in range(30)]
    meta = json.loads((hp.write_pool(tmp_path / "p", members, history_length=hp.LONG)
                       / "metadata.json").read_text())
    doc = b.readiness_doc(meta, hp.CONTEXTS)
    assert set(doc) == {"schema", "rungs"} and doc["schema"] == "laned_readiness/1"
    assert [set(r) for r in doc["rungs"]] == [{"context", "series", "sources"}] * 6
    raw = (json.dumps(doc, indent=2, sort_keys=True) + "\n").encode()
    rec = armed_record(hp.CONTEXTS, readiness=raw, t7=None, min_long_series=30)
    got = {v["context"]: (v["series"], v["sources"]) for v in rec["evidence"]["variants"]}
    assert got == {4096: (30, 25), 8192: (30, 25), 16384: (30, 25), 32768: (30, 25),
                   65536: (0, 0), 131072: (0, 0)}
    assert rec["evidence"]["readiness_sha256"] == hashlib.sha256(raw).hexdigest()
    assert rec["armed_contexts"] == []          # no T7 document: nothing arms on counts alone


def test_snapshot_sha256_is_the_whole_file_formula(tmp_path):
    b = hp.build()
    d = hp.write_pool(tmp_path / "p", _members(), history_length=hp.LONG)
    assert b.snapshot_sha256(d) == hp.snapshot_sha(d) == hp.load(d)["sha256"]
