"""Incident 2027-01-01 (#1163's entries-cache LRU marker): the box touched
``.laneb_last_used`` INSIDE every cached entry dir, so ``check_entry``
refused 15 revealed lane B entries ``files_mismatch`` at settlement 9845100
(a final verdict, counted as the entry's own fault).

Covered: the markers live beside the entry dirs; a legacy in-dir marker never
refuses an entry (check_entry, CheckCache, run_job's entry + arch-king
checks, the retro king copy); the wrong refusals are reopened in code as OURS
(abandoned: uncharged, no entry fault, the intake reopens the entry)."""

from __future__ import annotations

import json
import types

import pytest

from cascade.laneb_arch import dispatch as D
from cascade.laneb_arch.artifact import (
    BOX_MARKERS,
    ArtifactRefused,
    CheckCache,
    check_entry,
)
from cascade.laneb_arch.config import ArchConfig
from cascade.laneb_arch.jobs import (
    MARKER_REFUSALS_FROM,
    MARKER_REOPEN,
    Ledger,
    job_key,
    marker_only_mismatch,
)
from cascade.laneb_arch.service import _faulted, recent_fault_hotkeys, run_job
from cascade.shared.lane_b import LaneBState

from .test_laneb_arch_intake import _revealed
from .test_laneb_arch_service import _ctx, _entry

KING = "9" * 64


def _check(root):
    return check_entry(root, ArchConfig(), param_cap=10 ** 6, contexts=(4096,))


# ── the marker never makes an entry fail ──


@pytest.mark.parametrize("name", sorted(BOX_MARKERS))
def test_a_legacy_in_dir_marker_passes_check_entry(tmp_path, name):
    root = _entry(tmp_path / "e")
    want = _check(root)
    (root / name).touch()                               # what rel0101a/b left behind
    assert _check(root) == want
    assert CheckCache().check(root, ArchConfig(), param_cap=10 ** 6, contexts=(4096,)) == want


def test_any_other_unlisted_file_still_refuses(tmp_path):
    root = _entry(tmp_path / "e")
    (root / ".laneb_last_used").touch()
    (root / "extra.py").write_text("x = 1\n")
    with pytest.raises(ArtifactRefused) as e:
        _check(root)
    assert e.value.code == "files_mismatch" and "extra.py" in e.value.detail
    (root / "extra.py").unlink()
    (root / "model" / ".laneb_last_used").touch()        # only the TOP level is the box's
    with pytest.raises(ArtifactRefused):
        _check(root)


def test_touch_used_writes_a_sidecar_never_into_the_entry_dir(tmp_path):
    ent = tmp_path / "entries"
    root = _entry(ent / ("a" * 64))
    (root / D.ENTRY_USED).touch()                       # legacy marker: removed on sight
    D._touch_used(root)
    assert not (root / D.ENTRY_USED).exists()
    assert (ent / D.USED_DIR / root.name).is_file()
    assert D._last_used(root) == (ent / D.USED_DIR / root.name).stat().st_mtime
    _check(root)                                        # nothing inside the dir changed


def test_run_job_entry_and_arch_king_dirs_with_the_marker_are_judged(tmp_path):
    """The 01:03 UTC path: every revealed entry AND the king dir were
    touched before run_job's check_entry (entry + arch-king bar)."""
    ctx, key, _prov = _ctx(tmp_path, king_kind="arch")
    for d in (ctx.extra["entry_dir"], ctx.bar.arch_dir):
        (d / ".laneb_last_used").touch()                # legacy, as on the box now
    assert run_job(ctx, key) == "judged"


def test_run_job_after_touch_used_is_judged(tmp_path):
    ctx, key, _prov = _ctx(tmp_path, king_kind="arch")
    for d in (ctx.extra["entry_dir"], ctx.bar.arch_dir):
        D._touch_used(d)
    assert run_job(ctx, key) == "judged"


def test_a_real_refusal_keeps_its_detail(tmp_path):
    ctx, key, _prov = _ctx(tmp_path)
    (ctx.extra["entry_dir"] / "stray.bin").write_bytes(b"x")
    assert run_job(ctx, key) == "refused"
    job = Ledger(ctx.state).get(key)
    assert job["error"] == "files_mismatch" and "stray.bin" in job["detail"]
    assert not marker_only_mismatch(job["detail"])
    assert Ledger(ctx.state).reopen_marker_refusals() == []     # a real refusal stays


def test_retro_king_copy_intact_mark_moves_beside_the_dir(tmp_path):
    root = tmp_path / "retro_entries"
    k = _entry(root / ("b" * 64))
    (k / D.LEGACY_INTACT).write_text("1")
    D._drop_unverified_entries(root)
    assert not (k / D.LEGACY_INTACT).exists() and (root / D.INTACT_DIR / k.name).is_file()
    _check(k)
    D._drop_unverified_entries(root)                     # the sidecar dir is never a king
    assert (root / D.INTACT_DIR).is_dir() and k.is_dir()


def test_the_entries_cache_lru_skips_its_sidecar_dir(tmp_path, monkeypatch):
    ent = tmp_path / "entries"
    a, b = _entry(ent / ("a" * 64)), _entry(ent / ("b" * 64))
    D._touch_used(a)
    D._touch_used(b)
    seen = []
    monkeypatch.setattr(D, "_last_used", lambda d: seen.append(d.name) or 0.0)
    fake = types.SimpleNamespace(cfg=types.SimpleNamespace(work_dir=tmp_path,
                                                           intake_state_dir=tmp_path / "no"),
                                 _retro_bg_alive=lambda: True,
                                 access=types.SimpleNamespace(
                                     lock=__import__("threading").Lock(),
                                     state=lambda: LaneBState()),
                                 rt=types.SimpleNamespace(cfg=types.SimpleNamespace(
                                     bar_fault_strikes=3)),
                                 _reference_digest=lambda: "")
    D.Dispatcher._disk_hygiene(fake)
    assert sorted(seen) == sorted([a.name, b.name])     # never ".used"


# ── remediation: the wrong refusals are reopened as ours ──


def _refused(led, settlement, entry, hk, *, detail=None, error="files_mismatch", **extra):
    key = job_key(settlement, entry, KING)
    j = led.ensure(key, hotkey=hk, uid=3, reveal_ts=100, king_kind="arch")
    j.update(status="refused", error=error, **extra)
    if detail is not None:
        j["detail"] = detail
    return key


def test_marker_refusals_are_reopened_uncharged_and_unfaulted():
    st = LaneBState()
    led = Ledger(st)
    hit = _refused(led, MARKER_REFUSALS_FROM, "1" * 64, "hkA")                 # no detail
    hit2 = _refused(led, MARKER_REFUSALS_FROM + 900, "2" * 64, "hkB",
                    detail="unlisted ['.laneb_last_used'] missing []")
    old = _refused(led, MARKER_REFUSALS_FROM - 900, "3" * 64, "hkC")           # before rel0101a
    real = _refused(led, MARKER_REFUSALS_FROM + 900, "4" * 64, "hkD",
                    detail="unlisted ['.laneb_last_used', 'x.py'] missing []")
    other = _refused(led, MARKER_REFUSALS_FROM, "5" * 64, "hkE", error="missing_file")
    lin = _refused(led, MARKER_REFUSALS_FROM, "6" * 64, "hkF", lineage={"parent": "p"})
    later = job_key(MARKER_REFUSALS_FROM + 1800, "7" * 64, KING)
    led.ensure(later, hotkey="hkG", uid=9, reveal_ts=100, king_kind="arch")
    before = recent_fault_hotkeys(led, MARKER_REFUSALS_FROM + 1800)
    assert {"hkA", "hkB"} <= before

    assert led.reopen_marker_refusals() == sorted([hit, hit2])
    for k in (hit, hit2):
        j = led.get(k)
        assert j["status"] == "abandoned" and j["reopened"] == MARKER_REOPEN
        assert j["refused_error"] == "files_mismatch" and j["error"].startswith("infra:")
        assert not _faulted(j)                                  # uncharged, no entry fault
        assert not led.entry_done(j["entry_digest"], KING)      # a fresh job next boundary
    after = recent_fault_hotkeys(led, MARKER_REFUSALS_FROM + 1800)
    assert "hkA" not in after and "hkB" not in after and "hkD" in after
    for k in (old, real, other, lin):
        assert led.get(k)["status"] == "refused"
    assert led.reopen_marker_refusals() == []                  # one-time: idempotent
    # the state round-trips (what the restart loads)
    again = LaneBState.from_json(st.to_json())
    assert again.arch_jobs[hit]["status"] == "abandoned"


def test_the_dispatcher_reopens_at_startup_persists_and_logs(caplog):
    st = LaneBState()
    key = _refused(Ledger(st), MARKER_REFUSALS_FROM, "1" * 64, "hkA")
    saved = []
    fake = types.SimpleNamespace(v=types.SimpleNamespace(_persist_lane_b=lambda: saved.append(1)))
    with caplog.at_level("WARNING"):
        assert D.Dispatcher.reopen_marker_refusals(fake, st) == [key]
    assert saved == [1] and key in caplog.text
    assert D.Dispatcher.reopen_marker_refusals(fake, st) == [] and saved == [1]


def test_the_intake_reopens_an_entry_closed_by_a_marker_refusal(tmp_path):
    it, d = _revealed(tmp_path)
    jobs = {"a": {"entry_digest": d, "king_digest": KING, "status": "refused",
                  "error": "files_mismatch", "settlement": MARKER_REFUSALS_FROM, "row": None}}
    assert it.sync_from_ledger(jobs) == [d]                     # what happened at 01:03
    assert it.revealed_entries(tmp_path / "cache") == []
    st = LaneBState(arch_jobs=json.loads(json.dumps(jobs)))
    Ledger(st).reopen_marker_refusals()
    assert it.sync_from_ledger(st.arch_jobs) == []
    assert len(it.revealed_entries(tmp_path / "cache")) == 1    # open again
    # re-judged and refused for real: closed again, never reopened
    st.arch_jobs["b"] = {"entry_digest": d, "king_digest": KING, "status": "refused",
                         "error": "files_mismatch", "detail": "unlisted ['x.py'] missing []",
                         "settlement": MARKER_REFUSALS_FROM + 900, "row": None}
    assert it.sync_from_ledger(st.arch_jobs) == [d]
    assert it.sync_from_ledger(st.arch_jobs) == []
    assert it.revealed_entries(tmp_path / "cache") == []


def test_marker_only_mismatch_parses_check_entry_details():
    assert marker_only_mismatch("unlisted ['.laneb_last_used'] missing []")
    assert marker_only_mismatch("unlisted ['.laneb_intact', '.laneb_last_used'] missing []")
    assert not marker_only_mismatch("unlisted [] missing ['weights.safetensors']")
    assert not marker_only_mismatch("unlisted ['.laneb_last_used'] missing ['config.json']")
    assert not marker_only_mismatch("config.json: sha256/size differ from entry.json")
    assert not marker_only_mismatch("")
