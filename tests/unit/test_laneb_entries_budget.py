"""The lane B ``entries/`` cache budget (incident 2027-01-01/02).

rel0101d's external screen (enforce) fetched EVERY revealed entry into
``laneb_arch_work/entries`` each boundary and the LRU sweep kept every open
one: 6 -> 20 GiB over ``ENTRIES_BUDGET_BYTES``, the box at 10 GB free.

Covered: every writer stages through ``stage_entry`` (LRU sweep, then the
budget, then the box disk floor); many entries never pass the budget; a stage
that does not fit is DEFERRED (held, uncharged, never screened clear, retried
next boundary); ``_arch_entries`` fetches nothing (a restart never re-stages
everything); the LRU marker never breaks ``check_entry``. Torch-free."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from cascade.lane_d.storage import FilesystemStorage
from cascade.laneb_arch import dispatch as D
from cascade.laneb_arch import pod_scores as PS
from cascade.laneb_arch.artifact import canonical, check_entry
from cascade.laneb_arch.config import ArchConfig
from cascade.laneb_arch.intake import QUEUE_FILENAME, entry_prefix
from cascade.laneb_arch.jobs import Ledger, job_key
from cascade.laneb_arch.service import ArchEntry

from .test_laneb_arch_dispatch import FakeValidator, _dcfg
from .test_laneb_arch_external_screen import (  # noqa: F401 — `world` is a fixture
    REF,
    X,
    _arch,
    _cfg,
    _dispatcher,
    _side_copy,
    world,
)
from .test_laneb_arch_external_screen import _entry as _screen_entry
from .test_laneb_arch_service import _entry as _real_entry

HK = "5" + "F" * 47
MB = 1 << 20


def _put(st: FilesystemStorage, nbytes: int, seed: int) -> str:
    """One vault entry of ``nbytes`` weights; returns its digest."""
    body = bytes([seed % 251]) * nbytes
    m = {"files": {"weights.safetensors": {"sha256": hashlib.sha256(body).hexdigest(),
                                           "bytes": len(body)}}, "seed": seed}
    digest = hashlib.sha256(canonical(m)).hexdigest()
    pre = entry_prefix(HK, digest)
    st.put(pre + "entry.json", canonical(m))
    st.put(pre + "weights.safetensors", body)
    return digest


def _put_dir(st: FilesystemStorage, root: Path) -> str:
    """Upload a real entry dir (entry.json + its files) to the vault."""
    m = json.loads((root / "entry.json").read_text())
    digest = hashlib.sha256(canonical(m)).hexdigest()
    pre = entry_prefix(HK, digest)
    st.put(pre + "entry.json", canonical(m))
    for rel in m["files"]:
        st.put(pre + rel, (root / rel).read_bytes())
    return digest


def _cache_bytes(root: Path) -> int:
    return sum(f.stat().st_size for d in root.iterdir() if d.is_dir()
               and not d.name.startswith(".") and ".part" not in d.name
               for f in d.rglob("*") if f.is_file())


@pytest.fixture
def disp(tmp_path, monkeypatch):
    v = FakeValidator(tmp_path)
    rt = SimpleNamespace(cfg=ArchConfig(), state_dir=tmp_path)
    vault = FilesystemStorage(tmp_path / "vault")
    d = D.Dispatcher(v, rt, _dcfg(tmp_path), chain_factory=lambda: None, vault=vault,
                     arch_vault=vault, provider=SimpleNamespace(), host=SimpleNamespace(),
                     run_job=lambda ctx, k: "judged")
    monkeypatch.setattr(D, "ENTRIES_BUDGET_BYTES", int(3.5 * MB))
    monkeypatch.setattr(PS.DiskReservation, "_free", lambda self: 100 * 2 ** 30)
    return v, d, vault, tmp_path / "work" / "entries"


def test_many_entries_never_pass_the_budget(disp):
    _v, d, vault, root = disp
    digests = [_put(vault, MB, i) for i in range(12)]
    for dg in digests:                         # a screen / lineage read: kept only while used
        path = d._stage(HK, dg, root / dg, keep=False)
        assert (path / "weights.safetensors").is_file()
        assert _cache_bytes(root) <= D.ENTRIES_BUDGET_BYTES
    assert not d._stage_deferred
    # least recently used first: the newest three are what is left
    assert sorted(p.name for p in root.iterdir() if not p.name.startswith(".")) \
        == sorted(digests[-3:])


def test_protected_entries_fill_the_budget_then_a_stage_is_deferred_and_retried(disp):
    v, d, vault, root = disp
    digests = [_put(vault, MB, i) for i in range(5)]
    for dg in digests[:3]:
        d._stage(HK, dg, root / dg)            # candidates: needed for the whole boundary
    with pytest.raises(D.EntryDeferred) as e:
        d._stage(HK, digests[3], root / digests[3])
    assert "budget" in e.value.why and digests[3] in d._stage_deferred
    assert not (root / digests[3]).exists() and _cache_bytes(root) <= D.ENTRIES_BUDGET_BYTES
    assert v.state.arch_jobs == {}             # nothing in the ledger: never charged
    d._stage_reset()                           # the next boundary: retried, fits (LRU)
    assert (d._stage(HK, digests[3], root / digests[3]) / "weights.safetensors").is_file()
    assert _cache_bytes(root) <= D.ENTRIES_BUDGET_BYTES


def test_the_kings_are_never_swept(disp, monkeypatch):
    _v, d, vault, root = disp
    king, *rest = [_put(vault, MB, i) for i in range(6)]
    d._stage(HK, king, root / king, keep=False)
    monkeypatch.setattr(D, "_king_digests", lambda *a: {king})
    for dg in rest:
        d._stage(HK, dg, root / dg, keep=False)
    assert (root / king / "weights.safetensors").is_file()
    d._disk_hygiene()
    assert (root / king).is_dir() and _cache_bytes(root) <= D.ENTRIES_BUDGET_BYTES


def test_the_box_disk_floor_defers_a_stage(disp, monkeypatch):
    _v, d, vault, root = disp
    dg = _put(vault, MB, 1)
    monkeypatch.setattr(PS.DiskReservation, "_free", lambda self: 2 * 2 ** 30)  # < margin
    with pytest.raises(D.EntryDeferred) as e:
        d._stage(HK, dg, root / dg)
    assert "disk" in e.value.why and not (root / dg).exists()
    # a reservation of another pull in flight counts too
    monkeypatch.setattr(PS.DiskReservation, "_free", lambda self: 10 * 2 ** 30)
    other = PS.DiskReservation(root, "pull", 4 * 2 ** 30)   # 10 - 4 < 1 MB + 6 GiB
    try:
        with pytest.raises(D.EntryDeferred):
            d._stage(HK, dg, root / dg)
    finally:
        other.release()
    assert (d._stage(HK, dg, root / dg) / "weights.safetensors").is_file()


def test_a_deferred_candidate_gets_no_job_and_is_planned_next_boundary(disp):
    v, d, vault, root = disp
    a, b = _put(vault, 2 * MB, 1), _put(vault, 2 * MB, 2)
    ents = [ArchEntry(hotkey=HK, coldkey="ck", uid=i, reveal_ts=1, entry_dir=root / dg,
                      entry_digest=dg) for i, dg in enumerate((a, b))]
    p = SimpleNamespace(boundary=900, entries=ents)
    jobs = [{"key": job_key(900, dg, REF), "entry_digest": dg} for dg in (a, b)]
    got, p2 = _stage(d, p, jobs)
    assert [j["entry_digest"] for j in got] == [a]
    assert [e.entry_digest for e in p2.entries] == [a] and b in d._stage_held
    assert Ledger(v.state).get(job_key(900, b, REF)) is None      # no job: uncharged
    # next boundary: a was judged (no longer a candidate), b now fits
    d._stage_reset()
    got, p3 = _stage(d, SimpleNamespace(boundary=1800, entries=ents[1:]),
                     [{"key": job_key(1800, b, REF), "entry_digest": b}])
    assert [j["entry_digest"] for j in got] == [b] and not d._stage_held


def _stage(d, p, jobs):
    """``_stage_candidates`` on a plain namespace (dataclasses.replace needs a
    Prepared; only ``boundary`` + ``entries`` are read)."""
    orig = D.dc_replace
    D.dc_replace = lambda obj, **kw: SimpleNamespace(**{**vars(obj), **kw})
    try:
        return d._stage_candidates(p, jobs)
    finally:
        D.dc_replace = orig


def test_a_restart_never_restages_every_revealed_entry(disp, tmp_path):
    v, d, vault, root = disp
    digests = [_put(vault, MB, i) for i in range(20)]
    (tmp_path / "intake").mkdir(exist_ok=True)
    (tmp_path / "intake" / QUEUE_FILENAME).write_text(json.dumps({"entries": [
        {"digest": dg, "hotkey": HK, "state": "revealed", "reveal_ts": 1} for dg in digests]}))
    chain = SimpleNamespace(_metagraph=lambda: SimpleNamespace(
        neurons=[SimpleNamespace(hotkey=HK, uid=3)]))
    for _restart in range(2):                  # a fresh dispatcher = a validator restart
        d2 = D.Dispatcher(v, d.rt, d.cfg, chain_factory=lambda: chain, vault=vault,
                          arch_vault=vault, provider=SimpleNamespace(),
                          host=SimpleNamespace(), run_job=lambda ctx, k: "judged")
        got = d2._arch_entries(chain)
        assert [e.entry_digest for e in got] == digests
        assert not root.exists() or _cache_bytes(root) == 0        # nothing fetched
    # what a boundary then needs is staged within the budget, one at a time
    for e in got:
        d2._stage(e.hotkey, e.entry_digest, e.entry_dir, keep=False)
        assert _cache_bytes(root) <= D.ENTRIES_BUDGET_BYTES


def test_check_entry_passes_with_the_lru_marker_after_a_stage(disp, tmp_path):
    _v, d, vault, root = disp
    src = _real_entry(tmp_path / "src" / "e")
    dg = _put_dir(vault, src)
    path = d._stage(HK, dg, root / dg)
    D._touch_used(path)                         # the LRU marker: beside, never inside
    assert (root / D.USED_DIR / dg).is_file() and not (path / D.ENTRY_USED).exists()
    art = check_entry(path, ArchConfig(), param_cap=10 ** 6, contexts=(4096,))
    assert art.entry_digest == dg
    d._stage_reset()
    assert d._stage(HK, dg, root / dg) == path  # cached: no second download
    check_entry(path, ArchConfig(), param_cap=10 ** 6, contexts=(4096,))


def test_a_refused_entry_is_never_downloaded_again(disp):
    from cascade.laneb_arch.intake import REFUSED_SUFFIX, IntakeError

    _v, d, vault, root = disp
    dg = _put(vault, MB, 9)
    root.mkdir(parents=True)
    (root / (dg + REFUSED_SUFFIX)).write_text(json.dumps({"code": "decrypt_failed"}))
    with pytest.raises(IntakeError):
        d._stage(HK, dg, root / dg)
    assert not (root / dg).exists()


def test_a_screen_stage_that_does_not_fit_is_held_never_clear(tmp_path, world, monkeypatch):  # noqa: F811
    """The screen never fails open: a deferred entry is not screened, not
    judged, not refused, not logged; the next boundary screens it."""
    import shutil

    bad = _screen_entry(world.root, "bad", _side_copy(world.ext, 0.1))
    cached = tmp_path / "work" / "entries" / ("b" * 64)   # where the cache would hold it
    shutil.copytree(bad, cached)
    v, d, ran = _dispatcher(tmp_path, world, [_arch(cached, "b")],
                            _cfg(external_screen="enforce"))

    def fits(vault, hotkey, digest, dest, **k):
        return Path(dest)

    def full(*a, **k):
        raise D.EntryDeferred("b" * 64, "entries cache 6.00 GiB + 0.30 GiB > budget 6.0 GiB")

    monkeypatch.setattr(D, "stage_entry", full)
    assert d.run_boundary(900) == [] and not ran and not d.host.requests
    key = job_key(900, "b" * 64, REF)
    assert key not in v.state.arch_jobs                    # held: no job, nothing charged
    assert not (tmp_path / "work" / X.SHADOW_LOG).exists()  # never logged as screened
    monkeypatch.setattr(D, "stage_entry", fits)
    assert d.run_boundary(1800) == [] and not ran
    job = v.state.arch_jobs[key]                 # (the fixture's Prepared is boundary 900)
    assert job["status"] == "refused" and job["error"] == X.CODE   # screened once it fits


def test_the_budget_knob_is_unchanged_and_the_default_sweep_uses_it(tmp_path, monkeypatch):
    assert D.ENTRIES_BUDGET_BYTES == 6 * 2 ** 30
    root = tmp_path / "entries"
    for i in range(3):
        (root / (f"{i}" * 64)).mkdir(parents=True)
        (root / (f"{i}" * 64) / "w").write_bytes(b"\0" * 1000)
    monkeypatch.setattr(D, "ENTRIES_BUDGET_BYTES", 2500)
    assert D.entries_make_room(root, 0, set()) <= 2500
    assert D.entries_make_room(root, 1000, {"1" * 64, "2" * 64}) == 2000   # protected stay
