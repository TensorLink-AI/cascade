"""Lane B lineage rule (owner 2026-12-26): an entry built from ANOTHER
miner's PRIVATE entry is refused before any rental. Torch-free: tiny
synthetic safetensors written with numpy."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cascade.laneb_arch import dispatch as D
from cascade.laneb_arch import lineage as L
from cascade.laneb_arch.config import ArchConfig, Timing, config_problems, load_arch_config
from cascade.laneb_arch.events import event_line
from cascade.laneb_arch.jobs import Ledger, job_key
from cascade.shared.lane_b import DomainWin, LaneBState

SHAPES = {"blocks.0.w": (64, 48), "blocks.1.w": (48, 64), "blocks.1.route_bias": (8,),
          "head.b": (16,)}
REF = "f" * 64


def _write_st(path: Path, tensors: dict, dtype: str = "F32") -> None:
    header, blobs, off = {}, [], 0
    for name in sorted(tensors):
        a = np.asarray(tensors[name], dtype=np.float32)
        if dtype == "BF16":
            raw = (a.view(np.uint32) >> 16).astype("<u2").tobytes()
        else:
            raw = a.astype("<f4").tobytes()
        header[name] = {"dtype": dtype, "shape": list(a.shape),
                        "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    h = json.dumps(header).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def _weights(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    return {k: rng.standard_normal(s).astype(np.float32) for k, s in SHAPES.items()}


def _tune(w: dict, seed: int, rel: float = 0.1) -> dict:
    """``w`` moved by about ``rel`` relative L2 (a fine-tune), route_bias
    kept bit-identical (what the 2026-12-26 king kept)."""
    rng = np.random.default_rng(seed)
    out = {}
    for k, a in w.items():
        out[k] = a.copy() if "route_bias" in k else \
            (a + rel * rng.standard_normal(a.shape).astype(np.float32)).astype(np.float32)
    return out


def _entry(root: Path, digest: str, w: dict, *, code: bytes = b"def build_model(c, p): pass\n",
           dtype: str = "F32") -> Path:
    d = root / digest
    _write_st(d / "weights.safetensors", w, dtype)
    cfg = b'{"d": 1}'
    (d / "config.json").write_bytes(cfg)
    (d / "model").mkdir(parents=True, exist_ok=True)
    (d / "model" / "__init__.py").write_bytes(code)
    files = {"config.json": {"sha256": hashlib.sha256(cfg).hexdigest(), "bytes": len(cfg)},
             "model/__init__.py": {"sha256": hashlib.sha256(code).hexdigest(),
                                   "bytes": len(code)}}
    (d / "entry.json").write_text(json.dumps({"format": "laneb-arch/1", "files": files}))
    return d


def _m(root: Path, ch: str, w: dict | None, *, ck: str, block: int, **kw) -> L.Model:
    d = ch * 64
    if w is not None:
        _entry(root, d, w, **kw)
    return L.Model(digest=d, dir=root / d, hotkey="hk" + ch, coldkey=ck, reveal_ts=block * 12,
                   reveal_block=block)


def _ref(root: Path, w: dict) -> L.Model:
    _write_st(root / "ref" / "weights.safetensors", w)
    return L.Model(digest=REF, dir=root / "ref", role="reference", label="ref")


@pytest.fixture
def world(tmp_path):
    ref_w = _weights(0)
    return SimpleNamespace(root=tmp_path, ref_w=ref_w, ref=_ref(tmp_path, ref_w))


def test_distance_is_relative_to_the_compared_model(tmp_path):
    a, b = _weights(1), _weights(2)
    _write_st(tmp_path / "a.st", a)
    _write_st(tmp_path / "b.st", b)
    rec = L.compare(tmp_path / "a.st", tmp_path / "b.st")
    num = sum(float(((a[k].astype(np.float64) - b[k]) ** 2).sum()) for k in a)
    den = sum(float((b[k].astype(np.float64) ** 2).sum()) for k in b)
    assert rec["distance"] == pytest.approx((num / den) ** 0.5, rel=1e-9)
    assert rec["coverage"] == 1.0 and rec["common_tensors"] == len(SHAPES)
    same = L.compare(tmp_path / "a.st", tmp_path / "a.st")
    assert same["distance"] == 0.0 and same["identical_tensors"] == len(SHAPES)


def test_the_early_exit_never_changes_a_close_pair_and_bounds_a_far_one(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "CHUNK_ELEMS", 64)          # many chunks per tensor
    p = _weights(3)
    _write_st(tmp_path / "p.st", p)
    _write_st(tmp_path / "e.st", _tune(p, 4))
    _write_st(tmp_path / "x.st", _weights(5))
    nsq = L.norm_sq(tmp_path / "p.st")
    exact = L.compare(tmp_path / "e.st", tmp_path / "p.st")
    fast = L.compare(tmp_path / "e.st", tmp_path / "p.st", stop_above=0.3, b_norm_sq=nsq)
    assert fast["distance"] == exact["distance"] and not fast["far"]
    far = L.compare(tmp_path / "x.st", tmp_path / "p.st", stop_above=0.3, b_norm_sq=nsq)
    assert far["far"] and far["distance"] is None
    assert L.compare(tmp_path / "x.st", tmp_path / "p.st")["distance"] > 0.3


def test_bf16_weights_are_read(tmp_path):
    w = _weights(6)
    _write_st(tmp_path / "a.st", w, "BF16")
    _write_st(tmp_path / "b.st", w, "F32")
    rec = L.compare(tmp_path / "a.st", tmp_path / "b.st")
    assert 0.0 < rec["distance"] < 0.01                # bf16 rounding only


def test_derived_from_a_private_entry_is_flagged(world):
    p_w = _weights(10)                                  # trained from scratch, far from ref
    parent = _m(world.root, "a", p_w, ck="ckA", block=100)
    e = _m(world.root, "b", _tune(p_w, 11), ck="ckB", block=200)
    v = L.check_lineage(e, [parent, e], [world.ref], {})
    assert v.flagged and v.parent == parent.digest
    assert v.distance == pytest.approx(L.compare(e.weights, parent.weights)["distance"])
    assert v.distance <= 0.3 and v.public == REF and v.public_distance > 1.0
    rec = v.record()
    assert rec["code"] == L.CODE and rec["parent_coldkey"] == "ckA"
    ev = rec["evidence"]
    assert ev["config_same"] and ev["code_same"] and ev["identical_tensors"] == 1
    assert ev["identical_values"] >= SHAPES["blocks.1.route_bias"][0]
    json.dumps(rec)                                     # ledger-serialisable


def test_two_fine_tunes_of_the_public_reference_are_not_flagged(world):
    first = _m(world.root, "a", _tune(world.ref_w, 20), ck="ckA", block=100)
    second = _m(world.root, "b", _tune(world.ref_w, 21), ck="ckB", block=200)
    v = L.check_lineage(second, [first, second], [world.ref], {})
    assert v.distance is not None and v.distance <= 0.3          # close to each other ...
    assert v.public == REF and v.public_distance < v.distance     # ... and to the reference
    assert not v.flagged


def test_the_same_coldkey_may_build_on_its_own_entry(world):
    p_w = _weights(30)
    parent = _m(world.root, "a", p_w, ck="ckA", block=100)
    e = _m(world.root, "b", _tune(p_w, 31), ck="ckA", block=200)
    v = L.check_lineage(e, [parent, e], [world.ref], {})
    assert not v.flagged and not [r for r in v.rows if r["role"] == "private"]


def test_a_parent_revealed_later_is_not_a_parent(world):
    p_w = _weights(40)
    later = _m(world.root, "a", p_w, ck="ckA", block=300)
    e = _m(world.root, "b", _tune(p_w, 41), ck="ckB", block=200)
    assert not L.check_lineage(e, [later, e], [world.ref], {}).flagged
    # ... while the later one IS flagged against the earlier e (it is e's
    # near-copy, of another coldkey, never public)
    assert L.check_lineage(later, [later, e], [world.ref], {}).flagged


def test_an_already_public_parent_is_not_flagged(world):
    p_w = _weights(50)
    king = _m(world.root, "a", p_w, ck="ckA", block=100)
    e = _m(world.root, "b", _tune(p_w, 51), ck="ckB", block=200)
    # crowned at block 150, before e's reveal: public, so a fine-tune of it is fair
    v = L.check_lineage(e, [king, e], [world.ref], {king.digest: 150}, exact=True)
    assert not v.flagged and v.public == king.digest
    assert not [r for r in v.rows if r["role"] == "private"]
    # crowned at 250, after e's reveal: it was still private when e was revealed
    assert L.check_lineage(e, [king, e], [world.ref], {king.digest: 250}).flagged


def test_no_shared_tensors_and_missing_parents_never_flag(world):
    e = _m(world.root, "b", _weights(60), ck="ckB", block=200)
    other = L.Model(digest="a" * 64, dir=world.root / "nope", hotkey="hka", coldkey="ckA",
                    reveal_block=100, reveal_ts=1200)
    v = L.check_lineage(e, [other, e], [world.ref], {})
    assert not v.flagged and v.unchecked == [other.digest]
    renamed = {k + ".x": a for k, a in _tune(_weights(61), 62).items()}
    p = _m(world.root, "c", renamed, ck="ckC", block=100)
    assert not L.check_lineage(e, [p, e], [world.ref], {}).flagged


def test_the_pair_cache_reuses_results_across_runs(world, monkeypatch):
    p_w = _weights(70)
    parent = _m(world.root, "a", p_w, ck="ckA", block=100)
    e = _m(world.root, "b", _tune(p_w, 71), ck="ckB", block=200)
    path = world.root / "cache.json"
    c1 = L.PairCache(path)
    assert L.check_lineage(e, [parent, e], [world.ref], {}, cache=c1).flagged
    c1.save()
    calls = []
    monkeypatch.setattr(L, "compare", lambda *a, **k: calls.append(a) or {})
    assert L.check_lineage(e, [parent, e], [world.ref], {}, cache=L.PairCache(path)).flagged
    assert not calls


def test_kings_from_state_and_index():
    st = LaneBState()
    w = DomainWin(domain="arch", rebased_pointer="a" * 64, king_pointer="", uid=1,
                  hotkey="hk", round_id="r", target_lcb=0.1, merge_block=500, selection={})
    st.history.append(w)
    st.wins["arch"] = w
    assert L.kings_from_state(st) == {"a" * 64: 500}
    assert L.kings_from_index({"kings": [{"digest": "b" * 64, "crown_block": 9}]}) == \
        {"b" * 64: 9}


# ── config ──────────────────────────────────────────────────────────────────


def test_lineage_knobs_default_on_and_round_trip_through_the_loader(tmp_path):
    c = ArchConfig()
    assert (c.lineage_check, c.lineage_max_rel_l2, c.lineage_ratio) == (True, 0.30, 0.5)
    p = tmp_path / "laneb_arch.toml"
    p.write_text("[lane_b_arch]\nlineage_check = false\nlineage_max_rel_l2 = 0.25\n"
                 "lineage_ratio = 0.4\n")
    got = load_arch_config(p)
    assert (got.lineage_check, got.lineage_max_rel_l2, got.lineage_ratio) == (False, 0.25, 0.4)
    for bad in ("lineage_max_rel_l2 = 0", "lineage_ratio = 1.5", 'lineage_check = "yes"'):
        p.write_text(f"[lane_b_arch]\n{bad}\n")
        with pytest.raises(ValueError):
            load_arch_config(p)
    assert config_problems(ArchConfig()) == []
    assert "stage=lineage" in event_line("lineage", "fail", "k", code=L.CODE)


# ── the dispatcher: refused before any rental ───────────────────────────────


class _Validator:
    def __init__(self, tmp_path):
        self.state = LaneBState()
        self.cfg = SimpleNamespace(validator=SimpleNamespace(
            state_db_path=str(tmp_path / "validator_state.db")))

    def _lane_b(self):
        return self.state

    def _persist_lane_b(self):
        json.loads(self.state.to_json())


class _NoRent:
    def rent(self, **kw):
        raise AssertionError("a refused entry must never rent a pod")

    def terminate(self, pod_id):
        raise AssertionError("nothing to terminate")


class _NoHost:
    def __init__(self):
        self.requests = []

    def windows(self, req):
        self.requests.append(req)
        raise AssertionError("a refused entry must never reach the eval host")


def _dispatcher(tmp_path, entries, queue, *, cfg=None):
    from cascade.laneb_arch.intake import QUEUE_FILENAME

    work = tmp_path / "work"
    intake = tmp_path / "intake"
    intake.mkdir(parents=True, exist_ok=True)
    (intake / QUEUE_FILENAME).write_text(json.dumps({"entries": queue}))
    key = tmp_path / "id.pub"
    key.write_text("ssh-ed25519 AAAA test")
    dcfg = D.DispatchConfig(eval_hosts=tmp_path / "h.toml", eval_host_name="",
                            eval_cache_dir="/c", eval_pool_root="/p",
                            pool_pins=tmp_path / "pins.json", public_indexes={},
                            work_dir=work, intake_state_dir=intake, ssh_pubkey_path=key)
    v = _Validator(tmp_path)
    rt = SimpleNamespace(cfg=cfg or ArchConfig(live_windows=60, max_attempts=2),
                         state_dir=tmp_path)
    ran = []
    d = D.Dispatcher(v, rt, dcfg, chain_factory=lambda: None, provider=_NoRent(),
                     host=_NoHost(), run_job=lambda ctx, k: ran.append(k) or "judged")
    bar = SimpleNamespace(lane_d_digest="", lane_d_reveal_ts=0, arch_reveal_ts=0,
                          lane_d_dir=tmp_path / "ref", arch_dir=None, reference_digest=REF,
                          reference_label="ref")
    p = D.Prepared(boundary=900, boundary_ts=10 ** 9, block_hash="0xab",
                   pin={"snapshot": "pool_d-1", "sha256": "e" * 64}, lane_d_cfg=None,
                   entries=entries, bar=bar, terms=None, timing=Timing(1.0, 24.0, 0.1, "t"),
                   lane_d_params=1, param_cap=2,
                   extra={"kind": "reference", "bar_digest": REF, "max_channels": 4})
    d.prepare = lambda boundary, chain: p
    return v, d, ran


def _queue(m: L.Model) -> dict:
    return {"digest": m.digest, "hotkey": m.hotkey, "coldkey_at_ready": m.coldkey,
            "reveal_ts": m.reveal_ts, "reveal_block": m.reveal_block, "state": "revealed"}


def test_the_refusal_path_never_rents_a_pod(tmp_path):
    from cascade.laneb_arch.service import ArchEntry

    _ref(tmp_path, _weights(0))
    entries_dir = tmp_path / "work" / "entries"
    p_w = _weights(80)
    parent = _m(entries_dir, "a", p_w, ck="ckA", block=100)
    e = _m(entries_dir, "b", _tune(p_w, 81), ck="ckB", block=200)
    arch = [ArchEntry(hotkey=e.hotkey, coldkey=e.coldkey, uid=7, reveal_ts=1,
                      entry_dir=e.dir, entry_digest=e.digest)]
    v, d, ran = _dispatcher(tmp_path, arch, [_queue(parent), _queue(e)])
    assert d.run_boundary(900) == []
    assert not ran and not d.host.requests
    key = job_key(900, e.digest, REF)
    job = v.state.arch_jobs[key]
    assert job["status"] == "refused" and job["error"] == L.CODE
    assert job["lineage"]["parent"] == parent.digest
    assert job["lineage"]["distance"] <= 0.3 and job["lineage"]["public_distance"] > 1.0
    assert not job.get("row")                          # no verdict: nothing to fold or pay
    led = Ledger(v.state)
    assert led.entry_done(e.digest, REF) and led.to_fold(10 ** 9) == []
    assert (tmp_path / "work" / L.CACHE_FILE).is_file()
    # the next boundary never re-plans it
    assert d.run_boundary(1800) == [] and not ran


def test_the_intake_closes_a_lineage_refusal():
    from cascade.laneb_arch.intake import CLOSED, REVEALED, ArchIntake

    d = "b" * 64
    intake = ArchIntake.__new__(ArchIntake)
    intake._entries = {d: {"state": REVEALED, "hotkey": "hkb", "reveal_ts": 1}}
    intake._lock = __import__("threading").Lock()
    intake._commit = lambda before: None
    jobs = {job_key(900, d, REF): {"entry_digest": d, "status": "refused", "error": L.CODE}}
    assert intake.sync_from_ledger(jobs) == [d]
    assert intake._entries[d]["state"] == CLOSED and intake._entries[d]["closed_reason"] == \
        "refused"


def test_lineage_off_plans_the_entry_as_before(tmp_path):
    from cascade.laneb_arch.service import ArchEntry

    _ref(tmp_path, _weights(0))
    entries_dir = tmp_path / "work" / "entries"
    p_w = _weights(90)
    parent = _m(entries_dir, "a", p_w, ck="ckA", block=100)
    e = _m(entries_dir, "b", _tune(p_w, 91), ck="ckB", block=200)
    arch = [ArchEntry(hotkey=e.hotkey, coldkey=e.coldkey, uid=7, reveal_ts=1,
                      entry_dir=e.dir, entry_digest=e.digest)]
    v, d, _ran = _dispatcher(tmp_path, arch, [_queue(parent), _queue(e)],
                             cfg=ArchConfig(live_windows=60, max_attempts=2,
                                            lineage_check=False))
    assert d.lineage_refuse(d.prepare(900, None)) == []
    assert v.state.arch_jobs == {}
    assert d.candidates(d.prepare(900, None))           # still a candidate
