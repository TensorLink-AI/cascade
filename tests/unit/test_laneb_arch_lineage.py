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
    cfg = CFG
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


CFG = b'{"d": 1}'


def _ref(root: Path, w: dict, *, config: bytes | None = None) -> L.Model:
    _write_st(root / "ref" / "weights.safetensors", w)
    if config is not None:                            # the public reference's config.json
        (root / "ref" / "config.json").write_bytes(config)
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
    # rule B: it carries the parent's PRIVATE config.json + model/__init__.py
    assert v.enforce and v.verdict == "refuse"
    assert v.design_match == ["config.json", "model/__init__.py"]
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
    assert not v.flagged and not v.enforce
    # the fine-tune signal (evidence only): a fine-tune of the public reference
    assert v.public_finetune and v.verdict == "shadow_public_finetune"
    assert v.record()["public_finetune"] is True


def test_rule_b_never_refuses_a_near_copy_that_shares_only_public_design(tmp_path):
    """The 2026-12-26 cluster case: near each other by distance, sharing the
    reference's (public) config.json, each with its own code: flagged by
    distance, logged as shadow_private, never refused."""
    ref = _ref(tmp_path, _weights(0), config=CFG)
    p_w = _weights(25)
    parent = _m(tmp_path, "a", p_w, ck="ckA", block=100, code=b"# miner A\n")
    e = _m(tmp_path, "b", _tune(p_w, 26), ck="ckB", block=200, code=b"# miner B\n")
    v = L.check_lineage(e, [parent, e], [ref], {})
    assert v.flagged and not v.enforce and v.design_match == []
    assert v.verdict == "shadow_private" and v.record()["code"] == ""
    # the same near-copy WITH the parent's private code (config still the
    # public one): "all" (the default) logs it, "any" refuses it
    e2 = _m(tmp_path, "c", _tune(p_w, 27), ck="ckC", block=300, code=b"# miner A\n")
    v2 = L.check_lineage(e2, [parent, e2], [ref], {})
    assert v2.flagged and not v2.enforce and v2.verdict == "shadow_private"
    assert v2.design_shared == ["config.json", "model/__init__.py"]
    assert v2.design_match == ["model/__init__.py"]           # the shared private __init__
    assert v2.design_files["model/__init__.py"] == hashlib.sha256(b"# miner A\n").hexdigest()
    v3 = L.check_lineage(e2, [parent, e2], [ref], {}, design_match="any")
    assert v3.enforce and v3.design_match == ["model/__init__.py"]


def test_rule_b_a_design_file_a_public_king_carries_is_public(tmp_path):
    ref = _ref(tmp_path, _weights(0))
    king = _m(tmp_path, "k", _weights(28), ck="ckK", block=50, code=b"# shared\n")
    p_w = _weights(29)
    parent = _m(tmp_path, "a", p_w, ck="ckA", block=100, code=b"# shared\n")
    e = _m(tmp_path, "b", _tune(p_w, 30), ck="ckB", block=200, code=b"# shared\n")
    (tmp_path / e.digest / "config.json").write_bytes(b'{"own": 1}')
    ej = json.loads((tmp_path / e.digest / "entry.json").read_text())
    ej["files"]["config.json"]["sha256"] = hashlib.sha256(b'{"own": 1}').hexdigest()
    (tmp_path / e.digest / "entry.json").write_text(json.dumps(ej))
    v = L.check_lineage(e, [king, parent, e], [ref], {king.digest: 60})
    assert v.flagged and not v.enforce             # the code was public (the king's)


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


# ── a king vacated as a copy is private to its victim (owner 2026-12-27) ────


def _vacate(st: LaneBState, king: L.Model, parent: L.Model, *, crown: int) -> None:
    """``king`` crowned at ``crown``, then vacated by the lineage rule as
    derived from ``parent`` (the dispatcher's ledger record)."""
    w = DomainWin(domain="arch", hotkey=king.hotkey, uid=9, round_id="r1", merge_block=crown,
                  target_lcb=0.2, rebased_pointer=king.digest, king_pointer=REF)
    st.history.append(w)
    Ledger(st).record_lineage_vacate(king.digest, settlement=crown + 900, hotkey=king.hotkey,
                                     coldkey=king.coldkey, uid=9, reveal_ts=king.reveal_ts,
                                     record={"code": L.CODE, "parent": parent.digest})


def _copy_world(root: Path, *, e_ck: str = "ckC", e_code: bytes = b"# its own code\n",
                parent_crown: int | None = None):
    """The 2026-12-27 shape: P = 6c976064 (ckA, private, block 100); V =
    3ef32578 (ckB, block 200) = P's weights fine-tuned (~0.1) with P's
    config.json + model/__init__.py, crowned at 300 and vacated as derived
    from P; E = f94f4ce3 (block 400) = V fine-tuned by ~0.004 with its own
    design files."""
    ref = _ref(root, _weights(0))
    p_w = _weights(130)
    parent = _m(root, "a", p_w, ck="ckA", block=100)
    v_w = _tune(p_w, 131)
    copy = _m(root, "c", v_w, ck="ckB", block=200)
    e = _m(root, "e", _tune(v_w, 132, rel=0.004), ck=e_ck, block=400, code=e_code)
    st = LaneBState()
    _vacate(st, copy, parent, crown=300)
    if parent_crown is not None:
        st.history.append(DomainWin(domain="arch", hotkey=parent.hotkey, uid=5, round_id="r2",
                                    merge_block=parent_crown, rebased_pointer=parent.digest))
    return ref, parent, copy, e, st


def test_a_finetune_of_a_vacated_copy_king_is_derived_from_its_victim(tmp_path):
    """f94f4ce3: d_public 0.0036 from the vacated king 3ef32578 (a copy of
    6c976064) was logged as shadow_public_finetune public=3ef32578. The
    vacated king is not public: E is flagged as derived from 6c976064."""
    ref, parent, copy, e, st = _copy_world(tmp_path)
    pool = [parent, copy, e]
    # the old reading: every past win is public
    old = L.check_lineage(e, pool, [ref], {copy.digest: 300})
    assert old.verdict == "shadow_public_finetune" and old.public == copy.digest
    assert old.public_distance < 0.01
    # the rule: the vacated copy is private to its victim
    kings, vacated = L.kings_from_state(st), L.vacated_from_state(st)
    assert kings == {} and vacated == {copy.digest: parent.digest}
    v = L.check_lineage(e, pool, [ref], kings, vacated=vacated)
    assert v.flagged and v.parent == parent.digest and v.via == copy.digest
    assert v.distance < 0.01 and v.public == REF and v.public_distance > 1.0
    # its own model/__init__.py (only the fixture's config.json is P's): the
    # same rule B as any flag ("all") -> logged, not refused
    assert not v.enforce and v.verdict == "shadow_private"
    assert v.design_match == ["config.json"]
    rec = v.record()
    assert rec["parent"] == parent.digest and rec["via"] == copy.digest
    assert rec["parent_coldkey"] == "ckA" and rec["code"] == ""
    json.dumps(rec)
    # even when a stale index still lists the vacated king as crowned
    v2 = L.check_lineage(e, pool, [ref], {copy.digest: 300}, vacated=vacated)
    assert v2.flagged and v2.parent == parent.digest


def test_a_finetune_of_a_vacated_copy_carrying_the_victims_design_is_refused(tmp_path):
    ref, parent, copy, e, st = _copy_world(tmp_path, e_code=b"def build_model(c, p): pass\n")
    v = L.check_lineage(e, [parent, copy, e], [ref], L.kings_from_state(st),
                        vacated=L.vacated_from_state(st))
    assert v.enforce and v.verdict == "refuse" and v.parent == parent.digest
    assert v.via == copy.digest and v.design_match == ["config.json", "model/__init__.py"]
    assert v.record()["code"] == L.CODE


def test_the_victim_may_build_on_the_copy_and_the_copier_may_not(tmp_path):
    ref, parent, copy, e, st = _copy_world(tmp_path / "victim", e_ck="ckA")
    v = L.check_lineage(e, [parent, copy, e], [ref], L.kings_from_state(st),
                        vacated=L.vacated_from_state(st))
    assert not v.flagged and not [r for r in v.rows if r["role"] == "private"]
    ref, parent, copy, e, st = _copy_world(tmp_path / "copier", e_ck="ckB")
    v = L.check_lineage(e, [parent, copy, e], [ref], L.kings_from_state(st),
                        vacated=L.vacated_from_state(st))
    assert v.flagged and v.parent == parent.digest and v.via == copy.digest


def test_a_vacated_copy_is_public_once_its_victim_is(tmp_path):
    ref, parent, copy, e, st = _copy_world(tmp_path, parent_crown=350)
    kings = L.kings_from_state(st)
    assert kings == {parent.digest: 350}
    v = L.check_lineage(e, [parent, copy, e], [ref], kings, vacated=L.vacated_from_state(st))
    assert not v.flagged and v.public == copy.digest and v.verdict == "shadow_public_finetune"


def test_index_kings_marked_vacated_are_not_public():
    idx = {"kings": [{"digest": "b" * 64, "crown_block": 9},
                     {"digest": "c" * 64, "crown_block": 10, "vacated": L.CODE}]}
    assert L.kings_from_index(idx) == {"b" * 64: 9}


# ── config ──────────────────────────────────────────────────────────────────


def test_lineage_knobs_default_on_and_round_trip_through_the_loader(tmp_path):
    from cascade.laneb_arch.config import lineage_mode_in_force

    c = ArchConfig()
    assert (c.lineage_check, c.lineage_max_rel_l2, c.lineage_ratio) == (True, 0.30, 0.5)
    assert c.lineage_mode == "enforce" and lineage_mode_in_force(c) == "enforce"
    assert c.lineage_entry_timeout_seconds == 300.0
    p = tmp_path / "laneb_arch.toml"
    p.write_text("[lane_b_arch]\nlineage_check = false\nlineage_max_rel_l2 = 0.25\n"
                 "lineage_ratio = 0.4\n")
    got = load_arch_config(p)
    assert (got.lineage_check, got.lineage_max_rel_l2, got.lineage_ratio) == (False, 0.25, 0.4)
    assert lineage_mode_in_force(got) == "off"            # the old switch is an alias for off
    for mode in ("off", "shadow", "enforce"):
        p.write_text(f'[lane_b_arch]\nlineage_mode = "{mode}"\n'
                     "lineage_entry_timeout_seconds = 42.5\n")
        got = load_arch_config(p)
        assert lineage_mode_in_force(got) == mode and got.lineage_entry_timeout_seconds == 42.5
    for bad in ("lineage_max_rel_l2 = 0", "lineage_ratio = 1.5", 'lineage_check = "yes"',
                'lineage_mode = "on"', "lineage_entry_timeout_seconds = 0"):
        p.write_text(f"[lane_b_arch]\n{bad}\n")
        with pytest.raises(ValueError):
            load_arch_config(p)
    assert config_problems(ArchConfig()) == []
    assert "stage=lineage" in event_line("lineage", "fail", "k", code=L.CODE)
    assert "status=shadow" in event_line("lineage", "shadow", "k", verdict="shadow_private")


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
    for cfg in (ArchConfig(live_windows=60, max_attempts=2, lineage_check=False),
                ArchConfig(live_windows=60, max_attempts=2, lineage_mode="off")):
        v, d, _ran = _dispatcher(tmp_path, arch, [_queue(parent), _queue(e)], cfg=cfg)
        calls = []
        orig, L.check_lineage = L.check_lineage, lambda *a, _c=calls, **k: _c.append(a)
        try:
            assert d.lineage_refuse(d.prepare(900, None)) == []
            assert d.lineage_shadow(d.prepare(900, None)) is None
        finally:
            L.check_lineage = orig
        assert not calls                                # off: no work at all
        assert v.state.arch_jobs == {}
        assert d.candidates(d.prepare(900, None))       # still a candidate
        assert not (tmp_path / "work" / L.SHADOW_LOG).exists()


def _two(tmp_path, *, code_e=b"def build_model(c, p): pass\n"):
    from cascade.laneb_arch.service import ArchEntry

    _ref(tmp_path, _weights(0))
    entries_dir = tmp_path / "work" / "entries"
    p_w = _weights(95)
    parent = _m(entries_dir, "a", p_w, ck="ckA", block=100)
    e = _m(entries_dir, "b", _tune(p_w, 96), ck="ckB", block=200, code=code_e)
    arch = [ArchEntry(hotkey=e.hotkey, coldkey=e.coldkey, uid=7, reveal_ts=1,
                      entry_dir=e.dir, entry_digest=e.digest)]
    return parent, e, arch


def _shadow_lines(tmp_path) -> list[dict]:
    p = tmp_path / "work" / L.SHADOW_LOG
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def test_shadow_mode_judges_normally_and_logs_on_its_own_thread(tmp_path, caplog):
    parent, e, arch = _two(tmp_path)
    v, d, _ran = _dispatcher(tmp_path, arch, [_queue(parent), _queue(e)],
                             cfg=ArchConfig(live_windows=60, max_attempts=2,
                                            lineage_mode="shadow"))
    planned = []
    d.candidates = lambda p_: planned.append([x.entry_digest for x in p_.entries]) or []
    caplog.set_level("INFO", logger="cascade.laneb_arch")
    assert d.run_boundary(900) == []
    d._lineage_thread.join(30)
    assert planned == [[e.digest]]                      # planned as normal
    assert v.state.arch_jobs == {}                      # never refused
    rows = _shadow_lines(tmp_path)
    assert [(r["digest"], r["verdict"], r["mode"]) for r in rows] == \
        [(e.digest, "shadow_refuse", "shadow")]
    assert rows[0]["parent"] == parent.digest and rows[0]["public"] == REF
    assert rows[0]["parent_d"] <= 0.3 and rows[0]["public_d"] > 1.0
    assert rows[0]["coldkey"] == "ckB" and rows[0]["public_finetune"] is False
    assert any("stage=lineage status=shadow" in m for m in caplog.messages)
    # checked once: the next boundary starts no second pass
    assert d.lineage_shadow(d.prepare(1800, None)) is None


def test_enforce_logs_a_distance_only_flag_as_shadow_and_judges_it(tmp_path):
    parent, e, arch = _two(tmp_path, code_e=b"# its own code\n")
    (tmp_path / "ref" / "config.json").write_bytes(CFG)     # the shared config is public
    v, d, _ran = _dispatcher(tmp_path, arch, [_queue(parent), _queue(e)])
    assert d.lineage_refuse(d.prepare(900, None)) == []
    assert v.state.arch_jobs == {}
    assert [r["verdict"] for r in _shadow_lines(tmp_path)] == ["shadow_private"]
    assert d.candidates(d.prepare(900, None))


def test_a_verdict_that_leaned_on_a_since_vacated_king_is_checked_again(tmp_path):
    """The live f94f4ce3 line (shadow_public_finetune public=3ef32578) was
    final; once 3ef32578 is vacated as a copy it is not, and the entry is
    re-checked against its victim."""
    from cascade.laneb_arch.service import ArchEntry

    entries_dir = tmp_path / "work" / "entries"
    _ref_, parent, copy, e, st = _copy_world(entries_dir)
    _ref(tmp_path, _weights(0))
    arch = [ArchEntry(hotkey=e.hotkey, coldkey=e.coldkey, uid=7, reveal_ts=1,
                      entry_dir=e.dir, entry_digest=e.digest)]
    v, d, _ran = _dispatcher(tmp_path, arch, [_queue(parent), _queue(copy), _queue(e)])
    v.state = st
    log = tmp_path / "work" / L.SHADOW_LOG
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(json.dumps({"digest": e.digest, "verdict": "shadow_public_finetune",
                               "public": copy.digest, "unchecked": 0}) + "\n")
    assert e.digest not in d._lineage_logged()
    assert d.lineage_refuse(d.prepare(900, None)) == []      # own design: logged, judged
    rows = _shadow_lines(tmp_path)
    assert rows[-1]["verdict"] == "shadow_private" and rows[-1]["parent"] == parent.digest
    assert rows[-1]["via"] == copy.digest and rows[-1]["public"] == REF
    assert e.digest in d._lineage_logged()                   # final now
    # the live line: written AFTER the vacate (9812700 > 9809100) by the old
    # rule (no ``via``) -> re-checked; a line of this rule after the vacate is
    # final whatever its public (the copy is public once its victim is)
    line = {"digest": e.digest, "verdict": "shadow_public_finetune", "public": copy.digest,
            "boundary": 10 ** 6, "unchecked": 0}
    log.write_text(json.dumps(line) + "\n")
    assert e.digest not in d._lineage_logged()
    log.write_text(json.dumps({**line, "via": ""}) + "\n")
    assert e.digest in d._lineage_logged()


def test_a_lineage_timeout_is_logged_and_the_entry_judged(tmp_path):
    parent, e, arch = _two(tmp_path)
    v, d, _ran = _dispatcher(tmp_path, arch, [_queue(parent), _queue(e)],
                             cfg=ArchConfig(live_windows=60, max_attempts=2,
                                            lineage_entry_timeout_seconds=1e-9))
    assert d.lineage_refuse(d.prepare(900, None)) == []
    assert v.state.arch_jobs == {}
    assert [r["verdict"] for r in _shadow_lines(tmp_path)] == ["timeout"]
    assert d.candidates(d.prepare(900, None))           # judged as normal


# ── the sitting king, retrospectively (rule B) + the victim's reopen ────────


def _terms():
    from cascade.laneb_arch.config import ConsensusTerms

    return ConsensusTerms(gain_margin=0.03, alpha=0.05, tau_domain=0.01, tau_public=0.01,
                          min_target_windows=20, min_target_clusters=4, bootstrap_B=100)


def _king_world(tmp_path, *, cfg, parent_public=False):
    """P (ckA, block 100, private) -> king K (ckB, block 200): K is P's
    weights fine-tuned with P's config.json + model/__init__.py. K was
    crowned at 300; P lost to K (folded at 1200); loser X (ckC) lost to K
    too."""
    from cascade.laneb_arch.jobs import Ledger, job_key

    _ref(tmp_path, _weights(0))
    entries_dir = tmp_path / "work" / "entries"
    p_w = _weights(110)
    parent = _m(entries_dir, "a", p_w, ck="ckA", block=100)
    king = _m(entries_dir, "c", _tune(p_w, 111), ck="ckB", block=200)
    loser = _m(entries_dir, "e", _weights(112), ck="ckC", block=250, code=b"# X\n")
    v, d, _ran = _dispatcher(tmp_path, [], [_queue(parent), _queue(king), _queue(loser)],
                             cfg=cfg)
    st = v.state
    if parent_public:                                   # P was crowned (public) before K's reveal
        st.history.append(DomainWin(domain="arch", hotkey=parent.hotkey, uid=5, round_id="r0",
                                    merge_block=150, rebased_pointer=parent.digest))
    st.wins["arch"] = DomainWin(domain="arch", hotkey=king.hotkey, uid=9, round_id="r1",
                                merge_block=300, target_lcb=0.2, rebased_pointer=king.digest,
                                king_pointer=REF)
    st.history.append(st.wins["arch"])
    led = Ledger(st)
    for m in (parent, loser):
        k = job_key(1100, m.digest, king.digest)
        led.ensure(k, hotkey=m.hotkey, coldkey=m.coldkey, uid=7, reveal_ts=m.reveal_ts,
                   king_kind="arch")
        st.arch_jobs[k].update(status="folded", folded_at=1200,
                               row={"domain": "arch", "stage": "verdict", "passed": False,
                                    "target_lcb": 0.01})
    p = d.prepare(1500, None)
    p.extra.update(kind="arch", bar_digest=king.digest)
    return v, d, p, parent, king, loser


def _intake_shell(digests):
    import threading

    from cascade.laneb_arch.intake import CLOSED, ArchIntake

    it = ArchIntake.__new__(ArchIntake)
    it._entries = {dg: {"state": CLOSED, "closed_reason": "judged", "hotkey": "h",
                        "reveal_ts": 1} for dg in digests}
    it._lock = threading.RLock()
    it._commit = lambda before: None
    return it


def test_enforce_vacates_a_rule_b_king_and_reopens_only_its_victim(tmp_path):
    from cascade.laneb_arch import crown
    from cascade.laneb_arch.intake import CLOSED, REVEALED
    from cascade.laneb_arch.jobs import Ledger, lineage_key

    v, d, p, parent, king, loser = _king_world(
        tmp_path, cfg=ArchConfig(live_windows=60, max_attempts=2, lineage_vacate_king=True))
    st = v.state
    assert crown.sitting_bar(st, "", reference_digest=REF) == (king.digest, "arch")
    assert d.lineage_king(p) is True                    # recorded, not yet folded
    rec = st.arch_jobs[lineage_key(king.digest)]
    assert rec["vacate"] and rec["status"] == "refused" and rec["lineage"]["parent"] == \
        parent.digest
    # a pending vacate already makes the reference the bar for new jobs
    assert crown.sitting_bar(st, "", reference_digest=REF) == (REF, "reference")
    assert d.lineage_king(p) is False                   # idempotent
    rows = crown.fold(st, boundary=1500, round_id="r9", lane_d_king_digest="", terms=_terms(),
                      reference_digest=REF)
    assert rows == [{"domain": "arch", "stage": "stale", "passed": False,
                     "hotkey": king.hotkey, "track": "arch", "vacated": "derived_from_private",
                     "king_digest": king.digest}]
    assert "arch" not in st.wins                        # the slot burns until the next crown
    assert crown.sitting_bar(st, "", reference_digest=REF) == (REF, "reference")
    led = Ledger(st)
    pj = [j for j in st.arch_jobs.values() if j["entry_digest"] == parent.digest]
    xj = [j for j in st.arch_jobs.values() if j["entry_digest"] == loser.digest]
    assert [j.get("voided") for j in pj] == [crown.VOIDED]
    assert [j.get("voided") for j in xj] == [None]      # only the victim is reopened
    assert not led.entry_done(parent.digest, REF) and not led.entry_done(parent.digest,
                                                                         king.digest)
    it = _intake_shell([parent.digest, loser.digest, king.digest])
    it.sync_from_ledger(st.arch_jobs, crowned=[king.digest])
    assert it._entries[parent.digest]["state"] == REVEALED
    assert it._entries[loser.digest]["state"] == CLOSED
    assert it._entries[king.digest]["state"] == CLOSED
    # the reopened victim is planned against the reference as any open entry
    from cascade.laneb_arch.service import ArchEntry

    p2 = d.prepare(2400, None)
    p2.entries = [ArchEntry(hotkey=parent.hotkey, coldkey=parent.coldkey, uid=5, reveal_ts=1,
                            entry_dir=parent.dir, entry_digest=parent.digest)]
    p2.extra.update(kind="reference", bar_digest=REF)
    got = d.candidates(p2)
    assert [(j["entry_digest"], j["king_digest"]) for j in got] == [(parent.digest, REF)]
    # a later loss against the reference closes it again
    from cascade.laneb_arch.jobs import job_key

    k = job_key(2400, parent.digest, REF)
    led.ensure(k, hotkey=parent.hotkey, coldkey="ckA", uid=5, reveal_ts=1, king_kind="reference")
    st.arch_jobs[k].update(status="folded", folded_at=3300,
                           row={"domain": "arch", "stage": "verdict", "passed": False})
    it.sync_from_ledger(st.arch_jobs, crowned=[king.digest])
    assert it._entries[parent.digest]["state"] == CLOSED


def test_the_victim_is_judged_first_and_alone(tmp_path):
    """Owner 2026-12-26: after the vacate, only the victim is planned until
    it has a conclusive verdict; other open entries wait (bounded hold)."""
    from cascade.laneb_arch import crown
    from cascade.laneb_arch.jobs import Ledger, job_key
    from cascade.laneb_arch.service import ArchEntry

    v, d, p, parent, king, loser = _king_world(
        tmp_path, cfg=ArchConfig(live_windows=60, max_attempts=2, lineage_vacate_king=True))
    st = v.state
    assert d.lineage_king(p) is True
    crown.fold(st, boundary=1500, round_id="r9", lane_d_king_digest="", terms=_terms(),
               reference_digest=REF)
    led = Ledger(st)
    assert led.pending_victims(2400, hold_blocks=2700) == {parent.digest}
    assert led.pending_victims(2400, hold_blocks=0) == set()           # knob off: no hold
    assert led.pending_victims(1500 + 2701, hold_blocks=2700) == set()  # bounded
    p2 = d.prepare(2400, None)
    p2.entries = [ArchEntry(hotkey=e.hotkey, coldkey=e.coldkey, uid=5, reveal_ts=1,
                            entry_dir=e.dir, entry_digest=e.digest) for e in (loser, parent)]
    p2.extra.update(kind="reference", bar_digest=REF)
    got = d.candidates(p2)
    assert [j["entry_digest"] for j in got] == [parent.digest]           # alone
    # an inconclusive (floors) verdict keeps the hold; a conclusive one lifts it
    k = job_key(2400, parent.digest, REF)
    led.ensure(k, hotkey=parent.hotkey, coldkey="ckA", uid=5, reveal_ts=1, king_kind="reference")
    st.arch_jobs[k].update(status="folded", folded_at=3300,
                           row={"domain": "arch", "stage": "verdict", "passed": False,
                                "inconclusive": "floors"})
    assert Ledger(st).pending_victims(3300, hold_blocks=2700) == {parent.digest}
    st.arch_jobs[k].update(row={"domain": "arch", "stage": "verdict", "passed": False})
    assert Ledger(st).pending_victims(3300, hold_blocks=2700) == set()
    got = d.candidates(p2)
    assert loser.digest in [j["entry_digest"] for j in got]             # the queue resumes


def test_the_vacate_knob_off_only_logs_would_vacate(tmp_path):
    from cascade.laneb_arch import crown
    from cascade.laneb_arch.intake import CLOSED
    from cascade.laneb_arch.jobs import lineage_key

    for cfg in (ArchConfig(live_windows=60, max_attempts=2),                      # knob off
                ArchConfig(live_windows=60, max_attempts=2, lineage_mode="shadow",
                           lineage_vacate_king=True)):                            # shadow
        root = tmp_path / cfg.lineage_mode
        v, d, p, parent, king, _loser = _king_world(root, cfg=cfg)
        assert d.lineage_king(p) is False
        assert lineage_key(king.digest) not in v.state.arch_jobs
        assert [r["verdict"] for r in _shadow_lines(root)] == ["would_vacate"]
        assert crown.fold(v.state, boundary=1500, round_id="r9", lane_d_king_digest="",
                          terms=_terms(), reference_digest=REF) == []
        assert v.state.wins["arch"].rebased_pointer == king.digest
        assert not any(j.get("voided") for j in v.state.arch_jobs.values())
        it = _intake_shell([parent.digest])
        it.sync_from_ledger(v.state.arch_jobs, crowned=[king.digest])
        assert it._entries[parent.digest]["state"] == CLOSED


def test_a_king_whose_parent_was_public_at_its_reveal_is_not_vacated(tmp_path):
    from cascade.laneb_arch.jobs import lineage_key

    v, d, p, _parent, king, _loser = _king_world(
        tmp_path, cfg=ArchConfig(live_windows=60, max_attempts=2, lineage_vacate_king=True),
        parent_public=True)
    assert d.lineage_king(p) is False
    assert lineage_key(king.digest) not in v.state.arch_jobs
    assert [r["verdict"] for r in _shadow_lines(tmp_path)] == ["king_clear"]


def test_vacate_knob_round_trips_through_the_loader(tmp_path):
    c = ArchConfig()
    assert c.lineage_vacate_king is False and c.lineage_design_match == "all"
    p = tmp_path / "laneb_arch.toml"
    p.write_text('[lane_b_arch]\nlineage_vacate_king = true\nlineage_design_match = "any"\n')
    got = load_arch_config(p)
    assert got.lineage_vacate_king is True and got.lineage_design_match == "any"
    for bad in ('lineage_vacate_king = "yes"', 'lineage_design_match = "some"'):
        p.write_text(f"[lane_b_arch]\n{bad}\n")
        with pytest.raises(ValueError):
            load_arch_config(p)
