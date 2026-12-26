"""Lane B arch, owner decision 2026-12-21: a pinned trained reference
checkpoint (``[lane_b_arch.reference]``, the Cascade MoE Base - 69.02M)
replaces the lane D king as lane B's geometry base, parameter-cap base, wall
reference and vacant-slot bar, with NO re-check against the lane D king.
Without the table every path is the lane D king rule, unchanged (box side,
torch-free, no network)."""

from __future__ import annotations

import hashlib
import io
import json
import struct
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cascade.lane_d.entry_config import MOE_KEYS
from cascade.lane_d.storage import FilesystemStorage
from cascade.laneb_arch import SLOT
from cascade.laneb_arch import dispatch as D
from cascade.laneb_arch.config import (
    REFERENCE_KEYS,
    ArchConfig,
    ConsensusTerms,
    load_arch_config,
    reference_digest,
    reference_files,
    reference_problems,
)
from cascade.laneb_arch.crown import fold, sitting_bar, vacate_reason
from cascade.laneb_arch.jobs import Ledger, defence_key, job_key
from cascade.laneb_arch.pod_job import ref_pin_problem
from cascade.laneb_arch.runtime import ArchRuntime
from cascade.laneb_arch.service import ArchEntry, Bar, plan_jobs, run_job
from cascade.shared.lane_b import DomainWin, LaneBState
from tests.unit.test_laneb_arch_service import CFG, KD, _ctx, _data

REPO = Path(__file__).resolve().parents[2]
TERMS = ConsensusTerms(gain_margin=0.03, alpha=0.05, tau_domain=0.01, tau_public=0.01,
                       min_target_windows=20, min_target_clusters=4, bootstrap_B=300)
KA = "a" * 64                                    # the sitting arch king's entry digest
LABEL = "Cascade MoE Base - 69.02M"


def _config_bytes(context: int = 4096) -> bytes:
    moe = {k: 1 for k in MOE_KEYS}
    moe.update(context_length=context, d_model=256, num_layers=10, moe_blocks=[1, 2, 3])
    return json.dumps({"base_arch": "cascade_pyramid", "moe": moe}, sort_keys=True).encode()


def _weights_bytes(n: int = 1000) -> bytes:
    raw = json.dumps({"w": {"dtype": "F32", "shape": [n], "data_offsets": [0, 4 * n]}}).encode()
    return struct.pack("<Q", len(raw)) + raw + b"\0" * (4 * n)


CONF, WTS = _config_bytes(), _weights_bytes()
SHA_C, SHA_W = hashlib.sha256(CONF).hexdigest(), hashlib.sha256(WTS).hexdigest()
REF_HUB = {"label": LABEL, "repo": "tensorlink-ai/cascade-moe-base-69m", "revision": "b" * 40,
           "config_sha256": SHA_C, "weights_sha256": SHA_W}
REF_KEY = {"label": LABEL, "key": "lane-b-arch/reference/69.02m",
           "config_sha256": SHA_C, "weights_sha256": SHA_W}
RD = reference_digest(REF_KEY)


# ── the [lane_b_arch.reference] table: parse, validate, round trip ──────────


def test_unset_is_the_default_and_the_deployed_template_stays_unarmed():
    assert ArchConfig().reference == {}
    c = load_arch_config(REPO / "deploy/laneb_arch.mainnet.toml")
    assert c.reference == {} and c.enabled is False


def test_the_table_round_trips_through_the_loader(tmp_path):
    p = tmp_path / "laneb_arch.toml"
    p.write_text('[lane_b_arch]\nparam_cap_factor = 1.1\n\n[lane_b_arch.reference]\n'
                 f'label = "{LABEL}"\nrepo = "{REF_HUB["repo"]}"\n'
                 f'revision = "{REF_HUB["revision"]}"\nconfig_sha256 = "{SHA_C}"\n'
                 f'weights_sha256 = "{SHA_W}"\n')
    c = load_arch_config(p)
    assert c.reference == REF_HUB
    assert reference_files(c.reference) == {"config.json": SHA_C, "weights.safetensors": SHA_W}
    p.write_text('[lane_b_arch.reference]\n' + "".join(f'{k} = "{v}"\n'
                                                       for k, v in REF_KEY.items()))
    assert load_arch_config(p).reference == REF_KEY
    # a dataclass field without a loader parse would silently no-op: the
    # runtime must see what the file says
    rt = ArchRuntime(cfg=load_arch_config(p), state_dir=tmp_path)
    assert rt.reference_digest() == RD
    assert ArchRuntime(cfg=ArchConfig(), state_dir=tmp_path).reference_digest() == ""


def test_the_digest_is_the_file_pins_only():
    blob = json.dumps({"config.json": SHA_C, "weights.safetensors": SHA_W}, sort_keys=True,
                      separators=(",", ":")).encode()
    assert hashlib.sha256(blob).hexdigest() == RD
    assert reference_digest(REF_HUB) == RD                   # source-independent
    assert reference_digest({**REF_KEY, "label": "other"}) == RD
    assert reference_digest({**REF_KEY, "weights_sha256": "0" * 64}) != RD


@pytest.mark.parametrize("bad, why", [
    ({**REF_HUB, "key": "x/y"}, "ONE source"),
    ({k: v for k, v in REF_HUB.items() if k not in ("repo", "revision")}, "no source"),
    ({**REF_HUB, "revision": "main"}, "40-hex"),
    ({**REF_HUB, "repo": "no-slash"}, "<org>/<name>"),
    ({**REF_KEY, "key": "/abs/path"}, "relative object prefix"),
    ({**REF_KEY, "key": "a/../b"}, "relative object prefix"),
    ({**REF_KEY, "key": "a/b/"}, "relative object prefix"),
    ({**REF_KEY, "config_sha256": "A" * 64}, "config_sha256"),
    ({**REF_KEY, "weights_sha256": None}, "weights_sha256"),
    ({**REF_KEY, "label": ""}, "label"),
    ({**REF_KEY, "label": "x" * 65}, "label"),
    ({**REF_KEY, "files": {}}, "unknown keys"),
])
def test_a_bad_pin_is_refused(bad, why):
    probs = reference_problems(bad)
    assert any(why in p for p in probs), probs
    with pytest.raises(ValueError, match="laneb_arch.toml refused"):
        ArchConfig(reference=bad)


def test_a_non_table_reference_is_refused(tmp_path):
    p = tmp_path / "laneb_arch.toml"
    p.write_text('[lane_b_arch]\nreference = "tensorlink-ai/x"\n')
    with pytest.raises(ValueError, match="reference must be a table"):
        load_arch_config(p)
    assert reference_problems(REF_HUB) == [] and reference_problems(REF_KEY) == []
    assert set(REF_HUB) | set(REF_KEY) <= set(REFERENCE_KEYS)


# ── crown: the vacant-slot bar, no re-check, stale rows ─────────────────────


def _crowned():
    st = LaneBState()
    st.record(DomainWin(domain=SLOT, hotkey="hkA", uid=3, round_id="r", merge_block=100,
                        gen_ref="c", target_lcb=0.05, rebased_pointer=KA, king_pointer=KD,
                        targets=(SLOT,)))
    return st


def _lost_defence(st, settlement=200):
    led = Ledger(st)
    k = defence_key(settlement, KA, KD)
    led.ensure(k, hotkey="hkA", uid=3, reveal_ts=1, king_kind="lane_d")
    led.start(k, max_attempts=3)
    led.judged(k, {"defence": True, "lost": True, "inconclusive": "",
                   "lcb_lane_d_over_king": 0.02})


def _judged(st, settlement, entry, king, row):
    led = Ledger(st)
    k = job_key(settlement, entry, king)
    led.ensure(k, hotkey="hk" + entry[0], uid=9, reveal_ts=5, king_kind="x")
    led.start(k, max_attempts=3)
    led.judged(k, {"domain": SLOT, "stage": "verdict", "hotkey": "hk" + entry[0], "uid": 9,
                   "passed": True, "target_lcb": 0.05, "guard_lcbs": {},
                   "public_lcbs": {"public": 0.0}, **row})
    return k


def test_the_vacant_bar_is_the_reference():
    st = LaneBState()
    assert sitting_bar(st, KD) == (KD, "lane_d")                          # unset: unchanged
    assert sitting_bar(st, KD, reference_digest=RD) == (RD, "reference")
    assert sitting_bar(st, "", reference_digest=RD) == (RD, "reference")
    st = _crowned()
    assert sitting_bar(st, KD, reference_digest=RD) == (KA, "arch")


def test_a_lost_lane_d_recheck_never_vacates_under_the_reference():
    st = _crowned()
    _lost_defence(st)
    assert vacate_reason(st, strikes=3) == "lost_recheck_vs_lane_d"      # unset: unchanged
    assert vacate_reason(st, strikes=3, recheck=False) is None
    assert sitting_bar(st, KD, reference_digest=RD) == (KA, "arch")
    rows = fold(st, boundary=200, round_id="r2", lane_d_king_digest="", terms=TERMS,
                reference_digest=RD)
    assert rows == [] and st.wins[SLOT].rebased_pointer == KA


def test_bar_faults_still_vacate_under_the_reference():
    st = _crowned()
    led = Ledger(st)
    k = job_key(200, "1" * 64, KA)
    led.ensure(k, hotkey="hk1", uid=9, reveal_ts=5, king_kind="arch")
    led.start(k, max_attempts=3)
    led.bar_faulted(k, "child_died")
    assert vacate_reason(st, strikes=3, recheck=False) == "king_could_not_run"
    assert sitting_bar(st, KD, reference_digest=RD) == (RD, "reference")


def test_a_row_against_the_reference_crowns_and_the_lane_d_king_is_never_read():
    st = LaneBState()
    _judged(st, 300, "1" * 64, RD, {"reference_digest": RD})
    rows = fold(st, boundary=300, round_id="r3", lane_d_king_digest="", terms=TERMS,
                reference_digest=RD)
    assert rows[0]["crowned"] and st.wins[SLOT].king_pointer == RD
    assert st.wins[SLOT].rebased_pointer == "1" * 64


def test_challenger_rows_vs_the_arch_king_ignore_the_lane_d_king():
    st = _crowned()
    _judged(st, 400, "1" * 64, KA, {"reference_digest": RD})
    rows = fold(st, boundary=400, round_id="r4", lane_d_king_digest="", terms=TERMS,
                reference_digest=RD)
    assert rows[0]["stage"] == "verdict" and rows[0]["crowned"]


def test_rows_judged_under_another_rule_fold_stale():
    # under the reference: a row judged under the lane D king rule, or under
    # an earlier reference pin
    for row in ({"lane_d_digest": KD}, {"reference_digest": "e" * 64}):
        st = _crowned()
        _judged(st, 400, "1" * 64, KA, row)
        rows = fold(st, boundary=400, round_id="r4", lane_d_king_digest="", terms=TERMS,
                    reference_digest=RD)
        assert rows[0]["stage"] == "stale" and rows[0]["stale_reason"] == (
            "reference changed since judged") and st.wins[SLOT].rebased_pointer == KA
    # disarmed: a row judged under the reference never crowns on the lane D rule
    st = _crowned()
    _judged(st, 400, "1" * 64, KA, {"reference_digest": RD})
    rows = fold(st, boundary=400, round_id="r4", lane_d_king_digest=KD, terms=TERMS)
    assert rows[0]["stage"] == "stale"
    # unset, unchanged: a lane D row against the current lane D king crowns
    st = _crowned()
    _judged(st, 400, "1" * 64, KA, {"lane_d_digest": KD})
    rows = fold(st, boundary=400, round_id="r4", lane_d_king_digest=KD, terms=TERMS)
    assert rows[0]["stage"] == "verdict" and rows[0]["crowned"]


# ── planning: job keys, pins, no defence ────────────────────────────────────


def _ref_bar(tmp_path, **kw):
    return Bar(lane_d_digest="", lane_d_dir=tmp_path, lane_d_context=4096, lane_d_reveal_ts=0,
               reference_digest=RD, reference_label=LABEL, **kw)


def _plan(st, bar, entries, **kw):
    live, _ = _data()
    return plan_jobs(st, entries, settlement=9680400, boundary_ts=1000 + 25 * 3600,
                     block_hash="0x1", bar=bar, cfg=CFG, terms=TERMS,
                     live_for=lambda e, t: live, param_cap=1100, lane_d_params=1000,
                     defence_live=live, king_hotkey="hkA", king_uid=3, **kw)


def test_plan_pairs_a_vacant_slot_against_the_reference(tmp_path):
    st = LaneBState()
    e1 = ArchEntry("h1", "c1", 1, 1000, tmp_path, "1" * 64)
    keys = _plan(st, _ref_bar(tmp_path), [e1])
    assert keys == [job_key(9680400, "1" * 64, RD)]
    job = Ledger(st).get(keys[0])
    assert job["king_kind"] == "reference"
    pins = job["pins"]
    assert pins["reference_digest"] == RD and pins["reference_params"] == 1000
    assert pins["param_cap"] == 1100
    assert "lane_d_digest" not in pins and "lane_d_king_params" not in pins


def test_plan_never_rechecks_the_arch_king_under_the_reference(tmp_path):
    e1 = ArchEntry("h1", "c1", 1, 1000, tmp_path, "1" * 64)
    st = _crowned()
    keys = _plan(st, _ref_bar(tmp_path), [e1])
    assert keys == [job_key(9680400, "1" * 64, KA)]
    assert not any(k.endswith(":defence") for k in st.arch_jobs)
    # unset, unchanged: the defence is planned and the pins name the lane D king
    st = _crowned()
    bar = Bar(lane_d_digest=KD, lane_d_dir=tmp_path, lane_d_context=4096, lane_d_reveal_ts=0)
    keys = _plan(st, bar, [e1])
    assert keys == [defence_key(9680400, KA, KD), job_key(9680400, "1" * 64, KA)]
    pins = Ledger(st).get(keys[1])["pins"]
    assert list(pins)[:3] == ["lane_d_digest", "param_cap", "lane_d_king_params"]
    assert pins["lane_d_digest"] == KD and "reference_digest" not in pins


# ── one job against fakes ───────────────────────────────────────────────────


def _ref_ctx(tmp_path, mode="ok", king_kind="reference"):
    ctx, _key, prov = _ctx(tmp_path, mode=mode, king_kind="arch" if king_kind == "arch"
                           else "lane_d")
    ctx.cfg = replace(CFG, reference=dict(REF_KEY))
    old = ctx.bar
    ctx.bar = Bar(lane_d_digest="", lane_d_dir=old.lane_d_dir, lane_d_context=4096,
                  lane_d_reveal_ts=0, arch_dir=old.arch_dir, arch_context=old.arch_context,
                  reference_digest=RD, reference_label=LABEL)
    ctx.lane_d_params = 1000
    seen = []
    orig = ctx.transport

    def transport(pod):
        seen.append(orig(pod))
        return seen[-1]

    ctx.transport = transport
    king = KA if king_kind == "arch" else RD
    key = job_key(9680400, "1" * 64, king)
    Ledger(ctx.state).ensure(key, hotkey="hk", uid=5, reveal_ts=100, king_kind=king_kind)
    return ctx, key, prov, seen


def test_a_job_against_the_reference_names_it_on_the_row(tmp_path):
    ctx, key, prov, seen = _ref_ctx(tmp_path)
    assert run_job(ctx, key) == "judged"
    row = Ledger(ctx.state).get(key)["row"]
    assert row["passed"] and row["king_digest"] == RD and row["king_kind"] == "reference"
    assert row["reference_digest"] == RD and row["reference_params"] == 1000
    assert row["reference_label"] == LABEL
    assert "lane_d_digest" not in row and "lane_d_king_params" not in row
    assert "lcb_vs_lane_d" not in row
    # the pod is told both sha256s and re-hashes ref/ before loading it
    assert seen[0].spec["ref"] == {"context": 4096, "sha256": reference_files(REF_KEY)}
    assert seen[0].spec["king"] is None and prov.terminated == ["pod0"]


def test_beating_the_arch_king_is_enough_under_the_reference(tmp_path):
    # the same pod answer FAILS under the lane D rule (the lane D king is
    # better than the entry) and PASSES on plain KOTH under the reference
    ctx, key, _ = _ctx(tmp_path / "laned", mode="beats_king_not_lane_d", king_kind="arch")
    assert run_job(ctx, key) == "judged"
    row = Ledger(ctx.state).get(key)["row"]
    assert not row["passed"] and "lcb_vs_lane_d" in row and row["lane_d_digest"] == KD
    ctx, key, _, seen = _ref_ctx(tmp_path / "ref", mode="beats_king_not_lane_d",
                                 king_kind="arch")
    assert run_job(ctx, key) == "judged"
    row = Ledger(ctx.state).get(key)["row"]
    assert row["passed"] and "lcb_vs_lane_d" not in row and "lcb_vs_arch" not in row
    assert row["king_digest"] == KA and row["reference_digest"] == RD
    assert seen[0].spec["king"] is not None


def test_the_unset_request_and_row_are_unchanged(tmp_path):
    ctx, key, _ = _ctx(tmp_path)
    seen = []
    orig = ctx.transport
    ctx.transport = lambda pod: seen.append(orig(pod)) or seen[-1]
    assert run_job(ctx, key) == "judged"
    assert seen[0].spec["ref"] == {"context": 4096}
    row = Ledger(ctx.state).get(key)["row"]
    assert row["lane_d_digest"] == KD and "lane_d_king_params" in row
    assert not any(k.startswith("reference_") for k in row)


def test_a_drifted_reference_pin_fails_the_job(tmp_path):
    ctx, key, _, _ = _ref_ctx(tmp_path)
    Ledger(ctx.state).get(key)["pins"] = {"reference_digest": "e" * 64}
    assert run_job(ctx, key) == "failed"
    assert "reference_digest" in Ledger(ctx.state).get(key)["error"]


def test_a_defence_job_never_runs_under_the_reference(tmp_path):
    ctx, _key, prov, _ = _ref_ctx(tmp_path)
    dk = defence_key(9680400, "9" * 64, KD)
    ctx.bar.arch_dir = ctx.extra["entry_dir"]
    Ledger(ctx.state).ensure(dk, hotkey="hkK", uid=4, reveal_ts=100, king_kind="lane_d")
    assert run_job(ctx, dk) == "failed"
    assert "defence_off" in Ledger(ctx.state).get(dk)["error"] and prov.rented == []


# ── fetch (box) and the pod's re-hash ───────────────────────────────────────


def _vault(tmp_path, conf=CONF, wts=WTS):
    st = FilesystemStorage(tmp_path / "vault")
    st.put(REF_KEY["key"] + "/config.json", conf)
    st.put(REF_KEY["key"] + "/weights.safetensors", wts)
    return st


def test_fetch_reference_from_the_vault_rehashes_every_file(tmp_path):
    out = D.fetch_reference(_vault(tmp_path), REF_KEY, dest=tmp_path / "ref" / RD)
    assert (out / "weights.safetensors").read_bytes() == WTS
    assert (out / ".complete").read_text() == RD and D.reference_context(out) == 4096
    bad = _vault(tmp_path / "b", wts=WTS + b"x")
    with pytest.raises(D.DispatchError):
        D.fetch_reference(bad, REF_KEY, dest=tmp_path / "ref2" / RD)
    assert not (tmp_path / "ref2" / RD).exists()


def test_fetch_reference_refuses_a_config_that_is_not_a_lane_d_checkpoint(tmp_path):
    conf = b'{"hello": 1}'
    ref = {**REF_KEY, "config_sha256": hashlib.sha256(conf).hexdigest()}
    with pytest.raises(D.DispatchError, match="not a lane D checkpoint config"):
        D.fetch_reference(_vault(tmp_path, conf=conf), ref, dest=tmp_path / "ref" / "x")


class _Opener:
    def __init__(self, files):
        self.files, self.urls = files, []

    def __call__(self, url, timeout):
        self.urls.append(url)
        return io.BytesIO(self.files[url.rsplit("/", 1)[1]])


def test_fetch_reference_from_the_hub_at_the_pinned_revision(tmp_path):
    op = _Opener({"config.json": CONF, "weights.safetensors": WTS})
    out = D.fetch_reference(None, REF_HUB, dest=tmp_path / "ref" / RD, opener=op)
    assert sorted(op.urls) == sorted(
        f"https://huggingface.co/{REF_HUB['repo']}/resolve/{'b' * 40}/{n}"
        for n in ("config.json", "weights.safetensors"))
    assert (out / "config.json").read_bytes() == CONF and (out / ".complete").is_file()
    op = _Opener({"config.json": CONF, "weights.safetensors": b"tampered"})
    with pytest.raises(D.DispatchError, match="not the pinned sha256"):
        D.fetch_reference(None, REF_HUB, dest=tmp_path / "ref2" / RD, opener=op)


def test_the_pod_rehashes_the_pushed_reference(tmp_path):
    d = tmp_path / "ref"
    d.mkdir()
    (d / "config.json").write_bytes(CONF)
    (d / "weights.safetensors").write_bytes(WTS)
    assert ref_pin_problem(d, reference_files(REF_KEY)) is None
    assert ref_pin_problem(d, None) is None                 # the lane D king rule
    (d / "weights.safetensors").write_bytes(WTS + b"x")
    assert "not the pinned sha256" in ref_pin_problem(d, reference_files(REF_KEY))
    (d / "config.json").unlink()
    assert "missing" in ref_pin_problem(d, reference_files(REF_KEY))


# ── the dispatcher and the validator fold ───────────────────────────────────


def _lane_b_ns():
    return SimpleNamespace(gain_margin=0.03, alpha=0.05, tau_domain=0.01, tau_public=0.01,
                           min_target_windows=20, min_target_clusters=4, bootstrap_B=100)


class _Validator:
    def __init__(self, tmp_path):
        self.state = LaneBState()
        self.cfg = SimpleNamespace(validator=SimpleNamespace(
            state_db_path=str(tmp_path / "validator_state.db")))

    def _lane_b(self):
        return self.state

    def _persist_lane_b(self):
        pass

    def cfg_at(self, boundary):
        return SimpleNamespace(lane_d=SimpleNamespace(), lane_b=_lane_b_ns(), generator=None)


def test_prepare_uses_the_reference_and_never_reads_the_lane_d_king(tmp_path):
    from tests.unit.test_laneb_arch_dispatch import _dcfg

    (tmp_path / "pins.json").write_text(json.dumps(
        {"pins": [{"snapshot": "pool_d-1", "from_block": 1, "sha256": "f" * 64}]}))
    assert not (tmp_path / "lane_d_state.json").exists()
    rt = ArchRuntime(cfg=ArchConfig(reference=dict(REF_KEY)), state_dir=tmp_path)
    d = D.Dispatcher(_Validator(tmp_path), rt, _dcfg(tmp_path), chain_factory=lambda: None,
                     vault=_vault(tmp_path), provider=SimpleNamespace(),
                     host=SimpleNamespace())
    d._arch_entries = lambda chain: [ArchEntry("h1", "c1", 1, 5, tmp_path, "1" * 64)]
    chain = SimpleNamespace(block_timestamp=lambda b: 10 ** 9, block_hash=lambda b: "0xab")
    p = d.prepare(900, chain)
    assert p.bar.reference_digest == RD and p.bar.reference_label == LABEL
    assert p.bar.lane_d_digest == "" and p.bar.lane_d_reveal_ts == 0
    assert p.bar.lane_d_dir == tmp_path / "work" / "reference" / RD
    assert p.bar.lane_d_context == 4096
    assert (p.lane_d_params, p.param_cap) == (1000, 1100)        # floor(1.10 x 1000)
    assert p.extra["kind"] == "reference" and p.extra["bar_digest"] == RD
    jobs = d.candidates(p)
    assert [j["key"] for j in jobs] == [job_key(900, "1" * 64, RD)]


def test_candidates_plan_no_defence_under_the_reference(tmp_path):
    from tests.unit.test_laneb_arch_dispatch import _dcfg

    v = _Validator(tmp_path)
    v.state = _crowned()
    rt = SimpleNamespace(cfg=ArchConfig(), state_dir=tmp_path)
    d = D.Dispatcher(v, rt, _dcfg(tmp_path), chain_factory=lambda: None,
                     provider=SimpleNamespace(), host=SimpleNamespace())
    tm = SimpleNamespace(eval_delay_hours=0.0, forward_margin_hours=0.0, per_source_cap=1.0)

    def prepared(bar):
        return D.Prepared(boundary=900, boundary_ts=10 ** 9, block_hash="0xab",
                          pin={"snapshot": "s", "sha256": "f" * 64}, lane_d_cfg=None,
                          entries=[], bar=bar, terms=TERMS, timing=tm, lane_d_params=1,
                          param_cap=2, extra={"kind": "arch", "bar_digest": KA,
                                              "max_channels": 1})

    ref_bar = _ref_bar(tmp_path, arch_reveal_ts=1)
    assert d.candidates(prepared(ref_bar)) == []
    laned = Bar(lane_d_digest=KD, lane_d_dir=tmp_path, lane_d_context=4096,
                lane_d_reveal_ts=0, arch_reveal_ts=1)
    assert [j["key"] for j in d.candidates(prepared(laned))] == [defence_key(900, KA, KD)]


def test_the_validator_fold_uses_the_reference(tmp_path, monkeypatch):
    import contextlib

    from cascade.laneb_arch import config as C
    from cascade.validator.lane_b import LaneBMixin

    monkeypatch.setattr(C, "arch_slot_problems", lambda lane_b_cfg: [])

    class Stub(LaneBMixin):
        _lane_b_state = None

        def _settlement_cfg(self, block):
            return contextlib.nullcontext()

    s = Stub()
    s.cfg = SimpleNamespace(lane_b=_lane_b_ns(),
                            validator=SimpleNamespace(state_db_path=str(tmp_path / "v.db")))
    s._laneb_arch_rt = ArchRuntime(cfg=ArchConfig(reference=dict(REF_KEY)), state_dir=tmp_path)
    st = s._lane_b()
    _judged(st, 900, "1" * 64, RD, {"reference_digest": RD})
    rows = s._laneb_arch_fold("r1", 900)                 # no lane_d_state.json on disk
    assert len(rows) == 1 and rows[0]["crowned"] and st.wins[SLOT].king_pointer == RD
    # unset: the lane D king is read, and its absence still refuses the fold
    s2 = Stub()
    s2.cfg = s.cfg
    s2._laneb_arch_rt = ArchRuntime(cfg=ArchConfig(), state_dir=tmp_path)
    _judged(s2._lane_b(), 900, "2" * 64, KD, {"lane_d_digest": KD})
    assert s2._laneb_arch_fold("r1", 900) == []


def test_weights_fixture_is_a_valid_header():
    n = struct.unpack("<Q", WTS[:8])[0]
    assert json.loads(WTS[8:8 + n])["w"]["shape"] == [1000]
    assert np.frombuffer(WTS[8 + n:], dtype=np.float32).size == 1000


def test_a_stale_fold_is_marked_on_the_job_and_never_closes_the_entry():
    """2026-12-26 (6c976064): the fold's stale reason is kept on the job, and
    entry_done ignores it, so the entry is judged against the sitting king."""
    from cascade.laneb_arch.jobs import Ledger

    st = _crowned()
    _judged(st, 400, "1" * 64, "9" * 64, {"reference_digest": RD})   # judged vs a gone king
    rows = fold(st, boundary=400, round_id="r4", lane_d_king_digest="", terms=TERMS,
                reference_digest=RD)
    assert rows[0]["stage"] == "stale" and rows[0]["stale_reason"] == "king changed since judged"
    led = Ledger(st)
    job = next(j for j in led.jobs.values() if j["entry_digest"] == "1" * 64)
    assert job["status"] == "folded" and job["stale"] == "king changed since judged"
    assert not led.entry_done("1" * 64, "9" * 64)
    assert not led.entry_done("1" * 64, st.wins[SLOT].rebased_pointer)
