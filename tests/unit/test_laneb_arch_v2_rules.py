"""Lane B v2 owner decisions 2026-12-09, the torch-free parts: moe_rule rule 5
(the base embedding passes, expert banks outside the MoE refused), one window
per series per job + the hidden singleton audit, lane D timing / the param cap
pinned to the current lane D king, judging against BOTH kings, the defence
(re-check) verdict and its vacate, the laneb-arch/2 format."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cascade.laneb_arch import SLOT
from cascade.laneb_arch.artifact import ArtifactRefused, check_entry, write_entry_manifest
from cascade.laneb_arch.config import (
    ArchConfig,
    ConsensusTerms,
    lane_d_param_cap,
    timing_in_force,
)
from cascade.laneb_arch.crown import fold, sitting_bar, vacate_reason
from cascade.laneb_arch.jobs import Ledger, defence_key, job_key
from cascade.laneb_arch.moe_rule import expert_bank_shape
from cascade.laneb_arch.pod_job import audit_problem
from cascade.laneb_arch.stats import (
    HalfScores,
    Verdict,
    defence_verdict,
    judge_both,
)
from cascade.laneb_arch.windows import audit_indices, draw, series_key, window_ids_sha256
from cascade.shared.lane_b import DomainWin, LaneBState

TERMS = ConsensusTerms(gain_margin=0.03, alpha=0.05, tau_domain=0.01, tau_public=0.01,
                       min_target_windows=20, min_target_clusters=4, bootstrap_B=400)
KD, KD2, KA = "d" * 64, "e" * 64, "a" * 64


# ── item 3: moe_rule rule 5 ─────────────────────────────────────────────────


def test_rule5_the_base_embedding_and_any_replacement_pass():
    d, h = 512, 92                                    # CascadeMoEConfig defaults
    for shape in [(128, 2, 7), (128, 128, 7),         # DilatedConvEmbed nn.Conv1d weights
                  (64, 3, 5, 5), (d, d), (3, d), (d, h), (h, d),   # conv2d / linear / embedding
                  (d, 128, 7), (4, 64, 64)]:
        assert not expert_bank_shape(shape, d, h), shape


def test_rule5_refuses_stacked_expert_banks_outside_the_moe():
    d, h = 512, 92
    for shape in [(8, d, h), (8, h, d), (2, 4, d, h), (2, h, d)]:
        assert expert_bank_shape(shape, d, h), shape
    assert not expert_bank_shape((1, d, h), d, h)     # one matrix is not a bank


# ── item 5: window independence ─────────────────────────────────────────────


def _cands():
    out = []
    for s in range(30):
        for band in range(3):                         # three band windows per series
            out.append({"window_id": f"ser{s}~f.c{band % 2}:{1000 + band}:h{16 * (band + 1)}",
                        "series_id": f"ser{s}~f.c{band % 2}", "pool_series_id": f"ser{s}",
                        "source": f"src{s % 10}"})
    return out


def test_one_window_per_series_per_job_across_both_halves():
    c = _cands()
    taken: set = set()
    live = draw(c, 60, seed=7, per_source_cap=1.0, taken=taken)
    keys = [series_key(w) for w in live]
    assert len(keys) == len(set(keys)) == 30            # bands + channel splits collapse
    pub = draw(c, 60, seed=8, per_source_cap=1.0, taken=taken)
    assert pub == []                                    # every series already used this job
    assert series_key({"window_id": "x", "series_id": "a~f.c3"}) == "p:a"
    assert series_key({"window_id": "pub7"}) == "w:pub7"


def test_audit_subset_is_hidden_seeded_and_never_empty():
    a = audit_indices(2600, seed=1, fraction=0.05)
    assert len(a) == 130 and a == sorted(set(a)) and a == audit_indices(2600, seed=1,
                                                                        fraction=0.05)
    assert audit_indices(3, seed=1, fraction=0.05) and audit_indices(0, seed=1,
                                                                     fraction=0.05) == []


def test_audit_problem_flags_batch_coupling():
    q = np.random.default_rng(0).normal(size=(16, 9)) + 5
    assert audit_problem(q, q, 1e-4) == 0.0
    assert audit_problem(q, q * (1 + 1e-7), 1e-4) < 1e-4
    assert audit_problem(q, q + 0.5, 1e-4) > 1e-4
    q2 = q.copy()
    q2[0, 0] = np.nan
    assert audit_problem(q, q2, 1e-4) == float("inf")
    assert audit_problem(np.full((2, 9), np.nan), np.full((2, 9), np.nan), 1e-4) is None


def test_window_id_hash_is_order_sensitive():
    ws = [{"window_id": "a"}, {"window_id": "b"}]
    assert window_ids_sha256(ws) != window_ids_sha256(ws[::-1])


# ── item 7: lane D timing, param cap ────────────────────────────────────────


def test_timing_follows_the_deployed_lane_d_seq13_values():
    seq13 = SimpleNamespace(forward_margin_hours=1.0, eval_delay_hours=24.0,
                            max_source_share=0.10)
    t = timing_in_force(ArchConfig(), seq13)
    assert (t.forward_margin_hours, t.eval_delay_hours, t.per_source_cap) == (1.0, 24.0, 0.10)
    stricter = SimpleNamespace(forward_margin_hours=2.0, eval_delay_hours=36.0,
                               max_source_share=0.05)
    t2 = timing_in_force(ArchConfig(), stricter)
    assert (t2.forward_margin_hours, t2.eval_delay_hours, t2.per_source_cap) == (2.0, 36.0, 0.05)
    looser = SimpleNamespace(forward_margin_hours=0.0, eval_delay_hours=6.0)
    t3 = timing_in_force(ArchConfig(), looser)
    assert (t3.forward_margin_hours, t3.eval_delay_hours) == (1.0, 24.0)   # never looser


def _weights(path: Path, shapes: dict, dtype="BF16"):
    nb = {"BF16": 2, "F32": 4}[dtype]
    head, off = {}, 0
    for k, shp in shapes.items():
        n = int(np.prod(shp)) * nb
        head[k] = {"dtype": dtype, "shape": list(shp), "data_offsets": [off, off + n]}
        off += n
    raw = json.dumps(head).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * off)


def test_param_cap_is_pinned_to_the_current_lane_d_king(tmp_path):
    _weights(tmp_path / "w.safetensors", {"a": (100, 10), "b": (50,)})
    assert lane_d_param_cap(ArchConfig(), tmp_path / "w.safetensors") == (1050, 1155)
    _weights(tmp_path / "w2.safetensors", {"a": (200, 10)})       # a bigger new lane D king
    assert lane_d_param_cap(ArchConfig(), tmp_path / "w2.safetensors") == (2000, 2200)


# ── item 6: both kings, defence, vacate ─────────────────────────────────────


def _v(passed, lcb, plcb=0.0, inc=""):
    return Verdict(passed, lcb, lcb, plcb, 0.0, 300, 20, 100, inc, "", 0)


def test_a_challenger_must_beat_both_kings():
    v, extra = judge_both(_v(True, 0.06), _v(True, 0.04))
    assert v.passed and v.target_lcb == 0.04 and extra["lcb_vs_arch"] == 0.06
    v, _ = judge_both(_v(True, 0.06), _v(False, 0.01))
    assert not v.passed and v.target_lcb == 0.01
    v, _ = judge_both(_v(True, 0.06), _v(False, None, None, "floors: 3"))
    assert not v.passed and v.inconclusive


def _half(x, k=8):
    x = np.asarray(x, dtype=np.float64)
    return HalfScores(x, [f"s{i % k}" for i in range(x.size)], 0, 0)


def test_defence_loses_only_when_lane_d_is_significantly_better():
    rng = np.random.default_rng(0)
    lost = defence_verdict(_half(0.2 + rng.normal(0, 0.05, 200)), TERMS, seed="t")
    assert lost["lost"] and lost["lcb_lane_d_over_king"] > 0
    held = defence_verdict(_half(-0.1 + rng.normal(0, 0.05, 200)), TERMS, seed="t")
    assert not held["lost"]
    tie = defence_verdict(_half(rng.normal(0, 0.05, 200)), TERMS, seed="t")
    assert tie["lcb_lane_d_over_king"] < 0.02
    few = defence_verdict(_half(0.5 + rng.normal(0, 0.05, 5)), TERMS, seed="t")
    assert not few["lost"] and few["inconclusive"]


def _crowned():
    st = LaneBState()
    st.record(DomainWin(domain=SLOT, hotkey="hkA", uid=3, round_id="r", merge_block=100,
                        gen_ref="c", target_lcb=0.05, rebased_pointer=KA, king_pointer=KD,
                        targets=(SLOT,)))
    return st


def _defence(st, settlement, row=None, fault=False):
    led = Ledger(st)
    k = defence_key(settlement, KA, KD)
    led.ensure(k, hotkey="hkA", uid=3, reveal_ts=1, king_kind="lane_d")
    led.start(k, max_attempts=3)
    if fault:
        led.bar_faulted(k, "child_died")
    else:
        led.judged(k, row)
    return k


def test_a_lost_defence_vacates_the_king_like_the_fault_path():
    st = _crowned()
    _defence(st, 200, {"defence": True, "lost": False, "inconclusive": ""})
    assert vacate_reason(st, strikes=3) is None
    rows = fold(st, boundary=200, round_id="r2", lane_d_king_digest=KD, terms=TERMS)
    assert rows == [] and SLOT in st.wins                  # held, defence closed silently
    _defence(st, 300, {"defence": True, "lost": True, "inconclusive": "",
                       "lcb_lane_d_over_king": 0.02})
    assert vacate_reason(st, strikes=3) == "lost_recheck_vs_lane_d"
    rows = fold(st, boundary=300, round_id="r3", lane_d_king_digest=KD, terms=TERMS)
    assert SLOT not in st.wins
    assert rows[0]["stage"] == "stale" and rows[0]["vacated"] == "lost_recheck_vs_lane_d"
    assert sitting_bar(st, KD) == (KD, "lane_d")


def test_a_king_that_cannot_run_its_defence_is_vacated():
    st = _crowned()
    _defence(st, 200, fault=True)
    assert vacate_reason(st, strikes=3) == "king_could_not_run"


def test_defence_jobs_never_rate_limit_or_fold_as_challengers():
    st = _crowned()
    _defence(st, 200, {"defence": True, "lost": False, "inconclusive": ""})
    led = Ledger(st)
    assert led.open_for(hotkey="hkA") == 0 and led.to_fold(10 ** 9) == []
    assert not led.entry_done(KA, KD)


def test_a_row_judged_against_an_old_lane_d_king_folds_stale():
    st = _crowned()
    led = Ledger(st)
    k = job_key(400, "1" * 64, KA)
    led.ensure(k, hotkey="hk1", uid=9, reveal_ts=5, king_kind="arch")
    led.start(k, max_attempts=3)
    led.judged(k, {"domain": SLOT, "stage": "verdict", "hotkey": "hk1", "uid": 9,
                   "passed": True, "target_lcb": 0.05, "guard_lcbs": {},
                   "public_lcbs": {"public": 0.0}, "lane_d_digest": KD})
    rows = fold(st, boundary=400, round_id="r4", lane_d_king_digest=KD2, terms=TERMS)
    assert rows[0]["stage"] == "stale" and not rows[0]["passed"]
    assert st.wins[SLOT].rebased_pointer == KA


# ── laneb-arch/2 ────────────────────────────────────────────────────────────


def _entry(root: Path, fmt="laneb-arch/2", side=("calendar/1",)):
    (root / "model").mkdir(parents=True)
    (root / "model" / "__init__.py").write_text("def build_model(config, pyramid):\n"
                                                "    return None\n")
    (root / "config.json").write_text("{}")
    _weights(root / "weights.safetensors", {"w": (4,)})
    write_entry_manifest(root, context=4096, weights_dtype="BF16", fmt=fmt, side_inputs=side)
    return root


def test_v2_entries_declare_allowed_side_inputs(tmp_path):
    art = check_entry(_entry(tmp_path / "a"), ArchConfig(), param_cap=100, contexts=(4096,))
    assert art.format_id == "laneb-arch/2" and art.side_inputs == ("calendar/1",)
    with pytest.raises(ArtifactRefused, match="side_inputs"):
        check_entry(_entry(tmp_path / "b", side=("text/1",)), ArchConfig(), param_cap=100,
                    contexts=(4096,))                  # not allowed until pinned
    with pytest.raises(ArtifactRefused, match="side_inputs"):
        check_entry(_entry(tmp_path / "c", side=()), ArchConfig(), param_cap=100,
                    contexts=(4096,))
    v1 = check_entry(_entry(tmp_path / "d", fmt="laneb-arch/1", side=None), ArchConfig(),
                     param_cap=100, contexts=(4096,))
    assert v1.side_inputs == ()


def test_credential_check_ignores_lium_and_hf_cache_names_but_finds_tokens(tmp_path):
    """2026-12-10 e2e: every Lium template sets LIUM_VOLUME_PATH and an
    HF_HOME cache dir; those are not credentials. A token is still found,
    under the default path or a custom HF_HOME."""
    from cascade.laneb_arch.handshake import credential_findings

    env = {"HF_HOME": str(tmp_path), "LIUM_VOLUME_PATH": "/workspace", "PATH": "/usr/bin"}
    assert credential_findings(env, paths=()) == []
    (tmp_path / "token").write_text("hf_x")
    assert credential_findings(env, paths=()) == ["$HF_HOME/token"]
    assert credential_findings({"HF_TOKEN": "x", "LIUM_API_KEY": "y"}, paths=()) == [
        "HF_TOKEN", "LIUM_API_KEY"]


def test_a_pod_whose_memory_is_below_the_sandbox_cap_is_refused(tmp_path):
    """2026-12-10 e2e: a 15 GB cgroup under a 24 GB sandbox cap let the host
    OOM-kill the honest king during export, charged as child_died. The
    handshake refuses such a pod (infra, never the miner)."""
    import pytest

    from cascade.laneb_arch.config import ArchConfig
    from cascade.laneb_arch.handshake import (
        HELLO_SCHEMA,
        POD_MEM_HEADROOM_MB,
        HandshakeRefused,
        check_hello,
        host_mem_limit_mb,
    )

    cg, mi = tmp_path / "memory.max", tmp_path / "meminfo"
    cg.write_text("16106127360\n")
    mi.write_text("MemTotal:       24576000 kB\n")
    assert host_mem_limit_mb(str(cg), str(mi)) == 15360          # the cgroup wins
    cg.write_text("max\n")
    assert host_mem_limit_mb(str(cg), str(mi)) == 24000
    cfg = ArchConfig(pod_sku="A6000")
    hello = {"schema": HELLO_SCHEMA, "git_head": "g", "package_hash": "p",
             "torch_build": "2.4.1+cu124/cuda-12.4", "gpu_model": "NVIDIA RTX A6000",
             "credentials": [], "sandbox": "", "mem_limit_mb": 15360}
    with pytest.raises(HandshakeRefused) as e:
        check_hello(hello, expected_git_head="g", expected_package_hash="p", cfg=cfg)
    assert e.value.fields == ["host_memory"]
    ok = {**hello, "mem_limit_mb": cfg.host_mem_cap_mb + POD_MEM_HEADROOM_MB}
    assert check_hello(ok, expected_git_head="g", expected_package_hash="p",
                       cfg=cfg)["pod_mem_mb"] == ok["mem_limit_mb"]


def test_the_handshake_expects_the_rented_gpu_type():
    """2026-12-13 dry run: the dispatcher's ladder landed an A6000 for a
    ``pod_sku = "L40S"`` config and the handshake refused it (gpu_model).
    The rented type is what the pod must be; an unallowed type never passes."""
    from cascade.laneb_arch.handshake import (
        HELLO_SCHEMA,
        POD_MEM_HEADROOM_MB,
        HandshakeRefused,
        check_hello,
    )

    cfg = ArchConfig(pod_sku="L40S")
    hello = {"schema": HELLO_SCHEMA, "git_head": "g", "package_hash": "p",
             "torch_build": "2.4.1+cu124/cuda-12.4", "gpu_model": "NVIDIA RTX A6000",
             "credentials": [], "sandbox": "",
             "mem_limit_mb": cfg.host_mem_cap_mb + POD_MEM_HEADROOM_MB}
    with pytest.raises(HandshakeRefused) as e:
        check_hello(hello, expected_git_head="g", expected_package_hash="p", cfg=cfg)
    assert e.value.fields == ["gpu_model"]
    assert check_hello(hello, expected_git_head="g", expected_package_hash="p", cfg=cfg,
                       expected_sku="A6000")["pod_gpu"] == "NVIDIA RTX A6000"
    with pytest.raises(HandshakeRefused):          # rented as L40, but the pod is an A6000
        check_hello(hello, expected_git_head="g", expected_package_hash="p", cfg=cfg,
                    expected_sku="L40")
    with pytest.raises(HandshakeRefused):          # never a type outside ALLOWED_SKUS
        check_hello({**hello, "gpu_model": "NVIDIA B200"}, expected_git_head="g",
                    expected_package_hash="p", cfg=cfg, expected_sku="B200")
    # 2026-12-23 ladder: Ada RTX 6000 and H100 pass; the Blackwell RTX PRO 6000
    # (Lium lists it as "RTX6000") never does
    for model, sku in (("NVIDIA RTX 6000 Ada Generation", "RTX6000"),
                       ("NVIDIA H100 80GB HBM3", "H100"), ("NVIDIA A40", "A40")):
        assert check_hello({**hello, "gpu_model": model}, expected_git_head="g",
                           expected_package_hash="p", cfg=cfg, expected_sku=sku)
    for model in ("NVIDIA RTX PRO 6000 Blackwell Server Edition",
                  "NVIDIA RTX 6000 Blackwell"):
        with pytest.raises(HandshakeRefused) as e:
            check_hello({**hello, "gpu_model": model}, expected_git_head="g",
                        expected_package_hash="p", cfg=cfg, expected_sku="RTX6000")
        assert e.value.fields == ["gpu_model"]


# ── owner 2026-12-11: both halves built like lane D's (bands, channels) ──────


def _mc_pool(tmp_path):
    """A band pool_d/1 snapshot (lane D's W-HZ fixture) with one (3, L)
    series: channel 1 has no history (empty), channel 2 no target in the
    stored 64 points (dead for the short band only)."""
    from tests.accept.w_hz import helpers as hz

    bound = hz.T0 + 6 * hz.HOUR
    fleet = hz.minute_fleet(bound=bound, sources=2, per_source=2)
    mc = fleet[0]
    base_h, base_t = mc["hist"].astype(np.float64), mc["tgt"].astype(np.float64)
    hist = np.stack([base_h, np.full_like(base_h, np.nan), base_h + 1.0])
    tgt = np.stack([base_t, base_t + 2.0, np.full_like(base_t, np.nan)])
    mc["hist"], mc["tgt"] = hist.astype(np.float32), tgt.astype(np.float32)
    d = hz.write_band_pool(tmp_path / "pool", fleet, feeds=hz.feeds_for(fleet))
    return d, hz.band_cfg(), mc["rec"]["series_id"], bound


def test_live_pool_is_loaded_with_lane_d_bands_and_channel_pick(tmp_path):
    from cascade.laneb_arch.windows import eligible_live, live_candidates_from_pool, load_live_pool

    d, cfg, sid, bound = _mc_pool(tmp_path)
    pool, picks = load_live_pool(d, cfg, block_hash="0x" + "ab" * 32, max_channels=32)
    hs = {w["h"] for w in pool["windows"]}
    assert hs == {64, 480, 736}                          # GIFT bands of a minutely series
    mine = {w["band"]: w for w in pool["windows"] if w["series_id"] == sid}
    # short: ch1 empty history, ch2 dead target -> one channel left = univariate
    assert np.ndim(mine["short"]["history"]) == 1 and mine["short"]["target"].shape == (64,)
    # medium / long: ch2's missing points are masked, ch1 still empty -> (2, L)
    assert mine["medium"]["history"].shape[0] == 2 and mine["medium"]["target"].shape == (2, 480)
    assert np.isnan(mine["medium"]["target"][1, -64:]).all()
    cands = live_candidates_from_pool(pool, None, picks)
    by = {c["window_id"]: c for c in cands}
    rec = by[mine["medium"]["window_id"]]["channels"]
    assert rec["channels"] == [0, 2] and rec["empty_channels"] == [1]
    assert by[mine["short"]["window_id"]]["channels"]["channels"] == [0]
    assert all(c["h"] in (64, 480, 736) and c["band"] for c in cands)
    # lane B's own eligibility (lane D's window rule at lane B's bound) keeps h
    el = eligible_live(pool, t_entry=bound - 3600, t_king=None, forward_margin_hours=1.0,
                       lane_d_cfg=cfg, picks=picks)
    assert el and {c["h"] for c in el} <= {64, 480, 736}
    # one window per series per job still holds across the bands
    got = draw(el, 50, seed=3, per_source_cap=1.0)
    assert len({series_key(w) for w in got}) == len(got)


def _pub_index(tmp_path, src, sets):
    from cascade.eval.lane_d_public_index import assign_ordinals, family_of, write_index

    rows = []
    for ds, freq, n, length, ch in sets:
        for i in range(n):
            rows.append({"series_id": f"{ds}/{i}", "dataset": ds, "family": family_of(ds),
                         "freq": freq, "length": length, "n_channels": ch,
                         "file": f"{ds}/data.arrow", "rows": [[i, i + 1]]})
    files = [{"path": f"{ds}/data.arrow", "size": 1, "sha256": "0" * 64} for ds, *_ in sets]
    d = tmp_path / src / "index"
    write_index(d, source=src, rows=assign_ordinals(rows), files=files)
    return d


def test_public_candidates_are_lane_d_s_public_draw_cut_to_public_windows(tmp_path):
    from cascade.laneb_arch.windows import public_candidates
    from tests.accept.w_hz import helpers as hz

    idx = {"gift_eval_pretrain": _pub_index(tmp_path, "gift_eval_pretrain",
                                            [("alpha", "H", 30, 2000, 1),
                                             ("delta", "D", 20, 1500, 1)]),
           "rmisc": _pub_index(tmp_path, "rmisc", [("beta", "H", 6, 4000, 3)])}

    def reader(row):
        t = np.arange(int(row["length"]), dtype=np.float64)
        k = int(row["ordinal"]) + 1
        return np.stack([10 + c + np.sin(t / (5 + k + c)) for c in range(int(row["n_channels"]))])

    cfg = hz.band_cfg()
    bh = "0x" + "cd" * 32
    a = public_candidates(idx, block_hash=bh, lane_d_cfg=cfg, max_channels=32, n_keep=40,
                          reader=reader)
    b = public_candidates(idx, block_hash=bh, lane_d_cfg=cfg, max_channels=32, n_keep=40,
                          reader=reader)
    assert [w["window_id"] for w in a] == [w["window_id"] for w in b] and len(a) == 40
    assert {w["source"] for w in a} == {"gift_eval_pretrain", "rmisc"}
    assert any(np.ndim(w["history"]) == 2 for w in a)          # RMISC (3, L) windows
    for w in a:
        assert np.shape(w["target"])[-1] == w["h"] and w["band"]
        assert w["pool_series_id"] == f"{w['source']}:{w['series_id']}"
    assert len({w["h"] for w in a}) > 1                        # per-window GIFT bands
    # the subset is lane D's own keep rank at total = n_keep
    from cascade.validator.lane_d import public_draws
    from cascade.validator.lane_d_public import draw_series, keep_public, read_public_windows

    draws = public_draws(cfg, idx, bh)
    allw = [w for d in draws for w in read_public_windows(
        d, index_dir=idx[d["source"]], reader=reader, block_hash=bh, max_channels=32)[0]]
    kept, _ = keep_public(allw, boundary_block_hash=bh, series=draw_series(draws), total=40)
    assert [w["window_id"] for w in kept] == [w["window_id"] for w in a]
    # another settlement's block hash draws another set
    c = public_candidates(idx, block_hash="0x" + "ee" * 32, lane_d_cfg=cfg, max_channels=32,
                          n_keep=40, reader=reader)
    assert [w["window_id"] for w in c] != [w["window_id"] for w in a]
