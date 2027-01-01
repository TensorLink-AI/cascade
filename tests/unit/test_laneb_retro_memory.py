"""2026-12-30 07:43 UTC: the live validator was OOM-killed (anon RSS 5.9 GB on
the 7.9 GB box) scoring a FINISHED lane B disguise retro reply: the pod's
forecasts.npz was 11.3 GB (8 models x 10,627 copies) and the box read every
array whole. The box now reads each model per window from the stored npz
member (``LazyRows`` / ``LazyPick``), so scoring grows box memory by O(one
window), never O(the file); and a reply a killed box already pulled is scored
on the next attempt instead of renting a 3 h replay again (``_retro_rescue``).
Torch-free; small fakes with the same layout."""

from __future__ import annotations

import json
import logging
import shutil
import tracemalloc
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cascade.laneb_arch import disguise as DR
from cascade.laneb_arch.dispatch import _Chunks
from cascade.laneb_arch.service import savez_streamed
from cascade.laneb_arch.stats import LazyPick, LazyRows, check_shape, pack, take, window_shapes
from cascade.shared import disguise as SD

from .test_laneb_arch_disguise import RCFG, REF, TERMS, _chain

H = 96                    # a window's forecast (96, 9): data per window >> its index


def _copies(n: int) -> list[dict]:
    """``2 n`` disguised copies (two families), small histories."""
    rng = np.random.default_rng(5)
    out = []
    for f in ("tsmix", "tirex"):
        for i in range(n):
            hist = 10 + np.sin(np.arange(32) / 5.0 + i) + rng.normal(0, .1, 32)
            tgt = 10 + np.sin(np.arange(32, 32 + H) / 5.0 + i) + rng.normal(0, .1, H)
            out.append({"window_id": f"dis|p{f}{i}|{f}", "parent": f"p{f}{i}",
                        "source": "time", "family": f"d{i % 8}", "aug_family": f, "h": H,
                        "history": hist, "target": tgt, "seasonal_period": 1})
    return out


def _reply(tmp: Path, wins, chain) -> tuple[Path, dict, list]:
    """A retro reply in the pod's layout: ``ref_q`` (the genesis), ``base_q``
    and six kings ``k0..k5`` (the 11.3 GB reply's 8 members), written one
    member at a time; plus the Timestral reference as two stored chunks."""
    st, A, B, C = chain
    out = tmp / "out"
    out.mkdir(parents=True)
    kings = [("k0", A), ("k1", B), ("k2", C)] + [(f"k{i}", f"{i}" * 64) for i in (3, 4, 5)]
    noise = {"ref_q": (0.8, 1), "base_q": (0.5, 9), "k0_q": (0.4, 2), "k1_q": (1.5, 3),
             "k2_q": (0.15, 4), "k3_q": (0.3, 5), "k4_q": (0.3, 6), "k5_q": (0.3, 7)}
    savez_streamed(out / "forecasts.npz",
                   ((k, pack(_fc_h(wins, *v))) for k, v in noise.items()))
    rep = {"schema": "laneb-arch-reply/2", "job_key": "disguise_retro:900",
           "kings": {s: {"ok": True, "audit_n": 4} for s, _d in kings}}
    (out / "reply.json").write_text(json.dumps(rep))
    shapes = window_shapes(wins, H)
    parts = []
    for j, (a, b) in enumerate(((0, len(wins) // 2), (len(wins) // 2, len(wins)))):
        f = tmp / f"tim{j}.npz"
        savez_streamed(f, [("ref_q", pack(_fc_h(wins[a:b], 0.5, 19 + j)))])
        parts.append(LazyRows.open(f, "ref_q", shapes[a:b]))
    return out, rep, [kings, _Chunks(parts)]


def _fc_h(wins, noise, seed):
    from .test_laneb_arch_service import LEVELS

    r = np.random.default_rng(seed)
    return [(np.asarray(w["target"]) + r.normal(0, noise, H))[..., None] + (LEVELS - .5) * .5
            for w in wins]


def test_scoring_a_retro_reply_grows_memory_by_a_window_never_by_the_file(tmp_path):
    wins = _copies(500)                        # 1,000 copies, 8 models
    chain = _chain()
    out, rep, (kings, tim) = _reply(tmp_path, wins, chain)
    size = (out / "forecasts.npz").stat().st_size
    one_model = size / 8
    st = chain[0]
    # warm the lazy imports (lane D's scorer, the bootstrap) outside the count
    w0, (o0, r0, (k0, t0)) = wins[:40], _reply(tmp_path / "warm", wins[:40], chain)
    f0, b0 = DR.retro_forecasts(o0, r0, w0, k0, horizon=H, genesis=REF)
    DR.replay(st, cfg=replace(RCFG, disguise_min_per_family=1), terms=TERMS, genesis=REF,
              windows=w0, forecasts=f0, base_q=b0, horizon=H, seed="t", ref_q=t0)
    tracemalloc.start()
    try:
        base, _ = tracemalloc.get_traced_memory()
        fc, base_q = DR.retro_forecasts(out, rep, wins, kings, horizon=H, genesis=REF)
        assert all(isinstance(v, LazyRows) for v in fc.values())   # nothing read whole
        groups = DR.groups_of(wins, ("tsmix", "tirex"))
        idx = list(range(len(wins)))
        fams = DR.family_halves(wins, idx, fc[REF], fc[kings[0][1]], tim, cfg=RCFG,
                                horizon=H, families=groups)
        _, peak_score = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        got = DR.replay(st, cfg=RCFG, terms=TERMS, genesis=REF, windows=wins, forecasts=fc,
                        base_q=base_q, horizon=H, seed="t", ref_q=tim)
        _, peak_replay = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert sorted(fams) == ["tirex", "tsmix"] and fams["tsmix"].x.size == 500
    assert got["state"] == SD.COMPLETE
    # O(window): far below ONE model's array (a whole read is >= 8 of them)
    assert peak_score - base < 0.25 * one_model, (peak_score - base, one_model)
    assert peak_replay - base < 0.5 * one_model, (peak_replay - base, one_model)


def test_the_lazy_reply_scores_exactly_as_the_whole_read(tmp_path):
    wins = _copies(60)
    chain = _chain()
    out, rep, (kings, tim) = _reply(tmp_path, wins, chain)
    fc, base_q = DR.retro_forecasts(out, rep, wins, kings, horizon=H, genesis=REF)
    whole = {k: [np.asarray(q) for q in v] for k, v in fc.items()}
    tim_whole = [np.asarray(q) for q in tim]
    a = DR.replay(chain[0], cfg=RCFG, terms=TERMS, genesis=REF, windows=wins, forecasts=fc,
                  base_q=base_q, horizon=H, seed="t", ref_q=tim)
    b = DR.replay(chain[0], cfg=RCFG, terms=TERMS, genesis=REF, windows=wins,
                  forecasts=whole, base_q=None, horizon=H, seed="t", ref_q=tim_whole)
    assert a == b


def test_a_reply_that_cannot_be_read_lazily_is_ours_never_read_whole(tmp_path):
    wins = _copies(20)
    out = tmp_path / "out"
    out.mkdir()
    np.savez_compressed(out / "forecasts.npz", ref_q=pack(_fc_h(wins, 0.5, 1)))
    with pytest.raises(ValueError, match="never read whole"):
        DR.retro_forecasts(out, {"kings": {}}, wins, [], horizon=H, genesis=REF)


def test_chunks_and_picks_stay_lazy(tmp_path):
    wins = _copies(10)
    chain = _chain()
    _out, _rep, (_kings, tim) = _reply(tmp_path, wins, chain)
    pick = take(tim, [3, 1, 15])
    assert isinstance(pick, LazyPick) and len(pick) == 3
    assert check_shape(pick, window_shapes([wins[i] for i in (3, 1, 15)], H), "ref") is pick
    assert np.array_equal(pick[2], tim[15]) and isinstance(take(pick, [0]), LazyPick)


# ── the rescue of a pulled reply (no second pod run) ───────────────────────


def _entry_kings(tmp: Path, digests):
    from cascade.laneb_arch.artifact import check_entry

    from .test_laneb_arch_service import CFG, _entry

    out = []
    for i, d in enumerate(digests):
        kd = _entry(tmp / f"e{i}")
        out.append((f"k{i}", d, kd, check_entry(kd, CFG, param_cap=10 ** 12,
                                                contexts=(4096,))))
    return out


def _rescue_setup(tmp_path, monkeypatch):
    from .test_laneb_arch_disguise import _disp
    from .test_laneb_arch_service import _ctx as _svc_ctx

    v, d, (A, B, C) = _disp(tmp_path / "v", "enforce")
    d.rt = SimpleNamespace(cfg=replace(d.rt.cfg, disguise_min_per_family=20),
                           state_dir=d.rt.state_dir)
    DR.begin(v.state, settlement=900, genesis=REF)
    wins = _copies(40)
    kings = _entry_kings(tmp_path / "kings", [A, B, C])
    ctx, _key, _ = _svc_ctx(tmp_path / "svc")
    # audit 1161 LOW-3: the saved reference is checked against the pin
    import hashlib

    pin = {**d.rt.cfg.reference, "config_sha256": hashlib.sha256(
        (ctx.bar.lane_d_dir / "config.json").read_bytes()).hexdigest()}
    d.rt = SimpleNamespace(cfg=replace(d.rt.cfg, reference=pin), state_dir=d.rt.state_dir)
    pb = SimpleNamespace(boundary=900, block_hash="0x" + "a" * 64, terms=TERMS,
                         lane_d_cfg=SimpleNamespace(horizon=H, contexts=(4096,)),
                         bar=SimpleNamespace(lane_d_dir=ctx.bar.lane_d_dir))
    seed = DR.seed_of(pb.block_hash, 900, "retro_order")
    saved = Path(d.cfg.work_dir) / "laneb_disguise_retro_abc123"
    got = DR.retro_request(saved / "req", key="disguise_retro:900", windows=wins,
                           kings=[(s, kd, a) for s, _d, kd, a in kings], ctx=ctx,
                           ref_dir=ctx.bar.lane_d_dir, seed=seed)
    ordered = got["order"]
    (saved / "out").mkdir()
    noise = {"ref_q": (0.8, 1), "k0_q": (0.4, 2), "k1_q": (1.5, 3), "k2_q": (0.15, 4)}
    savez_streamed(saved / "out" / "forecasts.npz",
                   ((k, pack(_fc_h(ordered, *nz))) for k, nz in noise.items()))
    (saved / "out" / "reply.json").write_text(json.dumps(
        {"schema": "laneb-arch-reply/2", "job_key": "disguise_retro:900",
         "kings": {s: {"ok": True, "audit_n": 3} for s, *_r in kings}}))
    calls = {"prepare": [], "reference": 0}
    d.prepare = lambda b, chain, force=False: calls["prepare"].append(b) or pb
    d.chain_factory = lambda: None
    d.job_context = lambda *a, **k: ctx
    d._retro_build = lambda p, crowns, ref: {"wins": wins, "hidden": None, "commitment": None,
                                            "kings": kings, "crash": {}, "keep": set()}

    def reference(ws, h, r=""):
        calls["reference"] += 1
        return _fc_h(ws, 0.5, 19)

    d.host = SimpleNamespace(reference=reference)
    d.provider = SimpleNamespace(rent=lambda **kw: pytest.fail("the rescue never rents"))
    crowns = DR.crown_chain(v.state, genesis=REF)
    return v, d, saved, crowns, calls


def test_a_pulled_reply_is_scored_after_a_restart_without_a_pod(tmp_path, monkeypatch):
    v, d, saved, crowns, calls = _rescue_setup(tmp_path, monkeypatch)
    out = d._retro_run(SimpleNamespace(boundary=2700), v.state, crowns, REF)
    assert out["state"] == SD.COMPLETE and out["rescued_from"] == str(saved)
    assert calls == {"prepare": [900], "reference": 1}
    assert [s["challenger"] for s in out["steps"]] and set(out["run_checks"]) >= {
        c["challenger"] for c in crowns}
    assert not (Path(d.cfg.work_dir) / "retro_entries").exists()
    assert saved.is_dir()                       # kept until the run is decided


def test_a_saved_request_that_differs_is_rejected_and_never_scored(tmp_path, monkeypatch,
                                                                  caplog):
    v, d, saved, crowns, calls = _rescue_setup(tmp_path, monkeypatch)
    w = saved / "req" / "kings" / "k1" / "weights.safetensors"
    data = w.read_bytes()
    w.unlink()                                  # a hardlink: never edit the source
    w.write_bytes(data[:-1] + b"\x01")
    with caplog.at_level(logging.ERROR):
        assert d._retro_rescue(v.state, crowns, REF) is None
    assert "laneb_disguise_retro_rescue_rejected" in caplog.text and "kings/" in caplog.text
    assert calls["reference"] == 0
    assert d._retro_rescue(v.state, crowns, REF) is None and calls["prepare"] == [900]


def test_no_rescue_outside_a_testing_enforce_run_or_before_its_start(tmp_path, monkeypatch):
    v, d, saved, crowns, calls = _rescue_setup(tmp_path, monkeypatch)
    rec = DR.run_record(v.state)
    rec["started_at"] = 1800                    # the saved reply predates this run
    assert d._retro_rescue(v.state, crowns, REF) is None and calls["prepare"] == []
    rec["started_at"] = 900
    rec["state"] = DR.DECIDED
    assert d._retro_rescue(v.state, crowns, REF) is None and calls["prepare"] == []
    rec["state"] = DR.TESTING
    shutil.rmtree(saved / "out")
    assert d._retro_rescue(v.state, crowns, REF) is None and calls["prepare"] == []


def test_same_request_ignores_zip_timestamps_and_catches_any_window(tmp_path):
    from .test_laneb_arch_service import _ctx as _svc_ctx

    ctx, _key, _ = _svc_ctx(tmp_path / "svc")
    wins = _copies(10)

    def build(dst, ws):
        DR.retro_request(dst, key="disguise_retro:900", windows=ws, kings=[], ctx=ctx,
                         ref_dir=ctx.bar.lane_d_dir, seed=7)

    build(tmp_path / "a", wins)
    build(tmp_path / "b", wins)
    assert DR.same_request(tmp_path / "a", tmp_path / "b") == ""
    other = [dict(w) for w in wins]
    other[3]["history"] = other[3]["history"] + 1e-12
    build(tmp_path / "c", other)
    assert DR.same_request(tmp_path / "a", tmp_path / "c") == "histories.npz differs"
