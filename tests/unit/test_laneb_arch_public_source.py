"""Lane B's public half from lane D's public eval cut (owner 2026-12-29 ~07:45:
"move lane B's whole public scoring to GIFT/rmisc"; "lane B and lane D should
be the same for augmentations"): ``[lane_b_arch] public_source =
"lane_d_cut"``. Torch-free."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cascade.laneb_arch import disguise as DR
from cascade.laneb_arch.config import (
    ArchConfig,
    lane_d_cut,
    load_arch_config,
    public_keep,
)
from cascade.laneb_arch.jobs import Ledger, job_key
from cascade.laneb_arch.pod_job import REPLY_SCHEMA
from cascade.laneb_arch.stats import LazyRows, frozen_row_problem, pack, unpack
from cascade.validator.lane_d_public import PUBLIC_KEEP_TOTAL

from .test_laneb_arch_disguise import _lane_d_indexes, _Mirror, _reader
from .test_laneb_arch_service import CFG, LEVELS, TERMS, FakeProvider, _entry

BH = "0x" + "cd" * 32
KD = "d" * 64


# ── the knob ────────────────────────────────────────────────────────────────


def test_default_is_bench_and_the_knob_parses_and_round_trips(tmp_path):
    assert ArchConfig().public_source == "bench" and not lane_d_cut(ArchConfig())
    assert not lane_d_cut(SimpleNamespace())                       # a test double: bench
    p = tmp_path / "laneb_arch.toml"
    p.write_text('[lane_b_arch]\npublic_source = "lane_d_cut"\npublic_suites = []\n'
                 'aug_guard_mode = "enforce"\npublic_windows = 600\n')
    c = load_arch_config(p)
    assert c.public_source == "lane_d_cut" and lane_d_cut(c) and c.public_suites == ()
    assert load_arch_config(p) == c                                # the loader round-trips
    # lane D's whole kept cut is asked (its keep total), whatever public_windows says
    assert public_keep(c) == PUBLIC_KEEP_TOTAL == 5000
    assert public_keep(replace(c, aug_windows=900)) == PUBLIC_KEEP_TOTAL
    # bench: unchanged
    b = ArchConfig(public_suites=("boom", "time"), public_windows=3000,
                   aug_guard_mode="shadow")
    assert public_keep(b) == 3000


@pytest.mark.parametrize("bad, why", [
    ({"public_source": "gift"}, "public_source must be one of"),
    ({"public_source": "lane_d_cut", "public_suites": ("boom", "time")},
     r"set public_suites = \[\]"),
])
def test_bad_public_sources_are_refused(bad, why):
    with pytest.raises(ValueError, match=why):
        ArchConfig(**bad)


def test_lane_d_cut_lifts_the_bench_only_guard_rules():
    # aug enforce needed the benchmark suites; the lane D cut is a public half too
    with pytest.raises(ValueError, match="needs public_suites"):
        ArchConfig(aug_guard_mode="enforce")
    ArchConfig(aug_guard_mode="enforce", public_source="lane_d_cut")
    # the twins-withheld minimum on public_windows is a bench rule
    with pytest.raises(ValueError, match="needs public_windows"):
        ArchConfig(aug_guard_mode="shadow", public_windows=600)
    ArchConfig(aug_guard_mode="shadow", public_windows=600, public_source="lane_d_cut")


# ── the box's request and the eval host's reply ─────────────────────────────


def _prep():
    from tests.accept.w_hz import helpers as hz

    return SimpleNamespace(lane_d_cfg=hz.band_cfg(), block_hash=BH,
                           pin={"snapshot": "pool_d-x", "sha256": "f" * 64},
                           extra={"max_channels": 32})


def test_the_box_asks_lane_d_s_own_draw_and_keep_and_no_second_parent_set(tmp_path):
    from cascade.laneb_arch.dispatch import Dispatcher, DispatchError, job_fetch_request
    from cascade.validator.lane_d import public_draws
    from cascade.validator.lane_d_public import draw_series

    idx = {k: str(v) for k, v in _lane_d_indexes(tmp_path).items()}
    p = _prep()
    jobs = [{"key": "k1", "entry_digest": "e" * 64}]
    cfg = ArchConfig(public_source="lane_d_cut", aug_guard_mode="shadow",
                     disguise_mode="shadow")
    fake = SimpleNamespace(cfg=SimpleNamespace(public_indexes=idx), rt=SimpleNamespace(cfg=cfg))
    req = Dispatcher.host_request(fake, p, jobs)
    draws = public_draws(p.lane_d_cfg, idx, BH)
    # lane D's settlement draw and keep (lane_d.py: keep_public over draw_series
    # at PUBLIC_KEEP_TOTAL), never the bench suites, never aug_n_keep
    assert req["public"] == {"draws": draws, "series": draw_series(draws),
                             "n_keep": PUBLIC_KEEP_TOTAL}
    assert {d["source"] for d in draws} == {"gift_eval_pretrain", "rmisc"}
    assert "dis_public" not in req                  # the public half IS the parent set
    assert job_fetch_request(req, "k1")["public"] is None
    # the retro still asks its own parents (the same cut, histories cut on the host)
    retro = Dispatcher.host_request(fake, p, [], public=False)
    assert retro["public"] is None and retro["dis_public"]["draws"] == draws
    assert Dispatcher.host_request(fake, p, [{"key": "d", "defence": True}])["public"] is None
    fake.cfg.public_indexes = {}
    with pytest.raises(DispatchError, match="lane D public indexes"):
        Dispatcher.host_request(fake, p, jobs)


def test_the_eval_host_serves_exactly_lane_d_s_kept_windows_whole(tmp_path, monkeypatch):
    """The host's existing lane D branch, asked with lane D's keep total,
    serves the windows lane D keeps (the same ids as the disguise parents
    it cuts for lane B), each with its WHOLE history."""
    from cascade.laneb_arch import host_windows as H
    from cascade.laneb_arch import windows as W
    from cascade.laneb_arch.dispatch import Dispatcher, lazy_public_windows
    from cascade.validator.lane_d import lane_d_config_record, public_draws
    from cascade.validator.lane_d_public import draw_series, keep_public, read_public_windows

    idx = _lane_d_indexes(tmp_path)
    p = _prep()
    draws = public_draws(p.lane_d_cfg, {k: str(v) for k, v in idx.items()}, BH)
    allw = [w for d in draws for w in read_public_windows(
        d, index_dir=idx[d["source"]], reader=_reader, block_hash=BH, max_channels=32)[0]]
    kept, _ = keep_public(allw, boundary_block_hash=BH, series=draw_series(draws),
                          total=PUBLIC_KEEP_TOTAL)
    cfg = ArchConfig(public_source="lane_d_cut")
    fake = SimpleNamespace(cfg=SimpleNamespace(public_indexes={k: str(v) for k, v in
                                                               idx.items()}),
                           rt=SimpleNamespace(cfg=cfg))
    req = Dispatcher.host_request(fake, p, [{"key": "k1", "entry_digest": "e" * 64}])
    req["lane_d"] = lane_d_config_record(p.lane_d_cfg)
    req["jobs"] = []                              # the public half only
    monkeypatch.setattr(W, "load_live_pool", lambda d, c, **kw: ({"sha256": "f" * 64}, {}))
    monkeypatch.setattr(W, "series_meta", lambda d: {})
    out = tmp_path / "o.npz"
    reply = json.loads(json.dumps(H.serve(json.dumps(req).encode(), pool_root=tmp_path,
                                          out=out, mirror=_Mirror(idx))))
    z = np.load(out)
    pub = lazy_public_windows(reply, z)
    assert [w["window_id"] for w in pub] == [w["window_id"] for w in kept]
    full = {w["window_id"]: w for w in kept}
    assert any(np.shape(w["history"])[-1] > DR.PARENT_MAX_HISTORY for w in kept)
    for w in pub:
        assert np.array_equal(w["history"], full[w["window_id"]]["history"])
        assert np.array_equal(w["target"], full[w["window_id"]]["target"], equal_nan=True)
        assert w["pool_series_id"] == f"{w['source']}:{w['series_id']}"
    dis = H.dis_parents({"draws": draws, "series": draw_series(draws),
                         "n_keep": PUBLIC_KEEP_TOTAL, "max_history": DR.PARENT_MAX_HISTORY},
                        public_root=None, mirror=_Mirror(idx), block_hash=BH, max_channels=32)
    assert [w["window_id"] for w in dis] == [w["window_id"] for w in pub]
    z.close()


def test_a_lazy_record_reads_its_arrays_only_when_used(tmp_path):
    from cascade.laneb_arch.host_windows import HistoryCut, lazy_records, split_record

    arrays: dict = {}
    recs = [split_record({"window_id": f"w{i}", "source": "s", "h": 4,
                          "history": np.arange(10.0) + i, "target": np.arange(4.0)},
                         f"p.{i}", arrays) for i in range(3)]
    np.savez(tmp_path / "a.npz", **arrays)
    reads = []

    class Z:
        def __init__(self, z):
            self.z = z

        def __getitem__(self, k):
            reads.append(k)
            return self.z[k]

    with np.load(tmp_path / "a.npz") as z:
        ws = lazy_records(recs, Z(z))
        assert [w["window_id"] for w in ws] == ["w0", "w1", "w2"] and not reads
        assert set(ws[1]) == {"window_id", "source", "h", "history", "target"} and not reads
        assert ws[1].get("h") == 4 and not reads
        assert np.array_equal(ws[1]["history"], np.arange(10.0) + 1) and len(reads) == 1
        assert np.array_equal({**ws[2]}["target"], np.arange(4.0))
        cut = HistoryCut(ws[0], 3)
        assert np.array_equal(cut["history"], [7.0, 8.0, 9.0]) and cut["h"] == 4
        assert cut["history"].base is None                         # a copy, not a view


def test_lazy_forecast_rows_are_the_unpacked_values(tmp_path):
    from cascade.laneb_arch.service import _forecasts, savez_streamed

    rng = np.random.default_rng(0)
    shapes = [(5, 9), (3, 7, 9), (1, 9), (2, 4, 9)]
    qs = [rng.normal(size=s) for s in shapes]
    savez_streamed(tmp_path / "forecasts.npz", [("bar_q", pack(qs)), ("x_q", pack(qs[:2]))])
    with np.load(tmp_path / "forecasts.npz") as z:      # the same npz np.savez writes
        assert np.array_equal(z["bar_q"], pack(qs)) and sorted(z.files) == ["bar_q", "x_q"]
    from cascade.laneb_arch.pod import PodInfraError

    lz, none = _forecasts(tmp_path, shapes, "bar_q", "nope_q", lazy=True)
    # audit 1161 LOW-1: a member that is not these windows is ours, never read whole
    with pytest.raises(PodInfraError, match="never read whole"):
        _forecasts(tmp_path, shapes, "x_q", lazy=True)
    eager = _forecasts(tmp_path, shapes, "bar_q")[0]
    assert isinstance(lz, LazyRows) and none is None and len(lz) == 4
    assert all(np.array_equal(a, b) for a, b in zip(lz, eager, strict=True))
    assert all(np.array_equal(a, b) for a, b in zip(lz, unpack(pack(qs), shapes),
                                                     strict=True))
    sub = lz.take([3, 1])
    assert isinstance(sub, LazyRows) and np.array_equal(sub[0], qs[3])
    assert np.array_equal(sub.take([1])[0], qs[1])
    np.savez_compressed(tmp_path / "c.npz", bar_q=pack(qs))     # not stored: refused
    with pytest.raises(PodInfraError, match="never read whole"):
        _forecasts(tmp_path, shapes, "bar_q", lazy=True, name="c.npz")


# ── a job on the lane D cut ─────────────────────────────────────────────────


def _pub_win(i: int, rng, n: int = 4200, h: int = 16, ds: int = 4):
    t = np.arange(n + h)
    s = 10 + np.sin(t / (5 + i % 7)) + rng.normal(0, 0.1, n + h)
    src = "gift_eval_pretrain" if i % 2 else "rmisc"
    return {"window_id": f"{src}:s{i:04d}:c{n}", "series_id": f"s{i:04d}", "source": src,
            "family": f"ds{i % ds}", "freq": "H", "seasonal_period": 1, "h": h,
            "pool_series_id": f"{src}:s{i:04d}", "history": s[:n], "target": s[n:]}


class _Pod:
    """Forecasts every pushed window around its true target (a memoriser
    entry is perfect on the ORIGINAL public windows only)."""

    def __init__(self, pod, truth, memoriser=(), seen=None):
        self.truth, self.memoriser, self.seen = truth, set(memoriser), seen
        self.req = None

    def push_code(self, bundle, head):
        pass

    def hello(self):
        from cascade.laneb_arch.handshake import HELLO_SCHEMA

        return {"schema": HELLO_SCHEMA, "git_head": "a" * 40, "package_hash": "b" * 64,
                "torch_build": "2.4.1+cu124/cuda-12.4", "gpu_model": "NVIDIA L40S",
                "n_gpus": 1, "credentials": [], "sandbox": "", "mem_limit_mb": 65536}

    def push_dir(self, local, name):
        if name != "req":                 # owner 2026-12-30: the score step's targets
            return
        self.req = Path(local)
        if self.seen is not None:
            self.seen["tr"] = self
        self.spec = json.loads((self.req / "request.json").read_text())
        with np.load(self.req / "histories.npz") as z:
            self.hists = [z[f"h{i}"] for i in range(self.spec["n"])]

    def run_job(self, *, timeout):
        pass

    def pull(self, local):
        local.mkdir(parents=True, exist_ok=True)
        hz = self.spec["horizons"]

        def tgt(i):
            k = hashlib.sha256(np.asarray(self.hists[i], dtype=np.float64).tobytes()).hexdigest()
            got = self.truth.get(k)
            if got is None:                       # a copy: around its own last value
                return np.full(np.atleast_2d(self.hists[i]).shape[:-1] + (hz[i],),
                               float(np.nanmean(self.hists[i][..., -8:])))[
                    (0 if np.ndim(self.hists[i]) == 1 else slice(None))], False
            return np.asarray(got, dtype=np.float64)[..., :hz[i]], k in self.memoriser

        def fc(noise, perfect_on_originals=False, seed=1):
            # one stream per model (as a real pod: a window's forecast never
            # depends on how many windows FOLLOW it in the request)
            rng = np.random.default_rng(seed)
            out = []
            for i in range(self.spec["n"]):
                t, orig = tgt(i)
                e = 0.0 if (perfect_on_originals and orig) else noise
                out.append((np.where(np.isfinite(t), t, 10.0) + rng.normal(0, e + 1e-9, t.shape)
                            )[..., None] + (LEVELS - .5) * .5)
            return out

        bar = fc(0.6)
        ent = fc(0.6, perfect_on_originals=True, seed=2) if self.memoriser else fc(0.05, seed=2)
        arrays = {"bar_q": pack(bar), "entry_q": pack(ent), "base_q": pack(fc(0.3, seed=3))}
        reply = {"schema": REPLY_SCHEMA, "job_key": self.spec["job_key"],
                 "ref": {"ok": True, "walls": [1.0]},
                 "entry": {"ok": True, "wall_ratio": 1.2, "worst_batch_ratio": 1.4,
                           "peak_mb": 900, "report": {"unique_params": 123}},
                 "verify": {"consistency": 1e-4, "graph_state_elements": 120,
                            "ablate": {"all_experts_zero": 0.3,
                                       "blocks.1.ffn": {"experts_permuted": 0.01,
                                                        "router_zero": 0.02}}}}
        if self.spec.get("timestral"):
            # owner 2026-12-30: the pod's own Timestral run on the copies
            ix = self.spec["timestral"]["idx"]
            arrays["tim_q"] = pack(_fake_reference([{"history": self.hists[i], "h": hz[i]}
                                                    for i in ix]))
        (local / "reply.json").write_text(json.dumps(reply))
        np.savez(local / "forecasts.npz", **arrays)


def _cut_ctx(tmp_path, *, cfg, n_pub=120, memoriser=False, lazy=True, n_spare=0):
    from cascade.laneb_arch.host_windows import lazy_records, split_record
    from cascade.laneb_arch.service import Bar, JobContext
    from cascade.shared.lane_b import LaneBState

    from .test_laneb_arch_service import _data

    tmp_path.mkdir(parents=True, exist_ok=True)
    live, _ = _data()
    rng = np.random.default_rng(5)
    pub = [_pub_win(i, rng) for i in range(n_pub)]
    # owner 2027-01-01 (#1175 follow-up): the lane D draw's spare windows (the
    # confirmation's additional parents, as the dispatcher hands them over)
    spare = [_pub_win(i, rng) for i in range(5000, 5000 + int(n_spare))]
    truth = {hashlib.sha256(np.asarray(w["history"], dtype=np.float64).tobytes()).hexdigest():
             w["target"] for w in live + pub + spare}
    memo = ({hashlib.sha256(np.asarray(w["history"], dtype=np.float64).tobytes()).hexdigest()
             for w in pub} if memoriser else set())
    if lazy:                                      # as the dispatcher hands them over
        arrays: dict = {}
        recs = [split_record(w, f"p.{i}", arrays) for i, w in enumerate(pub)]
        crecs = [split_record(w, f"c.{i}", arrays) for i, w in enumerate(spare)]
        np.savez(tmp_path / "reply.npz", **arrays)
        pub = lazy_records(recs, np.load(tmp_path / "reply.npz"))
        spare = lazy_records(crecs, np.load(tmp_path / "reply.npz"))
    ref = tmp_path / "ref"
    ref.mkdir(parents=True, exist_ok=True)
    (ref / "config.json").write_text("{}")
    state = LaneBState()
    ctx = JobContext(state=state, persist=lambda: None, cfg=cfg, terms=TERMS,
                     bar=Bar(lane_d_digest=KD, lane_d_dir=ref, lane_d_context=4096,
                             lane_d_reveal_ts=0),
                     contexts=(4096,), horizon=16, base_moe={}, param_cap=10 ** 6,
                     pyramid_sha256="e" * 64, expected_git_head="a" * 40,
                     expected_package_hash="b" * 64, provider=FakeProvider(),
                     transport=lambda pod: _Pod(pod, truth, memo),
                     code_bundle=lambda: (b"bundle", "a" * 40), live=live, public=pub,
                     block_hash=BH, work=tmp_path,
                     extra={"entry_dir": _entry(tmp_path / "entry"),
                            "disguise_dir": str(tmp_path / "dis"),
                            **({"confirm_public": tuple(spare)} if spare else {})})
    key = job_key(9680400, "1" * 64, KD)
    Ledger(state).ensure(key, hotkey="hk", uid=5, reveal_ts=100, king_kind="lane_d")
    seen: dict = {}
    ctx.transport = lambda pod: _Pod(pod, truth, memo, seen)
    return ctx, key, seen


CUT = replace(CFG, public_source="lane_d_cut", aug_guard_mode="shadow", aug_windows=30,
              aug_min_windows=10, disguise_min_per_family=10, disguise_hidden_k=0)


def _fake_reference(wins):
    """The lane D eval host's Timestral forecasts on the copies (owner
    2026-12-29 ~13:00, host_reference), played as the fake pod plays a copy:
    around its own last value."""
    from cascade.laneb_arch.stats import window_h

    rng = np.random.default_rng(3)
    out = []
    for w in wins:
        h = np.asarray(w["history"], dtype=np.float64)
        hz = window_h(w, 16)
        t = np.full(np.atleast_2d(h).shape[:-1] + (hz,), float(np.nanmean(h[..., -8:])))
        t = t[0] if np.ndim(h) == 1 else t
        out.append((t + rng.normal(0, 0.3, t.shape))[..., None] + (LEVELS - .5) * .5)
    return out


def test_a_lane_d_cut_job_scores_every_kept_window_with_lane_d_s_aug_rules(tmp_path,
                                                                         monkeypatch):
    import cascade.laneb_arch.service as S
    from cascade.validator.lane_d_aug import build_aug_windows

    made = {}
    real_aug = S._aug_windows_lane_d

    def spy(ctx, job, live, mode):
        out = real_aug(ctx, job, live, mode)
        made["aug"] = out
        return out

    monkeypatch.setattr(S, "_aug_windows_lane_d", spy)
    real_dis = DR.build_windows

    def dspy(pool, **kw):
        made["dis_pool"] = list(pool)
        out = real_dis(pool, **kw)
        made["dis"] = out
        return out

    monkeypatch.setattr(DR, "build_windows", dspy)
    cfg = replace(CUT, disguise_mode="enforce")
    ctx, key, seen = _cut_ctx(tmp_path, cfg=cfg)
    assert S.run_job(ctx, key) == "judged"
    row = Ledger(ctx.state).get(key)["row"]
    assert frozen_row_problem(row, TERMS) is None
    json.dumps(row, allow_nan=False)
    spec, hists = seen["tr"].spec, seen["tr"].hists
    pub_hash = {hashlib.sha256(np.asarray(w["history"]).tobytes()).hexdigest():
                w["window_id"] for w in ctx.public}
    in_req = {pub_hash[k] for k in (hashlib.sha256(h.tobytes()).hexdigest() for h in hists)
              if k in pub_hash}
    # the public half is EVERY kept window (public_windows = 24 is not used)
    assert in_req == {w["window_id"] for w in ctx.public} and len(in_req) == 120
    # the aug copies are lane D's own (same builder, same parents, same arrays)
    lane_d = build_aug_windows(list(ctx.public), block_hash=BH, n=30,
                               families=tuple(cfg.aug_families), max_history=4096,
                               levels="history")
    assert [w["window_id"] for w in made["aug"]] == [w["window_id"] for w in lane_d]
    assert len(lane_d) == 30
    for a, b in zip(made["aug"], lane_d, strict=True):
        assert np.array_equal(a["history"], b["history"], equal_nan=True)
        assert np.array_equal(a["target"], b["target"], equal_nan=True)
        assert a["h"] == np.shape(b["target"])[-1] and a["pool_series_id"]
    # twins NOT withheld (lane D's rule): the parents are scored public windows
    parents = {w["parent"] for w in made["aug"]}
    assert parents <= in_req
    assert any(w["aug_family"] == "tsmix" for w in made["aug"])   # partners: the same cut
    # the disguised half: every other kept window, histories cut as the host cuts
    assert {w["window_id"] for w in made["dis_pool"]} == in_req - parents
    assert all(np.shape(w["history"])[-1] == DR.PARENT_MAX_HISTORY for w in made["dis_pool"])
    counts = DR.family_counts(made["dis"], ("tsmix", "tirex"))
    # owner review 2026-12-29: ONE disguise per parent, the parents dealt in turn
    assert counts["tirex"] >= 40 and counts["tsmix"] >= 40
    assert len({w["parent"] for w in made["dis"]}) == len(made["dis"])
    # the fresh launch never re-runs a parent next to its copies
    fresh = spec["fresh"]
    pos_of = {}
    for i, h in enumerate(hists):
        wid = pub_hash.get(hashlib.sha256(h.tobytes()).hexdigest())
        if wid is not None:
            pos_of[i] = wid
    copy_parents = parents | {w["parent"] for w in made["dis"]}
    rerun = set(fresh["decoys"]) | set(fresh["audit"])
    assert rerun and not {pos_of[i] for i in rerun if i in pos_of} & copy_parents
    assert row["n_public"] > 0 and row["passed"] is True


def test_the_memoriser_of_the_lane_d_cut_is_caught_by_the_disguised_half(tmp_path):
    from cascade.laneb_arch.service import run_job

    ctx, key, _ = _cut_ctx(tmp_path / "m", cfg=replace(CUT, disguise_mode="enforce"),
                           memoriser=True)
    assert run_job(ctx, key) == "judged"
    row = Ledger(ctx.state).get(key)["row"]
    assert row["passed"] is False and frozen_row_problem(row, TERMS) is None
    ctx, key, _ = _cut_ctx(tmp_path / "o", cfg=replace(CUT, disguise_mode="off"),
                           memoriser=True)
    assert run_job(ctx, key) == "judged"
    off = Ledger(ctx.state).get(key)["row"]
    # off: the plain lane D cut rewards the memoriser; the disguise is what removes it
    assert off["public_lcbs"]["public"] > row["public_lcbs"]["public"]


def test_lazy_and_eager_public_windows_sign_the_same_row(tmp_path):
    from cascade.laneb_arch.service import run_job

    rows = []
    for lazy in (True, False):
        ctx, key, _ = _cut_ctx(tmp_path / str(lazy), cfg=replace(CUT, disguise_mode="enforce"),
                               lazy=lazy)
        assert run_job(ctx, key) == "judged"
        r = dict(Ledger(ctx.state).get(key)["row"])
        rows.append({k: v for k, v in r.items() if "time" not in k and k != "seconds"})
    assert rows[0] == rows[1]


def test_bench_jobs_keep_every_plain_window_as_a_rerun_candidate():
    from cascade.laneb_arch.service import _rerun_pool

    ordered = [("public", {"window_id": "a"}), ("public", {"window_id": "b"}),
               ("aug", {"window_id": "aug|a|tsmix", "parent": "a"})]
    bench = SimpleNamespace(cfg=ArchConfig())
    cut = SimpleNamespace(cfg=ArchConfig(public_source="lane_d_cut"))
    assert _rerun_pool(bench, ordered, [0, 1], [ordered[2][1]]) == [0, 1]
    assert _rerun_pool(cut, ordered, [0, 1], [ordered[2][1]]) == [1]
    assert _rerun_pool(cut, ordered, [0, 1], []) == [0, 1]


def test_the_box_memory_of_a_lane_d_cut_job_small_run():
    """scripts/laneb_public_cut_memory.py (the real host request / reply /
    npz path against the real host serve in a child, then the real run_job
    with a pod child), small: lazy reading keeps the box well under what
    the public half's arrays alone weigh."""
    import os
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[2]
    env = {**os.environ, "PYTHONPATH": str(root)}
    out = subprocess.run([sys.executable, "-P", str(root / "scripts" /
                                                    "laneb_public_cut_memory.py"), "box",
                          "--public", "400", "--live", "200", "--aug", "40",
                          "--multi-every", "10"],
                         capture_output=True, text=True, env=env, timeout=900, check=True)
    res = json.loads(out.stdout.strip().splitlines()[-1])
    assert res["status"] == "judged" and res["public_windows"] == 400
    assert res["asked_dis_public"] is False
    assert res["public_bytes_mb"] > 60
    # one job's copies + forecasts, never the whole public half joined
    assert res["peak_rss_mb"] - res["baseline_rss_mb"] < res["public_bytes_mb"]
