"""The raw share of the disguised public half (owner 2026-12-31 ~00:20 UTC, "we
should add some % of real public data"; ``disguise_raw_share`` in [lane_d] and
[lane_b_arch], cascade/shared/disguise.py THE RAW SHARE): the split is drawn
from the block hash, the same for every model, per window, honoured to the
nearest achievable share, 0.0 = the all-disguised rule unchanged, never the
retro. Torch-free: synthetic windows and scores."""

from __future__ import annotations

import dataclasses
import json
import math
import tomllib
from pathlib import Path

import numpy as np
import pytest

from cascade.eval.bootstrap import clamped_log_ratios
from cascade.shared import disguise as D
from cascade.validator import lane_d_disguise as LD

from .test_lane_d_disguise import _cfg, _dis, _pub

REPO = Path(__file__).resolve().parents[2]
HASH = "0x" + "44" * 32


# ── the shared split ────────────────────────────────────────────────────────


@pytest.mark.parametrize("ok", [0, 0.0, 0.1, 0.2, 0.999])
def test_the_share_is_a_number_in_0_1(ok):
    assert D.check_raw_share(ok) == float(ok)


@pytest.mark.parametrize("bad", [1.0, -0.1, 1, True, "0.1", float("nan"), None])
def test_a_bad_share_is_refused(bad):
    with pytest.raises(ValueError, match="disguise_raw_share"):
        D.check_raw_share(bad)


def test_the_raw_draw_is_the_block_hash_s_and_order_free():
    ids = [f"rmisc:s{i}:400:h64" for i in range(50)]
    a = D.raw_order(ids, HASH)
    assert a == D.raw_order(list(reversed(ids)) + ids[:5], HASH)       # order, repeats
    assert sorted(a) == sorted(ids)
    assert a != D.raw_order(ids, "0x" + "45" * 32)                     # another boundary
    assert a == sorted(ids, key=lambda p: D.raw_rank(HASH, p))
    # salted apart from the copies' parent rank
    from cascade.validator.lane_d_aug import parent_rank

    assert a != sorted(ids, key=lambda p: parent_rank(HASH, p))


def test_lane_b_raw_count_rounds_the_share_of_the_parents():
    assert D.raw_count(100, 0.0) == 0 and D.raw_count(0, 0.5) == 0
    assert D.raw_count(100, 0.1) == 10 and D.raw_count(95, 0.1) == 10   # 9.5 -> 10
    assert D.raw_count(94, 0.1) == 9 and D.raw_count(3, 0.999) == 3


def _groups(n_par=60, fams=("a", "b", "c"), skip=()):
    by, parent = {}, {}
    for f in fams:
        for i in range(n_par):
            if (i, f) in skip:
                continue
            c = f"aug|p{i}|{f}"
            by.setdefault(f, []).append(c)
            parent[c] = f"p{i}"
    return by, parent


def test_raw_split_at_zero_is_exactly_the_equal_count_selection():
    by, parent = _groups(skip={(3, "a"), (7, "b")})
    rank = {c: D.raw_rank(HASH, c) for cs in by.values() for c in cs}
    want = D.equal_family_ids(by, ("a", "b", "c"), rank=rank.get, min_per_family=5)
    got = D.raw_split(D.raw_order(parent.values(), HASH), by, ("a", "b", "c"), parent,
                      share=0.0, rank=rank.get, min_per_family=5)
    assert got == ([], want)


@pytest.mark.parametrize("share", [0.05, 0.1, 0.2, 0.37])
def test_raw_split_picks_the_k_nearest_the_share(share):
    fams = ("a", "b", "c")
    by, parent = _groups(skip={(3, "a"), (7, "b"), (11, "c")})
    rank = {c: D.raw_rank(HASH, c) for cs in by.values() for c in cs}
    order = D.raw_order(parent.values(), HASH)
    raw, keep = D.raw_split(order, by, fams, parent, share=share, rank=rank.get,
                            min_per_family=5)
    assert raw == order[:len(raw)]
    assert not {parent[c] for f in fams for c in keep[f]} & set(raw)
    assert len({len(keep[f]) for f in fams}) == 1                        # equal counts

    def s_of(k):
        rest = {f: [c for c in by[f] if parent[c] not in set(order[:k])] for f in fams}
        kk = D.equal_family_ids(rest, fams, rank=rank.get, min_per_family=5)
        return None if kk is None else k / (k + sum(len(v) for v in kk.values()))

    got = len(raw) / (len(raw) + sum(len(v) for v in keep.values()))
    best = min(abs(s - share) for s in (s_of(k) for k in range(len(order) + 1))
               if s is not None)
    assert abs(got - share) == pytest.approx(best, abs=1e-15)          # brute force
    assert abs(got - share) <= 4 / (len(raw) + sum(len(v) for v in keep.values()))


def test_raw_split_is_none_when_no_k_keeps_the_floor():
    by, parent = _groups(n_par=6)
    rank = {c: c for cs in by.values() for c in cs}
    assert D.raw_split(D.raw_order(parent.values(), HASH), by, ("a", "b", "c"), parent,
                       share=0.5, rank=rank.get, min_per_family=7) is None


# ── config: both lanes, the loader parse and round trip ─────────────────────


def test_lane_d_knob_parses_through_the_chain_loader_and_round_trips():
    from cascade.shared.config.lane_d import LaneDConfig, parse_lane_d
    from cascade.shared.config.loader import load_chain_config
    from cascade.validator.lane_d import _params, lane_d_config_from_record, lane_d_config_record

    assert LaneDConfig().disguise_raw_share == 0.0
    raw = tomllib.loads((REPO / "chain.toml").read_text(encoding="utf-8"))
    assert load_chain_config(raw=raw).lane_d.disguise_raw_share == 0.0
    for v in (0.1, 0.25):
        raw.setdefault("lane_d", {})["disguise_raw_share"] = v
        assert load_chain_config(raw=raw).lane_d.disguise_raw_share == v
    raw["lane_d"]["disguise_raw_share"] = 0           # a TOML int
    assert load_chain_config(raw=raw).lane_d.disguise_raw_share == 0.0
    for bad in (1.0, -0.2, "10%"):
        with pytest.raises(ValueError, match="disguise_raw_share"):
            parse_lane_d({"public_weight": 0.8, "disguise_raw_share": bad})
    # main-only: never in the judge request (an older eval host refuses an
    # unknown field) nor in the signed params
    off = parse_lane_d({"public_weight": 0.8})
    on = parse_lane_d({"public_weight": 0.8, "disguise_raw_share": 0.1})
    assert on.disguise_raw_share == 0.1
    assert lane_d_config_record(off) == lane_d_config_record(on)
    assert "disguise_raw_share" not in lane_d_config_record(on)
    assert lane_d_config_from_record(lane_d_config_record(on)) == off
    assert _params(off) == _params(on)


def test_lane_b_knob_parses_from_the_file_and_round_trips(tmp_path):
    from cascade.laneb_arch.config import ArchConfig, load_arch_config

    assert ArchConfig().disguise_raw_share == 0.0
    p = tmp_path / "laneb_arch.toml"
    p.write_text("[lane_b_arch]\ndisguise_raw_share = 0.1\n")
    got = load_arch_config(p)
    assert got.disguise_raw_share == 0.1
    p.write_text(f"[lane_b_arch]\ndisguise_raw_share = {json.dumps(got.disguise_raw_share)}\n")
    assert load_arch_config(p) == got
    for bad in ("1.0", "-0.1", '"0.1"', "true"):
        p.write_text(f"[lane_b_arch]\ndisguise_raw_share = {bad}\n")
        with pytest.raises(ValueError, match="disguise_raw_share"):
            load_arch_config(p)


# ── lane D: the signed half ─────────────────────────────────────────────────


def _scored(pub, levels, nan=()):
    """``pub`` with every digest's REAL public rows (``levels[dg]`` x a base)."""
    scores = {}
    for dg, lv in levels.items():
        scores[dg] = {"rmisc": [{"window_id": w["window_id"], "family": w["family"],
                                 "crps": None if dg in nan else lv * (1.5 + 0.02 * i),
                                 "mase": None if dg in nan else lv * (1.5 + 0.02 * i)}
                                for i, w in enumerate(pub["windows"])]}
    return {**pub, "scores": scores}


def _report_of(dp, digests):
    """The report blocks our audit and a released checker read."""
    from cascade.validator.lane_d import _public_arrays

    rows = []
    for w in dp["windows"]:
        for dg in sorted(digests):
            c, m = _public_arrays(dp, dg)
            i = dp["_pos"][w["window_id"]]
            rows.append({"window_id": w["window_id"], "digest": dg, "crps": float(c[i]),
                         "mase": float(m[i])})
    return {"public": {"rows": rows},
            "extensions": {"disguise": LD.extension_record(dp, _cfg())}}


def test_lane_d_share_zero_is_the_all_disguised_half_unchanged():
    pub = _scored(_pub(48), {"k": 1.0, "e": 0.9})
    dis = _dis(pub, {"k": 1.0, "e": 0.9})
    a = LD.disguised_pub(pub, dis, cfg=_cfg(), block_hash=HASH, digests=["e", "k"])
    b = LD.disguised_pub(pub, dis, cfg=_cfg(disguise_raw_share=0.0), block_hash=HASH,
                         digests=["e", "k"])
    assert a["_raw"] == [] and all(w["window_id"].startswith("aug|") for w in a["windows"])
    for k in ("windows", "scores", "dropped", "cells", "disguise", "_pos"):
        assert a[k] == b[k], k
    assert "raw" not in a["disguise"]
    assert LD.extension_record(a, _cfg()) == LD.extension_record(b, _cfg())
    assert "raw" not in LD.extension_record(a, _cfg())
    copies, why = LD.select_copies(dis, ["e", "k"], cfg=_cfg(), block_hash=HASH, pub=pub)
    assert why == "" and [c["window_id"] for c in a["_copies"]] == \
        [c["window_id"] for c in copies]


@pytest.mark.parametrize("share", [0.1, 0.2])
def test_lane_d_raw_windows_are_signed_as_their_real_rows(share):
    from cascade.validator.lane_d import _public_arrays

    pub = _scored(_pub(48), {"k": 1.0, "e": 0.9})
    dis = _dis(pub, {"k": 1.0, "e": 0.9})
    cfg = _cfg(disguise_raw_share=share)
    dp = LD.disguised_pub(pub, dis, cfg=cfg, block_hash=HASH, digests=["e", "k"])
    raw, copies = dp["_raw"], dp["_copies"]
    n = len(raw) + len(copies)
    assert raw and raw == sorted(D.raw_order([w["window_id"] for w in pub["windows"]],
                                             HASH)[:len(raw)])
    # per window: raw windows are the share of the half's windows (nearest)
    assert abs(len(raw) / n - share) <= 4 / n
    assert not {c["parent"] for c in copies} & set(raw)
    assert [w["window_id"] for w in dp["windows"]] == sorted(raw + [c["window_id"]
                                                                    for c in copies])
    # a raw parent is judged, never dropped; every other parent is
    gone = {x["window_id"] for x in dp["dropped"]["rmisc"]}
    assert not gone & set(raw) and gone == {w["window_id"] for w in pub["windows"]} - set(raw)
    # the raw rows ARE the eval host's real scores (the same for both models)
    real = {r["window_id"]: r for r in pub["scores"]["e"]["rmisc"]}
    c, m = _public_arrays(dp, "e")
    for wid in raw:
        i = dp["_pos"][wid]
        assert (c[i], m[i]) == (real[wid]["crps"], real[wid]["mase"])
    # the verdict's statistic: the checker's clamped log-ratio on every row,
    # Timestral units on the copies, the real log-ratio on the raw windows
    x = clamped_log_ratios(*_public_arrays(dp, "k"), *_public_arrays(dp, "e"), floor=0.5)
    ri = [dp["_pos"][w] for w in raw]
    assert np.allclose(x[ri], math.log(1.0 / 0.9), atol=1e-12)
    ci = [dp["_pos"][cp["window_id"]] for cp in copies]
    want = D.timestral_x(LD.arrays(dis, "k", copies), LD.arrays(dis, "e", copies),
                         LD.arrays(dis, LD.floor_digest(cfg), copies))
    assert np.array_equal(x[ci], want)
    # the record and our own audit
    ext = LD.extension_record(dp, cfg)
    assert ext["raw"]["window_ids"] == raw and ext["raw"]["share"] == share
    assert ext["real"]["window_ids"] == [cp["window_id"] for cp in copies]
    assert dp["disguise"]["raw"] == len(raw)
    assert D.encoded_rows_problems(_report_of(dp, ["e", "k"])) == []
    # the shadow record's per-group gains carry the raw group
    labels = dp["_labels"]
    assert labels.count(D.RAW_FAMILY) == len(raw) and len(labels) == n
    # deterministic, and the same split whatever the digest order
    dp2 = LD.disguised_pub(pub, dis, cfg=cfg, block_hash=HASH, digests=["k", "e"])
    assert dp2["_raw"] == raw and dp2["windows"] == dp["windows"]
    # another boundary draws other raw parents
    dp3 = LD.disguised_pub(pub, dis, cfg=cfg, block_hash="0x" + "46" * 32,
                           digests=["e", "k"])
    assert dp3["_raw"] != raw


def test_lane_d_a_bars_unscored_raw_window_is_its_loss_and_never_a_stall():
    from cascade.validator.lane_d import _public_arrays

    pub = _scored(_pub(48), {"k": 1.0, "e": 0.9}, nan=("k",))
    dis = _dis(pub, {"k": 1.0, "e": 0.9})
    cfg = _cfg(disguise_raw_share=0.2)
    dp = LD.disguised_pub(pub, dis, cfg=cfg, block_hash=HASH, digests=["e", "k"],
                          bars=("k",))
    raw = dp["_raw"]
    assert dp["_raw_blamed"] == {"k": raw} and dp["_blamed"]["k"] == len(raw)
    x = clamped_log_ratios(*_public_arrays(dp, "k"), *_public_arrays(dp, "e"), floor=0.5)
    assert np.all(x[[dp["_pos"][w] for w in raw]] == pytest.approx(math.log(2.0)))
    # the guards' real view keeps the king's real (missing) scores
    assert _public_arrays(dp["_real_view"], "k") is False
    rep = _report_of(dp, ["e", "k"])
    assert D.encoded_rows_problems(rep) == []
    bad = json.loads(json.dumps(rep))
    r0 = next(r for r in bad["public"]["rows"] if r["digest"] == "k" and r["window_id"] == raw[0])
    r0["crps"] = r0["mase"] = 1e-3                     # a blamed row that wins
    assert any("does not lose" in p for p in D.encoded_rows_problems(bad))
    # a member's own unscored raw window is its fault (as on the drawn half)
    pub2 = _scored(_pub(48), {"k": 1.0, "e": 0.9}, nan=("e",))
    dp2 = LD.disguised_pub(pub2, dis, cfg=cfg, block_hash=HASH, digests=["e", "k"],
                           bars=("k",))
    assert _public_arrays(dp2, "e") is False


def test_lane_d_a_missing_raw_row_is_the_eval_host_s():
    from cascade.validator.lane_d import LaneDPublicError

    pub = _scored(_pub(48), {"k": 1.0, "e": 0.9})
    dis = _dis(pub, {"k": 1.0, "e": 0.9})
    pub["scores"]["e"]["rmisc"] = pub["scores"]["e"]["rmisc"][:3]
    with pytest.raises(LaneDPublicError, match="raw window"):
        LD.disguised_pub(pub, dis, cfg=_cfg(disguise_raw_share=0.2), block_hash=HASH,
                         digests=["e", "k"])


def test_lane_d_the_retro_and_the_floor_never_take_the_share():
    """The one-time retro (already applied in both lanes) and the floor
    diagnostic select through :func:`select_copies`, which has no share."""
    import inspect

    pub = _scored(_pub(48), {"k": 1.0, "e": 0.9})
    dis = _dis(pub, {"k": 1.0, "e": 0.9})
    a = LD.select_copies(dis, ["e", "k"], cfg=_cfg(), block_hash=HASH, pub=pub)
    b = LD.select_copies(dis, ["e", "k"], cfg=_cfg(disguise_raw_share=0.3), block_hash=HASH,
                         pub=pub)
    assert a == b and a[1] == "" and a[0]
    assert "raw_share" not in inspect.signature(LD.select_copies).parameters
    src = inspect.getsource(LD.run_retro) + inspect.getsource(LD.replay)
    assert "raw_share" not in src and "select_split" not in src


# ── lane B: the split in the disguised stat ─────────────────────────────────


def _pool(n=60):
    rng = np.random.default_rng(1)
    out = []
    for i in range(n):
        t = np.arange(200 + 16, dtype=np.float64)
        y = 10 + np.sin(t / 5.0 + i) + rng.normal(0, .1, t.size)
        out.append({"window_id": f"gift:s{i}:200:h16", "series_id": f"s{i}",
                    "source": "gift", "family": f"d{i % 3}", "freq": "H", "h": 16,
                    "seasonal_period": 1, "history": y[:200], "target": y[200:]})
    return out


def _bw(pool, share=None, per_family=0):
    from cascade.laneb_arch import disguise as DR

    kw = {} if share is None else {"raw_share": share}
    return DR.build_windows(pool, taken=set(), seed=7, block_hash=HASH, settlement=900,
                            families=("tsmix", "tirex"), per_family=per_family, horizon=16,
                            **kw)


def _same(a, b):
    assert [w["window_id"] for w in a] == [w["window_id"] for w in b]
    for x, y in zip(a, b, strict=True):
        assert np.array_equal(x["history"], y["history"])
        assert np.array_equal(x["target"], y["target"])


def test_lane_b_share_zero_builds_exactly_today_s_copies():
    pool = _pool()
    _same(_bw(pool), _bw(pool, 0.0))
    assert not any(w["aug_family"] == D.RAW_FAMILY for w in _bw(pool, 0.0))


@pytest.mark.parametrize("share", [0.1, 0.2])
def test_lane_b_raw_parents_are_scored_on_themselves(share):
    from cascade.laneb_arch import disguise as DR

    pool = _pool()
    out = _bw(pool, share)
    raw = [w for w in out if w["aug_family"] == D.RAW_FAMILY]
    assert len(raw) == D.raw_count(len(pool), share)
    parents = [w["parent"] for w in out]
    assert len(parents) == len(set(parents))                     # one window per parent
    by = {w["window_id"]: w for w in pool}
    for w in raw:
        p = by[w["parent"]]
        assert w["window_id"] == f"dis|{w['parent']}|raw"
        assert np.array_equal(w["history"], p["history"])
        assert np.array_equal(w["target"], p["target"])
    want = set(D.raw_order(by, HASH)[:len(raw)])
    assert {w["parent"] for w in raw} == want                    # the block hash's draw
    assert DR.groups_of(out, ("tsmix", "tirex")) == ("tsmix", "tirex", D.RAW_FAMILY)
    _same(out, _bw(list(reversed(pool)), share))                 # deterministic
    # capped like a family
    assert len([w for w in _bw(pool, 0.5, per_family=4) if w["aug_family"] == "raw"]) == 4


def _half(x, n_cl=10):
    from cascade.laneb_arch.stats import HalfScores

    x = np.asarray(x, dtype=np.float64)
    return HalfScores(x, [f"c{i % n_cl}" for i in range(x.size)], 0, 0, "timestral")


def test_lane_b_the_raw_group_carries_exactly_the_share():
    from cascade.laneb_arch import disguise as DR

    rng = np.random.default_rng(3)
    live = _half(0.02 + rng.normal(0, 0.01, 200))
    fams = {"tsmix": _half(0.01 + rng.normal(0, 0.01, 90)),
            "tirex": _half(0.03 + rng.normal(0, 0.01, 90))}
    raw = _half(0.10 + rng.normal(0, 0.01, 20))
    plain = DR.disguised_stat(live, fams, w=0.8, alpha=0.05, B=300, seed="s")
    assert DR.disguised_stat(live, fams, w=0.8, alpha=0.05, B=300, seed="s",
                             raw_share=0.1) == plain           # no raw group: unchanged
    st = DR.disguised_stat(live, {**fams, "raw": raw}, w=0.8, alpha=0.05, B=300, seed="s",
                           raw_share=0.1)
    m = {f: float(np.mean(h.x)) for f, h in {**fams, "raw": raw}.items()}
    assert st["pub_point"] == pytest.approx(0.1 * m["raw"] + 0.45 * (m["tsmix"] + m["tirex"]),
                                            abs=1e-15)
    assert plain["pub_point"] == pytest.approx(0.5 * (m["tsmix"] + m["tirex"]), abs=1e-15)
    assert DR.group_weights(("raw", "tirex", "tsmix"), 0.1).tolist() == [0.1, 0.45, 0.45]
    assert DR.group_weights(("tirex", "tsmix"), 0.1) is None
    with pytest.raises(ValueError):
        DR.group_weights(("raw", "tsmix"), 0.0)                # raw windows need a share
    with pytest.raises(ValueError):
        DR.group_weights(("raw",), 0.1)


def test_lane_b_judge_exempts_the_raw_group_from_the_copy_floor():
    from cascade.laneb_arch import disguise as DR
    from cascade.laneb_arch.config import ConsensusTerms
    from cascade.laneb_arch.stats import JobFailed

    terms = ConsensusTerms(gain_margin=0.01, alpha=0.05, tau_domain=0.01, tau_public=0.05,
                           min_target_windows=20, min_target_clusters=4, bootstrap_B=300)
    rng = np.random.default_rng(5)
    live = _half(0.05 + rng.normal(0, 0.002, 300))
    fams = {"tsmix": _half(0.05 + rng.normal(0, 0.002, 120)),
            "tirex": _half(0.05 + rng.normal(0, 0.002, 120)),
            "raw": _half(0.05 + rng.normal(0, 0.002, 12))}
    groups = ("tsmix", "tirex", "raw")
    v, st = DR.judge_disguised(live, fams, terms, seed="s", public_weight=0.8,
                               families=groups, min_per_family=100, margin=0.03,
                               raw_share=0.1)
    assert v.passed and v.n_public == 252 and st["by_family"]["raw"][0] == 12
    fams["tirex"] = _half(rng.normal(0.05, 0.002, 50))
    with pytest.raises(JobFailed, match="disguise_short"):
        DR.judge_disguised(live, fams, terms, seed="s", public_weight=0.8, families=groups,
                           min_per_family=100, raw_share=0.1)


def test_lane_d_and_b_knobs_are_the_same_rule():
    from cascade.laneb_arch.config import ArchConfig, config_problems
    from cascade.shared.config.lane_d import LaneDConfig

    assert LaneDConfig().disguise_raw_share == ArchConfig().disguise_raw_share == 0.0
    with pytest.raises(ValueError, match="disguise_raw_share"):
        dataclasses.replace(ArchConfig(), disguise_raw_share=1.0)
    assert config_problems(ArchConfig(disguise_raw_share=0.1)) == []
