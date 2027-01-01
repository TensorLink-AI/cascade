"""Owner 2027-01-01 (#1175 follow-up): the crown-integrity CONFIRMATION draw is
ADDITIONAL evidence, never carved out of the verdict, in both lanes. Its
parents are the settlement's SPARE lane D public windows
(:func:`cascade.shared.crown_integrity.spare_ids`: drawn windows the keep
rule left out, none of a kept series, one per series, ``sha256(block hash |
confirm tag | window id)`` rank, at most ``confirm_max_parents``), so the
verdict's copies, parents and groups are the same with the confirmation on
or off. Numpy only; the private transforms are toys
(tests/unit/aug_private_fixture.py)."""

from __future__ import annotations

import hashlib
from dataclasses import replace

import numpy as np
import pytest

from cascade.shared import aug_registry as R
from cascade.shared import crown_integrity as CI
from cascade.shared import disguise_hidden as HD

from .aug_private_fixture import SALT, write_private_wide

BH = "0x" + "5a" * 32
VAL = {"validation_sha256": "ab" * 32}


def _meta(n_series=30, per=3, src="rmisc"):
    """Drawn-window metadata: ``per`` windows of each of ``n_series`` series."""
    return [{"window_id": f"{src}:S{i}:{100 + 64 * j}:h64", "series_id": f"S{i}"}
            for i in range(n_series) for j in range(per)]


# ── the rule ────────────────────────────────────────────────────────────────


def test_spare_ids_are_disjoint_from_the_kept_cut_by_window_and_by_series():
    meta = _meta() + _meta(10, 1, "gift_eval_pretrain")
    kept = [w["window_id"] for w in meta if w["series_id"] in ("S0", "S1", "S2")][:5]
    ids = CI.spare_ids(meta, kept, block_hash=BH, n=0)
    by = {w["window_id"]: w for w in meta}
    kept_ser = {CI.spare_series(by[i]) for i in kept}
    assert ids and not set(ids) & set(kept)
    assert not {CI.spare_series(by[i]) for i in ids} & kept_ser
    # one window per series, the first of each series in the confirm rank
    sers = [CI.spare_series(by[i]) for i in ids]
    assert len(sers) == len(set(sers))
    for i in ids:
        s = CI.spare_series(by[i])
        rivals = [w["window_id"] for w in meta if CI.spare_series(w) == s]
        assert i == min(rivals, key=lambda x: (CI.spare_rank(BH, x), x))
    assert ids == sorted(ids)


def test_spare_ids_are_predetermined_capped_and_never_depend_on_order_or_data():
    meta = _meta(50, 2)
    kept = [meta[0]["window_id"]]
    a = CI.spare_ids(meta, kept, block_hash=BH, n=10)
    assert a == CI.spare_ids(list(reversed(meta)), kept, block_hash=BH, n=10)   # order-free
    assert a == CI.spare_ids([{**w, "target": "ignored"} for w in meta], kept, block_hash=BH,
                             n=10)                                              # metadata only
    assert len(a) == 10
    full = CI.spare_ids(meta, kept, block_hash=BH, n=0)
    rank = sorted(full, key=lambda i: CI.spare_rank(BH, i))
    assert a == sorted(rank[:10])                              # the first n by rank, no pick
    assert CI.spare_ids(meta, kept, block_hash="0x" + "11" * 32, n=10) != a
    assert CI.spare_rank(BH, "x") == hashlib.sha256(
        f"{BH}|{CI.CONFIRM_TAG}|x".encode()).hexdigest()
    # every window kept: nothing spare (the confirmation is then unavailable)
    assert CI.spare_ids(meta, [w["window_id"] for w in meta], block_hash=BH, n=0) == []


def test_confirm_share_is_refused_by_name_and_the_cap_parses():
    with pytest.raises(ValueError, match="confirm_share is removed"):
        CI.parse_integrity({**VAL, "confirm_share": 0.25}, "lane_d")
    c = CI.parse_integrity({**VAL, "confirm_max_parents": 1200}, "lane_d")
    assert c.confirm_max_parents == 1200 and CI.IntegrityConfig().confirm_max_parents == 4000
    assert CI.parse_integrity({**VAL, "confirm_max_parents": 0}, "x").confirm_max_parents == 0
    for bad in (-1, 1.5, True, 100_001):
        with pytest.raises(ValueError, match="confirm_max_parents"):
            CI.parse_integrity({**VAL, "confirm_max_parents": bad}, "x")


# ── lane D: the eval host's build and the box's selection ───────────────────


def _parents(n, src="gift_eval_pretrain", off=0):
    out = []
    for i in range(off, off + n):
        rng = np.random.default_rng(i)
        t = np.arange(400 + 64, dtype=np.float64)
        y = 20 + 3 * np.sin(2 * np.pi * t / 24.0) + rng.normal(0, 0.5, t.size)
        out.append({"window_id": f"{src}:s{i}:400:h64", "series_id": f"s{i}", "source": src,
                    "family": f"fam{i % 3}", "freq": "H", "seasonal_period": 24,
                    "history": y[:400], "target": y[400:]})
    return out


def _ld(priv, confirm: bool):
    from cascade.shared.config.lane_d import parse_lane_d

    raw = {"public_weight": 0.5, "disguise_mode": "enforce", "disguise_families": ["tirex"],
           "disguise_hidden_k": 6, "aug_private_dir": str(priv)}
    if confirm:
        raw["integrity"] = {"confirm_mode": "shadow", "confirm_k": 3}
    return parse_lane_d(raw)


def _key(w):
    return (w["window_id"], w["parent"], w["aug_family"],
            np.asarray(w["history"]).tobytes(), np.asarray(w["target"]).tobytes())


def test_lane_d_host_builds_the_verdict_copies_byte_identically_and_the_confirmation_apart(
        tmp_path):
    from cascade.validator import lane_d_disguise as LD

    priv = write_private_wide(tmp_path / "private").resolve()
    env = {R.SALT_ENV: SALT}
    off, _ = HD.plan(_ld(priv, False), block_hash=BH, seeds=1, lane="lane_d", env=env)
    on, _ = HD.plan(_ld(priv, True), block_hash=BH, seeds=1, lane="lane_d", env=env)
    assert HD.confirm_seed(off) is None and HD.confirm_seed(on) == 1
    kept, spare = _parents(48), _parents(30, "rmisc", off=1000)
    kw = {"block_hash": BH, "per_family": 8, "families": ("tirex",), "max_history": 4096}
    a = LD.build_disguised_windows(kept, hidden=off, **kw)
    b = LD.build_disguised_windows(kept, hidden=on, confirm_parents=spare, **kw)
    conf = set(HD.confirm_labels(on))
    verdict_b = [w for w in b if w["aug_family"] not in conf]
    # the verdict's copies: the same ids, parents, groups and bytes
    assert [_key(w) for w in a] == [_key(w) for w in verdict_b]
    got = [w for w in b if w["aug_family"] in conf]
    assert {w["aug_family"] for w in got} == conf
    # the confirmation's parents are the spare windows only, one copy per parent
    assert {w["parent"] for w in got} <= {p["window_id"] for p in spare}
    assert not {w["parent"] for w in got} & {p["window_id"] for p in kept}
    assert len({w["parent"] for w in got}) == len(got)
    # no spare windows: no confirmation copies, and never on the kept cut
    c = LD.build_disguised_windows(kept, hidden=on, confirm_parents=None, **kw)
    assert [_key(w) for w in c] == [_key(w) for w in a]
    # the disguise spec names the rule only beside a confirmation seed
    assert "confirm_parents" not in LD.disguise_request(_ld(priv, False), contexts=[4096],
                                                        block_hash=BH, env=env)
    spec = LD.disguise_request(_ld(priv, True), contexts=[4096], block_hash=BH, env=env)
    assert spec["confirm_parents"] == {"rule": CI.CONFIRM_PARENTS_RULE, "n": 4000}
    LD.check_disguise_request(LD.host_spec(spec))
    with pytest.raises(ValueError, match="confirm_parents"):
        LD.check_disguise_request({**LD.host_spec(spec), "confirm_parents": {"rule": "x",
                                                                             "n": 1}})


def _pub(kept_n=6, spare_n=5):
    """A settlement's public half with ``kept_n`` kept windows and
    ``spare_n`` drawn windows the keep rule left out (one of them a kept
    series' second window, one a data-rule drop)."""
    draws_w = [{"window_id": f"rmisc:K{i}:100:h64", "series_id": f"K{i}", "family": "fa",
                "freq": "H"} for i in range(kept_n)]
    draws_w += [{"window_id": f"rmisc:S{i}:100:h64", "series_id": f"S{i}", "family": "fb",
                 "freq": "H"} for i in range(spare_n)]
    draws_w.append({"window_id": "rmisc:K0:900:h64", "series_id": "K0", "family": "fa",
                    "freq": "H"})
    kept = [{"window_id": w["window_id"], "source": "rmisc", "family": w["family"],
             "freq": "H"} for w in draws_w[:kept_n]]
    balanced = {w["window_id"] for w in draws_w[kept_n:]} - {"rmisc:S0:100:h64"}
    return {"draws": [{"source": "rmisc", "windows": draws_w}], "windows": kept,
            "_pos": {w["window_id"]: i for i, w in enumerate(kept)}, "balanced": balanced,
            "dropped": {"rmisc": [{"window_id": "rmisc:S0:100:h64",
                                   "reason": "public_no_scale"}]}}


def test_lane_d_box_derives_the_spare_parents_from_the_signed_public_half():
    from cascade.validator import lane_d_integrity as LI

    pub = _pub()
    rule = {"rule": CI.CONFIRM_PARENTS_RULE, "n": 0}
    got = [w["window_id"] for w in LI.spare_parents(pub, BH, rule)]
    # never a kept window, never a kept series (K0's second window), never a
    # data-rule drop (S0)
    assert got == [f"rmisc:S{i}:100:h64" for i in range(1, 5)]
    assert LI.spare_parents(pub, BH, None) == []
    assert LI.spare_parents(pub, BH, {"rule": "other/1", "n": 0}) == []
    assert LI.spare_parents({**pub, "draws": None}, BH, rule) == []       # the retro's pin


def _tab(pub, groups, parents_of):
    from cascade.validator.lane_d_disguise import copy_id

    rows = {}
    for g in groups:
        for p in parents_of(g):
            cid = copy_id(p["window_id"], g)
            rows[cid] = {"window_id": cid, "parent": p["window_id"], "source": "rmisc",
                         "family": p["family"], "aug_family": g, "crps": 1.0, "mase": 1.0}
    return rows


def test_lane_d_box_selection_is_the_same_with_the_confirmation_and_refuses_a_wrong_host():
    from cascade.validator import lane_d_disguise as LD
    from cascade.validator import lane_d_integrity as LI

    pub = _pub(kept_n=12, spare_n=8)
    vg, cg = ["h0.0", "h0.1"], {"h1.0", "h1.1"}
    spare = LI.spare_parents(pub, BH, {"rule": CI.CONFIRM_PARENTS_RULE, "n": 0})
    base = _tab(pub, vg, lambda g: pub["windows"])
    conf = _tab(pub, sorted(cg), lambda g: spare)
    rule = {"rule": CI.CONFIRM_PARENTS_RULE, "n": 0}
    got = LI.confirm_copies([{**base, **conf}], {**base, **conf}, pub, cg, block_hash=BH,
                            rule=rule, verdict_parents={w["window_id"] for w in pub["windows"]})
    assert {c["group"] for c in got["copies"]} == cg
    assert {c["parent"] for c in got["copies"]} == {w["window_id"] for w in spare}
    assert [w["window_id"] for w in got["pub"]["windows"]] == sorted(
        w["window_id"] for w in spare)
    # a host that built the confirmation on the kept cut (the #1175 rule):
    # the whole confirmation is refused, the verdict never sees it
    wrong = _tab(pub, sorted(cg), lambda g: pub["windows"])
    bad = LI.confirm_copies([{**base, **wrong}], {**base, **wrong}, pub, cg, block_hash=BH,
                            rule=rule, verdict_parents=set())
    assert "not on a spare parent" in bad["why"]
    # no spare window (everything kept): unavailable
    none = LI.confirm_copies([base], base, {**pub, "balanced": set()}, cg, block_hash=BH,
                             rule=rule, verdict_parents=set())
    assert "no spare public window" in none["why"]
    # select_copies: the verdict's copies are the same with the confirmation's
    # rows in the reply or not
    from cascade.shared.config.lane_d import parse_lane_d

    cfg = parse_lane_d({"public_weight": 0.5, "disguise_mode": "enforce",
                        "disguise_families": ["tirex"], "disguise_hidden_k": 2,
                        "disguise_min_per_family": 2})
    ref = LD.floor_digest(cfg)
    h = {"seeds": [{"index": 0, "transforms": [{"name": "a"}, {"name": "b"}]}]}
    hc = {**h, "seeds": [*h["seeds"], {"index": 1, "transforms": [{"name": "a"},
                                                                    {"name": "c"}]}],
          "confirm_seed": 1}

    def dis(rows, hidden):
        return {"spec": {"families": [], "hidden": hidden, **(
            {"confirm_parents": rule} if HD.confirm_seed(hidden) is not None else {})},
                "replies": {d: {"ok": True, "rows": list(rows.values())} for d in ("k", ref)}}

    a, _ = LD.select_copies(dis(base, h), ["k"], cfg=cfg, block_hash=BH, pub=pub)
    st: dict = {}
    b, _ = LD.select_copies(dis({**base, **conf}, hc), ["k"], cfg=cfg, block_hash=BH, pub=pub,
                            stats=st)
    assert a == b and a
    assert {c["parent"] for c in st["confirm"]["copies"]}.isdisjoint(
        {c["parent"] for c in a})


# ── lane B: the verdict's deal and the confirmation's own parents ───────────


def _pubwin(i, rng, src="time"):
    n = 600
    t = np.arange(n + 16)
    s = 10 + np.sin(t / 9.0 + i) + rng.normal(0, 0.1, n + 16)
    return {"window_id": f"{src}:u{i}:500:h16", "source": src, "family": f"ds{i % 3}",
            "series_id": f"u{i}", "pool_series_id": f"{src}:u{i}", "history": s[:n],
            "target": s[n:], "seasonal_period": 1, "h": 16}


def test_lane_b_verdict_deal_is_byte_identical_and_the_confirmation_uses_spare_parents(
        tmp_path):
    from cascade.laneb_arch import disguise as DR
    from cascade.laneb_arch.config import ArchConfig
    from cascade.shared.crown_integrity import parse_integrity

    d = write_private_wide(tmp_path / "private").resolve()
    cfg = replace(ArchConfig(), aug_private_dir=str(d), disguise_hidden_k=6,
                  disguise_public_k=1, disguise_mode="shadow")
    cfg_on = replace(cfg, integrity=parse_integrity({"confirm_mode": "shadow",
                                                     "confirm_k": 3}, "lane_b_arch"))
    rng = np.random.default_rng(4)
    pool = [_pubwin(i, rng) for i in range(140)]
    spare = [_pubwin(i, rng, "rmisc") for i in range(1000, 1060)]
    env = {R.SALT_ENV: SALT}
    h_off, _ = HD.plan(cfg, block_hash=BH, seeds=1, lane="lane_b", env=env)
    h_on, _ = HD.plan(cfg_on, block_hash=BH, seeds=1, lane="lane_b", env=env)
    assert HD.confirm_seed(h_on) is not None
    fams = DR.job_families(cfg, BH)
    kw = {"taken": {"p:rmisc:u1001"}, "seed": 7, "block_hash": BH, "settlement": 900,
          "families": fams, "per_family": 0, "horizon": 16}
    a = DR.build_windows(pool, hidden=h_off, **kw)
    b = DR.build_windows(pool, hidden=h_on, confirm_pool=spare, **kw)
    verdict_b = [w for w in b if not str(w["aug_family"]).startswith(CI.CONFIRM_PREFIX)]
    assert [_key(w) for w in a] == [_key(w) for w in verdict_b]       # groups ~630 stay ~630
    conf = [w for w in b if str(w["aug_family"]).startswith(CI.CONFIRM_PREFIX)]
    assert {w["aug_family"] for w in conf} == {"c0", "c1", "c2"}
    cpar = {w["parent"] for w in conf}
    assert cpar <= {w["window_id"] for w in spare} and not cpar & {w["parent"] for w in a}
    assert "rmisc:u1001:500:h16" not in cpar                             # a taken series
    # no spare pool (a host without the code): no confirmation, the same verdict
    c = DR.build_windows(pool, hidden=h_on, confirm_pool=None, **kw)
    assert [_key(w) for w in c] == [_key(w) for w in a]
    # a spare window that is a verdict candidate (or of its series) never enters
    d2 = DR.build_windows(pool, hidden=h_on, confirm_pool=pool[:20], **kw)
    assert [_key(w) for w in d2] == [_key(w) for w in a]


def test_lane_b_host_serves_the_same_kept_cut_plus_the_spare_rule(monkeypatch, tmp_path):
    import cascade.eval.lane_d_forecasts as F
    from cascade.laneb_arch import host_windows as HW
    from cascade.validator.lane_d_public import keep_public

    rng = np.random.default_rng(2)
    wins = []
    for i in range(40):
        w = _pubwin(i, rng, "rmisc" if i % 2 else "gift_eval_pretrain")
        wins.append({k: v for k, v in w.items() if k not in ("h", "pool_series_id")})
    draws = [{"source": s, "windows": [{"window_id": w["window_id"], "series_id": w["series_id"],
                                        "h": 16, "family": w["family"]}
                                       for w in wins if w["source"] == s]}
             for s in ("gift_eval_pretrain", "rmisc")]
    keep = {"series": {"gift_eval_pretrain": 30, "rmisc": 10}, "total": 12}

    def cut(draws_, *, keep=None, **k):
        ids = {w["window_id"] for d in draws_ for w in d["windows"]}
        alive = sorted((w for w in wins if w["window_id"] in ids), key=lambda w: w["window_id"])
        if keep is not None:
            alive, _ = keep_public(alive, boundary_block_hash=BH, series=keep["series"],
                                   total=int(keep["total"]))
        return alive, {}

    monkeypatch.setattr(F, "_cut_public_windows", cut)
    plain, _ = cut(draws, keep=keep)
    arrays: dict = {}
    kept, spare = HW._kept_and_spare(draws, keep, 0, arrays, public_root=None, mirror=None,
                                     block_hash=BH, max_channels=4)
    assert [w["window_id"] for w in kept] == [w["window_id"] for w in plain]
    want = CI.spare_ids([w for d in draws for w in d["windows"]],
                        [w["window_id"] for w in kept], block_hash=BH, n=0)
    assert sorted(r["window_id"] for r in spare) == want and want
    # the box re-derives the rule from its own request and refuses anything else
    from cascade.laneb_arch.dispatch import confirm_public_windows

    req = {"block_hash": BH, "public": {"draws": draws, "confirm_spare": 0}}
    np.savez(tmp_path / "reply.npz", **arrays)
    got, why = confirm_public_windows(req, {"confirm_public": spare},
                                      np.load(tmp_path / "reply.npz"), kept)
    assert why == "" and sorted(w["window_id"] for w in got) == want
    _, why = confirm_public_windows(req, {"confirm_public": spare + [
        {"window_id": kept[0]["window_id"]}]}, {}, kept)
    assert why == "confirm_public_not_the_spare_rule"
    assert confirm_public_windows(req, {}, {}, kept) == ([], "host_without_confirm_public")


def test_lane_d_host_reads_only_the_spare_series(monkeypatch):
    import cascade.eval.lane_d_forecasts as F

    meta = _meta(20, 2)
    draws = [{"source": "rmisc", "windows": meta}]
    kept = [{"window_id": meta[0]["window_id"]}, {"window_id": meta[5]["window_id"]}]
    seen = {}

    def cut(draws_, *, keep=None, **k):
        seen["ids"] = sorted(w["window_id"] for d in draws_ for w in d["windows"])
        seen["keep"] = keep
        return [{"window_id": i} for i in seen["ids"]], {}

    monkeypatch.setattr(F, "_cut_public_windows", cut)
    rule = {"rule": CI.CONFIRM_PARENTS_RULE, "n": 7}
    from cascade.validator.lane_d_integrity import spare_windows

    got = spare_windows(draws, kept, rule, public_root="/x", block_hash=BH, max_channels=4)
    want = CI.spare_ids(meta, [w["window_id"] for w in kept], block_hash=BH, n=7)
    assert seen["ids"] == want and seen["keep"] is None and len(want) == 7
    assert [w["window_id"] for w in got] == want
    with pytest.raises(ValueError, match="rule"):
        spare_windows(draws, kept, {"rule": "x", "n": 1}, public_root="/x", block_hash=BH,
                      max_channels=4)
