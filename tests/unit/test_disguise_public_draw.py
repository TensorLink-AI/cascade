"""Owner 2026-12-31 ("sample 1 public family and increase the number of
hidden ones"; first "lets change to all hidden"): ``disguise_public_k`` and
``disguise_families = []`` in both lanes (cascade/shared/disguise.py THE
PUBLIC DRAW). Numpy only; the private transforms are toys
(tests/unit/aug_private_fixture.py)."""

from __future__ import annotations

import json
import tomllib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from cascade.shared import aug_registry as R
from cascade.shared import disguise as D
from cascade.shared import disguise_hidden as HD
from cascade.validator import lane_d_disguise as LD

from .aug_private_fixture import SALT, write_private, write_private_wide

REPO = Path(__file__).resolve().parents[2]
FAMS = ("tsmix", "tirex")
HASHES = [f"0x{i:064x}" for i in range(64)]


# ── the shared checks and the public draw ──────────────────────────────────


def test_families_may_be_empty_only_beside_a_hidden_draw():
    with pytest.raises(ValueError, match="non-empty"):
        D.check_families([])
    assert D.check_families([], allow_empty=True) == ()
    assert D.check_families(["tirex"]) == ("tirex",)
    D.check_groups([], 0, 6)
    D.check_groups(FAMS, 1, 6)
    D.check_groups(FAMS, 0, 0)                                  # today's public-only form
    with pytest.raises(ValueError, match="disguise_hidden_k >= 1"):
        D.check_groups([], 0, 0)
    for bad in (3, -1, True, 1.0, "1"):
        with pytest.raises(ValueError, match="disguise_public_k"):
            D.check_groups(FAMS, bad, 6)
    with pytest.raises(ValueError, match="disguise_public_k"):
        D.check_groups([], 1, 6)                                # k <= len(families)
    assert D.check_hidden_k(6) == 6 and D.MAX_HIDDEN_K >= 6


def test_the_public_draw_is_public_deterministic_and_reaches_every_family():
    assert D.public_families(FAMS, 0, block_hash=HASHES[0], lane="lane_d") == FAMS
    assert D.public_families(FAMS, 2, block_hash=HASHES[0], lane="lane_d") == FAMS
    assert D.public_families(FAMS, 1, block_hash=None, lane="lane_d") == FAMS
    assert D.public_families((), 0, block_hash=HASHES[0], lane="lane_d") == ()
    got = [D.public_families(FAMS, 1, block_hash=h, lane="lane_d") for h in HASHES]
    assert all(len(g) == 1 and g[0] in FAMS for g in got)
    # the same block hash, the same family, every call (every job of the settlement)
    assert got == [D.public_families(FAMS, 1, block_hash=h, lane="lane_d") for h in HASHES]
    n = sum(g == ("tsmix",) for g in got)
    assert 16 <= n <= 48                                        # both families drawn
    # a replayer re-derives it from the block hash alone (no salt)
    import hashlib

    def rank(f, h):
        return hashlib.sha256(f"{D.PUBLIC_DRAW_TAG}:lane_d:{h}:{f}".encode()).digest()

    assert got[0] == (min(FAMS, key=lambda f: rank(f, HASHES[0])),)
    # in configured order; the lanes draw independently
    three = ("tsmix", "tirex", "mvmix")
    two = D.public_families(three, 2, block_hash=HASHES[3], lane="lane_b")
    assert list(two) == [f for f in three if f in two]
    lb = [D.public_families(FAMS, 1, block_hash=h, lane="lane_b") for h in HASHES]
    assert lb != got


# ── lane D: the loader, the request, the copies ────────────────────────────


ARM = {"disguise_families": ["tsmix", "tirex"], "disguise_public_k": 1,
       "disguise_hidden_k": 6}


def test_lane_d_knob_parses_through_the_chain_loader_and_stays_off_the_judge():
    from cascade.shared.config.lane_d import LaneDConfig, parse_lane_d
    from cascade.shared.config.loader import load_chain_config
    from cascade.validator.lane_d import _params, lane_d_config_from_record, lane_d_config_record

    assert LaneDConfig().disguise_public_k == 0                 # default: every family
    raw = tomllib.loads((REPO / "chain.toml").read_text(encoding="utf-8"))
    raw.setdefault("lane_d", {}).update({**ARM, "disguise_mode": "shadow"})
    ld = load_chain_config(raw=raw).lane_d
    assert (ld.disguise_families, ld.disguise_public_k, ld.disguise_hidden_k) == (FAMS, 1, 6)
    raw["lane_d"].update(disguise_families=[], disguise_public_k=0)
    ld = load_chain_config(raw=raw).lane_d
    assert (ld.disguise_families, ld.disguise_public_k) == ((), 0)
    off = parse_lane_d({"public_weight": 0.5})
    on = parse_lane_d({"public_weight": 0.5, **ARM, "disguise_mode": "enforce"})
    assert lane_d_config_record(off) == lane_d_config_record(on)  # main only, never signed
    assert lane_d_config_from_record(lane_d_config_record(on)) == off
    assert _params(off) == _params(on)


@pytest.mark.parametrize("bad", [{"disguise_families": [], "disguise_hidden_k": 0},
                                 {"disguise_public_k": 3},
                                 {"disguise_families": [], "disguise_public_k": 1},
                                 {"disguise_public_k": -1}, {"disguise_public_k": 1.5}])
def test_lane_d_bad_public_draws_are_refused(bad):
    from cascade.shared.config.lane_d import parse_lane_d

    with pytest.raises(ValueError, match=r"\[lane_d\] disguise_"):
        parse_lane_d({"public_weight": 0.5, **bad})


def _ld(**over):
    from cascade.shared.config.lane_d import parse_lane_d

    return parse_lane_d({"public_weight": 0.5, "disguise_mode": "enforce", **over})


def test_lane_d_request_names_the_drawn_family_and_the_groups_follow_it(tmp_path):
    d = write_private_wide(tmp_path / "private").resolve()
    env = {R.SALT_ENV: SALT}
    cfg = _ld(**ARM, aug_private_dir=str(d))
    seen = set()
    for h in HASHES[:12]:
        spec = LD.disguise_request(cfg, contexts=[4096], block_hash=h, env=env)
        want = D.public_families(FAMS, 1, block_hash=h, lane="lane_d")
        assert tuple(spec["families"]) == want == LD.public_families(cfg, h)
        assert LD.check_disguise_request(LD.host_spec(spec)) is not None
        assert [len(s["transforms"]) for s in spec["hidden"]["seeds"]] == [6]
        assert LD.groups_of(cfg, spec) == want + tuple(f"h0.{j}" for j in range(6))
        seen.add(want)
    assert seen == {("tsmix",), ("tirex",)}
    # 3 seeds at the retro: 6 transforms each, the pool (11) large enough
    spec3 = LD.disguise_request(cfg, contexts=[4096], block_hash=HASHES[0], seeds=3, env=env)
    assert [len(s["transforms"]) for s in spec3["hidden"]["seeds"]] == [6, 6, 6]
    assert len(LD.groups_of(cfg, spec3)) == 1 + 18
    # public_k = 0 (the default): every family, as today
    spec0 = LD.disguise_request(replace(cfg, disguise_public_k=0), contexts=[4096],
                                block_hash=HASHES[0], env=env)
    assert spec0["families"] == list(FAMS)
    # a spec without the field (older records): every configured family
    assert LD.groups_of(cfg, {"hidden": None}) == FAMS
    # all hidden
    allh = _ld(disguise_families=[], disguise_hidden_k=6, aug_private_dir=str(d))
    s = LD.disguise_request(allh, contexts=[4096], block_hash=HASHES[0], env=env)
    assert s["families"] == [] and LD.groups_of(allh, s) == tuple(f"h0.{j}" for j in range(6))
    assert LD.check_disguise_request(LD.host_spec(s)) is not None
    with pytest.raises(ValueError, match="no public family and no hidden"):
        LD.check_disguise_request({**LD.host_spec(s), "hidden": None})


def test_hidden_k_6_needs_a_pool_of_6(tmp_path):
    small = write_private(tmp_path / "small").resolve()           # 5 admitted
    cfg = _ld(**ARM, aug_private_dir=str(small))
    got, why = HD.plan(cfg, block_hash=HASHES[0], seeds=1, lane="lane_d",
                       env={R.SALT_ENV: SALT})
    assert got is None and why.startswith("hidden pool short: 5 eligible")
    wide = write_private_wide(tmp_path / "wide").resolve()        # 11 admitted
    got, why = HD.plan(replace(cfg, aug_private_dir=str(wide)), block_hash=HASHES[0],
                       seeds=3, lane="lane_d", env={R.SALT_ENV: SALT})
    assert why == "" and all(len(s["transforms"]) == 6 for s in got["seeds"])
    assert HD.check_spec(got) is got


def _parents(n=60):
    out = []
    for i in range(n):
        rng = np.random.default_rng(i)
        t = np.arange(400 + 64, dtype=np.float64)
        y = 20 + 3 * np.sin(2 * np.pi * t / 24.0) + rng.normal(0, 0.5, t.size)
        src = "gift_eval_pretrain" if i % 2 else "rmisc"
        out.append({"window_id": f"{src}:s{i}:400:h64", "series_id": f"s{i}", "source": src,
                    "family": f"fam{i % 3}", "freq": "H", "seasonal_period": 24,
                    "history": y[:400], "target": y[400:]})
    return out


def test_lane_d_copies_with_one_family_or_none_beside_six_hidden(tmp_path):
    d = write_private_wide(tmp_path / "private").resolve()
    cfg = _ld(**ARM, aug_private_dir=str(d))
    h, _ = HD.plan(cfg, block_hash=HASHES[0], seeds=1, lane="lane_d", env={R.SALT_ENV: SALT})
    hid = {f"h0.{j}" for j in range(6)}
    for fams in (("tirex",), ()):
        wins = LD.build_disguised_windows(_parents(), block_hash=HASHES[0], per_family=8,
                                          families=fams, max_history=4096, hidden=h)
        got = {}
        for w in wins:
            got.setdefault(w["aug_family"], []).append(w["parent"])
        assert set(got) == set(fams) | hid
        assert all(len(v) == 8 for v in got.values())
        ps = [p for g, v in got.items() if g in hid for p in v]
        assert len(ps) == len(set(ps))                           # one per parent per seed
        blob = json.dumps([w["window_id"] for w in wins])
        assert "toy" not in blob and "offset" not in blob        # opaque labels only
    with pytest.raises(ValueError, match="disguise_families"):
        LD.build_disguised_windows(_parents(), block_hash=HASHES[0], per_family=8,
                                   families=(), max_history=4096, hidden=None)


def test_lane_d_select_copies_keeps_only_the_spec_s_groups_at_equal_counts():
    """A reply holding both families' copies (a cached reply, a lenient host):
    only the spec's drawn family and the hidden groups are kept, every group
    at the smallest group's count."""
    cfg = _ld(**ARM, disguise_min_per_family=2, disguise_windows_per_family=100)
    pub_w = [{"window_id": f"rmisc:s{i}", "source": "rmisc", "family": f"fam{i % 2}"}
             for i in range(10)]
    pub = {"windows": pub_w, "_pos": {w["window_id"]: i for i, w in enumerate(pub_w)}}
    labs = [f"h0.{j}" for j in range(6)]

    def rows(n_hidden):
        out = []
        for i, w in enumerate(pub_w):
            for g in ("tsmix", "tirex", *labs):
                if g.startswith("h") and i >= n_hidden:
                    continue
                out.append({"window_id": LD.copy_id(w["window_id"], g), "parent": w["window_id"],
                            "source": "rmisc", "family": w["family"], "aug_family": g,
                            "crps": 1.0, "mase": 1.0})
        return {"ok": True, "rows": out}

    hidden = {"seeds": [{"index": 0, "seed": "0" * 64,
                         "transforms": [{"name": f"t{j}", "seed": "1" * 64} for j in range(6)]}]}
    spec = {"families": ["tirex"], "hidden": hidden}
    ref = LD.floor_digest(cfg)
    dis_in = {"spec": spec, "replies": {"a" * 64: rows(7), ref: rows(7)}}
    copies, why = LD.select_copies(dis_in, ["a" * 64], cfg=cfg, block_hash=HASHES[0], pub=pub)
    assert why == "" and copies
    by = {}
    for c in copies:
        by[c["aug_family"]] = by.get(c["aug_family"], 0) + 1
    assert by == {"tirex": 7, **{lab: 7 for lab in labs}}
    allh = _ld(disguise_families=[], disguise_hidden_k=6, disguise_min_per_family=2)
    copies, why = LD.select_copies({**dis_in, "spec": {"families": [], "hidden": hidden}},
                                   ["a" * 64], cfg=allh, block_hash=HASHES[0], pub=pub)
    assert why == "" and {c["aug_family"] for c in copies} == set(labs)
    assert {c["seed"] for c in copies} == {0} and LD.n_seeds(copies) == 1


# ── lane B: the loader and the copies ──────────────────────────────────────


def test_lane_b_knob_parses_from_the_file_and_round_trips(tmp_path):
    from cascade.laneb_arch.config import ArchConfig, load_arch_config

    assert ArchConfig().disguise_public_k == 0
    p = tmp_path / "laneb_arch.toml"
    p.write_text("[lane_b_arch]\n" + "".join(f"{k} = {json.dumps(v)}\n" for k, v in ARM.items()))
    got = load_arch_config(p)
    assert (got.disguise_families, got.disguise_public_k, got.disguise_hidden_k) == (FAMS, 1, 6)
    p.write_text("[lane_b_arch]\ndisguise_families = []\ndisguise_hidden_k = 6\n")
    got = load_arch_config(p)
    assert (got.disguise_families, got.disguise_public_k) == ((), 0)
    for bad in ({"disguise_families": [], "disguise_hidden_k": 0}, {"disguise_public_k": 3},
                {"disguise_families": [], "disguise_public_k": 1}, {"disguise_public_k": -1}):
        p.write_text("[lane_b_arch]\n" + "".join(f"{k} = {json.dumps(v)}\n"
                                                 for k, v in bad.items()))
        with pytest.raises(ValueError, match="disguise_"):
            load_arch_config(p)


def _pubwin(i, rng):
    n = 600
    t = np.arange(n + 16)
    s = 10 + np.sin(t / 9.0 + i) + rng.normal(0, 0.1, n + 16)
    return {"window_id": f"time:u{i}:500:h16", "source": "time", "family": f"ds{i % 3}",
            "series_id": f"u{i}", "history": s[:n], "target": s[n:], "seasonal_period": 1,
            "h": 16}


def test_lane_b_copies_with_one_drawn_family_or_none_beside_six_hidden(tmp_path):
    from cascade.laneb_arch import disguise as DR
    from cascade.laneb_arch.config import ArchConfig

    d = write_private_wide(tmp_path / "private").resolve()
    cfg = replace(ArchConfig(), aug_private_dir=str(d), disguise_hidden_k=6,
                  disguise_public_k=1)
    rng = np.random.default_rng(4)
    pool = [_pubwin(i, rng) for i in range(140)]
    h, why = HD.plan(cfg, block_hash=HASHES[1], seeds=1, lane="lane_b",
                     env={R.SALT_ENV: SALT})
    assert why == ""
    fams = DR.job_families(cfg, HASHES[1])
    assert len(fams) == 1 and fams == DR.job_families(cfg, HASHES[1])   # every job the same
    assert DR.job_families(replace(cfg, disguise_public_k=0), HASHES[1]) == FAMS
    hid = tuple(f"h0.{j}" for j in range(6))
    for f in (fams, ()):
        wins = DR.build_windows(pool, taken=set(), seed=7, block_hash=HASHES[1], settlement=900,
                                families=f, per_family=SD_ALL, horizon=16, hidden=h)
        groups = DR.groups_of(wins, f)
        assert groups == f + hid
        counts = DR.family_counts(wins, groups)
        assert min(counts.values()) >= 10 and DR.short_families(wins, groups, 10) == []
        ps = [w["parent"] for w in wins]
        assert len(ps) == len(set(ps))                           # one disguise per parent
    assert DR.build_windows(pool, taken=set(), seed=7, block_hash=HASHES[1], settlement=900,
                            families=FAMS, per_family=SD_ALL, horizon=16, hidden=None)
    with pytest.raises(ValueError, match="disguise_families"):
        DR.build_windows(pool, taken=set(), seed=7, block_hash=HASHES[1], settlement=900,
                         families=(), per_family=SD_ALL, horizon=16, hidden=None)


SD_ALL = D.ALL_WINDOWS


# ── the one-time retro is never re-triggered by a family change ────────────


def test_a_family_change_never_reruns_an_applied_retro(tmp_path):
    from cascade.laneb_arch import disguise as DR
    from cascade.shared.lane_b import LaneBState

    applied = {"disguise_retro": {"schema": "lane-d-disguise-retro/1", "state": LD.APPLIED,
                                  "applied_at": 9833400}}
    for over in ({}, ARM, {"disguise_families": [], "disguise_hidden_k": 6}):
        cfg = _ld(**over)
        assert not LD.pending(applied, cfg)
        assert not LD.retro_runs(applied, cfg)
        assert LD.retro_seeds(applied, cfg) == 1
    st = LaneBState()
    rec = DR.begin(st, settlement=9837000, genesis="g" * 64)
    rec.update(state=DR.APPLIED, applied_at=9837900)
    snap = json.dumps(rec, sort_keys=True)
    assert DR.begin(st, settlement=9840600, genesis="g" * 64) is rec   # idempotent
    assert json.dumps(rec, sort_keys=True) == snap and DR.pending(st) is None
