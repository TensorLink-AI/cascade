"""Owner 2026-12-31 / 2027-01-01: the CATEGORY-STRATIFIED hidden draw
(``disguise_hidden_strata``, both lanes; cascade/shared/disguise_hidden.py
THE STRATIFIED DRAW). Numpy only; the private transforms and their
categories are toys (tests/unit/aug_private_fixture.py): the real private
transforms are never loaded or printed here."""

from __future__ import annotations

import json
import logging
import tomllib
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from cascade.shared import aug_registry as R
from cascade.shared import disguise as D
from cascade.shared import disguise_hidden as HD
from cascade.validator import lane_d_disguise as LD

from .aug_private_fixture import (
    SALT,
    TOY_CATEGORIES,
    write_private_strata,
    write_private_wide,
)

REPO = Path(__file__).resolve().parents[2]
HASHES = [f"0x{i:064x}" for i in range(48)]
ENV = {R.SALT_ENV: SALT}
STRATA = ["value", "temporal", "regime", "memory", "blend", "any"]
ARM = {"disguise_families": ["tsmix", "tirex"], "disguise_public_k": 1,
       "disguise_hidden_k": 6, "disguise_hidden_strata": STRATA}
UNCATEGORISED = {"flip", "toy5"}


def _ld(**over):
    from cascade.shared.config.lane_d import parse_lane_d

    return parse_lane_d({"public_weight": 0.5, "disguise_mode": "enforce", **over})


def _names(h) -> list[list[str]]:
    return [[t["name"] for t in s["transforms"]] for s in h["seeds"]]


# ── the check ──────────────────────────────────────────────────────────────


def test_the_strata_check_takes_known_slots_of_hidden_k():
    assert D.STRATA_SLOTS == ("value", "temporal", "regime", "memory", "blend", "any")
    assert D.check_hidden_strata([], 6) == () and D.check_hidden_strata((), 0) == ()
    assert D.check_hidden_strata(STRATA, 6) == tuple(STRATA)
    assert D.check_hidden_strata(["value", "value", "any"], 3) == ("value", "value", "any")
    for bad, k, msg in ((["value", "nope"], 2, "unknown categories"),
                        (STRATA, 5, "disguise_hidden_k"),
                        (STRATA, 0, "disguise_hidden_k"),
                        ("value", 1, "list of slot categories"),
                        ([1], 1, "list of slot categories"),
                        (["Value"], 1, "unknown categories")):
        with pytest.raises(ValueError, match=msg):
            D.check_hidden_strata(bad, k)


# ── the draw ───────────────────────────────────────────────────────────────


def test_empty_strata_is_the_uniform_draw_byte_for_byte(tmp_path):
    d = write_private_strata(tmp_path / "private").resolve()
    cfg = _ld(disguise_hidden_k=6, aug_private_dir=str(d))
    assert cfg.disguise_hidden_strata == ()
    reg = R.load_private(d)
    from cascade.shared.aug_honest import EntryRule

    pool = R.disguise_pool(reg, EntryRule.of(cfg))
    for h in HASHES[:6]:
        for seeds in (1, 3):
            got, why = HD.plan(cfg, block_hash=h, seeds=seeds, lane="lane_d", env=ENV)
            want = R.hidden_draws(bytes.fromhex(SALT), tag=f"{HD.HIDDEN_TAG}:lane_d",
                                  block_hash=h, pool=pool, k=6, seeds=seeds)
            assert why == "" and json.dumps(got["seeds"]) == json.dumps(want)


def test_each_slot_draws_its_category_without_replacement(tmp_path):
    d = write_private_strata(tmp_path / "private").resolve()
    cfg = _ld(**ARM, aug_private_dir=str(d))
    assert cfg.disguise_hidden_strata == tuple(STRATA)
    uni = replace(cfg, disguise_hidden_strata=())
    pos = Counter()
    any_hits = set()
    for h in HASHES:
        got, why = HD.plan(cfg, block_hash=h, seeds=3, lane="lane_d", env=ENV)
        assert why == ""
        HD.check_spec(got)
        assert got == HD.plan(cfg, block_hash=h, seeds=3, lane="lane_d", env=ENV)[0]
        u, _ = HD.plan(uni, block_hash=h, seeds=3, lane="lane_d", env=ENV)
        # the spec's shape, the seeds and labels are the uniform draw's
        assert [s["seed"] for s in got["seeds"]] == [s["seed"] for s in u["seeds"]]
        assert HD.labels(got) == HD.labels(u)
        assert set(got) == set(u) and all(set(a) == set(b) for a, b in
                                          zip(got["seeds"], u["seeds"], strict=True))
        for s, names in zip(got["seeds"], _names(got), strict=True):
            assert len(set(names)) == 6 and "boom" not in names     # never ineligible
            cats = [TOY_CATEGORIES.get(n, "") for n in names]
            for c in ("value", "temporal", "regime", "memory", "blend"):
                assert c in cats, (c, names)
            # the per-transform seed is the name's, as in the uniform draw
            for t in s["transforms"]:
                assert t["seed"] == R.transform_seed(
                    bytes.fromhex(SALT), tag=f"{HD.HIDDEN_TAG}:lane_d#{s['index']}",
                    block_hash=h, name=t["name"])
            pos[cats.index("memory")] += 1
            any_hits |= set(names) & UNCATEGORISED
        assert "disguise_category" not in json.dumps(got)
        assert not set(json.dumps(got).replace('"', " ").split()) & set(D.STRATA_SLOTS)
    # the slot-to-category assignment is shuffled per settlement / seed
    assert len(pos) == 6 and min(pos.values()) >= 5, pos
    # the "any" slot reaches the uncategorised transforms
    assert any_hits == UNCATEGORISED
    # the lanes draw independently
    a = HD.plan(cfg, block_hash=HASHES[0], seeds=1, lane="lane_d", env=ENV)[0]
    b = HD.plan(cfg, block_hash=HASHES[0], seeds=1, lane="lane_b", env=ENV)[0]
    assert a["seeds"] != b["seeds"]


def test_a_short_category_falls_back_to_any_logging_counts_only(tmp_path, caplog):
    d = write_private_strata(tmp_path / "private").resolve()
    # two memory slots, one memory transform: one slot falls back
    cfg = _ld(**{**ARM, "disguise_hidden_strata": ["memory", "memory", "blend", "blend",
                                                    "value", "any"]}, aug_private_dir=str(d))
    with caplog.at_level(logging.WARNING, logger=HD.__name__):
        got, why = HD.plan(cfg, block_hash=HASHES[2], seeds=3, lane="lane_d", env=ENV)
    assert why == ""
    for names in _names(got):
        cats = Counter(TOY_CATEGORIES.get(n, "") for n in names)
        assert len(set(names)) == 6 and cats["memory"] >= 1 and cats["blend"] >= 1
    (rec,) = [r for r in caplog.records if "fell back" in r.getMessage()]
    msg = rec.getMessage()
    assert "6 of 18 slot(s)" in msg and "blend 3" in msg and "memory 3" in msg, msg
    assert not [n for n in TOY_CATEGORIES if n in msg] and "toy" not in msg
    # a registry with no categories at all: every named slot falls back
    caplog.clear()
    w = write_private_wide(tmp_path / "plain").resolve()
    with caplog.at_level(logging.WARNING, logger=HD.__name__):
        got, why = HD.plan(replace(cfg, aug_private_dir=str(w),
                                   disguise_hidden_strata=tuple(STRATA)),
                           block_hash=HASHES[2], seeds=1, lane="lane_d", env=ENV)
    assert why == "" and [len(set(n)) for n in _names(got)] == [6]
    assert any("5 of 6 slot(s)" in r.getMessage() for r in caplog.records)
    # the uniform draw never logs a fallback
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=HD.__name__):
        HD.plan(replace(cfg, disguise_hidden_strata=()), block_hash=HASHES[2], seeds=1,
                lane="lane_d", env=ENV)
    assert not [r for r in caplog.records if "fell back" in r.getMessage()]


def test_the_draw_fails_closed_on_a_short_pool_or_a_bad_slot_list(tmp_path):
    d = write_private_strata(tmp_path / "private").resolve()
    cfg = _ld(**ARM, aug_private_dir=str(d))
    # 12 slots against 11 eligible: refused, never a smaller k
    big = replace(cfg, disguise_hidden_k=12, disguise_hidden_strata=("any",) * 12)
    got, why = HD.plan(big, block_hash=HASHES[0], seeds=1, lane="lane_d", env=ENV)
    assert got is None and "hidden pool short" in why
    # a config object the loaders never built: refused, not drawn
    raw = replace(cfg, disguise_hidden_strata=("value", "bogus", "any", "any", "any", "any"))
    got, why = HD.plan(raw, block_hash=HASHES[0], seeds=1, lane="lane_d", env=ENV)
    assert got is None and "unknown categories" in why
    assert R.strata_draw(b"x" * 32, tag="t", block_hash="h", pool=["a"], strata=["any"] * 2,
                         category_of={}) == ([], {})


def test_categories_read_the_manifest_tag_only(tmp_path):
    d = write_private_strata(tmp_path / "private",
                             categories={"offset": "value", "flip": 7, "trend": "unknown"})
    cats = R.categories(R.load_private(d.resolve()))
    assert cats["offset"] == "value" and cats["flip"] == "" and cats["trend"] == "unknown"
    assert cats["toy0"] == "" and set(cats) == set(R.load_private(d.resolve()).transforms)


# ── lane D: the loader, the record, the request ────────────────────────────


def test_lane_d_knob_parses_through_the_chain_loader_and_stays_off_the_judge():
    from cascade.shared.config.lane_d import LaneDConfig, parse_lane_d
    from cascade.shared.config.loader import load_chain_config
    from cascade.validator.lane_d import _params, lane_d_config_from_record, lane_d_config_record

    assert LaneDConfig().disguise_hidden_strata == ()
    raw = tomllib.loads((REPO / "chain.toml").read_text(encoding="utf-8"))
    raw.setdefault("lane_d", {}).update({**ARM, "disguise_mode": "shadow"})
    ld = load_chain_config(raw=raw).lane_d
    assert (ld.disguise_hidden_k, ld.disguise_hidden_strata) == (6, tuple(STRATA))
    raw["lane_d"]["disguise_hidden_strata"] = []
    assert load_chain_config(raw=raw).lane_d.disguise_hidden_strata == ()
    off = parse_lane_d({"public_weight": 0.5})
    on = parse_lane_d({"public_weight": 0.5, **ARM, "disguise_mode": "enforce"})
    assert lane_d_config_record(off) == lane_d_config_record(on)  # main only, never signed
    assert lane_d_config_from_record(lane_d_config_record(on)) == off
    assert _params(off) == _params(on)


@pytest.mark.parametrize("bad", [{"disguise_hidden_strata": ["value", "nope"],
                                  "disguise_hidden_k": 2},
                                 {"disguise_hidden_strata": ["value"], "disguise_hidden_k": 2},
                                 {"disguise_hidden_strata": ["value"], "disguise_hidden_k": 0},
                                 {"disguise_hidden_strata": "value", "disguise_hidden_k": 1}])
def test_lane_d_bad_strata_are_refused(bad):
    from cascade.shared.config.lane_d import parse_lane_d

    with pytest.raises(ValueError, match=r"\[lane_d\] disguise_hidden_strata"):
        parse_lane_d({"public_weight": 0.5, **bad})


def test_lane_d_request_keeps_its_shape_and_groups(tmp_path):
    d = write_private_strata(tmp_path / "private").resolve()
    cfg = _ld(**ARM, aug_private_dir=str(d))
    uni = replace(cfg, disguise_hidden_strata=())
    for h in HASHES[:6]:
        spec = LD.disguise_request(cfg, contexts=[4096], block_hash=h, env=ENV)
        spec_u = LD.disguise_request(uni, contexts=[4096], block_hash=h, env=ENV)
        assert LD.check_disguise_request(LD.host_spec(spec)) is not None
        assert set(spec) == set(spec_u) and spec["families"] == spec_u["families"]
        assert LD.groups_of(cfg, spec) == LD.groups_of(uni, spec_u)
        assert set(spec["hidden"]) == set(spec_u["hidden"])
    spec3 = LD.disguise_request(cfg, contexts=[4096], block_hash=HASHES[0], seeds=3, env=ENV)
    assert [len(s["transforms"]) for s in spec3["hidden"]["seeds"]] == [6, 6, 6]
    assert LD.hidden_seeds(spec3) == 3


# ── lane B: the loader and the copies ──────────────────────────────────────


def test_lane_b_knob_parses_from_the_file_and_round_trips(tmp_path):
    from cascade.laneb_arch.config import ArchConfig, load_arch_config

    assert ArchConfig().disguise_hidden_strata == ()
    p = tmp_path / "laneb_arch.toml"
    p.write_text("[lane_b_arch]\n" + "".join(f"{k} = {json.dumps(v)}\n" for k, v in ARM.items()))
    got = load_arch_config(p)
    assert (got.disguise_hidden_k, got.disguise_hidden_strata) == (6, tuple(STRATA))
    p.write_text("[lane_b_arch]\ndisguise_hidden_strata = []\n")
    assert load_arch_config(p).disguise_hidden_strata == ()
    for bad in ({"disguise_hidden_k": 6, "disguise_hidden_strata": ["value"] * 5},
                {"disguise_hidden_k": 2, "disguise_hidden_strata": ["value", "nope"]},
                {"disguise_hidden_k": 0, "disguise_hidden_strata": ["any"]}):
        p.write_text("[lane_b_arch]\n" + "".join(f"{k} = {json.dumps(v)}\n"
                                                 for k, v in bad.items()))
        with pytest.raises(ValueError, match="disguise_hidden_strata"):
            load_arch_config(p)


def test_lane_b_copies_from_a_stratified_draw(tmp_path):
    import numpy as np

    from cascade.laneb_arch import disguise as DR
    from cascade.laneb_arch.config import ArchConfig

    from .test_disguise_public_draw import _pubwin

    d = write_private_strata(tmp_path / "private").resolve()
    cfg = replace(ArchConfig(), aug_private_dir=str(d), disguise_hidden_k=6,
                  disguise_public_k=1, disguise_hidden_strata=tuple(STRATA))
    rng = np.random.default_rng(4)
    pool = [_pubwin(i, rng) for i in range(140)]
    h, why = HD.plan(cfg, block_hash=HASHES[1], seeds=1, lane="lane_b", env=ENV)
    assert why == ""
    (names,) = _names(h)
    assert {TOY_CATEGORIES.get(n, "") for n in names} >= set(D.HIDDEN_CATEGORIES)
    fams = DR.job_families(cfg, HASHES[1])
    wins = DR.build_windows(pool, taken=set(), seed=7, block_hash=HASHES[1], settlement=900,
                            families=fams, per_family=D.ALL_WINDOWS, horizon=16, hidden=h)
    groups = DR.groups_of(wins, fams)
    assert groups == fams + tuple(f"h0.{j}" for j in range(6))
    assert DR.short_families(wins, groups, 10) == []
    assert not [w for w in wins if str(w["aug_family"]) in names]   # opaque labels only
