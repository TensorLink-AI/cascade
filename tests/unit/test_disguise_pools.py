"""Owner 2027-01-01 (review P0): the hidden disguises' ELIGIBILITY POOLS.
An ordinary duel draws only from the private manifest's ``"main"`` pool
(``"disguise_pool"`` absent = main); ``"challenge"`` and ``"reserve"``
transforms are never drawn (cascade/shared/aug_registry.py THE ELIGIBILITY
POOLS, cascade/shared/disguise_hidden.py). Numpy only; the private
transforms are toys (tests/unit/aug_private_fixture.py)."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import replace

import pytest

from cascade.shared import aug_registry as R
from cascade.shared import disguise_hidden as HD
from cascade.validator import lane_d_disguise as LD

from .aug_private_fixture import (
    SALT,
    TOY_CATEGORIES,
    TOY_MAIN,
    TOY_POOLS,
    write_private_pools,
    write_private_strata,
)

HASHES = [f"0x{i:064x}" for i in range(40)]
ENV = {R.SALT_ENV: SALT}
STRATA = ["value", "temporal", "regime", "memory", "blend", "any"]
ARM = {"disguise_families": ["tsmix", "tirex"], "disguise_public_k": 1,
       "disguise_hidden_k": 6}
HELD = set(TOY_POOLS)


def _ld(**over):
    from cascade.shared.config.lane_d import parse_lane_d

    return parse_lane_d({"public_weight": 0.5, "disguise_mode": "enforce", **over})


def _names(h) -> list[list[str]]:
    return [[t["name"] for t in s["transforms"]] for s in h["seeds"]]


def _old_commitment(h) -> str:
    body = {"registry_sha256": h.get("registry_sha256"), "seeds": h.get("seeds")}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


# ── the tags ───────────────────────────────────────────────────────────────


def test_pool_tags_default_to_main_and_fail_closed(tmp_path):
    reg = R.load_private(write_private_strata(tmp_path / "plain").resolve())
    assert set(R.pool_tags(reg).values()) == {R.MAIN_POOL} and not R.pool_tagged(reg)
    assert R.bad_pool_tags(reg) == []
    d = write_private_pools(tmp_path / "pools",
                            pools={**TOY_POOLS, "flip": "Main", "trend": 3}).resolve()
    reg = R.load_private(d)
    tags = R.pool_tags(reg)
    assert R.pool_tagged(reg)
    assert {n for n, p in tags.items() if p == R.CHALLENGE_POOL} == {"toy0", "toy4"}
    assert {n for n, p in tags.items() if p == R.RESERVE_POOL} == {"toy3", "offset"}
    assert tags["flip"] == tags["trend"] == ""            # unknown value: in no pool
    assert tags["scale_noise"] == R.MAIN_POOL              # untagged: main
    bad = R.bad_pool_tags(reg)
    assert len(bad) == 2 and not set(bad) & set(reg.transforms)   # labels, never names


def test_the_disguise_pool_keeps_main_only(tmp_path):
    from cascade.shared.aug_honest import EntryRule

    cfg = _ld(**ARM)
    plain = R.load_private(write_private_strata(tmp_path / "plain").resolve())
    old = [n for n in R.admitted(plain, EntryRule.of(cfg)) if plain.transforms[n].history_levels]
    # untagged: exactly the pre-pools rule (admitted + history-only)
    assert R.disguise_pool(plain, EntryRule.of(cfg)) == old and len(old) == 11
    reg = R.load_private(write_private_pools(tmp_path / "pools").resolve())
    assert R.disguise_pool(reg, EntryRule.of(cfg)) == sorted(TOY_MAIN)
    # an explicit "main" on every entry is the untagged pool
    every = write_private_pools(tmp_path / "every",
                                pools={n: "main" for n in plain.transforms}).resolve()
    assert R.disguise_pool(R.load_private(every), EntryRule.of(cfg)) == old


# ── the draw ───────────────────────────────────────────────────────────────


def test_an_untagged_manifest_is_byte_identical(tmp_path):
    d = write_private_strata(tmp_path / "plain").resolve()
    for strata in ((), tuple(STRATA)):
        cfg = _ld(**ARM, aug_private_dir=str(d), disguise_hidden_strata=list(strata))
        for h in HASHES[:8]:
            for seeds in (1, 3):
                got, why = HD.plan(cfg, block_hash=h, seeds=seeds, lane="lane_d", env=ENV)
                assert why == "" and set(got) == {"private_dir", "registry_sha256", "seeds"}
                assert HD.commitment(got) == _old_commitment(got)
                assert HD.pool_of(got) is None


@pytest.mark.parametrize("strata", [(), tuple(STRATA)])
@pytest.mark.parametrize("lane", ["lane_d", "lane_b"])
def test_challenge_and_reserve_are_never_drawn(tmp_path, strata, lane):
    d = write_private_pools(tmp_path / "pools").resolve()
    cfg = _ld(**ARM, aug_private_dir=str(d), disguise_hidden_strata=list(strata))
    seen = set()
    for h in HASHES:
        got, why = HD.plan(cfg, block_hash=h, seeds=3, lane=lane, env=ENV)
        assert why == "", why
        HD.check_spec(got)
        for names in _names(got):
            assert len(set(names)) == 6 and not set(names) & HELD, names
            seen |= set(names)
        p = HD.pool_of(got)
        assert p is not None and p["rule"] == R.POOL_RULE and len(p["commitment"]) == 64
        text = json.dumps({k: v for k, v in got.items() if k != "private_dir"})
        assert "challenge" not in text and "reserve" not in text
        assert "disguise_pool" not in text
    # every main transform is reachable
    assert seen == set(TOY_MAIN)


def test_the_strata_fall_back_inside_main(tmp_path, caplog):
    # the only memory toy is in challenge: the memory slot falls back to "any"
    # (counts only), drawn from main
    d = write_private_pools(tmp_path / "pools").resolve()
    cfg = _ld(**ARM, aug_private_dir=str(d), disguise_hidden_strata=STRATA)
    with caplog.at_level(logging.WARNING, logger=HD.__name__):
        got, why = HD.plan(cfg, block_hash=HASHES[3], seeds=3, lane="lane_d", env=ENV)
    assert why == ""
    for names in _names(got):
        assert "toy4" not in names and not set(names) & HELD
        cats = {TOY_CATEGORIES.get(n, "") for n in names}
        assert "memory" not in cats and {"value", "temporal", "regime", "blend"} <= cats
    msgs = [r.getMessage() for r in caplog.records]
    assert any("memory 3" in m for m in msgs), msgs
    assert not [m for m in msgs for n in R.load_private(d).transforms if n in m]


def test_untagged_vs_all_main_draws_the_same_transforms(tmp_path):
    plain = write_private_strata(tmp_path / "plain").resolve()
    reg = R.load_private(plain)
    every = write_private_pools(tmp_path / "every",
                                pools={n: "main" for n in reg.transforms}).resolve()
    for h in HASHES[:6]:
        a, _ = HD.plan(_ld(**ARM, aug_private_dir=str(plain)), block_hash=h, seeds=3,
                       lane="lane_d", env=ENV)
        b, _ = HD.plan(_ld(**ARM, aug_private_dir=str(every)), block_hash=h, seeds=3,
                       lane="lane_d", env=ENV)
        assert a["seeds"] == b["seeds"]                    # same names, seeds, order
        assert "pool" not in a and HD.pool_of(b) is not None
        assert HD.commitment(a) != HD.commitment(b)        # the record shows the rule


def test_the_pool_commitment_pins_the_eligible_set(tmp_path):
    d1 = write_private_pools(tmp_path / "a").resolve()
    d2 = write_private_pools(tmp_path / "b", pools={**TOY_POOLS, "flip": "reserve"}).resolve()
    cfg1 = _ld(**ARM, aug_private_dir=str(d1))
    cfg2 = _ld(**ARM, aug_private_dir=str(d2))
    a, _ = HD.plan(cfg1, block_hash=HASHES[0], seeds=1, lane="lane_d", env=ENV)
    a2, _ = HD.plan(cfg1, block_hash=HASHES[9], seeds=1, lane="lane_d", env=ENV)
    b, _ = HD.plan(cfg2, block_hash=HASHES[0], seeds=1, lane="lane_d", env=ENV)
    # one pool, one commitment (whatever the block); another pool, another
    assert a["pool"] == a2["pool"] and a["pool"] != b["pool"]
    # the lane is in it, and it is the salted HMAC of the main names
    c, _ = HD.plan(cfg1, block_hash=HASHES[0], seeds=1, lane="lane_b", env=ENV)
    assert c["pool"]["commitment"] != a["pool"]["commitment"]
    assert a["pool"]["commitment"] == R.pool_commitment(
        bytes.fromhex(SALT), lane="lane_d", registry_sha256=a["registry_sha256"],
        pool=sorted(TOY_MAIN))
    # the draw commitment (the retro record's, signed) folds the pool in
    assert HD.commitment(a) != _old_commitment(a)
    body = {"registry_sha256": a["registry_sha256"], "seeds": a["seeds"], "pool": a["pool"]}
    assert HD.commitment(a) == hashlib.sha256(json.dumps(body, sort_keys=True)
                                              .encode()).hexdigest()


def test_a_short_main_pool_fails_closed(tmp_path):
    tags = {**TOY_POOLS, "flip": "challenge", "trend": "nope"}       # main = 5 < 6
    d = write_private_pools(tmp_path / "pools", pools=tags).resolve()
    for strata in ((), tuple(STRATA)):
        cfg = _ld(**ARM, aug_private_dir=str(d), disguise_hidden_strata=list(strata))
        got, why = HD.plan(cfg, block_hash=HASHES[0], seeds=1, lane="lane_d", env=ENV)
        assert got is None and "hidden pool short" in why
        assert not [n for n in R.load_private(d).transforms if n in why]


def test_an_unknown_tag_is_logged_by_count_only(tmp_path, caplog):
    d = write_private_pools(tmp_path / "pools", pools={**TOY_POOLS, "toy5": "chalenge"}
                            ).resolve()
    cfg = _ld(**ARM, aug_private_dir=str(d))
    with caplog.at_level(logging.WARNING, logger=HD.__name__):
        got, why = HD.plan(cfg, block_hash=HASHES[1], seeds=1, lane="lane_d", env=ENV)
    assert why == "" and "toy5" not in _names(got)[0]
    (m,) = [r.getMessage() for r in caplog.records if "disguise hidden pools" in r.getMessage()]
    assert "1 manifest entry" in m and "toy5" not in m and "chalenge" not in m


# ── the eval host ──────────────────────────────────────────────────────────


def _parents(n=60):
    import numpy as np

    rng = np.random.default_rng(3)
    out = []
    for i in range(n):
        y = 10 + np.cumsum(rng.normal(0, 1, 320))
        out.append({"window_id": f"w{i:03d}", "series_id": f"s{i % 30}", "source": "src",
                    "family": f"f{i % 3}", "freq": "H", "seasonal_period": 24,
                    "history": y[:288], "target": y[288:]})
    return out


def _build(h):
    from cascade.validator.lane_d_aug import MAX_DRAWS, MIN_FINITE_HISTORY, _series_id, dataset_key

    return HD.build(_parents(), h, copy_id=LD.copy_id, horizon_of=lambda p: 32,
                    max_history=512, min_finite_history=MIN_FINITE_HISTORY,
                    max_draws=MAX_DRAWS, dataset_key=dataset_key, series_id=_series_id)


def test_the_host_checks_the_pool_record_and_refuses_a_non_main_draw(tmp_path):
    d = write_private_pools(tmp_path / "pools").resolve()
    cfg = _ld(**ARM, aug_private_dir=str(d))
    h, _ = HD.plan(cfg, block_hash=HASHES[2], seeds=1, lane="lane_d", env=ENV)
    assert LD.check_disguise_request(LD.host_spec(LD.disguise_request(
        cfg, contexts=[4096], block_hash=HASHES[2], env=ENV))) is not None
    wins = _build(h)
    assert wins and {w["aug_family"] for w in wins} <= set(HD.labels(h))
    for bad in ({"rule": "any/1", "commitment": "0" * 64}, {"rule": R.POOL_RULE},
                {"rule": R.POOL_RULE, "commitment": "ab"}, "main"):
        with pytest.raises(ValueError, match="hidden spec pool"):
            HD.check_spec({**h, "pool": bad})
    # a spec under the main-only rule naming a challenge transform: refused,
    # with a generic code (no name)
    t = json.loads(json.dumps(h))
    t["seeds"][0]["transforms"][0]["name"] = "toy4"
    with pytest.raises(HD.HiddenBuildError) as e:
        _build(t)
    assert "aug_pool_mismatch" in str(e.value) and "toy4" not in str(e.value)
    # a pre-pools spec (no pool record) builds as before
    t.pop("pool")
    assert _build(t)


# ── the request, both lanes ────────────────────────────────────────────────


def test_lane_d_request_keeps_the_public_draw_and_records_the_pool(tmp_path):
    plain = write_private_strata(tmp_path / "plain").resolve()
    pools = write_private_pools(tmp_path / "pools").resolve()
    for h in HASHES[:8]:
        a = LD.disguise_request(_ld(**ARM, aug_private_dir=str(plain)), contexts=[4096],
                                block_hash=h, env=ENV)
        b = LD.disguise_request(_ld(**ARM, aug_private_dir=str(pools)), contexts=[4096],
                                block_hash=h, env=ENV)
        # #1170 public_k: the drawn public family does not depend on the pools
        assert a["families"] == b["families"] and len(b["families"]) == 1
        assert LD.groups_of(_ld(**ARM), a) == LD.groups_of(_ld(**ARM), b)
        assert set(b["hidden"]) == set(a["hidden"]) | {"pool"}
        assert LD.host_spec(b)["hidden"]["pool"] == b["hidden"]["pool"]


def test_lane_b_copies_from_main_only(tmp_path):
    import numpy as np

    from cascade.laneb_arch import disguise as DR
    from cascade.laneb_arch.config import ArchConfig
    from cascade.shared import disguise as D

    from .test_disguise_public_draw import _pubwin

    d = write_private_pools(tmp_path / "pools").resolve()
    cfg = replace(ArchConfig(), aug_private_dir=str(d), disguise_hidden_k=6,
                  disguise_public_k=1, disguise_hidden_strata=tuple(STRATA))
    rng = np.random.default_rng(4)
    pool = [_pubwin(i, rng) for i in range(140)]
    h, why = HD.plan(cfg, block_hash=HASHES[1], seeds=1, lane="lane_b", env=ENV)
    assert why == "" and not set(_names(h)[0]) & HELD
    fams = DR.job_families(cfg, HASHES[1])
    wins = DR.build_windows(pool, taken=set(), seed=7, block_hash=HASHES[1], settlement=900,
                            families=fams, per_family=D.ALL_WINDOWS, horizon=16, hidden=h)
    groups = DR.groups_of(wins, fams)
    assert groups == fams + tuple(f"h0.{j}" for j in range(6))
    assert DR.short_families(wins, groups, 10) == []
