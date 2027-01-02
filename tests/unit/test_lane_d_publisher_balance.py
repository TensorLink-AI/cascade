"""Publisher balancing of the extra public sources (owner 2027-01-02: the
simplest rule that works, default off): ``[lane_d]
public_extra_publisher_balance_from_block`` > 0 splits the extra budget
equally per publisher, then equally over each publisher's sources, under the
same per-source caps. Off (0, or a boundary before the block, or no extra
source in force) is byte for byte the equal per-source split, and the live
draw (base sources only) is unchanged."""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace as NS

import pytest

from cascade.eval import lane_d_public_extra as EX

# extra_fixed_quotas over the release registry's 34 sources at shares 0.03 /
# 0.05 / 0.20, computed BEFORE this change (main 8f7dcf09, #1203)
GOLDEN_OFF = "c92c3cdccaff2fc41266cf8a9b4ca9a7c2364ab5fba8f6ccbec2e2f8db28c557"


def _cfg(share=0.03, balance=0, names=None):
    reg = EX.extra_sources()
    return NS(public_extra_sources=tuple(sorted(reg) if names is None else names),
              public_extra_from_block=10, public_extra_share=share,
              public_extra_source_cap=0.02, public_extra_small_cap=0.01,
              public_extra_small_values=20_700_000,
              public_extra_publisher_balance_from_block=balance)


def test_knob_parses_default_off_round_trips_and_is_release_only():
    from cascade.shared.config.lane_d import LaneDConfig, parse_lane_d
    from cascade.shared.netconfig_bounds import RELEASE_ONLY_KEYS
    from tests.accept.w_hz.helpers import BAND_RAW

    k = "public_extra_publisher_balance_from_block"
    assert getattr(LaneDConfig(), k) == 0
    assert getattr(parse_lane_d(dict(BAND_RAW), era_blocks_at=lambda _b: 3600), k) == 0
    assert getattr(parse_lane_d({**BAND_RAW, k: 12345}, era_blocks_at=lambda _b: 3600), k) == 12345
    for bad in (-1, "x", 1.5):
        with pytest.raises(ValueError):
            parse_lane_d({**BAND_RAW, k: bad}, era_blocks_at=lambda _b: 3600)
    assert ("lane_d", k) in RELEASE_ONLY_KEYS
    import inspect

    from cascade.validator import lane_d as LD
    assert f'"{k}"' in inspect.getsource(LD)      # a box-side key of the judge request


def test_every_release_source_names_a_publisher_20_in_all():
    reg = EX.extra_sources()
    assert all(s.publisher for s in reg.values())
    assert len({s.publisher for s in reg.values()}) == 20 and len(reg) == 34


def test_off_is_the_per_source_split_byte_for_byte():
    reg = EX.extra_sources()
    vals = {k: v.total_values for k, v in reg.items()}
    out = [EX.extra_fixed_quotas(_cfg(s), vals, 5000) for s in (0.03, 0.05, 0.2)]
    assert hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest() == GOLDEN_OFF
    # public_plan: knob 0, or a boundary before the block, gives the same quotas
    idx = {**{n: "/idx/" + n for n in ("gift_eval_pretrain", "rmisc")},
           **{n: "/idx/" + n for n in reg}}
    for balance, boundary in ((0, 100), (10**9, 100)):
        _i, fixed = EX.public_plan(_cfg(0.03, balance), boundary, idx, total=5000)
        assert fixed == out[0]


def test_the_live_draw_is_unchanged_with_the_knob_set_and_no_extra_in_force():
    idx = {n: "/idx/" + n for n in ("gift_eval_pretrain", "rmisc")}
    for balance in (0, 1, 10**9):
        got, fixed = EX.public_plan(_cfg(0.03, balance, names=()), 100, idx, total=5000)
        assert fixed is None and sorted(got) == ["gift_eval_pretrain", "rmisc"]


def test_on_each_publisher_gets_an_equal_share_under_the_source_caps():
    reg = EX.extra_sources()
    vals = {k: v.total_values for k, v in reg.items()}
    pubs = {k: v.publisher for k, v in reg.items()}
    q = EX.extra_fixed_quotas(_cfg(0.03), vals, 5000, pubs)
    assert sum(q.values()) == 150
    per = {}
    for k, n in q.items():
        per[pubs[k]] = per.get(pubs[k], 0) + n
    assert max(per.values()) - min(per.values()) <= 1           # 150 / 20 publishers
    for p in set(pubs.values()):                                # even inside a publisher
        ks = [q[k] for k in q if pubs[k] == p]
        assert max(ks) - min(ks) <= 1
    # caps still bind: a publisher whose sources are capped hands the rest on
    small = EX.extra_fixed_quotas(NS(**{**vars(_cfg(0.30)), "public_extra_small_cap": 0.001,
                                        "public_extra_source_cap": 0.001}), vals, 5000, pubs)
    assert max(small.values()) <= 5
    # public_plan applies it from the block on
    idx = {**{n: "/idx/" + n for n in ("gift_eval_pretrain", "rmisc")},
           **{n: "/idx/" + n for n in reg}}
    _i, fixed = EX.public_plan(_cfg(0.03, 50), 100, idx, total=5000)
    assert fixed == q
    with pytest.raises(ValueError, match="publisher"):
        EX.extra_fixed_quotas(_cfg(0.03), vals, 5000, {**pubs, next(iter(pubs)): ""})
