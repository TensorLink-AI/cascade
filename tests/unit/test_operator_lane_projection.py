"""A lane-scoped operator-billed leg is money-gated at ITS OWN projection.

2026-12-13: a 1xRTX4090 MarketCast make-good (a 10 h recipe) was gated at the
operator $/h ceiling (sized for lane A's 8-GPU legs) x its wall = $357 > the
$350 daily cap, so every redispatch was refused before renting. The gate now
projects a lane-scoped leg like its operator approval does: its own types
(narrowed to the miner's pinned type), each at its cheapest live offer (the
ceiling when none is known) x its own wall. A lane A leg is unchanged.
"""
from __future__ import annotations

import threading
from types import SimpleNamespace

from cascade.funding.gpu_choice import GpuChoice
from cascade.shared.config import RoundConfig
from cascade.trainer import money_guard

HK = "5DpyoY8pxp5xCXvErnuUDDygBT6rXQcTEBYJHBYo4rpPpGRT"
MKT = ("1xRTX4090", "1xA100", "1xH100", "8xH100")
OFFERS = {"1xRTX4090": 0.35, "1xA100": 1.2, "1xH100": 2.4, "8xH100": 19.0}


def _runner(tmp_path, *, scope=MKT, offers=OFFERS, wall_h=10.0):
    rnd = RoundConfig(funded_mode="required", funded_pod_sku="8xH100", epoch_blocks=900,
                      era_settlements=4, operator_max_price_per_hour=34.0,
                      funded_ready_timeout_seconds=1800.0, operator_daily_spend_cap_usd=350.0)
    r = SimpleNamespace(cfg=SimpleNamespace(round=rnd, subnet=SimpleNamespace(netuid=91)),
                        work_root=tmp_path, _funded_leg_failures={})
    r._leg_wall_seconds = lambda sku=None: wall_h * 3600.0
    r._funded_skus_for_rent = lambda: tuple(scope) if scope else ("8xH100",)
    r._operator_balance_reader = lambda: 10_000.0
    r._load_funded_ledger = lambda: []
    r._operator_offer_rates = lambda skus: {s: offers[s] for s in skus if s in offers}
    if scope is not None:
        loc = r.__dict__.setdefault("_leg_local_obj", threading.local())
        loc.mkt_rent_skus = tuple(scope)
    return r


GEN = SimpleNamespace(hotkey=HK, ref="vault/direct@sha256:" + "a" * 64)
PINNED_4090 = GpuChoice(gpu="1xRTX4090")


def test_a_pinned_4090_lane_c_make_good_projects_a_few_dollars_and_rents(tmp_path):
    r = _runner(tmp_path)
    sku, rate, hours, cost = money_guard.lane_operator_projection(r, GEN, PINNED_4090)
    assert (sku, rate, hours) == ("1xRTX4090", 0.35, 10.5)
    assert abs(cost - 3.675) < 1e-9
    assert money_guard.would_rent_refusal(r, GEN, operator=True,
                                          gpu_choice=PINNED_4090) == ("", "")


def test_with_no_offer_known_the_ceiling_applies_and_the_cap_still_refuses(tmp_path):
    r = _runner(tmp_path, offers={})
    why, cls = money_guard.would_rent_refusal(r, GEN, operator=True, gpu_choice=PINNED_4090)
    assert "daily spend cap" in why and "$357.00" in why and cls == "operator_blocked"


def test_a_fallback_choice_is_projected_on_the_dearest_allowed_type(tmp_path):
    r = _runner(tmp_path)
    sku, rate, _h, cost = money_guard.lane_operator_projection(
        r, GEN, GpuChoice(gpu="1xRTX4090", allow_fallback=True))
    assert (sku, rate) == ("8xH100", 19.0) and abs(cost - 199.5) < 1e-9


def test_a_lane_a_leg_is_unchanged(tmp_path):
    r = _runner(tmp_path, scope=None)
    assert money_guard.lane_operator_projection(r, GEN, PINNED_4090) is None
    assert money_guard.lane_choice_skus(r, PINNED_4090) is None
    # the ceiling x leg life, live offers ignored: 34 x 10.5 = 357 > 350
    why, _cls = money_guard.would_rent_refusal(r, GEN, operator=True, gpu_choice=PINNED_4090)
    assert "$357.00" in why


def test_an_unpinned_or_unlisted_choice_keeps_the_scope_list(tmp_path):
    r = _runner(tmp_path)
    assert money_guard.lane_choice_skus(r, None) == MKT
    assert money_guard.lane_choice_skus(r, GpuChoice(gpu="1xL40S")) == MKT
    assert money_guard.lane_choice_skus(r, PINNED_4090) == ("1xRTX4090",)


# ── the launch-time re-check (2026-12-13 04:19: #1087 missed this path) ──────

LEG = "cascade-n91-777-funded-abc-op"


class _Prov:
    name = "lium"

    def __init__(self):
        self.launched = 0

    def launch(self, spec):
        self.launched += 1
        return [LEG + "-0"]

    def price_of(self, pod_id):
        return 0.35


def test_a_lane_c_launch_is_rechecked_at_its_own_type_not_the_lane_a_ceiling(tmp_path):
    r = _runner(tmp_path)
    prov = money_guard.guard_operator_provider(r, _Prov())
    spec = SimpleNamespace(name_prefix=LEG, sku_choices=("1xRTX4090",), sku="")
    assert prov.launch(spec) == [LEG + "-0"]                 # was: $357 > $350 refused
    assert prov._provider.launched == 1


def test_a_lane_a_launch_keeps_the_ceiling_projection(tmp_path):
    import pytest

    from cascade.provision.core import OperatorRentsHeld

    r = _runner(tmp_path, scope=None)
    prov = money_guard.guard_operator_provider(r, _Prov())
    spec = SimpleNamespace(name_prefix=LEG, sku_choices=("1xRTX4090",), sku="")
    with pytest.raises(OperatorRentsHeld, match=r"\$357\.00"):
        prov.launch(spec)
    assert prov._provider.launched == 0
