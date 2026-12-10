"""Owner 2026-12-10: a MarketCast leg streams its generator with max_length
>= 2 x the recipe's context (lane C trains at up to 32k; the global
[generator] max_length = 4096 is lane A's lockstep and stays untouched)."""

from dataclasses import dataclass

from cascade.shared.config.sections import GeneratorConfig
from cascade.trainer.worker import mkt_generator_config


@dataclass
class R:
    context_length: int


def test_lane_c_cap_follows_the_recipe_context_and_never_lowers_the_global():
    g = GeneratorConfig(corpus_n_series=16384, min_length=64, max_length=4096,
                        max_total_points=2_000_000_000, max_generate_seconds=600,
                        max_memory_mb=4096)
    assert mkt_generator_config(g, R(32768)).max_length == 65536
    assert mkt_generator_config(g, R(4096)).max_length == 8192
    assert mkt_generator_config(g, R(1024)) is g                 # 2048 < 4096: global kept
    assert g.max_length == 4096                                  # the global table is not mutated
    other = mkt_generator_config(g, R(32768))
    assert {k: v for k, v in vars(other).items() if k != "max_length"} == \
        {k: v for k, v in vars(g).items() if k != "max_length"}
