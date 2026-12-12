"""Owner 2026-12-11: a MarketCast fine-tune may declare its OWN eval context
per bar frequency (recipe ``eval_context``, carried in
``marketcast_meta.json``). The validator feeds that fine-tune only the last
n points of each window at that bar (and its covariate columns alike);
windows, the base and every satellite-checked number stay at the full
``eval_context_length``."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cascade.shared.config.marketcast import TIMESTRAL_PATCH, parse_marketcast
from cascade.shared.marketcast_recipe import (
    eval_context_map,
    meta_problem,
    parse_marketcast_recipe,
)
from cascade.validator.marketcast import trim_to_eval_context

MC = parse_marketcast({
    "suites": ["returns", "vol"], "assets": {"crypto": ["BTC", "ETH"]},
    "frequencies": {"returns": ["1m", "5m"], "vol": ["5m"]},
    "horizons": {"returns": ["1m", "5m"], "vol": ["5m"]}, "max_steps": 1000,
})


def _recipe(**over):
    r = {"target": "mkt:returns",
         "data": {"assets": {"crypto": ["BTC", "ETH"]}, "class_weights": {"crypto": 1.0},
                  "frequencies": ["1m", "5m"], "start": "2025-01-01", "end": "2025-01-02"},
         "context_length": 128, "horizon_mix": {"1m": 1.0, "5m": 1.0},
         "covariates": [], "augmentations": [],
         "objective": {"suite_weights": {"returns": 1.0, "vol": 0.5}},
         "optimizer": {"lr": 1e-3, "schedule": "cosine", "warmup_fraction": 0.1, "steps": 6,
                       "batch": 4, "weight_decay": 0.0, "clip": 1.0},
         "trainable": {"scope": "lora", "lora_rank": 2}, "synthetic_fraction": 0.0}
    r.update(over)
    return r


def test_the_recipe_declares_a_bounded_per_frequency_eval_context():
    assert parse_marketcast_recipe(_recipe(), MC).eval_context == ()
    r = parse_marketcast_recipe(_recipe(eval_context={"5m": 2048, "1m": 512}), MC)
    assert r.eval_context == (("1m", 512), ("5m", 2048))
    hi = int(MC.eval_context_length)
    for bad in ({"4h": 1024}, {"5m": TIMESTRAL_PATCH - 1}, {"5m": hi + 1}, {"5m": "8k"},
                ["5m", 2048]):
        with pytest.raises(ValueError, match="eval_context"):
            parse_marketcast_recipe(_recipe(eval_context=bad), MC)


def test_the_meta_carries_it_and_the_validator_reads_minutes():
    r = parse_marketcast_recipe(_recipe(eval_context={"5m": 2048}), MC)
    meta = {"base_ref": MC.base_ref, "base_sha256": MC.base_sha256, "target": "mkt:returns",
            "covariates": [], "data_digest": "x", "recipe": asdict(r)}
    assert eval_context_map(meta, MC) == {5: 2048}
    assert meta_problem(meta, MC) == ""
    assert eval_context_map({"recipe": {}}, MC) == {} and eval_context_map({}, MC) == {}
    meta["recipe"]["eval_context"] = [["5m", 10 ** 9]]
    assert "eval_context" in meta_problem(meta, MC)            # the miner's fault


def test_trim_keeps_the_last_n_points_and_the_matching_covariate_columns():
    T, H = 20, 3
    w1 = SimpleNamespace(context=np.arange(T, dtype=float), freq_minutes=5)
    w2 = SimpleNamespace(context=np.arange(T, dtype=float), freq_minutes=1)
    past = [np.vstack([np.arange(T)] * 2).astype(float), None]
    known = [np.arange(T + H, dtype=float)[None], np.arange(T + H, dtype=float)[None]]
    fc = SimpleNamespace(eval_context={5: 8})
    c, p, k = trim_to_eval_context(fc, [w1, w2], [0, 1], past, known)
    assert c[0].tolist() == list(range(12, 20)) and c[1].tolist() == list(range(20))
    assert p[0].shape == (2, 8) and p[0][0, 0] == 12 and p[1] is None
    assert k[0].shape == (1, 8 + H) and k[0][0, 0] == 12 and k[0][0, -1] == T + H - 1
    assert k[1].shape == (1, T + H)
    c2, _p2, _k2 = trim_to_eval_context(SimpleNamespace(), [w1], [0], past, known)
    assert c2[0].size == T                                         # no map: untouched
    big = SimpleNamespace(eval_context={5: 10 ** 6})
    assert trim_to_eval_context(big, [w1], [0], past, known)[0][0].size == T


def test_the_pod_judge_receives_the_map_with_the_model():
    from cascade.validator import mkt_offload

    src = Path(mkt_offload.__file__).read_text(encoding="utf-8")
    assert '"eval_context": {str(k): int(v)' in src
    from cascade.validator import mkt_worker

    src = Path(mkt_worker.__file__).read_text(encoding="utf-8")
    assert 'fc.eval_context = {int(k): int(v) for k, v in (sp.get("eval_context") or {}).items()}' in src


def test_recipes_without_eval_context_keep_their_digest():
    from cascade.trainer.marketcast_leg import recipe_digest

    plain = parse_marketcast_recipe(_recipe(), MC)
    d = asdict(plain)
    d.pop("eval_context")
    d.pop("synthetic_channels")
    d.pop("accum_steps")            # 2026-12-12: dropped at the default
    d.pop("decay_to")
    import hashlib
    import json

    old = hashlib.sha256(json.dumps(d, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert recipe_digest(plain) == old
    assert recipe_digest(parse_marketcast_recipe(_recipe(eval_context={"5m": 2048}), MC)) != old
