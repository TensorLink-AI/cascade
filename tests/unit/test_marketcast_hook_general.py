"""Lane C general training extensions (owner 2026-12-12) — the torch-free half.

Recipe keys ``optimizer.accum_steps`` / ``optimizer.decay_to`` (parse,
bounds, the job hand-off round trip, records that leave defaults out so
existing recipes keep their digest) and the ``forward`` hook in the static
``train.py`` check. The training behaviour is in
``test_marketcast_hook_general_gpu.py`` (torch; never on the prod box).
"""

from __future__ import annotations

import copy

import pytest

from cascade.shared.marketcast_recipe import (
    DECAY_TARGETS,
    MAX_ACCUM_STEPS,
    TRAIN_HOOK_FUNCTIONS,
    MarketCastRecipe,
    dataclass_from_json,
    dataclass_to_json,
    parse_marketcast_recipe,
    recipe_record,
    train_py_problem,
)
from cascade.trainer.marketcast_leg import TrainHooks, recipe_digest
from tests.unit.test_marketcast_train_hook import MC, _recipe

# recipe_digest(_recipe()) on main before these keys existed (56ed80eb)
MAIN_DIGEST = "59e62ceedcc021d66cbe0d54d37c1fb79443df76cdec8c01a38761da08d0af6b"


def _with_opt(**kw):
    r = copy.deepcopy(_recipe())
    r["optimizer"].update(kw)
    return r


def test_defaults_and_existing_recipes_keep_their_digest():
    rc = parse_marketcast_recipe(_recipe(), MC)
    assert (rc.accum_steps, rc.decay_to) == (1, "zero")
    assert recipe_digest(rc) == MAIN_DIGEST
    # spelling the defaults out changes nothing either
    explicit = parse_marketcast_recipe(_with_opt(accum_steps=1, decay_to="zero"), MC)
    assert explicit == rc and recipe_digest(explicit) == MAIN_DIGEST
    rec = recipe_record(rc)
    assert "accum_steps" not in rec and "decay_to" not in rec


def test_new_keys_parse_and_bind_the_digest():
    rc = parse_marketcast_recipe(_with_opt(accum_steps=4, decay_to="base"), MC)
    assert (rc.accum_steps, rc.decay_to) == (4, "base")
    rec = recipe_record(rc)
    assert rec["accum_steps"] == 4 and rec["decay_to"] == "base"
    d = {recipe_digest(rc),
         recipe_digest(parse_marketcast_recipe(_with_opt(accum_steps=4), MC)),
         recipe_digest(parse_marketcast_recipe(_with_opt(decay_to="base"), MC)),
         MAIN_DIGEST}
    assert len(d) == 4
    assert parse_marketcast_recipe(_with_opt(accum_steps=MAX_ACCUM_STEPS), MC).accum_steps == 16
    assert DECAY_TARGETS == ("zero", "base")


@pytest.mark.parametrize("kw,match", [
    ({"accum_steps": 0}, "accum_steps"),
    ({"accum_steps": MAX_ACCUM_STEPS + 1}, "accum_steps"),
    ({"accum_steps": 2.0}, "accum_steps"),
    ({"accum_steps": True}, "accum_steps"),
    ({"decay_to": "init"}, "decay_to"),
    ({"decay_to": None}, "decay_to"),
    ({"decay_to": ["base"]}, "decay_to"),
])
def test_new_keys_are_bounded(kw, match):
    with pytest.raises(ValueError, match=match):
        parse_marketcast_recipe(_with_opt(**kw), MC)


def test_unknown_optimizer_key_is_still_refused():
    with pytest.raises(ValueError):
        parse_marketcast_recipe(_with_opt(accumulate=2), MC)


def test_job_handoff_round_trips_the_new_fields():
    rc = parse_marketcast_recipe(_with_opt(accum_steps=3, decay_to="base"), MC)
    assert dataclass_from_json(MarketCastRecipe, dataclass_to_json(rc)) == rc
    # a job written before the fields existed still loads (defaults)
    old = parse_marketcast_recipe(_recipe(), MC)
    import json

    d = json.loads(dataclass_to_json(old))
    d.pop("accum_steps")
    d.pop("decay_to")
    assert dataclass_from_json(MarketCastRecipe, json.dumps(d)) == old


def test_forward_hook_is_a_known_hook_everywhere():
    assert "forward" in TRAIN_HOOK_FUNCTIONS
    assert set(TrainHooks.NAMES) == set(TRAIN_HOOK_FUNCTIONS)
    src = "def forward(fwd, context, steps, past, known, info):\n" \
          "    return fwd(context, steps, past, known)\n"
    assert train_py_problem(src) == ""


def test_info_carries_eval_forward_and_read_only_base_params():
    calls = []

    def ev(c, s, p, k):
        calls.append((c, s, p, k))
        return "q"

    h = TrainHooks({}, recipe_json={}, total_steps=1, levels=(0.5,), cutoff=0.0, seed=0)
    info = h.base_info()
    assert info["eval_forward"] is None and info["base_params"] is None
    h.bind(eval_forward=ev, base_params={"w": 1})
    info = h.base_info()
    assert info["eval_forward"]("ctx", 4.0) == "q" and calls == [("ctx", 4, None, None)]
    assert dict(info["base_params"]) == {"w": 1}
    with pytest.raises(TypeError):
        info["base_params"]["w"] = 2
