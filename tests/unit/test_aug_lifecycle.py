"""The adaptive augmentation guard's lifecycle (owner 2026-12-28; fixes owner
2026-12-28 21:40, "Ok to all"): the satisfiable budget, the one-time
surprise check and its refill, nothing drawn on an empty main, the monitor
(learned, and broken on the OUTSIDE honest panel only) and the records.
Numpy only."""

from __future__ import annotations

import json
import os

import pytest

from cascade.shared import aug_lifecycle as LC

from .aug_private_fixture import SALT

S = bytes.fromhex(SALT)
NAMES = [f"t{i:02d}" for i in range(10)]


def _pool(held=3, reserve=3, main_min=4, names=NAMES):
    p = LC.new_pool("lane_d")
    LC.sync(p, admitted=names, salt=S, boundary=100, heldback_size=held, main_min=main_min,
            reserve_size=reserve, now=0)
    return p


def _sizes(p):
    return tuple(len(LC.names(p, s)) for s in ("main", "held_back", "reserve"))


# ── the budget ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("a,want", [(10, (4, 3, 3)), (21, (12, 3, 6)), (5, (4, 1, 0)),
                                    (7, (4, 3, 0)), (3, (3, 0, 0)), (0, (0, 0, 0))])
def test_the_budget_is_always_satisfiable(a, want):
    got = LC.budget(a, main_min=4, heldback_size=3, reserve_size=6 if a == 21 else 3)
    assert (got["main"], got["held_back"], got["reserve"]) == want
    for n in range(0, 30):
        for h in range(0, 5):
            for r in range(0, 8):
                b = LC.budget(n, main_min=4, heldback_size=h, reserve_size=r)
                assert min(b.values()) >= 0 and sum(b.values()) == n
                assert b["main"] >= min(n, 4)


def test_first_sync_assigns_by_a_salted_order_then_new_ones_wait_in_reserve():
    p = _pool()
    held, main, res = LC.names(p, "held_back"), LC.names(p, "main"), LC.names(p, "reserve")
    assert _sizes(p) == (4, 3, 3)
    assert not set(held) & set(main) and not set(res) & set(main) and not set(held) & set(res)
    assert LC.names(_pool(), "held_back") == held                  # deterministic in the salt
    q = LC.new_pool("lane_d")
    LC.sync(q, admitted=NAMES, salt=b"z" * 32, boundary=100, heldback_size=3, main_min=4,
            reserve_size=3, now=0)
    assert _sizes(q) == (4, 3, 3)
    evs = LC.sync(p, admitted=[*NAMES, "new1"], salt=S, boundary=101, heldback_size=3,
                  main_min=4, reserve_size=3, now=0)
    assert p["transforms"]["new1"]["status"] == "reserve"
    assert [e["new"] for e in evs if e.get("kind") == "status"] == ["reserve"]
    assert all(t["history"] for t in p["transforms"].values())


def test_a_short_budget_alerts_and_never_goes_negative():
    """#1150 gave 5 admitted transforms main 2, held 3, reserve 5 - 3 - 4 < 0."""
    p = LC.new_pool("lane_d")
    evs = LC.sync(p, admitted=NAMES[:5], salt=S, boundary=1, heldback_size=3, main_min=4,
                  reserve_size=6, now=0)
    assert _sizes(p) == (4, 1, 0)
    assert [e["alert"] for e in evs if e.get("kind") == "alert"] == ["budget_short",
                                                                      "heldback_short"]
    # the same shortage is not re-alerted every settlement
    evs = LC.sync(p, admitted=NAMES[:5], salt=S, boundary=2, heldback_size=3, main_min=4,
                  reserve_size=6, now=0)
    assert not [e for e in evs if e.get("kind") == "alert"]


# ── the draw ─────────────────────────────────────────────────────────────────


def test_plan_draws_main_only_and_adds_the_held_back_set_for_a_new_king():
    p = _pool()
    pl = LC.plan(p, salt=S, tag="x", block_hash="0xb1", k=4, king="K1", present=NAMES)
    sets = {t["name"]: t["set"] for t in pl["transforms"]}
    assert sum(v == "main" for v in sets.values()) == 4 and pl["surprise"]
    assert {n for n, v in sets.items() if v == "held_back"} == set(LC.names(p, "held_back"))
    assert pl["held"] == LC.names(p, "held_back") and pl["reason"] is None
    assert all(sets[n] == "main" for n in LC.names(p, "main") if n in sets)
    assert all(len(t["seed"]) == 64 for t in pl["transforms"]) and SALT not in json.dumps(pl)
    none = LC.plan(p, salt=S, tag="x", block_hash="0xb1", k=4, king=None, present=NAMES)
    assert not none["surprise"] and all(t["set"] == "main" for t in none["transforms"])
    sub = LC.plan(p, salt=S, tag="x", block_hash="0xb1", k=10, king=None,
                  present=LC.names(p, "main")[:2])
    assert {t["name"] for t in sub["transforms"]} == set(LC.names(p, "main")[:2])


def test_an_empty_main_draws_nothing_and_never_sends_the_held_back_set():
    """#1150 rule A: main empty, the held-back copies went live every settlement."""
    p = _pool()
    for n in LC.names(p, "main"):
        p["transforms"][n]["status"] = "retired"
    for b in range(5):
        pl = LC.plan(p, salt=S, tag="x", block_hash=f"0x{b:02x}", k=4, king="K1", present=NAMES)
        assert pl["transforms"] == [] and not pl["surprise"] and pl["reason"] == "main_empty"
    assert not LC.surprise_due(p, "K1", NAMES)


# ── the surprise check ──────────────────────────────────────────────────────


def _send(p, king, b):
    pl = LC.plan(p, salt=S, tag="x", block_hash=f"0x{b:04x}", k=4, king=king, present=NAMES)
    if pl["surprise"]:
        LC.mark_surprise(p, king=king, held=pl["held"], boundary=b, now=b)
    return pl


def test_a_king_gets_its_surprise_once_even_unscored():
    p = _pool()
    first = _send(p, "K1", 1)
    assert first["surprise"] and LC.surprise_pending(p, "K1")
    for b in range(2, 6):                                  # never re-sent, scored or not
        pl = _send(p, "K1", b)
        assert not pl["surprise"] and {t["set"] for t in pl["transforms"]} == {"main"}
    res = LC.surprise([0.1] * 5, [0.1] * 40)
    assert res["status"] == "short"
    LC.apply_surprise(p, king="K1", result=res, held=first["held"], boundary=6,
                      heldback_size=3, present=NAMES, gaming_alert=0.05, now=6)
    assert p["kings"]["K1"]["surprise"]["status"] == "short"
    assert not LC.surprise_due(p, "K1", NAMES) and not LC.surprise_pending(p, "K1")
    # a result for a king that was never sent a check records nothing
    assert LC.apply_surprise(p, king="K9", result=res, held=first["held"], boundary=7,
                             heldback_size=3, present=NAMES, gaming_alert=0.05) == []


def test_gaming_is_the_kings_gap_less_the_honest_models_gap():
    honest = LC.surprise([0.10] * 40, [0.09] * 40)
    gamer = LC.surprise([0.10] * 40, [-0.05] * 40)
    assert honest["status"] == "judged" and abs(honest["gaming"]) < 0.02
    assert gamer["gaming"] > 0.1 and gamer["honest_gap"] is None
    # the held-back transforms are harder for everyone: the honest model's gap is taken off
    mix = LC.surprise([0.10] * 40, [0.02] * 40, honest_main=[0.10] * 40,
                      honest_held=[0.03] * 40)
    assert mix["gap"] == pytest.approx(mix["gaming"] + mix["honest_gap"])
    assert mix["gap"] > 0.07 and abs(mix["gaming"]) < 0.02
    assert LC.surprise([0.1] * 40, [0.1] * 40, honest_main=[0.1] * 3,
                       honest_held=[0.1] * 40)["honest_gap"] is None      # too few honest copies


def test_refill_moves_a_used_set_live_only_with_a_full_fresh_set_and_alerts_otherwise():
    p = _pool(reserve=3)                            # main 4, held 3, reserve 3: two checks fresh
    seen = []
    for i, king in enumerate(["K1", "K2", "K3", "K4"]):
        pl = _send(p, king, 10 * i)
        assert pl["surprise"], king                 # every new king gets a check
        seen.append(tuple(pl["held"]))
        evs = LC.apply_surprise(p, king=king, result=LC.surprise([.1] * 30, [.1] * 30),
                                held=pl["held"], boundary=10 * i + 1, heldback_size=3,
                                present=NAMES, gaming_alert=1.0, now=10 * i + 1)
        alerts = [e.get("alert") for e in evs if e.get("kind") == "alert"]
        if i == 0:
            assert not alerts and _sizes(p) == (7, 3, 0)          # used set live, refilled
            assert all(p["transforms"][n]["status"] == "main" for n in seen[0])
        else:
            assert alerts == ["reserve_short"]                    # kept, never spent
            assert _sizes(p) == (7, 3, 0)
    assert seen[0] != seen[1] and seen[1] == seen[2] == seen[3]
    assert not set(seen[0]) & set(seen[1])
    # new admitted transforms rotate the kept set out at the next sync
    LC.sync(p, admitted=[*NAMES, "n1", "n2", "n3"], salt=S, boundary=99, heldback_size=3,
            main_min=4, reserve_size=3, now=99)
    assert LC.names(p, "held_back") == ["n1", "n2", "n3"]
    assert all(p["transforms"][n]["status"] == "main" for n in seen[1])


def test_the_held_back_set_is_never_drawn_live_over_a_long_run():
    p = _pool(reserve=3)
    kings = [f"K{i // 7}" for i in range(60)]
    for b, king in enumerate(kings):
        LC.sync(p, admitted=NAMES, salt=S, boundary=b, heldback_size=3, main_min=4,
                reserve_size=3, now=b)
        held_now = set(LC.names(p, "held_back"))
        pl = _send(p, king, b)
        mains = {t["name"] for t in pl["transforms"] if t["set"] == "main"}
        assert not mains & held_now
        if pl["surprise"]:
            LC.apply_surprise(p, king=king, result=LC.surprise([.1] * 30, [.1] * 30),
                              held=pl["held"], boundary=b, heldback_size=3, present=NAMES,
                              gaming_alert=1.0, now=b)
    assert all(p["kings"][k]["surprise"]["status"] == "judged" for k in set(kings))


# ── the monitor ─────────────────────────────────────────────────────────────


def _obs(p, b, king, ret, live, name="t00", honest=None):
    LC.observe(p, boundary=b, king=king, retention={name: {"n": 50, "retention": ret,
                                                           "edge_parent": .1, "edge_aug": .1}},
               honest={} if honest is None else {name: honest}, live_edge=live)


def _hon(**rets):
    return {m: {"n": 100, "retention": r, "edge_parent": 0.1, "edge_copy": None if r is None
                else 0.1 * r} for m, r in rets.items()}


def test_learned_flags_rising_retention_without_live_gain_and_a_reserve_one_replaces_it():
    p = _pool()
    main = LC.names(p, "main")[0]
    held = LC.names(p, "held_back")
    res0 = LC.names(p, "reserve")[0]
    for i, (r, e) in enumerate([(0.3, 0.05), (0.5, 0.05), (0.8, 0.055)]):
        _obs(p, 100 + i, f"K{i}", r, e, name=main)
    flags = LC.evaluate(p, learned_rise=0.25)
    assert [(f["transform"], f["kind"]) for f in flags] == [(main, "learned")]
    evs = LC.act(p, flags, boundary=103, heldback_size=3, present=NAMES, now=2)
    assert p["transforms"][main]["status"] == "retired"
    assert p["transforms"][res0]["status"] == "main"                 # from the reserve
    assert LC.names(p, "held_back") == held                          # the surprise set untouched
    assert any(e.get("alert") == "retired" and e["replacement"] == res0 for e in evs)
    assert not LC.evaluate(p, learned_rise=0.25)                     # retired: skipped


def test_kings_getting_better_everywhere_are_not_learned():
    p = _pool()
    main = LC.names(p, "main")[0]
    for i, (r, e) in enumerate([(0.3, 0.05), (0.5, 0.10), (0.8, 0.15)]):
        _obs(p, 100 + i, f"K{i}", r, e, name=main)
    assert LC.evaluate(p, learned_rise=0.25) == []
    q = _pool()
    for i in range(4):
        _obs(q, 100 + i, f"K{i}", 0.5, 0.05, name=main)
    assert LC.evaluate(q, learned_rise=0.25) == []
    r = _pool()
    for i, ret in enumerate([0.3, 0.5, 0.8]):
        _obs(r, 100 + i, f"K{i}", ret, None, name=main)
    assert LC.evaluate(r, learned_rise=0.25) == []


def test_broken_needs_an_outside_model_below_the_floor_k_times_in_a_row():
    p = _pool()
    main = LC.names(p, "main")[0]
    kw = {"learned_rise": 0.25, "broken_retention": 0.25, "broken_settlements": 3}
    seq = [0.10, 0.12, 0.60, 0.05, None, 0.20]          # reset at 0.60; None leaves it
    for i, r in enumerate(seq):
        _obs(p, 100 + i, "K", 0.5, 0.05, name=main, honest=_hon(**{"timestral-209m": r}))
        assert LC.evaluate(p, **kw) == [], i
        assert LC.evaluate(p, **kw) == []                # no new observation, no count
    _obs(p, 200, "K", 0.5, 0.05, name=main, honest=_hon(**{"timestral-209m": 0.0}))
    flags = LC.evaluate(p, **kw)
    assert [(f["transform"], f["kind"]) for f in flags] == [(main, "broken")]
    assert "timestral-209m" in flags[0]["detail"]


def test_a_hard_but_fair_disguise_is_never_broken():
    """12-28: the outside models keep 0.42-1.29 of their edge on every disguise;
    the #1150 rule (house mean-CRPS move > 0.15) retired everything by settlement 3."""
    p = _pool()
    main = LC.names(p, "main")[0]
    for i in range(60):
        r = 0.42 + 0.1 * ((i * 7) % 5) / 4
        _obs(p, 100 + i, "K", 0.5, 0.05, name=main,
             honest=_hon(**{"timestral-209m": r, "chronos-3": r + 0.05}))
        assert LC.evaluate(p, learned_rise=0.25, broken_retention=0.25,
                           broken_settlements=3) == []


def test_a_public_family_is_only_recommended_never_retired():
    p = _pool()
    for i, (r, e) in enumerate([(0.3, 0.05), (0.5, 0.05), (0.8, 0.05)]):
        _obs(p, 100 + i, f"K{i}", r, e, name="tsmix")
    flags = LC.evaluate(p, learned_rise=0.25)
    assert [f["transform"] for f in flags] == ["tsmix"]
    evs = LC.act(p, flags, boundary=103, heldback_size=3, present=NAMES, now=2)
    assert p["transforms"]["tsmix"]["status"] == "public"
    assert [e.get("alert") for e in evs] == ["recommend_retire"]
    assert LC.act(p, flags, boundary=104, heldback_size=3, present=NAMES, now=3) == []
    assert _sizes(p) == (4, 3, 3)                                    # nothing promoted


def test_honest_rows_without_a_king_are_still_observed():
    p = _pool()
    LC.observe(p, boundary=1, king=None, retention={}, honest={"t00": _hon(
        **{"timestral-209m": 0.9})}, live_edge=None)
    assert p["kings"] == {} and p["transforms"]["t00"]["honest"]["timestral-209m"]["obs"] == 1


# ── the file and the outputs ────────────────────────────────────────────────


def test_the_file_is_atomic_and_a_bad_one_is_never_overwritten(tmp_path):
    path = LC.pool_path(tmp_path / "lane_d_state.json")
    assert path.name == "lane_d_state_aug_pool.json"
    assert LC.read_pool(path, "lane_d") == LC.new_pool("lane_d")
    p = _pool()
    LC.save_pool(path, p)
    assert oct(os.stat(path).st_mode & 0o777) == "0o600"
    assert LC.read_pool(path, "lane_d") == json.loads(json.dumps(p))
    assert not list(tmp_path.glob(".*.tmp"))
    with pytest.raises(LC.PoolStateError):
        LC.read_pool(path, "lane_b_arch")
    path.write_text("{not json")
    with pytest.raises(LC.PoolStateError):
        LC.read_pool(path, "lane_d")
    assert path.read_text() == "{not json"
    old = dict(LC.new_pool("lane_d"), schema="cascade-aug-pool/1")     # #1150's, never deployed
    path.write_text(json.dumps(old))
    with pytest.raises(LC.PoolStateError):
        LC.read_pool(path, "lane_d")


def test_table_and_weekly_summary(tmp_path, capsys):
    p = _pool()
    pl = _send(p, "K1", 9)
    LC.apply_surprise(p, king="K1", result=LC.surprise([.2] * 30, [.05] * 30),
                      held=pl["held"], boundary=9, heldback_size=3, present=NAMES,
                      gaming_alert=0.05, now=1000)
    _obs(p, 10, "K1", 0.5, 0.05, name="t01", honest=_hon(**{"timestral-209m": 0.8}))
    LC.evaluate(p, learned_rise=0.25)
    rows = {r["transform"]: r for r in LC.table(p)}
    assert set(rows) == set(NAMES)
    assert rows["t01"]["honest"] == {"timestral-209m": {"retention": 0.8, "streak": 0}}
    line = LC.summary_line(p, now=1000 + 3600)
    assert line.startswith("aug pool lane_d: main=7 held_back=3 reserve=0")
    assert "surprise_checks=1" in line and "max_gaming=+" in line
    assert "surprise_checks=0" in LC.summary_line(p, now=1000 + 8 * 86400)
    path = tmp_path / "x_aug_pool.json"
    LC.save_pool(path, p)
    assert LC.main(["summary", str(path)]) == 0
    assert capsys.readouterr().out.startswith("aug pool lane_d")
