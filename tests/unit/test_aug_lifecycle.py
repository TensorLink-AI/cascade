"""The adaptive augmentation guard's lifecycle (owner 2026-12-28): reserve
-> held_back -> main -> retired, the surprise check, the monitor and the
records. Numpy only."""

from __future__ import annotations

import json
import os

import pytest

from cascade.shared import aug_lifecycle as LC

from .aug_private_fixture import SALT

S = bytes.fromhex(SALT)
NAMES = [f"t{i:02d}" for i in range(10)]


def _pool(held=3):
    p = LC.new_pool("lane_d")
    LC.sync(p, admitted=NAMES, salt=S, boundary=100, heldback_size=held, now=0)
    return p


def test_first_sync_assigns_held_back_by_a_salted_order_then_new_ones_wait_in_reserve():
    p = _pool()
    held, main, res = LC.names(p, "held_back"), LC.names(p, "main"), LC.names(p, "reserve")
    # held_back, one refill in reserve, the rest live
    assert (len(held), len(res), len(main)) == (3, 3, 4)
    assert not set(held) & set(main) and not set(res) & set(main)
    small = LC.new_pool("lane_d")
    LC.sync(small, admitted=NAMES[:6], salt=S, boundary=1, heldback_size=3, main_min=4, now=0)
    assert [len(LC.names(small, s)) for s in ("held_back", "reserve", "main")] == [3, 0, 3]
    q = LC.new_pool("lane_d")
    LC.sync(q, admitted=NAMES, salt=b"z" * 32, boundary=100, heldback_size=3, now=0)
    p2 = _pool()
    assert LC.names(p2, "held_back") == held                       # deterministic in the salt
    evs = LC.sync(p, admitted=[*NAMES, "new1"], salt=S, boundary=101, heldback_size=3, now=0)
    assert p["transforms"]["new1"]["status"] == "reserve"
    assert [e["new"] for e in evs if e.get("kind") == "status"] == ["reserve"]
    assert all(t["history"] for t in p["transforms"].values())


def test_plan_draws_main_only_and_adds_the_held_back_set_for_a_new_king():
    p = _pool()
    pl = LC.plan(p, salt=S, tag="x", block_hash="0xb1", k=4, king="K1", present=NAMES)
    sets = {t["name"]: t["set"] for t in pl["transforms"]}
    assert sum(v == "main" for v in sets.values()) == 4 and pl["surprise"]
    assert {n for n, v in sets.items() if v == "held_back"} == set(LC.names(p, "held_back"))
    assert all(sets[n] == "main" for n in LC.names(p, "main") if n in sets)
    assert all(len(t["seed"]) == 64 for t in pl["transforms"]) and SALT not in json.dumps(pl)
    none = LC.plan(p, salt=S, tag="x", block_hash="0xb1", k=4, king=None, present=NAMES)
    assert not none["surprise"] and all(t["set"] == "main" for t in none["transforms"])
    # a transform no longer admitted is never drawn
    sub = LC.plan(p, salt=S, tag="x", block_hash="0xb1", k=10, king=None,
                  present=LC.names(p, "main")[:2])
    assert {t["name"] for t in sub["transforms"]} == set(LC.names(p, "main")[:2])


def test_the_surprise_check_scores_gaming_and_moves_held_back_to_main():
    honest = LC.surprise([0.10] * 40, [0.09] * 40)
    gamer = LC.surprise([0.10] * 40, [-0.05] * 40)
    assert honest["status"] == "judged" and abs(honest["gaming"]) < 0.02
    assert gamer["gaming"] > 0.1
    assert LC.surprise([0.1] * 5, [0.1] * 40)["status"] == "short"
    p = _pool()
    held = LC.names(p, "held_back")
    evs = LC.apply_surprise(p, king="K1", result=gamer, held=held, boundary=200,
                            heldback_size=3, present=NAMES, gaming_alert=0.05, now=1)
    assert all(p["transforms"][n]["status"] == "main" for n in held)
    assert any(e.get("alert") == "gaming" for e in evs)
    assert len(LC.names(p, "held_back")) == 3 and not LC.names(p, "reserve")   # refilled
    evs2 = LC.apply_surprise(p, king="K2", result=honest, held=LC.names(p, "held_back"),
                             boundary=300, heldback_size=3, present=NAMES, gaming_alert=0.05,
                             now=2)
    assert any(e.get("alert") == "heldback_short" for e in evs2)     # the reserve ran dry
    assert not any(e.get("alert") == "gaming" for e in evs2)
    assert p["kings"]["K1"]["surprise"]["gaming"] == gamer["gaming"]
    assert not LC.surprise_due(p, "K1", NAMES)                        # once per king
    # a short check records nothing: due again
    q = _pool()
    assert LC.apply_surprise(q, king="K1", result=LC.surprise([], []), held=LC.names(
        q, "held_back"), boundary=1, heldback_size=3, present=NAMES, gaming_alert=1) == []
    assert LC.surprise_due(q, "K1", NAMES)


def test_refill_from_reserve_after_a_surprise():
    p = _pool()
    LC.sync(p, admitted=[*NAMES, "r1", "r2"], salt=S, boundary=101, heldback_size=3, now=0)
    held = LC.names(p, "held_back")
    LC.apply_surprise(p, king="K", result=LC.surprise([.1] * 30, [.1] * 30), held=held,
                      boundary=300, heldback_size=3, present=[*NAMES, "r1", "r2"],
                      gaming_alert=1.0, now=1)
    assert len(LC.names(p, "held_back")) == 3 and len(LC.names(p, "reserve")) == 2
    assert not set(held) & set(LC.names(p, "held_back"))          # every check a surprise


def _obs(p, b, king, ret, live, honest=0.0, name="t00"):
    LC.observe(p, boundary=b, king=king, retention={name: {"n": 50, "retention": ret,
                                                           "edge_parent": .1, "edge_aug": .1}},
               honest={name: {"house": honest}}, live_edge=live)


def test_learned_flags_rising_retention_without_live_gain_and_retires_it():
    p = _pool()
    main = LC.names(p, "main")[0]
    for i, (r, e) in enumerate([(0.3, 0.05), (0.5, 0.05), (0.8, 0.055)]):
        _obs(p, 100 + i, f"K{i}", r, e, name=main)
    flags = LC.evaluate(p, learned_rise=0.25, broken_move=0.15)
    assert [(f["transform"], f["kind"]) for f in flags] == [(main, "learned")]
    held0 = LC.names(p, "held_back")[0]
    evs = LC.act(p, flags, boundary=103, heldback_size=3, present=NAMES, now=2)
    assert p["transforms"][main]["status"] == "retired"
    assert p["transforms"][held0]["status"] == "main"                 # the replacement
    assert any(e.get("alert") == "retired" and e["replacement"] == held0 for e in evs)
    assert not LC.evaluate(p, learned_rise=0.25, broken_move=0.15)    # retired: skipped


def test_kings_getting_better_everywhere_are_not_learned():
    p = _pool()
    main = LC.names(p, "main")[0]
    for i, (r, e) in enumerate([(0.3, 0.05), (0.5, 0.10), (0.8, 0.15)]):
        _obs(p, 100 + i, f"K{i}", r, e, name=main)
    assert LC.evaluate(p, learned_rise=0.25, broken_move=0.15) == []
    q = _pool()                                   # a flat retention is never learned
    for i in range(4):
        _obs(q, 100 + i, f"K{i}", 0.5, 0.05, name=main)
    assert LC.evaluate(q, learned_rise=0.25, broken_move=0.15) == []
    r = _pool()                                   # an unknown live edge never flags
    for i, ret in enumerate([0.3, 0.5, 0.8]):
        _obs(r, 100 + i, f"K{i}", ret, None, name=main)
    assert LC.evaluate(r, learned_rise=0.25, broken_move=0.15) == []


def test_broken_needs_consecutive_bad_honest_moves():
    p = _pool()
    main = LC.names(p, "main")[0]
    _obs(p, 100, "K", 0.5, 0.05, honest=0.30, name=main)
    assert LC.evaluate(p, learned_rise=0.25, broken_move=0.15) == []
    assert LC.evaluate(p, learned_rise=0.25, broken_move=0.15) == []  # no new obs, no count
    _obs(p, 101, "K", 0.5, 0.05, honest=0.02, name=main)
    assert LC.evaluate(p, learned_rise=0.25, broken_move=0.15) == []  # streak reset
    _obs(p, 102, "K", 0.5, 0.05, honest=-0.20, name=main)
    LC.evaluate(p, learned_rise=0.25, broken_move=0.15)
    _obs(p, 103, "K", 0.5, 0.05, honest=0.25, name=main)
    flags = LC.evaluate(p, learned_rise=0.25, broken_move=0.15)
    assert [(f["transform"], f["kind"]) for f in flags] == [(main, "broken")]


def test_a_public_family_is_only_recommended_never_retired():
    p = _pool()
    for i, (r, e) in enumerate([(0.3, 0.05), (0.5, 0.05), (0.8, 0.05)]):
        _obs(p, 100 + i, f"K{i}", r, e, name="tsmix")
    flags = LC.evaluate(p, learned_rise=0.25, broken_move=0.15)
    assert [f["transform"] for f in flags] == ["tsmix"]
    evs = LC.act(p, flags, boundary=103, heldback_size=3, present=NAMES, now=2)
    assert p["transforms"]["tsmix"]["status"] == "public"
    assert [e.get("alert") for e in evs] == ["recommend_retire"]
    assert LC.act(p, flags, boundary=104, heldback_size=3, present=NAMES, now=3) == []
    assert len(LC.names(p, "held_back")) == 3                          # nothing promoted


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


def test_table_and_weekly_summary(tmp_path, capsys):
    p = _pool()
    LC.apply_surprise(p, king="K1", result=LC.surprise([.2] * 30, [.05] * 30),
                      held=LC.names(p, "held_back"), boundary=9, heldback_size=3,
                      present=NAMES, gaming_alert=0.05, now=1000)
    rows = LC.table(p)
    assert {r["transform"] for r in rows} == set(NAMES)
    line = LC.summary_line(p, now=1000 + 3600)
    assert line.startswith("aug pool lane_d: main=7 held_back=3 reserve=0")
    assert "surprise_checks=1" in line
    assert "max_gaming=+" in line
    assert "surprise_checks=0" in LC.summary_line(p, now=1000 + 8 * 86400)
    path = tmp_path / "x_aug_pool.json"
    LC.save_pool(path, p)
    assert LC.main(["summary", str(path)]) == 0
    assert capsys.readouterr().out.startswith("aug pool lane_d")
