"""Lane B adaptive augmentation guard (owner 2026-12-28, "Build this";
cascade/laneb_arch/aug_adaptive.py). Shadow only: the adaptive copies ride
the aug windows' fresh launch, are never audited, never counted in the row
and never a row field. Torch-free (the fake pod of test_laneb_arch_service)."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from cascade.laneb_arch import aug_adaptive as XA
from cascade.laneb_arch.config import ArchConfig, config_problems, load_arch_config
from cascade.laneb_arch.jobs import Ledger
from cascade.laneb_arch.service import run_job
from cascade.shared import aug_lifecycle as LC
from cascade.shared import aug_registry as R

from .aug_private_fixture import SALT, write_private
from .test_laneb_arch_service import _aug_ctx, _hk, _spy_request

KEYS = {"aug_adaptive_mode": "shadow", "aug_private_dir": "/x/p", "aug_adaptive_draw": 3,
        "aug_adaptive_windows": 90, "aug_heldback_size": 2, "aug_reserve_size": 4,
        "aug_entry_edge_move": 0.04, "aug_entry_stability": 0.12, "aug_entry_min_cuts": 3,
        "aug_entry_min_full_cuts": 2, "aug_learned_rise": 0.3, "aug_broken_retention": 0.2,
        "aug_broken_settlements": 4, "aug_gaming_alert": 0.04}


def test_the_knobs_default_off_load_from_the_file_and_round_trip(tmp_path):
    d = ArchConfig()
    assert (d.aug_adaptive_mode, d.aug_private_dir, d.aug_adaptive_draw,
            d.aug_adaptive_windows, d.aug_heldback_size, d.aug_reserve_size,
            d.aug_entry_edge_move, d.aug_entry_stability, d.aug_entry_min_cuts,
            d.aug_entry_min_full_cuts, d.aug_learned_rise, d.aug_broken_retention,
            d.aug_broken_settlements, d.aug_gaming_alert) == (
        "off", "", 4, 400, 3, 6, 0.05, 0.10, 2, 1, 0.25, 0.25, 3, 0.05)
    assert not XA.adaptive_on(d)
    lines = "\n".join(f"{k} = {json.dumps(v)}" for k, v in KEYS.items())
    p = tmp_path / "laneb_arch.toml"
    p.write_text(f"[lane_b_arch]\naug_guard_mode = \"shadow\"\npublic_windows = 2000\n"
                 f"{lines}\n")
    got = load_arch_config(p)
    assert {k: getattr(got, k) for k in KEYS} == KEYS
    assert config_problems(got) == []


@pytest.mark.parametrize("bad", [{"aug_adaptive_mode": "enforce"}, {"aug_private_dir": "rel"},
                                 {"aug_adaptive_draw": 0}, {"aug_adaptive_windows": 6000},
                                 {"aug_heldback_size": 21}, {"aug_reserve_size": -1},
                                 {"aug_entry_edge_move": 0.0}, {"aug_entry_stability": 2.0},
                                 {"aug_entry_min_cuts": 0}, {"aug_entry_min_full_cuts": 21},
                                 {"aug_learned_rise": float("nan")},
                                 {"aug_broken_retention": True},
                                 {"aug_broken_settlements": 0}, {"aug_gaming_alert": 3.0},
                                 {"aug_adaptive_mode": "shadow", "aug_guard_mode": "off"}])
def test_bad_knobs_are_refused(bad):
    with pytest.raises(ValueError, match="aug_"):
        replace(ArchConfig(public_windows=2000), **bad)


def _adaptive_ctx(tmp_path, monkeypatch, *, on: bool):
    d = write_private(tmp_path / "private")
    monkeypatch.setenv(R.SALT_ENV, SALT)
    kw = {"aug_adaptive_mode": "shadow", "aug_private_dir": str(d), "aug_adaptive_draw": 2,
          "aug_adaptive_windows": 20, "aug_heldback_size": 2} if on else {}
    ctx, key, prov, seen = _aug_ctx(tmp_path / "job", monkeypatch, mode="shadow",
                                    king_kind="arch", **kw)
    st = tmp_path / "state" / XA.STATE_FILE
    st.parent.mkdir(parents=True, exist_ok=True)
    if on:
        ctx.extra = {**ctx.extra, "aug_state_path": str(st)}
    targets = ctx.transport(None).targets
    real = XA.build_windows
    made = []

    def spy(*a, **k):
        out = real(*a, **k)
        for w in out:
            targets[_hk(w["history"])] = w["target"]
            made.append(w)
        return out

    monkeypatch.setattr(XA, "build_windows", spy)
    _spy_request(ctx, seen)
    return ctx, key, seen, made, st


def test_shadow_adds_fresh_launch_copies_and_changes_no_row_field(tmp_path, monkeypatch):
    off_ctx, off_key, off_seen, _m, _st = _adaptive_ctx(tmp_path / "off", monkeypatch, on=False)
    assert run_job(off_ctx, off_key) == "judged"
    on_ctx, on_key, on_seen, made, st = _adaptive_ctx(tmp_path / "on", monkeypatch, on=True)
    assert run_job(on_ctx, on_key) == "judged"
    assert made, "no adaptive copy was made"
    sets = {w["aug_set"] for w in made}
    assert sets == {"main", "held_back"}                   # a new arch king: surprise check
    a, b = Ledger(off_ctx.state).get(off_key)["row"], Ledger(on_ctx.state).get(on_key)["row"]
    assert sorted(a) == sorted(b), "a row field appeared or vanished"
    for k in ("aug_n", "aug_decoys", "audit_n", "passed"):
        assert a[k] == b[k], k
    assert not any("augx" in k or "adaptive" in k for k in b)
    so, sn = off_seen["spec"], on_seen["spec"]
    assert sn["n"] == so["n"] + len(made)
    fresh_o = {i for bt in so["fresh"]["order"] for i in bt}
    fresh_n = {i for bt in sn["fresh"]["order"] for i in bt}
    assert len(fresh_n) == len(fresh_o) + len(made)        # the copies ride the fresh launch
    assert len(sn["fresh"]["audit"]) == len(so["fresh"]["audit"])
    assert len(sn["fresh"]["decoys"]) == len(so["fresh"]["decoys"])
    main = {i for bt in sn["order"] for i in bt}
    assert not main & (fresh_n - set(sn["fresh"]["decoys"]))   # never in the main pass
    # the parents are withheld series: never a scored window, never a 12-26 aug parent
    held = {w["window_id"] for w in on_ctx.public} - {w["parent"] for w in made}
    assert {w["parent"] for w in made}.isdisjoint({x["parent"] for x in on_seen.get("made", [])})
    assert held
    # the record and the pool beside the state
    recs = list(XA.record_dir(st).rglob("*.json"))
    assert len(recs) == 1
    rec = json.loads(recs[0].read_text())
    assert rec["king_kind"] == "arch" and rec["king_vs_ref"] and rec["entry"]
    assert rec["surprise"]["status"] in ("judged", "short")
    pool = LC.read_pool(LC.pool_path(st), "lane_b_arch")
    assert "9" * 64 in pool["kings"]
    assert SALT not in recs[0].read_text() and SALT not in LC.pool_path(st).read_text()


def test_a_draw_failure_never_fails_the_job(tmp_path, monkeypatch):
    ctx, key, seen, made, st = _adaptive_ctx(tmp_path, monkeypatch, on=True)
    monkeypatch.delenv(R.SALT_ENV)
    assert run_job(ctx, key) == "judged" and made == []


def test_job_record_learns_nothing_without_an_arch_king(tmp_path):
    cfg = replace(ArchConfig(public_windows=2000), aug_guard_mode="shadow",
                  aug_adaptive_mode="shadow",
                  aug_private_dir=str(write_private(tmp_path / "p")))
    ordered = [("augx", {"aug_family": "flip", "aug_set": "main"})] * 3
    rec = XA.job_record(cfg, key="k|1", job={"settlement": 5, "king_kind": "lane_d",
                                             "king_digest": "d" * 64, "entry_digest": "e"},
                        ordered=ordered, entry_score=lambda ix: np.full(len(ix), 0.1),
                        king_score=None, x_pub_entry=np.full(10, 0.2), king_halves=None,
                        state_path=tmp_path / XA.STATE_FILE)
    assert rec["entry"]["flip"]["retention"] == pytest.approx(0.5)
    assert rec["king_vs_ref"] == {} and not LC.pool_path(tmp_path / XA.STATE_FILE).exists()


def _cfg_on(tmp_path, **kw):
    return replace(ArchConfig(public_windows=2000), aug_guard_mode="shadow",
                   aug_adaptive_mode="shadow",
                   aug_private_dir=str(write_private(tmp_path / "p")), **kw)


def test_a_king_is_sent_its_surprise_once_across_parallel_jobs(tmp_path, monkeypatch):
    monkeypatch.setenv(R.SALT_ENV, SALT)
    cfg = _cfg_on(tmp_path, aug_adaptive_draw=1, aug_heldback_size=2)
    st = tmp_path / XA.STATE_FILE
    one, info = XA.plan_job(cfg, state_path=st, block_hash="0x" + "11" * 32, king="K" * 64,
                            settlement=7)
    two, _ = XA.plan_job(cfg, state_path=st, block_hash="0x" + "11" * 32, king="K" * 64,
                         settlement=7)
    assert info["surprise"] and {t["set"] for t in one["transforms"]} == {"main", "held_back"}
    assert {t["set"] for t in two["transforms"]} == {"main"}       # the same settlement's job 2
    pool = LC.read_pool(LC.pool_path(st), "lane_b_arch")
    assert pool["kings"]["K" * 64]["surprise"]["status"] == "sent"


def _ordered():
    return [("augx", {"aug_family": n, "aug_set": "main"}) for n in ("flip", "offset")
            for _ in range(30)]


def test_chronos3_the_base_model_is_the_honest_row_and_breaks_a_transform(tmp_path):
    from cascade.shared import aug_honest as H

    cfg = _cfg_on(tmp_path)
    st = tmp_path / XA.STATE_FILE
    ordered = _ordered()
    flip = {i for i, (_h, w) in enumerate(ordered) if w["aug_family"] == "flip"}

    def honest(ix):                     # Chronos-3 vs the reference: loses it all on flip
        return np.asarray([-0.05 if i in flip else 0.1 for i in ix])

    job = {"settlement": 5, "king_kind": "lane_d", "king_digest": "d" * 64, "entry_digest": "e"}
    for k in range(3):
        rec = XA.job_record(cfg, key=f"k|{k}", job={**job, "settlement": 5 + k},
                            ordered=ordered, entry_score=lambda ix: np.full(len(ix), 0.1),
                            king_score=None, x_pub_entry=np.full(10, 0.2), king_halves=None,
                            state_path=st, honest_score=honest, x_pub_honest=np.full(40, 0.1))
        assert rec["honest"]["offset"][H.CHRONOS_3]["retention"] == pytest.approx(1.0)
        assert rec["honest"]["flip"][H.CHRONOS_3]["retention"] < 0
    assert [(f["transform"], f["kind"]) for f in rec["flags"]] == [("flip", "broken")]
    pool = LC.read_pool(LC.pool_path(st), "lane_b_arch")
    assert pool["transforms"]["flip"]["status"] == "retired"
    assert pool["transforms"]["offset"]["status"] != "retired"
    assert pool["kings"] == {}                       # no arch king: nothing about kings


def test_a_job_without_base_forecasts_adds_no_honest_row(tmp_path):
    cfg = _cfg_on(tmp_path)
    rec = XA.job_record(cfg, key="k|1", job={"settlement": 5, "king_kind": "lane_d",
                                             "king_digest": "d" * 64, "entry_digest": "e"},
                        ordered=_ordered(), entry_score=lambda ix: np.full(len(ix), 0.1),
                        king_score=None, x_pub_entry=np.full(10, 0.2), king_halves=None,
                        state_path=tmp_path / XA.STATE_FILE, honest_score=None,
                        x_pub_honest=None)
    assert rec["honest"] == {} and not LC.pool_path(tmp_path / XA.STATE_FILE).exists()


def test_the_lane_b_honest_row_is_the_panel_model_pinned_to_the_base(tmp_path):
    from cascade.shared import aug_honest as H

    assert XA.base_panel_model(_cfg_on(tmp_path)).name == H.CHRONOS_3
    # a panel without the base model's pin: no honest row on lane B
    no_base = _cfg_on(tmp_path / "b", aug_honest_panel=H.resolve([
        "timestral-209m", {"name": "toto2-x", "repo": "Org/toto2-x", "revision": "ab" * 20,
                           "weights_sha256": "cd" * 32, "runs_on": "offline",
                           "arch": "toto2"}]))
    assert XA.base_panel_model(no_base) is None
    rec = XA.job_record(no_base, key="k|1", job={"settlement": 5, "king_kind": "lane_d",
                                                 "king_digest": "d" * 64, "entry_digest": "e"},
                        ordered=_ordered(), entry_score=lambda ix: np.full(len(ix), 0.1),
                        king_score=None, x_pub_entry=np.full(10, 0.2), king_halves=None,
                        state_path=tmp_path / "b" / XA.STATE_FILE,
                        honest_score=lambda ix: np.full(len(ix), 0.1),
                        x_pub_honest=np.full(10, 0.1))
    assert rec["honest"] == {}


def test_the_panel_knob_loads_from_the_file(tmp_path):
    p = tmp_path / "laneb_arch.toml"
    p.write_text('[lane_b_arch]\naug_honest_panel = ["chronos-3", "timestral-209m", '
                 '{name = "toto2-x", repo = "Org/toto2-x", revision = "' + "ab" * 20 + '", '
                 'weights_sha256 = "' + "cd" * 32 + '", runs_on = "offline", arch = "toto2"}]\n')
    got = load_arch_config(p)
    assert [m.name for m in got.aug_honest_panel] == ["chronos-3", "timestral-209m", "toto2-x"]
    p.write_text('[lane_b_arch]\naug_honest_panel = ["chronos-3"]\n')
    with pytest.raises(ValueError, match="aug_honest_panel"):
        load_arch_config(p)
    with pytest.raises(ValueError, match="aug_honest_panel"):
        replace(ArchConfig(public_windows=2000), aug_honest_panel=("chronos-3", "nope"))
