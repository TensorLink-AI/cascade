"""The lost entries' frozen-set prune (owner 2027-01-01; cascade/validator/
lane_d_prune.py), default OFF.

* the knob: ``[lane_d] state_prune_from_block`` (0 = off) is parsed by the
  chain loader and round-trips, is never a signed parameter, never in the
  judge request, never an overlay key;
* unarmed (0, or armed at a later boundary) the state, the reports and the
  receipts are byte for byte the unarmed code's;
* armed at a boundary: every lost entry's set moves to the content-addressed
  archive (its sha256 on the entry), nothing else in the state changes, the
  re-hydrated state's entries are the unarmed chain's, the reports sign the
  same fields (at the activation boundary the same body), and the receipts
  chain;
* the FROZEN satellite checkers (09f19baa, 890fe6d1, 0445a442), run from a
  ``git archive`` of each release in a subprocess: the satellite's lane D
  row (``lane_d_pay`` over the report and its receipt record) pays the same
  court with no burn, ``lane_d_findings`` finds nothing new, and the chain
  replay handed every published state snapshot finds nothing new either.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from tests.accept.w_hz.helpers import (
    BOUNDARY_1,
    ERA,
    HASH_A,
    HASH_B,
    HOUR,
    REPO,
    SETTLEMENT,
    T0,
    band_cfg,
    entry,
    feeds_for,
    fixture_key,
    forecasts,
    house,
    minute_fleet,
    old_raw,
    old_tree,
    settle,
    write_band_pool,
)

# The deployed satellite releases (owner 2026-11-27 / -30 / 12-01).
SATELLITES = ("09f19baa", "890fe6d1", "0445a442")
BOUND = T0 + 7 * HOUR
B2 = BOUNDARY_1 + SETTLEMENT
B3 = B2 + SETTLEMENT
# the new entries revealed before each settlement (every one loses to the
# house, whose forecasts are exact)
NEW = {BOUNDARY_1: ("alice", "bob"), B2: ("carol",), B3: ()}
UID = {"alice": 6, "bob": 7, "carol": 8}


# ── the knob ────────────────────────────────────────────────────────────────


def test_the_knob_defaults_off_parses_and_round_trips():
    import tomllib

    from cascade.shared.config.lane_d import LaneDConfig, parse_lane_d
    from cascade.shared.config.loader import load_chain_config
    from cascade.validator.lane_d import _params, lane_d_config_from_record, lane_d_config_record

    assert LaneDConfig().state_prune_from_block == 0
    assert parse_lane_d({}).state_prune_from_block == 0
    raw = tomllib.loads((REPO / "chain.toml").read_text())
    assert load_chain_config(raw=raw).lane_d.state_prune_from_block == 0
    raw.setdefault("lane_d", {})["state_prune_from_block"] = 9_849_600
    ld = load_chain_config(raw=raw).lane_d
    assert ld.state_prune_from_block == 9_849_600
    assert load_chain_config(raw=raw).lane_d == ld
    off = parse_lane_d({"public_weight": 0.5})
    on = parse_lane_d({"public_weight": 0.5, "state_prune_from_block": 9_849_600})
    # never signed (the report params), never in the judge request
    assert _params(off) == _params(on)
    assert "state_prune_from_block" not in lane_d_config_record(on)
    assert lane_d_config_record(off) == lane_d_config_record(on)
    assert lane_d_config_from_record(lane_d_config_record(on)) == off
    for bad in (-1, True, "9849600", 1.5):
        with pytest.raises(ValueError, match="state_prune_from_block"):
            parse_lane_d({"state_prune_from_block": bad})


def test_the_knob_is_never_an_overlay_key():
    from cascade.shared.netconfig_bounds import key_refusals

    got = key_refusals({"lane_d": {"state_prune_from_block": 9_849_600}})
    assert got and "state_prune_from_block" in got[0]


def test_prune_active_is_from_the_boundary_on_and_zero_is_off():
    from types import SimpleNamespace

    from cascade.validator.lane_d_prune import prune_active

    assert not prune_active(SimpleNamespace(state_prune_from_block=0), 10**9)
    assert not prune_active(SimpleNamespace(), 10**9)
    c = SimpleNamespace(state_prune_from_block=900)
    assert not prune_active(c, 899) and prune_active(c, 900) and prune_active(c, 1800)


# ── the prune on a synthetic state ──────────────────────────────────────────


def _fs(i: int, n: int = 40) -> dict:
    ids = sorted(f"s{i}-{k}:1790000{k:03d}:h64" for k in range(n))
    return {"frozen": True, "window_ids": ids, "sources": {w: f"src{k % 5}" for k, w in
                                                           enumerate(ids)},
            "set_sha256": "e" * 64, "seed": f"seed{i}", "t_max": 1_790_000_000,
            "embargo_ids": ids[:3]}


def _synthetic(tmp_path: Path):
    from cascade.validator.lane_d_state import STATE_SCHEMA, save_state

    def rec(status, reason, fs):
        return {"hotkey": f"hk-{status}-{reason}", "coldkey_at_ready": "ck", "context": 4096,
                "ready_block": 1, "reveal_block": 2, "reveal_ts": T0, "status": status,
                "reason": reason, "used_windows": ["w1"], "confirm": None, "frozen_set": fs}

    st = {"schema": STATE_SCHEMA, "boundary": BOUNDARY_1,
          "house": {"digest": "a" * 64, "reveal_ts": 1},
          "king": {"digest": "a" * 64, "reveal_ts": 1, "hotkey": None, "house": True},
          "prior_kings": [], "king_tenure": 2,
          "entries": {"1" * 64: rec("lost", "lost_duel", _fs(1)),
                      "2" * 64: rec("lost", "gate_regression", _fs(2)),
                      "3" * 64: rec("pending", "pending_floor", _fs(3)),
                      "4" * 64: rec("hold", "bench_hold", _fs(4)),
                      "5" * 64: rec("closed", "checkpoint_fault", _fs(5)),
                      "6" * 64: rec("lost", "lost_duel", None),
                      "7" * 64: rec("crowned", "crowned", _fs(7))}}
    p = tmp_path / "lane_d_state.json"
    save_state(p, st)
    return p, st


def test_only_lost_sets_move_and_hydrate_restores_them_byte_for_byte(tmp_path):
    import copy

    from cascade.validator import lane_d_prune as P
    from cascade.validator.lane_d_state import canonical_state, load_state, save_state

    p, st = _synthetic(tmp_path)
    before = copy.deepcopy(st)
    assert P.prunable(st) == ["1" * 64, "2" * 64]
    moved = P.prune_lost_frozen_sets(st, p, boundary=BOUNDARY_1)
    assert sorted(moved) == ["1" * 64, "2" * 64]
    for dg, sha in moved.items():
        rec = st["entries"][dg]
        assert rec["frozen_set"] is None and rec[P.COMMIT_KEY] == sha
        f = P.archive_dir(p) / f"{sha}.json"
        assert f.read_bytes() == P.frozen_set_bytes(before["entries"][dg]["frozen_set"])
        assert P.load_archived(p, sha) == before["entries"][dg]["frozen_set"]
    # every other record and key is untouched
    for dg in ("3" * 64, "4" * 64, "5" * 64, "6" * 64, "7" * 64):
        assert st["entries"][dg] == before["entries"][dg]
    assert {k: v for k, v in st.items() if k != "entries"} == \
        {k: v for k, v in before.items() if k != "entries"}
    save_state(p, st)
    again = load_state(p, {"digest": "a" * 64, "reveal_ts": 1})
    assert P.verify_archive(again, p) == []
    assert canonical_state(P.hydrate(again, p)) == canonical_state(before)
    assert again == st, "hydrate never changes its input"
    # idempotent: a second prune moves nothing and writes nothing new
    files = sorted(P.archive_dir(p).iterdir())
    assert P.prune_lost_frozen_sets(again, p) == {}
    assert sorted(P.archive_dir(p).iterdir()) == files


def test_a_failed_archive_write_leaves_the_state_untouched(tmp_path, monkeypatch):
    import copy

    from cascade.validator import lane_d_prune as P

    p, st = _synthetic(tmp_path)
    before = copy.deepcopy(st)
    calls = []

    def boom(path, text, **kw):
        calls.append(path)
        if len(calls) == 2:
            raise OSError("disk full")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(text)

    monkeypatch.setattr(P, "write_text_atomic", boom)
    with pytest.raises(OSError):
        P.prune_lost_frozen_sets(st, p)
    assert st == before


def test_a_corrupt_archive_file_is_rewritten_and_a_missing_one_is_reported(tmp_path):
    from cascade.validator import lane_d_prune as P

    p, st = _synthetic(tmp_path)
    sha = P._sha256(P.frozen_set_bytes(st["entries"]["1" * 64]["frozen_set"]))
    P.archive_dir(p).mkdir()
    (P.archive_dir(p) / f"{sha}.json").write_text("{}")
    moved = P.prune_lost_frozen_sets(st, p)
    assert moved["1" * 64] == sha and P.load_archived(p, sha)["seed"] == "seed1"
    (P.archive_dir(p) / f"{sha}.json").unlink()
    probs = P.verify_archive(st, p)
    assert len(probs) == 1 and "1" * 64 in probs[0]
    with pytest.raises(P.LaneDPruneError):
        P.hydrate(st, p)


def test_the_cli_plans_verifies_and_hydrates_read_only(tmp_path, capsys):
    from cascade.validator import lane_d_prune as P
    from cascade.validator.lane_d_state import save_state

    p, st = _synthetic(tmp_path)
    raw = p.read_bytes()
    assert P.main(["plan", "--state", str(p)]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["prunable"] == 2 and plan["already_pruned"] == 0 and plan["archive_bytes"] > 0
    assert p.read_bytes() == raw and not P.archive_dir(p).exists()
    P.prune_lost_frozen_sets(st, p)
    save_state(p, st)
    assert P.main(["verify", "--state", str(p)]) == 0
    capsys.readouterr()
    assert P.main(["hydrate", "--state", str(p), "--out", str(p)]) == 2
    out = tmp_path / "hydrated.json"
    assert P.main(["hydrate", "--state", str(p), "--out", str(out)]) == 0
    assert json.loads(out.read_bytes())["entries"]["1" * 64]["frozen_set"]["seed"] == "seed1"


# ── settlements: off, armed later, armed at a boundary ──────────────────────


def _offloaded(cfg, pool_dir):
    """The eval host's side of W-OFFBOX: the judge request (the PRUNED prior
    state in it) through JSON, judged by ``_judge_pools``, back through JSON."""
    from cascade.validator.lane_d import (
        _judge_pools,
        judge_phase_of,
        judged_record,
        load_pool_for,
    )

    pools = [load_pool_for(pool_dir, cfg)]
    fc_all = {}

    def pool_phase(request):
        req = json.loads(json.dumps(request))
        judged = _judge_pools(forecasts=fc_all, pools=pools, **judge_phase_of(req))
        return json.loads(json.dumps(judged_record(judged)))

    return fc_all, pool_phase


def _chain(tmp: Path, prune_from: int, *, offloaded: bool = False, **over) -> dict:
    """Three settlements from genesis: alice and bob lose at BOUNDARY_1,
    carol at B2, nobody is judged at B3. Returns per boundary the report,
    the receipt and the state bytes."""
    from cascade.validator.lane_d import load_pool_for

    cfg = band_cfg(state_prune_from_block=prune_from, **over)
    fleet = minute_fleet(bound=BOUND, sources=4, per_source=6)
    d = write_band_pool(tmp / "pool", fleet, feeds=feeds_for(fleet))
    h = house()
    names = [n for b in sorted(NEW) for n in NEW[b]]
    ents = {n: entry(n, reveal_ts=T0 + i * 60) for i, n in enumerate(names)}
    fc = forecasts([load_pool_for(d, cfg)], [ents[n]["digest"] for n in names], h["digest"],
                   house_off=0.0)
    uid_of = {ents[n]["hotkey"]: UID[n] for n in names}
    state = tmp / "lane_d_state.json"
    out = {}
    revealed: list[dict] = []
    kw = {}
    if offloaded:
        fc_all, kw["pool_phase"] = _offloaded(cfg, d)
        fc_all.update(fc)
    for b, bh in ((BOUNDARY_1, HASH_A), (B2, HASH_B), (B3, HASH_A)):
        revealed += [ents[n] for n in NEW[b]]
        s = settle(cfg, b, d, revealed, h, fc, uid_of, state, bh, **kw)
        assert s.report is not None
        out[b] = {"report": s.report, "receipt": s.receipt, "state": state.read_bytes()}
    return out


# The two live-half rules a deployment can run: the per-window horizon bands
# (the default) and the fixed horizon (``horizon_bands = []``, the pre-band
# rule the 09f19baa checker re-derives cleanly end to end).
RULES = {"band": {}, "fixed": {"horizon_bands": []}}


@pytest.fixture(scope="module", params=sorted(RULES))
def chains(request, tmp_path_factory):
    root = tmp_path_factory.mktemp(f"prune-{request.param}")
    got = {"rule": request.param}
    for name, fb in (("off", 0), ("late", B3 + 100 * SETTLEMENT), ("at1", BOUNDARY_1),
                     ("at2", B2)):
        (root / name).mkdir()
        got[name] = _chain(root / name, fb, **RULES[request.param])
        got[name]["dir"] = root / name
    return got


def _body(report: dict, *, drop_prior: bool = False) -> dict:
    out = {k: v for k, v in report.items() if k != "signature"}
    if drop_prior:
        out["extensions"] = {k: v for k, v in out["extensions"].items()
                             if k != "prior_state_sha256"}
    return json.loads(json.dumps(out, sort_keys=True))


def _lost(state: dict) -> list[str]:
    return sorted(dg for dg, r in state["entries"].items() if r["status"] == "lost")


def test_fixture_the_challengers_lose_and_hold_frozen_sets_unarmed(chains):
    off = chains["off"]
    s1, s2 = json.loads(off[BOUNDARY_1]["state"]), json.loads(off[B2]["state"])
    assert len(_lost(s1)) == 2 and len(_lost(s2)) == 3
    assert all(isinstance(s2["entries"][dg]["frozen_set"], dict) for dg in _lost(s2))
    assert [v["outcome"] for v in off[BOUNDARY_1]["report"]["verdicts"]] == ["lost", "lost"]


def test_unarmed_and_armed_later_are_byte_identical(chains):
    off, late = chains["off"], chains["late"]
    for b in (BOUNDARY_1, B2, B3):
        assert late[b]["state"] == off[b]["state"]
        assert late[b]["receipt"] == off[b]["receipt"]
        assert _body(late[b]["report"]) == _body(off[b]["report"])
    assert not (late["dir"] / "lane_d_state_frozen_sets").exists()


@pytest.mark.parametrize("name,first", [("at1", BOUNDARY_1), ("at2", B2)])
def test_armed_moves_only_lost_sets_and_rehydrates_to_the_unarmed_chain(chains, name, first):
    from cascade.validator import lane_d_prune as P
    from cascade.validator.lane_d_state import verify_receipt_chain

    off, on = chains["off"], chains[name]
    path = on["dir"] / "lane_d_state.json"
    for b in (BOUNDARY_1, B2, B3):
        so, sa = json.loads(off[b]["state"]), json.loads(on[b]["state"])
        if b < first:
            assert on[b]["state"] == off[b]["state"]
            continue
        assert _lost(sa) == _lost(so)
        for dg in _lost(sa):
            assert sa["entries"][dg]["frozen_set"] is None
            assert P.load_archived(path, sa["entries"][dg][P.COMMIT_KEY]) == \
                so["entries"][dg]["frozen_set"]
        assert P.hydrate(sa, path)["entries"] == so["entries"]
        # nothing but the entries and the digest chain's binding differs
        strip = ("entries", "last_report")
        assert {k: v for k, v in sa.items() if k not in strip} == \
            {k: v for k, v in so.items() if k not in strip}
        assert len(on[b]["state"]) < len(off[b]["state"])
        # the same signed fields; at the activation boundary the same body
        assert _body(on[b]["report"], drop_prior=True) == _body(off[b]["report"], drop_prior=True)
        if b == first:
            assert _body(on[b]["report"]) == _body(off[b]["report"])
    verify_receipt_chain([on[b]["receipt"] for b in (BOUNDARY_1, B2, B3)])
    for b, nb in ((BOUNDARY_1, B2), (B2, B3)):
        assert on[nb]["report"]["extensions"]["prior_state_sha256"] == \
            on[b]["receipt"]["posterior_state_sha256"]


def test_the_eval_host_judges_a_pruned_prior_state_like_the_in_process_path(chains,
                                                                             tmp_path):
    """W-OFFBOX: the pruned prior state travels in the judge request; the
    eval host (a release that knows nothing of the prune) judges it to the
    same posterior and report."""
    on = chains["at1"]
    got = _chain(tmp_path, BOUNDARY_1, offloaded=True, **RULES[chains["rule"]])
    for b in (BOUNDARY_1, B2, B3):
        assert got[b]["state"] == on[b]["state"]
        assert _body(got[b]["report"]) == _body(on[b]["report"])


# ── the frozen satellite checkers ───────────────────────────────────────────

SATELLITE_CHECK = r"""
import json, sys
from types import SimpleNamespace
sys.path.insert(0, sys.argv[1])
import cascade
assert cascade.__file__.startswith(sys.argv[1]), cascade.__file__
from cascade.shared.config.lane_d import parse_lane_d
from cascade.audit.lane_d import lane_d_findings
from cascade.audit.checks import lane_d_pay
b = json.loads(open(sys.argv[2]).read())
cfg = parse_lane_d(b["raw"], era_blocks_at=lambda _b: int(b["era"]))
ccfg = SimpleNamespace(lane_d=cfg, manifest=SimpleNamespace(validator_hotkey=b["signer"]),
                       generator=None, round=None)
out = []
reps, rcs = b["reports"], b["receipts"]
for i, (rep, rc) in enumerate(zip(reps, rcs)):
    bd = rep["boundary"]
    pay = lane_d_pay(SimpleNamespace(epoch_start_block=bd, lane_d_court_boundary=0), ccfg,
                     {"report": rep, "receipt": rc})
    f = lane_d_findings(rep, cfg, signer_hotkey=b["signer"])
    states = {int(k): open(p, "rb").read() for k, p in b["states"].items() if int(k) <= bd}
    fc = lane_d_findings(rep, cfg, signer_hotkey=b["signer"], prior_reports=reps[:i],
                         chain={"receipts": rcs[: i + 1], "states": states})
    out.append({"boundary": bd, "pay_code": pay.code, "pay_court": pay.court,
                "burn": f.burn, "findings": f.findings, "alerts": f.alerts,
                "transient": f.transient, "chain_findings": fc.findings,
                "chain_burn": fc.burn, "chain_transient": fc.transient})
print(json.dumps(out))
"""


def _satellite(tmp: Path, release: str, chain: dict) -> list[dict]:
    got = subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", f"{release}^{{commit}}"],
                         capture_output=True)
    if got.returncode != 0:
        # the repo's convention (test_lane_d_near_zero_target.py): a shallow CI
        # checkout has no release history; the box and full clones run it
        pytest.skip(f"release {release} is not in this clone")
    tree = tmp / f"old-{release}"
    if not tree.exists():
        tree = old_tree(tmp, release)
    states = {}
    for b in (BOUNDARY_1, B2, B3):
        p = tmp / f"state-{id(chain)}-{b}.json"
        p.write_bytes(chain[b]["state"])
        states[str(b)] = str(p)
    bundle = tmp / f"bundle-{id(chain)}.json"
    bundle.write_text(json.dumps({
        "raw": old_raw(), "era": ERA, "signer": fixture_key("signer").ss58_address,
        "reports": [chain[b]["report"] for b in (BOUNDARY_1, B2, B3)],
        "receipts": [chain[b]["receipt"] for b in (BOUNDARY_1, B2, B3)], "states": states}))
    out = subprocess.run([sys.executable, "-I", "-c", SATELLITE_CHECK, str(tree), str(bundle)],
                         capture_output=True, text=True, cwd=str(tmp))
    assert out.returncode == 0, f"the {release} checker crashed: {out.stderr[-3000:]}"
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("release", SATELLITES)
def test_the_frozen_satellite_checkers_pay_the_armed_chain_with_zero_burn(
        chains, tmp_path_factory, release):
    tmp = tmp_path_factory.mktemp(f"sat-{release}")
    base = _satellite(tmp, release, chains["off"])
    if chains["rule"] == "fixed":
        # the fixed-horizon chain is clean on every satellite, end to end
        assert all(not o["findings"] and not o["chain_findings"] for o in base), base
    for name in ("at1", "at2"):
        got = _satellite(tmp, release, chains[name])
        for g, o in zip(got, base, strict=True):
            at = f"{release} {name} boundary {g['boundary']}"
            # the satellite's lane D row: the signed court is paid, nothing burns
            assert not g["pay_code"], (at, g["pay_code"])
            assert g["pay_court"] == o["pay_court"] and g["pay_court"], at
            assert g["burn"] is None and not g["transient"], (at, g)
            # nothing the unarmed chain does not find (a pre-band release
            # alerts on the band fixture's draw cells either way: alert-class)
            assert g["findings"] == o["findings"] and g["alerts"] == o["alerts"], at
            # even handed every state snapshot, the chain replay finds nothing
            # the unarmed chain does not
            assert g["chain_burn"] == o["chain_burn"] and \
                g["chain_findings"] == o["chain_findings"], (at, g["chain_findings"])
            assert not g["chain_transient"], at
    # the unarmed chain itself is clean on the satellite
    assert all(not o["pay_code"] and o["burn"] is None for o in base)


@pytest.mark.parametrize("release", SATELLITES)
def test_control_the_chain_replay_reads_the_pruned_snapshots(chains, tmp_path_factory, release):
    """The evidence above is not vacuous: the same replay refuses a pruned
    snapshot whose lost entry's reason is edited (the digest the receipt
    binds and the consensus field both mismatch)."""
    from cascade.validator.lane_d_state import canonical_state

    if chains["rule"] != "fixed":
        pytest.skip("the control runs on the fixed-horizon chain (MATCH on every release)")
    tmp = tmp_path_factory.mktemp(f"ctl-{release}")
    on = chains["at1"]
    honest = _satellite(tmp, release, on)
    st = json.loads(on[B2]["state"])
    dg = _lost(st)[0]
    st["entries"][dg]["reason"] = "gate_regression"
    bad = {**on, B2: {**on[B2], "state": canonical_state(st)}}
    got = _satellite(tmp, release, bad)
    assert got[1]["chain_findings"] != honest[1]["chain_findings"]
    assert any("posterior_state_sha256" in d for _, d in got[1]["chain_findings"])
