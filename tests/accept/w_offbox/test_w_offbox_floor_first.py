"""Owner 2026-12-01: the lane D floors run BEFORE any forecast.

Live 2026-12-01, settlement 9626400: the forecast plan (#1047) asked "7 of 9
needed digest(s) forecast live, 7 on the public half (duelled 6)"; the eval
host spent 1 h 45 on public and live forecasts; then ``_judge_pools`` skipped
all six members ``pending_floor`` (their frozen sets were not frozen, then
the cohort draw dropped the latest-T members while it fell short of the
floors). Neither step reads a forecast but to ask that it is well formed:
they depend on the pool pins, the windows' clocks, the entries' reveal_ts /
used_windows and the king.

The forecast plan (``lane_d.forecast_plan``) now also runs those floors, the
same functions on the same inputs, before anything is forecast: on the eval
host (``floor`` request: the pins, no forecast, no model) when the box
settles there, in-process otherwise. A member it finds below the floors is
neither forecast live nor asked on the public half; with nobody above them
no member is forecast at all (the public half asks KING_D alone, as #1049's
empty-need path). The settlement skips each floored member ``pending_floor``
at the step that skips it today.

Consensus: the signed report and the posterior state are byte-identical to
forecasting every member, for: all members below the floors (no frozen set),
some below, a frozen latest-T member dropped by the cohort draw, and nobody
pending; in-process and offloaded, with and without the public half. Numpy
only (W7a's synthetic chain, W8c's rig); every test asserts the floor-first
surface first, so on a build without it each fails on an assertion.
"""

from __future__ import annotations

import copy
import inspect
import json
from pathlib import Path

from tests.accept.w7a import helpers as w7a

from . import helpers as h
from . import test_w_offbox_judged_only as jo

B1, B3 = h.B1, h.B3
S1 = w7a.BOUNDARY_1
S2 = w7a.BOUNDARY_2
HOUR = 3600


def _require() -> None:
    from cascade.validator import lane_d

    assert hasattr(lane_d, "forecast_plan"), \
        "owner 2026-12-01: lane_d.forecast_plan (the floors before any forecast)"
    assert hasattr(lane_d, "forecast_plan_request"), \
        "owner 2026-12-01: lane_d.forecast_plan_request"
    assert "floored" in inspect.signature(lane_d.settle_lane_d).parameters, \
        "owner 2026-12-01: settle_lane_d(floored=) (the members never forecast)"
    settle = __import__("cascade.eval.lane_d_settle", fromlist=["x"])
    assert hasattr(settle, "serve_floor"), "owner 2026-12-01: the eval host's floor request"


# ── settle_lane_d with and without the pre-check (W7a's chain) ──────────────


def _chain(tmp: Path, n: int) -> dict:
    chain = w7a.build_chain(tmp / "chain", n_entries=n)
    ents = [w7a.entry(chain["digests"][i], f"floor-{i}", coldkey=w7a.coldkey(f"ck-floor-{i}"))
            for i in range(n)]
    return {"chain": chain, "entries": ents,
            "uid_of": {e["hotkey"]: 6 + i for i, e in enumerate(ents)}}


def _settle(fx: dict, cfg, state_path: Path, boundary: int, *, forecasts: dict,
            floored=(), boundary_ts: int | None = None):
    from cascade.validator.lane_d import settle_lane_d

    ts = w7a._rev614_ts(settle_lane_d, boundary)["boundary_ts"] if boundary_ts is None \
        else int(boundary_ts)
    kw = {"floored": tuple(floored)} if floored else {}
    return settle_lane_d(cfg=cfg, boundary=boundary, pool_dir=fx["chain"]["pools"][1],
                         entries=[dict(e) for e in fx["entries"]],
                         house=dict(fx["chain"]["house"]), forecasts=forecasts,
                         uid_of=dict(fx["uid_of"]), state_path=state_path,
                         signer=h.DetSigner(), boundary_ts=ts,
                         **w7a.gate_inputs(boundary, fx["chain"]["house"]["digest"]), **kw)


def _plan(fx: dict, cfg, state_path: Path, boundary: int) -> dict:
    from cascade.validator import lane_d
    from cascade.validator.lane_d_state import load_prior_state

    house = dict(fx["chain"]["house"])
    state = load_prior_state(state_path, house, boundary)
    req = lane_d.forecast_plan_request(
        cfg=cfg, boundary=boundary,
        boundary_ts=w7a._rev614_ts(lane_d.settle_lane_d, boundary)["boundary_ts"],
        state=state, house=house, entries=fx["entries"], uid_of=fx["uid_of"], armed=None,
        boundary_block_hash=w7a.gate_block_hash(boundary), max_channels=None)
    pools = [lane_d.load_pool_for(fx["chain"]["pools"][1], cfg)]
    # the plan travels as JSON (the eval host's floor request)
    return lane_d.forecast_plan(json.loads(json.dumps(req)), pools)


def _compare(tmp: Path, fx: dict, cfg, boundary: int, *, prior=None) -> dict:
    """Settle ``boundary`` twice from the same prior state: forecasting every
    member (today) and forecasting only what the plan keeps, the plan's
    floored members handed to the settlement. Both reports and posterior
    states must be the same bytes."""
    from cascade.validator.lane_d_state import report_path

    full = fx["chain"]["forecasts"][1]
    paths = {}
    for name in ("ref", "new"):
        sp = tmp / name / "lane_d_state.json"
        sp.parent.mkdir(parents=True)
        if prior is not None:
            sp.write_bytes(prior.read_bytes())
        paths[name] = sp
    plan = _plan(fx, cfg, paths["new"], boundary)
    kd = plan["king_d"]
    kept = [dg for dg in plan["duel"] if dg not in plan["floored"]]
    live = sorted(set(kept) | ({kd} if kept else set()))
    _settle(fx, cfg, paths["ref"], boundary, forecasts=copy.deepcopy(full))
    _settle(fx, cfg, paths["new"], boundary, forecasts={dg: full[dg] for dg in live},
            floored=plan["floored"])
    ref = report_path(paths["ref"], boundary).read_bytes()
    new = report_path(paths["new"], boundary).read_bytes()
    assert new == ref, "the report is not byte-identical to forecasting every member"
    assert paths["new"].read_bytes() == paths["ref"].read_bytes(), \
        "the posterior state differs"
    return {"plan": plan, "live": live, "report": json.loads(ref),
            "state": json.loads(paths["ref"].read_bytes())}


def _skips(report: dict, reason: str) -> list[str]:
    return sorted(s["digest"] for s in report["skipped"] if s["reason"] == reason)


def test_all_members_below_the_floors_forecast_nothing(tmp_path):
    """No member's frozen set freezes: none is forecast, nor KING_D (nothing
    is scored); every member is pending_floor, same report bytes."""
    _require()
    fx = _chain(tmp_path, 2)
    fx["entries"][1]["reveal_ts"] += HOUR
    out = _compare(tmp_path, fx, w7a.lane_d_cfg(min_windows=1000), S1)
    members = sorted(e["digest"] for e in fx["entries"])
    assert out["plan"]["duel"] == members, out["plan"]
    assert out["plan"]["floored"] == members, "every member is below the floors"
    assert out["live"] == [], f"forecast {out['live']}: nothing (not even KING_D)"
    assert out["report"]["judged"] == [] and out["report"]["cohorts"] == []
    assert _skips(out["report"], "pending_floor") == members


def test_some_members_below_the_floors_are_not_forecast(tmp_path):
    """A member revealed after the snapshot's clocks has no eligible window:
    it alone is floored; the other is duelled on the same windows."""
    _require()
    fx = _chain(tmp_path, 2)
    a, b = (e["digest"] for e in fx["entries"])
    fx["entries"][1]["reveal_ts"] += 10 * HOUR
    out = _compare(tmp_path, fx, w7a.lane_d_cfg(), S1)
    assert out["plan"]["floored"] == [b], out["plan"]
    assert out["live"] == sorted([a, out["plan"]["king_d"]]), out["live"]
    assert out["report"]["judged"] == [a]
    assert _skips(out["report"], "pending_floor") == [b]
    assert out["state"]["entries"][b]["frozen_set"]["frozen"] is False


def test_latest_member_dropped_by_the_draw_is_not_forecast(tmp_path):
    """Both members' frozen sets freeze, but they share too few windows (each
    was already judged on other sources): the draw drops the latest-T member.
    The plan floors exactly it; the earlier member is judged alone."""
    _require()
    fx = _chain(tmp_path, 2)
    a, b = (e["digest"] for e in fx["entries"])
    fx["entries"][1]["reveal_ts"] += HOUR
    cfg = w7a.lane_d_cfg()
    # S1: both registered, before their judging start (nothing is judged)
    prior = tmp_path / "prior" / "lane_d_state.json"
    prior.parent.mkdir(parents=True)
    _settle(fx, cfg, prior, S1, forecasts=fx["chain"]["forecasts"][1],
            boundary_ts=w7a.T0 + HOUR)
    st = json.loads(prior.read_bytes())
    assert st["entries"][a]["status"] == st["entries"][b]["status"] == "pending"
    ids = _window_ids(fx["chain"]["pools"][1])
    st["entries"][a]["used_windows"] = sorted(i for i in ids if i.split("-")[0] in
                                              ("src0", "src1"))
    st["entries"][b]["used_windows"] = sorted(i for i in ids if i.split("-")[0] in
                                              ("src4", "src5"))
    from cascade.validator.lane_d_state import canonical_state

    prior.write_bytes(canonical_state(st))  # a test fixture's state, never a live one
    out = _compare(tmp_path, fx, cfg, S2, prior=prior)
    assert out["plan"]["floored"] == [b], out["plan"]
    assert out["state"]["entries"][b]["frozen_set"]["frozen"] is True, \
        "the latest-T member is frozen: the draw, not its set, drops it"
    assert out["report"]["judged"] == [a]
    assert _skips(out["report"], "pending_floor") == [b]
    assert out["live"] == sorted([a, out["plan"]["king_d"]])


def _window_ids(pool_dir) -> list[str]:
    from tests.accept.w8c import helpers as w8c

    return w8c.window_ids(pool_dir)


def test_nobody_pending_floors_nobody(tmp_path):
    """Every member clears the floors: the plan floors nobody and the
    settlement is today's."""
    _require()
    fx = _chain(tmp_path, 1)
    out = _compare(tmp_path, fx, w7a.lane_d_cfg(), S1)
    (a,) = (e["digest"] for e in fx["entries"])
    assert out["plan"]["floored"] == [] and out["report"]["judged"] == [a]
    assert out["live"] == sorted([a, out["plan"]["king_d"]])


# ── the inputs source: what the eval host is asked (W8c's rig) ──────────────
# The #1047 fixture: at B3 its one duelled member Y falls short of the floors.


def _identical(tmp_path, *, offload: bool, public=None, host_floor: bool = True):
    """The settlement with the floor pre-check and the pre-change reference
    (every needed digest forecast), boundary by boundary: same report and
    state bytes, same published objects."""
    fx = jo._fixture(tmp_path / "fx")
    new, nh = jo._rig(tmp_path / "new", fx, offload=offload, public=public)
    ref, _ = jo._rig(tmp_path / "ref", fx, offload=offload, public=public)
    if nh is not None and not host_floor:
        nh.floor = lambda request: {"schema": h.inputs_mod().FLOOR_REPLY_SCHEMA, "ok": False,
                                    "code": "pool_unavailable", "detail": "test"}
    jo._ask_everything(ref)
    s_new, s_ref = h.w8b.Store(), h.w8b.Store()
    step_new, step_ref = h.step(new, s_new), h.step(ref, s_ref)
    per = {}
    for b in (h.B1, h.B2, h.B3):
        for rig in (new, ref):
            rig.bench_host.down = (b == h.B1)
        before = len(new.eval_host.calls)
        step_ref(b)
        step_new(b)
        per[b] = sorted({c["digest"] for c in new.eval_host.calls[before:]})
        assert h.report_bytes(new, b) == h.report_bytes(ref, b), \
            f"boundary {b}: the report is not byte-identical to forecasting every digest"
        assert new.state_path.read_bytes() == ref.state_path.read_bytes(), \
            f"boundary {b}: the posterior state differs"
    assert s_new.objects == s_ref.objects, "the published objects differ"
    y = fx["late"]["digest"]
    assert {"digest": y, "reason": "pending_floor"} in jo._report(new, B3)["skipped"]
    return new, nh, ref, per, fx


def test_in_process_floored_member_is_never_forecast(tmp_path):
    _require()
    new, _, ref, per, fx = _identical(tmp_path, offload=False)
    assert per[B3] == [], f"B3 forecast {per[B3]}: Y is below the floors, nothing is scored"
    assert len(new.eval_host.calls) < len(ref.eval_host.calls)


def test_offloaded_floor_runs_on_the_eval_host_without_forecasting(tmp_path):
    """W-OFFBOX: one floor request per settlement that duels somebody (B1,
    B3; none at the held-only B2), carrying the pins and no grant; the
    settle request at B3 needs nothing."""
    _require()
    new, host, _, _, fx = _identical(tmp_path, offload=True)
    m = h.inputs_mod()
    floors = {r["plan"]["boundary"]: r for r in host.floor_requests}
    assert sorted(floors) == [B1, B3], f"floor requests at {sorted(floors)}"
    settles = {r["judge"]["boundary"]: r for r in host.requests}
    for b, r in floors.items():
        assert r["schema"] == m.FLOOR_REQUEST_SCHEMA
        assert "grants" not in r and "need" not in r, "a floor request forecasts nothing"
        assert r["pins"] == settles[b]["pins"], "the floor ran on the settlement's pins"
    need = {b: sorted(r["need"]) for b, r in settles.items()}
    assert need[B3] == [], f"B3 settle request needs {need[B3]}: Y is below the floors"
    assert floors[B3]["plan"]["state"]["entries"][fx["late"]["digest"]]["status"] == "pending"
    judge = settles[B3]["judge"]
    assert judge.get("floored") == [fx["late"]["digest"]], judge.get("floored")


def test_offloaded_floor_refusal_forecasts_as_before(tmp_path):
    """A host that refuses the floor request floors nobody: the duelled
    digests are forecast (#1047's plan) and the report is unchanged."""
    _require()
    _, host, _, _, fx = _identical(tmp_path, offload=True, host_floor=False)
    need = {r["judge"]["boundary"]: sorted(r["need"]) for r in host.requests}
    assert need[B3] == sorted([fx["late"]["digest"], fx["x"]]), need[B3]
    assert all("floored" not in r["judge"] for r in host.requests)


def test_public_half_skips_floored_members(tmp_path):
    """The public half asks neither a floored member nor, with nobody above
    the floors, anything but KING_D; same report bytes."""
    from tests.accept.w7a import pub
    from tests.accept.w8c.test_w8c_public import PublicHost

    _require()

    def public(fx, root=tmp_path / "public"):
        if not root.exists():
            public.indexes = pub.index_only(root)
        return PublicHost(fx, public.indexes)

    new, _, _, _, fx = _identical(tmp_path, offload=False, public=public)
    asked = [c["digest"] for c in new.eval_host.public_calls]
    assert fx["late"]["digest"] not in asked, f"public half asked the floored Y: {asked}"
    assert asked[-1:] == [fx["x"]], f"B3 public half: KING_D X alone ({asked})"


# ── the eval host's floor request over SSH ──────────────────────────────────


def test_ssh_floor_is_bounded_under_the_eval_lock_and_forecasts_nothing(tmp_path):
    """``floor`` runs ``timeout -k`` ON the host and under the eval cache
    lock (``flock``), like forecast / public / settle; it carries the plan
    and the pins, no grant; the CLI has the command and it needs no model
    module (no torch on the host path)."""
    import shlex
    from types import SimpleNamespace

    from cascade.eval import lane_d_forecasts as f

    _require()
    m = h.inputs_mod()
    seen = {}

    def run(argv, *, input, capture_output, timeout, check):
        if "hello" in argv[-1].split():
            out = json.dumps(h.w8c.hello())
        else:
            seen.update(cmd=argv[-1], payload=json.loads(input), timeout=timeout)
            out = json.dumps({"schema": m.FLOOR_REPLY_SCHEMA, "ok": False,
                              "code": "pool_unavailable"})
        return SimpleNamespace(returncode=0, stdout=out.encode(), stderr=b"")

    hosts = tmp_path / "hosts.toml"
    hosts.write_text('[[host]]\nname = "laned-eval"\nhost = "10.0.0.9"\nstage = "final"\n'
                     'remote_python = "python"\nworkdir = "."\n', encoding="utf-8")
    host = m.SSHEvalHost(hosts, cache_dir="/c", budget_bytes=10, contexts=h.w8c.CONTEXTS,
                         run=run, timeout_s=600.0, grants=lambda dg: {"never": dg},
                         pool_root="/root/lane_d_pool_d")
    host.hello()
    req = {"schema": m.FLOOR_REQUEST_SCHEMA, "pins": [{"snapshot": "s", "sha256": "0" * 64}],
           "plan": {"x": 1}, "cap": 1, "bound_lo": None, "block_hash": "0x" + "1" * 64}
    reply = host.floor(req)
    assert reply["code"] == "pool_unavailable"
    words = shlex.split(seen["cmd"].split("&&")[-1])
    assert words[:4] == ["timeout", "-k", "30", str(600 - 30)], "bounded ON the host"
    assert words[4] == "flock", "under the eval lock"
    i = words.index("-m")
    assert words[i + 1:i + 3] == ["cascade.eval.lane_d_forecasts", "floor"]
    assert words[words.index("--pool-root") + 1] == "/root/lane_d_pool_d"
    assert seen["payload"] == req, "the plan and the pins only (no grant, no need)"
    assert seen["timeout"] == 600.0
    args = f._build_parser().parse_args(["floor", "--pool-root", "/p"])
    assert args.cmd == "floor" and str(args.pool_root) == "/p"
    assert not f.HOST_MODULES.get("floor"), "the floor pre-check loads no model module"
