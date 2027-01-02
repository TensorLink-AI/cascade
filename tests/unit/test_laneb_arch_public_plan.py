"""Lane B's public half uses lane D's source eligibility rules (owner
2027-01-02): every lane B draw from the lane D public indexes it shares with
lane D through the inputs file (the ``public_source = "lane_d_cut"`` half, the
disguise parents, the plain lane D draw, the ``public_candidates`` adapter)
selects through lane D's own ``public_plan`` at the boundary, so the
``[lane_d] public_extra_sources`` list, its ``public_extra_from_block``
activation and the fixed quotas (per-source 2%, small-source 1% caps) apply
to lane B exactly as to lane D.

* off (no extra source, the knob off, or a boundary before the activation
  block, even with an extra index in the shared inputs file): the box's
  requests and the eval host's keep-rule cut replay main a44dbd01 byte for
  byte (golden hashes computed on main BEFORE this change);
* an extra index present, not activated: lane B ignores it;
* activated: lane B draws lane D's in-force sources and sends lane D's fixed
  quotas, and the eval host's cut is exactly lane D's kept cut (quotas and
  window ids); a host that ignores the quotas is refused;
* rollback: emptying the list restores the golden bytes at the next boundary.

Torch-free, no pyarrow (the fixture indexes are read by a synthetic reader).
"""

from __future__ import annotations

import hashlib
import inspect
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cascade.eval import lane_d_public_extra as EX
from cascade.laneb_arch import host_windows as H
from cascade.laneb_arch import windows as W
from cascade.laneb_arch.config import ArchConfig
from cascade.laneb_arch.dispatch import (
    Dispatcher,
    DispatchError,
    lane_d_public,
    public_fixed_problem,
)
from cascade.validator.lane_d import lane_d_config_record, public_draws
from cascade.validator.lane_d_public import (
    PUBLIC_KEEP_TOTAL,
    draw_series,
    keep_public,
    keep_quotas,
    read_public_windows,
)

from .test_laneb_arch_disguise import _lane_d_indexes, _Mirror, _reader

BH = "0x" + "cd" * 32
BOUNDARY = 9_900_000
EXT = "ext_lb"
JOBS = [{"key": "k1", "entry_digest": "e" * 64}]

# main a44dbd01, before this change: sha256 of the canonical JSON of the box's
# request fields and of the eval host's served window ids, on the
# _lane_d_indexes fixture at BH (band = hz.band_cfg(), flat = no bands)
GOLDEN = {
    "band.cut.public": "cf4209bc6a0f9db7c7e632063ab512cd6f6c5370edbf0d80b066e94587cba333",
    "band.cut.retro.dis_public":
        "fc721f4cbf6a6eba81f3aa1217c9b57abc41d2cb54a44a992c9107d1506b2891",
    "band.cut.host.public_ids":
        "a7d1a8e69be26758c559b949ccd36f2a7bafd5eb6e178731c807ca33b14eaf9c",
    "band.cut.host.reply": "bcd282821837f26e5a3d5ffeb062f158939abbe2f17b9c64a3b5219f00b22edb",
    "band.dis.dis_public": "fc721f4cbf6a6eba81f3aa1217c9b57abc41d2cb54a44a992c9107d1506b2891",
    "band.dis.host.dis_ids": "a7d1a8e69be26758c559b949ccd36f2a7bafd5eb6e178731c807ca33b14eaf9c",
    "band.dis.host.reply": "fc6fdb54e70037703147d8e1b3d18c77fdb0e81eb1aba7d03eecf11c2d7aa9d4",
    "band.idx.public": "78fb30d7e68be4081dac5d4050150f867e98707e918daebb76ce634a46a53356",
    "band.idx.host.public_ids":
        "1c21259ad1a3e0fec208b45e5bc798c1f3bd537f7a142c9d4d20ee25dcd2b1b1",
    "band.idx.host.reply": "531f369c58ad455166bc07ecdfec6bb6f4db247ea10b77c9bdc8ab68c2981d19",
    "flat.cut.public": "5f1ba1bab94887eb008fb4f901b8b45e98bc853536456fdcbfb6e0b776afe958",
    "flat.cut.retro.dis_public":
        "5534b44c01862614a80f52676d87165f3e817dbbee8cbaee6a127d5b18963acc",
    "flat.cut.host.public_ids":
        "26250dbe081599947ff6e8a2692548b03b3484757cd7258e192943f14df6b0fa",
    "flat.cut.host.reply": "6761f11f37e7c1f94b199efe100079e4ee016107b9c4b10d0c8bfb71ac92b006",
    "flat.dis.dis_public": "5534b44c01862614a80f52676d87165f3e817dbbee8cbaee6a127d5b18963acc",
    "flat.dis.host.dis_ids": "26250dbe081599947ff6e8a2692548b03b3484757cd7258e192943f14df6b0fa",
    "flat.dis.host.reply": "a3212a7c495137e21f7a3983ef7d8f58b87ba1766055e515db0d4350c92b1414",
    "flat.idx.public": "f53d616188a05398ef0f12862b7de60dae4601fa65c133c0db81b7bd47a41c6b",
    "flat.idx.host.public_ids":
        "762f649987ca4f1523666ed555a02de1576a3c095c1c763c04763a2a4e3c5dec",
    "flat.idx.host.reply": "cc7165894d77f2cbd76383cf6cf313253e9b8bb229ba9a26ca12fd40f0da5de5",
}


def _h(o) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True, separators=(",", ":"),
                                     default=str).encode()).hexdigest()


def _cases():
    return {"cut": ArchConfig(public_source="lane_d_cut", aug_guard_mode="shadow",
                              disguise_mode="shadow"),
            "dis": replace(ArchConfig(public_suites=("boom", "time")), disguise_mode="shadow"),
            "idx": ArchConfig(public_suites=(), public_windows=40)}


def _lcfg(bands: str, **over):
    from tests.accept.w_hz import helpers as hz

    c = hz.band_cfg() if bands == "band" else replace(hz.band_cfg(), horizon_bands=())
    return replace(c, **over) if over else c


def _prep(lcfg, boundary=BOUNDARY):
    return SimpleNamespace(boundary=boundary, lane_d_cfg=lcfg, block_hash=BH,
                           pin={"snapshot": "pool_d-x", "sha256": "f" * 64},
                           extra={"max_channels": 32})


def _fake(idx, cfg):
    return SimpleNamespace(cfg=SimpleNamespace(public_indexes={k: str(v) for k, v in idx.items()}),
                           rt=SimpleNamespace(cfg=cfg))


def _serve(tmp_path, req, lcfg, idx, monkeypatch, *, public=True):
    req = dict(req, lane_d=lane_d_config_record(lcfg), jobs=[])
    if not public:
        req["public"] = None              # the bench suites (pyarrow) are not this test's
    monkeypatch.setattr(W, "load_live_pool", lambda d, c, **kw: ({"sha256": "f" * 64}, {}))
    monkeypatch.setattr(W, "series_meta", lambda d: {})
    out = tmp_path / f"o{abs(hash(json.dumps(req, sort_keys=True, default=str)))}.npz"
    return json.loads(json.dumps(H.serve(json.dumps(req, default=str).encode(),
                                         pool_root=tmp_path, out=out, mirror=_Mirror(idx))))


# ── an extra source: a registered f64 snapshot the fixture reader can read ──


@pytest.fixture
def extra(tmp_path, monkeypatch):
    """One licence-clear extra source ``EXT`` in a test registry, its index,
    and the base fixture indexes: ``(base, with_extra)``."""
    from cascade.eval.lane_d_public_snapshot import Series, write_snapshot

    from .test_lane_d_public_extra_tools import CLEAR, CONT, _registry

    rng = np.random.default_rng(7)
    ser = [Series(native_id=f"s{i:02d}", freq="D", start="2000-01-01",
                  values=np.cumsum(rng.normal(size=4000)) + 100.0) for i in range(12)]
    out = write_snapshot(tmp_path / EXT, source=EXT, datasets={"dsA": ser},
                         meta={"licence": CLEAR, "contamination": CONT,
                               "domains": {"dsA": "nature"}})
    entry = {"name": EXT, "repo": f"private:{EXT}", "revision": out["files_sha256"],
             "layout": "f64_concat", "index_sha256": out["manifest"]["index_sha256"],
             "files_sha256": out["files_sha256"], "n_series": out["n_series"],
             "total_values": out["total_values"], "domains": {"dsA": "nature"},
             "licence": CLEAR, "contamination": CONT}
    monkeypatch.setattr(EX, "REGISTRY_PATH", _registry(tmp_path, [entry]))
    base = _lane_d_indexes(tmp_path)
    return base, {**base, EXT: tmp_path / EXT / "index"}


def _on(bands="band", **over):
    """Lane D's config with ``EXT`` listed and active from ``BOUNDARY`` (the
    loader refuses arming until the signed report can carry it; the
    dataclass here is the in-process stand-in). Caps sized so the 40-window
    keep total gives ``EXT`` a non-zero quota."""
    kw = dict(public_extra_sources=(EXT,), public_extra_from_block=BOUNDARY,
              public_extra_share=0.30, public_extra_source_cap=0.10,
              public_extra_small_cap=0.10)
    kw.update(over)
    return _lcfg(bands, **kw)


# ── off: main, byte for byte ───────────────────────────────────────────────


def _replay(tmp_path, monkeypatch, idx, lcfg_for, boundary=BOUNDARY) -> dict:
    got = {}
    for bands in ("band", "flat"):
        lcfg = lcfg_for(bands)
        p = _prep(lcfg, boundary)
        for name, cfg in _cases().items():
            fake = _fake(idx, cfg)
            req = Dispatcher.host_request(fake, p, JOBS)
            if name != "dis":
                got[f"{bands}.{name}.public"] = _h(req.get("public"))
            else:
                got[f"{bands}.{name}.dis_public"] = _h(req.get("dis_public"))
            if name == "cut":
                retro = Dispatcher.host_request(fake, p, [], public=False)
                got[f"{bands}.{name}.retro.dis_public"] = _h(retro.get("dis_public"))
            reply = _serve(tmp_path, req, lcfg, idx, monkeypatch, public=name != "dis")
            if name != "dis":
                got[f"{bands}.{name}.host.public_ids"] = _h(
                    [r.get("window_id") for r in reply["public"]])
            else:
                got[f"{bands}.{name}.host.dis_ids"] = _h(
                    [r.get("window_id") for r in reply.get("dis_public") or []])
            got[f"{bands}.{name}.host.reply"] = _h(reply)
    return got


def test_no_extra_source_replays_main_byte_for_byte(tmp_path, monkeypatch, extra):
    base, _with = extra
    assert _replay(tmp_path, monkeypatch, base, lambda b: _lcfg(b)) == GOLDEN


@pytest.mark.parametrize("over, boundary", [
    ({}, BOUNDARY),                                                     # the knob absent
    ({"public_extra_sources": (EXT,), "public_extra_from_block": 0}, BOUNDARY),   # listed, off
    ({"public_extra_sources": (), "public_extra_from_block": BOUNDARY}, BOUNDARY),  # no list
    ({"public_extra_sources": (EXT,), "public_extra_from_block": BOUNDARY + 1}, BOUNDARY),
])
def test_an_extra_index_in_the_inputs_file_is_ignored_until_lane_d_activates_it(
        tmp_path, monkeypatch, extra, over, boundary):
    """Main drew every index in the shared inputs file: an extra index would
    have been drawn by lane B at once, uncapped. Now lane B drops it exactly
    as lane D's public_plan does, and every byte is main's."""
    _base, with_extra = extra
    got = _replay(tmp_path, monkeypatch, with_extra, lambda b: _lcfg(b, **over), boundary)
    assert got == GOLDEN


# ── activated: exactly lane D's cut ───────────────────────────────────────


def _lane_d_cut(lcfg, idx, total):
    """What lane D keeps at this boundary: its public_plan, its draw, its
    eval host's cut (lane_d_inputs._public + lane_d_forecasts._cut_public_windows)."""
    from cascade.eval.lane_d_forecasts import _cut_public_windows

    plan_idx, fixed = EX.public_plan(lcfg, BOUNDARY, {k: str(v) for k, v in idx.items()},
                                     total=int(total))
    draws = public_draws(lcfg, plan_idx, BH)
    keep = {"series": draw_series(draws), "total": int(total), "fixed": fixed}
    kept, _ = _cut_public_windows(draws, public_root=None, block_hash=BH, max_channels=32,
                                  mirror=_Mirror(idx), keep=keep)
    return draws, fixed, kept


@pytest.mark.parametrize("bands", ["band", "flat"])
def test_activated_lane_b_sends_lane_d_s_sources_and_quotas_and_serves_its_cut(
        tmp_path, monkeypatch, extra, bands):
    _base, idx = extra
    lcfg = _on(bands)
    p = _prep(lcfg)
    # the plain lane D draw at lane B's keep total (40): the quotas bind
    req = Dispatcher.host_request(_fake(idx, _cases()["idx"]), p, JOBS)
    draws, fixed, kept = _lane_d_cut(lcfg, idx, 40)
    assert EXT in {d["source"] for d in draws} and fixed == {EXT: 4}
    assert req["public"] == {"draws": draws, "series": draw_series(draws), "n_keep": 40,
                             "fixed": fixed}
    reply = _serve(tmp_path, req, lcfg, idx, monkeypatch)
    ids = [r["window_id"] for r in reply["public"]]
    assert ids == [w["window_id"] for w in kept] and len(ids) == 40
    assert Counter(i.split(":", 1)[0] for i in ids) == \
        Counter(keep_quotas(draw_series(draws), 40, fixed))
    assert reply["public_fixed"] == fixed and public_fixed_problem(req, reply) is None
    # lane D's own keep rule over the same read gives the same set
    alive = [w for d in draws for w in read_public_windows(
        d, index_dir=idx[d["source"]], reader=_reader, block_hash=BH, max_channels=32)[0]]
    again, _ = keep_public(alive, boundary_block_hash=BH, series=draw_series(draws),
                           total=40, fixed=fixed)
    assert [w["window_id"] for w in again] == ids

    # the lane D cut as the public half, and the disguise parents: lane D's
    # keep total, lane D's quotas, lane D's kept windows
    draws, fixed, kept = _lane_d_cut(lcfg, idx, PUBLIC_KEEP_TOTAL)
    assert fixed and set(fixed) == {EXT}
    cut = Dispatcher.host_request(_fake(idx, _cases()["cut"]), p, JOBS)
    assert cut["public"] == {"draws": draws, "series": draw_series(draws),
                             "n_keep": PUBLIC_KEEP_TOTAL, "fixed": fixed}
    reply = _serve(tmp_path, cut, lcfg, idx, monkeypatch)
    assert [r["window_id"] for r in reply["public"]] == [w["window_id"] for w in kept]
    assert any(r["window_id"].startswith(f"{EXT}:") for r in reply["public"])
    assert reply["public_fixed"] == fixed
    dis = Dispatcher.host_request(_fake(idx, _cases()["dis"]), p, JOBS)["dis_public"]
    assert {k: dis[k] for k in ("draws", "series", "n_keep", "fixed")} == \
        {"draws": draws, "series": draw_series(draws), "n_keep": PUBLIC_KEEP_TOTAL,
         "fixed": fixed}
    retro = Dispatcher.host_request(_fake(idx, _cases()["cut"]), p, [], public=False)
    assert retro["dis_public"] == dis
    reply = _serve(tmp_path, {**retro, "jobs": []}, lcfg, idx, monkeypatch)
    assert [r["window_id"] for r in reply["dis_public"]] == [w["window_id"] for w in kept]
    assert reply["dis_fixed"] == fixed and public_fixed_problem(retro, reply) is None


def test_activated_public_candidates_adapter_is_lane_d_s_cut(extra):
    _base, idx = extra
    lcfg = _on()
    _draws, fixed, kept = _lane_d_cut(lcfg, idx, 40)
    got = W.public_candidates({k: str(v) for k, v in idx.items()}, block_hash=BH,
                              lane_d_cfg=lcfg, max_channels=32, n_keep=40, reader=_reader,
                              boundary=BOUNDARY)
    assert [w["window_id"] for w in got] == [w["window_id"] for w in kept] and fixed
    # without the boundary (and before activation) the extra index is ignored
    for b in (None, BOUNDARY - 1):
        off = W.public_candidates({k: str(v) for k, v in idx.items()}, block_hash=BH,
                                  lane_d_cfg=lcfg, max_channels=32, n_keep=40, reader=_reader,
                                  boundary=b)
        assert not any(w["source"] == EXT for w in off)


def test_a_host_that_ignores_the_quotas_is_refused(tmp_path, monkeypatch, extra):
    _base, idx = extra
    p = _prep(_on())
    req = Dispatcher.host_request(_fake(idx, _cases()["cut"]), p, JOBS)
    retro = Dispatcher.host_request(_fake(idx, _cases()["cut"]), p, [], public=False)
    assert "fixed" in req["public"] and "fixed" in retro["dis_public"]
    # an eval host one release behind answers without the echo
    assert "lane D's fixed keep quotas on public" in public_fixed_problem(req, {})
    assert "on dis_public" in public_fixed_problem(retro, {"dis_fixed": {EXT: 1}})
    # nothing asked, nothing checked (the off request as before)
    base_req = Dispatcher.host_request(_fake(_base, _cases()["cut"]), _prep(_lcfg("band")), JOBS)
    assert "fixed" not in base_req["public"] and public_fixed_problem(base_req, {}) is None
    # both box call sites check it
    src = inspect.getsource(Dispatcher)
    assert src.count("public_fixed_problem(req, reply)") == 2


def test_an_in_force_source_without_an_index_is_refused_as_lane_d_does(extra):
    base, _idx = extra
    p = _prep(_on())
    with pytest.raises(DispatchError, match="lane D public indexes"):
        Dispatcher.host_request(_fake(base, _cases()["cut"]), p, JOBS)
    with pytest.raises(DispatchError, match="lane D public indexes"):
        lane_d_public(p, {k: str(v) for k, v in base.items()}, total=40)


def test_rollback_by_emptying_the_list_restores_main_at_the_next_boundary(
        tmp_path, monkeypatch, extra):
    _base, idx = extra
    on = Dispatcher.host_request(_fake(idx, _cases()["cut"]), _prep(_on()), JOBS)
    assert "fixed" in on["public"]
    got = _replay(tmp_path, monkeypatch, idx,
                  lambda b: _on(b, public_extra_sources=()), BOUNDARY + 1)
    assert got == GOLDEN


def test_every_lane_b_draw_from_lane_d_indexes_goes_through_public_plan():
    """The failure class: a lane B site calling lane D's public_draws on the
    shared indexes directly, skipping lane D's source rule."""
    root = Path(__file__).resolve().parents[2] / "cascade" / "laneb_arch"
    calls = {p.name: p.read_text(encoding="utf-8").count("public_draws(")
             for p in sorted(root.rglob("*.py"))}
    assert {k: v for k, v in calls.items() if v} == {"windows.py": 1}
    src = inspect.getsource(W.lane_d_public_draw)
    assert "public_plan(" in src and "public_draws(lane_d_cfg, idx," in src
