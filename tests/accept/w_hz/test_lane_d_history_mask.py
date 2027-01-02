"""Lane D missing-history mask (owner 2027-01-02, "Build the missing-history
mask improvement, default off"): ``[lane_d] history_mask_from_block``
(default 0 = off) on the w_hz band settlement (the registry test's
``_settle``: PUB public half, the gate mocked), its pool carrying an
``hmask.npz`` for a third of its series.

The fixture's forecasts are a model that reads its input: each entry's
median moves with the mean of the window's forecast history as
``pinned_windows`` hands it over (NaN-aware), so masking the filled points
changes the live rows of every masked window.

* off, and configured but before the activation boundary: the signed body is
  main's byte for byte (the registry test's GOLDEN, computed on main
  a44dbd01), with the ``hmask.npz`` in the pool;
* on: the live rows change, the report shape does not (same keys, same
  params, schema-valid), and every released satellite checker (09f19baa,
  890fe6d1, 0445a442) pays the on report as it pays the off one: no burn,
  nothing beyond the fixture's usual ``ld_embargo`` note.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import tests.accept.w_hz.test_lane_d_disguise as TD
import tests.accept.w_hz.test_lane_d_source_registry as TR
from tests.accept.w_hz.helpers import BOUNDARY_1, SETTLEMENT, write_npz

RELEASES = ("09f19baa", "890fe6d1", "0445a442")
HMASK = "hmask.npz"


def _with_mask(mp, *, on: bool, write_mask: bool = True):
    """The pool gets an ``hmask.npz`` (every third series: two runs inside
    its stored history); the forecasts read the (masked or not) forecast
    input the box hands over."""
    orig_write, orig_fc = TD.write_band_pool, TD._forecasts
    seen: dict = {}

    def write(directory, series, **kw):
        d = orig_write(directory, series, **kw)
        seen["dir"] = d
        if not write_mask:
            return d
        meta = json.loads((d / "metadata.json").read_text())
        runs = {}
        for i, s in enumerate(sorted(series, key=lambda s: s["rec"]["series_id"])):
            if i % 3 == 0:
                n = int(np.asarray(s["hist"]).size)
                runs[s["rec"]["series_id"]] = np.asarray([[10, 60], [n // 2, n // 2 + 40]],
                                                         dtype=np.int32)
        write_npz(d / HMASK, runs)
        meta["history_mask"] = {"file": HMASK, "encoding": "missing-runs/1",
                                "sha256": hashlib.sha256((d / HMASK).read_bytes()).hexdigest()}
        (d / "metadata.json").write_text(json.dumps(meta, sort_keys=True))
        seen["dir"] = d
        return d

    def forecasts(pools, noise, h):
        from cascade.validator.lane_d import load_pool_for
        from cascade.validator.lane_d_inputs import pinned_windows

        fc = orig_fc(pools, noise, h)
        cfg = seen["cfg"]
        pool = load_pool_for(seen["dir"], cfg, history_mask=True)
        stats: dict = {}
        ws, _ = pinned_windows([pool], cfg, 32, None, history_mask=on, mask_stats=stats)
        seen["stats"] = stats
        by_id = {w["window_id"]: np.asarray(w["history"], dtype=np.float64) for w in ws}
        plain = {w["window_id"]: np.asarray(w["history"], dtype=np.float64)
                 for w in pool["windows"]}
        for dg, rows in fc.items():
            if dg == h:
                continue
            for wid, q in rows.items():
                if wid in by_id:
                    shift = float(np.nanmean(by_id[wid]) - np.mean(plain[wid]))
                    rows[wid] = q + 20.0 * shift
        return fc

    mp.setattr(TD, "write_band_pool", write)
    mp.setattr(TD, "_forecasts", forecasts)
    orig_cfg = TD.band_cfg

    def cfg(**over):
        c = orig_cfg(**over)
        seen["cfg"] = c
        return c

    mp.setattr(TD, "band_cfg", cfg)
    return seen


def _report(tmp: Path, mp, *, on: bool, gate: str = "pass", write_mask: bool = True,
            **over) -> tuple[dict, dict]:
    seen = _with_mask(mp, on=on, write_mask=write_mask)
    rep = TR._settle(tmp, mp, gate=gate, over=over)
    return rep, seen


@pytest.mark.parametrize("gate", ["pass", "regression"])
@pytest.mark.parametrize("over", [{}, {"history_mask_from_block": BOUNDARY_1 + SETTLEMENT}])
def test_off_and_inactive_are_main_byte_for_byte(tmp_path, monkeypatch, gate, over):
    rep, seen = _report(tmp_path, monkeypatch, on=False, gate=gate, write_mask=False, **over)
    assert not (seen["dir"] / HMASK).exists()
    assert TR._body(rep) == TR.GOLDEN[gate]


@pytest.mark.parametrize("gate", ["pass", "regression"])
def test_a_mask_file_with_the_knob_inactive_changes_only_the_snapshot_digest(
        tmp_path, monkeypatch, gate):
    """The pool with ``hmask.npz`` is another snapshot (its metadata binds the
    file, so its sha256 and the seed differ); with the knob off or not yet
    active nothing else reads it: off and inactive sign the same body."""
    with monkeypatch.context() as m:
        a, sa = _report(tmp_path / "a", m, on=False, gate=gate)
    with monkeypatch.context() as m:
        b, sb = _report(tmp_path / "b", m, on=False, gate=gate,
                        history_mask_from_block=BOUNDARY_1 + SETTLEMENT)
    assert (sa["dir"] / HMASK).exists() and (sb["dir"] / HMASK).exists()
    assert TR._body(a) == TR._body(b)


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    out = {}
    for gate in ("pass", "regression"):
        for on in (False, True):
            mp = pytest.MonkeyPatch()
            try:
                tmp = tmp_path_factory.mktemp(f"hm-{gate}-{on}")
                over = {"history_mask_from_block": BOUNDARY_1} if on else {}
                out[(gate, on)] = _report(tmp, mp, on=on, gate=gate, **over)
            finally:
                mp.undo()
    return out


@pytest.mark.parametrize("gate", ["pass", "regression"])
def test_on_changes_live_rows_not_the_report_shape(pair, gate):
    from cascade.validator.lane_d_report import validate_report

    (off, _s0), (on, s1) = pair[(gate, False)], pair[(gate, True)]
    assert s1["stats"]["masked"] > 0 and s1["stats"]["missing_points"] > 0
    assert TR._body(on) != TR._body(off)
    validate_report(on)
    assert on["schema"] == off["schema"] == "lane-d-report/1"

    def shape(obj):
        if isinstance(obj, dict):
            return {k: shape(v) for k, v in obj.items() if not _hexy(k)}
        if isinstance(obj, list):
            return [shape(obj[0])] if obj else []
        return type(obj).__name__

    assert shape(on) == shape(off)
    assert on["params"] == off["params"]
    assert "history_mask" not in json.dumps(on)


def _hexy(k) -> bool:
    return len(str(k)) >= 16 and all(c in "0123456789abcdef" for c in str(k))


@pytest.mark.parametrize("release", RELEASES)
@pytest.mark.parametrize("gate", ["pass", "regression"])
def test_released_checkers_pay_on_as_off(pair, tmp_path, release, gate):
    got = {}
    for on in (False, True):
        rep, _s = pair[(gate, on)]
        got[on] = TR._old(tmp_path / f"o-{release}-{on}", rep, release)
        assert got[on]["burn"] is None and got[on]["transient"] == "", got[on]
        assert {c for c, _ in got[on]["findings"]} <= {"ld_embargo"}, got[on]
    assert {c for c, _ in got[True]["findings"]} == {c for c, _ in got[False]["findings"]}
    assert got[True]["n_cohorts"] == got[False]["n_cohorts"]


def test_the_new_checker_pays_both(pair):
    for (gate, on), (rep, _s) in pair.items():
        f = TR._new(rep, TR._new_cfg())
        assert f.burn is None and f.transient == "", (gate, on, f.findings)
