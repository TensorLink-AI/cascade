"""W6-S8 (plan §1.7, amended 2026-11-29, "publish what was judged"): the
settlement eval set and the spent preview carry the history the judge used.
Contract: README.md "Publish".

Both caps default to 131072 (the longest scorer context); the manifests and
READMEs name the value. An old (16384) snapshot publishes exactly what it
published before.
"""

from __future__ import annotations

import inspect
import io
import json

import numpy as np
import pytest

from tests.accept.w_evalpub import helpers as ep
from tests.accept.w_hz import helpers as hz

from . import helpers as hp

BASE = "https://s3.example/cascade-manifests"
BOUNDARY = 9_700_200


def _spent():
    return hz.need("cascade.pool.pool_d_spent", "build_preview", "hist_key", "HISTORY_CAP")


def _members():
    return [hp.series("full", hp.LONG + hp.SLACK, source="a"),
            hp.series("mid", 40_000, source="b"),
            hp.series("short", 20_000, source="b")]


def _world(tmp_path, *, history_length=hp.LONG, members=None):
    root = tmp_path / "pool_d"
    d = hp.write_pool(root / "pool_d-1", members or _members(), history_length=history_length,
                      snapshot="pool_d-1")
    return root, d, hp.load(d)


def _retired(pool: dict) -> int:
    return max(int(max(w["first_seen_ts"])) for w in pool["windows"]) + 54 * hp.HOUR


def _rows(npz) -> dict[str, np.ndarray]:
    z = np.load(npz)
    return {str(wid): z["history"][z["history_offsets"][i]:z["history_offsets"][i + 1]]
            for i, wid in enumerate(z["window_id"].tolist())}


def test_default_caps_are_the_longest_scorer_context():
    from cascade.eval.lane_d_scorer import SCORER_CONTEXTS

    b, m, sp = ep.builder(), ep.evals(), _spent()
    assert b.HISTORY_CAP == sp.HISTORY_CAP == max(SCORER_CONTEXTS) == 131072
    assert b.LEGACY_HISTORY_LENGTH == 16384
    assert inspect.signature(m.publish_laned).parameters["history_cap"].default is None
    assert inspect.signature(sp.build_preview).parameters["history_cap"].default == 131072


# ── the settlement eval set ───────────────────────────────────────────


def test_eval_set_carries_each_window_as_the_judge_cut_it(tmp_path):
    b, m = ep.builder(), ep.evals()
    root, _d, pool = _world(tmp_path)
    now = _retired(pool)
    rep = ep.report_for(BOUNDARY, pool, pool["windows"], boundary_ts=now - hp.HOUR)
    req = m.build_request(rep, cut=now, now=now, history_cap=None)
    assert req["history_cap"] == 131072
    reply = b.build(req, pool_root=root, out_dir=tmp_path / "out")
    assert reply["ok"] and reply["history_cap"] == 131072
    got = _rows(reply["npz"])
    assert set(got) == {w["window_id"] for w in pool["windows"]}
    for w in pool["windows"]:
        assert np.array_equal(got[w["window_id"]], np.asarray(w["history"], np.float32)), \
            w["window_id"]
    lens = {f"{w['window_id'].split(':')[0]}/{w['band']}": got[w["window_id"]].size
            for w in pool["windows"]}
    assert {lens[f"full/{band}"] for band in hp.BANDS} == {131072}
    assert lens["mid/short"] == 40_000 and lens["short/long"] == 20_000 - 672


def test_eval_set_of_an_old_snapshot_is_unchanged(tmp_path):
    """16384 metadata: the set holds the loader's (16k) windows whatever the cap."""
    b, m = ep.builder(), ep.evals()
    root, _d, pool = _world(tmp_path, history_length=hp.LEGACY,
                            members=[hp.truncated(s, hp.LEGACY) for s in _members()])
    now = _retired(pool)
    rep = ep.report_for(BOUNDARY, pool, pool["windows"], boundary_ts=now - hp.HOUR)
    got = {}
    for cap in (None, 16384):
        reply = b.build(m.build_request(rep, cut=now, now=now, history_cap=cap),
                        pool_root=root, out_dir=tmp_path / f"out-{cap}")
        got[cap] = _rows(reply["npz"])
    for w in pool["windows"]:
        assert np.array_equal(got[None][w["window_id"]], np.asarray(w["history"], np.float32))
        assert got[None][w["window_id"]].tobytes() == got[16384][w["window_id"]].tobytes()
    assert max(a.size for a in got[None].values()) == 16384


def test_metadata_without_history_length_is_read_as_16384(tmp_path):
    """The loader's own fallback, never the (now longer) publish cap."""
    b, m = ep.builder(), ep.evals()
    root, d, _ = _world(tmp_path)
    meta = json.loads((d / "metadata.json").read_text())
    del meta["history_length"]
    (d / "metadata.json").write_text(json.dumps(meta, sort_keys=True))
    pool = hp.load(d)
    now = _retired(pool)
    rep = ep.report_for(BOUNDARY, pool, pool["windows"], boundary_ts=now - hp.HOUR)
    reply = b.build(m.build_request(rep, cut=now, now=now, history_cap=None),
                    pool_root=root, out_dir=tmp_path / "out")
    got = _rows(reply["npz"])
    for w in pool["windows"]:
        assert w["history"].shape[-1] <= 16384
        assert np.array_equal(got[w["window_id"]], np.asarray(w["history"], np.float32))


def test_published_manifest_and_readme_name_the_cap(tmp_path):
    m = ep.evals()
    root, _d, pool = _world(tmp_path)
    now = _retired(pool)
    reports = tmp_path / "lane_d_state_reports"
    reports.mkdir()
    (reports / f"lane_d_report_{BOUNDARY}.json").write_text(json.dumps(
        ep.report_for(BOUNDARY, pool, pool["windows"], boundary_ts=now - hp.HOUR)))
    s3, host = ep.FakeS3(), ep.LocalHost(root, tmp_path / "host")
    out = m.publish_laned(client=s3, bucket="b", base_url=BASE, reports_dir=reports,
                          state={"entries": {}}, state_mtime=now, embargo_hours=48.0,
                          host=host, stage=tmp_path / "stage", now=now, log=lambda s: None)
    assert out["built"] == [BOUNDARY]
    assert host.requests[0]["history_cap"] == 131072
    pre = f"{m.LANED_PREFIX}/{BOUNDARY}/"
    man = json.loads(s3.objects[pre + "manifest.json"]["body"])
    assert man["history_cap"] == 131072
    readme = s3.objects[pre + "README.md"]["body"]
    readme = readme.decode() if isinstance(readme, bytes) else readme
    assert "up to 131072 points" in readme
    z = np.load(io.BytesIO(s3.objects[pre + "windows.npz"]["body"]))
    assert int(np.diff(z["history_offsets"]).max()) == 131072


# ── the spent preview ─────────────────────────────────────────────────


def _house(tmp_path, pool: dict, series_id: str):
    """A score cache holding the house's row of ``series_id``'s fixed-horizon
    window, keyed as the settlement keys it (on the judged history)."""
    sp = _spent()
    w = hp.by_band(pool, series_id)["short"]
    tgt = np.asarray(w["target"], np.float64)
    q = np.stack([tgt + d for d in np.linspace(-1, 1, 9)], axis=-1)
    path = tmp_path / "cache.npz"
    np.savez(path, window_ids=np.asarray(["other:1:h64", sp.hist_key(w["history"],
                                                                      w["window_id"])]),
             quantiles=np.stack([np.zeros_like(q), q]))
    return sp.HouseCache(path, digest="ab" * 32)


@pytest.mark.parametrize("history_length", [hp.LONG, hp.LEGACY])
def test_spent_preview_carries_the_judged_history(tmp_path, history_length):
    """The preview's history is the judge's newest window (the last
    ``history_length`` stored points, not the slack in front of them), and
    the house's cached row is found under the settlement's key."""
    sp = _spent()
    members = _members() if history_length == hp.LONG else \
        [hp.truncated(s, hp.LEGACY) for s in _members()]
    _root, d, pool = _world(tmp_path, history_length=history_length, members=members)
    now = _retired(pool)
    man = sp.build_preview({"sha256": pool["sha256"], "from_block": 7}, d, tmp_path / "out",
                           cut=now, now=now, house=_house(tmp_path, pool, "full"))
    assert man["history_cap"] == 131072 and man["counts"]["windows"] == 3
    assert man["counts"]["house_windows"] == 1
    assert "up to 131072 history points" in (tmp_path / "out" / "README.md").read_text()
    z = np.load(tmp_path / "out" / "windows.npz")
    for i, sid in enumerate(z["series_id"].tolist()):
        w = hp.by_band(pool, str(sid))["short"]
        lo, hi = z["history_offsets"][i], z["history_offsets"][i + 1]
        assert np.array_equal(z["history"][lo:hi], np.asarray(w["history"], np.float32)), sid
        assert bool(z["has_house"][i]) == (sid == "full")
    assert int(np.diff(z["history_offsets"]).max()) == history_length
