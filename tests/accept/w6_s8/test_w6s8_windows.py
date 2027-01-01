"""W6-S8 (plan §1.7, amended 2026-11-29): what a model receives from a
long-history snapshot. Contract: README.md "Windows", "Context", "Mixed pins".

``cascade/validator/lane_d.py`` is NOT changed by W6-S8: the loader already
cuts every band window to ``metadata.history_length`` points before its cut.
These tests pin that a new (131072) snapshot gives every band window the full
length, that an old (16384) snapshot loads exactly as before, that mixed pins
keep the oldest copy of a shared window, that the context cut hands a model
its declared (armed) context, and that the score cache never reuses a 16k row
for a long window.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.accept.w_hz import helpers as hz

from . import helpers as hp


def _inputs():
    return hz.need("cascade.validator.lane_d_inputs", "pinned_windows", "forecast_windows",
                   "_row_keys", "SSHEvalHost")


@pytest.fixture(scope="module")
def members():
    return [hp.series("full", hp.LONG + hp.SLACK, source="a"),      # every cut reaches 131072
            hp.series("exact", hp.LONG, source="a"),                # only the newest cut does
            hp.series("mid", 40_000, source="b"),
            hp.series("short", 20_000, source="b")]


@pytest.fixture(scope="module")
def long_pool(tmp_path_factory, members):
    d = hp.write_pool(tmp_path_factory.mktemp("long") / "p", members, history_length=hp.LONG)
    return d, hp.load(d)


@pytest.fixture(scope="module")
def old_pool(tmp_path_factory, members):
    """The same series as a 16384 build stored them (the newest 16384)."""
    d = hp.write_pool(tmp_path_factory.mktemp("old") / "p",
                      [hp.truncated(s, hp.LEGACY) for s in members],
                      history_length=hp.LEGACY, snapshot="s8-old")
    return d, hp.load(d)


def _cut_of(s: dict, band: str) -> int:
    """Index in ``full`` where the band's target starts."""
    h = {"short": 64, "medium": 480, "long": 736}[band]
    return s["full"].size - h


# ── B: band windows get the full stored length ───────────────────────────────


def test_every_band_window_of_a_long_series_gets_131072(long_pool, members):
    _d, pool = long_pool
    full = members[0]
    by = hp.by_band(pool, "full")
    assert sorted(by) == ["long", "medium", "short"]
    assert {b: int(w["h"]) for b, w in by.items()} == {"short": 64, "medium": 480, "long": 736}
    for band, w in by.items():
        cut = _cut_of(full, band)
        assert w["history"].shape == (hp.LONG,), band
        assert np.array_equal(w["history"], full["full"][cut - hp.LONG:cut].astype(np.float64))
        assert np.array_equal(w["target"], full["full"][cut:cut + int(w["h"])].astype(np.float64))


def test_without_the_slack_the_earlier_cuts_come_up_short(long_pool):
    """Why the builder stores ``target_points - horizon`` more points: a
    series that stores exactly ``history_length`` loses up to 672 of them on
    the earlier cuts."""
    _d, pool = long_pool
    got = {b: w["history"].shape[-1] for b, w in hp.by_band(pool, "exact").items()}
    assert got == {"short": hp.LONG, "medium": hp.LONG - 416, "long": hp.LONG - 672}


def test_a_shorter_series_gets_what_it_has(long_pool, members):
    _d, pool = long_pool
    for sid, s in (("mid", members[2]), ("short", members[3])):
        for band, w in hp.by_band(pool, sid).items():
            cut = _cut_of(s, band)
            assert w["history"].shape == (cut,), (sid, band)
            assert np.array_equal(w["history"], s["full"][:cut].astype(np.float64))


# ── E: an old snapshot under the new code, and mixed pins ─────────────


def test_an_old_snapshot_loads_as_before(old_pool, long_pool, members):
    """``history_length = 16384`` metadata: at most 16384 points, the newest
    ones, on every window; same window ids, targets and clocks as the long
    snapshot of the same data; the digest is the whole-file formula."""
    d, pool = old_pool
    assert pool["sha256"] == hp.snapshot_sha(d)
    _ld, long = long_pool
    assert [w["window_id"] for w in pool["windows"]] == [w["window_id"] for w in long["windows"]]
    for w_old, w_new in zip(pool["windows"], long["windows"], strict=True):
        n = w_old["history"].shape[-1]
        assert n <= hp.LEGACY
        assert np.array_equal(w_old["history"], w_new["history"][-n:])
        assert np.array_equal(w_old["target"], w_new["target"])
        assert np.array_equal(w_old["target_ts"], w_new["target_ts"])
        assert np.array_equal(w_old["first_seen_ts"], w_new["first_seen_ts"])
    by = hp.by_band(pool, "full")
    assert {b: w["history"].shape[-1] for b, w in by.items()} == {
        "short": hp.LEGACY, "medium": hp.LEGACY - 416, "long": hp.LEGACY - 672}
    s = members[0]
    assert np.array_equal(by["short"]["history"], s["full"][-64 - hp.LEGACY:-64])


def test_long_arrays_under_old_metadata_are_still_cut_to_16384(tmp_path, members):
    """The loader reads ``metadata.history_length``, never the array length
    (so a release that predates W6-S8 scores a new snapshot too: it runs this
    same loader, which W6-S8 does not change)."""
    d = hp.write_pool(tmp_path / "p", members[:1], history_length=hp.LEGACY)
    for w in hp.load(d)["windows"]:
        assert w["history"].shape == (hp.LEGACY,)


def test_mixed_pins_keep_the_oldest_copy(old_pool, long_pool):
    inp = _inputs()
    cfg = hz.band_cfg()
    _do, old = old_pool
    _dn, new = long_pool
    wins, _bh = inp.pinned_windows([old, new], cfg, 1, None)
    by_id = {w["window_id"]: w for w in old["windows"]}
    assert [w["window_id"] for w in wins] == sorted(by_id)
    for w in wins:
        assert w["history"].shape[-1] <= hp.LEGACY
        assert np.array_equal(w["history"], by_id[w["window_id"]]["history"])
    # once the old pin has rotated out, the long copy is what is forecast
    wins, _bh = inp.pinned_windows([new], cfg, 1, None)
    assert max(w["history"].shape[-1] for w in wins) == hp.LONG


# ── F: the context a model receives ──────────────────────────────────


class _Host:
    """An eval host that records what each digest's model is handed: the
    history cut exactly as ``SSHEvalHost.forecast`` cuts it."""

    def __init__(self):
        self.got: dict[str, dict[str, int]] = {}

    def forecast(self, digest, *, context, horizon, windows):
        cut = _inputs().SSHEvalHost._cut
        for w in windows:
            self.got.setdefault(digest, {})[w["window_id"]] = cut(
                w["history"], context).shape[-1]
        return np.zeros((len(windows), int(horizon), 9))


def _received(pool: dict, declared: dict[str, int], armed) -> dict[str, dict[str, int]]:
    """``{digest: {"<series>/<band>": points received}}`` for entries declaring
    ``declared`` contexts when ``armed`` is the armed set."""
    from cascade.eval.lane_d_scorer import effective_context

    inp = _inputs()
    wins, _bh = inp.pinned_windows([pool], hz.band_cfg(), 1, None)
    need = {dg: effective_context(c, armed) for dg, c in declared.items()}
    host = _Host()
    inp.forecast_windows(host, need, frozenset(), wins, hp.HORIZON, None, None)
    band = {w["window_id"]: f"{w['window_id'].split(':')[0]}/{w['band']}"
            for w in pool["windows"]}
    return {dg: {band[wid]: n for wid, n in per.items()} for dg, per in host.got.items()}


def test_a_declared_32768_entry_receives_32768_when_armed(long_pool):
    _d, pool = long_pool
    got = _received(pool, {"e32": 32768, "e16": 16384, "e131": 131072},
                    armed=(4096, 8192, 16384, 32768, 65536, 131072))
    for band in ("short", "medium", "long"):
        assert got["e32"][f"full/{band}"] == 32768
        assert got["e32"][f"mid/{band}"] == 32768
        assert got["e16"][f"full/{band}"] == 16384
        assert got["e16"][f"short/{band}"] == 16384
        assert got["e131"][f"full/{band}"] == 131072
    # a window with 20,000 stored points gives what exists
    assert got["e32"]["short/short"] == 20_000
    assert got["e32"]["short/long"] == 20_000 - 672
    assert got["e131"]["mid/short"] == 40_000


def test_an_unarmed_32768_declaration_is_scored_at_16384(long_pool):
    _d, pool = long_pool
    got = _received(pool, {"e32": 32768, "e131": 131072}, armed=(4096, 8192, 16384))
    assert set(got["e32"].values()) == {16384}
    assert set(got["e131"].values()) == {16384}


def test_an_old_snapshot_gives_a_32768_entry_at_most_16384(old_pool):
    _d, pool = old_pool
    got = _received(pool, {"e32": 32768}, armed=(4096, 8192, 16384, 32768))
    assert max(got["e32"].values()) == 16384


# ── G: the score cache never reuses a 16k row for a long window ──────────────


def test_cache_key_of_a_long_window_differs_from_its_16k_truncation(old_pool, long_pool):
    inp = _inputs()
    cfg = hz.band_cfg()
    new, _ = inp.pinned_windows([long_pool[1]], cfg, 1, None)
    old, _ = inp.pinned_windows([old_pool[1]], cfg, 1, None)
    assert [w["window_id"] for w in new] == [w["window_id"] for w in old]
    k_new = inp._row_keys(new, [1] * len(new))
    k_old = inp._row_keys(old, [1] * len(old))
    for w_new, w_old, a, b in zip(new, old, k_new, k_old, strict=True):
        assert a.startswith(w_new["window_id"] + ":") and b.startswith(w_old["window_id"] + ":")
        same = w_new["history"].shape == w_old["history"].shape
        assert (a == b) == same, w_new["window_id"]
    assert sum(a != b for a, b in zip(k_new, k_old, strict=True)) == len(new)
    # the same bytes give the same key (a warm cache stays warm)
    assert inp._row_keys(new, [1] * len(new)) == k_new


def test_spent_preview_key_matches_the_judged_history(long_pool):
    """The spent preview keys the house's cached row on the history the judge
    used (``hist_key``); it is the settlement's row key for that window."""
    sp = hz.need("cascade.pool.pool_d_spent", "hist_key")
    inp = _inputs()
    wins, _ = inp.pinned_windows([long_pool[1]], hz.band_cfg(), 1, None)
    keys = inp._row_keys(wins, [1] * len(wins))
    assert [sp.hist_key(w["history"], w["window_id"]) for w in wins] == keys
