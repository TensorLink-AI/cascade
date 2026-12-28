"""W8c (live 2026-12-01): the settlement's public windows are cut ONCE on the
eval host.

Every digest of a settlement is scored on the same public windows (the draws
are fixed by the boundary block hash, the data by each draw's
``index_sha256``). Live, each digest re-read and re-cut the 5,000 drawn
windows (~12.5 min of CPU per digest, ~90 min for 7 digests). With the cut
cache (:mod:`cascade.eval.lane_d_public_cut`) the first digest cuts and
writes them; every later digest of the same draws, and a retry after a
restart, loads them, with the same replies (scores and ``dropped``) byte for
byte. Torch-free: the series reader and the scorer are stand-ins.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import json
from types import SimpleNamespace

import numpy as np

from . import helpers as h

BH = "0x" + "c3" * 32
DIGESTS = ("a" * 64, "b" * 64, "e" * 64)


def _cutmod():
    assert importlib.util.find_spec("cascade.eval.lane_d_public_cut") is not None, (
        "live 2026-12-01: no cascade.eval.lane_d_public_cut (the public windows are re-read "
        "and re-cut for every digest of a settlement)")
    return importlib.import_module("cascade.eval.lane_d_public_cut")


def _fc():
    fc = h.forecasts_mod()
    assert "cut_cache" in inspect.signature(fc.public_scores_entry).parameters, (
        "live 2026-12-01: public_scores_entry(..., cut_cache=) is missing (every digest "
        "re-cuts the settlement's public windows)")
    return fc


def _source_windows(src: str, n: int, seed: int):
    """Real cut windows (``build_window``) of synthetic series: univariate and
    multichannel, with NaN gaps, so the cached records carry every field the
    live ones do (channels record, 1-D and 2-D arrays)."""
    from cascade.validator.lane_d_public import build_window

    rng = np.random.default_rng(seed)
    wins, drops = [], []
    for i in range(n):
        c = 1 if i % 3 else 3
        s = rng.random((c, 400)) * 10 + 1.0
        if i % 4 == 0:
            s[:, 50:60] = np.nan
        hz = 8 if i % 2 else 16
        w = {"window_id": f"{src}:s{i}:300:h{hz}", "series_id": f"s{i}", "family": "fam",
             "freq": "H", "cut": 300, "h": hz}
        win, why = build_window(s, w, block_hash=BH, max_channels=2)
        if win is None:
            drops.append({"window_id": w["window_id"], "reason": why})
        else:
            wins.append(win)
    drops.append({"window_id": f"{src}:gone:0:h8", "reason": "public_short_history"})
    return wins, drops


class Reads:
    """A stand-in for ``read_public_windows`` that counts its reads."""

    def __init__(self):
        self.data = {"gift_eval_pretrain": _source_windows("gift_eval_pretrain", 9, 1),
                     "rmisc": _source_windows("rmisc", 7, 2)}
        self.calls: list[str] = []

    def __call__(self, draw, *, index_dir, block_hash, max_channels, data_root=None,
                 reader=None, workers=1):
        self.calls.append(draw["source"])
        wins, drops = self.data[draw["source"]]
        return [dict(w) for w in wins], [dict(d) for d in drops]


def _draws(tag: str = "x"):
    return [{"source": s, "index_sha256": tag * 64, "windows": [{"window_id": f"{s}:w"}]}
            for s in ("gift_eval_pretrain", "rmisc")]


def _forecast(ckpt, histories, *, context, horizon, contexts, device):
    # depends on the checkpoint and the histories' values: a changed window
    # changes the reply
    base = 1.0 + (sum(map(ord, str(ckpt))) % 7) / 10.0
    rows = []
    for x in histories:
        a = np.atleast_2d(np.asarray(x, dtype=np.float64))
        k = a.shape[0] if np.ndim(x) == 2 and a.shape[0] > 1 else 1
        for c in range(k):
            last = float(np.nanmean(a[c if k > 1 else 0][-8:]))
            rows.append(np.sort(np.full((horizon, 9), last * base)
                                + np.linspace(-1, 1, 9)[None, :], axis=-1))
    return np.stack(rows)


class Cache:
    def __init__(self, root):
        self.root = root

    def get(self, digest):
        return self.root / digest[:8]


def _run(fc, tmp_path, digest, *, cut_cache=None, draws=None, keep=None, horizon=8):
    kw = {"cut_cache": cut_cache} if cut_cache is not None else {}
    return fc.public_scores_entry(Cache(tmp_path), digest, draws or _draws(),
                                  public_root=tmp_path, context=128, horizon=horizon,
                                  contexts=(128,), block_hash=BH, max_channels=2,
                                  forecast=_forecast, keep=keep, **kw)


def _canon(reply) -> bytes:
    return json.dumps(reply, sort_keys=True).encode()


def _patch(monkeypatch):
    from cascade.validator import lane_d_public

    reads = Reads()
    monkeypatch.setattr(lane_d_public, "read_public_windows", reads)
    return reads


def test_later_digests_of_the_same_draws_do_not_re_read_or_re_cut(tmp_path, monkeypatch):
    fc, cut = _fc(), _cutmod()
    reads = _patch(monkeypatch)
    cc = cut.CutCache(tmp_path / "cut")
    for dg in DIGESTS:
        _run(fc, tmp_path, dg, cut_cache=cc)
    assert reads.calls == ["gift_eval_pretrain", "rmisc"], (
        f"the settlement's draws were read {len(reads.calls)} times for {len(DIGESTS)} "
        "digests; want once")


def test_a_restarted_validator_reuses_the_first_digests_cut(tmp_path, monkeypatch):
    """A new ``public`` process (a validator or host restart, a retry) over
    the same cache directory loads the cut and reads nothing."""
    fc, cut = _fc(), _cutmod()
    reads = _patch(monkeypatch)
    _run(fc, tmp_path, DIGESTS[0], cut_cache=cut.CutCache(tmp_path / "cut"))
    reads.calls.clear()
    _run(fc, tmp_path, DIGESTS[1], cut_cache=cut.CutCache(tmp_path / "cut"))
    assert reads.calls == [], "the retried settlement re-read the public draws"


def test_replies_are_byte_identical_with_and_without_the_cache(tmp_path, monkeypatch):
    fc, cut = _fc(), _cutmod()
    _patch(monkeypatch)
    keep = {"total": 8, "series": {"gift_eval_pretrain": 3, "rmisc": 1}}
    for kp in (None, keep):
        cc = cut.CutCache(tmp_path / f"cut-{kp is None}")
        for dg in DIGESTS:
            plain = _canon(_run(fc, tmp_path, dg, keep=kp))
            first = _canon(_run(fc, tmp_path, dg, cut_cache=cc, keep=kp))   # miss or hit
            again = _canon(_run(fc, tmp_path, dg, cut_cache=cut.CutCache(cc.root), keep=kp))
            assert plain == first == again, f"{dg[:4]} keep={kp}: the cached reply differs"
        assert json.loads(plain)["scores"]["rmisc"], "the comparison scored nothing"


def test_loaded_windows_are_the_cut_windows_bit_for_bit(tmp_path):
    cut = _cutmod()
    wins, drops = _source_windows("rmisc", 12, 7)
    assert any(np.ndim(w["history"]) == 2 for w in wins) and any(w["channels"] for w in wins)
    cc = cut.CutCache(tmp_path)
    assert cc.store("k" * 64, wins, {"rmisc": drops})
    got, dropped = cc.load("k" * 64)
    assert dropped == {"rmisc": drops}
    assert len(got) == len(wins)
    for a, b in zip(got, wins, strict=True):
        assert list(a) == list(b), "key order"
        for k in b:
            if isinstance(b[k], np.ndarray):
                assert a[k].dtype == b[k].dtype and a[k].shape == b[k].shape
                assert a[k].tobytes() == b[k].tobytes(), k
            else:
                assert a[k] == b[k] and type(a[k]) is type(b[k]), k


def test_the_key_changes_with_what_the_cut_depends_on():
    cut = _cutmod()
    base = {"draws": _draws(), "block_hash": BH, "max_channels": 2, "context": 128,
            "horizon": 8, "contexts": (128,), "keep": None}
    k0 = cut.cut_key(**base)
    assert cut.cut_key(**base) == k0, "the key is deterministic"
    changed = {
        "draws": _draws("y"),
        "block_hash": "0x" + "d4" * 32,
        "max_channels": 3,
        "context": 256,
        "horizon": 16,
        "contexts": (128, 256),
        "keep": {"total": 8, "series": {"gift_eval_pretrain": 3, "rmisc": 1}},
    }
    for name, v in changed.items():
        assert cut.cut_key(**{**base, name: v}) != k0, f"the key ignores {name}"
    moved = [dict(d) for d in _draws()]
    moved[0]["windows"] = [{"window_id": "gift_eval_pretrain:other"}]
    assert cut.cut_key(**{**base, "draws": moved}) != k0, "the key ignores the drawn windows"


def test_a_corrupt_or_partial_cut_file_is_ignored_and_rebuilt(tmp_path, monkeypatch):
    fc, cut = _fc(), _cutmod()
    reads = _patch(monkeypatch)
    cc = cut.CutCache(tmp_path / "cut")
    want = _canon(_run(fc, tmp_path, DIGESTS[0], cut_cache=cc))
    [path] = sorted((tmp_path / "cut").glob("*.cut"))
    good = path.read_bytes()
    bad = {"truncated": good[:len(good) // 2], "empty": b"", "garbage": b"not a cut file",
           "flipped": good[:-3] + bytes([good[-3] ^ 0xFF]) + good[-2:],
           "trailing": good + b"x"}
    for name, raw in bad.items():
        path.write_bytes(raw)
        reads.calls.clear()
        got = _canon(_run(fc, tmp_path, DIGESTS[1], cut_cache=cut.CutCache(cc.root)))
        assert reads.calls == ["gift_eval_pretrain", "rmisc"], f"{name}: the file was trusted"
        assert got == _canon(_run(fc, tmp_path, DIGESTS[1])), f"{name}: the reply differs"
        assert path.read_bytes() == good, f"{name}: the cut was not rebuilt"
    assert want


def test_the_cache_keeps_its_budget_oldest_first(tmp_path):
    import os

    cut = _cutmod()
    wins, drops = _source_windows("rmisc", 6, 3)
    probe = cut.CutCache(tmp_path / "probe")
    assert probe.store("0" * 64, wins, {"rmisc": drops})
    one = probe.path("0" * 64).stat().st_size
    cc = cut.CutCache(tmp_path / "c", budget_bytes=2 * one + one // 2)
    for i, k in enumerate(("1" * 64, "2" * 64, "3" * 64)):
        assert cc.store(k, wins, {"rmisc": drops}), k
        os.utime(cc.path(k), ns=(10**18 + i * 10**9, 10**18 + i * 10**9))
    assert not cc.path("1" * 64).exists(), "the oldest entry was not evicted"
    assert cc.path("2" * 64).exists() and cc.path("3" * 64).exists()
    assert cc.total_bytes() <= cc.budget_bytes
    # a load refreshes an entry: the next store evicts the other one
    os.utime(cc.path("2" * 64), ns=(10**18 + 9 * 10**9, 10**18 + 9 * 10**9))
    assert cc.load("2" * 64) is not None
    assert cc.store("4" * 64, wins, {"rmisc": drops})
    assert cc.path("2" * 64).exists() and not cc.path("3" * 64).exists()
    tiny = cut.CutCache(tmp_path / "t", budget_bytes=one // 2)
    assert not tiny.store("5" * 64, wins, {"rmisc": drops}), "an entry over budget was written"
    assert not list((tmp_path / "t").glob("*.cut"))


def test_uncacheable_windows_are_served_uncached(tmp_path, monkeypatch):
    fc, cut = _fc(), _cutmod()
    reads = _patch(monkeypatch)
    for src in reads.data:
        reads.data[src][0][0]["seasonal_period"] = np.int64(24)   # not JSON
    cc = cut.CutCache(tmp_path / "cut")
    a = _canon(_run(fc, tmp_path, DIGESTS[0], cut_cache=cc))
    assert a == _canon(_run(fc, tmp_path, DIGESTS[0]))
    assert not list((tmp_path / "cut").glob("*.cut"))


def test_the_public_command_caches_beside_the_mirrors_blob_cache(tmp_path):
    fc = _fc()
    _cutmod()
    assert hasattr(fc, "_cut_cache"), "the public command builds no cut cache"
    mirror = SimpleNamespace(cache=SimpleNamespace(root=tmp_path / "pub"))
    args = fc._build_parser().parse_args(
        ["public", "--cache-dir", str(tmp_path), "--budget-bytes", "1"])
    got = fc._cut_cache(args, mirror)
    assert got is not None and got.root == tmp_path / "pub" / "cut"
    args = fc._build_parser().parse_args(
        ["public", "--cache-dir", str(tmp_path), "--budget-bytes", "1",
         "--cut-cache-budget-bytes", "0"])
    assert fc._cut_cache(args, mirror) is None, "a budget of 0 disables the cut cache"
    args = fc._build_parser().parse_args(
        ["public", "--cache-dir", str(tmp_path), "--budget-bytes", "1",
         "--public-root", str(tmp_path), "--cut-cache-dir", str(tmp_path / "x")])
    assert fc._cut_cache(args, None).root == tmp_path / "x"


def test_masked_histories_get_a_new_cut_schema_and_round_trip_with_their_nan(tmp_path):
    """Owner 2026-12-01 ("it's meant to mask NaN"): a kept public window now
    carries its whole history with its NaN (the scorer masks them), so a cut
    file of the finite-suffix era must never be served: the schema moved."""
    cut = _cutmod()
    # /3 (2026-12-28): the near-zero target rule moved public_no_scale again
    assert cut.CUT_SCHEMA == "lane-d-public-cut/3", (
        "build_window changed what a cut window holds; CUT_SCHEMA must be bumped")
    wins, drops = _source_windows("rmisc", 12, 7)
    gappy = [w for w in wins if np.isnan(w["history"]).any()]
    assert gappy, "a gappy history reaches the cut window (masked later, not cut away)"
    cc = cut.CutCache(tmp_path)
    assert cc.store("m" * 64, wins, {"rmisc": drops})
    got, _ = cc.load("m" * 64)
    by_id = {w["window_id"]: w for w in got}
    for w in gappy:
        assert by_id[w["window_id"]]["history"].tobytes() == w["history"].tobytes()
