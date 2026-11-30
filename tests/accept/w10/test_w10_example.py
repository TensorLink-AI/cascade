"""W10: `cascade lane-d example-round`, the public lane D example round (owner
2026-11-29: "publish an example round ... so miners have something to score
off", then "update miner docs and cli so people can easily download this").

The command downloads the round, refuses any byte the pinned manifest does
not name, and (with --candidate) judges a checkpoint against the king scores
stored in the round with the validators' own code (score_window,
judge_cohort), never a copy.

The fakes: the round is a small synthetic one served from a `file://` folder
(no network), and the model forward
(``cascade.eval.lane_d_scorer.forecast_quantiles``): no torch on this box.
Every test names ``cascade.miner.lane_d_example`` first."""

from __future__ import annotations

import hashlib
import importlib
import json

import numpy as np
import pytest

H = 64
PERIOD = 24
LENGTH = 320
ROUND = "7"
SOURCES = 8
PER_SOURCE = 6
_Z = np.array([-1.2816, -0.8416, -0.5244, -0.2533, 0.0, 0.2533, 0.5244, 0.8416, 1.2816])


def _ex():
    return importlib.import_module("cascade.miner.lane_d_example")


def _forecast_one(kind: str, hist: np.ndarray, horizon: int) -> np.ndarray:
    if kind == "seasonal":
        med = np.tile(hist[-PERIOD:], horizon // PERIOD + 1)[:horizon]
    else:
        med = np.full(horizon, hist[-1])
    return med[:, None] + 0.5 * _Z[None, :]


def _fake_forecast(ckpt, histories, *, context, horizon, contexts=None, device="cpu", **_):
    """seasonal = seasonal naive (good on these series); flat = last value
    (poor). One row per univariate window, C rows per (C, L) window."""
    kind = json.loads((ckpt / "config.json").read_text())["fake"]
    rows = []
    for hist in histories:
        for ch in np.atleast_2d(np.asarray(hist, dtype=np.float64)):
            assert ch.shape[-1] <= context
            rows.append(_forecast_one(kind, ch, horizon))
    return np.stack(rows)


def _ckpt(tmp_path, name: str, kind: str):
    d = tmp_path / name
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"moe": {"patch_size": 32}, "fake": kind}))
    (d / "weights.safetensors").write_bytes(b"\0" * 8)
    return d


def _series(rng, n: int) -> np.ndarray:
    t = np.arange(n, dtype=np.float64)
    return (50.0 + 10.0 * np.sin(2 * np.pi * t / PERIOD + rng.uniform(0, 2 * np.pi))
            + rng.normal(0, 0.3, n))


def _house(history, target):
    """The stored king score: the `flat` forecast, by the validators' scorer."""
    from cascade.eval.lane_d_scorer import score_window

    fc = np.stack([_forecast_one("flat", ch, target.shape[-1]) for ch in np.atleast_2d(history)])
    return score_window(fc[0] if history.ndim == 1 else fc, target, history, PERIOD)


def _sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _publish(root):
    """A synthetic example round under ``root/<ROUND>/`` in the published
    layout; returns the manifest's sha256 (what the CLI pins)."""
    rng = np.random.default_rng(11)
    d = root / ROUND
    d.mkdir(parents=True)

    ids, src, hist, off, tgt, crps, mase = [], [], [], [0], [], [], []
    for s in range(SOURCES):
        for k in range(PER_SOURCE):
            y = _series(rng, LENGTH + H)
            h, t = y[:LENGTH], y[LENGTH:]
            c, m = _house(h, t)
            ids.append(f"live-{s:02d}-{k}")
            src.append(f"src{s:02d}")
            hist.append(h)
            off.append(off[-1] + h.size)
            tgt.append(t)
            crps.append(c)
            mase.append(m)
    n = len(ids)
    has = np.ones(n, dtype=bool)
    has[-1] = False                      # one window the king never scored: left out
    np.savez(d / "live_windows.npz", window_id=np.array(ids), source=np.array(src),
             seasonal_period=np.full(n, PERIOD, dtype=np.int64),
             history=np.concatenate(hist), history_offsets=np.array(off, dtype=np.int64),
             target=np.stack(tgt), house_crps=np.array(crps), house_mase=np.array(mase),
             has_house=has)

    ids, src, fam, hist, ho, tgt, to, nc, hl, crps, mase = [], [], [], [], [0], [], [0], [], [], [], []
    for i in range(40):
        c = 2 if i % 5 == 0 else 1       # multichannel windows are one score each
        y = np.stack([_series(rng, LENGTH + H) for _ in range(c)])
        h, t = y[:, :LENGTH], y[:, LENGTH:]
        cr, ma = _house(h[0] if c == 1 else h, t[0] if c == 1 else t)
        ids.append(f"pub-{i:03d}")
        src.append("gift_eval_pretrain" if i % 2 else "rmisc")
        fam.append(f"fam{i % 4}")
        hist.append(h.ravel())
        ho.append(ho[-1] + h.size)
        tgt.append(t.ravel())
        to.append(to[-1] + t.size)
        nc.append(c)
        hl.append(LENGTH)
        crps.append(cr)
        mase.append(ma)
    n = len(ids)
    np.savez(d / "public_windows.npz", window_id=np.array(ids), series_id=np.array(ids),
             source=np.array(src), family=np.array(fam), freq=np.full(n, "H"),
             band=np.full(n, "short"), seasonal_period=np.full(n, PERIOD, dtype=np.int64),
             h=np.full(n, H, dtype=np.int64), n_channels=np.array(nc, dtype=np.int64),
             history_len=np.array(hl, dtype=np.int64), history=np.concatenate(hist),
             history_offsets=np.array(ho, dtype=np.int64), target=np.concatenate(tgt),
             target_offsets=np.array(to, dtype=np.int64), house_crps=np.array(crps),
             house_mase=np.array(mase))
    (d / "score_round.py").write_text("raise SystemExit('the CLI never runs this')\n")
    (d / "README.md").write_text("# example\n")
    files = {name: {"sha256": _sha(d / name), "bytes": (d / name).stat().st_size}
             for name in ("live_windows.npz", "public_windows.npz", "score_round.py")}
    man = {"schema": "lane-d-example-round/1", "name": f"example-{ROUND}", "example_only": True,
           "boundary": int(ROUND), "armed_contexts": [8192, 16384],
           "crown_bar": {"margin": 0.02, "tenure": 0},
           "params": {"public_weight": 0.5, "alpha": 0.05, "bootstrap_B": 400,
                      "window_ratio_floor": 0.5, "max_source_share": 0.25},
           "files": files}
    (d / "manifest.json").write_text(json.dumps(man, sort_keys=True))
    return _sha(d / "manifest.json")


@pytest.fixture
def served(tmp_path, monkeypatch):
    ex = _ex()
    root = tmp_path / "served"
    pin = _publish(root)
    monkeypatch.setattr(ex, "ROUNDS", {ROUND: pin})
    return root


@pytest.fixture
def run(monkeypatch, capsys, served):
    ex = _ex()
    assert ex.BASE_URL.startswith("https://")
    import cascade.eval.lane_d_scorer as scorer

    monkeypatch.setattr(scorer, "forecast_quantiles", _fake_forecast)

    def _run(*argv, round_id=ROUND):
        from cascade.miner.cli import main

        rc = main(["lane-d", "example-round", *map(str, argv), "--round", round_id,
                   "--base-url", served.as_uri(), "--json"])
        doc = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        return rc, doc
    return _run


def test_lane_d_example_is_registered_with_json():
    import argparse

    ex = _ex()
    from cascade.miner.cli import build_parser

    root = build_parser()
    (sub,) = [a for a in root._actions if isinstance(a, argparse._SubParsersAction)]
    (lsub,) = [a for a in sub.choices["lane-d"]._actions
               if isinstance(a, argparse._SubParsersAction)]
    flags = {o for a in lsub.choices["example-round"]._actions for o in a.option_strings}
    assert {"--out", "--candidate", "--context", "--device", "--round", "--json"} <= flags
    assert ex.DEFAULT_ROUND in ex.ROUNDS and all(len(v) == 64 for v in ex.ROUNDS.values())


def test_the_example_module_is_loaded_by_name_only():
    """W9 invariant 12: `cascade.miner.lane_d` must not import it statically
    (it reaches the validators' lane D modules)."""
    ex = _ex()
    from .helpers import LANE_D_PY

    text = LANE_D_PY.read_text(encoding="utf-8")
    assert f'import_module("{ex.__name__}")' in text
    assert "from .lane_d_example" not in text and "from . import lane_d_example" not in text


def test_download_verifies_then_keeps_good_files(run, served, tmp_path):
    _ex()
    out = tmp_path / "round"
    rc, doc = run("--out", out)
    assert rc == 0 and doc["ok"], doc
    files = doc["data"]["files"]
    assert set(files) == {"manifest.json", "live_windows.npz", "public_windows.npz",
                          "score_round.py", "README.md"}
    assert set(files.values()) == {"downloaded"} and doc["data"]["example_only"] is True
    for name in files:
        assert (out / name).read_bytes() == (served / ROUND / name).read_bytes()
    assert sorted(p.name for p in out.iterdir()) == sorted(files)      # no temp files left
    rc, doc = run("--out", out)
    assert rc == 0 and set(doc["data"]["files"].values()) == {"kept"}
    (out / "live_windows.npz").write_bytes(b"damaged")                  # a bad copy is replaced
    rc, doc = run("--out", out)
    assert rc == 0 and doc["data"]["files"]["live_windows.npz"] == "downloaded"
    assert (out / "live_windows.npz").read_bytes() == (served / ROUND / "live_windows.npz").read_bytes()


def test_a_file_the_manifest_does_not_name_is_refused(run, served, tmp_path):
    _ex()
    with open(served / ROUND / "public_windows.npz", "ab") as f:
        f.write(b"x")
    out = tmp_path / "round"
    rc, doc = run("--out", out)
    assert rc != 0 and doc["error"]["code"] == "example_sha_mismatch", doc
    assert not (out / "public_windows.npz").exists()
    assert not [p for p in out.iterdir() if p.suffix in (".new", ".part")]


def test_a_manifest_other_than_the_pinned_one_is_refused(run, served, tmp_path):
    _ex()
    path = served / ROUND / "manifest.json"
    man = json.loads(path.read_text())
    man["crown_bar"]["margin"] = 0.0
    path.write_text(json.dumps(man, sort_keys=True))
    out = tmp_path / "round"
    rc, doc = run("--out", out)
    assert rc != 0 and doc["error"]["code"] == "example_sha_mismatch", doc
    assert not (out / "manifest.json").exists()


def test_an_unknown_round_and_a_missing_file_are_typed_errors(run, served, tmp_path):
    _ex()
    rc, doc = run("--out", tmp_path / "a", round_id="999")
    assert rc == 2 and doc["error"]["code"] == "example_round_unknown", doc
    (served / ROUND / "score_round.py").unlink()
    rc, doc = run("--out", tmp_path / "b")
    assert rc != 0 and doc["error"]["code"] == "example_download_failed", doc


def test_a_better_checkpoint_clears_and_the_king_itself_does_not(run, tmp_path):
    _ex()
    out = tmp_path / "round"
    good = _ckpt(tmp_path, "good", "seasonal")
    rc, doc = run("--out", out, "--candidate", good, "--context", 8192)
    assert rc == 0 and doc["ok"], doc
    d = doc["data"]
    assert d["example_only"] is True and d["round"] == f"example-{ROUND}"
    assert d["context"] == {"declared": 8192, "effective": 8192}
    assert d["public_weight"] == 0.5 and d["crown_bar"] == 0.02
    assert d["cleared"] is True and d["lcb"] >= d["crown_bar"] and d["gain"] >= d["lcb"]
    # the window without a king score is left out; 0.25 cap keeps every source here
    assert d["halves"]["live"]["n"] == SOURCES * PER_SOURCE - 1
    assert d["halves"]["public"]["n"] == 40
    assert d["halves"]["live"]["gain"] > 0 and d["halves"]["public"]["gain"] > 0
    assert d["you"]["live_geomean"] < d["house"]["live_geomean"]
    assert len(d["windows"]["live"]) == d["halves"]["live"]["n"]
    assert len(d["windows"]["public"]) == 40
    assert set(d["files"].values()) == {"downloaded"}

    same = _ckpt(tmp_path, "same", "flat")                 # the stored king's own forecasts
    rc, doc = run("--out", out, "--candidate", same, "--context", 8192)
    assert rc == 0, doc
    d = doc["data"]
    assert d["cleared"] is False and abs(d["gain"]) < 1e-9 and d["lcb"] < d["crown_bar"]
    for half in ("live", "public"):
        for w in d["windows"][half]:
            assert w["crps"] == pytest.approx(w["house_crps"], rel=1e-9)
            assert w["mase"] == pytest.approx(w["house_mase"], rel=1e-9)
    assert set(d["files"].values()) == {"kept"}


def test_bar_max_windows_and_context_flags(run, tmp_path):
    _ex()
    out = tmp_path / "round"
    good = _ckpt(tmp_path, "good", "seasonal")
    rc, doc = run("--out", out, "--candidate", good, "--context", 8192,
                  "--max-windows", 10, "--bar", 0.99)
    assert rc == 0, doc
    d = doc["data"]
    assert (d["halves"]["live"]["n"], d["halves"]["public"]["n"]) == (10, 10)
    assert d["crown_bar"] == 0.99 and d["cleared"] is False
    # declared above every armed context: scored at the highest armed one below it
    rc, doc = run("--out", out, "--candidate", good, "--context", 65536)
    assert rc == 0 and doc["data"]["context"] == {"declared": 65536, "effective": 16384}, doc
    rc, doc = run("--out", out, "--candidate", good, "--context", 4096)
    assert rc == 2 and doc["error"]["code"] == "context_not_armed", doc
    rc, doc = run("--out", out, "--candidate", good, "--context", 300)
    assert rc == 2 and doc["error"]["code"] == "context_invalid", doc
    rc, doc = run("--out", out, "--candidate", tmp_path / "nowhere", "--context", 8192)
    assert rc == 2 and doc["error"]["code"] == "candidate_incomplete", doc


def test_the_downloaded_script_is_never_run(run, tmp_path):
    """`score_round.py` in the round raises on import/run; the CLI scores
    with the repo's own code."""
    ex = _ex()
    out = tmp_path / "round"
    rc, doc = run("--out", out, "--candidate", _ckpt(tmp_path, "good", "seasonal"),
                  "--context", 8192)
    assert rc == 0 and doc["ok"], doc
    assert "SystemExit" in (out / "score_round.py").read_text()
    src = ex.__loader__.get_source(ex.__name__)
    assert "runpy" not in src and "subprocess" not in src and "exec(" not in src


def test_the_v2_live_layout_loads_per_window_horizons(tmp_path):
    """2026-11-30 example: the live half carries per-window horizons in the
    public layout (flat target + target_offsets); both schemas are accepted
    and the pinned manifest is the replaced one."""
    import numpy as np

    from cascade.miner import lane_d_example as ex

    assert ex.ROUNDS.get("9615600") == "874c37af89522bb0d2af895791da932c74d2354d3ccc14ba61f99b8c5cef1a62", \
        "the CLI does not pin the replaced example manifest"
    assert {"lane-d-example-round/1", "lane-d-example-round/2"} <= getattr(ex, "SCHEMAS", frozenset())
    hs = [64, 320, 32]
    hist = [np.arange(100.0 + i) for i in range(3)]
    tgt = [np.full(h, float(i)) for i, h in enumerate(hs)]
    ho = np.concatenate([[0], np.cumsum([len(x) for x in hist])])
    to = np.concatenate([[0], np.cumsum(hs)])
    np.savez(tmp_path / "live_windows.npz", window_id=np.array(["a", "b", "c"]),
             series_id=np.array(["a", "b", "c"]), source=np.array(["s0", "s1", "s1"]),
             freq=np.array(["h", "D", "W"]), band=np.array(["short", "medium", "short"]),
             h=np.array(hs), seasonal_period=np.array([24, 7, 1]),
             n_channels=np.array([1, 1, 1]), history_len=np.array([len(x) for x in hist]),
             history=np.concatenate(hist), history_offsets=ho,
             target=np.concatenate(tgt), target_offsets=to,
             house_crps=np.array([0.1, 0.2, 0.3]), house_mase=np.array([1.0, 2.0, 3.0]))
    ws = ex.load_live(tmp_path / "live_windows.npz")
    assert [w["window_id"] for w in ws] == ["a", "b", "c"]
    assert [len(w["target"]) for w in ws] == hs and [len(w["history"]) for w in ws] == [100, 101, 102]
    assert ws[1]["house"] == (0.2, 2.0) and ws[1]["seasonal_period"] == 7
