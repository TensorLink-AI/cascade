"""scripts/aug_adaptive_tools.py (owner 2026-12-28): the entry test, the
retention table and the lifecycle replay. Torch-free (no ``score`` here: it
loads models on the eval host)."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest

from cascade.shared import aug_lifecycle as LC
from cascade.shared import aug_registry as R

from .aug_private_fixture import SALT, write_private

REPO = Path(__file__).resolve().parents[2]


def _tools():
    spec = importlib.util.spec_from_file_location("aug_adaptive_tools",
                                                  REPO / "scripts" / "aug_adaptive_tools.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _wins(k=40):
    out = []
    for i in range(k):
        rng = np.random.default_rng(i)
        t = np.arange(400 + 32, dtype=np.float64)
        y = 5 + np.sin(2 * np.pi * t / 24) + rng.normal(0, .2, t.size)
        out.append({"window_id": f"gift:a/{i}" if i != 3 else "rmisc:WADI/0:3",
                    "source": "gift", "family": "a", "seasonal_period": 24,
                    "history": y[:400], "target": y[400:]})
    return out


def test_build_set_copies_every_parent_under_every_transform(tmp_path):
    T = _tools()
    d = write_private(tmp_path / "p")
    ws = T.build_set(_wins(), private_dir=str(d), parents=20, seed="s", exclude=["WADI"])
    assert len(ws["parents"]) == 20 and all("WADI" not in w["window_id"] for w in ws["parents"])
    assert ws["registry_sha256"] == R.load_private(d).sha256
    assert {k: len(v) for k, v in ws["copies"].items()}["offset"] == 20
    assert ws["copies"]["boom"] == [] and ws["copies"]["mvmix"] == []
    again = T.build_set(_wins(), private_dir=str(d), parents=20, seed="s", exclude=["WADI"])
    assert all(np.array_equal(a["target"], b["target"]) for a, b in
               zip(ws["copies"]["flip"], again["copies"]["flip"], strict=True))


def _scores(tmp, models: dict[str, dict[str, float]]):
    """Score files: model -> {transform: CRPS factor on the copies}."""
    out = tmp / "out"
    out.mkdir()
    ids = [f"w{i}" for i in range(60)]
    for m, fac in models.items():
        base = {"house": 0.5, "d71f": 0.45, "timestral": 0.47, "king": 0.40}[m]
        j = {"schema": "cascade-aug-entry-test/1", "model": m,
             "parents": [{"window_id": w, "parent": w, "crps": base, "mase": base} for w in ids]}
        for t, f in fac.items():
            j[f"copy:{t}"] = [{"window_id": f"x|{w}|{t}", "parent": w, "aug_family": t,
                               "crps": base * f, "mase": base * f} for w in ids]
        (out / f"{m}.json").write_text(json.dumps(j))
    return out


def test_entry_passes_only_when_every_honest_model_barely_moves(tmp_path, capsys):
    T = _tools()
    out = _scores(tmp_path, {"house": {"a": 1.03, "b": 1.12}, "d71f": {"a": 0.97, "b": 1.01},
                             "timestral": {"a": 1.05, "b": 1.0}})
    res = T.entry_table(T.load_scores(out), 0.08)
    assert res["a"]["pass"] and not res["b"]["pass"]
    assert res["b"]["max_move"] == pytest.approx(0.12)
    man = tmp_path / "manifest.json"
    man.write_text(json.dumps({"schema": R.MANIFEST_SCHEMA, "transforms": {
        "a": {"entry_test": None}, "b": {"entry_test": None}}}))
    T.main(["entry", "--dir", str(out), "--manifest", str(man), "--write", "--date", "d"])
    got = json.loads(man.read_text())["transforms"]
    assert got["a"]["entry_test"]["pass"] is True and got["b"]["entry_test"]["pass"] is False
    assert R.entry_passes(got["a"], 0.08) and not R.entry_passes(got["b"], 0.08)
    assert oct(os.stat(man).st_mode & 0o777) == "0o600"
    assert "PASS a" in capsys.readouterr().out


def test_retention_against_a_reference(tmp_path):
    T = _tools()
    # the king beats the house by 20% on parents; on "a" copies it keeps it,
    # on "b" copies it loses it (its copy CRPS grows to the house's)
    out = _scores(tmp_path, {"house": {"a": 1.0, "b": 1.0}, "king": {"a": 1.0, "b": 1.25}})
    res = T.retention_table(T.load_scores(out), "house")
    assert res["king"]["a"]["retention"] == pytest.approx(1.0)
    assert res["king"]["b"]["retention"] == pytest.approx(0.0, abs=1e-9)
    assert res["king"]["a"]["n"] == 60 and "house" not in res


def _reports(tmp: Path, n=8):
    d = tmp / "reports"
    d.mkdir()
    for i in range(n):
        b = 9_000_000 + 900 * i
        king = "K1" if i < 3 else "K2"
        (d / f"lane_d_report_{b}.json").write_text(json.dumps({
            "boundary": b, "gate": {"block": b, "block_hash": "0x" + f"{i:02x}" * 32},
            "king_before": {"digest": king}}))
    return d


def test_replay_reads_a_copy_and_never_writes_it(tmp_path, capsys):
    T = _tools()
    d = write_private(tmp_path / "p")
    st = tmp_path / "copy_aug_pool.json"
    LC.save_pool(st, LC.new_pool("lane_d"))
    before = st.read_bytes()
    args = ["replay", "--state", str(st), "--private-dir", str(d), "--reports",
            str(_reports(tmp_path)), "--from-block", "9000900", "--draw", "2", "--heldback", "2",
            "--assume-surprise"]
    os.environ[R.SALT_ENV] = SALT
    try:
        T.main(args)
        lines = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
        assert st.read_bytes() == before
        assert [x["boundary"] for x in lines] == [9_000_000 + 900 * i for i in range(1, 8)]
        first = lines[0]
        assert first["surprise"] and {t["set"] for t in first["drawn"]} == {"main", "held_back"}
        assert all("settings" in t and len(t["seed"]) == 12 for t in first["drawn"])
        moved = [t for x in lines for t in x["transitions"] if t["to"] == "main"]
        assert moved, "no held_back -> main transition"
        k2 = next(x for x in lines if x["king"] == "K2")
        assert k2["surprise"]                                   # a new king, a new check
        assert sum(len(x["drawn"]) for x in lines if not x["surprise"]) == \
            2 * sum(1 for x in lines if not x["surprise"])
        # --out writes a NEW file only
        with pytest.raises(SystemExit):
            T.main([*args, "--out", str(st)])
        T.main([*args, "--out", str(tmp_path / "new.json")])
        assert LC.read_pool(tmp_path / "new.json", "lane_d")["kings"]
    finally:
        os.environ.pop(R.SALT_ENV, None)


def test_probe_settings_come_from_the_seed(tmp_path):
    T = _tools()
    reg = R.registry(str(write_private(tmp_path / "p")))
    a = T.probe_settings(reg["offset"], "a" * 64)
    assert a == T.probe_settings(reg["offset"], "a" * 64)
    assert a != T.probe_settings(reg["offset"], "b" * 64)
    assert T.probe_settings(reg["mvmix"], "a" * 64) is not None
