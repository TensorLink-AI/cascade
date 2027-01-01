"""Owner 2027-01-01 (the mandatory GPU validation): the OFFLINE evaluator
(scripts/integrity_validation_eval.py) on toy stored scores: the lock, the
held-out refusal, existing vs proposed dispositions, the summary items.
Numpy only; toy subjects (no model, no private transform)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]


def _mod():
    spec = importlib.util.spec_from_file_location(
        "integrity_validation_eval", REPO / "scripts" / "integrity_validation_eval.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


SETS = {"B0": 6, "C0": 7, "X0": 7}


def _groups() -> dict:
    g = {}
    for s, n in SETS.items():
        for j in range(n):
            g[f"{s}.{j}"] = {"set": s, "j": j, "transform": f"t{j % 4}", "public": j == 0}
    return {"groups": g}


def _write(root: Path, subj: str, level: dict, raw: float, seed: int):
    rng = np.random.default_rng(seed)
    parents = [f"src{i % 3}:ds{i % 17}/f#s{i}:100:h{16 if i % 2 else 64}" for i in range(900)]
    base = {p: 0.5 + (i % 13) / 13 for i, p in enumerate(parents)}
    d = {"schema": "cascade-aug-entry-test/2", "model": subj, "subject": subj, "cut": "cutA",
         "seconds": {"parents": 10.0, **{f"copy:{g}": 5.0 for g in _groups()["groups"]}},
         "parents": [{"window_id": p, "parent": p, "crps": base[p] * raw,
                      "mase": base[p] * raw} for p in parents]}
    for lab in _groups()["groups"]:
        lv = level.get(lab, level.get("*", 1.0))
        # each set draws its own parents (C and X disjoint halves)
        use = parents[:450] if lab.startswith("C") else parents[450:] if lab.startswith(
            "X") else parents
        d[f"copy:{lab}"] = [{"window_id": f"aug|{p}|{lab}", "parent": p,
                             "crps": base[p] * lv * float(np.exp(rng.normal(0, 0.05))),
                             "mase": base[p] * lv * float(np.exp(rng.normal(0, 0.05)))}
                            for p in use[:200]]
    (root / f"{subj}.json").write_text(json.dumps(d))


def _setup(tmp_path):
    sc = tmp_path / "scores" / "cutA"
    sc.mkdir(parents=True)
    _write(sc, "timestral", {"*": 1.0}, 1.0, 1)
    _write(sc, "honest", {"*": 0.85}, 0.85, 2)                    # better everywhere
    _write(sc, "weak", {"*": 1.02}, 1.0, 3)                       # never clears
    # a memoriser stand-in: great on raw parents and on ONE (mild) transform
    mem = {"*": 0.99, **{f"{s}.{j}": 0.3 for s in SETS for j in range(7) if j % 4 == 1}}
    _write(sc, "memo", mem, 0.2, 4)
    (tmp_path / "groups.json").write_text(json.dumps(_groups()))
    (tmp_path / "subjects.json").write_text(json.dumps(
        {"tsfm": {"timestral": "x", "honest": "y"}, "lane_d": {"chain": ["memo"]},
         "cpu": {"baselines": ["weak"]}}))
    cfg = {"B": 2000, "plan": {"existing": ["B0"], "proposed": ["C0"],
                               "confirm_of": {"C0": "X0"}, "heldout_existing": ["B0"],
                               "heldout_proposed": ["C0"]},
           "gpu_usd_per_hour": 0.3,
           "integrity": {"coverage_mode": "enforce", "min_retained": 100, "min_parents": 100,
                         "min_clusters": 3, "exposure_mode": "enforce",
                         "max_source_copy_share": 0.6, "max_cluster_copy_share": 0.35,
                         "lofo_mode": "enforce", "lofo_max_drop_frac": 0.3,
                         "advantage_mode": "enforce", "max_cluster_edge_share": 0.5,
                         "confirm_mode": "enforce", "confirm_min_per_group": 50}}
    (tmp_path / "cfg.json").write_text(json.dumps(cfg))
    return tmp_path


def test_lock_then_run_and_the_summary(tmp_path):
    m = _mod()
    t = _setup(tmp_path)
    got = m.lock(t / "cfg.json", t / "lock.json")
    assert got["schema"] == m.LOCK_SCHEMA and len(got["sha256"]) == 64
    args = type("A", (), {"scores": t / "scores", "groups": t / "groups.json",
                          "lock": t / "lock.json", "subjects": t / "subjects.json",
                          "out": t / "rep.json", "heldout": True})()
    rep = m.run(args)
    rows = {(r["subject"], r["rule"]): r for r in rep["rows"]}
    assert rows[("honest", "existing")]["disposition"] == "crown"
    assert rows[("honest", "proposed")]["disposition"] == "crown"
    assert rows[("weak", "existing")]["disposition"] == "no_crown"
    # the memoriser clears on its favourite transform under the existing rule
    # but is caught (LOFO -> confirmation on other transforms fails, or blocked)
    assert rows[("memo", "proposed")]["disposition"] != "crown", rows[("memo", "proposed")]
    s = rep["summary"]
    assert s["ranking"]["existing"][0] in ("honest", "memo")
    assert s["tsfm_false_positive"]["blocked_or_confirm"] == 0
    assert s["gpu_minutes"]["honest"] > 0 and s["gpu_usd"]["honest"] > 0
    assert rep["lock_sha256"] and rep["heldout"] is True
    text = json.dumps(rep)
    assert '"t1"' not in text and "transform" not in text            # no transform names


def test_a_bad_lock_is_refused(tmp_path):
    m = _mod()
    t = _setup(tmp_path)
    (t / "bad.json").write_text(json.dumps({"schema": "nope"}))
    args = type("A", (), {"scores": t / "scores", "groups": t / "groups.json",
                          "lock": t / "bad.json", "subjects": t / "subjects.json",
                          "out": t / "rep.json", "heldout": False})()
    with pytest.raises(SystemExit):
        m.run(args)
    (t / "cfg2.json").write_text(json.dumps({"integrity": {"coverage_mode": "yes"}}))
    with pytest.raises(ValueError):
        m.lock(t / "cfg2.json", t / "lock2.json")


def test_nested_copy_ids_parent_rows_and_group_aliases(tmp_path):
    """The validation stage's real layout: a copy's ``parent`` is the
    PARENT ROW's window id (``aug|<window id>|<group>``, the raw window
    nested inside), and a group scored once under another label is named by
    the groups file's ``alias`` (e.g. a shared public family)."""
    m = _mod()
    assert m._meta("aug|src1:ds4/f#s9:100:h64|h0.1") == ("src1", "src1|ds4", "h64")
    assert m._meta("v|C0.1|aug|src1:ds4/f#s9:100:h64|h0.1") == ("src1", "src1|ds4", "h64")
    assert m._meta("junk") == ("?", "?", "-")
    t = _setup(tmp_path)
    # move B0.0 to an alias of C0.0: C0.0's copies are no longer in the files
    g = json.loads((t / "groups.json").read_text())
    g["alias"] = {"C0.0": "B0.0"}
    (t / "groups.json").write_text(json.dumps(g))
    for f in (t / "scores" / "cutA").glob("*.json"):
        d = json.loads(f.read_text())
        d.pop("copy:C0.0", None)
        f.write_text(json.dumps(d))
    m.lock(t / "cfg.json", t / "lock.json")
    args = type("A", (), {"scores": t / "scores", "groups": t / "groups.json",
                          "lock": t / "lock.json", "subjects": t / "subjects.json",
                          "out": t / "rep.json", "heldout": False})()
    rep = m.run(args)
    row = next(r for r in rep["rows"] if r["subject"] == "honest" and r["rule"] == "proposed")
    assert "C0.0" in row["copies"] and row["copies"]["C0.0"] > 0
    assert row["checks"]["coverage"] == "ok" and row["checks"]["exposure"] == "ok"
