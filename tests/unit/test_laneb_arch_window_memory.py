"""Lane B box memory (2026-12-28, after #1147 raised live_windows to 2000):
one boundary's window handling holds ONE job's windows, not every waiting
entry's. Runs scripts/laneb_window_memory.py (the real run_boundary against a
synthetic eval host in its own process) small. Torch-free."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "laneb_window_memory.py"


def _run(jobs: int) -> dict:
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    out = subprocess.run([sys.executable, "-P", str(SCRIPT), "box", "--jobs", str(jobs),
                          "--cands", "300", "--history", "2000", "--target", "64",
                          "--sources", "12", "--min-windows", "100"], capture_output=True, env=env, timeout=300,
                         check=True)
    return json.loads(out.stdout.decode().strip().splitlines()[-1])


def test_box_window_memory_does_not_grow_with_waiting_entries():
    one, six = _run(1), _run(6)
    assert one["statuses"] == six["statuses"] == ["judged"]
    assert one["per_job_fetch"] and six["host_requests"] == 1 + 6
    assert one["drawn_per_job"] == six["drawn_per_job"] == [300]
    # one job's windows (+ the stubs), never six jobs' (the old reply: ~6x)
    assert six["tracemalloc_peak_mb"] < 1.5 * one["tracemalloc_peak_mb"]
    assert six["largest_npz_mb"] == one["largest_npz_mb"]
