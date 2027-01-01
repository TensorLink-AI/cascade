"""Owner 2026-12-26: no miner's PRIVATE lane D checkpoint stays cached on a
rented pod (a third-party Lium host can copy it).

* :meth:`PrefetchCache.purge` keeps KING_D, the house, published kings and
  live leases, and removes every other entry (indexed or not) and every
  bench-host work copy of one;
* the box drives it over ssh (``python -m cascade.eval.lane_d_cache purge``):
  the command each host is sent is checked, and run in a local ``bash`` on a
  tmp cache (no ssh, no pod);
* the lane D step purges at the start of every settlement and in its
  ``finally``: a challenger fetched by the settlement is gone after a success
  and after a failure, the king and the house stay.

Torch-free: no model, no GPU.
"""

from __future__ import annotations

import hashlib
import json
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from cascade.eval.lane_d_cache import PURGE_SCHEMA, PrefetchCache
from cascade.eval.lane_d_cache import main as cache_main
from cascade.lane_d.intake import manifest_digest

ROOT = Path(__file__).resolve().parents[2]


def _entry(seed: str) -> tuple[str, dict]:
    files = {"config.json": json.dumps({"seed": seed}).encode(),
             "weights.safetensors": hashlib.sha256(seed.encode()).digest() * 4}
    man = {"files": {n: {"sha256": hashlib.sha256(d).hexdigest(), "size": len(d)}
                     for n, d in files.items()}}
    return manifest_digest(man), files


KING, KING_F = _entry("king")
HOUSE, HOUSE_F = _entry("house")
PRIOR, PRIOR_F = _entry("prior")
CHAL, CHAL_F = _entry("challenger")
OTHER, OTHER_F = _entry("other")
PUBLIC = frozenset({KING, HOUSE, PRIOR})


def _put(cache: PrefetchCache, digest: str, files: dict) -> None:
    def fill(d):
        for n, b in files.items():
            (Path(d) / n).write_bytes(b)
    cache.put(digest, fill)


def _cache(root: Path, *which) -> PrefetchCache:
    cache = PrefetchCache(root, budget_bytes=1 << 24)
    for dg, f in which:
        _put(cache, dg, f)
    return cache


def test_purge_keeps_public_and_leased_and_removes_every_private_entry(tmp_path):
    root = tmp_path / "lane_d_cache"
    cache = _cache(root, (KING, KING_F), (HOUSE, HOUSE_F), (PRIOR, PRIOR_F),
                   (CHAL, CHAL_F), (OTHER, OTHER_F))
    stray = root / ("e" * 64)                     # a dir the index never knew
    stray.mkdir()
    (stray / "weights.safetensors").write_bytes(b"x")
    work = tmp_path / "lane_d_bench"
    for name in (f"{CHAL}-c4096", f"{KING}-c4096", f".house-{OTHER}", "notes"):
        (work / name).mkdir(parents=True)
    with cache.lease(OTHER):                      # being scored right now
        got = cache.purge(PUBLIC, work_dir=work)
    assert got["removed"] == sorted([CHAL, "e" * 64])
    assert got["kept"] == sorted([KING, HOUSE, PRIOR, OTHER])
    assert got["work_removed"] == [f"{CHAL}-c4096"]
    assert not (root / CHAL).exists() and not stray.exists()
    assert sorted(p.name for p in work.iterdir()) == sorted(
        [f"{KING}-c4096", f".house-{OTHER}", "notes"])
    for dg in (KING, HOUSE, PRIOR, OTHER):
        assert cache.get(dg) is not None, "a kept entry still verifies"
    # the index agrees with the disk (a new instance recovers the same set)
    assert sorted(PrefetchCache(root, budget_bytes=1 << 24).entries()) == sorted(
        [KING, HOUSE, PRIOR, OTHER])
    # the lease is gone: the next purge takes OTHER too
    assert cache.purge(PUBLIC)["removed"] == [OTHER]


def test_purge_cli_prints_one_schema_line(tmp_path, capsys):
    root = tmp_path / "c"
    _cache(root, (KING, KING_F), (CHAL, CHAL_F))
    assert cache_main(["purge", "--cache-dir", str(root), "--budget-bytes", str(1 << 24),
                       "--keep", KING, "--keep", HOUSE]) == 0
    reply = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert reply["schema"] == PURGE_SCHEMA and reply["removed"] == [CHAL]
    assert reply["kept"] == [KING]
    assert cache_main(["purge", "--cache-dir", str(root), "--budget-bytes", "1",
                       "--keep", "not-a-digest"]) == 2


# ── the box side: the commands each host is sent ─────────────────────────────


def _hosts(tmp_path, *, python: str, workdir: str) -> Path:
    hosts = tmp_path / "hosts.toml"
    hosts.write_text('[[host]]\nname = "laned-eval"\nhost = "10.0.0.9"\nstage = "final"\n'
                     f'remote_python = "{python}"\nworkdir = "{workdir}"\n', encoding="utf-8")
    return hosts


def _local_bash(seen: list):
    """``run`` that executes the remote command in a local bash (the pod)."""
    def run(argv, *, input, capture_output, timeout, check):
        seen.append(argv[-1])
        return subprocess.run(["bash", "-c", argv[-1]], input=input, capture_output=True,
                              timeout=timeout, check=False)
    return run


def test_eval_host_purge_runs_the_cache_purge_under_the_eval_lock(tmp_path):
    from cascade.validator.lane_d_inputs import PURGE_TIMEOUT_S, SSHEvalHost

    root = tmp_path / "lane_d_cache"
    _cache(root, (KING, KING_F), (HOUSE, HOUSE_F), (CHAL, CHAL_F))
    seen: list[str] = []
    host = SSHEvalHost(_hosts(tmp_path, python=sys.executable, workdir=str(ROOT)),
                       cache_dir=str(root), budget_bytes=1 << 24, contexts=(4096,),
                       run=_local_bash(seen))
    got = host.purge({KING, HOUSE})
    assert got["schema"] == PURGE_SCHEMA and got["removed"] == [CHAL]
    assert sorted(p.name for p in root.iterdir() if not p.name.startswith(".")) == sorted(
        [KING, HOUSE])
    (cmd,) = seen
    words = shlex.split(cmd)
    i = words.index(sys.executable)
    pre = words[:i]
    assert pre[pre.index("timeout") + 1:pre.index("timeout") + 4] == [
        "-k", "30", str(int(PURGE_TIMEOUT_S) - 30)]
    assert pre[pre.index("flock") + 1] == f"{root}/.lane_d_eval.lock", \
        "never beside a forecast on the eval host"
    assert words[i + 1:i + 4] == ["-m", "cascade.eval.lane_d_cache", "purge"]
    keeps = [words[j + 1] for j, w in enumerate(words) if w == "--keep"]
    assert keeps == sorted([KING, HOUSE])


def test_eval_host_purge_raises_when_the_host_does_not_confirm(tmp_path):
    from cascade.validator.lane_d_inputs import SSHEvalHost

    def run(argv, **kw):          # an older release: the module prints nothing
        return SimpleNamespace(returncode=0, stdout=b"{}\n", stderr=b"")

    host = SSHEvalHost(_hosts(tmp_path, python="python", workdir="."), cache_dir="/c",
                       budget_bytes=10, contexts=(4096,), run=run)
    with pytest.raises(RuntimeError, match="lane-d-cache-purge/1"):
        host.purge({KING})


def test_bench_host_purge_clears_its_cache_and_work_copies(tmp_path):
    from cascade.validator.lane_d_bench_host import SETTINGS_KEYS, SSHBenchHost

    root = tmp_path / "lane_d_cache"
    _cache(root, (KING, KING_F), (CHAL, CHAL_F))
    work = tmp_path / "lane_d_bench"               # the sweep's default work dir
    (work / f"{CHAL}-c4096").mkdir(parents=True)
    (work / f"{KING}-c4096").mkdir(parents=True)
    seen: list[str] = []
    host = SSHBenchHost(_hosts(tmp_path, python=sys.executable, workdir=str(ROOT)),
                        cache_dir=str(root), budget_bytes=1 << 24,
                        settings={k: None for k in SETTINGS_KEYS}, run=_local_bash(seen))
    got = host.purge({KING, HOUSE})
    assert got["removed"] == [CHAL] and got["work_removed"] == [f"{CHAL}-c4096"]
    assert sorted(p.name for p in work.iterdir()) == [f"{KING}-c4096"]
    words = shlex.split(seen[0])
    assert words[words.index("--work-dir") + 1] == str(work)


# ── the settlement: start-of-settlement and finally ──────────────────────────


class _Host:
    """A rented host whose cache is a local tmp dir; ``purge`` is the host's
    end of the ssh command."""

    def __init__(self, root: Path):
        self.cache = PrefetchCache(root, budget_bytes=1 << 24)
        self.calls: list[frozenset] = []

    def purge(self, keep):
        self.calls.append(frozenset(keep))
        return self.cache.purge(keep)


def _source(eval_host, bench_host=None):
    from cascade.validator.lane_d_inputs import LaneDInputsSource

    src = LaneDInputsSource.__new__(LaneDInputsSource)
    src._eval_host, src._bench_host = eval_host, bench_host
    src._house = lambda: {"digest": HOUSE}
    src._state = lambda house: {"house": {"digest": HOUSE}, "king": {"digest": KING},
                                "prior_kings": [{"digest": PRIOR}]}
    return src


def _step(src, produce):
    from cascade.validator.lane_d_wiring import LaneDStep

    step = LaneDStep.__new__(LaneDStep)
    step._cfg_at = None
    step.cfg = SimpleNamespace(lane_d=SimpleNamespace(active=lambda b: True))
    step._inputs = src
    step._produce = produce
    step._follow_published = lambda b, cfg=None: False
    return step


def test_public_digests_are_king_house_and_prior_kings():
    assert _source(None).public_digests() == PUBLIC


@pytest.mark.parametrize("outcome", ["success", "failure"])
def test_a_settlement_leaves_no_private_challenger_on_the_pods(tmp_path, outcome):
    from cascade.validator.lane_d_wiring import LaneDWiringError

    ev, bench = _Host(tmp_path / "eval"), _Host(tmp_path / "bench")
    for dg, f in ((KING, KING_F), (HOUSE, HOUSE_F)):
        _put(ev.cache, dg, f)
    _put(ev.cache, OTHER, OTHER_F)            # a crash's leftover from an older settlement
    seen_at_produce = []

    def produce(b):
        seen_at_produce.append(sorted(ev.cache.entries()))
        _put(ev.cache, CHAL, CHAL_F)          # the settlement fetches the challenger
        _put(bench.cache, CHAL, CHAL_F)       # and the gate sweeps it on the bench host
        if outcome == "failure":
            raise LaneDWiringError("inputs_unavailable", "eval host settle failed")
        return "settled"

    step = _step(_source(ev, bench), produce)
    if outcome == "failure":
        with pytest.raises(LaneDWiringError):
            step(9800100)
    else:
        assert step(9800100) == "settled"
    assert seen_at_produce == [sorted([KING, HOUSE])], \
        "the start-of-settlement purge removed the stale private dir"
    assert sorted(ev.cache.entries()) == sorted([KING, HOUSE]), "king and house stay"
    assert bench.cache.entries() == []
    assert not (tmp_path / "eval" / CHAL).exists() and not (tmp_path / "bench" / CHAL).exists()
    assert ev.calls == [PUBLIC, PUBLIC] and bench.calls == [PUBLIC, PUBLIC]


def test_a_failing_purge_never_fails_the_settlement(tmp_path, caplog):
    class Down:
        def purge(self, keep):
            raise RuntimeError("laned-eval: lane D eval host exited 255: ssh")

    step = _step(_source(Down()), lambda b: "settled")
    with caplog.at_level("WARNING", logger="cascade.validator.lane_d_inputs"):
        assert step(9800100) == "settled"
    assert sum("lane_d_private_purge_failed" in r.getMessage() for r in caplog.records) == 2


def test_no_keep_set_purges_nothing(tmp_path):
    ev = _Host(tmp_path / "eval")
    _put(ev.cache, CHAL, CHAL_F)
    src = _source(ev)

    def unreadable():
        raise RuntimeError("house pointer unreadable")
    src._house = unreadable
    assert src.purge_private(9800100, phase="start") == {}
    assert ev.calls == [] and ev.cache.entries() == [CHAL]


def test_the_sweep_removes_its_materialised_copies(tmp_path):
    """The bench host's work copies are removed when its sweep ends (the
    lease covers the whole pass)."""
    from cascade.eval import lane_d_bench_sweep as S

    cache = _cache(tmp_path / "cache", (CHAL, CHAL_F))
    work = tmp_path / "work"
    during = []

    def sidecar(dirs, suites, settings):
        during.append([Path(d).exists() for d in dirs] + [CHAL in cache.leased()])
        return [None for _ in dirs]

    monkey_code = {"model.py": b"m", "forecast_wrapper.py": b"f"}
    orig = S.canonical_code
    S.canonical_code = lambda: monkey_code
    try:
        req = {"schema": S.REQUEST_SCHEMA, "digests": [CHAL], "suites": ["gift"],
               "contexts": {CHAL: 4096}, "grants": {CHAL: None},
               "settings": {"num_samples": 1, "max_series": 0, "batch_size": 1,
                            "workers": "1", "data_dir": None}}
        with pytest.raises(S.LaneDBenchSweepError):
            S.serve_sweep(req, cache=cache, work_dir=work, sidecar=sidecar,
                          fingerprint={})
    finally:
        S.canonical_code = orig
    assert during == [[True, True]], "the copy exists and is leased during the pass"
    assert not (work / f"{CHAL}-c4096").exists(), "removed even when the sweep fails"
    assert cache.leased() == frozenset()
