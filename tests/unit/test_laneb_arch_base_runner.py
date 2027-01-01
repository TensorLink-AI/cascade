"""Lane B v2 base model in its own pinned runtime (owner 2026-12-10, option
A): the pod stages the pinned files (sha256-checked), launches the image by
digest with no network and read-only inputs, and accepts only a finite
flat (sum C_i * h_i, 9) base_q (every window at its own h, a (C, L) window's
channels as C univariate rows); anything else is infra (ours, retried). Torch-free:
the container is faked here (the real image runs on the pod)."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest

from cascade.laneb_arch import pod_job
from cascade.laneb_arch.pod_job import BaseModelError, base_docker_argv, compute_base

H = 8
RUNTIME = "ghcr.io/x/laneb-base@sha256:" + "c" * 64


def _cache(tmp_path: Path) -> tuple[Path, dict]:
    src = tmp_path / "cache" / "amazon__chronos-3-tiny"
    src.mkdir(parents=True)
    files = {}
    for name, body in (("config.json", b"{}"), ("model.safetensors", b"weights")):
        (src / name).write_bytes(body)
        files[name] = hashlib.sha256(body).hexdigest()
    return tmp_path / "cache", {"repo": "amazon/chronos-3-tiny", "files": files,
                                "runtime": RUNTIME, "params": {"context": 512}}


class FakeDocker:
    """Plays `docker pull` / `docker run`: the reply npz on stdout."""

    def __init__(self, q=None, rc=0, pull_rc=0, write=True):
        self.q, self.rc, self.pull_rc, self.write, self.calls = q, rc, pull_rc, write, []

    def __call__(self, argv, **kw):
        self.calls.append(argv)

        class R:
            returncode, stdout, stderr = 0, b"", b""
        r = R()
        if argv[1] == "pull":
            r.returncode = self.pull_rc
            return r
        mounts = dict(reversed(a.split(":", 2)[:2]) for a, p in zip(argv[1:], argv[:-1],
                                                                    strict=True) if p == "-v")
        inp = Path(mounts["/job/in"])
        spec = json.loads((inp / "spec.json").read_text())
        self.spec = spec
        self.runner = (Path(mounts["/job/bin"]) / "base_runner.py").read_text()
        assert sorted(p.name for p in (inp / "model").iterdir()) == ["config.json",
                                                                       "model.safetensors"]
        if self.write:
            q = self.q if self.q is not None else np.ones((sum(spec["prediction_lengths"]), 9),
                                                          np.float32)
            buf = io.BytesIO()
            np.savez(buf, base_q=q, meta=np.array('{"torch": "2.7.1"}'))
            r.stdout = buf.getvalue()
        r.returncode = self.rc
        return r


def _hists(n=5):
    return [np.arange(40, dtype=np.float64) + i for i in range(n)]


def test_the_base_model_runs_in_its_pinned_image_without_network(tmp_path):
    cache, base = _cache(tmp_path)
    fake = FakeDocker()
    q = compute_base(tmp_path / "w", base, _hists(), H, run=fake, cache=cache, docker="docker",
                     stage=str(tmp_path))
    assert q.shape == (5 * H, 9) and np.isfinite(q).all()
    assert fake.spec["prediction_lengths"] == [H] * 5
    pull, run = fake.calls
    assert pull == ["docker", "pull", "-q", RUNTIME]
    assert run[run.index("--network") + 1] == "none" and "--read-only" in run
    assert RUNTIME in run and run[-2:] == ["/job/bin/base_runner.py", "/job/in"]
    vols = [run[i + 1] for i, a in enumerate(run) if a == "-v"]
    assert any(v.endswith(":/job/in:ro") for v in vols)
    assert any(v.endswith(":/job/bin:ro") for v in vols)
    assert all(v.endswith(":ro") for v in vols)              # no writable host path
    assert json.loads((tmp_path / "w" / "base" / "meta.json").read_text()) == {"torch": "2.7.1"}
    assert fake.spec["params"] == {"context": 512} and len(fake.spec["quantile_levels"]) == 9
    # the runner is the release's own file, standalone (imports nothing from cascade)
    assert "import cascade" not in fake.runner and "from cascade" not in fake.runner
    # staged outside the job dir (FUSE /root on Lium) and removed afterwards
    assert all(not v.startswith(str(tmp_path / "w")) for v in vols)
    assert not list(tmp_path.glob("laneb-base-*"))


def test_a_file_off_its_pin_is_refused_before_any_container(tmp_path):
    cache, base = _cache(tmp_path)
    (cache / "amazon__chronos-3-tiny" / "model.safetensors").write_bytes(b"swapped")
    fake = FakeDocker()
    with pytest.raises(BaseModelError, match="pinned sha256"):
        compute_base(tmp_path / "w", base, _hists(), H, run=fake, cache=cache,
                     stage=str(tmp_path))
    assert fake.calls == []


@pytest.mark.parametrize("fake,match", [
    (FakeDocker(pull_rc=1), "pull"),
    (FakeDocker(rc=137), "exit 137"),
    (FakeDocker(write=False), "no readable reply"),
    (FakeDocker(q=np.ones((5 * H, 5), np.float32)), "shape"),
    (FakeDocker(q=np.ones((5, H, 9), np.float32)), "shape"),
    (FakeDocker(q=np.full((5 * H, 9), np.nan, np.float32)), "non-finite"),
])
def test_every_base_failure_is_ours(tmp_path, fake, match):
    cache, base = _cache(tmp_path)
    with pytest.raises(BaseModelError, match=match):
        compute_base(tmp_path / "w", base, _hists(), H, run=fake, cache=cache,
                     stage=str(tmp_path))


def test_a_base_failure_is_infra_in_the_reply_never_a_verdict(tmp_path, monkeypatch):
    req, out = tmp_path / "req", tmp_path / "out"
    req.mkdir()
    np.savez(req / "histories.npz", h0=np.ones(40), h1=np.ones(40))
    (req / "request.json").write_text(json.dumps(
        {"schema": pod_job.REQUEST_SCHEMA, "job_key": "k1", "n": 2, "order": [[0, 1]],
         "horizons": [H, H], "host_mem_cap_mb": 1024, "pyramid_sha256": "e" * 64, "base_moe": {},
         "contexts": [512], "param_cap": 1, "base": {"repo": "r", "files": {},
                                                    "runtime": RUNTIME}}))

    def boom(*a, **k):
        raise BaseModelError("base model: exit 1: CUDA error")
    monkeypatch.setattr(pod_job, "compute_base", boom)
    reply = pod_job.run_job(req, out, code_root=tmp_path)
    assert reply["infra"].startswith("base model") and "entry" not in reply
    assert not (out / "forecasts.npz").exists()


def test_argv_without_gpu():
    argv = base_docker_argv(RUNTIME, Path("/b"), Path("/i"), docker="podman", gpu=False)
    assert argv[0] == "podman" and "--gpus" not in argv


def test_series_are_rescaled_into_float32_range_before_the_base_model():
    """2026-12-10 e2e: a ~1.3e21 series overflowed Chronos-3's float32
    statistics and NaN'd its whole batch; each series is divided by its own
    max |value| and the forecast multiplied back."""
    from cascade.laneb_arch.base_runner import scaled

    big = np.array([1.3e21, 1.2e21, np.nan, 1.25e21])
    z, s = scaled(big)
    assert s == 1.3e21 and z.dtype == np.float32 and np.nanmax(np.abs(z)) == 1.0
    assert np.isnan(z[2])
    assert scaled(np.zeros(4))[1] == 1.0 and scaled(np.full(3, np.nan))[1] == 1.0
    assert np.allclose(scaled(np.array([2.0, -4.0]))[0], [0.5, -1.0])


def test_ragged_multichannel_windows_reach_the_base_model_as_univariate_rows(tmp_path):
    """Owner 2026-12-11: every window at its own h; Chronos is univariate, so
    a (C, L) window's kept channels are forecast as C independent rows, and
    the flat reply is the windows' pack layout."""
    from cascade.laneb_arch.pod_job import base_rows
    from cascade.laneb_arch.stats import unpack, window_shapes

    hists = [np.arange(40.0), np.stack([np.arange(40.0), np.arange(40.0) * 2]),
             np.arange(50.0)]
    hz = [32, 64, 480]
    rows, row_h = base_rows(hists, hz)
    assert [r.ndim for r in rows] == [1, 1, 1, 1] and row_h == [32, 64, 64, 480]
    assert np.array_equal(rows[2], hists[1][1])
    cache, base = _cache(tmp_path)
    rq = np.concatenate([np.full((h, 9), float(k), np.float32) for k, h in enumerate(row_h)])
    fake = FakeDocker(q=rq)
    q = compute_base(tmp_path / "w", base, hists, hz, run=fake, cache=cache,
                     stage=str(tmp_path))
    assert fake.spec["n"] == 4 and fake.spec["prediction_lengths"] == row_h
    ws = unpack(q, window_shapes([{"history": h, "h": z} for h, z in zip(hists, hz, strict=True)]))
    assert ws[0].shape == (32, 9) and ws[1].shape == (2, 64, 9) and ws[2].shape == (480, 9)
    assert (ws[1][0] == 1).all() and (ws[1][1] == 2).all() and (ws[2] == 3).all()


def test_base_runner_groups_rows_by_prediction_length():
    from cascade.laneb_arch.base_runner import h_groups, row_offsets

    assert h_groups([64, 32, 64, 32, 480], 1) == [[1], [3], [0], [2], [4]]
    assert h_groups([64, 32, 64, 32, 480], 8) == [[1, 3], [0, 2], [4]]
    assert row_offsets([32, 64, 64]).tolist() == [0, 32, 96, 160]


def test_split_batch_maps_recipe_rows_back_to_windows():
    from cascade.laneb_arch.pod_job import split_batch

    hists = [np.zeros(10), np.zeros((3, 10)), np.zeros(10)]
    out = np.arange(5 * 4 * 9, dtype=np.float64).reshape(5, 4, 9)
    got = split_batch(out, hists, 4)
    assert [g.shape for g in got] == [(4, 9), (3, 4, 9), (4, 9)]
    assert np.array_equal(got[1], out[1:4]) and np.array_equal(got[2], out[4])
    assert split_batch(out[:4], hists, 4) is None and split_batch(out, hists, 5) is None


class _FakeSession:
    """Plays a sandbox session (no torch): a forecast is the recipe's rows,
    1 per univariate window and C per (C, L) one, at the batch's h."""

    calls: list = []

    def __init__(self, spec):
        self.spec, self.walls, self.peak_mb, self.audit_max_rel = spec, [], 10, None
        self.report = {"unique_params": 1} if spec["which"] != "verify" else {
            "consistency": 0.0, "graph_state_elements": 1, "ablate": {}}

    def forecast(self, hists, horizon, *, timeout=None, side=None, record_wall=True):
        _FakeSession.calls.append((self.spec["which"], len(hists), int(horizon)))
        if record_wall:
            self.walls.append(0.01)
        rows = []
        for h in hists:
            a = np.atleast_2d(np.asarray(h, dtype=np.float64))
            rows += [np.full((int(horizon), 9), float(np.nanmean(r))) for r in a]
        return np.stack(rows)

    def export(self, hists, horizon, side=None):
        _FakeSession.calls.append(("export", len(hists), int(horizon)))
        return b"{}", {}

    def close(self):
        return 0


def test_pod_job_runs_ragged_multichannel_batches_and_packs_the_forecasts(tmp_path, monkeypatch):
    """The pod's request /3: every batch one h, (C, L) windows split back
    from the recipe's rows, forecasts.npz flat in the pack layout, the
    export / verifier on the univariate smoke windows at smoke_horizon."""
    from cascade.laneb_arch import sandbox
    from cascade.laneb_arch.stats import unpack, window_shapes

    hists = [np.arange(40.0), np.stack([np.arange(40.0), 5 + np.arange(40.0)]),
             np.arange(40.0) + 1, np.arange(40.0) + 2, np.stack([np.ones(40)] * 3)]
    hz = [32, 64, 32, 480, 64]
    req, out = tmp_path / "req", tmp_path / "out"
    (req / "entry").mkdir(parents=True)
    (req / "entry" / "weights.safetensors").write_bytes(b"w")
    np.savez(req / "histories.npz", **{f"h{i}": h for i, h in enumerate(hists)})
    (req / "request.json").write_text(json.dumps(
        {"schema": pod_job.REQUEST_SCHEMA, "job_key": "k1", "n": 5, "horizons": hz,
         "order": [[0, 2], [1, 4], [3]], "smoke": [0, 2], "smoke_horizon": 32,
         "audit": [1, 3], "audit_tol": 1e-3, "host_mem_cap_mb": 1024,
         "pyramid_sha256": "e" * 64, "base_moe": {}, "contexts": [512], "param_cap": 1,
         "ref": {"context": 512}, "king": None, "entry": {"context": 512, "side_inputs": []},
         "k_arch": 2.0, "batch_slack": 2.0, "min_batch_timeout": 60, "gpu_mem_cap_mb": 1,
         "verify": {"consistency_tol": 1e-3, "ablate_all_min": 0.1, "ablate_layer_min": 0.01,
                    "ablate_seed": 1}, "base": None}))
    _FakeSession.calls = []
    monkeypatch.setattr(sandbox, "launch", lambda work, **kw: _FakeSession(kw["spec"]))
    reply = pod_job.run_job(req, out, code_root=tmp_path)
    assert reply["entry"]["ok"] is True and "infra" not in reply, reply
    shapes = window_shapes([{"history": h, "h": z} for h, z in zip(hists, hz, strict=True)])
    with np.load(out / "forecasts.npz") as z:
        bar, ent = unpack(z["bar_q"], shapes), unpack(z["entry_q"], shapes)
    assert bar is not None and ent is not None
    assert ent[1].shape == (2, 64, 9) and (ent[1][1] == np.mean(5 + np.arange(40.0))).all()
    assert ent[3].shape == (480, 9) and ent[4].shape == (3, 64, 9)
    batches = [(n, h) for w, n, h in _FakeSession.calls if w == "entry"]
    assert batches[:3] == [(2, 32), (2, 64), (1, 480)]       # one h per batch
    assert batches[3:] == [(1, 64), (1, 480)]                # the singleton audit re-runs
    assert ("export", 2, 32) in _FakeSession.calls
    with np.load(out / "verify_in" / "smoke.npz") as z:
        assert z["entry_q"].shape == (2, 32, 9)
