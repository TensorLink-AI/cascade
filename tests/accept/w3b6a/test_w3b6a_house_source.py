"""W3b6a, the house on the bench host (live bug 2026-12-01).

The house (KING_D at genesis: lane A's frozen king, BF16) is not in the
vault, so the box has no presigned grant for it; the eval host holds it only
because the owner's ``house_source build --cache-dir`` step cast it into that
host's cache. Every gate sweep on the bench host therefore failed
``checkpoint_unavailable: <house> is not cached and no grant was given`` and
held. Now the box sends, for a grantless digest the house pointer's
``.source.json`` sidecar names, ``house_sources[digest] = {"digest",
"king_pointer"}``; the bench host runs the same build (Hub fetch, D47 cast)
and admits it only when it hashes to the digest. Anything else still holds.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import pytest

from . import helpers as h

CAND, KING, HOUSE = "c" * 64, "d" * 64, "e" * 64
KING_A = "metro-v1:trained:hippius:cascade/king@sha256:" + "f" * 64


def _sidecar(pointer: Path, digest: str, king_pointer: str = KING_A) -> None:
    pointer.with_name(pointer.name + ".source.json").write_text(json.dumps(
        {"schema": "laned_house_source/1", "king_pointer": king_pointer, "digest": digest,
         "reveal_ts": 1700000000}), encoding="utf-8")


def _source_cls():
    m = h.host_mod()
    assert hasattr(m, "HouseSidecarSource"), \
        "the box reads the house's king pointer from the house pointer's sidecar"
    return m.HouseSidecarSource


def _host(tmp_path, run, **kw):
    cls = h.host_mod().SSHBenchHost
    assert "house_sources" in inspect.signature(cls).parameters, \
        "SSHBenchHost(..., house_sources=) gives the bench host a way to the house"
    host = cls(h.hosts_file(tmp_path), run=run, cache_dir="/root/lane_d_cache",
               budget_bytes=10 ** 11, settings=dict(h.SETTINGS), **kw)
    host.set_contexts({CAND: 4096, KING: 4096, HOUSE: 2048})
    return host


def _serve_kw():
    params = inspect.signature(h.sweep_mod().serve_sweep).parameters
    assert "house_build" in params, "serve_sweep builds the house from its source"


# ── the box ─────────────────────────────────────────────────────────────────


def test_request_carries_a_house_source_for_the_grantless_house(tmp_path):
    pointer = tmp_path / "house_pointer.json"
    _sidecar(pointer, HOUSE)
    run = h.Run(h.reply({d: h.rows_entry(i) for i, d in enumerate((CAND, KING, HOUSE))}))
    host = _host(tmp_path, run, grants=lambda d: h.grant(d) if d in (CAND, KING) else None,
                 house_sources=_source_cls()(pointer))
    host((CAND, KING, HOUSE), h.SUITES)
    req = run.request()
    assert req["grants"] == {CAND: h.grant(CAND), KING: h.grant(KING), HOUSE: None}
    assert req["house_sources"] == {HOUSE: {"digest": HOUSE, "king_pointer": KING_A}}, \
        "the house (no vault grant) is resolvable on the bench host"


def test_sidecar_naming_another_digest_gives_no_source(tmp_path):
    pointer = tmp_path / "house_pointer.json"
    _sidecar(pointer, "9" * 64)
    src = _source_cls()(pointer)
    assert src(HOUSE) is None
    assert _source_cls()(tmp_path / "absent.json")(HOUSE) is None


def test_no_source_keeps_the_request_unchanged_and_the_sweep_raises(tmp_path):
    """Unresolvable on the box: no house_sources key (the request is the
    pre-fix one) and a failing bench host is a hold, as today."""
    run = h.Run(h.reply({}), returncode=1)
    host = _host(tmp_path, run, house_sources=lambda d: None)
    from cascade.validator.lane_d_bench import SweepSession

    with pytest.raises(h.host_mod().LaneDBenchHostError):
        SweepSession("lane-d-bench/1", host).paired(CAND, KING, HOUSE, suites=h.SUITES)
    assert "house_sources" not in run.request()


def test_inputs_file_wires_the_house_pointer_sidecar(tmp_path):
    from tests.accept.w8b import helpers as w8b

    m = __import__("cascade.validator.lane_d_inputs", fromlist=["x"])
    pointer = tmp_path / "house_pointer.json"
    _sidecar(pointer, HOUSE)
    keys = {"intake_state_dir": str(tmp_path / "i"), "pool_pins": "/p.json",
            "house_pointer": str(pointer), "house_signer_ss58": "5x", "eval_hosts": "/e.toml",
            "eval_cache_dir": "/c", "readiness": "/r.json", "t7": "/t.json",
            "bench_hosts": str(h.hosts_file(tmp_path))}
    p = tmp_path / "inputs.toml"
    p.write_text("\n".join(f'{k} = "{v}"' for k, v in keys.items())
                 + "\neval_cache_budget_bytes = 10\n", encoding="utf-8")
    bench = m.load_inputs_services(w8b.chain_cfg(tmp_path / "v"), p)["bench_host"]
    req = bench._request([HOUSE], list(h.SUITES), {HOUSE: 2048})
    assert req.get("house_sources") == {HOUSE: {"digest": HOUSE, "king_pointer": KING_A}}, \
        "load_inputs_services hands the bench host the house pointer's sidecar"


# ── the bench host ──────────────────────────────────────────────────────────


class Build:
    """``house_build(king_pointer, dir)``: writes ``entry`` (as the D47 cast
    would) and reports ``digest`` (default: the entry's)."""

    def __init__(self, entry, digest=None, exc=None):
        self.entry, self.digest, self.exc = entry, digest, exc
        self.calls = []

    def __call__(self, king_pointer, out_dir):
        self.calls.append(king_pointer)
        if self.exc is not None:
            raise self.exc
        d = Path(out_dir) / "entry"
        d.mkdir(parents=True)
        self.entry.fill(d)
        return {"digest": self.digest or self.entry.digest, "dir": d}


def _src(e):
    return {e.digest: {"digest": e.digest, "king_pointer": KING_A}}


def test_candidate_house_and_miner_king_all_resolve(tmp_path, monkeypatch):
    _serve_kw()
    cand, king, house = h.Entry(11), h.Entry(12), h.Entry(13)
    cache = h.cache(tmp_path, cand)
    ingested = h.fake_ingest(monkeypatch, king)
    build = Build(house)
    ds = [cand.digest, king.digest, house.digest]
    req = h.request(ds, grants={cand.digest: None, king.digest: h.grant(king.digest),
                                house.digest: None})
    req["house_sources"] = _src(house)
    sidecar = h.Sidecar({e.digest: h.report_for(i) for i, e in enumerate((cand, king, house))})
    got = h.sweep_mod().serve_sweep(req, cache=cache, work_dir=tmp_path / "work",
                                    sidecar=sidecar, fingerprint=dict(h.FINGERPRINT),
                                    house_build=build)
    assert build.calls == [KING_A] and len(ingested) == 1
    assert {house.digest, king.digest, cand.digest} <= set(cache.entries())
    assert all(got["rows"][d]["gift"]["status"] == "ok" for d in ds)
    # a second sweep hits the cache: no rebuild
    h.sweep_mod().serve_sweep(req, cache=cache, work_dir=tmp_path / "work", sidecar=sidecar,
                              fingerprint=dict(h.FINGERPRINT), house_build=build)
    assert build.calls == [KING_A]


@pytest.mark.parametrize("fault", ["wrong_digest", "build_raises"])
def test_unusable_house_build_fails_the_sweep(tmp_path, fault):
    _serve_kw()
    house = h.Entry(14)
    cache = h.cache(tmp_path)
    build = (Build(house, digest="0" * 64) if fault == "wrong_digest"
             else Build(house, exc=OSError("hub down")))
    req = h.request([house.digest])
    req["house_sources"] = _src(house)
    sidecar = h.Sidecar({house.digest: h.report_for(1)})
    m = h.sweep_mod()
    with pytest.raises(m.LaneDBenchSweepError) as ei:
        m.serve_sweep(req, cache=cache, work_dir=tmp_path / "work", sidecar=sidecar,
                      fingerprint=dict(h.FINGERPRINT), house_build=build)
    assert ei.value.code == "checkpoint_unavailable"
    assert sidecar.calls == [] and house.digest not in cache.entries()


def test_no_grant_and_no_house_source_still_fails(tmp_path):
    _serve_kw()
    house = h.Entry(15)
    build = Build(house)
    m = h.sweep_mod()
    with pytest.raises(m.LaneDBenchSweepError) as ei:
        m.serve_sweep(h.request([house.digest]), cache=h.cache(tmp_path),
                      work_dir=tmp_path / "work", sidecar=h.Sidecar(),
                      fingerprint=dict(h.FINGERPRINT), house_build=build)
    assert ei.value.code == "checkpoint_unavailable" and build.calls == []


@pytest.mark.parametrize("bad", [[], {"x" * 64: {"digest": "x" * 64, "king_pointer": KING_A}},
                                 {"SELF": {"digest": "0" * 64, "king_pointer": KING_A}},
                                 {"SELF": {"digest": "SELF", "king_pointer": ""}}])
def test_malformed_house_sources_are_refused(tmp_path, bad):
    _serve_kw()
    e = h.Entry(16)
    req = h.request([e.digest])
    req["house_sources"] = (json.loads(json.dumps(bad).replace("SELF", e.digest))
                            if isinstance(bad, dict) else bad)
    with pytest.raises(ValueError):
        h.sweep_mod().serve_sweep(req, cache=h.cache(tmp_path, e), work_dir=tmp_path / "w",
                                  sidecar=h.Sidecar(), fingerprint=dict(h.FINGERPRINT))


def test_default_build_is_the_eval_hosts_house_build(tmp_path, monkeypatch):
    m = h.sweep_mod()
    assert hasattr(m, "build_house"), "the bench host's house build"
    import cascade.lane_d.house_source as hs
    import cascade.shared.hippius as hip

    fetched, built = [], []
    monkeypatch.setattr(hip, "fetch_from_hub", lambda ref, dest: fetched.append((ref, dest)))

    def fake_build(king_dir, entry_dir):
        built.append((Path(king_dir), Path(entry_dir)))
        return {"digest": HOUSE, "manifest": {}, "cast": {}}

    monkeypatch.setattr(hs, "build_house_entry", fake_build)
    out = m.build_house(KING_A, tmp_path / "b")
    assert fetched == [(hs.king_ref(KING_A), tmp_path / "b" / "king")]
    assert built == [(tmp_path / "b" / "king", tmp_path / "b" / "entry")]
    assert out["digest"] == HOUSE and out["dir"] == tmp_path / "b" / "entry"
