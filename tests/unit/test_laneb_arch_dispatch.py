"""Lane B v2 Track A dispatcher (box side, torch-free): the eval-host window
round trip, the shadow-ledger merge, the Lium judge provider, and one
boundary planned and run end to end against fakes."""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cascade.laneb_arch import dispatch as D
from cascade.laneb_arch import host_windows as H
from cascade.laneb_arch.config import ALLOWED_SKUS, ArchConfig, ConsensusTerms, Timing
from cascade.laneb_arch.jobs import Ledger, job_key
from cascade.laneb_arch.pod import PodInfraError
from cascade.laneb_arch.service import live_draw
from cascade.shared.lane_b import LaneBState

KD = "d" * 64


def _cands(n=300, sources=12):
    rng = np.random.default_rng(0)
    out = []
    for i in range(n):
        h = rng.normal(size=(2, 64)) if i % 7 == 0 else rng.normal(size=64)
        out.append({"window_id": f"w{i:04d}", "source": f"s{i % sources}",
                    "series_id": f"ser{i}", "pool_series_id": f"p{i // 2}",
                    "history": h, "target": rng.normal(size=h.shape[:-1] + (8,)),
                    "h": 8, "min_target_ts": 100 + i, "channels": None,
                    "seasonal_period": np.int64(24)})
    return out


TM = Timing(1.0, 24.0, 0.10, "test")
CFG = SimpleNamespace(live_windows=60)


def _draw(cands):
    return live_draw(cands, CFG, settlement=900, block_hash="0xab", entry_digest="e" * 64,
                     king_digest=KD, timing=TM)


def test_split_join_round_trip():
    arrays: dict = {}
    rec = _cands(8)[0]
    back = H.join_record(json.loads(json.dumps(H.split_record(rec, "t", arrays))), arrays)
    assert set(back) == set(rec)
    assert np.array_equal(back["history"], rec["history"])
    assert back["seasonal_period"] == 24 and isinstance(back["seasonal_period"], int)


def test_stub_list_redraws_exactly_the_host_draw():
    """The box re-draws (run_job) from stubs + the drawn records: the same
    windows in the same order as the host's draw over the full list."""
    cands = _cands()
    drawn = _draw(cands)
    arrays: dict = {}
    reply = {"jobs": {"k": {"stubs": [H.stub(c) for c in cands],
                            "drawn": [H.split_record(w, f"j.{i}", arrays)
                                      for i, w in enumerate(drawn)]}}}
    reply = json.loads(json.dumps(reply))
    merged = D.job_windows(reply, arrays, "k")
    again = _draw(merged)
    assert [w["window_id"] for w in again] == [w["window_id"] for w in drawn]
    assert all("history" in w for w in again)
    assert sum("history" in w for w in merged) == len(drawn)
    assert D.job_windows(reply, arrays, "absent") == []


def test_cut_jobs_uses_eligibility_and_lane_b_draw(monkeypatch):
    from cascade.laneb_arch import windows as W

    cands = _cands()
    monkeypatch.setattr(W, "eligible_live", lambda pool, **kw: cands)
    arrays: dict = {}
    out = H.cut_jobs({}, {}, {}, [{"key": "k", "settlement": 900, "entry_digest": "e" * 64,
                                   "king_digest": KD, "t_entry": 1, "t_king": 2,
                                   "forward_margin_hours": 1.0, "per_source_cap": 0.10}],
                     lane_d_cfg=None, live_windows=60, block_hash="0xab", arrays=arrays)
    assert [r["window_id"] for r in out["k"]["drawn"]] == [w["window_id"] for w in _draw(cands)]
    assert len(out["k"]["stubs"]) == len(cands)


def test_annotate_public_keys_series_by_source():
    ws = [{"window_id": "a", "source": "gift", "series_id": "x1", "history": np.zeros(4)}]
    draws = [{"source": "gift", "windows": [{"window_id": "a", "h": 48, "band": "short"}]}]
    (w,) = H.annotate_public(ws, draws)
    assert w["h"] == 48 and w["band"] == "short" and w["pool_series_id"] == "gift:x1"


def test_latest_pin(tmp_path):
    p = tmp_path / "pins.json"
    p.write_text(json.dumps({"pins": [{"snapshot": "pool_d-1", "from_block": 10, "sha256": "a"},
                                      {"snapshot": "pool_d-2", "from_block": 20, "sha256": "b"},
                                      {"snapshot": "pool_d-3", "from_block": 30, "sha256": "c"}]}))
    assert D.latest_pin(p, 25)["snapshot"] == "pool_d-2"
    with pytest.raises(D.DispatchError):
        D.latest_pin(p, 5)


# ── Lium judge provider ─────────────────────────────────────────────────────


class FakeLium:
    def __init__(self, offers, ready=True):
        self.offers, self.ready = offers, ready
        self.launched, self.terminated = [], []

    def list_offers(self, skus, gpus=1):
        self.asked = list(skus)
        return [(s, e) for s, e in self.offers if s in skus]

    def launch(self, spec):
        self.launched.append(spec)
        return [f"{spec.name_prefix}-0"]

    def wait_ready(self, pod, timeout):
        return self.ready

    def get_ip(self, pod):
        return SimpleNamespace(ip="1.2.3.4", ssh_port=2222)

    def terminate(self, pod):
        self.terminated.append(pod)


class FakeClock:
    """``sleep`` advances ``now``: the rent's bounded offer wait runs instantly."""

    def __init__(self):
        self.t, self.slept = 0.0, []

    def now(self):
        return self.t

    def sleep(self, s):
        self.slept.append(s)
        self.t += s


def _nowait(clock=None):
    c = clock or FakeClock()
    return {"sleep": c.sleep, "clock": c.now}


def _dcfg(tmp_path, **kw):
    key = tmp_path / "id.pub"
    key.write_text("ssh-ed25519 AAAA test")
    return D.DispatchConfig(eval_hosts=tmp_path / "h.toml", eval_host_name="", eval_cache_dir="/c",
                            eval_pool_root="/p", pool_pins=tmp_path / "pins.json",
                            public_indexes={}, work_dir=tmp_path / "work",
                            intake_state_dir=tmp_path / "intake", ssh_pubkey_path=key, **kw)


def test_provider_picks_a_fitting_offer_on_the_ladder(tmp_path):
    lium = FakeLium([("RTX4090", {"id": "a", "vram_gb": 24, "price_per_hour": 0.3}),
                     ("A6000", {"id": "b", "vram_gb": 48, "price_per_hour": 0.5}),
                     ("A100", {"id": "c", "vram_gb": 80, "price_per_hour": 9.0})])
    prov = D.LiumJudgeProvider(_dcfg(tmp_path), provider=lium, balance=lambda: 50.0)
    pod = prov.rent(sku="L40S", image="repo:tag@sha256:" + "a" * 64, label="laneb-arch-x")
    assert lium.asked[0] == "L40S" and "RTX4090" not in lium.asked
    assert lium.launched[0].sku == "A6000" and lium.launched[0].ttl_seconds > 0
    assert (pod.host, pod.port) == ("1.2.3.4", 2222)
    assert pod.sku == "A6000"                      # the handshake expects the rented type
    assert D.PodHandle.from_record(pod.record()).sku == "A6000"


def test_provider_skips_a_host_below_the_handshake_ram_floor(tmp_path):
    """2026-12-13 dry run: a 31 GB A6000 host was rented and then refused by
    the handshake (host_memory). Such offers are never rented."""
    lium = FakeLium([("A6000", {"id": "small", "vram_gb": 45, "ram_gb": 31, "price_per_hour": 0.4}),
                     ("A6000", {"id": "big", "vram_gb": 48, "ram_gb": 64, "price_per_hour": 0.6})])
    prov = D.LiumJudgeProvider(_dcfg(tmp_path), provider=lium, balance=lambda: 50.0)
    prov.rent(sku="L40S", image="i", label="x")
    assert "small" in lium.launched[0].exclude_ids
    only_small = FakeLium([("A6000", {"id": "small", "vram_gb": 45, "ram_gb": 31,
                                      "price_per_hour": 0.4})])
    with pytest.raises(PodInfraError, match="offer"):
        D.LiumJudgeProvider(_dcfg(tmp_path), provider=only_small, balance=lambda: 50.0,
                            **_nowait()).rent(sku="L40S", image="i", label="x")
    assert not only_small.launched


def test_provider_scales_the_ram_floor_by_the_lium_pod_cgroup(tmp_path):
    """2026-12-22 dry run: a 34 GB-listed A100 gave the pod a 26 GiB cgroup,
    under the 32,192 MB handshake floor; every cheap A100 was refused."""
    floor = 24_000 + 8192
    assert floor / D.LIUM_POD_RAM_FRACTION / 1024 > 34       # the dry run's host is out
    lium = FakeLium([("A100", {"id": "a34", "vram_gb": 80, "ram_gb": 34, "price_per_hour": 0.8}),
                     ("A100", {"id": "a64", "vram_gb": 80, "ram_gb": 64, "price_per_hour": 1.2})])
    prov = D.LiumJudgeProvider(_dcfg(tmp_path), provider=lium, balance=lambda: 50.0)
    pod = prov.rent(sku="L40S", image="i", label="x")
    assert lium.launched[0].exclude_ids == ("a34",) and pod.sku == "A100"


def test_provider_launches_exactly_the_chosen_offer(tmp_path):
    lium = FakeLium([("A6000", {"id": "c1", "vram_gb": 48, "ram_gb": 64, "price_per_hour": 0.4}),
                     ("A6000", {"id": "c2", "vram_gb": 48, "ram_gb": 64, "price_per_hour": 0.5}),
                     ("A6000", {"id": "c3", "vram_gb": 48, "ram_gb": 64, "price_per_hour": 0.6})])
    D.LiumJudgeProvider(_dcfg(tmp_path), provider=lium, balance=lambda: 50.0).rent(
        sku="L40S", image="i", label="x")
    assert set(lium.launched[0].exclude_ids) == {"c2", "c3"}


def test_a_failed_executor_is_not_rented_again(tmp_path):
    """2026-12-22 dry run: a retry re-picked the cheap host the handshake had
    just refused. A never-ready pod or a mark_bad pod's executor is skipped."""
    lium = FakeLium([("A6000", {"id": "e1", "vram_gb": 48, "ram_gb": 64, "price_per_hour": 0.4}),
                     ("A6000", {"id": "e2", "vram_gb": 48, "ram_gb": 64, "price_per_hour": 0.5}),
                     ("A6000", {"id": "e3", "vram_gb": 48, "ram_gb": 64, "price_per_hour": 0.6})],
                    ready=False)
    prov = D.LiumJudgeProvider(_dcfg(tmp_path), provider=lium, balance=lambda: 50.0,
                               **_nowait())
    with pytest.raises(PodInfraError):
        prov.rent(sku="L40S", image="i", label="x")
    lium.ready = True
    pod = prov.rent(sku="L40S", image="i", label="y")
    assert "e1" in lium.launched[1].exclude_ids and "e2" not in lium.launched[1].exclude_ids
    prov.mark_bad(pod.pod_id)                                # e.g. refused at the handshake
    prov.rent(sku="L40S", image="i", label="z")
    assert set(lium.launched[2].exclude_ids) == {"e1", "e2"}
    prov.mark_bad("unknown-pod")                             # a re-attached pod: no-op
    prov.mark_bad("z-0")
    with pytest.raises(PodInfraError, match="excluded"):
        prov.rent(sku="L40S", image="i", label="w")


def test_provider_refuses_low_balance_and_no_fit(tmp_path):
    lium = FakeLium([("A6000", {"id": "b", "vram_gb": 48, "price_per_hour": 0.5})])
    with pytest.raises(PodInfraError, match="balance"):
        D.LiumJudgeProvider(_dcfg(tmp_path), provider=lium, balance=lambda: 1.0).rent(
            sku="L40S", image="i", label="x")
    assert not lium.launched
    with pytest.raises(PodInfraError, match="offer"):
        D.LiumJudgeProvider(_dcfg(tmp_path), provider=FakeLium([]), balance=lambda: 50.0,
                            **_nowait()).rent(sku="L40S", image="i", label="x")


def test_provider_terminates_a_pod_that_never_readies(tmp_path):
    lium = FakeLium([("L40S", {"id": "a", "vram_gb": 48, "price_per_hour": 0.9})], ready=False)
    with pytest.raises(PodInfraError):
        D.LiumJudgeProvider(_dcfg(tmp_path), provider=lium, balance=lambda: 50.0).rent(
            sku="L40S", image="i", label="x")
    assert lium.terminated == ["x-0"]


def test_the_ladder_covers_every_fitting_non_blackwell_type(tmp_path):
    """2026-12-23: L40/L40S had no 1-GPU rows and most A6000/A100 hosts sit
    under the RAM floor (~1 rentable host). RTX 6000 Ada, A40 and H100 fit;
    Lium's "RTX6000" listing also carries the Blackwell RTX PRO 6000."""
    assert {"RTX6000", "A40", "H100"} <= set(D.SKU_LADDER) <= set(ALLOWED_SKUS)
    assert not any("blackwell" in s.lower() or s.startswith(("B", "RTX50")) for s in D.SKU_LADDER)
    lium = FakeLium([("RTX6000", {"id": "pro", "vram_gb": 84, "ram_gb": 63, "price_per_hour": 0.3}),
                     ("RTX6000", {"id": "bw", "vram_gb": 48, "ram_gb": 63, "price_per_hour": 0.31,
                                  "gpu_type": "RTX PRO 6000 Blackwell"}),
                     ("RTX6000", {"id": "ada", "vram_gb": 48, "ram_gb": 125, "price_per_hour": 0.6}),
                     ("H100", {"id": "h", "vram_gb": 80, "ram_gb": 200, "price_per_hour": 1.9})])
    pod = D.LiumJudgeProvider(_dcfg(tmp_path), provider=lium, balance=lambda: 50.0).rent(
        sku="L40S", image="i", label="x")
    assert pod.sku == "RTX6000" and set(lium.launched[0].exclude_ids) == {"pro", "bw"}
    assert "H100" in lium.asked and "A40" in lium.asked


def test_rentals_go_cheapest_per_hour_across_types(tmp_path):
    """The provider orders types by ladder when no leg wall is known; the
    judge pod takes the cheapest fitting $/h whatever its type."""
    lium = FakeLium([("L40", {"id": "l", "vram_gb": 45, "ram_gb": 71, "price_per_hour": 0.9}),
                     ("RTX6000", {"id": "r", "vram_gb": 48, "ram_gb": 125, "price_per_hour": 0.6}),
                     ("A100", {"id": "a", "vram_gb": 80, "ram_gb": 47, "price_per_hour": 0.55})])
    pod = D.LiumJudgeProvider(_dcfg(tmp_path), provider=lium, balance=lambda: 50.0).rent(
        sku="L40S", image="i", label="x")
    assert pod.sku == "A100" and lium.launched[0].exclude_ids == ()


def test_no_fitting_offer_waits_and_re_lists_before_failing(tmp_path):
    """2026-12-23 dry run: one listing came back empty for every type and the
    attempt was burned at once; capacity returns within minutes."""
    clock = FakeClock()
    offer = ("A6000", {"id": "late", "vram_gb": 48, "ram_gb": 64, "price_per_hour": 0.5})

    class Late(FakeLium):
        calls = 0

        def list_offers(self, skus, gpus=1):
            Late.calls += 1
            if Late.calls == 2:
                raise RuntimeError("lium ls timed out")          # a failed listing = empty
            return super().list_offers(skus, gpus) if Late.calls >= 4 else []

    lium = Late([offer])
    pod = D.LiumJudgeProvider(_dcfg(tmp_path), provider=lium, balance=lambda: 50.0,
                              **_nowait(clock)).rent(sku="L40S", image="i", label="x")
    assert pod.sku == "A6000" and clock.slept == [D.OFFER_POLL_S] * 3
    clock2 = FakeClock()
    with pytest.raises(PodInfraError, match="after"):
        D.LiumJudgeProvider(_dcfg(tmp_path), provider=FakeLium([]), balance=lambda: 50.0,
                            **_nowait(clock2)).rent(sku="L40S", image="i", label="x")
    assert sum(clock2.slept) >= D.OFFER_WAIT_S and len(clock2.slept) <= D.OFFER_WAIT_S / D.OFFER_POLL_S + 1


def test_a_launch_that_loses_its_executor_takes_the_next_offer(tmp_path):
    """2026-12-23 dry run: "only 0 x 1xA100 available after exclusions" — the
    chosen executor went between the listing and the launch; the attempt
    was burned while three other A100s fitted."""
    from cascade.provision.core import ProvisionError

    class Racy(FakeLium):
        def launch(self, spec):
            self.launched.append(spec)
            if len(self.launched) == 1:
                raise ProvisionError("lium: only 0 × 1xA100 available after exclusions, need 1")
            return [f"{spec.name_prefix}-0"]

    lium = Racy([("A100", {"id": "a1", "vram_gb": 80, "ram_gb": 47, "price_per_hour": 0.5}),
                 ("A100", {"id": "a2", "vram_gb": 80, "ram_gb": 49, "price_per_hour": 0.6}),
                 ("A100", {"id": "a3", "vram_gb": 80, "ram_gb": 20, "price_per_hour": 0.4})])
    prov = D.LiumJudgeProvider(_dcfg(tmp_path), provider=lium, balance=lambda: 50.0)
    pod = prov.rent(sku="L40S", image="i", label="x")
    assert set(lium.launched[0].exclude_ids) == {"a2", "a3"}     # a3 (unfit) excluded too
    assert set(lium.launched[1].exclude_ids) == {"a1", "a3"} and pod.sku == "A100"

    class Gone(FakeLium):
        def launch(self, spec):
            self.launched.append(spec)
            raise ProvisionError("lium: only 0 × 1xA100 available after exclusions, need 1")

    gone = Gone([("A100", {"id": "g", "vram_gb": 80, "ram_gb": 47, "price_per_hour": 0.5})])
    with pytest.raises(PodInfraError, match="lost at launch"):
        D.LiumJudgeProvider(_dcfg(tmp_path), provider=gone, balance=lambda: 50.0).rent(
            sku="L40S", image="i", label="x")


def test_parallel_rents_claim_distinct_executors(tmp_path):
    """2026-12-23: a boundary's jobs rent at the same time. All three list the
    same offers before any launches; each launches a DIFFERENT executor (the
    cheapest one no sibling claimed), and a terminated pod frees its claim."""
    offers = [("A100", {"id": i, "vram_gb": 80, "ram_gb": 64, "price_per_hour": p})
              for i, p in (("x1", 0.5), ("x2", 0.6), ("x3", 0.7), ("x4", 0.8))]
    listed = threading.Barrier(3, timeout=10)

    class Together(FakeLium):
        def list_offers(self, skus, gpus=1):
            got = super().list_offers(skus, gpus)
            listed.wait()                      # every sibling has listed before any launch
            return got

        def launch(self, spec):
            self.launched.append(spec)
            return [f"{spec.name_prefix}-0"]

    lium = Together(offers)
    prov = D.LiumJudgeProvider(_dcfg(tmp_path), provider=lium, balance=lambda: 50.0)
    pods, errs = {}, []

    def go(i):
        try:
            pods[i] = prov.rent(sku="L40S", image="i", label=f"job{i}")
        except Exception as e:  # noqa: BLE001
            errs.append(e)

    ts = [threading.Thread(target=go, args=(i,)) for i in range(3)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(20)
    assert not errs and len(pods) == 3
    ids = {"x1", "x2", "x3", "x4"}
    wanted = [(ids - set(sp.exclude_ids)).pop() for sp in lium.launched]
    assert sorted(wanted) == ["x1", "x2", "x3"] and len(lium.launched) == 3
    assert prov.claimed() == {"x1", "x2", "x3"}
    for pod in pods.values():
        prov.terminate(pod.pod_id)
    assert prov.claimed() == set()


def test_a_claimed_executor_is_never_rented_twice(tmp_path):
    """One fitting executor and two jobs: the second waits (re-lists) rather
    than launching the executor its sibling holds; once the sibling's pod is
    terminated the executor is rentable again."""
    lium = FakeLium([("L40S", {"id": "only", "vram_gb": 48, "ram_gb": 64,
                               "price_per_hour": 0.4})])
    clock = FakeClock()
    prov = D.LiumJudgeProvider(_dcfg(tmp_path), provider=lium, balance=lambda: 50.0,
                               **_nowait(clock))
    first = prov.rent(sku="L40S", image="i", label="a")
    with pytest.raises(PodInfraError, match="1 claimed by sibling jobs"):
        prov.rent(sku="L40S", image="i", label="b")
    assert len(lium.launched) == 1 and clock.slept           # waited, never launched
    prov.terminate(first.pod_id)
    assert prov.rent(sku="L40S", image="i", label="c").pod_id == "c-0"
    assert len(lium.launched) == 2


def test_a_lost_launch_and_a_never_ready_pod_release_their_claims(tmp_path):
    from cascade.provision.core import ProvisionError

    class Lost(FakeLium):
        def launch(self, spec):
            self.launched.append(spec)
            raise ProvisionError("gone")

    o = [("A100", {"id": "g", "vram_gb": 80, "ram_gb": 64, "price_per_hour": 0.5})]
    prov = D.LiumJudgeProvider(_dcfg(tmp_path), provider=Lost(o), balance=lambda: 50.0)
    with pytest.raises(PodInfraError, match="lost at launch"):
        prov.rent(sku="L40S", image="i", label="x")
    assert prov.claimed() == set()
    prov = D.LiumJudgeProvider(_dcfg(tmp_path), provider=FakeLium(o, ready=False),
                               balance=lambda: 50.0, **_nowait())
    with pytest.raises(PodInfraError, match="never became ready"):
        prov.rent(sku="L40S", image="i", label="x")
    assert prov.claimed() == set() and prov._bad == {"g"}      # bad keeps it out instead


# ── the shared ledger ───────────────────────────────────────────────────────


class FakeValidator:
    def __init__(self, tmp_path):
        self.state = LaneBState()
        self.persisted = 0
        self.cfg = SimpleNamespace(validator=SimpleNamespace(
            state_db_path=str(tmp_path / "validator_state.db")))

    def _lane_b(self):
        return self.state

    def _persist_lane_b(self):
        json.loads(self.state.to_json())
        self.persisted += 1


def _job(st, key, status):
    Ledger(st).ensure(key, hotkey="hk", uid=1, reveal_ts=1, king_kind="lane_d")
    st.arch_jobs[key].update(status=status)


def test_merge_never_overwrites_a_folded_job(tmp_path):
    v = FakeValidator(tmp_path)
    acc = D.LaneBStateAccess(v)
    key = job_key(900, "e" * 64, KD)
    _job(v.state, key, "folded")
    shadow = json.loads(json.dumps(v.state.arch_jobs[key]))
    shadow.update(status="judged", pod={"pod_id": "p", "terminated": True})
    acc.merge_job(key, shadow)
    assert v.state.arch_jobs[key]["status"] == "folded"
    assert v.state.arch_jobs[key]["pod"]["terminated"] is True
    k2 = job_key(900, "f" * 64, KD)
    _job(v.state, k2, "running")
    acc.merge_job(k2, {**v.state.arch_jobs[k2], "status": "judged"})
    assert v.state.arch_jobs[k2]["status"] == "judged"
    assert isinstance(acc.lock, type(threading.RLock()))


# ── one boundary, end to end against fakes ──────────────────────────────────


TERMS = ConsensusTerms(gain_margin=0.03, alpha=0.05, tau_domain=0.01, tau_public=0.01,
                       min_target_windows=20, min_target_clusters=4, bootstrap_B=100)


class FakeHost:
    """The eval host: ``stubs_only`` plan requests answered with stubs only
    (``old=True``: a host one release behind, which ignores the key)."""

    def __init__(self, cands, *, old=False):
        self.cands, self.requests, self.old = cands, [], old

    def windows(self, req):
        self.requests.append(req)
        arrays: dict = {}
        jobs = {}
        stubs_only = req.get("stubs_only") is True and not self.old
        for j in req["jobs"]:
            tm = Timing(j["forward_margin_hours"], 0.0, j["per_source_cap"], "h")
            drawn = live_draw(self.cands, SimpleNamespace(live_windows=req["live_windows"]),
                              settlement=j["settlement"], block_hash=req["block_hash"],
                              entry_digest=j["entry_digest"], king_digest=j["king_digest"],
                              timing=tm)
            jobs[j["key"]] = {"stubs": [H.stub(c) for c in self.cands],
                              "drawn": [] if stubs_only else
                              [H.split_record(w, f"{j['key']}.{i}", arrays)
                               for i, w in enumerate(drawn)]}
        reply = {"ok": True, "pool_sha256": req["pool_sha256"], "jobs": jobs, "public": []}
        if stubs_only:
            reply["stubs_only"] = True
        return json.loads(json.dumps(reply)), arrays


def _dispatcher(tmp_path, entries, *, run_job):
    v = FakeValidator(tmp_path)
    rt = SimpleNamespace(cfg=ArchConfig(live_windows=60, max_attempts=2),
                         state_dir=tmp_path)
    d = D.Dispatcher(v, rt, _dcfg(tmp_path), chain_factory=lambda: None,
                     provider=SimpleNamespace(), host=FakeHost(_cands()), run_job=run_job)
    bar = SimpleNamespace(lane_d_digest=KD, lane_d_reveal_ts=0, arch_reveal_ts=0,
                          lane_d_dir=tmp_path, arch_dir=None)
    p = D.Prepared(boundary=900, boundary_ts=10 ** 9, block_hash="0xab",
                   pin={"snapshot": "pool_d-1", "sha256": "f" * 64}, lane_d_cfg=None,
                   entries=entries, bar=bar, terms=TERMS, timing=TM, lane_d_params=1,
                   param_cap=2, extra={"kind": "lane_d", "bar_digest": KD, "max_channels": 4})
    d.prepare = lambda boundary, chain: p
    d.host_request = lambda p_, jobs: {"pool_sha256": p_.pin["sha256"], "block_hash": "0xab",
                                       "live_windows": 60, "jobs": jobs, "public": {"x": 1},
                                       "stubs_only": True}
    d.job_context = lambda p_, state, live, public, entry_dir: SimpleNamespace(
        state=state, live=live, public=public, persist=None)
    return v, d


def _entry(tmp_path, ch, reveal=1):
    from cascade.laneb_arch.service import ArchEntry

    return ArchEntry(hotkey="hk" + ch, coldkey="ck" + ch, uid=7, reveal_ts=reveal,
                     entry_dir=tmp_path / ch, entry_digest=ch * 64)


def test_run_boundary_plans_runs_and_merges(tmp_path):
    seen = []

    def run_job(ctx, key):
        led = Ledger(ctx.state)
        assert led.start(key, max_attempts=2)
        ctx.persist()
        # the box re-draw matches the planned pins (what service.run_job checks)
        live = live_draw(ctx.live, SimpleNamespace(live_windows=60), settlement=900,
                         block_hash="0xab", entry_digest=key.split(":")[1],
                         king_digest=KD, timing=TM)
        from cascade.laneb_arch.windows import window_ids_sha256

        assert window_ids_sha256(live) == led.get(key)["pins"]["window_ids_sha256"]
        led.judged(key, {"verdict": "x"})
        seen.append(key)
        return "judged"

    v, d = _dispatcher(tmp_path, [_entry(tmp_path, "a"), _entry(tmp_path, "b")],
                       run_job=run_job)
    assert d.run_boundary(900) == ["judged", "judged"]
    assert {v.state.arch_jobs[k]["status"] for k in seen} == {"judged"}
    assert v.persisted >= 3


def test_a_boundarys_jobs_run_in_parallel(tmp_path):
    """2026-12-23 @9785700: three jobs ran one after another; only the first
    finished before the fold. Now every job of the boundary runs at once
    (each would block forever on the barrier if run sequentially)."""
    together = threading.Barrier(3, timeout=10)
    threads = set()

    def run_job(ctx, key):
        led = Ledger(ctx.state)
        assert led.start(key, max_attempts=2)
        ctx.persist()
        threads.add(threading.current_thread().name)
        together.wait()
        led.judged(key, {"verdict": key})
        return "judged"

    v, d = _dispatcher(tmp_path, [_entry(tmp_path, c) for c in "abc"], run_job=run_job)
    assert d.run_boundary(900) == ["judged"] * 3
    assert len(threads) == 3
    assert sorted(j["status"] for j in v.state.arch_jobs.values()) == ["judged"] * 3
    assert all(j["row"] == {"verdict": k} for k, j in v.state.arch_jobs.items())
    json.loads(v.state.to_json())                                # state stays serialisable


def test_parallel_width_is_capped_by_max_parallel_pods(tmp_path):
    lock, active, peak = threading.Lock(), [0], [0]

    def run_job(ctx, key):
        led = Ledger(ctx.state)
        led.start(key, max_attempts=2)
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        import time

        time.sleep(0.2)
        with lock:
            active[0] -= 1
        led.judged(key, {"verdict": "x"})
        return "judged"

    v, d = _dispatcher(tmp_path, [_entry(tmp_path, c) for c in "abc"], run_job=run_job)
    d.rt = SimpleNamespace(cfg=ArchConfig(live_windows=60, max_attempts=2,
                                          max_parallel_pods=2), state_dir=tmp_path)
    assert d.run_boundary(900) == ["judged"] * 3
    assert peak[0] == 2


def test_a_job_that_raises_never_strands_its_siblings_pods(tmp_path):
    """One job crashes with its pod recorded alive (in the ledger, or only in
    its shadow); its siblings still finish and terminate their own pods, the
    sweep terminates the stranded ones, and only then does the boundary
    raise (retried as before)."""
    killed = []
    started = threading.Barrier(3, timeout=10)

    def run_job(ctx, key):
        led = Ledger(ctx.state)
        led.start(key, max_attempts=2)
        ent = key.split(":")[1][0]
        led.stage(key, "rent", pod_id=f"pod-{ent}", host="h", port=22)
        if ent != "c":
            ctx.persist()                      # "c" crashes before its pod is merged
        started.wait()
        if ent in "ac":
            raise RuntimeError("box-side bug")
        killed.append(f"pod-{ent}")            # run_job's own finally
        led.get(key)["pod"]["terminated"] = True
        led.judged(key, {"verdict": "x"})
        ctx.persist()
        return "judged"

    v, d = _dispatcher(tmp_path, [_entry(tmp_path, c) for c in "abc"], run_job=run_job)
    d.provider = SimpleNamespace(terminate=killed.append)
    with pytest.raises(D.DispatchError, match="raised"):
        d.run_boundary(900)
    assert sorted(killed) == ["pod-a", "pod-b", "pod-c"]
    by = {k.split(":")[1][0]: j for k, j in v.state.arch_jobs.items()}
    assert by["b"]["status"] == "judged" and by["b"]["pod"]["terminated"] is True
    assert by["a"]["pod"]["terminated"] is True              # swept, recorded


def test_the_release_bundle_is_built_once_per_boundary(tmp_path, monkeypatch):
    from cascade.laneb_arch import pod as P

    built = []
    monkeypatch.setattr(P, "release_bundle", lambda root: built.append(root) or (b"b", "h"))
    def run_job(ctx, key):
        Ledger(ctx.state).start(key, max_attempts=2)
        return "failed"

    v, d = _dispatcher(tmp_path, [_entry(tmp_path, "a")], run_job=run_job)
    get = d._bundle_once(tmp_path)
    ts = [threading.Thread(target=get) for _ in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(5)
    assert get() == (b"b", "h") and len(built) == 1          # one copy for every job
    d.run_boundary(900)
    assert d._bundle_cache == {}                             # dropped with the boundary
    assert get() == (b"b", "h") and len(built) == 2


def test_entries_inside_their_eval_delay_rent_nothing(tmp_path):
    calls = []
    v, d = _dispatcher(tmp_path, [_entry(tmp_path, "a", reveal=10 ** 9)],
                       run_job=lambda ctx, key: calls.append(key))
    assert d.run_boundary(900) == []
    assert not calls and not d.host.requests


def test_infra_failures_retry_then_abandon(tmp_path):
    def run_job(ctx, key):
        led = Ledger(ctx.state)
        if not led.start(key, max_attempts=2):
            return led.get(key)["status"]
        return led.fail(key, "infra: rent", max_attempts=2)

    v, d = _dispatcher(tmp_path, [_entry(tmp_path, "a")], run_job=run_job)
    assert d.run_boundary(900) == ["abandoned"]
    (job,) = v.state.arch_jobs.values()
    assert job["status"] == "abandoned" and job["attempts"] == 2


def test_stale_jobs_are_abandoned_and_unblock_the_hotkey(tmp_path):
    v, d = _dispatcher(tmp_path, [], run_job=None)
    k = job_key(450, "a" * 64, KD)
    _job(v.state, k, "failed")
    assert Ledger(v.state).open_for(hotkey="hk") == 1
    assert d.abandon_stale(900) == [k]
    assert v.state.arch_jobs[k]["status"] == "abandoned"
    assert Ledger(v.state).open_for(hotkey="hk") == 0


def test_submit_runs_each_boundary_once(tmp_path):
    v, d = _dispatcher(tmp_path, [], run_job=None)
    ran = []
    d.run_boundary = lambda b: ran.append(b)
    assert d.submit(900)
    d._thread.join(5)
    assert not d.submit(900) and ran == [900]
    assert d.last_done() == 900


def test_reconcile_terminates_leftover_pods(tmp_path):
    v, d = _dispatcher(tmp_path, [], run_job=None)
    k = job_key(900, "a" * 64, KD)
    _job(v.state, k, "running")
    v.state.arch_jobs[k]["pod"] = {"pod_id": "pod-1", "host": "h", "port": 22}
    killed = []
    d.provider = SimpleNamespace(terminate=killed.append)
    assert d.reconcile() == 1
    assert killed == ["pod-1"]
    assert v.state.arch_jobs[k]["status"] == "failed"
    assert v.state.arch_jobs[k]["pod"]["terminated"] is True


# ── vault fetches ───────────────────────────────────────────────────────────


def test_fetch_entry_streams_and_rehashes(tmp_path):
    from cascade.lane_d.storage import FilesystemStorage
    from cascade.laneb_arch.artifact import canonical
    from cascade.laneb_arch.intake import IntakeError, entry_prefix, fetch_entry

    st = FilesystemStorage(tmp_path / "vault")
    hk = "5" + "F" * 47
    body = b"\x00" * 5000
    m = {"files": {"weights.safetensors": {"sha256": hashlib.sha256(body).hexdigest(),
                                           "bytes": len(body)}}}
    digest = hashlib.sha256(canonical(m)).hexdigest()
    pre = entry_prefix(hk, digest)
    st.put(pre + "entry.json", canonical(m))
    st.put(pre + "weights.safetensors", body)
    out = fetch_entry(st, hk, digest, tmp_path / "cache" / digest)
    assert (out / "weights.safetensors").read_bytes() == body
    st.put(pre + "weights.safetensors", body + b"x")
    with pytest.raises(IntakeError):
        fetch_entry(st, hk, digest, tmp_path / "cache2" / digest)


def test_fetch_lane_d_checkpoint_checks_manifest_and_files(tmp_path):
    from cascade.lane_d.intake import canonical_manifest, manifest_digest
    from cascade.lane_d.service import entry_prefix
    from cascade.lane_d.storage import FilesystemStorage

    st = FilesystemStorage(tmp_path / "vault")
    files = {"config.json": b"{}", "weights.safetensors": b"w" * 100}
    m = {"files": {k: {"sha256": hashlib.sha256(b).hexdigest(), "size": len(b)}
                   for k, b in files.items()}}
    digest = manifest_digest(m)
    pre = entry_prefix("lane-d", "hk", digest)
    for k, b in files.items():
        st.put(pre + k, b)
    st.put(pre + "manifest.json", canonical_manifest(m))
    out = D.fetch_lane_d_checkpoint(st, vault_prefix="lane-d", hotkey="hk", digest=digest,
                                    dest=tmp_path / "ref" / digest)
    assert (out / "weights.safetensors").read_bytes() == files["weights.safetensors"]
    assert (out / ".complete").is_file()
    st.put(pre + "weights.safetensors", b"tampered")
    with pytest.raises(D.DispatchError):
        D.fetch_lane_d_checkpoint(st, vault_prefix="lane-d", hotkey="hk", digest=digest,
                                  dest=tmp_path / "ref2" / digest)


# ── intake service sync ─────────────────────────────────────────────────────


def test_intake_sync_once_closes_judged_entries(tmp_path):
    from cascade.laneb_arch.intake_main import sync_once

    state = tmp_path / "lb.json"
    state.write_text(json.dumps({"arch_jobs": {"k": {"status": "folded", "entry_digest": "a",
                                                     "row": {}}},
                                 "wins": {"arch": {"domain": "arch", "rebased_pointer": "c"}},
                                 "history": [{"domain": "arch", "rebased_pointer": "b"},
                                             {"domain": "other", "rebased_pointer": "x"}]}))
    got = []

    def sync(jobs, crowned=()):
        got.append((jobs, list(crowned)))
        return ["a" * 12]

    intake = SimpleNamespace(refresh=lambda: 1, sync_from_ledger=sync)
    assert sync_once(intake, state) == ["a" * 12]
    assert got[0][0]["k"]["status"] == "folded"
    assert sorted(got[0][1]) == ["b", "c"]            # every arch king, current + past
    bad = SimpleNamespace(refresh=lambda: 1 / 0, sync_from_ledger=lambda j: 1 / 0)
    assert sync_once(bad, state) == []


def test_load_dispatch_config(tmp_path):
    p = tmp_path / "in.toml"
    p.write_text('eval_hosts = "/h.toml"\neval_cache_dir = "/c"\neval_pool_root = "/p"\n'
                 'pool_pins = "/pins.json"\npublic_indexes = { a = "/ia" }\n'
                 'eval_timeout_seconds = 1200\n')
    c = D.load_dispatch_config(p, state_dir=tmp_path)
    assert c.public_indexes == {"a": "/ia"} and c.host_timeout_s == 1200.0
    assert c.work_dir == tmp_path / "laneb_arch_work"
    (tmp_path / "bad.toml").write_text('eval_hosts = "/h"\n')
    with pytest.raises(D.DispatchError):
        D.load_dispatch_config(tmp_path / "bad.toml", state_dir=tmp_path)


def test_dispatcher_never_imports_torch():
    src = Path(D.__file__).read_text()
    assert "pyramid_model as" not in src and "import torch" not in src


def test_run_boundary_hands_the_aug_parents_to_every_job(tmp_path):
    """Owner 2026-12-27: the eval host's ``aug_public`` (the suites the
    settlement did not draw) reaches every job's context; a host without it
    hands none."""
    seen = {}

    class AugHost(FakeHost):
        def windows(self, req):
            reply, arrays = super().windows(req)
            aug = [{"window_id": f"time:x#{i}:100:h8", "source": "time",
                    "series_id": f"x#{i}", "pool_series_id": f"time:x#{i}",
                    "history": np.arange(200.0) + i, "target": np.arange(8.0)}
                   for i in range(3)]
            reply["aug_public"] = [H.split_record(w, f"a.{i}", arrays)
                                   for i, w in enumerate(aug)]
            reply["aug_revisions"] = {"time": "c" * 40}
            return reply, arrays

    def run_job(ctx, key):
        led = Ledger(ctx.state)
        assert led.start(key, max_attempts=2)
        seen[key] = ctx.aug_public
        led.judged(key, {"verdict": "x"})
        return "judged"

    for host, want in ((AugHost(_cands()), 3), (FakeHost(_cands()), 0)):
        seen.clear()
        (tmp_path / str(want)).mkdir()
        v, d = _dispatcher(tmp_path / str(want), [_entry(tmp_path, "a"), _entry(tmp_path, "b")],
                           run_job=run_job)
        d.host = host
        d.job_context = lambda p_, state, live, public, entry_dir: SimpleNamespace(
            state=state, live=live, public=public, persist=None,
            aug_public=tuple(p_.extra.get("aug_public") or ()))
        assert d.run_boundary(900) == ["judged", "judged"]
        assert len(seen) == 2 and all(len(a) == want for a in seen.values())
        for a in seen.values():
            assert all(np.shape(w["history"]) == (200,) and w["source"] == "time" for w in a)


# ── per-job window fetch (2026-12-28, box memory) ───────────────────────────


def test_cut_jobs_stubs_only_writes_no_array(monkeypatch):
    from cascade.laneb_arch import windows as W

    cands = _cands()
    monkeypatch.setattr(W, "eligible_live", lambda pool, **kw: cands)
    job = {"key": "k", "settlement": 900, "entry_digest": "e" * 64, "king_digest": KD,
           "t_entry": 1, "t_king": 2, "forward_margin_hours": 1.0, "per_source_cap": 0.10}
    arrays: dict = {}
    out = H.cut_jobs({}, {}, {}, [job], lane_d_cfg=None, live_windows=60, block_hash="0xab",
                     arrays=arrays, stubs_only=True)
    assert arrays == {} and out["k"]["drawn"] == [] and out["k"]["drawn_n"] == len(_draw(cands))
    assert out["k"]["stubs"] == [H.stub(c) for c in cands]
    full = H.cut_jobs({}, {}, {}, [job], lane_d_cfg=None, live_windows=60, block_hash="0xab",
                      arrays=arrays)
    assert full["k"]["stubs"] == out["k"]["stubs"] and len(full["k"]["drawn"]) == 60


def test_job_fetch_request_narrows_the_plan_request_to_one_job():
    req = {"schema": H.REQUEST_SCHEMA, "snapshot": "pool_d-1", "pool_sha256": "f" * 64,
           "block_hash": "0xab", "live_windows": 60, "stubs_only": True,
           "live_rules": {"schema": "laneb-live-rules/1"}, "public": {"suites": ["gift"]},
           "jobs": [{"key": "a", "t_entry": 1}, {"key": "b", "t_entry": 2}]}
    one = D.job_fetch_request(req, "b")
    assert one["jobs"] == [{"key": "b", "t_entry": 2}] and one["public"] is None
    assert "stubs_only" not in one and one["live_rules"] == req["live_rules"]
    assert {k: v for k, v in one.items() if k not in ("jobs", "public")} == \
        {k: v for k, v in req.items() if k not in ("jobs", "public", "stubs_only")}
    with pytest.raises(D.DispatchError, match="not in this boundary"):
        D.job_fetch_request(req, "zz")


@pytest.mark.parametrize("old", [False, True])
def test_planning_holds_stubs_and_each_job_fetches_its_own_windows(tmp_path, caplog, old):
    """The plan request asks for stubs only; every job sees stubs in
    ``ctx.live`` and fetches its OWN drawn windows (one host request per job,
    that job only, no public half). A host one release behind (``old``)
    sends every drawn window anyway: they are dropped, and the jobs still
    fetch their own."""
    import logging

    from cascade.laneb_arch.windows import window_ids_sha256

    got = {}

    def run_job(ctx, key):
        led = Ledger(ctx.state)
        assert led.start(key, max_attempts=2)
        assert ctx.live and all("history" not in w for w in ctx.live)
        full = ctx.fetch_live()
        live = live_draw(full, SimpleNamespace(live_windows=60), settlement=900,
                         block_hash="0xab", entry_digest=key.split(":")[1], king_digest=KD,
                         timing=TM)
        assert all("history" in w and "target" in w for w in live)
        assert window_ids_sha256(live) == led.get(key)["pins"]["window_ids_sha256"]
        got[key] = len(live)
        led.judged(key, {"verdict": "x"})
        return "judged"

    v, d = _dispatcher(tmp_path, [_entry(tmp_path, c) for c in "abc"], run_job=run_job)
    d.host = FakeHost(_cands(), old=old)
    with caplog.at_level(logging.INFO, logger="cascade.laneb_arch"):
        assert d.run_boundary(900) == ["judged"] * 3
    assert sorted(got.values()) == [60] * 3
    plan, *fetches = d.host.requests
    assert plan["stubs_only"] is True and len(plan["jobs"]) == 3
    assert sorted(f["jobs"][0]["key"] for f in fetches) == sorted(got)
    assert all(len(f["jobs"]) == 1 and f["public"] is None and "stubs_only" not in f
               for f in fetches)
    assert any("host_sent_drawn" in r.getMessage() for r in caplog.records) is old


def test_a_fetch_from_another_snapshot_or_without_the_job_is_refused(tmp_path):
    v, d = _dispatcher(tmp_path, [_entry(tmp_path, "a")], run_job=None)
    p = d.prepare(900, None)
    req = {"pool_sha256": "f" * 64, "block_hash": "0xab", "live_windows": 60,
           "jobs": [{"key": "k", "settlement": 900, "entry_digest": "a" * 64,
                     "king_digest": KD, "forward_margin_hours": 1.0, "per_source_cap": 0.1}]}

    class Other(FakeHost):
        def windows(self, r):
            reply, arrays = super().windows(r)
            return {**reply, **self.patch}, arrays

    d.host = Other(_cands())
    d.host.patch = {"pool_sha256": "0" * 64}
    with pytest.raises(D.DispatchError, match="another pool snapshot"):
        d.fetch_job_windows(p, req, "k")
    d.host.patch = {"jobs": {}}
    with pytest.raises(D.DispatchError, match="no job"):
        d.fetch_job_windows(p, req, "k")
    d.host.patch = {}
    with pytest.raises(D.DispatchError, match="live rules"):
        d.fetch_job_windows(p, {**req, "live_rules": {"schema": "laneb-live-rules/1"}}, "k")
    ws = d.fetch_job_windows(p, req, "k")
    assert sum("history" in w for w in ws) == 60 and len(ws) == len(_cands())
