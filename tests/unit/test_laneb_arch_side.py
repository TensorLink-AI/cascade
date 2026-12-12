"""Lane B v2 side-information channel (owner 2026-12-09): calendar, text,
vision (series-as-image), graph cohorts, encoder pins, and the LEAK tests —
no target-period data reaches any encoder input. Box side, numpy only (the
pinned encoders themselves run on the pod: tests/unit/test_laneb_arch_pod_v2.py)."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from cascade.laneb_arch.config import ArchConfig, effective_pins
from cascade.laneb_arch.side import (
    CALENDAR,
    CALENDAR_DIM,
    DEFAULT_ENCODERS,
    GRAPH,
    GRAPH_DIM,
    TEXT,
    VISION,
    SideLeak,
    assign_cohorts,
    calendar_features,
    check_cohorts,
    encoder_pin_problems,
    graph_features,
    meta_text,
    series_image,
    side_request,
    step_seconds,
)

T0 = 1_796_547_600          # 2026-12-06 09:00 UTC, an hour boundary


class Poison(dict):
    """A window whose target-period fields raise on any access."""

    FORBIDDEN = ("target", "target_ts", "first_seen_ts", "min_first_seen_ts")

    def __getitem__(self, k):
        if k in self.FORBIDDEN:
            raise AssertionError(f"side code read {k!r}")
        return super().__getitem__(k)

    def get(self, k, default=None):
        if k in self.FORBIDDEN:
            raise AssertionError(f"side code read {k!r}")
        return super().get(k, default)


def _live(i, anchor=T0, freq="H", n=300, seed=0):
    rng = np.random.default_rng(seed + i)
    return Poison({"window_id": f"s{i}:{anchor}:h16", "source": f"src{i % 3}",
                   "series_id": f"s{i}~f.c0", "pool_series_id": f"s{i}", "feed": f"feed{i}",
                   "column": "pm2_5", "domain": "nature", "freq": freq,
                   "panel": {"name": "SECRET_PANEL"},
                   "history": rng.normal(size=n), "min_target_ts": anchor,
                   "target": rng.normal(size=16)})


def test_step_seconds():
    assert step_seconds("H") == 3600 and step_seconds("5min") == 300
    assert step_seconds("15min") == 900 and step_seconds("D") == 86400
    assert step_seconds("W-SUN") == 604800 and step_seconds("min") == 60
    assert step_seconds("") == 0 and step_seconds("weird") == 0 and step_seconds(None) == 0


def test_calendar_is_a_pure_grid_around_the_cut():
    c = calendar_features(T0, 3600, 48, 16)
    assert c.shape == (64, CALENDAR_DIM) and c.dtype == np.float32
    assert (c[:, -1] == 1).all()
    # hour-of-day features repeat every 24 steps, the cut row is 09:00
    assert np.allclose(c[0, :2], c[24, :2], atol=1e-5)
    hod = 9 / 24 * 2 * np.pi
    assert np.allclose(c[48, :2], [np.sin(hod), np.cos(hod)], atol=1e-5)
    assert not calendar_features(0, 3600, 4, 2).any()       # unknown origin: off
    assert not calendar_features(T0, 0, 4, 2).any()         # unknown step: off


def test_meta_text_whitelists_names_and_strips_the_public_half():
    w = _live(1)
    live = meta_text(w, public=False)
    assert "domain: nature" in live and "feed: feed1" in live and "source: src1" in live
    assert "SECRET_PANEL" not in live and "s1" not in live.replace("src1", "")
    pub = meta_text({**dict(w), "source": "GiftEval", "feed": "m4_hourly"}, public=True)
    assert pub == "domain: nature; freq: H"


def test_series_image_reads_the_history_only_and_is_bounded():
    h = np.r_[np.full(10, np.nan), np.linspace(0, 1, 500)]
    img = series_image(h)
    assert img.shape == (3, 256, 256) and np.isfinite(img).all()
    assert img.min() >= -1.0 - 1e-6 and img.max() <= 1.0 + 1e-6
    assert np.array_equal(series_image(h), img)              # deterministic
    # only the last 256 points matter
    h2 = h.copy()
    h2[:100] = 1e9
    assert np.array_equal(series_image(h2), img)


def test_cohorts_only_join_identical_cut_times():
    a = [T0, T0, T0 + 3600, T0, 0, T0 + 3600]
    s = [3600, 3600, 3600, 900, 3600, 3600]
    c = assign_cohorts(a, s)
    assert c[0] == c[1] >= 0 and c[2] == c[5] >= 0 and c[2] != c[0]
    assert c[3] == -1 and c[4] == -1                         # unique step / unknown cut
    check_cohorts(c, a, s)
    with pytest.raises(SideLeak):
        check_cohorts([0, 0], [T0, T0 + 3600], [3600, 3600])   # misaligned: refused
    with pytest.raises(SideLeak):
        check_cohorts([0, 0], [T0, 0], [3600, 3600])


def test_graph_features_refuse_misalignment_and_use_histories_only():
    rng = np.random.default_rng(0)
    base = rng.normal(size=300)
    hists = [base + rng.normal(0, 0.1, 300) for _ in range(4)] + [rng.normal(size=300)]
    anchors, steps = [T0] * 4 + [T0 + 7200], [3600] * 5
    coh = assign_cohorts(anchors, steps)
    g = graph_features(hists, coh, anchors, steps)
    assert g.shape == (5, GRAPH_DIM) and np.isfinite(g).all()
    assert np.allclose(g[4, :16], g[4, 16:32]) and np.allclose(g[4, 16:32], g[4, 32:])
    assert not np.allclose(g[0, :16], g[0, 16:32])           # neighbours mixed in
    with pytest.raises(SideLeak):
        graph_features(hists[:2], [0, 0], [T0, T0 + 3600], [3600, 3600])


def test_leak_a_member_cut_later_never_joins_an_earlier_cohort():
    """A series cut later holds points inside the earlier series' target
    period: it must never share a graph with it."""
    ws = [("live", _live(0, T0)), ("live", _live(1, T0)), ("live", _live(2, T0 + 3600))]
    side = side_request(ws, [GRAPH], effective_pins(ArchConfig()))
    c = side["cohort"]
    assert c[0] == c[1] >= 0 and c[2] == -1


def test_leak_the_side_request_never_reads_a_target():
    """Poison windows raise on any target-period field: building the full
    side request (every channel) must not touch one."""
    ws = [("live", _live(i, T0 if i < 3 else T0 + 900)) for i in range(5)]
    ws += [("public", Poison({"window_id": "p0", "history": np.ones(50), "domain": "econ",
                              "freq": "D", "source": "GiftEval", "target": np.ones(3)}))]
    pins = effective_pins(ArchConfig())
    side = side_request(ws, [CALENDAR, TEXT, VISION, GRAPH], pins)
    json.dumps(side)                                         # plain data
    assert side["anchor_ts"][-1] == 0 and side["step_s"][-1] == 0     # public: no calendar
    assert side["text"][-1] == "domain: econ; freq: D"
    assert side["anchor_ts"][0] == T0 and side["step_s"][0] == 3600


def test_leak_the_side_request_is_invariant_to_targets():
    def build(shift):
        ws = []
        for i in range(4):
            w = dict(_live(i))
            w["target"] = np.asarray(w["target"]) + shift
            w["target_ts"] = [T0 + k * 3600 + shift for k in range(16)]   # even irregular
            ws.append(("live", w))
        return side_request(ws, [CALENDAR, TEXT, GRAPH], effective_pins(ArchConfig()))

    assert build(0) == build(12345)


def test_encoder_pins_are_real_and_a_placeholder_is_refused():
    """Pinned 2026-12-10 on the lane B e2e pod: every file of both encoders
    carries a real sha256; a placeholder pin is still refused."""
    for ch in (TEXT, VISION):
        d = DEFAULT_ENCODERS[ch]
        assert encoder_pin_problems(ch, d) == []
        assert d["repo"] and d["license"] in ("Apache-2.0", "MIT") and d["dim"] > 0
        assert len(d["revision"]) == 40
    assert encoder_pin_problems(GRAPH, DEFAULT_ENCODERS[GRAPH]) == []
    bad = {**DEFAULT_ENCODERS[TEXT],
           "files": {**DEFAULT_ENCODERS[TEXT]["files"], "model.safetensors": "TODO-pin-on-pod"}}
    assert any("not pinned" in p for p in encoder_pin_problems(TEXT, bad))


def test_config_accepts_pinned_encoders_and_refuses_unknown_or_unpinned():
    assert ArchConfig().side_inputs_allowed == (CALENDAR, GRAPH)
    assert ArchConfig(side_inputs_allowed=(CALENDAR, TEXT, VISION)).side_inputs_allowed
    bad = {TEXT: {"files": {"model.safetensors": "TODO-pin-on-pod"}}}
    with pytest.raises(ValueError, match="pod-time TODO"):
        ArchConfig(side_inputs_allowed=(TEXT,), encoder_pins=bad)
    with pytest.raises(ValueError, match="unknown channels"):
        ArchConfig(side_inputs_allowed=("audio/1",))
    pins = {VISION: {"files": {"config.json": "a" * 64, "model.safetensors": "b" * 64}}}
    c = ArchConfig(side_inputs_allowed=(VISION,), encoder_pins=pins)
    assert effective_pins(c)[VISION]["repo"] == "google/siglip2-base-patch16-naflex"
    assert replace(c, encoder_device="cpu").encoder_device == "cpu"


def test_owner_encoder_picks_and_pooling_is_checked():
    """Owner 2026-12-09: Qwen3-Embedding-0.6B (text), SigLIP 2 base / naflex
    (vision), each with a read-out the pod encoder implements."""
    from cascade.laneb_arch.side import DEFAULT_ENCODERS, POOLINGS, encoder_pin_problems

    t, v = DEFAULT_ENCODERS[TEXT], DEFAULT_ENCODERS[VISION]
    assert t["repo"] == "Qwen/Qwen3-Embedding-0.6B" and t["pooling"] == "last_token"
    assert t["dim"] == 1024 and t["license"] == "Apache-2.0"
    assert v["repo"] == "google/siglip2-base-patch16-naflex" and v["pooling"] == "siglip_image"
    assert v["dim"] == 768 and "preprocessor_config.json" in v["files"]
    pinned = {**t, "files": {k: "a" * 64 for k in t["files"]}}
    assert encoder_pin_problems(TEXT, pinned) == []
    assert any("pooling" in p for p in encoder_pin_problems(TEXT, {**pinned, "pooling": "cls"}))
    assert set(POOLINGS) == {TEXT, VISION}


def test_siglip_inputs_tile_the_series_image_like_the_naflex_processor():
    """Owner contract (no torchvision / Pillow in uv.lock): the SigLIP 2
    inputs are built in numpy; a 256 x 256 image is 16 x 16 real patches in
    (rows, cols, p, p, C) order (checked against the processor on the pod)."""
    from cascade.laneb_arch.encoders import siglip_inputs
    from cascade.laneb_arch.side import IMAGE_SIZE

    img = series_image(np.sin(np.arange(600) / 9.0))
    assert IMAGE_SIZE == 256 and img.shape == (3, 256, 256)
    enc = siglip_inputs(np.stack([img, -img]))
    pv = enc["pixel_values"]
    assert pv.shape == (2, 256, 16 * 16 * 3) and pv.dtype == np.float32
    assert (enc["pixel_attention_mask"] == 1).all() and enc["spatial_shapes"].tolist() == [[16, 16]] * 2
    # patch (row 3, col 5): pixel (dy=2, dx=7), channel 1
    k = 3 * 16 + 5
    assert pv[0, k, (2 * 16 + 7) * 3 + 1] == img[1, 3 * 16 + 2, 5 * 16 + 7]
    assert np.array_equal(pv[1], -pv[0])
    with pytest.raises(ValueError):
        siglip_inputs(np.zeros((1, 3, 250, 250), np.float32))
