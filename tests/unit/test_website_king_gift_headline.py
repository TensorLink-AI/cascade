"""The king's GIFT-Eval headline once lane A has closed (live 2026-12-02).

Lane A closed with a frozen king: every settlement since publishes a rejected
receipt (no post-round king) and an empty bench report, so the king's last
signed GIFT-Eval report fell out of the dashboards' newest-N bench scan and
the stakeholder page showed "benchmark pending" for a king that HAS signed
numbers. Both pages now also load the newest rounds that name a post-round
king, however old. Redesign 2026-12-18: the scoreboard's current king is
Cascade II, the lane D king (status/lane_d.json king.bench, validator full
bench, display only); its "still to go" gap is measured on GIFT-Eval MASE
against Timestral-209M and is "—" while that bench has no GIFT-Eval pair. The
closed lane A's final king stays in the ranking as Cascade I.

Renders need ``node`` (CI) and reuse the fixture bucket and harness of
``test_website_render.py``. Fixture JSON only, no network. Torch-free.
"""

from __future__ import annotations

import json

import pytest

from .test_website_render import NODE, WEB, _bucket, _html, _render

needs_node = pytest.mark.skipif(NODE is None, reason="node not installed")

HK_D = "5LaneDKing" + "k" * 38
DIGEST_D = "036b2fdc" + "e" * 52 + "f7ea"
# more than either page's newest-N scan (stakeholders 60, index 120)
N_REJECTED = 130


def _ref(metric: str) -> float:
    ref = json.loads((WEB / "data" / "gift-eval-reference.json").read_text())
    return next(m for m in ref["models"] if m["model"] == "Timestral-209M")["cascade"][metric]


def _lane_d(bench: dict | None) -> dict:
    king = {"digest": DIGEST_D, "hotkey": HK_D, "house": False, "since_boundary": 9_624_600,
            "tenure_blocks": 6300}
    if bench is not None:
        king["bench"] = {"schema": "lane-d-king-bench/1", "bench_method": "observed_mask/3",
                         "as_of": "2026-12-01T23:27:46Z", "complete": True, **bench}
    return {"schema": "lane_d_status/1", "lane": "open", "block": 9_631_000, "era": 2675,
            "boundary": 9_630_000, "king": king, "house": {"digest": "h" * 64, "reveal_ts": 1},
            "prior_kings": [], "queue": [], "board": None, "sentinel": None}


def _closed_lane_a(*, lane_a_bench: bool = True, lane_d: dict | None = None) -> tuple[dict, str]:
    """The king's settlement (signed report, SIX) followed by N_REJECTED
    rejected settlements that name no king and publish empty bench reports."""
    from cascade.shared.receipt import summarize_receipt

    from .receipt_fixture import make_rejected_receipt

    fx = _bucket(v2_from=0, block=9_631_000, lane_b=False)
    rows = fx["receipts/index.json"]["rounds"]
    crown = rows[0]
    rid = str(crown["round_id"])
    if not lane_a_bench:
        del fx[f"benchmarks/round-{rid}.json"]
    rej = summarize_receipt(make_rejected_receipt(reason="no_king_challenger_pair"))
    for i in range(1, N_REJECTED + 1):
        r_id = str(5_000_000 + i)
        rows.append({**rej, "round_id": r_id, "epoch_start_block": int(crown["epoch_start_block"]) + 900 * i,
                     "published_at": crown["published_at"], "receipt_key": f"receipts/round-{r_id}.json"})
        fx[f"bench_v/round-{r_id}.json"] = {"round_id": r_id, "created_block": 1, "entries": []}
    if lane_d is not None:
        fx["status/lane_d.json"] = lane_d
    return fx, rid


def _stake(fx: dict, tmp_path, metric: str = "mase") -> dict:
    calls = ["renderAll()"] + ([f"pickMetric({json.dumps(metric)})"] if metric != "mase" else [])
    st = _render("stakeholders.html", fx, "dashboard.casdesub.net", calls, tmp_path)
    return {k: _html(st, k) for k in ("ranking", "t-togo", "t-togo-q", "c1-text", "c2-text", "progress-text", "chart-rows")} | {
        "download": st["c2-download"]}


@needs_node
def test_stakeholders_finds_the_frozen_lane_a_king_in_an_older_report(tmp_path):
    fx, rid = _closed_lane_a()
    st = _stake(fx, tmp_path)
    # Cascade I (the closed competition's final king) keeps its signed numbers
    assert "Cascade I" in st["ranking"] and "0.690" in st["ranking"]
    gap = (0.69 / _ref("mase") - 1) * 100
    assert f"finished {abs(gap):.1f}% " in st["c1-text"]
    assert "synthetic data" in st["chart-rows"]


@needs_node
def test_index_finds_the_frozen_lane_a_king_in_an_older_report(tmp_path):
    fx, rid = _closed_lane_a()
    ix = _render("index.html", fx, "dashboard.casdesub.net", [
        f"if(!benchRounds().some(function(r){{ return String(r.round_id)==={json.dumps(rid)}; }}))"
        " throw Error('the king round is not scanned')",
        "setPage('train')"], tmp_path)
    panel = _html(ix, "best-model")
    assert "0.4700" in panel and "0.6900" in panel and "benchmark pending" not in panel


LIVE_D = {"gifteval_crps": 0.5198, "gifteval_mase": 0.7486, "boom_crps": 0.3814, "boom_mase": 0.6457,
          "time_crps": 0.5519, "time_mase": 0.7067, "fev_crps": 0.6081, "fev_mase": 0.7539}
HUB_D = "https://hub.hippius.com/cascade/laned-king-c4096-" + HK_D[:8].lower()


@needs_node
def test_lane_d_king_is_cascade_ii_with_its_model_link(tmp_path):
    fx, _rid = _closed_lane_a(lane_d=_lane_d(LIVE_D))
    st = _stake(fx, tmp_path)
    assert "Cascade II" in st["ranking"] and "0.749" in st["ranking"]
    # the final synthetic data king stays in the ranking as Cascade I
    assert "Cascade I<" in st["ranking"] and "0.690" in st["ranking"]
    assert st["download"]["hidden"] is False
    for html in st.values():
        assert "undefined" not in str(html) and "NaN" not in str(html)


@pytest.mark.parametrize("metric,d_bench", [
    ("mase", {"gifteval_crps": 0.5198, "gifteval_mase": 0.7486}),   # synthetic data lower: model training still current
    ("mase", {"gifteval_crps": 0.5198, "gifteval_mase": 0.60}),
    ("crps", {"gifteval_crps": 0.40, "gifteval_mase": 0.80}),
    ("crps", {"gifteval_crps": 0.50, "gifteval_mase": 0.60}),
])
@needs_node
def test_still_to_go_measures_the_lane_d_king(tmp_path, metric, d_bench):
    fx, _rid = _closed_lane_a(lane_d=_lane_d(d_bench))
    st = _stake(fx, tmp_path, metric)
    # the tile reads the best-single-guess measure whatever the toggle shows
    gap = (d_bench["gifteval_mase"] / _ref("mase") - 1) * 100
    word = "less" if gap >= 0 else "more"
    # the value is the share of the gap left; the explanation carries the distance
    assert f"{abs(gap):.1f}% {word} accurate than" in st["t-togo-q"]
    assert st["t-togo"].endswith("%")
    assert f"{abs(gap):.1f}% {word} accurate than Timestral-209M" in st["c2-text"]
    # the ranking follows the toggle
    assert f"{d_bench[f'gifteval_{metric}']:.3f}" in st["ranking"]


@needs_node
def test_dash_only_when_the_lane_d_king_has_no_gift_pair(tmp_path):
    # synthetic data has no signed report but the model training king has numbers
    fx, _rid = _closed_lane_a(lane_a_bench=False, lane_d=_lane_d(LIVE_D))
    st = _stake(fx, tmp_path)
    gap = (LIVE_D["gifteval_mase"] / _ref("mase") - 1) * 100
    assert f"{abs(gap):.1f}% less accurate than" in st["t-togo-q"] and st["c1-text"] == "\u2014"
    # the model training king's bench has no GIFT pair: "—", never the
    # synthetic data king's numbers in its place, nothing invented
    fx, _rid = _closed_lane_a(lane_d=_lane_d({"boom_crps": 0.38, "boom_mase": 0.64}))
    st = _stake(fx, tmp_path)
    assert st["t-togo"] == "\u2014" and "Cascade II" not in st["ranking"]
    assert "Cascade I" in st["ranking"] and "0.690" in st["ranking"]
    assert "undefined" not in st["c2-text"] and "NaN" not in st["c2-text"]
