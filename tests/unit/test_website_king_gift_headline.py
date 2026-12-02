"""The king's GIFT-Eval headline once lane A has closed (live 2026-12-02).

Lane A closed with a frozen king: every settlement since publishes a rejected
receipt (no post-round king) and an empty bench report, so the king's last
signed GIFT-Eval report fell out of the dashboards' newest-N bench scan and
the stakeholder page showed "benchmark pending" for a king that HAS signed
numbers. Both pages now also load the newest rounds that name a post-round
king, however old. The stakeholder hero shows the lane D king's GIFT-Eval
numbers (status/lane_d.json king.bench, validator full bench, display only)
beside it, measures the BETTER king against the reference on the selected
metric, says which lane it is, and is "pending" only when neither king has a
number.

Renders need ``node`` (CI) and reuse the fixture bucket and harness of
``test_website_render.py``. Fixture JSON only, no network. Torch-free.
"""

from __future__ import annotations

import json

import pytest

from .test_website_render import NODE, SIX, WEB, _bucket, _html, _render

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


def _stake(fx: dict, tmp_path, metric: str = "mase") -> tuple[str, str]:
    calls = ["renderAll()"] + ([f"_metric={json.dumps(metric)}; renderHero();"] if metric != "mase" else [])
    st = _render("stakeholders.html", fx, "dashboard.casdesub.net", calls, tmp_path)
    return _html(st, "hero"), _html(st, "best")


@needs_node
def test_stakeholders_finds_the_frozen_lane_a_king_in_an_older_report(tmp_path):
    fx, rid = _closed_lane_a()
    hero, best = _stake(fx, tmp_path)
    assert "lane A king MASE <b>0.690</b>" in hero and f"settlement {rid[:8]}" in hero
    assert "awaiting the king" not in hero and "pending" not in hero
    assert "lane A king ahead of Timestral-209M" in hero or "lane A king behind Timestral-209M" in hero
    assert "0.470" in best and "0.690" in best and "benchmark pending" not in best
    assert f"settlement {rid[:8]}" in best


@needs_node
def test_index_finds_the_frozen_lane_a_king_in_an_older_report(tmp_path):
    fx, rid = _closed_lane_a()
    ix = _render("index.html", fx, "dashboard.casdesub.net", [
        f"if(!benchRounds().some(function(r){{ return String(r.round_id)==={json.dumps(rid)}; }}))"
        " throw Error('the king round is not scanned')",
        "setPage('train')"], tmp_path)
    panel = _html(ix, "best-model")
    assert "0.4700" in panel and "0.6900" in panel and "benchmark pending" not in panel


@needs_node
def test_lane_d_king_bench_is_shown_beside_the_lane_a_king(tmp_path):
    fx, _rid = _closed_lane_a(lane_d=_lane_d({"gifteval_crps": 0.5198, "gifteval_mase": 0.7486}))
    hero, best = _stake(fx, tmp_path)
    assert "lane A king MASE <b>0.690</b>" in hero
    assert "lane D king MASE <b>0.749</b>" in hero and "(validator full bench, display only)" in hero
    assert HK_D[:8] in hero and DIGEST_D[:8] in hero
    assert "validator full bench, display only" in best and "0.520" in best and "0.749" in best
    for html in (hero, best):
        assert "undefined" not in html and "NaN" not in html


@pytest.mark.parametrize("metric,d_bench,winner", [
    ("mase", {"gifteval_crps": 0.5198, "gifteval_mase": 0.7486}, "A"),
    ("mase", {"gifteval_crps": 0.5198, "gifteval_mase": 0.60}, "D"),
    ("crps", {"gifteval_crps": 0.40, "gifteval_mase": 0.80}, "D"),
    ("crps", {"gifteval_crps": 0.50, "gifteval_mase": 0.60}, "A"),
])
@needs_node
def test_hero_measures_the_better_king_and_names_its_lane(tmp_path, metric, d_bench, winner):
    fx, _rid = _closed_lane_a(lane_d=_lane_d(d_bench))
    hero, _best = _stake(fx, tmp_path, metric)
    kv = min(SIX[f"gifteval_{metric}"], d_bench[f"gifteval_{metric}"])
    gap = (kv / _ref(metric) - 1) * 100
    word = "ahead of" if gap <= 0 else "behind"
    assert f'<div class="hv">{abs(gap):.1f}<span class="u">%</span></div>' in hero
    assert f"lane {winner} king {word} Timestral-209M" in hero
    loser = "D" if winner == "A" else "A"
    assert f"lane {loser} king {word}" not in hero
    assert f'{"CRPS" if metric == "crps" else "MASE"} <b>{kv:.3f}</b> <span class="tag">best</span>' in hero


@needs_node
def test_pending_only_when_neither_king_has_a_number(tmp_path):
    # lane A has no signed report but the lane D king has numbers: not pending
    fx, _rid = _closed_lane_a(lane_a_bench=False,
                              lane_d=_lane_d({"gifteval_crps": 0.5198, "gifteval_mase": 0.7486}))
    hero, _best = _stake(fx, tmp_path)
    assert "awaiting the king" not in hero and "pending" not in hero
    assert "lane D king MASE <b>0.749</b>" in hero
    assert "lane D king ahead of Timestral-209M" in hero or "lane D king behind Timestral-209M" in hero
    # neither: pending, and no invented number
    fx, _rid = _closed_lane_a(lane_a_bench=False, lane_d=_lane_d(None))
    hero, _best = _stake(fx, tmp_path)
    assert "awaiting the king&rsquo;s first signed GIFT-Eval report" in hero
    assert "lane A king MASE" not in hero and "lane D king MASE" not in hero
