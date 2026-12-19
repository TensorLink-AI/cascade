"""The "best model" panel on the miner dashboard and the lane D wording.

Redesign 2026-12-18: the scoreboard no longer compares the two kings; it
names Cascade II (the lane D king) and Cascade I (the final lane A king) by
spec, so only the lane D helpers it shares with the dashboard are pinned
there. Visible copy names lane A "synthetic data", lane B "model design" and
lane D "model training" (never "lane").

Owner 2026-11-30: the stakeholder page and the miner dashboard's Benchmarks
tab name the single best model across lane A and lane D. Lane B experts merge
into the lane A king, so lane B has no entry. While the lane D king is the
house (a BF16 copy of the lane A king) the best model is the lane A king. A
miner-held lane D king has no published public-benchmark numbers yet; an
optional ``king.bench`` / ``king.public`` GIFT-Eval pair is compared on
geomean(CRPS, MASE), otherwise the lane A king stays the benchmarked best.

Static text checks run everywhere; the renders need ``node`` (CI) and reuse
the fixture bucket and harness of ``test_website_render.py``. Torch-free.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from .test_website_render import NODE, SIX, _bucket, _html, _render

REPO = Path(__file__).resolve().parents[2]
WEB = REPO / "cascade" / "website"
INDEX = WEB / "index.html"
STAKE = WEB / "stakeholders.html"
# the lane D king helpers both pages use; giftScore / bestModel are the
# dashboard's best-model rule only
SHARED = ("posNum", "giftPair", "ldKingBench", "laneDKingUrl")
HK = "5LaneDMiner" + "m" * 37
DIGEST = "d" * 64
A_SCORE = (SIX["gifteval_crps"] * SIX["gifteval_mase"]) ** 0.5

needs_node = pytest.mark.skipif(NODE is None, reason="node not installed")


def _page(p: Path) -> str:
    return p.read_text(encoding="utf-8")


def _fn(html: str, name: str) -> str:
    # a one-line function first, else up to the first closing brace at column 0
    m = re.search(rf"\nfunction {name}\([^)]*\)\{{[^\n]*\}}\n", html)
    if m is None:
        m = re.search(rf"\nfunction {name}\([^)]*\)\{{.*?\n\}}", html, re.S)
    assert m, f"function {name}() missing"
    return m.group(0).strip()


# ── lane D wording (owner 2026-11-30: lane D is LIVE) ────────────────────────


def _lane_d_section(html: str) -> str:
    m = re.search(r'<details class="sec">\s*<summary[^>]*><span>How model training is judged</span>.*?</details>',
                  html, re.S)
    assert m, "the lane D section of the main page is missing"
    return m.group(0)


def test_lane_d_section_says_live_not_unarmed():
    sec = _lane_d_section(_page(INDEX))
    for stale in ("unarmed", "built,", "forward-only", "armed only by", "dormant"):
        assert stale not in sec, f"stale lane D wording: {stale!r}"
    # the values in force: signed overlay seq 11 (public_weight 0.6) and seq 13
    # (embargo 0 h, judging 24 h after the entry)
    for fact in ("live", "9590400", "5,000 unseen live windows", "the embargo is 0 h",
                 "judging starts 24 h after the entry",
                 "short, medium and long horizon mix", "exactly 5,000 public windows",
                 "GiftEvalPretrain", "RMISC", "40% live / 60% public",
                 "the house (the synthetic data king cast to BF16)",
                 "3 % falling to 1 % over 32 settlements", "gain on each half",
                 "public-benchmark gate", "status/lane_d.json"):
        assert fact in sec, f"lane D section is missing {fact!r}"


def test_no_stale_lane_d_wording_on_either_page():
    for page in (INDEX, STAKE):
        html = _page(page)
        for m in re.finditer(r"(?i)lane d[^\n]{0,240}", html):
            text = m.group(0).lower()
            for stale in ("unarmed", "forward-only", "dormant", "built, unarmed"):
                assert stale not in text, f"{page.name}: stale lane D wording {stale!r}: {m.group(0)[:120]}"


# ── static: same rule on both pages, wired into each page ────────────────────


def test_both_pages_share_one_lane_d_king_rule():
    ix, st = _page(INDEX), _page(STAKE)
    for name in SHARED:
        assert _fn(ix, name) == _fn(st, name), f"{name}() differs between the two pages"
    for name in ("giftScore", "bestModel"):
        assert _fn(ix, name)


def test_best_model_panel_is_wired_on_both_pages():
    ix, st = _page(INDEX), _page(STAKE)
    train = ix.split('<div id="page-train"', 1)[1].split("<!-- /page-train -->", 1)[0]
    assert 'id="best-model"' in train and 'id="best-note"' in train
    assert "renderBestModel(rows)" in _fn(ix, "renderTrain")
    assert 'if(_page==="train") renderTrain()' in _fn(ix, "loadLaneD")
    assert 'fetchJSON("status/lane_d.json")' in _fn(st, "poll")
    assert "ldKingBench(k)" in _fn(st, "cascadeII")
    assert "Model design expert blocks merge into the synthetic data king" in ix
    assert "not published yet" in ix and "held by the house" in ix


# ── renders ──────────────────────────────────────────────────────────────────


def _lane_d(king: dict | None) -> dict:
    return {"schema": "lane_d_status/1", "lane": "open", "block": 9_600_000, "era": 2666,
            "boundary": 9_599_400, "king": king, "house": {"digest": "h" * 64, "reveal_ts": 1},
            "prior_kings": [], "queue": [], "board": None, "sentinel": None}


HOUSE_KING = {"digest": "h" * 64, "hotkey": None, "house": True, "since_boundary": None,
              "tenure_blocks": None}


def _miner_king(**extra) -> dict:
    return {"digest": DIGEST, "hotkey": HK, "house": False, "since_boundary": 9_597_600,
            "tenure_blocks": 2400, **extra}


def _renders(tmp_path: Path, lane_d: dict | None) -> tuple[str, str, str]:
    fx = _bucket(v2_from=1000, block=50_000, lane_b=True)
    if lane_d is not None:
        fx["status/lane_d.json"] = lane_d
    bench = next(v for k, v in fx.items() if k.startswith("benchmarks/round-"))
    ix = _render("index.html", fx, "localhost", [
        f"_bench[{json.dumps(bench['round_id'])}]={json.dumps(bench)}",
        "setPage('train')", "renderTrain()"], tmp_path)
    st = _render("stakeholders.html", fx, "dashboard.casdesub.net", ["renderAll()"], tmp_path)
    # the scoreboard's Cascade II card and ranking (no best-of comparison there)
    return _html(ix, "best-model"), _html(ix, "best-note"), _html(st, "c2-text") + _html(st, "ranking")


@needs_node
def test_house_holds_lane_d_so_the_lane_a_king_is_best(tmp_path):
    panel, note, st = _renders(tmp_path, _lane_d(HOUSE_KING))
    assert "<b>Synthetic data king</b>" in panel and 'Synthetic data king<span class="best-tag">best</span>' in panel
    assert "held by the house" in panel and "BF16 copy of the synthetic data king" in panel
    assert "0.4700" in panel and "0.6900" in panel and f"{A_SCORE:.4f}" in panel
    assert "Model design expert blocks merge into the synthetic data king" in note and "merged so far" in note
    # no miner holds model training: no Cascade II on the scoreboard
    assert st.startswith("\u2014") and "Cascade II" not in st and "0.690" in st
    for html in (panel, st):
        assert "undefined" not in html and "NaN" not in html


@needs_node
def test_miner_lane_d_king_without_numbers_says_not_published(tmp_path):
    panel, _note, st = _renders(tmp_path, _lane_d(_miner_king()))
    assert "<b>Synthetic data king</b>" in panel and "not published yet" in panel
    assert HK[:8] in panel and DIGEST[:12] in panel and "9597600" in panel
    assert "It took the title on" in st and "less accurate" not in st and "Cascade II" not in st
    assert "the only king with published benchmark numbers" in panel


@pytest.mark.parametrize("bench,winner", [
    ({"bench": {"gifteval_crps": 0.40, "gifteval_mase": 0.60}}, "D"),
    ({"public": {"gifteval": {"crps": 0.60, "mase": 0.80}}}, "A"),
    ({"bench": {"scores": {"gifteval_crps": 0.30, "gifteval_mase": 0.50}}}, "D"),
])
@needs_node
def test_published_lane_d_numbers_are_compared_on_gift_geomean(tmp_path, bench, winner):
    panel, _note, st = _renders(tmp_path, _lane_d(_miner_king(**bench)))
    name = {"A": "Synthetic data", "D": "Model training"}[winner]
    assert f"<b>{name} king</b>" in panel
    assert f'{name} king<span class="best-tag">best</span>' in panel
    assert "Cascade II" in st and "accurate than Timestral-209M" in st
    assert "lower GIFT-Eval geomean(CRPS, MASE)" in panel
    assert "not published yet" not in panel


@pytest.mark.parametrize("king", [
    _miner_king(bench={"gifteval_crps": "0.1", "gifteval_mase": None}),
    _miner_king(public={"gifteval": {"crps": -1, "mase": 0.5}}),
    {"house": False},
    "garbage",
])
@needs_node
def test_malformed_lane_d_king_never_invents_numbers(tmp_path, king):
    panel, _note, st = _renders(tmp_path, _lane_d(king))
    assert "<b>Synthetic data king</b>" in panel and "Cascade II" not in st
    for html in (panel, st):
        assert "undefined" not in html and "NaN" not in html and "0.1000" not in html


@needs_node
def test_no_lane_d_status_keeps_the_lane_a_king(tmp_path):
    panel, _note, st = _renders(tmp_path, None)
    assert "<b>Synthetic data king</b>" in panel and "waiting for status/lane_d.json" in panel
    assert st.startswith("\u2014") and "Cascade II" not in st
