"""The owner's redesign of both pages (2026-12-18; design/scoreboard-design.dc.html
and design/mining-design.dc.html).

* the computed values each page shows, through the real page functions in
  node (``website_render_harness.js``): ``gap``, ``gapClosed``, ``spanWeeks``
  / ``spanWords``, ``standing`` (with ``LEVEL_REL``), ``rivalsBeaten``,
  ``weeksSinceLaunch`` (scoreboard) and ``paidShare`` (mining dashboard);
* both pages rendered against fixture feeds and against a bucket where every
  feed 404s: no render errors, no sample values, "—" where a feed is missing;
* the copy rules: no visible "lane", "throne", "experts", "open weights" or
  "frozen"; headings are fixed copy; the design's sample values are never
  literals in the page source;
* ``status/lane_d.json`` carries the effective ``[lane_d]`` terms the pages
  show (``config``).

Static checks run everywhere; the renders need ``node`` (present on CI).
Fixture JSON only, no network, torch-free. Fixture hotkeys are fake.
"""

from __future__ import annotations

import html as htmllib
import json
import re
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from .test_website_render import NODE, WEB, _bucket, _render

needs_node = pytest.mark.skipif(NODE is None, reason="node not installed")

REPO = Path(__file__).resolve().parents[2]
PAGES = ("index.html", "stakeholders.html")
BANNED = re.compile(r"(?i)\b(lanes?|throne|experts|open weights|frozen)\b")
# The designs' sample values: each must come from a feed, never a literal.
SAMPLES = ("0.699", "5FqfSmox", "5fqfsmox", "67%", "7 Dec", "uid 179")

HK_D = "5FakeTrainingKing" + "x" * 31
HK_D_PRIOR = "5FakePriorKingOne" + "y" * 31


def _src(page: str) -> str:
    return (WEB / page).read_text(encoding="utf-8")


def _visible_static(html: str) -> str:
    """The page's markup text as a reader sees it before any script runs."""
    body = html.split("<body>", 1)[1]
    body = re.sub(r"<script\b.*?</script>", " ", body, flags=re.S)
    body = re.sub(r"<style\b.*?</style>", " ", body, flags=re.S)
    body = re.sub(r"<!--.*?-->", " ", body, flags=re.S)
    return htmllib.unescape(re.sub(r"<[^>]+>", " ", body))


def _visible(fragment: str) -> str:
    return htmllib.unescape(re.sub(r"<[^>]+>", " ", fragment or ""))


def _all_text(els: dict) -> str:
    return "\n".join(_visible(v.get("html") or "") + " " + _visible(str(v.get("text") or ""))
                     for v in els.values())


# ── static: copy rules ───────────────────────────────────────────────────────


@pytest.mark.parametrize("page", PAGES)
def test_markup_text_has_no_banned_words(page: str):
    hits = sorted({m.group(0) for m in BANNED.finditer(_visible_static(_src(page)))})
    assert not hits, f"{page}: visible text uses {hits}"


@pytest.mark.parametrize("page", PAGES)
def test_design_sample_values_are_not_literals(page: str):
    src = _src(page)
    for s in SAMPLES:
        assert s not in src, f"{page}: the design's sample value {s!r} is a literal"


@pytest.mark.parametrize("page,want", [
    ("stakeholders.html", {"h1": ["AI that forecasts anything that moves through time."],
                           "h2": ["Closing the gap to Timestral-209M.", "Two competitions, two models.",
                                  "Get the full picture."]}),
    ("index.html", {"h1": ["Open forecasting competition."],
                    "h2": ["How rewards are split.", "One model, four ways to improve it.",
                           "How to take the title.", "How to take the title.", "How to take the title.",
                           "How the first competition finished.", "How the models compare.",
                           "The words on this page."]}),
])
def test_headings_are_fixed_copy_ending_with_a_full_stop(page: str, want: dict):
    src = _src(page)
    for tag, texts in want.items():
        got = [" ".join(_visible(m).split()) for m in re.findall(rf"<{tag}\b[^>]*>(.*?)</{tag}>", src, re.S)
               if "<script" not in m]
        assert got == texts, (tag, got)
        assert all(t.endswith(".") for t in got)
    # headings never carry live data: no element id inside an h1/h2
    for m in re.findall(r"<h[12]\b[^>]*>(.*?)</h[12]>", src, re.S):
        assert "id=" not in m, m


@pytest.mark.parametrize("page", PAGES)
def test_pages_keep_the_agent_guide_link_and_add_no_origins(page: str):
    src = _src(page)
    assert '<link rel="alternate" type="text/plain" href="llms.txt" title="Agent mining guide">' in src
    assert "fonts.googleapis" not in src and "cdn." not in src
    assert src.count("@font-face") > 20, "the brand fonts stay embedded"
    for tag in re.findall(r"<(?:script|link|img|iframe)\b[^>]*>", src, re.I):
        url = re.search(r'(?:src|href)\s*=\s*"([^"]+)"', tag)
        if url:
            assert not url.group(1).startswith(("http://", "https://", "//")), tag


def test_pages_link_each_other_by_route():
    assert 'href="/"' in _src("stakeholders.html")
    assert 'href="/scoreboard"' in _src("index.html")


def test_owner_inputs_are_named_constants():
    src = _src("stakeholders.html")
    assert re.search(r'var OVERVIEW_URL = "[^"]*";', src) and re.search(r'var CONTACT_URL = "[^"]*";', src)
    assert re.search(r"var LEVEL_REL = 0\.0025;", src), "the 0.25% level band (owner to confirm)"


# ── computed values, through the page functions ──────────────────────────────


@needs_node
def test_scoreboard_computed_values(tmp_path):
    # the design's readings as fixtures: 19.1% -> 6.3% on MASE (67% closed),
    # 18.4% -> 7.9% on CRPS (57% closed)
    calls = [
        "function eq(a,b,w){ if(JSON.stringify(a)!==JSON.stringify(b)) throw Error(w+': '+JSON.stringify(a)+' != '+JSON.stringify(b)); }",
        "eq(gap(0.7884, 0.6620), 19.1, 'gap rounds to 1 dp'); eq(gap(1.1384, 1), 13.8, '13.84 -> 13.8');",
        "eq(gap(null, 1), null, 'missing score'); eq(gap(0.9, 1), -10, 'ahead is negative');",
        "eq(Math.round(gapClosed(0.191, 0.063)*100), 67, 'MASE gap closed');",
        "eq(Math.round(gapClosed(0.184, 0.079)*100), 57, 'CRPS gap closed');",
        "eq(gapClosed(0, 0.1), null, 'no first gap'); eq(gapClosed(null, 0.1), null, 'unknown first');",
        "var D=86400000, t0=Date.UTC(2026,10,10), t1=Date.UTC(2026,11,7);",
        "eq(spanWeeks(t0, t1), 4, 'span rounds'); eq(spanWords(4), 'four weeks', 'words');",
        "eq(spanWords(1), 'one week', 'one'); eq(spanWords(10), 'ten weeks', 'ten'); eq(spanWords(11), '11 weeks', 'digits');",
        "eq(spanWords(0), 'under a week', 'zero'); eq(spanWeeks(t1, t0), null, 'backwards');",
        "eq(weeksSinceLaunch(Date.UTC(2026,9,30,9), Date.UTC(2026,11,18,12)), 7, 'whole weeks');",
        "eq(weeksSinceLaunch(Date.UTC(2026,9,30,9), Date.UTC(2026,11,18,8)), 6, 'floors');",
        "eq(weeksSinceLaunch(null, 1), null, 'no launch');",
        "eq(LEVEL_REL, 0.0025, 'level band');",
        # king 0.6990: Chronos-2 0.6978 is within 0.25% (level); Toto 0.6956 is 0.49% better (behind)
        "var R=[{name:'Chronos',score:0.6978},{name:'Toto',score:0.6956},{name:'TiRex',score:0.7158},{name:'Moirai',score:0.7281},{name:'Ref',score:0.6575}];",
        "var s=standing(0.6990, R);",
        "eq(s.ahead.map(function(r){return r.name;}), ['Moirai','TiRex'], 'ahead, worst first');",
        "eq(s.level.map(function(r){return r.name;}), ['Chronos'], 'level within 0.25%');",
        "eq(s.behind.map(function(r){return r.name;}), ['Ref','Toto'], 'behind, best first');",
        "eq(standing(0.7, [{name:'edge',score:0.7/1.0025}]).level.length, 1, 'the band edge is level');",
        "eq(standing(0.7, [{name:'out',score:0.7/1.003}]).behind.length, 1, 'past the band is behind');",
        "var K={mase:0.6990,crps:0.4814};",
        "var RR=[{name:'Chronos',mase:0.6978,crps:0.4854},{name:'TiRex',mase:0.7158,crps:0.4885},{name:'Moirai',mase:0.7281,crps:0.5164},{name:'Toto',mase:0.6956,crps:0.4759}];",
        "eq(rivalsBeaten(K, RR).map(function(r){return r.name;}), ['Moirai','TiRex'], 'both measures, level does not count');",
        "eq(rivalsBeaten(null, RR), [], 'no king');",
    ]
    _render("stakeholders.html", {}, "dashboard.casdesub.net", calls, tmp_path)


@needs_node
def test_mining_paid_share(tmp_path):
    calls = [
        "function eq(a,b,w){ if(JSON.stringify(a)!==JSON.stringify(b)) throw Error(w+': '+JSON.stringify(a)+' != '+JSON.stringify(b)); }",
        "eq(paidShare([{share:0.5,hasKing:true},{share:0.35,hasKing:false},{share:0.15,hasKing:false},{share:0,hasKing:false}]), 0.5, 'one king');",
        "eq(paidShare([{share:0.5,hasKing:true},{share:0.35,hasKing:true},{share:0.15,hasKing:false}]), 0.85, 'two kings');",
        "eq(paidShare([{share:0.5,hasKing:false}]), 0, 'no king pays nothing');",
        "eq(paidShare([]), null, 'no shares known');",
        "eq(shareText(0.075), '7.5%', 'one decimal'); eq(shareText(0.4), '40%', 'whole');",
    ]
    _render("index.html", {}, "dashboard.casdesub.net", calls, tmp_path)


# ── fixture feeds ────────────────────────────────────────────────────────────

NOW = datetime.now(UTC).replace(microsecond=0)
BLOCK = 9_700_000
REF = json.loads((WEB / "data" / "gift-eval-reference.json").read_text())
T = next(m for m in REF["models"] if m["model"] == "Timestral-209M")["cascade"]


def _iso(dt: datetime) -> str:
    return dt.isoformat()


def _feeds() -> dict:
    """Mainnet-shaped feeds from the real writers (the render suite's
    bucket) plus a model training king with a public bench: two synthetic
    data reigns, then the model training king."""
    from cascade.shared.config import load_chain_config
    from cascade.validator.lane_d_status import _config

    fx = _bucket(v2_from=1000, block=BLOCK, lane_b=False)
    rows = fx["receipts/index.json"]["rounds"]
    first = rows[0]
    rid1, rid2 = str(first["round_id"]), "4242"
    t1, t2 = NOW - timedelta(days=38), NOW - timedelta(days=30)
    first.update(published_at=_iso(t1), post_round_king_hotkey="king_hk", dethroned=False)
    rows.append({**first, "round_id": rid2, "epoch_start_block": int(first["epoch_start_block"]) + 900,
                 "published_at": _iso(t2), "post_round_king_hotkey": "chal_hk", "dethroned": True})
    fx[f"benchmarks/round-{rid1}.json"]["entries"][0]["scores"].update(
        gifteval_mase=T["mase"] * 1.191, gifteval_crps=T["crps"] * 1.184)
    fx[f"benchmarks/round-{rid2}.json"] = {"round_id": rid2, "created_block": 1, "entries": [
        {"role": "challenger", "size": "toto2-22m", "miner_hotkey": "chal_hk", "trained_pointer": "p2",
         "scores": {"gifteval_mase": T["mase"] * 1.138, "gifteval_crps": T["crps"] * 1.146}}]}
    fx["status/v2.json"]["golive"].update(commit_open_at_utc=_iso(NOW - timedelta(days=49, hours=1)))
    fx["status/v2.json"]["king"]["pointer"] = "p2"
    fx["status/chain.json"].update(current_block=BLOCK, as_of=_iso(NOW - timedelta(minutes=3)))
    cfg = load_chain_config(REPO / "chain.toml")
    cfg = replace(cfg, lane_d=replace(cfg.lane_d, from_block=BLOCK - 3600 * 6, share=0.5))
    since = BLOCK - 900 * 88          # crowned 11 days ago at 12 s a block
    fx["status/lane_d.json"] = {
        "schema": "lane-d-status/1", "lane": "open", "block": BLOCK, "era": 2700, "boundary": BLOCK,
        "floors": {"min_windows": 300, "min_clusters": 20}, "config": _config(cfg),
        "king": {"digest": "d" * 64, "hotkey": HK_D, "house": False, "since_boundary": since,
                 "tenure_blocks": BLOCK - since,
                 "bench": {"gifteval_mase": T["mase"] * 1.063, "gifteval_crps": T["crps"] * 1.079}},
        "house": {"digest": "h" * 64, "reveal_ts": 1}, "prior_kings": [
            {"digest": "e" * 64, "hotkey": HK_D_PRIOR, "reveal_ts": 2}],
        "queue": [], "board": None, "sentinel": None}
    fx[f"lane-d/reports/lane_d_report_{BLOCK}.json"] = {
        "boundary": BLOCK, "boundary_ts": int(NOW.timestamp()) - 600, "crowned": None, "judged": [],
        "skipped": [], "entries": [], "crown_bar": {"tenure": 88, "margin": 0.03},
        "params": {"share": 0.5, "court_weights": [0.8, 0.15, 0.05], "d_margin": 0.03,
                   "d_margin_start": 0.03, "d_margin_warmup_settlements": 32},
        "pay": {"share": 0.5, "court": [{"digest": "d" * 64, "hotkey": HK_D, "uid": 11, "burn_reason": None},
                                        {"digest": "e" * 64, "hotkey": HK_D_PRIOR, "uid": 12, "burn_reason": None},
                                        {"digest": "f" * 64, "hotkey": None, "uid": None,
                                         "burn_reason": "deregistered"}]}}
    return fx


@needs_node
def test_scoreboard_renders_fixture_feeds(tmp_path):
    els = _render("stakeholders.html", _feeds(), "dashboard.casdesub.net",
                  ["renderAll()", "pickMetric('crps')", "pickMetric('mase')"], tmp_path)
    def t(k: str) -> str:
        return _visible(els.get(k, {}).get("html") or "") + _visible(str(els.get(k, {}).get("text") or ""))

    # progress is measured from a seasonal naive forecast (52.1% behind)
    # from the seasonal naive baseline: two distances to the target, one unit
    assert t("gap-closed") == "52.1% → 6.3%"
    assert t("gap-closed-sub") == "behind Timestral-209M, from launch to now."
    assert "By " in t("progress-text") and " our best model was 6.3% less accurate." in t("progress-text")
    assert t("t-togo") == "6.3%" and "Less accurate than Timestral-209M" in " ".join(t("t-togo-q").split())
    assert t("t-weeks") == "7 weeks" and "The competition opened on" in t("t-weeks-q")
    assert "A seasonal naive forecast, which repeats the last season, is 52.1% less accurate " \
        "than Timestral-209M" in t("progress-text")
    assert "Cascade II" in t("ranking") and "Cascade I" in t("ranking") and "current king" in t("ranking")
    assert "leaderboard of " in t("rank-date") and "—" not in t("rank-date")
    assert t("st-ahead") not in ("", "—")
    # as_of was 3 min old when the fixture was built; the render may run later
    assert re.fullmatch(r"live · updated \d+ min ago", t("live-text")), t("live-text")
    chart = els["chart"]["html"]
    assert "52.1% → 6.3% since launch" in chart and "MODEL TRAINING COMPETITION" in chart
    assert "52.1% · SEASONAL NAIVE" in chart
    assert "Cascade II · current king" in chart and "NEW KING" in chart
    assert t("chart-rows").count("synthetic data") == 2 and "model training" in t("chart-rows")
    assert t("chart-rows").count("seasonal naive baseline") == 1
    assert "13.8% less accurate" in t("c1-text") and "6.3% less accurate" in t("c2-text")
    assert els["c2-download"]["hidden"] is False and els["cta-overview"]["hidden"] is True
    text = _all_text(els)
    assert not BANNED.search(text), BANNED.search(text)
    assert "undefined" not in text and "NaN" not in text


@needs_node
def test_scoreboard_plots_earlier_model_training_kings(tmp_path):
    # prior_kings carry no crowning block: each is placed at its bench block.
    fx = _feeds()
    ld = fx["status/lane_d.json"]
    since = ld["king"]["since_boundary"]
    ld["prior_kings"] = [
        {"digest": "e" * 64, "hotkey": HK_D_PRIOR, "reveal_ts": 2,
         "bench": {"boundary": since - 900 * 20, "gifteval_mase": T["mase"] * 1.066,
                   "gifteval_crps": T["crps"] * 1.08}},
        {"digest": "g" * 64, "hotkey": "5Older", "reveal_ts": 1},          # no bench: not plotted
        {"digest": "h" * 64, "hotkey": None, "house": True, "reveal_ts": 1,
         "bench": {"boundary": since - 900 * 30, "gifteval_mase": T["mase"], "gifteval_crps": T["crps"]}}]
    els = _render("stakeholders.html", fx, "dashboard.casdesub.net", ["renderAll()"], tmp_path)
    rows = _visible(els["chart-rows"]["html"] or "")
    assert rows.count("model training") == 2 and rows.count("synthetic data") == 2
    assert "6.6%" in rows
    chart = els["chart"]["html"]
    # kings days apart: the older label yields to the newer, its marker keeps a tooltip
    assert "<title>6.6% · NEW KING · " in chart
    assert ">6.6% · NEW KING</text>" not in chart
    assert ">Cascade II · current king</text>" in chart and ">6.3% behind</text>" in chart
    assert els["gap-closed"]["text"] == "52.1% → 6.3%"  # still measured from seasonal naive
    assert "undefined" not in _all_text(els) and "NaN" not in _all_text(els)


@needs_node
def test_scoreboard_with_every_feed_missing(tmp_path):
    els = _render("stakeholders.html", {}, "dashboard.casdesub.net", ["renderAll()"], tmp_path)
    for k in ("gap-closed", "t-togo", "t-beaten", "t-weeks", "progress-text", "c1-text", "c2-text",
              "st-ahead"):
        assert _visible(els[k]["html"] or els[k]["text"]).strip() == "—", k
    assert els["live-text"]["text"] == "status feed offline"
    assert not els["feed-note"]["hidden"] and "leaderboard reference" in els["feed-note"]["text"]
    assert "WAITING FOR PUBLISHED RESULTS" in els["chart"]["html"]
    assert els["c2-download"]["hidden"]
    assert "undefined" not in _all_text(els) and "NaN" not in _all_text(els)


@needs_node
def test_scoreboard_single_king_is_measured_from_seasonal_naive(tmp_path):
    fx = _feeds()
    fx["receipts/index.json"]["rounds"] = []
    els = _render("stakeholders.html", fx, "dashboard.casdesub.net", ["renderAll()"], tmp_path)
    assert "SEASONAL NAIVE" in els["chart"]["html"]
    assert "the chart fills in" not in els["chart"]["html"]
    assert els["gap-closed"]["text"] == "52.1% → 6.3%"


@needs_node
def test_scoreboard_without_a_launch_date_waits_for_a_second_king(tmp_path):
    fx = _feeds()
    fx["receipts/index.json"]["rounds"] = []
    fx["status/v2.json"]["golive"] = None          # no launch: no seasonal naive point
    els = _render("stakeholders.html", fx, "dashboard.casdesub.net", ["renderAll()"], tmp_path)
    assert "the chart fills in when a second king is crowned" in els["chart"]["html"]
    assert els["gap-closed"]["text"] == "—"


MINING_CALLS = ["renderAll()", "renderOverview()", "setPage('laneb')", "renderLaneB()", "setPage('lanec')",
                "renderLaneC()", "setPage('main')", "setPage('train')", "renderTrain()", "setPage('laned')",
                "renderLaneD()"]


@needs_node
def test_mining_renders_fixture_feeds(tmp_path):
    from .test_website_lanes import _with_lanes

    fx = {**_with_lanes(_bucket(v2_from=1000, block=BLOCK, lane_b=True), lane_c=True)}
    full = _feeds()
    for k in ("status/lane_d.json", f"lane-d/reports/lane_d_report_{BLOCK}.json"):
        fx[k] = full[k]
    els = _render("index.html", fx, "dashboard.casdesub.net", MINING_CALLS, tmp_path)
    def t(k: str) -> str:
        return " ".join((_visible(els.get(k, {}).get("html") or "") + " " +
                         _visible(str(els.get(k, {}).get("text") or ""))).split())

    assert t("ch-laned").startswith("live · has a winner 50% of rewards")  # stub DOM keeps the old text too
    assert '<span class="cstat">' in els["ch-laned"]["html"]
    assert t("ck-laned") == HK_D[:8] + "…" + HK_D[-4:]
    assert t("cw-laned") == "Beat the king by 3%"
    assert t("md-margin") == "3%" and t("md-share") == "50%"
    assert t("md-share-q") == "Split between the king and the two before it"
    paid = t("md-paid")
    assert "King 11 80% 40%" in paid and "Previous king 12 15% 7.5%" in paid and "burned" in paid
    assert "King holds" in t("md-rounds")
    assert t("rw-now").startswith("Right now model training") and "of the rewards are paid out." in t("rw-now")
    assert "50%" in t("rw-bar") and "paid" in t("rw-bar")
    assert t("tabs-kicker") == "03 · model training"
    text = _all_text(els)
    hits = sorted({m.group(0) for m in BANNED.finditer(text)})
    assert not hits, f"rendered text uses {hits}"


@needs_node
def test_mining_with_every_feed_missing(tmp_path):
    els = _render("index.html", {}, "dashboard.casdesub.net", MINING_CALLS, tmp_path)
    for k in ("md-king", "md-margin", "md-share", "md-waiting", "ck-laned", "cw-laned", "rw-now",
              "ch-laned", "mb-share", "mc-share", "ma-share"):
        assert _visible(els[k]["html"] or els[k]["text"]).strip() == "—", k
    text = _all_text(els)
    assert "undefined" not in text and "NaN" not in text
    hits = sorted({m.group(0) for m in BANNED.finditer(text)})
    assert not hits, f"rendered text uses {hits}"


# ── status/lane_d.json: the effective [lane_d] terms ─────────────────────────


def test_lane_d_status_publishes_its_effective_config():
    from cascade.shared.config import load_chain_config
    from cascade.validator.lane_d_state import genesis
    from cascade.validator.lane_d_status import build_lane_d_status, publish_lane_d_status

    cfg = load_chain_config(REPO / "chain.toml")
    cfg = replace(cfg, lane_d=replace(cfg.lane_d, from_block=9_590_400, share=0.5,
                                      court_weights=(0.8, 0.15, 0.05), reward_prior_kings=2))
    doc = build_lane_d_status(cfg, state=genesis({"digest": "h" * 64, "reveal_ts": 1}), report=None,
                              block=9_600_000)
    c = doc["config"]
    assert c["from_block"] == 9_590_400 and c["share"] == 0.5 and c["until_block"] == 0
    assert c["court_weights"] == [0.8, 0.15, 0.05] and c["reward_prior_kings"] == 2
    assert c["d_margin_start"] == cfg.lane_d.d_margin_start and c["d_margin"] == cfg.lane_d.d_margin
    assert c["d_margin_warmup_settlements"] == cfg.lane_d.d_margin_warmup_settlements
    assert c["takes_from"] == cfg.lane_d.takes_from

    class Store:
        def put_text(self, key, text, **kw):
            self.text = text

    s = Store()
    publish_lane_d_status(s, doc)                     # strict JSON, no URL-shaped values
    assert json.loads(s.text)["config"] == c


def test_scoreboard_chart_explains_the_seasonal_naive_baseline():
    html = (REPO / "cascade/website/stakeholders.html").read_text()
    assert 'class="info" aria-label="About the seasonal naive baseline"' in html
    assert "the standard reference baseline for time-series forecasting models" in html
    assert ".info:hover::after,.info:focus::after" in html


def test_every_competition_has_a_linked_agent_guide():
    from scripts.publish_website import COMPETITION_GUIDES

    site = REPO / "cascade/website"
    index = (site / "index.html").read_text()
    vercel = json.loads((site / "vercel.json").read_text())
    assert any(h["source"] == "/llms-:competition.txt" for h in vercel["headers"])
    hub = (site / "llms.txt").read_text()
    for name in COMPETITION_GUIDES:
        guide = site / name
        assert guide.exists() and guide.read_text().startswith("# Cascade — "), name
        assert f'<a href="{name}">' in index, f"the competitions table does not link {name}"
        assert f"(./{name})" in hub, f"llms.txt does not list {name}"
    assert "mkt:returns" not in hub


def test_scoreboard_metric_deep_links():
    # /scoreboard#mase and /scoreboard#crps open the ranking and chart on that
    # measure; the toggle writes the hash back so a view can be shared
    html = (REPO / "cascade/website/stakeholders.html").read_text()
    assert "function metricFromUrl()" in html and 'addEventListener("hashchange"' in html
    assert 'history.replaceState(null, "", location.pathname+location.search+"#"+m)' in html
    assert 'typeof location==="undefined"' in html          # stub DOMs and old hosts
