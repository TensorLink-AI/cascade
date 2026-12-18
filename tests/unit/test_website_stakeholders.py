"""The stakeholder scoreboard (``cascade/website/stakeholders.html``).

Owner redesign 2026-12-18 (design/scoreboard-design.dc.html): for a reader who
has never heard of Cascade — how much of the gap to Timestral-209M is closed,
four tiles, the ranking against the leaderboard's models, the step chart of
kings, then and now (Cascade I and Cascade II). The page is a static asset
with no build step, so these tests pin what it copies or reads against the
code that produces it (its computed values: test_website_redesign.py):

* the trust anchor (``chain.toml``);
* the GIFT-Eval reference file (``scripts/refresh_leaderboard_reference.py``)
  — schema, provenance, and that the page reads the reading computed with the
  king's own aggregation;
* the receipt-summary, bench-report, ``status/v2.json`` and
  ``status/lane_d.json`` fields it reads.

Pure text/JSON assertions; no browser, no network.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from cascade.shared.config import LaneBConfig, load_chain_config
from cascade.shared.hippius import WEBSITE_STAKEHOLDERS_KEY
from cascade.shared.receipt import summarize_receipt
from cascade.shared.v2_status import build_v2_status

from .receipt_fixture import make_scored_receipt

REPO = Path(__file__).resolve().parents[2]
PAGE = REPO / "cascade" / "website" / WEBSITE_STAKEHOLDERS_KEY
REFERENCE = REPO / "cascade" / "website" / "data" / "gift-eval-reference.json"


@pytest.fixture(scope="module")
def html() -> str:
    return PAGE.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def ref() -> dict:
    return json.loads(REFERENCE.read_text(encoding="utf-8"))


def _fn(html: str, name: str) -> str:
    m = re.search(rf"function {name}\([^)]*\)\{{(.*?)\n\}}", html, re.S)
    assert m, f"{name}() missing"
    return m.group(1)


def test_page_is_self_contained(html: str):
    for tag in re.findall(r"<(?:script|link|img|iframe)\b[^>]*>", html, re.I):
        src = re.search(r'(?:src|href)\s*=\s*"([^"]+)"', tag)
        if src:
            assert not src.group(1).startswith(("http://", "https://", "//")), f"external asset: {tag}"
    assert "@import" not in html


def test_trust_anchor(html: str):
    cfg = load_chain_config(REPO / "chain.toml")
    assert re.search(r'var RECEIPT_ANCHOR = "([^"]+)"', html).group(1) == cfg.manifest.validator_hotkey


# ── the GIFT-Eval reference ──────────────────────────────────────────────────


def test_reference_file_is_real_and_versioned(ref: dict):
    assert ref["schema"] == 1 and ref["benchmark"] == "GIFT-Eval"
    assert ref["source"] == "https://huggingface.co/spaces/Salesforce/GIFT-Eval"
    assert re.fullmatch(r"[0-9a-f]{40}", ref["space_revision"]), "pin the space revision"
    assert ref["retrieved_at"] and ref["n_models"] >= len(ref["models"]) >= 3
    names = [m["model"] for m in ref["models"]]
    assert "Timestral-209M" in names, "the owner's headline model"
    for m in ref["models"]:
        for reading in ("leaderboard", "cascade"):
            for k in ("mase", "crps"):
                v = m[reading][k]
                assert 0 < v < 2, f"{m['model']} {reading} {k} = {v}"
        # GIFT-Eval has no zero-MASE config, so the sidecar's aggregation and
        # the space's agree — the comparison on the page is apples to apples
        assert m["cascade"]["n_scored"] == m["cascade"]["n_nonzero"] == 97
        assert m["cascade"]["mase"] == pytest.approx(m["leaderboard"]["mase"], rel=1e-4)
        assert m["testdata_leakage"] == "No"
    for k in ("mase", "crps"):
        f = ref["field"][k]
        assert f == sorted(f) and len(f) == ref["n_no_leak"]


def test_page_reads_the_kings_own_aggregation(html: str, ref: dict):
    assert 'fetchJSON("benchmarks/leaderboard-reference.json")' in html
    assert re.search(r'var REF_HEADLINE = "([^"]+)"', html).group(1) in [m["model"] for m in ref["models"]]
    assert "m&&m.cascade" in _fn(html, "refModels"), "the ranking must read the cascade-aggregation reading"


def test_king_numbers_come_from_signed_bench_reports(html: str):
    from cascade.shared.bench_report import bench_report_key

    prefix, suffix = bench_report_key("XYZ").split("XYZ")
    assert re.search(rf'fetchJSON\("{re.escape(prefix)}"\+id\+"{re.escape(suffix)}",\{{bust:false\}}\)', html)
    body = _fn(html, "kingSeries")
    # the round's POST-round king (a crowning's "king" entry is the defender)
    assert "r.post_round_king_hotkey" in body and "e.miner_hotkey" in body
    assert 'String(e.role||"")!=="king"' not in body and "e.trained_pointer" in body
    view = _fn(html, "kingView")
    assert "_v2.king.pointer" in view and "p.size===size" in view
    g = _fn(html, "giftOf")
    assert "gifteval_mase" in g and "gifteval_crps" in g


def test_refresh_script_aggregates_with_the_sidecar():
    src = (REPO / "scripts" / "refresh_leaderboard_reference.py").read_text(encoding="utf-8")
    assert "from cascade_benchmark.aggregate import official_aggregate" in src
    assert "gifteval_seasonal_naive.json" in src
    assert '"Timestral-209M"' in src and "testdata_leakage" in src


# ── tiles ────────────────────────────────────────────────────────────────────


def test_page_reads_only_fields_the_summary_publishes(html: str):
    receipt, _k, _c = make_scored_receipt()
    summary = summarize_receipt(receipt)
    consumed = {"status", "round_id", "epoch_start_block", "dethroned",
                "post_round_king_hotkey", "validator_hotkey"}
    assert not consumed - set(summary)
    for f in consumed:
        assert f"r.{f}" in html, f"the page no longer reads {f}"


@pytest.mark.parametrize("label,value", [("still to go", "t-togo"), ("rival models beaten", "t-beaten"),
                                         ("since launch", "t-weeks"), ("cost to use", None)])
def test_the_four_tiles(html: str, label: str, value: str | None):
    tiles = html.split('id="tiles"', 1)[1].split("</div>\n</div>", 1)[0]
    assert f'<span class="label">{label}</span>' in tiles
    if value:
        assert f'id="{value}"' in tiles and f'"{value}"' in _fn(html, "renderHero")


def test_v2_status_fields_the_page_reads_exist():
    cfg = SimpleNamespace(lane_b=LaneBConfig(from_block=10, domains=("energy",)),
                          subnet=SimpleNamespace(netuid=91),
                          v2=SimpleNamespace(from_block=10, commit_open_at_utc="2026-10-30T09:00:00Z",
                                           commit_from_block=0))
    doc = build_v2_status(cfg, block=20, state={"lineage_tokens": 5, "merged_inits": {}})
    assert doc["golive"]["state"] == "live" and doc["golive"]["from_block"] == 10
    assert doc["golive"]["commit_open_at_utc"] == "2026-10-30T09:00:00Z"


def test_launch_and_model_training_start_read_the_status_docs(html: str):
    assert 'fetchJSON("status/v2.json")' in html and 'fetchJSON("status/lane_d.json")' in html
    launch = _fn(html, "launchMs")
    assert "golive" in launch and "commit_open_at_utc" in launch and "from_block" in launch
    assert "config" in _fn(html, "trainingStartMs") and "from_block" in _fn(html, "trainingStartMs")
    king = _fn(html, "cascadeII")
    assert "ldKingBench(k)" in king and "since_boundary" in king and "house" in king


@pytest.mark.parametrize("gone", ["Is the competition working?", "How big are the models?",
                                  "Is the progress worth the compute?", "Does progress carry forward?",
                                  "TOKEN_ERAS", "TOTO2_PRETRAIN", "Checking these numbers"])
def test_cut_sections_stay_cut(html: str, gone: str):
    assert gone not in html


def test_links_to_and_from_the_mining_dashboard(html: str):
    # the routes vercel.json serves: "/" is the mining dashboard, "/scoreboard" this page
    assert 'href="/"' in html
    index = (REPO / "cascade" / "website" / "index.html").read_text(encoding="utf-8")
    assert 'href="/scoreboard"' in index
    routes = {r["source"]: r["destination"] for r in json.loads(
        (REPO / "cascade" / "website" / "vercel.json").read_text())["rewrites"]}
    assert routes["/scoreboard"] == f"/{WEBSITE_STAKEHOLDERS_KEY}"


def test_hero_falls_back_to_the_packaged_reference(html: str):
    assert 'fetch("data/gift-eval-reference.json"' in html
    assert REFERENCE.is_file()
