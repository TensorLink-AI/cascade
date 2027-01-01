"""Full-snapshot verifier for the lane B v2 go-live overlay (PLAN §2.2).

An overlay REPLACES the previous one: a key it does not restate falls back
to the release default (a partial overlay turned lanes B / D off once). So
the go-live draft must restate EVERY ``(table, key)`` of the live overlay,
change only the declared keys, and add only declared keys.

    python -P -m cascade.laneb_arch.overlay_snapshot --live <seq N> --draft <draft>

``--live`` / ``--draft``: an overlay TOML (the tables are the overrides) or a
signed body JSON (``{"overrides": {...}}``, e.g. ``netconfig_state.json``'s
``candidate.body``). Stdout: one ``REFUSED <rule> <detail>`` line per
problem, then ``RESULT OK`` / ``RESULT REFUSED <n>``. Exit 0 / 1 / 2 (usage).

Rules:

* ``unrestated``: a live key the draft drops;
* ``changed``: a live key whose value changed but is not declared;
* ``added``: a draft key the live overlay lacks and that is not declared;
* ``declared``: a declared change whose draft value is not the declared one;
* ``laneb_v2``: the frozen-satellite launch blockers (one ``["arch"]`` slot,
  ``horizon_targets = false``, ``acceptance_from_block = 0``, no suite
  targets, the D / B / C split).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tomllib
from pathlib import Path

# The go-live changes the owner decided (DECISIONS.md 2026-12-07; owner
# 2026-12-13 "lane b should stay at 35": the share changes are dropped, the
# split stays seq 13's 0.50 / 0.35 / 0.15).
GOLIVE_CHANGES: dict[tuple[str, str], object] = {
    ("lane_b", "domains"): ["arch"],
    ("lane_b", "horizon_targets"): False,
    ("lane_b", "gain_margin"): 0.03,
    # the loader refuses undeclared_gain_margin < gain_margin (default 0.02):
    # restated at the bar (unused with one slot)
    ("lane_b", "undeclared_gain_margin"): 0.03,
    ("lane_b", "alpha"): 0.05,
}
GOLIVE_SPLIT = {"lane_d": 0.50, "lane_b": 0.35, "lane_c": 0.15}


def read_overrides(path: str | Path) -> dict:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix == ".json":
        obj = json.loads(text)
        if isinstance(obj, dict) and "body" in obj:
            obj = obj["body"]
        if isinstance(obj, dict) and "candidate" in obj:
            obj = obj["candidate"]["body"]
        ov = obj.get("overrides") if isinstance(obj, dict) else None
    else:
        ov = tomllib.loads(text)
    if not isinstance(ov, dict) or not all(isinstance(v, dict) for v in ov.values()):
        raise ValueError(f"{p}: not an overlay (a table of tables)")
    return ov


def _keyed(ov: dict) -> dict[tuple[str, str], object]:
    return {(t, k): v for t, kv in ov.items() for k, v in kv.items()}


def _same(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-15)
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def snapshot_problems(live: dict, draft: dict,
                      declared: dict[tuple[str, str], object] | None = None) -> list[str]:
    declared = GOLIVE_CHANGES if declared is None else declared
    lv, dr = _keyed(live), _keyed(draft)
    out = []
    for k in sorted(lv):
        if k not in dr:
            out.append(f"unrestated [{k[0]}] {k[1]} (live = {lv[k]!r})")
        elif not _same(lv[k], dr[k]) and k not in declared:
            out.append(f"changed [{k[0]}] {k[1]} {lv[k]!r} -> {dr[k]!r} (not declared)")
    for k in sorted(dr):
        if k not in lv and k not in declared:
            out.append(f"added [{k[0]}] {k[1]} = {dr[k]!r} (not declared)")
    for k, want in sorted(declared.items()):
        if k not in dr:
            out.append(f"declared [{k[0]}] {k[1]} missing from the draft (want {want!r})")
        elif not _same(dr[k], want):
            out.append(f"declared [{k[0]}] {k[1]} = {dr[k]!r}, decided {want!r}")
    return out


def laneb_v2_problems(draft: dict, split: dict | None = None) -> list[str]:
    split = GOLIVE_SPLIT if split is None else split
    lb = draft.get("lane_b") or {}
    out = []
    if lb.get("domains") != ["arch"]:
        out.append(f"laneb_v2 [lane_b] domains = {lb.get('domains')!r}, need [\"arch\"]")
    if lb.get("horizon_targets") is not False:
        out.append("laneb_v2 [lane_b] horizon_targets must be false")
    if lb.get("acceptance_from_block") != 0:
        out.append("laneb_v2 [lane_b] acceptance_from_block must be 0 (frozen checker burns "
                   "every payout otherwise)")
    if lb.get("suite_targets", False) is not False:
        out.append("laneb_v2 [lane_b] suite_targets must be false")
    if "remainder" in lb:
        out.append("laneb_v2 [lane_b] remainder is release-only")
    if not isinstance(lb.get("from_block"), int) or lb["from_block"] <= 0:
        out.append("laneb_v2 [lane_b] from_block must be restated (> 0)")
    for t, want in split.items():
        got = (draft.get(t) or {}).get("share")
        if not isinstance(got, (int, float)) or not math.isclose(float(got), want, abs_tol=1e-12):
            out.append(f"laneb_v2 [{t}] share {got!r} != {want}")
    if not math.isclose(sum(split.values()), 1.0, abs_tol=1e-12):
        out.append("laneb_v2 the decided split does not sum to 1")
    for t in ("lane_c", "lane_d"):
        if (draft.get(t) or {}).get("takes_from") != "lane_a":
            out.append(f"laneb_v2 [{t}] takes_from must stay \"lane_a\"")
    return out


def verify(live_path, draft_path) -> list[str]:
    live, draft = read_overrides(live_path), read_overrides(draft_path)
    return snapshot_problems(live, draft) + laneb_v2_problems(draft)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cascade.laneb_arch.overlay_snapshot")
    ap.add_argument("--live", required=True)
    ap.add_argument("--draft", required=True)
    args = ap.parse_args(argv)
    try:
        problems = verify(args.live, args.draft)
    except (OSError, ValueError, tomllib.TOMLDecodeError) as e:
        print(f"ERROR {e}")
        return 2
    for p in problems:
        print(f"REFUSED {p}")
    print("RESULT OK" if not problems else f"RESULT REFUSED {len(problems)}")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
