"""W5k: the public half's size rule (owner 2026-11-30). The public half
judges exactly 5000 of the drawn windows that survive the data rules, split
between the sources in proportion to their number of series; a source that
cannot fill its share is filled from the other. The rule is re-stated here
(never read back from the producer). Contract: README.md "Size rule".
"""

from __future__ import annotations

import hashlib
import importlib
from fractions import Fraction

import pytest

GIFT, RMISC = "gift_eval_pretrain", "rmisc"
# The live indexes' series counts (manifest n_series, 2026-11-30).
LIVE_SERIES = {GIFT: 3_356_339, RMISC: 241_950}
HASH_A, HASH_B = "0x" + "a1" * 32, "0x" + "b2" * 32


def _pub():
    return importlib.import_module("cascade.validator.lane_d_public")


def _wins(n_gift: int, n_rmisc: int) -> list[dict]:
    return ([{"window_id": f"{GIFT}:g{i}:200:h64", "family": "f", "tag": i}
             for i in range(n_gift)]
            + [{"window_id": f"{RMISC}:r{i}:200:h64", "family": "f", "tag": i}
               for i in range(n_rmisc)])


def spec_quotas(series: dict, total: int) -> dict:
    """Largest remainder, ties by source name."""
    whole = sum(series.values())
    exact = {k: Fraction(total * v, whole) for k, v in series.items()}
    quota = {k: int(x) for k, x in exact.items()}
    order = sorted(series, key=lambda k: (-(exact[k] - quota[k]), k))
    for k in order[:total - sum(quota.values())]:
        quota[k] += 1
    return quota


def spec_keep(ids: list[str], *, block_hash: str, series: dict, total: int) -> set[str]:
    def rank(i):
        return hashlib.sha256(f"{block_hash}:lane_d_public:keep:{i}".encode()).hexdigest(), i

    quota = spec_quotas(series, total)
    keep, spare = set(), []
    for src in sorted(series):
        ranked = sorted((i for i in ids if i.split(":", 1)[0] == src), key=rank)
        keep.update(ranked[:quota[src]])
        spare += ranked[quota[src]:]
    keep.update(sorted(spare, key=rank)[:max(0, total - len(keep))])
    return keep


def test_the_public_half_is_5000_split_by_number_of_series():
    pub = _pub()
    assert pub.keep_quotas(LIVE_SERIES) == {GIFT: 4664, RMISC: 336}
    assert pub.PUBLIC_KEEP_TOTAL == 5000 and sum(pub.keep_quotas(LIVE_SERIES).values()) == 5000
    for series, total in (({GIFT: 1, RMISC: 1}, 5), ({GIFT: 3, RMISC: 0}, 7),
                          ({GIFT: 7, RMISC: 5}, 100), ({GIFT: 2, RMISC: 1}, 0),
                          ({"a": 1, "b": 1, "c": 1}, 2)):
        assert pub.keep_quotas(series, total) == spec_quotas(series, total), (series, total)
    for bad in ({}, {GIFT: -1, RMISC: 5}, {GIFT: 0, RMISC: 0}):
        with pytest.raises(ValueError):
            pub.keep_quotas(bad)


def test_exactly_the_total_is_kept_each_source_at_its_share():
    pub = _pub()
    wins = _wins(60, 60)
    series = {GIFT: 3, RMISC: 1}
    kept, gone = pub.keep_public(wins, boundary_block_hash=HASH_A, series=series, total=40)
    ids = [w["window_id"] for w in kept]
    assert len(ids) == 40 and ids == sorted(ids)
    assert sum(i.startswith(GIFT) for i in ids) == 30 and sum(
        i.startswith(RMISC) for i in ids) == 10
    assert set(ids) == spec_keep([w["window_id"] for w in wins], block_hash=HASH_A,
                                 series=series, total=40)
    assert all(w in wins for w in kept), "a kept window is the window it was given"
    assert gone == sorted(({"window_id": w["window_id"], "reason": "public_cell_balance"}
                           for w in wins if w["window_id"] not in set(ids)),
                          key=lambda x: x["window_id"])
    assert len(gone) == 80 and pub.KEEP_DROP == "public_cell_balance"


def test_a_source_that_cannot_fill_its_share_is_filled_from_the_other():
    """The 2026-11-30 measurement: GIFT keeps fewer windows than its share,
    so RMISC fills the rest and the half still holds the total."""
    pub = _pub()
    wins = _wins(12, 60)
    series = {GIFT: 3, RMISC: 1}                      # shares 30 / 10 of 40
    kept, gone = pub.keep_public(wins, boundary_block_hash=HASH_A, series=series, total=40)
    ids = {w["window_id"] for w in kept}
    assert len(ids) == 40
    assert sum(i.startswith(GIFT) for i in ids) == 12, "every surviving GIFT window is kept"
    assert sum(i.startswith(RMISC) for i in ids) == 28
    assert ids == spec_keep([w["window_id"] for w in wins], block_hash=HASH_A, series=series,
                            total=40)
    assert {x["window_id"] for x in gone} == {w["window_id"] for w in wins} - ids


def test_fewer_survivors_than_the_total_are_all_kept():
    pub = _pub()
    wins = _wins(7, 5)
    kept, gone = pub.keep_public(wins, boundary_block_hash=HASH_A, series=LIVE_SERIES)
    assert len(kept) == 12 and gone == []
    assert pub.keep_public([], boundary_block_hash=HASH_A, series=LIVE_SERIES) == ([], [])


def test_the_kept_set_is_decided_by_the_block_hash_alone():
    pub = _pub()
    wins = _wins(80, 80)
    series = {GIFT: 1, RMISC: 1}

    def ids(block_hash, ws):
        kept, _ = pub.keep_public(ws, boundary_block_hash=block_hash, series=series, total=20)
        return [w["window_id"] for w in kept]

    a = ids(HASH_A, wins)
    assert a == ids(HASH_A, list(reversed(wins))), "the order of the windows never matters"
    assert a != ids(HASH_B, wins), "another block hash keeps another set"
    # a window's data never decides it: the rule sees the ids only
    assert a == ids(HASH_A, [{"window_id": w["window_id"]} for w in wins])


def test_a_window_of_no_drawn_source_is_refused():
    pub = _pub()
    with pytest.raises(ValueError):
        pub.keep_public([{"window_id": "elsewhere:s:1:h64"}], boundary_block_hash=HASH_A,
                        series=LIVE_SERIES)


def test_the_keep_record_states_the_rule_as_applied():
    pub = _pub()
    wins = _wins(12, 60)
    series = {RMISC: 1, GIFT: 3}
    kept, _ = pub.keep_public(wins, boundary_block_hash=HASH_A, series=series, total=40)
    rec = pub.keep_record(boundary_block_hash=HASH_A, series=series, kept=kept, total=40)
    assert rec == {"schema": "lane-d-public-keep/1", "total": 40,
                   "seed": f"{HASH_A}:lane_d_public:keep",
                   "series": {GIFT: 3, RMISC: 1}, "quota": {GIFT: 30, RMISC: 10},
                   "kept": {GIFT: 12, RMISC: 28}, "reason": "public_cell_balance"}
    assert rec["schema"] == pub.PUBLIC_KEEP_SCHEMA and pub.PUBLIC_KEEP_EXTENSION == "public_keep"


@pytest.mark.parametrize("source", [GIFT, RMISC])
def test_a_draw_carries_its_sources_number_of_series(tmp_path, source):
    pub = _pub()
    from cascade.eval.lane_d_public_index import iter_index
    from tests.accept.w7a.pub import index_only

    assert hasattr(pub, "draw_series"), "the draw has no series count (no size rule)"
    index = index_only(tmp_path)[source]              # index rows alone: no data files
    d = pub.draw_public(index, source=source, boundary_block_hash=HASH_A, horizon=64,
                        n_windows=40)
    n = sum(1 for _ in iter_index(index))
    assert n > 0 and d["n_series"] == n, "every index row counts, drawable or not"
    long = pub.draw_public(index, source=source, boundary_block_hash=HASH_A, horizon=64,
                           n_windows=40, min_history=100_000)
    assert long["windows"] == [] and long["n_series"] == n
    assert pub.draw_series([d]) == {source: n}
    assert pub.draw_series([{k: v for k, v in d.items() if k != "n_series"}]) is None
    assert pub.draw_series([{**d, "n_series": True}]) is None
    assert pub.draw_series([]) is None
    # the signed public block is the one the deployed schema knows: no new field
    (rec,) = pub.public_record([d])["sources"]
    assert "n_series" not in rec
