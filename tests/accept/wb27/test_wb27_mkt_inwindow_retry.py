"""WB27 (#993) validator half, picked onto the validator release line: the
main validator's offloaded MarketCast report run retries IN-WINDOW (2, 5,
then every 10 min until the next boundary) instead of at the next
settlement (3 h). No validator reads a report before a trainer-signed
lane-C manifest records its sha256, so the report bytes are unchanged.
"""

from __future__ import annotations

from types import SimpleNamespace


class _Store:
    def __init__(self):
        self.objs = {}

    def get_text(self, key):
        from cascade.shared.hippius import ObjectNotFound

        if key not in self.objs:
            raise ObjectNotFound(key)
        return self.objs[key]


def test_marketcast_report_publish_retries_in_window(monkeypatch):
    """The main validator's offloaded MarketCast report run that failed (pod
    not up, a session error) retries before the next boundary instead of at
    the next settlement; the report bytes are whatever the run publishes."""
    import cascade.validator.marketcast as mk
    from cascade.validator.marketcast import MarketCastMixin, current_ctx

    now = [1000.0]
    monkeypatch.setattr(mk, "time", SimpleNamespace(time=lambda: now[0]), raising=False)

    class V(MarketCastMixin):
        pass

    v = V()
    v.cfg = None
    store = _Store()
    v._mkt_store = lambda: store
    runs = []

    def remote(todo, holders):
        runs.append([i["round_id"] for i in todo])
        if len(runs) >= 2:                 # the pod came up on the retry
            for i in todo:
                store.objs[current_ctx(None).report_key(i["round_id"])] = "signed-report"
        return 0

    v._mkt_publish_remote = remote
    todo = [{"round_id": "R1", "block": 900}]
    retry_tick = getattr(v, "_mkt_retry_tick", None)
    assert callable(retry_tick), "the in-window MarketCast retry is missing"
    assert v._mkt_publish_async(todo, {}, window_end_block=1800)
    v.__dict__["_mkt_pub_thread"].join(5)
    assert runs == [["R1"]]
    assert not retry_tick(1000)            # backoff: not yet
    now[0] += 120.0
    assert retry_tick(1000)
    v.__dict__["_mkt_pub_thread"].join(5)
    assert runs == [["R1"], ["R1"]]
    assert store.objs == {current_ctx(None).report_key("R1"): "signed-report"}
    now[0] += 3600.0
    assert not retry_tick(1001)            # published: nothing left to retry
    assert runs == [["R1"], ["R1"]]


def test_marketcast_retry_stops_at_the_next_boundary(monkeypatch):
    import cascade.validator.marketcast as mk
    from cascade.validator.marketcast import MarketCastMixin

    now = [1000.0]
    monkeypatch.setattr(mk, "time", SimpleNamespace(time=lambda: now[0]), raising=False)

    class V(MarketCastMixin):
        pass

    v = V()
    v.cfg = None
    store = _Store()
    v._mkt_store = lambda: store
    runs = []
    v._mkt_publish_remote = lambda todo, holders: runs.append(1) or 0
    retry_tick = getattr(v, "_mkt_retry_tick", None)
    assert callable(retry_tick), "the in-window MarketCast retry is missing"
    assert v._mkt_publish_async([{"round_id": "R1", "block": 900}], {},
                                window_end_block=1800)
    v.__dict__["_mkt_pub_thread"].join(5)
    now[0] += 10_000.0
    assert not retry_tick(1800)            # the next boundary: the settlement retries it
    assert runs == [1] and not v.__dict__.get("_mkt_pub_retry")
