"""The lane D settlement step stays light on the box (2026-12-26).

Every lane D settlement logged ``box_budget_exceeded`` (+1.35-2.0 GB RSS
over the 512 MB step budget, peak up to 3.6 GB; an OOM kill on 2026-12-26).
The step itself held, all on the box:

- the public draw over GiftEvalPretrain's 3,356,339 index rows as Python
  tuples and dicts (~1.2 GB per draw, twice per settlement);
- the 177 MB lane D state: each load held its bytes, its text, the parsed
  state and a whole re-serialisation with its encoded copy (~4.6x the
  file), each digest and save a serialisation and its bytes (2x), the
  wiring kept one parsed copy through the settlement, and the SSH settle
  held the request payload, the captured reply, its decoded copy and its
  split lines beside the prior and the posterior state (~5.8x for the
  round trip).

These tests pin the fix at scale-free per-unit bounds on synthetic inputs
(numpy only, no torch): the same outputs as before, byte for byte, at a
fraction of the peak allocation (tracemalloc). At the live state (177 MB)
the step's floor is ~2.7x the state file: its text plus one parsed state
during a ``json.loads`` (load, and the settle reply).
"""

from __future__ import annotations

import hashlib
import json
import random
import subprocess
import sys
import tracemalloc
from types import SimpleNamespace

import pytest

from cascade.eval.lane_d_public_index import (
    PUBLIC_SOURCES,
    assign_ordinals,
    iter_index,
    load_manifest,
    write_index,
)
from cascade.validator import lane_d_public as P
from cascade.validator.lane_d_draw import split_quota

BANDS = ("short", "medium", "long")
HASHES = ("0x" + "ab" * 32, "0x" + "1f" * 32)


def _peak(fn):
    """``(fn(), peak traced bytes above the start)``."""
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        base = tracemalloc.get_traced_memory()[0]
        out = fn()
        return out, tracemalloc.get_traced_memory()[1] - base
    finally:
        tracemalloc.stop()


def _table(raw: bytes) -> int:
    """Bytes of one parse's shared-string table (2027-01-01,
    :func:`cascade.shared.json_stream.shared_strings_hook`): a dict over the
    document's distinct strings, alive only while the parse runs. On the live
    state (81k distinct ids, 2.3M occurrences) ~3 MB; on an all-distinct
    synthetic file it is the whole cost of sharing."""
    seen: set = set()

    def walk(x):
        if isinstance(x, str):
            seen.add(x)
        elif isinstance(x, dict):
            for k, v in x.items():
                seen.add(k)
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(json.loads(raw))
    memo: dict = {}
    for x in seen:
        memo.setdefault(x, x)
    return sys.getsizeof(memo)


def _held(fn) -> int:
    """Traced bytes ``fn()``'s result keeps alive."""
    tracemalloc.start()
    try:
        base = tracemalloc.get_traced_memory()[0]
        out = fn()
        held = tracemalloc.get_traced_memory()[0] - base
        del out
        return held
    finally:
        tracemalloc.stop()


# ── the public draw ─────────────────────────────────────────────────────────


def _reference_draw(index_dir, *, source, boundary_block_hash, horizon,
                    n_windows=P.PUBLIC_WINDOWS_PER_SOURCE, min_history=P.PUBLIC_MIN_HISTORY,
                    bands=None, max_horizon=2048):
    """``draw_public`` as released before 2026-12-26, verbatim (a tuple and a
    band entry per series): the draw the new one must reproduce."""
    spec = PUBLIC_SOURCES[source]
    manifest = load_manifest(index_dir)
    h, m, multi = int(horizon), int(min_history), bool(spec.multi_window)
    seed = P.public_seed(str(boundary_block_hash), source)
    cells: dict = {}
    band_of: dict = {}
    n_series = 0
    for row in iter_index(index_dir):
        n_series += 1
        if bands:
            got = P.series_band(seed, row, bands, min_history=m, max_horizon=int(max_horizon))
            if got is None:
                continue
            band_of[int(row["ordinal"])] = got
        k = P.series_slots(row["length"], band_of.get(int(row["ordinal"]), (None, h))[1], m)
        if k >= 1:
            cells.setdefault(P.cell_of(row), []).append((int(row["ordinal"]), int(row["length"])))

    def h_of(o):
        return band_of[o][1] if bands else h

    caps = {c: (sum(P.series_slots(L, h_of(o), m) for o, L in ms) if multi else len(ms))
            for c, ms in cells.items()}
    quota = split_quota(caps, int(n_windows))
    picks: dict = {}
    for cell in sorted(cells):
        members = sorted(cells[cell])
        length = dict(members)
        remaining, r = int(quota.get(cell, 0)), 1
        while remaining > 0:
            pool = [o for o, L in members
                    if len(picks.get(o, ())) == r - 1 and P.series_slots(L, h_of(o), m) >= r]
            if not pool:
                break
            ranked = sorted(pool, key=lambda o, r=r: (P._hint(seed, "pick", o, r), o))
            for o in ranked[:remaining]:
                cut = P.pick_cut(seed, o, r, length[o], h_of(o), m, multi, picks.get(o, []))
                picks.setdefault(o, []).append(cut)
                remaining -= 1
            if not multi:
                break
            r += 1
    windows = []
    for row in iter_index(index_dir):
        o = int(row["ordinal"])
        for cut in picks.get(o, ()):
            hw = h_of(o)
            windows.append({"window_id": f"{source}:{row['series_id']}:{cut}:h{hw}",
                            "ordinal": o, "series_id": row["series_id"],
                            "dataset": row["dataset"], "family": row["family"],
                            "freq": row["freq"], "cut": int(cut), "h": hw,
                            "length": int(row["length"]), "n_channels": int(row["n_channels"]),
                            **({"band": band_of[o][0]} if bands else {})})
    windows.sort(key=lambda w: w["window_id"])
    return {"source": source, "repo": spec.repo, "revision": spec.revision,
            "index_sha256": manifest["index_sha256"], "files_sha256": manifest["files_sha256"],
            "seed": seed, "boundary_block_hash": str(boundary_block_hash),
            "n_windows": int(n_windows), "horizon": h, "min_history": m,
            "multi_window": multi, "capacity": dict(sorted(caps.items())),
            "quota": dict(sorted(quota.items())), "windows": windows, "n_series": n_series}


FREQS = ("H", "D", "15T", "W", "M", "5T", "Q", "A", "S", "10S", "B")


def _index(tmp_path, source: str, n: int, *, seed: int = 7, long_tail: bool = False):
    """A synthetic index of ``n`` series over many (family, freq) cells, some
    too short for any slot; ``long_tail``: a few very long series (RMISC)."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        ds = f"ds{rng.randrange(40):02d}"
        fam = ds if rng.random() < 0.8 else f"fam{rng.randrange(5)}"
        length = (rng.randrange(50_000, 400_000) if long_tail and rng.random() < 0.02
                  else rng.choice([20, 150, 300, 700, 1500, 4000, 12000, rng.randrange(60, 9000)]))
        rows.append({"series_id": f"{ds}/f#{i}", "dataset": ds, "family": fam,
                     "freq": rng.choice(FREQS), "length": length,
                     "n_channels": rng.choice([1, 1, 1, 2, 7]), "file": f"{ds}/f",
                     "rows": [[i, i + 1]]})
    out = tmp_path / source
    write_index(out, source=source, rows=assign_ordinals(rows), files=[])
    return out


@pytest.mark.parametrize("source,n,long_tail", [("gift_eval_pretrain", 6000, False),
                                                ("rmisc", 1500, True)])
def test_public_draw_is_the_released_draw(tmp_path, source, n, long_tail):
    idx = _index(tmp_path, source, n, long_tail=long_tail)
    for bh in HASHES:
        for bands, horizon, nw in ((BANDS, 64, 5000), (None, 96, 5000), (("short",), 64, 700)):
            kw = {"source": source, "boundary_block_hash": bh, "horizon": horizon,
                  "n_windows": nw, "bands": bands}
            got = P.draw_public(idx, **kw)
            want = _reference_draw(idx, **kw)
            assert json.dumps(got, sort_keys=True) == json.dumps(want, sort_keys=True)
            assert got == want
            assert got["windows"], "the synthetic index must draw something"


def test_public_draw_peak_is_a_fraction_of_the_released_one(tmp_path):
    """Per index row: the released draw held a tuple, two ints and a band
    entry (~330 B traced/row here; ~1.2 GB RSS at the live 3.36M rows), the
    compact one 4 array slots (32 B) and the cell's ranking heap."""
    n = 40_000
    idx = _index(tmp_path, "gift_eval_pretrain", n, seed=11)
    # few windows: the drawn output (the same for both) does not mask the per-row cost
    kw = {"source": "gift_eval_pretrain", "boundary_block_hash": HASHES[0], "horizon": 64,
          "bands": BANDS, "n_windows": 200}
    got, new = _peak(lambda: P.draw_public(idx, **kw))
    want, old = _peak(lambda: _reference_draw(idx, **kw))
    assert got == want
    assert new < 0.4 * old, f"draw peak {new} B is not well under the released {old} B"
    assert new / n < 60, f"{new / n:.0f} B per index row (the live index has 3.36M rows)"


# ── the lane D state: load, digest, save ────────────────────────────────────


def _state_file(tmp_path, n_entries: int = 60, ids: int = 800):
    """A canonical lane D state shaped like the live one (entries holding
    frozen-set and used-window id lists, ~100 B per id)."""
    from cascade.validator.lane_d_report import canonical_json
    from cascade.validator.lane_d_state import STATE_SCHEMA

    rng = random.Random(5)

    def wid():
        return (f"tsforge__feed_{rng.randrange(10**6)}~feed_{rng.randrange(10**4)}.c"
                f"{rng.randrange(4)}:{1795000000 + rng.randrange(10**6)}:h64")

    entries = {}
    for _ in range(n_entries):
        dg = hashlib.sha256(str(rng.random()).encode()).hexdigest()
        entries[dg] = {"coldkey_at_ready": "5G" + "x" * 46, "confirm": None, "context": 4096,
                       "frozen_set": {"embargo_ids": [wid() for _ in range(ids // 4)],
                                      "sources": {f"s{j}": rng.randrange(900) for j in range(20)},
                                      "window_ids": [wid() for _ in range(ids)]},
                       "hotkey": "5F" + "y" * 46, "ready_block": 9800000, "reason": "lost",
                       "reveal_block": 9800001, "reveal_ts": 1798000000, "status": "lost",
                       "used_windows": [wid() for _ in range(ids)]}
    house = {"digest": "b0" * 32, "reveal_ts": 1794914412}
    state = {"boundary": 9808200, "entries": entries, "house": house,
             "king": {**house, "hotkey": None, "house": True}, "king_tenure": 3,
             "prior_kings": [], "schema": STATE_SCHEMA}
    raw = canonical_json(state)
    p = tmp_path / "lane_d_state.json"
    p.write_bytes(raw)
    return p, raw, house


def test_state_load_digest_save_are_byte_identical_and_light(tmp_path):
    from cascade.validator import lane_d_state as S

    p, raw, house = _state_file(tmp_path)
    size = len(raw)
    sha = hashlib.sha256(raw).hexdigest()
    state, load = _peak(lambda: S.load_state(p, house, expect_sha256=sha))
    held = _held(lambda: S.load_state(p, house))             # the parsed state alone
    digest, dig = _peak(lambda: S.state_digest(state))
    out = tmp_path / "saved.json"
    _, save = _peak(lambda: S.save_state(out, state))
    assert digest == sha
    assert out.read_bytes() == raw, "save writes the canonical bytes, byte for byte"
    assert S.load_prior_state(p, house, 9808200, expect_prior_sha256=sha) == state
    # released: bytes + text + state + a whole serialisation + its bytes
    # (~4.6x the file); now the text and the state while parsing, plus the
    # parse's shared-string table (2027-01-01; every id here is distinct)
    assert load < held + 1.15 * size + _table(raw), \
        f"load peak {load} B (state {held} B, file {size} B)"
    # released: a serialisation and its bytes (2x the file); now one piece
    assert dig < 0.1 * size and save < 0.1 * size, (dig, save, size)


def test_state_load_refusals_are_unchanged(tmp_path):
    from cascade.validator import lane_d_state as S

    p, raw, house = _state_file(tmp_path, n_entries=3, ids=20)
    for name, data, code in (("indent.json", raw.replace(b'{"boundary"', b'{ "boundary"', 1),
                              "not_canonical"),
                             ("utf8.json", raw[:-1] + b"\xff}", "bad_json"),
                             ("short.json", raw[:-1], "bad_json"),
                             ("dup.json", raw.replace(b'"boundary":9808200,',
                                                      b'"boundary":9808200,"boundary":1,', 1),
                              "duplicate_key"),
                             ("schema.json", raw.replace(S.STATE_SCHEMA.encode(), b"x/1"),
                              "unknown_schema")):
        q = tmp_path / name
        q.write_bytes(data)
        with pytest.raises(S.LaneDStateError) as ei:
            S.load_state(q, house)
        assert ei.value.code == code, (name, ei.value.code)
    with pytest.raises(S.LaneDStateError) as ei:
        S.load_state(p, house, expect_sha256="0" * 64)
    assert ei.value.code == "state_digest_mismatch"
    state, back = S._read_state_file(p)
    assert back == raw and state == S.load_state(p, house)


def _shared_state_file(tmp_path, n_entries: int = 40, ids: int = 600, pool: int = 900):
    """The live state's shape (2027-01-01): every entry's frozen set and used
    windows are drawn from the SAME pool of window ids (live: 2.3M id strings,
    81k distinct, 28x), so the parse holds each id many times over."""
    from cascade.validator.lane_d_report import canonical_json
    from cascade.validator.lane_d_state import STATE_SCHEMA

    rng = random.Random(9)
    wids = [(f"tsforge__feed_{rng.randrange(10**6)}~feed_{rng.randrange(10**4)}.c"
             f"{rng.randrange(4)}:{1795000000 + rng.randrange(10**6)}:h64") for _ in range(pool)]
    entries = {}
    for _ in range(n_entries):
        dg = hashlib.sha256(str(rng.random()).encode()).hexdigest()
        ws = rng.sample(wids, ids)
        entries[dg] = {"coldkey_at_ready": "5G" + "x" * 46, "confirm": None, "context": 4096,
                       "frozen_set": {"embargo_ids": rng.sample(wids, ids),
                                      "frozen": True, "seed": "s" * 20, "set_sha256": "c" * 64,
                                      "sources": {w: w.split("~")[0] for w in ws[:ids // 2]},
                                      "t_max": 1796000000, "window_ids": ws},
                       "hotkey": "5F" + "y" * 46, "ready_block": 9800000, "reason": "lost_duel",
                       "reveal_block": 9800001, "reveal_ts": 1798000000, "status": "lost",
                       "used_windows": rng.sample(wids, ids // 4)}
    house = {"digest": "b0" * 32, "reveal_ts": 1794914412}
    state = {"boundary": 9845100, "entries": entries, "house": house,
             "king": {**house, "hotkey": None, "house": True}, "king_tenure": 3,
             "prior_kings": [], "schema": STATE_SCHEMA}
    raw = canonical_json(state)
    p = tmp_path / "lane_d_state.json"
    p.write_bytes(raw)
    return p, raw, house


def test_state_parse_shares_window_ids_byte_identical(tmp_path):
    """2027-01-01: the parsed live state was 248 MB held for a 180 MB file, the
    same ids once per entry. Equal strings now share one object: the same
    state (``==``, key order, the canonical bytes, the digest), ~1/4 held."""
    from cascade.validator import lane_d_report as R
    from cascade.validator import lane_d_state as S

    p, raw, house = _shared_state_file(tmp_path)
    sha = hashlib.sha256(raw).hexdigest()
    state = S.load_state(p, house, expect_sha256=sha)
    plain = json.loads(raw)
    assert state == plain
    assert json.dumps(state) == json.dumps(plain), "key order unchanged"
    assert R.canonical_json(state) == raw
    assert S.state_digest(state) == sha
    assert S.load_prior_state(p, house, 9845100, expect_prior_sha256=sha) == plain
    out = tmp_path / "saved.json"
    S.save_state(out, state)
    assert out.read_bytes() == raw
    a, b = list(state["entries"].values())[:2]
    common = set(a["frozen_set"]["window_ids"]) & set(b["frozen_set"]["window_ids"])
    w = next(iter(common))
    assert a["frozen_set"]["window_ids"][a["frozen_set"]["window_ids"].index(w)] is \
        b["frozen_set"]["window_ids"][b["frozen_set"]["window_ids"].index(w)]
    held = _held(lambda: S.load_state(p, house))
    held_plain = _held(lambda: json.loads(raw))
    assert held < 0.35 * held_plain, f"parsed state held {held} B vs {held_plain} B unshared"
    _, load = _peak(lambda: S.load_state(p, house))
    # the floor: the bytes and their text while decoding (2x the file)
    assert load < 2.1 * len(raw), f"load peak {load} B for a {len(raw)} B file"


# ── the SSH settle round trip ───────────────────────────────────────────────

ECHO = ("import sys, shutil; sys.stdout.buffer.write(b'Downloading (chatter)\\r\\n');"
        "shutil.copyfileobj(sys.stdin.buffer, sys.stdout.buffer);"
        "sys.stdout.buffer.write(b'\\n  \\n')")


def _host(monkeypatch, run=None):
    import cascade.trainer.remote as remote
    from cascade.validator.lane_d_inputs import SSHEvalHost

    monkeypatch.setattr(remote, "build_ssh_argv",
                        lambda host, cmd: [sys.executable, "-I", "-c", ECHO])
    host = SSHEvalHost("/nonexistent.toml", cache_dir="/c", budget_bytes=1, contexts=(4096,),
                       pool_root="/p", run=run)
    host._host = SimpleNamespace(name="sim", chain_toml="")
    host.remote_command = lambda *a, **k: "true"
    return host


def test_ssh_settle_spools_both_ways_and_releases_the_prior_state(tmp_path, monkeypatch):
    """The reply here is the request echoed back (the host's posterior state
    is as large as the prior). Released: payload str + bytes, captured
    stdout, its decoded copy and split lines beside the prior state (~5.8x
    the state file with the load); now the reply text and its parse, the
    prior gone once it is on the wire."""
    from cascade.validator import lane_d_state as S
    from cascade.validator.lane_d import plain_json

    p, raw, house = _state_file(tmp_path)
    host = _host(monkeypatch)

    def round_trip():
        judge = {"state": plain_json(S.load_state(p, house), "state")}
        reply = host.settle({"need": {"a" * 64: 4096}, "judge": judge})
        assert "state" not in judge, "the prior state is released once spooled"
        return reply

    reply, peak = _peak(round_trip)
    held = _held(lambda: S.load_state(p, house))
    assert reply["judge"]["state"] == S.load_state(p, house)
    assert reply["grants"] == {"a" * 64: None}
    # + the reply parse's shared-string table (2027-01-01; all ids distinct)
    assert peak < held + 1.3 * len(raw) + _table(raw), (peak, held, len(raw))


def test_ssh_settle_reply_shares_the_posterior_states_strings(tmp_path, monkeypatch):
    """2027-01-01: the settle reply carries the posterior state; its parse now
    shares equal strings (the hook-less parse's object, ~1/4 held)."""
    from cascade.validator import lane_d_state as S
    from cascade.validator.lane_d import plain_json

    p, raw, house = _shared_state_file(tmp_path)
    host = _host(monkeypatch)
    prior = plain_json(S.load_state(p, house), "state")
    want = json.loads(json.dumps({"need": {"a" * 64: 4096}, "judge": {"state": prior},
                                  "grants": {"a" * 64: None}}, sort_keys=True))

    reply = host.settle({"need": {"a" * 64: 4096},
                         "judge": {"state": plain_json(S.load_state(p, house), "state")}})
    assert reply == want and json.dumps(reply) == json.dumps(want)
    held = _held(lambda: host.settle({"need": {"a" * 64: 4096},
                                      "judge": {"state": json.loads(raw)}})["judge"])
    held_plain = _held(lambda: json.loads(raw))
    assert held < 0.5 * held_plain, (held, held_plain)


def test_ssh_settle_sends_the_same_bytes_to_an_injected_run(monkeypatch):
    seen = {}

    def run(argv, *, input, capture_output, timeout, check):
        seen["input"] = input
        out = subprocess.run(argv, input=input, capture_output=True, check=False)
        return SimpleNamespace(returncode=0, stdout=out.stdout, stderr=b"")

    host = _host(monkeypatch, run=run)
    req = {"need": {"b" * 64: 8192}, "judge": {"state": {"x": [1.5, "é", None]}}, "z": (1, 2)}
    want = json.dumps({**req, "grants": {"b" * 64: None}}, sort_keys=True).encode("utf-8")
    reply = host.settle(req)
    assert seen["input"] == want
    assert reply == json.loads(want)


def test_last_output_line_is_the_splitlines_rule():
    from cascade.validator.lane_d_inputs import last_output_line

    def ref(text):
        lines = [ln for ln in text.splitlines() if ln.strip()]
        return lines[-1] if lines else None

    rng = random.Random(3)
    alphabet = ["a", "{", "}", " ", "\t", "\n", "\r", "\r\n", "\x0b", "\x0c", "\x1c", "\x1d",
                "\x1e", "\x85", " ", " ", " ", "　", "é", '"x":1']
    for _ in range(3000):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randrange(12)))
        assert last_output_line(text) == ref(text), repr(text)
    for cp in range(0x3100):            # every whitespace and line-break rule
        text = "x\n" + chr(cp) + "\n" + chr(cp)
        assert last_output_line(text) == ref(text), cp


# ── the worker hands freed heap back after every step ───────────────────────


def test_worker_trims_the_heap_after_each_step(monkeypatch):
    from cascade.shared import rss_budget
    from cascade.validator import offthread_worker as W

    calls = []
    monkeypatch.setattr(W, "release_free_heap", lambda: calls.append(1) or True)

    def step(b):
        if b == 2:
            raise RuntimeError("boom")

    w = W.LaneDWorker(step, rss_probe=lambda: 1, rss_interval=0.01)
    for b in (1, 2):
        assert w.submit(b)
        assert w.join(5.0)
    assert len(calls) == 2, "trimmed after a completed step and after a failed one"
    assert isinstance(rss_budget.release_free_heap(), bool)
