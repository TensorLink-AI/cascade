"""W3: the intake closes an entry once the validator judged it final.

Live 2026-12-03: ``close()`` had no caller, so every judged entry stayed
``revealed`` and its hotkey's next submit was refused ``409
hotkey_entry_open`` (one lane D submission per hotkey, for life). The intake
now reads the validator's local ``lane_d_state.json`` (``verdict_state_path``,
read-only; off by default) on every refresh tick and closes an open entry
whose (hotkey, digest) holds a final status (``crowned`` / ``lost`` /
``closed``); ``pending`` / ``hold`` stay open. No real sleeps, no torch.
"""

from __future__ import annotations

import json
import os

from .helpers import Env, Miner, checkpoint, digest_of, manifest


def _env(tmp_path) -> Env:
    env = Env(tmp_path)
    env.verdicts = tmp_path / "validator" / "lane_d_state.json"
    env.verdicts.parent.mkdir()
    env.app.verdict_state_path = env.verdicts
    return env


def _write_state(env: Env, entries: dict) -> None:
    """The validator's state as it writes it (canonical JSON); every write
    moves the mtime so the intake sees a change."""
    doc = {"schema": "lane-d-state/1", "boundary": 7, "entries": entries,
           "house": {}, "king": {}, "prior_kings": []}
    env.verdicts.write_text(json.dumps(doc, sort_keys=True, separators=(",", ":")))
    st = env.verdicts.stat()
    bump = getattr(env, "_bump", 0) + 1
    env._bump = bump
    os.utime(env.verdicts, ns=(st.st_atime_ns, st.st_mtime_ns + bump * 1_000_000_000))


def _verdict(hotkey: str, status: str, reason: str) -> dict:
    return {"hotkey": hotkey, "status": status, "reason": reason, "used_windows": [],
            "confirm": None, "frozen_set": None}


def _entered(env: Env, name: str, coldkey: str | None = None) -> tuple[Miner, dict, str]:
    m = Miner(env, name, coldkey=coldkey or f"ck-{name}")
    files = checkpoint(name)
    r = m.enter(files)
    assert r.status == 200, r
    return m, files, digest_of(manifest(files))


def _queue_file(env: Env) -> dict:
    return json.loads((env.state_dir / "lane_d_intake_queue.json").read_text(encoding="utf-8"))


def _file_rec(env: Env, hotkey: str) -> dict:
    (rec,) = [r for r in _queue_file(env)["entries"] if r["hotkey"] == hotkey]
    return rec


def test_lost_and_crowned_close_pending_stays_open(tmp_path):
    env = _env(tmp_path)
    lost, _, d_lost = _entered(env, "vs-lost")
    king, _, d_king = _entered(env, "vs-king")
    gate, _, d_gate = _entered(env, "vs-gate")
    pend, _, d_pend = _entered(env, "vs-pend")
    hold, _, d_hold = _entered(env, "vs-hold")
    _write_state(env, {
        d_lost: _verdict(lost.hotkey, "lost", "lost_duel"),
        d_king: _verdict(king.hotkey, "crowned", "crowned"),
        d_gate: _verdict(gate.hotkey, "closed", "checkpoint_fault"),
        d_pend: _verdict(pend.hotkey, "pending", "before_eval_delay"),
        d_hold: _verdict(hold.hotkey, "hold", "bench_hold"),
    })
    assert env.app.tick() is not None
    assert env.entry(lost.hotkey, d_lost)["state"] == "closed"
    assert env.entry(king.hotkey, d_king)["state"] == "closed"
    assert env.entry(gate.hotkey, d_gate)["state"] == "closed"
    assert env.entry(pend.hotkey, d_pend)["state"] != "closed"
    assert env.entry(hold.hotkey, d_hold)["state"] != "closed"
    # the persisted reason is the validator's
    assert _file_rec(env, lost.hotkey)["closed_reason"] == "lost_duel"
    assert _file_rec(env, king.hotkey)["closed_reason"] == "crowned"
    assert _file_rec(env, gate.hotkey)["closed_reason"] == "checkpoint_fault"
    assert _file_rec(env, pend.hotkey)["closed_reason"] is None


def test_final_statuses_are_the_validators_non_open_statuses():
    from cascade.lane_d.service import FINAL_VERDICT_STATUSES
    from cascade.validator.lane_d_queue import OPEN_STATUSES
    from cascade.validator.lane_d_report import ENTRY_STATUSES

    assert set(FINAL_VERDICT_STATUSES) == set(ENTRY_STATUSES) - set(OPEN_STATUSES)


def test_unknown_digest_and_hotkey_mismatch_are_ignored(tmp_path):
    env = _env(tmp_path)
    m, _, dig = _entered(env, "vs-mis")
    other = Miner(env, "vs-other")
    _write_state(env, {dig: _verdict(other.hotkey, "lost", "lost_duel"),
                       "f" * 64: _verdict(m.hotkey, "lost", "lost_duel")})
    env.app.tick()
    assert env.entry(m.hotkey, dig)["state"] != "closed"


def test_unreadable_or_missing_file_closes_nothing(tmp_path):
    env = _env(tmp_path)
    m, _, dig = _entered(env, "vs-bad")
    env.app.tick()                                    # absent file: no crash
    assert env.entry(m.hotkey, dig)["state"] != "closed"
    good = json.dumps({"schema": "lane-d-state/1",
                       "entries": {dig: _verdict(m.hotkey, "lost", "lost_duel")}})
    for raw in (good[: len(good) // 2], "[]", json.dumps({"schema": "other/1", "entries": {}}),
                json.dumps({"schema": "lane-d-state/1", "entries": []})):
        env.verdicts.write_text(raw)
        assert env.app.sync_verdicts() == []
        assert env.entry(m.hotkey, dig)["state"] != "closed"
    env.verdicts.write_bytes(b"\xff\xfe")
    assert env.app.sync_verdicts() == []
    # then a whole file closes it
    _write_state(env, {dig: _verdict(m.hotkey, "lost", "lost_duel")})
    assert [r["state"] for r in env.app.sync_verdicts()] == ["closed"]


def test_off_by_default(tmp_path):
    env = Env(tmp_path)
    m, _, dig = _entered(env, "vs-off")
    assert env.app.verdict_state_path is None
    env.app.tick()
    assert env.app.sync_verdicts() == []
    assert env.entry(m.hotkey, dig)["state"] != "closed"


def test_closed_hotkey_submits_again_and_rules_still_hold(tmp_path):
    env = _env(tmp_path)
    m, files, dig = _entered(env, "vs-again")
    nxt = checkpoint("vs-again-2")
    r = m.submit(nxt)
    assert r.status == 409 and r.code == "hotkey_entry_open", r
    _write_state(env, {dig: _verdict(m.hotkey, "crowned", "crowned")})
    env.app.tick()
    assert env.entry(m.hotkey, dig)["state"] == "closed"
    # the judged checkpoint itself cannot come back, from anyone
    r = m.submit(files)
    assert r.status == 409 and r.code == "entry_closed", r
    other = Miner(env, "vs-again-other")
    r = other.submit(files)
    assert r.status == 409 and r.code == "digest_owned", r
    # a new checkpoint is accepted, and the crowned row is kept as retired
    r = m.submit(nxt)
    assert r.status == 201, r
    doc = _queue_file(env)
    assert [(x["hotkey"], x["digest"], x["state"], x["closed_reason"])
            for x in doc["retired"]] == [(m.hotkey, dig, "closed", "crowned")]
    # still owned after a restart (the retired rows persist)
    env.restart()
    env.app.verdict_state_path = env.verdicts
    r = other.submit(files)
    assert r.status == 409 and r.code == "digest_owned", r
    # duplicate_weights: another hotkey's open entry's weights are refused
    m.upload(nxt)
    assert m.ready(nxt).status == 200
    copy = checkpoint("vs-again-copy", weights=nxt["weights.safetensors"])
    r = other.submit(copy)
    assert r.status == 409 and r.code == "duplicate_weights", r
    # digest_owned: another hotkey's live digest is refused
    r = other.submit(nxt)
    assert r.status == 409 and r.code == "digest_owned", r


def test_unchanged_file_is_not_reparsed(tmp_path, monkeypatch):
    env = _env(tmp_path)
    a, _, da = _entered(env, "vs-once-a")
    b, _, db = _entered(env, "vs-once-b")
    _write_state(env, {da: _verdict(a.hotkey, "lost", "lost_duel"),
                       db: _verdict(b.hotkey, "pending", "pending_floor")})
    assert len(env.app.sync_verdicts()) == 1
    import json as _json

    from cascade.lane_d import service

    calls = []
    real = _json.loads
    monkeypatch.setattr(service.json, "loads", lambda raw, *k, **kw: (calls.append(1),
                                                                         real(raw, *k, **kw))[1])
    assert env.app.sync_verdicts() == []
    assert calls == []                                 # same file: not read again
    _write_state(env, {da: _verdict(a.hotkey, "lost", "lost_duel"),
                       db: _verdict(b.hotkey, "lost", "gate_regression")})
    closed = env.app.sync_verdicts()
    assert [(r["hotkey"], r["state"]) for r in closed] == [(b.hotkey, "closed")]
    assert _file_rec(env, b.hotkey)["closed_reason"] == "gate_regression"


def test_cli_flag_default_off_and_parsed():
    from cascade.lane_d.main import build_arg_parser

    base = ["--state-dir", "/x", "--chain-toml", "/y"]
    assert build_arg_parser().parse_args(base).validator_lane_d_state is None
    got = build_arg_parser().parse_args(
        [*base, "--validator-lane-d-state", "/root/cascade/lane_d_state.json"])
    assert str(got.validator_lane_d_state) == "/root/cascade/lane_d_state.json"


def test_retired_rows_still_serve_grants_and_licence(tmp_path):
    """A crowned king's row stays readable after its hotkey resubmits: the
    eval host's prefetch grants and the king publish licence fall back to
    ``retired``."""
    from cascade.lane_d.ops_jobs import _licence
    from cascade.validator.lane_d_inputs import VaultGetGrants

    env = _env(tmp_path)
    m, _, dig = _entered(env, "vs-ret")
    _write_state(env, {dig: _verdict(m.hotkey, "crowned", "crowned")})
    env.app.tick()
    assert m.submit(checkpoint("vs-ret-2")).status == 201
    assert all(r["digest"] != dig for r in _queue_file(env)["entries"])
    assert _licence(env.state_dir, dig, m.hotkey) == "MIT"

    class Vault:
        bucket = "b"

        def __call__(self):
            return self

        def generate_presigned_url(self, op, Params, ExpiresIn, HttpMethod):
            return f"https://vault.invalid/{Params['Key']}"

    g = VaultGetGrants(Vault(), vault_prefix="lane-d", intake_state_dir=env.state_dir)(dig)
    assert g is not None and g["hotkey"] == m.hotkey and g["digest"] == dig
    assert sorted(g["files"]) == sorted(_queue_file(env)["retired"][0]["files"])
