"""cascade.funding.intake: wire contract, auth gate, and key custody."""

from __future__ import annotations

import hashlib
import json
import threading
import time
import urllib.error
import urllib.request
from types import SimpleNamespace

import pytest

from cascade.funding.intake import (
    FundingIntake,
    canonical_fund_message,
)
from cascade.funding.queue import FundedQueue
from cascade.funding.vault import PayerKeyVault

HK = "5FakeHotkeyAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
REF = "cascade-gen-abc123@sha256:" + "a" * 64


class FakeClock:
    def __init__(self, t: float = 1_000_000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def make_intake(tmp_path, *, require_signature=False, verify=None,
                resolve=lambda hk, ref: 500, clock=None):
    clock = clock or FakeClock()
    return FundingIntake(
        FundedQueue(tmp_path / "queue.json", clock=clock),
        PayerKeyVault(dir=None, clock=clock),
        resolve_reveal=resolve,
        require_signature=require_signature,
        verify=verify or (lambda hk, msg, sig: False),
        clock=clock,
    ), clock


# ── behaviour, no HTTP ───────────────────────────────────────────────────────


def test_fund_happy_path_queues_and_vaults(tmp_path):
    intake, _ = make_intake(tmp_path)
    status, body = intake.fund({
        "X-Miner-Hotkey": HK, "X-Commit-Ref": REF, "X-Lium-Api-Key": "sk-live",
    })
    assert (status, body["status"]) == (202, "queued")
    assert intake.queue.get(HK).reveal_block == 500
    assert intake.vault.get(HK) == "sk-live"
    # Idempotent re-fund: 200, and the vault key is refreshed, not dropped.
    status, body = intake.fund({
        "X-Miner-Hotkey": HK, "X-Commit-Ref": REF, "X-Lium-Api-Key": "sk-live-2",
    })
    assert (status, body["status"]) == (200, "already-queued")
    assert intake.vault.get(HK) == "sk-live-2"


@pytest.mark.parametrize("headers,code", [
    ({"X-Commit-Ref": REF, "X-Lium-Api-Key": "sk"}, "missing_hotkey"),
    ({"X-Miner-Hotkey": HK, "X-Lium-Api-Key": "sk"}, "missing_ref"),
    ({"X-Miner-Hotkey": HK, "X-Commit-Ref": REF}, "missing_lium_api_key"),
])
def test_fund_fail_closed_codes(tmp_path, headers, code):
    intake, _ = make_intake(tmp_path)
    status, body = intake.fund(headers)
    assert status == 400 and body["code"] == code


def test_fund_unrevealed_ref_is_403(tmp_path):
    intake, _ = make_intake(tmp_path, resolve=lambda hk, ref: None)
    status, body = intake.fund({
        "X-Miner-Hotkey": HK, "X-Commit-Ref": REF, "X-Lium-Api-Key": "sk",
    })
    assert status == 403 and body["code"] == "not_revealed"
    assert intake.vault.get(HK) is None      # a refused fund stores nothing


def test_signature_gate(tmp_path):
    clock = FakeClock()
    seen = {}

    def verify(hotkey, msg, sig):
        seen["msg"] = msg
        return sig == "beef"

    intake, _ = make_intake(tmp_path, require_signature=True, verify=verify, clock=clock)
    base = {"X-Miner-Hotkey": HK, "X-Commit-Ref": REF, "X-Lium-Api-Key": "sk",
            "X-Timestamp": str(int(clock.t))}
    status, body = intake.fund({**base, "X-Signature": "dead"})
    assert (status, body["code"]) == (400, "bad_signature")
    status, body = intake.fund({**base, "X-Signature": "beef"})
    assert status == 202
    # v2 message binds the key header's sha256 — an on-path replay can no
    # longer attach or swap a key without breaking the signature.
    key_digest = hashlib.sha256(b"sk").hexdigest()
    assert seen["msg"] == canonical_fund_message(
        "fund", HK, REF, str(int(clock.t)), key_digest)
    # Stale timestamp rejected even with a "valid" signature.
    stale = {**base, "X-Timestamp": str(int(clock.t) - 3600), "X-Signature": "beef"}
    status, body = intake.fund(stale)
    assert (status, body["code"]) == (400, "stale_timestamp")
    # NaN parses as a float but must not read as fresh — the eternal-replay
    # token (review 2026-09-02).
    nan = {**base, "X-Timestamp": "nan", "X-Signature": "beef"}
    status, body = intake.fund(nan)
    assert (status, body["code"]) == (400, "stale_timestamp")


def test_replayed_timestamp_refused(tmp_path):
    clock = FakeClock()
    intake, _ = make_intake(tmp_path, require_signature=True,
                            verify=lambda hk, msg, sig: sig == "beef", clock=clock)
    base = {"X-Miner-Hotkey": HK, "X-Commit-Ref": REF, "X-Lium-Api-Key": "sk",
            "X-Timestamp": str(int(clock.t)), "X-Signature": "beef"}
    assert intake.fund(base)[0] == 202
    # The identical verified request replays inside the freshness window →
    # refused: timestamps are strictly increasing per (action, hotkey).
    status, body = intake.fund(base)
    assert (status, body["code"]) == (409, "replayed_timestamp")
    # A re-signed request with a newer timestamp goes through.
    clock.t += 5
    newer = {**base, "X-Timestamp": str(int(clock.t))}
    assert intake.fund(newer)[0] == 200      # already-queued (idempotent re-fund)
    # The floor is per-action: the same timestamp is fine for withdraw.
    wd = {"X-Miner-Hotkey": HK, "X-Commit-Ref": REF,
          "X-Timestamp": str(int(clock.t)), "X-Signature": "beef"}
    assert intake.withdraw(wd)[0] == 200


def test_registration_gate(tmp_path):
    registered = {"answer": False}
    intake, _ = make_intake(tmp_path)
    intake.resolve_registered = lambda hk: registered["answer"]
    headers = {"X-Miner-Hotkey": HK, "X-Commit-Ref": REF, "X-Lium-Api-Key": "sk"}
    status, body = intake.fund(headers)
    assert (status, body["code"]) == (403, "not_registered")
    assert intake.vault.get(HK) is None      # nothing vaulted on refusal
    registered["answer"] = None              # oracle has no chain view yet
    status, body = intake.fund(headers)
    assert (status, body["code"]) == (503, "registration_unavailable")
    registered["answer"] = True
    assert intake.fund(headers)[0] == 202


def test_withdraw_lifecycle(tmp_path):
    intake, _ = make_intake(tmp_path)
    headers = {"X-Miner-Hotkey": HK, "X-Commit-Ref": REF, "X-Lium-Api-Key": "sk"}
    intake.fund(headers)
    status, body = intake.withdraw({"X-Miner-Hotkey": HK, "X-Commit-Ref": REF})
    assert (status, body["status"]) == (200, "withdrawn")
    assert intake.vault.get(HK) is None      # withdrawing forgets the key
    # A second withdraw has no live entry left: it still (idempotently)
    # honors the key-custody half instead of 409ing (review 2026-09-02).
    status, body = intake.withdraw({"X-Miner-Hotkey": HK, "X-Commit-Ref": REF})
    assert (status, body["status"]) == (200, "key-forgotten")


def test_withdraw_in_round_keeps_key_but_terminal_forgets_it(tmp_path):
    intake, _ = make_intake(tmp_path)
    headers = {"X-Miner-Hotkey": HK, "X-Commit-Ref": REF, "X-Lium-Api-Key": "sk"}
    intake.fund(headers)
    assert intake.queue.mark_in_round([HK])  # teardown still needs the key
    status, body = intake.withdraw({"X-Miner-Hotkey": HK, "X-Commit-Ref": REF})
    assert (status, body["code"]) == (409, "not_queued")
    assert intake.vault.get(HK) == "sk"
    intake.queue.mark_done(HK)               # terminal: no teardown claim remains
    status, body = intake.withdraw({"X-Miner-Hotkey": HK, "X-Commit-Ref": REF})
    assert (status, body["status"]) == (200, "key-forgotten")
    assert intake.vault.get(HK) is None


def test_canonical_message_rejects_unknown_action():
    with pytest.raises(ValueError):
        canonical_fund_message("steal", HK, REF, "0")


# ── over real HTTP ───────────────────────────────────────────────────────────


@pytest.fixture()
def live_server(tmp_path):
    intake, _ = make_intake(tmp_path)
    server = intake.make_server("127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield intake, f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def _request(url, method="GET", headers=None):
    req = urllib.request.Request(url, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def _raw_post(base, path, extra_headers):
    """Send a hand-built POST (for headers urllib refuses, like a bad length)."""
    import socket
    from urllib.parse import urlsplit

    parts = urlsplit(base)
    host, port = parts.hostname, parts.port
    lines = [f"POST {path} HTTP/1.1", f"Host: {host}:{port}", "Connection: close"]
    lines += extra_headers
    raw = ("\r\n".join(lines) + "\r\n\r\n").encode()
    with socket.create_connection((host, port), timeout=5) as s:
        s.sendall(raw)
        buf = b""
        while True:
            chunk = s.recv(4096)
            if not chunk:
                break
            buf += chunk
    status_line = buf.split(b"\r\n", 1)[0].decode()
    return int(status_line.split()[1])


def test_negative_content_length_is_rejected_not_an_unbounded_read(live_server):
    # A negative Content-Length must be a clean 400, never rfile.read(-1)
    # (read-to-EOF past the cap) and never an uncaught int() ValueError that
    # kills the connection with no reply (review 2026-08-29).
    _, base = live_server
    assert _raw_post(base, "/v1/submit", ["Content-Length: -1"]) == 400
    assert _raw_post(base, "/v1/fund", ["Content-Length: -1"]) == 400
    assert _raw_post(base, "/v1/submit", ["Content-Length: not-a-number"]) == 400


def test_http_fund_and_queue_feed(live_server):
    intake, base = live_server
    status, body = _request(f"{base}/health")
    assert (status, body["status"]) == (200, "ok")
    status, body = _request(f"{base}/v1/fund", method="POST", headers={
        "X-Miner-Hotkey": HK, "X-Commit-Ref": REF, "X-Lium-Api-Key": "sk-live",
    })
    assert (status, body["status"]) == (202, "queued")
    status, body = _request(f"{base}/v1/queue")
    assert status == 200 and body["queued_depth"] == 1
    assert "sk-live" not in json.dumps(body)   # the feed never carries keys
    status, body = _request(f"{base}/v1/fund", method="POST", headers={
        "X-Miner-Hotkey": HK, "X-Commit-Ref": REF,
    })
    assert (status, body["code"]) == (400, "missing_lium_api_key")
    status, body = _request(f"{base}/nope", method="POST")
    assert status == 404


# ── DoS backstops: socket timeout + bounded concurrency ──────────────────────


def _connect(base):
    import socket
    from urllib.parse import urlsplit

    parts = urlsplit(base)
    return socket.create_connection((parts.hostname, parts.port), timeout=5)


def _serve(intake, **server_kw):
    server = intake.make_server("127.0.0.1", 0, **server_kw)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def test_slowloris_connection_is_closed_not_parked_forever(tmp_path):
    # A client dribbling half a request must lose its connection after
    # request_timeout_s — the stdlib default is NO socket timeout, i.e. a
    # permanently pinned handler thread per slow client.
    intake, _ = make_intake(tmp_path)
    server, base = _serve(intake, request_timeout_s=0.3)
    try:
        with _connect(base) as s:
            s.settimeout(5)
            s.sendall(b"GET /health HTTP/1.1\r\nHost: x\r\nX-Drib")  # …stall
            t0 = time.monotonic()
            try:
                data = s.recv(4096)
            except OSError:
                data = b""
            assert data == b""                      # server hung up on us
            assert time.monotonic() - t0 < 4.0      # promptly, not never
        status, body = _request(f"{base}/health")   # thread was reclaimed
        assert (status, body["status"]) == (200, "ok")
    finally:
        server.shutdown()
        server.server_close()


def test_reaped_connection_returns_its_per_ip_slot(tmp_path):
    # 2026-12-30: the deadline reaper popped the connection's _live entry, so
    # the handler's _release no longer knew the ip and never returned the
    # per-ip slot. Behind Caddy every client is 127.0.0.1: after
    # per_ip_connections reaps, every request was a 429 until a restart.
    intake, _ = make_intake(tmp_path)
    server, base = _serve(intake, per_ip_connections=1, request_deadline_s=0.5,
                          request_timeout_s=30.0)
    try:
        with _connect(base) as s:
            s.settimeout(15)
            s.sendall(b"GET /health HTTP/1.1\r\nHost: x\r\nX-Drib")  # …stall
            try:
                data = s.recv(4096)                 # the reaper hangs up (~5 s)
            except OSError:
                data = b""
            assert data == b""
        status = None
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                status, _body = _request(f"{base}/health")
            except OSError:
                status = None
            if status == 200:
                break
            time.sleep(0.05)
        assert status == 200                        # not a permanent 429
        assert server._reaped == set()              # the reaped key was released
    finally:
        server.shutdown()
        server.server_close()


def test_connection_flood_gets_fast_503_and_the_cap_recovers(tmp_path):
    intake, _ = make_intake(tmp_path)
    server, base = _serve(intake, max_connections=2, request_timeout_s=5.0)
    try:
        # Two idle connections pin both handler slots (a slot is taken at
        # accept, before any bytes arrive — that is exactly the flood shape).
        holders = [_connect(base) for _ in range(2)]
        deadline = time.monotonic() + 5
        while server._slots._value > 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert server._slots._value == 0

        # The third connection gets an immediate 503, not a queued thread.
        with _connect(base) as s3:
            s3.settimeout(5)
            s3.sendall(b"GET /health HTTP/1.1\r\nHost: x\r\n\r\n")
            buf = b""
            while True:
                chunk = s3.recv(4096)
                if not chunk:
                    break
                buf += chunk
        assert buf.startswith(b"HTTP/1.1 503")
        assert b"Retry-After" in buf and b"overloaded" in buf

        # Releasing the holders frees the slots and service resumes.
        for h in holders:
            h.close()
        status = None
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                status, _body = _request(f"{base}/health")
                if status == 200:
                    break
            except OSError:
                pass
            time.sleep(0.05)
        assert status == 200
    finally:
        server.shutdown()
        server.server_close()


# ── ChainRevealResolver: the reveal poll runs under a deadline ───────────────

# The resolver round-trips refs through the real commit grammar, which wants
# a full Hub ``owner/name@sha256:…`` ref (unlike the header-plumbing tests
# above, where REF is opaque).
HUB_REF = "miner/gen-abc@sha256:" + "a" * 64


def _commitment(hotkey, ref, block):
    from cascade.interface.validation import format_commit

    return SimpleNamespace(hotkey=hotkey, payload=format_commit(ref),
                           commit_block=block)


def test_resolver_resolves_caches_and_refuses_foreign_refs():
    from cascade.funding.main import ChainRevealResolver

    calls = []

    def poll_commitments(include_history=True):
        calls.append(1)
        return [_commitment(HK, HUB_REF, 42)]

    r = ChainRevealResolver(SimpleNamespace(poll_commitments=poll_commitments),
                            cache_seconds=60.0, deadline_seconds=5.0)
    assert r(HK, HUB_REF) == 42
    assert r(HK, "other-repo@sha256:" + "b" * 64) is None
    assert r("5SomeoneElse", HUB_REF) is None
    assert len(calls) == 1                      # served from the cache


def test_resolver_deadline_serves_stale_and_never_stacks_polls():
    from cascade.funding.main import ChainRevealResolver

    started = []
    release = threading.Event()

    def poll_commitments(include_history=True):
        started.append(threading.current_thread())
        release.wait(10)
        return [_commitment(HK, HUB_REF, 42)]

    r = ChainRevealResolver(SimpleNamespace(poll_commitments=poll_commitments),
                            cache_seconds=0.0, deadline_seconds=0.05)
    t0 = time.monotonic()
    assert r(HK, HUB_REF) is None          # deadline hit → stale (empty) table
    assert time.monotonic() - t0 < 2.0  # …and the caller was NOT pinned
    assert r(HK, HUB_REF) is None          # a second call must not stack a poll
    assert len(started) == 1           # on the one still hung
    release.set()                      # the hung poll finally finishes…
    started[0].join(5)
    assert r(HK, HUB_REF) == 42            # …and the next refresh harvests it


def test_resolver_poll_error_reaches_the_caller():
    from cascade.funding.main import ChainRevealResolver

    def boom(include_history=True):
        raise RuntimeError("substrate down")

    r = ChainRevealResolver(SimpleNamespace(poll_commitments=boom),
                            cache_seconds=60.0, deadline_seconds=5.0)
    with pytest.raises(RuntimeError, match="substrate down"):
        r(HK, HUB_REF)


# ── per-IP limiter (review 2026-09-02) ──────────────────────────────────────


def test_per_ip_limiter_windows_and_connection_caps():
    from cascade.funding.intake import PerIpLimiter

    clock = FakeClock()
    lim = PerIpLimiter(rpm=2, max_connections=1, clock=clock)
    assert lim.allow_request("1.1.1.1") and lim.allow_request("1.1.1.1")
    assert not lim.allow_request("1.1.1.1")          # third in the window
    assert lim.allow_request("2.2.2.2")              # other IPs unaffected
    clock.t += 61
    assert lim.allow_request("1.1.1.1")              # window rolled
    assert lim.connection_open("3.3.3.3") and not lim.connection_open("3.3.3.3")
    lim.connection_close("3.3.3.3")
    assert lim.connection_open("3.3.3.3")
    assert PerIpLimiter(rpm=0).allow_request("x")     # 0 = off


def test_http_per_ip_rate_limit_returns_429(tmp_path):
    intake, _ = make_intake(tmp_path)
    server = intake.make_server("127.0.0.1", 0, per_ip_rpm=2, per_ip_connections=8)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        codes = []
        for _ in range(3):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/queue", timeout=5) as r:
                    codes.append(r.status)
            except urllib.error.HTTPError as e:
                codes.append(e.code)
                assert json.loads(e.read())["code"] == "rate_limited"
        assert codes == [200, 200, 429]
        # /health is exempt so probes keep working under a flood.
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            assert r.status == 200
    finally:
        server.shutdown()
        server.server_close()


# ── money safety III (2026-11-04, 5GhPUmHV): the key goes with the POD ───────


def test_withdraw_during_a_live_phase_keeps_the_key(tmp_path):
    """A leg in a live phase (harvesting here) has a pod on the miner's key:
    withdraw is refused whatever the status says, and the key stays."""
    intake, _ = make_intake(tmp_path)
    headers = {"X-Miner-Hotkey": HK, "X-Commit-Ref": REF, "X-Lium-Api-Key": "sk"}
    intake.fund(headers)
    assert intake.queue.mark_in_flight(HK, REF, target_boundary=9000, era_index=1,
                                       started_block=100)
    e = intake.queue.get(HK)
    intake.queue.set_phase(HK, "harvesting", expect_ref=REF, expect_started_block=e.started_block,
                           expect_funded_at=e.funded_at, expect_attempt_id=e.attempt_id)
    assert intake.queue.get(HK).phase == "harvesting"
    status, body = intake.withdraw({"X-Miner-Hotkey": HK, "X-Commit-Ref": REF})
    assert status == 409 and body["code"] == "not_queued"
    assert "harvesting" in body["message"]
    assert intake.vault.get(HK) == "sk"


def test_withdraw_keeps_the_key_while_a_pod_is_on_the_ledger(tmp_path):
    """Queued again after a kept-pod fault, the entry may be withdrawn — but
    the key is retained while the funded ledger still carries a pod on it;
    once the pod is torn down the next withdraw forgets the key."""
    live = {"pods": {HK}}
    intake, _ = make_intake(tmp_path)
    intake.pod_live = lambda hk: hk in live["pods"]
    headers = {"X-Miner-Hotkey": HK, "X-Commit-Ref": REF, "X-Lium-Api-Key": "sk"}
    intake.fund(headers)
    status, body = intake.withdraw({"X-Miner-Hotkey": HK, "X-Commit-Ref": REF})
    assert (status, body["status"], body["key"]) == (200, "withdrawn", "retained-until-teardown")
    assert intake.vault.get(HK) == "sk"
    # still live: the no-entry path retains it too
    status, body = intake.withdraw({"X-Miner-Hotkey": HK, "X-Commit-Ref": REF})
    assert (status, body["status"]) == (200, "key-retained")
    assert intake.vault.get(HK) == "sk"
    live["pods"].clear()                      # the trainer tore the pod down
    status, body = intake.withdraw({"X-Miner-Hotkey": HK, "X-Commit-Ref": REF})
    assert (status, body["status"]) == (200, "key-forgotten")
    assert intake.vault.get(HK) is None


def test_withdraw_fails_closed_when_the_ledger_is_unreadable(tmp_path):
    intake, _ = make_intake(tmp_path)

    def boom(hk):
        raise OSError("ledger torn")

    intake.pod_live = boom
    headers = {"X-Miner-Hotkey": HK, "X-Commit-Ref": REF, "X-Lium-Api-Key": "sk"}
    intake.fund(headers)
    status, body = intake.withdraw({"X-Miner-Hotkey": HK, "X-Commit-Ref": REF})
    assert (status, body["key"]) == (200, "retained-until-teardown")
    assert intake.vault.get(HK) == "sk"


def test_ledger_pod_live_reads_the_trainer_ledger(tmp_path):
    import json

    from cascade.funding.main import ledger_pod_live

    path = tmp_path / "funded_pods.json"
    live = ledger_pod_live(path)
    assert live(HK) is False                       # absent ledger: no pod
    path.write_text(json.dumps([{"instance_id": "p-0", "payer_hotkey": HK},
                                {"instance_id": "p-1", "payer_hotkey": "5Other"}]))
    assert live(HK) is True and live("5Nobody") is False


def test_withdraw_clears_a_parked_operator_request(tmp_path):
    from cascade.funding.main import withdrawn_clears_approvals
    from cascade.funding.operator_approvals import APPROVALS_FILE, OperatorApprovals

    qpath = tmp_path / "funded_queue.json"
    approvals = OperatorApprovals(tmp_path / APPROVALS_FILE)
    approvals.request("funded_queue.json", HK, ref=REF, attempt_id="a1", kind="spend_cap_make_good",
                      projected_cost_usd=89.38, funded_at=1.0)
    assert approvals.get("funded_queue.json", HK)["state"] == "pending"
    intake, _ = make_intake(tmp_path)
    intake.queue = __import__("cascade.funding.queue", fromlist=["FundedQueue"]).FundedQueue(qpath)
    intake.on_withdrawn = withdrawn_clears_approvals(qpath)
    intake.fund({"X-Miner-Hotkey": HK, "X-Commit-Ref": REF, "X-Lium-Api-Key": "sk"})
    status, body = intake.withdraw({"X-Miner-Hotkey": HK, "X-Commit-Ref": REF})
    assert (status, body["status"]) == (200, "withdrawn")
    assert approvals.get("funded_queue.json", HK) is None
