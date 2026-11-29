"""Lane D vault credentials, 2026-11-29: the validator's ``HIPPIUS_S3_*`` key
is denied on the private vault bucket (a Hippius key's permissions cannot be
changed), the vault client read no other names, and nothing checked: the
first sign would have been a failed pod fetch when a real entry was judged.

* ``VaultClient`` uses ``CASCADE_LANE_D_VAULT_ACCESS_KEY`` /
  ``CASCADE_LANE_D_VAULT_SECRET_KEY`` when both are set, else the
  ``HIPPIUS_S3_*`` pair as before; a half-set pair refuses;
* ``VaultClient.probe_read`` is one read-only list call with a typed error;
* the validator's inputs loader runs it once and logs
  ``lane_d_vault_unreadable``; it never refuses to load.

No network, no boto3: the S3 client is a fake.
"""
from __future__ import annotations

import logging
import threading

import pytest

HIPPIUS = {"HIPPIUS_S3_ACCESS_KEY": "main-access-AAAA", "HIPPIUS_S3_SECRET_KEY": "main-secret-BBBB"}
VAULT = {"CASCADE_LANE_D_VAULT_ACCESS_KEY": "vault-access-CCCC",
         "CASCADE_LANE_D_VAULT_SECRET_KEY": "vault-secret-DDDD"}
VALUES = (*HIPPIUS.values(), *VAULT.values())
BUCKET = "cascade-lane-d-vault"


def _client(environ):
    from cascade.lane_d.hippius_vault import VaultClient, VaultEndpoint

    return VaultClient(VaultEndpoint("https://s3.invalid", "decentralized", BUCKET),
                       environ=environ)


def _pair(environ):
    c = _client(environ)
    return tuple(environ.get(n) for n in c.credential_env())


class S3Error(Exception):
    """Shaped like botocore's ClientError: the answer is in ``response``."""

    def __init__(self, code, status):
        super().__init__(f"An error occurred ({code}) when calling ListObjectsV2")
        self.response = {"Error": {"Code": code}, "ResponseMetadata": {"HTTPStatusCode": status}}


class FakeS3:
    def __init__(self, fail=None):
        self.fail = fail
        self.calls = []

    def list_objects_v2(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail is not None:
            raise self.fail
        return {"KeyCount": 0}


def _with_s3(monkeypatch, s3, environ=None):
    """A client whose credentials are checked as in production and whose
    boto3 client is ``s3``."""
    from cascade.lane_d import hippius_vault as hv

    def build(self):
        self.credential_env()
        return s3

    monkeypatch.setattr(hv.VaultClient, "_build", build)
    return _client(HIPPIUS if environ is None else environ)


# ── which key pair ────────────────────────────────────────────────────────────


def test_the_vaults_own_pair_wins_when_both_are_set():
    assert _pair({**HIPPIUS, **VAULT}) == ("vault-access-CCCC", "vault-secret-DDDD")
    assert _pair(dict(VAULT)) == ("vault-access-CCCC", "vault-secret-DDDD")


def test_unset_falls_back_to_the_hippius_pair():
    assert _pair(dict(HIPPIUS)) == ("main-access-AAAA", "main-secret-BBBB")
    empty = {**HIPPIUS, **dict.fromkeys(VAULT, "")}
    assert _pair(empty) == ("main-access-AAAA", "main-secret-BBBB"), "empty is unset"


def test_the_chosen_pair_is_what_boto3_gets(monkeypatch):
    boto3 = pytest.importorskip("boto3")
    seen = []
    monkeypatch.setattr(boto3, "client", lambda *a, **k: seen.append(k) or object())
    _client({**HIPPIUS, **VAULT})()
    _client(dict(HIPPIUS))()
    assert [(k["aws_access_key_id"], k["aws_secret_access_key"]) for k in seen] == [
        ("vault-access-CCCC", "vault-secret-DDDD"), ("main-access-AAAA", "main-secret-BBBB")]


@pytest.mark.parametrize("have", sorted(VAULT))
def test_a_half_set_pair_refuses_and_never_falls_back(have):
    (other,) = set(VAULT) - {have}
    c = _client({**HIPPIUS, have: VAULT[have]})
    with pytest.raises(RuntimeError, match="half-set vault credentials") as ei:
        c.credential_env()
    msg = str(ei.value)
    assert have in msg and other in msg
    assert not [v for v in VALUES if v in msg], "a credential value in the error"
    with pytest.raises(RuntimeError, match="half-set"):
        c()  # the client is never built on the HIPPIUS_S3_* pair


def test_no_pair_at_all_names_both_pairs_and_no_value():
    for environ in ({}, {"HIPPIUS_S3_ACCESS_KEY": "main-access-AAAA"}):
        with pytest.raises(RuntimeError, match="missing vault credentials") as ei:
            _client(environ)()
        msg = str(ei.value)
        assert all(name in msg for name in (*HIPPIUS, *VAULT))
        assert not [v for v in VALUES if v in msg]


# ── the read probe ────────────────────────────────────────────────────────────


def test_probe_is_one_list_call_of_one_key(monkeypatch):
    s3 = FakeS3()
    assert _with_s3(monkeypatch, s3).probe_read("lane_d/") is None
    assert s3.calls == [{"Bucket": BUCKET, "Prefix": "lane_d/", "MaxKeys": 1}]


@pytest.mark.parametrize("fail", [S3Error("AccessDenied", 403), S3Error("InvalidAccessKeyId", 403),
                                  S3Error("SignatureDoesNotMatch", 400), S3Error("", 403)])
def test_probe_refused_key_is_denied(monkeypatch, fail):
    from cascade.lane_d.hippius_vault import VaultProbeError

    with pytest.raises(VaultProbeError) as ei:
        _with_s3(monkeypatch, FakeS3(fail), {**HIPPIUS, **VAULT}).probe_read("lane_d/")
    assert ei.value.kind == "denied"
    assert not [v for v in VALUES if v in str(ei.value)]


@pytest.mark.parametrize("fail", [ConnectionError("no route to vault-secret-DDDD"),
                                  TimeoutError("read timed out"), S3Error("InternalError", 500)])
def test_probe_with_no_verdict_is_unavailable(monkeypatch, fail):
    from cascade.lane_d.hippius_vault import VaultProbeError

    with pytest.raises(VaultProbeError) as ei:
        _with_s3(monkeypatch, FakeS3(fail), {**HIPPIUS, **VAULT}).probe_read()
    assert ei.value.kind == "unavailable"
    assert not [v for v in VALUES if v in str(ei.value)], "the exception text is not passed on"


def test_probe_without_usable_credentials_is_typed(monkeypatch):
    from cascade.lane_d.hippius_vault import VaultProbeError

    s3 = FakeS3()
    half = {**HIPPIUS, "CASCADE_LANE_D_VAULT_ACCESS_KEY": "vault-access-CCCC"}
    for environ, needle in (({}, "missing vault credentials"), (half, "half-set")):
        with pytest.raises(VaultProbeError, match=needle) as ei:
            _with_s3(monkeypatch, s3, environ).probe_read()
        assert ei.value.kind == "credentials"
    assert s3.calls == []


# ── the validator's inputs loader ─────────────────────────────────────────────


def _records(caplog, level):
    return [r.getMessage() for r in caplog.records if r.levelno == level
            and r.name == "cascade.validator.lane_d_inputs"]


def test_report_logs_one_error_with_the_code_and_the_names(monkeypatch, caplog):
    from cascade.validator.lane_d_inputs import report_vault_readable

    vault = _with_s3(monkeypatch, FakeS3(S3Error("AccessDenied", 403)))
    with caplog.at_level(logging.INFO):
        assert report_vault_readable(vault, "lane_d/") is False
    (line,) = _records(caplog, logging.ERROR)
    assert line.startswith("lane_d_vault_unreadable: ") and BUCKET in line
    assert "pod fetch" in line and all(name in line for name in (*HIPPIUS, *VAULT))
    assert not [v for v in VALUES if v in caplog.text]


def test_report_missing_credentials_is_the_same_error(monkeypatch, caplog):
    from cascade.validator.lane_d_inputs import report_vault_readable

    with caplog.at_level(logging.INFO):
        assert report_vault_readable(_with_s3(monkeypatch, FakeS3(), {}), "lane_d/") is False
    (line,) = _records(caplog, logging.ERROR)
    assert line.startswith("lane_d_vault_unreadable: ") and "missing vault credentials" in line


@pytest.mark.parametrize("fail", [ConnectionError("down"), S3Error("SlowDown", 503)])
def test_report_network_error_is_a_warning_not_a_verdict(monkeypatch, caplog, fail):
    from cascade.validator.lane_d_inputs import report_vault_readable

    with caplog.at_level(logging.INFO):
        assert report_vault_readable(_with_s3(monkeypatch, FakeS3(fail)), "lane_d/") is False
    assert _records(caplog, logging.ERROR) == []
    (line,) = _records(caplog, logging.WARNING)
    assert line.startswith("lane_d_vault_probe_failed: ") and BUCKET in line


def test_report_never_raises(caplog):
    from cascade.validator.lane_d_inputs import report_vault_readable

    class Broken:
        bucket = BUCKET

        def probe_read(self, prefix):
            raise ValueError("vault-secret-DDDD")

    with caplog.at_level(logging.INFO):
        assert report_vault_readable(Broken(), "lane_d/") is False
    assert "lane_d_vault_probe_failed" in caplog.text and "vault-secret-DDDD" not in caplog.text


def test_report_readable_names_the_pair_in_use(monkeypatch, caplog):
    from cascade.validator.lane_d_inputs import report_vault_readable

    vault = _with_s3(monkeypatch, FakeS3(), {**HIPPIUS, **VAULT})
    with caplog.at_level(logging.INFO):
        assert report_vault_readable(vault, "lane_d/") is True
    assert not _records(caplog, logging.ERROR) and not _records(caplog, logging.WARNING)
    (line,) = _records(caplog, logging.INFO)
    assert "CASCADE_LANE_D_VAULT_ACCESS_KEY" in line and BUCKET in line
    assert not [v for v in VALUES if v in line]


def _inputs_toml(tmp_path):
    keys = {"intake_state_dir": "/i", "pool_pins": "/p.json", "house_pointer": "/h.json",
            "house_signer_ss58": "5x", "eval_hosts": "/e.toml", "eval_cache_dir": "/c",
            "readiness": "/r.json", "t7": "/t.json"}
    p = tmp_path / "inputs.toml"
    p.write_text("".join(f'{k} = "{v}"\n' for k, v in keys.items())
                 + "eval_cache_budget_bytes = 10\n", encoding="utf-8")
    return p


def test_loader_logs_the_error_and_still_returns(cfg, tmp_path, monkeypatch, caplog):
    from cascade.shared.config.lane_d_ops import lane_d_ops_config
    from cascade.validator import lane_d_inputs as m

    ops = lane_d_ops_config(cfg)
    s3 = FakeS3(S3Error("AccessDenied", 403))
    _with_s3(monkeypatch, s3)
    for name, value in HIPPIUS.items():
        monkeypatch.setenv(name, value)
    with caplog.at_level(logging.INFO):
        services = m.load_inputs_services(cfg, _inputs_toml(tmp_path))
    assert {"eval_host", "pool", "bench_host"} <= set(services), "the loader did not return"
    assert s3.calls == [{"Bucket": ops.vault_bucket, "Prefix": f"{ops.vault_prefix}/",
                         "MaxKeys": 1}], "probed once, at load"
    (line,) = _records(caplog, logging.ERROR)
    assert line.startswith("lane_d_vault_unreadable: ") and ops.vault_bucket in line
    assert not [v for v in VALUES if v in caplog.text]


def test_loader_does_not_wait_on_a_gateway_that_never_answers(cfg, tmp_path, monkeypatch):
    from cascade.validator import lane_d_inputs as m

    release = threading.Event()

    class Hung(FakeS3):
        def list_objects_v2(self, **kwargs):
            self.calls.append(kwargs)
            release.wait(30)
            return {}

    s3 = Hung()
    _with_s3(monkeypatch, s3)
    for name, value in HIPPIUS.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(m, "VAULT_PROBE_WAIT_S", 0.05)
    try:
        assert "eval_host" in m.load_inputs_services(cfg, _inputs_toml(tmp_path))
        assert len(s3.calls) == 1
    finally:
        release.set()
        for t in threading.enumerate():
            if t.name == "lane-d-vault-probe":
                t.join(5)
