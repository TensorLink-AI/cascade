"""Lane B v2 judge pod: the trusted parent fetches pinned public model files
(base model + encoders) at the pinned revision, sha256-checked (box side,
torch-free; the network is faked)."""

from __future__ import annotations

import hashlib
import io

import pytest

from cascade.laneb_arch.config import base_pin_problems
from cascade.laneb_arch.pod_job import ensure_pinned

REV = "a" * 40
BODY = b"pinned bytes"
SHA = hashlib.sha256(BODY).hexdigest()


class _Opener:
    def __init__(self, body=BODY):
        self.body, self.urls = body, []

    def __call__(self, url, timeout):
        self.urls.append(url)
        return io.BytesIO(self.body)


def test_fetches_a_missing_file_at_the_pinned_revision(tmp_path):
    op = _Opener()
    got = ensure_pinned("org/model", REV, {"model.safetensors": SHA}, tmp_path, fetch=True,
                        opener=op)
    assert got == ["model.safetensors"]
    assert op.urls == [f"https://huggingface.co/org/model/resolve/{REV}/model.safetensors"]
    assert (tmp_path / "org__model" / "model.safetensors").read_bytes() == BODY


def test_a_present_pinned_file_is_never_refetched(tmp_path):
    d = tmp_path / "org__model"
    d.mkdir()
    (d / "config.json").write_bytes(BODY)
    op = _Opener()
    assert ensure_pinned("org/model", REV, {"config.json": SHA}, tmp_path, fetch=True,
                         opener=op) == []
    assert op.urls == []


def test_wrong_bytes_are_refused_and_left_nowhere(tmp_path):
    with pytest.raises(ValueError, match="not the pinned sha256"):
        ensure_pinned("org/model", REV, {"config.json": SHA}, tmp_path, fetch=True,
                      opener=_Opener(b"tampered"))
    assert not any((tmp_path / "org__model").iterdir())


def test_a_mismatched_cached_file_is_replaced(tmp_path):
    d = tmp_path / "org__model"
    d.mkdir()
    (d / "config.json").write_bytes(b"stale")
    ensure_pinned("org/model", REV, {"config.json": SHA}, tmp_path, fetch=True, opener=_Opener())
    assert (d / "config.json").read_bytes() == BODY


def test_no_revision_or_fetch_off_fails_closed(tmp_path):
    with pytest.raises(ValueError, match="no 40-hex revision"):
        ensure_pinned("org/model", "main", {"config.json": SHA}, tmp_path, fetch=True,
                      opener=_Opener())
    with pytest.raises(ValueError, match="missing"):
        ensure_pinned("org/model", REV, {"config.json": SHA}, tmp_path, fetch=False)


def test_base_pin_accepts_a_revision_and_refuses_a_branch():
    pin = {"repo": "org/model", "files": {"config.json": SHA}, "revision": REV,
           "runtime": "ghcr.io/x/y@sha256:" + "b" * 64}
    assert base_pin_problems(pin) == []
    assert any("revision" in p for p in base_pin_problems({**pin, "revision": "main"}))
