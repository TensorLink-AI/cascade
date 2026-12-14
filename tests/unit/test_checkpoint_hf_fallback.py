"""Checkpoint-upload Hub→HF fallback — the training path's counterpart to the
miner's ``cascade deploy --hf-repo``. When the Hippius Hub is down, the trainer
mirrors a trained checkpoint to a HuggingFace **model** repo and returns an
``hf:`` ref the validator's ``fetch_from_hub`` already handles, instead of
aborting the round on the checkpoint upload."""

from __future__ import annotations

import types

import pytest

from cascade.shared.hippius import (
    HubRef,
    HubUpload,
    StorageError,
    upload_dir_to_hub_or_hf,
)
from cascade.trainer.loop import TrainerRunner


@pytest.fixture(autouse=True)
def _no_hippius_key(monkeypatch):
    """These tests exercise the OCI -> HF order: no Hippius Hub key in the env
    (the hip_ path is tested below with the key set explicitly)."""
    monkeypatch.delenv("HIPPIUS_HF_TOKEN", raising=False)


def _hub_up(repo):
    return HubUpload(ref=HubRef(repo, "sha256:" + "aa" * 32), size_bytes=10)


def _hf_up(repo, sha="bb"):
    return HubUpload(ref=HubRef(repo, "hf:" + sha * 20), size_bytes=20)


# ── upload_dir_to_hub_or_hf: Hub-first, HF only on outage ────────────────────


def test_hub_success_never_touches_hf(monkeypatch):
    import cascade.shared.hippius as hip

    def _boom_hf(*a, **k):
        raise AssertionError("HF must not be touched when the Hub succeeds")

    monkeypatch.setattr(hip, "upload_dir_to_hub", lambda ld, repo, hub: _hub_up(repo))
    monkeypatch.setattr(hip, "upload_dir_to_hf", _boom_hf)
    up = upload_dir_to_hub_or_hf("d", "cascade/ckpt-r1-king-toto2-4m", None,
                                 hf_repo="ns/ckpt-r1-king-toto2-4m")
    assert up.ref.digest == "sha256:" + "aa" * 32          # the content-addressed Hub ref


def test_hub_outage_falls_back_to_hf(monkeypatch):
    import cascade.shared.hippius as hip

    def _down(ld, repo, hub):
        raise StorageError("upload of d to cascade/ckpt failed after 4 attempt(s): hub 503")

    seen = {}

    def _hf(ld, repo, *, token=None, private=False, endpoint=None):
        seen["repo"], seen["token"], seen["private"] = repo, token, private
        return _hf_up(repo)

    monkeypatch.setattr(hip, "upload_dir_to_hub", _down)
    monkeypatch.setattr(hip, "upload_dir_to_hf", _hf)
    up = upload_dir_to_hub_or_hf("d", "cascade/ckpt-r1-king-toto2-4m", None,
                                 hf_repo="ns/ckpt-r1-king-toto2-4m", hf_token="tok")
    assert up.ref.digest == "hf:" + "bb" * 20              # the hf: fallback ref
    assert seen["repo"] == "ns/ckpt-r1-king-toto2-4m"      # mirrored to the given HF repo
    assert seen["token"] == "tok"
    assert seen["private"] is True                         # a checkpoint mirror is never public


def test_hub_outage_without_hf_repo_reraises(monkeypatch):
    import cascade.shared.hippius as hip

    def _down(ld, repo, hub):
        raise StorageError("hub down")

    monkeypatch.setattr(hip, "upload_dir_to_hub", _down)
    monkeypatch.setattr(hip, "upload_dir_to_hf",
                        lambda *a, **k: pytest.fail("no hf_repo ⇒ must not mirror off-Hub"))
    with pytest.raises(StorageError, match="hub down"):
        upload_dir_to_hub_or_hf("d", "cascade/ckpt-r1-king-toto2-4m", None, hf_repo=None)


# ── TrainerRunner._hf_ckpt_repo: derive the fallback repo from hf_backup_repo ─


def _stub(hf_backup_repo):
    return types.SimpleNamespace(
        cfg=types.SimpleNamespace(storage=types.SimpleNamespace(hf_backup_repo=hf_backup_repo))
    )


def test_hf_ckpt_repo_reuses_backup_namespace_keeps_basename():
    got = TrainerRunner._hf_ckpt_repo(
        _stub("tensorlink-dev/cascade-testnet-mirror"), "cascade/ckpt-r99-king-toto2-4m"
    )
    assert got == "tensorlink-dev/ckpt-r99-king-toto2-4m"


def test_hf_ckpt_repo_none_when_backup_unset_or_bare():
    assert TrainerRunner._hf_ckpt_repo(_stub(""), "cascade/ckpt-r1-king-toto2-4m") is None
    assert TrainerRunner._hf_ckpt_repo(_stub("no-slash"), "cascade/ckpt-r1-king-toto2-4m") is None


# ── 2026-12-14: the Hippius Hub takes models only over huggingface_hub ───────


def test_hippius_key_pushes_private_to_the_hippius_hub_first(monkeypatch):
    import cascade.shared.hippius as hip

    monkeypatch.setenv("HIPPIUS_HF_TOKEN", "hip_test")
    seen = []

    def _hf(ld, repo, *, token=None, private=False, endpoint=None):
        seen.append((repo, token, private, endpoint))
        return _hf_up(repo, "cc")

    monkeypatch.setattr(hip, "upload_dir_to_hf", _hf)
    monkeypatch.setattr(hip, "upload_dir_to_hub",
                        lambda *a, **k: pytest.fail("OCI must not be tried after a Hippius push"))
    up = upload_dir_to_hub_or_hf("d", "cascade/ckpt-r1-mkt-u1", None, hf_repo="ns/ckpt-r1-mkt-u1")
    assert up.ref == HubRef("cascade/ckpt-r1-mkt-u1", "hf:" + "cc" * 20)   # same repo, hf: grammar
    assert seen == [("cascade/ckpt-r1-mkt-u1", "hip_test", True, "https://hub.hippius.com")]


def test_hippius_failure_falls_through_to_oci_then_private_hf(monkeypatch):
    import cascade.shared.hippius as hip

    monkeypatch.setenv("HIPPIUS_HF_TOKEN", "hip_test")
    monkeypatch.setattr(hip, "UPLOAD_MAX_ATTEMPTS", 1)
    calls = []

    def _hf(ld, repo, *, token=None, private=False, endpoint=None):
        calls.append(("hf", repo, private, endpoint))
        if endpoint:
            raise RuntimeError("hippius 500")
        return _hf_up(repo)

    def _oci(ld, repo, hub):
        calls.append(("oci", repo))
        raise StorageError("manifest 403")

    monkeypatch.setattr(hip, "upload_dir_to_hf", _hf)
    monkeypatch.setattr(hip, "upload_dir_to_hub", _oci)
    up = upload_dir_to_hub_or_hf("d", "cascade/ckpt-r1-mkt-u1", None, hf_repo="ns/ckpt-r1-mkt-u1")
    assert up.ref.repo == "ns/ckpt-r1-mkt-u1"
    assert calls == [("hf", "cascade/ckpt-r1-mkt-u1", True, "https://hub.hippius.com"),
                     ("oci", "cascade/ckpt-r1-mkt-u1"),
                     ("hf", "ns/ckpt-r1-mkt-u1", True, None)]


def _fake_snapshot(served):
    """huggingface_hub.snapshot_download stand-in: ``served`` maps endpoint
    (None = real HF) -> repos it holds; anything else is RepositoryNotFound."""
    from pathlib import Path

    class RepositoryNotFoundError(Exception):   # huggingface_hub's (matched by name)
        pass

    calls = []

    def snap(*, repo_id, revision, local_dir, endpoint=None, token=None, **kw):
        calls.append((endpoint, repo_id, token))
        if repo_id not in served.get(endpoint, ()):
            raise RepositoryNotFoundError(f"{repo_id} not on {endpoint}")
        Path(local_dir).mkdir(parents=True, exist_ok=True)
        (Path(local_dir) / "config.json").write_text("{}")
        return local_dir

    return snap, calls


@pytest.mark.parametrize("where", ["hippius", "hf"])
def test_hf_ref_reads_the_hippius_hub_then_real_hf(monkeypatch, tmp_path, where):
    import huggingface_hub

    from cascade.shared.hippius import fetch_from_hub

    monkeypatch.setenv("HIPPIUS_HF_TOKEN", "hip_test")
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    repo = "cascade/ckpt-r1-mkt-u1" if where == "hippius" else "ns/ckpt-r1-mkt-u1"
    served = {"https://hub.hippius.com": {"cascade/ckpt-r1-mkt-u1"}, None: {"ns/ckpt-r1-mkt-u1"}}
    snap, calls = _fake_snapshot(served)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snap)
    dest = fetch_from_hub(f"{repo}@hf:" + "dd" * 20, tmp_path / "snap")
    assert (dest / "config.json").is_file()
    assert calls[0] == ("https://hub.hippius.com", repo, "hip_test")         # Hippius first
    if where == "hippius":
        assert len(calls) == 1
    else:
        assert calls[1:] == [(None, repo, "hf_test")]                     # then real HF


def test_hf_ref_without_a_hippius_key_reads_real_hf_only(monkeypatch, tmp_path):
    import huggingface_hub

    from cascade.shared.hippius import fetch_from_hub

    monkeypatch.setenv("HF_TOKEN", "hf_test")
    snap, calls = _fake_snapshot({None: {"ns/ckpt-r1-mkt-u1"}})
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snap)
    fetch_from_hub("ns/ckpt-r1-mkt-u1@hf:" + "dd" * 20, tmp_path / "snap")
    assert calls == [(None, "ns/ckpt-r1-mkt-u1", "hf_test")]
