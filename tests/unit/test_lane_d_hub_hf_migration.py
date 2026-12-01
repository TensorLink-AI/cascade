"""Lane D king publication and ``pull-king`` on the Hippius Hub's
huggingface_hub API (live 2026-12-01).

The Hippius registry API now refuses model pushes (manifest PUT 403: "the
registry API takes container images, not models ... Push models with
huggingface_hub: set HF_ENDPOINT=https://hub.hippius.com and use a hip_ key").
The king publisher therefore writes through ``huggingface_hub.HfApi`` on
``https://hub.hippius.com`` with the ``hip_`` key ``HIPPIUS_HF_TOKEN`` and reads
anonymously; the miner's ``pull-king`` reads anonymously from the same
endpoint. Endpoint and token are per ``HfApi`` instance: the global
``HF_ENDPOINT`` / ``HF_TOKEN`` (real Hugging Face, used by the validator and
trainer for fallbacks and datasets) are never read for this or changed.

``huggingface_hub`` is replaced by a fake module whose ``HfApi`` records its
constructor arguments and serves an in-memory repo map. No network, no torch.
"""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import pytest

from cascade.lane_d import mirrors as mirrors_mod
from cascade.lane_d import publish
from tests.accept.w13.helpers import fixture_key, king_record, vault_with_king

HOTKEY = fixture_key("king").ss58_address
HUB = "https://hub.hippius.com"
SECRET = "hip_TESTACCESSKEY:test-secret-not-real"


class _Resp:
    def __init__(self, status_code: int):
        self.status_code = status_code


class HfHubHTTPError(Exception):
    """huggingface_hub-shaped: ``response.status_code``."""

    def __init__(self, status_code: int):
        super().__init__(f"{status_code} Client Error")
        self.response = _Resp(status_code)


class World:
    """The fake Hub behind every ``HfApi`` instance: repos, every instance
    built and every call made (with the instance that made it)."""

    def __init__(self):
        self.repos: dict[str, dict[str, bytes]] = {}
        self.instances: list[FakeHfApi] = []
        self.calls: list[tuple[str, FakeHfApi, str]] = []
        self.fail: dict[str, int] = {}          # op -> HTTP status to answer


WORLD = World()


class FakeHfApi:
    def __init__(self, endpoint=None, token=None, **kw):
        assert not kw, kw
        self.endpoint, self.token = endpoint, token
        WORLD.instances.append(self)

    def _op(self, op: str, repo_id: str) -> None:
        WORLD.calls.append((op, self, repo_id))
        if op in WORLD.fail:
            raise HfHubHTTPError(WORLD.fail[op])

    def create_repo(self, repo_id, *, repo_type, private, exist_ok):
        self._op("create_repo", repo_id)
        assert private is False and exist_ok is True and repo_type == "model"
        WORLD.repos.setdefault(repo_id, {})

    def upload_file(self, *, path_or_fileobj, path_in_repo, repo_id, repo_type, commit_message):
        self._op("upload_file", repo_id)
        data = (path_or_fileobj if isinstance(path_or_fileobj, bytes)
                else Path(path_or_fileobj).read_bytes())
        WORLD.repos.setdefault(repo_id, {})[path_in_repo] = data

    def hf_hub_download(self, *, repo_id, filename, repo_type, local_dir):
        self._op("hf_hub_download", repo_id)
        files = WORLD.repos.get(repo_id)
        if files is None:
            raise HfHubHTTPError(401)            # the Hub: a missing repo is 401
        if filename not in files:
            raise HfHubHTTPError(404)
        p = Path(local_dir) / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(files[filename])
        return str(p)

    def list_repo_files(self, repo_id, *, repo_type):
        self._op("list_repo_files", repo_id)
        if repo_id not in WORLD.repos:
            raise HfHubHTTPError(401)
        return sorted(WORLD.repos[repo_id])

    def get_paths_info(self, repo_id, paths, *, repo_type):
        self._op("get_paths_info", repo_id)
        files = WORLD.repos.get(repo_id)
        if files is None:
            raise HfHubHTTPError(403)
        return [types.SimpleNamespace(path=p, size=len(files[p])) for p in paths if p in files]

    def delete_file(self, path, repo_id, *, repo_type, commit_message):
        self._op("delete_file", repo_id)
        WORLD.repos.get(repo_id, {}).pop(path, None)


@pytest.fixture(autouse=True)
def fake_hf(monkeypatch):
    global WORLD
    WORLD = World()
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=FakeHfApi))
    # Real-HF settings that must NOT leak into the Hippius Hub client.
    monkeypatch.setenv("HF_ENDPOINT", "https://huggingface.co")
    monkeypatch.setenv("HF_TOKEN", "hf_real_hugging_face_token")
    monkeypatch.delenv("HIPPIUS_HF_ENDPOINT", raising=False)
    monkeypatch.delenv("HIPPIUS_HF_TOKEN", raising=False)
    return WORLD


def _cfg():
    return types.SimpleNamespace(storage=types.SimpleNamespace(hub_namespace="cascade"))


def _live_hub(tmp_path, environ, digest="0" * 64):
    return mirrors_mod.open_live_mirrors(_cfg(), context=4096, hotkey=HOTKEY, digest=digest,
                                         environ=environ, tmp_dir=tmp_path)["hub"]


# ── the clients: endpoint + token per instance, no global env ────────────────


def test_the_hub_writer_is_hfapi_on_hub_hippius_with_the_hip_key(tmp_path):
    before = dict(os.environ)
    hub = _live_hub(tmp_path, {"HIPPIUS_HF_TOKEN": SECRET, "HF_TOKEN": "hf_other"})
    hub.put(publish.mirror_prefix("0" * 64) + "config.json", b"{}")
    writers = [i for op, i, _ in WORLD.calls if op in ("create_repo", "upload_file")]
    assert writers and all(w.endpoint == HUB and w.token == SECRET for w in writers)
    assert dict(os.environ) == before, "the publisher changed the process environment"


def test_the_endpoint_override_is_hippius_hf_endpoint_never_hf_endpoint(tmp_path):
    env = {"HIPPIUS_HF_TOKEN": SECRET, "HIPPIUS_HF_ENDPOINT": "https://hub.example/",
           "HF_ENDPOINT": "https://huggingface.co"}
    hub = _live_hub(tmp_path, env)
    hub.put(publish.mirror_prefix("0" * 64) + "config.json", b"{}")
    assert {i.endpoint for i in WORLD.instances} == {"https://hub.example"}
    assert mirrors_mod.hippius_hf_endpoint({"HF_ENDPOINT": "https://huggingface.co"}) == HUB


def test_no_hip_key_is_a_mirror_error_and_hf_token_is_not_borrowed(tmp_path):
    hub = _live_hub(tmp_path, {"HF_TOKEN": "hf_real", "HIPPIUS_HUB_TOKEN": "old-registry"})
    try:
        hub.put(publish.mirror_prefix("0" * 64) + "config.json", b"{}")
    except mirrors_mod.MirrorError as e:
        assert "HIPPIUS_HF_TOKEN" in str(e) and "hf_real" not in str(e)
    else:
        raise AssertionError("a Hub write without HIPPIUS_HF_TOKEN must be refused")
    assert not [c for c in WORLD.calls if c[0] in ("create_repo", "upload_file")]


def test_hub_reads_are_anonymous_on_the_same_endpoint(tmp_path):
    hub = _live_hub(tmp_path, {"HIPPIUS_HF_TOKEN": SECRET})
    key = publish.mirror_prefix("0" * 64) + "config.json"
    hub.put(key, b"{}")
    assert hub.get(key) == b"{}"
    assert hub.size(key) == 2
    assert hub.list(publish.mirror_prefix("0" * 64)) == [key]
    readers = [i for op, i, _ in WORLD.calls
               if op in ("hf_hub_download", "get_paths_info", "list_repo_files")]
    assert readers and all(r.token is False and r.endpoint == HUB for r in readers)


def test_takedown_deletes_through_the_hip_key_writer(tmp_path):
    hub = _live_hub(tmp_path, {"HIPPIUS_HF_TOKEN": SECRET})
    key = publish.mirror_prefix("0" * 64) + "weights.safetensors"
    hub.put(key, b"w")
    hub.delete(key)
    dels = [i for op, i, _ in WORLD.calls if op == "delete_file"]
    assert dels and all(d.token == SECRET and d.endpoint == HUB for d in dels)


# ── 401/403 is "missing" on READS only ───────────────────────────────────────


@pytest.mark.parametrize("status", [401, 403])
def test_a_read_answered_401_or_403_is_missing(tmp_path, status):
    hub = _live_hub(tmp_path, {"HIPPIUS_HF_TOKEN": SECRET})
    key = publish.mirror_prefix("0" * 64) + "config.json"
    WORLD.fail = {"hf_hub_download": status, "get_paths_info": status,
                  "list_repo_files": status}
    for read in (hub.get, hub.size):
        try:
            read(key)
        except KeyError:
            pass
        except Exception as e:  # noqa: BLE001
            raise AssertionError(f"{read.__name__} on HTTP {status}: {e!r}, want KeyError") from None
        else:
            raise AssertionError("a missing file read must raise KeyError")
    try:
        listed = hub.list("lane-d-kings/")
    except Exception as e:  # noqa: BLE001
        raise AssertionError(f"list on HTTP {status}: {e!r}, want []") from None
    assert listed == []


@pytest.mark.parametrize("op", ["upload_file", "delete_file"])
@pytest.mark.parametrize("status", [401, 403])
def test_a_write_answered_401_or_403_is_an_error(tmp_path, op, status):
    hub = _live_hub(tmp_path, {"HIPPIUS_HF_TOKEN": SECRET})
    key = publish.mirror_prefix("0" * 64) + "config.json"
    WORLD.fail = {op: status}
    with pytest.raises(HfHubHTTPError):
        hub.put(key, b"{}") if op == "upload_file" else hub.delete(key)


# ── a whole king publication through the split clients ──────────────────────


def test_a_king_publishes_with_hip_key_writes_and_anonymous_read_back(tmp_path):
    vault, digest, files = vault_with_king(tmp_path, HOTKEY)
    hub = _live_hub(tmp_path, {"HIPPIUS_HF_TOKEN": SECRET}, digest=digest)
    spool = tmp_path / "spool"
    spool.mkdir()
    alerts: list[dict] = []
    out = publish.publish_king(hotkey=HOTKEY, digest=digest, vault=vault,
                               mirrors={"hub": hub}, alert=alerts.append, spool_dir=spool)
    assert out["mirrors"] == {"hub": "ok"} and alerts == []
    repo = f"cascade/laned-king-c4096-{HOTKEY[:8].lower()}"
    assert {r for _, _, r in WORLD.calls} == {repo}
    assert {n: WORLD.repos[repo][n] for n in files} == files
    for op, inst, _ in WORLD.calls:
        want = False if op in ("hf_hub_download", "get_paths_info", "list_repo_files") else SECRET
        assert inst.token == want and inst.endpoint == HUB, (op, inst.token)
    ops = [op for op, _, _ in WORLD.calls]
    assert "hf_hub_download" in ops[ops.index("upload_file"):]


# ── the miner's pull-king ────────────────────────────────────────────────────


def test_pull_king_reads_hub_hippius_anonymously(monkeypatch):
    from cascade.miner import lane_d_pull_king as pk

    api = pk.anonymous_hub_api()
    assert (api.endpoint, api.token) == (HUB, False)
    monkeypatch.setenv("HIPPIUS_HF_ENDPOINT", "https://hub.example/")
    assert pk.anonymous_hub_api().endpoint == "https://hub.example"
    assert os.environ["HF_ENDPOINT"] == "https://huggingface.co"


def test_pull_king_downloads_from_the_publishers_repo(tmp_path):
    from cascade.miner import lane_d_pull_king as pk

    vault, digest, files = vault_with_king(tmp_path, HOTKEY)
    hub = _live_hub(tmp_path, {"HIPPIUS_HF_TOKEN": SECRET}, digest=digest)
    spool = tmp_path / "spool"
    spool.mkdir()
    publish.publish_king(hotkey=HOTKEY, digest=digest, vault=vault, mirrors={"hub": hub},
                         alert=lambda _a: None, spool_dir=spool)
    WORLD.calls.clear()
    king = king_record(HOTKEY, digest, context=4096)
    res = pk.pull_king(king, tmp_path / "out", namespace="cascade")
    pulled = [(i.endpoint, i.token) for op, i, _ in WORLD.calls if op == "hf_hub_download"]
    assert pulled and set(pulled) == {(HUB, False)}
    assert res["hub_repo"] == f"cascade/laned-king-c4096-{HOTKEY[:8].lower()}"
    for name, data in files.items():
        assert (tmp_path / "out" / name).read_bytes() == data
