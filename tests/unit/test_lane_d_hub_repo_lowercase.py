"""A lane D king's Hub repo is a valid (lowercase) OCI repository name.

Live 2026-12-01: the first king publish failed with ``401 Unauthorized`` on
``cascade/laned-king-c4096-5HpKLEju/manifests/main``. The Hippius registry
(Harbor) answers 401 "un-recognized request" for ANY call on a repository name
with an uppercase letter (an existing repo with its name case-changed answers
401 too; a missing lowercase repo answers 404), and ``hub_repo`` put the raw
mixed-case ss58 prefix into the name. The fake API below rejects such names the
same way. Torch-free.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from cascade.lane_d import mirrors as mirrors_mod
from cascade.lane_d import publish
from tests.accept.w13.helpers import fixture_key, vault_with_king

HOTKEY = fixture_key("king").ss58_address


class _Resp:
    def __init__(self, status_code: int):
        self.status_code = status_code


class HTTPStatusError(Exception):
    """httpx-shaped: ``response.status_code``."""

    def __init__(self, msg: str, status_code: int):
        super().__init__(msg)
        self.response = _Resp(status_code)


class RevisionNotFoundError(Exception):
    pass


class HarborLikeApi:
    """``hippius_hub.HippiusApi``-shaped: every call on a repo name that is not
    a lowercase OCI name answers 401, like registry.hippius.com; a missing repo
    or file answers a not-found error."""

    def __init__(self):
        self.repos: dict[str, dict[str, bytes]] = {}
        self.calls: list[tuple[str, str]] = []

    def _gate(self, op: str, repo_id: str) -> None:
        self.calls.append((op, repo_id))
        if repo_id != repo_id.lower():
            raise HTTPStatusError(
                f"Client error '401 Unauthorized' for url "
                f"'https://registry.hippius.com/v2/{repo_id}/manifests/main'", 401)

    def create_repo(self, repo_id, *, repo_type, private, exist_ok):
        self._gate("create_repo", repo_id)
        assert private is False and exist_ok is True
        self.repos.setdefault(repo_id, {})

    def upload_file(self, *, path_or_fileobj, path_in_repo, repo_id, repo_type, commit_message):
        self._gate("upload_file", repo_id)
        data = (path_or_fileobj if isinstance(path_or_fileobj, bytes)
                else Path(path_or_fileobj).read_bytes())
        self.repos.setdefault(repo_id, {})[path_in_repo] = data

    def hf_hub_download(self, *, repo_id, filename, repo_type, local_dir):
        self._gate("hf_hub_download", repo_id)
        files = self.repos.get(repo_id)
        if files is None or filename not in files:
            raise RevisionNotFoundError(f"{repo_id}:{filename}")
        p = Path(local_dir) / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(files[filename])
        return str(p)


def test_the_fixture_hotkey_is_mixed_case():
    assert HOTKEY.lower() != HOTKEY, "the regression needs an ss58 with uppercase letters"


def test_hub_repo_is_a_lowercase_oci_name():
    repo = publish.hub_repo("cascade", 4096, HOTKEY)
    assert repo == f"cascade/laned-king-c4096-{HOTKEY[:8].lower()}"
    assert repo == repo.lower() and publish.OCI_REPO_RE.match(repo)
    # the live king's name
    assert (publish.hub_repo("cascade", 4096, "5HpKLEjuXXXXXXXX")
            == "cascade/laned-king-c4096-5hpkleju")


def test_hub_repo_refuses_a_name_that_is_still_invalid():
    with pytest.raises(ValueError, match="OCI repository name"):
        publish.hub_repo("Cascade", 4096, HOTKEY)
    with pytest.raises(ValueError, match="OCI repository name"):
        publish.hub_repo("", 4096, HOTKEY)


def test_a_king_publishes_to_a_registry_that_401s_uppercase_names(tmp_path):
    vault, digest, files = vault_with_king(tmp_path, HOTKEY)
    api = HarborLikeApi()
    hub = mirrors_mod.hub_mirror(api, namespace="cascade", context=4096, hotkey=HOTKEY,
                                 digest=digest, tmp_dir=tmp_path)
    spool = tmp_path / "spool"
    spool.mkdir()
    alerts: list[dict] = []
    out = publish.publish_king(hotkey=HOTKEY, digest=digest, vault=vault,
                               mirrors={"hub": hub}, alert=alerts.append, spool_dir=spool)
    assert out["mirrors"] == {"hub": "ok"} and alerts == []
    repo = f"cascade/laned-king-c4096-{HOTKEY[:8].lower()}"
    assert {r for _, r in api.calls} == {repo}
    assert {n: api.repos[repo][n] for n in files} == files
    assert publish.MANIFEST_OBJECT in api.repos[repo]
    # the read-back re-hash ran after the upload
    ops = [op for op, _ in api.calls]
    assert "hf_hub_download" in ops[ops.index("upload_file"):]


def test_pull_king_reads_the_same_repo_the_publisher_writes():
    from cascade.miner import lane_d_pull_king

    assert lane_d_pull_king._publish().hub_repo is publish.hub_repo
