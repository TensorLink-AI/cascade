"""W10: `cascade lane-d pull-king` (owner 2026-12-01: "miners must be able to
pull the current lane D king's model from the Hippius registry with the
miner CLI").

The command verifies the signed ``champions/lane_d/index.json`` against the
pinned ``[manifest] validator_hotkey``, picks the newest crown (or
``--digest``), pulls the king's files from its Hub repo
(``cascade.lane_d.publish.hub_repo``) anonymously and checks every byte
against the signed digest before ``--out`` is written. Contract: README.md
"pull-king".

The fakes: the index is a ``file://`` URL; the Hippius registry is
:class:`FakeHub` (``hf_hub_download`` over an in-memory repo map, every call
recorded), monkeypatched in for the anonymous ``HfApi``; the pinned
signer is a ``//w10-…`` test key written into a copy of chain.toml. No
network, no torch. Every test asserts the command exists first, so on a base
without it each fails by assertion."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
from pathlib import Path

import pytest

from .helpers import CHAIN_TOML

MOD = "cascade.miner.lane_d_pull_king"
FILES = ("config.json", "forecast_wrapper.py", "model.py", "weights.safetensors")
NAMESPACE = "cascade"
KING_CTX, PRIOR_CTX = 16384, 4096


def _mod():
    assert importlib.util.find_spec(MOD) is not None, f"no {MOD}: `lane-d pull-king` is missing"
    return importlib.import_module(MOD)


def _keypair(name: str):
    try:
        from bittensor.sp_core import Keypair
    except ImportError:
        from bittensor import Keypair
    return Keypair.create_from_uri(f"//w10-{name}")


class EntryNotFoundError(Exception):
    """The not-found error name the Hub client raises (huggingface_hub's)."""


class FakeHub:
    """The Hippius registry: ``{repo: {file: bytes}}``; every download is
    recorded as ``(repo, file)``."""

    def __init__(self):
        self.repos: dict[str, dict[str, bytes]] = {}
        self.calls: list[tuple[str, str]] = []

    def hf_hub_download(self, *, repo_id, filename, repo_type, local_dir, **_):
        assert repo_type == "model"
        self.calls.append((repo_id, filename))
        files = self.repos.get(repo_id)
        if files is None or filename not in files:
            raise EntryNotFoundError(f"{repo_id}/{filename}")
        p = Path(local_dir) / filename
        p.write_bytes(files[filename])
        return str(p)


def _checkpoint(root: Path, seed: int) -> dict[str, bytes]:
    root.mkdir(parents=True)
    files = {
        "config.json": json.dumps({"seed": seed, "arch": "cascade_pyramid"}).encode(),
        "forecast_wrapper.py": b"# wrapper\n",
        "model.py": b"# model\n",
        "weights.safetensors": bytes(range(256)) * (8 + seed),
    }
    for name, data in files.items():
        (root / name).write_bytes(data)
    return files


def _king(tmp: Path, hub: FakeHub, *, name: str, seed: int, context: int, crown: int):
    """One crowned king: its files on the fake Hub and its index entry."""
    from cascade.lane_d.intake import checkpoint_manifest, manifest_digest
    from cascade.lane_d.publish import canonical_json, hub_repo

    ckpt = tmp / f"ckpt-{name}"
    files = _checkpoint(ckpt, seed)
    manifest = checkpoint_manifest(ckpt)
    digest = manifest_digest(manifest)
    hotkey = _keypair(f"miner-{name}").ss58_address
    hub.repos[hub_repo(NAMESPACE, context, hotkey)] = {**files,
                                                       "manifest.json": canonical_json(manifest)}
    entry = {"hotkey": hotkey, "context": context, "digest": digest, "crown_block": crown,
             "lcb": 0.0123, "gate": {"outcome": "pass", "suite": "gift_eval"},
             "sentinel": {"suite": "none", "status": "not_armed"}, "license": "MIT"}
    return entry, files


@pytest.fixture
def world(tmp_path, monkeypatch):
    signer = _keypair("index-signer")
    text = CHAIN_TOML.read_text(encoding="utf-8")
    # The main validator's key: [manifest] validator_hotkey and the keys the
    # loader requires to name the same validator, all swapped for the test key.
    main = "5FcCsoB2R5M55RdrNrvPQv7xmLJRFzs7R7C73UUSxgUCyfsw"
    assert f'validator_hotkey = "{main}"' in text, "chain.toml's [manifest] validator_hotkey moved"
    toml = tmp_path / "chain.toml"
    toml.write_text(text.replace(main, signer.ss58_address), encoding="utf-8")
    hub = FakeHub()
    if importlib.util.find_spec(MOD) is not None:     # absent: each test fails on _mod()
        monkeypatch.setattr(importlib.import_module(MOD), "anonymous_hub_api", lambda: hub)
    prior, prior_files = _king(tmp_path, hub, name="prior", seed=1, context=PRIOR_CTX,
                               crown=9_000_000)
    king, king_files = _king(tmp_path, hub, name="king", seed=2, context=KING_CTX,
                             crown=9_000_900)
    return argparse.Namespace(tmp=tmp_path, toml=toml, signer=signer, hub=hub, prior=prior,
                              prior_files=prior_files, king=king, king_files=king_files)


def _write_index(w, kings, *, signer=None) -> str:
    from cascade.lane_d.publish import build_index, index_bytes

    path = w.tmp / "index.json"
    path.write_bytes(index_bytes(build_index(kings, signer or w.signer)))
    return path.as_uri()


def _run(capsys, w, *argv):
    _mod()
    from cascade.miner.cli import build_parser, main

    root = build_parser()
    (sub,) = [a for a in root._actions if isinstance(a, argparse._SubParsersAction)]
    (lsub,) = [a for a in sub.choices["lane-d"]._actions
               if isinstance(a, argparse._SubParsersAction)]
    assert "pull-king" in lsub.choices, sorted(lsub.choices)
    rc = main(["lane-d", "pull-king", *map(str, argv), "--chain-toml", str(w.toml), "--json"])
    captured = capsys.readouterr()
    doc = json.loads(captured.out.strip().splitlines()[-1])
    return rc, doc, captured.out + captured.err


def _tree(root: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in root.iterdir()} if root.exists() else {}


def test_good_index_writes_and_verifies_the_current_king(capsys, world):
    from cascade.lane_d.publish import hub_repo, index_bytes, model_card, provenance

    w = world
    url = _write_index(w, [w.prior, w.king])
    out = w.tmp / "king"
    rc, doc, text = _run(capsys, w, "--index-url", url, "--out", out)
    assert rc == 0, doc
    got = _tree(out)
    for name, data in w.king_files.items():
        assert got.get(name) == data, name
    assert set(got) == {*FILES, "manifest.json", "PROVENANCE.json", "MODEL_CARD.md"}, sorted(got)
    assert got["PROVENANCE.json"] == index_bytes(provenance(w.king))
    assert got["MODEL_CARD.md"].decode() == model_card(w.king)
    repo = hub_repo(NAMESPACE, KING_CTX, w.king["hotkey"])
    assert {r for r, _ in w.hub.calls} == {repo}
    assert doc["data"]["digest"] == w.king["digest"]
    assert f"--king {out} --king-context {KING_CTX}" in text
    assert "cascade lane-d test" in doc["data"]["next"]
    assert not [p for p in w.tmp.iterdir() if ".pull-king-" in p.name]


def test_bad_signature_is_refused_before_any_hub_call(capsys, world):
    w = world
    url = _write_index(w, [w.prior, w.king], signer=_keypair("not-the-validator"))
    out = w.tmp / "king"
    rc, doc, _ = _run(capsys, w, "--index-url", url, "--out", out)
    assert rc != 0 and doc["error"]["code"] == "index_signature_invalid", doc
    assert w.hub.calls == []
    assert not out.exists()


def test_tampered_index_is_refused(capsys, world):
    w = world
    url = _write_index(w, [w.prior, w.king])
    path = Path(url[len("file://"):])
    doc = json.loads(path.read_text())
    doc["kings"][-1]["lcb"] = 0.5
    path.write_text(json.dumps(doc))
    rc, res, _ = _run(capsys, w, "--index-url", url, "--out", w.tmp / "king")
    assert rc != 0 and res["error"]["code"] == "index_signature_invalid", res
    assert w.hub.calls == []


def test_hash_mismatch_is_refused_and_partial_files_removed(capsys, world):
    from cascade.lane_d.publish import hub_repo

    w = world
    url = _write_index(w, [w.prior, w.king])
    repo = hub_repo(NAMESPACE, KING_CTX, w.king["hotkey"])
    good = w.hub.repos[repo]["weights.safetensors"]
    w.hub.repos[repo]["weights.safetensors"] = good[:-1] + bytes([good[-1] ^ 1])
    out = w.tmp / "king"
    rc, doc, _ = _run(capsys, w, "--index-url", url, "--out", out)
    assert rc != 0 and doc["error"]["code"] == "hash_mismatch", doc
    assert ("weights.safetensors" in {f for _, f in w.hub.calls})
    assert not out.exists() or not any(out.iterdir())
    assert not [p for p in w.tmp.iterdir() if ".pull-king-" in p.name], sorted(
        p.name for p in w.tmp.iterdir())


def test_a_manifest_that_does_not_hash_to_the_digest_is_refused(capsys, world):
    from cascade.lane_d.publish import hub_repo

    w = world
    url = _write_index(w, [w.prior, w.king])
    repo = hub_repo(NAMESPACE, KING_CTX, w.king["hotkey"])
    # a consistent rewrite: model.py and its manifest sha both changed
    manifest = json.loads(w.hub.repos[repo]["manifest.json"])
    w.hub.repos[repo]["model.py"] = b"# other code\n"
    import hashlib

    manifest["files"]["model.py"] = {"sha256": hashlib.sha256(b"# other code\n").hexdigest(),
                                     "size": len(b"# other code\n")}
    w.hub.repos[repo]["manifest.json"] = json.dumps(manifest).encode()
    out = w.tmp / "king"
    rc, doc, _ = _run(capsys, w, "--index-url", url, "--out", out)
    assert rc != 0 and doc["error"]["code"] == "hash_mismatch", doc
    assert {f for _, f in w.hub.calls} == {"manifest.json"}
    assert not out.exists()


def test_digest_picks_a_prior_king(capsys, world):
    from cascade.lane_d.publish import hub_repo

    w = world
    url = _write_index(w, [w.prior, w.king])
    out = w.tmp / "prior"
    rc, doc, text = _run(capsys, w, "--index-url", url, "--out", out,
                         "--digest", w.prior["digest"])
    assert rc == 0, doc
    got = _tree(out)
    for name, data in w.prior_files.items():
        assert got.get(name) == data, name
    assert {r for r, _ in w.hub.calls} == {hub_repo(NAMESPACE, PRIOR_CTX, w.prior["hotkey"])}
    assert f"--king-context {PRIOR_CTX}" in text
    rc, doc, _ = _run(capsys, w, "--index-url", url, "--out", w.tmp / "x", "--digest", "ab" * 32)
    assert rc != 0 and doc["error"]["code"] == "unknown_king", doc


def test_no_king_yet_is_a_clear_message(capsys, world):
    w = world
    url = _write_index(w, [])
    rc, doc, _ = _run(capsys, w, "--index-url", url, "--out", w.tmp / "king")
    assert rc != 0 and doc["error"]["code"] == "no_king", doc
    msg = doc["error"]["message"]
    assert "house" in msg and "example-round" in msg, msg
    missing = (w.tmp / "absent-index.json").as_uri()
    rc, doc, _ = _run(capsys, w, "--index-url", missing, "--out", w.tmp / "king")
    assert rc != 0 and doc["error"]["code"] == "no_king", doc
    assert w.hub.calls == []


def test_the_default_index_url_is_the_public_manifest_store():
    mod = _mod()
    from cascade.shared.config import load_chain_config

    url = mod.default_index_url(load_chain_config(CHAIN_TOML).storage)
    assert url == "https://s3.hippius.com/cascade-manifests/champions/lane_d/index.json"


def test_the_hub_is_pulled_anonymously(monkeypatch):
    mod = _mod()
    assert callable(getattr(mod, "hub_endpoint", None)), (
        "pull-king has no hub_endpoint(): it must pull from the Hippius Hub's "
        "huggingface_hub API (https://hub.hippius.com), not the registry API")
    seen = {}

    class Api:
        def __init__(self, endpoint=None, token=None, **_):
            seen["endpoint"], seen["token"] = endpoint, token

    import os
    import types

    monkeypatch.delenv("HIPPIUS_HF_ENDPOINT", raising=False)
    monkeypatch.setenv("HF_ENDPOINT", "https://huggingface.co")
    monkeypatch.setitem(__import__("sys").modules, "huggingface_hub",
                        types.SimpleNamespace(HfApi=Api))
    mod.anonymous_hub_api()
    # The Hippius Hub's huggingface_hub API, per instance, anonymous; the
    # global HF endpoint is neither used nor changed.
    assert seen == {"endpoint": "https://hub.hippius.com", "token": False}
    assert os.environ["HF_ENDPOINT"] == "https://huggingface.co"


def test_the_module_is_loaded_by_name_only_and_never_imports_torch():
    import ast

    _mod()
    src = Path(importlib.util.find_spec(MOD).origin).read_text(encoding="utf-8")
    names = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    assert not any(n == "torch" or n.startswith("torch.") for n in names), names
    lane_d = Path(importlib.util.find_spec("cascade.miner.lane_d").origin).read_text()
    assert "import_module(\"cascade.miner.lane_d_pull_king\")" in lane_d
