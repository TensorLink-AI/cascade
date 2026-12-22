"""`cascade lane-b pull-reference`: the pinned lane B bar is pulled anonymously
and kept only when every file matches the validator's pins (owner 2026-12-22).
Fakes only: no network, no torch."""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import json
import math
import struct
from pathlib import Path

import pytest

MOD = "cascade.miner.lane_b_pull_reference"


def _mod():
    return importlib.import_module(MOD)


class EntryNotFoundError(Exception):
    """The not-found error name the Hub client raises (huggingface_hub's)."""


class FakeHub:
    """``{revision: {file: bytes}}`` for the reference repo; calls recorded."""

    def __init__(self, files: dict[str, bytes], revision: str):
        self.revs = {revision: dict(files)}
        self.calls: list[tuple[str, str, str]] = []

    def hf_hub_download(self, *, repo_id, filename, repo_type, revision, local_dir, **_):
        assert repo_type == "model"
        self.calls.append((repo_id, filename, revision))
        files = self.revs.get(revision)
        if repo_id != _mod().REFERENCE_REPO or files is None or filename not in files:
            raise EntryNotFoundError(f"{repo_id}/{filename}@{revision}")
        p = Path(local_dir) / filename
        p.write_bytes(files[filename])
        return str(p)


def _safetensors(shapes: dict[str, list[int]]) -> bytes:
    header, data, off = {}, b"", 0
    for name, shape in shapes.items():
        n = math.prod(shape) * 4
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [off, off + n]}
        data += b"\0" * n
        off += n
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    return struct.pack("<Q", len(raw)) + raw + data


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


@pytest.fixture
def world(tmp_path, monkeypatch):
    m = _mod()
    weights = _safetensors({"a.weight": [4, 8], "b.route_bias": [16]})
    files = {"config.json": b'{"base_arch": "cascade_pyramid", "moe": {}}',
             "weights.safetensors": weights, "model.py": b"# model\n",
             "forecast_wrapper.py": b"# wrapper\n"}
    manifest = {"files": {k: {"sha256": _sha(v), "size": len(v)} for k, v in files.items()}}
    files["manifest.json"] = json.dumps(manifest).encode()
    # the fake checkpoint stands in for the pinned one: pin ITS shas
    monkeypatch.setattr(m, "CONFIG_SHA256", _sha(files["config.json"]))
    monkeypatch.setattr(m, "WEIGHTS_SHA256", _sha(weights))
    monkeypatch.setattr(m, "PINNED_FILES", {"config.json": _sha(files["config.json"]),
                                            "weights.safetensors": _sha(weights)})
    monkeypatch.setattr(m, "REFERENCE_DIGEST", m.reference_digest())
    hub = FakeHub(files, m.REFERENCE_REVISION)
    monkeypatch.setattr(m, "anonymous_hub_api", lambda: hub)
    monkeypatch.chdir(tmp_path)
    return hub, files, tmp_path


def _run(capsys, *argv):
    from cascade.miner.cli import build_parser, main

    root = build_parser()
    (sub,) = [a for a in root._actions if isinstance(a, argparse._SubParsersAction)]
    (lsub,) = [a for a in sub.choices["lane-b"]._actions
               if isinstance(a, argparse._SubParsersAction)]
    assert "pull-reference" in lsub.choices, sorted(lsub.choices)
    rc = main(["lane-b", "pull-reference", *map(str, argv), "--json"])
    cap = capsys.readouterr()
    return rc, json.loads(cap.out.strip().splitlines()[-1]), cap.out + cap.err


def test_the_real_pins_hash_to_the_live_reference_digest():
    from cascade.laneb_arch.config import reference_digest

    m = _mod()
    assert m.reference_digest() == m.REFERENCE_DIGEST
    assert reference_digest({"config_sha256": m.CONFIG_SHA256,
                             "weights_sha256": m.WEIGHTS_SHA256}) == (
        "f9f797cb91f78f700c03c3611f3d682ec0870aa6ff24d94bdb95a890f868ae15")
    assert m.REFERENCE_STORED_ELEMENTS == m.REFERENCE_PARAMS + 2688


def test_pull_writes_every_file_and_reports_digest_and_cap(capsys, world):
    hub, files, root = world
    rc, doc, text = _run(capsys, "--dest", root / "ref")
    assert rc == 0, text
    got = {p.name: p.read_bytes() for p in (root / "ref").iterdir()}
    assert got == files
    data = doc["data"]
    assert data["reference_digest"] == _mod().reference_digest()
    assert data["stored_elements"] == 4 * 8 + 16
    assert data["param_cap"] == math.floor(1.10 * 48)
    assert {c[2] for c in hub.calls} == {_mod().REFERENCE_REVISION}
    assert not [p for p in root.iterdir() if p.name.startswith(".")]


def test_a_manifest_not_pinning_the_validator_shas_is_refused(capsys, world, monkeypatch):
    hub, files, root = world
    monkeypatch.setitem(_mod().PINNED_FILES, "weights.safetensors", "0" * 64)
    rc, doc, _ = _run(capsys, "--dest", root / "ref")
    assert rc != 0 and doc["error"]["code"] == "hash_mismatch"
    assert not (root / "ref").exists()
    assert [c[1] for c in hub.calls] == ["manifest.json"]


def test_tampered_bytes_are_refused_and_nothing_kept(capsys, world):
    hub, files, root = world
    hub.revs[_mod().REFERENCE_REVISION]["weights.safetensors"] = b"x" * 10
    rc, doc, _ = _run(capsys, "--dest", root / "ref")
    assert rc != 0 and doc["error"]["code"] == "hash_mismatch"
    assert not (root / "ref").exists()
    assert not [p for p in root.iterdir() if p.name.startswith(".")]


def test_revision_is_passed_through_and_must_still_match_the_pins(capsys, world):
    hub, files, root = world
    hub.revs["c" * 40] = dict(files)
    rc, doc, text = _run(capsys, "--dest", root / "ref", "--revision", "c" * 40)
    assert rc == 0, text
    assert {c[2] for c in hub.calls} == {"c" * 40}


def test_a_non_empty_dest_is_refused(capsys, world):
    hub, files, root = world
    (root / "ref").mkdir()
    (root / "ref" / "x").write_text("keep")
    rc, doc, _ = _run(capsys, "--dest", root / "ref")
    assert rc != 0 and doc["error"]["code"] == "out_not_empty"
    assert (root / "ref" / "x").read_text() == "keep" and not hub.calls


def test_the_module_never_imports_torch_and_lane_b_loads_it_by_name():
    src = Path(importlib.util.find_spec(MOD).origin).read_text(encoding="utf-8")
    names = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    assert not any(n == "torch" or n.startswith("torch.") for n in names), names
    lane_b = Path(importlib.util.find_spec("cascade.miner.lane_b").origin).read_text()
    assert 'import_module("cascade.miner.lane_b_pull_reference")' in lane_b
