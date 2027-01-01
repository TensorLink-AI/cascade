"""`cascade lane-b kings` / `cascade lane-b pull-king` (owner 2026-12-26):
the signed champions/lane_b/index.json is verified against the pinned
validator hotkey, every king is listed with its public Hippius Hub links, and
a pulled king is kept only when entry.json hashes to the signed digest and
every file matches entry.json. Fakes only: no network, no torch, the
downloaded model code is never imported."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from cascade.laneb_arch import king_publish as kp
from cascade.laneb_arch.artifact import canonical
from cascade.miner import lane_b_kings as lbk
from cascade.miner.lane_d_pull_king import PullError

REPO = Path(__file__).resolve().parents[2]
HK = "5CcZ2MyTF21S7Jyn4fUCHZP39YLnb1niVaMc1g4yndEZgwsA"


def keypair(name: str):
    try:
        from bittensor.sp_core import Keypair
    except ImportError:
        from bittensor import Keypair
    return Keypair.create_from_uri(f"//laneb-kings-{name}")


class EntryNotFoundError(Exception):
    """The not-found error name the Hub client raises."""


class FakeHub:
    """``{repo: {file: bytes}}``; anonymous ``hf_hub_download`` only."""

    def __init__(self):
        self.repos: dict[str, dict[str, bytes]] = {}
        self.calls: list[tuple[str, str]] = []

    def hf_hub_download(self, *, repo_id, filename, repo_type, local_dir, **_):
        assert repo_type == "model"
        self.calls.append((repo_id, filename))
        files = self.repos.get(repo_id) or {}
        if filename not in files:
            raise EntryNotFoundError(f"{repo_id}/{filename}")
        p = Path(local_dir) / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(files[filename])
        return str(p)


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def make_king(hub: FakeHub, seed: int, block: int, files=None):
    files = files or {"config.json": b'{"a": %d}' % seed,
                      "model/__init__.py": b"# code %d\n" % seed,
                      "model/layers.py": b"Y = %d\n" % seed,
                      "weights.safetensors": bytes(range(256)) * (seed + 1)}
    manifest = {"format": "laneb-arch/1", "context": 4096,
                "files": {n: {"sha256": _sha(b), "bytes": len(b)} for n, b in files.items()}}
    digest = _sha(canonical(manifest))
    repo = kp.hub_repo("cascade", HK, digest)
    hub.repos[repo] = {**files, "entry.json": json.dumps(manifest).encode()}
    entry = {"digest": digest, "hotkey": HK, "uid": 200, "crown_block": block,
             "round_id": f"r{block}", "target_lcb": 0.25, "bar_digest": "", "context": 4096,
             "format": "laneb-arch/1", "hub_repo": repo}
    return entry, files


@pytest.fixture
def signer():
    return keypair("validator")


@pytest.fixture
def setup(tmp_path, signer):
    hub = FakeHub()
    k1, f1 = make_king(hub, 1, 9787500)
    k2, f2 = make_king(hub, 2, 9802800)
    index = kp.build_index([k1, k2], signer, sitting=k1["digest"])
    ipath = tmp_path / "index.json"
    ipath.write_bytes(kp.index_bytes(index))
    toml = (REPO / "chain.toml").read_text()
    line = next(ln for ln in toml.splitlines() if ln.startswith("validator_hotkey"))
    pinned = line.split('"')[1]
    chain = tmp_path / "chain.toml"
    chain.write_text(toml.replace(pinned, signer.ss58_address))   # every pin names one key
    return {"hub": hub, "k1": k1, "k2": k2, "f1": f1, "f2": f2, "index": index,
            "url": ipath.as_uri(), "chain": chain, "tmp": tmp_path}


def test_load_index_verifies_the_signature(setup, signer):
    raw = kp.index_bytes(setup["index"])
    assert lbk.load_index("x", signer.ss58_address, fetch=lambda u: raw) == setup["index"]
    with pytest.raises(PullError) as e:
        lbk.load_index("x", keypair("other").ss58_address, fetch=lambda u: raw)
    assert e.value.code == "index_signature_invalid"
    with pytest.raises(PullError) as e:
        lbk.load_index("x", signer.ss58_address, fetch=lambda u: None)
    assert e.value.code == "no_king"
    tampered = json.loads(raw)
    tampered["kings"][0]["hub_repo"] = "evil/laneb-king-x"
    with pytest.raises(PullError) as e:
        lbk.load_index("x", signer.ss58_address,
                       fetch=lambda u: json.dumps(tampered).encode())
    assert e.value.code == "index_signature_invalid"


def test_pick_king_defaults_to_sitting_then_newest(setup, signer):
    idx = setup["index"]
    assert lbk.pick_king(idx)["digest"] == setup["k1"]["digest"]
    vacant = kp.build_index(idx["kings"], signer, sitting=None)
    assert lbk.pick_king(vacant)["digest"] == setup["k2"]["digest"]
    assert lbk.pick_king(idx, setup["k2"]["digest"][:10])["digest"] == setup["k2"]["digest"]
    with pytest.raises(PullError) as e:
        lbk.pick_king(idx, "f" * 64)
    assert e.value.code == "unknown_king"
    with pytest.raises(PullError):
        lbk.pick_king(idx, "ab")                       # too short to be unambiguous


def test_pick_king_never_defaults_to_a_vacated_king(setup, signer):
    """Owner 2026-12-27: a king marked vacated (a copy of a private entry) is
    not offered: the default skips it, only an explicit digest names it."""
    k1, k2 = setup["k1"], {**setup["k2"], "vacated": "derived_from_private"}
    vacant = kp.build_index([k1, k2], signer, sitting=None)
    assert lbk.pick_king(vacant)["digest"] == k1["digest"]
    assert lbk.pick_king(vacant, k2["digest"][:10])["vacated"] == "derived_from_private"
    only = kp.build_index([k2], signer, sitting=None)
    with pytest.raises(PullError) as e:
        lbk.pick_king(only)
    assert e.value.code == "no_king"


def test_pull_king_writes_every_verified_file(setup):
    dest = setup["tmp"] / "out"
    res = lbk.pull_king(setup["k2"], dest, api=setup["hub"], provenance={"k": 1})
    for name, data in setup["f2"].items():
        assert (dest / name).read_bytes() == data
    assert kp.entry_digest(json.loads((dest / "entry.json").read_text())) == setup["k2"]["digest"]
    assert json.loads((dest / "PROVENANCE.json").read_text()) == {"k": 1}
    assert sorted(res["files"]) == sorted([*setup["f2"], "entry.json", "PROVENANCE.json"])
    assert not list(setup["tmp"].glob(".out.pull-king-*"))
    with pytest.raises(PullError) as e:                 # never into a non-empty folder
        lbk.pull_king(setup["k2"], dest, api=setup["hub"])
    assert e.value.code == "out_not_empty"


@pytest.mark.parametrize("what", ["weights", "entry", "missing"])
def test_pull_king_keeps_nothing_on_a_mismatch(setup, what):
    repo = setup["hub"].repos[setup["k2"]["hub_repo"]]
    if what == "weights":
        repo["weights.safetensors"] = b"x" + repo["weights.safetensors"][1:]
    elif what == "entry":
        m = json.loads(repo["entry.json"])
        m["context"] = 8192
        repo["entry.json"] = json.dumps(m).encode()
    else:
        del repo["model/layers.py"]
    dest = setup["tmp"] / "out"
    with pytest.raises(PullError) as e:
        lbk.pull_king(setup["k2"], dest, api=setup["hub"])
    assert e.value.code == ("king_files_missing" if what == "missing" else "hash_mismatch")
    assert not dest.exists()
    assert not list(setup["tmp"].glob(".out.pull-king-*"))


def test_pull_king_refuses_an_entry_that_writes_outside_its_folder(setup, signer):
    hub = setup["hub"]
    rec = b"pwn"
    k, _ = make_king(hub, 7, 1, files={"config.json": b"{}", "weights.safetensors": b"w",
                                       "model/__init__.py": b"", "../escape.py": rec})
    with pytest.raises(PullError) as e:
        lbk.pull_king(k, setup["tmp"] / "out", api=hub)
    assert e.value.code == "hash_mismatch"
    assert not (setup["tmp"] / "escape.py").exists()
    assert ("../escape.py" not in {f for _, f in hub.calls})


def _cli(argv):
    from cascade.miner.cli import main

    return main(argv)


def test_kings_lists_every_king_with_links(setup, capsys):
    code = _cli(["lane-b", "kings", "--index-url", setup["url"], "--chain-toml",
                 str(setup["chain"]), "--json"])
    doc = json.loads(capsys.readouterr().out)
    assert code == 0 and doc["ok"], doc
    rows = doc["data"]["kings"]
    assert [r["digest"] for r in rows] == [setup["k2"]["digest"], setup["k1"]["digest"]]
    assert [r["sitting"] for r in rows] == [False, True]
    links = rows[0]["links"]
    assert links["hub"] == f"https://hub.hippius.com/{setup['k2']['hub_repo']}"
    assert links["weights"] == links["hub"] + "/resolve/main/weights.safetensors"
    assert links["provenance"].endswith(f"champions/lane_b/{setup['k2']['digest']}/PROVENANCE.json")


def test_kings_refuses_an_index_signed_by_someone_else(setup, capsys):
    other = kp.build_index([setup["k1"]], keypair("other"), sitting=None)
    p = setup["tmp"] / "other.json"
    p.write_bytes(kp.index_bytes(other))
    code = _cli(["lane-b", "kings", "--index-url", p.as_uri(), "--chain-toml",
                 str(setup["chain"]), "--json"])
    doc = json.loads(capsys.readouterr().out)
    assert code != 0 and doc["error"]["code"] == "index_signature_invalid"


def test_pull_king_cli_downloads_the_sitting_king(setup, capsys, monkeypatch):
    import cascade.miner.lane_d_pull_king as d

    monkeypatch.setattr(d, "anonymous_hub_api", lambda: setup["hub"])
    dest = setup["tmp"] / "king"
    code = _cli(["lane-b", "pull-king", "--out", str(dest), "--index-url", setup["url"],
                 "--chain-toml", str(setup["chain"]), "--json"])
    doc = json.loads(capsys.readouterr().out)
    assert code == 0 and doc["ok"], doc
    assert doc["data"]["digest"] == setup["k1"]["digest"]
    for name, data in setup["f1"].items():
        assert (dest / name).read_bytes() == data
    prov = json.loads((dest / "PROVENANCE.json").read_text())
    assert prov["king"] == setup["k1"] and prov["sitting"] is True


def test_default_index_url_is_the_public_manifest_store():
    class S:
        s3_endpoint = "https://s3.hippius.com/"
        manifest_bucket = "cascade-manifests"

    assert lbk.default_index_url(S) == \
        "https://s3.hippius.com/cascade-manifests/champions/lane_b/index.json"
