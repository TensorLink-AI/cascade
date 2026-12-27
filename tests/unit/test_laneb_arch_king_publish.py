"""Lane B king publication (owner 2026-12-26: "We need lane b kings public
automatically on hippius with links via miner cli").

Every crowned arch king in the lane B state (history + sitting win) is copied
vault -> king mirror with lane D's spool / stream / read-back machinery
(lane B's EntryLayout), and champions/lane_b/index.json is re-signed. The
vault, the mirror and the public store are the filesystem adapters under
tmp_path; the signer is a fixed //laneb-kings-* test key. No network, no
torch, no real credential.
"""

from __future__ import annotations

import configparser
import hashlib
import json
import re
import shlex
import socket
from collections import namedtuple
from pathlib import Path

import pytest

from cascade.lane_d import publish as dpub
from cascade.lane_d import storage as dstorage
from cascade.lane_d.storage import FilesystemStorage
from cascade.laneb_arch import king_publish as kp
from cascade.laneb_arch.artifact import canonical
from cascade.shared.lane_b import DomainWin, LaneBState

REPO = Path(__file__).resolve().parents[2]
SYSTEMD = REPO / "deploy" / "laned" / "systemd"
HK1 = "5CcZ2MyTF21S7Jyn4fUCHZP39YLnb1niVaMc1g4yndEZgwsA"
HK2 = "5GLSfDutTZaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
CHUNK = 64


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("lane B king publication tests must not touch the network")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


def keypair(name: str):
    try:
        from bittensor.sp_core import Keypair
    except ImportError:
        from bittensor import Keypair
    return Keypair.create_from_uri(f"//laneb-kings-{name}")


@pytest.fixture
def signer():
    return keypair("validator")


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def write_entry(vault: FilesystemStorage, hotkey: str, seed: int) -> tuple[str, dict, dict]:
    """A lane B entry in the vault exactly as the intake stores it."""
    files = {
        "config.json": json.dumps({"seed": seed}).encode(),
        "model/__init__.py": f"# entry {seed}\n".encode(),
        "model/blocks/mix.py": f"X = {seed}\n".encode(),
        "weights.safetensors": b"".join(hashlib.sha256(f"w{seed}{i}".encode()).digest()
                                        for i in range(40)),
    }
    manifest = {"format": "laneb-arch/1", "context": 4096,
                "files": {n: {"sha256": _sha(b), "bytes": len(b)} for n, b in files.items()}}
    digest = _sha(canonical(manifest))
    prefix = f"lane-b-arch/{hotkey}/{digest}/"
    vault.put(prefix + "entry.json", json.dumps(manifest, indent=1).encode())  # not canonical
    for n, b in files.items():
        vault.put(prefix + n, b)
    return digest, manifest, files


def win(hotkey, uid, block, digest, bar="", rid="r"):
    return DomainWin(domain="arch", hotkey=hotkey, uid=uid, round_id=f"{rid}{block}",
                     merge_block=block, target_lcb=0.05 * uid / 100, rebased_pointer=digest,
                     king_pointer=bar, targets=("arch",))


@pytest.fixture
def world(tmp_path, signer, monkeypatch):
    vault = FilesystemStorage(tmp_path / "vault")
    d1, m1, f1 = write_entry(vault, HK1, 1)
    d2, m2, f2 = write_entry(vault, HK2, 2)
    state = LaneBState()
    w1, w2 = win(HK1, 81, 9787500, d1), win(HK2, 160, 9800100, d2, bar=d1)
    state.history = [w1, w2]
    state.wins = {"arch": w2}
    sp = tmp_path / "validator_state.db.lane_b.json"
    sp.write_text(state.to_json())
    monkeypatch.setattr(kp, "_signer", lambda args: signer)
    ns = {"tmp": tmp_path, "vault": vault, "state": sp, "d1": d1, "d2": d2,
          "m1": m1, "m2": m2, "f1": f1, "f2": f2, "mirror": tmp_path / "hub",
          "store": tmp_path / "store", "index": tmp_path / "out" / "index.json"}
    return ns


def argv(w, *extra):
    return ["--state", str(w["state"]), "--index", str(w["index"]),
            "--signer-ss58", keypair("validator").ss58_address,
            "--vault-dir", str(w["tmp"] / "vault"), "--mirror", f"hub={w['mirror']}",
            "--index-store-dir", str(w["store"]), *extra]


def run(capsys, args) -> tuple[int, dict]:
    code = kp.main(args)
    return code, json.loads(capsys.readouterr().out.strip().splitlines()[-1])


# ── which kings ──────────────────────────────────────────────────────────────


def test_crowned_kings_reads_history_and_sitting_win_once_each(world):
    st = kp.load_state(world["state"])
    kings = kp.crowned_kings(st)
    assert [k["digest"] for k in kings] == [world["d1"], world["d2"]]
    assert kings[0] == {"digest": world["d1"], "hotkey": HK1, "uid": 81, "crown_block": 9787500,
                        "round_id": "r9787500", "target_lcb": pytest.approx(0.0405),
                        "bar_digest": ""}
    assert kp.sitting_digest(st) == world["d2"]
    # a king re-crowned later stays at its first crown; a vacant slot sits nobody
    st.history.append(win(HK1, 81, 9900000, world["d1"]))
    st.wins = {}
    assert [k["crown_block"] for k in kp.crowned_kings(st)] == [9787500, 9800100]
    assert kp.sitting_digest(st) is None
    # other slots' wins are not lane B arch kings
    st.history.append(DomainWin(domain="energy", hotkey=HK1, uid=1, round_id="x",
                                merge_block=1, rebased_pointer="a" * 64))
    assert "a" * 64 not in {k["digest"] for k in kp.crowned_kings(st)}


# ── the index ───────────────────────────────────────────────────────────────


def _entry(d, block=1, hk=HK1):
    return {"digest": d, "hotkey": hk, "uid": 5, "crown_block": block, "round_id": "r",
            "target_lcb": 0.1, "bar_digest": "", "format": "laneb-arch/1", "context": 4096,
            "hub_repo": kp.hub_repo("cascade", hk, d)}


def test_index_signs_verifies_and_refuses_tampering(signer):
    a, b = "a" * 64, "b" * 64
    idx = kp.build_index([_entry(b, 9), _entry(a, 3)], signer, sitting=b)
    assert idx["schema"] == "lane-b-index/1" and idx["sitting"] == b
    assert [k["digest"] for k in idx["kings"]] == [a, b]          # crown order
    assert kp.verify_index(idx, signer.ss58_address)
    assert not kp.verify_index(idx, keypair("other").ss58_address)
    bad = json.loads(json.dumps(idx))
    bad["kings"][0]["uid"] = 6
    assert not kp.verify_index(bad, signer.ss58_address)
    bad = json.loads(json.dumps(idx))
    bad["sitting"] = a
    assert not kp.verify_index(bad, signer.ss58_address)
    with pytest.raises(dpub.PublishError):
        kp.build_index([_entry(a)], signer, sitting=b)            # sitting must be indexed
    with pytest.raises(dpub.PublishError):
        kp.build_index([_entry(a), _entry(a, 2)], signer, sitting=None)
    with pytest.raises(dpub.PublishError):
        kp.build_index([{**_entry(a), "extra": 1}], signer, sitting=None)


def test_hub_repo_is_lowercase_oci_and_one_per_king():
    r1 = kp.hub_repo("cascade", HK1, "3ef325782e02" + "0" * 52)
    assert r1 == "cascade/laneb-king-5ccz2myt-3ef325782e02"
    assert dpub.OCI_REPO_RE.match(r1)
    assert kp.hub_repo("cascade", HK1, "1" * 64) != r1


@pytest.mark.parametrize("bad", ["../x.py", "/etc/passwd", "model/.hidden.py", "model/x.txt",
                                 "run.sh", "model/a/b/c.py", "model\\x.py", "model//x.py"])
def test_entry_files_refuses_paths_outside_an_entry(bad):
    rec = {"sha256": "0" * 64, "bytes": 1}
    m = {"files": {"config.json": rec, "weights.safetensors": rec, "model/__init__.py": rec,
                   bad: rec}}
    with pytest.raises(ValueError):
        kp.entry_files(m)


def test_mirror_names_follow_lane_d_king_mirrors():
    assert kp.lane_b_mirror_names(("hub",)) == ("hub",)
    assert kp.lane_b_mirror_names(("hub", "r2", "hf")) == ("hub", "r2")
    with pytest.raises(ValueError):
        kp.lane_b_mirror_names(("hf",))


def test_lane_d_layout_is_unchanged():
    d = "c" * 64
    assert dpub.LANE_D_LAYOUT.mirror_prefix(d) == dpub.mirror_prefix(d) == f"lane-d-kings/{d}/"
    assert dpub.LANE_D_LAYOUT.manifest_object == "manifest.json"
    assert dpub.LANE_D_LAYOUT.size_field == "size"
    assert kp.LAYOUT.mirror_prefix(d) == f"lane-b-kings/{d}/"
    assert dpub.INDEX_KEY == "champions/lane_d/index.json" and kp.INDEX_KEY != dpub.INDEX_KEY


# ── the job ─────────────────────────────────────────────────────────────────


def test_dry_run_plans_every_crowned_king_and_writes_nothing(world, capsys):
    code, out = run(capsys, argv(world, "--dry-run"))
    assert code == 0 and out["action"] == "planned"
    assert [k["digest"] for k in out["planned"]] == [world["d1"], world["d2"]]
    assert not world["index"].exists() and not world["mirror"].exists()
    assert not world["store"].exists()


def test_publish_copies_code_and_weights_and_signs_the_index(world, capsys, signer):
    code, out = run(capsys, argv(world))
    assert code == 0 and out["action"] == "published" and out["failed"] == []
    hub = FilesystemStorage(world["mirror"])
    for d, files in ((world["d1"], world["f1"]), (world["d2"], world["f2"])):
        prefix = f"lane-b-kings/{d}/"
        for name, data in files.items():
            assert hub.get(prefix + name) == data
        entry = json.loads(hub.get(prefix + "entry.json"))
        assert kp.entry_digest(entry) == d
        assert d in hub.get(prefix + "README.md").decode()
    assert dpub.verify_mirrors(world["d1"], {"hub": hub}, kp.LAYOUT) == {"hub": "ok"}
    store = FilesystemStorage(world["store"])
    idx = json.loads(store.get(kp.INDEX_KEY))
    assert kp.verify_index(idx, signer.ss58_address)
    assert json.loads(world["index"].read_text()) == idx
    assert idx["sitting"] == world["d2"]
    k1 = idx["kings"][0]
    assert (k1["digest"], k1["uid"], k1["crown_block"], k1["context"], k1["format"]) == (
        world["d1"], 81, 9787500, 4096, "laneb-arch/1")
    assert k1["hub_repo"] == kp.hub_repo("cascade", HK1, world["d1"])
    prov = json.loads(store.get(kp.provenance_key(world["d2"])))
    assert prov["king"] == idx["kings"][1]
    assert set(prov["files"]) == set(world["f2"])
    assert prov["links"]["hub"].endswith(idx["kings"][1]["hub_repo"])
    assert prov["links"]["weights"].endswith("/resolve/main/weights.safetensors")
    # nothing left in the spool directory
    assert not list(world["index"].parent.glob(f"{dpub.SPOOL_PREFIX}*"))
    # idempotent
    code, out = run(capsys, argv(world))
    assert code == 0 and out["action"] == "current"


def test_new_crown_appends_and_vacated_slot_only_resigns(world, capsys, signer):
    run(capsys, argv(world))
    st = kp.load_state(world["state"])
    st.wins = {}                                           # the king lost its slot
    world["state"].write_text(st.to_json())
    code, out = run(capsys, argv(world))
    assert code == 0 and out["planned"] == [] and out["action"] == "published"
    idx = json.loads(world["index"].read_text())
    assert idx["sitting"] is None and len(idx["kings"]) == 2
    # a new crown, and a king evicted from the bounded history stays indexed
    d3, _, _ = write_entry(world["vault"], HK1, 3)
    w3 = win(HK1, 81, 9802800, d3, bar=world["d2"])
    st.history, st.wins = [w3], {"arch": w3}
    world["state"].write_text(st.to_json())
    code, out = run(capsys, argv(world))
    assert code == 0 and [k["digest"] for k in out["planned"]] == [d3]
    idx = json.loads(world["index"].read_text())
    assert [k["digest"] for k in idx["kings"]] == [world["d1"], world["d2"], d3]
    assert idx["sitting"] == d3 and kp.verify_index(idx, signer.ss58_address)


def _vacate(st, digest, parent="9" * 64):
    from cascade.laneb_arch.jobs import Ledger

    Ledger(st).record_lineage_vacate(digest, settlement=1, hotkey=HK1, coldkey="ck", uid=81,
                                     reveal_ts=1, record={"code": kp.VACATED_DERIVED,
                                                          "parent": parent})


def test_a_king_vacated_as_a_copy_is_marked_and_never_published(world, capsys, signer):
    """Owner 2026-12-27: a king vacated as derived from private (3ef32578) is
    not a public king: an indexed one is marked ``vacated`` (index re-signed,
    still verifies), one not yet indexed is never published."""
    from cascade.laneb_arch import crown

    assert kp.VACATED_DERIVED == crown.LINEAGE_VACATE
    run(capsys, argv(world))
    st = kp.load_state(world["state"])
    _vacate(st, world["d1"])
    st.wins = {}
    world["state"].write_text(st.to_json())
    assert kp.vacated_kings(kp.load_state(world["state"])) == {world["d1"]: "derived_from_private"}
    code, out = run(capsys, argv(world, "--dry-run"))
    assert code == 0 and out["action"] == "planned" and out["vacated"] == [world["d1"]]
    code, out = run(capsys, argv(world))
    assert code == 0 and out["action"] == "published" and out["vacated"] == [world["d1"]]
    idx = json.loads(world["index"].read_text())
    assert kp.verify_index(idx, signer.ss58_address)
    assert [k.get("vacated") for k in idx["kings"]] == ["derived_from_private", None]
    code, out = run(capsys, argv(world))
    assert code == 0 and out["action"] == "current"           # marked once
    # a newly crowned king vacated before its publication is never published
    d3, _, _ = write_entry(world["vault"], HK1, 3)
    w3 = win(HK1, 81, 9802800, d3, bar=world["d2"])
    st.history.append(w3)
    _vacate(st, d3)
    world["state"].write_text(st.to_json())
    code, out = run(capsys, argv(world))
    assert code == 0 and out["planned"] == [] and out["action"] == "current"
    assert not FilesystemStorage(world["mirror"]).list(f"lane-b-kings/{d3}/")


def test_the_vacated_field_is_checked(signer):
    a = "a" * 64
    idx = kp.build_index([{**_entry(a), "vacated": "derived_from_private"}], signer,
                         sitting=None)
    assert kp.verify_index(idx, signer.ss58_address)
    for bad in ("", "Bad Reason", 1):
        with pytest.raises(dpub.PublishError):
            kp.check_king({**_entry(a), "vacated": bad})


def test_a_corrupt_vault_entry_fails_alone(world, capsys, signer):
    w2 = f"lane-b-arch/{HK2}/{world['d2']}/weights.safetensors"
    world["vault"].put(w2, b"x" + world["f2"]["weights.safetensors"][1:])
    code, out = run(capsys, argv(world))
    assert code == 1
    assert [f["digest"] for f in out["failed"]] == [world["d2"]]
    assert "vault_digest_mismatch" in out["failed"][0]["reason"]
    idx = json.loads(world["index"].read_text())
    assert [k["digest"] for k in idx["kings"]] == [world["d1"]]
    assert idx["sitting"] is None                          # the sitting king is not indexed
    assert not FilesystemStorage(world["mirror"]).list(f"lane-b-kings/{world['d2']}/")


def test_index_crown_block_disagreeing_with_state_is_refused(world, capsys):
    run(capsys, argv(world))
    st = kp.load_state(world["state"])
    st.history[0] = win(HK1, 81, 1, world["d1"])
    world["state"].write_text(st.to_json())
    code, out = run(capsys, argv(world))
    assert code == 1 and "crown block" in out["reason"]


def test_an_index_that_does_not_verify_is_never_resigned(world, capsys):
    world["index"].parent.mkdir(parents=True)
    world["index"].write_text(json.dumps({"schema": kp.INDEX_SCHEMA, "kings": []}))
    code, out = run(capsys, argv(world))
    assert code == 1 and "does not verify" in out["reason"]


def test_spool_disk_low_fetches_nothing(world, capsys, monkeypatch):
    Usage = namedtuple("Usage", "total used free")
    monkeypatch.setattr(dpub.shutil, "disk_usage", lambda p: Usage(10, 10, 1000))
    code, out = run(capsys, argv(world))
    assert code == 1 and len(out["failed"]) == 2
    assert all("spool_disk_low" in f["reason"] for f in out["failed"])
    assert not world["mirror"].exists() or not FilesystemStorage(world["mirror"]).list("")
    assert not world["index"].exists()                     # nothing published: no index


def test_weights_stream_through_the_spool_in_chunks(world, capsys, monkeypatch):
    """No whole-file read of a weights file: the vault streams (get_to)."""
    monkeypatch.setattr(dstorage, "STREAM_CHUNK_BYTES", CHUNK)
    whole = []
    orig_get = FilesystemStorage.get

    def get(self, key):
        data = orig_get(self, key)
        if "lane-b-arch/" in key and not key.endswith("entry.json"):
            whole.append(key)
        return data

    monkeypatch.setattr(FilesystemStorage, "get", get)
    code, _ = run(capsys, argv(world))
    assert code == 0 and whole == []


def test_live_mirrors_hub_repo_paths_and_no_r2_unless_named():
    class Api:
        def __init__(self):
            self.uploads = []

        def create_repo(self, repo_id, **kw):
            self.repo = repo_id

        def upload_file(self, *, path_or_fileobj, path_in_repo, repo_id, **kw):
            self.uploads.append((repo_id, path_in_repo))

    class Cfg:
        class storage:
            backup_bucket = "b"

    d = "d" * 64
    king = {"digest": d, "hub_repo": kp.hub_repo("cascade", HK1, d)}
    api = Api()
    mirrors = kp.open_mirrors(Cfg, king, ("hub",), environ={}, hub_api=api)
    assert set(mirrors) == {"hub"}
    mirrors["hub"].put(f"lane-b-kings/{d}/model/__init__.py", b"x")
    assert api.uploads == [(king["hub_repo"], "model/__init__.py")]
    with pytest.raises(KeyError):
        mirrors["hub"].put(f"lane-d-kings/{d}/model/__init__.py", b"x")
    assert set(kp.open_mirrors(Cfg, king, ("hub", "r2"), environ={}, hub_api=api,
                               r2_client=object())) == {"hub", "r2"}


def test_live_publication_needs_chain_toml(world, capsys):
    args = [a for a in argv(world) if a != str(world["store"]) and a != "--index-store-dir"]
    code, out = run(capsys, args)
    assert code == 1 and "--chain-toml" in out["reason"]


# ── the systemd template ────────────────────────────────────────────────────


def test_template_ships_dry_run_and_parses_with_the_job_parser():
    cp = configparser.ConfigParser(strict=False, interpolation=None, delimiters=("=",))
    cp.optionxform = str
    cp.read_string((SYSTEMD / "cascade-laneb-king-publish.service").read_text())
    assert (SYSTEMD / "cascade-laneb-king-publish.timer").is_file()
    raw = cp.get("Service", "ExecStart")
    env = {}
    for ln in (SYSTEMD / "cascade-laned-jobs.env.example").read_text().splitlines():
        if ln.strip() and not ln.lstrip().startswith("#"):
            k, _, v = ln.partition("=")
            env[k.strip()] = v.strip() or f"/fixture/{k.strip().lower()}"
    used = set(re.findall(r"\$\{([A-Z0-9_]+)\}", raw))
    assert used <= set(env), used - set(env)
    argv_ = shlex.split(re.sub(r"\$\{([A-Z0-9_]+)\}", lambda m: env[m.group(1)], raw))
    assert argv_[:4] == ["/root/cascade/.venv/bin/python", "-P", "-m",
                         "cascade.laneb_arch.king_publish"]
    args = kp.build_arg_parser().parse_args(argv_[4:])
    assert args.dry_run
    assert cp.get("Service", "MemoryMax") == "1G"
    text = (SYSTEMD / "cascade-laneb-king-publish.service").read_text()
    assert "Environment=PYTHONPATH=/root/cascade\n" in text


def test_module_imports_no_torch():
    import subprocess
    import sys

    code = ("import sys, cascade.laneb_arch.king_publish, cascade.miner.lane_b_kings; "
            "print('torch' in sys.modules)")
    out = subprocess.run([sys.executable, "-P", "-c", code], capture_output=True, text=True,
                         cwd=str(REPO), env={"PYTHONPATH": str(REPO)}, check=True)
    assert out.stdout.strip() == "False"
