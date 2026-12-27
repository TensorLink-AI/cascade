"""``cascade lane-b kings`` / ``cascade lane-b pull-king``: list and download
the crowned lane B (Model design, Track A) kings (owner 2026-12-26).

Every crowned lane B king is published by the main validator
(:mod:`cascade.laneb_arch.king_publish`): its model code (``model/``),
``config.json``, ``weights.safetensors`` and ``entry.json`` go to one PUBLIC
Hippius Hub repo per king, ``{[storage] hub_namespace}/laneb-king-{hotkey8}-
{digest12}``, and the signed index ``champions/lane_b/index.json`` on the
public manifest store lists every king (digest, hotkey, uid, crown block,
target LCB, format, context, Hub repo) and names the sitting one.

``kings`` GETs the index (no credential), verifies its sr25519 signature
against the pinned main-validator hotkey ``[manifest] validator_hotkey`` and
prints every king with its public links (the Hub repo page, the direct
``resolve/main`` download URLs and ``champions/lane_b/<digest>/
PROVENANCE.json``). ``pull-king`` picks the sitting king (else the newest
crown; a king marked ``vacated``, a copy of another miner's private entry,
is never picked by default: owner 2026-12-27) or ``--digest``, pulls ``entry.json`` from the king's Hub repo
anonymously, requires it to hash to the signed digest, then pulls each file
it lists and requires its sha256 and byte count to match; ``--out`` is
written only when everything verified.

Read-only: nothing is signed or uploaded, torch is never imported and the
downloaded model code is never imported or run (it is miner-submitted: read
it before you run it).
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import shutil
from pathlib import Path

from .output import NETWORK, OK, REJECTED, USAGE, reporter

MAX_ENTRY_BYTES = 1024 * 1024
HUB_REPO_TYPE = "model"
_CHUNK = 1 << 20
NO_KING_HINT = ("Until the first lane B crown the bar is the pinned reference: "
                "`cascade lane-b pull-reference`.")


def _kp():
    return importlib.import_module("cascade.laneb_arch.king_publish")


def _d():
    return importlib.import_module("cascade.miner.lane_d_pull_king")


def _err(code: str, message: str, exit_code: int = REJECTED):
    return _d().PullError(code, message, exit_code)


# ── the commands ─────────────────────────────────────────────────────────────


def add_lane_b_kings(lsub) -> None:
    def common(p):
        p.add_argument("--index-url", default=None,
                       help="Where the signed champions/lane_b/index.json is read (default: the "
                            "public manifest store of [storage] in chain.toml). It is verified "
                            "against [manifest] validator_hotkey wherever it comes from.")
        p.add_argument("--chain-toml", type=Path, default=None, help="Override chain.toml path.")

    k = lsub.add_parser("kings", help="List every crowned lane B king with its public links "
                                      "(signed index); read-only.")
    common(k)
    k.set_defaults(func=cmd_lane_b_kings, command="lane-b kings")

    p = lsub.add_parser("pull-king", help="Download a crowned lane B king (code + weights) from "
                                          "the Hippius Hub, checked against the signed index; "
                                          "read-only.")
    p.add_argument("--digest", default=None,
                   help="A crowned king's digest (64 hex, or a unique prefix) from `cascade "
                        "lane-b kings`; default the sitting king (else the newest crown).")
    p.add_argument("--out", type=Path, default=None,
                   help="Folder to write the king into (default ./lane-b-king-<digest12>); it "
                        "must be absent or empty.")
    common(p)
    p.set_defaults(func=cmd_lane_b_pull_king, command="lane-b pull-king")


def default_index_url(storage) -> str:
    return f"{_kp().store_base_url(storage)}/{_kp().INDEX_KEY}"


def _context(args):
    from ..shared.config import load_chain_config

    cfg = load_chain_config(args.chain_toml)
    signer = str(getattr(cfg.manifest, "validator_hotkey", "") or "").strip()
    if not signer:
        raise _err("signer_unpinned", "[manifest] validator_hotkey is empty in this chain.toml: "
                                      "the index signer is not pinned, so no index can be "
                                      "trusted", USAGE)
    url = str(args.index_url or default_index_url(cfg.storage))
    return cfg, signer, url


def load_index(url: str, signer_ss58: str, *, fetch=None) -> dict:
    """The verified lane B index at ``url``; none published yet is ``no_king``."""
    raw = (fetch or _d().fetch_index_bytes)(url)
    if raw is None:
        raise _err("no_king", f"no signed lane B index is published at {url}: no lane B king "
                              f"has been published yet. {NO_KING_HINT}")
    try:
        index = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise _err("index_invalid", f"{url} is not JSON") from None
    try:
        ok = _kp().verify_index(index, signer_ss58)
    except Exception as e:  # noqa: BLE001 — SignatureVerifierUnavailable: no verdict
        raise _err("verifier_unavailable", f"the index signature cannot be checked "
                                           f"({type(e).__name__}: {e}); install the [chain] "
                                           "extra", USAGE) from None
    if not ok:
        raise _err("index_signature_invalid",
                   f"{url} is not a lane B index signed by the pinned validator hotkey "
                   f"{signer_ss58} ([manifest] validator_hotkey); nothing downloaded")
    return index


def pick_king(index: dict, digest: str | None = None) -> dict:
    """The entry of ``digest`` (or a unique prefix), else the sitting king,
    else the newest crown that is not ``vacated`` (a vacated king is not a
    public king: only an explicit ``digest`` names one)."""
    kings = sorted(index.get("kings") or (), key=lambda k: (k["crown_block"], k["digest"]))
    if not kings:
        raise _err("no_king", f"the signed lane B index lists no king yet. {NO_KING_HINT}")
    if digest is None:
        sitting = index.get("sitting")
        public = [k for k in kings if not k.get("vacated")]
        got = next((k for k in public if k["digest"] == sitting), public[-1] if public else None)
        if got is None:
            raise _err("no_king", f"every lane B king in the signed index is vacated. "
                                  f"{NO_KING_HINT}")
        return got
    want = str(digest).strip().lower()
    hits = [k for k in kings if k["digest"].startswith(want)] if len(want) >= 8 else []
    if len(hits) != 1:
        listed = ", ".join(f"{k['digest'][:12]} (block {k['crown_block']})" for k in kings)
        raise _err("unknown_king", f"{digest!r} names {'several' if hits else 'no'} crowned "
                                   f"lane B king(s) (give 8+ hex of a digest); the index lists "
                                   f"{listed}")
    return hits[0]


def _links(king: dict, cfg) -> dict:
    return _kp().links(king, store_base=_kp().store_base_url(cfg.storage),
                       endpoint=_d().hub_endpoint())


def cmd_lane_b_kings(args) -> int:
    out = reporter(args)
    try:
        cfg, signer, url = _context(args)
        index = load_index(url, signer)
    except _d().PullError as e:
        return out.fail(e.code, e.message, e.exit_code)
    except (ValueError, OSError) as e:
        return out.fail("lane_b_kings_failed", str(e), REJECTED)
    sitting = index.get("sitting")
    rows = []
    kings = sorted(index["kings"], key=lambda k: (k["crown_block"], k["digest"]), reverse=True)
    out.info(f"lane B kings ({len(kings)}; signed index {url}, signer {signer}):")
    for k in kings:
        lk = _links(k, cfg)
        mark = "  <- sitting king" if k["digest"] == sitting else ""
        if k.get("vacated"):
            mark += f"  VACATED ({k['vacated']}): not a public king"
        out.info(f"  {k['digest'][:12]}  uid {k['uid']:<4} {k['hotkey'][:6]}…{k['hotkey'][-4:]}"
                 f"  crowned at block {k['crown_block']}  target LCB {k['target_lcb']:+.4f}"
                 f"  {k['format']} c{k['context']}{mark}")
        out.info(f"      {lk['hub']}")
        rows.append({**k, "sitting": k["digest"] == sitting, "vacated": k.get("vacated", ""),
                     "links": lk})
    if sitting is None:
        out.info("the lane B slot is vacant (no sitting king)")
    out.info("download one: cascade lane-b pull-king --digest <digest>")
    out.result(kings=rows, sitting=sitting, index_url=url, signer=signer)
    return OK


# ── the Hub pull ─────────────────────────────────────────────────────────────


def _sha256_file(path: Path) -> tuple[str, int]:
    h, n = hashlib.sha256(), 0
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(_CHUNK), b""):
            h.update(block)
            n += len(block)
    return h.hexdigest(), n


def _download(api, repo: str, name: str, dl: Path) -> Path:
    """One file of ``repo`` into the fresh folder ``dl``; its path."""
    from cascade.lane_d.mirrors import _missing

    shutil.rmtree(dl, ignore_errors=True)
    dl.mkdir(parents=True)
    try:
        got = Path(api.hf_hub_download(repo_id=repo, filename=name, repo_type=HUB_REPO_TYPE,
                                       local_dir=str(dl)))
    except Exception as e:  # noqa: BLE001 — the Hub client's own error types
        if _missing(e):
            raise _err("king_files_missing", f"{name} is not in the Hippius Hub repo {repo}") \
                from None
        if _d()._denied(e):
            raise _err("hub_auth_required",
                       f"the Hippius Hub refused an anonymous pull of {repo}/{name} "
                       f"({type(e).__name__}: {e}). Lane B king repos are published public and "
                       "pull-king takes no credential: report this to the subnet operator",
                       NETWORK) from None
        raise _err("hub_unreachable", f"pulling {repo}/{name} failed ({type(e).__name__}: {e})",
                   NETWORK) from None
    if not got.is_file():
        raise _err("king_files_missing", f"the Hub returned no file for {repo}/{name}")
    return got


def _check_out(dest: Path) -> None:
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise _err("out_not_empty", f"{dest} exists and is not an empty folder; pass a new --out",
                   USAGE)


def pull_king(king: dict, dest: Path, *, api=None, provenance: dict | None = None,
              log=lambda _line: None) -> dict:
    """Pull one verified index entry's files from its Hub repo into ``dest``
    (staged beside it, moved into place only once every hash matched)."""
    kp = _kp()
    dest = Path(dest)
    _check_out(dest)
    digest, repo = str(king["digest"]), str(king["hub_repo"])
    if api is None:
        api = _d().anonymous_hub_api()
    dest.parent.mkdir(parents=True, exist_ok=True)
    stage = dest.parent / f".{dest.name}.pull-king-{os.getpid()}"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir()
    work = stage / ".dl"
    try:
        log(f"pulling lane B king {digest[:12]} from the Hippius Hub repo {repo} (anonymous)")
        epath = _download(api, repo, kp.ENTRY_FILE, work / "entry")
        if epath.stat().st_size > MAX_ENTRY_BYTES:
            raise _err("hash_mismatch", f"{repo}/{kp.ENTRY_FILE} is oversize")
        raw = epath.read_bytes()
        try:
            manifest = json.loads(raw.decode("utf-8"))
            ok = kp.entry_digest(manifest) == digest
        except (UnicodeDecodeError, ValueError, TypeError):
            ok, manifest = False, None
        if not ok:
            raise _err("hash_mismatch", f"{repo}/{kp.ENTRY_FILE} does not hash to the signed "
                                        f"digest {digest}; nothing kept")
        try:
            files = kp.entry_files(manifest)
        except ValueError as e:
            raise _err("hash_mismatch", f"{repo}/{kp.ENTRY_FILE}: {e}; nothing kept") from None
        for i, name in enumerate(sorted(files)):
            meta = files[name]
            log(f"  {name} ({meta['bytes']} bytes)")
            got = _download(api, repo, name, work / f"{i:04d}")
            sha, size = _sha256_file(got)
            if sha != meta["sha256"] or size != meta["bytes"]:
                raise _err("hash_mismatch",
                           f"{repo}/{name} does not match the signed entry.json (sha256 "
                           f"{sha[:16]}…, {size} bytes; want {meta['sha256'][:16]}…, "
                           f"{meta['bytes']} bytes); nothing kept")
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(got, target)
        shutil.rmtree(work, ignore_errors=True)
        (stage / kp.ENTRY_FILE).write_bytes(raw)
        if provenance is not None:
            (stage / kp.PROVENANCE_FILE).write_bytes(kp.index_bytes(provenance))
        _check_out(dest)
        if dest.exists():
            dest.rmdir()
        os.replace(stage, dest)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    written = sorted(str(p.relative_to(dest)) for p in dest.rglob("*") if p.is_file())
    return {"dir": str(dest), "digest": digest, "hotkey": king["hotkey"], "uid": king["uid"],
            "crown_block": int(king["crown_block"]), "hub_repo": repo, "files": written}


def cmd_lane_b_pull_king(args) -> int:
    out = reporter(args)
    try:
        cfg, signer, url = _context(args)
        index = load_index(url, signer)
        king = pick_king(index, args.digest)
        lk = _links(king, cfg)
        dest = Path(args.out) if args.out is not None else Path(
            f"lane-b-king-{king['digest'][:12]}")
        prov = {"schema": "lane-b-king-provenance/1", "king": king,
                "sitting": king["digest"] == index.get("sitting"), "links": lk,
                "index_url": url, "signer": signer}
        res = pull_king(king, dest, provenance=prov, log=out.info)
    except _d().PullError as e:
        return out.fail(e.code, e.message, e.exit_code)
    except (ValueError, OSError) as e:
        return out.fail("lane_b_pull_king_failed", str(e), REJECTED)
    out.info(f"lane B king {king['digest']} (uid {king['uid']}, crowned at block "
             f"{king['crown_block']}) is in {res['dir']}; every file matched the signed index")
    out.info(f"public page: {lk['hub']}")
    out.info("its model/ code is miner-submitted: read it before you run it")
    if king.get("vacated"):
        out.info(f"VACATED ({king['vacated']}): not a public king; an entry built from it "
                 f"is judged as built from the private entry it copied")
    out.result(**res, links=lk, index_url=url, signer=signer)
    return OK


__all__ = ["add_lane_b_kings", "cmd_lane_b_kings", "cmd_lane_b_pull_king",
           "default_index_url", "load_index", "pick_king", "pull_king"]
