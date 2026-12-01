"""``cascade lane-d pull-king``: download the current lane D king (or a prior
one) from the Hippius Hub and check every byte (owner 2026-12-01).

A crowned lane D king is published to the Hippius Hub only (``[lane_d_ops]
king_mirrors``, default ``["hub"]``): one public model repo per king,
``{[storage] hub_namespace}/laned-king-c{context}-{hotkey8}`` (``hotkey8`` lowercased)
(:func:`cascade.lane_d.publish.hub_repo`), holding the entry's four files
and its ``manifest.json``. The signed index ``champions/lane_d/index.json`` on
the public manifest store lists every king (context, digest, crown block,
LCB, gate, sentinel, licence).

The command:

1. GETs the index (no credential) and verifies its sr25519 signature against
   the pinned main-validator hotkey ``[manifest] validator_hotkey``, the
   signer of the lane D reports and the index (``LANED_SIGNER_SS58``); an
   index that does not verify is refused and nothing is downloaded;
2. picks the newest crowned king (the current KING_D) or ``--digest``;
3. pulls the king's ``manifest.json`` from its Hub repo ANONYMOUSLY through
   ``huggingface_hub.HfApi(endpoint=https://hub.hippius.com, token=False)``
   (the Hippius Hub serves models over the huggingface_hub API since
   2026-12-01; the endpoint is per instance, ``HF_ENDPOINT`` / ``HF_TOKEN``
   are never read or set, and no ambient credential is sent) and
   requires it to hash to the signed digest (the canonical-manifest sha256,
   :func:`cascade.lane_d.intake.manifest_digest`) and to list exactly the four
   lane D files;
4. pulls each file and requires its sha256 and size to equal the manifest's;
5. writes ``--out`` only when everything verified: ``config.json``,
   ``weights.safetensors``, ``forecast_wrapper.py``, ``model.py``,
   ``manifest.json`` and the king's repo cards ``PROVENANCE.json`` /
   ``MODEL_CARD.md`` (rendered from the signed index entry by the same
   functions that write ``champions/lane_d/<digest>/``). On any refusal the
   partial download is removed and ``--out`` is left as it was.

Read-only: nothing is signed, committed or uploaded, no GPU is used and
torch is never imported. The lane D modules are loaded at call time (W9
invariant 12: ``cascade.miner.lane_d`` loads this module by name).
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import shutil
import urllib.error
import urllib.request
from pathlib import Path

from .output import NETWORK, OK, REJECTED, USAGE, reporter

MAX_INDEX_BYTES = 16 * 1024 * 1024
MAX_MANIFEST_BYTES = 1024 * 1024
TIMEOUT_S = 60
HUB_REPO_TYPE = "model"
_CHUNK = 1 << 20
# HTTP answers that mean "no index object is readable there": the public
# bucket answers 403 (not 404) for a key that does not exist yet.
_ABSENT_HTTP = (403, 404)
NO_KING_HINT = ("Until the first lane D crown the bar is the house (the lane A king, BF16), "
                "which is not published: score against it with `cascade lane-d example-round` "
                "(it stores the house's score on every window).")


class PullError(Exception):
    """A typed refusal: ``code``, a human message and the CLI exit code."""

    def __init__(self, code: str, message: str, exit_code: int = REJECTED):
        super().__init__(f"{code}: {message}")
        self.code, self.message, self.exit_code = code, message, exit_code


def _publish():
    return importlib.import_module("cascade.lane_d.publish")


def _intake():
    return importlib.import_module("cascade.lane_d.intake")


# ── the command ─────────────────────────────────────────────────────────────


def add_lane_d_pull_king(lsub) -> None:
    p = lsub.add_parser(
        "pull-king", help="Download the current lane D king (or --digest) from the Hippius "
                          "Hub, checked against the signed index; read-only.")
    p.add_argument("--digest", default=None,
                   help="A crowned king's digest (64 hex) from the signed index; default the "
                        "current king (the newest crown).")
    p.add_argument("--out", type=Path, default=None,
                   help="Folder to write the king into (default ./lane-d-king-<digest12>); it "
                        "must be absent or empty.")
    p.add_argument("--index-url", default=None,
                   help="Where the signed champions/lane_d/index.json is read (default: the "
                        "public manifest store of [storage] in chain.toml). It is verified "
                        "against [manifest] validator_hotkey wherever it comes from.")
    p.add_argument("--chain-toml", type=Path, default=None, help="Override chain.toml path.")
    p.set_defaults(func=cmd_lane_d_pull_king, command="lane-d pull-king")


def default_index_url(storage) -> str:
    endpoint = str(getattr(storage, "s3_endpoint", "") or "https://s3.hippius.com")
    bucket = str(getattr(storage, "manifest_bucket", "") or "cascade-manifests")
    return f"{endpoint.rstrip('/')}/{bucket}/{_publish().INDEX_KEY}"


def cmd_lane_d_pull_king(args) -> int:
    from ..shared.config import load_chain_config
    from ..shared.config.lane_d_ops import lane_d_ops_config

    out = reporter(args)
    try:
        cfg = load_chain_config(args.chain_toml)
        signer = str(getattr(cfg.manifest, "validator_hotkey", "") or "").strip()
        if not signer:
            raise PullError("signer_unpinned",
                            "[manifest] validator_hotkey is empty in this chain.toml: the "
                            "index signer is not pinned, so no index can be trusted", USAGE)
        url = str(args.index_url or default_index_url(cfg.storage))
        index = load_index(url, signer)
        king = pick_king(index, args.digest)
        dest = Path(args.out) if args.out is not None else Path(
            f"lane-d-king-{king['digest'][:12]}")
        res = pull_king(king, dest,
                        namespace=str(getattr(cfg.storage, "hub_namespace", "") or "cascade"),
                        king_mirrors=lane_d_ops_config(cfg).king_mirrors, log=out.info)
    except PullError as e:
        return out.fail(e.code, e.message, e.exit_code)
    except (ValueError, OSError) as e:
        return out.fail("lane_d_pull_king_failed", str(e), REJECTED)
    nxt = next_command(res["dir"], int(king["context"]))
    out.info(f"lane D king {king['digest']} (c{king['context']}, crowned at block "
             f"{king['crown_block']}) is in {res['dir']}; every file matched the signed index")
    out.info(f"next: {nxt}")
    out.result(**res, index_url=url, signer=signer, next=nxt)
    return OK


def next_command(directory: str, king_context: int) -> str:
    return (f"cascade lane-d test YOUR_CKPT --king {directory} --king-context {king_context} "
            "--context YOUR_CONTEXT --series YOUR_SERIES.npz")


# ── the signed index ────────────────────────────────────────────────────────


def fetch_index_bytes(url: str) -> bytes | None:
    """The index bytes at ``url`` (http(s) or file), ``None`` when no index
    object is there (HTTP 403/404, a missing file). No credential is sent."""
    if not isinstance(url, str) or url.split(":", 1)[0].lower() not in ("http", "https", "file"):
        raise PullError("bad_index_url", f"--index-url must be http(s) or file: {url!r}", USAGE)
    req = urllib.request.Request(url, method="GET", headers={"Accept-Encoding": "identity"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
            data = r.read(MAX_INDEX_BYTES + 1)
    except urllib.error.HTTPError as e:
        e.close()
        if e.code in _ABSENT_HTTP:
            return None
        raise PullError("index_unreachable", f"HTTP {e.code} reading {url}", NETWORK) from None
    except urllib.error.URLError as e:
        if isinstance(e.reason, FileNotFoundError) or "No such file" in str(e.reason):
            return None
        raise PullError("index_unreachable", f"{url}: {e.reason}", NETWORK) from None
    except OSError as e:
        raise PullError("index_unreachable", f"{type(e).__name__} reading {url}",
                        NETWORK) from None
    if len(data) > MAX_INDEX_BYTES:
        raise PullError("index_invalid", f"{url} is larger than {MAX_INDEX_BYTES} bytes")
    return data


def load_index(url: str, signer_ss58: str, *, fetch=fetch_index_bytes) -> dict:
    """The verified index at ``url``. No index at all is ``no_king``; an index
    that is not ``signer_ss58``'s signature is ``index_signature_invalid``."""
    raw = fetch(url)
    if raw is None:
        raise PullError("no_king", f"no signed lane D index is published at {url}: no lane D "
                                   f"king has been crowned yet. {NO_KING_HINT}")
    try:
        index = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise PullError("index_invalid", f"{url} is not JSON") from None
    try:
        ok = _publish().verify_index(index, signer_ss58)
    except Exception as e:  # noqa: BLE001 — SignatureVerifierUnavailable: no verdict
        raise PullError("verifier_unavailable",
                        f"the index signature cannot be checked ({type(e).__name__}: {e}); "
                        "install the [chain] extra", USAGE) from None
    if not ok:
        raise PullError("index_signature_invalid",
                        f"{url} is not a lane D index signed by the pinned validator hotkey "
                        f"{signer_ss58} ([manifest] validator_hotkey); nothing downloaded")
    return index


def pick_king(index: dict, digest: str | None = None) -> dict:
    """The index entry of ``digest``, else the current king (newest crown)."""
    kings = sorted(index.get("kings") or (), key=lambda k: (k["crown_block"], k["digest"]))
    if not kings:
        raise PullError("no_king", f"the signed lane D index lists no king yet. {NO_KING_HINT}")
    if digest is None:
        king = kings[-1]
    else:
        king = next((k for k in kings if k["digest"] == str(digest).strip().lower()), None)
        if king is None:
            listed = ", ".join(f"{k['digest']} (block {k['crown_block']})" for k in kings)
            raise PullError("unknown_king",
                            f"{digest!r} is not a crowned lane D king; the index lists {listed}")
    if isinstance(king.get("takedown"), dict):
        td = king["takedown"]
        raise PullError("king_taken_down",
                        f"king {king['digest']} was unpublished at block {td.get('block')} after "
                        f"a {td.get('reason')} claim; its weights are no longer on the Hub")
    return king


# ── the Hub pull ────────────────────────────────────────────────────────────


HIPPIUS_HUB_ENDPOINT = "https://hub.hippius.com"
HIPPIUS_HUB_ENDPOINT_ENV = "HIPPIUS_HF_ENDPOINT"


def hub_endpoint() -> str:
    """The Hippius Hub endpoint: ``HIPPIUS_HF_ENDPOINT`` (an override for a
    mirror or testnet) or :data:`HIPPIUS_HUB_ENDPOINT`. Never ``HF_ENDPOINT``."""
    return str(os.environ.get(HIPPIUS_HUB_ENDPOINT_ENV) or HIPPIUS_HUB_ENDPOINT).rstrip("/")


def anonymous_hub_api():
    """``huggingface_hub.HfApi`` on the Hippius Hub endpoint with the anonymous
    sentinel ``token=False``: no env token or cached login is consulted, and
    the endpoint is this instance's only (the global ``HF_ENDPOINT`` is not
    touched)."""
    try:
        from huggingface_hub import HfApi
    except ImportError as e:
        raise PullError("huggingface_hub_missing",
                        f"pulling from the Hippius Hub needs huggingface_hub: pip install -e "
                        f"'.[hippius]' ({e})", USAGE) from None
    return HfApi(endpoint=hub_endpoint(), token=False)


def _sha256_file(path: Path) -> tuple[str, int]:
    h, n = hashlib.sha256(), 0
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(_CHUNK), b""):
            h.update(block)
            n += len(block)
    return h.hexdigest(), n


def _denied(exc: BaseException) -> bool:
    status = getattr(getattr(exc, "response", None), "status_code", None)
    text = f"{type(exc).__name__} {exc}".lower()
    return status in (401, 403) or any(
        s in text for s in ("401", "403", "unauthorized", "forbidden", "authentication"))


def _download(api, repo: str, name: str, work: Path) -> Path:
    """One file of ``repo`` into a fresh folder under ``work``; its path."""
    from cascade.lane_d.mirrors import _missing

    dl = work / f".dl-{name}"
    shutil.rmtree(dl, ignore_errors=True)
    dl.mkdir(parents=True)
    try:
        got = Path(api.hf_hub_download(repo_id=repo, filename=name, repo_type=HUB_REPO_TYPE,
                                       local_dir=str(dl)))
    except PullError:
        raise
    except Exception as e:  # noqa: BLE001 — the Hub client's own error types
        if _missing(e):
            raise PullError("king_files_missing",
                            f"{name} is not in the Hippius Hub repo {repo}") from None
        if _denied(e):
            raise PullError("hub_auth_required",
                            f"the Hippius Hub refused an anonymous pull of {repo}/{name} "
                            f"({type(e).__name__}: {e}). Lane D king repos are published public "
                            "and pull-king takes no credential: report this to the subnet "
                            "operator", NETWORK) from None
        raise PullError("hub_unreachable",
                        f"pulling {repo}/{name} failed ({type(e).__name__}: {e})",
                        NETWORK) from None
    if not got.is_file():
        raise PullError("king_files_missing", f"the Hub returned no file for {repo}/{name}")
    return got


def _check_out(dest: Path) -> None:
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise PullError("out_not_empty",
                        f"{dest} exists and is not an empty folder; pass a new --out", USAGE)


def pull_king(king: dict, dest: Path, *, namespace: str, king_mirrors=None, api=None,
              log=lambda _line: None) -> dict:
    """Pull one verified index entry's files from its Hub repo into ``dest``.
    Everything lands in a sibling staging folder first and is moved into
    ``dest`` only once every hash matched; a refusal removes it."""
    pub, intake = _publish(), _intake()
    dest = Path(dest)
    _check_out(dest)
    digest, context, hotkey = str(king["digest"]), int(king["context"]), str(king["hotkey"])
    repo = pub.hub_repo(namespace, context, hotkey)
    if api is None:
        api = anonymous_hub_api()
    dest.parent.mkdir(parents=True, exist_ok=True)
    stage = dest.parent / f".{dest.name}.pull-king-{os.getpid()}"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir()
    try:
        log(f"pulling lane D king {digest[:12]} from the Hippius Hub repo {repo} "
            "(anonymous)")
        mpath = _download(api, repo, intake.MANIFEST_OBJECT, stage)
        if mpath.stat().st_size > MAX_MANIFEST_BYTES:
            raise PullError("hash_mismatch", f"{repo}/{intake.MANIFEST_OBJECT} is oversize")
        raw = mpath.read_bytes()
        try:
            manifest = json.loads(raw.decode("utf-8"))
            ok = intake.manifest_digest(manifest) == digest
            files = dict(manifest["files"])
        except (UnicodeDecodeError, ValueError, KeyError, TypeError):
            ok, files = False, {}
        if not ok:
            raise PullError("hash_mismatch",
                            f"{repo}/{intake.MANIFEST_OBJECT} does not hash to the signed digest "
                            f"{digest}; nothing kept")
        if set(files) != set(intake.ALLOWED_FILES):
            raise PullError("hash_mismatch",
                            f"the king's manifest lists {sorted(files)}, not the lane D files "
                            f"{list(intake.ALLOWED_FILES)}; nothing kept")
        (stage / intake.MANIFEST_OBJECT).write_bytes(raw)
        shutil.rmtree(stage / f".dl-{intake.MANIFEST_OBJECT}", ignore_errors=True)
        for name in sorted(files):
            meta = files[name]
            log(f"  {name} ({int(meta['size'])} bytes)")
            got = _download(api, repo, name, stage)
            sha, size = _sha256_file(got)
            if sha != str(meta["sha256"]) or size != int(meta["size"]):
                raise PullError("hash_mismatch",
                                f"{repo}/{name} does not match the signed manifest (sha256 "
                                f"{sha[:16]}…, {size} bytes; want {str(meta['sha256'])[:16]}…, "
                                f"{int(meta['size'])} bytes); nothing kept")
            os.replace(got, stage / name)
            shutil.rmtree(stage / f".dl-{name}", ignore_errors=True)
        names = pub.king_mirror_names(king_mirrors)
        (stage / pub.PROVENANCE_FILE).write_bytes(pub.index_bytes(pub.provenance(king, names)))
        (stage / pub.MODEL_CARD_FILE).write_text(pub.model_card(king, names), encoding="utf-8")
        _check_out(dest)
        if dest.exists():
            dest.rmdir()
        os.replace(stage, dest)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    written = sorted(p.name for p in dest.iterdir())
    return {"dir": str(dest), "digest": digest, "context": context, "hotkey": hotkey,
            "crown_block": int(king["crown_block"]), "hub_repo": repo, "files": written}


__all__ = ["HIPPIUS_HUB_ENDPOINT", "PullError", "add_lane_d_pull_king", "anonymous_hub_api",
           "cmd_lane_d_pull_king", "hub_endpoint",
           "default_index_url", "fetch_index_bytes", "load_index", "next_command",
           "pick_king", "pull_king"]
