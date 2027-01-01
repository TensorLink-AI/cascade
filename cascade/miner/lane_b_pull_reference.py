"""``cascade lane-b pull-reference``: download lane B's pinned bar, the
**Cascade MoE Base - 69.02M** reference, from the Hippius Hub and check every
byte (owner 2026-12-22: miners must be able to pull what they have to beat).

Since 2026-12-22 the main validator pins this trained checkpoint as lane B's
MoE geometry base, parameter-cap base, wall reference and vacant-slot bar
(``[lane_b_arch.reference]``, docs/LANE_B_V2.md "Pinned reference"). It is
published as the public Hub repo :data:`REFERENCE_REPO` at the commit
:data:`REFERENCE_REVISION`.

The command:

1. pulls ``manifest.json`` from the repo ANONYMOUSLY (the same
   ``huggingface_hub.HfApi(endpoint=https://hub.hippius.com, token=False)``
   client as ``cascade lane-d pull-king``; ``HF_ENDPOINT`` / ``HF_TOKEN`` are
   never read) at the pinned revision, or ``--revision``;
2. requires the manifest to pin ``config.json`` and ``weights.safetensors``
   to the sha256s in this module (the validator's pins), so a moved or
   altered repo is refused even at another revision;
3. pulls each manifest file and requires its sha256 and size to equal the
   manifest's;
4. writes ``--dest`` only when everything verified, and prints the reference
   digest (the canonical-JSON digest of
   :func:`cascade.laneb_arch.config.reference_digest`, the ``reference_digest``
   on verdict rows), the stored element count read from the safetensors
   header (no torch) and the parameter cap it implies.

Read-only: nothing is signed or uploaded, no GPU is used and torch is never
imported.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
from pathlib import Path

from .lane_d_pull_king import HUB_REPO_TYPE, PullError, anonymous_hub_api
from .output import NETWORK, OK, REJECTED, USAGE, reporter

REFERENCE_LABEL = "Cascade MoE Base - 69.02M"
REFERENCE_REPO = "cascade/laneb-reference-69m"
REFERENCE_REVISION = "b249ba97657d7086c35d39f3d142a87f81c52587"
CONFIG_SHA256 = "d7c3edc63e8cfbe41023c778f847cc095b90f3f1b79c389c60e62bbcccfa4d67"
WEIGHTS_SHA256 = "9443f53be7b95fb916a8cdba604e101ef9dce47de189278d0301b2f2d0542ad9"
REFERENCE_DIGEST = "f9f797cb91f78f700c03c3611f3d682ec0870aa6ff24d94bdb95a890f868ae15"
# preset cascade-moe-v2-7m: 69,018,208 parameters + 2,688 routing-bias buffer
# elements = the header element count the param cap is taken from
REFERENCE_PARAMS = 69_018_208
REFERENCE_STORED_ELEMENTS = 69_020_896
PINNED_FILES = {"config.json": CONFIG_SHA256, "weights.safetensors": WEIGHTS_SHA256}
MANIFEST = "manifest.json"
MAX_MANIFEST_BYTES = 1024 * 1024
DEFAULT_CAP_FACTOR = 1.10
_CHUNK = 1 << 20


def add_lane_b_pull_reference(lsub) -> None:
    p = lsub.add_parser(
        "pull-reference",
        help="Download lane B's pinned bar (Cascade MoE Base - 69.02M) from the Hippius Hub, "
             "checked against the validator's pins; read-only.")
    p.add_argument("--dest", type=Path, default=None,
                   help="Folder to write the reference into (default "
                        "./laneb-reference-69m-<digest12>); it must be absent or empty.")
    p.add_argument("--revision", default=REFERENCE_REVISION,
                   help=f"Hub commit to pull (default the pinned {REFERENCE_REVISION[:12]}). "
                        "Any revision must still match the pinned file sha256s.")
    p.set_defaults(func=cmd_lane_b_pull_reference, command="lane-b pull-reference")


def reference_digest() -> str:
    """The pinned reference's digest, computed the validator's way."""
    from ..laneb_arch.config import reference_digest as digest

    return digest({"config_sha256": CONFIG_SHA256, "weights_sha256": WEIGHTS_SHA256})


def stored_elements(weights: Path) -> int:
    """The element count of ``weights.safetensors`` from its header only."""
    from ..laneb_arch.artifact import header_numel, safetensors_header

    header, _ = safetensors_header(Path(weights))
    return header_numel(header)


def _sha256_file(path: Path) -> tuple[str, int]:
    h, n = hashlib.sha256(), 0
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(_CHUNK), b""):
            h.update(block)
            n += len(block)
    return h.hexdigest(), n


def _check_dest(dest: Path) -> None:
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise PullError("out_not_empty",
                        f"{dest} exists and is not an empty folder; pass a new --dest", USAGE)


def _download(api, name: str, revision: str, work: Path) -> Path:
    dl = work / f".dl-{name}"
    shutil.rmtree(dl, ignore_errors=True)
    dl.mkdir(parents=True)
    try:
        got = Path(api.hf_hub_download(repo_id=REFERENCE_REPO, filename=name,
                                       repo_type=HUB_REPO_TYPE, revision=revision,
                                       local_dir=str(dl)))
    except Exception as e:  # noqa: BLE001 — the Hub client's own error types
        from cascade.lane_d.mirrors import _missing

        if _missing(e):
            raise PullError("reference_files_missing",
                            f"{name} is not in {REFERENCE_REPO}@{revision}") from None
        raise PullError("hub_unreachable",
                        f"pulling {REFERENCE_REPO}/{name}@{revision} failed "
                        f"({type(e).__name__}: {e})", NETWORK) from None
    if not got.is_file():
        raise PullError("reference_files_missing", f"the Hub returned no file for {name}")
    return got


def pull_reference(dest: Path, *, revision: str = REFERENCE_REVISION, api=None,
                   log=lambda _line: None) -> dict:
    """Pull and verify the reference into ``dest`` (staged, moved into place
    only when every file matched; a refusal leaves ``dest`` as it was)."""
    dest = Path(dest)
    _check_dest(dest)
    if api is None:
        api = anonymous_hub_api()
    dest.parent.mkdir(parents=True, exist_ok=True)
    stage = dest.parent / f".{dest.name}.pull-reference-{os.getpid()}"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir()
    try:
        log(f"pulling {REFERENCE_LABEL} from the Hippius Hub repo {REFERENCE_REPO}@"
            f"{revision[:12]} (anonymous)")
        mpath = _download(api, MANIFEST, revision, stage)
        if mpath.stat().st_size > MAX_MANIFEST_BYTES:
            raise PullError("hash_mismatch", f"{MANIFEST} is oversize")
        raw = mpath.read_bytes()
        try:
            files = {str(k): dict(v) for k, v in json.loads(raw.decode("utf-8"))["files"].items()}
        except (UnicodeDecodeError, ValueError, KeyError, TypeError, AttributeError):
            raise PullError("hash_mismatch", f"{MANIFEST} is not a file manifest") from None
        for name, sha in PINNED_FILES.items():
            if str((files.get(name) or {}).get("sha256")) != sha:
                raise PullError("hash_mismatch",
                                f"{MANIFEST} does not pin {name} to the validator's sha256 "
                                f"{sha[:16]}…: not the live lane B reference; nothing kept")
        (stage / MANIFEST).write_bytes(raw)
        shutil.rmtree(stage / f".dl-{MANIFEST}", ignore_errors=True)
        for name in sorted(files):
            if "/" in name or name.startswith(".") or name == MANIFEST:
                raise PullError("hash_mismatch", f"{MANIFEST} lists an unsafe name {name!r}")
            meta = files[name]
            log(f"  {name} ({int(meta['size'])} bytes)")
            got = _download(api, name, revision, stage)
            sha, size = _sha256_file(got)
            if sha != str(meta["sha256"]) or size != int(meta["size"]):
                raise PullError("hash_mismatch",
                                f"{name} does not match {MANIFEST} (sha256 {sha[:16]}…, {size} "
                                f"bytes; want {str(meta['sha256'])[:16]}…, {int(meta['size'])} "
                                "bytes); nothing kept")
            os.replace(got, stage / name)
            shutil.rmtree(stage / f".dl-{name}", ignore_errors=True)
        elements = stored_elements(stage / "weights.safetensors")
        _check_dest(dest)
        if dest.exists():
            dest.rmdir()
        os.replace(stage, dest)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    digest = reference_digest()
    return {"dir": str(dest), "label": REFERENCE_LABEL, "hub_repo": REFERENCE_REPO,
            "revision": revision, "reference_digest": digest,
            "stored_elements": elements,
            "param_cap": int(math.floor(DEFAULT_CAP_FACTOR * elements)),
            "files": sorted(p.name for p in dest.iterdir())}


def cmd_lane_b_pull_reference(args) -> int:
    out = reporter(args)
    if reference_digest() != REFERENCE_DIGEST:  # the pins and the validator's rule disagree
        return out.fail("reference_pin_inconsistent",
                        "the pinned sha256s do not hash to the pinned reference digest", USAGE)
    dest = Path(args.dest) if args.dest is not None else Path(
        f"laneb-reference-69m-{REFERENCE_DIGEST[:12]}")
    try:
        res = pull_reference(dest, revision=str(args.revision or REFERENCE_REVISION),
                             log=out.info)
    except PullError as e:
        return out.fail(e.code, e.message, e.exit_code)
    except (ValueError, OSError) as e:
        return out.fail("lane_b_pull_reference_failed", str(e), REJECTED)
    out.info(f"{REFERENCE_LABEL} is in {res['dir']}; every file matched the validator's pins")
    out.info(f"reference_digest {res['reference_digest']}")
    out.info(f"{res['stored_elements']:,} stored elements ({REFERENCE_PARAMS:,} parameters + "
             f"routing-bias buffers); lane B parameter cap at param_cap_factor "
             f"{DEFAULT_CAP_FACTOR}: {res['param_cap']:,}")
    out.result(**res)
    return OK


__all__ = ["CONFIG_SHA256", "REFERENCE_DIGEST", "REFERENCE_REPO", "REFERENCE_REVISION",
           "WEIGHTS_SHA256", "add_lane_b_pull_reference", "cmd_lane_b_pull_reference",
           "pull_reference", "reference_digest", "stored_elements"]
