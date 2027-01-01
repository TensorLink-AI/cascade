"""``cascade lane-b arch-submit`` — upload a lane B Model design entry,
encrypted (owner 2026-12-26).

A lane B entry directory holds ``entry.json`` (written by
``cascade.laneb_arch.artifact.write_entry_manifest``) and every file it names
(``model/*.py``, ``config.json``, ``weights.safetensors``). This command:

1. checks each file against ``entry.json`` (sha256 + size) locally;
2. seals every file to the validator's entry key (``[lane_d_ops]
   entry_pubkey``; X25519 + AES-256-GCM, :mod:`cascade.shared.entry_crypt`)
   into a staging directory beside the entry: only the validator box can
   decrypt it, so neither the vault's S3 key nor the storage provider reads
   your model;
3. signs ``POST /v1/lane-b-arch/submit`` with your hotkey (the body is the
   canonical ``entry.json``: the digest stays over your PLAINTEXT files) and
   uploads the sealed files through the grants the intake returns. No grant
   is printed or logged; the staging directory is removed.

It commits nothing: the signed ``ready`` and the reveal commitment of
``cascade-laneb-arch:v1:<digest>`` follow as documented
(``cascade/website/llms-model-design.txt``, docs/LANE_B_V2.md). The lane B
intake helpers are loaded at call time.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import time
from pathlib import Path

from .output import OK, USAGE, reporter

SUBMIT_ROUTE = "/v1/lane-b-arch/submit"
_READ = 1 << 20


def _lane_d():
    return importlib.import_module("cascade.miner.lane_d")


def add_lane_b_arch(lsub) -> None:
    s = lsub.add_parser("arch-submit",
                        help="Encrypt a Model design entry to the validator's entry key, sign "
                             "the submit and upload it (commits nothing).")
    s.add_argument("intake_url", help="Operator intake base URL (https://…).")
    s.add_argument("entry_dir", type=Path, help="The entry directory (entry.json + its files).")
    s.add_argument("--chain-toml", type=Path, default=None, help="Override chain.toml path.")
    s.add_argument("--network", default="finney", help="Bittensor network (finney/test/local).")
    s.add_argument("--wallet-name", required=True, help="Bittensor wallet (coldkey) name.")
    s.add_argument("--wallet-hotkey", required=True,
                   help="Bittensor wallet hotkey name (the hotkey signs; the coldkey is "
                        "never opened).")
    s.add_argument("--wallet-path", default=None, help="Optional non-default wallet root.")
    s.set_defaults(func=cmd_arch_submit, command="lane-b arch-submit")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(_READ):
            h.update(chunk)
    return h.hexdigest()


def read_entry(entry_dir: Path) -> tuple[dict, bytes, str]:
    """``(entry.json, its canonical bytes, digest)``, every listed file
    checked against its sha256 and size."""
    ld = _lane_d()
    artifact = importlib.import_module("cascade.laneb_arch.artifact")
    d = Path(entry_dir)
    try:
        m = json.loads((d / artifact.ENTRY_FILE).read_bytes().decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        raise ld.LaneDFailure("bad_manifest", f"{d / artifact.ENTRY_FILE} is missing or not "
                                              "JSON", USAGE) from None
    if not isinstance(m, dict) or not isinstance(m.get("files"), dict) or not m["files"]:
        raise ld.LaneDFailure("bad_manifest", "entry.json needs a non-empty files object", USAGE)
    for rel, rec in sorted(m["files"].items()):
        p = d / rel
        if (not isinstance(rec, dict) or not p.is_file() or p.stat().st_size != rec.get("bytes")
                or _sha256(p) != rec.get("sha256")):
            raise ld.LaneDFailure("digest_mismatch", f"{rel} does not match entry.json (sha256 + "
                                                     "bytes); nothing uploaded", USAGE)
    body = artifact.canonical(m)
    return m, body, hashlib.sha256(body).hexdigest()


def signed_headers(hotkey, digest: str, context: int, body: bytes) -> dict:
    intake = importlib.import_module("cascade.laneb_arch.intake")
    ts = str(int(time.time()))
    msg = intake.canonical_message("submit", hotkey.ss58_address, digest, str(context), ts, body)
    sig = hotkey.sign(msg)
    sig_hex = sig.hex() if isinstance(sig, bytes | bytearray) else str(sig).removeprefix("0x")
    return {"Content-Type": "application/json", "X-Miner-Hotkey": hotkey.ss58_address,
            "X-Content-Digest": digest, "X-Context-Length": str(context), "X-Timestamp": ts,
            "X-Signature": sig_hex}


def cmd_arch_submit(args: argparse.Namespace) -> int:
    out = reporter(args)
    ld = _lane_d()
    try:
        return _arch_submit(args, out, ld)
    except ld.LaneDFailure as f:
        return out.fail(f.code, f.message, f.exit_code, **f.fields)


def _arch_submit(args, out, ld) -> int:
    from ..shared import entry_crypt as crypt
    from ..shared.config import load_chain_config
    from .entry_key import EntryKeyFailure, drop_staging, pinned_public_key_or_none, seal_entry

    m, body, digest = read_entry(args.entry_dir)
    context = m.get("context")
    if isinstance(context, bool) or not isinstance(context, int):
        raise ld.LaneDFailure("bad_manifest", "entry.json context must be an integer", USAGE)
    cfg = load_chain_config(args.chain_toml)
    base = ld._base(args.intake_url)
    try:
        public = pinned_public_key_or_none(cfg)
    except EntryKeyFailure as f:
        raise ld.LaneDFailure(f.code, f.message, f.exit_code) from None
    hotkey = ld._hotkey(ld._chain_client(cfg, args))
    if public is None:
        # no key pinned yet (before the switch-over): a plaintext upload
        headers = signed_headers(hotkey, digest, context, body)
        answer = ld.intake_call(base + SUBMIT_ROUTE, method="POST", headers=headers, body=body)
        plan = ld.check_grants(answer.get("grants"), m["files"])
        sent = ld.upload(Path(args.entry_dir), plan)
        out.result(digest=digest, hotkey=hotkey.ss58_address, context=context, uploaded_bytes=sent,
                   encrypted_to=None)
        out.info(f"uploaded {sent} bytes (unencrypted: this chain.toml pins no entry key yet) "
                 f"for entry {digest}; next: the signed ready (POST {base}/v1/lane-b-arch/ready) "
                 f"and the reveal commitment of cascade-laneb-arch:v1:{digest} (docs/LANE_B_V2.md)")
        return OK
    staging, sizes = seal_entry(Path(args.entry_dir), m["files"], public)
    try:
        headers = {**signed_headers(hotkey, digest, context, body),
                   crypt.UPLOAD_HEADER: crypt.header_value(public)}
        answer = ld.intake_call(base + SUBMIT_ROUTE, method="POST", headers=headers, body=body)
        ld.check_sealed_answer(answer, public, sizes)
        plan = ld.check_grants(answer.get("grants"), m["files"], sizes=sizes)
        sent = ld.upload(staging, plan)
    finally:
        drop_staging(staging)
    out.result(digest=digest, hotkey=hotkey.ss58_address, context=context, uploaded_bytes=sent,
               encrypted_to=crypt.key_id(public))
    out.info(f"uploaded {sent} encrypted bytes for entry {digest}; next: the signed ready "
             f"(POST {base}/v1/lane-b-arch/ready) and the reveal commitment of "
             f"cascade-laneb-arch:v1:{digest} (docs/LANE_B_V2.md)")
    return OK


__all__ = ["SUBMIT_ROUTE", "add_lane_b_arch", "cmd_arch_submit", "read_entry"]
