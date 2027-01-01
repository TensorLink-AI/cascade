"""The validator's entry key on the miner side (owner 2026-12-26).

Every file a miner uploads for a lane B (Model design) or lane D entry is
sealed by this CLI to the validator's X25519 entry PUBLIC key, pinned in
chain.toml ``[lane_d_ops] entry_pubkey``: only the validator box can decrypt
it, so neither the vault's S3 key nor the storage provider reads your model.
Nothing changes for you except updating the CLI: the digest, the manifest and
the commitment stay over your plaintext files (:mod:`cascade.shared.entry_crypt`).

* ``cascade entry-key`` prints the pinned public key and its key id.
* :func:`seal_entry` writes the sealed copies the upload sends.
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

from .output import OK, USAGE, reporter


class EntryKeyFailure(Exception):
    def __init__(self, code: str, message: str, exit_code: int = USAGE):
        super().__init__(f"{code}: {message}")
        self.code, self.message, self.exit_code = code, message, exit_code


def pinned_public_key_or_none(cfg) -> bytes | None:
    """The pinned key, or ``None`` while chain.toml pins none (owner 2026-12-27:
    until the switch-over the intakes still take plaintext, so the CLI uploads
    unencrypted instead of refusing; once a key is pinned it always seals)."""
    from ..shared.config.lane_d_ops import lane_d_ops_config

    if not lane_d_ops_config(cfg).entry_pubkey:
        return None
    return pinned_public_key(cfg)


def pinned_public_key(cfg) -> bytes:
    """``[lane_d_ops] entry_pubkey`` of the loaded chain.toml (refused when
    unset: this CLI never uploads a plaintext entry)."""
    from ..shared import entry_crypt
    from ..shared.config.lane_d_ops import lane_d_ops_config

    try:
        entry_crypt.require_crypto()
    except entry_crypt.EntryCryptError as e:
        raise EntryKeyFailure(e.code, e.detail) from None
    text = lane_d_ops_config(cfg).entry_pubkey
    if not text:
        raise EntryKeyFailure("no_entry_key",
                              "this chain.toml pins no [lane_d_ops] entry_pubkey: update the "
                              "cascade CLI (`git pull`) to get the validator's entry key; "
                              "nothing uploaded")
    return entry_crypt.parse_public_key(text)


def seal_entry(directory: Path, names, public: bytes) -> tuple[Path, dict[str, int]]:
    """Seal every file ``names`` of ``directory`` into a new private staging
    directory beside it (removed by the caller with :func:`drop_staging`);
    returns ``(staging, {name: sealed size})``."""
    from ..shared.entry_crypt import seal_file

    directory = Path(directory)
    staging = Path(tempfile.mkdtemp(prefix=f".{directory.name}.sealed-",
                                    dir=directory.resolve().parent))
    try:
        sizes = {}
        for name in sorted(names):
            dst = staging / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            sizes[name] = seal_file(directory / name, dst, public)
        return staging, sizes
    except BaseException:
        drop_staging(staging)
        raise


def drop_staging(staging: Path) -> None:
    shutil.rmtree(staging, ignore_errors=True)


def add_entry_key(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("entry-key", help="Print the validator's entry public key (lane B / lane "
                                         "D uploads are encrypted to it) and its key id.")
    p.add_argument("--chain-toml", type=Path, default=None, help="Override chain.toml path.")
    p.set_defaults(func=cmd_entry_key, command="entry-key")


def cmd_entry_key(args: argparse.Namespace) -> int:
    from ..shared.config import load_chain_config
    from ..shared.entry_crypt import SCHEME, key_id

    out = reporter(args)
    try:
        public = pinned_public_key(load_chain_config(args.chain_toml))
    except EntryKeyFailure as f:
        return out.fail(f.code, f.message, f.exit_code)
    out.result(scheme=SCHEME, entry_pubkey=public.hex(), key_id=key_id(public))
    out.info(f"{SCHEME} entry key {public.hex()}\nkey id {key_id(public)}\n"
             "every lane B / lane D file this CLI uploads is encrypted to it (X25519 + "
             "AES-256-GCM); only the validator holds the private key")
    return OK


__all__ = ["EntryKeyFailure", "add_entry_key", "cmd_entry_key", "drop_staging",
           "pinned_public_key", "seal_entry"]
