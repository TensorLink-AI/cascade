"""``cascade-laneb-arch-intake``: the lane B v2 Track A PRIVATE intake service.

    python -P -m cascade.laneb_arch.intake_main --host 127.0.0.1 --port 8792 \\
        --state-dir /abs/state --chain-toml /abs/chain.toml \\
        --arch-config /abs/laneb_arch.toml \\
        --validator-lane-b-state /abs/validator_state.db.lane_b.json

Like the lane D intake (``python -P -m cascade.lane_d``): loopback behind
Caddy, reads only (no wallet, signs nothing), vault credentials from the
environment (the unit's ``EnvironmentFile``), the private vault bucket of
``[lane_d_ops]`` under the ``lane-b-arch/`` prefix. A background tick
(every ``--refresh-seconds``) marks reveals (``ArchIntake.refresh``) and closes
the entries the validator's arch ledger finished (``sync_from_ledger``, read
only from the validator's lane B state file). The startup line carries
``laneb-arch-intake up:``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path

from .intake import ArchReads, parse_commit_payload

SERVICE = "cascade-laneb-arch-intake"
DEFAULT_PORT = 8792
LOCK_FILENAME = "laneb_arch_intake.lock"

log = logging.getLogger("cascade.laneb_arch.intake_main")


class ChainArchReads(ArchReads):
    """``ArchReads`` over one read-only :class:`~cascade.shared.chain.ChainClient`."""

    def __init__(self, client) -> None:
        self.client = client
        self._lock = threading.Lock()

    def current_block(self) -> int:
        with self._lock:
            return int(self.client.current_block())

    def _neuron(self, hotkey: str):
        with self._lock:
            for n in self.client._metagraph().neurons:
                if str(n.hotkey) == hotkey:
                    return n
        return None

    def coldkey_of(self, hotkey: str) -> str | None:
        n = self._neuron(hotkey)
        return None if n is None else str(n.coldkey)

    def uid_of(self, hotkey: str) -> int | None:
        n = self._neuron(hotkey)
        return None if n is None else int(n.uid)

    def reveal(self, hotkey: str, digest: str) -> tuple[int, int] | None:
        with self._lock:
            entries = self.client._raw_revealed_entries(self.client.subtensor(), hotkey)
            blocks = [int(b) for b, payload in entries if parse_commit_payload(payload) == digest]
            if not blocks:
                return None
            b = min(blocks)
            return b, int(self.client.block_timestamp(b))


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=SERVICE, description="Lane B v2 Track A private intake.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--state-dir", type=Path, required=True)
    p.add_argument("--chain-toml", type=Path, required=True)
    p.add_argument("--arch-config", type=Path, required=True,
                   help="laneb_arch.toml (the validator's; the intake reads its caps)")
    p.add_argument("--validator-lane-b-state", type=Path, default=None,
                   help="the validator's lane B state (read only: closes finished entries)")
    p.add_argument("--network", default="finney")
    p.add_argument("--refresh-seconds", type=float, default=60.0)
    p.add_argument("--request-timeout", type=float, default=30.0)
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p


def sync_once(intake, lane_b_state: Path | None) -> list[str]:
    """One refresh + ledger sync; never raises."""
    closed: list[str] = []
    try:
        intake.refresh()
    except Exception as e:  # noqa: BLE001
        log.warning("laneb_arch_intake refresh failed (%s)", type(e).__name__)
    if lane_b_state is not None and lane_b_state.is_file():
        try:
            doc = json.loads(lane_b_state.read_text(encoding="utf-8"))
            crowned = [w.get("rebased_pointer") for w in
                       [*(doc.get("wins") or {}).values(), *(doc.get("history") or [])]
                       if isinstance(w, dict) and w.get("domain") == "arch"
                       and w.get("rebased_pointer")]
            closed = intake.sync_from_ledger(doc.get("arch_jobs") or {}, crowned)
        except Exception as e:  # noqa: BLE001
            log.warning("laneb_arch_intake ledger sync failed (%s)", type(e).__name__)
    for d in closed:
        log.info("laneb_arch_intake closed %s (judged)", d[:12])
    return closed


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(level=args.log_level, stream=sys.stderr,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("botocore", "boto3", "urllib3", "s3transfer"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    from ..shared.codepath import verify_release_code_path

    verify_release_code_path(SERVICE)

    from wsgiref.simple_server import make_server

    from ..lane_d.hippius_vault import (
        HippiusMultipartMinter,
        S3VaultStorage,
        VaultClient,
        VaultEndpoint,
    )
    from ..lane_d.main import _handler_class, _ThreadingServer
    from ..shared.atomic import acquire_state_lock
    from ..shared.chain import ChainClient
    from ..shared.config import load_chain_config
    from ..shared.config.lane_d_ops import lane_d_ops_config
    from ..shared.entry_crypt import UploadPolicy
    from .config import load_arch_config
    from .intake import ArchIntake, IntakeApp

    cfg = load_chain_config(args.chain_toml)
    arch = load_arch_config(args.arch_config)
    ops = lane_d_ops_config(cfg)
    state_dir = args.state_dir.resolve()
    state_dir.mkdir(parents=True, exist_ok=True)
    lock = acquire_state_lock(state_dir / LOCK_FILENAME)
    client = ChainClient.from_config(cfg, network=args.network)
    vault = VaultClient(VaultEndpoint.from_storage(cfg.storage, bucket=ops.vault_bucket))
    intake = ArchIntake(storage=S3VaultStorage(vault), reads=ChainArchReads(client),
                        minter=HippiusMultipartMinter(vault), cfg=arch,
                        contexts=cfg.lane_d.contexts, state_dir=state_dir, now=time.time,
                        policy=UploadPolicy.from_ops(ops))
    # owner 2026-12-26: new uploads are sealed to [lane_d_ops] entry_pubkey (the
    # lane B intake reads no file: it needs no private key)
    if intake.policy.public is None and not intake.policy.allow_plaintext:
        log.error("laneb_arch_intake_no_entry_key [lane_d_ops] entry_pubkey is not set: every "
                  "new submit is refused (entry_key_unconfigured)")
    stop = threading.Event()

    def tick():
        while not stop.wait(float(args.refresh_seconds)):
            sync_once(intake, args.validator_lane_b_state)

    sync_once(intake, args.validator_lane_b_state)
    t = threading.Thread(target=tick, name="laneb-arch-intake-refresh", daemon=True)
    server = make_server(args.host, args.port, IntakeApp(intake),
                         server_class=_ThreadingServer,
                         handler_class=_handler_class(args.request_timeout))
    host, port = server.server_address[:2]
    log.info("laneb_arch_intake_up laneb-arch-intake up: %s on %s:%d vault=%s/lane-b-arch "
             "state=%s enabled=%s", SERVICE, host, port, ops.vault_bucket, state_dir,
             arch.enabled)
    t.start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        server.server_close()
        lock.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["ChainArchReads", "DEFAULT_PORT", "SERVICE", "build_arg_parser", "main", "sync_once"]
