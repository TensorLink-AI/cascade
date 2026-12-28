"""cascade-ops event lines for Track A (PLAN §6 "cascade-ops events per
stage").

cascade-ops' follower parses log lines by regex
(``cascade_ops/events.py``). Every Track A stage logs ONE line of the form::

    laneb_arch_event stage=<stage> status=<ok|fail|info> key=<job key> [k=v ...]

on the ``cascade.laneb_arch`` logger (the validator's journal). ``status=fail``
lines are what the alert rule keys on. The matching cascade-ops rule is a
one-line addition there (separate repo): pattern ``laneb_arch_event
stage=(\\S+) status=fail``, severity WARN (CRIT for stage=sandbox_boot /
stage=handshake, which are our infrastructure faults).

Stages, in order: ``lineage`` (the entry-lineage rule, before planning;
:mod:`.lineage`), ``plan``, ``artifact``, ``windows``, ``rent``,
``handshake``, ``push``, ``run``, ``pull``, ``scrub``, ``terminate``, ``score``,
``verdict``, ``fold``; ``aug_retest`` (owner 2026-12-27, :mod:`.retest`: one
line per re-tested king, ``status=fail`` = it failed and is burned). Values
never carry secrets, hosts or miner text.
"""

from __future__ import annotations

import logging
import re

log = logging.getLogger("cascade.laneb_arch")

STAGES = ("plan", "artifact", "windows", "rent", "handshake", "push", "run", "pull",
          "terminate", "score", "verdict", "fold", "reattach", "sandbox_boot", "dispatch",
          "lineage", "scrub", "aug_retest")
STATUSES = ("ok", "fail", "info")
_SAFE = re.compile(r"[^A-Za-z0-9_.:+\-/]")
PATTERN = re.compile(r"laneb_arch_event stage=(\S+) status=(\S+) key=(\S*)")
# the lineage rule's shadow mode (owner 2026-12-26): logged with its full
# numbers, never acted on (an alert never keys on it)
SHADOW = "shadow"
STATUSES = (*STATUSES, SHADOW)


def _clean(v) -> str:
    return _SAFE.sub("_", str(v))[:120]


def event_line(stage: str, status: str, key: str = "", **fields) -> str:
    if stage not in STAGES:
        raise ValueError(f"unknown Track A stage {stage!r}")
    if status not in STATUSES:
        raise ValueError(f"unknown status {status!r}")
    extra = "".join(f" {_clean(k)}={_clean(v)}" for k, v in sorted(fields.items()))
    return f"laneb_arch_event stage={stage} status={status} key={_clean(key)}{extra}"


def emit(stage: str, status: str, key: str = "", **fields) -> str:
    line = event_line(stage, status, key, **fields)
    (log.warning if status == "fail" else log.info)(line)
    return line
