"""Owner commands for operator-billed legs (2026-11-02).

    cascade-trainer list-operator-legs   [--work-root _train_work] [--json]
    cascade-trainer approve-operator-leg <hotkey> [--attempt-id ID] [--max-cost USD] [--sku T1,T2] [--lane a|b|c | --queue NAME]
    cascade-trainer deny-operator-leg    <hotkey> [--attempt-id ID] [--lane a|b|c | --queue NAME]
    cascade-trainer resume-operator-leg  <hotkey> [--lane a|b|c | --queue NAME]
    cascade-trainer rent-status          [--json]
    cascade-trainer resume-rents         --reason TEXT
    cascade-trainer block-executor       <executor-id | ip> [--days N] [--reason TEXT]
    cascade-trainer unblock-executor     <executor-id | ip>
    cascade-trainer rebuild-init-pointer [--reason TEXT]
    cascade-trainer make-good-ledger     [--json]
    cascade-trainer make-good-paid       <hotkey> --note TEXT [--usd AMOUNT]

``make-good-ledger`` lists what the operator owes miners for lemons and
post-rent rejects on their own keys (owed, paid, outstanding per hotkey;
``_train_work/make_good_ledger.json``). ``make-good-paid`` records a payment
back to a miner (default: everything outstanding) — bookkeeping only, it
moves no money.

``rebuild-init-pointer`` asks the running trainer to retry the seed epoch's
random-init pointer build NOW (the DEC-CA-0063 "init" entry the validators'
king check benches): it resets the per-epoch try counter of every era that
still wants its init. The trainer consumes the request on its next tick and
logs "operator requested an init pointer rebuild"; nothing is rented for it
— the build still waits for an operator-billed pod of the epoch.

Every lane's queue is covered (A ``funded_queue.json``, B ``lane_b_queue.json``,
C ``lane_c_queue.json``); ``--lane c`` is shorthand for ``--queue
lane_c_queue.json`` when a hotkey has entries in several lanes. A lane C
(MarketCast) leg lost on our side parks ``awaiting_operator_approval`` with a
``make_good`` request priced on the miner's GPU type x the leg wall (owner
2026-11-28); ``approve-operator-leg <hotkey> --lane c [--max-cost USD]`` lets
its re-run rent on the OPERATOR's Lium account, the miner's key untouched.

``list`` shows legs awaiting approval (hotkey, uid, SKU, projected cost, why)
and entries paused after operator-side faults. ``approve`` records a
approval of that hotkey's pending request (and, with ``--max-cost``, a cost
ceiling) and returns the entry to the queue. With NO pending request it
PRE-approves the hotkey's next operator-billed leg (``--kind`` narrows it).
The approval lasts for one leg: it is used when that leg's pod is actually
rented (or its lane dispatched); a no-capacity / rent error keeps it, and a
retry after the leg failed needs a new approval. ``deny`` records a single-use
denial: the leg returns to the queue on the miner's own key, or fails
unburned when it has none ("re-fund needed"). ``resume`` returns a paused
entry to the queue with its operator-fault count reset — both the consecutive
same-cause count (``operator_requeues``) and the operator-side losses
(``operator_faults``) whose ``OPERATOR_FAULT_RETRIES`` cap otherwise keeps the
rent refused (``operator_blocked``) after the resume — run it only once the
cause is fixed.

Pure file operations under the trainer's work root (flock'd, like the
queue); no chain, no provider, no key material. The work root is resolved
the same way from ANY directory (2026-11-03: run from /root, approve said
"no pending operator-billed leg" while legs were pending under
/root/cascade/_train_work): ``--work-root`` when given; else ``_train_work``
beside ``--chain-toml``; else beside ``./chain.toml`` (the deployment dir);
else under ``$CASCADE_ROOT``; else ``/root/cascade/_train_work`` when it
exists. Every command prints the resolved queue path, and a missing queue
file is an error (exit 2), never a silent "nothing pending".
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

WORK_DIRNAME = "_train_work"
DEFAULT_DEPLOY_ROOT = Path("/root/cascade")
QUEUE_FILE = "funded_queue.json"

COMMANDS = ("list-operator-legs", "approve-operator-leg", "deny-operator-leg",
            "resume-operator-leg", "rent-status", "resume-rents", "block-executor",
            "unblock-executor", "rebuild-init-pointer", "make-good-ledger", "make-good-paid")
_NO_QUEUE = ("rent-status", "resume-rents", "block-executor", "unblock-executor",
             "rebuild-init-pointer", "make-good-ledger", "make-good-paid")
# The request file ``rebuild-init-pointer`` writes under the work root; the
# scheduler (``RollingScheduler._consume_init_pointer_rebuild``) removes it.
INIT_POINTER_REBUILD_FILE = "init_pointer_rebuild.json"
# ``--lane`` → the lane's queue file name (the same files :func:`_queues` reads).
LANE_QUEUES = {"a": QUEUE_FILE, "b": "lane_b_queue.json", "c": "lane_c_queue.json"}
KINDS = ("", "expired_key", "make_good", "operator_lane", "paid_fallback", "retrain_after_loss")


def _queues(work_root: Path) -> list:
    """Every funding-lane queue file under ``work_root`` (A, B, C)."""
    from ..funding.queue import (
        LANE_B_QUEUE_FILE,
        LANE_C_QUEUE_FILE,
        FundedQueue,
        LaneBQueue,
        LaneCQueue,
    )

    out = []
    for name, cls in (("funded_queue.json", FundedQueue), (LANE_B_QUEUE_FILE, LaneBQueue),
                      (LANE_C_QUEUE_FILE, LaneCQueue)):
        p = work_root / name
        if p.is_file():
            out.append(cls(p))
    return out


def _queue_class(path: Path):
    """The queue class of a lane's queue file (by its name; lane A otherwise)."""
    from ..funding.queue import (
        LANE_B_QUEUE_FILE,
        LANE_C_QUEUE_FILE,
        FundedQueue,
        LaneBQueue,
        LaneCQueue,
    )

    return {LANE_B_QUEUE_FILE: LaneBQueue, LANE_C_QUEUE_FILE: LaneCQueue}.get(
        Path(path).name, FundedQueue)


def _queue_for(work_root: Path, rec: dict | None, queue_name: str | None):
    path = (rec or {}).get("queue_path") or ""
    if path and Path(path).is_file():
        return _queue_class(Path(path))(path)
    for q in _queues(work_root):
        if queue_name is None or q.path.name == queue_name:
            return q
    return None


def resolve_work_root(work_root: Path | None = None, *, chain_toml: Path | None = None,
                      cwd: Path | None = None, env: dict | None = None,
                      deploy_root: Path = DEFAULT_DEPLOY_ROOT) -> tuple[Path, str]:
    """``(work_root, how)`` — the trainer's work root, independent of the
    caller's CWD (see the module doc for the order)."""
    env = os.environ if env is None else env
    cwd = Path.cwd() if cwd is None else Path(cwd)
    if work_root is not None:
        return Path(work_root).expanduser().resolve(), "--work-root"
    if chain_toml is not None:
        return Path(chain_toml).expanduser().resolve().parent / WORK_DIRNAME, "--chain-toml"
    if (cwd / "chain.toml").is_file():
        return (cwd / WORK_DIRNAME).resolve(), f"chain.toml in {cwd}"
    root = str(env.get("CASCADE_ROOT", "") or "").strip()
    if root:
        return Path(root).expanduser().resolve() / WORK_DIRNAME, "$CASCADE_ROOT"
    if (deploy_root / WORK_DIRNAME).is_dir():
        return deploy_root / WORK_DIRNAME, str(deploy_root)
    return (cwd / WORK_DIRNAME).resolve(), "the current directory (no deployment found)"


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="cascade-trainer", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for cmd in COMMANDS:
        s = sub.add_parser(cmd)
        s.add_argument("--work-root", type=Path, default=None,
                       help="the trainer's work root (default: _train_work beside "
                            "--chain-toml / ./chain.toml, else $CASCADE_ROOT, else "
                            "/root/cascade/_train_work)")
        s.add_argument("--chain-toml", type=Path, default=None,
                       help="the deployment's chain.toml; its directory holds _train_work")
        if cmd in ("block-executor", "unblock-executor"):
            s.add_argument("ident", help="a Lium executor id, or a host IP")
            if cmd == "block-executor":
                s.add_argument("--days", type=float, default=7.0)
                s.add_argument("--reason", default="blocked by the operator")
        elif cmd == "rebuild-init-pointer":
            s.add_argument("--reason", default="owner request",
                           help="why (logged by the trainer when it picks the request up)")
        elif cmd == "make-good-paid":
            s.add_argument("hotkey")
            s.add_argument("--usd", type=float, default=None,
                           help="amount paid back (default: all outstanding)")
            s.add_argument("--note", required=True, help="how it was paid (logged)")
        elif cmd not in ("list-operator-legs", "rent-status", "resume-rents",
                         "make-good-ledger"):
            s.add_argument("hotkey")
            s.add_argument("--queue", default=None,
                           help="queue file name when the hotkey has entries in several lanes")
            s.add_argument("--lane", default=None, choices=sorted(LANE_QUEUES),
                           help="shorthand for --queue: a = funded_queue.json, "
                                "b = lane_b_queue.json, c = lane_c_queue.json")
        if cmd in ("approve-operator-leg", "deny-operator-leg"):
            s.add_argument("--attempt-id", default=None,
                           help="bind to this pending request (as listed)")
        if cmd == "approve-operator-leg":
            s.add_argument("--max-cost", type=float, default=None,
                           help="refuse the dispatch if its projected cost exceeds this (USD)")
            s.add_argument("--sku", default="",
                           help="pin the GPU types this operator-billed leg may rent, e.g. "
                                "8xH100,8xH200 (cheapest available first among them; "
                                "measured or not). Without --max-cost the ceiling is bound "
                                "to the pinned types' projection at dispatch")
            s.add_argument("--kind", default="", choices=KINDS,
                           help="a pre-approval (no pending request) for this kind only")
        if cmd in ("list-operator-legs", "rent-status", "make-good-ledger"):
            s.add_argument("--json", action="store_true")
        if cmd == "resume-operator-leg":
            s.description = ("Return a paused entry to the queue once its cause is fixed. "
                             "An operator-fault pause also resets operator_faults to 0, so "
                             "the rent gate (OPERATOR_FAULT_RETRIES) no longer refuses it.")
            s.add_argument("--reset-spend", action="store_true",
                           help="also reset the miner waste count (a waste-cap pause always does)")
        if cmd == "resume-rents":
            s.add_argument("--reason", required=True,
                           help="why it is safe to rent again (logged)")
    return p


def main(argv: list[str]) -> int:
    from ..funding.operator_approvals import OperatorApprovals
    from ..funding.queue import (
        AWAITING_APPROVAL_STATUS,
        PAUSED_BUDGET_STATUS,
        PAUSED_SPEND_STATUS,
        PAUSED_STATUS,
    )

    args = _parser().parse_args(argv)
    lane = getattr(args, "lane", None)
    if lane:
        if args.queue and args.queue != LANE_QUEUES[lane]:
            print(f"error: --lane {lane} is {LANE_QUEUES[lane]}, not --queue {args.queue}",
                  file=sys.stderr)
            return 2
        args.queue = LANE_QUEUES[lane]
    wr, how = resolve_work_root(args.work_root, chain_toml=args.chain_toml)
    queue_path = wr / QUEUE_FILE
    # Every command names what it read (the human must see WHICH queue).
    out = sys.stderr if getattr(args, "json", False) else sys.stdout
    print(f"work root: {wr} (from {how}); queue: {queue_path}", file=out)
    if not wr.is_dir():
        print(f"error: work root {wr} does not exist — pass --work-root (the trainer's "
              "_train_work) or run from the deployment directory", file=sys.stderr)
        return 2
    store = OperatorApprovals.for_work_root(wr)
    if (args.cmd not in _NO_QUEUE and not queue_path.is_file()
            and not _queues(wr) and not Path(store.path).is_file()):
        print(f"error: no funding queue at {queue_path} (and no approvals file) — wrong work "
              "root? pass --work-root (nothing was read, nothing was changed)", file=sys.stderr)
        return 2
    if args.cmd in ("block-executor", "unblock-executor"):
        return _short_pods_cmd(args, wr)
    if args.cmd in ("rent-status", "resume-rents"):
        return _rents(args, wr)
    if args.cmd == "rebuild-init-pointer":
        return _rebuild_init_pointer(args, wr)
    if args.cmd in ("make-good-ledger", "make-good-paid"):
        return _make_good(args, wr)
    if args.cmd == "list-operator-legs":
        pending = store.pending()
        paused = [{"queue": q.path.name, "hotkey": e.hotkey, "ref": e.ref, "status": e.status,
                   "operator_requeues": e.operator_requeues, "last_error": e.last_error}
                  for q in _queues(wr) for e in q.entries()
                  if e.status in (PAUSED_STATUS, PAUSED_SPEND_STATUS, PAUSED_BUDGET_STATUS)]
        halt = _halt(wr)
        spend = _spend(wr)
        if args.json:
            print(json.dumps({"awaiting_approval": pending, "paused": paused,
                              "rents_halted": halt, "operator_spend_today": spend}, indent=2))
            return 0
        print(f"operator spend today (UTC): booked ${spend['booked_usd']:.2f} "
              f"(projected ${spend['projected_usd']:.2f}) over {len(spend['legs'])} leg(s)")
        for row in spend["legs"]:
            print(f"  {str(row.get('hotkey'))[:16]} {row.get('kind')}: booked "
                  f"${float(row.get('usd') or 0):.2f}, projected "
                  f"${float(row.get('projected_usd') or row.get('usd') or 0):.2f}")
        if halt:
            print(f"RENTS HALTED since {halt.get('since')}: {halt.get('reason')} "
                  "(`cascade-trainer rent-status`)")
        if not pending and not paused:
            print("no operator-billed legs awaiting approval; no paused entries")
        for r in pending:
            print(f"AWAITING  {r['hotkey']}  uid={r.get('uid')}  queue={r['queue']}  "
                  f"attempt={r.get('request_attempt_id')}  sku={r.get('sku') or '?'}  "
                  f"~${float(r.get('projected_cost_usd') or 0):.2f} "
                  f"(${float(r.get('rate_per_hour') or 0):.2f}/h x "
                  f"{float(r.get('expected_hours') or 0):.1f} h)  why: {r.get('reason')}")
        for r in paused:
            print(f"PAUSED    {r['hotkey']}  queue={r['queue']}  operator faults="
                  f"{r['operator_requeues']}  last: {r['last_error'][:160]}")
        return 0
    hk = args.hotkey
    if args.cmd == "resume-operator-leg":
        for q in _queues(wr):
            if args.queue and q.path.name != args.queue:
                continue
            if q.unpark(hk, expect_status=PAUSED_STATUS,
                        reason="resumed by the operator after a fault pause"):
                if getattr(args, "reset_spend", False):
                    _reset_spend(q, hk)
                print(f"resumed {hk} in {q.path.name} (operator-fault count and "
                      "operator_faults reset)")
                return 0
            if q.unpark(hk, expect_status=PAUSED_BUDGET_STATUS,
                        reason="resumed by the operator after the miner budget pause"):
                if getattr(args, "reset_spend", False):
                    _reset_spend(q, hk)
                print(f"resumed {hk} in {q.path.name} (budget pause)")
                return 0
            if q.unpark(hk, expect_status=PAUSED_SPEND_STATUS,
                        reason="resumed by the operator after the waste cap"):
                _reset_spend(q, hk)                # a waste-cap resume IS a fresh count
                print(f"resumed {hk} in {q.path.name} (miner waste count reset)")
                return 0
        print(f"no paused entry for {hk}", file=sys.stderr)
        return 1
    approve = args.cmd == "approve-operator-leg"
    try:
        rec = store.decide(hk, approve=approve, attempt_id=args.attempt_id,
                           max_cost_usd=getattr(args, "max_cost", None), queue_name=args.queue,
                           skus=getattr(args, "sku", "") or None,
                           preapprove=_live_entry(wr, hk, args.queue,
                                                  kind=getattr(args, "kind", "")))
    except (LookupError, ValueError) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 1
    q = _queue_for(wr, rec, args.queue)
    if rec.get("origin") == "spend_cap_make_good" or (
            not approve and rec.get("kind") == "spend_cap_make_good"):
        # Approve: the paused leg finishes OPERATOR-billed (never the miner's
        # key again). Deny: it stays paused for a miner re-fund — never
        # rejected.
        moved = bool(approve and q is not None and q.unpark(
            hk, expect_status=PAUSED_SPEND_STATUS, operator_billed=True,
            reason="the operator finishes this leg on its own account (make-good)"))
    else:
        moved = bool(q is not None and q.unpark(
            hk, expect_status=AWAITING_APPROVAL_STATUS, deny=not approve,
            reason=("approved by the operator (single use)" if approve
                    else "the operator declined to pay for this leg")))
    verb = "APPROVED (single use)" if approve else "DENIED"
    cost = rec.get("projected_cost_usd")
    print(f"{verb}: {hk} uid={rec.get('uid')} {rec.get('kind')} ~${float(cost or 0):.2f}"
          + (f" ceiling ${rec['max_cost_usd']:.2f}" if rec.get("max_cost_usd") else "")
          + (f"; GPU types pinned: {','.join(rec['skus'])}"
             + (" (ceiling bound to their projection at dispatch)"
                if rec.get("ceiling_basis") == "pinned_skus" else "")
             if approve and rec.get("skus") else "")
          + ("; entry returned to the queue" if moved else
             "; entry was not parked (it is picked up at its next dispatch)"))
    return 0


def _reset_spend(queue, hotkey: str) -> None:
    from ..funding.miner_spend import MinerSpend

    MinerSpend.beside(queue.path).reset(hotkey)


def _live_entry(work_root: Path, hotkey: str, queue_name: str | None, *, kind: str) -> dict | None:
    """The hotkey's live queue entry as a pre-approval binding, or None."""
    for q in _queues(work_root):
        if queue_name and q.path.name != queue_name:
            continue
        e = q.get(hotkey)
        if e is not None and e.status in ("queued", "in_flight", "awaiting_operator_approval",
                                          "paused", "paused_spend_cap", "paused_budget"):
            return {"queue": q.path.name, "queue_path": str(q.path), "ref": e.ref,
                    "funded_at": e.funded_at, "kind": kind}
    return None


def _spend(work_root: Path) -> dict:
    """Today's operator spend: booked (landed $/h) vs projected, per leg."""
    from .money_guard import OperatorSpend

    try:
        rows = OperatorSpend(work_root / "operator_spend.json").rows()
    except Exception:  # noqa: BLE001 — unreadable: show none
        rows = []
    return {"booked_usd": round(sum(float(r.get("usd") or 0) for r in rows), 2),
            "projected_usd": round(sum(float(r.get("projected_usd") or r.get("usd") or 0)
                                       for r in rows), 2),
            "legs": rows}


def _halt(work_root: Path) -> dict | None:
    from .box_health import BoxHealth

    try:
        return BoxHealth(work_root / "box_health.json").halt()
    except Exception as e:  # noqa: BLE001
        return {"reason": f"box health unreadable: {e}"}


def _short_pods_cmd(args, work_root: Path) -> int:
    from ..provision import short_pods

    f = work_root / short_pods.FILE_NAME
    kind = "ip" if args.ident.count(".") == 3 else "executor"
    if args.cmd == "block-executor":
        short_pods.block(args.ident, kind=kind, seconds=float(args.days) * 86400.0,
                         reason=args.reason, file=f)
        print(f"blocked {kind} {args.ident} for {args.days:g} d ({f})")
        return 0
    n = short_pods.unblock(args.ident, file=f)
    print(f"unblocked {args.ident} ({n} record(s)) in {f}")
    return 0 if n else 1


def _rebuild_init_pointer(args, work_root: Path) -> int:
    """Write the rebuild request the scheduler consumes on its next tick
    (atomic rename; a request already waiting is replaced)."""
    import time as _t

    path = work_root / INIT_POINTER_REBUILD_FILE
    tmp = path.with_suffix(".json.tmp")
    body = {"requested_at": _t.strftime("%Y-%m-%dT%H:%M:%SZ", _t.gmtime()),
            "reason": str(args.reason or "owner request")}
    tmp.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    print(f"init pointer rebuild requested ({body['reason']}) → {path}; the trainer resets "
          "the try counter of every era still wanting its init on its next tick and logs "
          "'operator requested an init pointer rebuild'")
    return 0


def _short_pod_lines(work_root: Path) -> list[str]:
    import time as _t

    from ..provision import short_pods

    now = _t.time()
    out = []
    for k, v in sorted(short_pods.active(file=work_root / short_pods.FILE_NAME).items()):
        out.append(f"  short-pod blacklist {k}: strikes={v.get('strikes')} for "
                   f"{(float(v['until']) - now) / 3600:.0f} h more — {str(v.get('reason'))[:120]}")
    return out


def _make_good(args, work_root: Path) -> int:
    from ..funding.make_good_ledger import MakeGoodLedger, MakeGoodUnknown

    led = MakeGoodLedger.for_work_root(work_root)
    try:
        if args.cmd == "make-good-paid":
            paid = led.mark_paid(args.hotkey, args.usd, note=args.note)
            print(f"recorded ${paid:.2f} paid back to {args.hotkey}" if paid else
                  f"nothing outstanding for {args.hotkey} — nothing recorded")
            return 0
        v = led.view()
    except (MakeGoodUnknown, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if getattr(args, "json", False):
        print(json.dumps(v, indent=2, default=str))
        return 0
    print(f"make-good: owed ${v['owed_usd']:.2f}, paid ${v['paid_usd']:.2f}, "
          f"OUTSTANDING ${v['outstanding_usd']:.2f}")
    for m in v["miners"]:
        print(f"  {m['hotkey']}: owed ${m['owed_usd']:.2f} ({m['pods']} pod(s)), paid "
              f"${m['paid_usd']:.2f}, outstanding ${m['outstanding_usd']:.2f}")
    return 0


def _rents(args, work_root: Path) -> int:
    from .box_health import BoxHealth

    bh = BoxHealth(work_root / "box_health.json")
    if args.cmd == "resume-rents":
        if bh.clear(f"owner: {args.reason}"):
            print(f"rents RESUMED ({args.reason})")
            return 0
        print("rents were not halted")
        return 0
    st = bh.state()
    if getattr(args, "json", False):
        from ..provision import short_pods

        print(json.dumps({"rents_halted": st.get("halt"), "recent_faults": st.get("events"),
                          "legs": st.get("legs"), "last_clear": st.get("last_clear"),
                          "short_pod_blacklist": short_pods.active(
                              file=work_root / short_pods.FILE_NAME)},
                         indent=2, default=str))
        return 0
    h = st.get("halt")
    print(f"RENTS HALTED since {h.get('since')}: {h.get('reason')}" if h else "rents: OK")
    for e in st.get("events") or []:
        print(f"  fault {e.get('cls')} on {str(e.get('hotkey'))[:12]} at {e.get('at')}: "
              f"{str(e.get('detail'))[:120]}")
    for hk, rec in (st.get("legs") or {}).items():
        print(f"  leg {hk[:12]}: {rec.get('cls')} trained={rec.get('trained')} "
              f"kept={rec.get('kept')} pod={rec.get('pod_id')}")
    for line in _short_pod_lines(work_root):
        print(line)
    return 0


__all__ = ["COMMANDS", "main"]
