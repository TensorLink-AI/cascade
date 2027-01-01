"""The Track A job ledger (PLAN §6), stored inside lane B's EXISTING state
file (``LaneBState.arch_jobs``; never a second state file).

A job is keyed ``(settlement, entry_digest, king_digest)``. The key is the
idempotency unit: a restart re-attaches to the job it finds (resuming at the
recorded stage), a judged job is never re-judged, a folded job is never
folded (paid) again. Status machine::

    queued -> running -> judged -> folded
                 |  ^
                 v  |   (retry while attempts < max_attempts)
               failed --> abandoned (never judged, never paid)

``refused`` = the entry's artifact broke the format (a miner fault): closed
for good, no pod is rented for it.

DEFENCE jobs (owner 2026-12-09, "re-check the arch king every settlement"):
``role = "defence"``, keyed ``<settlement>:<arch king>:<lane D king>:defence``;
the sitting arch king (``entry_digest``, the subject) is re-judged against
the CURRENT lane D king on that settlement's fresh lane B draw. Its row is
``{"defence": true, "lost": bool, ...}`` and never reaches a receipt or the
challenger fold; a lost or faulted defence vacates the king at the next fold
(:func:`cascade.laneb_arch.crown.vacate_reason`).

With a pinned reference (owner 2026-12-21, ``[lane_b_arch.reference]``) no
defence job is planned, and a job paired against the vacant slot is keyed
``<settlement>:<entry>:<reference digest>`` (``king_kind = "reference"``);
its ``pins`` hold ``reference_digest`` / ``reference_params`` where they hold
``lane_d_digest`` / ``lane_d_king_params`` without one.

Plan-time pins (REVIEW 2026-12-09 lesson 5): ``job["pins"]`` holds the pool
snapshot sha256, the draw seed, the drawn window-id hash, the lane D king and
the parameter cap the job was planned with; the run re-derives them and
hard-fails on drift (never judges a different draw).
"""

from __future__ import annotations

import re
from collections.abc import Mapping

STATUSES = ("queued", "running", "judged", "failed", "abandoned", "refused", "folded",
            "bar_fault")
# bar_fault: the sitting ARCH king could not run at all on this job (its
# fault, not the entry's): the job closes uncharged, the king is vacated at
# the next fold and the entry is re-paired against the lane D king.
TERMINAL = frozenset({"abandoned", "refused", "folded", "bar_fault"})
_HEX = re.compile(r"[0-9a-f]{64}")


DEFENCE = "defence"
# the lineage rule's record of a sitting king it vacates (owner 2026-12-26):
# keyed ``lineage:<king digest>``, status ``refused`` (terminal: never
# planned, run or folded), ``vacate`` True; read by crown.vacate_reason
LINEAGE = "lineage"


def lineage_key(king_digest: str) -> str:
    if not _HEX.fullmatch(str(king_digest)):
        raise LedgerError("job digests must be 64 lowercase hex")
    return f"{LINEAGE}:{king_digest}"


class LedgerError(RuntimeError):
    pass


# incident 2027-01-01 (#1163, :meth:`Ledger.reopen_marker_refusals`): the
# first settlement of rel0101a, the first release whose entries-cache LRU
# marker was written INTO each entry dir; the reopened job's ``reopened`` mark
MARKER_REFUSALS_FROM = 9845100
MARKER_REOPEN = "laneb_marker_1163"
_MISMATCH = re.compile(r"unlisted (\[.*?\]) missing (\[.*?\])\Z")


def marker_only_mismatch(detail: str) -> bool:
    """True when a ``files_mismatch`` detail (:func:`.artifact.check_entry`)
    names only box cache markers as unlisted and nothing as missing."""
    import ast

    from .artifact import BOX_MARKERS

    m = _MISMATCH.fullmatch(str(detail).strip())
    if m is None:
        return False
    try:
        unlisted, missing = ast.literal_eval(m.group(1)), ast.literal_eval(m.group(2))
    except (ValueError, SyntaxError):
        return False
    return bool(unlisted) and not missing and set(unlisted) <= BOX_MARKERS


def defence_key(settlement: int, king_digest: str, lane_d_digest: str) -> str:
    return job_key(settlement, king_digest, lane_d_digest) + ":" + DEFENCE


def is_defence(job: Mapping) -> bool:
    return job.get("role") == DEFENCE


def subject_of(job: Mapping) -> str:
    """The arch-king digest a job can strike: the bar of a challenger
    job, the subject (entry slot) of a defence job."""
    return str(job["entry_digest"] if is_defence(job) else job["king_digest"])


def job_key(settlement: int, entry_digest: str, king_digest: str) -> str:
    if not _HEX.fullmatch(str(entry_digest)) or not _HEX.fullmatch(str(king_digest)):
        raise LedgerError("job digests must be 64 lowercase hex")
    if isinstance(settlement, bool) or int(settlement) <= 0:
        raise LedgerError("settlement must be a positive block")
    return f"{int(settlement)}:{entry_digest}:{king_digest}"


class Ledger:
    """A view over ``state.arch_jobs`` (mutates it in place; the caller
    persists the state atomically after every transition)."""

    def __init__(self, state) -> None:
        self.state = state
        self.jobs: dict[str, dict] = state.arch_jobs

    def get(self, key: str) -> dict | None:
        return self.jobs.get(key)

    def ensure(self, key: str, *, hotkey: str, uid: int, reveal_ts: int,
               king_kind: str, coldkey: str = "", pins: Mapping | None = None) -> dict:
        """The job at ``key``, created ``queued`` if absent (re-attach)."""
        job = self.jobs.get(key)
        if job is not None:
            return job
        parts = key.split(":")
        role = ""
        if len(parts) == 4 and parts[3] == DEFENCE:
            role = DEFENCE
            parts = parts[:3]
        settlement, entry, king = parts
        job = {"settlement": int(settlement), "entry_digest": entry, "king_digest": king,
               "hotkey": str(hotkey), "coldkey": str(coldkey), "uid": int(uid),
               "reveal_ts": int(reveal_ts),
               "king_kind": str(king_kind), "status": "queued", "attempts": 0,
               "stage": "", "error": "", "row": None, "pod": {}}
        if role:
            job["role"] = role
        if pins:
            job["pins"] = dict(pins)
        self.jobs[key] = job
        return job

    def _job(self, key: str) -> dict:
        job = self.jobs.get(key)
        if job is None:
            raise LedgerError(f"no job {key}")
        return job

    def start(self, key: str, *, max_attempts: int) -> bool:
        """Begin (or re-attach to) an attempt; False when the job must not
        run (terminal, already judged, or out of attempts -> abandoned)."""
        job = self._job(key)
        if job["status"] in TERMINAL or job["status"] == "judged":
            return False
        if job["status"] == "running":
            return True                      # re-attach to the attempt in flight
        if int(job["attempts"]) >= int(max_attempts):
            job.update(status="abandoned", stage="", error=job["error"] or "max_attempts")
            return False
        job["attempts"] = int(job["attempts"]) + 1
        job.update(status="running", stage="start", error="")
        return True

    def stage(self, key: str, stage: str, **pod) -> None:
        job = self._job(key)
        if job["status"] != "running":
            raise LedgerError(f"{key}: stage {stage!r} on a {job['status']} job")
        job["stage"] = str(stage)
        if pod:
            job["pod"] = {**job.get("pod", {}), **pod}

    def fail(self, key: str, code: str, *, max_attempts: int) -> str:
        job = self._job(key)
        if job["status"] != "running":
            raise LedgerError(f"{key}: fail on a {job['status']} job")
        job["error"] = str(code)
        job["status"] = "abandoned" if int(job["attempts"]) >= int(max_attempts) else "failed"
        return job["status"]

    def defer(self, key: str, code: str) -> str:
        """Re-audit N3 (owner 2026-12-30): a running attempt our side could not
        even start (the box disk): back to ``failed`` WITHOUT spending an
        attempt (never charged, never abandoned for it)."""
        job = self._job(key)
        if job["status"] != "running":
            raise LedgerError(f"{key}: defer on a {job['status']} job")
        job["attempts"] = max(0, int(job["attempts"]) - 1)
        job.update(status="failed", stage="", error=str(code))
        return job["status"]

    def pause_abandon(self) -> list[str]:
        """Owner 2026-12-28 (``judging_paused``): every open job (queued,
        running or failed; challenger or defence) is abandoned as infra,
        never charged; judged / terminal jobs and lineage records are left
        as they are. An abandoned job leaves its entry open (:meth:`entry_done`,
        intake ``sync_from_ledger``), so it keeps its place in the queue.
        Called only when no run is in flight (startup reconcile, or the
        dispatcher thread itself before it plans). Returns the keys."""
        out = []
        for k, j in sorted(self.jobs.items()):
            if j.get("role") == LINEAGE or j["status"] not in ("queued", "running", "failed"):
                continue
            j.update(status="abandoned", stage="",
                     error=((j.get("error") or "") + " | infra: judging_paused").lstrip(" |"))
            out.append(k)
        return out

    def refuse(self, key: str, code: str, *, detail: str = "") -> None:
        """A miner-fault refusal. ``detail`` (the refusal's own detail, e.g.
        which files were unlisted) is kept on the job from 2027-01-01 on
        (incident #1163: a refusal must say why, so a wrong one can be
        found and reopened in code)."""
        job = self._job(key)
        if job["status"] in TERMINAL or job["status"] == "judged":
            raise LedgerError(f"{key}: refuse on a {job['status']} job")
        job.update(status="refused", error=str(code), stage="")
        job["detail"] = str(detail)[:300]

    def reopen_marker_refusals(self) -> list[str]:
        """Incident 2027-01-01 (#1163): the box wrote its entries-cache LRU
        marker INTO each entry dir, so :func:`.artifact.check_entry` refused
        every revealed entry ``files_mismatch`` — OUR fault, recorded as the
        entry's. Every such refusal is turned into an ``abandoned`` job
        (infra, never judged, never charged, exactly as
        :meth:`.dispatch.Dispatcher.abandon_stale`): it is then no entry
        fault (:func:`.service._faulted`, ``recent_fault_hotkeys``), the
        entry is not done (:meth:`entry_done`) and the intake reopens it
        (``sync_from_ledger``, the job's ``reopened`` mark), so it gets a
        fresh job at the next boundary.

        Matched: a challenger job (no role, no lineage record) ``refused``
        with code ``files_mismatch`` whose stored detail names only the
        markers as unlisted (nothing missing); a refusal stored WITHOUT a
        detail (every release before this fix) matches when its settlement
        is at or after :data:`MARKER_REFUSALS_FROM` (rel0101a's deploy, the
        first release with the marker). Deterministic and idempotent (a
        reopened job is no longer refused). Returns the keys."""
        out = []
        for k, j in sorted(self.jobs.items()):
            if j.get("role") or j.get("lineage") or j.get("status") != "refused" \
                    or str(j.get("error") or "") != "files_mismatch":
                continue
            if "detail" in j:
                if not marker_only_mismatch(str(j.get("detail") or "")):
                    continue
            elif int(j.get("settlement") or 0) < MARKER_REFUSALS_FROM:
                continue
            j.update(status="abandoned", stage="", refused_error=str(j.get("error") or ""),
                     error="infra: #1163 entry-cache marker in the entry dir "
                           "(files_mismatch was ours)",
                     reopened=MARKER_REOPEN)
            out.append(k)
        return out

    def bar_faulted(self, key: str, code: str, *, soft: bool = False, detail: str = "",
                    coupling: Mapping | None = None) -> None:
        """The sitting king could not be this job's bar. ``soft`` (owner
        2026-12-29, :mod:`.coupling`: a non-gross ``batch_coupled``) counts
        as a window-fault strike, not ``king_could_not_run``. The fault's
        detail and coupling record are kept on the job."""
        job = self._job(key)
        if job["status"] != "running":
            raise LedgerError(f"{key}: bar_fault on a {job['status']} job")
        job.update(status="bar_fault", error=str(code), stage="")
        if soft:
            job["soft"] = True
        if detail:
            job["detail"] = str(detail)[:300]
        if coupling:
            job["coupling"] = dict(coupling)

    def bar_strikes(self, king_digest: str) -> tuple[int, int]:
        """``(jobs where the king could not run, judged jobs where it faulted
        on >= 1 window)`` against ``king_digest``. A SOFT bar fault (owner
        2026-12-29) counts with the second; a bar fault an owner reinstate
        forgave (:func:`.reinstate.forgiven`) counts with neither."""
        from .reinstate import forgiven

        skip = forgiven(self.state, king_digest)
        hard = soft = 0
        for k, j in self.jobs.items():
            if j.get("role") not in (None, "", DEFENCE) or k in skip:
                continue
            if subject_of(j) != king_digest:
                continue
            if j["status"] == "bar_fault" and j.get("soft"):
                soft += 1
            elif j["status"] == "bar_fault":
                hard += 1
            elif j["status"] in ("judged", "folded") and int((j.get("row") or {})
                                                             .get("bar_faults") or 0) > 0:
                soft += 1
        return hard, soft

    def defence_lost(self, king_digest: str) -> dict | None:
        """The first judged defence of ``king_digest`` it LOST (its row),
        else None."""
        for _k, j in sorted(self.jobs.items()):
            if (is_defence(j) and j["entry_digest"] == king_digest
                    and j["status"] in ("judged", "folded") and (j.get("row") or {}).get("lost")):
                return dict(j["row"])
        return None

    def lineage_vacate(self, king_digest: str) -> dict | None:
        """The lineage rule's vacate record of ``king_digest`` (its
        ``lineage`` verdict), else None."""
        j = self.jobs.get(lineage_key(king_digest)) if _HEX.fullmatch(str(king_digest)) else None
        if j is not None and j.get("role") == LINEAGE and j.get("vacate"):
            return dict(j.get("lineage") or {})
        return None

    def lineage_vacated(self) -> dict[str, str]:
        """``{king digest: the private entry it was derived from}`` of every
        lineage vacate record (owner 2026-12-27: such a king is not public)."""
        out: dict[str, str] = {}
        for j in self.jobs.values():
            if j.get("role") == LINEAGE and j.get("vacate"):
                king = str(j.get("entry_digest") or "")
                parent = str((j.get("lineage") or {}).get("parent") or "")
                if king and parent and parent != king:
                    out[king] = parent
        return out

    def record_lineage_vacate(self, king_digest: str, *, settlement: int, hotkey: str,
                              coldkey: str, uid: int, reveal_ts: int, record: Mapping) -> dict:
        """Write the vacate record (idempotent: an existing one is kept)."""
        key = lineage_key(king_digest)
        if key in self.jobs:
            return self.jobs[key]
        job = {"settlement": int(settlement), "entry_digest": str(king_digest),
               "king_digest": str(king_digest), "hotkey": str(hotkey), "coldkey": str(coldkey),
               "uid": int(uid), "reveal_ts": int(reveal_ts), "king_kind": "arch",
               "status": "refused", "attempts": 0, "stage": "",
               "error": str(record.get("code") or "derived_from_private"), "row": None,
               "pod": {}, "role": LINEAGE, "vacate": True, "lineage": dict(record)}
        self.jobs[key] = job
        return job

    def defence_at(self, settlement: int, king_digest: str) -> list[tuple[str, dict]]:
        return [(k, j) for k, j in sorted(self.jobs.items())
                if is_defence(j) and int(j["settlement"]) == int(settlement)
                and j["entry_digest"] == king_digest]

    def open_for(self, *, hotkey: str = "", coldkey: str = "") -> int:
        """Open (queued / running / failed) jobs of a hotkey or coldkey: the
        rental rate limit (audit item 7)."""
        n = 0
        for j in self.jobs.values():
            if j["status"] not in ("queued", "running", "failed") or is_defence(j):
                continue
            if (hotkey and j["hotkey"] == hotkey) or (coldkey and j.get("coldkey") == coldkey):
                n += 1
        return n

    def judged(self, key: str, row: Mapping) -> None:
        """Record the verdict row. Idempotent for the SAME row; a different
        row for a judged job is refused (never re-judged)."""
        job = self._job(key)
        if job["status"] in ("judged", "folded"):
            if job["row"] != dict(row):
                raise LedgerError(f"{key}: already judged with a different row")
            return
        if job["status"] != "running":
            raise LedgerError(f"{key}: judged on a {job['status']} job")
        job.update(status="judged", stage="", row=dict(row), error="")

    def to_fold(self, boundary: int) -> list[tuple[str, dict]]:
        """Judged, unfolded jobs whose settlement is at or before
        ``boundary``, in key order (deterministic). A job of an entry the
        external-weights screen refused (:meth:`external_refused`) never
        folds: it is never crowned or paid (2027-01-01)."""
        barred = self.external_refused()
        return [(k, j) for k, j in sorted(self.jobs.items())
                if j["status"] == "judged" and int(j["settlement"]) <= int(boundary)
                and not is_defence(j) and str(j.get("entry_digest")) not in barred]

    def external_refused(self) -> set[str]:
        """Entry digests the external-weights screen refused (a ``refused``
        challenger job carrying ``external_screen.refused``)."""
        return {str(j.get("entry_digest")) for j in self.jobs.values()
                if not j.get("role") and j.get("status") == "refused"
                and (j.get("external_screen") or {}).get("refused")}

    def bar_external(self, key: str, code: str) -> None:
        """A JUDGED (not yet folded) verdict of an entry the external screen
        refuses: ``judged`` -> ``refused``; the row is kept aside as
        ``barred_row`` (evidence), so nothing folds, crowns or pays it."""
        job = self._job(key)
        if job["status"] != "judged":
            raise LedgerError(f"{key}: bar on a {job['status']} job")
        job.update(status="refused", error=str(code), stage="", barred_row=job.get("row"),
                   row=None)

    def defences_to_close(self, boundary: int) -> list[str]:
        """Judged defence jobs at or before ``boundary`` (closed by the fold
        after it has read them)."""
        return [k for k, j in sorted(self.jobs.items())
                if is_defence(j) and j["status"] == "judged"
                and int(j["settlement"]) <= int(boundary)]

    def folded(self, key: str, boundary: int, *, stale: str | None = None) -> None:
        """``judged`` -> ``folded``. ``stale`` (the fold's ``stale_reason``)
        is kept on the job: a stale row is not a verdict against the sitting
        king, so the entry stays open (:meth:`entry_done`, intake
        ``sync_from_ledger``)."""
        job = self._job(key)
        if job["status"] == "folded":
            raise LedgerError(f"{key}: already folded (never pay twice)")
        if job["status"] != "judged":
            raise LedgerError(f"{key}: fold on a {job['status']} job")
        job.update(status="folded", folded_at=int(boundary))
        if stale:
            job["stale"] = str(stale)

    def pending_victims(self, boundary: int, *, hold_blocks: int) -> set[str]:
        """Owner 2026-12-26 ("verify that the rightful king is dueled first
        and by themselves"): entries whose verdict against a king was voided
        (that king was vacated as derived from THEIR private entry,
        :func:`.crown.void_victim`) and that have no verdict since. While any
        is pending, only victims are planned, so the rightful entry is judged
        first and alone. Bounded: a victim holds the queue for at most
        ``hold_blocks`` blocks after its void (0 = no hold), so a victim that
        never reopens cannot stall lane B."""
        out: set[str] = set()
        if int(hold_blocks) <= 0:
            return out
        for j in self.jobs.values():
            if is_defence(j) or not j.get("voided"):
                continue
            at = int(j.get("voided_at") or 0)
            if int(boundary) > at + int(hold_blocks):
                continue
            p = str(j["entry_digest"])
            since = any(k["entry_digest"] == p and not k.get("voided") and not is_defence(k)
                        and int(k.get("folded_at") or k.get("settlement") or 0) > at
                        and (k["status"] == "refused"
                             or (k["status"] == "folded" and not k.get("stale")
                                 and not (k.get("row") or {}).get("inconclusive")))
                        for k in self.jobs.values())
            if not since:
                out.add(p)
        return out

    def entry_done(self, entry_digest: str, king_digest: str) -> bool:
        """True when ``entry`` has a conclusive verdict against ``king`` or
        was refused (it is not queued again). An inconclusive verdict
        (floors) or an abandoned job leaves it open for a later settlement."""
        for j in self.jobs.values():
            if j["entry_digest"] != entry_digest or is_defence(j):
                continue
            if j.get("voided"):
                continue                      # its bar was vacated as derived from it
            if j["status"] == "refused":
                return True
            if j.get("stale"):
                continue                      # folded stale: never a verdict
            if j["king_digest"] == king_digest and j["status"] in ("judged", "folded") \
                    and not (j.get("row") or {}).get("inconclusive"):
                return True
        return False

    def open_pods(self) -> list[tuple[str, dict]]:
        """Jobs whose recorded pod may still be alive (rented, not recorded
        terminated): the restart path terminates or re-attaches them."""
        return [(k, j) for k, j in sorted(self.jobs.items())
                if j.get("pod", {}).get("pod_id") and not j["pod"].get("terminated")]
