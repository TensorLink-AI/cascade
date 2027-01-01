"""Running a funded leg on its payer pod, and the pod/burn bookkeeping after it (TrainerRunner mixin)."""

from __future__ import annotations

import contextlib
import logging
import sys
import threading
import time
from contextlib import contextmanager

from ..funding.queue import OPERATOR_FAULT_CLASS
from .corpus import DIVERGED_MARKER
from .faults import (
    GPU_OOM_CLASS,
    KEY_LOST_REASON,
    STALL_CLASS,
    CheckpointUnverifiable,
    _FundedDiverged,
    _FundedKeyLost,
    _FundedTamper,
    _OperatorFault,
    classify_funded_worker_failure,
    classify_leg_exception,
    gpu_oom_message,
)
from .harvest_release import release_after_verified_harvest
from .progress import progress_binding, report_progress
from .remote import ReattachMissing
from .runner_common import (
    ResolvedGenerator,
    _add_seen_hotkeys,
    read_pending_upload,
    release_executor_of,
    router_kw,
    write_pending_upload,
)
from .runner_generation import leg_corpus

log = logging.getLogger("cascade.trainer")


@contextmanager
def funded_leg_scope(runner, queue, contract, *, king_leg=False, gen=None):
    """Keep a leg's queue and budget thread-local across rent and harvest."""
    local = runner.__dict__.setdefault("_leg_local_obj", threading.local())
    missing = object()
    saved = {k: getattr(local, k, missing)
             for k in ("funded_queue", "funded_contract", "funded_is_king", "funded_allocated",
                       "funded_progress", "funded_key_digest")}
    local.funded_queue, local.funded_contract = queue, contract
    local.funded_is_king = bool(king_leg)
    local.funded_allocated = False
    local.funded_key_digest = None
    local.funded_progress = progress_binding(runner, gen) if gen is not None and not king_leg else None
    try:
        yield
    except Exception as exc:
        if king_leg and local.funded_key_digest is not None:
            exc.payer_key_digest = local.funded_key_digest
        raise
    finally:
        for key, value in saved.items():
            if value is missing:
                delattr(local, key)
            else:
                setattr(local, key, value)



_KING_KEY_LOCK = threading.Lock()


def king_key_legs(runner) -> dict:
    """hotkey -> number of own-key king legs (DEC-CA-0055 item 6) running now,
    with ``"_renting"`` -> those still renting their pod."""
    return runner.__dict__.setdefault("_king_key_legs", {})


@contextmanager
def king_key_leg(runner, hotkey: str):
    """Register a running own-key king leg for the pod-kill guards."""
    legs = king_key_legs(runner)
    with _KING_KEY_LOCK:
        legs[hotkey] = legs.get(hotkey, 0) + 1
    try:
        yield
    finally:
        with _KING_KEY_LOCK:
            legs[hotkey] = legs.get(hotkey, 0) - 1
            if legs[hotkey] <= 0:
                legs.pop(hotkey, None)


@contextmanager
def king_key_renting(runner):
    """An own-key king leg is renting: challengers yield the marketplace."""
    legs = king_key_legs(runner)
    with _KING_KEY_LOCK:
        legs["_renting"] = legs.get("_renting", 0) + 1
    try:
        yield
    finally:
        with _KING_KEY_LOCK:
            legs["_renting"] = legs.get("_renting", 0) - 1
            if legs["_renting"] <= 0:
                legs.pop("_renting", None)

class _FundedLegMixin:
    """One funded leg end to end, its bench-pod retention and the burn set."""

    def _run_funded_leg(self, disp, gen: ResolvedGenerator, seeds, block: int,
                        contract, suffix: str, *, warm_start_ref: str | None,
                        contract_block: int | None = None, router_slow: bool = False,
                        era_index: int | None = None, role: str = "challenger",
                        finetune_recipe: str | None = None, bench: bool = True,
                        gpu_choice=None, domain: str | None = None,
                        expert_selection: dict | None = None, funded_queue=None,
                        king_leg: bool = False):
        from .admission import FairSlots, owner_admission
        from .cost_guards import with_leg_timeout
        from .faults import _FundedLegSkip

        # 2026-11-26 lane B/C audit: the dispatch wall follows the leg's own
        # contract wall (12 h lane B / MarketCast legs), never below 6 h
        disp = with_leg_timeout(self, disp, contract)
        with funded_leg_scope(self, funded_queue, contract, king_leg=king_leg, gen=gen):
            self._funded_leg_failures.pop(gen.hotkey, None)
            reused = _reupload_pending(self, gen, seeds, contract, suffix, warm_start_ref)
            if reused is not None:
                report_progress(self, "awaiting_settlement")
                return reused
            with owner_admission(self, gen.hotkey, exempt=king_leg):
                gate = self.__dict__.setdefault("_funded_job_slots", FairSlots())
                # A king has its own reserved admission and cannot queue behind
                # miner jobs that themselves yield to its pending GPU rent.
                deadline = None if king_leg else time.time() + 1800.0
                end = getattr(self.__dict__["_leg_local_obj"], "end_wall", None)
                if not king_leg and end is not None:
                    # The SAME wall admission budgeted (the measured SKU wall,
                    # capped by max_train_seconds): the cap here opened a dead
                    # zone where admission targeted a boundary this deadline had
                    # already closed, so no-corpus legs idled ~1.2 h per cycle
                    # (2026-10-31). The rent's own fit check still refuses a
                    # type that cannot land; the progress watchdog a slow pod.
                    deadline = float(end) - float(self._leg_wall_seconds(None))
                    deadline -= self.FUNDED_PUBLISH_MARGIN_SECONDS
                    # A corpus already generated (earlier attempt / era of the
                    # same seed epoch) needs only its GPU wall, not the CPU lead.
                    if (getattr(contract, "corpus_mode", "") == "shards"
                            and not self._leg_corpus_ready(gen, seeds)):
                        deadline -= self._generation_lead_seconds()

                def limit():
                    rnd = self.cfg.round
                    return (int(rnd.funded_field_cap or 0) or max(1, int(rnd.finalist_cap)))

                # King priority is enforced again under the rent lock; this
                # admission cap bounds miners preparing/waiting/training globally.
                from contextlib import nullcontext

                admission = nullcontext(True) if king_leg else gate.slot(limit, deadline=deadline)
                report_progress(self, "waiting_admission")
                with admission as acquired:
                    if not acquired:
                        late = deadline is not None and time.time() >= deadline
                        self._record_funded_failure(
                            gen.hotkey,
                            ("past the latest safe start for this boundary; requeued before rent"
                             if late else "shared compute admission is full; requeued before rent"),
                            miner_fault=False, error_class="no_capacity", burn=False)
                        raise _FundedLegSkip(gen.hotkey)
                    try:
                        from .faults import _FundedOperatorFallback, _FundedOperatorRent

                        try:
                            entry = _FundedLegMixin._run_funded_leg_scoped(
                                self, disp, gen, seeds, block, contract, suffix,
                                warm_start_ref=warm_start_ref, contract_block=contract_block,
                                router_slow=router_slow, era_index=era_index, role=role,
                                finetune_recipe=finetune_recipe, bench=bench, gpu_choice=gpu_choice,
                                domain=domain, expert_selection=expert_selection)
                        except _FundedOperatorFallback as e:
                            from .leg_reattach import REATTACH_REFUSED, attach_only

                            if attach_only() and not _reattach_operator_leg(
                                    self, e, gen, seeds, role=role, bench=bench):
                                # a re-attach never moves a leg onto operator
                                # capacity (that is a new rent / dispatch)
                                self._record_funded_failure(
                                    gen.hotkey, f"{REATTACH_REFUSED}: the entry is routed to "
                                    "operator capacity", miner_fault=False,
                                    error_class="no_capacity", burn=False)
                                raise _FundedLegSkip(gen.hotkey) from e
                            if role not in ("expert", "mkt_finetune") or bench:
                                raise
                            if isinstance(e, _FundedOperatorRent):
                                entry = self._run_operator_rented_leg(disp, gen, seeds, block, contract, suffix,
                                    warm_start_ref=warm_start_ref, contract_block=contract_block,
                                    router_slow=router_slow, role=role, domain=domain,
                                    expert_selection=expert_selection, finetune_recipe=finetune_recipe)
                                report_progress(self, "awaiting_settlement")
                                return entry
                            entry = _FundedLegMixin._specialist_operator_lane(
                                self, disp, gen, seeds, block, contract, suffix,
                                warm_start_ref=warm_start_ref, contract_block=contract_block,
                                era_index=era_index, role=role, finetune_recipe=finetune_recipe,
                                domain=domain, expert_selection=expert_selection)
                        report_progress(self, "awaiting_settlement")
                        return entry
                    except Exception as exc:
                        from .harvest_guard import keeps_pod, local_disk_error
                        from .leg_pins import LegImageMismatch

                        verdict = self._funded_leg_failures.get(gen.hotkey)
                        local = self.__dict__["_leg_local_obj"]
                        # A pod KEPT after our disk failed is re-attached on
                        # the miner's own key: never flagged operator-billed.
                        # DEC-CA-0067: an image refusal never moves the bill
                        # either (only make-goods train on the operator account).
                        ours_kept = keeps_pod(exc) or local_disk_error(exc) is not None
                        # The leg body already decided (money safety II): a
                        # generic infra loss, a payer-side cause or an unproven
                        # pod loss is never billed to us — this outer flag
                        # overrode that for every non-miner failure (2026-11-04
                        # review); it now covers only verdict-less failures and
                        # operator-class ones.
                        never_ours = verdict is not None and str(verdict[2] or "") in (
                            "infra", "payer_pod_lost", "payer_side")
                        if (local.funded_allocated and not ours_kept and not never_ours
                                and not isinstance(exc, LegImageMismatch)
                                and (verdict is None or not verdict[1])):
                            queue = self._funded_queue()
                            if queue is not None:
                                queue.set_operator_billed(gen.hotkey, True)
                        raise

    def _specialist_operator_lane(self, disp, gen, seeds, block, contract, suffix, *,
                                  warm_start_ref, contract_block, era_index, role,
                                  finetune_recipe, domain, expert_selection):
        """B/C recovery uses the shared, configured operator pool, without rent.

        Keep the funded queue/contract scope and admission slot until harvest
        completes. Never silently run a specialist as a full-model challenger.
        """
        from dataclasses import replace

        from ..funding.store import parse_vault_ref
        from .faults import _FundedOperatorFallback

        if not self._operator_fallback_lanes():
            raise _FundedOperatorFallback(gen.hotkey)
        corpus = leg_corpus(self, gen, seeds, contract,
                            **({"era_index": era_index} if era_index is not None else {}))
        corpus = _mkt_corpus(self, role, finetune_recipe, corpus)
        digest = parse_vault_ref(gen.ref)
        def prepare(host):
            staged = self._stage_vault_zip_on(host, digest) if digest else host
            return replace(staged, isolated=True, forward_env=())

        runner = self

        class RecoveryDispatcher:
            # DEC-CA-0067: the lane pool picks a lane on the leg's era image
            host_hook = getattr(disp, "host_hook", None)

            def dispatch(self, host, **kw):
                # MarketCast requires local-only even on an operator lane.
                # Harvest under THIS specialist's scheduled contract, not the
                # global primary contract the generic operator hook resolves.
                report_progress(runner, "training")
                receipt = disp.dispatch(host, local_checkpoint=True, **kw)
                report_progress(runner, "harvesting")
                return runner._harvest_funded_checkpoint(host, receipt, contract, seeds, suffix)

        pool = self._rolling_lane_pool()
        report_progress(self, "waiting_operator", "operator_recovery")
        deadline = time.time() + 1800.0
        end = getattr(self.__dict__["_leg_local_obj"], "end_wall", None)
        if end is not None:
            deadline = min(deadline, float(end) - float(self._leg_wall_seconds(None))
                           - self.FUNDED_PUBLISH_MARGIN_SECONDS)
        try:
            return self._dispatch_on_free_lane(
                RecoveryDispatcher(), pool, pool.known_hosts(),
                describe=f"{role} operator recovery {gen.hotkey}",
                prepare=prepare, deadline=deadline,
                gen_ref=gen.ref, uid=gen.uid, hotkey=gen.hotkey, role=role,
                base_seed=seeds.base_seed, block=block, arch_preset=contract.arch_preset,
                warm_start_ref=warm_start_ref, contract_block=contract_block,
                repo_suffix=suffix, **corpus,
                **({"finetune_recipe": finetune_recipe} if finetune_recipe else {}),
                **({"domain": domain, "expert_selection": expert_selection}
                   if role == "expert" else {}))
        except Exception as e:
            if isinstance(e, (_FundedTamper, _FundedDiverged)):
                miner_fault = True
                error_class = "tamper" if isinstance(e, _FundedTamper) else "generator"
            else:
                q = self._funded_queue()
                prior = q.get(gen.hotkey) if q is not None else None
                miner_fault, error_class, _ = classify_leg_exception(
                    self, gen, seeds, e, rc=getattr(e, "returncode", None), text=str(e),
                    stalled_before=bool(prior is not None
                                        and prior.last_error_class == STALL_CLASS),
                    shards_leg=_shards_leg(contract, corpus), role=role)
                if error_class == "infra":
                    error_class = OPERATOR_FAULT_CLASS
            from .faults import record_no_lanes_verdict
            from .runner_rolling import record_lane_breaker_victim

            if not (record_lane_breaker_victim(self, gen.hotkey, e)
                    or record_no_lanes_verdict(self, gen.hotkey, e)):
                self._record_funded_failure(gen.hotkey, str(e), miner_fault=miner_fault,
                                            error_class=error_class, burn=False)
            raise

    def _run_funded_leg_scoped(self, disp, gen, seeds, block, contract, suffix, *,
                               warm_start_ref, contract_block=None, router_slow=False,
                               era_index=None, role="challenger", finetune_recipe=None,
                               bench=True, gpu_choice=None, domain=None,
                               expert_selection=None):
        """One funded challenger leg on its payer's own pod: rent → (stage the
        vault ZIP when the ref is one) → dispatch → harvest → teardown —
        immediately on any failure, or (with the payer-pod bench armed) after
        the completion bench that runs where the checkpoint was trained (see
        :meth:`_keep_funded_pod_for_bench`).

        DEC-CA-0056: a lane-C fine-tune leg passes ``role="finetune"`` with
        its ``finetune_recipe`` (JSON) and ``bench=False`` — the same rent /
        identity / runtime / harvest / ingest-verify path, never benched (the
        pod is torn down when the leg returns).

        ``gpu_choice`` (DEC-CA-0060) is the miner's GPU type for this leg; None
        = the hotkey's in-flight lane-A entry decides (see
        :meth:`_rent_funded_host`).

        DEC-CA-0059 item 8: a lane-B domain-expert leg passes ``role="expert"``
        with its ``domain`` label and ``expert_selection`` (the rows it owns)
        and ``bench=False`` — the same payer-pod path, the worker freezing
        everything but those rows."""
        from ..funding.store import parse_vault_ref

        # A new leg: a verdict left by this hotkey's previous leg must never
        # be read back as this one's (leg_failure falls back to its default).
        self._funded_leg_failures.pop(gen.hotkey, None)
        # DEC-CA-0067 owner rule: a post-switch leg never rents (nor builds its
        # corpus) on an UNQUALIFIED after release — an operator fault, unburned,
        # and the billing stays the payer's (the miner's pod did nothing wrong).
        from .leg_pins import (
            IMAGE_RETRY_CAP,
            IMAGE_RETRY_WINDOW_S,
            ImageAfterUnqualified,
            ImageRetryCapped,
            after_image_refusal,
            contract_runs_after,
            contract_runs_lane_b_image,
            image_retry_exhausted,
            leg_key,
            mkt_own_image_leg,
        )

        key = leg_key(gen.hotkey, role, getattr(seeds, "base_seed", ""))
        # owner 2026-12-01: a lane B own-image leg gets the same never-the-
        # wrong-image protections (never the after-release qualification)
        pinned_release = (contract_runs_after(self.cfg, contract)
                          or contract_runs_lane_b_image(self.cfg, contract))
        if pinned_release and image_retry_exhausted(self, key):
            # owner rule: never the wrong image — and a miner is never billed
            # over and over for OUR image skew: the leg WAITS (unburned,
            # no_capacity, requeued), it is not dropped
            msg = (f"{IMAGE_RETRY_CAP} pods could not run this leg's image within "
                   f"{IMAGE_RETRY_WINDOW_S / 3600:.0f} h — waiting before another rent "
                   "(operator image skew, never the miner's)")
            log.error("funded leg %s: %s", gen.hotkey[:12], msg)
            self._record_funded_failure(gen.hotkey, msg, miner_fault=False,
                                        error_class="no_capacity", burn=False)
            raise ImageRetryCapped(msg)

        # a MarketCast leg rents [marketcast] pod_image (leg_round), gated by
        # its own qualification there — never by the [v2] *_after release
        if contract_runs_after(self.cfg, contract) and not mkt_own_image_leg(self):
            why = after_image_refusal(self.cfg)
            if why:
                self._record_funded_failure(
                    gen.hotkey, f"operator-side fault: after image not qualified — {why}",
                    miner_fault=False, error_class=OPERATOR_FAULT_CLASS, burn=False)
                log.error("funded leg %s: REFUSED — the post-switch after image is not "
                          "qualified (%s)", gen.hotkey[:12], why)
                raise ImageAfterUnqualified(f"after image not qualified (rent): {why}")
        # A previous attempt of THIS leg (same era seeds, ref, size, init)
        # trained and verified fine but lost its upload: re-upload the local
        # copy instead of renting and retraining.
        reused = _reupload_pending(self, gen, seeds, contract, suffix, warm_start_ref)
        if reused is not None:
            return reused
        from .faults import _FundedLegSkip
        from .leg_reattach import REATTACH_REFUSED, attach_only

        if attach_only() and not _leg_allocated(self, str(seeds.base_seed), gen.hotkey):
            # 2026-11-28 (5H63pHtyHgkf): an attach-only leg with no ledgered
            # pod can only end in the rent refusal — refuse it BEFORE the
            # corpus (a ~1 h CPU-tier generation ran in full, then the rent
            # was refused). The lane drivers run such a leg as a normal
            # dispatch; this is the backstop for any other attach-only caller.
            why = f"{REATTACH_REFUSED}: the leg's pod is not on the funded ledger"
            log.warning("funded leg %s: %s — nothing generated, nothing rented",
                        gen.hotkey[:12], why)
            self._record_funded_failure(gen.hotkey, why, miner_fault=False,
                                        error_class="no_capacity", burn=False)
            raise _FundedLegSkip(gen.hotkey)
        # Money safety II: the money gates as a side-effect-free "would it
        # rent?" verdict BEFORE the corpus (a CPU VM is operator money): a
        # leg that cannot rent never generates. King legs are exempt (a held
        # king is the era loop's RentsHalted, never a skip it counts).
        if not getattr(self.__dict__.get("_leg_local_obj"), "funded_is_king", False):
            _pre_corpus_money_gates(self, gen, gpu_choice, round_id=str(seeds.base_seed))
        # DEC-CA-0053: a shards leg's corpus is made on the CPU tier FIRST —
        # the payer's GPU is rented only once there is something to train on.
        try:
            if getattr(contract, "corpus_mode", "") == "shards":
                report_progress(self, "preparing_data")
            corpus = leg_corpus(self, gen, seeds, contract,
                                **({"era_index": era_index} if era_index is not None else {}))
            corpus = _mkt_corpus(self, role, finetune_recipe, corpus)
        except Exception as e:  # noqa: BLE001 — classify like a worker failure
            _record_generation_failure(self, gen, e)
            raise
        report_progress(self, "waiting_gpu", "availability_check")
        host, pod = self._rent_funded_host(
            str(seeds.base_seed), gen,
            **({"gpu_choice": gpu_choice} if gpu_choice is not None else {}))
        keep = False
        succeeded = False          # set at the leg's successful return (postmortem)
        # A harvest that failed on OUR side (disk/IO) with the run complete:
        # the pod is NEVER torn down for it (harvest_guard) — the requeued leg
        # re-attaches to its ledgered allocation and harvests again.
        hold_pod = False
        trained = False
        released: list[bool] = []
        # the harvest of a payer pod: the miner controls it (review F7)
        _loc = self.__dict__.setdefault("_leg_local_obj", threading.local())
        _loc.harvest_pod_payer, _loc.leg_trained = True, False
        # WB22: the rented layout, read by the lane B driver for the leg's
        # recorded GPU count (gpu_n); nothing else reads it
        _loc.funded_pod_sku = str(getattr(pod, "sku", "") or "")

        def release_pod() -> None:
            # Owner 2026-11-01: the harvested copy is verified (on the box, or
            # on R2 with the r2 transport) and nothing benches on this pod —
            # stop its bill before the upload / Hippius push.
            if not released:
                # verified harvest: this pod PRODUCED the result (never waste)
                _spend_result(self, gen.hotkey, pod)
                self._teardown_funded_pod(pod)
                released.append(True)

        try:
            # Identity pin, before a single byte of dispatch: the pod that
            # answers to this name must be the one we rented (platform id)
            # and still running. A payer relaunching "their" pod under the
            # same name is TAMPER — their shot, spent — never infra.
            why = self._funded_pod_identity_mismatch(pod)
            if why == KEY_LOST_REASON:
                raise _FundedKeyLost(f"before dispatch: {why}")
            if why:
                raise _FundedTamper(f"before dispatch: {why}")
            # Runtime attestation, before a single byte of dispatch: lium can
            # serve a host-cached stale image under the degraded tag ref (the
            # env digest gate attests the REQUEST there, not the runtime).
            # A stale pod is a provider fault — infra, requeue, never a burn.
            from .remote import probe_worker_runtime
            why = probe_worker_runtime(host)
            if why:
                raise _OperatorFault(f"funded pod runtime rejected: {why}")
            digest = parse_vault_ref(gen.ref)
            if digest is not None:
                host = self._stage_vault_zip_on(host, digest)
            harvest = self._funded_harvest()
            report_progress(self, "training")
            disp = _with_leg_watchdog(self, disp, gen, pod, contract, host)
            # (a harvest inside dispatch marks the leg trained — harvest_guard)
            entry = _dispatch_watched(
                disp, host, payer_pod=True, lane_count=1,
                gen_ref=gen.ref, uid=gen.uid, hotkey=gen.hotkey,
                role=role, base_seed=seeds.base_seed, block=block,
                arch_preset=contract.arch_preset, warm_start_ref=warm_start_ref,
                local_checkpoint=harvest, contract_block=contract_block,
                **corpus,
                **router_kw(router_slow),
                **({"repo_suffix": suffix} if suffix else {}),
                **({"finetune_recipe": finetune_recipe} if finetune_recipe else {}),
                **({"domain": domain, "expert_selection": expert_selection}
                   if role == "expert" else {}),
            )
            trained = True
            if getattr(contract, "base_arch", "") in ("cascade_moe", "cascade_pyramid") and role != "mkt_finetune":
                from .leg_pins import receipt_contract_ok

                if (getattr(entry, "init_pointer", None) != (warm_start_ref or "")
                        or not receipt_contract_ok(
                            self.cfg, contract, getattr(entry, "training_contract_digest", ""),
                            contract_block)):
                    raise _OperatorFault(
                        "worker receipt lacks or disagrees with the dispatched init/contract; "
                        "rebuild and repin the v2 worker image")
            # …and again when the leg returns: the checkpoint this entry
            # points at must have come from the pod we pinned.
            why = self._funded_pod_identity_mismatch(pod)
            if why == KEY_LOST_REASON:
                raise _FundedKeyLost(f"after training: {why}")
            if why:
                raise _FundedTamper(f"after training: {why}")
            # Pod hygiene before the checkpoint leaves the pod: a process of
            # anyone but ours holding the checkpoint dir is tamper; extra
            # login sessions or a remote IDE server on the pod are logged.
            from .remote import probe_pod_hygiene

            hyg = probe_pod_hygiene(
                host, self._pod_checkpoint_dir(entry, seeds, contract, suffix))
            if hyg.foreign_procs:
                raise _FundedTamper(
                    f"pod hygiene: {len(hyg.foreign_procs)} foreign process(es) hold the "
                    f"checkpoint dir — {hyg.foreign_procs[0][:160]}")
            if hyg.error:
                log.warning("funded leg %s: pod hygiene probe inconclusive (%s)",
                            gen.hotkey, hyg.error)
            elif hyg.sessions or hyg.ide_server:
                log.warning("funded leg %s: pod shows %d interactive ssh session(s) besides "
                            "ours%s", gen.hotkey, hyg.sessions,
                            " and a remote IDE server" if hyg.ide_server else "")
            if harvest:
                report_progress(self, "harvesting")
                # Credential-free pod: the checkpoint is still ON the pod.
                # Pull it over the pinned ssh, ingest-verify the local copy,
                # and upload it under the OPERATOR's identity — the entry's
                # pointer is then a checkpoint whose bytes we inspected. A pod
                # nothing benches on is released once the copy is verified,
                # before the upload (cascade.trainer.harvest_release).
                early = (contextlib.nullcontext() if _funded_pod_benched_here(self, bench)
                         else release_after_verified_harvest(self, release_pod))
                try:
                    with early:
                        entry = self._harvest_funded_checkpoint(
                            host, entry, contract, seeds, suffix)
                except _OperatorFault:
                    # Upload lost after its retries: bind the kept copy to
                    # this leg's init too, so only the same leg reuses it.
                    rec = read_pending_upload(self.work_root, seeds.base_seed, gen.hotkey,
                                              gen_ref=gen.ref, size=contract.arch_preset, suffix=suffix)
                    if rec is not None:
                        rec["warm_start_ref"] = warm_start_ref or ""
                        write_pending_upload(self.work_root, seeds.base_seed,
                                             gen.hotkey, rec)
                    raise
            else:
                # Robot mode: the pod pushed it — fetch and run the ingest
                # guard NOW, before it can reach the manifest; validators and
                # the king pod's bench must never see a checkpoint whose
                # code/config/weights deviate from the contract.
                why = self._funded_checkpoint_mismatch(entry, contract)
                if why:
                    raise _FundedTamper(f"checkpoint: {why}")
            if not released and bench and self._keep_funded_pod_for_bench():
                # The checkpoint benches on THIS pod at completion (payer-
                # billed, the miner's own sidecar eval); the scheduler tears
                # it down when the bench ends (_teardown_kept_funded_pod).
                with self._funded_bench_lock:
                    self._funded_bench_pods[gen.hotkey] = pod
                self._final_role_hosts[
                    ("challenger", contract.arch_preset, gen.hotkey)] = host
                keep = True
            _spend_result(self, gen.hotkey, pod)
            succeeded = True
            return entry
        except _FundedTamper as e:
            self._record_funded_failure(gen.hotkey, f"pod identity: {e}",
                                        miner_fault=True, error_class="tamper",
                                        burn=False)
            raise
        except _FundedKeyLost as e:
            self._record_funded_failure(
                gen.hotkey, f"payer key lost while the pod was live ({e}) — "
                "the pod cannot be re-identified or stopped from here; "
                "re-fund to supply a fresh key",
                miner_fault=True, error_class="auth", burn=False)
            raise
        except CheckpointUnverifiable as e:
            # Terminal but UNBURNED (review F7): evidence kept, owner decides.
            self._record_funded_failure(gen.hotkey, f"checkpoint: {e}", miner_fault=True,
                                        error_class=CheckpointUnverifiable.error_class,
                                        burn=False)
            raise
        except PayerPodInterference as e:
            self._record_funded_failure(gen.hotkey, f"payer-side: {e}", miner_fault=False,
                                        error_class=PayerPodInterference.error_class,
                                        burn=False)
            raise
        except _OperatorFault as e:
            # Our side (or the provider's) failed; the miner's pod and run
            # were fine — requeued, never one of their attempts.
            from .harvest_guard import handle_our_side_fault, keeps_pod

            self._record_funded_failure(gen.hotkey, f"operator-side fault: {e}",
                                        miner_fault=False, error_class=OPERATOR_FAULT_CLASS,
                                        burn=False)
            # DEC-CA-0067: a wrong-image pod counts against the leg's image
            # retry cap (host blamed only on measured code evidence)
            _wrong_image_pod(self, key, host, pod, e)
            # box health (may halt every rent) + the bounded keep (F6)
            if handle_our_side_fault(self, gen, e, pod_id=str(getattr(pod, "instance_id", "") or ""), payer=True,
                                     trained=trained or _harvested_in_dispatch(self),
                                     released=bool(released)):
                # The run is complete on the MINER's pod: the retry re-attaches
                # there (their key, no new rent) — not an operator make-good.
                hold_pod = True
                raise
            if keeps_pod(e):
                raise                  # our harvest failed: never an operator make-good
            # an image refusal (LegImageMismatch) keeps the leg's billing
            bill_operator_after_fault(self, gen.hotkey, e)
            raise
        except _FundedDiverged as e:
            # The same verdict the worker's own rc=3 gives a non-finite loss
            # (check_loss_finite): the miner's corpus, the miner's shot.
            self._record_funded_failure(gen.hotkey, f"{DIVERGED_MARKER}: {e}",
                                        miner_fault=True, error_class="generator",
                                        burn=False)
            raise
        except ReattachMissing as e:
            # A re-attach found the pod but no run of the leg on it: nothing
            # was launched; the driver requeues (uncharged). The pod is torn
            # down below after the postmortem — unless it holds a FINISHED
            # run (unharvested_finished_run), which keeps it.
            self._record_funded_failure(gen.hotkey, str(e), miner_fault=False,
                                        error_class="no_capacity", burn=False)
            raise
        except Exception as e:  # noqa: BLE001 — classify, record, re-raise for the drop
            from .faults import _transport_failure
            from .gpu_health import health_for

            if _transport_failure(e):
                health_for(self).record(pod.sku, f"{pod.provider}:{pod.instance_id}",
                                        kind="lost", reason=str(e))
            rc = getattr(e, "returncode", None)
            text = str(e)
            from .leg_pins import contract_runs_after as _runs_after
            from .leg_pins import contract_runs_lane_b_image as _runs_lane_b
            from .leg_pins import worker_refused_image

            if worker_refused_image(e) and (_runs_after(self.cfg, contract)
                                            or _runs_lane_b(self.cfg, contract)):
                # A post-switch leg's worker refused FINAL (exit 2 + its own
                # stdout sentinel, before any corpus streaming or training).
                # Released (finally below), unburned, billing unchanged,
                # capped; the host is blamed only if OUR fingerprint probe
                # of the pod shows another release (_wrong_image_pod).
                refusal = _confirm_image_refusal(self, host, text)
                self._record_funded_failure(
                    gen.hotkey, f"operator-side fault: {refusal}", miner_fault=False,
                    error_class=OPERATOR_FAULT_CLASS, burn=False)
                _wrong_image_pod(self, key, host, pod, refusal)
                raise refusal from e
            if "Host key verification failed" in text:
                # The pinned host key did not match: a different container
                # answered at the pod's address mid-leg.
                self._record_funded_failure(
                    gen.hotkey, f"pod identity: ssh host key changed mid-leg "
                    f"({text[-200:]})", miner_fault=True, error_class="tamper",
                    burn=False)
                raise
            queue = self._funded_queue()
            prior = queue.get(gen.hotkey) if queue is not None else None
            from .fault_class import UNKNOWN_RULE, fit_evidence_of
            from .faults import role_of

            # retro 2026-11-28 (P7): the ONE attribution table decides; an
            # unrecognised exit is OURS (unburned, make-good eligible)
            self.__dict__.pop("_last_attribution", None)
            miner_fault, error_class, burn = classify_leg_exception(
                self, gen, seeds, e, rc=rc, text=text,
                stalled_before=bool(prior is not None
                                    and prior.last_error_class == STALL_CLASS),
                shards_leg=_shards_leg(contract, corpus), role=role,
                fit_evidence=fit_evidence_of(prior, role or role_of(e)))
            att = self.__dict__.pop("_last_attribution", None)
            rule_id = str(getattr(att, "rule_id", "") or "")
            if error_class == GPU_OOM_CLASS:
                # 2026-11-27: the recipe outgrew the GPU — the entry ends here
                # (a re-rent of the same type would OOM again on their key)
                text = f"{gpu_oom_message(str(getattr(pod, 'sku', '') or ''))}: {text}"
            if not miner_fault and (error_class == "infra"
                                    or rule_id in (UNKNOWN_RULE.rule_id, "O-HOST")):
                # Money safety II: a lost MINER pod is asked of the payer's
                # own account first — a pod they stopped / cancelled or a
                # balance at zero is THEIR doing (unburned, never billed to
                # us). The evidence rides the leg for any approval request.
                ev = payer_loss_evidence(self, pod)
                _loc.loss_evidence = ev
                if ev.get("miner"):
                    # proven payer-side (balance <= 0): unburned, NON-terminal
                    error_class, burn = PayerPodInterference.error_class, False
                    text = f"payer-side loss (top up your key; {ev}): {text}"
                elif ev.get("ended"):
                    # the pod ended without proof of whose doing: requeued
                    # unburned on the miner's key, no make-good, no quarantine
                    error_class, burn = "payer_pod_lost", False
                    text = f"payer pod ended mid-leg: {text} [evidence {ev}]"
                elif not ev.get("known"):
                    # no listing answered: nothing is proven either way —
                    # unknown ⇒ OPERATOR (retro 2026-11-28 P7: unburned, the
                    # entry's operator-fault cap bounds the retries); the
                    # evidence rides the text for the owner
                    text = f"pod state unknown: {text} [evidence {ev}]"
            if rule_id and error_class not in (PayerPodInterference.error_class,
                                               "payer_pod_lost"):
                text = f"{text} [rule {rule_id}]"
            self._record_funded_failure(gen.hotkey, text, miner_fault=miner_fault,
                                        error_class=error_class, burn=burn)
            from .harvest_guard import handle_our_side_fault, keeps_pod, local_disk_error

            if handle_our_side_fault(self, gen, e, pod_id=str(getattr(pod, "instance_id", "") or ""), payer=True,
                                     trained=trained or _harvested_in_dispatch(self),
                                     released=bool(released)):
                # OUR disk failed with the run on the miner's pod: keep it for
                # the re-attach on their key (never an operator make-good).
                hold_pod = True
                raise
            if keeps_pod(e) or local_disk_error(e) is not None:
                raise                  # our side: never an operator make-good
            if not miner_fault and error_class not in (
                    "infra", PayerPodInterference.error_class, "payer_pod_lost"):
                # an operator make-good for an operator-class verdict: our
                # side's evidence (our storage, our NaN) or, retro 2026-11-28
                # P7, an exit no attribution row recognises (unknown ⇒ ours;
                # the make-good cap and operator-fault cap bound it). A payer
                # pod proven / seen ended on the payer's account is not.
                queue = self._funded_queue()
                if queue is not None:
                    queue.set_operator_billed(gen.hotkey, True)
            raise
        finally:
            self.__dict__["_leg_local_obj"].harvest_pod_payer = False
            if not keep and not released and not hold_pod:
                failing = None if succeeded else sys.exc_info()[1]
                if not succeeded:
                    # 2026-11-26: the pod's own evidence (worker logs, progress,
                    # nvidia-smi, dmesg) onto the box BEFORE the teardown —
                    # bounded, best effort, never blocks it
                    from .pod_postmortem import before_teardown

                    before_teardown(self, host, pod_name=str(
                        getattr(pod, "instance_id", "") or gen.hotkey[:12]),
                        reason=f"{role} leg {gen.hotkey[:12]}: {type(failing).__name__}: "
                               f"{str(failing)[:500]}" if failing is not None
                        else f"{role} leg {gen.hotkey[:12]}: aborted")
                verdict = self._funded_leg_failures.get(gen.hotkey)
                if verdict is not None and (verdict[1] or verdict[2] == "payer_side"):
                    # a genuine miner fault: waste of THEIR making (no make-good)
                    from .miner_spend_guard import MINER, spend_end

                    spend_end(self, gen.hotkey, str(getattr(pod, "instance_id", "") or ""),
                              outcome="waste", reason=str(verdict[0])[:120], kind=MINER)
                from .runner_operator_pods import (
                    may_hold_unharvested_run,
                    unharvested_finished_run,
                )

                # (a miner-fault verdict — tamper — is never kept on their bill)
                held = ("" if succeeded or (verdict is not None and verdict[1])
                        or not may_hold_unharvested_run(
                            failing, trained=trained or _harvested_in_dispatch(self))
                        else unharvested_finished_run(self, host))
                if held:
                    # 2026-11-27: never remove a pod holding a FINISHED run
                    # without a verified harvest (the requeued leg re-attaches
                    # to it by name; the funded sweep bounds the keep)
                    log.error("funded pod %s KEPT — it holds a finished, unharvested run "
                              "(%s); the requeued leg re-attaches and harvests it",
                              getattr(pod, "instance_id", "?"), held)
                else:
                    self._teardown_funded_pod(pod)

    def _keep_funded_pod_for_bench(self) -> bool:
        """Whether a funded leg's pod outlives its leg for the completion
        bench: ``[telemetry] funded_bench`` with Cascade on and a bench plan
        wired. Without it the challenger is never benched — the sweep runs
        where the checkpoint is."""
        return bool(
            getattr(self.cfg.telemetry, "funded_bench", True)
            and self.cfg.scoring.cascade_enabled
            and self.cascade_bench_plan is not None
        )

    def _teardown_kept_funded_pod(self, hotkey: str) -> None:
        """Tear down the pod kept for ``hotkey``'s bench. When nothing is kept
        in memory the payer's ACCOUNT is swept for this payer's funded pods
        instead: a leg re-attached after a restart and settled from its
        persisted checkpoint never passes the funded-leg path that registers
        the kept pod, and must not leave it running on the miner's bill."""
        with self._funded_bench_lock:
            pod = self._funded_bench_pods.pop(hotkey, None)
        if pod is not None:
            self._teardown_funded_pod(pod)
            return
        self._sweep_payer_account(hotkey, why="leg finished with no kept pod on record")

    def _sweep_payer_account(self, hotkey: str, *, why: str) -> list[str]:
        """Terminate every funded pod of THIS payer on their account (their
        vaulted key; names scoped by ``payer_pod_pattern``) and drop their
        ledger rows. Returns the pod names confirmed gone.

        Never while ANOTHER leg of this hotkey runs an own-key king leg
        (DEC-CA-0055 item 6): the sweep is name-scoped, not leg-scoped, and
        would kill that live king pod (2026-10-31 review)."""
        mine = 1 if getattr(self.__dict__.get("_leg_local_obj"), "funded_is_king", False) else 0
        if king_key_legs(self).get(hotkey, 0) > mine:
            log.warning("funded teardown: %s — payer %s has a king leg running on "
                        "this account; account sweep skipped (its pod is live)",
                        why, hotkey[:12])
            return []
        vault = self._payer_vault()
        if vault is None or not vault.has(hotkey):
            log.warning("funded teardown: %s — no vaulted key for payer %s, cannot sweep "
                        "their account; any pod there bills them until they stop it",
                        why, hotkey[:12])
            return []
        from ..provision.funded import lium_provider_for_key, reconcile_funded

        factory = self.__dict__.get("_funded_provider_factory") or lium_provider_for_key
        killed = reconcile_funded([], vault, netuid=self.cfg.subnet.netuid,
                                  provider_factory=factory, hotkeys=[hotkey])
        from .miner_spend_guard import spend_end

        for name in killed:
            release_executor_of(self, name)
            spend_end(self, hotkey, name, outcome="waste",       # the account sweep (S1)
                      reason="account sweep without a harvested result")
        with self._funded_ledger_lock:
            self._save_funded_ledger([x for x in self._load_funded_ledger()
                                      if x.payer_hotkey != hotkey])
        log.log(logging.WARNING if killed else logging.INFO,
                "funded teardown: %s — swept payer %s's account: %d pod(s) terminated%s",
                why, hotkey[:12], len(killed), f" ({', '.join(killed)})" if killed else "")
        return killed

    def _burn_hotkeys(self, challengers: list[ResolvedGenerator], block: int = -1) -> None:
        """Burn the challengers that got their shot: 1 hotkey = 1 submission
        per round. ``block`` places the burn in its round (the leg's start
        block at settlement, the admission block on a refusal); the hotkey is
        free again in the next round.

        Called when a leg SETTLES (its entry is in a published manifest) or
        its submission is refused for the miner's own fault — never for a leg
        lost to our infrastructure."""
        if not self.cfg.round.one_submission_per_hotkey or not challengers:
            return
        _add_seen_hotkeys(self._submissions_path(), [c.hotkey for c in challengers], block)


def _reattach_operator_leg(runner, exc, gen, seeds, *, role: str, bench: bool) -> bool:
    """A re-attach of a leg ALREADY on an operator-rented pod (2026-11-27: a
    finished, paid lane B 8xH200 run was refused after a restart — "the
    entry is routed to operator capacity" — and requeued with its checkpoint
    still on the pod). True = re-attach it: its ledgered operator pod is
    adopted by name (``_rent_operator_leg_host`` never rents fresh under
    :func:`~cascade.trainer.leg_reattach.reattach_only`) and the attach-only
    dispatcher harvests the FINISHED run on it (no run there = refused). A
    leg with no ledgered operator pod stays refused (a new rent)."""
    from .faults import _FundedOperatorRent
    from .money_guard import operator_leg_allocated

    if not isinstance(exc, _FundedOperatorRent):
        return False
    if role not in ("expert", "mkt_finetune") or bench:
        return False
    return operator_leg_allocated(runner, str(seeds.base_seed), gen.hotkey)


def _leg_allocated(runner, round_id: str, hotkey: str) -> bool:
    """A ledgered pod of THIS leg exists (payer or operator-rented): a
    restart / retry re-attaches to it — no pre-rent gate may strand it."""
    from ..provision.funded import funded_pod_name

    try:
        base = funded_pod_name(str(round_id), hotkey, runner.cfg.subnet.netuid)
        names = {base + "-0", runner._operator_leg_pod_prefix(str(round_id), hotkey) + "-0"}
        return any(p.instance_id in names for p in runner._load_funded_ledger())
    except Exception:  # noqa: BLE001 — unknown: assume allocated (never strand a live leg)
        return True


def _mkt_corpus(runner, role: str, finetune_recipe, corpus: dict) -> dict:
    """A MarketCast leg's bar-recording relay (``[marketcast] bar_relay``)
    as its ``corpus_files``; every other leg's corpus unchanged."""
    if role != "mkt_finetune" or not finetune_recipe or corpus:
        return corpus
    from .marketcast_runner import leg_mc, mkt_relay_corpus

    # W-CMP2: the leg's own competition table (a spec instance's pool)
    blk = None
    try:
        blk = int(runner.client.current_block()) if getattr(runner, "client", None) else None
    except Exception:  # noqa: BLE001 — the latest snapshot then
        blk = None
    return mkt_relay_corpus(runner.cfg, finetune_recipe, mc=leg_mc(runner), block=blk)


def _shards_leg(contract, corpus: dict) -> bool:
    """A DEC-CA-0053 shards leg (its corpus made off the pod) — never a
    MarketCast relay, whose pod may still run the miner's generator."""
    return getattr(contract, "corpus_mode", "") == "shards" and bool(corpus.get("corpus_files"))


def _pre_corpus_money_gates(runner, gen, gpu_choice=None, *, round_id: str = "") -> None:
    """Before a payer leg's corpus is generated: the would-rent verdict
    (:func:`~cascade.trainer.money_guard.would_rent_refusal`; the operator
    gates too when the entry is operator-billed) and the miner-key money
    gates (waste cap, the miner's own budget) — so a leg that cannot rent
    pays for no CPU VM. Raises :class:`_FundedLegSkip` (nothing rented,
    unburned) with the verdict recorded."""
    from .faults import _FundedLegSkip
    from .money_guard import would_rent_refusal

    if _leg_allocated(runner, round_id, gen.hotkey):
        return                       # a re-attach: the rent path adopts, never re-gates
    q = runner._funded_queue()
    e = q.get(gen.hotkey) if q is not None else None
    billed = bool(e is not None and getattr(e, "operator_billed", False))
    # The operator gates apply only where the rent path would RENT on the
    # operator's account: an operator-billed entry with no lane on file and
    # an allowed operator rent (without operator capacity the rent path
    # retries it on the payer's key, as before).
    operator = False
    if billed:
        try:
            operator = ((not runner._operator_fallback_lanes())
                        and runner._operator_rent_allowed(gen.hotkey))
        except Exception:  # noqa: BLE001 — unknown: the rent path decides
            operator = False
    why, cls = would_rent_refusal(
        runner, gen, operator=operator,
        gpu_choice=gpu_choice if gpu_choice is not None else getattr(e, "gpu_choice", None))
    if why:
        log.warning("funded leg %s: %s — no corpus generated", gen.hotkey[:12], why)
        runner._record_funded_failure(gen.hotkey, why, miner_fault=False, error_class=cls,
                                      burn=False)
        raise _FundedLegSkip(gen.hotkey)
    if not billed and e is not None:
        from .miner_spend_guard import budget_check, waste_cap_check

        waste_cap_check(runner, gen)                     # pauses at the cap (no rent)
        budget_check(runner, gen, gpu_choice if gpu_choice is not None
                     else getattr(e, "gpu_choice", None))


def _with_leg_watchdog(runner, disp, gen, pod, contract, host=None):
    """``disp`` with the leg's progress watchdog (and periodic teardown-key
    check) attached — a detached :class:`RemoteDispatcher` only; any other
    dispatcher (attached form, test doubles) is returned unchanged. ``host``
    (the leg's RemoteHost) names the pod's IP in the verdict."""
    from dataclasses import replace

    from .cost_guards import check_payer_key, leg_watchdog
    from .remote import RemoteDispatcher

    if not isinstance(disp, RemoteDispatcher) or not disp.detached:
        return disp
    payer = str(getattr(pod, "payer_hotkey", "") or "")

    def key_check():
        check_payer_key(runner, hotkey=gen.hotkey, pod_name=str(pod.instance_id), pod=pod)
        from .miner_spend_guard import spend_touch

        spend_touch(runner, gen.hotkey, str(pod.instance_id))    # seen alive (review S1)

    watch = leg_watchdog(runner, gen=gen, pod=pod, contract=contract,
                         key_check=key_check if payer else None,
                         host=str(getattr(host, "host", "") or ""))
    out = disp if watch is None else replace(disp, on_progress=watch)
    extend = int(getattr(runner.cfg.round, "unreachable_alive_extend_seconds", 0) or 0)
    if payer and extend > 0:
        out = replace(out, pod_alive=lambda: payer_pod_alive(runner, pod),
                      unreachable_alive_extend_seconds=extend)
    return out


def payer_pod_alive(runner, pod) -> bool | None:
    """The PROVIDER's view of a payer pod: True listed and not terminal, False
    not listed (or terminal), None unknown (no key / no listing seam). Never
    raises — the caller treats an error as unknown."""
    try:
        vault = runner._payer_vault()
        if vault is None:
            return None
        from ..funding.providers import pod_credential
        from ..provision.funded import provider_for_key

        cred = pod_credential(vault, pod)
        if cred is None:
            return None
        adapter = provider_for_key(cred.provider, cred.api_key)
        ident = getattr(adapter, "pod_identity", None)
        if ident is None:
            return None
        seen = ident(str(pod.instance_id))
        if seen is None:
            return False
        status = str(seen.get("status") or "").upper()
        return status not in {"TERMINATED", "STOPPED", "FAILED", "DELETED", "ERROR"}
    except Exception as e:  # noqa: BLE001
        log.warning("funded leg: provider liveness of %s unknown (%s)",
                    getattr(pod, "instance_id", "?"), e)
        return None


def _spend_result(runner, hotkey: str, pod) -> None:
    from .miner_spend_guard import RESULT, spend_end

    spend_end(runner, hotkey, str(getattr(pod, "instance_id", "") or ""), outcome=RESULT,
              reason="harvested and verified")


def _harvested_in_dispatch(runner) -> bool:
    """A harvest ran inside this thread's dispatch (the isolated-host hook):
    the run had finished training (harvest_guard marks it)."""
    return bool(getattr(runner.__dict__.get("_leg_local_obj"), "leg_trained", False))


def _dispatch_watched(disp, host, *, payer_pod: bool = False, **kw):
    """``disp.dispatch`` with a watchdog abort turned into an operator fault:
    the miner's pod and generator were fine, OUR wall estimate (or the
    host) was not. The host is quarantined for a day: a host that cannot hold
    the leg's rate — or never reached step 1 — is a hardware/fabric fault, and
    re-renting it (2026-11-01: 93.120.231.186, 0.2 steps/s on two legs in a
    row) only repeats the loss."""
    from .cost_guards import FIRST_STEP_ABORT
    from .host_preflight import quarantine_host_ip
    from .remote import LegAborted

    try:
        return disp.dispatch(host, **kw)
    except LegAborted as e:
        if payer_pod:
            # Money safety II: on a MINER's pod, ask first whether something
            # other than our worker holds the GPUs (their own GPU hog). Then
            # the slowness is theirs: unburned, never operator-billed, the
            # host never quarantined.
            from .remote import probe_foreign_gpu_procs

            foreign, err = probe_foreign_gpu_procs(host)
            if foreign:
                raise PayerPodInterference(
                    f"{str(e)[:200]} — foreign GPU process(es) on the payer's pod: "
                    + "; ".join(foreign[:3])) from e
            if err:
                log.warning("leg %s: GPU process probe inconclusive (%s)",
                            str(kw.get("hotkey", ""))[:12], err)
        # Never a burn: OUR watchdog aborted it (an operator-side fault). A
        # hang before step 1 on a leg whose corpus was made OFF the pod (the
        # CPU tier) can only be the host — NCCL init, the driver — and its
        # IP is quarantined. With on-pod generation the time before step 1
        # includes the miner's generator, so it is not proof of a bad host:
        # still unburned, the host is not blamed (money safety II).
        first_step = FIRST_STEP_ABORT in str(e)
        off_pod = bool(kw.get("corpus_files")) and kw.get("role") != "mkt_finetune"
        if not first_step or off_pod:
            quarantine_host_ip(str(getattr(host, "host", "") or ""), str(e)[-300:])
        else:
            log.warning("leg %s: first-step deadline with on-pod generation — not proof of a "
                        "bad host; requeued unburned, host not quarantined",
                        str(kw.get("hotkey", ""))[:12])
        cls = HostHangFault if first_step and off_pod else _OperatorFault
        raise cls(str(e)) from e


class PayerPodInterference(Exception):
    """The MINER's own pod did it (money safety II): a readable foreign
    process on its GPUs during a watchdog abort, or their balance ran out.
    NON-terminal (review H1): requeued unburned on the miner's key with the
    reason shown (they top up / fix it) — never failed, never
    operator-billed, no host quarantine, no operator make-good."""

    error_class = "payer_side"


ABSENT_RECHECK_SECONDS = 15.0


def payer_loss_evidence(runner, pod, *, recheck_sleep=None) -> dict:
    """What the PAYER's own account says about a lost pod: the pod's status
    on their listing and their balance (both best-effort; unknown fields are
    omitted). ``miner`` is True when the evidence proves a payer-side cause:
    a balance at or below zero, or a pod the payer's account lists as
    stopped / cancelled / terminated."""
    ev: dict = {}
    try:
        vault = runner._payer_vault()
        provider = runner._payer_pod_provider(vault, pod) if vault is not None else None
        pod_fn = getattr(provider, "_pod", None)
        if callable(pod_fn):
            row = pod_fn(pod.instance_id)
            if row is None:
                # one listing miss is not a verdict (a Lium hiccup lists
                # nothing): ask again before calling the pod gone
                (recheck_sleep or time.sleep)(ABSENT_RECHECK_SECONDS)
                row = pod_fn(pod.instance_id)
            ev["pod_status"] = "absent" if row is None else str(row.get("status") or "?")
            ev["known"] = True
        key = vault.get(pod.payer_hotkey) if vault is not None else None
        if key:
            reader = getattr(runner, "_payer_balance_reader", None)
            if reader is None:
                from .operator_health import lium_balance

                def reader(k):
                    return lium_balance(api_key=k)
            bal = reader(key)
            if bal is not None:
                ev["payer_balance_usd"] = round(float(bal), 2)
    except Exception as e:  # noqa: BLE001 — unknown: no miner verdict from it
        ev["error"] = f"{type(e).__name__}: {str(e)[:120]}"
    status = str(ev.get("pod_status", "")).upper()
    # Only a payer balance at or below zero PROVES a payer-side cause (review
    # H1b): a stopped / terminated / deleted status also covers platform
    # terminations, host failures and our own provider TTL — recorded as
    # evidence (``ended``), never read as the miner's doing.
    ev["miner"] = bool("payer_balance_usd" in ev and ev["payer_balance_usd"] <= 0)
    ev["known"] = bool(ev.get("known"))     # the payer listing actually answered
    ev["ended"] = ev["known"] and any(t in status for t in (
        "STOPPED", "STOPPING", "CANCEL", "TERMINAT", "DELETED", "ABSENT"))
    return ev


class HostHangFault(_OperatorFault):
    """The worker never reached step 1 on a pre-generated corpus: the HOST
    hung (NCCL init / a collective / the driver) — an operator-side,
    unburned fault; the host is quarantined."""


def _record_generation_failure(runner, gen, e: BaseException) -> None:
    """The queue verdict for a leg whose corpus could not be made on the CPU
    tier. A generator fault (rc 3: :class:`GenerationFault`, ``CorpusError``)
    is the miner's, classed like the worker's own rc 3; everything else —
    no CPU capacity, a VM that never booted, a transfer — is the operator-run
    tier's, requeued without burning an attempt.

    A :class:`~cascade.trainer.faults._FundedLegSkip` raised INSIDE the
    corpus stage (the coldkey compute slot, a money gate) already settled
    its own queue verdict; recording it again here would overwrite that
    verdict with a bare "generation (operator tier): <hotkey>" classed
    transient (observed 2026-11-07)."""
    from .faults import _FundedLegSkip

    if isinstance(e, _FundedLegSkip):
        return
    rc = getattr(e, "returncode", None)
    if rc is None and type(e).__name__ == "CorpusError":
        rc = 3
    if rc != 3:
        # no CPU capacity / a VM that never booted: transient (review F4);
        # OUR disk failing the corpus write still halts every rent (R5)
        from ..funding.queue import OPERATOR_TRANSIENT_CLASS
        from .box_health import note_disk_error

        note_disk_error(getattr(runner, "work_root", None), e, f"corpus of {gen.hotkey[:12]}")

        runner._record_funded_failure(gen.hotkey, f"generation (operator tier): {e}",
                                      miner_fault=False, error_class=OPERATOR_TRANSIENT_CLASS,
                                      burn=False)
        return
    q = runner._funded_queue()
    prior = q.get(gen.hotkey) if q is not None else None
    miner_fault, error_class, burn = classify_funded_worker_failure(
        rc, str(e), stalled_before=bool(prior is not None
                                        and prior.last_error_class == STALL_CLASS))
    runner._record_funded_failure(gen.hotkey, f"generation: {e}",
                                  miner_fault=miner_fault, error_class=error_class,
                                  burn=burn)


def _reupload_pending(runner, gen, seeds, contract, suffix: str, warm_start_ref):
    """The entry of this leg's earlier, verified harvest whose upload failed
    (see :func:`cascade.trainer.loop.upload_harvested_checkpoint`), re-uploaded
    now; ``None`` when there is none for exactly this leg. A failing re-upload
    records an operator fault (no burn) and raises."""
    rec = read_pending_upload(runner.work_root, seeds.base_seed, gen.hotkey,
                              gen_ref=gen.ref, size=contract.arch_preset, suffix=suffix,
                              role="challenger", warm_start_ref=warm_start_ref or "")
    if rec is None:
        return None
    if (rec.get("gen_ref") != gen.ref or rec.get("size") != contract.arch_preset
            or rec.get("suffix") != suffix or rec.get("role") != "challenger"
            or rec.get("warm_start_ref") != (warm_start_ref or "")):
        return None
    from ..shared.manifest import contract_digest
    from .loop import upload_harvested_checkpoint

    recorded = rec.get("contract_digest")
    if (recorded and recorded != contract_digest(contract)
            or not recorded and getattr(contract, "base_arch", "") == "cascade_pyramid"):
        return None
    loc = runner.__dict__.get("_leg_local_obj")
    lane_b = getattr(loc, "lane_b_dispatch", None)
    if lane_b is not None:
        # A lane B expert leg: the checkpoint is bound to the rows it TRAINED
        # (and the contract block they were planned under); the leg is
        # recorded with those, never this tick's selection. A record without
        # them cannot be attributed: no reuse (a human adds them, or retrain).
        from .runner_common import LANE_B_DISPATCH_KEYS

        missing = [k for k in LANE_B_DISPATCH_KEYS if k not in rec]
        if missing:
            log.error("lane B leg %s: pending harvest record lacks %s — the trained "
                      "selection is unknown, not re-uploaded", gen.hotkey[:12],
                      ",".join(missing))
            return None
        if rec.get("contract_block") != lane_b.get("contract_block"):
            # the contract digest above binds what it trained; the leg keeps
            # the block (and rows) it was planned at, not this dispatch's
            log.info("lane B leg %s: pending harvest trained at contract block %s (this "
                     "dispatch: %s) — recorded with its own", gen.hotkey[:12],
                     rec.get("contract_block"), lane_b.get("contract_block"))
    log.warning("funded leg %s: re-uploading the checkpoint an earlier attempt of this "
                "leg harvested and verified (its upload failed) — no retrain",
                gen.hotkey[:12])
    try:
        entry = upload_harvested_checkpoint(runner, rec, base_seed=seeds.base_seed)
        if lane_b is not None:
            loc.lane_b_reused = {k: rec[k] for k in LANE_B_DISPATCH_KEYS}
        return entry
    except _OperatorFault as e:
        runner._record_funded_failure(gen.hotkey, f"operator-side fault: {e}",
                                      miner_fault=False, error_class=OPERATOR_FAULT_CLASS,
                                      burn=False)
        raise
    except _FundedTamper as e:
        # r2 transport: the finite/code check runs at the push, so a retried
        # push can still reach the verdict the ssh harvest reaches up front.
        runner._record_funded_failure(gen.hotkey, f"checkpoint: {e}", miner_fault=True,
                                      error_class="tamper", burn=False)
        raise
    except _FundedDiverged as e:
        runner._record_funded_failure(gen.hotkey, f"{DIVERGED_MARKER}: {e}",
                                      miner_fault=True, error_class="generator", burn=False)
        raise


def _funded_pod_benched_here(runner, bench: bool) -> bool:
    """Whether THIS leg's pod may still be needed after its harvest: the
    trainer benches the checkpoint on it (payer-pod bench armed, the leg
    benchable, the era not validator-benched — DEC-CA-0063). Otherwise the
    pod is released once the harvested copy is verified. A king own-key
    leg's pod is torn down the moment its leg returns either way. No bench
    source on this thread (a caller that does not set it) keeps today's rule."""
    if not (bench and runner._keep_funded_pod_for_bench()):
        return False
    local = runner.__dict__.get("_leg_local_obj")
    if getattr(local, "funded_is_king", False):
        return False
    return not bool(getattr(local, "validator_bench", False))


def bill_operator_after_fault(runner, hotkey: str, exc: BaseException) -> bool:
    """After an operator-side fault the leg's retry is operator-billed —
    EXCEPT a DEC-CA-0067 image refusal (``LegImageMismatch``: the pod runs
    another image than the leg's era pins, or the after release is not
    qualified): the billing is left as it was (owner rule: only make-goods
    train on the operator account; a payer-billed leg stays payer-billed, a
    make-good stays one). Returns whether it flipped the billing."""
    from .leg_pins import LegImageMismatch

    if isinstance(exc, LegImageMismatch):
        return False
    queue = runner._funded_queue()
    if queue is None:
        return False
    queue.set_operator_billed(hotkey, True)
    return True


def _confirm_image_refusal(runner, host, text: str):
    """The LegImageMismatch for a worker's FINAL image refusal, with
    ``code_evidence`` only when the trainer's own fresh fingerprint probe of
    the pod shows another release than the leg's pin."""
    from .leg_pins import (
        LegImageMismatch,
        LegImageUnverified,
        host_code_fingerprint,
        leg_round,
    )
    from .remote import RemoteDispatchError

    want = str(leg_round(runner).worker_code_fingerprint or "").lower()
    evidence = False
    if want and host is not None:
        try:
            evidence = host_code_fingerprint(host, fresh=True) != want
        except (RemoteDispatchError, LegImageUnverified):
            evidence = False
    return LegImageMismatch(
        f"worker refused FINAL (image){' — pod code is another release' if evidence else ''}: "
        f"{str(text)[-200:]}", code_evidence=evidence)


def _wrong_image_pod(runner, key: str, host, pod, exc: BaseException) -> None:
    """Owner rule: a pod the leg cannot use for its image counts against the
    leg's retry cap; its host and executor are marked bad ONLY on measured
    code evidence (never our injected env / config, never an unverified
    probe, never an unqualified after release — our own config)."""
    from .leg_pins import (
        ImageAfterUnqualified,
        ImageRetryCapped,
        LegImageMismatch,
        LegImageUnverified,
        mark_wrong_image_host,
        note_image_refusal,
    )

    if (not isinstance(exc, LegImageMismatch)
            or isinstance(exc, (ImageAfterUnqualified, LegImageUnverified, ImageRetryCapped))):
        return
    if getattr(exc, "code_evidence", False):
        try:
            mark_wrong_image_host(runner, host, pod, str(exc))
        except Exception as e:  # noqa: BLE001 — never mask the refusal
            log.warning("wrong-image pod bookkeeping failed: %s", e)
    note_image_refusal(runner, key)

