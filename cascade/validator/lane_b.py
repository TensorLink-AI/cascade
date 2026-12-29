"""Lane-B (DEC-CA-0050) domain-expert judging and folding for the validator."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from pathlib import Path

from ..shared.manifest import (
    TrainedEntry,
    TrainingManifest,
    load_manifest,
    verify_signature,
)
from ..shared.receipt import WindowScoreRecord

log = logging.getLogger("cascade.validator")


class LaneBTransient(Exception):
    """Lane-B evidence (an expert manifest, a lane-A manifest of the chain, a
    checkpoint) could not be READ or scored — a transient: the settlement is
    retried next poll (no latch, no receipt) within the read grace."""


def lane_b_anchor_pointer(manifest) -> str | None:
    """WB26 / DEC-CA-0071 §3 guard 5: the anchor king of a settlement — the
    era's lane-A promotion member from the SIGNED training manifest
    (``warm_start_base`` when the init carries lane-B merges, else
    ``warm_start_ckpt``). A lane-B merge never moves it; a warm-start
    promotion does. None for a random-init era (no anchor: suite targets
    cannot win)."""
    base = (str(getattr(manifest, "warm_start_base", "") or "")
            if getattr(manifest, "warm_start_merges", ()) else "")
    return base or str(getattr(manifest, "warm_start_ckpt", "") or "") or None


@dataclass
class _LaneBRound:
    """One settlement's lane-B material, judged and ready to fold."""

    round_id: str
    block: int
    rows: list            # the receipt's lane-B verdict rows
    judgements: list      # ExpertJudgement list ([] = nothing to record)
    apply: bool = True    # False = left unapplied (catch-up re-judges it later)
    acceptances: list = field(default_factory=list)


class LaneBMixin:
    """Lane-B state, judging, catch-up and the combined weight vector."""

    # ── lane B (DEC-CA-0050) ──────────────────────────────────────────────────

    def _window_records(self, scores, manifest: TrainingManifest
                        ) -> tuple[WindowScoreRecord, ...]:
        """The receipt's signed per-window records. The pool ``domain`` label
        is stamped ONLY while lane B is active at this settlement's block —
        before that every receipt is byte-identical to the pre-v2 validator
        (the deployed pool is domain-labeled, so an unconditional stamp would
        change every receipt the day v2 ships)."""
        keep = self.cfg.lane_b.active(self._epoch_start_block(manifest))
        return tuple(WindowScoreRecord.from_score(s, keep_domain=keep) for s in scores)

    def _lane_b_state_path(self) -> Path:
        return Path(str(self.cfg.validator.state_db_path) + ".lane_b.json")

    def _lane_b(self):
        """The lane-B state, loaded once. An absent file is a fresh state; a
        TORN one is never trusted as empty — it is discarded loudly and the
        next settlement (or startup) rebuilds it by catch-up (``last_round``
        is None, so the walk replays the recent chain)."""
        from ..shared.lane_b import LaneBState

        st = self._lane_b_state
        if st is None:
            p = self._lane_b_state_path()
            if not p.is_file():
                st = LaneBState()
            else:
                try:
                    st = LaneBState.from_json(p.read_text(encoding="utf-8"))
                except Exception as e:  # noqa: BLE001
                    log.error("lane B: state %s is unreadable (%s) — discarded; rebuilding "
                              "from the last %d settlements by catch-up", p, e,
                              self.cfg.lane_b.replay_settlements)
                    st = LaneBState()
            self._lane_b_state = st
        return st

    def _laneb_lock(self):
        """The lane B state lock shared with the Track A dispatcher's thread
        (cascade.laneb_arch.dispatch): every serialisation and fold of the
        state holds it, so a running judge job's ledger merge never races
        them."""
        import threading

        return self.__dict__.setdefault("_laneb_arch_lock", threading.RLock())

    def _persist_lane_b(self) -> None:
        from ..shared.lane_b import save_state_atomic

        with self._laneb_lock():
            try:
                save_state_atomic(self._lane_b(), self._lane_b_state_path())
            except Exception as e:  # noqa: BLE001
                log.warning("failed to persist lane B state: %s", e)
                raise

    def _lane_b_snapshot(self) -> str | None:
        with self._laneb_lock():
            return self._lane_b().to_json() if self.cfg.lane_b.from_block else None

    def _lane_b_restore(self, text: str | None) -> None:
        if text is not None:
            from ..shared.lane_b import LaneBState

            with self._laneb_lock():
                self._lane_b_state = LaneBState.from_json(text)

    def _lane_b_vector(self, client: object, reward_uids: list[int], n_uids: int,
                       block: int) -> tuple[tuple[float, ...], dict]:
        """``(vector, payout record)`` — the record is what the receipt's
        ``lane_b_pay`` carries so the audit rebuilds the vector exactly."""
        from ..shared.lane_b import combined_weights, lane_b_payouts

        st = self._lane_b()
        uid_of = {}
        for w in st.wins.values():
            uid = client.uid_for_hotkey(w.hotkey)  # type: ignore[attr-defined]
            if uid is not None:
                uid_of[w.hotkey] = int(uid)
        eb = self._lane_b_era_blocks(block)
        vec = tuple(combined_weights(
            reward_uids, n_uids, king_decay=self.cfg.scoring.king_decay,
            burn_uid=self.cfg.scoring.burn_uid, state=st, block=block,
            era_blocks=eb, cfg=self.cfg.lane_b, uid_of=uid_of))
        pay = {"block": int(block), "era_blocks": int(eb),
               "wins": lane_b_payouts(st, block=block, era_blocks=eb, cfg=self.cfg.lane_b,
                                      n_uids=n_uids, uid_of=uid_of,
                                      round_cfg=self.cfg.round)}
        lc = getattr(self.cfg, "lane_c", None)
        if lc is not None and lc.active(block):
            # Record B's actual allocation under C's configured funding
            # source (absent before lane C: bytes unchanged).
            from ..shared.lane_c import lane_c_shares

            pay["share"] = lane_c_shares(self.cfg.lane_b, lc, block)[0]
            from ..shared.lane_b import lane_b_slots

            pay["slots"] = len(lane_b_slots(self.cfg.lane_b))
        return vec, pay

    def _lane_b_receipt_kw(self, rows: list[dict] | None) -> dict:
        """The receipt's lane-B fields for the vector just set: whenever the
        lane-B vector was set the receipt carries rows (``[]`` when nothing
        was judged) AND the payout record, so the audit never falls back to
        strict lane-A equality on a lane-B vector (the resync path did)."""
        pay = self._last_lane_b_pay
        if rows is None and pay is not None:
            rows = []
        return {"lane_b": rows, "lane_b_pay": pay}

    def _lane_b_epoch_blocks(self, block: int) -> int:
        """Settlement grid in force at ``block`` (flooring a block to the
        settlement boundary the lane-B vector is paid at)."""
        from ..shared.config import effective_epoch_blocks

        return int(effective_epoch_blocks(self.cfg.round, block))

    def _lane_b_era_blocks(self, block: int) -> int:
        """Era length in force at ``block`` — the lane-B payout clock counts
        ERAS (the grid in force × ``era_settlements``)."""
        from ..shared.era import era_length_blocks

        return int(era_length_blocks(self.cfg.round, block))

    # Lane-B state is a deterministic FOLD over the chained settlements'
    # bound expert manifests (oldest first), whichever path each arrives by:
    # the direct path (every settlement that passed the lane-A gate, scored or
    # resync), the catch-up walk (rounds this validator missed: downtime, a
    # lost/torn state file, a gate-rejected round), or an on-demand judge
    # when a merged era init names a merge not yet folded. Each is judged at
    # ITS OWN block / windows / king pointer, so every validator converges on
    # the same state whatever it saw live.

    def _lane_b_read(self, key: str) -> str:
        store = self._lane_b_store
        if store is None:
            raise LaneBTransient("no manifest store wired for lane B")
        try:
            return store.get_text(key)
        except Exception as e:  # noqa: BLE001 — any read failure is a transient
            raise LaneBTransient(f"{key} unreadable: {type(e).__name__}: {e}") from e

    def _lane_b_load_settlement(self, round_id: str) -> TrainingManifest:
        from ..shared.hippius import manifest_round_key

        return load_manifest(self._lane_b_read(manifest_round_key(round_id)))

    def _lane_b_judge_round(self, manifest: TrainingManifest) -> _LaneBRound:
        from .merge_acceptance import acceptance_block

        result = self._lane_b_judge_experts(manifest)
        if (manifest.warm_start_merges and manifest.era is not None
                and self.cfg.lane_b.acceptance_at_era(acceptance_block(self.cfg, manifest, self))):
            from ..shared.hippius import StorageError
            from .merge_acceptance import verify_acceptance

            try:
                reason = self._verify_merged_init(manifest, strict=True)
                if reason:
                    result.rows.append({"error": reason})
                else:
                    result.acceptances = verify_acceptance(self, manifest)
            except StorageError as e:
                raise LaneBTransient(str(e)) from e
        return result

    def _lane_b_merge_ops(self, fetch_dir):
        """Where lane B's weight-level checks run (the judge's stage
        ``merge``, the merged-init and acceptance rebuilds): here, the
        in-process :class:`~cascade.validator.expert_lane.LocalLaneBMergeOps`
        over ``fetch_dir`` — the bare-mixin path of unit / acceptance
        stand-ins. The production :class:`~cascade.validator.loop.
        ValidatorRunner` overrides this: its checks run on its eval host and
        fail closed (transient, never a verdict) when none is configured."""
        from .expert_lane import LocalLaneBMergeOps

        return LocalLaneBMergeOps(fetch_dir)

    def _lane_b_judge_experts(self, manifest: TrainingManifest) -> _LaneBRound:
        """Fetch + verify ``manifest``'s bound expert manifest and judge it.
        Deterministic given the bytes; any READ / scoring failure raises
        :class:`LaneBTransient` (the caller retries — never a verdict)."""
        from ..shared.expert_manifest import (
            expert_manifest_key,
            load_expert_manifest,
            verify_expert_manifest,
        )
        from .expert_lane import judge_manifest

        rid, block = str(manifest.round_id), self._epoch_start_block(manifest)
        sha = str(getattr(manifest, "expert_manifest_sha256", "") or "")
        from ..laneb_arch import SLOT as ARCH_SLOT

        if tuple(self.cfg.lane_b.domains) == (ARCH_SLOT,):
            # lane B v2 (Track A): the one slot is judged by cascade.laneb_arch
            # only; a lane B v1 expert leg is never judged against it
            return _LaneBRound(rid, block, [], [])
        if not sha:
            # no expert manifest named ⇒ no lane-B legs this round (for every node)
            return _LaneBRound(rid, block, [], [])
        text = self._lane_b_read(expert_manifest_key(rid))
        try:
            em = load_expert_manifest(text)
        except Exception as e:  # noqa: BLE001 — the named bytes are malformed: a verdict
            return _LaneBRound(rid, block, [{"error": f"expert_manifest_malformed: {e}"}], [])
        if em.digest() != sha or str(em.round_id) != rid:
            log.warning("lane B: expert manifest for %s does not match the signed binding "
                        "(sha %s… vs %s…); lane-B part rejected, lane A proceeds",
                        rid, em.digest()[:12], sha[:12])
            return _LaneBRound(rid, block, [{"error": "expert_manifest_sha_mismatch"}], [])
        if self.verify_signatures and not verify_expert_manifest(
                em, self.cfg.manifest.trainer_hotkey):
            log.warning("lane B: expert manifest for %s fails signature; ignored", rid)
            return _LaneBRound(rid, block, [{"error": "bad_signature"}], [])
        kings = [e for e in manifest.entries if e.role == "king"]
        if not kings:
            return _LaneBRound(rid, block, [{"error": "no_king"}], [])
        king = kings[0]
        if self._lane_b_window_source is None:
            raise LaneBTransient("no window source wired for lane B")
        base_seed = int(manifest.round_id)
        windows = self._verdict_windows(self._lane_b_window_source, base_seed, block=block)

        def _as_entry(pointer: str) -> TrainedEntry:
            return replace(king, role="challenger", trained_pointer=pointer)

        from .expert_lane import judgements_record

        training = self._training_for(manifest)
        sentinel_kw = self._lane_b_sentinel_kw(manifest)
        fetch_dir = lambda p: self._fetch_checkpoint_dir(_as_entry(p))  # noqa: E731
        try:
            # stage ``merge`` runs where _lane_b_merge_ops says (the validator:
            # its eval host — this process never loads a checkpoint's weights)
            merge_check = self._lane_b_merge_ops(fetch_dir).merge_check
            # [lane_b] pad_mask_from_block: the lane B rule at this boundary
            # (the trainer's self-judge reads it at the same block)
            from .evaluation import lane_b_pad_kw

            pad_kw = lane_b_pad_kw(self.cfg, block)
            king_scores = self._evaluate(king, windows, training, block=block, **pad_kw)
            js = judge_manifest(
                em, king_pointer=king.trained_pointer, king_scores=king_scores,
                evaluate=lambda p: self._evaluate(_as_entry(p), windows, training,
                                                  block=block, **pad_kw),
                fetch_dir=fetch_dir, merge_check=merge_check,
                cfg=self.cfg.lane_b, seed=str(base_seed),
                # DEC-CA-0050 merge guards: refuse a non-finite expert delta
                strict=self.cfg.lane_b.merge_guard_at_settlement(block),
                # WB23 (TB27): the contract a lane B leg derives from, for the
                # consensus check of a recorded leg length
                contract=self._lane_b_leg_base_contract(block),
                **sentinel_kw,
                # WB26 (DEC-CA-0071 §3 guard 5): the anchor king, scored only
                # if an entry declares a suite target. Not block-gated (owner
                # 2026-11-24: lane B is not rolled out; this is the rule).
                anchor_pointer=lane_b_anchor_pointer(manifest),
            )
        except Exception as e:  # noqa: BLE001 — fetch/eval failure: retried, never a verdict
            raise LaneBTransient(f"judging {rid} failed: {type(e).__name__}: {e}") from e
        return _LaneBRound(rid, block, judgements_record(js), js)

    def _lane_b_leg_base_contract(self, block: int):
        """WB23: the throne contract at the settlement's contract block — what
        the trainer derives a lane B leg from (``throne_contracts_at``)."""
        from ..shared.era import settlement_contract_block

        throne = getattr(self.cfg, "throne_contracts_at", None)
        if throne is None:   # a config without a throne schedule (unit stubs)
            return None
        return throne(settlement_contract_block(self.cfg.round, int(block)))[0]

    def _lane_b_sentinel_kw(self, manifest: TrainingManifest) -> dict:
        """W-S2 (LANE_D_PLAN §16 rule 2, D35): ``{"sentinel": suite}`` for a
        settlement whose era holds a §16 sentinel out of lane B's public
        guards, ``{}`` unarmed (no chain read; the judge call is then
        byte-identical to the unarmed one).

        The suite is the settlement's OWN era draw: the recorded W-S1 draw
        (``_sentinel_for``) when this runner holds it for ``manifest``, else
        (a catch-up / on-demand settlement, or the current one judged before
        its lane-A draw) W-S1's ``sentinel_for_era`` over that era's start
        block hash, read through ``_lane_b_chain``. An unreadable or malformed
        hash raises :class:`LaneBTransient` — the settlement retries, it is
        never judged with a guessed sentinel."""
        from ..shared.sentinel import (
            sentinel_armed,
            sentinel_for_era,
            sentinel_from_block,
            settlement_era_start,
        )

        if sentinel_from_block(self.cfg) <= 0:
            return {}
        rec = self._sentinel_for(str(manifest.round_id))
        if rec is not None:
            return {"sentinel": str(rec["suite"])}
        era_start = settlement_era_start(self.cfg, self._epoch_start_block(manifest))
        if not sentinel_armed(self.cfg, era_start):
            return {}
        chain = getattr(self, "_lane_b_chain", None)
        if chain is None:
            raise LaneBTransient(f"sentinel of era {era_start} unreadable: no chain client "
                                 "wired for lane B")
        try:
            suite = sentinel_for_era(str(chain.block_hash(era_start)),
                                     self.cfg.v2.sentinel_suites)
        except Exception as e:  # noqa: BLE001 — any read failure is a transient
            raise LaneBTransient(f"sentinel of era {era_start} unreadable: "
                                 f"{type(e).__name__}: {e}") from e
        return {"sentinel": suite}

    def _lane_b_walk_back(self, head: str | None) -> list[_LaneBRound]:
        """Judge the chained settlements this validator has NOT folded, from
        ``head`` back to its last folded one (bounded by ``[lane_b]
        replay_settlements``; stops before lane B's activation), OLDEST
        FIRST. A manifest whose signature does not verify is skipped (it was
        never a settlement)."""
        st = self._lane_b()
        found: list[TrainingManifest] = []
        rid, n = str(head or ""), 0
        seen: set[str] = set()
        complete_ledger = False
        while rid and (complete_ledger or n < int(self.cfg.lane_b.replay_settlements)):
            if n >= 10000:
                raise LaneBTransient("merge-acceptance rebuild exceeds 10000 settlements; restore an authenticated state snapshot")
            if rid == st.last_round:
                break
            if rid in seen:
                if complete_ledger:
                    raise LaneBTransient("cycle in the merge-acceptance settlement ledger")
                break
            seen.add(rid)
            m = self._lane_b_load_settlement(rid)
            with self._settlement_cfg(self._epoch_start_block(m)):
                if not self.cfg.lane_b.active(self._epoch_start_block(m)):
                    break
                if self.cfg.lane_b.acceptance_at_settlement(self._epoch_start_block(m)):
                    # Accepted deltas remain in the model after payout expiry.
                    # Their merge-once identities must survive a fresh rebuild.
                    complete_ledger = True
                signed = not self.verify_signatures or verify_signature(
                    m, self.cfg.manifest.trainer_hotkey)
            if signed and rid not in st.applied:
                found.append(m)
            rid, n = str(m.prev_round_id or ""), n + 1
        if found:
            log.warning("lane B: catching up %d unfolded settlement(s) (%s … %s)", len(found),
                        found[-1].round_id, found[0].round_id)
        rounds = []
        for m in reversed(found):
            with self._settlement_cfg(self._epoch_start_block(m)):
                result = self._lane_b_judge_round(m)
                if complete_ledger:
                    # Each later init must see earlier acceptance identities,
                    # including when rebuilding a validator from no state.
                    self._lane_b_commit([result], arch=False)
                else:
                    rounds.append(result)
        return rounds

    def _lane_b_prepare(self, manifest: TrainingManifest) -> list[_LaneBRound] | None:
        """Everything lane B needs for this settlement, READ and JUDGED before
        lane A mutates anything: the catch-up rounds (when the chain position
        is not this settlement's predecessor) then this round. ``None`` when
        lane B is not active at its block. Raises :class:`LaneBTransient`."""
        block = self._epoch_start_block(manifest)
        if not self.cfg.lane_b.active(block):
            return None
        st = self._lane_b()
        rounds: list[_LaneBRound] = []
        prev = str(manifest.prev_round_id or "")
        if prev and st.last_round != prev:
            rounds += self._lane_b_walk_back(prev)
        rounds.append(self._lane_b_judge_round(manifest))
        return rounds

    def _lane_b_commit(self, rounds: list[_LaneBRound] | None, *,
                       arch: bool = True) -> list[dict] | None:
        """Fold prepared rounds into the state (idempotent per round id),
        persist atomically, and return the CURRENT round's receipt rows."""
        if rounds is None:
            return None
        from .expert_lane import apply_judgements

        st = self._lane_b()
        # Track A folds ONLY on the direct path (this settlement's receipt
        # carries the rows); catch-up / startup commits never fold
        with self._laneb_lock():
            arch_rows = (self._laneb_arch_fold(rounds[-1].round_id, rounds[-1].block)
                         if arch else [])
        for r in rounds:
            if not r.apply:
                continue
            if r.round_id not in st.applied:
                with self._settlement_cfg(r.block):
                    qualify_only = self.cfg.lane_b.acceptance_at_settlement(r.block)
                    wins = apply_judgements(st, r.judgements, round_id=r.round_id,
                                            settle_block=r.block,
                                            qualify_only=qualify_only)
                for merge, accepted, block in r.acceptances:
                    st.accept(merge, accepted, block)
                for w in wins:
                    log.info("lane B: %s %s for domain %s (round %s, LCB %.4f)",
                             w.hotkey[:8], "qualified" if qualify_only else "merged",
                             w.domain, r.round_id, w.target_lcb)
            st.mark_applied(r.round_id, r.block)
        self._persist_lane_b()
        return list(rounds[-1].rows) + arch_rows

    # ── lane B v2, Track A ("arch"; cascade.laneb_arch) ─────────────────────

    def _laneb_arch_runtime(self):
        """The Track A runtime (knobs + lane D king reader), built once;
        None while the track is off (``laneb_arch.toml`` absent or
        ``enabled = false``) — then nothing below runs and every receipt is
        byte-identical to the pre-v2 validator."""
        rt = getattr(self, "_laneb_arch_rt", False)
        if rt is False:
            from ..laneb_arch.runtime import build_runtime

            vcfg = getattr(self.cfg, "validator", None)
            db = getattr(vcfg, "state_db_path", None)
            # no validator state location (a partial config, e.g. a test
            # harness) = no laneb_arch.toml to read = the track is off
            rt = build_runtime(self.cfg, Path(str(db)).parent) if db else None
            self._laneb_arch_rt = rt
        return rt

    def _laneb_arch_fold(self, round_id: str, block: int) -> list[dict]:
        """Fold the judged arch jobs at this settlement into lane B's state
        (single-target rows, KOTH; :func:`cascade.laneb_arch.crown.fold`).
        Refuses to fold (rows stay judged in the ledger, nothing paid) while
        ``[lane_b]`` is not the one-slot v2 layout the frozen checker pays."""
        rt = self._laneb_arch_runtime()
        if rt is None:
            return []
        from ..laneb_arch.config import arch_slot_problems
        from ..laneb_arch.crown import fold
        from ..laneb_arch.events import emit
        from ..laneb_arch.jobs import Ledger

        with self._settlement_cfg(block):
            problems = arch_slot_problems(self.cfg.lane_b)
            if problems:
                emit("fold", "fail", "", reason="lane_b_layout", n=len(problems))
                log.error("lane B arch: not folding at %d: %s", block, "; ".join(problems))
                return []
            ref_d = rt.reference_digest() if hasattr(rt, "reference_digest") else ""
            # owner 2026-12-28: [lane_b_arch] judging_paused = no crown; judged
            # rows stay judged and fold after unpause (crown.fold ``paused``)
            paused = bool(getattr(rt.cfg, "judging_paused", False))
            # owner 2026-12-29 ~04:15: the one-shot owner reinstate (applied
            # once, while paused too; crown.fold / .reinstate)
            reinstate = {"reinstate": str(getattr(rt.cfg, "reinstate_king", "") or ""),
                         "reinstate_reason": str(getattr(rt.cfg, "reinstate_reason", "")
                                                 or "")}
            if paused:
                held = len(Ledger(self._lane_b()).to_fold(int(block)))
                emit("fold", "info", "", reason="judging_paused", held=held)
                log.warning("lane B arch: judging_paused: no crown at %d (%d judged row(s) "
                            "held unfolded)", block, held)
            if ref_d:
                # owner 2026-12-21: a pinned reference ([lane_b_arch.reference])
                # replaces the lane D king; the lane D king is not read
                rows = fold(self._lane_b(), boundary=int(block), round_id=str(round_id),
                            lane_d_king_digest="", terms=rt.terms(self.cfg.lane_b),
                            strikes=rt.cfg.bar_fault_strikes, reference_digest=ref_d,
                            paused=paused, **reinstate)
            else:
                king_d = rt.lane_d_king_digest()
                if not king_d:
                    emit("fold", "fail", "", reason="lane_d_king_unreadable")
                    return []
                rows = fold(self._lane_b(), boundary=int(block), round_id=str(round_id),
                            lane_d_king_digest=king_d, terms=rt.terms(self.cfg.lane_b),
                            strikes=rt.cfg.bar_fault_strikes, paused=paused, **reinstate)
        if rows:
            emit("fold", "ok", "", rows=len(rows),
                 crowned=sum(1 for r in rows if r.get("crowned")))
        return rows

    def _lane_b_catch_up_startup(self) -> None:  # pragma: no cover — live-loop glue
        """Rebuild a missing / torn lane-B state at startup (best-effort; a
        failure is retried by the next settlement's walk)."""
        head = self.state.last_handled_round_id
        st = self._lane_b()
        if not head or st.last_round == head:
            return
        try:
            m = self._lane_b_load_settlement(head)
            with self._settlement_cfg(self._epoch_start_block(m)):
                if not self.cfg.lane_b.active(self._epoch_start_block(m)):
                    return
            rounds = self._lane_b_walk_back(head)
        except LaneBTransient as e:
            log.warning("lane B: startup catch-up deferred (%s)", e)
            return
        if rounds:
            self._lane_b_commit(rounds, arch=False)

    def _lane_b_fold_on_demand(self, round_id: str) -> None:
        """Judge and fold one settlement out of chain order (a merged era init
        names a merge this validator has not recorded). Raises
        :class:`LaneBTransient` on a read/scoring failure."""
        st = self._lane_b()
        if round_id in st.applied:
            return
        m = self._lane_b_load_settlement(round_id)
        from .expert_lane import apply_judgements

        with self._settlement_cfg(self._epoch_start_block(m)):
            if self.verify_signatures and not verify_signature(
                    m, self.cfg.manifest.trainer_hotkey):
                return
            if not self.cfg.lane_b.active(self._epoch_start_block(m)):
                return
            r = self._lane_b_judge_round(m)
            apply_judgements(st, r.judgements, round_id=r.round_id, settle_block=r.block,
                             qualify_only=self.cfg.lane_b.acceptance_at_settlement(r.block))
            for merge, accepted, block in r.acceptances:
                st.accept(merge, accepted, block)
        st.mark_applied(r.round_id, r.block, in_chain=False)
        self._persist_lane_b()
