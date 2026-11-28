"""Tier 1 + Tier 2 re-derivation — the expensive halves of the audit.

Tier 1 (CPU, minutes): fetch each pinned generator and re-run it in the same
sandbox the trainer used, at the receipt's ``generation_seed``, and byte-compare
the corpus digest per (entry, size). ``cache_reuse`` re-derives exactly.
``stream_cpu`` digests cover the *consumed training prefix* — re-deriving one
means re-streaming the full per-size token budget, which costs about as much as
the round's own generation; that runs only under ``--full-stream``, else WARN.
``stream_gpu`` is tolerance/same-hardware by design and never byte-compares on
CPU (WARN).

Tier 2 (GPU, ``[train]`` extra, **experimental**): fetch the published
checkpoint, re-train from the contract under the receipt's seeds and token
budget, and compare — byte-exact when this runtime matches the recorded
``gpu_name`` *and* the pinned ``train_image_digest``, else eval-score
comparison within a documented tolerance.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import MISSING
from dataclasses import fields as dc_fields
from pathlib import Path

from ..shared.config import ChainConfig, SizeSpec, TrainingContractConfig
from ..shared.receipt import RoundReceipt
from .checks import FAIL, PASS, SKIP, WARN, CheckResult

log = logging.getLogger("cascade.audit")


def contract_for_replay(receipt: RoundReceipt, cfg: ChainConfig) -> TrainingContractConfig:
    """The ``[training]`` contract tiers 1–2 replay under.

    Declared regime (DEC-CA-0036 — gate armed, epoch past it, body published):
    the round's OWN ``contract_body``, reconstructed into a
    :class:`TrainingContractConfig`. This is the point of the declared split
    for auditing: the auditor's local chain.toml is WRONG the first time a
    declared term moves (a re-pinned image, a recipe change), and a replay
    against it would re-train the wrong thing. Keys absent from the body are
    digest-dropped inert defaults, so they take the dataclass default — never
    the auditor's local value, which may have armed them since.

    Strict regime (gate off, early round, or a body-less manifest): the local
    ``cfg.training``, exactly as before — where the strict digest gate already
    guarantees local config IS the round's contract.
    """
    body = receipt.manifest.get("contract_body")
    declared_from = int(cfg.scoring.declared_contract_from_block)
    if not (declared_from and isinstance(body, dict)
            and int(receipt.epoch_start_block) >= declared_from):
        from .checks import receipt_training

        return receipt_training(receipt, cfg)   # the era's contract (DEC-CA-0050 v2)
    kwargs = {}
    for f in dc_fields(cfg.training):
        if f.name in body:
            val = body[f.name]
            if f.name == "extra_sizes":
                val = tuple(SizeSpec(**dict(v)) for v in (val or ()))
            elif isinstance(getattr(cfg.training, f.name), tuple) and isinstance(val, list):
                val = tuple(val)  # JSON has no tuples
            kwargs[f.name] = val
        elif f.default is not MISSING:
            kwargs[f.name] = f.default
        elif f.default_factory is not MISSING:  # type: ignore[misc]
            kwargs[f.name] = f.default_factory()
        else:
            kwargs[f.name] = getattr(cfg.training, f.name)
    return type(cfg.training)(**kwargs)

# Relative tolerance on geomean(CRPS, MASE) for Tier 2's score comparison on
# mismatched hardware. Deterministic kernels on a different GPU SKU reorder
# float reductions; observed drift is well under 1% — 5% catches a swapped
# corpus/checkpoint while never tripping on numerics. Documented in AUDIT.md.
TIER2_SCORE_RTOL = 0.05



def entry_replay_contract(contract: TrainingContractConfig, entry,
                          manifest) -> TrainingContractConfig:
    """DEC-CA-0067: the contract ONE leg trained under. On a settlement past
    the image-decoupled switch (it carries ``numerics_contract_digest``) every
    entry publishes its own runtime terms — a carried leg may have run the
    pre-repin image or another continuation protocol — so the replay uses
    THEM (the continuation protocol also decides the shard stream's
    accounting, hence the recorded corpus digest). Earlier settlements: the
    era contract, unchanged."""
    if not getattr(manifest, "numerics_contract_digest", ""):
        return contract
    from dataclasses import replace as _replace

    return _replace(contract, train_image_digest=str(entry.train_image_digest or ""),
                    continuation_protocol=str(entry.continuation_protocol or ""))

def _fetch_generator(gen_ref: str, dest: Path, cfg: ChainConfig) -> Path:
    """Fetch a pinned generator, preferring anonymous access.

    Audit runs credential-free where possible: try the authenticated client
    only if the anonymous pull fails (public Hub repos need no token).
    """
    from ..shared.hippius import HubAuthError, HubConfig, fetch_from_hub

    try:
        return fetch_from_hub(gen_ref, dest, HubConfig.from_storage(cfg.storage))
    except HubAuthError:
        # No credentials in the environment — try an anonymous snapshot pull.
        from hippius_hub import snapshot_download  # type: ignore

        from ..shared.hippius import ALLOW_PATTERNS, UNPUBLISHED_PATTERNS, HubRef

        ref = HubRef.parse(gen_ref)
        return Path(snapshot_download(
            repo_id=ref.repo, revision=ref.digest, local_dir=str(dest),
            allow_patterns=ALLOW_PATTERNS, ignore_patterns=UNPUBLISHED_PATTERNS, token=None,
        ))


def _rederive_digest(
    repo_dir: Path,
    generation_seed: int,
    cfg: ChainConfig,
    *,
    mode: str,
    token_budget: int,
    max_wall_seconds: int | None = None,
    seed_mix: int = 1,
    budget_denomination: str = "points",
    corpus_epochs: int = 0,
    corpus_dir: Path | None = None,
    continuation_protocol: str = "",
) -> str:
    """Re-derive one corpus digest exactly as the trainer derived it — under
    the round's OWN budget denomination (DEC-CA-0042): it decides where the
    budget-capped stream stops, hence which prefix the rolling digest covers.

    ``shards`` (DEC-CA-0053): no generator runs — the shards in
    ``corpus_dir`` are sha256-verified and the same budget-capped stream the
    trainer read is digested. Regenerating the shards from the generator and
    the per-child counts in ``corpus.json`` is a separate, heavier check, not
    done here."""
    if mode == "cache_reuse" and int(seed_mix or 1) == 1:
        import dataclasses
        import math

        from ..trainer.corpus import build_round_corpus

        gen_cfg = cfg.generator
        if corpus_epochs:
            # the trainer's rule (stream.open_round_stream): unique corpus =
            # budget / epochs points
            gen_cfg = dataclasses.replace(
                gen_cfg, corpus_target_points=int(math.ceil(token_budget / corpus_epochs)))
        return build_round_corpus(
            repo_dir, generation_seed, gen_cfg, "cache_reuse",
            use_sandbox=True, blocked=cfg.static_guard.blocked,
        ).digest
    # stream_cpu — or ANY mode under a seed mix (DEC-CA-0033), where the
    # trainer's digest is the rolling digest of the interleaved sequence:
    # drain the same budget-capped stream and read the same rolling digest.
    from ..trainer.stream import open_round_stream

    with open_round_stream(
        mode, repo_dir, generation_seed, cfg.generator,
        token_budget=token_budget, use_sandbox=True,
        blocked=cfg.static_guard.blocked,
        max_wall_seconds=max_wall_seconds,
        seed_mix=seed_mix,
        budget_denomination=budget_denomination,
        corpus_epochs=corpus_epochs,
        corpus_dir=corpus_dir,
        **({"continuation_protocol": continuation_protocol} if continuation_protocol else {}),
    ) as rs:
        for _ in rs.series():
            pass
        return rs.digest


def run_tier1(
    receipt: RoundReceipt,
    cfg: ChainConfig,
    *,
    workdir: Path,
    full_stream: bool = False,
    corpus_root: Path | None = None,
) -> list[CheckResult]:
    """Re-derive every trained entry's corpus digest from its pinned generator.

    A ``shards`` entry (DEC-CA-0053) is re-derived from its materialised
    corpus at ``corpus_root/<hotkey>/`` (``corpus.json`` + shards) instead;
    absent ⇒ WARN, since only crowned kings' corpora are published."""
    if receipt.status == "rejected":
        return [CheckResult("corpus", SKIP, "rejected round; nothing was trained")]
    try:
        manifest = receipt.load_embedded_manifest()
    except (ValueError, KeyError) as e:
        return [CheckResult("corpus", FAIL, f"embedded manifest unparseable: {e}")]

    # DEC-CA-0036: replay under the round's own declared contract when the
    # declared regime covers it — the local chain.toml stops being the
    # authority the moment a declared term legitimately moves.
    training = contract_for_replay(receipt, cfg)
    from dataclasses import replace

    cfg = replace(cfg, generator=cfg.generator_for_contract(training))
    registry = training.size_registry
    results: list[CheckResult] = []
    digest_cache: dict[tuple, str] = {}
    for entry in manifest.entries:
        name = f"corpus:{entry.role}:{entry.size or training.arch_preset}"
        contract = registry.get(entry.size) if entry.size else training.primary_size
        if contract is None:
            results.append(CheckResult(
                name, FAIL, f"entry size {entry.size!r} is not a configured size"))
            continue
        contract = entry_replay_contract(contract, entry, manifest)
        proto = str(getattr(contract, "continuation_protocol", "") or "")
        mode = contract.corpus_mode
        if mode == "stream_gpu":
            results.append(CheckResult(
                name, WARN, "stream_gpu corpus is tolerance/same-hardware by design; "
                            "not byte-re-derivable on CPU (Tier 2 audits it)"))
            continue
        if mode == "stream_cpu" and not full_stream:
            results.append(CheckResult(
                name, WARN, "stream_cpu digest covers the full consumed training budget "
                            f"(~{contract.train_tokens:,} points); pass --full-stream to "
                            "re-stream and byte-compare"))
            continue
        epochs = int(getattr(contract, "corpus_epochs", 0) or 0)
        if mode == "shards":
            cdir = (corpus_root / entry.miner_hotkey) if corpus_root is not None else None
            if cdir is None or not (cdir / "corpus.json").is_file():
                results.append(CheckResult(
                    name, WARN, "shards corpus not available locally (only crowned "
                                "kings' corpora are published); pass corpus_root"))
                continue
            try:
                digest = _rederive_digest(
                    cdir, receipt.generation_seed,
                    cfg.for_king(entry.gen_ref) if entry.role == "king" else cfg, mode=mode,
                    token_budget=contract.train_tokens,
                    budget_denomination=getattr(contract, "budget_denomination", "points"),
                    corpus_epochs=epochs, corpus_dir=cdir, continuation_protocol=proto)
            except Exception as e:  # noqa: BLE001 — a bad shard set fails the audit
                results.append(CheckResult(
                    name, FAIL, f"shards corpus fails verification ({type(e).__name__}: {e})"))
                continue
            results.append(CheckResult(name, *(
                (PASS, f"corpus digest {digest[:16]}… re-derives from the shards")
                if digest == entry.corpus_digest else
                (FAIL, f"shards digest {digest[:16]}… != recorded {entry.corpus_digest[:16]}…"))))
            continue
        cache_key = (entry.gen_ref, mode,
                     contract.train_tokens if (mode != "cache_reuse" or epochs) else 0,
                     entry.role == "king", proto)
        try:
            if cache_key in digest_cache:
                digest = digest_cache[cache_key]
            else:
                gen_dir = workdir / "generators" / hashlib.sha256(
                    entry.gen_ref.encode()).hexdigest()[:16]
                _fetch_generator(entry.gen_ref, gen_dir, cfg)
                digest = _rederive_digest(
                    gen_dir, receipt.generation_seed,
                    cfg.for_king(entry.gen_ref) if entry.role == "king" else cfg,
                    mode=mode, token_budget=contract.train_tokens,
                    max_wall_seconds=contract.max_train_seconds,
                    seed_mix=int(getattr(contract, "gen_seed_mix", 1) or 1),
                    budget_denomination=getattr(contract, "budget_denomination", "points"),
                    corpus_epochs=epochs, continuation_protocol=proto,
                )
                digest_cache[cache_key] = digest
        except Exception as e:  # noqa: BLE001 — fetch/build failure is a WARN, not proof
            results.append(CheckResult(
                name, WARN, f"could not re-derive ({type(e).__name__}: {e})"))
            continue
        if digest != entry.corpus_digest:
            results.append(CheckResult(
                name, FAIL, f"re-derived corpus digest {digest[:16]}… != recorded "
                            f"{entry.corpus_digest[:16]}… (gen {entry.gen_ref[:32]}…, "
                            f"seed {receipt.generation_seed})"))
        else:
            results.append(CheckResult(
                name, PASS, f"corpus digest {digest[:16]}… re-derives byte-identically"))
    if not results:
        results.append(CheckResult("corpus", WARN, "manifest carries no trained entries"))
    return results


# ── Tier 2 (experimental) ─────────────────────────────────────────────────────


def _dir_file_digests(d: Path) -> dict[str, str]:
    return {
        p.relative_to(d).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(d.rglob("*")) if p.is_file()
    }


def run_tier2(
    receipt: RoundReceipt,
    cfg: ChainConfig,
    *,
    workdir: Path,
    device: str = "cuda",
    trainer_spec: str = "cascade.trainer.toto2_trainer:Toto2Trainer",
) -> list[CheckResult]:
    """EXPERIMENTAL: re-train each entry from the contract and compare.

    Needs the ``[train]`` extra and a GPU (~the round's own compute per entry).
    Byte-exact checkpoint comparison only when this runtime matches the entry's
    recorded ``gpu_name`` AND the contract's ``train_image_digest`` pin;
    otherwise the retrained checkpoint is scored against the published one on
    the receipt's eval slice within :data:`TIER2_SCORE_RTOL`.
    """
    if receipt.status == "rejected":
        return [CheckResult("retrain", SKIP, "rejected round; nothing was trained")]
    try:
        import torch  # noqa: F401
    except ImportError:
        return [CheckResult("retrain", WARN,
                            "torch unavailable; install the [train] extra for Tier 2")]
    try:
        manifest = receipt.load_embedded_manifest()
    except (ValueError, KeyError) as e:
        return [CheckResult("retrain", FAIL, f"embedded manifest unparseable: {e}")]

    import os

    import torch

    from ..shared.manifest import parse_trained_pointer
    from ..trainer.contract import TRAIN_IMAGE_DIGEST_ENV, _image_sha256
    from ..trainer.main import _load_trainer
    from ..trainer.stream import open_round_stream

    local_gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
    # DEC-CA-0036: the round replays under its own declared contract — the
    # image pin compared here is the one the ROUND trained under, which is the
    # whole point (an auditor's re-pinned chain.toml would otherwise flip
    # image_matched and silently change byte-exact into tolerance comparison).
    training = contract_for_replay(receipt, cfg)
    pinned_img = _image_sha256(training.train_image_digest)
    from dataclasses import replace

    cfg = replace(cfg, generator=cfg.generator_for_contract(training))
    runtime_img = _image_sha256(os.environ.get(TRAIN_IMAGE_DIGEST_ENV, ""))
    image_matched = pinned_img is not None and runtime_img == pinned_img

    registry = training.size_registry
    base_trainer = _load_trainer(trainer_spec)
    results: list[CheckResult] = []
    # Warm-start pin (DEC-CA-0005): when the signed manifest records a promoted
    # init, re-derivation must start from THAT checkpoint, not random init. The
    # pointer is content-addressed, so the fetch is byte-pinned. A manifest that
    # pins an init we cannot fetch fails every matching entry loudly.
    warm_dir: Path | None = None
    if manifest.warm_start_ckpt:
        ws_ref = parse_trained_pointer(manifest.warm_start_ckpt)
        if ws_ref is None:
            return [CheckResult("retrain", FAIL,
                                f"malformed warm_start_ckpt {manifest.warm_start_ckpt!r}")]
        warm_dir = workdir / "warm_start" / hashlib.sha256(ws_ref.encode()).hexdigest()[:16]
        try:
            _fetch_generator(ws_ref, warm_dir, cfg)
        except Exception as e:  # noqa: BLE001 — a pinned-but-unfetchable init fails the audit
            return [CheckResult("retrain", FAIL,
                                f"pinned warm-start init unfetchable ({type(e).__name__}: {e})")]
    for entry in manifest.entries:
        name = f"retrain:{entry.role}:{entry.size or training.arch_preset}"
        contract = registry.get(entry.size) if entry.size else training.primary_size
        if contract is None:
            results.append(CheckResult(name, FAIL, f"unknown size {entry.size!r}"))
            continue
        # DEC-CA-0067: the leg's OWN image/protocol (a carried leg may predate
        # the repin): byte-exact only on the image it actually ran
        contract = entry_replay_contract(contract, entry, manifest)
        entry_img = _image_sha256(contract.train_image_digest)
        entry_image_matched = (image_matched if entry_img == pinned_img
                               else entry_img is not None and runtime_img == entry_img)
        try:
            gen_dir = workdir / "generators" / hashlib.sha256(
                entry.gen_ref.encode()).hexdigest()[:16]
            _fetch_generator(entry.gen_ref, gen_dir, cfg)
            ref = parse_trained_pointer(entry.trained_pointer)
            if ref is None:
                results.append(CheckResult(
                    name, FAIL, f"malformed trained_pointer {entry.trained_pointer!r}"))
                continue
            published_dir = workdir / "published" / hashlib.sha256(ref.encode()).hexdigest()[:16]
            _fetch_generator(ref, published_dir, cfg)  # same tolerant fetch path

            out_dir = workdir / "retrained" / f"{entry.role}-{entry.size or 'primary'}"
            out_dir.mkdir(parents=True, exist_ok=True)
            # The pinned init applies to the size it was trained at; other sizes
            # trained (and re-derive) from random init.
            entry_warm = (warm_dir if warm_dir is not None
                          and (entry.size or training.arch_preset) ==
                          (manifest.warm_start_size or training.arch_preset) else None)
            with open_round_stream(
                contract.corpus_mode, gen_dir, receipt.generation_seed,
                (cfg.for_king(entry.gen_ref) if entry.role == "king" else cfg).generator,
                token_budget=contract.train_tokens, use_sandbox=True,
                blocked=cfg.static_guard.blocked,
                max_wall_seconds=contract.max_train_seconds,
                seed_mix=int(getattr(contract, "gen_seed_mix", 1) or 1),
                budget_denomination=getattr(contract, "budget_denomination", "points"),
                corpus_epochs=int(getattr(contract, "corpus_epochs", 0) or 0),
                **({"continuation_protocol": contract.continuation_protocol} if getattr(contract, "continuation_protocol", "") else {}),
            ) as rs:
                base_trainer.train(
                    rs.series(), contract,
                    training_seed=receipt.training_seed,
                    token_budget=contract.train_tokens,
                    out_dir=out_dir,
                    **({"warm_start_dir": entry_warm} if entry_warm is not None else {}),
                )
        except Exception as e:  # noqa: BLE001
            results.append(CheckResult(name, WARN, f"re-train failed "
                                                   f"({type(e).__name__}: {e})"))
            continue

        exact_ok = entry_image_matched and entry.gpu_name and entry.gpu_name == local_gpu
        if exact_ok:
            ours, theirs = _dir_file_digests(out_dir), _dir_file_digests(published_dir)
            # the power-EMA comparison files are never published — compare
            # the published tensor set only
            from ..shared.hippius import unpublished_file

            weights_ours = {k: v for k, v in ours.items()
                            if k.endswith(".safetensors") and not unpublished_file(k)}
            weights_theirs = {k: v for k, v in theirs.items()
                              if k.endswith(".safetensors") and not unpublished_file(k)}
            if weights_ours == weights_theirs and weights_ours:
                results.append(CheckResult(name, PASS,
                                           "checkpoint re-trains byte-identically "
                                           f"(gpu={local_gpu}, image={pinned_img})"))
            else:
                results.append(CheckResult(name, FAIL,
                                           "matched GPU + image but the retrained "
                                           "checkpoint bytes differ"))
            continue
        results.append(_tier2_score_compare(
            name, receipt, cfg, out_dir, published_dir, device=device,
            why=("gpu_name/image not matched: recorded gpu="
                 f"{entry.gpu_name!r} vs local {local_gpu!r}, image pin matched="
                 f"{image_matched}"),
        ))
    return results


def _tier2_score_compare(
    name: str, receipt: RoundReceipt, cfg: ChainConfig,
    retrained: Path, published: Path, *, device: str, why: str,
) -> CheckResult:
    """Score both checkpoints on the receipt's eval slice; compare geomeans."""
    try:
        from ..eval.scoring import global_geomean
        from ..validator.evaluator import evaluate_checkpoint
        from ..validator.pool import load_pool

        source = load_pool(cfg)
        # The epoch block gates both the jittered mix and the scored horizon
        # ladder: replay applies the selection rule that was active AT the
        # audited round, not today's.
        from ..validator.windows import (
            ladder_windows_for_round,
            scored_ladder,
            shared_ladder,
            shared_ladder_windows_for_round,
        )

        horizons = scored_ladder(cfg.eval, receipt.epoch_start_block)
        n_shared = shared_ladder(cfg.eval, receipt.epoch_start_block) if horizons else 0
        if n_shared:
            # DEC-CA-0068: the same series at every rung, keyed on the rule's
            # own count (cfg already carries the receipt's shared_ladder_block).
            windows = shared_ladder_windows_for_round(
                source, horizons=horizons, n_windows=n_shared,
                context_length=cfg.eval.context_length,
                round_seed=receipt.base_seed, block=receipt.epoch_start_block,
            )
        elif horizons:
            # The ladder draw is keyed on the CONFIG budget (per-rung size =
            # n_windows // len(horizons)); the receipt's total reflects rung
            # equalisation and would re-key the per-rung draws.
            # DEC-CA-0067: from the switch the validator keys the ladder on
            # the settlement's v2 budget (``eval_windows_at``); before it on
            # ``[eval] n_windows`` exactly as this replay always did.
            from ..shared.era import image_decoupled_at

            budget = (cfg.eval_windows_at(receipt.epoch_start_block)
                      if image_decoupled_at(cfg, receipt.epoch_start_block)
                      else cfg.eval.n_windows)
            windows = ladder_windows_for_round(
                source, horizons=horizons, n_windows=budget,
                context_length=cfg.eval.context_length,
                round_seed=receipt.base_seed, block=receipt.epoch_start_block,
            )
        else:
            from ..shared.era import image_decoupled_at, v2_eval_windows_at, v2_settlement_active

            n = (receipt.eval_context.n_windows if receipt.eval_context
                 else cfg.eval.n_windows)
            draw = source.windows_for_round
            b = receipt.epoch_start_block
            if (image_decoupled_at(cfg, b) and v2_eval_windows_at(cfg, b)
                    and v2_settlement_active(cfg, b)):
                # DEC-CA-0067: the validator's explicit-evidence verdict draw
                # (cascade.validator.expert_lane.verdict_windows), keyed on the
                # SAME budget — the recorded count may be pool-capped
                n = cfg.eval_windows_at(b)
                draw = getattr(source, "windows_for_verdict", draw)
            windows = draw(receipt.base_seed, n, block=b)
        # Both checkpoints go through the ingest guard under the round's own
        # contract: the PUBLISHED one may have come off a miner-funded pod.
        contract = contract_for_replay(receipt, cfg)
        # DEC-CA-0067 quantile_head_after: replay under the round's own scoring
        # rule (the validator's ``_evaluate`` reads it at the same boundary).
        quantile_head = bool(cfg.quantile_head_at(receipt.epoch_start_block))
        # DEC-CA-0068: the round's own decode batch (1 before the shared ladder)
        from ..shared.config import shared_ladder_quantile_batch

        qbatch = (shared_ladder_quantile_batch(cfg.eval, receipt.epoch_start_block)
                  if quantile_head else 1)
        # [eval] pad_mask_from_block: the round's own padding rule
        from ..shared.config import pad_mask_active

        pad_mask = pad_mask_active(cfg.eval, receipt.epoch_start_block)
        ours = global_geomean(evaluate_checkpoint(
            retrained, windows, num_samples=cfg.eval.num_samples, device=device,
            contract=contract, quantile_head=quantile_head, quantile_batch=qbatch,
            **({"pad_mask": True} if pad_mask else {})))
        theirs = global_geomean(evaluate_checkpoint(
            published, windows, num_samples=cfg.eval.num_samples, device=device,
            contract=contract, quantile_head=quantile_head, quantile_batch=qbatch,
            **({"pad_mask": True} if pad_mask else {})))
    except Exception as e:  # noqa: BLE001
        return CheckResult(name, WARN, f"score comparison unavailable "
                                       f"({type(e).__name__}: {e}); {why}")
    rel = abs(ours - theirs) / max(abs(theirs), 1e-12)
    if rel > TIER2_SCORE_RTOL:
        return CheckResult(name, FAIL,
                           f"retrained geomean {ours:.5f} vs published {theirs:.5f} "
                           f"(rel diff {rel:.3%} > {TIER2_SCORE_RTOL:.0%}); {why}")
    return CheckResult(name, PASS,
                       f"retrained geomean {ours:.5f} ≈ published {theirs:.5f} "
                       f"(rel diff {rel:.3%} ≤ {TIER2_SCORE_RTOL:.0%}); {why}")
