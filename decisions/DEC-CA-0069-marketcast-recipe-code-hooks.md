---
id: DEC-CA-0069
type: decision
title: "MarketCast recipe train hook: a recipe may ship train.py supplying the training loss (loss / loss_and_grad + optional transform), run as a sandboxed loss oracle; gate off by default; verdict, report and audit unchanged"
status: accepted
date: 2026-11-16
amended: 2026-12-12
tags: [marketcast, lanes, fine-tuning, recipe, sandbox, security]
revisit_when: "a sandbox escape or embargo breach is found; or miners need optimizer param groups / sample weights that the loss cannot express; or a MarketCast leg ever runs a hook outside the sandbox"
relations: {amends: [DEC-CA-0064], uses: [DEC-CA-0056, DEC-CA-0057]}
---

## Problem

A MarketCast recipe (DEC-CA-0064) is declarative and its loss is fixed
(knot-weighted pinball + a coverage penalty, normalised by the context's mean
|Δ|), which differs from the per-suite CRPS the verdict scores. The owner
(2026-11-16) wants "unlimited flexibility on losses" while the recipe stays
the unit a miner submits and the trainer runs.

The 2026-11-16 proposal (six hooks: `param_groups`, `optimizer`, `mask`,
`loss`, `on_step`, `on_end`, with the whole loop in a sealed child) was NOT
built. This record describes what was built (2026-12-06, shipped 2026-12-12).

## Decision

### Contract (version 1)

Opt-in per recipe: `marketcast.json` carries `"train_hook": {"version": 1}`
and the tree ships `train.py` at its root. `train.py` defines exactly one of

```python
def loss(pred, target, context, ctx_info) -> torch.Tensor          # 0-dim, CPU float64
def loss_and_grad(pred, target, context, ctx_info) -> (float, np.ndarray)  # numpy; dloss/dpred
```

and optionally

```python
def transform(context, target, ctx_info) -> (context, target)      # numpy; same shapes + NaN mask
```

`pred` is `(B, S, K)` (K quantile knots), `target` `(B, S)`, `context`
`(B, T)`, NaN where missing. `ctx_info`: `levels`, `suite`, `horizon`,
`freq_minutes`, `step`, and per sample `synthetic`, `cls`, `asset`, `t_end`.

The trainer keeps everything else: the loop, the pinned Timestral base and
its shapes, trainable scope / LoRA, AdamW + schedule + clip + EMA from the
recipe, step and wall caps, the forward pass, export, harvest checks and the
eval path. Not supported: `param_groups`, `optimizer`, `mask`, `on_step`,
`on_end`, sample weights (weight inside `loss` via `ctx_info`).

### Gates and refusals

- **Trainer-local gate** `CASCADE_MKT_TRAIN_HOOK=1` (env, default off). Not a
  chain.toml / overlay key, so frozen satellites never see it.
- **Recipe parse** (`cascade/shared/marketcast_recipe.py`): the `train_hook`
  key is accepted only when the caller allows it and the tree ships
  `train.py`. No key and no `train.py` ⇒ byte-identical parse, recipe digest,
  meta, leg JSON and driver state.
- **A `train.py` is never silently ignored** (owner 2026-12-12). Refused as
  the miner's fault, at `cascade lane-c check` and at the trainer's
  `read_mkt_recipe` (before any rental), and again at leg start:
  - `train.py` without the `train_hook` key;
  - `train.py` while the trainer gate is off;
  - a top-level `param_groups` / `optimizer` / `mask` / `on_step` / `on_end`
    (static AST check, `train_py_problem`; never executed).
- Static import check (`[static_guard] blocked` ∪ socket/subprocess/ctypes/…)
  at the trainer and on the pod — defense in depth only.

### Where the code runs: loss oracle

Miner code never runs in the trainer or worker process
(`require_train_hook_sandbox`). The worker sends each micro-batch's detached
`pred` (CPU float64) + target + context + info to a child over a pipe (no
pickle; bounded frames) and applies the returned `(loss, dloss/dpred)` to its
own model. The child (`cascade/trainer/train_hook*.py`) runs in fresh
net/mount/pid/ipc/uts namespaces, chrooted onto read-only binds of the
Python install and the recipe tree, as `nobody` with `no_new_privs`, a
scrubbed environment, no GPU device, required rlimits (AS 8 GB, CPU, FSIZE,
NPROC, NOFILE), 120 s per call and the leg's wall. Any missing isolation is
`sandbox_isolation_unavailable` (operator fault, requeued) — no degraded mode.
Outputs are validated (shapes, finite, |grad| ≤ 1e6); a bad output, exception
or timeout is the miner's fault.

### Embargo

All training data is staged and clipped before the child starts (it has no
network). The snapshot and every real sample's target end are asserted
against the `training_span` cutoff before a batch is sent; a breach is OUR
fault. A tree shipping `train.py` is embargo-scanned like a generator tree
(existing receipt values). A hook leg's `data_digest` folds the snapshot
digest, cutoff, `train.py` sha256 and every batch shown; the components go in
an additive `train_hook` block of `marketcast_meta.json`.

### Unchanged

Verdict, report, receipt, snapshot formats and `[marketcast]` overlay keys.
`cascade-audit marketcast --reproduce` re-scores published weights and never
retrains. `meta_problem` (incl. frozen satellites) accepts the additive meta
block.

## Before arming (gate on)

- Worker image carrying `cascade/trainer/train_hook*.py` + the leg changes,
  repinned; orchestrator restarted with `CASCADE_MKT_TRAIN_HOOK=1`.
- Live sandbox tests and `tests/unit/test_marketcast_train_hook_torch.py` pass
  on a pod of the leg SKU; one testnet hook leg harvested and judged.

## Rejected

- **The six-hook sealed-child loop** (the 2026-11-16 proposal): the child
  would hold the model, optimizer, GPU and export, so the trainer could no
  longer vouch for shapes, caps or what was exported, and a GPU in the
  sandbox widens the attack surface.
- **A loss menu / tensor expression language:** bounded, and every idea
  becomes a feature request.
- **Uploading weights trained elsewhere:** drops the recipe as the unit.
- **Hooks in the worker process:** miner code beside the export.
