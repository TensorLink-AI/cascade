---
id: DEC-CA-0069
type: decision
title: "MarketCast recipe code hooks: a recipe may ship train.py (param_groups, optimizer, mask, loss, on_step, on_end) run with the whole training loop in a sealed GPU child; the verdict, report and audit are unchanged"
status: accepted
date: 2026-11-16
amended: 2026-12-12
tags: [marketcast, lanes, fine-tuning, recipe, sandbox, security]
revisit_when: "a sealed-child escape or embargo breach is found; or a hook pattern needs data the info dict does not carry; or a MarketCast leg ever runs miner code outside the sealed child"
relations: {amends: [DEC-CA-0064], uses: [DEC-CA-0056, DEC-CA-0057]}
---

## Problem

A MarketCast recipe (DEC-CA-0064) is declarative and its training is fixed:
knot-weighted pinball + a coverage penalty, no masking, one AdamW group, one
schedule, four trainable scopes. The owner (2026-11-16): "we need unlimited
flexibility on losses etc", with the recipe still the unit a miner submits and
the trainer runs.

## Decision (as built, 2026-12-12)

A recipe tree may ship **`train.py`** at its root, next to `marketcast.json`
(and an optional `generator.py`). **The file is the opt-in**: there is no
`marketcast.json` key. Every hook is optional; a missing hook keeps the
built-in behaviour, and a tree without `train.py` trains in-process,
byte-identically to before (golden test).

```python
def param_groups(model, info) -> list[dict]      # torch param groups ("params" + any opt kwargs)
def optimizer(groups, info) -> torch.optim.Optimizer
def mask(context, target, rng, info) -> (context, target)   # numpy (B, T) / (B, S), same shapes
def loss(pred, target, context, info) -> torch.Tensor      # 0-dim, differentiable in pred
def on_step(step, model, optimizer, info) -> None  # after each optimizer step
def on_end(model, info) -> None                    # before export (e.g. weight averaging)
```

Semantics:

- `model` is the pinned Timestral-28M inner module after the recipe's
  `trainable` scope is applied (LoRA adapters are merged at export).
- No `param_groups`: one group of the scope's parameters. No `optimizer`:
  AdamW with the recipe's `lr` / `weight_decay`.
- Schedule: with `on_step` the miner owns it (the trainer never touches the
  learning rate). Without it the recipe's schedule scales each group's
  starting `lr`.
- The trainer keeps the step loop, `steps` / `batch` / wall caps,
  micro-batching, gradient clipping (`clip`), the recipe's EMA, the forward
  pass and the export.
- `info`: `recipe` (the submitted JSON), `total_steps`, `step`, `levels`
  (quantile knots), `suite`, `horizon`, `steps`, `freq_minutes`, per-sample
  `samples` (`synthetic`, `cls`, `asset`) and `synthetic`, and `metrics`
  (the built-in `quantile_loss`, the eval's `seasonal_naive_scale`). `rng` is
  a seeded numpy Generator.
- The exported checkpoint must keep the base's exact tensor names, shapes and
  dtypes (float32): anything a hook adds must be merged or removed by
  `on_end`.

### Where the code runs

- **The trusted parent** (`cascade-train-worker --role mkt_finetune`,
  `cascade/trainer/train_hook.py::run_hook_leg`):
  - verifies the pinned base and any warm-start init without loading them;
  - builds and clips the embargoed training snapshot;
  - streams generator series from the existing generator sandbox, relayed
    to the child over a pipe (raw float64, never pickle);
  - after the child exits, verifies `model.safetensors` (same structure,
    float32, finite, size cap, read as a header plus raw bytes) and writes
    the checkpoint and `marketcast_meta.json` itself.

  The parent never imports `train.py`.
- **The sealed child** (`cascade/trainer/mkt_child.py`, booted by
  `train_hook_boot.py`) runs the WHOLE optimisation loop with the hooks,
  in-process with the model on the GPU:
  - fresh net, mount, pid, ipc and uts namespaces (no route; refused
    without them);
  - chroot onto read-only binds of the system libraries, the Python
    install, cascade, `/job` (base weights and recipe tree) and `/snap`
    (the clipped snapshot), plus one writable `/out`;
  - the GPU device nodes;
  - runs as `nobody` with `no_new_privs`;
  - the generator sandbox's GPU env allowlist;
  - rlimits (CPU, file size, processes, open files, no core) with no
    address-space cap (the `stream_gpu` profile), inside a systemd memory
    scope where the host has one;
  - the leg's wall.

  Only float32 `model.safetensors` and a size-capped `summary.json` or
  `error.json` cross back.

### Gate, refusals, fault split

- **Gate:** the trainer-local env `CASCADE_MKT_TRAIN_HOOK=1`, default off.
  It is not a chain.toml key, so satellites never see it. With the gate off,
  a tree that ships `train.py` is **refused**, never trained with the file
  ignored.
- **Static refusals** (miner fault). These are checked at
  `cascade lane-c check` and at trainer intake before any rental
  (`read_mkt_recipe`), and again at leg start:
  - `train.py` is not a regular file, is over 256 KiB, is not UTF-8, or
    does not parse;
  - it defines none of the six hooks;
  - it imports a blocked module (`[static_guard] blocked` plus
    socket/subprocess/ctypes/…);
  - the tree contains a symlink or exceeds the size caps.

  The trainer stamps the scanned file's sha256 into the leg, and the pod
  runs only those bytes.
- **Fault split:**
  - Anything before the child reports `READY` (namespaces, GPU, loading
    the base or snapshot, all before any miner code is imported) is OURS:
    `sandbox_isolation_unavailable`, rc 1, requeued.
  - After `READY` it is the miner's (rc 3, with a clear reason): an import
    error, a hook exception (the hook is named), a timeout, a non-finite
    loss or gradient, a bad exported structure, non-finite weights.
- **Embargo:**
  - All data is staged and clipped before the child starts, and the child
    has no network.
  - The snapshot is re-checked clipped in both the parent and the child.
    Every batch's real-sample target ends are asserted at or before the
    cutoff before any hook sees it (a breach is OUR fault).
  - A tree with `train.py` is embargo-scanned like a generator tree.
  - `data_digest` folds the snapshot, the cutoff, `train.py`'s sha256 and
    every batch shown. `recipe_digest` folds `train.py`'s sha256.
  - An additive `train_hook` block in `marketcast_meta.json` records them.
- **Not supported:** resuming a hook leg mid-run (it restarts), and running
  hooks in `cascade lane-c test` (it refuses a tree with `train.py`).

### Unchanged

- Verdict, report (v3), receipt and snapshot formats; `[marketcast]` overlay
  keys. `meta_problem` (frozen satellites included) ignores the additive meta
  block.
- `cascade-audit marketcast --reproduce` re-scores published weights; it never
  retrains. Re-training is reproducible only as far as the miner's code is.
- Trust model: the verdict scores the harvested weights on windows after the
  trainer-stamped `train_time`. Code only produces weights, and bad weights
  lose. The child holds no credential and has no network.

## Qualification

1. Golden: no `train.py` gives byte-identical weights to main's leg
   (`test_marketcast_train_hook_gpu.py`, run on a GPU pod).
2. Equivalence: a `loss` hook that re-implements the built-in loss gives the
   same weights.
3. A six-hook recipe on the real base trains, exports and loads in the sealed
   child. The child has the GPU but no network, secrets or host files.
   Live sandbox tests (torch-free) also run on CPU hosts.
4. Hostile output (extra tensors, NaN weights, a raising hook) is a
   deterministic miner fault.
5. Before arming: the worker image carries the code, the GPU runner passes
   on the leg SKU, and one testnet hook leg is harvested and judged.

## Addendum 2026-12-12: general extensions

Owner: "we want a general change, not specific to this case". All trainer
side; the verdict, report, satellites and dependencies are unchanged.

- **`forward` hook** `forward(fwd, context, steps, past, known, info) ->
  pred`: wraps the leg's training forward. The default calls `fwd`. It runs
  in the sealed child; a result of the wrong shape or with no gradient is the
  miner's fault.
- **`info["eval_forward"]`**: the verdict's forecast, differentiable
  (`cascade.eval.timestral_adapter.eval_forward_block`: both passes through
  the training `forward_block`, mirrored covariate rows from the eval's own
  `mirror_rows`, averaged, then the non-negative clamp). Tested equal to
  `TimestralQuantileForecaster.forecast_batch` to 1e-6, with and without
  covariates and binary rows. Before this, `loss` saw only one unclamped
  `+context` pass, so a hook could not train on what is scored.
- **`info["base_params"]`**: a read-only `{name: tensor}` copy of the
  weights at leg start, held once on the leg's device (one model's worth of
  memory). It enables anchor regularisers and export blends.
- **Recipe keys, for every recipe (with or without `train.py`):**
  - `optimizer.accum_steps` 1..16: each optimizer step accumulates that many
    independently drawn batches (`loss / k`), then clips and steps once.
    Before this, each step saw one suite and one horizon. Steps, schedule,
    `on_step` and EMA count optimizer steps.
  - `optimizer.decay_to` `"zero"` | `"base"`: AdamW's decoupled decay toward
    the start weights instead of 0, at the same rate. LoRA adapters still
    decay to 0. Refused with an `optimizer` hook.
- Defaults keep every existing recipe byte-identical: the same weights
  (golden tests against main's leg, with and without hooks) and the same
  recipe digest and meta (`recipe_record` leaves default keys out).
- A recipe using the new keys needs a worker image carrying this code.

## Rejected

- **A loss/masking menu, or a tensor expression language:** bounded, and
  every idea becomes a feature request.
- **A loss oracle** (the child returns only the loss gradient for the
  trainer's loop; built locally on 2026-12-06): it could not express
  parameter groups, optimizers or weight averaging. Replaced by this design
  (owner 2026-12-12: "shipping in gpu is better").
- **Uploading weights trained elsewhere:** drops the recipe as the unit.
- **Hooks in the worker process:** miner code beside the export.
