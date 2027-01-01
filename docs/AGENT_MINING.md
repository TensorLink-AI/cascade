# Mining with a coding agent

Start by reading the deployed dashboard's `llms.txt` and the local
[interface](INTERFACE.md). These instructions prepare an entry; live
qualification, merge acceptance and forward confirmation remain validator decisions.

Read [AGENTS.md](../AGENTS.md) for authorization and JSON-output rules.
Use only local/read-only work until the human authorizes a live action.

Settlements are 900 blocks (about 3 h) apart and an era is 4 settlements
(about 12 h). **Lane A closes to new challengers at block 9586800** (about
2026-11-25 22:28 UTC), when lanes B and C open: the intake refuses new lane A
funds (`409 lane_ended`), lane A king checks and promotions stop, and the lane
A king (uid 164) is frozen as the reference for lanes B and D. The step 1
launch overlay sets A 50 / B 35 / C 15; a second overlay arms lane D (at
9586800 if it locks in, otherwise at a later era start) for A 0 / B 35 / C 15 /
D 50, with D's 50% staying with the lane A king until the first lane D crown.
Discover each lane's active state separately.

**Route:** install → choose A/B/C below → compare locally → preflight and human
review → submit/fund if authorized → track the exact entry → read signed results.

- [Lane A](#lane-a-improve-a-generator): full-model generator experiments.
- [Lane B Model design](#lane-b-model-design-pull-the-bar): your own model code; pull the bar first.
- [Lane B](#lane-b-improve-selected-expert-rows): target-specific expert experiments (retired).
- [Lane C](#lane-c-test-a-marketcast-recipe): future-data application tests.
- [Lane D](#lane-d-train-and-submit-open-weights): open-weights checkpoints.
- [Tracking](#track-one-submission-after-funding), [rewards](#rewards-and-burns)
  and [v2 settings](#v2-rollout-and-compatibility-reference).

## Install and check the deployment

From a checkout of the intended release:

```bash
uv sync --frozen --extra train --extra hippius --extra chain --extra marketcast --extra generation
uv run cascade --help
uv run cascade discovery-check --json
uv run cascade status --json
```

The examples below use `cascade` from that environment (`uv run cascade` works
too). The training extras are needed for local model experiments. Generation,
quick verification, public status and preflight do not rent a GPU. Local
training uses the selected machine and can still take time.

Use one network consistently: pass `--chain-toml chain.testnet.toml` and
`--network test` wherever those options are supported (`--help` lists them).
Funding and lane-queue commands without those flags use the selected intake;
choose the testnet intake rather than sending to the mainnet URL.
Check `data.network`, `fresh`, and each source's freshness. Missing queues are
unknown, never empty. `ready_for_training` confirms the Lane-A init only; it
does not grant B/C admission.

`discovery-check` tests the deployed feeds, current effective contract, active
queues, protocol capabilities and guide route. Exit 3 / `discovery_release_incomplete`
means an operator must complete the release. It does not publish anything.

V2 synthetic generators must emit finite float arrays `(C, L)` with **exactly 32 channels per yield**. One-dimensional and 1–31-channel yields are rejected. Read the effective policy for length and resource limits.

## Lane A: improve a generator

```bash
cascade init ./my-a --lane a --json
cascade verify ./my-a --quick --json
huggingface-cli download Tensor-Link/cascade-eval-pool --repo-type dataset \
  --include "snapshots/2026-10-31-block-9388800/*" --local-dir ./cascade-eval-pool
cascade iterate ./my-a --pool-dir ./cascade-eval-pool/snapshots/2026-10-31-block-9388800 \
  --seeds 0,1 --warm-start live --train-hours 0.01 --device cpu --json
```

`--seeds 0,1` are replicate seeds for your own A/B robustness; they are not the
live epoch's seed. `cascade status --json` publishes that under `data.seed`
(`seed_block`, `base_seed`, `training_seed`, `reproduce_with`): pass
`--seed <base_seed>` to train under exactly the init and data order the king and
every challenger of the current seed epoch were trained with. The derivation is
the trainer's own (`RoundSeeds.derive` from the seed block's hash), independent
of hotkey and role, and re-rolls only when a promotion opens a new seed epoch.

The held-out data above is the public eval pool
([Tensor-Link/cascade-eval-pool](https://huggingface.co/datasets/Tensor-Link/cascade-eval-pool)):
a lagged reveal of **retired** held-out snapshots, byte-identical to what
validators scored. Use `snapshots/<as_of>-block-<N>/` folders only (the
legacy `snapshots/<YYYY-MM-DD>/` folders through 2026-08-03 are rebuilds);
the latest is `2026-10-31-block-9388800` (3,841 series, sha256
`cb9b64d24f30fc41321058bb56583a60986a0a8e480bd5967962d21fe6896649`). Point
`--pool-dir` at one snapshot folder: it loads every `.npy` under it
recursively plus that folder's `metadata.json`, and ignores the `.tar`,
`POOL_SHA256` and `provenance.json`. Do not extract the `.tar` there. It is
an **evaluation** set: score on it, never train a generator on it. The live
private pool (TSBench-Forge only, 7 GIFT-Eval domains) is newer and never
revealed, so local scores are directional. Details:
[MINER.md](MINER.md#held-out-data-the-public-eval-pool).

`score`/`iterate` really train (the live trainer, pyramid MoE), run your
generator locally **without** the sandbox, score only on the pool you pass,
and do **not** run the public GIFT-Eval/BOOM/TIME/FEV benchmarks; those run
in the separate [benchmarks sidecar](../benchmarks/README.md) and on mainnet
can only block a private-pool win. `--train-hours 0.01` is a smoke test
(79 steps); the default is `[round] heat_train_hours` (1 h).

`--quick` runs static checks and generates two small corpora in a child with a
30-second timeout. Its digest covers only that small sample; it is **not** the
full admission corpus digest. Use it after edits. Run full `cascade verify
./my-a --json` before proposing a submission; full verification can take much longer.

`iterate` uses quick verification, then pins the live init **and the effective
era training contract** once for both generators and every seed. If either is
unknown, stale or incompatible with this CLI, it refuses instead of guessing.
Older deployments without the contract feed cannot run `--warm-start live`
through the new scoring flow. Explicit offline comparisons can use a local
checkpoint and `--at-block BLOCK` with the appropriate checked-out configuration.

For cheaper generator experiments, use Cascade MoE Base - 17.58M, 69.02M or
273.84M. Model names use total parameters. From the checkout, generate a complete local config:

```bash
python scripts/pyramid_config.py --size 17.58m --out ./chain.local-17m.toml
cascade iterate ./my-a --chain-toml ./chain.local-17m.toml --pool-dir ./heldout --seeds 0,1 --train-hours 0.01 --work-dir ./.cascade-17m --json
```

Use your installed Python environment. See [preset instructions](../deploy/presets/README.md)
and [the model recipe](MODEL.md). GPU performance is unmeasured for the small
variants; the 1.23B competition model measured ≈ 3.5 h per full leg
(23,841 steps at ~112–115 steps/min) on both 8×H100 and 8×H200 on mainnet,
2026-11-01/02. Keep both sides'
model, budget, seeds, pool and compatible init identical, with a separate history
per model. Omit `--warm-start live` for this experiment: it selects the live
competition model. Recheck promising ideas on that model before submission.
A small-model gain does not establish a live win. 56M remains unspecified.

Use `--device cuda` only on local hardware the human has authorized you to use.
The local budget above is 36 seconds of reference compute per training run,
subject to the configured wall guard; two seeds and two generators are four
runs. It is not the paid live budget. The default scoring budget is larger.

Put real held-out `.npy`/`.npz` series in `heldout/` (or use a public eval
pool snapshot as above), kept outside the generator tree. Each must be long enough for the effective context plus forecast horizon.
`metadata.json` can map a filename stem (or `archive:key` for `.npz`) to:

```json
{"energy_01": {"domain": "energy", "source": "independent-feed-01"}}
```

Use accurate domain and independent-source labels. Do not label related windows
as separate sources to manufacture confidence. The default synthetic pool is
only a regression smoke test. Keep seeds, pool, contract, init and budgets fixed
while comparing ideas. Cache keys include the effective contract, eval/generator
settings, pool contents and local checkpoint contents; a promotion or contract
change cannot reuse the old baseline.

## Lane B Model design: pull the bar

Lane B's only live slot is `arch` (Model design). The bar is the pinned
**Cascade MoE Base - 69.02M** reference (https://hub.hippius.com/cascade/laneb-reference-69m, revision
`b249ba97657d7086c35d39f3d142a87f81c52587`). Pull it, verified against the validator's pins:

```bash
cascade lane-b pull-reference --dest ./laneb-ref --json
```

It prints `reference_digest` (`f9f797cb…`, the value on verdict rows), the
stored element count (69,020,896) and the parameter cap (1.10 × that =
75,922,985). Your entry must beat this model's CRPS gain over the pinned
Chronos-3 base while the slot is vacant (a sitting design king otherwise),
scored `0.2 · live + 0.8 · public`. Rules and the entry format:
[llms-model-design.txt](../cascade/website/llms-model-design.txt).

Every crowned lane B king (code + weights) is public on the Hippius Hub and
listed in the signed `champions/lane_b/index.json`. List them, then pull the
sitting one (or `--digest D`); every file is checked against the signed index:

```bash
cascade lane-b kings --json
cascade lane-b pull-king --out ./laneb-king --json
```

The index and link format are in [LANE_B_V2.md](LANE_B_V2.md#published-kings).
The pulled `model/` code is miner-submitted, so read it before you run it.

## Lane B: improve selected expert rows

```bash
cascade init ./my-b --lane b --target energy --json
cascade verify ./my-b --quick --json
cascade lane-b test ./my-b --targets energy --base live \
  --pool-dir ./heldout --seed 0 --train-hours 0.01 --device cpu --json
```

Repeat with fixed settings over several `--seed` values. `--base live` pins the
current **trained king**, effective contract and published lane-B rules. Expert
selection uses only the local affinity contexts for each declared target, and
trains their routed-row union through the same compact-row backend as live legs.
The held-out pool needs the domain/source metadata above. Horizon targets need
the appropriate evaluation horizon ladder in the configuration.

For offline development before B opens, pass `--base /path/to/moe-checkpoint`.
With no explicit `--at-block`, this uses the checkout's configured v2 contract;
it makes no claim that v2 or B is active. A live trained king may be very large:
training fewer rows does not eliminate the frozen model's memory cost.

`data.qualification` contains per-target confidence-bound and regression checks.
The test also exercises `judge_acceptance` against this one contribution's
original base. Add `--public-project /path/to/benchmark-project` to measure the
required public guards through the production benchmark sidecar. That project
must have its benchmark data/environment prepared. Missing required guards are
reported in `public_guards_missing`, and `accepted_targets` stays empty.

Local acceptance cannot predict other pending live merges or reproduce the
private pool. Qualification alone earns nothing when acceptance is enabled;
the live warm-start acceptance must pass before rewards begin.

After human authorization, the full B workflow is:

1. Full verify; upload and commit using `cascade deploy --expert-domain ...`.
2. Wait for `cascade reveal-status HOTKEY --json` to confirm the intended reveal.
3. Run preflight with the exact ref and targets; review its limits and evidence.
4. Human authorizes `cascade lane-b fund`; the agent must not add `--yes` on its own.
5. Poll the returned `data.tracking.argv`, or `cascade status --hotkey HOTKEY
   --lane b --targets EXACT_TARGETS --ref EXACT_REF --intake INTAKE --json`,
   every 30–60 seconds with backoff. This joins execution with scientific
   progress; `cascade lane-b status` alone is the intake queue view.

### Lane B: declaring rows and suite targets

Read the effective `[lane_b]` settings from `cascade status --json` first.
Most lane B track features ship turned off; see
[MINER.md](MINER.md#lane-b-track-settings) for every key and its default.

**Suite targets.** Only while `suite_targets` is on, the targets also
include `suite:gift`, `suite:boom`, `suite:time` and `suite:fev`. A
generator that declares one must not carry any public benchmark series.
Before you suggest funding, check that the tree has no data files or numeric
literals copied from GIFT-Eval, BOOM, TIME or fev. The intake refuses such a
tree with `benchmark_series_embedded` and charges nothing. Run the same scan
locally first; it reads the tree, never runs it, and sends nothing:

```bash
cascade lane-b verify-repo ./my-b --json
```

Exit 0 means `data.contamination.result` is `clean`. Exit 1 with
`benchmark_series_embedded` names the `window_id` to remove. Exit 2 means
the scan could not run here (for example `contamination_hashset_unpinned`);
never report that as clean. Fund one suite target with
`cascade lane-b fund --target suite:gift`. In an era where the target suite
is the sentinel, the entry waits as `deferred: sentinel_target`.

**Declared rows.** To train rows you chose, rather than the trainer's ESFT
pick, the fund request carries the `X-Lane-B-Declared-Rows` header. Write
the JSON object to a file and pass it as
`cascade lane-b fund --declared-rows rows.json`; the CLI checks it with the
intake's parser, sends the header and signs the rows. A declaration the
intake would refuse exits 2 with its `declared_rows_*` code and sends
nothing. Show the human the exact file and get explicit approval before
funding. Example:

```text
X-Lane-B-Declared-Rows: {"0": [3, 17, 40, 90], "3": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25]}
```

Checklist for the agent:

1. Keys are MoE ordinals 0..6 (MoE layers in order, not block indices).
2. Rows are expert indices of that layer: `E` is 128 on ordinal 0, 256 on
   ordinals 1 and 2, and 512 on ordinals 3 to 6.
3. Under the default `min_experts_frac` / `max_experts_frac`, a declared
   layer holds 4..19 rows when `E` is 128, 8..38 rows when `E` is 256 and
   16..76 rows when `E` is 512. Recompute with `ceil(min × E)` and
   `floor(max × E)` if the effective fractions differ.
4. Rows are distinct, and at least one layer has rows.
5. The signed ref field ends in `|rows=<sha256 of the canonical rows>`; see
   [INTERFACE.md](INTERFACE.md#lane-b-declared-rows-header).

A malformed declaration is refused with a `declared_rows_*` code before
anything is charged. If the rows overlap rows another leg or pending merge
holds, the entry waits, uncharged, as `deferred: rows_held`. Poll status as
above. A `rows_held` or `sentinel_target` deferral is not a failure, so do
not re-fund or re-commit because of one.

## Lane C: test a MarketCast recipe

```bash
cascade init ./my-c --lane c --target mkt:returns --json
cascade lane-c fetch-base --out ./timestral-base --json
cascade lane-c snapshot ./my-c --out ./mkt-train --json
cascade lane-c snapshot ./my-c --evaluation --days 7 --out ./mkt-heldout --json
cascade lane-c test ./my-c --target mkt:returns --base-dir ./timestral-base \
  --train-snapshot ./mkt-train --eval-snapshot ./mkt-heldout \
  --train-hours 0.01 --seed 0 --device cpu --json
```

The starter uses embargoed dates and a small recipe. The data commands download
public bars without credentials; they can take time and upstream history may be
unavailable. Use only supported assets, sources and ranges. Snapshots are
digest-checked local research data, not validator-signed evidence.

The test rejects overlapping snapshots, checks that the training snapshot lies
inside the recipe dates, verifies the base's weight digest before loading, then
uses the production sampler, fine-tuning function and MarketCast verdict. It
compares the fine-tune with the untouched pinned base on later windows, including
coverage/tail gates. Repeat over fixed seeds/settings. `confirmation=not_tested`
is intentional: a later live settlement must confirm the entry for a paid slot.

A recipe may also ship a root `train.py` with any of seven optional training hooks
(`param_groups`, `optimizer`, `mask`, `forward`, `loss`, `on_step`, `on_end`; see
[MINER.md](MINER.md#optional-trainpy-your-own-training-code-dec-ca-0069)). It runs only in the trainer's sealed GPU child, when the
operator enables train hooks (on for mainnet since 2026-12-12). `lane-c test` refuses such a tree; `lane-c check`
validates it statically.

A short generic example: train on the scored forecast, and pull the weights
toward the base with an L2 penalty.

```python
# train.py
def forward(fwd, context, steps, past, known, info):
    return info["eval_forward"](context, steps, past, known)   # train = eval

def loss(pred, target, context, info):
    base = info["metrics"]["quantile_loss"](pred, target, context, info["levels"],
                                            (1.0,) * len(info["levels"]), 0.0)
    return base + 1e-4 * loss.anchor()

def param_groups(model, info):
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    start = info["base_params"]
    loss.anchor = lambda: sum(((p - start[n]) ** 2).sum() for n, p in named if n in start)
    return [{"params": [p for _, p in named]}]
```

Without code, `optimizer.decay_to: "base"` gives the decoupled form of the same
pull, and `optimizer.accum_steps` averages several batches (each its own suite
and horizon) per optimizer step.

Local tests can run before activation. The `check`, upload, commitment and
funding commands still enforce the selected configuration's admission rules.
When activated, the human-authorized workflow is:

```text
lane-c check → lane-c upload → lane-c commit → reveal-status → preflight
→ human-authorized lane-c fund → exact-entry status → judge → confirm → paid slot
```

Use the returned `data.tracking.argv`, or `cascade status --hotkey HOTKEY
--lane c --target mkt:returns --ref EXACT_REF --intake INTAKE --json`, to join
queue progress with forward judging and confirmation. `cascade lane-c status`
alone reads the intake queue.

`cascade lane-c upload ./my-c --target mkt:returns --hub-repo NAMESPACE/NAME`
returns the immutable `data.ref` without committing or funding. Pass that exact
ref to `lane-c commit` (with `--repo-dir ./my-c`) and, once revealed, funding.
Uploading publishes the recipe to the registry; it is not part of the offline
agent loop and requires the human's authorization. Never upload keys or data.

## Lane D: train and submit open weights

Lane D (armed by the step 2 launch overlay, at 9586800 if it locks in,
otherwise at a later era start) takes a trained
`cascade_pyramid` checkpoint, not a generator. The human trains it on their
own hardware, with any data or recipe; the agent can prepare and check the
entry locally. The full guide is [LANE_D.md](LANE_D.md).

1. Read `cascade status --json` (`lanes.d`) and confirm lane D is active and
   which contexts are armed.
2. `cascade lane-d export ./trained --out ./entry` writes the four-file entry
   (BF16 weights, the repo's `model.py` / `forecast_wrapper.py` bytes) and
   prints its digest. `cascade lane-d verify ./entry` runs the ingest guards
   locally; both are offline and free.
3. `cascade lane-d submit` uploads to the private vault, and
   `cascade lane-d ready` attests the licence and commits on chain with an
   immediate reveal. Both need the human's explicit authorization: the upload
   is a submission and the commit replaces the hotkey's lane A pointer, so
   use a dedicated hotkey.
4. Track the entry with `cascade lane-d status https://<intake> --hotkey <ss58>`;
   a skip carries a typed reason (FAQ in [LANE_D.md](LANE_D.md#lane-d-faq)).

Local scores on the revealed public pool overstate forward gains. Lane D
judges up to 5000 live windows per settlement, all unseen (targets that
reached our data after both models were committed), plus 5000 public
windows, and a model trained or tuned on revealed snapshots can
look better locally than it will forward. Treat a local gain as directional,
never as a predicted crown, and never tune on the eval pool.

## Preflight and human review

```bash
cascade preflight ./my-a --lane a --hotkey PUBLIC_SS58 \
  --max-price 1.00 --max-spend 5.00 --json
```

For B/C add `--targets` and the appropriate `--lane`. Before funding an existing
commitment, include `--ref EXACT_IMMUTABLE_REF` to check its revealed identity.
Preflight checks fresh rules, activation, target limits, B's routing gate,
checkpoint/contract or C's pinned base, a quick local validation, the hotkey's
registration/reveal, lifetime submission telemetry and cross-lane queue state.
It never opens a wallet or sends a write request. Unknown evidence blocks
`ready_to_propose`; a pass is permission to present the proposal, not spend.

Its price and total budget are **review inputs**, not a GPU quote or reservation.
Standard A/B/C funding supports an hourly `--max-price` with an explicit GPU.
Lane A `fund` also takes a total `--max-total-spend` budget, enforced before
every rent (never by killing a running leg; a Lium key budget is the hard
backstop). The preflight's `--max-spend` is a review input only. Direct-MoE
funding has a separate total-cap mechanism. Review the live wall, GPU count,
CPU preparation and any extra time before authorizing a paid action.

One hotkey holds one chain commitment. Committing B or C replaces its prior
lane's commitment and can supersede a queued entry. Never switch lanes while
an existing leg is active without an explicit human decision.

Present the local results, seeds/settings, init/base, contract digest, exact
targets/ref, failed/unknown preflight checks and proposed spending limit to the
human. Submission, reveal commitment, publication and funding need explicit
authorization under [AGENTS.md](../AGENTS.md). Never print credentials or put
them on command lines. No command here updates or executes remote CLI code.

## Compute provider and credentials

Rolling A/B/C funding supports Lium, Shadeform, Vast.ai and Runpod. The default reads
`LIUM_API_KEY`; alternatively repeat `--provider-key-env lium=LIUM_API_KEY`
and `--provider-key-env shadeform=SHADEFORM_API_KEY` (or `vast=VAST_API_KEY`) in fallback order. One key
per provider is supported. The explicit list replaces the default. Keys come
from the human's environment; arguments contain variable names only. Respect
`--yes` consent and GPU/price caps. `cascade credentials` replaces the list
without queuing work. Provider selection is checked before create; an uncertain
create never authorizes a second rental. Discover deployed support through
`cascade status --json` (`compute.rolling_providers`); intake and trainer must
both be upgraded. Runpod uses `--provider-key-env runpod=RUNPOD_API_KEY`;
price-capped creates are refused, and its uncapped chosen-GPU path needs explicit
human authorization. Inspect `compute.spending_controls`: Cascade does not
verify a key's remaining budget. The [spending-control table](MINER.md#provider-budgets-and-cascade-price-ceilings)
distinguishes Lium key budgets, Shadeform instance thresholds and unconfirmed
hard key limits for Vast/Runpod. A preflight total is not an enforced cap.

The `cascade direct deposit-key --provider vast|runpod` command belongs to
the separate experimental direct runtime. Live activation is refused
in this release; accepting a key deposit does not open it for mining. The
[miner key guide](MINER.md#compute-provider-keys) covers provider permissions,
environment variables, exact deposit commands and API-key versus SSH-key roles.
Key custody and paid actions require the human's authorization. Agents must
not create, print or inspect keys to follow these instructions.

## Track one submission after funding

Each successful submit/fund response includes `data.tracking.argv`, an anonymous
read-only command bound to the hotkey, lane, immutable ref and B/C targets.
Poll it every 30–60 seconds with backoff:

```bash
cascade status --hotkey PUBLIC_SS58 --lane a --ref IMMUTABLE_REF \
  --intake https://YOUR_INTAKE --json
```

Read `data.submissions[]`: `status`, `observed.phase`, `freshness`,
`phase_age_seconds`, `observed.phase_history`, `observed.requeues`,
`retry_at`, `auto_retry`, `action_required`, and `next_action`.
For B/C add `--targets` (or `--target`) to distinguish different commitments
using the same generator ref. Preserve the exact ref/targets when polling.

Eligible queued/requeued entries carry forward automatically while their funding,
commitment and lane rules remain valid; a particular round is not reserved.
Do not resubmit or fund again just because a boundary passed. A queue target
is an estimate, and reveal-order position is not a GPU ETA. Public pending
reveals remain redacted: `not_found` is not proof of a rejected or lost entry;
inspect the funding receipt and `cascade reveal-status` before proposing action.

An `in_flight` legacy entry can be preparing data or waiting for compute;
only explicit stage evidence is labelled. A phase timestamp records its last
change, not a worker heartbeat. Missing/stale data returns exit 3 and an unknown
current state. `done` means queue work was consumed, not that it won, merged or
earned a reward. Read signed verdict/acceptance/confirmation reports separately.

Humans can append `--watch` instead of `--json` and stop with Ctrl-C. Agents
must poll single JSON snapshots; `--watch --json` is refused to preserve the
one-document output contract. Watching never funds, submits or opens a wallet.

The execution stage and `evaluation` are separate observations:

| Lane | Execution and scientific progress | Result evidence |
|---|---|---|
| A | Admission → data preparation → GPU provisioning → training → harvest → settlement | `cascade duel --hotkey HOTKEY --history --json`; queue `done` does not establish a win. A private-pool win can still be blocked by the public benchmark check: read `bench_gate` / `bench_datasets` in the same JSON ([MINER.md](MINER.md#watching-it)) |
| B | The shared execution stages, then target qualification → waiting for warm-start acceptance → accepted or rejected | `evaluation.stage` reports the exact attempt when available; qualified contributions may wait across eras for non-overlapping merge rows/target slots |
| C | The shared execution stages, then publication → forward judging → pending confirmation, deferred, dropped, confirmed or below-holder result | `evaluation.reported` names the origin and observed receipt boundary; a passing confirmation below the holder's LCB does not take its slot |

B/C scientific progress requires the matching trainer/publisher release and a
fresh lane feed, even when the intake is fresh. Old entries without an exact
attempt binding stay unknown. A new attempt of the same ref does not inherit
the old attempt's result. C retains bounded per-entry observations across
later receipts and restarts; an older receipt cannot roll back that observation.
Receipt boundaries remain visible: a historical confirmed slot is not proof of
current payment. `evaluation.reward_status=not_verified` is deliberate; this
view does not verify signatures or prove that weights were included on chain.

## Rewards and burns

<!-- cascade:rewards:summary:start -->
These are the live mainnet rules from the launch at block 9,586,800 (about 2026-11-25 22:27 UTC): the checked-in `chain.toml` plus the launch overlays `deploy/overlays/launch-20261125.pre.mainnet.toml` (step 1) and `launch-20261125.mainnet.toml` (step 2), and for the values in force now the newest checked-in signed overlay `deploy/overlays/live-seq18.mainnet.toml`. Signed overlays override `chain.toml`, and a later one can change these values; check `cascade status --json` and the signed reward records before submitting.
Percentages are shares of total emissions. A lane's pool is its budget; miners receive only the shares they earn, and the rest burns.

| From block 9,586,800 | A pool | B pool | C pool | D pool |
|---|---:|---:|---:|---:|
| Step 1 (overlay cfg-961291bc, lanes B and C) | 50% | 35% | 15% | 0% |
| Step 2 (second overlay, lane D armed) | 0% | 35% | 15% | 50% |

- **Lane A is closed to new challengers from block 9,586,800** and is finished; its final king (Cascade I) became the house entry in lane D. The intake refuses a new lane A fund or funded submit (`409 lane_ended`) and the trainer seats no new challenger. King checks and promotions are off (`[v2] reign_warm_start_blocks = 0`), so the lane A king is frozen as the reference model for lanes B and D. In step 1, A's pool pays that king its ladder share, which no longer changes; the rest of A burns.
- **Lane D:** the launch's step 2 armed lane D; it is armed from block 9,590,400. D takes its 50% from lane A. At lane D genesis the house entry (the frozen lane A king) holds the lane D throne and D's share stays with the lane A king until the first miner is crowned lane D king. Then D's pool pays its court 80/15/5 (king, then the two previous kings). The crown bar is fixed at 3% live (the signed overlays set `d_margin = d_margin_start`; read `crown_bar` / `params.d_margin` in the signed report); the `chain.toml` template's 3% falling to 1% over 32 settlements is not live. A crown must also pass the drawn public-benchmark gate. The public-half weight was 0 (live-only) at launch; a later signed overlay set it to 0.8, so live and public are scored 20/80. The embargo was 24 h at launch and 48 h from block 9,619,200 (signed overlay seq 9); signed overlay seq 13 (block 9,676,800) sets it to 0 h, and judging starts 24 h after the entry. Every live window is unseen by the entry. Since 2026-12-12 the aligned channels of a multichannel live-pool series are scored as one `(C, L)` window (`live_multichannel`). Entries revealed in the same settlement period (the same 3 h window) are judged together, as one cohort on the windows they all share, with a family-wise (max-T) LCB, and wait together until that shared set meets the floors (from 2026-12-04, #1067).
- **B (Model design):** from block 9,723,600 (signed overlay seq 14) lane B's only slot is `arch`: it pays 35% of total emissions to its holder every settlement, with no decay or expiry, until a challenger takes it; an empty slot burns. A challenger's combined live/public LCB over the pinned base model must reach 3% against the sitting design king (while the slot is vacant, against the pinned Cascade MoE Base - 69.02M reference; live since 2026-12-22, no Model training king check). Entries go through the signed intake (`/v1/lane-b-arch/`), not `cascade lane-b fund`; the expert-generator legs are not judged while `arch` is the only slot.
- **B history (expert legs, retired):** At launch the 10 expert slots each pay 3.5% of total emissions to their holder every settlement, with no decay or expiry, until a newer leg's accepted merge takes the slot. Qualification is unpaid: pay starts only when a qualified expert is accepted into a shared era init, and the code opens a new init only at a lane A promotion. With lane A promotions off, **no lane B slot is paid under the launch config**; qualified experts wait as pending until the owner changes this. Every leg is tested on every slot: up to 4 declared targets clear at a 1% gain LCB, any other slot at 2%; one miner may hold every slot.
- **C winner:** an initial test pass is unpaid. A later confirmation must win the target slot. C's pool is divided by competition weight, then target count. The current sole competition, MarketCast, has 1 target: each full-pay slot is 15% of total emissions.
- **C full-pay duration:** MarketCast C: a flat 30 days (60 eras) for any confirmed win (`deploy/overlays/live-seq18.mainnet.toml`); the `chain.toml` template scales 5 days (10 eras) at LCB 0.01, rising linearly to 20 days (40 eras) at LCB ≥ 0.05. C uses confirmed gain; each win keeps its recorded duration. B has no tiers.
- **C progression:** C has no decay: its slot ends when the full-pay duration ends. Age starts at C confirmation. A new holder stops the old holder's pay.
- **Burn:** unpaid A, empty B slots, empty/ended C slots and inactive competition allocations go to `burn_uid`; they are not shared among other miners. An unlaunched lane has no reserved pool.
- **Check payment:** read signed reward records and on-chain weights. Queue completion, qualification and pending confirmation are not paid wins. Public status reports `reward_status=not_verified` because it does not verify payment.
<!-- cascade:rewards:summary:end -->

**Coming change to Model design (lane B) and Model training (lane D) judging.**
The switch-over will be announced; until then the rules above apply. After it,
both lanes judge the same way:

- **One public evaluation.** Lane B's public half moves to the same public
  evaluation as lane D (GIFT-Eval pretraining series plus rmisc), off
  BOOM / TIME.
- **Disguised copies.** The public half is judged only on disguised copies of
  the public windows: the named public families `tsmix` and `tirex` (from the
  Chronos TSMixup and TiRex training augmentations), plus several additional
  transformations that are not disclosed and are drawn fresh each settlement.
- **Exact targets.** Every copy takes its transformation levels from its
  history only, so the target is the exact transformed truth and the history
  carries nothing of it.
- **The duel.** The verdict is still the challenger against the king: on each
  copy the gap between their scores is measured in units of a fixed reference
  model's score on that copy (Timestral), combined with the live half, and a
  crown needs the lower confidence bound to reach 3% in both lanes.
- **A one-time retro replay.** At the switch-over past crowns are re-judged
  under this rule; kings whose crowns do not stand stop being paid.
- **What to do.** Build models that generalise rather than memorise public
  benchmark series: a memorised series does not help on a disguised copy.

Full [reward schedule](MINER.md#rewards-allocation-burn-and-progression), including the launch transition, gain tiers, decay and a complete allocation example.

## V2 rollout and compatibility reference

For the research story, start with the [competition introduction](../agent.md).
This section preserves the detailed release and participation context.

### Changes from v1

V1 centred on a single full-model generator competition with a Toto2-4M
backbone. V2 keeps the controlled competition on training data and adds a
mixture-of-experts model lineage, targeted expert contributions and separate
forward-tested applications.

| Area | V1 baseline | V2 branch |
|---|---|---|
| Main model | Toto2-4M lineage | Cascade MoE lineage, starting fresh rather than importing Toto weights |
| Ways to compete | Full-model generator challenge | Lane A full-model data, Lane B selected-expert data, Lane C eligible fine-tuning recipes |
| Accumulating progress | Shared warm-start generations | Main-model promotions plus guarded Lane B expert merges |
| Rewards | King and prior-king decay | Lane allocations, Lane A reward ladder, B acceptance-based rewards and C confirmed slots |
| Preparing data | CPU streaming in the earlier training path | Materialised CPU-generated shards for the v2 Lane A contract; generation and GPU training have separate budgets |
| Agent workflow | Verify, score, submit | Fresh contract/init discovery, lane-specific local tests, preflight and exact-submission tracking |

These describe the implementation and rollout design, not a claim that every
feature is running on the public subnet. These are the checked-in templates;
zero means off, and a nonzero block is a configured gate, not evidence that
deployment or qualification succeeded:

<!-- cascade:config-reference:start -->
| Template | V2 block | Loaded B gate | C / MarketCast blocks | Random-init eras | B pool | CPU generation |
|---|---:|---:|---|---:|---|---|
| `chain.toml` | 9399600 | 0 | 9586800 / 9586800 | 14 | 25% | enabled for shards; 90 min configured |
| `chain.testnet.toml` | 8190000 | 8190001 | 8515800 / 8515800 | 0 | 50% | off; 90 min configured |
<!-- cascade:config-reference:end -->

Testnet retains its configured launch and older economics. A nonzero B launch
names an era start; the loader uses launch + 1 for its inclusive settlement
gate because the settlement at the launch boundary belongs to the preceding
era. This applies to both networks. Deployed configuration can differ: read
fresh live status before choosing a lane or a checkpoint. The separate
**direct-MoE** protocol is guarded experimental work, not the default A/B/C
mining path.

### Target selection and lane allocations

For B, miners choose declared targets; the current trainer selects routed
expert rows under the published limits. Arbitrary miner-selected expert IDs
are not an implemented CLI feature. Training fewer expert weights does not
remove the frozen model's GPU memory and forward-compute costs.

For C, implemented MarketCast targets include returns and volatility. Lane C
is designed to host eligible competitions, but listing a target does not open
it for mining. The pinned C base is independent of the current Lane A king.
Future architecture or masking competitions are not current mining options.

The mainnet launch allocation is **A/B/C 50/35/15** from block 9586800, then
**A/B/C/D 0/35/15/50** once the second overlay arms lane D (the table above is
the checked-in template). Those are lane pools, not guaranteed miner
payments. Gates, unfilled slots, decay, expiry and burn rules affect actual
rewards. Qualification, a completed training job and a local test pass are
all different from a paid win.

Operator release checks, feed publication and recovery are in the
[operator runbook](OPERATOR.md#bringing-it-up). CLI, intake, trainer and site
must expose compatible discovery and tracking fields; a CLI update cannot
create missing server telemetry.

The v2 channel range applies to the `values` array of every A/B yield and to any
optional synthetic generator in a C recipe. Lane C preflight verifies that
optional generator as well as the recipe. A C recipe without a generator does
not need synthetic channels; its real market inputs are a separate contract.
