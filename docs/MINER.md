# Miner guide

Choose a lane, test locally, then submit and fund only when you are ready.
You need not own a GPU for live mining: the operator rents training hardware
on your compute account. Local training experiments need suitable compute too.

| Lane | You submit | You compete for | Instructions |
|---|---|---|---|
| A (finished) | A deterministic Python generator of synthetic time series | **Finished: closed to new challengers at block 9586800**; its final king (Cascade I) became the house entry in lane D | [Steps 1–7](#1-install) (record) |
| B (Model design) | Your own model code built from `cascade_pyramid` MoE blocks plus weights (slot `arch`), through the signed intake | Beat the sitting design king (or the pinned Cascade MoE Base - 69.02M reference while the slot is vacant; live since 2026-12-22; pull it with `cascade lane-b pull-reference`) on CRPS gain over the pinned base; the one slot holds lane B's 35%. Every crowned king (code + weights) is public on the Hippius Hub: `cascade lane-b kings` lists them with links, `cascade lane-b pull-king [--digest D]` downloads one, verified against the signed `champions/lane_b/index.json` ([LANE_B_V2.md](LANE_B_V2.md#published-kings)). The expert-generator flow below is retired (not judged) | [LANE_B_V2.md](LANE_B_V2.md), [retired experts](#13-cascade-v2-and-domain-experts-lane-b) |
| C | An eligible MarketCast fine-tuning recipe (target `mkt:market`), optionally with a generator | Beat the pinned application base on future data, then confirm and take a slot | [Lane C](#what-you-submit) |
| D | A trained cascade_pyramid checkpoint (BF16 weights you trained anywhere) | Beat the lane D king by the crown bar (fixed at 3% live; read `crown_bar` / `params.d_margin` in the signed report) on up to 5000 private live windows (all unseen data) and 5000 public windows; crowned at the first verdict. Before the first miner crown the house (the final lane A king) holds the throne | [Lane D](LANE_D.md) |

**One competition brief per lane** (intent, scoring and pay numbers with a
worked example, strategies, costs, refusals, FAQ):
[lane A (finished)](MINER_LANE_A.md) · [lane B Model design](LANE_B_V2.md)
([retired experts](MINER_LANE_B.md)) ·
[lane C, MarketCast](MINER_LANE_C_MARKETCAST.md) · [lane D](MINER_LANE_D.md).
`cascade rules a|b|c|d` prints each lane's values from the checked-in
`chain.toml`; signed overlays override them on mainnet (`cascade status --json`).

The submission contract (what the code must be) is [INTERFACE.md](INTERFACE.md).
This guide is the end-to-end walkthrough.
Coding agents can follow [AGENT_MINING.md](AGENT_MINING.md) for lane starters,
bounded verification, live-contract comparisons, B/C local tests and preflight.

**Find a task:** [install](#1-install) · [local checks](#3-verify-and-score-locally)
· [submit A](#5-submit) · [provider keys](#compute-provider-keys)
· [track an entry](#watching-it) · [rewards](#rewards-allocation-burn-and-progression)
· [failures](#8-failure-classes) · [troubleshooting](#10-troubleshooting).

**Terms:** the *king* is A's current winner; a *leg* is one training run;
an *era* fixes the starting checkpoint and training rules; a *settlement*
(also called a round) judges completed work. A *warm start* is the checkpoint
used to start training, not necessarily the current king's trained model.

```
write a generator → cascade verify → cascade iterate (optional)
  → register a hotkey → cascade submit (private) or cascade deploy + cascade fund (public)
  → track cascade status --hotkey ... → read cascade duel
```

Funding and reveal make your entry eligible for admission; they do not reserve
a GPU or guarantee immediate training. Capacity, price caps, shared admission,
lane gates and the era's remaining time determine when it starts. Eligible work
carries forward automatically; a particular settlement is not guaranteed.
Use the live clock for settlement timing. Mainnet is netuid 91. The
intake is `https://submissions.cascadesub.net`.

Optional [group packing](INTERFACE.md#pack-independent-groups-in-one-yield)
lets your generator place independent groups inside one 32-channel yield.
You choose the group sizes and mix; the template percentages are examples.
It requires a contract accepting `groups`; bare arrays remain supported.

## Quickstart

Install from a checkout first (`pip install -e '.[hippius,chain]'`); see
[installation](#1-install). The examples use mainnet. Paid examples below
require your explicit decision to spend.

Read the live competition state before choosing a lane:

```bash
cascade status --json
```

This command needs no wallet. It fetches current public rules, budgets,
activation/gates, queue snapshots and the current era's warm-start init.
Check freshness and `ready_for_training`; a missing queue is not an empty
queue, and a future promotion is not today's init. Re-run before training
and at era transitions. Use `--chain-toml chain.testnet.toml` consistently
for testnet. The dashboard's `llms.txt` provides the agent workflow.
An older deployed trainer may not publish these new fields yet: treat an
unconfirmed init as unknown, and keep using signed evidence for admission.

After submitting, track that exact entry:

```bash
cascade status --hotkey YOUR_SS58 --lane a --ref IMMUTABLE_REF \
  --intake https://submissions.cascadesub.net --watch
cascade status --hotkey YOUR_SS58 --lane b --targets energy --ref IMMUTABLE_REF \
  --intake https://submissions.cascadesub.net --watch
cascade status --hotkey YOUR_SS58 --lane c --target mkt:market --ref IMMUTABLE_REF \
  --intake https://submissions.cascadesub.net --watch
```

Run the command for your lane, preserving the exact submitted ref and targets.
Successful submit/fund responses print this command for you. Agents use
`--json` instead of `--watch`, polling every 30–60 seconds.

The view separates compute admission, CPU preparation, GPU capacity, worker
startup, training dispatch, checkpoint upload and settlement waits. It shows
time since funding/stage change, the last 16 stage events, requeue count,
consumed retry attempts, backoff, target era/block and the next action.
A phase change is not a worker heartbeat and no GPU ETA is invented.

You do **not** submit again for each round. A valid queued/requeued entry remains
eligible automatically while funding, commitment and lane rules stay valid.
Infrastructure retries and recovery of work lost on the operator's side keep
their existing rules (see [training and waiting](#training-and-waiting)).
If GPU capacity stays unavailable, keep the entry and ask the operator to check
the GPU type/price cap and backlog; a successful fund request is not a rental.
`not_found` does not prove rejection: pending reveals are hidden; check
`cascade reveal-status` and the funding receipt. `done` is queue completion,
not a win, accepted merge or confirmed reward; read the signed verdicts next.
Missing/stale feeds are reported explicitly, never as an empty queue or a
healthy worker. These details require matching CLI, intake and trainer releases.

| Lane | After training |
|---|---|
| A | Track settlement, then read `cascade duel --hotkey YOUR_SS58 --history --json` for the judged result. |
| B | `evaluation.stage` distinguishes qualification, waiting for warm-start acceptance, acceptance and rejection. Qualification alone is unpaid when acceptance is enabled. |
| C | `evaluation.stage` distinguishes forward judging, pending confirmation, deferral, confirmation and rejection. Check the reported receipt boundary; a historical slot is not proof of current payment. |

This is stage tracking, not a live percentage or per-step loss display.
`training` means the worker was dispatched, not that a fresh GPU heartbeat
was observed. Use the public training logs for recorded step metrics.

```bash
pip install -e '.[hippius,chain,generation]'
cascade verify ./my-generator
btcli subnets register --netuid 91 --network finney --wallet-name w --wallet-hotkey h

export LIUM_API_KEY=sk-...                     # env only; pays for your own training leg
cascade submit ./my-generator https://submissions.cascadesub.net \
    --wallet-name w --wallet-hotkey h --label my-gen-v1 --yes
cascade queue --intake https://submissions.cascadesub.net --hotkey <your ss58>
```

Rolling A/B/C funding accepts **Lium, Shadeform, Vast.ai and Runpod API keys**, with ordered capacity fallback.
Runpod is skipped when a price ceiling applies because its on-demand adapter
cannot verify that ceiling before creating a pod. See
[compute provider keys](#compute-provider-keys) before choosing an account.

Before you fund:

- **You pay for your leg** under the published GPU/cost policy and any
  explicit choice/hourly cap. Review the effective budget before funding.
  Earlier trainer-sourced benchmarks can extend pod time; validator-sourced
  v2 A benches use the main validator's GPU instead
  ([§6](#6-what-happens-to-a-funded-entry), [§5](#your-provider-keys)).
- **A allows one judged submission per hotkey per round.** B/C use one training leg per
  revealed commitment. All lanes share the hotkey's one chain commitment;
  switching it can supersede queued work. Infrastructure failures follow the
  retry rules ([§8](#8-failure-classes)).
- **Earliest reveal gets first pick** of the GPUs that fit; entries that
  cannot start yet wait with nothing spent
  ([§6](#6-what-happens-to-a-funded-entry)).
- **Private by default**: `cascade submit` keeps your code in the operator's
  vault and publishes it only if it takes the throne ([§5](#5-submit)).
- **Every module is a `.py` file** ([§2](#2-write-a-generator)), and
  every v2 yield is a `(32, L)` array: exactly 32 channels, packed by your
  generator ([§11](#11-multichannel-generators)).

## 1. Install

**Lane A is closed to new challengers from block 9,586,800** (mainnet
launch, about 2026-11-25 22:28 UTC). The intake refuses a new lane A fund or
funded submit with `409 lane_ended` (nothing charged), and `cascade deploy` /
`cascade submit` refuse a lane A entry past the cutoff before uploading or
committing (`--allow-closed-lane-a` overrides; the entry is still not seated).
King checks and promotions stop, so the lane A king (uid 164) is frozen as the
reference for lanes B and D. Steps 1–7 below describe lane A as it ran; the
install, provider-key and tracking steps still apply to lanes B and C.

V2 ran on mainnet from **30 October 2026**: paid Lane A entries
opened at 09:00 UTC and the first v2 era started at the first era boundary
after 12:00 UTC (block 9,399,600). The paid Lane A intake refuses
commitments revealed before the 09:00 UTC opening; make a fresh one. A queued
entry is not a consumed training attempt. The one-submission-per-hotkey
rule applies per round (one 900-block settlement) when an entry is judged or
rejected for a miner-caused fault.

The earlier `[round] commit_floor_block` remains for v1 replay. V2 has its own
`[v2] commit_from_block`, resolved from the opening's finalized timestamp.
Inspect `golive.commit_from_block` and `golive.admission_state` in fresh
`cascade status --json`. `v2_submissions_not_open` means wait for the opening;
`v2_commit_before_open` needs a fresh reveal; `launch_rules_unavailable` is a
retryable chain-read failure (CLI exit 3).

### CPU generation libraries

The `generation` extra includes NumPy, SciPy, pandas, PyArrow, torch, networkx,
numba, scikit-learn, statsmodels and gpytorch. Bootstrap installs the frozen
`uv.lock` and runs `scripts/check_generation_runtime.py`, which imports every
library and prints its installed version before miner code runs. A missing
library fails provisioning rather than rejecting the generator. Generator
requirements still need allowlisted, hash-locked dependencies. Deployment of
the qualified CPU image is an operator release step.

Use a patched installer: uv >=0.13.4, or pip >=26.2.2 with a patched OS CA
store. This checkout requires certifi >=2026.10.19. After installing, run
`python scripts/check_tls_trust.py` with the same interpreter as the CLI.
See [TLS setup and worker rollout](OPERATOR.md#tls-trust-and-the-october-2026-emudhra-incident)
if the check fails; never bypass certificate verification.

```bash
git clone --branch cascade-v2 https://github.com/TensorLink-AI/cascade && cd cascade
pip install -e '.[hippius,chain]'
```

Use this repo's pinned environment to commit on-chain (`bittensor==11.3.0`)
and commit with `cascade submit` / `cascade deploy`, which seal the pointer in
the encoding validators decode. **Never hand-roll the reveal with
`bittensor.timelock.encrypt`** (or another SDK line's helper): it seals raw
UTF-8 without the SCALE length prefix the subnet's decoder strips, so your
commit lands but you are silently skipped every round. Reveals written from
the previous 10.5 environment still decode.

## 2. Write a generator

Start from a shipped example and edit:

```bash
cp -r scripts/example_generator my-generator      # minimal trend + seasonal + AR(1)
# a richer reference: base_generator/
```

Your repo must contain:

```
generator.py        # class Generator(DataGenerator)
config.json         # any JSON your generator reads
requirements.txt    # hash-locked deps from the allowlist (numpy, scipy, torch, …)
```

Rules that matter:

- **Deterministic.** `generate()` must be a pure function of the `seed` given
  to `__init__`. Seed every RNG from it; never use `hash()`, wall-clock, or the
  network. Two runs at one seed must produce byte-identical corpora.
- **Allowlisted imports only.** `socket`, `subprocess`, `pickle`,
  `multiprocessing` and friends are blocked (`chain.toml [static_guard]`) in
  EVERY `.py` in your tree and in any source you pack into a string constant
  (plain, base64, zlib, hex — packed modules are unpacked and scanned the
  same way). Compiled or native modules (`.so`, `.pyd`, `.pyc`, …) are
  rejected outright: generators are source-only.
- **Every module is a file.** Ship each sub-generator as a `.py` in your tree
  and import it; never keep code in a string constant and `exec` it. A
  string constant that decodes to Python *code* (definitions or imports, in
  any encoding the scanner knows) can be refused at admission
  (`[static_guard] packed_sources = "reject"`), and that rejection spends
  your hotkey. Data that merely parses (a JSON blob, a literal) is fine; a
  flush-left docstring example that imports is not. Examples in
  [§11](#code-in-strings-is-rejected).
- **Series shape.** V2 requires finite float arrays `(C, L)` with **C = 32**
  on every yield. One-dimensional and 1–31-channel yields are rejected.
  Historical v1 accepted `(L,)` or `(C, L)`. The earlier contract uses
  `64 ≤ L ≤ 4096` and `C ≤ 32`; v2 shard generation can publish different
  length limits. Read the live policy and [interface](INTERFACE.md).
- **Speed matters.** Streaming generation shares the training wall; configured
  shard generation has its own CPU window before GPU training. A slow generator
  can exhaust either budget. Pin BLAS to one thread, prefer shorter
  series for dense covariance GP draws (factorization scales cubically), and use a
  relative-jitter Cholesky instead of SVD fallbacks. Details in
  [INTERFACE.md](INTERFACE.md#compute-heavy-priors-gp--kernel-families).
- **Numerics.** Series with extreme magnitudes can make training diverge. A
  leg whose loss goes non-finite is rejected as your fault and your submission
  is spent. Keep values in a sane float32 range.

A v2 `(C, L)` yield is one series with **32 channels, optionally packed into independent groups**. The rules are
in [INTERFACE.md](INTERFACE.md#multivariate-series); a worked example with
billing numbers is [§11](#11-multichannel-generators).

## 3. Verify and score locally

`cascade verify` checks layout, allowed imports, hash-locked dependencies and
deterministic output against the selected configuration:

```bash
cascade verify ./my-generator --live
# → OK: full local verification passed under the selected generator policy.
#     corpus_digest (seed=0): …  [deterministic]
```

`--live` requires fresh discovery and selects the deployed CPU-tier memory
and length bounds with the training contract. Offline checks without
`--at-block` apply both the pre-v2 and v2 rules (exactly 32 channels, the stricter
length and memory limits), so a pass holds either side of the launch; use
`--at-block BLOCK` for a particular configured era. V2 shards permit
8,064-point series within the published limit (verify those with `--live`);
pre-v2 retains its earlier limits. Runtime verification uses bounded sandbox children.
Unavailable network isolation is a failed check, not a successful fallback.

A pass does not check chain registration, reveal, funding, duplicates against
other submissions, full-scale generation throughput or training stability.
Use fresh discovery and `cascade preflight` as well; the live trainer and
validator still decide admission and the result.

The packed-source check follows the `[static_guard]` of the `chain.toml` it
loads. **Mainnet rejects packed sources**: the deployed config sets
`packed_sources = "reject"` from block 9,169,200, while the checked-in
`chain.toml` still defaults to `"scan"`. To check against the strict rule
offline, point verify at the testnet file, which also sets `"reject"`:
`cascade verify ./my-generator --chain-toml chain.testnet.toml`.

Use `cascade verify ./my-generator --quick --json` after edits for two small
deterministic corpora with a 30-second timeout. A quick pass is not full admission
verification; retain the full check before submission.

`cascade score` trains the fixed model on your data at a cheap budget and
scores it on a pool you control. Needs the `[train]` extra and ideally a GPU.
What it does and does not do (`cascade/miner/score.py`):

- **It really trains**, with the same trainer as live legs (`Toto2Trainer`,
  which hands the v2 contract to the pyramid MoE trainer), from random init
  or the init named by `--warm-start`.
- **Budget = `--train-hours`**, default `[round] heat_train_hours` (1 h).
  The step count is the full leg's 23,841 steps scaled by
  `train_hours / 3` (the contract's `target_train_hours`), and the run also
  stops after that many hours of wall time (never less than 900 s). The
  `--train-hours 0.01` examples in this guide (79 steps) are smoke tests,
  not a meaningful comparison.
- **Your generator runs locally without the sandbox**, as your own trusted
  code. Do not point it at someone else's generator.
- **It scores only on the pool you pass**: `--pool-dir`, else `--pool`
  (a Hub ref), else a small offline synthetic sample that only catches
  gross regressions.
- **It does not run the public benchmarks** (GIFT-Eval, BOOM, TIME, FEV).
  Those run in the separate `benchmarks/` sidecar; see
  [benchmarks/README.md](../benchmarks/README.md) to run it on a checkpoint.
  On mainnet they are a gate that can only block a private-pool win
  ([§7](#7-how-the-verdict-works)).

#### Held-out data: the public eval pool

Score against real held-out data from
[Tensor-Link/cascade-eval-pool](https://huggingface.co/datasets/Tensor-Link/cascade-eval-pool):
a lagged public reveal of **retired** held-out eval pool snapshots,
byte-identical to what validators scored. Each
`snapshots/<as_of>-block-<N>/` folder contains:

| File | What it is |
|---|---|
| `block-<N>.tar` | the exact tar validators scored |
| `POOL_SHA256` | its sha256 (matches receipts and the publisher index) |
| `<series_id>.npy` | the same series, unpacked (folders revealed before 2026-11-24 only; for newer folders run `tar -xf block-<N>.tar` in the folder, or use `--pool-hf`) |
| `metadata.json` | `{series_id: {freq, seasonal_period, domain, source, …}}` |
| `provenance.json` | the build configuration recorded at publish time |

The latest revealed snapshot is `snapshots/2026-10-31-block-9388800`
(3,841 series, sha256
`cb9b64d24f30fc41321058bb56583a60986a0a8e480bd5967962d21fe6896649`). Use the
`-block-<N>` folders: the legacy `snapshots/<YYYY-MM-DD>/` folders (through
2026-08-03) are rebuilds, not byte mirrors. Every `metadata.json` entry
carries a `source` field (recent snapshots also `domain` and
`source_family`); older and legacy snapshots can include sources that are
no longer used. The mainnet private pool is built only from the
[TSBench-Forge](https://github.com/tensorlink-dev/TSBench-Forge) catalog,
labelled with the 7 GIFT-Eval domains `econ_fin`, `energy`, `healthcare`,
`nature`, `sales`, `transport` and `web_cloudops`.

```bash
huggingface-cli download Tensor-Link/cascade-eval-pool --repo-type dataset \
  --include "snapshots/2026-10-31-block-9388800/*" --local-dir ./cascade-eval-pool
cascade iterate ./my-gen --pool-dir ./cascade-eval-pool/snapshots/2026-10-31-block-9388800 \
  --warm-start live --seeds 0,1
```

`--pool-dir` loads every `*.npy`/`*.npz` under the folder, **recursively**,
and reads `metadata.json` from the folder itself
(`window_source_from_dir` in `cascade/validator/pool.py`). The `.tar`,
`POOL_SHA256` and `provenance.json` are ignored, so the snapshot folder
works as downloaded. Point it at **one** snapshot folder, not the download
root (that would merge every snapshot), and do not extract the `.tar` inside
it (that would load each series twice).

This is an **evaluation** set: use it as held-out data for scoring, never as
generator training data. The live private pool is newer and never revealed,
so a local score is directional.

Compare against the king on the same pool with the same init:

```bash
cascade iterate ./my-gen --pool-dir ./my-heldout --warm-start live --seeds 0,1
```

`cascade iterate` verifies your generator, scores it over the seeds, fetches
and scores the king the same way (cached in `.cascade-work/`, so the king
trains once per settings change) and prints the relative improvement. Every
run is logged to `.cascade-work/history.jsonl` with the best so far. Use
`--baseline DIR` to compare against your previous version instead, or
`cascade score` for a single number.

**Start small.** Cascade MoE Base - 17.58M, 69.02M and 273.84M let you test
generators before using the 1.23B competition candidate. Names use total parameters. Generate a
complete offline configuration from the checkout:

```bash
python scripts/pyramid_config.py --size 17.58m --out ./chain.local-17m.toml
cascade iterate ./my-gen --chain-toml ./chain.local-17m.toml --pool-dir ./heldout --seeds 0,1 --train-hours 0.01 --work-dir ./.cascade-17m --json
```

Run the Python command with your installed environment (for example,
`.venv/bin/python`). Other total-size choices are `69.02m`, `273.84m` and `1.23b`.
Earlier aliases `2m`, `7m`, `28m` and `120m` remain supported.
The [presets](../deploy/presets/README.md) give exact counts and the
[model specification](MODEL.md) explains the recipe. GPU memory and speed are
unmeasured for this port, except the 1.23B competition model's wall: on
mainnet (2026-11-01/02) a full 23,841-step leg ran at about 112–115 steps
per minute, ≈ 3.5 h, on both 8×H100 and 8×H200. The 56M variant remains
unspecified.

Compare candidate and baseline on the same model, budget, seeds, pool and
compatible init. Keep separate histories per model. Omit `--warm-start live`
for small-model experiments; it selects the live contract and checkpoint.
Recheck promising ideas on the live model before submitting. A small-model gain
is not a paid win, and a larger model's checkpoint cannot initialize a smaller one.

The number is directional. Validators score on a private pool you never see,
so use the local score to hill-climb, not as the verdict, and rotate your pool
so you do not overfit it. `--warm-start live` reads the current era init
and its effective training contract from fresh trainer status. Deployments
without that current contract cannot support live comparisons with this CLI.
`iterate` pins both for both generators and every seed; a changed checkpoint
or contract gets a separate score cache/history.
Without it you train from random init, which ranks generators differently.

### Retired pools, kept checkpoints and the bench preview

Three flags for local iteration (worked example:
[local iteration demo](DEMO_LOCAL_ITERATE.md)):

- `--pool-hf [latest|SNAPSHOT]` on `cascade score` / `cascade iterate` scores
  on a **retired** eval-pool snapshot from the public HF dataset
  `Tensor-Link/cascade-eval-pool`. `latest` picks the newest
  `<date>-block-<N>` folder; legacy date-only folders are rebuilds and are
  never used. The `block-<N>.tar` is checked against the folder's
  `POOL_SHA256` (download integrity, not authenticity) and scored from the
  extracted tar. It is cached by sha256 under the work directory, so a
  re-run works offline. The snapshot and sha256 are recorded in the result and
  in `history.jsonl`, and they key the iterate cache. It cannot be combined
  with `--pool-dir` or `--pool`. A retired pool is directional only. It is
  evaluation data: never train on it.
- `--keep-ckpt DIR` keeps the trained checkpoint instead of a temp directory
  (`cascade score`: DIR must be empty; `cascade iterate`: one subdirectory per
  generator, settings and seed).
- `cascade iterate --bench` (or `cascade bench CKPT_DIR --king KING_CKPT_DIR`)
  runs the [benchmark sidecar](../benchmarks/README.md) on the best candidate
  seed and the baseline at the same seed. It applies the validator's own
  bench-gate function with `[scoring] bench_gate_tolerance` and
  `bench_gate_min_win_rate` from your `--chain-toml`, and prints whether the
  public bench gate would block. Install the sidecar first with
  `uv sync --project benchmarks --frozen --extra time --extra fev` and stage
  data with `--bench-data-dir`. A suite without staged data is skipped, and the
  verdict is then reported as partial. It is a preview: the validator seeds
  the bootstrap with the round's block hash and runs the gate only after a
  private-pool win. The preview ignores `bench_gate_mode` and prints the
  configured mode; a gate set to `off` or `shadow` never blocks.

## 4. Register a hotkey

```bash
btcli wallet new-coldkey --wallet-name my-miner
btcli wallet new-hotkey  --wallet-name my-miner --wallet-hotkey gen1
btcli subnets register --netuid 91 --network finney --wallet-name my-miner --wallet-hotkey gen1
```

Testnet: `--netuid 259 --network test`. For Lane A, a hotkey is spent once its
submission is judged in a duel or fails through its own fault, for the rest
of that round; it may submit again from the next round. B/C have separate
per-commitment rules and do not consume the A submission.

## 5. Submit

Two paths. Both end with a funded entry in the queue.

### Private (recommended): `cascade submit`

Your code goes straight to the operator's private vault. It is never
published unless it takes the throne.

```bash
export LIUM_API_KEY=sk-...            # env only, never an argument
cascade submit ./my-generator https://submissions.cascadesub.net \
    --wallet-name my-miner --wallet-hotkey gen1 --label my-gen-v3 --yes
# → verifies, ZIPs, stores privately, commits vault/direct@sha256:… on-chain,
#   funds the leg; it queues when the reveal lands
```

`--yes` confirms the spend: with a key set, submit refuses without it (exit
5) and sends nothing. Flags: `--no-fund` (fund later), `--no-commit` (print the chain payload only),
`--reveal-now` / `--next-epoch` / `--blocks-until-reveal N` (reveal timing).
A submit-with-key entry waits as `pending_reveal` and queues itself when the
reveal lands.

### Public: `cascade deploy` + `cascade fund`

Your code is pushed to a public Hippius Hub repo and committed on-chain, then
you fund it.

```bash
export HIPPIUS_HUB_USERNAME=... HIPPIUS_HUB_PASSWORD=...   # or HIPPIUS_HUB_TOKEN
cascade deploy ./my-generator --hub-namespace my-namespace \
    --wallet-name my-miner --wallet-hotkey gen1
export LIUM_API_KEY=sk-...
cascade fund https://submissions.cascadesub.net --ref <repo@digest> \
    --wallet-name my-miner --wallet-hotkey gen1 --label my-gen-v3 --yes
```

The Hippius project must be **public** or the trainer cannot pull it
(`generator_artifact_unreachable`). `--hub-namespace` gives each deploy a
random repo name so nobody can watch your namespace. If the Hub is down, add
`--hf-repo <ns/name>` (needs `HF_TOKEN`) to mirror to HuggingFace.

### Reveal timing

A funded entry cannot start until its commitment is **revealed**: the trainer
checks the ref against your hotkey's revealed commitment at the block the leg
starts. `submit` and `deploy` default to a timelock reveal
`[round] reveal_margin_blocks` (25 blocks, ~5 min) before the next epoch
boundary, so your code stays hidden until then and nobody can copy it ahead
of you. Confirm with `cascade reveal-status <hotkey> --watch`, and watch the
next boundary with `cascade round`. A ref that does not match your latest
reveal fails the entry as `ref_mismatch`; fund the new ref.

### Labels

`--label` attaches a display name (≤ 32 chars, `[A-Za-z0-9._-]`) that shows
beside your hotkey in `cascade queue` and the published roster. Re-funding
with a new label renames; without one keeps the old. Labels are cosmetic:
never identity, never in signed records.

### Compute provider keys

Provider support depends on the protocol, not just which adapters are in the
repository:

| Workflow | Accepted compute credentials | Setup |
|---|---|---|
| Rolling Lane A | Lium, Shadeform, Vast.ai and/or Runpod API keys | Human sets `LIUM_API_KEY`; use `cascade submit` or `cascade fund`. |
| Rolling Lane B | Lium, Shadeform, Vast.ai and/or Runpod API keys | Human sets `LIUM_API_KEY`; use `cascade lane-b fund`. |
| Rolling Lane C | Lium, Shadeform, Vast.ai and/or Runpod API keys | Human sets `LIUM_API_KEY`; use `cascade lane-c fund`. |
| Separate direct runtime | Lium, Vast.ai or RunPod API key for an offered provider | `cascade direct deposit-key`, then separate direct job funding. Experimental; live activation is refused in this release. |

The default remains `LIUM_API_KEY` (or `--lium-key-env NAME`). To use
Shadeform or Vast.ai, or allow several accounts, repeat
`--provider-key-env PROVIDER=ENV_NAME` (`lium`, `shadeform`, `vast` or `runpod`) in your
preferred order. A Vast.ai key needs only the instance read/write scopes. This explicit list replaces the default; only listed
accounts may be billed. One key per provider is supported. The human sets the
variables through their environment or secret manager; flags contain names only.

```bash
# Lium first, then Shadeform when no fitting capacity is available.
cascade fund https://submissions.cascadesub.net --ref IMMUTABLE_REF \
  --provider-key-env lium=LIUM_API_KEY --provider-key-env shadeform=SHADEFORM_API_KEY \
  --wallet-name W --wallet-hotkey H --yes

# Replace the stored list without queuing another submission or renting a pod.
cascade credentials https://submissions.cascadesub.net --ref IMMUTABLE_REF \
  --provider-key-env shadeform=SHADEFORM_API_KEY --wallet-name W --wallet-hotkey H --yes
```

The same provider flags work with `cascade submit`, `cascade lane-b fund` and
`cascade lane-c fund`. Existing GPU choices and applicable price caps still
apply. Provider fallback does not imply permission to change GPU type; that is
controlled separately by `--allow-fallback`. It is ordered capacity fallback,
not parallel rentals or round-robin spending across accounts.

Keys that cannot be queried must be fixed before another account is used: the
trainer cannot assume an inaccessible account has no live allocation. Once a
create request starts, a timeout does not trigger a second provider. The next
attempt looks for the existing pod first. Each rental retains an opaque
reference to its original credential for identity checks and teardown; replacing
the list affects future allocations. Retained credentials expire through the
vault TTL and are used to recover/stop old pods, not authorize fresh rentals.
Upgrade both intake and trainer before advertising this feature; fresh
`cascade status --json` publishes `compute.rolling_providers` when supported.

For Shadeform, the human obtains a dedicated API key with access to list instance
types, inspect/list instances, create and delete their instances. See the
[official API](https://docs.shadeform.ai/api-reference/instances/instances-create).
Shadeform uses the pinned Docker worker image and the operator's injected SSH
public key; miners do not upload an SSH private key. Keep sufficient credit in
each selected account. For Runpod use `--provider-key-env runpod=RUNPOD_API_KEY`.
An hourly or estimated-leg cap prevents a Runpod create. Its uncapped path
requires an explicitly selected GPU with `--max-price 0`; use that only when
the human accepts the rate and has arranged appropriate account controls.
This does not establish a total-dollar cap.

### Provider budgets and Cascade price ceilings

An API key does not itself prove that a budget is configured. Cascade does
not create keys, raise budgets or verify their remaining allowance. Its
`--max-price` is an hourly price ceiling for a selected GPU.

On lane A, `cascade fund` takes `--max-total-spend USD`: a **total budget
for the submission**. It counts every pod on your key across all retries, the
successful one included. Before each rent, the operator projects your spend
so far plus the next leg (its price × the expected wall + the boot
timeout). If that would exceed the budget, no pod is rented and the entry
pauses as `paused_budget`. It is never rejected; fund again with a higher
budget to resume. The budget is part of the signed request. A re-fund
without the flag keeps your stored budget; `--max-total-spend 0` clears it.

A leg already running is **never** killed for an overrun, so set a
[Lium key budget](https://docs.lium.io/pod-users/api-keys#budgets) as the
hard backstop. The queue status shows `spend_usd` / `budget_usd`, and
`miner_waste_usd` (pods that produced nothing). If waste reaches the
operator's cap the entry pauses as `paused_spend_cap`. Your submission is
kept: the operator reviews infra losses, or a re-fund resumes it.

| Provider | Documented spending control | Cascade behavior |
|---|---|---|
| Lium | [Daily, monthly and lifetime key budgets](https://docs.lium.io/pod-users/api-keys#budgets) | The human configures the key; provider enforcement applies to its rentals. Reaching the budget can delete running pods. |
| Shadeform | [Per-instance `auto_delete.spend_threshold`](https://docs.shadeform.ai/api-reference/instances/instances-create) | Applicable `funded_max_leg_cost_usd` is sent as that instance's threshold, rounded down to cents. It is not a key-wide or retry-wide cap. |
| Vast.ai | [Scoped API permissions](https://docs.vast.ai/guides/reference/api-keys) | Offer price ceilings are enforced. A hard per-key total budget has not been confirmed in the public API documentation. |
| Runpod | [Restricted API permissions](https://docs.runpod.io/get-started/credentials) | A hard per-key total budget has not been confirmed. Price-capped creates are refused; uncapped GPU selection requires explicit authorization. |

Provider controls have different scopes. Alerts, an account balance and scoped
permissions are not interchangeable with a hard spending limit. Separate keys
and providers do not share one budget. Check fresh `cascade status --json`
for `compute.spending_controls`; `key_budget_verified=false` means exactly that.
`cascade preflight --max-spend` records a proposed budget for review only.

For a human-authorized isolated direct-runtime test, create a dedicated API
key in the selected provider account:

- **Vast.ai:** use a scoped key with `instance_read`, `instance_write` and
  `misc` for the adapter's list/create/destroy/search calls. The
  [official permissions guide](https://docs.vast.ai/api-reference/permissions)
  explains scoped-key creation. Billing/user administration scopes are not
  used by this adapter.
- **RunPod:** open Credentials → API Keys → Create API Key, choose Restricted
  permissions, and allow the Pod REST read/write operations needed to create,
  inspect and delete pods. Read-only access cannot rent or tear down a pod.
  See the [official credentials guide](https://docs.runpod.io/get-started/credentials).
  This adapter does not use Serverless or AI inference endpoints.

The human loads the key into `VAST_API_KEY` or `RUNPOD_API_KEY` through their
environment or secret manager. Never paste it into a CLI flag, generator,
chat or repository. These examples assume an explicitly prepared test intake,
a registered hotkey and its matching revealed ref; they store credentials
but do not queue a job or rent compute:

```bash
cascade direct deposit-key https://YOUR_TEST_INTAKE --provider vast \
  --key-env VAST_API_KEY --ref IMMUTABLE_REF --wallet-name W --wallet-hotkey H --json
cascade direct deposit-key https://YOUR_TEST_INTAKE --provider runpod \
  --key-env RUNPOD_API_KEY --ref IMMUTABLE_REF --wallet-name W --wallet-hotkey H --json
```

Run only the command for the selected provider. `--key-env` is optional;
the default is `<PROVIDER>_API_KEY`. Repeating a deposit rotates that provider's
stored key. It does not renew a rolling A/B/C entry or select a GPU.
Direct job funding separately requires published owner configuration, an open
cohort, qualified hardware profiles, provider credentials, `--spend-cap`,
`--max-spend` and `--yes`; see `cascade direct fund --help` and the
[direct operations guide](V2_DIRECT_MOE_OPERATIONS.md). A deposit being accepted
does not establish that the direct protocol is available for live mining.

These are marketplace API keys, not SSH keys or Bittensor wallet keys. The
trainer configures its worker SSH access; miners do not send a private SSH
key with the funding command. Never revoke a rental key while its pod still
needs teardown: provider deletion uses that key too.

### Your provider keys

- Sent once, signed by your hotkey over the key hash, a timestamp and your
  ref. Always use `https://`.
- Stored in the local payer vault with a 36 h idle TTL. Withdraw forgets the
  current list; a rental's retained credential remains available for recovery
  and teardown until its lease expires. Keep the provider key valid until all
  pods using it are confirmed stopped.
- Default selection uses the cheapest fitting allowed GPU under the configured
  hourly and estimated leg-cost caps. Read fresh `cascade status --json` policy
  and the fund response for the current GPU list, wall and caps; these are not
  fixed prices. Explicit GPU choices use the miner's price cap as described below.
  Earlier trainer-sourced benchmarks can extend the rental; mainnet v2's
  validator-sourced A benchmarks use the main validator's GPU (see §6).

### Choosing your GPU (DEC-CA-0060)

Every leg trains the same token budget inside the same wall. You may still
pick which GPU type your key rents, paying more per hour to finish sooner.
Picking a type never buys more compute.

On mainnet v2 the list is **`8xH100` and `8xH200`** (deployed `[round]
funded_pod_skus`); 4× layouts and Blackwell are not offered. Prices and
measured walls are in [measured walls and prices](#measured-walls-and-prices).

```bash
cascade fund https://submissions.cascadesub.net --ref <repo@digest> \
    --wallet-name my-miner --wallet-hotkey gen1 --gpu 8xH200 --max-price 35 --yes
cascade lane-c fund https://submissions.cascadesub.net --target mkt:market \
    --ref <repo@digest> --wallet-name my-miner --wallet-hotkey gen1 --gpu L40S --yes
```

- `--gpu` must be one of `[round] funded_pod_skus`. The intake refuses any
  other type (`unknown_gpu`). It also refuses every choice on a network that
  locks one type (`funded_sku_per_leg` off).
- The operator's price caps (`funded_max_price_per_hour`,
  `funded_max_leg_cost_usd`) do **not** apply to a type you chose. Your own
  `--max-price` does: USD per hour for the whole rented pod, compared
  with the provider's listed pod price (`price_per_hour`; a listing with
  only a per-GPU price is compared at per-GPU price × the pod's GPU count).
  Without `--max-price` the operator's `funded_max_price_per_hour` applies
  to your chosen type too; `--max-price 0` is the only way to rent it
  uncapped (you accept any listed price).
- With `--allow-fallback`, the fallback type is rented under the LOWER of
  your `--max-price` and the operator caps.
- If the type is unavailable, your leg **waits** for it and requeues like any
  capacity miss: no attempt burned, nothing rented, nothing charged. That is
  the default, `allow_fallback = false`. Add `--allow-fallback` to rent the
  default type (the cheapest that fits, under the operator caps) as soon as
  your chosen type has no capacity.
- If the type has no measured full-budget wall (`funded_sku_wall_seconds`;
  for example A6000 and RTX3090), or its wall reaches the contract
  wall, the fund reply carries a `warning` and the CLI prints it. The fund
  still goes through. A leg that stops at the wall is judged on what it
  trained.
- The latest fund wins. Re-funding without `--gpu` resets the entry to the
  default type. The choice applies to the next rent, never to a pod that is
  already running.
- Your choice shows as `gpu` in `/v1/queue`, `/v1/lane-c/queue`,
  `cascade queue` and the published roster (empty means the default type).
- A layout type such as `8xH200` rents one pod with that many GPUs, and the
  leg trains data-parallel on all of them (same model as one GPU, sooner).
  Layouts rent on Lium only.

#### Measured walls and prices

| Layout | Measured wall (mainnet) | Lium $/h actually charged | Typical leg | **Plan for** |
|---|---:|---:|---:|---:|
| `8xH100` | ≈ 3.5 h | $14.40–23.20 | ~$60–95 | **up to ~$105** |
| `8xH200` | ≈ 3.5 h | $24–46 (median ~$31) | ~$125 | **up to ~$210** |

*Measured 2026-11-01/02 on mainnet:* a full v2 leg is 23,841 steps, and
legs ran at about 112–115 steps per minute on **both** 8xH100 and 8xH200,
so ≈ 3.5 h of GPU training either way. Prices are what Lium charged for
8× pods on those days, not advertised rates; they move by the hour. The
trainer's own planning walls are the deployed `funded_sku_wall_seconds`
(read them with `cascade status --json`).

- **Typical leg** = price × (wall + ~30 min boot, data and upload).
- **Plan for** = the highest hourly rate you will accept × (wall + 1 h).
  Use that number for `cascade preflight --max-spend` and for your Lium key
  budget; `--max-spend` is a review input, not an enforced total.
- A slow host can run to the 18,000 s (5 h) hard training wall, and a leg
  that fails on a bad host and reruns also bills the pod time it already
  used. Keep room for one rerun if your key's budget is tight.
- **Blackwell (B200, B300) is not available.** The training image is built
  for CUDA 12.4 (`torch==2.4.1+cu124`), which cannot run on Blackwell.

## 6. What happens to a funded entry

This sequence describes Lane A. B and C keep their separate qualification,
acceptance or forward-confirmation stages ([agent walkthrough](AGENT_MINING.md)).

1. **Admission.** The trainer considers eligible revealed entries in seniority
   order under admission limits, capacity, GPU choices/caps and the era's
   remaining time. A later entry that fits available capacity can start while
   an earlier incompatible one waits. Pending entries remain unspent; duplicate
   or invalid source can be refused before training.
2. **Data preparation.** The v2 shard contract runs the CPU generation tier
   before renting the GPU. The generation window and queue are distinct from
   GPU training; read their effective limits instead of adding a fixed wait to
   every lane. Earlier contracts can stream data during training.
   To inspect preparation, use the returned tracking command, or
   `cascade status --hotkey HOTKEY --lane a --ref REF --json`. Its
   `submissions[].generation` report separates CPU waits, generation, hashing,
   upload and verified readiness. It includes points, series, points/second,
   worker counts and stored/uploaded bytes when available. Check the report's
   own freshness and attempt binding; an old completed corpus is historical
   evidence, and `generator_ref_only` does not identify the current queue
   attempt. Shared A/B corpora use the same progress report. MarketCast C
   currently has no separate CPU-corpus generation or W&B run.
   If the operator enables a public W&B project, filter `phase:generation`
   and your `hotkey:` for CPU preparation metrics, separately from training.
   Generated corpora are private; only an observed king's configured recipe
   and samples (or full corpus) are published. Storage uses lossless float32
   compression. Preparation completion is not a forecast verdict or payment.
3. **Training and harvest.** The worker uses the pinned era contract, init and
   seeds on the payer's pod, under the applicable point budget and wall. The
   orchestrator checks and uploads the checkpoint. A stage labelled
   `in_flight` alone does not prove GPU training has begun.
4. **Settlement and judging.** A compatible completed leg enters a signed
   settlement manifest. Validators evaluate the private-pool comparison and
   apply the active gates. With validator-sourced benches, the main validator
   sweeps a pool clearer and king on its GPU, signs `bench_v/round-<id>.json`,
   and a later manifest binds the report's exact bytes. Infra/budget deferrals
   are distinct from checkpoint faults and scientific rejection.
5. **Read the result.** Queue `done` is not a win or proof of payment. Read the
   signed verdict and reward record with `cascade duel`; a target boundary is
   an estimate rather than a guaranteed settlement. Monitor the exact entry
   rather than resubmitting just because a round has passed.

For older trainer-sourced benchmark contracts, a kept payer pod can run public
sweeps at completion and operator verification supplies the signed numbers.
That path can extend rental time. Under the v2 mainnet validator-source policy,
the payer pod does not run Lane A sweeps. Public benchmark gates can affect the
verdict; they are not universally log-only telemetry.

The ~3 h grid is 900 blocks. `chain.toml` ships `[round] epoch_blocks = 3600`;
the on-chain rollover to rolling intake (DEC-CA-0045) switches the grid to
`[activation] epoch_blocks_after = 900` from the rollover block. On mainnet
that rollover resolved to block 9,136,800, so the live grid is 900 blocks
(a settlement about every 3 h) and an era is 4 settlements (3,600 blocks,
about 12 h). Rounds were 24 h (7,200 blocks) only until block 8,726,400
(2026-07-29).

**Eras.** The effective configuration defines era length (mainnet's rolling
grid uses 4 settlements, approximately 12 h). Each era pins its contract and
init. Under v2 `king_ladder`, several eras can share a seed epoch and cached
king; the king normally funds its own leg. Every compatible challenger in an
era duels that cached king. A dethrone
makes your checkpoint the era king without ending the era. The king is read
from the validators' signed receipts, not the metagraph.

### Legs that cannot land in their era

A leg is judged in the era it was admitted to. A later era can use different
seeds or a different init; even when a v2 seed epoch reuses them, a completed
leg remains bound to its admitted era. The trainer fits a generator
it has seen before on its **measured** wall (last leg's duration × 1.1), so a
slow generator is admitted into the next era instead of a slot it cannot
make. A leg that still lands late is requeued the moment it finishes, with no
attempt consumed. Unless the operator has configured recovery capacity, the
retrain rents a new pod on your provider account; after three such operator-side
losses the entry pauses for the operator instead of billing you again. A generator
it has never seen is fitted on the GPU type's
estimate — keep your generator fast enough for the SKU, or expect the first
leg to be the measurement.

### Watching it

```bash
cascade status --hotkey <you> --lane a --ref IMMUTABLE_REF \
  --intake https://submissions.cascadesub.net --watch  # current stages, retries and next action
cascade queue --intake https://submissions.cascadesub.net --hotkey <you>   # live queue + last settlement's roster
cascade round                 # next-boundary countdown, latest verdict, dethrone bar, revealed submissions
cascade duel                  # the settled verdict: margin, geomeans, per-domain scores
cascade duel --hotkey <you>   # + YOUR domains: where you beat the king and by how much
cascade duel --hotkey <you> --history   # your gap vs the king per domain, per settlement
cascade duel --all-datasets   # every dataset in the public-benchmark breakdown, not just the top 5
```

`cascade duel --hotkey <you>` prints a `your domains` block: for every pool
domain (nature, energy, sales, …) the king's score, yours, the gap, and how
many windows it rests on. Negative gap = you were better there. A domain
with fewer than 30 windows is flagged — that gap is draw noise, not a
strength. `--history` turns it into one line per settlement you were judged
in, with a per-domain average at the bottom: the "am I getting better at web"
view. The website's cohort panel shows the same per-domain gaps for every
judged challenger.

`cascade duel` also prints the **public benchmark check** for the latest
judged challenger. That check can block a dethrone even after a private-pool
win (rule: [DEC-CA-0061](../decisions/DEC-CA-0061-lane-a-four-suite-strict-gate.md)).
It reads from the settled receipt and shows:

- **Overall:** a `public bench` line says whether the check passed or
  BLOCKED the dethrone, the mean win rate across the four benchmarks against
  the bar (50%), and the mean error ratio (challenger/king; below 1 = better).
- **Per benchmark:** one row each for GIFT-Eval, FEV, BOOM and TIME, weakest
  win rate first, with the task count and ratio. A row under the bar is
  marked `← below the bar`. If the bench rows were missing, it prints
  `not computed` and the reason.
- **By dataset:** within each benchmark, the five datasets that pulled the
  challenger down most (largest summed log-ratio) come first, with their
  ratio and wins/tasks. `--all-datasets` lists every dataset. These come
  from the signed per-task bench rows, so they add up to the per-benchmark
  win rates exactly.

`--json` carries the same data under `bench_gate` (the receipt's
`verdict.bench_gate_detail`) and `bench_datasets`. Reading the receipt
downloads tens of MB, so the command can take a few seconds longer than
before. The website shows a **Public benchmarks** table under each round's
verdict, and a collapsible **By dataset** section that loads only when
opened.

Every leg also streams a public JSONL training log (`logs/round-<id>/…`) with
per-step loss, throughput and `data_wait_frac`, plus a `host` record for the
pod. High `data_wait_frac` means training waited on your generator; a low
`host_bench_tokens_per_s` means the pod was slow.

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
- **A real-data consistency check.** A configurable guard
  (`disguise_real_guard`, off by default) compares the challenger with
  itself: its edge over Timestral on the disguised copies against its edge
  over Timestral on the real public windows those copies were made from. A
  challenger that does clearly better on the copies than on the real windows
  can be blocked from the crown in lane B (lane D only records it). The king
  plays no part in it, and the real windows add nothing to the duel's score.
- **A one-time retro replay.** At the switch-over past crowns are re-judged
  under this rule; kings whose crowns do not stand stop being paid.
- **What to do.** Build models that generalise rather than memorise public
  benchmark series: a memorised series does not help on a disguised copy.

## 7. How the verdict works

Both metrics below are forecast errors: lower is better. CRPS evaluates the
predicted distribution; MASE scales absolute error by a seasonal-naive error
scale. An LCB is a lower confidence bound: the conservative end of the
estimated improvement used for the pass/fail test.

- **Metric.** Geometric mean of CRPS and MASE over the private windows, on a
  horizon ladder of 64 / 256 / 720 steps.
- **Dethrone rule.** The paired-bootstrap lower confidence bound of your
  advantage over the king must clear the dethrone margin. The margin is
  priced against the improvement over the shared init, is highest against a
  fresh king and decays with the king's tenure (counted in blocks) to a floor
  that never reaches zero. With several challengers in one settlement, a
  cohort-wide correction keeps the king's false-dethrone risk fixed.
  `cascade round` prints the live bar; each receipt records the rule it was
  judged under.
- **Per-domain breakdown.** The verdict is the POOLED statistic over every
  window; the receipt also records the same geomean per pool domain for the
  king and for each challenger (`per_domain` / `cohort_per_domain`), so you
  can see which domains you beat the king in and by how much. Display only:
  domain gaps are diagnostic, not separate A pass/fail gates. Gains and losses
  contribute to the pooled statistic; winning one domain does not by itself
  qualify a challenger.
- **Public bench gate (v2, DEC-CA-0061 rule v2).** A private-pool win is
  then checked on GIFT-Eval, BOOM, TIME and FEV, one benchmark task at a
  time, against the king. It can only block a win. You pass when all three
  hold: (1) on average you are better (the geomean of your CRPS and MASE
  ratios to the king's, each suite weighing the same, is below 1); (2) no
  suite is significantly worse (its paired-bootstrap ratio bound at alpha/4
  stays at or below 1 + `[scoring] bench_gate_tolerance`, default 1 %);
  (3) you win at least `bench_gate_min_win_rate` (default half) of the tasks,
  suite-weighted, ties counting half. Being a hair worse on one number no
  longer blocks you. The receipt records the three numbers.
- **Rewards.** V2 pays the Lane A ladder and eligible B/C holders, with the
  unpaid balance burned. The older geometric court split is historical;
  use the [reward schedule below](#rewards-allocation-burn-and-progression).
- **Warm-start lineage.** Under v2 `king_ladder`, a passing king check can
  promote the king into a scheduled shared init, optionally with accepted B
  deltas. From block 9,586,800 king checks are off
  (`[v2] reign_warm_start_blocks = 0`): no promotion happens, so the init
  stays the frozen lane A king's and no B delta is merged. The historical
  top-k mixture of king and challenger checkpoints does not govern this regime. `cascade score --warm-start live` resolves the
  current effective init; an announced future promotion is not today's base.

### Rewards: allocation, burn and progression

These are the **checked-in mainnet v2 rules**, applied when their launch gates
are in force. Mainnet's v2/B/C gates are unset in the template; these numbers
are not an announcement of live activation. Signed configuration and settlement
records determine the actual rules. Testnet retains older economics and must
not be used to infer mainnet payments. Percentages below refer to the validator's
competition reward vector, not a fixed TAO/day or dollar payment.

**Mainnet launch split (block 9586800).** The signed step 1 launch overlay
(`deploy/overlays/launch-20261125.pre.mainnet.toml`) replaces the template
shares below with **A 50% / B 35% / C 15%**, and the step 2 overlay
(`launch-20261125.mainnet.toml`) arms lane D for **A 0% / B 35% / C 15% /
D 50%**. Under them a B slot is 35% / 10 = 3.5% of emissions and the
MarketCast slot is 15%. Lane D's 50% stays with the frozen lane A king (the
house) until the first miner is crowned lane D king; then D pays its court
(80/15/5). No lane B slot is paid under the launch config (see Lane B below). The per-lane guides
([A](MINER_LANE_A.md), [B](MINER_LANE_B.md), [C](MINER_LANE_C_MARKETCAST.md),
[D](MINER_LANE_D.md)) work examples at this split. The tables below are the
checked-in template and the scripted documentation check computes them.

**First allocate pools; then calculate eligible payments inside each pool.**

<!-- cascade:rewards:allocation:start -->
| Launched lanes | A pool | B pool | C pool |
|---|---:|---:|---:|
| A | 100% | 0% | 0% |
| A + C | 75% | 0% | 25% |
| A + B | 75% | 25% | 0% |
| A + B + C | 50% | 25% | 25% |
<!-- cascade:rewards:allocation:end -->

In the template C takes its 25% from A and B stays at 25%; at the launch
split C takes 15% from A and B is 35%. Before B or C
launches, it has no reserved allocation. Once a lane launches, an empty pool
or empty target slot burns rather than being reassigned to another miner.
Mainnet uses `remainder = "burn"`; do not import the optional older
`remainder = "lane_a"` policy into these calculations.

**Launch and inherited king.** Before v2, the older court rule applies unless
the separately adopted prelaunch burn is active: that policy burns 95% of the
whole vector and scales the existing miner split into the remaining 5%.
Setting the template's burn percentage alone does not activate it. At the
first settlement judging a v2 era, the inherited king/court is capped at
**5% of total emissions**, until a king is crowned by a v2 verdict. The rest
of A burns; independently earned B/C pay is unaffected by this A cap.

**Lane A after a v2 crowning.** A random-init/level-unit crowning starts the
king at **50% of A's pool**. An increment-unit crowning instead uses its
recorded confidence bound:

<!-- cascade:rewards:king-start:start -->
| Crowning LCB in increment units | Starting share of A |
|---|---:|
| ≥ 0.5 | 80% |
| ≥ 0.25 | 65% |
| ≥ 0.1 | 50% |
| ≥ 0.01 | 25% |
<!-- cascade:rewards:king-start:end -->

These LCBs use the duel's **increment units**, not a claim of 1–50% absolute
forecast-error improvement. The highest threshold met determines the start.
A passed scheduled king check adds **10 percentage points of A**, up to **95%**;
a failed check sets the ladder to **10%**. Deferral or no check leaves it
unchanged. A 50% start therefore progresses 50 → 60 → 70 → 80 → 90 → 95
on successive passes. It does not rise automatically every round or era.
The mainnet template requires 14 random-init eras; warm-start/king-check timing
also follows the reign clock and era-notice rules, rather than an automatic
reward increase when the random-init window ends.

Only the **immediate former king** can receive another **5% of A**, for
**36,000 blocks** (about five days at 12-second blocks) from dethroning, while
eligible. A later dethrone replaces this recipient. Older former kings do not
retain a v2 court payout; an absent/expired former king's share burns.
Thus, with all lanes launched, a king at 50% of A receives **25% of total**,
and an eligible former king receives **2.5% of total**. A's remaining 22.5%
of total burns. A 95%-ladder king receives 47.5% of total in that same rollout
stage; A reaches its full 50% payout only while an eligible former king also
receives its 2.5%.

A qualifying failed-key lapse substitutes **1% of A** for the king's current
ladder payout, keeping the stored ladder position. The first lapse has a
minimum six-era window (about three days on the rolling mainnet grid) and
requires recorded key recovery; a second lapse in the same reign lasts until
the reign ends. Operator-caused faults do not count as a key lapse. The
former king's eligible pay and separately earned B/C pay are not slashed.
See [key recovery](#as-the-v2-king-keep-your-key-funded-dec-ca-0055).

**Lane B: accepted expert updates.** With acceptance enabled, training,
individual qualification and waiting for a warm start earn nothing by
themselves. Committed warm-start acceptance starts the slot's pay.
There are currently **10 targets** (seven domains plus three horizons), so
under the template each slot is **25% / 10 = 2.5% of total emissions**, and
at the launch split **35% / 10 = 3.5%**. Under the launch config no B slot is
paid: committed acceptance needs a new shared init, which opens only at a
lane A promotion, and promotions are off from block 9,586,800. Qualified
updates wait as pending.
A miner can hold several slots. A rejected
update neither merges nor earns; a deferred update waits unpaid. Existing
holders keep their remaining eligible pay while replacements are pending.

**Lane C: confirmed application slots.** An initial forward-evaluation pass
is unpaid. A later confirmation must win the target slot; passing below the
holder's required bound does not earn that slot. C splits its pool by each
competition's weight over **all configured competition weights**, then equally
over that competition's target slots. With only MarketCast and its one composite
target (`mkt:market`), its full-pay slot reserves **all of C's pool**: 25% of
total emissions in the template, 15% at the launch split.
That is a slot maximum, not a promise of paying an unfilled slot. Pending,
unstarted or ended competitions do not donate their allocation to active ones.

**B/C reward progression.** B has no tiers and no decay (plan rev6.22,
owner 2026-11-24): a B slot holder is paid 100% of its slot every settlement
until it is replaced. MarketCast C records a full-pay duration from the
confirmed gain (DEC-CA-0073). Live, signed overlay seq 12 (block 9669600)
sets `full_pay_min_days` = `full_pay_max_days` = 30, so every confirmed win
pays a flat 30 days, rounded up to whole eras. (The shipped defaults are 5
days at the 0.01 gain margin rising to 20 days at a gain LCB of 0.05.) Current C
full-pay periods are:

<!-- cascade:rewards:slot-tiers:start -->
| Lane | Target gain LCB | Full-pay eras |
|---|---:|---:|
| C: confirmed MarketCast gain | 0.01 | 10 |
| C: confirmed MarketCast gain | 0.02 | 18 |
| C: confirmed MarketCast gain | 0.03 | 25 |
| C: confirmed MarketCast gain | ≥ 0.05 | 40 |
<!-- cascade:rewards:slot-tiers:end -->

A threshold of 0.05 here is a 5% lower confidence bound on the target gain;
it is a different statistic from A's increment-unit crowning LCB. Full pay
means **100% of that target's slot**, not 100% of the lane or subnet. The tier
is fixed on the recorded win; a later tier retune does not restart that win.

A C win has no decay: its slot ends (burns) when its full-pay duration
ends, unless a newer win has already replaced it. Replacement by a new
holder stops the old holder earlier. At approximately 12 hours per mainnet
era, 10 eras is approximately 5 days; blocks, not wall-clock estimates, govern.

<!-- cascade:rewards:slot-decay:start -->
B (live launch split): a held slot pays 100% of its slot (3.5% of total emissions) every settlement, with no decay and no expiry, until a newer leg's merge passes acceptance on that slot. C has no decay: its slot pays 100% for its recorded full-pay duration, then ends.
<!-- cascade:rewards:slot-decay:end -->

**B slots pay until replaced.** A B slot holder is paid **100% of its slot
every settlement, with no decay and no expiry**, for as long as it holds the
slot. A holder loses the slot only when a newer leg's merge passes acceptance
on that slot. Acceptance is judged against the init that already contains the
holder's experts, so the newer leg must improve on top of the holder. A tie or
an inconclusive result leaves the holder in place. A deregistered holder's
slot burns, and empty slots still burn. Each receipt's `lane_b_pay` record
lists every paid holder with its `merge_block`, `age` and `since_era`.

**Every slot is tested.** Every judged B leg is tested on every slot: the 7
domains, the scored horizons and, while suite targets are on, the public
suites. A slot clears when its CRPS **or** MASE gain LCB clears the bar with a
positive point gain, the other metric is non-inferior, and every guard holds
(no domain, horizon or public metric regresses). There are two bars and two
test families:

- your **declared targets** (up to `[lane_b] max_domains_per_leg`, 4) clear at
  `gain_margin` (1%). They are corrected only among themselves (a max-T
  family), so a one-target leg is a single test of its two metrics;
- every **other slot** clears at the stricter `undeclared_gain_margin` (2%),
  in its own max-T family.

Every slot a leg clears is claimable, replacing that slot's holder, so one
miner may hold every slot. The signed verdict rows list every tested slot
with its family, bar, CRPS/MASE LCBs, point gains and whether it passed.

C follows its own rule above (DEC-CA-0073). When a competition ends, `finish_full_pay` permits an existing
holder only its remaining recorded full-pay period, capped at six wind-down
eras; there is no decay tail after the end. Under `stop`, a settlement after
`until_block` pays nothing. That ended competition's unpaid allocation burns.
Admission closes at `until_block`: the intake returns `409 competition_ended`
and `cascade lane-c commit` refuses new entries. The status page and
`cascade round` expose each competition's weight, share, lifecycle state and
start/end blocks; use these alongside the reward records.

**Worked allocation example at the step 1 launch split (A 50 / B 35 / C 15),
not a measured payout.** A's king has a 60%-of-A ladder share, its immediate former king is
eligible, one B target and the MarketCast target (`mkt:market`) have full-pay
holders, and all other B slots are empty:

<!-- cascade:rewards:worked-example:start -->
| Recipient in the worked example | Share of total emissions |
|---|---:|
| A king | 30% |
| Eligible immediate former king | 2.5% |
| One full-pay B holder | 3.5% |
| One full-pay C holder (mkt:market) | 15% |
| Burn | 49% |
<!-- cascade:rewards:worked-example:end -->

The total is 100%. Burns combine A's unused ladder share, B's unused slots,
C's unused slots and later decay/expiry. They are assigned to `burn_uid`
(template: UID 0), not normalized away or shared between the remaining miners.
A missing/deregistered holder's slot also burns. An explicit all-burn override
can suppress the whole vector. Funding pays for compute; an unsuccessful
contribution has no promised emission or reimbursement of consumed GPU time.

**Follow rewards separately from compute progress.** `cascade status --hotkey
HOTKEY --lane a --ref REF --intake INTAKE --json` tracks the exact entry; add
B/C targets as appropriate. Its `evaluation.reward_status=not_verified` does
not prove a payout. Read signed `emission`, `lane_b_pay`, `lane_c_pay` and
`weights` records and on-chain weights to establish the paid share. Queue
`done`, a qualification or a pending confirmation alone cannot establish it.


## 8. Failure classes

What happens to your entry when a leg does not produce a judged checkpoint:

| class | examples | your submission |
|---|---|---|
| infrastructure | dead pod, sold-out market, rate limit, harvest transport failure | **kept**, re-queued; one bounded attempt burned (sold-out and rate limits burn nothing) |
| stall | your generator produced no series for 30 min | first time: treated as infrastructure; second time: yours |
| auth | invalid/revoked provider key, insufficient account funds, or an expired vault entry | released as `auth`; fix the key, fund again |
| payer_account | your provider account lists no rentable executor (or refuses the key on a listing) while the operator's listing shows the same GPU type under your caps | released as `payer_account` (nothing rented, no attempt consumed); fix the key's permissions / balance / account standing, fund again |
| generator | your code raised, a series failed the checks, the loss went non-finite, code packed in a string refused at admission | **spent** |
| duplicate | an exact, rename-only, embedded or private copy of an earlier commit (§9) | **spent** |
| tamper | pod replaced under the same name, checkpoint altered | **spent** |
| infeasible | refused BEFORE anything was rented: the GPU type you chose cannot run the pinned `torch==2.4.1+cu124` (`gpu_arch_unsupported`, e.g. RTX 5090 / RTX PRO 6000 / B200), your recipe does not fit the GPU's memory (`recipe_exceeds_gpu_memory`, `context_length_unfit`) or its data range cannot cut a sample (`recipe_data_range_uncuttable`) | released, **not spent**, no attempt consumed, nothing charged; fix it and fund again. The intake refuses the same cases at fund time with the same code. A refusal on OUR side (no operator GPU type runs the pinned torch, image not qualified, walls unmeasured, target disk short) waits instead, at no cost to you |
| ref_mismatch / burned / funding_expired | you re-revealed a different ref / hotkey already used this round / entry outlived the 36 h key TTL | terminal; re-fund (a burned hotkey waits for the next round, or use a fresh one) |

`cascade queue` shows the class beside a failed entry. A rate-limit streak
longer than 6 h turns terminal; raise the key's limits and fund again.

## 9. Study the competition

The king's code is public the moment it takes the throne (`champions/` on
the manifest bucket; private losers stay private forever):

```bash
cascade fetch king --out ./king          # the reigning king
cascade fetch <uid|hotkey|repo@digest>   # a public competitor
```

Copying is unrewarding by construction: the earliest commit owns its code,
and an exact or rename-only copy is dropped before it trains (a dropped copy
still spends its hotkey). You win by improving on the visible best.

What is *not* allowed is code that was never public. A private (vault)
submission stays private unless it is crowned and published. An entry whose
module — a `.py` file or a string-packed source — contains most of an
earlier, unpublished submission's module from another hotkey (identifiers
masked, so renaming changes nothing) is a `private_copy`: the earlier
commit keeps the entry and the copy is dropped like any duplicate
(`chain.toml [round] private_copy_mode`; it ships in shadow, logging
verdicts, and the owner announces before it enforces). Building on a
published king or any public Hub generator is never a private copy.

Packing does not hide anything either. A generator carried as a string
constant (plain, base64, zlib or hex) is fingerprinted like a submission of
its own: if it equals another entry's whole code — or another entry's packed
source — exactly or after renaming, that is an `embedded_token_identical` /
`embedded_rename_identical` duplicate, in either direction, and the earlier
commit keeps it (`chain.toml [round] dedup_embedded_mode`; shadow first).
The registry also holds the current king and every published champion, so a
re-wrap of the king is judged against the king.

Rotated-out eval windows are published with a lag to
[Tensor-Link/cascade-eval-pool](https://huggingface.co/datasets/Tensor-Link/cascade-eval-pool)
(layout and download in [§3](#held-out-data-the-public-eval-pool)). Use the
`snapshots/<as_of>-block-<N>/` folders to replay past verdicts locally or as
held-out scoring data, never as training data; live settlements always score
on windows that were never published.

## 10. Troubleshooting

| symptom | cause / fix |
|---|---|
| `verify` fails determinism | an unseeded RNG, `hash()`, wall-clock, set iteration order |
| `blocked_import` | banned import (the message names the file, or `packed[n]` for a string-packed module); see `chain.toml [static_guard]` |
| `packed_source` | Python code inside a string constant; move it into a `.py` file and import it ([§11](#code-in-strings-is-rejected)) |
| `binary_modules_forbidden` | a `.so`/`.pyd`/`.pyc`/… in the tree — ship source only |
| `duplicate` (`embedded_*`) | a source packed into your code equals another entry's whole code or packed source (exactly, or renamed) — or yours equals someone's blob; the earlier commit keeps it |
| `duplicate` (`private_copy`) | your entry carries most of an earlier unpublished submission's module from another hotkey — only public code is yours to build on |
| `requirement_not_hash_locked` | every `requirements.txt` line needs `--hash=sha256:…`, allowlisted packages only |
| `403 not_registered` | register the hotkey first |
| `403 not_revealed` | the ref is not a revealed commitment for this hotkey; wait for the reveal, then fund |
| `400 bad_label` | label too long or has characters outside `[A-Za-z0-9._-]` |
| `generator_artifact_unreachable` | your Hippius project is private; make it public |
| funded but never started | not yet revealed, waiting for the next era's pre-train window, or no fitting executor under the price caps; you wait unspent |
| `failed [generator]` | your code failed on the pod or training diverged; check the training log, fix, submit from a fresh hotkey |
| `failed [rate_limited]` | your provider key was rate-limited for 6 h; raise limits, fund again |
| `failed [payer_account]` | your provider account lists nothing while the marketplace has your GPU type (the trainer compares your listing with its own under your caps, several polls apart); check the key's permissions and the account's balance/standing, fund again — nothing was rented |
| loses every duel | the pool is broad real-world data; broaden the generator's patterns rather than fitting one shape. `cascade duel --hotkey <you>` shows which domains you lost and by how much; `--history` shows whether that is changing |

## 11. Multichannel generators

A worked 32-channel submission: what width costs, the layout, what the
packed-source scan refuses, and a checklist. The rules themselves are in
[INTERFACE.md](INTERFACE.md#multivariate-series). A leg trains, settles and
is audited under the billing rule of the era it started in.

### What a channel costs

**Mainnet v2 Lane A** (`[v2.training]`) has a fixed step budget: 23,841
optimizer steps, each 16 series × 32 channels at context 4096
(`batch_size = 512` counted in `"sequences"`), ≈ 50B points. Every yield is
exactly 32 channels, so width is not a choice and costs nothing extra; what
you control is what the 32 rows contain. The pre-v2 contract
(`[training]`) used `budget_denomination = "series_points"`: a `(C, L)`
series cost `L` budget points. Under any contract the wall can stop a slow
run early.
The [interface reference](INTERFACE.md#which-limits-apply) distinguishes the
templates and the CPU shard tier's length limit.

For comparison, the optional `points+mv20` policy bills a `(C, L)` series as:

```
C == 1:   L points
C >  1:   ceil(C × L × 100 / 120) points
```

Under that optional rule the bonus is 20% whatever `C`, and every channel is
billed. The contract's wall still applies. These are worked examples of
`points+mv20`, not the checked-in mainnet default, at `L = 1024`:

| yield shape | values (tokens) | billed points | tokens per point |
|---|---|---|---|
| `(32, 1024)` | 32 768 | 27 307 | 1.20 |

For this optional rule, the budget is still measured in points. Earlier
throughput-based contracts derive it from training hours and reference speed;
the pyramid recipe uses its explicit update budget. The current v2 width is
32 channels. The optional bonus concerns budget accounting;
it does not relax the requirement for exactly 32 channels.

Two things the rule does not do:

- It does not make a duplicated or junk second channel free. Every channel is
  billed under this rule, and extra channels use GPU time under either rule.
  A duplicate channel supplies no new signal.
- It does not by itself teach the model cross-channel structure. Only coupled
  channels do that. In v2 you must fill 32 rows either way: put channels that
  genuinely depend on each other in one group, and pack independent series as
  separate `groups` rather than pretending they are coupled.

### Layout: one generator, many modules, every module a file

You can compose your corpus from as many sub-generators as you like. The only
rule is that each one is a `.py` file in the tree that `generator.py` imports.
A minimal eight-channel submission, built from four coupled pairs:

```
my-mv-generator/
├── generator.py        # class Generator(DataGenerator): combines four driver/responder pairs
├── channel_a.py        # sub-generator: the driver channel
├── channel_b.py        # sub-generator: a channel that depends on A with a lag
├── config.json         # anything your generator reads (lengths, mix, lags)
└── requirements.txt    # hash-locked, allowlisted deps (numpy, …)
```

`channel_a.py`, a driver series (trend + seasonality + AR(1) noise):

```python
from __future__ import annotations

import numpy as np


def driver(rng: np.random.Generator, length: int) -> np.ndarray:
    t = np.arange(length, dtype=np.float64)
    x = rng.normal(0.0, 1.0) + rng.normal(0.0, 0.01) * t
    period = float(rng.choice([7, 12, 24, 30]))
    x += rng.uniform(0.2, 2.0) * np.sin(2.0 * np.pi * t / period + rng.uniform(0.0, 2.0 * np.pi))
    phi, sigma = rng.uniform(0.0, 0.8), rng.uniform(0.1, 0.5)
    noise = np.empty(length)
    noise[0] = rng.normal(0.0, sigma)
    for i in range(1, length):
        noise[i] = phi * noise[i - 1] + rng.normal(0.0, sigma)
    return x + noise
```

`channel_b.py`, a channel that responds to A after a lag, plus its own noise.
This is the point of stacking: B is not predictable from its own past alone,
so a model that attends across channels gains something:

```python
from __future__ import annotations

import numpy as np


def responder(rng: np.random.Generator, a: np.ndarray, lag: int) -> np.ndarray:
    gain = rng.uniform(0.5, 1.5)
    b = np.empty_like(a)
    b[:lag] = rng.normal(0.0, 0.3, size=lag)
    b[lag:] = gain * a[:-lag] + rng.normal(0.0, 0.3, size=a.size - lag)
    return b
```

`generator.py`, the class the trainer loads. It yields `(32, L)` arrays:

```python
from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from cascade.interface import DataGenerator

from channel_a import driver
from channel_b import responder


class Generator(DataGenerator):
    def __init__(self, config_dir: str, *, seed: int) -> None:
        cfg_path = Path(config_dir) / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
        self._seed = int(seed)
        self._min_len = int(cfg.get("min_length", 256))
        self._max_len = int(cfg.get("max_length", 1024))
        self._max_lag = int(cfg.get("max_lag", 8))

    @property
    def name(self) -> str:
        return "example-32-channel-lagged"

    def generate(self, n_series: int) -> Iterator[np.ndarray]:
        rng = np.random.default_rng(self._seed)          # the ONLY source of randomness
        for _ in range(n_series):
            length = int(rng.integers(self._min_len, self._max_len + 1))
            channels = []
            for _ in range(16):
                a = driver(rng, length)
                b = responder(rng, a, lag=int(rng.integers(1, self._max_lag + 1)))
                channels.extend([a, b])
            yield np.stack(channels).astype(np.float64)  # shape (32, L)
```

Notes on the shape contract:

- A v2 yield is one series `(C, L)` with **C = 32**. Values must be finite float.
  Historical `(L,)` and narrower multichannel arrays are not valid v2 submissions.
- Every channel of a series has the same length `L`, within the effective
  length limits. Ordinary verification uses 64–4096 in the templates; the
  v2 CPU shard tier allows up to 32768.
- Eval windows carry at most 32 channels whatever your `C`, and a multichannel
  eval window scores once, its channels averaged.
- Mixing widths is not possible in v2: every yield has exactly 32 channels.
  Mix lengths and processes instead, and pack narrower processes into the 32
  rows (optionally labelled with `groups`). Billing is per yield.

### Code in strings is rejected

The scanner unpacks every string constant in every `.py` (plain text, base64,
zlib, raw deflate, hex, nested) and parses it. If it parses as Python **code**,
meaning definitions or imports, the submission can be refused at admission
with `packed_source[<depth>]` and the file name. All of these fail:

```python
# 1. a module kept as a string and exec'd
_SRC = "def make(rng, n):\n    return rng.normal(size=n)\n"
exec(_SRC)

# 2. the same module base64-encoded
_BLOB = "ZGVmIG1ha2Uocm5nLCBuKToKICAgIHJldHVybiBybmcubm9ybWFsKHNpemU9bik="
exec(base64.b64decode(_BLOB))

# 3. a flush-left docstring that reads as code
"""
import numpy as np
def helper(x): return x
"""
```

These are fine, because they are data, not code:

```python
_PARAMS = '{"periods": [7, 12, 24], "phi_max": 0.8}'     # JSON: parses as a literal
_NAMES = "trend seasonal ar1"                             # plain text
```

The reason: the duplicate screen and the public archive fingerprint the files
in your tree. Code that only exists after a decode step is invisible to both.
`cascade verify --chain-toml chain.testnet.toml` reports it as
`[static_guard] packed_source` (§3).

### Checklist before you fund

- [ ] `cascade verify` says OK and `[deterministic]`.
- [ ] Every sub-generator is a `.py` file; no `exec`, no code in strings.
- [ ] Every v2 yield is finite float `(C, L)`, **C = 32**, with `L` inside the effective limits.
- [ ] Channels of a series are genuinely coupled; a copied channel costs budget and hurts.
- [ ] One hotkey, one submission per round: a rejection at admission spends that round's.

## 12. Scripting and coding agents

Every command takes `--json` (or `CASCADE_JSON=1`): stdout carries one JSON
document (`ok`, `exit_code`, `data`, `error.code`) and progress goes to
stderr. Exit codes: 0 success, 1 rejected, 2 bad usage, 3 network, 4
registry, 5 a paid action needs `--yes`. Paid actions (`cascade fund`,
`cascade submit` with a key set, `cascade direct fund`) refuse without
`--yes`, so a script or agent cannot spend by accident. If an agent mines for
you, point it at [AGENTS.md](../AGENTS.md).

## 13. cascade v2 and domain experts (lane B)

> **Retired.** The expert-generator flow in this section is not judged while
> lane B's only slot is `arch` (Model design, live since block 9723600 via
> signed overlay seq 14). Do not fund an expert leg. Model design entries go
> through the signed intake
> (`https://submissions.cascadesub.net/v1/lane-b-arch/{submit,ready,queue}`);
> see [LANE_B_V2.md](LANE_B_V2.md) and
> [llms-model-design.txt](../cascade/website/llms-model-design.txt). The rest
> of this section describes the retired lane.

V2 starts a fresh Cascade MoE lineage under `[v2.training]`. A's generators
train the full model. B's generators train selected experts inside that model.
B opens separately from A: an activation block alone does not bypass its
measured-lineage and routing checks. Use fresh `cascade status --json`.

On mainnet, lanes B, C and D opened at block 9586800 (lane D armed from
9590400) under the launch overlay's split A 0 / B 35 / C 15 / D 50. The
[reward schedule](#rewards-allocation-burn-and-progression) explains the
template tables, slot pay and burns.

### Choose targets, not expert IDs

Declare 1–4 targets under the checked-in mainnet limit
(`[lane_b] max_domains_per_leg`). Choose from:

- Domains: `econ_fin`, `energy`, `healthcare`, `nature`, `sales`, `transport`,
  `web_cloudops`.
- Horizons: `horizon:64`, `horizon:256`, `horizon:720`; the short forms are
  `h64`, `h256`, `h720`. Testnet's empty scored-horizon list supplies no
  horizon targets.

The trainer measures which experts the king routes each target to and chooses
eligible rows. Multiple targets train the union of their selections in one
leg, with the same budget as a single-target leg. The leg is then tested on
every slot (see "Every slot is tested" above): every target that passes
claims its own slot, so one leg can hold several slots, including undeclared
ones at the stricter bar. A guard failure blocks every slot of the leg. Fund such a leg with `cascade lane-b fund ... --targets
energy,h720`, or repeat `--target` once per target (for example `--target
energy --target suite:gift` while suite targets are on). The intake and the
local check both refuse more than `max_domains_per_leg` targets. Miners do not supply expert
IDs. Domain selection uses context patches; horizon selection uses masked
forecast patches and context, never the future target values.

Rows already held by open legs, finished unsettled legs or accepted updates
waiting to enter an init are unavailable. A layer can select fewer than the
configured minimum when too few routed rows are free; no free routed row means
waiting. Mainnet also requires **200B checkpoint-bound measured training
points** and stable routing. An estimated or nominal token budget cannot open
that gate. The point unit follows the effective budget accounting.

### Test, commit and fund

Use [the agent walkthrough](AGENT_MINING.md#lane-b-improve-selected-expert-rows)
for a local training and acceptance test. After full verification and the
human's authorization:

```bash
cascade deploy ./my-gen --expert-domain energy,web_cloudops,h720 \
  --wallet-name W --wallet-hotkey H --hub-namespace NS
cascade reveal-status HOTKEY --json
cascade lane-b fund https://YOUR_INTAKE --targets energy,web_cloudops,h720 \
  --ref IMMUTABLE_REF --wallet-name W --wallet-hotkey H --yes
```

The human supplies `LIUM_API_KEY` through the environment. Targets must match
the revealed commitment exactly. The CLI validates targets and their count
before upload or commitment; do not construct the chain payload by hand.
`--gpu`, `--allow-fallback` and `--max-price` work as in
[Lane A funding](#choosing-your-gpu-dec-ca-0060). The configured B budget is
`[lane_b] leg_hours`; it is not an extra budget for each declared target.

Operator image keys (trainer-only, not overlay-settable):
- `[lane_b] pod_image = ""`: the worker image funded lane B legs rent.
- `[lane_b] worker_code_fingerprint = ""`: the code fingerprint those pods must have.
Both set or both empty; empty keeps lane B on the seed epoch's image.

A hotkey holds one chain commitment. Committing B replaces its A/C commitment
and can supersede queued work. Each revealed B commitment funds one leg;
re-funding a spent commitment returns `spent`. To make a new attempt, commit
again, wait for the new reveal and fund that commitment. This does not consume
A's per-round submission. Only one leg per hotkey can be live across A/B/C.

### Training and waiting

Only selected rows have gradients, optimizer buffers and training EMAs. The
full model still runs, including frozen experts, so a small trained subset does
not imply an equally small GPU or runtime requirement. Live metrics report
`expert_training_backend = "compact_rows"` and
`expert_trainable_param_count`. Peak memory and speed need measurement on the
actual checkpoint and hardware.

Use the fund response's `data.tracking.argv`, or:

```bash
cascade status --hotkey HOTKEY --lane b --targets energy,web_cloudops,h720 \
  --ref IMMUTABLE_REF --intake https://YOUR_INTAKE --watch
cascade lane-b status https://YOUR_INTAKE --hotkey HOTKEY --json
```

The first command joins execution with qualification/acceptance observations;
the second is the intake queue only. To withdraw while queued, use
`cascade lane-b fund` with the same identity and `--withdraw`.

Every lane B / lane C queue row carries `reason` (one plain-English line
with the fix, e.g. `waiting: no 4xA100 available on your GPU provider and
your fund allows no fallback GPU: re-fund with --allow-fallback or another
--gpu`) and `reason_code`. They come from fixed templates; the trainer's raw
error text is never published. A settled row also carries `verdict`: the
outcome, the round id and, when recorded, the LCB, bar, point gain and
margin for each target. `cascade lane-b status`, `cascade lane-c status` and
`cascade queue --intake URL --lane b|c --hotkey HOTKEY` print them and mark
your row `← you`. The dashboard shows them under "Queue (lanes B, C, D)" and
"Recent verdicts". These fields are for display only; the signed receipts
decide pay.

No capacity requeues without using an attempt or renting a pod. Other
infrastructure retries have bounded attempts. Bad source, tampering or a bad
key ends the entry under its reported error class; inspect that class before
proposing another attempt. A `stale` base or `routing_stale` result caused by
the king changing requeues as an **operator-side loss**. Work lost on our side
(a pod that never became usable, a restart, a king change) is not burned. The
trainer fails a bad pod early (readiness, image hash, throughput and GPU checks
before training) and retries with a new pod on your provider account unless the
operator configured recovery capacity; each such replaced pod counts as one
operator-side loss. After three operator-side losses the entry
pauses with `operator` status until the operator fixes the cause; it is never
burned for them, and you are billed for at most three such allocations in total. Nothing is refunded; an unconfirmed pod release blocks another
rental until it is resolved, so a leg is never billed twice at once.

### Qualification, merge acceptance and payment

1. **Qualify.** The leg is tested on every slot (see "Every slot is tested"
   in the reward schedule). A slot clears when its CRPS or MASE gain LCB
   reaches the bar (`gain_margin` for declared targets, `undeclared_gain_margin`
   for the rest) with a positive point gain, the other metric is
   non-inferior, and there are enough independent sources
   (`min_target_clusters`). A horizon target uses windows scored at that
   horizon.
2. **Check regressions.** Other domains/horizons and required public benchmarks
   must satisfy their non-inferiority limits (`LCB ≥ −tau`). A guard failure
   blocks every slot in that leg. A suite slot also needs a whole-pool point
   gain ≥ 0 and every guard to hold against the anchor king
   (`tau_anchor_domain`, `tau_anchor_public`). Required public rows and
   compatible data revisions must exist.
3. **Wait for a scheduled warm start.** With acceptance enabled, qualification
   is unpaid and leaves current holders in place. Qualified deltas wait for
   the next compatible shared starting checkpoint.
4. **Accept compatible updates.** Candidates are tested in commitment-block,
   hotkey, checkpoint order. Each must improve against the checkpoint accepted
   so far while all domain, horizon and public guards remain within the
   original init's regression limits. Validators verify intermediate weights
   and private verdicts; public rows use signed trainer evidence.
5. **Merge and pay.** Only accepted slots enter the scheduled init and
   start paying. Pay has no tiers: a held slot pays in full until it is
   replaced. The delta merges once, even if it wins several slots.

Rejected combinations neither merge nor earn; there is no extra slash, but
training costs already used remain spent. Deferral is unpaid. Later compatible
candidates can still pass. A later candidate for a target already accepted
in the same batch waits for another warm start. Mainnet enables this acceptance rule with v2; testnet keeps its older
rule until separately activated. See the [reward tables](#rewards-allocation-burn-and-progression).

### Domain tags (display only)

After a settlement, every judged lane B generator is tagged with the slots it
actually improved. The tags come from the validator's signed verdict rows, and
nothing is evaluated again. A slot is **improved** when it was conclusive and
cleared the gain test in step 1: CRPS or MASE family LCB at or above the bar
(`gain_margin` for a declared target, `undeclared_gain_margin` for any other
slot), with a positive point gain and the other metric non-inferior. A guard
failure blocks payment, but the slot still counts as improved; its tag then
shows `claimed: false`. Each slot also records its status (`improved`,
`not_improved`, `inconclusive` or `not_evaluated`), whether you declared it,
the bar, the LCB, and `margin` = LCB − bar.

You can read the tags in three places: the `lane_b_domains` column of
`receipts/index.json`, `lanes.b.domain_tags` in `cascade status --json` (from
the latest receipt), and the `lane B domains` rows of `cascade round`. In the
human output, `*` marks an undeclared slot. The tags are records only. They are
not signed and are left out of every digest. They never affect weights,
verdicts, merge acceptance or pay. Older feeds do not carry them.

### Why a lane B architecture entry passed or failed

`cascade round` prints one `lane B entry` row for each judged architecture
entry of the settlement on show:

```
  lane B entry    5G741o…4x2a failed  score -6.95% (bar +3.00%) · live -0.30% · benchmark +1.20% (2722 windows) · why: score below the bar, no gain on live data
```

- **score** is the combined lower bound (live data plus the benchmark half). It
  must reach the **bar** (`[lane_b] gain_margin`), and the average gain must be
  above zero.
- **live** and **benchmark** are the entry's average gains over the bar on each
  half. The benchmark half is one drawn suite, judged whole.
- **why** names the failed rule in plain words: `score below the bar`,
  `no gain on live data`, `no gain on the benchmark`, `benchmark guard` (its
  benchmark low end is more than `[lane_b] tau_public` worse than the bar), or
  `not scored (...)` (too few live windows or sources).

The same fields are in the `lane_b_verdicts` column of `receipts/index.json`
(`live_gain`, `public_gain`, `public_lcb`, `guard_reason`, `inconclusive`,
`n_live`, `n_public`). They are copied from the signed verdict row for display
only. Older feeds do not carry them.

### Lane B track settings

These `[lane_b]` keys control suite targets, declared expert rows, the
opening rule, the sentinel interaction and leg cost. The checked-in files
ship them at their defaults, which keeps every new behaviour off: no suite
targets, no hash set pinned and the existing co-gate. A signed network
config overlay can change any of them except `contamination_hashset`, which
only a release can change. Read the effective values with
`cascade status --json` before you rely on one.

| Key | Default | What it does |
|---|---|---|
| `suite_targets` | `false` | Adds one `suite:<suite>` target per bench suite. Arming it requires `contamination_hashset` to be pinned. |
| `contamination_hashset` | `""` | Pin of the benchmark hash set (`sha256:<64 hex>`). Empty means no pin and no contamination check. |
| `contamination_min_hits` | `{exact = 1, normalised = 3}` | Sub-window hit counts at which a submitted sequence counts as an embedded benchmark window. |
| `suite_target_max_repo_mb` | `8` | Size cap in MiB for a generator that declares a `suite:<suite>` target. It is never above `[generator] max_repo_mb`. |
| `min_experts_frac` | `0.03125` | Lower end of the per-layer clamp for declared rows: `ceil(min_experts_frac × E)`. |
| `max_experts_frac` | `0.1484375` | Upper end of the per-layer clamp: `floor(max_experts_frac × E)`. |
| `router_rows` | `"frozen"` | Router rows stay frozen in an expert-only leg. This is the only allowed value. |
| `traffic_steal_bound` | `0.02` | The most routing traffic an expert-only leg may pull from other experts. |
| `open_rule` | `"cogate"` | The rule that opens lane B (see below). |
| `sentinel_target_rule` | `"defer"` | What happens to a suite-target entry whose suite is the era's sentinel. This is the only allowed value. |
| `sentinel_max_defer_eras` | `4` | The most distinct eras such an entry can be deferred in. |
| `funded_pod_skus` | the same file's `[round] funded_pod_skus` | Lane B's own GPU list. When the key is absent, it starts as a copy of the lane A list. |
| `max_leg_hours` | `12.0` | The most training hours a lane B leg may ask for, in 0.5 h steps (owner 2026-11-24: was 6). |
| `max_leg_seconds` | `54000` | Hard wall-clock cap on a lane B leg (12 h × 1.25). |
| `guard_factor` | `1.25` | Leg guard: train hours × this factor plus overhead, capped at `max_leg_seconds`. |
| `lr_scale_min` | `0.5` | Lower bound of the `lr_scale` leg lever. |
| `lr_scale_max` | `2.0` | Upper bound of the `lr_scale` leg lever. |
| `sigma_rel_choices` | `[0.03, 0.05, 0.10, 0.15, 0.20]` | The power-EMA widths a miner may choose with the `ema` lever (each in 0.01 … 0.30, must contain 0.10). |
| `max_context_length` | `32768` | Ceiling of the `context_length` lever (a power of two, 4096 … 32768). |
| `tau_anchor_public` | `0.0` | A cleared suite slot also needs every public guard to hold against the anchor king (the era's promotion member) at this tolerance. |
| `tau_anchor_domain` | `0.0` | The same anchor guard for every pool domain and horizon. A cleared suite slot also needs the whole-pool point gain to be at least 0. |

Every lane B leg trains with no learning-rate cooldown: the learning rate
warms up, then stays at its peak to the last step. Its scored and merged
weights are its own power EMA (σ_rel 0.10 unless you choose another width
with the `ema` lever), not the raw endpoint. The expert manifest records
this on every entry as `scored_weights` (`"ema010"` by default), and
validators refuse an entry without it. No key turns this on or off. Lane A
is unaffected.

### Lane B leg levers and limits

These are the default lane B behaviour (no activation block). Each is set on
the fund and bound by your signature; an out-of-range value is refused with
a typed code before anything is queued or your key is stored (nothing
charged). The expert manifest entry records what the leg trained, and every
validator re-checks it.

**Limits: tokens and/or hours, whichever comes first.** `--train-hours H`
(`X-Lane-B-Train-Hours`, 0.5 h steps, up to `max_leg_hours` = 12) and/or
`--train-tokens N` (`X-Lane-B-Train-Tokens`, e.g. `20e9`). The leg stops at
the first limit it reaches. With tokens only, the hour limit is
`max_leg_hours`. The steps are the token limit's (`N ÷ tokens per step`,
where tokens per step = the contract's batch × context, 2,097,152 on the
shipped contract), never more than a lane A leg of the same hours. Hitting
the hour limit is a normal stop: the leg is judged on what it trained (lane
B has no cooldown and scores its EMA weights). Hours only on a measured GPU
is the WB23 leg: steps from that GPU's measured rate. Both need `--gpu`
without a fallback. Your key pays for the rented hours.

**Any GPU type, at your own risk.** With a token or hour limit you may choose
a GPU type that has no measured rate (or is not in `funded_pod_skus`), on a
Lium key only. The record says `gpu_measured: false`. **At your own risk: no
refund if the leg fails (it OOMs, cannot boot or crashes).** Image pinning
and the sandbox still apply.

**Levers** (`X-Lane-B-Levers`, a JSON object; the CLI builds it):

| Flag | Key | Range | Default |
|---|---|---|---|
| `--lr-scale X` | `lr_scale` | `lr_scale_min` … `lr_scale_max` (0.5 … 2.0), at most 3 decimals | 1.0 |
| `--curriculum easy:0.3,hard:0.7` | `curriculum` | 1 to 3 ordered stages, names `[a-z][a-z0-9_-]{0,23}`, fractions with at most 2 decimals summing to exactly 1 | one stage |
| `--context-length N` | `context_length` | 4096 … `max_context_length` (32768), powers of two | 4096 |
| `--ema 0.15` | `ema` | one of `sigma_rel_choices` (0.03, 0.05, 0.10, 0.15, 0.20) | 0.10 |

- `lr_scale` multiplies the leg's base LR (every optimizer group).
- A curriculum trains stage by stage: each stage is its own corpus,
  generated with your generator constructed with `curriculum_stage=<name>`,
  and the leg reads stage 1 for its fraction of the steps, then stage 2, and
  so on. Your `Generator.__init__` must declare the `curriculum_stage`
  keyword (check with `cascade lane-b verify-repo <dir> --curriculum`);
  otherwise the leg fails as your fault (`generator_curriculum_unsupported`).
- `context_length` is the leg's training window. Each step then consumes
  `context ÷ 4096` times the points, so on a measured GPU the steps of an
  hours-only leg scale down by that factor and a token limit gives fewer
  steps. The context must fit the chosen GPU's measured memory (WB19 peak ×
  context ÷ 4096 ≤ 90 % of its memory), else `context_length_unfit`; on an
  own-risk GPU it is your risk. Judging is unchanged (the scored model reads
  4096-point histories).
- `ema` picks the power-EMA width; only that EMA is computed, scored and
  merged, and the record says which (`scored_weights`, e.g. `ema015`).

The judging guards are unchanged by any lever: other suites, undeclared pool
domains, horizons, the whole-pool gain and the anchor king.

| Code | Meaning |
|---|---|
| `bad_levers` | The levers header is not a JSON object of known keys. |
| `lr_scale_out_of_range` | `lr_scale` outside the bounds or with more than 3 decimals. |
| `bad_curriculum` | Wrong stage count, names, fractions, or fractions not summing to 1. |
| `context_length_out_of_range` | Not a power of two in 4096 … `max_context_length`. |
| `context_length_unfit` | The context does not fit the chosen GPU's measured memory. |
| `ema_out_of_range` | `ema` is not in `sigma_rel_choices`. |
| `bad_train_tokens` | `--train-tokens` is not a whole number > 0. |
| `train_tokens_out_of_range` | Fewer tokens than one step. |
| `bad_train_hours` | Hours off the 0.5 h grid or above `max_leg_hours`. |

### Lane B suite targets

While `suite_targets = true`, each bench suite becomes a target alongside the
domains and horizons:

| Bench suite | Target name | Commitment code |
|---|---|---|
| GIFT-Eval | `suite:gift` | `s-gift` |
| BOOM | `suite:boom` | `s-boom` |
| TIME | `suite:time` | `s-time` |
| fev | `suite:fev` | `s-fev` |

Use the target name with `cascade lane-b fund --targets`, or name one suite
target with `cascade lane-b fund --target suite:gift`, and in the
`X-Lane-B-Targets` header. `--target` takes only a `suite:<suite>` name; it
is refused locally with `bad_targets` while suite targets are off. The commitment carries the short code, because `:`
separates commitment fields. While suite targets are on, no domain name may
start with `s-`. A generator that declares a suite target must not embed any
window of the public benchmark series. The intake scans the committed tree
without running it, before anything is queued or charged. See
[INTERFACE.md](INTERFACE.md#lane-b-submissions-declared-rows-and-the-benchmark-ban)
for the scan and the size cap.

**The sentinel is never a guard or a target for its era.** When the
cross-lane sentinel is armed (`[v2] sentinel_from_block`), one suite per era
is held out as that era's sentinel. That suite is neither a lane B guard nor
a lane B target for that era. Merge judgement leaves it out of the public
guards, and a suite-target entry aimed at it is not trained or judged that
era.

Such an entry is deferred, uncharged, and shown as
`deferred: sentinel_target` in `status/lane_b.json`, with `suite`,
`eras_deferred` and `expected_release`. It waits in at most
`sentinel_max_defer_eras` (default `4`) distinct eras. After that it is
trained and judged on its target, even if that suite is the sentinel again.
A new sentinel is drawn from the era-boundary block hash each era, so the
same suite can come up again.

### Lane B declared expert rows

By default the trainer picks your leg's expert rows (ESFT selection on the
current king). You can instead declare the rows yourself with the optional
`X-Lane-B-Declared-Rows` header on `POST /v1/lane-b/fund`. Its value is a
JSON object keyed by MoE ordinal, and each value is a list of expert
indices:

```text
X-Lane-B-Declared-Rows: {"0": [3, 17, 40, 90]}
X-Lane-B-Declared-Rows: {"7": [1, 2, 3, 4]}    refused: declared_rows_bad_layer (ordinals stop at 6)
X-Lane-B-Declared-Rows: {"0": [1, 2]}          refused: declared_rows_count (layer 0 needs 4..19 rows)
```

Each layer that has rows must stay inside the clamp set by
`min_experts_frac` and `max_experts_frac`. Layers you leave out train no
declared rows, and at least one row in total is required. When you send the
header, the hotkey signature also covers the rows. INTERFACE.md gives the
[ordinals, per-layer limits and signing](INTERFACE.md#lane-b-submissions-declared-rows-and-the-benchmark-ban).
To send it, write the object to a file and pass
`cascade lane-b fund --declared-rows rows.json`. The CLI parses the file with
the intake's own parser under the clamp of the chain.toml it loads, then sends
the canonical rows as the header and signs them. A declaration the intake
would refuse exits 2 with the same `declared_rows_*` code, and nothing is
sent. If you omit the flag, the trainer picks the rows.

Declared rows are exclusive, and the earliest reveal holds them. If your
rows overlap rows held by an open leg, a finished leg awaiting its verdict
or a pending merge, your entry waits uncharged. It appears as
`deferred: rows_held` in `status/lane_b.json` with the `holder` entry, the
`overlap` and the `expected_release` era. It dispatches once those rows are
free.

### Lane B refusal codes, deferrals and expiry

The intake refuses a fund request before anything is queued, vaulted or
charged:

| Code | HTTP | Meaning |
|---|---|---|
| `declared_rows_malformed` | 400 | The header is not a JSON object, or a layer's value is not a list. |
| `declared_rows_bad_layer` | 400 | A key is not an MoE ordinal in range, or an ordinal appears twice. |
| `declared_rows_out_of_range` | 400 | A row is not an expert index of that layer. |
| `declared_rows_count` | 400 | A layer's row count is outside the clamp, has duplicates, or no rows are declared at all. |
| `benchmark_series_embedded` | 400 | The tree embeds a public benchmark window. The reply's `contamination` names the `suite` and `window_id`. |
| `repo_too_large` | 413 | A suite-target tree is over `suite_target_max_repo_mb`. |
| `contamination_budget_exceeded` | 413 | The tree carries more numeric data than the bounded scan covers. Ship less bulk data. |
| `contamination_hashset_unavailable` | 503 | The pinned hash set is not loaded on this intake. Retry later. |
| `repo_unavailable` | 503 | The committed tree could not be fetched for the scan. Retry later. |
| `contamination_scan_failed` | 503 | The scan could not complete. Retry later. |

The contamination codes and the `contamination` receipt appear only while
`contamination_hashset` is pinned. `cascade lane-b fund` prints the
receipt's `result`, `suite` and `window_id`, and `--json` carries it in
`error.contamination`. To check a tree before you commit it, see
[Lane B: check a tree before funding](#lane-b-check-a-tree-before-funding).

Two deferrals keep a funded entry queued without charging it:
`deferred: rows_held` (declared rows overlap held rows) and
`deferred: sentinel_target` (the suite target is this era's sentinel). The
reason codes are `rows_held` and `sentinel_target`.

An entry that sits idle past the payer-key TTL without entering a leg fails
with `last_error_class` `funding_expired`. Fund again to re-enter.

`cascade lane-b status` shows these reasons from the public
`status/lane_b.json` next to the intake queue: each `deferred` row for your
hotkey and the gate's `gate_closed_reason`. Under `--json` they are in
`data.lane_b_status`. With no status document published, the output is the
queue view alone.

### Lane B: check a tree before funding

`cascade lane-b verify-repo` runs the intake's contamination scan on your
tree locally, so you can fix an embedded benchmark window before you commit
and fund:

```bash
cascade lane-b verify-repo ./my-gen --json
cascade lane-b verify-repo ./my-gen --chain-toml ./chain.toml --json
```

It scans against the hash set that `[lane_b] contamination_hashset` pins in
that chain.toml (the release's `benchmarks/contamination/` artefact), with
`contamination_min_hits`. The tree is read and never imported or run. No
wallet is opened and nothing is uploaded. `data.contamination` is the same
receipt the intake attaches (`hashset_version`, `result`, `suite`,
`window_id`).

| Exit | `error.code` | Meaning |
|---|---|---|
| 0 | none | `result` is `clean`. |
| 1 | `benchmark_series_embedded` | The tree embeds a benchmark window; the receipt names the `suite` and `window_id`. |
| 1 | `contamination_budget_exceeded` | The tree carries more numeric data than the bounded scan covers. |
| 1 | `contamination_scan_failed` | The scan could not complete. |
| 2 | `not_a_directory` | The path is not a directory. |
| 2 | `contamination_hashset_unpinned` | This chain.toml pins no hash set, so there is nothing to scan against. |
| 2 | `contamination_hashset_unavailable` | No artefact in this release matches the pin. |

Without the pinned hash set the command never reports `clean`. A clean local
result does not bind the intake, which scans the committed tree again.

`cascade lane-b fund --train-hours` / `--train-tokens` set the leg's limits
(see "Lane B leg levers and limits"); without either the leg budget is
`[lane_b] leg_hours`. An off-grid value is refused locally (exit 2) with the
intake's code.

### When lane B opens

`open_rule` chooses the gate that opens lane B. The gate latches: once open,
it never closes again.

| `open_rule` | Opens when |
|---|---|
| `cogate` | The lineage has `open_tokens` measured tokens and routing is stable against the previous king (the default). |
| `tokens` | The lineage has `open_tokens` measured tokens. |
| `tokens_king_check` | The lineage has `open_tokens` measured tokens and the latest lane A king check in the validators' signed receipt passed. |

While the gate is closed, `status/lane_b.json` shows `open_rule`,
`gate_rule` (empty until it opens) and `gate_closed_reason`. Possible
reasons are `tokens_short` (not enough lineage tokens),
`king_check_not_passed` (the latest king check did not pass) and
`king_check_unavailable` (no king check could be read). Under `cogate`, the
reason is `tokens_short` while tokens are short and empty otherwise. Once
the gate opens, `gate_opened_block` is set and the reason is cleared.

### As a new v2 king: your starting share (DEC-CA-0055)

The [reward schedule](#rewards-allocation-burn-and-progression) lists the
increment-unit starting tiers, the level-unit start and the king-check ladder.
The receipt's `emission.ladder` records `crown_lcb`, `crown_units`, `crown_tier`
and `crown_start_bp`; use those fields rather than a point-estimate gain or an
older court split to explain a king's starting reward.

### As the v2 king: keep your key funded (DEC-CA-0055)

Under `[v2] king_ladder` the king's own leg uses the king's selected provider keys in
the payer vault. If that key fails (absent or expired in the vault,
rejected, out of funds, revoked) the operator trains the leg and the
manifest records `funded_by = "operator"`: you are paid `[v2] key_slash_bp`
(1 %) of lane A instead of your ladder share (the ladder position itself is
kept). The slash escalates within a reign:

- **First lapse:** 1 % for at least `[v2] key_slash_min_eras` eras (6 = 3
  days) from that settlement, even if you fix the key sooner; after that,
  until recovery is recorded under a working rotated key (a seed-epoch carry
  can record recovery without retraining the cached king).
- **Second lapse in the same reign:** 1 % for the rest of the reign,
  whatever you do with the key.
- A failure on the operator's side (`operator_fault`) never counts. A new
  reign starts at zero lapses.

To avoid it: keep a funded key in the vault for your whole reign (the
trainer re-stamps the vault's 36 h TTL while you are king, but that does not
help a revoked or drained key), with enough balance for a full king leg. To recover from a lapse, ROTATE to a new key
with `/v1/credentials`: the trainer only lifts the slash for a key other
than the one that failed (it remembers the failed key across restarts) that
the configured providers accept. This checks authentication, not account
balance — so an unfunded rotated key closes the lapse but fails at your next
own-key leg, and that counts as a second lapse. `cascade round` shows the
slash reason (`operator_paid` / `min_window` / `repeat_lapse`) and the
earliest block it can lift.

## 14. MarketCast (lane C, the composite `mkt:market` target) — DEC-CA-0064

New to MarketCast? Start with the step-by-step [MarketCast miner guide](MARKETCAST.md); this section is the full rule reference.

**Lane C currently accepts MarketCast recipes only.** Its tests use market
windows drawn from the embargo period your recipe could not train on, so a
verdict comes at the first settlement after your leg (see "How it is judged").
Today the only such competition is MarketCast, and its shipped lane-C target is
ONE composite, `mkt:market`, judged over every `[marketcast] suites` member at
once (`composite = true`; `composite = false` is the per-suite shape,
`mkt:<suite>`, one slot each). The old DEC-CA-0056
targets (`domain:…`, `freq:…`, `horizon:…`, judged on the public-feed
`pool_c` snapshot) are gone. Their windows could be scraped and memorised
before they were revealed. `cascade lane-c`, the intake and the chain
commitment parser refuse them with "lane-C competitions need a forward-only
eval — only MarketCast (mkt:) has one; see DEC-CA-0056". While MarketCast is
off, no lane-C target is active. If Lane C has launched, its reserved share
burns; before Lane C launches, no C pool is reserved.

**Launch block in the checked-in template:** mainnet `[marketcast]` and `[lane_c]
from_block = 9586800` (about 2026-11-25 22:28 UTC; `cascade rules c` prints the
value your release ships). Check live status separately. Before that block, the intake, `cascade lane-c check|commit|fund` and the
trainer refuse every `mkt:` target with a clear message
about inactive MarketCast. Their JSON codes differ: `check`/`upload` return
`bad_recipe`, `commit` returns `bad_commit`, and `fund` returns `bad_target`;
the intake returns `marketcast_inactive`. Branch on the code for the command
you called. This section describes live entry after activation.

MarketCast is a fine-tune eval. You fine-tune a PINNED third-party base,
`mistralai/Timestral-28M@180698bbf5a50dda3516aa6419798437fb03a430` (its
`model.safetensors` sha256 is
`dfc83c6220937ce5fc6687b35a4df94cd25e28a2cfe6fb92a23dad6301b2015d`), to forecast the
market. The shipped suites are `ohlcv` (the next bars' high / low / close
price and volume), `returns`, `vol` (Garman–Klass), `high` / `low` (the
bar's up / down excursion from its open), `range` and `liquidity` (log
volume); `funding` and `alpha` exist but are off. `mkt:market` is one lane-C
slot. A confirmed win pays it in full for 30 days (flat, signed overlay
seq 12; the shipped defaults scale 5 to 20 days with the gain), then the slot
ends (DEC-CA-0073).

Licence: the pinned weights use a
[Modified MIT licence](https://huggingface.co/mistralai/Timestral-28M/blob/180698bbf5a50dda3516aa6419798437fb03a430/LICENSE).
Its restriction covers companies or employers with global consolidated revenue
over USD 20M in the preceding month and extends to derivatives. Check those
terms before using or distributing a fine-tune.

### What you submit

A tree, uploaded like a lane-C tree, with `marketcast.json` at its root and
an OPTIONAL generator:

```json
{"target": "mkt:market",
 "data": {"assets": {"crypto": ["BTC", "ETH", "SOL"], "metals": ["GOLD"]},
          "class_weights": {"crypto": 2.0, "metals": 1.0},
          "frequencies": ["5m", "15m", "1h", "4h", "1d"],
          "start": "2025-06-01", "end": "2026-09-01"},
 "context_length": 4096,
 "horizon_mix": {"5mx36": 1.0, "15mx96": 1.0, "1hx48": 1.0, "1dx7": 0.5},
 "covariates": ["volume", "calendar", "session", "cross_eth", "open_interest"],
 "augmentations": [{"name": "jitter", "p": 0.5, "params": {"sigma": 0.01}},
                   {"name": "crop", "p": 0.3, "params": {"min_frac": 0.5}}],
 "objective": {"suite_weights": {"ohlcv": 1.0, "returns": 1.0, "vol": 1.0, "range": 0.5},
               "coverage_penalty": 0.5},
 "optimizer": {"lr": 1e-4, "schedule": "cosine", "warmup_fraction": 0.05,
               "steps": 2000, "batch": 64, "weight_decay": 0.01, "clip": 1.0,
               "ema_decay": 0.999},
 "trainable": {"scope": "lora", "lora_rank": 16},
 "synthetic_fraction": 0.0}
```

- Every key is required (except `quantile_weights`, `coverage_penalty`,
  `ema_decay`, `accum_steps`, `decay_to`, `leg_hours`, `init` and `synthetic_channels`). Unknown keys are refused at every level, and every bound
  comes from `[marketcast]`.
- `optimizer.accum_steps` (1 to 16, default 1): each optimizer step draws
  that many batches, each with its own suite and horizon, and steps once on
  their mean gradient. `steps`, the schedule, `on_step` and EMA count
  optimizer steps, so a leg sees `steps × batch × accum_steps` samples and
  takes about `accum_steps` times as long.
- `optimizer.decay_to` (`"zero"` default, or `"base"`): AdamW's decoupled
  weight decay pulls each trained weight toward its value at the start of the
  leg (the pinned base, or your `init`) instead of toward 0, at the same
  `lr × weight_decay` rate. LoRA adapters have no start value and still decay
  to 0. With `"base"` a `train.py` `optimizer` hook is refused; use
  `info["base_params"]` there instead.
- `horizon_mix` keys are the target's horizons, written `<bar>x<steps>`: a
  forecast of `steps` bars of `<bar>` ahead. Every suite is scored on every
  timeframe (owner 2026-11-18): `1mx60` (the next hour of minutes), `5mx36`
  (3 h), `15mx96` (a day), `1hx48` (2 days), `4hx42` and `1dx7` (a week).
  Old names such as `1h` are refused.
- `data.assets` must be a subset of `[marketcast.assets]`: the universe
  Hyperliquid lists. FX is only `EUR`, `JPY` and `GBP` there.
- `data.end` must be at least `embargo_days` (30) before your submission.
  In live training the trainer fetches the permitted public data itself;
  you do not upload a private training dataset. Local snapshot commands can
  fetch public data for research.
- `covariates` ⊆ `cross_asset` (BTC returns), `cross_eth`, `cross_equity`
  (the S&P 500 perp), `cross_gold`, `cross_fx` (EUR), `funding`, `volume`,
  `open_interest`, `spread`, `calendar`, `session`, `events`. Covariates are
  inputs and are never scored. The cross markets are returns on your
  window's own bars. `open_interest` (the change of log open interest) and
  `spread` (the impact bid / ask spread, bp) come from Hyperliquid's live
  asset contexts, which the API serves only live: the recorder samples them
  each pass from 2026-11-18 on, so earlier history is missing (NaN rows).
  `events` marks scheduled high-impact releases from `[marketcast]
  event_times` (the block an event falls in, and the hours to the next one).
- `augmentations` ⊆ `scale`, `jitter`, `crop`, `time_warp`, `mixup`, each
  with a probability `p` and numeric `params`.
- `trainable.scope` is one of `full`, `last_n_blocks` (+ `n_blocks` 1–12),
  `frozen_embeddings`, or `lora` (+ `lora_rank` ≤ 64). LoRA is cascade's own
  adapter on the transformer's linear layers, merged into the weights at
  export.
- `synthetic_fraction` > 0 needs a generator in the tree (`generator.py`).
  It uses the same sandboxed `generate()` contract as lane A. Its series are
  mixed in at that share (0–1). You choose the mix: `0` trains on real data
  only, `1` on your generator only — then `data.assets` and
  `data.class_weights` may be `{}`. A horizon with no real bars in your
  range (e.g. `1mx60` while the minute recording is younger than the
  embargo) trains on generator series alone; without a generator it is not
  trained at all.
- `synthetic_channels` (optional) gives your generator's samples their own
  covariates. Without it, every row of a generated `(C, L)` array is a
  separate target series and synthetic samples carry NaN (missing)
  covariates. With it, it names a GROUP of rows, and every yield is cut into
  consecutive groups of that many rows, each one sample. The sandbox fixes
  `C` (`[generator] min_channels` / `max_channels`: exactly 32 on mainnet)
  and each series' length (`max_length` 4096, so a synthetic sample's
  context is at most 4096 − horizon steps), so 4 names give 8 samples per
  yield and 3 names give 10, with the last 2 rows ignored. In each group, row 0 must be `"target"`, the others any of your
  recipe's PAST covariates, plus optionally `"time"` (the unix start of each
  step), from which the known rows (`calendar`, `session`, `events`) are
  computed. The clock's step is the array's BAR SIZE: an array whose `time`
  row is finite with a constant whole-minute step (60 s, 300 s, 3600 s, …)
  is used only for horizons at that bar, so you can generate 1 m and 1 h
  dynamics separately. An array without a usable clock is used at any bar,
  with its known rows missing. A horizon that neither your generator's
  clocks nor any real series covers is not trained (never a failed leg). A
  covariate you list but do not generate is a NaN row; non-finite values are
  missing; a yield with fewer rows than the names fails the leg as your
  fault. The sandbox's channel-correlation gate (`channel_corr_mode`) is
  telemetry only today (`"shadow"`); if it is ever set to `"enforce"`, a
  yield with two near-identical rows (|corr| > `max_channel_corr`, 0.999) is
  refused — a linear `time` row next to a smooth trending target can be. Generate the
  rows in the units the real rows use:

  | Row | Units |
  |---|---|
  | `volume` | `ln Σ volume` per step |
  | `funding` | funding rate per interval, bp |
  | `cross_asset`, `cross_eth`, `cross_equity`, `cross_gold`, `cross_fx` | log return of that market per step, bp |
  | `open_interest` | change of log open interest per step, bp |
  | `spread` | impact bid / ask spread, bp |

  Example: `"covariates": ["volume", "cross_asset", "calendar"],
  "synthetic_channels": ["target", "volume", "cross_asset", "time"]`, with
  `generate()` yielding `(4, L)` arrays in that row order.
- `leg_hours` (optional) is your fine-tune leg's wall clock, in hours, up to
  `[marketcast] max_leg_hours` (12). You pay the pod for it. Without it the
  leg runs `[lane_c] leg_hours` (1). Your forward windows start at dispatch,
  so a longer leg trains longer but does not delay the verdict clock.
- `init` (optional) warm-starts from an EARLIER MarketCast checkpoint instead
  of the pinned base: its trained pointer (`metro-v1:trained:hippius:…`),
  e.g. the current slot holder's or your own last fine-tune. The trainer
  accepts only a checkpoint IT produced from a leg dispatched before your
  submission; anything else is refused as your fault before a pod is
  rented. That keeps every chain of warm-starts outside the embargo gap
  and keeps out models trained elsewhere. The pod loads exactly that
  checkpoint (sha256, base architecture, finite weights). Either way you are
  scored against the pinned base AND, to take the slot, the holder.

#### Optional `train.py`: your own training code (DEC-CA-0069)

A recipe tree may ship `train.py` at its root. The file itself is the opt-in,
with no `marketcast.json` key. The operator enables train hooks on the
trainer (`CASCADE_MKT_TRAIN_HOOK=1`); the mainnet trainer has them on since
2026-12-12. Where it is off, a tree that
ships `train.py` is refused before a pod is rented; it is never trained with
the file ignored. Every hook is optional, and a missing one keeps the built-in
behaviour:

```python
def param_groups(model, info) -> list[dict]       # torch param groups ("params" + opt kwargs)
def optimizer(groups, info) -> torch.optim.Optimizer      # default: AdamW(lr, weight_decay)
def mask(context, target, rng, info) -> (context, target)  # numpy, same shapes; NaN = missing
def forward(fwd, context, steps, past, known, info) -> torch.Tensor  # wraps the forward; default: fwd(...)
def loss(pred, target, context, info) -> torch.Tensor     # 0-dim; default: the built-in loss
def on_step(step, model, optimizer, info) -> None  # after each step; defining it = you own the lr schedule
def on_end(model, info) -> None                    # before export, e.g. weight averaging
```

- `model` is the pinned Timestral-28M module after your `trainable` scope.
- `pred` is `(B, steps, K)` on the GPU (`K` = `info["levels"]`, the quantile
  knots). `target` is `(B, steps)` and `context` is `(B, T)`, both numpy
  with NaN where missing.
- `info` holds `recipe` (your `marketcast.json`), `total_steps`, `step`,
  `levels`, `suite`, `horizon`, `freq_minutes`, per-sample `samples`
  (`synthetic`, `cls`, `asset`) and `metrics` (the built-in
  `quantile_loss`, the eval's `seasonal_naive_scale`).
- `info["eval_forward"]`, called as `ev(context, steps, past=None,
  known=None)`, is the verdict's own forecast, differentiable: the `+context` pass and the
  mirrored `-context` pass averaged, then clamped at 0 for series whose
  context is non-negative. It costs two forward passes (and their
  activations).
- `info["base_params"]` is a read-only `{name: tensor}` view of the weights
  at leg start (the pinned base or your `init`), held once on the GPU. Use it
  for anchor regularisers (for example an L2 pull toward the start in
  `loss`) or an export blend in `on_end`. Names are the export's tensor
  names; under the `lora` scope the base weights stay frozen, so blend by
  scaling the adapters instead.
- `forward` receives the leg's training forward `fwd(context, steps, past,
  known)` and must return a `(rows, steps, K)` tensor that depends on the
  weights. For example, returning `ev(context, steps, past, known)` with
  `ev = info["eval_forward"]` trains on exactly what is scored.
- Without `on_step`, the recipe's schedule scales each group's starting
  `lr`.
- The trainer keeps the step loop, `steps` / `batch` / `accum_steps` /
  `leg_hours`, gradient clipping, the recipe's EMA and the export.
- Your exported weights must keep the base's exact tensor names, shapes and
  dtypes. Merge or remove anything you add in `on_end`.

The whole loop runs in a **sealed GPU child**:

- it has the GPU, but no network, no credentials and no host files;
- it can read only the base weights, your recipe tree and the clipped
  training data, and can write only its output directory;
- it runs as an unprivileged user, with CPU / process / file limits and
  your leg's wall clock;
- only the weights come back, and the trainer verifies them and writes the
  checkpoint;
- every batch your hooks see ends before the embargo cutoff.

A hook leg does not resume mid-run.

Refused as your fault, by `cascade lane-c check` and again by the trainer
before any rental:

- a `train.py` that is not a regular file, is over 256 KiB, is not UTF-8,
  does not parse, or defines none of the hooks;
- a `train.py` that imports a blocked module (`[static_guard] blocked`, plus
  `socket`, `subprocess`, `ctypes` and similar), and any other `.py` that
  imports a `[static_guard]` one;
- a tree that contains a symlink.

The trainer also refuses any tree with `train.py` while train hooks are
disabled; `check` cannot see the trainer's setting.

During the leg, the following fail it as your fault, with the failing stage
named: an import error, an exception in a hook, a non-finite loss or
gradient, a timeout, or exported weights that differ from the base's
structure or are not finite. `cascade lane-c test` does not run train hooks
and refuses a tree with `train.py`.

Local recipe/quality tests are covered in the
[agent walkthrough](AGENT_MINING.md#lane-c-test-a-marketcast-recipe).
Once MarketCast is open, check, upload, commit and fund with the human's
authorization:

```bash
cascade lane-c check ./my-mkt --target mkt:market
cascade lane-c upload ./my-mkt --target mkt:market --hub-repo NAMESPACE/NAME --json
cascade lane-c commit --target mkt:market --ref <repo@digest> --repo-dir ./my-mkt \
    --wallet-name W --wallet-hotkey H
cascade reveal-status HOTKEY --json
export LIUM_API_KEY=...
cascade lane-c fund https://<intake> --target mkt:market --ref <repo@digest> \
    --wallet-name W --wallet-hotkey H --gpu L40S --yes
```

Use the upload result's exact `data.ref` for commitment and funding. Uploading
publishes the recipe; it does not commit or rent a GPU. Before funding, run
`cascade preflight ./my-mkt --lane c --targets mkt:market --hotkey HOTKEY
--ref IMMUTABLE_REF --max-price RATE --max-spend TOTAL --json` and review the
result. Preflight's total cap is a review input, not an enforced A/B/C spend cap.

The leg runs on YOUR key, with the same token budget and wall as any lane-C
leg (your `leg_hours`, else `[lane_c] leg_hours`), on the GPU type you chose (DEC-CA-0060). An
unavailable type waits and is never burned. The leg fine-tunes the pinned
base (or your `init` checkpoint), never the king, so a king change never makes it stale. A bad recipe or
a diverged loss is your fault and ends the entry. Infra faults requeue.

Every lane-C entry (DEC-CA-0056 review 2026-10-19):

- **One leg per commitment.** Once a commitment's leg is published,
  re-funding the SAME commitment is refused (`spent`); re-commit (a new
  reveal) to train again. A leg lost on the operator's side still retrains,
  uncharged.
- **Exact copies lose.** Fine-tuned weights byte-identical to an entry
  committed EARLIER (by commitment block, never UID) are a `duplicate`, and a
  copy that took a slot first loses it when the original lands.

### How it is judged

- The **main validator** forecasts the untouched base and your fine-tune on
  its GPU (DEC-CA-0074, owner 2026-11-24: a verdict within 13 hours). The
  windows are DRAWN from the embargo — the `embargo_eval_days` (14 live, by
  signed overlay seq 8; 28 shipped) before
  the time the trainer dispatched your leg (`train_time`, signed by the
  trainer), days no leg ever reads (`data.end` ≤ your commit's UTC date −
  30 days) — `backtest_windows_per_cell` (1 live, seq 8; 48 shipped) per asset, series and
  timeframe, ranked by the hash of the settlement block that registers your
  entry (it does not exist while you train). Under `backtest_pick =
  "newest"` (owner 2026-11-29; off unless the network config in force says
  so) the windows are instead each cell's latest complete ones before the
  dispatch. The `1mx60` and `5mx36` paths
  also take their forward windows already closed in the snapshot (start ≥
  `start_margin_seconds` after dispatch). Nothing waits for windows to close:
  the verdict comes at the first settlement after your leg. It publishes the per-window losses
  and the forecasts themselves (float32 quantile sidecars), signed, at
  `marketcast/round-<id>.json`. Every validator derives the verdict from
  those rows, once a later trainer-signed lane-C manifest records the
  report; `cascade-audit marketcast --reproduce` lets anyone recompute the
  losses and re-run the forecasts.
- If the main validator cannot compute your entry (an OOM, its own outage,
  a report that never appears), your entry is DEFERRED as `infra`, not
  judged: it is retried at the next round without using up your wait, up to
  `max_infra_deferrals` (8) times, then dropped with the `operator` error
  class and requeued as an operator-side loss by the trainer: without
  operator recovery capacity it retrains on your key with a new pod, and
  pauses after three such losses.
- Only liquid, live windows count (≥ 80 % live bars and ≥ $1M traded in the
  24 h before), and the gain weighs every horizon and every asset class
  equally, clustered by asset class × 6-hour block: you need wins across at
  least `min_time_blocks` (8) blocks, not one lucky regime. A NaN in any of
  your fine-tune's forecasts is a fault, and so is an exception your model's
  forward raises identically on every attempt (a CUDA / out-of-memory /
  I/O error stays infra). Eligibility never looks at the realised outcome:
  a window is chosen from what is known when it starts (liquidity, and a
  price context that is not flat).
- **What is forecast.** Every window is a path of `<steps>` bars at its
  horizon's bar (see `horizon_mix` above), every timeframe drawn from the
  embargo as above. The initial test and the confirmation draw from the two
  halves of a fixed public split of the windows, so a confirmation never
  re-scores the initial test's windows. The rows record the whole draw
  (`draw`: round block, its hash, span, counts) and the verdict reports the
  backtest and forward windows' gains separately (`mkt.kinds`; the verdict
  is the combined set's).
- **Do not ship embargoed prices.** A generator tree is scanned (never run)
  before your leg rents: a numeric sequence matching the embargoed bars
  (closes or log returns of the ≥ 15-minute bars, exactly or rescaled)
  refuses the leg as `embargo_series_embedded`.
- **Score per window:** mean CRPS over the path's steps (2 × mean pinball
  over the 21 knots), divided by the seasonal-naive mean absolute error of
  the window's context (`crps_scale = "seasonal_naive"`, GIFT-Eval's MASE
  denominator, season one day of bars; lag 1, then the level scale, when the
  context is flat). It is fixed before the window opens, so a volatile
  window cannot dominate its cell.
- **Calibration gate (`returns` and `vol` windows, red-team 2026-10-20).**
  At EVERY horizon the 50 / 80 % intervals must cover within −0.05 / +0.10
  of nominal, and the share of outcomes below your 5 % quantile and above
  your 95 % quantile must each be 5 % ± 2.5 %, per horizon and pooled over
  horizons. Every rate is averaged over asset CLASSES (3 FX pairs count as
  much as 28 crypto perps), and every band widens to 3 standard errors where
  the counts are thin — counted in WINDOWS, not path steps, which share one
  origin. Narrowing your quantiles does not pay: the score is
  mean CRPS (see Verdict), and narrow tails fail this gate.
- The trainer checks your recipe's `data.end` against the embargo at
  dispatch (before anything is rented), and your pod never sees a bar after
  its dispatch time.
- A fine-tune whose weights are byte-identical (sha256) to an entry committed
  EARLIER (any target) is a `duplicate` and loses; seniority is the
  commitment block, never a UID. So does a NEAR copy: if your forecasts sit
  within `near_dup_tol` (mean |Δq| of 2 % of the base's 5–95 % width) of an
  earlier-committed entry's on the same windows (another hotkey on your
  suite this round, or the slot holder), you are a `duplicate`. Nudging a
  copied checkpoint's weights does not escape it. Slots compare fine-tunes against the
  pinned base, so a king change never displaces a MarketCast slot holder.
- **Verdict: proven better overall, never confidently worse anywhere.** Per
  asset class and horizon, the ratio of your MEAN loss to the base's over
  the class's windows; inside a suite the geomean of those ratios (classes
  equal inside a horizon, horizons equal, the ohlcv fields as extra
  columns); across suites a WEIGHTED geomean (`[marketcast]
  composite_suite_weights`), so each property of a forecast counts once:
  location (returns 0.25 + ohlcv close) 0.30, dispersion (vol 0.18 + range
  0.12) 0.30, extremes (high 0.075 + low 0.075 + ohlcv high / low) 0.25,
  activity (liquidity 0.10 + ohlcv volume) 0.15, the ohlcv suite's 0.20 being
  its four fields at 0.05 each. The composite gain's bootstrap `LCB ≥ 0.01`
  at `alpha / k`. Never a per-window log ratio, so a too-narrow forecast
  cannot beat an honest one. On top of that, from the SAME bootstrap, the
  entry fails when it is CONFIDENTLY worse (its upper bound below 0) than:
  - the base on any one suite (`composite_suite_floor` 0);
  - the base on any guard (`guards`, `guard_floor` 0), each a second proper
    loss on the same windows: `mase` (median absolute error ÷ the same
    seasonal-naive scale, on every suite but returns), `qlike` (QLIKE of
    your forecast's mean variance on vol) and `tail` (the quantile score at
    1 / 5 / 95 / 99 %, on returns and vol) — a CRPS win bought by worse
    medians, variance or tails fails;
  - the strong simple baselines on any suite (`baseline_gate`): a random walk
    with EWMA volatility and filtered-historical-simulation innovations for
    returns and price levels, a seasonal profile + AR(1) for vol, range,
    excursions and volume. Your composite gain over them must also have
    `LCB ≥ 0`. Measured 2026-11-18, the untouched base beats them by 9.9 %
    overall but only ties on returns, and loses on 1d returns (−6.4 %) and
    1d highs (−10.7 %).

  A noisy near-tie on one part passes; a real regression does not. Every
  part's gain, LCB and UCB is on the receipt row (`mkt.suites`,
  `mkt.vs_baseline`, `mkt.base_vs_baseline`). `k = C × m`:
  `C` = distinct OWNERS (coldkeys) with an entry on the suite in the round,
  `m` = your coldkey's own entries there. Extra hotkeys on one coldkey share
  that coldkey's level and never raise the bar for others. The trainer also
  runs at most one open MarketCast leg per coldkey. The verdict also needs a
  positive point gain, ≥ `min_windows` windows over ≥ `min_clusters`
  (asset class × 6 h block) clusters, and the calibration gate above.
- An initial pass is **pending confirmation**, with no payment. A later
  settlement must pass it again at `alpha` on the other half of the drawn
  windows (plus short-horizon forward windows that closed after the first
  pass's snapshot). Confirmation must also win the target slot: the main
  validator forecasts the current holder on YOUR windows, and you take the
  slot only by beating it there (paired gain `LCB ≥ gain_margin`, recorded as
  `mkt.vs_holder`), not by a higher LCB the holder recorded on another week.
  If the holder cannot be forecast, the recorded-LCB comparison applies.
  Passing the base but not the holder does not replace it or start payment.
  Expired or deregistered holders no longer block a replacement. Each target
  has one final `confirmed` holder per settlement; an initial-test runner-up
  is labelled `not_selected` and earns no reward.
- Too few windows or assets ⇒ your entry WAITS, and is re-judged every
  settlement for up to `verdict_wait_blocks` (at most 13 h). After that it
  is dropped.

## 15. Open weights (lane D): the `cascade lane-d` CLI

Lane D entries are trained cascade_pyramid checkpoints: exactly `config.json`,
`weights.safetensors` (BF16 only) and the repo's own `model.py` /
`forecast_wrapper.py`. The full guide is `docs/LANE_D.md`
([LANE_D.md](LANE_D.md)): judging, the house, the gate, pay and a FAQ. Every
command takes `--json`. No flag takes a key, token or upload URL.

Lane D needs no compute keys: you train on your own hardware, on any data
and with any recipe, and the operator pays for evaluation. Nothing is rented
on your provider account. Use a dedicated hotkey: a lane D commit replaces
that hotkey's lane A pointer. Lane D's template ships unarmed
(`[lane_d] from_block = 0`). On mainnet the signed overlays arm it from
block 9590400 (the launch was block 9586800), live-only at first; the crown
bar is fixed at 3% live (read `crown_bar` / `params.d_margin` in the signed
report). Signed overlays now set `public_weight = 0.8` (seq 18, from block 9777600),
so lane D scores a live half (20%) and a public half (80%). Every live window is unseen by the
entry; the embargo is 0 h and judging waits 24 h (seq 13). Check `cascade status --json` before you
submit. The [lane D brief](MINER_LANE_D.md) covers scoring, pay and tips.

- `cascade lane-d export ./trained --out ./entry` writes the entry directory
  (the four files only) and prints its digest.
- `cascade lane-d verify ./entry` runs the validators' ingest guards locally.
  The file allowlist runs first and nothing in the entry is executed.
- `cascade lane-d submit https://<intake> ./entry --context 4096 --wallet-name W --wallet-hotkey H`
  signs the manifest with your hotkey and uploads the files straight to the
  vault. It commits nothing.
- `cascade lane-d ready https://<intake> --digest <digest> --context 4096 --licence MIT --attest --wallet-name W --wallet-hotkey H`
  attests the open licence (`--licence` is `MIT`;
  without `--attest` it shows the statement and sends nothing), then commits
  the entry on chain with an immediate reveal.
- `cascade lane-d status https://<intake> --hotkey <ss58>` shows the public
  lane D queue. It needs no wallet.
