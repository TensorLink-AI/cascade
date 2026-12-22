# Validator guide — score settlements and set weights

Validators check published evidence and set the reward weights on chain.
Choose your role before installing: satellites replay signed results; full
evaluators also run private forecasting tests. Neither trains challengers.

Mainnet v2 private verdicts use `[v2] eval_n_windows = 4000`; the settlement
at activation still judges the preceding era under its earlier budget. Run
the same release/config as the other validators before that future era.
New pool snapshots record conservative source-family cluster keys in `source`;
correlated feeds resample together. Historical snapshots retain their recorded
keys. Counts of windows and independent clusters are different evidence;
see [pool rules](EVAL_POOL.md#v2-pool-size-channel-width-and-evidence).

## Choose your role

| Role | What you run | What you need | Setup |
|---|---|---|---|
| Satellite | Verify the main validator's signed receipts, replay decisions and derive weights | A CPU host, chain/wallet access and read access to published evidence | [Satellite setup](#satellite-validators-dec-ca-0058) |
| Full evaluator | Check trainer records, fetch checkpoints and score the private pool; replay the main validator's public benchmark and MarketCast evidence | Model dependencies, private-pool access and suitable inference compute | [Configure](#configure-your-validator), [install](#setup), [run](#run--this-is-the-validate-command) |
| Designated main validator | Full evaluation plus the public benchmark sweeps and MarketCast forecasts when enabled | GPU capacity, benchmark environment/data and report-write access; identity must match the configured owner | Full-evaluator setup plus the [operator runbook](OPERATOR.md#lane-a-benches-on-the-main-validators-gpu-dec-ca-0063) |

The sections through **Run** describe full evaluators. A satellite can start at
its linked setup. All roles need the correct network/release and durable state.

V2 Lane A targets **30 October 2026, 12:00 UTC**, at the first era boundary at
or after that time, derived from finalized chain timestamps. The separate 95%
pre-launch burn waits for 51% of eligible validator stake to signal this
release's `prelaunch-95-r2` feature; it starts at the next settlement boundary.
Installing the release does not activate B/C. Preserve activation and receipt
state when upgrading, and check fresh status before assuming a lane is open.

The paid A entry window opens **30 October 2026, 09:00 UTC**, three hours
before the noon launch target. Its reveal floor is resolved independently
from finalized timestamps (`[v2] commit_from_block`). Trainer dispatch waits
for actual v2 activation. Receipts keep the historical floor for v1 and the
v2 opening floor for v2. C can launch before B when it takes its share from A;
the A+C allocation is 75%/25%, becoming 50%/25%/25% when B launches.

The mainnet template pins `[netconfig] owner_hotkey` to the same public main
validator address as `[manifest] validator_hotkey`. It signs benchmark reports
and network policy. Satellites and full validators must use that release pin;
an empty owner makes the scheduled validator-sourced benchmark contract
unloadable and services refuse startup. The trainer may share that signer;
these receipts then share its trust anchor rather than being independent
attestations. A separate deployment must configure its own public identities.
Dated launch replay needs chain timestamps (archive access for late catch-up),
or an explicitly resolved `[v2] from_block`. Offline audits defer unresolved
calendar rules; satellites hold rather than applying pre-v2 rules by default.

**Reference:** [competition rules](#competition-rules) · [rewards](#rewards)
· [failure handling](#what-can-go-wrong) · [signed configuration](#owner-signed-network-config-dec-ca-0057).

**Terms:** a *manifest* is the trainer's signed training record; a *receipt*
is a validator's signed decision and weight record. A *settlement* (round)
judges completed work. An *era* fixes the training rules and starting model.
The *king* is A's current winner; the *warm start* is the shared checkpoint
from which a new training run starts. Those checkpoints can differ.

## How a settlement reaches you

Every epoch boundary (~3 h) the trainer publishes at most ONE manifest, `manifests/round-<id>.json`, carrying
the era king's entry plus every challenger finished since the previous
settlement. With no finished A challenger, king-only envelopes can still advance
B/C work, confirmations and validator-benchmark acknowledgements. A missing or
incompatible trained king prevents publication. Manifests are
hash-chained (`prev_round_id`): your validator walks them **forward from the
last settlement it handled**, never jumping to `manifests/latest.json`, so after
downtime it catches up through every settlement, dethrones included. A walk
that cannot reach your last handled settlement (a missing `round-<id>.json`)
handles nothing that poll and retries deeper.

An *era* is `[round] era_settlements` (4) consecutive settlements — ~12 h —
pinning a compatible contract and init. With v2 `king_ladder`, several eras
can share a seed epoch and its trained king; do not assume every era retrains
the king with new seeds. Each
manifest's `era` stamp is checked against the era derived from its boundary,
the init against the promotion ledger, and every entry's ref against the
hotkey's on-chain commitment as of the entry's `train_block`; any mismatch
rejects the manifest (`era_*` reasons below). Tenure and promotion ripeness
are counted in blocks (`[scoring] margin_warmup_blocks`,
`cascade_reign_blocks`).

The grid is 900 blocks. `chain.toml` ships `[round] epoch_blocks = 3600`;
your validator applies `[activation] epoch_blocks_after = 900` from the
rolling-intake rollover block decided on chain (DEC-CA-0045, below), along
with rolling intake, the era king and tenure in blocks. Do not edit
`epoch_blocks` yourself.

## Configure your validator

**1. Use the release configuration for your network.** Do not independently
tune scoring or reward constants. Select the matching file:

| network | file | netuid |
|---|---|---|
| mainnet (`finney`) | `chain.toml` | 91 |
| testnet (`test`) | `chain.testnet.toml` | 259 |

Use the operator's validated release configuration. Checked-in templates can
contain inactive gates and unqualified deployment values. `[training]` defines
the training contract manifests are gated on (edit a locked term and you reject
every valid manifest), `[scoring]`
and `[round]` define the verdict every honest validator must compute
identically, `[manifest] trainer_hotkey` is the only trainer to trust, and the
buckets are where the subnet's data actually lives. Your identity needs no toml
entry — receipts are signed with your **wallet hotkey** automatically.

`[manifest] validator_hotkey` also participates in main-validator benchmark
identity checks: when set alongside `[netconfig] owner_hotkey` for validator
benchmarks, they must agree. Do not replace it with each satellite's identity.
For auditing a particular validator, use `cascade-audit … --validator
<their-hotkey>` instead; an unpinned receipt signer is reported as WARN.

**2. Storage credentials** for the selected role (env only, never in the toml):

```bash
# From the owner (read manifests/logs, publish your receipts):
export HIPPIUS_S3_ACCESS_KEY=...
export HIPPIUS_S3_SECRET_KEY=...

# Your OWN Hippius account (https://hippius.com) — pulls checkpoints from the
# registry; digest-pinned, so it needn't be the owner's account:
export HIPPIUS_HUB_USERNAME=...
export HIPPIUS_HUB_PASSWORD=...        # or HIPPIUS_HUB_TOKEN=...

# Only if the owner hands them out (least-privilege pool + R2 backup keys):
export POOL_S3_ACCESS_KEY=...          # eval-pool snapshots
export POOL_S3_SECRET_KEY=...
export BACKUP_S3_ACCESS_KEY=...        # R2 fallback when Hippius S3 is down
export BACKUP_S3_SECRET_KEY=...
```

> ⚠️ Do NOT set `POOL_S3_*` unless the owner also told you to point
> `[storage] pool_s3_endpoint` elsewhere — with the default Hippius endpoint
> they sign requests with the wrong keys and every pool read fails
> `SignatureDoesNotMatch`.

**3. Command-line flags** — wallet and network for the standard full-validator setup:

```bash
cascade-validator --chain-toml chain.toml --network finney \
  --wallet-name my-validator --wallet-hotkey default
# testnet: --chain-toml chain.testnet.toml --network test
```

The main evaluator also needs inference/benchmark configuration where enabled;
satellites have a separate small installation below. `cascade-validator --help`
lists local device, offload, cache and release-management options.

## Setup

Use a patched installer: uv >=0.13.4, or pip >=26.2.2 with a patched OS CA
store. This checkout requires certifi >=2026.10.19. After installing, run
`python scripts/check_tls_trust.py` with the same interpreter as the CLI.
See [TLS setup and worker rollout](OPERATOR.md#tls-trust-and-the-october-2026-emudhra-incident)
if the check fails; never bypass certificate verification.

Validators run **`main`**. The older `cascade-v2` branch is behind it, so
don't install from it.

```bash
git clone https://github.com/TensorLink-AI/cascade && cd cascade
uv sync --frozen --extra train --extra hippius --extra chain
# pip alternative: pip install -e '.[train,hippius,chain]'
```

`uv sync --frozen` installs exactly what `uv.lock` pins, which keeps every
validator on identical numerics. Don't use `--all-extras`: validators don't
need the generation, MarketCast or satellite extras.

The install pins `bittensor==11.3.0` — **don't change it**: the port to the
11.x SDK (DEC-CA-0051) keeps the subnet's reveal encoding, the activation
tally's stake source and the u16 weight quantisation bit-identical to the
10.5 fleet, and other SDK lines differ on at least one of those. 10.5-era
signatures, keyfiles and on-chain reveals all keep working.

### Upgrade an existing validator

Upgrade when the owner announces a release, and before any activation block
the announcement names:

```bash
cd cascade
git fetch origin && git checkout main && git pull --ff-only origin main
git log -1 --oneline          # matches the commit the owner announced
uv sync --frozen --extra train --extra hippius --extra chain
python scripts/check_tls_trust.py   # same interpreter as the CLI
# restart cascade-validator the way you normally run it
```

- **Always repeat the `--extra` flags.** `uv sync --frozen` makes the venv
  match the lock exactly. Without the extras, it **uninstalls** them,
  bittensor included. Running processes keep working until their next
  restart or lazy import, then fail with `No module named 'bittensor'`.
  Satellites: `pip install -e '.[satellite]'` again, or `uv sync --frozen
  --extra hippius --extra chain`.
- **Don't skip the sync, even for a "small" release.** A release can move
  pinned dependencies. The 2026-11-25 launch release moves bittensor from
  10.5 to 11.3.0, and the validator refuses to start on 10.5 (error: "bittensor
  10.5.0 is installed but … needs the 11.x SDK"). `git pull` plus
  restart without the sync is never a valid upgrade.

- **Keep your state.** Restart from the same directory, so the validator
  finds its state files (`validator_state.db`, `cascade_state.json`,
  `warm_start_init.json`, `activation_*.json`). They carry your activation
  lock-ins and the last settlement you handled. Never delete them to
  "start clean". Copy them aside first if you want a rollback point.
- **Local `chain.toml` edits.** `git pull` refuses to overwrite them. Copy
  the file aside, pull, then re-apply only the edits you still need. The
  published file is the authority for every consensus value.
- **Check after restarting:**
  - the startup lines show `validator up` and `activation: restored …` for
    each lock-in;
  - `weights set:` lines keep appearing, about every 180 blocks;
  - there are no `rejecting manifest … contract_*` lines;
  - your weight vector matches the subnet's (the king's uid first).

Two log lines after an upgrade are expected (see
[What can go wrong](#what-can-go-wrong)): a `set_weights rejected … rate
limit` right after the restart, and the SDK's periodic `reconnecting` notice.

Register and stake as you would on any subnet (netuid above; weight-setting
needs a validator permit, i.e. stake above the subnet threshold).

Smoke-test the config with zero chain/GPU I/O:

```bash
cascade-validator --offline --chain-toml chain.toml
# prints netuid, king, dethrone_cp, manifest bucket, eval-pool source
```

## Run — this is the validate command

```bash
# mainnet (chain.toml and --network finney are the defaults, shown for clarity):
cascade-validator --chain-toml chain.toml --network finney \
  --wallet-name my-validator --wallet-hotkey default

# testnet:
cascade-validator --chain-toml chain.testnet.toml --network test \
  --wallet-name my-validator --wallet-hotkey default
```

Keep it under a process manager (systemd/tmux); it resumes cleanly from its
persisted state. A healthy settlement looks like:

```
new manifest round=… entries=3 (king:uid…,challenger:uid…,challenger:uid…); gating + scoring …
round=… k=2 decided=… lcb=… margin=… win=… king=… tenure=…
round=… weights set: reward_uids=[…] (n_uids=…, burn_uid=0)
published scored receipt round=… signed=True → s3://…/receipts/<your-hotkey>/round-….json
```

## Competition rules

Judge each settlement with the contract and signed configuration in force at
its boundary. Checked-in templates are not proof that a feature is live.

| Lane | Comparison | Required decision | Payment starts |
|---|---|---|---|
| A | Fully trained challenger versus the era king, with the pinned starting model and seeds | Private confidence-bound gain must clear the current dethrone margin; any active public benchmark gate must also pass | A v2 crowning sets the king's share; scheduled king checks later change it |
| B | The selected-expert update versus its compatible king/base | Each declared target must improve; other-domain, horizon and public benchmark regression guards must pass | With acceptance enabled, only committed acceptance at a scheduled warm start replaces paid holders |
| C | MarketCast fine-tune versus the untouched pinned Timestral base | Eligible future windows, gain/evidence thresholds, calibration and duplicate checks, then confirmation on fresh windows and the slot-holder comparison | A confirmed win that takes the target slot |

A's mainnet v2 public gate uses GIFT-Eval, BOOM, TIME and FEV. It requires a
suite-equal overall task ratio below 1, no suite's bootstrap ratio bound above
1 plus the configured tolerance (default 1%), and a suite-equal task win rate
of at least the configured minimum (default 50%, ties count half). Missing
required rows cannot establish a win. [Benchmark evidence](#cascade-specific-rules-the-things-other-subnets-dont-have)
below explains report binding, timeouts and fault classification.

B accepts up to three declared targets under the mainnet template. The trainer
selects their expert rows; the leg trains their union under one budget. The
measured 200B-lineage-point and routing-stability gate must open before B
starts. During merge acceptance, compare each update with the checkpoint
accepted so far, and test regression limits against the original init. Check
the permitted weight rows, original base, intermediate pointers and signed
evidence. Rejected updates neither merge nor earn. Deferred updates remain
unpaid, with existing eligible holders left in place.

C currently supports only the configured MarketCast targets, returns and
volatility. Its base is separate from the A/B lineage; its weights never merge
into A/B. The first pass creates a pending confirmation. Confirmation uses
windows starting after that first snapshot ended and must also take the slot;
a scientific pass below the holder's required bound is unpaid.

Infrastructure deferrals are not research losses. Store/read failures hold or
retry according to the bound evidence; malformed/non-finite model output can
be a checkpoint fault. Queue completion is not a verdict. Use the receipt's
stage, error class, reward state and exact report binding when explaining a
miner's result. The [miner guide](MINER.md#7-how-the-verdict-works) gives the
participant-facing rules and the [architecture](ARCHITECTURE.md) maps them to code.

## Cascade-specific rules (the things other subnets don't have)


### Training contract changes

Restart after an announced change to a locked `[training]` term. The
trainer publishes its full training contract inside each signed manifest,
and your validator gates only the terms it consumes — `arch_preset`,
`base_arch_digest`, `expected_gpu`, `train_seed_salt`, and each extra size's
preset / GPU pin. A mismatch there rejects every manifest
(`contract_locked_mismatch`) until you pull and restart. Every other
`[training]` change (worker-image re-pin, optimizer or schedule, budget)
needs nothing from you: your validator keeps scoring, and `cascade-audit`
reports the moved fields as a `contract-declaration` WARN.

### Scoring-rule changes

Adopt scoring-rule changes through the supported coordinated path.
New code and release-only fields require an upgrade before the announced
boundary. Supported numeric/rule settings can use
[owner-signed overlays](#owner-signed-network-config-dec-ca-0057) once the
installed release supports them; adoption checks and durable history govern
the effective block. Manually diverging `[scoring]`, `[eval]` or the cascade
envelope can still produce different verdicts and weights. For a release,
follow [Upgrade an existing validator](#upgrade-an-existing-validator) (pull,
`uv sync --frozen --extra train --extra hippius --extra chain` with the
extras, restart) before the announced activation block.
For a supported overlay, follow its adoption/effective-block evidence without
manually changing constants. Confirm the applied config identity and next
settlement's vector agree with the expected network state.

### Shared-series horizon ladder (DEC-CA-0068)

From its decided block, every rung of `[eval] scored_horizons` (64 / 256 / 720)
scores the SAME `[eval] shared_ladder_windows` series (4000): one seeded
even-by-domain draw over all of the snapshot's series, one window per series
per rung. A series too short for a rung keeps 64 steps of history and its
whole tail as the target, NaN-padded to the horizon; the scorer masks the
padded steps. Nothing to configure: a validator on the release signals the
`lad-<hash>` segment, lock-in at 51% of stake writes
`shared_ladder_from_block` (the first era start after it), receipts carry
`shared_ladder_block`, and `cascade-audit` replays each round under its own
rule (`shared-ladder` row). Before the block — and for every older receipt —
the per-rung ladder keyed on the window budget applies unchanged. Your
deployed chain.toml MUST carry the release's three `[eval]
shared_ladder_*` keys (including the `shared_ladder_feature` pin): without
them the validator refuses to start rather than fork. Expect ~6× today's
private-eval time per model; raise `--private-eval-timeout` (default 3600 s)
if your private host needs it. `decisions/DEC-CA-0068-shared-series-ladder.md`.

### Stake-based activation

Some changes are decided on chain by validator stake (DEC-CA-0045). At
startup your validator posts one plain commitment from your hotkey — the
readiness note, `cascade-ready:1:rolling-era-king:<lock>:<block>` plus one
`<feature>:<lock>:<block>` segment per pending on-chain decision (king
forfeiture `forfeit-<hash>`, dethrone bar v2 `margin-v2-<hash>`, the
DEC-CA-0067 bundle `v2b-<hash>`, the DEC-CA-0068 shared-series ladder
`lad-<hash>`). You'll see
`activation: signalled …` in the log. Posting is a signed `set_commitment`
(the intent is logged before signing; a rejected extrinsic is retried next
poll). At every boundary every validator sums the stake of permit-holding
validators behind each segment **as of the boundary block**; the first
boundary at or over `[activation] threshold` (51%) locks that feature in,
one-way, and it applies from the next boundary (margin v2: the next era
start). A lock-in logs `activation: <feature> LOCKED IN at boundary B (…)
— rollover at block R`; for the rolling-intake feature the validator then
logs `activation: DEC-CA-0043 rollover ARMED at block R …` as it writes
the block into its live config; the new rules apply from block R.
Lock-ins are persisted beside your state (`activation_state.json`,
`activation_forfeit_state.json`, `activation_margin_v2_state.json`),
stamped on receipts (`activation_block`), and written back into your note so a validator that
restarts or joins late adopts them from the notes alone. Lock-in is
one-way: stake drifting back under the line changes nothing. The count is
taken as of the boundary block; if your endpoint cannot serve it (a pruned
node) the validator logs `activation: as-of read at boundary B failed …`
and retries THAT boundary — never a later view — while it is young. Once
the boundary is older than the endpoint's prune window (300 blocks) and no
validator's note names a lock-in there, it is skipped (`boundary B is
unreadable here … skipping it`) and the next boundary is counted as of its
own block; a lock-in named in the notes is always adopted. A validator on
a release without a feature cannot parse the extended note and counts you
as not signed — install announced releases promptly; a validator still on
the old release when a feature applies falls out of consensus until
upgraded. A block typed into `chain.toml` always wins (the owner override).
`status/chain.json` carries the live tally (`activation.tally`,
`activation.forfeit`, …) for the dashboards.

### Compute and offloading

Compute depends on the role. Satellites replay signed evidence on CPU.
Full validators run private-pool inference and need the model stack and
suitable compute. Public benchmark evaluation can
be offloaded with `--eval-hosts eval_hosts.toml`, re-read at every eval.
Entries for GPUs on the same VM are combined; other machines are not pooled.
A missing/empty file just
means local evals. Your wallet and all consensus decisions never leave your
box. Exception: the MAIN validator (`[netconfig] owner_hotkey`) needs a GPU
once `[v2] bench_source = "validator"` is in force (it runs the lane-A
benches, DEC-CA-0063) and for MarketCast (DEC-CA-0064). Other full validators
replay those benchmark/MarketCast rows but still score the private pool.

Prepared Targon GPU VMs use this SSH interface; use the assigned port/user and
stage GIFT-Eval, BOOM, TIME and the [pinned FEV manifest](../benchmarks/README.md#pinning-fev-data).
The automatic Targon provider currently provisions CPU generation VMs only.
Public benchmark invocations use the frozen lock and enable both needed extras.

Private evaluation can run on the validator's `--device cuda`, or separately
with `--private-eval-hosts trusted_eval_hosts.toml`. That explicit flag sends
selected histories to the operator-owned GPU VM; targets, metadata, wallets
and score calculation stay local. A missing host, timeout or invalid reply
holds the round instead of switching to local inference or penalizing a miner.
Transient directories are removed after success/failure; cleanup failures are
logged for the operator to remove on the worker.
Checkpoints stay on the host under `_private_eval_offload/cache`, keyed by
the sha256 of their files and re-checked with `sha256sum` before each reuse,
so re-running a duel uploads nothing. The four most recently used are kept,
so allow about 20 GB of host disk.

**Update the GPU host with the validator.** The worker runs this repo's code on
the host, so deploy the same release there every time you update the validator.
Before uploading a checkpoint the validator asks the host what it supports. A
host on older code holds the round with an ERROR naming the missing contract
fields. Failed worker runs log the worker's own error in the validator log.

`--private-eval-workers N` defaults to `1`. Parallel workers each load a model
and keep the original per-window forecast call and deterministic draws; local
parallel mode limits torch to one CPU thread per worker. Size this explicitly
for GPU/RAM capacity. Qualify exact sequential/parallel forecasts on the intended
GPU/runtime before enabling it; the [operator procedure](OPERATOR.md#targon-gpu-evaluation)
covers this check. `--private-eval-timeout` bounds the complete offload, including
transfers (default 3,600 seconds). Other full validators still need a compatible
private evaluation runtime; the main validator's public-report replay does not
replace their private inference.
Private requests bind torch/numpy versions and numerical backend switches;
a worker applies those switches and refuses incompatible versions. CPU and CUDA
use different sampling backends, so qualification must use the intended device
backend and full validators must coordinate that choice before a live switch.

### Optional GIFT-Eval gate

`gift_gate_mode = "off"` ships in `chain.toml`. Under
`"shadow"` you see one `gift-gate round=… passed=…` log line per duel,
log-only; under `"enforce"` failing the gate vetoes takeovers and needs the
pinned bench data (`[eval] gift_gate_data_dir`) or an eval pod.

### Lane A public benchmark gate

This check can block a challenger that passed the private test. It reads a
signed benchmark report and its sha256-pinned per-item rows. Replaying this
report needs no benchmark GPU; full evaluators still need private-pool
inference compute. The
mode is `[v2] bench_gate_mode = "enforce"` on every v2 settlement, and
`[scoring] bench_gate_mode` (off) before v2. The rule depends on the
settlement:

- **DEC-CA-0054** (default). The challenger may not be significantly worse
  on GIFT-Eval, BOOM or TIME (paired bootstrap of per-item geomean(CRPS,
  MASE) at alpha/3), and its six-number geomean must be strictly better.
- **DEC-CA-0061** (`bench_gate_rule = "avg_noninf_winrate"`), for eras
  starting at or after `[v2] bench_gate_v2_from_block` (mainnet: `"v2"`,
  the v2 block). FEV becomes a fourth suite and the unit is one task. The
  challenger passes when all three hold: the suite-equal average of its
  per-task CRPS/MASE ratios to the king is below 1; no suite's
  paired-bootstrap ratio bound at alpha/4 exceeds 1 + `[scoring]
  bench_gate_tolerance` (0.01); and its suite-equal task win rate (a tie
  counts half) is at least `[scoring] bench_gate_min_win_rate` (0.5).

Who runs the benchmarks: before `[v2] bench_source_from_block` (and on testnet, where
`bench_source` stays `"trainer"`) the rows come from the trainer-signed
`benchmarks/round-<id>.json`. From it on mainnet (`bench_source =
"validator"`, `bench_source_from_block = "v2"`, DEC-CA-0063) they come
from the MAIN validator (`[netconfig] owner_hotkey`), which sweeps on its
own GPU only a challenger that cleared the pool, plus the cached king (and
king + init when the king check is due), and signs
`bench_v/round-<id>.json`. Every other validator HOLDS that settlement
until a later trainer-signed manifest records the report's sha256 (or
`"absent"` after `[v2] bench_report_timeout_settlements`; its clearers are
then infra, never a loss), and judges from exactly those bytes. An
`infra_failed` or `budget_deferred` entry is never a loss; a
`checkpoint_fault` fails the gate. The main validator needs a GPU
(`--device cuda` or `--eval-hosts`) and the benchmark data staged
(`cascade-benchmark-download`); `[eval] bench_workers` /
`bench_paired` size its sweep and `[v2] bench_sweep_hours` /
`bench_budget_hours` bound it (per checkpoint / per settlement).

Under the v2 task gate, a challenger-only missing, duplicate or non-finite
required score fails the comparison. An unavailable suite/report remains an
infrastructure deferral; it cannot establish a win. Tasks unusable on the king
side can be masked only up to 10% of a suite. Capped or incomplete reports cannot
establish a pass. Under enforce, an uncomputable gate leaves the king in place.
A store read failure retries the settlement. Log line:
`bench-gate round=… mode=… rule=… passed=… reason=…`. Receipts stamp
`params.bench_gate_rule`, under DEC-CA-0061 also
`verdict.bench_gate_detail` (`avg_ratio`, `worst_lcb`, `win_rate` and the
per-suite numbers), and under DEC-CA-0063 `bench_report`. The audit
`bench-gate` / `bench-source` / `bench-coverage` checks replay them from
the signed rows.

### Check your receipts

`cascade-audit latest --config chain.toml --network
finney --validator YOUR_SS58` checks your latest signed receipt (signatures,
seeds, digests, era, verdict and weights). Without `--validator`, `latest`
can select another validator's receipt from the shared pointer. Investigate
FAILs and read WARNs for missing evidence. See
[`AUDIT.md`](AUDIT.md).

### No archive node needed

Reads AS OF a past block go to your `--network` node first. When it has
pruned that block (the default `finney` endpoint is a lite node), the read is
retried once on `--history-network` (default `archive`, the SDK's public
archive endpoint), after a genesis-hash check that both are the same chain.
Writes and head reads never use it; `--history-network none` turns it off.
The same flag exists on `cascade-satellite` and `cascade-audit`.

Lane C's slot-holder deregistration check does not need history at all: each
validator snapshots the netuid's `hotkey → uid` live at every lane-C boundary
− 1, and the receipt records the holders it judged
(`lane_c_registrations`: `block`, `rows` of `{target, hotkey, uid}`,
`sha256`). Satellites and `cascade-audit` replay that record from the
signed receipt (`lane_c_registrations` row: digest, block, and that a
deregistered holder no longer holds its slot while every remaining holder
has a row). A validator catching up late takes the registrations from the
main validator's signed record, and reads the chain only if no record
exists. The stake-weighted activation tally and the audit's
`block-hash-onchain` check still read past blocks; they use the history
fallback.

## What can go wrong

| symptom | cause |
|---|---|
| `rejecting manifest … contract_digest_mismatch` | a manifest without a published contract body whose digest differs from your `[training]` — pull the current file AND restart |
| `rejecting manifest … contract_locked_mismatch` | a LOCKED contract term (arch, size, GPU pin, seed salt) differs — pull + restart; unlike the declared terms these are never waved through |
| `rejecting manifest … contract_body_mismatch` | the trainer's published contract doesn't hash to the digest it declared — do NOT restart into this; report it, the two claims disagree |
| `rejecting manifest … signature_invalid` | wrong `[manifest] trainer_hotkey` (don't edit it), or the trainer published unsigned |
| `rejecting manifest … era_mismatch` / `era_init_mismatch` / `era_king_pointer_mismatch` | the manifest's era stamp, init or king pointer disagrees with what your state derives — check you run the current release; report it if you do |
| `rejecting manifest … era_ref_unverifiable` / `era_ref_mismatch` | an entry's ref could not be checked (or does not match) against the hotkey's commitment history at its `train_block` — usually a chain endpoint without history |
| `manifest chain: … does not reach this validator's last handled settlement` | a `round-<id>.json` is missing from the bucket; the validator retries deeper each poll — report it if it persists |
| `no eval-pool snapshot published` | owner hasn't published a snapshot, or wrong pool creds |
| weights never set | no validator permit (insufficient stake), or the extrinsic fails — check `btcli` and `weight set failed` log lines |
| `set_weights rejected … the rate limit is 100 blocks` just after a restart | expected: the previous process set weights moments before. It retries each poll, and the next set lands within ~100 blocks |
| INFO `bittensor.transport: Connection to wss://… lost (…no response… in 60.0s); reconnecting` every few minutes | expected with SDK 11.3: it drops and reopens an idle chain connection. Harmless while `weights set:` lines keep appearing |
| every pool read `SignatureDoesNotMatch` | you set `POOL_S3_*` with the default endpoint — unset them |
| gift gate / bench slow | those want a GPU — `--eval-hosts`, or pin `gift_gate_data_dir` on a CUDA box |
| WARNING `chain read at block N pruned on finney (…); serving it from history endpoint archive (logged once per reason)` | expected on a lite node: a read AS OF a past block (block hash, as-of stakes / notes, a registration) was pruned there and was retried once on `--history-network` (default the SDK's `archive`, wss://archive.chain.opentensor.ai:443). Same chain state, same result; writes and head reads never go there. Nothing to do — no archive node of your own is needed |
| WARNING `chain history endpoint … is another chain …; history fallback disabled` | your `--network` is a testnet / local node and the history endpoint is mainnet's (genesis hashes differ): the fallback stays off. Pass `--history-network <that chain's archive>` or `none` |
| audit WARNs on `block-hash-onchain` | both the node and the history endpoint failed the read (or `--history-network none`): the check is a warning only — retry later or pass `--history-network <archive>` |
| `activation: as-of read at boundary B failed …` repeating | both your endpoint and the history endpoint failed the boundary read (the as-of tally reads the history endpoint automatically when your node pruned the block); it retries while the boundary is under 300 blocks old, then skips it unless a note names a lock-in there. Check that the history endpoint is reachable (or not `none`) |
| `lane_c_unverifiable: … registration of slot holder … as of block B unreadable` holding | rare now: eviction reads come from the boundary snapshot this node takes live at every lane-C boundary − 1 (`<state_db>.lane_c_registrations.json`), else — catching up late — from the MAIN validator's signed receipt record (`lane_c_registrations`), and only without either from the chain (with the archive fallback). Holding means all three failed: the node was down at the boundary, the main's receipt is not published yet, and the history endpoint is unreachable — it retries every poll |
| `marketcast round=R: the chain client has no uid_for_hotkey_at_block hook` | this client build cannot read historical registrations: a deregistered holder keeps its slot on this validator (verdicts unchanged, expiry still evicts) — run the current release |

**Emergency: stop endorsing without going dark.** If something looks wrong —
a suspect manifest, a scoring result you don't trust, a possibly-compromised
key — don't stop the process (your last weights linger on chain and you go
Yuma-inactive). Instead restart with `--force-burn` (or set
`[validator] force_burn = true`): every weight-set burns to the subnet's
burn UID while your `last_update` stays fresh, so you remain an active
validator endorsing nobody. Your champion state keeps evolving normally on
disk; drop the flag and restart to resume voting it. Every push logs
`FORCE-BURN active` so it can't be forgotten.

## Rewards

Use the settlement's effective policy; validator operators do not set their
own payout constants. Historical settlements retain the older geometric court
rule. For mainnet v2:

<!-- cascade:rewards:summary:start -->
These are the live mainnet rules from the launch at block 9,586,800 (about 2026-11-25 22:27 UTC): the checked-in `chain.toml` plus the launch overlays `deploy/overlays/launch-20261125.pre.mainnet.toml` (step 1) and `launch-20261125.mainnet.toml` (step 2), and for the values in force now the newest checked-in signed overlay `deploy/overlays/live-seq17.mainnet.toml`. Signed overlays override `chain.toml`, and a later one can change these values; check `cascade status --json` and the signed reward records before submitting.
Percentages are shares of total emissions. A lane's pool is its budget; miners receive only the shares they earn, and the rest burns.

| From block 9,586,800 | A pool | B pool | C pool | D pool |
|---|---:|---:|---:|---:|
| Step 1 (overlay cfg-961291bc, lanes B and C) | 50% | 35% | 15% | 0% |
| Step 2 (second overlay, lane D armed) | 0% | 35% | 15% | 50% |

- **Lane A is closed to new challengers from block 9,586,800** and is finished; its final king (Cascade I) became the house entry in lane D. The intake refuses a new lane A fund or funded submit (`409 lane_ended`) and the trainer seats no new challenger. King checks and promotions are off (`[v2] reign_warm_start_blocks = 0`), so the lane A king is frozen as the reference model for lanes B and D. In step 1, A's pool pays that king its ladder share, which no longer changes; the rest of A burns.
- **Lane D:** the launch's step 2 armed lane D; it is armed from block 9,590,400. D takes its 50% from lane A. At lane D genesis the house entry (the frozen lane A king) holds the lane D throne and D's share stays with the lane A king until the first miner is crowned lane D king. Then D's pool pays its court 80/15/5 (king, then the two previous kings). The crown bar is fixed at 3% live (the signed overlays set `d_margin = d_margin_start`; read `crown_bar` / `params.d_margin` in the signed report); the `chain.toml` template's 3% falling to 1% over 32 settlements is not live. A crown must also pass the drawn public-benchmark gate. The public-half weight was 0 (live-only) at launch; later signed overlays set it to 0.6 and then 0.8 (seq 18, from block 9777600), so live and public are scored 20/80. The embargo was 24 h at launch and 48 h from block 9,619,200 (signed overlay seq 9); signed overlay seq 13 (block 9,676,800) sets it to 0 h, and judging starts 24 h after the entry. Every live window is unseen by the entry. Since 2026-12-12 the aligned channels of a multichannel live-pool series are scored as one `(C, L)` window (`live_multichannel`). Entries revealed in the same settlement period (the same 3 h window) are judged together, as one cohort on the windows they all share, with a family-wise (max-T) LCB, and wait together until that shared set meets the floors (from 2026-12-04, #1067).
- **B (Model design):** from block 9,723,600 (signed overlay seq 14) lane B's only slot is `arch`: it pays 35% of total emissions to its holder every settlement, with no decay or expiry, until a challenger takes it; an empty slot burns. A challenger's combined live/public LCB over the pinned base model must reach 3% against the sitting design king (while the slot is vacant, against the pinned Cascade MoE Base - 69.02M reference; live since 2026-12-22, no Model training king check). Entries go through the signed intake (`/v1/lane-b-arch/`), not `cascade lane-b fund`; the expert-generator legs are not judged while `arch` is the only slot.
- **B history (expert legs, retired):** At launch the 10 expert slots each pay 3.5% of total emissions to their holder every settlement, with no decay or expiry, until a newer leg's accepted merge takes the slot. Qualification is unpaid: pay starts only when a qualified expert is accepted into a shared era init, and the code opens a new init only at a lane A promotion. With lane A promotions off, **no lane B slot is paid under the launch config**; qualified experts wait as pending until the owner changes this. Every leg is tested on every slot: up to 4 declared targets clear at a 1% gain LCB, any other slot at 2%; one miner may hold every slot.
- **C winner:** an initial test pass is unpaid. A later confirmation must win the target slot. C's pool is divided by competition weight, then target count. The current sole competition, MarketCast, has 1 target: each full-pay slot is 15% of total emissions.
- **C full-pay duration:** MarketCast C: a flat 30 days (60 eras) for any confirmed win (`deploy/overlays/live-seq17.mainnet.toml`); the `chain.toml` template scales 5 days (10 eras) at LCB 0.01, rising linearly to 20 days (40 eras) at LCB ≥ 0.05. C uses confirmed gain; each win keeps its recorded duration. B has no tiers.
- **C progression:** C has no decay: its slot ends when the full-pay duration ends. Age starts at C confirmation. A new holder stops the old holder's pay.
- **Burn:** unpaid A, empty B slots, empty/ended C slots and inactive competition allocations go to `burn_uid`; they are not shared among other miners. An unlaunched lane has no reserved pool.
- **Check payment:** read signed reward records and on-chain weights. Queue completion, qualification and pending confirmation are not paid wins. Public status reports `reward_status=not_verified` because it does not verify payment.
<!-- cascade:rewards:summary:end -->

Derive the vector from `emission`, accepted B holders and confirmed C holders;
verify expiry, registration and all remaining burn. Do not normalize rewards
among the non-burn recipients. `cascade-audit` replays this accounting.
The [complete schedule](MINER.md#rewards-allocation-burn-and-progression)
includes every clock, key-recovery condition and a worked allocation.

## King forfeiture (DEC-CA-0048)

`[scoring] forfeit_hotkeys` / `forfeit_from_block` / `forfeit_successor_hotkey`
are consensus constants, inert while the list is empty. From the block, every
validator strips the listed hotkeys from the throne and the payout court and
crowns the named successor (else the most recent eligible former king, else a
vacant throne) — on the first poll that reaches the block, no manifest needed
(standing weights are re-pushed as soon as the chain's rate limit allows); a
settlement whose boundary reaches the block applies the same, idempotently.
With `forfeit_from_block = 0` and a non-empty list the block is decided on
chain through the readiness note's `forfeit-<hash>` segment (see above); a
typed block is the owner override, and then every validator must carry the
same value before that boundary or weights fork there.

## cascade v2 go-live (DEC-CA-0050)

V2 starts at the configured era boundary, `[v2] from_block`. There is no
separate v2 readiness vote: validators must already support its code and
contract. A release can set the block in `chain.toml`; an installed compatible
fleet can also adopt this supported field through an owner-signed overlay,
which has its own stake/adoption rules. Upgrade before activation or the
validator can judge the same settlement under different rules.

- `from_block = 0` (checked-in mainnet template): v2 is off; nothing below changes.
- From the first era starting at `from_block`:
  - Lane A is judged under the `[v2.training]` contract (Cascade MoE Base - 1.23B total parameters):
    the contract gate, `base_arch_digest`, the checkpoint guard and the
    eval all resolve the settlement's contract at its ERA START (pure block
    arithmetic). The settlement AT `from_block` still belongs to the last
    toto2 era.
  - The era envelope requires random init for the new lineage: a toto2
    generation never initialises a v2 era. The random-init window comes from
    `[v2] random_init_eras` (checked-in mainnet: 14), in addition to the
    protocol's minimum warm-start offset; do not assume the third era is warm.
  - Lane A keeps the full allocation until B or C launches independently
    (`from_block = 0` means off). C taken from A may launch first; A/C then
    split 75/25. B's launch must be an era start at or after v2;
    the settlement AT its launch still uses the preceding era's allocation.
    B reserves 25% when launched: A/B split 75/25 while C is off, and
    A/B/C split 50/25/25 while C is on. B's share has one slot per
    `[lane_b]` domain plus one per `[eval]
    scored_horizons` rung (mainnet 7 + 3 = 10; testnet 7), each holder
    paid 100 % of its slot every settlement until a newer accepted merge
    takes it (LANE_D_PLAN rev6.22: no decay, no TTL); empty slots burn.
    Every judged leg is tested on every slot (declared targets at
    `gain_margin`, the rest at `undeclared_gain_margin`, two max-T
    families). Under merge acceptance recovery walks the complete ledger. With `[lane_c]`
    armed, mainnet C takes its share from A (A 50 / B 25 / C 25). The
    explicit `takes_from = "lane_b"` retains the existing testnet split.
    Lane-C recovery replays back to its saved boundary, or activation for
    missing/torn state. Its holders and pending report identities survive
    payout expiry, so `lane_c.replay_settlements` cannot truncate recovery.
  - Every receipt stamps `v2_block`; `cascade-audit` checks it (`v2`).
  - From `[lane_b] acceptance_from_block` (mainnet: `"v2"`; testnet: 0),
    individual passing legs are unpaid qualifications. A warm-start merge
    must carry signed intermediate checkpoint pointers and public benchmark
    rows. Validators rebuild each step, re-score its private windows, require
    marginal target gain against the accepted checkpoint so far, and check
    regression limits against the original init across every domain and
    horizon. Only accepted targets replace paid holders, with the clock at
    that warm start and tiers from the accepted marginal gain. Replays keep
    that clock; rejected combinations neither merge nor earn and cause no
    slash. Public rows retain the existing trainer-evidence trust model.
- Upgrade checklist: pull the v2 release, keep `chain.toml` in sync with the
  published one (the `[v2]`, `[v2.training]` and `[lane_b]` tables), restart
  before the block. Nothing else to configure.

## Owner-signed network config (DEC-CA-0057)

This release uses `cascade-netconfig/2`. Overlay bodies bind both the chain
deployment (`[netconfig] network_id`) and `netuid`; v1/unbound envelopes must
be replaced with a freshly reviewed, signed v2 envelope. Burn destinations
(`scoring.burn_uid`, `lane_b.remainder`) are release-only. Existing nodes
retain rollback protection in durable overlay history. Bootstrap a replacement
node from authenticated state; a rolled-back store cannot prove its own latest
version to a fresh node without a trusted external checkpoint.

Verdict and payout constants can change without a release: the owner signs
an overlay and the fleet adopts it by stake. You configure nothing beyond
keeping `chain.toml` current.

- `[netconfig] owner_hotkey = ""` (both checked-in templates): completely
  inert. Nothing is fetched or signalled and every config, note and receipt
  is byte-identical to a release without the feature.
- With the owner key set (the owner's main validator hotkey), every poll
  re-reads `config/network/latest.json` from the manifest bucket (every
  `poll_seconds`, default 300). Your validator needs READ access on
  `config/network/` beside `manifests/`. It verifies the owner's signature
  and the `seq` / `prev` hash chain, refuses a rollback or a fork, and
  re-parses `chain.toml` + the overlay through the normal loader (era
  boundaries, seams, lane checks). An overlay may only touch `[scoring]`,
  `[eval]`, the `[round]` schedule keys, `[v2]` runtime policy,
  `[lane_b]`, `[lane_c]` and the listed numeric `[marketcast]` controls;
  anything else is refused and logged. Run `cascade-validator
  --netconfig-policy` to inspect the keys supported by your installed
  release without contacting the chain or storage.
- A verified overlay is signalled as a `cfg-<8 hex>` segment of your
  readiness note (DEC-CA-0045). 51 % of permit stake locks it in. It applies
  at its `effective_block` (an era start) if the lock-in lands before it,
  otherwise at the first era start after the lock-in. An overlay whose
  changed `*_from_block` values would lie before that block, or that would
  move the grid before it, is refused and never applied (log line
  `netconfig: … REFUSED`).
- Adopted overlays are kept as history in `netconfig_state.json` beside
  your state file (atomic writes with `.bak`). Do not delete it: a node
  without it judges replays and catch-up under the wrong config. Every
  settlement is judged with the config in force at its block, and its
  receipt stamps `netconfig_seq` / `netconfig_digest`. `cascade-audit`
  fetches that overlay and re-derives under it (`netconfig` check).
- The note is 128 bytes. When it overflows, the `cfg-` segment is the last
  one dropped. An overlay that types a decided block (`forfeit_from_block`,
  `margin_v2_from_block`, …) removes that feature's segment.
- These still need a release: new code, locked `[training]` / `[v2.training]`
  terms, the trainer or owner hotkey, the `[storage]` keys you read, and the
  `[chain]` SDK pin. MarketCast's base pins, activation, suites, data
  sources and window construction remain release-only. Existing benchmark
  source selection, rule activation, timeouts and compute budgets, and the
  listed MarketCast numeric thresholds/pay tiers can use overlays. A node
  needs the release supporting these keys once; later supported changes
  need neither a restart nor an update. An overlay cannot install new code.

## Lane B track: what validators check

The lane B track adds suite targets, miner-declared expert rows, a choice of
opening rule and the sentinel interaction. The checked-in templates ship it
unarmed: `[lane_b] suite_targets = false`, `[lane_b] contamination_hashset = ""`
and `open_rule = "cogate"`. At those defaults no consensus surface reads the
track keys, so no contract, verdict or receipt digest moves. You configure
nothing beyond keeping `chain.toml` current.

**The hash-set pin is a content hash (DEC-CA-0075).**
`[lane_b] contamination_hashset` pins the benchmark hash set the funding
intake scans submissions against (`sha256:<64 hex>`, or `""` for none). It is no longer
release-only: an owner-signed overlay may set it, together with
`contamination_hashset_key` (the storage key holding the bytes). A reader
first looks for a `benchmarks/contamination/hashset-v<n>.json` artefact of
the release at the pin, else fetches the key and verifies the bytes'
sha256 against the pin before parsing them. On any mismatch or missing
artefact the intake fails closed and funds nothing.

**Contamination receipt.** While the pin is set, every lane B fund the intake
accepts carries a `contamination` receipt, stored on the queue entry:
`{hashset_version, result, suite, window_id}`. `hashset_version` is the version of
the pinned artefact, and `result` is `clean` for an accepted entry. An
`embedded` or `budget_exceeded` tree is refused at intake and never reaches
a leg, so nothing reaches you to judge.

**Declared rows.** A miner may name the expert rows a leg trains
(`declared_rows`, keyed by MoE ordinal). The intake checks them against the
per-layer clamp (`min_experts_frac` / `max_experts_frac`) and binds them to
the hotkey signature. Declared rows change only which rows the leg trains.
The leg is judged by the same qualification and merge-acceptance code as a
leg whose rows the trainer picked.

**Short histories are masked, not edge-padded, from block 9619200.**
`[lane_b] pad_mask_from_block` (code default `9619200`; `0` = never by this
key) is a lane B default, not a network activation. From that settlement
boundary the lane B expert judge and the merge-acceptance scores mask a
short history instead of edge-padding it, on the trainer and on the main
validator at the same block. The network rule `[eval] pad_mask_from_block`
still applies to lane B when it comes first, and lane A reads only that key,
so the duel is unchanged. No manifest, receipt or lane B report field records
the choice, and a satellite replays the signed rows without scoring, so a
satellite needs no update. The main validator, the trainer and the private
eval host must run this release before the block: a host without the
pad-mask worker holds the lane B judgement (it never falls back to the
edge-pad). Leave the key out of `chain.toml` and out of overlays; the code
default is the rule.

**The sentinel is neither a guard nor a target for its era.** With the
cross-lane sentinel armed (`[v2] sentinel_from_block`), the era's sentinel
suite is left out of the lane B public guards and is not required that era.
A suite-target entry aimed at it is deferred by the trainer
(`deferred: sentinel_target`), so it is never judged on that suite in that
era. Every other suite pairs exactly as when the sentinel is unarmed, and an
unarmed sentinel leaves the judgement byte-identical.

**The opening rule and the gate record.** `open_rule` selects how lane B
opens. `cogate` (the default) needs the lineage's `open_tokens` and stable
routing against the previous king. `tokens` needs only the tokens.
`tokens_king_check` needs the tokens and a passing lane A king check in your
signed receipts. The trainer latches the gate once and records:

| Field | Meaning |
|---|---|
| `gate_rule` | The `open_rule` the gate opened under; empty while closed. |
| `gate_evidence` | The facts that satisfied it: `lineage_tokens`, `open_tokens`, the block and era and, under `tokens_king_check`, the receipt's `king_check` record. |
| `gate_closed_reason` | While closed: `tokens_short`, `king_check_not_passed` or `king_check_unavailable`. |

`status/lane_b.json` publishes `open_rule`, `gate_rule`,
`gate_closed_reason` and `gate_opened_block`. Under `tokens_king_check`, the
`king_check` in `gate_evidence` comes from the validators' own receipt, so
you can compare it with your receipt for the same round.

## Lane D: what satellites verify

Lane D (open weights, [LANE_D.md](LANE_D.md)) ships unarmed:
`[lane_d] from_block = 0` means no settlement judges it and no consensus
surface reads the table. It is armed by a signed overlay at an era boundary
and stopped by the kill switch `[lane_d] until_block`. You need no new
hardware: the main validator's eval host computes the forecasts, and the box
scores them against the private targets.

Each settlement the main validator signs a `lane-d-report/1` report
(`cascade/validator/schemas/lane_d_report_1.json`; every object is closed and
the open `extensions` map is never consensus). The satellite replay
(`cascade/satellite/lane_d_replay.py`) and the audit (`check_lane_d` in
`cascade/audit/lane_d.py`) re-derive it without a pool, weights or torch.
The fields added for lane D replay:

| Field | Where | What is checked |
|---|---|---|
| `rows_sha256` | top level | The sha256 of the canonical `rows` (sorted keys, compact separators, no NaN) is re-derived; a mismatch is refused |
| `judged` | top level | The digests judged this settlement; must equal the verdicts, with the per-settlement caps walked FIFO by `(reveal_ts, digest)` |
| `skipped` | top level | One typed skip reason per digest; must match `entries[].reason`, and no open entry may be silently omitted |
| `coldkey` | `entries[]` | The coldkey recorded at `ready` (null while unresolved); replayed at the same trust level as the rows, so no archive node is needed |
| `confirmation` | `verdicts[]` | Stage, rule, first-clear set and the king at the first clear; the confirmation set must be disjoint from the first |
| `halves` | `verdicts[]` | rev6.18 A3/A8: the live (forward) and public half point gains with their window counts; with `sources` (live, GiftEvalPretrain, RMISC) and `domains` (bootstrap clusters) re-derived from the signed rows, as are the combined `lcb` / `gain` and the clear (`LCB ≥ d_margin` and both halves' gains > 0) |
| `rows` / `rows_sha256` | `public` | rev6.18 A3: every judged model's score on every kept public window (drawn minus dropped); the digest is re-derived (burn class `ld_rows_sha256`) and the rows feed the verdict re-derivation |
| `min_target_ts` | `windows[]` | The data-time clock: the earliest target point's timestamp, which must be after max(T) plus `forward_margin_hours` |
| `min_first_seen_ts` | `windows[]` | The first-seen clock: the earliest first-seen time over the target points, which must be after the same bound |
| `mirror_lag_hours` | `windows[]` | The feed's measured mirror lag, checked against `max_mirror_lag_hours` |

Per settlement the replay checks the pinned signer's sr25519 signature over
the canonical body, that the stated `params` equal the `[lane_d]` config in
force, the seed, the forward-only bound on both clocks, the floors, one
finite row per window and scored model, the max-T LCBs, gains and clears from
the signed rows, the gate draw from the boundary block hash, the crown, the
court and its decayed shares, and the receipt links. Once a settlement does
not match, every later one is unverifiable (`prior_unverified`).

What satellites cannot verify: satellites hold no pool and `pool_d` is
private, so they cannot re-derive the targets, the window histories or the
forecasts; they trust the signed rows and clocks. A loser's rows are not
reproducible either, because its weights stay private. Crowned kings are
public, so their rows become re-scorable once a `pool_d` snapshot is
revealed. This trust level is lower than lane A's bench numbers and is
accepted explicitly (D17).

A settlement with no lane D report is re-derived from its absent receipt
record (`check_lane_d_absent`); on a pass a satellite burns lane D's share,
and only lane D's.

**Lane D payees at the push (#913).** When lane D pays its signed court
(KING_D, then prior kings, at the `[lane_d] court_weights` in force at the
settlement), the court's `uid -> hotkey` slots join the satellite's
`reward-uid` attribution. If the satellite's own metagraph registers a lane D
court uid to a different hotkey, lane D's share (and only lane D's) burns to
`burn_uid`; lanes A/B/C are set as derived (log tag `lane_d_check_burn …
reward-uid`). A lane A/B/C payee mismatch still burns the whole vector.

### Lane D: rebuilt from empty state (#910)

Lane D's state (`lane_d_state.json` and `lane_d_state_reports/`, next to the
validator state DB) lives only on the main validator, which produces the
settlements. It is not rebuilt from the published reports. The rules:

- A node that cannot settle a boundary itself pays the court of the signed
  published settlement at that boundary (`lane-d/reports/…`,
  `lane-d/receipts/…`) when the audit's lane D checker verifies it, exactly
  as a satellite does. This covers a main validator restarted with a lost
  state and a full validator that does not produce lane D (no
  `--lane-d-inputs`). Otherwise lane D's share burns, and lanes A/B/C are
  unchanged. A rebuilt node never starts from genesis: it stops at
  `state_digest_mismatch` / `state_missing`.
- To produce new settlements after a state loss, the main validator needs
  its state restored from a backup whose digest equals the last published
  receipt's `posterior_state_sha256` (`restore_state`). Until then lane D's
  share burns everywhere, per lane. Keep both paths in the main
  validator's backup set before lane D arms.
- Satellites hold no lane D state. A satellite rebuilt from empty state
  replays lane D from the published records and anchors continuity at its
  first receipt.

### Lane D: when its court reaches the weights

The vector at a settlement boundary pays lane D's court only when the
settlement published at exactly that boundary is in the validator's memory.
Three rules get it there in time (`cascade/validator/weights.py`):

- The first push at a boundary submits the boundary's lane D step and waits
  for it, at most `LANE_D_COURT_WAIT_S` (120 s), once per boundary. The log
  line is `lane D: the weight push at boundary N waited X s`.
- With no court after that (a restart, a node that does not produce lane D)
  the push reads the signed published settlement at that boundary and pays
  it if it verifies.
- A push that still went out without a court is followed by a re-assert 100
  blocks later (the chain's rate limit) once the court is known, instead of
  the usual `weight_set_interval_blocks`.

A lane D step slower than the bound therefore burns lane D's share for
about 20 minutes of that settlement, not 36. A step that never publishes
burns it for the settlement, as before.

## Satellite validators (DEC-CA-0058)

A satellite does not evaluate anything. It replays the main validator's
signed receipts and sets the vector that replay derives. It needs no GPU, no
eval pool, no checkpoints and no torch. The main validator is the owner's
validator whose hotkey is `[netconfig] owner_hotkey` (the same key that signs
the DEC-CA-0057 overlays). Satellites are inert while that key is empty.

**Install (small CPU box, no `[train]` extra):**

```bash
git clone https://github.com/TensorLink-AI/cascade && cd cascade
pip install -e '.[satellite]'          # == .[hippius,chain]: boto3, hippius-hub, bittensor 11.3.0
export HIPPIUS_S3_ACCESS_KEY=...       # READ access on the manifest bucket
export HIPPIUS_S3_SECRET_KEY=...       # (manifests/, receipts/, benchmarks/, bench_v/, marketcast/, config/network/)
```

**Upgrade:** `git pull`, then `pip install -e '.[satellite]'` again (or
`uv sync --frozen --extra hippius --extra chain`, with the extras: a bare
`uv sync --frozen` uninstalls bittensor). Then restart `cascade-satellite`.
Keep the state dir.

**Run:**

```bash
cascade-satellite --chain-toml chain.toml --network finney \
  --wallet-name my-validator --wallet-hotkey default
# same thing: cascade-validator --satellite … (its --cache-dir is the state dir)
# one pass, prints the status JSON: add --once
```

`chain.toml` must carry `[netconfig] owner_hotkey` and `[manifest]
trainer_hotkey`. The satellite refuses to start without them. Register and
stake as for a full validator. State lives in `--state-dir` (default: the
directory of `[validator] state_db_path`): `satellite_state.json`, the
activation records and `netconfig_state.json`. Do not delete them: the
anchor is what continuity is checked against.

**What it checks, per settlement, oldest first.** It walks the main
validator's `receipts/<main>/round-<id>.json` back from `latest.json` along
the trainer's signed `prev_round_id` links (the receipt index is the fallback)
to the last receipt it replayed. Then, for each receipt:

| check | what |
|---|---|
| `main-signature` | the receipt is signed by `[netconfig] owner_hotkey` |
| `manifest-signature` / `manifest-fetch` / `manifest-digest` | the trainer signed the manifest; `manifests/round-<id>.json` is published, its sha256 is the receipt's `manifest_sha256`, and it equals the embedded manifest |
| `continuity` | the trainer's hash link to the previous settlement, and the receipt's `state_prior_sha256` equals the previous receipt's `state_post` (king, tenure, court, ladder, lane-B/C slots and pending). Missing receipts in the chain also fail here. |
| `lane_c_chain` | lane-C pending entries carry over exactly (`check_lane_c_chain`) |
| every `cascade-audit` tier-0 row | verdict, cohort correction, KOTH params, bench gate (replayed from the signed bench report: the trainer's, or the main validator's `bench_v/` one under DEC-CA-0063), king check / ladder / emission, lane-B/C payouts, weights. These run under the receipt's DEC-CA-0045 blocks and its owner-signed overlay. |
| `weights-derive` | the satellite's own rebuild of the vector equals the recorded one |
| `reward-uid` (each push) | every paid UID is registered on the satellite's own metagraph to a hotkey the receipt pays |

**What it sets.** All checks pass ⇒ the vector it derived, through the normal
weight path (float32 → u16, `WEIGHT_RETRY_BLOCKS` retry). It re-asserts every
`weight_set_interval_blocks`. A receipt without a vector (a gate rejection)
keeps the standing vector. Any failed check ⇒ it burns to `burn_uid` and stays
active. The failing check is logged at every push until a later receipt
replays cleanly. A failed receipt still becomes the continuity anchor when its
main signature verifies, so recovery needs only one clean receipt. A check
that cannot run is retried, never treated as a verdict. Examples: storage
down, the bench report or overlay unreadable, no sr25519 verifier.

**Main validator silent.** It re-asserts the last verified vector until
`[satellite] stale_after_blocks` (default 3600 = one era) past that
settlement's boundary. After that it burns until a new receipt verifies.

**Status.** `<state-dir>/status/satellite-<hotkey>.json` and one log line per
poll give the mode (`following` / `holding` / `burning`), the last verified
round and the last failing check.

**Readiness notes.** A satellite posts its DEC-CA-0045 / DEC-CA-0057 note like
a full validator. It runs the same activation code with its own persisted
records, so its stake counts toward lock-ins. The overlay it replays under is
the one each receipt stamps (fetched by digest, signature checked against the
owner key).

**What it cannot detect.** Fabricated score rows. The satellite replays the
recorded per-window scores; it never re-scores a checkpoint. Reproduction
from the public checkpoints covers that (`cascade-audit round <id> --tier 2`,
experimental: GPU and the `[train]` extra), not satellites. A main validator
that never publishes
holds satellites on their last vector for `stale_after_blocks`, then burns
them.
