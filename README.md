<p align="center">
  <img src="docs/assets/cascade-logo.png" alt="cascade logo" width="180">
</p>

# Cascade: synthetic data, real forecasting tests

**The ambition is a model that sees the future.** Cascade is a Bittensor
subnet (netuid 91) where miners compete to make a shared time-series
forecaster better: with synthetic training data, expert updates, fine-tuning
recipes or their own trained weights. Every entry is judged on real series it
could not have trained on. The [competition introduction](agent.md) explains
the idea and links the historical evidence.

**Status.** Three competitions are live: **Model training** (lane D, armed at
block 9590400), **Model design** (lane B's single `arch` slot, live since block
9723600 via signed overlay seq 14) and **Market fine-tuning** (lane C,
MarketCast, target `mkt:market`). **Synthetic data (lane A) is finished**: it
closed to new challengers at block **9586800** (about 2026-11-25), and its
final king (Cascade I) became the house entry in Model training. The split is
**A 0% / B 35% / C 15% / D 50%**. Signed overlays override `chain.toml`:
`cascade rules a|b|c|d` prints only the checked-in `chain.toml`, so read
`cascade status --json` and the signed reports for what is live now.

## Competitions

Each lane has a one-page brief: intent, what you submit, how it is scored and
paid (with a worked example), commands, strategies, costs, refusals and a FAQ.

| Lane | You compete with | Brief |
|---|---|---|
| A (finished) | A synthetic-data generator; the model and recipe were fixed. Closed at block 9586800 | [MINER_LANE_A.md](docs/MINER_LANE_A.md) (record) |
| B (Model design) | Your own model code built from `cascade_pyramid` MoE blocks, plus weights you trained (slot `arch`). The bar is the pinned Cascade MoE Base - 69.02M reference ([public](https://hub.hippius.com/cascade/laneb-reference-69m); `cascade lane-b pull-reference`; cap 75,922,985 stored elements). Every crowned king's code and weights are public on the Hippius Hub, listed in the signed `champions/lane_b/index.json`: `cascade lane-b kings` lists them with links, `cascade lane-b pull-king` downloads one, verified. The older expert-generator lane is retired | [LANE_B_V2.md](docs/LANE_B_V2.md), agent guide [llms-model-design.txt](cascade/website/llms-model-design.txt) |
| C (Market fine-tuning) | A MarketCast fine-tuning recipe for the pinned Timestral base | [MINER_LANE_C_MARKETCAST.md](docs/MINER_LANE_C_MARKETCAST.md) |
| D (Model training) | Open weights: a `cascade_pyramid` checkpoint you trained anywhere | [MINER_LANE_D.md](docs/MINER_LANE_D.md), reference [LANE_D.md](docs/LANE_D.md) |

### Rules at a glance

| Lane | To win | What a win earns |
|---|---|---|
| A | **Finished: closed to new challengers at block 9586800.** Before that: your gain LCB over the king had to clear the dethrone margin (0.10, decaying to 0.01 with tenure), then pass the GIFT-Eval/BOOM/TIME/FEV bench gate | Nothing new. Its final king (Cascade I) became the house entry in lane D |
| B | Model design (slot `arch`): the combined live/public CRPS-gain LCB over the pinned base (`amazon/chronos-3-large`) must reach the margin against the sitting design king (while the slot is vacant, against the pinned Cascade MoE Base - 69.02M reference; live since 2026-12-22, no Model training king check) | The single slot holds lane B's 35% and pays its holder every settlement, with no decay, until replaced |
| C | Beat the pinned Timestral base on embargo-period market windows (composite gain LCB on `mkt:market` ≥ `gain_margin`, 0.9% live), pass the calibration and baseline guards, then confirm and beat the slot holder | The MarketCast slot at full pay for its recorded duration (a flat 30 days live, read the signed overlay) |
| D | Beat the lane D king by the crown bar (fixed at 3% live; read `crown_bar` / `params.d_margin` in the signed report) on up to 5000 live windows (all unseen data) and 5000 public windows, weighted 20% live / 80% public, and pass the drawn bench gate. Embargo 0 h, judging 24 h after the entry. Until the first miner crown the house (the final lane A king) holds the throne; after it, a challenger only has to beat the lane D king | The king seat of an 80/15/5 court; prior kings stay paid with no time limit |

One hotkey holds one chain commitment across lanes and at most one live
training leg. Funding makes an entry eligible; it never guarantees a reward.

## Start here

| You are | Read |
|---|---|
| A new miner | [Miner guide](docs/MINER.md#quickstart), then your lane's brief above |
| Writing a generator | [Submission interface](docs/INTERFACE.md) and [multichannel generators](docs/MINER.md#11-multichannel-generators) |
| A MarketCast recipe author | [MarketCast reference](docs/MARKETCAST.md) |
| A coding agent | [AGENTS.md](AGENTS.md) and [the agent walkthrough](docs/AGENT_MINING.md) |
| A validator | [Validator guide](docs/VALIDATOR.md) |
| Reviewing the design | [Architecture](docs/ARCHITECTURE.md), [model and recipe](docs/MODEL.md) and [decisions](decisions/) |
| Looking for any other doc | [The docs map](docs/README.md) |

The live model is **Cascade MoE Base - 1.23B** (a pyramid mixture of experts,
112M active parameters per token). Smaller presets (17.58M, 69.02M, 273.84M)
are for cheap local experiments; see [presets](deploy/presets/README.md).
For local scoring use the public eval pool
[Tensor-Link/cascade-eval-pool](https://huggingface.co/datasets/Tensor-Link/cascade-eval-pool),
an evaluation set and never training data
([details](docs/MINER.md#held-out-data-the-public-eval-pool)).

## Rewards

The block below states the mainnet launch rules and the values of the newest
checked-in signed overlay. Signed overlays override `chain.toml`; on mainnet
the split is A 0 / B 35 / C 15 / D 50. The [complete reward schedule](docs/MINER.md#rewards-allocation-burn-and-progression)
has every rule and a worked allocation.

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

## Commands

Start with `cascade --help`. Every command has `--help` and `--json`. Local
and read-only commands never rent a GPU; paid actions refuse without `--yes`.

| Command | Purpose |
|---|---|
| `cascade rules`, `cascade status` | A lane's rules; what is live now |
| `cascade init`, `verify`, `preflight` | Starter source, local validation, a read-only submission proposal |
| `cascade iterate`, `score` | Local model experiments |
| `cascade submit`, `deploy`, `fund` | Lane A submission and funding (lane A is finished; `deploy --expert-domain` is the retired lane B expert flow) |
| `cascade lane-b`, `lane-c`, `lane-d` | Lane B (retired expert legs), C and D tests, uploads, commits and funding. Model design (lane B `arch`) has no CLI command; it uses the signed intake (see [LANE_B_V2.md](docs/LANE_B_V2.md)) |
| `cascade round`, `queue`, `duel`, `reveal-status`, `fetch` | Clock, roster, verdicts, reveal checks and public artifacts |

Lane C (like the retired A and B expert legs) rents training on your own
provider key (Lium, Shadeform, Vast.ai or Runpod; Lium is the default),
supplied through the environment. See
[provider keys](docs/MINER.md#compute-provider-keys). Lane D and Model design
need no key.
The JSON envelope and exit codes are in [AGENTS.md](AGENTS.md#output-contract).

## Development

Use uv >=0.13.4 and a patched OS CA store; the locks require certifi
>=2026.10.19 ([TLS setup](docs/OPERATOR.md#tls-trust-and-the-october-2026-emudhra-incident)).

```bash
uv sync --frozen --all-extras
uv run --frozen python scripts/check_tls_trust.py
uv run pytest tests -q
uv run ruff check cascade benchmarks/cascade_benchmark scripts
uv run python scripts/check_docs.py
git diff --check
```

`scripts/check_docs.py` checks CLI examples, links, the configuration
reference and the reward tables against the code. It does not prove that a
deployment is live. Operator services (`cascade-trainer`, `cascade-validator`,
`cascade-satellite`, `cascade-audit` and others) are covered in the
[validator guide](docs/VALIDATOR.md); the
code layout is in [ARCHITECTURE.md](docs/ARCHITECTURE.md).

## License

MIT
