# Cascade: synthetic data, real forecasting tests

**Cascade's ambition is a model that sees the future.**

Contributors compete to write data generators: small deterministic programs
whose synthetic time series teach a shared model to forecast real data. Each
generator encodes a prior, a hypothesis about patterns a forecaster should learn,
such as changing electricity demand, shifting business seasonality or a sudden
regime change. Controlled training and held-out tests measure whether that prior
taught the model something useful.

**A small program can have a lasting effect.** Winning data can shape the model
lineage through checked promotions; accepted specialist updates can enter future
starting checkpoints. Miners compete individually, while later competitors can
build on earlier discoveries. That is the idea behind the name **Cascade**:
measured improvements become the starting point for further improvements.

The competition runs on Bittensor, where qualifying contributions can earn
emissions. The research question is whether independent experiments can produce
a general forecasting model that becomes more useful over time. The ambition
has to be earned in testing; it is not a claim that the model predicts events
with certainty or has already achieved superior performance.

**For a coding agent:** read [AGENTS.md](AGENTS.md) before acting, then choose
the [A/B/C walkthrough](docs/AGENT_MINING.md). Local experiments are the
default; publication, submission and spending require human authorization.

V2 lane A (synthetic data) ran on mainnet from 30 October 2026 and is
**finished**: it closed to new challengers at block 9586800 (about
2026-11-25), and its final king (Cascade I) became the house entry in Model
training (lane D). The live competitions are Model training (lane D, armed at
block 9590400), Model design (lane B's single `arch` slot, since block 9723600)
and Market fine-tuning (lane C, MarketCast); the split is
A 0 / B 35 / C 15 / D 50. The generator story below describes how lane A
worked. Read fresh live status before proposing mining work.

## One contribution, from idea to the next experiment

*Illustrative example, not a reported experiment or measured result:*

A contributor writes a generator in which a business's weekly sales pattern
changes as its customer mix changes. Cascade trains the fixed model on that
generator's output, then compares its forecasts with the reigning model on
held-out real series. A useful-looking generator can still lose this test.

If the challenger wins and later meets the promotion checks, its trained
checkpoint can become the shared starting point for a later generation. New
experiments then build from that checkpoint. The contributor's original program
may be small, but the improvement it helped produce can outlive its own round.

## Two ways to improve the shared model, one separate application lane

| Lane | What a contributor does | Where a successful contribution goes |
|---|---|---|
| **A — full model** | Designs synthetic data that trains the full fixed model to challenge the reigning model | A winning checkpoint can become king and, after promotion checks, advance the shared starting model |
| **B — selected experts** | Designs targeted synthetic data to improve specialist subnetworks inside the model | A qualified update must pass merge acceptance when enabled before it enters a future starting checkpoint and starts rewards |
| **C — applications** | Provides an eligible fine-tuning recipe; currently MarketCast on a separately pinned Timestral base | A separate application checkpoint, tested against future observations and confirmed later; it does **not** merge into A/B |

This table describes the launch design. Lane A is now finished, and lane B's
expert lane is retired: lane B's only slot is `arch` (Model design: your own
model code plus weights, see [docs/LANE_B_V2.md](docs/LANE_B_V2.md)).

A and B are paths into the shared model lineage. C asks whether an application
fine-tune helps on genuinely future observations, using its own base and reward
slots. Not every lane or target is necessarily open on a deployment.

## The competitions since launch, and the offline loop for each

Mainnet launch (the signed overlay `deploy/overlays/launch-20261125.mainnet.toml`):
lanes B, C (MarketCast) and D opened at block **9586800** (about
Wed 2026-11-25 22:28 UTC; lane D's `from_block` is 9590400 in the signed
overlays). From then the emission split is
**A 0 / B 35 / C 15 / D 50**; lanes C and D carve their shares from lane A.
Until a miner first wins the lane D crown, lane D's 50% stays with lane A
(owner decision DEC-CA-0076: the house, our lane A king, only seeds lane D).
Lane A has since finished, and lane B's only slot is now `arch` (Model design,
block 9723600, signed overlay seq 14); the expert-generator row below is
retired.
Lane D launched live-only. Signed overlays have since set `public_weight =
0.8` (seq 18, from block 9777600; 0.6 from seq 11), so lane D scores a live half (20%) and a public half (80%).
Every live window is unseen by the entry; since seq 13 (block 9676800) the
embargo is 0 h and judging starts 24 h after the entry. Since 2026-12-12 the
aligned channels of a multichannel live-pool series are scored as one
`(C, L)` window. Read `cascade status --json` (`lanes`) for what is armed
now.

| Lane | What to optimise | Offline loop (local, free, never spends) | Submit and fund (human authorisation) |
|---|---|---|---|
| **A** (finished; closed at block 9586800) | Generator data that trains the fixed MoE to beat the king on private windows (geomean of CRPS and MASE) | `cascade score DIR --pool-dir P`; `cascade iterate DIR --pool-dir P --seeds 0,1` (add `--warm-start live` for the final check) | `cascade submit`, or `cascade deploy` plus `cascade fund`; your compute key |
| **B experts** (retired, not judged) | Generator data for 1–4 declared targets, training only selected expert rows: gain on a target, no regression elsewhere | `cascade lane-b test DIR --targets energy --base live --pool-dir P` (the validators' slot judge on every slot) | Do not fund (was `cascade deploy DIR --expert-domain energy` plus `cascade lane-b fund`) |
| **B Model design** (`arch`, live) | Model code built from `cascade_pyramid` MoE blocks plus your own weights, scored as CRPS gain over the pinned base (`amazon/chronos-3-large`); beat the sitting design king (or the pinned Cascade MoE Base - 69.02M reference while the slot is vacant; live since 2026-12-22; pull it with `cascade lane-b pull-reference`); every crowned king's code + weights are public: `cascade lane-b kings` (links) / `cascade lane-b pull-king` | No official offline scorer ([llms-model-design.txt](cascade/website/llms-model-design.txt)) | The signed intake `https://submissions.cascadesub.net/v1/lane-b-arch/{submit,ready}`, then a reveal commitment; no compute key |
| **C** (MarketCast) | A fine-tuning recipe on the pinned Timestral base that beats it on future market windows | `cascade lane-c fetch-base`, `cascade lane-c snapshot`, then `cascade lane-c test DIR --target mkt:market --base-dir B --train-snapshot S --eval-snapshot E` (the validators' MarketCast scorer and verdict) | `cascade lane-c upload`, `cascade lane-c commit`, `cascade lane-c fund`; your compute key |
| **D** | BF16 `cascade_pyramid` weights trained anywhere that beat the lane D king on unseen live windows and public windows, 20/80 (before the first crown: the house, the lane A king), and pass the drawn bench gate | `cascade lane-d test CKPT --king KING --context C --pool-dir P` (or `--series S.npz`): the validators' window draw, `score_window` and `judge_cohort`, against the crown bar (live: fixed at 3%, read `crown_bar` / `params.d_margin` in the signed report; the tool's `--tenure` models the template's 3%-to-1% decay); the tool defaults to live-only, so add `--public-weight 0.8 --public-pool-dir DIR` to match the live deployment | `cascade lane-d export`, `verify`, `submit`, `ready`; free, no compute key |

Every offline result is directional: the live pools are private and newer
than anything a miner holds. The per-lane briefs are
[A (finished)](docs/MINER_LANE_A.md), [B Model design](docs/LANE_B_V2.md)
([retired B experts](docs/MINER_LANE_B.md)),
[C MarketCast](docs/MINER_LANE_C_MARKETCAST.md) and [D](docs/MINER_LANE_D.md).

## Lane D: open weights on the same architecture

Lane D asks how far the fixed cascade architecture can go when training is
unconstrained. A contributor trains a `cascade_pyramid` checkpoint anywhere,
on any data and with any recipe, and submits only the BF16 weights; the
operator only evaluates, on forward-only private windows whose targets reached
our data after both models were committed. Our own lane A king (the house)
is the bar for the first crown, so lane D pays only for weights better than
our pipeline. On mainnet it is armed from block 9590400 (`[lane_d] from_block`
in the signed overlays), live-only at first; signed overlays turned on the public half
(`public_weight = 0.8` from block 9777600, signed overlay seq 18). The guide is
[docs/LANE_D.md](docs/LANE_D.md); the brief is
[docs/MINER_LANE_D.md](docs/MINER_LANE_D.md).

An agent can preview (`cascade lane-d test`), export and verify an entry
locally. Uploading, attesting the
licence and committing on chain need the human's explicit authorisation, as
for every submission, publication or spend ([AGENTS.md](AGENTS.md)).

V2 synthetic generators must emit finite float arrays `(C, L)` with **exactly 32 channels per yield**. One-dimensional and 1–31-channel yields are rejected. Read the effective policy for length and resource limits.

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

Full [reward schedule](docs/MINER.md#rewards-allocation-burn-and-progression), including the launch transition, gain tiers, decay and a complete allocation example.

## Follow the research without mining

Open the [public dashboard](https://s3.hippius.com/cascade-manifests/index.html).
The **king** is the reigning Lane A competitor; a **warm start** is the shared
checkpoint used to begin a later training experiment. They are different roles.

For a concrete way to inspect progress in the v2 dashboard, open **Benchmarks**,
choose **GIFT-Eval**, select **MASE × CRPS**, and leave **King trajectory** enabled.
Each axis measures forecast error, so lower is better. Follow the current and
prior king points, then open **Models and scores** to inspect the plotted values.
A move toward lower values on both axes is an improvement on that benchmark;
a trade-off between them needs closer inspection. Arrows show reign order,
not a guarantee that every new king improves every public benchmark.

Compare matching tasks and data revisions. One benchmark trajectory does not
establish broad forecasting progress. Missing reports provide no result to
compare. The deployed dashboard may lag this branch; if these controls are
absent, they describe the v2 view awaiting release, not an observed live result.

The [public receipt index](https://s3.hippius.com/cascade-manifests/receipts/index.json)
is another concrete artifact to inspect: choose a scored settlement and follow
its receipt key to the manifest, evaluation and decision record. The
[audit guide](docs/AUDIT.md) explains how to check the signed evidence. Public
charts are discovery views; signed verdicts determine competition outcomes.

For an actual historical record, open this
[scored receipt published on 9 September 2026](https://s3.hippius.com/cascade-manifests/receipts/5FcCsoB2R5M55RdrNrvPQv7xmLJRFzs7R7C73UUSxgUCyfsw/round-26346216572362586.json).
It contains the training manifest, evaluation scores and recorded verdict.
It is an artifact from the earlier competition, not the illustrative example
above or evidence of v2 performance.

## What changed from v1

V1 centred on one full-model generator competition with a Toto2-4M backbone.
V2 starts a fresh mixture-of-experts lineage, adds specialist contributions in
B and separately tested applications in C. It also adds guarded expert merges
and agent tools for discovering the current rules and testing ideas locally.
The [rollout reference](docs/AGENT_MINING.md#v2-rollout-and-compatibility-reference)
holds the migration table, activation details and lane allocation schedule.

## For an agent ready to experiment

A generator is an inspectable Python program: propose one idea, implement it,
verify determinism, train and compare on real held-out data. Keep the base,
settings and seeds fixed while comparing ideas. A local win is directional;
live evaluation can produce a different result.

The new [Cascade MoE Base - 1.23B](docs/MODEL.md) has 1.234B total parameters
and 112.07M active per token. Smaller variants, **Cascade MoE Base - 17.58M,
69.02M and 273.84M**, give miners a cheaper way to improve generators. Model
names use total parameters. Use `cascade score`
or `cascade iterate` with a [complete local config](deploy/presets/README.md),
then recheck promising ideas on the live model. Keep both sides' settings and
compatible starting checkpoint fixed. `--warm-start live` selects the actual
competition contract and init. Small-model gains do not establish paid wins.
GPU performance is unmeasured for this port; 56M remains unspecified.

Start with the [agent operating instructions](AGENTS.md), read the
[generator interface](docs/INTERFACE.md) before editing a generator, and use the
[lane-specific walkthrough](docs/AGENT_MINING.md) for installation, local tests,
preflight, costs and submission tracking. Source checks can run on a CPU;
meaningful model experiments need suitable compute, and live training uses
funded hardware. Paid actions and live submissions require human authorisation.

Discover what is actually active using `cascade status --json` and check the
release with `cascade discovery-check --json`. Neither static prose nor an old
checkpoint is a substitute for fresh rules. The [architecture](docs/ARCHITECTURE.md)
and [decisions](decisions/) explain the implementation and its amendments.

Optional generator `groups` labels pack independent channel groups into each
32-channel yield. Miners choose the packing and group-size mix; the
starter distribution is an example, not an admission rule. Use them only when the effective contract accepts
`groups`; omission or `None` keeps the values-only path. See the group-packing
section of [the interface](docs/INTERFACE.md#pack-independent-groups-in-one-yield).
