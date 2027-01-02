# Lane D miner guide: open weights

Lane D's competition brief. The mechanics (file format, every refusal and
skip code, the intake protocol) are in [LANE_D.md](LANE_D.md). `cascade
rules d` prints the checked-in `chain.toml`; signed overlays override it on
mainnet, so read live values from `cascade status --json` and the signed
reports (`params`).

```bash
cascade rules d            # headline lane D rules
cascade rules d --all      # every [lane_d] key
cascade status --json      # whether lane D is armed now, and the live overlay values
```

## Intent

Lane D wants **the best forecasting model you can train, by any recipe**.
Lanes A–C fix the recipe and compete on data or a narrow fine-tune. Lane D
does not. You train a `cascade_pyramid` checkpoint anywhere, on your own
hardware and data, and submit only the weights. The winner is published
under MIT so everyone can build on it.

40% of the score is a live pool of recent real-world series. Every one of
those windows is data nobody had when you submitted, so memorising public
data cannot win.

**Launch.** Lane D is live on mainnet, armed from block 9590400 by the signed
overlays (the launch was block 9586800, about 2026-11-25). It launched on live windows
only. **The public half is now on**: `public_weight` is 0.8 (signed
overlay seq 18, from block 9777600; it was 0.6 from seq 11 and 0.5 from seq 7),
so the score is 20% live and 80% public. `params.public_weight` in every signed report shows
the value in force.

**Try it first.** An [example round](#example-round) with real evaluation
windows and the king's score on each one is public. Score your checkpoint
on it before you submit.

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

## What you submit

- **A directory of exactly four files:** `config.json`, `weights.safetensors`,
  `model.py` and `forecast_wrapper.py`. The two code files must be
  byte-identical to the repo's `cascade/trainer/pyramid_model.py` and
  `pyramid_wrapper.py`. You change weights, not code.
- **BF16 weights only.** F32 is refused (`dtype_mismatch`). A 120m entry is
  about 2.5 GB.
- **A declared context:** 4096, 8192, 16384, 32768, 65536 or 131072
  (`contexts`). Use the same value in `test`, `submit` and `ready` (the
  examples below use 16384; `--context 32768` works the same way).
- **An MIT licence attestation.** MIT is the only licence accepted. You
  attest that the weights and training data may be published under it and
  that you used no restricted-licence teacher outputs (Timestral outputs,
  for example, fall under MarketCast's licence).
- **A dedicated hotkey.** A lane D commitment replaces that hotkey's lane A
  pointer.

You need no compute key. You train where you like; the validators' eval host
judges.

Score your checkpoint offline first, with the validators' own lane D code
(the window draw, `score_window`, `judge_cohort` and the crown bar). Pass
the king's checkpoint as `--king`; before the first crown that is the house
(the lane A king). It prints per-window and aggregate CRPS/MASE, the LCB
against the bar and whether it would clear. The tool defaults to live-only
(`--public-weight 0`). The live deployment scores at 0.8 (seq 18), so pass
`--public-weight 0.8 --public-pool-dir DIR` to match it, and `--tenure N` sets the bar for a king of that
tenure. Without the house weights, use the [example round](#example-round)
below: it needs no `--king`.

```bash
cascade lane-d test ./my-trained-ckpt --king ./king --king-context 16384 --context 16384 \
    --pool-dir ./pool_d --device cuda          # a pool_d/1 snapshot
cascade lane-d test ./my-trained-ckpt --king ./king --context 4096 \
    --series ./my-series.npz --windows-per-series 20   # your own series
```

The result is directional. Your local windows are not the private live
pool, and the bench gate, caps and queue run only live.

**Where `--king` and `--pool-dir` come from.** After a lane D crown, download
the king from the Hippius Hub (no account or credential needed):

```bash
cascade lane-d pull-king --out ./king                  # the current king
cascade lane-d pull-king --digest D --out ./king-old   # a prior king
```

It reads the signed index `champions/lane_d/index.json` from the public
manifest store (<https://s3.hippius.com/cascade-manifests/champions/lane_d/index.json>,
`--index-url` to override) and checks its signature against the main
validator hotkey pinned in `chain.toml` (`[manifest] validator_hotkey`). It
then pulls the king's Hippius Hub repo `cascade/laned-king-c<context>-<hotkey8>`
(`hotkey8`: the first 8 characters of the hotkey, lowercased; the Hub refuses
uppercase repo names) anonymously from <https://hub.hippius.com> through
`huggingface_hub` (the Hub's model API; the endpoint is set per call, so your
own `HF_ENDPOINT` / `HF_TOKEN` are neither read nor changed;
`HIPPIUS_HF_ENDPOINT` overrides the endpoint). The first king is
<https://hub.hippius.com/cascade/laned-king-c4096-5hpkleju>. It checks `manifest.json` against the signed digest and every
file against its sha256. Nothing is written unless every check passes.
`--out` then holds `config.json`, `weights.safetensors`, `model.py`,
`forecast_wrapper.py`, `manifest.json`, `PROVENANCE.json` and `MODEL_CARD.md`,
and the command prints the `cascade lane-d test ... --king DIR --king-context N`
line to run next. Use the king's own context as `--king-context`. It is
read-only and needs no GPU or torch.

Before the first lane D crown, `pull-king` reports `no_king`. The bar is then
the house, a BF16 cast of the frozen lane A king (uid 164), which the
operator builds and does not publish. Use the [example round](#example-round)
instead: it stores the house's score on every window. Spent `pool_d`
snapshots are public (see [Past evaluations](#past-evaluations)): every window
of a snapshot no entry can still be judged on, with the house's forecasts and
scores. Preview on those (`windows.npz`) or on your own data with
`--series S.npz`.

### Example round

Real lane D evaluation windows, each with the score of the current king (the
house, the best lane A checkpoint), and a script that judges your checkpoint
against it by the settlement rule (both halves, the crown bar).

One command downloads it (about 860 MB, every file checked against a sha256
pinned in the CLI) and scores your checkpoint:

```bash
cascade lane-d example-round --out ./example-round                       # download only
cascade lane-d example-round --out ./example-round \
    --candidate ./my-trained-ckpt --context 4096 --device cuda     # download, then score
```

Files already in `--out` with the right sha256 are kept, so the second
command downloads nothing. `--max-windows 200` is a quick smoke run;
`--json` gives your score and the house's for every window.

What is in it
(<https://s3.hippius.com/cascade-manifests/lane-d/example-round/9615600/README.md>):

| File | What |
|---|---|
| [`live_windows.npz`](https://s3.hippius.com/cascade-manifests/lane-d/example-round/9615600/live_windows.npz) | 4,064 windows of a retired live pool (697 sources, one per series) drawn with the settlement's live draw in the horizon mix (1,499 short, 1,297 medium, 1,268 long), with the house's CRPS and MASE per window |
| [`public_windows.npz`](https://s3.hippius.com/cascade-manifests/lane-d/example-round/9615600/public_windows.npz) | 5,000 public-benchmark windows cut by the size rule from settlement 9,617,400's draw (4,327 GiftEvalPretrain, 673 RMISC; horizons 32 to 928, up to 32 channels), with the house's CRPS and MASE per window (about 820 MB) |
| [`score_round.py`](https://s3.hippius.com/cascade-manifests/lane-d/example-round/9615600/score_round.py) | Scores your checkpoint on both files and prints the verdict |
| [`manifest.json`](https://s3.hippius.com/cascade-manifests/lane-d/example-round/9615600/manifest.json) | sha256 of each file, the parameters and the bar |

Without the CLI (an older checkout), fetch the files and run the script that
ships with the round:

```bash
mkdir example-round && cd example-round
for f in live_windows.npz public_windows.npz manifest.json score_round.py; do
  curl -fLO https://s3.hippius.com/cascade-manifests/lane-d/example-round/9615600/$f
done
cd /path/to/cascade        # this repo, miner environment installed
python /path/to/example-round/score_round.py \
    --round /path/to/example-round --candidate ./my-trained-ckpt --context 4096
```

Either way it prints your gain over the house on each half, the combined
lower bound, the bar, and whether you would clear. You do not need the house weights: the
round stores the house's score for every window. It is an unsigned example,
not a settlement. The live pool validators judge on is newer and private,
and a settlement judges only the live windows that are unseen for your entry
(this retired pool has no entry to be unseen for, so its 4,064 windows are not
cut by those clocks), so treat the result as directional. The files were
replaced on 2026-11-30 (the folder keeps its old name); an older checkout's
CLI refuses the new manifest, so update the repo or use the script.

**Scoring environments.** Validators score lane D only on an environment
listed as `qualified` in `deploy/laned/scoring_envs.toml` and past its
`from_block` (GPU model, torch build, driver range). Check it before you rely
on a GPU or context; declarable contexts are `[lane_d] contexts` in
`chain.toml`, each armed per settlement.

```bash
cascade lane-d export ./my-trained-ckpt --out ./entry
cascade lane-d verify ./entry
cascade lane-d submit https://submissions.cascadesub.net ./entry --context 16384 \
    --wallet-name my-miner --wallet-hotkey laned1
cascade lane-d ready https://submissions.cascadesub.net --digest <digest> --context 16384 \
    --licence MIT --attest --wallet-name my-miner --wallet-hotkey laned1
cascade lane-d status https://submissions.cascadesub.net --hotkey <ss58>
```

`submit` uploads to the private vault and commits nothing. `ready` commits
on chain with an immediate reveal. Run it within `ready_ttl_blocks` (7200
blocks, about 24 h) of `submit`, or the entry expires (`ready_expired`).

**Your upload is encrypted (since 2026-12-26).** `submit` encrypts every
file to the validator's entry key before it leaves your machine (X25519 +
AES-256-GCM; `cascade entry-key` prints the key and its id). Only the
validator can decrypt it, so neither the vault's S3 key nor the storage
provider can read your weights. You have nothing to do except update the CLI
(`git pull`, then `pip install -e '.[hippius,chain]'`). The digest and the
commitment are over your plaintext files, as before. An older CLI is refused
with `encryption_required`. The encrypted copies are staged next to your
entry directory during the upload, so leave room for one more copy of it on
that disk. Details: [LANE_D.md](LANE_D.md#uploads-are-encrypted-to-the-validator-owner-2026-12-26).

## How it is scored

- **Metric.** The geometric mean of the CRPS and MASE ratios against the
  king. Each window has its own horizon: one of GIFT-Eval's short, medium
  and long terms for its frequency (1x, 10x and 15x GIFT's base horizon,
  rounded up to 32-point patches, at most 2048 points; hourly 64 / 480 /
  736, daily 32 / 320 / 480; the table is in `docs/LANE_D.md`). Your model
  predicts the whole horizon in one pass after its declared context, so a
  model that only forecasts well 64 steps ahead loses on the long cells.
  Every judged window counts equally (no balancing by frequency or band).
  Each window's ratio is clamped to [0.5, 2] and log-averaged. A paired cluster bootstrap over sources gives a
  one-sided lower confidence bound (LCB) at `alpha` = 0.05.
- **Live windows.** Each settlement judges up to 5000 windows of the private
  live pool in the short / medium / long horizon mix, fewer while the pool
  holds fewer (about 1,400 per settlement on 2026-11-30, growing as data
  arrives). Every one is **unseen**: nobody, the operator included, had its
  targets when you submitted. `embargo_hours` is 0 (signed overlay seq 13,
  from block 9676800), so every live window is *fresh*: all its target data
  arrived after your entry. The embargo was 24 h at launch and 48 h from
  seq 9 (block 9619200) until seq 13.
  A multichannel live panel (aligned channels of one series: same feed,
  frequency and target time) is one `(C, L)` window: the model forecasts its channels jointly and the
  window scores the mean over channels (`[lane_d] live_multichannel`, on
  since 2026-12-12). Channels that do not align stay separate windows.
- **Public windows (on, weight 0.8 from block 9777600, seq 18).** Each settlement also judges 5000
  windows drawn from `Salesforce/GiftEvalPretrain` and `nju-zhangsq/RMISC`,
  split between them by their number of series (about 4664 / 336; a source
  that falls short is filled from the other). Missing target points are
  masked; a history of 32 clean points or more is used at its own length.
  The score is
  `L = (1 − public_weight) · L_live + public_weight · L_public` with
  `public_weight` = 0.8, and you must gain on each half separately.
- **Volume.** `max_windows_per_settlement` (5000) windows on each half, so
  about 10,000 per settlement. A verdict needs `min_windows` (300) from `min_clusters` (20)
  sources, no source above `max_source_share` (10% live since seq 13; 25%
  shipped).
- **Timing.** Judging starts at least 24 h after your entry is ready
  (`eval_delay_hours`, 24 h since seq 13; it was 6 h). Settlements are about 3 h apart. Slow series (daily,
  weekly) add windows only as new data arrives.
- **Context.** You are scored at your declared context if it is armed,
  otherwise at the highest armed context below it. If none is armed below
  it, the entry waits (`context_below_armed`). You are never run above your
  declaration. A context arms when enough long series exist and the eval host
  passes its time and memory check. "Enough long series" is counted on the
  private pool itself: at least 300 series from at least 20 sources whose
  every window has that many history points.
- **History per window.** The private pool stores up to 131072 history
  points per series (16384 in snapshots built before the 2026-11-29 builder
  release). You receive the newest points of each window up to the context
  you are scored at, never padded: a window with 20,000 stored points gives
  a 32768 entry 20,000. A window that older pinned snapshots also hold
  keeps its 16384-point copy until those snapshots retire.
- **Missing values are masked (owner 2026-12-01).** A NaN or inf in a
  window's history is never a refusal and is never cut away. The scorer
  fills it with 0.0 and passes it to your model as unobserved, in the same
  point mask the model already takes for the forecast horizon. The scaler
  then counts observed points only, and a patch that is more than half
  missing is unobserved as a whole (the GluonTS observed-mask rule of the
  public bench). A public window keeps its whole history before the cut,
  gaps included. Before this, it was cut to the points after its last gap.
  Which windows are judged did not change, and neither did the MASE scale,
  which still uses that finite suffix. The public bench suites (the gate's
  rotating suites and the king's full bench) run every entry with the
  release's own `forecast_wrapper.py` / `model.py` under the
  `observed_mask/3` method. That method masks left padding and missing
  values the same way, so the wrapper's own refusal of a non-finite history
  is never reached. `cascade lane-d test` uses the same scorer. Private pool
  histories have their gaps interpolated when the pool_d snapshot is built,
  so they reach the model finite.
- **The bar.** Your gain's LCB must clear the crown bar against the lane D
  king (KING_D). The house (the final lane A king) exists only for lane
  D's genesis (owner 2026-11-24, DEC-CA-0076).
  - **Before the first miner crown,** the house holds KING_D, so the first
    crown must beat max(house, lane A king). The house is the lane A king,
    so this is the lane A king.
  - **After the first crown,** the house is gone. It is no second bar and it
    never retakes the crown, so you only need to beat KING_D.
  - The bar is **fixed at 3% live** (signed report params
    `d_margin = d_margin_start = 0.03`, so it does not decay with tenure).
    The `chain.toml` template's 3% falling to 1% over 32 settlements is not
    what is live. The signed report records the bar used (`crown_bar`,
    `params.d_margin`).
  - The crown is decided at the first verdict. There is no confirmation
    duel.
- **The gate.** An entry that clears the bar must also pass a public
  benchmark no-regression check before it is crowned. Each settlement draws
  one suite from GIFT-Eval, BOOM, TIME and FEV (minus the era's sentinel,
  when one is armed) by the boundary block hash. Your entry, KING_D and the
  house run paired on one bench host. On the drawn suite the lower bound of
  your CRPS gain and of your MASE gain must each be at least −1%
  (`tau_public`), against both KING_D and the house, or the entry is
  `gate_regression`. Multivariate suites are scored jointly, as panels. A
  sweep that faults on your checkpoint alone is `checkpoint_fault`. A bench
  outage or a sweep past its time limit (`[eval] bench_hold_max_hours`, 9 h)
  holds the verdict (`bench_hold`); after `max_bench_holds` (4) holds the
  entry goes back to the queue unjudged, never charged.
- **Crown order: held first.** A held entry was scored on an earlier
  settlement's windows, so a settlement with a held entry only re-gates it:
  no new entry is duelled there. New entries wait in `pending`
  (`pending_floor`), unjudged and never charged, and are duelled at the next
  settlement against whoever is king then (the held entry if it passed).
- **Same submission period, one cohort (from 2026-12-04, #1067).** Entries
  revealed in the same settlement period (reveal block in the same 3 h
  window between two boundaries) are judged together: one cohort, on the
  windows they all share, with one max-T bootstrap, so the LCB is corrected
  for the number of challengers (family-wise, alpha 0.05). The shared set is
  the windows unseen from the latest member's reveal time T (and the king's,
  if the king is newer), so no window predates any member's reveal. If that
  shared set does not meet the floors yet, the whole group waits together
  (`pending_floor`) and is judged at a later settlement once it does.
  Entries from different periods are judged in cohorts of their own, on the
  windows unseen from their own reveal, in reveal order, sharing the
  settlement's `max_windows_per_settlement` budget, which counts each window
  once: a window an earlier cohort was already judged on this settlement
  costs a later cohort nothing. If the new windows a later cohort's draw
  needs do not fit what is left, its draw shrinks to fit; below
  `min_windows` it waits (`pending_floor`) for the next settlement. Only the
  cut-off decides
  which windows you can be judged on: entries may share windows, and a
  window you were judged on in an earlier duel (against any king) stays
  eligible. If several members of a cohort clear the bar, the highest LCB
  is crowned (ties: earliest reveal).

## How you are paid

Lane D pays a **court**: the king and up to two prior kings, split
**80% / 15% / 5%** (`court_weights`). Prior kings are paid with no time
limit. Empty seats renormalise over the miner kings that exist. A
deregistered king's seat burns to `burn_uid` (unchanged): its uid no longer
resolves, so it is never paid to whoever holds that uid now.
Between a settlement boundary and the publication of that settlement's lane D
report, the court of the most recent published settlement keeps being paid (at
most `court_carry_max_settlements`, default 2, settlements back; older or none
published: lane D's share burns), so a court stops being paid only when someone
beats it.

**Genesis (DEC-CA-0076).** Until a miner is first crowned, lane D pays nobody
and burns nothing. Its share stays with lane A, its `takes_from` lane, so the
weights are exactly what they would be with lane D's share at 0.

**Worked example at the owner-proposed split A0 / B35 / C15 / D50.** This is
the owner's proposal (plan rev6.24), set by the mainnet launch overlay at
block 9586800. Check `cascade status --json` for the live value.

| Court | King | Prior king 1 | Prior king 2 |
|---|---:|---:|---:|
| Full court (80/15/5 of D's 50%) | 40% of emissions | 7.5% | 2.5% |
| King + one prior (renormalised over 0.95) | 42.1% | 7.9% | — |
| King only | 50% | — | — |
| Genesis (no miner crowned yet) | lane D's 50% stays with lane A | — | — |

These are shares of the validators' weight vector, not TAO or dollars.

## Strategies worth trying

- **Train for real forecasting.** Every live window is data
  nobody has seen, you must gain on the live half and the public half
  separately, and the gate checks a public suite every settlement. A model
  fitted to public benchmarks looks good locally and then loses.
- **Use long context.** You may declare up to 131072. A model that uses
  32k–128k of history well can beat a 4k king on long-seasonality series.
  Declare only what the model supports: an over-declared entry gains nothing
  and may wait `context_below_armed`. Until a long context arms, a 32768
  entry is scored at 16384 like everyone else; each signed report lists
  what is armed (`armed_contexts`). `cascade lane-d test` assumes every
  context is armed unless you pass `--armed-contexts 4096,8192,16384`.
- **Train on multivariate data.** Panels are scored as panels. Related
  channels (covariates, sensor groups, sales hierarchies) are where a model
  can beat a univariate king.
- **Fine-tune the king.** Kings are public under MIT on the Hippius Hub. `python -P -m
  cascade.miner.lane_d_finetune` (`--base`, `--data`, `--out`, `--steps`,
  `--lr`, `--context-length`, `--dry-run`) is a starting point.
- **Distil only from teachers you may republish.** Restricted-licence
  outputs breach the MIT attestation and lead to a takedown.
- **Clear the bar with room.** The live bar is a flat 3% whatever the
  king's tenure (read `crown_bar` / `params.d_margin` in the signed report).

## Costs

Training is yours, on any hardware. These measured rates are for the same
`cascade_pyramid` family on lane B legs (operator measurements, 2026-11-24;
WB19 evidence for 8×RTX4090). Use them for planning, not as a quote:

| GPU pod | Steps/s | Tokens/s | Approx. cost per billion tokens (spot) |
|---|---:|---:|---:|
| 8×H100 | 0.404 | ≈ 847k | ≈ $4.6 |
| 8×RTX4090 | 0.137 | ≈ 286k | ≈ $3.3 |
| 4×H100 | 0.212 | ≈ 444k | not measured |

Submitting and judging are free. A losing entry earns nothing and is
deleted after `loser_ttl_eras` (4).

## What gets you refused or skipped

- **Format:** an extra file (`file_not_allowed`), non-BF16 weights
  (`dtype_mismatch`), changed code (`code_mismatch`) or a changed config
  (`config_mismatch`, `config_key_not_allowed`).
- **Licence:** anything but `--licence MIT` (`licence_not_open`), or no
  `--attest` (`licence_attestation_missing`).
- **Context:** a value not in `contexts` (`bad_context` at the intake,
  `context_not_armed` locally).
- **Duplicates:** the same weights as another entry (`duplicate_weights`).
- **Caps:** `max_open_per_coldkey` (2) open entries (`coldkey_cap_open`; an
  entry the validator has judged final, lost or crowned, closes at the intake
  and no longer counts, so the same hotkey can submit again),
  `max_judged_per_coldkey_per_settlement` (1 live; 2 shipped) judged per settlement, and
  `max_entries_per_settlement` (8) overall. An entry pending longer than
  `max_reveal_delay_days` (14) closes.
- **Timing:** committing after `ready_ttl_blocks` (`ready_expired`).

Full lists: [LANE_D.md](LANE_D.md#lane-d-faq).

## Past evaluations

**What "spent" means.** A snapshot is published only when no value in it can
reach a window still eligible to be judged: every target point was first
seen, and every history point recorded, at least `embargo_hours` (48 h) plus
6 h before the earliest reveal time of any entry still to be judged (open
entries included). A snapshot is typically public 2 to 3 days after it was
built. Windows whose target lies in the future (publish-ahead feeds) are left
out.

**A settlement's judged windows** are published the same way, as soon as they
can never be judged again (`lane-d/evals/`). A judged window is NOT retired at
its settlement: the draw re-runs every settlement, and the same window stays
eligible for any entry still open and, as an embargo window, for entries
revealed up to `embargo_hours` (48 h) after its target was first seen. It is
retired once every target point was first seen (and lies) at least 48 h + 6 h
before the earliest reveal of any entry still to be judged: at most about
54 h after the settlement, later only while an older entry is still open.

Lane D publishes one signed report per settlement boundary in the public
`cascade-manifests` bucket (`https://s3.hippius.com/cascade-manifests/<key>`,
no keys needed):

| What | Key | Notes |
|---|---|---|
| Latest receipt | `lane-d/receipts/latest.json` | Its `boundary` is the newest settlement. `status: "absent"` with a `reason` (for example `infra_deferred`) means that boundary published no report |
| One boundary's receipt | `lane-d/receipts/lane_d_receipt_<boundary>.json` | Binds the report by `report_sha256` and chains the state hashes |
| One boundary's report | `lane-d/reports/lane_d_report_<boundary>.json` | Signed by the validator (`signer`, `signature`) |
| Spent pools index | [`lane-d/spent/index.json`](https://s3.hippius.com/cascade-manifests/lane-d/spent/index.json) | Every published spent `pool_d` snapshot (`pools[]`: `as_of_ts`, `windows`, `windows_sha256`, `manifest_url`, `windows_url`, `readme_url`). Updated hourly; append-only |
| One spent pool | `lane-d/spent/pool-preview-<as_of_ts>/` | `windows.npz` (history as the judge used it, up to 131072 points; target, both clocks, the house's 9 quantiles, CRPS and MASE per window), `manifest.json` (sha256s, counts, the spent rule's `cut_ts`), `README.md` (load snippet). Every window of the snapshot, not a settlement's draw; consecutive pools overlap, dedupe by `window_id` |
| Settlement eval sets index | [`lane-d/evals/index.json`](https://s3.hippius.com/cascade-manifests/lane-d/evals/index.json) | Every published settlement eval set (`items[]`: `boundary`, `windows`, `windows_sha256`, `cut_ts`, `report_url`, `manifest_url`, `windows_url`, `readme_url`) and the settlements still `waiting` to retire. Updated hourly |
| One settlement's eval set | `lane-d/evals/<boundary>/` | `windows.npz`: exactly the windows that settlement judged, each with its history (the points the judge used: up to 131072, or up to 16384 for a window from a snapshot built before 2026-11-29) and target as the settlement cut them (any band `h`), both clocks, `band`, `embargo_window`; `manifest.json` (sha256s, the report it came from, the retirement `cut_ts`), `README.md` (load snippet). Per-window scores per model are the report's `rows` (under the disguise duel rule the PUBLIC rows of a report are encoded Timestral units, `crps = mase = exp(y)`; the real CRPS / MASE are in `extensions.disguise.real`, docs/LANE_D.md "The duel rule") |
| Live lane D board | `status/lane_d.json` | King, prior kings, queue, latest board and verdicts |

A boundary is a block number that is a multiple of 900 (`epoch_blocks`,
about 3 h). Read `boundary` from `lane-d/receipts/latest.json` and step back
by 900 for earlier ones. Not every boundary has a report: deferred ones have
none.

**Am I competitive?** In the report, `crown_bar.margin` is the bar in force
(fixed at 3% live; `params.d_margin`). `king_before` / `king_after` name
the king (`house: true` = the lane A house model). Each `verdicts` row is one
judged entry: `outcome` (`lost`, `cleared`, `crowned`), its `lcb` against
the king, the `fresh` and `embargo` sub-scores, and `cells` (your point
gain per `live|<frequency class>|<band>` and `public|...` cell; each window
in `windows` names its `band` and `h`). `entries` and `skipped`
give each entry's status and reason code (the codes are in `reason_enum` of
`status/lane_d.json`), and `windows` and `cohorts` show what was drawn.

**No miner entry has been judged yet** (checked 2026-11-29): the house still
holds the crown and every published report has empty `entries` and
`verdicts`, so the settlement eval sets index is empty. Until it fills, use
the [example round](#example-round). Examples:

- Report, boundary 9,593,100 (2026-11-26 19:27 UTC):
  <https://s3.hippius.com/cascade-manifests/lane-d/reports/lane_d_report_9593100.json>
- Its receipt:
  <https://s3.hippius.com/cascade-manifests/lane-d/receipts/lane_d_receipt_9593100.json>
- A deferred boundary, 9,595,800 (2026-11-27):
  <https://s3.hippius.com/cascade-manifests/lane-d/receipts/lane_d_receipt_9595800.json>
- Latest: <https://s3.hippius.com/cascade-manifests/lane-d/receipts/latest.json>

## FAQ

**Do I need a GPU key?** No. Lane D never rents on your key.

**Can I submit a different architecture?** No. Lane D is the
`cascade_pyramid` code with your weights.

**Is the public half scored?** Yes, at weight 0.8 (off at launch, 0.5
from seq 7, 0.6 from seq 11, 0.8 from seq 18 at block 9777600).
You need a positive gain on the live half and on the public half, and the
combined lower bound at or above the bar.

**Can I test against the king before I submit?** Yes: the
[example round](#example-round).

**Why was my entry not judged this settlement?** Read the skip reason in
`cascade lane-d status`. Common ones: `pending_floor` (not enough unseen
windows yet), `context_below_armed`, `coldkey_cap_settlement`, `bench_hold`.

**What bar will I face?** Fixed at 3% live (signed report params
`d_margin = d_margin_start = 0.03`); the template's decay to 1% is not live.
The signed report records the bar each verdict used.

**Several challengers submitted in the same 3 h period?** They are one
cohort on their shared windows, with an LCB corrected for all of them, and
they wait together until the shared set meets the floors.

**Does winning lane A help in lane D?** The lane A king is the house. It is
the bar for the first crown only, and never a paid seat.

**Where are kings published?** The Hippius Hub only, indexed in the signed
`champions/lane_d/index.json`.
