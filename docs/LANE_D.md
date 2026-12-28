# Lane D: open weights on the cascade architecture

Lane D lets you train the cascade model **anywhere, on anything, with any
recipe or compute** and submit **only the weights**. The operator only
evaluates. A lane D entry wins by beating the current lane D king (KING_D)
on a private live pool and a public pool, up to 5,000 windows each. Every
live window is **unseen**: forecast targets that first reached our data after
both models were committed (or were held back by the embargo), so neither side
can have trained on them. Design record: [`docs/plans/LANE_D_PLAN.md`](plans/LANE_D_PLAN.md)
(DEC-CA-0070). The short CLI reference is
[MINER.md §15](MINER.md#15-open-weights-lane-d-the-cascade-lane-d-cli).

The `chain.toml` template ships lane D **unarmed** (`[lane_d] from_block =
0`). Networks arm it by a signed overlay at an era boundary, never by a
`chain.toml` edit. On mainnet the launch overlay
(`deploy/overlays/launch-20261125.mainnet.toml`) armed it with a 50% share
(`from_block` 9590400 in the signed overlays; the launch block was 9586800,
about 2026-11-25), live-only at first. The crown bar is **fixed at 3% live**
(signed report params `d_margin = d_margin_start = 0.03`). **Now
both halves are scored, 20% live and 80% public**: `public_weight` is 0.8
(signed overlay seq 18, from block 9777600; 0.6 from seq 11, block 9651600). Signed overlay seq 13 (block
9676800) set `embargo_hours` to 0, `eval_delay_hours` to 24 and
`min_windows` to 300 (see [How entries are judged](#how-entries-are-judged)). Check
`cascade status --json` (`lanes.d`) and the public queue before you spend
anything.

## Contents

- [What an entry is](#what-an-entry-is)
- [Context is a declared scorer setting](#context-is-a-declared-scorer-setting)
- [Export, verify, submit, ready, commit](#export-verify-submit-ready-commit)
- [Licence and takedown](#licence-and-takedown)
- [How entries are judged](#how-entries-are-judged)
- [The house, the gate, the sentinel](#the-house-the-gate-the-sentinel)
- [Pay and the court](#pay-and-the-court)
- [Lane D FAQ](#lane-d-faq)

## What an entry is

A lane D entry is a standard `cascade_pyramid` checkpoint directory holding
**exactly** these four files and nothing else
(`cascade/lane_d/intake.py` `ALLOWED_FILES`):

| File | Rule |
|---|---|
| `config.json` | The contract's model config, pinned **whole** at `ready` (`cascade/lane_d/entry_config.py`): top-level keys only from `arch`, `base_arch` (= `cascade_pyramid`), `input_transform`, `moe`, `power_ema`, `quantile_levels` (the pyramid's 21 levels), and `moe` keys exactly `CascadeMoEConfig`'s fields; anything else is `409 config_key_not_allowed` / `config_value_not_allowed` / `config_unreadable`. At ingest its `"moe"` object must equal the contract's (`config_mismatch` otherwise) |
| `model.py` | Byte-identical to the repo's `cascade/trainer/pyramid_model.py` (`code_mismatch` otherwise) |
| `forecast_wrapper.py` | Byte-identical to the repo's `cascade/trainer/pyramid_wrapper.py` |
| `weights.safetensors` | BF16 tensors only, the contract's tensor names and shapes, every value finite |

Weights are BF16 only (`[lane_d] dtypes = ["BF16"]`, D14): about 2.5 GB at
the 120m size. An F32 checkpoint (lane A's dtype) is refused with
`dtype_mismatch`. The scorer upcasts to fp32 at load, the same for every
entry. Any other file (`.pt`, `.bin`, pickles, an extra `.py`) is refused with
`file_not_allowed` before anything is downloaded. Nothing in an entry is ever
imported or executed: the safetensors header is parsed by hand and only the
finite-weights check loads tensors.

Lane D never changes `pyramid_model.py`, `pyramid_wrapper.py`,
`base_arch_digest` or any lane A contract term, and it never triggers a
worker-image repin.

## Context is a declared scorer setting

Context is not a checkpoint property. At `ready` you declare the context your
entry is judged at, one of `[lane_d] contexts`. The weights load at any
context because the positional buffers are non-persistent.

**Why `moe.context_length` stays 4096 at every declared context.** The
contract pins `"moe": {"context_length": 4096, ...}` and ingest requires the
entry's `"moe"` to equal it, so a 128k declaration still ships 4096 there.
That is intended, not a cap: the field is positional *metadata*, not a limit
the scored model enforces.

- The pyramid model never reads `context_length` (or `max_patches`): time
  attention uses xPos rotary terms computed per forward from the non-persistent
  `inv_freq` / `zeta` buffers, so there is no learned position table and no
  sequence-length bound in the weights.
- The lane D scorer (`cascade/eval/lane_d_scorer.py` `_load_model`) builds the
  model from the entry's `"moe"` with `context_length` replaced by the
  context the entry is run at (its effective context, up to 131072), and feeds
  each window its own no-pad history up to that context.
- The only reader that would honour 4096 is the pinned `forecast_wrapper.py`
  edge-pad, which lane D scoring never uses.

Pinning the field keeps every entry's `config.json` identical to the
contract's (the `config_mismatch` rule) while the context stays a declared
scorer setting; quality beyond the 4096-point training rows is what T7 and the
arming gates measure.

- **Declarable from launch:** `contexts = [4096, 8192, 16384, 32768, 65536,
  131072]` (4k to 128k). You may declare any of them; a value outside
  `contexts` is refused at submit (`context_not_armed`) and closed at
  judging with the same reason.
- **Armed per settlement, automatically (no overlay):** a variant is armed
  when both gates pass: (1) at least `min_long_series` (300) series from at
  least 20 sources have enough history for it (the pinned
  `laned_readiness/1` document; since 2026-11-29 the `pool_d` builder counts
  this on the snapshot it built, not on the source mirror), and (2) its T7
  wall time and memory fit the
  settlement budget on the eval host that scores lane D (the pinned
  `laned_t7/1` pod document). The validator computes the armed set at every
  settlement and records it, with the two documents' sha256s, in the signed
  report (`armed_contexts`, `armed_evidence`); satellites verify it there.
- **An unarmed declaration is still valid:** the entry is scored at the
  highest armed variant below its declared context, and at its own context
  from the settlement its variant arms. It is never run above its declared
  context: if no armed variant is at or below it, the entry is not scored
  that settlement. It stays `pending` with the skip reason
  `context_below_armed` and is judged once a variant at or below its
  context arms. The model trains on 4096-point rows, so quality beyond 16k is
  unproven until T7 measures it. 32k–128k are measured on the eval host that
  scores lane D, like 4k–16k; a bigger eval host (stage S8) is needed only
  if a variant does not fit there.
- The lane D scorer never pads: each window's history is truncated to the
  largest patch multiple it really has, up to your declared context. A 4k
  model and the same bytes declared at 16k score identically on windows with
  4096 points of history or less. A long context gains only where long
  history exists.
- **How much history a window has.** A private-pool snapshot stores up to
  131072 history points per series (16384 in snapshots built before the
  2026-11-29 builder release), plus, under horizon bands, the few hundred
  points that let the window at the earliest cut reach the same length. A
  series with less history gives what it has, and an old gappy stretch ends
  the stored history there. Which series a snapshot holds did not change:
  that is still decided on the newest 16384 + 64 points. A window that
  several pinned snapshots share is scored from the OLDEST pin's copy, so
  after the builder release many windows still carry 16384 points until
  the older pins retire (the 48 h embargo, plus as long as an open entry
  still references them). A declared 32768 entry therefore receives 32768
  points only on a window that stores that many, and only once 32768 is
  armed.
- Each lane D window is scored at its own horizon (see "Per-window
  horizons" below): up to 2048 points, drawn per window from GIFT-Eval's
  short / medium / long terms of the series' frequency. There is one lane D
  board across all contexts: king and challenger are each scored at their
  own declared context on identical targets at the same horizon. A long
  horizon does not shorten the context: the model reads up to its declared
  context and predicts `ceil(h / 32)` masked patches after it in one pass.

## Export, verify, submit, ready, commit

**Use a dedicated hotkey.** A hotkey holds one commitment at a time, so a
lane D commit replaces that hotkey's lane A pointer. Lane D never consumes a
lane A lifetime submission. One hotkey may hold one open entry
(`hotkey_has_open_entry`).

Lane D needs no compute keys: you train on your own hardware and the operator
pays for evaluation. Every command takes `--json`; no flag takes a key, token
or upload URL; the hotkey signs and the coldkey is never opened.

```bash
cascade lane-d export ./trained --out ./entry
cascade lane-d verify ./entry
cascade lane-d submit https://<intake> ./entry --context 4096 --wallet-name W --wallet-hotkey H
cascade lane-d ready https://<intake> --digest <digest> --context 4096 --licence MIT --attest --wallet-name W --wallet-hotkey H
cascade lane-d status https://<intake> --hotkey <ss58>
```

1. `cascade lane-d export` writes the entry directory (the four files only,
   the repo's code bytes, the weights byte-identical) and prints the entry
   digest: the sha256 of the canonical file manifest.
2. `cascade lane-d verify` runs the validators' ingest guards locally. The
   file allowlist runs first; nothing in the entry is executed.
3. `cascade lane-d submit` signs the manifest with your hotkey
   (`POST /v1/lane-d/submit`) and uploads every file straight to the private
   vault through the upload grants the intake returns (`presigned_multipart`,
   the path `decisions/STORAGE-LANE-D.md` chose). Nothing transits the
   operator's box and no grant is printed or logged. It commits nothing.
4. `cascade lane-d ready` attests the licence (`POST /v1/lane-d/ready`). The
   intake checks the object list and sizes against the manifest without
   downloading the weights, records your coldkey and `ready_block`, and
   returns the commitment payload `metro-v1:weights:c<context>:hippius:<vault-ref>`.
   The CLI then commits it on chain.
5. `cascade lane-d status` shows the public queue (`GET /v1/lane-d/queue`);
   it needs no wallet.

The commit reveals immediately (D43): `ready` commits with the chain's
one-block reveal floor, not lane A's boundary-timed reveal. The reveal block
is your entry's commit time T, and your weights are immutable from then on.
That is safe because the commitment shows only the vault ref and digest, the
weights stay private, exact-digest dedup refuses resubmissions
(`duplicate_weights` at the intake, `duplicate_digest` at judging), and only
the uploader's hotkey may commit its digest (`digest_owned`). A miner who
delays the reveal only delays their own forward-data clock.

You must commit within `[lane_d] ready_ttl_blocks` of `ready_block`, or the
entry expires as `ready_expired` and its slot is freed.

### Uploads are encrypted to the validator (owner 2026-12-26)

The vault bucket's own server-side encryption does not keep an entry private
from anyone who holds the vault's S3 key, or from the storage provider: on
2026-12-26 a lane B entry was copied out of the vault before it was judged.
So `cascade lane-d submit` now encrypts every file before it leaves your
machine, to the validator's X25519 entry public key pinned in `chain.toml`
`[lane_d_ops] entry_pubkey` (`cascade entry-key` prints it and its key id).
Only the validator box holds the private key. Nothing changes for you except
updating the CLI.

- Scheme `cascade-entry/1` (`cascade/shared/entry_crypt.py`): per file an
  ephemeral X25519 key, HKDF-SHA256 to a per-file key, AES-256-GCM over 1 MiB
  chunks, with the chunk index and a final flag in the associated data, so a
  chunk cannot be dropped, reordered or truncated. A 76-byte header carries
  the magic, the version, the key id (sha256 of the public key) and the
  ephemeral public key. A file of `n` bytes uploads as
  `76 + n + 16 * max(1, ceil(n / 1 MiB))` bytes.
- The manifest, the digest and the commitment stay over your PLAINTEXT files,
  exactly as before. The CLI sends `X-Entry-Encryption: cascade-entry/1:<key
  id>` with the submit; the grants cover the encrypted sizes.
- The intake refuses an unencrypted new submit (`encryption_required`: update
  the CLI) and an upload sealed to another key (`entry_key_mismatch`). At
  ready it reads each object's header (`not_encrypted`) and decrypts
  `config.json` for its check (`decrypt_failed`).
- The validator decrypts on the box. The eval pod never sees the private
  key: each grant carries one derived key per file of that entry, and the pod
  decrypts while it ingests and then re-hashes the plaintext. A file that
  does not decrypt is `decrypt_failed`, a checkpoint fault.
- A crowned king is published decrypted, as before.
- Entries uploaded before the cutover stay plaintext and keep working. The
  main-only `[lane_d_ops] allow_plaintext_uploads` (default false) is an
  emergency override.

There is no Object Lock on the vault (Hippius offers none). Integrity comes
from content addressing: the object path carries the manifest digest
(`lane-d/<hotkey>/<digest>/`), every read re-hashes, and an overwrite fails
`digest_mismatch`, which is the miner's fault.

## Licence and takedown

At `ready` you attest, with `--licence MIT` and `--attest`, that the
checkpoint's weights, code and config, and the training data used to produce
them, are licensed for publication under the MIT licence (exactly MIT: a
modified MIT, such as one with a revenue restriction, is not), and that the
training data contains no outputs of any teacher model released under a
restricted licence. Without `--attest`
the CLI shows the statement and sends nothing. Distillation is allowed, from
Ephemeris or anything else, on your own account, as long as the teacher's
licence permits it.

Kings are published to the Hippius Hub only (owner 2026-12-01; the mirrors
are `[lane_d_ops] king_mirrors`), one public repo per king,
`cascade/laned-king-c<context>-<hotkey8>` (`hotkey8`: the first 8 characters of the hotkey, lowercased — OCI repo names are lowercase). `cascade lane-d pull-king [--digest D]
--out DIR` downloads the current king (or a prior one) anonymously from
<https://hub.hippius.com> (the Hub's `huggingface_hub` model API), after it
has checked the signed index against `[manifest] validator_hotkey` and every
file against the signed digest. Pass `DIR` to `cascade lane-d test --king DIR
--king-context N`. A licence or rights claim triggers a
takedown: the Hub copy is removed, while the vault, the digest and the verdict
record stay, and the re-signed lane D index marks the king `takedown`.

## How entries are judged

**Forward-only windows.** A window is eligible for entry E against king K
only if every target point has **both** a data timestamp **and** a first-seen
time (when our mirror first ingested it) after the wall time of
max(T_E, T_K) plus `[lane_d] forward_margin_hours` (1 h since signed overlay
seq 13; 0 h from rev6.14 until then: data after your submission is fresh; the
embargo rules add older data when `embargo_hours` is above 0; the 24 h
wait is the separate judging delay, `eval_delay_hours`). The feed's
measured mirror lag must also be within `max_mirror_lag_hours`. A series
without both timestamps is never eligible. Judging waits: nothing of an entry
is drawn, frozen or judged before max(T_E, T_K) plus `eval_delay_hours`
(24 h since seq 13; 6 h before), measured against the boundary block's
on-chain timestamp.

The forward-only rule sets the expected latency, and latency depends on data
frequency. Evidence accumulates over every daily `pool_d` snapshot since T
and freezes at the first settlement that meets the floors, `min_windows`
(300 since seq 13; 1000 before) and `min_clusters` (20 sources). The unseen judged windows are a draw from
the frozen set (one target per series where candidates overlap, then the
source cap and the fresh share).

**Live windows are unseen only** (owner 2026-11-30). The live half judges up
to `max_windows_per_settlement` (5,000) unseen windows (fresh or embargo,
above) in the short / medium / long mix, fewer while the pool holds fewer.
`min_unseen_window_share` (code default 1; the shipped files leave it out)
must stay 1. Below 1 the code fills the budget with *seen* windows (data that
existed before the entry), but every released checker re-checks each cohort
window against its signed clocks (`_cohort_problems`, fault `ld_cohort`, a
burn): one seen window stops the lane D share on every validator that has
not updated. Seen windows need a release every validator runs first.
Five-minute and hourly feeds fill the
floors in days; daily and slower series rarely reach a forward-only set even
at their 32-point short band. The embargo top-up (`embargo_hours`) is 0
since seq 13 (block 9676800), so every live window is fresh; it was 24 h from
the launch overlay and 48 h from seq 9 (block 9619200). With an embargo above
0, embargo windows count as unseen and at least `min_fresh_window_share` (0.2)
of the live windows are not embargo-held. Judging starts no earlier than
`eval_delay_hours` (24 h) after max(T_E, T_K), and the crown is decided at the
first verdict (FAQ).

**Per-window horizons** (`[lane_d] horizon_bands`, owner 2026-11-27). The
horizon of a window is a band horizon of its series' frequency, from
GIFT-Eval's own definitions (`SalesforceAIResearch/gift-eval`,
`src/gift_eval/data.py`): the base horizon `PRED_LENGTH_MAP` (M 12, W 8,
D 30, H 48, T (minutely) 48, S (secondly) 60; quarterly 8 and yearly 6 from
`M4_PRED_LENGTH_MAP`) times `Term.multiplier` (short 1, medium 10, long 15),
rounded up to whole 32-point patches and capped at `max_horizon` (2048):

| freq | short | medium | long |
|---|---|---|---|
| secondly (S) | 64 | 608 | 928 |
| minutely (T), hourly (H) | 64 | 480 | 736 |
| daily (D) | 32 | 320 | 480 |
| weekly (W) | 32 | 96 | 128 |
| monthly (M) | 32 | 128 | 192 |
| quarterly (Q) | 32 | 96 | 128 |
| yearly (A) | 32 | 64 | 96 |

A pool frequency is normalised as GIFT-Eval does (`5min` is minutely,
`W-SUN` weekly) after writing a tick in its largest exact unit (`21600S` is
6-hourly, so hourly; `150S` stays secondly). Live windows: each `pool_d`
snapshot stores every series' newest target region (the longest band of its
frequency) with both clocks per point, and offers per band its newest
`band_slots` (1) target(s); the history of a window is every point before its
cut. A band exists for a series when every point of its target is unseen by
the entry: arrived after max(T_E, T_K), or arrived before it but still held
back by the feed's embargo (a target may be part embargo-held and part
fresh). A feed public at its source has no embargo, so no credit. Public
windows: each series draws one band among those its length fits, then its
cut. The settlement's seeded draw (the boundary block hash, the same for
the king and every entry) picks the live windows round-robin over the
(frequency class, band) cells, never two overlapping targets of one series.
Neither half is balanced by cell: every live cell keeps what the draw gave
it, and the public half judges whatever its draw gives (see below), so each
half's gain is the plain mean over its judged windows (`min_cell_windows`
decides nothing since 2026-11-30). The verdict's `cells` lists the judged
windows (`n`) and the
point gain per cell of both halves. `horizon_bands = []` is the fixed `horizon` (64) rule.

Now (embargo 0, judging delay 24 h) the unseen span at the first settlement
an entry can be judged is the data that arrived after the entry: about 24 to
27 h, which fills the fast feeds first. Under the earlier settings (judging
6 h after the entry) the unseen span was about the embargo plus 3 to 6 h. With `embargo_hours` 24 (the
launch overlay, until block 9619200) the live cells were secondly feeds (all three bands), 150 s
(short, medium), minutely (all three), 4-, 5- and 6-minutely (short), 10-
and 15-minutely (short); 30-minutely and slower had none. At 48 h (live
since block 9619200) 150 s and 4-minutely add long, 5- and 6-minutely add medium and
30-minutely adds short; hourly and slower still have none (64 h for the
hourly short band). Later settlements add the rest as data arrives.

**Live half and public half.** The score has a live half (the forward
windows above) and a public half (on, weight 0.8 from block 9777600, seq 18): 5000 windows per settlement from
`Salesforce/GiftEvalPretrain` and `nju-zhangsq/RMISC`, drawn by
the settlement block hash from the whole dataset (multivariate sets are scored
as `(C, L)` panels). The draw takes 5000 windows from each source; a window
leaves only when nothing can be scored on it (no target point at all, an
all-zero target, fewer than 32 clean history points, or no usable channel).
Missing target points are masked and the window is scored on the points it
has; a short history is used at its own length. Of the windows that remain,
exactly 5000 are judged, picked by the block hash and split between the two
sources in proportion to their number of series (4664 / 336 on the indexes
of 2026-11-30); a source that cannot fill its share is filled from the
other. The windows left out are listed as drops with reason
`public_cell_balance`, and the report states the rule under
`extensions.public_keep`. Each window's score ratio is clamped to [0.5, 2]
(`window_ratio_floor` = 0.5) and log-averaged into L_live and L_public, and the combined score is
`L = (1 − public_weight) · L_live + public_weight · L_public`. A challenger
must also gain on each half that is scored.

- **Now:** `public_weight = 0.8` (20% live, 80% public), set by signed
  overlay seq 18 from block 9777600 (0.6 from seq 11, block 9651600). `params.public_weight` in every signed
  report and `cascade status --json` show the value in force.
- **History:** the mainnet launch overlay set `public_weight = 0.0`, so the
  first verdicts were the live half alone; seq 7 set 0.5.
- **Live multichannel panels** (`[lane_d] live_multichannel`, on since
  2026-12-12): the aligned channels of one multichannel live-pool series
  (same feed, frequency and target time) load as one `(C, L)` window, forecast jointly; the window's score is
  the mean over its channels. Channels that do not align stay per-channel
  windows. The snapshot and its sha256 are unchanged, and the knob is not a
  signed report parameter. `cascade lane-d test` previews the same grouping.

**Verdict.** A two-part paired cluster bootstrap of the combined score L
(live clusters = source, public clusters = source and family) with lane A's
quantile head scoring. The challenger clears if the LCB on the 1 − exp(−L)
scale is `≥` the crown bar in force at the settlement (at `alpha = 0.05`),
and the point gain on every scored half is strictly positive. **Live, the bar
is fixed at 3%**: the signed overlays set `d_margin = d_margin_start = 0.03`
(read `crown_bar` / `params.d_margin` in the signed report). The code supports
a bar that decays with the current KING_D's tenure (the `chain.toml` template:
`d_margin_start` 0.03 at tenure 0, falling linearly to `d_margin` 0.01 over
`d_margin_warmup_settlements`, 32 settlements), but that is not what is live.
The signed report
records the tenure and the bar applied (`crown_bar`) and your gain per half, per
source (live, GiftEvalPretrain, RMISC) and per domain. Entries revealed in the same settlement
period (reveal block in the same 3 h window, #1067) form one cohort judged with max-T on
their shared window set (eligible for the latest member's cut-off), held together
(`pending_floor`) until that set meets the floors; entries of different periods keep
cohorts of their own. KING_D is the
only bar (DEC-CA-0076). An entry is
judged once; a loser is never re-judged on new windows.

**Crowned at the first verdict.** There is no confirmation stage. An entry
that clears the bar and the gate is crowned at that settlement's verdict. A clear held only by a bench outage
is `bench_hold` and is decided when the sweep runs.

**Private checkpoints never stay on a rented pod** (owner 2026-12-26). The
eval and bench hosts are third-party Lium pods. At the start of every lane D
settlement and again when it ends (success or failure), the box deletes from
both hosts' caches (and the bench host's sweep copies) every checkpoint that
is not public: only KING_D, the house and the prior (published) kings stay.
A challenger is fetched from the vault for the settlement that judges it and
refetched if a later one needs it again (`python -m cascade.eval.lane_d_cache
purge`; log tags `lane_d_private_purge`, `lane_d_private_purge_failed`).
Only model files go (weights, model code, config). Forecasts and scores are
numbers only and stay in the B6 score caches outside the checkpoint cache:
the box's `score_cache_dir` and the eval host's `eval_score_cache_dir`
(default `lane_d_score_cache` beside `eval_cache_dir`). A digest whose
forecasts are cached is not fetched again, and a re-call at a settled
boundary (a validator restart after the publish) forecasts nothing: on
2026-12-26 settlement 9809100's re-call public-scored all nine needed digests
(43 min, each private one re-fetched after the purge).

## The house, the gate, the sentinel

**The house** is our own lane A king (the final one, Cascade I, now that lane
A is finished), and it is lane D's **genesis bar only** (owner 2026-11-24,
DEC-CA-0076). It is refreshed whenever lane A's king digest changes, and its T
is the block at which that digest was published. The rules:

- **Genesis.** No miner has held KING_D yet, so the house holds it and the
  first crown must beat the house, which is the lane A king. Lane D pays
  nobody and burns nothing: its share stays with its `takes_from` lane, and
  the vector is exactly the lane-D-off one.
- **After the first miner crown,** the house is gone from lane D. It is no
  second bar, it enters no challenger, and it never retakes KING_D. A report
  whose KING_D is the house after a miner crown (prior kings present, or the
  house replacing a miner king) is refused (`ld_crown`, burn class).
- **The house is never in the paid court.**
- **Not changed:** the bench gate below still sweeps the house as a
  reference.

**The gate** is a rotating public-benchmark direction check, run once per
crowning candidate. One suite is drawn from `gate_suites` (GIFT-Eval, BOOM,
TIME, FEV, minus the era's sentinel when one is armed) by the settlement boundary's block hash,
so no miner can know it at commit. On the drawn suite, CRPS and MASE must each
satisfy `LCB ≥ -tau_public` (`tau_public = 0.01`) against both KING_D and the
house, run paired on one host in one sweep. A loss is `gate_regression`; a
sweep that errors, returns partial results or NaN is the miner's
`checkpoint_fault`; a bench host outage, or a sweep past its time limit
(`[eval] bench_hold_max_hours`, 9 h), holds the crowning (`bench_hold`).
After `max_bench_holds` (4) holds the entry goes back to the queue unjudged
and is never charged. Multivariate suites are scored jointly, as `(C, L)`
panels (PR #1034). There is no separate low-frequency check: the public half
covers slow-cadence series. Public
bench suites never pay and are never targets.

**The augmentation guard** (owner 2026-12-26; `[lane_d] aug_guard_mode`, code
default `off`, main validator only; `cascade/validator/lane_d_aug.py`,
`lane_d_aug_guard.py`) checks whether a public-half edge survives disguise. A
model that memorised published series of GiftEvalPretrain or RMISC has an edge
on those exact series that collapses once they are changed, while an honest
model keeps most of it. On GIFT-Eval the memorising lane B king 3ef32578 went
from CRPS .285 to .516 under TiRex augmentations, while lane D king d71f went
from .484 to .486.

- **Copies.** After the public half, the eval host makes `aug_windows` (1000)
  copies of kept public windows. The parents are taken in a block-hash order.
  Each copy gets a random affine map, then a stack of 1 to 3 transforms, every
  parameter continuous and seeded by the boundary block hash and the parent:
  - `mix_live`: TSMixup with 1 or 2 fresh live-pool partners holding at least
    50% of the weight, aligned at the cut. A partner is a series of the newest
    pinned `pool_d` snapshot whose every target point has both clocks after
    boundary − `eval_delay_hours` + `forward_margin_hours`, so no model judged
    this settlement could have trained on it.
  - `tirex`: amplitude modulation with at least 3 knots inside the target,
    plus censoring with p = 0.5.
  - `spikes`.

  Every level comes from the history, and the multivariatizer is not used.
  Copies are built once per settlement from the public half's cached cut
  windows (a missing cut is a refusal, never a second cut). They are forecast
  by every public-scored model (challengers, KING_D, the house) in a separate
  `aug` call. Targets stay on the eval host; the box gets per-window scores.
  Lane D runs fixed weights in our scorer, so twins are not withheld: each
  copy is compared with its own parent.
- **Statistic.** The verdict's own per-window statistic, against the verdict's
  bar. The public credit is `min(mean x_public, mean x_aug / aug_credit_div)`
  (0.85), inside the combined score. One joint cluster bootstrap is used: the
  verdict's own draw, with each copy resampled with its parent's cluster. A
  member *would clear* when that LCB is at or above the crown bar and the live
  gain and the credit gain are positive. Fewer than `aug_min_windows` (300)
  copies is `aug_short`.
- **Shadow** (`aug_guard_mode = "shadow"`) only logs: `lane_d_aug_guard` per
  judged member (`would_clear`, `would_hold`, `lcb_check` = the verdict's LCB
  re-derived, `lcb_aug`) and `lane_d_aug_retention` per model and family
  (`retention_crps`, `edge_retention`). It also writes
  `<state stem>_aug_guard/<boundary>.json` beside the state. `cleared`, every
  signed number, the order and the report and receipt formats are unchanged.
- **Enforce** folds a would-hold fresh clear into the gate's `king_d` LCBs,
  the same way the eval pool guard does. A fresh clear the guard cannot judge
  is `bench_hold`. Held clears are not folded yet. The thresholds are
  provisional, so do not arm enforce until the SOTA retention numbers are in.
- **Retrospective re-test of the court** (owner 2026-12-27 / 2026-12-28,
  `cascade/validator/lane_d_retest.py`). At the first settlement in
  `enforce`, every king in the court is re-tested once against ONE fixed
  reference (owner 2026-12-28): `[lane_d] aug_retest_reference =
  "timestral-209m"`, mistralai/Timestral-209M, pinned as in
  [LANE_B_V2.md](LANE_B_V2.md) (weights licence Modified-MIT with a revenue
  restriction). No reference configured means the re-test never starts.
  `aug_retest_bar` is the pass bar; absent, it is the crown bar.
  The reference's scores ride the settlement's tables under its
  `reference:` key. Until the reference is scored on the eval host (once
  per window set, cached: a separate step), every pair is
  `reference_unscored` and retries.
  - **The rule.** It is the guard's own: `would_clear`, with the
    settlement's crown bar. The re-test needs live windows, so it runs on
    the cohort windows of a settlement that duels anyone. The eval host
    scores the extra kings live (`retest_rows`, main-only, never a report
    row), on the public half and on the aug copies.
  - **Retried, never failed.** A settlement with no cohort, the bar's
    missing or non-finite scores, no public scores, or too few aug copies
    leaves the pair untested; it is tried again at the next settlement.
    The king's own non-finite scores are a fail.
  - **A failed king burns.** Its court slot is `uid null` with burn reason
    `deregistered` on every report while it sits in the court. That is the
    only uid-less miner slot the released satellite checkers derive, so
    every validator burns exactly that slot and the other court kings stay
    paid. The true reason (`aug_retest_failed`) and the numbers are in
    `extensions.aug_retest`.
  - **A failed KING_D.** The throne goes back to the newest earlier court
    king that passed its own re-test. That king becomes `king_after`, and
    the failed king becomes the newest prior king, burned. Released
    satellites refuse that one report (`ld_crown`: lane D's share burns on
    them for that settlement only). The next report continues from the new
    KING_D and verifies. The main validator follows its own swap report
    after a restart (`lane_d_wiring._own_retest_swap`).
  - **No passing earlier king.** The throne is unchanged and KING_D's slot
    burns. The throne never goes to the house, and a crown at that
    settlement makes the swap moot.
  - **Run once.** The run record `aug_retest` in `lane_d_state.json` is
    bound into every receipt's state digest, so it runs once and survives
    restarts. Off / shadow: no record, nothing changes.

**The sentinel** is the cross-lane rotating held-out suite: each era one suite
is held out for every lane and never gates. It is swept for each new KING_D
and only published, so the board shows whether lane D generalises.

## Pay and the court

KING_D is paid from lane D's `share` of emissions. The court is KING_D plus
up to `reward_prior_kings` (2) prior **miner** kings, paid by the explicit
`court_weights` `[0.80, 0.15, 0.05]` inside lane D's share: 80% to KING_D,
15% to the newest prior king, 5% to the next. A court with fewer slots splits
over the slots it has (KING_D alone takes all of it; KING_D plus one prior
king take 0.80/0.95 and 0.15/0.95). Prior kings keep being paid with no time
limit. A deregistered king's slot burns (its uid no longer resolves to
its hotkey). At genesis lane D carves nothing (see the house above); the remainder destination is release-only
(`remainder = "burn"`). The shipped default is `share = 0.0` and
`takes_from = "lane_b"`; the activation overlay sets the live split. Check
signed reports and on-chain weights for payment: queue state or a held
(`bench_hold`) clear is not a paid win.

Every settlement the main validator signs a `lane-d-report/1` report (see
[VALIDATOR.md](VALIDATOR.md#lane-d-what-satellites-verify)); satellites
re-derive the verdicts and weights from it. Crowned kings are listed in the
signed `champions/lane_d/index.json` with their context, digest, crown block,
LCB, gate and sentinel numbers and licence.

## Lane D FAQ

**How many entries can one coldkey have?** Lane D has its own caps (shipped
defaults; the deployed overlay can change them):

- `max_open_per_coldkey = 2`: open (ready, not yet judged) entries per
  coldkey. Over the cap, `ready` refuses with `coldkey_cap_open`; this intake
  check is advisory.
- `max_judged_per_coldkey_per_settlement = 2` (1 live, signed overlay seq 13): entries per coldkey judged in
  one settlement. The validator's queue selection is the authority: an entry
  over it is skipped with `coldkey_cap_settlement`, carried to the next
  settlement and not charged.
- `max_entries_per_settlement = 8`: entries judged per settlement across all
  coldkeys (the same skip reason applies).
- `max_coldkey_unresolved_settlements = 4`: settlements an entry may wait with
  an unresolvable coldkey (`coldkey_unresolved`) before it closes unjudged.
- `max_reveal_delay_days = 14`: an entry still pending after this many days
  closes unjudged (`reveal_delay_exceeded`) and frees its slots.
- `ready_ttl_blocks = 7200`: blocks between `ready` and your on-chain reveal
  before the entry expires (`ready_expired`).
- `max_mirror_lag_hours = 6.0`: the most our mirror may trail a feed's public
  source; windows from a slower feed are never unseen windows
  (`mirror_lag_exceeded`).

Coldkeys are free, so these caps limit casual flooding, not a determined
Sybil.

**Why was my entry skipped?** The signed report lists every skipped entry
with one typed reason, and the queue shows it:

- `pending_floor`: not yet enough unseen windows (`min_windows`) or clusters.
- `coldkey_cap_settlement`: over a per-settlement cap; carried forward.
- `coldkey_unresolved`: the coldkey recorded at `ready` could not be
  re-checked; alerted, closed after the cap above.
- `coldkey_changed`: the hotkey's coldkey at reveal differs from the one
  recorded at `ready`.
- `king_unscored`: KING_D (or the house, when it is a second bar) has no
  commit time or no forecasts this settlement; the entry waits, uncharged.
- `bench_hold`: the crowning sweep is waiting on the bench host.
- `deregistered`: the hotkey lost its UID; the entry is voided.
- `ready_expired`: not revealed within `ready_ttl_blocks`.
- `reveal_delay_exceeded`: pending longer than `max_reveal_delay_days`.
- `duplicate_digest`: the weights equal a published checkpoint, the house,
  KING_D or another open entry.
- `hotkey_has_open_entry`: the hotkey already holds an open entry.
- `context_not_armed`: the declared context is not in `contexts`.
- `context_below_armed`: the declared context is in `contexts`, but no armed
  variant is at or below it this settlement. The entry stays `pending` and is
  never run above its declaration.
- `before_eval_delay`: the settlement's boundary (its on-chain timestamp) is
  before the entry's judging start, max(T_E, T_K) plus `eval_delay_hours`
  (24 h). The entry stays `pending`; nothing of it is drawn, frozen or judged.
- `boundary_ts_missing`: the validator had no on-chain timestamp for the
  boundary, so nothing was frozen or judged this settlement (fail closed).
- `checkpoint_fault`: the checkpoint failed ingest, scoring or its gate sweep.
- `mirror_lag_exceeded`: the feeds behind the entry's windows lag too much.
- `lane_closed`: the kill switch `until_block` was reached: nothing is
  judged and every open entry closes.

**When will I be crowned?** At the first verdict that clears. There is no
confirmation duel and no second clear: the first settlement whose draw from
your entry's eligible windows meets the floors decides it, so the latency is
the time the pool needs to hold enough unseen windows for your entry
(`min_windows` from `min_clusters` sources), not a later settlement on top. Until then the entry shows `pending_floor` and its set keeps growing.
A bench outage can hold the decision (`bench_hold`) for up to
`max_bench_holds` settlements.

**What are the two clocks?** Each target point has a data time (the
timestamp the feed gives it) and a first-seen time (when our mirror first
ingested it). Both must be after max(T_E, T_K) plus the margin. Data time
alone would admit publish-ahead values (day-ahead prices, schedules,
forecast products); first-seen alone would admit values that were public
before T but reached our mirror late. The mirror lag is the per-feed delay
between the source's publish stamp and first-seen; a feed above
`max_mirror_lag_hours` is never eligible. The report carries both clocks and
the mirror lag per window.

**Can I submit F32 weights?** No. Lane D is BF16 only; an F32 file is refused
with `dtype_mismatch`. Convert with safetensors before `export`.

**Do local scores predict a lane D win?** No. The public eval pool is a
lagged reveal of old snapshots, so a model may have seen it. Local scores on
the revealed pool overstate forward gains; every live window is
unseen data, and a gain is needed on each half.

**Can I see a loser's rows?** Every verdict publishes `rows_sha256`, the
sha256 of the exact scored rows. Losers' weights stay private and are removed
from the vault after `loser_ttl_eras`, then held in an owner-only archive for
the dispute window before deletion.
