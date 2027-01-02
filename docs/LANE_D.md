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
`extensions.public_keep`.

*Storage-weighted draw (owner 2027-01-01, off by default).* With
`[lane_d] public_min_values_per_window = V > 0` the draw's picks weigh each
series by its stored size: a series' expected number of drawn windows is its
share of its cell's even-split quota, capped at `length x channels / V`, and
the quota the cap frees is spread over the other series in proportion to
their share. No public series is then drawn more often than once per `V` of
its stored values. Cells, capacities, bands, cuts, window ids, the keep rule
and the signed report's shape are unchanged; the report's `quota` is the
drawn count per cell and the rule is logged under `extensions.public_draw`.
The key is box-local (never an overlay): the eval hosts read the draw the
box sends, and lane B's `public_source = "lane_d_cut"` reuses it.

*Balanced storage draw (owner 2027-01-01, off by default; needs the storage
draw on).* The storage-weighted draw alone almost never judges the public
monthly and weekly series: they are short and few (GiftEvalPretrain holds
472 drawable monthly series with 0.2M values and 1,255 weekly ones with 1.8M;
quarterly and yearly series are all shorter than one window). With
`public_freq_floor = f` and `public_floor_min_values = Vf` each GIFT-Eval
frequency class (sub-hourly, hourly, daily, weekly, monthly, quarterly,
yearly) draws at least `min(f * 5000, sum over its series of min(w,
length x channels / Vf))` windows, spread over the class by stored size. The
floor is bounded by the class's stored supply, so a small class is never
drawn more densely than one window per `Vf` of its values, and the index and
the block hash alone fix the draw (no state, no score). The rule is logged
under `extensions.public_draw` (`storage_balance/1`); box-local like the
storage draw.

*Extra historical public sources (owner 2027-01-02, off by default).* The
release's registry `data/lane_d/public_extra_sources.toml`
(`cascade/eval/lane_d_public_extra.py`) pins private, versioned snapshots of
further public historical archives (built and admitted with
`scripts/laned_public_admit.py`: licence matrix with separate collection /
commercial-evaluation / derived-data / redistribution columns, name screen,
exact and near-duplicate data compare, within-source dedup, extension id
matching, per-model contamination metadata). Each pin is content-addressed
(`revision` = the snapshot's `files_sha256`, plus `index_sha256`); the format
is raw float64 (`f64_concat`), read with numpy. With `[lane_d]
public_extra_sources = [...]` and `public_extra_from_block = B > 0`, every
settlement at boundary >= B also draws those sources (one window per series,
the same even split, bands and cuts), and they keep
`floor(public_extra_share x 5000)` judged windows between them, split evenly,
each capped at `public_extra_source_cap` (0.02), or `public_extra_small_cap`
(0.01) below `public_extra_small_values` (20.7M) stored values; a quota is
a cap (its spare windows never fill another source). *Proportional
displacement* (owner 2027-01-02: "new datasets must not disproportionately
displace RMISC"): the base sources first take the plain rule over their own
windows with the extras off (the `reference`: GiftEvalPretrain short of its
series quota is filled by RMISC as today), then the windows the extras take
are removed from every base source in proportion to its reference count
(largest remainder, ties by name), each dropping the last windows of its own
keep rank. A base source therefore loses at most one window more than its
proportional share, its kept set is a subset of its reference set, and with
the extras empty the set is the reference. Before this rule the base sources
split the rest by series, so the extras ate RMISC's shortfall fill (RMISC
-38% at 5%, phase-3 simulation). The rule is logged under
`extensions.public_keep` (`fixed`, `displacement = "proportional"`,
`reference`, the applied `quota`); the checker re-derives all three, and lane
B's eval host echoes `public_displacement` / `dis_displacement` (a host on
the earlier rule is refused). An empty list or block 0 is the draw, the keep
rule and the report byte for byte as before. Box side and release-only (never
an overlay). **Arming is refused for now:** the frozen signed report
`lane-d-report/1` closes `public.sources[].source` to GiftEvalPretrain / RMISC,
pins `revision` to a 40-hex HF commit and closes `verdicts[].sources`, so a
settlement with an extra source in force fails closed at the box's own report
validation; the loader therefore accepts only `public_extra_from_block = 0`
until the carriage (a report the satellites accept, or the private-stratum
path) is decided.
Builder side (phase 3, no effect on any settlement): publisher adapters for
USGS daily values (legacy RDB and the OGC API CSV), RBA tables, Fed G.17
`ipdisk`, BLS LABSTAT flat files, ONS dataset CSVs, Eurostat monthly/weekly
TSV (a reusable-country allowlist) and a spec-driven `long_csv`
(`--adapter-spec`). Repairs never fill a value: `--trim-leading-zeros` drops a
leading run of zeros (an entity that did not exist yet) and `--longest-run`
keeps each series' longest fully observed run, so missing points are left out
rather than invented.
Phase 4 (owner 2027-01-02, towards 20 independent publishers; still default
off, nothing drawn until the sources are in force): spec-driven readers
`jsonstat2` (PxWeb: Statistics Sweden, Finland, Norway, Slovenia),
`insee_sdmx_xml`, `ine_tempus_json`, `cbs_odata_json` and `sdmx_csv` (ECB
weekly statement); the registry lists 34 admitted sources from 20 publishers.
*Publisher balancing* (`[lane_d] public_extra_publisher_balance_from_block`,
default 0 = off, release-only): from the settlement at boundary >= the block
the extra budget is split equally per registry `publisher`, then equally over
that publisher's sources, under the same per-source caps (water-filling: a
capped publisher hands its rest on). The quotas land in
`extensions.public_keep.fixed` as before, so the checker is unchanged.

*The source-registry migration (owner 2027-01-02; built, activation
DISABLED).* One dual-read checker release makes every future public source a
data change: the content-addressed registry `lane-d-source-registry/1`
(`cascade/shared/lane_d_source_registry.py`: per source its name, provenance
`hf` or `snapshot` with its pinned revision, index and file-list hashes,
series and value counts, licence class, draw constants and keep-quota rule,
plus the keep parameters) is named by `[lane_d] public_registry_ref`
(`<repo>@<revision>`, a content-addressed data key) and
`public_registry_sha256`, and from `[lane_d] report_registry_from_block` the
box signs `lane-d-report/2`: `/1` plus `public.registry = {schema, ref,
sha256}`, its public sources exactly the registry's. The dual-read checker
checks `/1` exactly as before and a `/2` report against its committed registry
(`ld_params` when the commitment is not the config's, `ld_registry` when the
report is off it, transient when the bytes cannot be had; every other fault
its `/1` code). The switch is box-local and the loader refuses it unless the
ref, the sha256 and `report_registry_ack` are all set. Satellites still on a
`/1`-only checker burn lane D's share on a `/2` report (`ld_schema`), so it is
armed only after stake adoption: [LANE_D_REGISTRY_MIGRATION.md](LANE_D_REGISTRY_MIGRATION.md).

Each window's score ratio is clamped to [0.5, 2]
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
`checkpoint_fault`. A metric that has no value on an item for EVERY model
(candidate, KING_D and the house alike) is undefined on that window, not a
model's fault, and is left out of that metric's pairing for all three
(2026-12-28): BOOM has 42 such rows (all-zero or constant series, zero CRPS
or MASE denominator; DataDog's own Seasonal-Naive baseline is null on the same
42), and before this rule every BOOM draw held every candidate. A null on
only some of the models still counts against them. A bench host outage, or a sweep past its time limit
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
model keeps most of it. On GIFT-Eval (the owner's 2026-12-26 memorisation
test v2) the memorising lane B king 3ef32578 went from CRPS .285 to .320 /
.516 / .425 under tsmix / tirex / mvmix. Lane D king d71f went from .484 to
.472 / .486 / .521.

- **Copies** (owner 2026-12-28: "implement the original augmentation
  design"; tag `lane-d-aug/2`). After the public half, the eval host makes up
  to `aug_windows` (1000) copies of kept public windows. The parents are
  taken in a block-hash order, one copy each. The transforms are the 12-26
  test's own (`cascade/shared/aug_transforms.py`, its builder verbatim,
  shared with lane B; `docs/LANE_B_V2.md` lists the parameters). Each is
  applied ON ITS OWN to the WHOLE window, history (cut to `max_history`)
  and target together:
  - `tsmix`: Chronos TSMixup. `K = 3`, `Dirichlet(1.5)`, mean-scaled,
    end-aligned. The partners are OTHER kept public windows of the parent's
    SAME dataset (`source` and `family`) and channel count. A partner is
    never the parent's own series and never live pool data.
  - `tirex`: TiRex amplitude modulation `p = .5`, censoring `p = .5`,
    spikes `p = .05`, per channel.
  - `mvmix`: the Chronos-2 multivariatizer, multichannel parents only.

  There is no stacking and no affine map. Each parent tries its families in
  an order seeded by `sha256("lane-d-aug/2:<block hash>:<parent>:order")`
  and keeps the first copy that is changed and scorable. Each family's
  stream is seeded by `...:<parent>:<family>`, so a new block hash gives a
  new copy. An unchanged draw (`tsmix` `k = 1`, `tirex` with no op) is
  redrawn. Levels are taken over the whole window, as on 12-26.

  The previous guard is replaced: an always-on affine map, `mix_live` (1 or
  2 FRESH live `pool_d` partners holding at least 50% of the weight) and a
  random subset of `tirex` / `spikes`. A dry-run on 2026-12-28 showed it
  flattened every lane D model to about .52 geomean. The live partners'
  rationale ("nobody could have trained on them") is not needed by the
  owner's design: a memoriser recalls the parent, and other public series
  of its dataset still disguise it. The trade-off (a memoriser trained to
  UNDO the transforms is no longer bounded) is spelled out in
  `docs/LANE_B_V2.md`. The aug spec (`lane-d-aug-request/2`) therefore no
  longer carries a pool pin or a freshness bound, and the `aug` command's
  `--pool-root` is accepted and unused.

  Copies are built once per settlement from the public half's cached cut
  windows (a missing cut is a refusal, never a second cut). They are
  forecast by every public-scored model (challengers, KING_D, the house) in
  a separate `aug` call. Targets stay on the eval host; the box gets
  per-window scores. Lane D runs fixed weights in our scorer, so twins are
  not withheld: each copy is compared with its own parent.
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
  (`retention_crps`, `edge_retention`; families `all`, `tsmix`, `tirex`,
  `mvmix` since 2026-12-28, until then `mix_live`, `tirex`, `spikes`; the
  record's `tag` is `lane-d-aug/2`). It also writes
  `<state stem>_aug_guard/<boundary>.json` beside the state. `cleared`, every
  signed number, the order and the report and receipt formats are unchanged.
- **Enforce** folds a would-hold fresh clear into the gate's `king_d` LCBs,
  the same way the eval pool guard does. A fresh clear the guard cannot judge
  is `bench_hold`. Held clears are not folded yet. The thresholds are
  provisional, so do not arm enforce until the SOTA retention numbers are in.

**The adaptive augmentation guard** (owner 2026-12-28, "Build this"; design:
"Adaptive augmentation guard: design"). It is SHADOW ONLY and runs on the main
validator only. Nothing it computes reaches a verdict, the gate, a weight, the
signed report or a receipt. The 12-26 guard above stays exactly as it is and
keeps its three public families. The code is
`cascade/shared/aug_registry.py` (registry, plugin loader, salted draw, copy
builder), `cascade/shared/aug_lifecycle.py` (pool lifecycle, surprise check,
monitor, records) and `cascade/validator/lane_d_aug_adaptive.py` (lane D
wiring). Lane B has its own wiring; see `docs/LANE_B_V2.md`.

- **Private transforms.** The transform code is in a private directory,
  `[lane_d] aug_private_dir`. It must be an absolute path, owned by the
  validator user and not writable by group or others. It is never committed
  to this repo, so miners cannot read it. It holds `*.py` plugins, each
  defining `TRANSFORMS`, and a `manifest.json`
  (`cascade-aug-private-manifest/1`) with each transform's citation,
  parameter ranges and entry test. A transform receives the WHOLE window
  (history and target joined) and never the cut. It is therefore one map
  over the whole series, and the truth is the transformed series; the
  level_shift bug class of 2026-12-05 cannot be written. A point missing in
  the input stays missing. A non-finite or unscorable copy is redrawn. With
  `aug_private_dir = ""` nothing runs.
- **Honest panel** (owner 2026-12-28 21:40, "Ok to all"; ~23:10: outside
  foundation models, "Timestral, Chronos-3, Toto2, and others where they can
  run", as a configurable list; `cascade/shared/aug_panel.py`,
  `cascade/shared/aug_honest.py`). Only OUTSIDE foundation models judge a
  transform. The panel is `[lane_d]` / `[lane_b_arch]` `aug_honest_panel`: a
  list of built-in pin names or full pin tables `{name, repo, revision (40
  hex), weights_sha256, runs_on = "lane_d_eval_host" | "lane_b_judge" |
  "offline", arch, context, aliases}`. Default (until the others are
  validated): Chronos-3 (`amazon/chronos-3-large` at the
  `[lane_b_arch.base_model]` pin, runs in the lane B judge image) and
  Timestral-209M (`mistralai/Timestral-209M` rev 9874d252, weights sha256
  1456effb..., `cascade/shared/retest_reference.py`, runs on the lane D
  eval host). Toto2 and others join by adding their pin table once a pin
  and scores are checked. Our kings and
  the house are never honest references: on 12-28 king d71f fell below both
  outside models on 10 disguises, and the house's mean CRPS is ruled by one
  window (ResidentialPower/160 h736, CRPS 62 = 35% of its mean). Every
  statistic is the guard's own per-window clamped log-ratio (`+- log 2`,
  floor 0.5) of the window score `sqrt(crps * mase)`, aggregated by its
  mean; never a mean CRPS.
- **Entry test.** Chronos-3 needs torch >= 2.7, so it runs only in the lane
  B judge image; the entry test is an offline tool step that takes both
  models' scores (`scripts/aug_adaptive_tools.py entry --cut NAME=DIR ...`,
  one directory of score files per public cut; a file counts when its stem
  is a known pinned model's name or alias, `--panel-file` adds pins and
  `--panel` picks the panel; the record keeps every known model that has
  scores, the verdict counts the configured panel only). A transform is
  admitted when the rule holds for EVERY panel model that has scores: on
  every cut, for every pair of panel models scored there, the pair's edge
  moves by at most `aug_entry_edge_move` (0.05) from the parents to the
  copies and the order is not reversed (a model ahead beyond 2 se on the
  parents is not behind beyond 2 se on the copies); each model's own robust
  move agrees across its cuts within `aug_entry_stability` (0.10); and at
  least `aug_entry_min_cuts` (2) cuts carry a panel model,
  `aug_entry_min_full_cuts` (1) of them two or more. A model's
  own move measures difficulty, not fairness, and is not a bar: the
  structure-breaking disguises move both outside models 13-23% and are the
  ones that catch a memoriser. Calibration on the 12-28 scores (cut
  36b222d9 both models, 99dd07ce Timestral): the pair's edge moved at most
  0.036, a model's move agreed across cuts within 0.070; a 0.02 bar would
  reject exactly six structure-breakers. All 21 private transforms pass
  (the private manifest holds the per-transform numbers; their names are
  never published). Chronos-3 holds one
  cut so far; `aug_entry_min_full_cuts = 2` needs one more Chronos-3 scoring
  run in the lane B judge image.
- **Layer 1, the draw.** The salt comes from env `CASCADE_AUG_SALT` (at least
  32 bytes, hex), set from a root-only env file. It is never logged, written
  or sent. Each settlement the box draws `aug_adaptive_draw` (4)
  transforms from the main pool with `HMAC(salt, "lane-d-augx/1:<block
  hash>:draw")`, plus each transform's seed `HMAC(salt, ...:seed:<name>)`.
  It sends the eval host only the names, the seeds and the private
  directory's sha256 (`lane-d-aug-adaptive-request/1`, on the same `aug`
  command after the 12-26 one). The eval host loads the same directory at
  the same path and refuses a different sha256 (`aug_registry_mismatch`). It
  copies up to `aug_adaptive_windows` (600) kept public windows, one copy per
  parent, split evenly over the drawn transforms, then forecasts and scores
  them as the 12-26 copies. An older eval host refuses the spec; the refusal
  is recorded and nothing else changes.
- **Layer 2, the surprise check.** The first assignment of the admitted
  transforms gives main at least `aug_adaptive_draw` (so every draw is
  full), then `aug_heldback_size` (3) to held-back, then up to
  `aug_reserve_size` (6) to the reserve, the rest to main: every size is
  satisfiable (an alert, `budget_short`, when held-back or main is short).
  Held-back copies are NEVER sent live except as one king's one-time
  surprise: the first settlement a KING_D (not the house) is scored with a
  non-empty main draw, the held-back set is copied too and the king's check
  is recorded as sent before the request goes out, so it is never sent to
  that king again, scored or not. The king's edge over the house on the
  held-back copies, compared with its edge on the main copies, is its gap;
  the gaming score is that gap minus Timestral's gap on the same copies
  (the two sets differ in difficulty: on 12-28 Timestral's own gap on
  537b's split was +0.028). At or above `aug_gaming_alert` (0.05) the
  record raises an alert. After a check the used set goes to main and the
  held-back set is refilled from the reserve, but only when the reserve
  holds a full set; otherwise the used set is kept for the next king (it
  was never live) and an alert (`reserve_short`) asks for more admitted
  transforms. With main empty nothing is drawn and the record says why
  (`main_empty`).
- **Layer 3, the monitor.** For each transform the box tracks, per king,
  KING_D's retention against the house (edge on the copies divided by edge
  on the same parents). **Learned**: retention rose by at least
  `aug_learned_rise` (0.25) over the last 3 kings while their live-data edge
  over the house rose by less than 0.02. **Broken**: an outside honest model
  keeps less than `aug_broken_retention` (0.25) of its edge over the house
  (the lane's fixed ruler, never a panel member) on the transform's copies,
  in `aug_broken_settlements` (3) consecutive observations. On lane D the
  outside models are the panel's `runs_on = "lane_d_eval_host"` ones
  (default Timestral-209M): the box sends their pins in the adaptive spec
  (`honest`) and asks for each as one more digest,
  `honest:<name>@<revision[:12]>` (no vault grant), on the adaptive copies;
  the host forecasts it from the pinned Hub snapshot (weights sha256 checked
  before load; a runner exists for `arch = "timestral"` only) and also
  scores the copies' parents (the reply's `parents` rows). An eval host without the snapshot or the `[marketcast]` extra
  refuses it (`forecast_failed: honest_unavailable`); the record then says
  `honest_error` and nothing is ever flagged broken. On 12-28 the outside
  models kept 0.42-1.29 of their edge over the house on every disguise; the
  60-settlement replay never came near the floor (minimum 0.375 on a
  subsample, no streak). A flagged private transform is retired, a reserve
  one replaces it (never a held-back one), and an alert is raised. A flagged public family
  (tsmix / tirex / mvmix, tracked from the 12-26 replies) is only reported
  (`recommend_retire`); retiring it is the owner's `aug_families` change.
  The thresholds are provisional; set them from shadow data.
- **Records.** The pool and its history are in `<state stem>_aug_pool.json`
  (main-only, atomic, mode 600, never overwritten when unreadable). Each
  settlement writes `<state stem>_aug_adaptive/<boundary>.json` with
  per-model, per-transform scores, the king against the house, the surprise
  check, the flags, the events and the per-transform table. Neither file
  holds the salt, and the record leaves the seeds out. Log tags:
  `lane_d_aug_adaptive`, `lane_d_aug_adaptive_surprise`,
  `lane_d_aug_adaptive_status`, `lane_d_aug_adaptive_alert` (WARNING),
  `lane_d_aug_adaptive_off`. The weekly summary line is
  `python -P -m cascade.shared.aug_lifecycle summary <pool json>`.
- **Knobs** (`[lane_d]`, main-only, left out of the judge request):
  `aug_adaptive_mode` (`off` | `shadow`, default `off`), `aug_private_dir`
  (`""`), `aug_adaptive_draw` (4), `aug_adaptive_windows` (600),
  `aug_heldback_size` (3), `aug_reserve_size` (6), `aug_entry_edge_move`
  (0.05), `aug_entry_stability` (0.10), `aug_entry_min_cuts` (2),
  `aug_entry_min_full_cuts` (1), `aug_learned_rise` (0.25),
  `aug_broken_retention` (0.25), `aug_broken_settlements` (3),
  `aug_gaming_alert` (0.05), `aug_honest_panel` (Chronos-3 + Timestral-209M).
  The pool file schema is `cascade-aug-pool/2`
  (the #1150 `/1` was never deployed).

**Adaptive guard tools** (`scripts/aug_adaptive_tools.py`, report-only and
main-only; neither tool ever writes the live pool or a production cache):

- **Replay** (`replay`) shows how the pool changes over past settlements. It
  reads a COPY of a pool file (`--state`; a missing file starts an empty
  pool) and the private directory. The salt comes from `--salt-env`
  (default `CASCADE_AUG_SALT`). Settlements come from the lane D reports
  (`--reports /root/cascade/lane_d_state_reports --from-block B --to-block
  B`, using each report's `gate.block_hash` and `king_before`) or from
  `--block-hashes h1,h2` / `--hashes-file` with `--king`. For each
  settlement it prints one JSON line: the transforms drawn (name, set, seed
  prefix and `settings`, the draw on a fixed probe series), every
  `reserve -> held_back -> main -> retired` transition, alerts and counts.
  With `--records <stem>_aug_adaptive` it feeds the recorded observations
  to the monitor; with `--assume-surprise` and no records, each new king's
  surprise check counts as passed. `--out` writes the replayed pool to a NEW
  file only. Lane B: `--lane lane_b_arch --tag laneb-arch-augx/1`.
- **Scoring** (`prep`, `score`, `retention`). `prep` builds a window set: N
  parents and one copy per parent under every transform, from a lane D
  public-half cut (`--cut-dir/--cut`) or from a pickle of windows
  (`--windows-pkl`, for example lane B candidates; use
  `--min-finite-history 128` for lane B's rule). `score` writes one model's
  CRPS / MASE on the parents and copies through the guard's own
  `score_window` path. Use `--model DIGEST --cache SANDBOX` for a lane D
  model (the eval host's sandboxed prefetch path; never the production
  cache), `--timestral SNAPSHOT`, or `--forecaster pkg.mod:fn` for any
  callable `fn(windows, horizon, context) -> {window_id: (h, 9) | (C, h, 9)}`,
  for example a lane B model inside the lane B judge image. `retention
  --dir OUT --reference NAME` prints each model's per-transform retention
  against the reference (torch-free). On an eval host running an older
  release, put `aug_registry.py`, `aug_transforms.py` and `aug_lifecycle.py`
  in an overlay package `cascade_aug` on `PYTHONPATH`.

Deploy (owner's call; shadow only): (1) the box and the lane D eval host
run a release with this code (the host first, or the box's requests are
refused and recorded); (2) the private directory is copied to the SAME path
on both, mode 700 / 600, root-owned; (3) the salt is in a root-only env file
loaded by the validator's unit (`EnvironmentFile=`), on the box only; (4)
`[lane_d] aug_adaptive_mode = "shadow"` and `aug_private_dir` are set in the
deployed chain.toml. The private transforms add one forecasting pass of
`aug_adaptive_windows` copies per scored model per settlement on the eval
host, plus the held-back copies once per new king.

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

## The disguised public half and the retro chain replay (owner 2026-12-28)

Owner 2026-12-28 ~23:40 UTC: "we need to get rid of the overfitting kings".
`[lane_d] disguise_mode` (`off` by default, main validator only, never
signed; code `cascade/validator/lane_d_disguise.py`, shared rule
`cascade/shared/disguise.py`):

- **The rule.** The public half of a verdict is scored ONLY on disguised
  copies of the kept public windows: the 2026-12-26 families
  (`disguise_families`; default `tsmix` and `tirex`, `mvmix` dropped by the
  owner 2026-12-29), averaged per family, the challenger and its bar paired
  on the same copy. The live half is unchanged. EVERY kept public window
  (~5,000 at /3) gets one copy per family it applies to
  (`disguise_windows_per_family = 0`, the default, owner 2026-12-29 "all
  scored public windows"; > 0 caps it). The copies are built on the eval host
  (parents in the block-hash rank, each copy seeded by the block hash, the
  parent and the family; spec `lane-d-disguise-request/2`, which a pre-fix
  host refuses); the box keeps the same number per
  family (the smallest family's count, at least `disguise_min_per_family`),
  so the mean over the copies is exactly the per-family average.
- **The levels come from the history** (owner 2026-12-29, the
  target-leakage fix, `cascade/shared/aug_transforms.py`): every
  data-dependent level of a transform (the tsmix mean scales, the tirex
  censor quantile and spike std, the mvmix z-score) is computed from the
  window's HISTORY only (a tsmix partner's from its points that land in the
  history), and a draw is redrawn on its history only (a target that breaks
  the public half's rules drops the copy instead). A copy's history is then
  the same whatever the target is. The aug guard (#1149, spec
  `lane-d-aug-request/3`) and the adaptive guard's public transforms use the
  same levels; `levels="whole"` (the 12-26 build) is kept only for the
  offline manifest replay. A private adaptive transform gets the cut only
  when it declares `history_levels` (else it still computes its own levels).
  The LCB is
  the verdict's own two-part cluster bootstrap with every copy in its
  parent's `<source>|<family>` cluster, at `public_weight`. A crown needs
  `LCB >= crown bar` and positive live and public gains, as before.
- **What satellites see (enforce).** The copies are the signed public half:
  in `public.sources[].windows` each copy is `aug|<parent id>|<family>` with
  its parent's draw fields, every parent is dropped as `public_cell_balance`
  (not judged), and `public.rows` are the copies' rows. Released checkers
  (09f19baa) re-derive every verdict from those rows unchanged (no new
  params, the same seed and live rows; without an auditor's public index
  they never re-draw the window list). `extensions.disguise` records the
  counts.
- **Floor diagnostic (record only).** Every judged model and KING_D against
  mistralai/Timestral-209M (`disguise_floor_reference`): on the same copies,
  and with `disguise_floor_live` on the cohorts' live windows (the eval host
  forecasts the pinned Timestral there, `floor_rows`). It never decides a
  crown: the owner's floor waits for live data.
- **Retro chain replay.** At the FIRST `enforce` settlement, once: the crown
  chain is read from the signed reports (the cache
  `<state stem>_disguise/crowns.json`), every chain model is scored on that
  settlement's fresh copies, and the chain is walked from the house: a
  challenger dethrones only if it beats the then-surviving king under the
  rule, with its duel's ORIGINAL signed live rows (a pair that never duelled
  live gets the chained live mean along the actual chain; each step records
  `exact` or `chained`) and its duel's signed crown bar. The surviving king
  becomes KING_D (that swap report fails a released checker's crown rule
  once, `ld_crown`; the next report verifies). Every crowned king with no
  standing crown is burned in the court: slot `uid null`, `burn_reason
  "deregistered"`, the true reason in `extensions.disguise_retro`. The house
  never retakes: no standing crown leaves KING_D in place with its slot
  burned. A king's own non-finite scores fail its crown; a missing reply
  leaves the replay incomplete and it is retried at the next settlement
  (`state.disguise_retro.attempts`).
- **While the retro is pending nothing is duelled or crowned** (dry run
  2026-12-29). Every `enforce` settlement before the retro applies (the
  first, and any retry) duels NOBODY against the king it may depose: the
  queue's selection and the house challenger wait `pending_floor` (unjudged,
  uncharged), and a clear held under the OLD rule (`gate_hold`, e.g. a
  `bench_hold` against the deposed king) goes back to the queue, uncharged,
  instead of being re-gated without a disguised duel (it could otherwise
  crown and skip the swap). The next settlement judges them all afresh, on
  the disguised half, against the survivor. The eval host must run the fixed
  code: it gets `retro_defer` in the judge request and acknowledges it
  (`retro_deferred`); the box refuses a reply without it
  (`public_missing`, retried). A settlement that duels nobody keeps the
  drawn public half (no digest to disguise it for) and the retro and floor
  use their own copies. A re-call at an already-settled boundary scores no
  floor reference and no chain king.
- **Shadow.** Every settlement: the would-be verdicts beside the signed
  ones, the floor diagnostic and the full retro outcome (who would be king,
  who would burn) are logged (`lane_d_disguise*` lines) and written to
  `<state stem>_disguise/<boundary>.json`. Nothing signed, ordered,
  persisted in state or paid changes.

### The duel rule (owner 2026-12-29 ~12:00-13:40 UTC; both lanes identical)

One rule, `cascade/shared/disguise.py`, in lane D and lane B alike:

- **Per-window statistic, Timestral units.** On a disguised copy every
  model's score is `s = sqrt(CRPS * MASE)`; the statistic is
  `x = clip(y_opponent - y_challenger, +-log 2)` with
  `y = min(s / d, 20) - 1` and `d = max(s_T, 0.1 * s_bar)`: `s_T` is
  mistralai/Timestral-209M on the same copy (the pin in
  `cascade/shared/retest_reference.py`, scored on every copy by the eval
  host), and the floor `0.1 * s_bar` (the BARS' score on that copy: KING_D
  and the house; never a challenger or a third entrant, so no entrant can
  move anyone's unit; lane B's `base_floor`) stops a copy Timestral nails
  from turning a hair's difference into a full clip. A copy without a
  finite, positive Timestral score is dropped for every model (never a
  model's fault); Timestral missing altogether is infrastructure (the
  settlement or job is retried).
- **The frozen checker re-derives it exactly.** Lane D signs ENCODED public
  rows: `crps = mase = exp(y)` per model and copy, so the released checker's
  clamped log-ratio (its clamp `+-log(1/window_ratio_floor) = +-log 2`) of
  two rows IS `x`, bit for bit (the box computes every verdict, shadow
  record and retro step through the same arithmetic). The floor's scale is
  the bars' (`real.bars`: KING_D, the cohorts' only bar), the same in shadow,
  in the retro (the surviving king) and in lane B (the job's bar). The
  REAL CRPS / MASE ride `extensions.disguise.real` (`models`, `reference`,
  `window_ids`), and our own audit re-encodes them to the signed rows
  (`ld_disguise`, alert class). Anything that reads `public.rows` of an
  enforce report as CRPS / MASE must read `extensions.disguise.real`
  instead; the box's aug and adaptive guards are handed the real scores.
- **Bar.** `disguise_margin = 0.03` in both lanes, for duels after the flip
  and for the retro. Lane D enforce needs the EFFECTIVE (overlaid) crown bar
  to equal it at every tenure (`d_margin_start = d_margin = disguise_margin`,
  live overlays set 0.03) and `window_ratio_floor = 0.5`; otherwise (and
  when the hidden draw is missing) an enforce settlement HOLDS: nobody is
  duelled (uncharged, the retro deferral's path) and a normal no-duel
  report is signed, so the court keeps being paid (alert
  `lane_d_disguise_hold`; shadow records `enforce_blocker`). Our own
  misconfiguration never burns lane D. Tenure is inherited across a retro swap (the frozen
  checker requires it to continue); moot while the bar is flat.
- **Bar faults.** A copy that KING_D (or the house as a second bar) did not
  score is signed as its loss (`y = 19`): every challenger wins that copy at
  the clip, as lane B blames a bar fault. It never stops the lane; each
  enforce settlement with such copies adds a strike
  (`state.disguise_bar_faults`, alert `lane_d_disguise_bar_fault`). A
  vacate is not signed (a released checker would burn a king change without
  a crown).
- **The public draw (owner 2026-12-31).** `disguise_public_k = k >= 1` draws
  `k` of `disguise_families` per settlement from the boundary block hash
  (`cascade/shared/disguise.py` `public_families`: the lowest
  `sha256("cascade-disguise-public/1:lane_d:<block hash>:<family>")`; public,
  no salt, so a replayer gets the same family); the spec's `families` carry
  the draw and the copy groups follow it. 0 (the default) = every family.
  `disguise_families = []` (hidden groups only) is allowed when
  `disguise_hidden_k >= 1`; a pre-2026-12-31 eval host refuses an empty
  `families` spec, so deploy the host before arming `[]`.
- **Hidden disguises.** Beside `tsmix` and `tirex`, every settlement pools
  several PRIVATE transforms (`disguise_hidden_k`; `cascade/shared/
  disguise_hidden.py`): ONE salted seed per settlement (`CASCADE_AUG_SALT`,
  box only), drawn from the transforms admitted as fair (the honest panel's
  entry test) AND declared history-only (`"history_levels": True`) AND
  passing the registry's load-time leak test. Since the 2027-01-01 review
  that test is END TO END (`aug_registry.target_invariance`): it runs the
  production copy builder (`build_copies` -> `make_copy`, every redraw
  included) on synthetic parents and partners, then again with every target
  substituted, and the eligibility, the attempt decisions and count, the
  generator draws, the partner reads, the record and the kept history must
  all be identical; only the last attempt may differ, keep against drop (a
  target-validity check may drop a copy, never cause a redraw). The old
  single-draw test skipped any trial where a draw failed, so a transform
  whose failures or generator use depended on the target passed it. The
  registry refuses every other transform for a history-level build. The
  builder keeps the same rule across transforms (2027-01-01, both lanes):
  a draw dropped on its target ENDS that parent's copy for the seed and
  uses that transform's slot; it never moves the parent on to the next
  transform (it used to), so neither which transform disguises a parent
  nor any later parent's assignment depends on a target. Only a
  history-determined miss (the transform does not apply, or its draws run
  out) moves on. `aug_registry.target_invariance_set` checks a
  multi-transform build end to end. The public-family builders follow the
  same rule (lane D disguise families and aug guard, lane B `augment`): a
  target drop uses up the slot and never moves on to the next family or
  parent (`aug_registry.builder_invariance`). Fewer eligible transforms than `disguise_hidden_k`
  fails closed (`hidden pool short`), never a smaller draw. In shadow with
  no hidden draw nothing is scored. Accepted risk (owner 2026-12-29): the
  private transform code and the drawn names / seeds live on our own lane D
  eval host, which builds the copies; a rented host's operator could read
  them.
  A hidden copy's id is opaque, `aug|<parent>|h<seed>.<j>`; transform names
  stay on the box and our own eval host. No private dir, no salt or no
  eligible transform is refused (enforce: retried; shadow: nothing
  computed), never replaced by a public-only half.
- **The stratified hidden draw (owner 2026-12-31 / 2027-01-01; default off).**
  `disguise_hidden_strata` lists one slot category per hidden transform,
  exactly `disguise_hidden_k` of them, from `value` (observation / value),
  `temporal` (timing, seasonal, trend), `regime` (regime / adaptation),
  `memory` (memory / response), `blend` (validated blended recipes) and
  `any` (every eligible transform); unknown categories and a wrong length
  are refused by the loader. Each transform's category is a private tag in
  the private manifest (`"disguise_category"` on its entry; absent or
  another value = reachable by an `any` slot only). Each seed shuffles the
  slot-to-category assignment and draws one transform per slot from its
  category, without replacement, from the same `HMAC(salt, block hash)`
  stream (`cascade/shared/aug_registry.py` `hidden_strata_draws`); a
  category with no eligible transform left falls back to `any` (logged on
  the box, counts only). `[]` (the default) is today's uniform draw, byte
  for byte. Box side only: the spec sent to the eval host, the opaque
  labels, the seeds, the 3-seed retro and every signed report, record and
  row keep their shape and never carry a category. Tagging the manifest
  changes the private directory's sha256: sync the box and the eval host's
  copies together, and never between the attempts of an enforce retro
  (`private registry changed mid-retro`).
- **The eligibility pools (owner 2027-01-01, review P0; no-op until the
  manifest is tagged).** A private manifest entry may carry
  `"disguise_pool"`: `"main"`, `"challenge"` or `"reserve"`; absent = `main`.
  The hidden draw of every ordinary duel (uniform or stratified, the
  settlement's seed and the 3-seed retro alike) takes ONLY `main`
  transforms (`cascade/shared/aug_registry.py` `disguise_pool`: admitted,
  history-only and `main`); `challenge` and `reserve` are never drawn, and a
  stratum whose only transforms are held out falls back to `any` inside
  `main`. Any other value puts that transform in no pool (fail closed; the
  box logs the count, never a name), and a `main` pool smaller than
  `disguise_hidden_k` refuses the draw (`hidden pool short`), never a
  smaller k. The shadow lifecycle file (`cascade/shared/aug_lifecycle.py`)
  does not read the tag. Replay: with any tag present the hidden spec
  carries `"pool": {"rule": "main-only/1", "commitment"}` (a salted HMAC of
  the lane, the registry sha256 and the sorted main names), the
  per-settlement disguise record keeps it as `hidden_pool`, and it folds
  into the retro's `draw_commitment` (a re-draw under another pool is
  visible); the eval host refuses (`aug_pool_mismatch`) a spec under that
  rule that names a transform its own sha-identical manifest does not tag
  `main`. An untagged manifest: no `pool` key, every spec and commitment
  byte for byte as before. No pool name, membership or size is in a signed
  report, row or log. Tagging changes the private directory's sha256: the
  same synchronized box + eval host swap as the categories, never mid-retro.
- **Crown integrity (owner 2027-01-01; every mechanism off by default).**
  `[lane_d.integrity]` (`cascade/shared/crown_integrity.py`; identical keys
  in `[lane_b_arch.integrity]`). Five mechanisms, each `*_mode` = `off` |
  `shadow` | `enforce` with its own activation settlement `*_from` (enforce
  acts only at settlements `>= *_from`, shadow before it: every replay
  re-derives the same disposition from the config, the signed rows and the
  draw the box records):
  - **coverage**: per verdict copy group at least `min_retained` kept
    copies, `min_parents` distinct parents, `min_clusters` dataset clusters
    (`source|family`), and `min_bands` horizon bands over the half ->
    INCONCLUSIVE (the draw's shortfall, never the entry's);
  - **exposure**: no source / cluster holds more than
    `max_source_copy_share` / `max_cluster_copy_share` of the kept copies or
    distinct parents -> INCONCLUSIVE;
  - **lofo**: the combined statistic with each copy group left out in turn
    (the verdict's own max-T over the whole cohort, live half kept, B 2000):
    a POINT REVERSAL (the point <= 0 or below the bar) takes
    `lofo_point_action`, a CONFIDENCE-ONLY failure (point >= bar, LCB < bar)
    `lofo_confidence_action`, an LCB drop above `lofo_max_drop_frac` of the
    full LCB (0 = off) `lofo_drop_action`; the failing groups are IMPLICATED;
  - **advantage**: no source / cluster (`live|<source>`, `<source>|<family>`)
    contributes more than `max_source_edge_share` / `max_cluster_edge_share`
    of the combined point edge -> `advantage_action`;
  - **real_guard** (lane D only; lane B enforces the guard with its own
    `disguise_real_guard`): the #1166 real-data guard ENFORCED through this
    path: `disguise_real_guard = "shadow"` computes it, `real_guard_mode =
    "enforce"` (from `real_guard_from`) makes a clearing verdict's
    `would_block` a BLOCK (a folded gate regression); an unscored guard of an
    enforced verdict is INCONCLUSIVE; too few clusters is never a block.
    **Fail closed (go/no-go 2027-01-01):** the guard's status is read
    through an allow-list (`crown_integrity.REAL_GUARD_DECIDED`): `judged`
    decides by its LCB (a judged record without a finite LCB / boolean
    `would_block` is INCONCLUSIVE), `too_few` passes (an open owner
    decision), and EVERY other status (`no_raw_parents`,
    `reference_unscored`, `unscored`, `error`, absent, any later one) is
    INCONCLUSIVE: a signed `bench_hold` re-queue, uncharged, the
    `inconclusive_cap`-th a block. The same allow-list reading applies to
    every mechanism: an absent, empty, key-missing or non-finite exposure /
    LOFO / advantage record is NOT COMPUTED (INCONCLUSIVE), never a pass and
    never a charged block (an empty advantage record was charged as
    `advantage_action` before); a confirmation without a finite LCB / point
    is unavailable (`confirm_unavailable_action`), not failed; an absent or
    unknown action under enforce is INCONCLUSIVE;
  - **confirm**: with `confirm_mode` on, every settlement's hidden spec
    carries ONE more seed (`confirm_seed`, `confirm_k` main transforms under
    the HMAC tag `cascade-disguise-confirm/1`), forecast by the eval host in
    the same request for the same pinned digests. **The confirmation is
    ADDITIONAL evidence, never carved out of the verdict** (owner
    2027-01-01, #1175 follow-up; it replaces the reserved `confirm_share`,
    which took 25% of the verdict's public parents away, even in shadow;
    `confirm_share` is now refused by name). Its parents are the draw's
    SPARE public windows (`crown_integrity.spare_ids`, rule `spare/1`): the
    drawn windows the keep rule left out (`public_cell_balance`), none of a
    series any kept window holds, one per series, ranked by
    `sha256(block hash | confirm tag | window id)`, the first
    `confirm_max_parents` (default 4000; 0 = all), minus the data-rule drops.
    The rule reads the draw's metadata only (never a target, model or
    score), so the box re-derives it from the signed `public` block and the
    eval host from its request (`confirm_parents: {rule, n}` in the disguise
    spec): no cherry-picking, and an infra retry re-runs the same draw. The
    eval host builds the verdict seeds on the kept cut exactly as with the
    confirmation off and the confirmation seed on those spare windows only
    (it reads just those series; a failed read builds no confirmation
    copies and is not cached). The box selects the verdict's copies with
    the confirmation's rows ignored (the verdict's copies, parents, groups,
    rows and LCB are byte for byte the confirmation-off ones, w_hz
    `test_u_confirm_on_keeps_*`) and gathers the confirmation's copies apart,
    refusing the whole confirmation if any of its copies sits on another
    parent. The groups reusing an implicated transform are left out, the
    rest equalised. A crown that needs confirmation must clear the bar on it
    (its result stands); one that cannot be evaluated (no spare window, a
    host without the code, fewer than `confirm_min_groups` x
    `confirm_min_per_group`) takes `confirm_unavailable_action`
    (inconclusive: a signed `bench_hold`, re-queued) and NEVER shrinks the
    verdict. The record carries `parents`, `verdict_overlap` and
    `series_overlap` (both 0 by construction).
    Capacity (the rule run on the signed reports 9837000-9846900): the draw
    is 10,000 windows (5,000 per source), the kept cut 5,000;
    GiftEvalPretrain is SHORT of its keep quota every settlement (~4,284
    survive the data rules, all kept), so every usable spare window is
    RMISC: 3,454-3,737 metadata-spare windows (the rest GiftEvalPretrain
    data-rule drops), 2,740-3,035 usable parents (8-10 datasets, the three
    bands ~evenly). At `confirm_k = 4` that is ~685-758 copies per group
    (one per parent per seed; the verdict's live groups are 811), at
    `confirm_k = 3` ~913-1,000, against the locked 2 x 100: enough. (A
    3,000 cap would keep only 2,375-2,437: hence the 4,000 default.) Note the mix: the verdict's half is ~0.87
    GiftEvalPretrain, the confirmation's 100% RMISC (a different population;
    a GiftEvalPretrain confirmation needs a second draw from that index).
    There is no spare window INSIDE the kept cut at the live
    `disguise_hidden_k = 6` (6 x 1,000 wanted from 5,000 parents: the
    verdict's hidden seed takes every parent).
    Cost (derived from the 2027-01-01 02:44 / 02:47 replies): ~2,740-3,035
    extra copies per scored model per settlement: KING_D 3e6e77db at 26
    copies/s ~1.8 GPU-min, Timestral at 42/s ~1.2 GPU-min, each judged
    challenger ~1.8 GPU-min (about 3 GPU-min per settlement with no
    challenger); plus one eval-host read of the ~3,000 spare RMISC series and
    ~40 s of copy build, once per settlement (cached with the copies).
  Every mechanism `enforce` needs `validation_sha256` (the sha256 of the
  passed GPU validation report, `scripts/integrity_validation_eval.py`): no
  enforce boundary without one. Default thresholds (the held-out backtest,
  locked 2027-01-01T00:54Z): coverage 200 / 200 / 5, exposure 0.9 source
  (lane D's public half is ~0.87 gift_eval_pretrain by construction) / 0.2
  cluster, advantage 1.0 source / 0.35 cluster, LOFO point and confidence ->
  confirm. Precedence inconclusive > block > confirm > pass; only enforced
  mechanisms act. **Satellite-safe enforcement** (the frozen 09f19baa /
  890fe6d1 / 0445a442 checkers, w_hz `test_u_*`): a BLOCK joins the gate as a
  folded king_d regression (`merge_into_gate`, the aug / eval-pool guard's
  path: a signed `gate_regression`, a judged loss); an INCONCLUSIVE clear is
  a signed `bench_hold` with the entry re-queued `pending` (judged afresh,
  a new draw, at the next settlement; `integrity_holds` counted, the
  `inconclusive_cap`-th a block). A block the gate cannot sign (no bench)
  holds and stays a block at the hold's re-gate (`integrity_block`). The
  confirmation is never a signed group (the signed rows are seed 0's).
  Records: `<state>_disguise/integrity-<boundary>.json` (unsigned); lines
  `lane_d_integrity`. The reasons (hidden group labels, per-group counts)
  never leave those records: the signed gate result carries no free text
  (`outcome`, `lcb`, `blocked_by` reference names), the entries a typed
  `status` / `reason`, and `status/lane_d.json` neither (owner 2027-01-01,
  leak fix: `test_u_integrity_actions_write_no_hidden_label_*`; the report's
  only label carriers stay the disguise's own public rows and
  `extensions.disguise`). An untagged / absent table: the reports byte for byte
  as before (tested). Operational failures (the failure table
  `crown_integrity.FAILURES`): eval host unreachable, pod infra, the
  reference, a registry mismatch and a short pool are RETRIED (ours, the
  settlement is refused and re-run on the same draw); an enforced check that
  cannot be computed is INCONCLUSIVE; a confirmation that ran and did not
  clear is CHARGED (a block). Nothing falls through to a pass. Also recorded
  (record only): `coverage` (always) and `lofo` (only with a `[lane_d.integrity]`
  table, the box heap budget) in the per-settlement record, lines
  `lane_d_disguise_coverage` / `lane_d_disguise_lofo`; cascade-ops
  `disguise_coverage`. Box cost (measured, live sizes): LOFO 0.75 s CPU /
  5 MB per near cohort, the confirmation statistic 0.12 s / 20 MB.
- **Counts and GPU.** Every group (each public family and each hidden
  transform) holds the same number of copies, `disguise_windows_per_family`
  (default 1,000, owner 2026-12-29 ~13:40; the parents in the block-hash
  rank, the same windows for every model), so the pooled mean is the
  average over the groups. Disguise replies are cached on the box per
  (digest, context, copies key), so a retried settlement never forecasts a
  model twice and a crash recovery re-builds the same report.
- **Real-data guard** (owner 2026-12-31, G1 "self-consistency against
  Timestral"; `[lane_d] disguise_real_guard`, default `"off"`; `"shadow"`
  only as `disguise_real_guard`: lane D enforces it through `[lane_d.integrity]
  real_guard_mode` (owner 2027-01-01, a folded gate regression, above); the
  knob itself refuses `"enforce"`, because the frozen 09f19baa checker
  re-derives every cleared verdict, gate outcome and crown from signed data
  and a block after a clear would fail it on the other validators). On up
  to `disguise_real_guard_k` (1000) real public parents of the verdict's
  seed 0 copies, first in the block hash's parent rank, every judged model
  AND KING_D is measured against ITSELF with Timestral as the yardstick:
  `delta(p)` = its mean edge over Timestral on `p`'s copies minus its edge
  over Timestral on `p` itself, the edge being the duel's own unit
  (`clip(y_T - y, +-log 2)`, `y = min(s / max(s_T, 0.1 s), 20) - 1`,
  `y_T = 0`; the model's own non-finite score on a raw parent is its loss,
  `-log 2`; only a missing row or an unusable Timestral score drops a
  parent). It would block iff the one-sided LCB (alpha 0.05; the public
  half's cluster draw on the linear scale, each parent in the raw public
  window's own `<source>|<family>`) of `mean delta` exceeds
  `disguise_real_guard_tau` (0.05). Fewer than
  `REAL_GUARD_MIN_CLUSTERS` (10) distinct clusters (lane D has no public
  cluster floor of its own) or fewer than 2 parents is `too_few`, never a
  would-block. KING_D's numbers (`king: true`) are record-only calibration
  for tau and never decide anything; in lane D nothing does (shadow).
  What it cannot catch: a model BOTH tuned to the disguises AND memorising
  the raw public windows keeps `delta` small; only a live check (the live
  half) can catch that. How: the
  settlement's spec carries `real_guard_k` (never the retro's pinned spec);
  the eval host adds those parents AS THEY ARE (`aug|<parent>|raw`, their
  whole history and target, so the score is exactly the public half's; built
  per call from the public half's cut, never cached with the copies, and a
  failure to build them only leaves them out, never the reply); only
  Timestral's call scores them (every other model's call names its copy
  groups in `score_groups`), and a model's own score on a raw parent is its
  real public score. Recorded in `<state stem>_disguise/<boundary>.json`
  (`real_guard`) and logged per model (`ld_real_guard ... n= delta= lcb=
  tau= would_block=`); the signed report, the copies' rows and the verdicts
  are unchanged, and `off` asks and records nothing. The keys stay out of
  the judge request (`_JUDGE_SKIP_FIELDS`). Extra eval-host cost: Timestral
  on up to `k` more windows per settlement (~0.03 s each on the 4090).
  Code: `cascade/validator/lane_d_real_guard.py` and
  `cascade/shared/disguise_real_guard.py`, imported only when the guard is
  on, so `off` compiles and allocates nothing new in the box's settlement
  step (the W-E2E box heap budget).
- **The retro.** On `disguise_retro_seeds = 3` seeds, each seed = the public
  copies + that seed's hidden draw; a crown stands only on a majority
  (`>= 2/3`). After the flip, one seed per settlement.
  - **Pinned and resumable** (re-audit N3): the retro's copies are pinned to
    its first boundary (its draws, block hash and 3-seed spec, fresh there;
    `<state stem>_disguise/retro_pin.json`). Each settlement scores what is
    missing in chunks of `disguise_retro_chunk_groups` (4) copy groups per
    eval-host call and at most `disguise_retro_step_seconds` (2400) of
    eval-host time per step, lock waits included; a call that would overrun
    the budget is never started. Every reply is cached on the box per
    (digest, copies key, code version) (`retro_replies/`), so nothing is
    scored twice. The replay runs once everything is scored, and lane D
    duels stay deferred while it is pending. If the eval host loses the
    pinned cut, the retro re-pins on fresh copies (alerted); it never mixes
    two copy sets.
  - Judged members are never asked for the retro's seeds: only the chain
    models and Timestral are.
  - The private registry is frozen for the retro: its sha256 is pinned in the
    signed run record with a draw commitment per attempt, and a changed
    registry is refused.
  - The surviving king's unscored copies are its loss. A chained live half
    carries the chain's own sampling variance (each duel's windows clustered
    by source).
  - Infrastructure leaves the replay incomplete, is alerted every time
    (`lane_d_disguise_retro_stuck`) and never fails a crown. That covers an
    unreadable crown report, crowns without a house genesis, a miner KING_D
    with no crown chain, KING_D off the chain, a registry change and nothing
    pinned yet.
  - A retro never stalls forever and never fails a crown for a cause that is
    not the king's own (coordinator policy 2026-12-29). A chain king the eval
    host keeps failing to score (a non-miner code), or recorded absent (no
    armed context), adds a try per step; past `disguise_retro_max_attempts`
    (8) it is UNSCORABLE and keeps its original verdict (CRIT alert), and the
    replay goes on. Infrastructure re-pins fresh copies after 2 failures in a
    row and, past the cap, completes the retro with every original verdict.
    A house KING_D with no crown chain completes at once (nothing to
    replay). Only a king's own fault (malformed / non-finite output on the
    copies) fails its crown; an ingest refusal under TODAY's contract is not
    (its crown was under its own rules): retried, kept past the cap.
  - Each step asks the reference first and the kings that failed before
    last, stops a king at its first failure, and never asks a kept king
    again, so one failing or slow king (a transport timeout counts a try)
    cannot starve the others. A lost cut (`aug_no_cut`) is an infra try and
    re-pins. Scoring progress resets the infra streak, and the infra total
    only while the run has never re-pinned. A step that scored nothing new
    is infra, never progress. A king is skipped only on its run's own tries;
    the box's failure file only orders the asks.
  - Re-pins are capped at 2 per run; past that the retro completes with
    every original verdict. A mode change (shadow to enforce) starts a fresh
    run: new copies, no carried replies or failure file.
  - **The wall** (`disguise_retro_max_boundaries`, 4 settlements, about
    12 h): whatever the counters say, a retro is decided within 4
    settlements of its first. At the wall every undecided crown keeps its
    original verdict, nothing burns, the lane un-holds, and a CRIT
    `lane_d_disguise_retro_stuck cause=wall` is logged. A step whose scoring
    completed on the wall settlement is replayed, not discarded.
  - **Measured work (owner 2026-12-30, reaudit 1159e M4 and M1 residual).**
    Each step records its measured work beside the state (`retro_work.json`:
    chunk calls left, measured seconds per COMPLETED call (a fast failure never
    makes the work look short; audit 1163 B3), calls scored that step). Past
    the wall, a run that is making steady progress (its last step scored
    something and it never re-pinned its copies) and whose measured remaining
    work fits before TWICE the wall is not walled yet
    (`lane_d_disguise_retro_wall_extended`), so an honest slow eval host is
    not walled into the status quo; a stuck or churning run still is, and
    nothing waits past twice the wall. At the wall, a step the measured work
    says cannot complete is not run at all (nothing is spent on a step that
    would be discarded; `skipped = "wall"`).
  - The signed `extensions["disguise_retro"]` carries the run record's
    documented keys only (`RETRO_EXTENSION_KEYS`: all public boundaries,
    pins, counts and the draw commitment; recovery restores the record from
    it).
  - The eval host serves the pinned public cut to a retro king at any armed
    context. The cut windows do not depend on the context, so a past king
    at a context nothing judged at the pin boundary is still scored. The wall is the
    run's own list of settlements, kept apart from every counter, so no
    counter reset or re-pin extends it.
  - A step whose challenger or king is unscorable keeps its original verdict.
    So a crown judged against a kept king also stands unscored: the status
    quo, by policy.
  - The shadow retro runs once, then every `disguise_retro_shadow_every`
    settlements when > 0. Every past run record schema is accepted, so a
    schema bump never re-runs an applied retro.
- **For auditors.** A slot `uid null` / `burn_reason "deregistered"` after
  the flip is a retro burn (the true reason is in
  `extensions.disguise_retro`); an auditor that passes the metagraph `uid_of`
  to a released checker sees `ld_court` while that king is still registered.

### The flip (owner's change; both lanes)

1. Release with the fixes: the lane D eval host first (copy builder,
   `lane-d-disguise-request/3` with the hidden draws / `lane-d-aug-request/3`,
   the retro deferral, the private dir in the same path, history-only
   plugins), then the box. Shadow first.
2. Lane D: set `[lane_d] disguise_mode = "enforce"`. The first enforce
   settlement defers every duel, runs the retro once and applies it (swap
   report: `ld_crown` on satellites for that report only). From the next
   settlement the queue (and any dropped held clear) is judged against the
   survivor on the disguised half.
3. Lane B, in the SAME change: set `[lane_b_arch] disguise_mode = "enforce"`
   and KEEP `judging_paused = true`. The retro runs at the next boundary
   (exempt from the pause), the following fold restores the survivor; only
   then clear `judging_paused` (docs/LANE_B_V2.md "The flip"), so no queued
   job runs against the reference before the retro.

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

### Report privacy (owner 2027-01-01; `[lane_d] report_privacy_from_block`, default 0 = off)

From the activation settlement on (reports signed before it are never
touched), the main validator's published signed report
(`lane-d/reports/lane_d_report_<b>.json`) carries no hidden-disguise grouping
and no diagnostic score beyond what public verification needs
(`cascade/validator/lane_d_privacy.py`). It is applied to the assembled
report right before signing, after every verdict, gate, court and pay value
is computed.

- **Opaque copy ids.** A hidden copy's id `aug|<parent>|h<seed>.<j>` becomes
  `aug|<parent>|hx<16 hex>`: an HMAC-SHA256 of the private salt, the
  boundary, the boundary block hash and the copy. It is salted per settlement
  and per copy, so no token links two copies of one transform, or one parent
  or transform across settlements; every opaque id has one form and length,
  and copies sit in their parents' order (a signed half holds at most one
  hidden copy per parent: the eval host's builder). The renaming never
  reorders a list (refused, fail closed, otherwise), so every number a
  satellite re-derives is bit-identical. Public-family copies (`tsmix`,
  `tirex`) keep their names.
- **Extensions: private by default.** Only the listed extensions reach the
  report (`PUBLIC_EXTENSIONS`; inside `disguise` the rule, the encoding and
  the counts: `families` = the public families, `hidden` = `{groups,
  per_group}`; `disguise_retro` without its per-hidden-group gains). The real
  per-copy CRPS / MASE behind the encoded rows, the per-hidden-group fields
  and any extension not on the list go to the private sidecar.
- **The private sidecar** `<state dir>/lane_d_state_private/lane_d_private_<b>.json`
  (dir 0700, file 0600, root only, never published): the moved fields, the
  opaque-to-internal id map and the signed public rows' sha256. Its sha256 is
  signed in the report (`extensions.report_privacy.sidecar_sha256`). It is
  written before the report, a re-call at a settled boundary writes the same
  bytes (an existing file that differs is refused), and it is kept as long as
  the reports (the validator never deletes either).

What stays verifiable by anyone (a satellite, the public): the signature, the
signed rows and their sha256, and the replay of every verdict, the gate, the
court and the pay from the signed rows, exactly as before (the frozen
checkers 09f19baa / 890fe6d1 / 0445a442 pay these reports as the unredacted
ones). What the owner or an auditor holding the sidecar verifies:

```
python -P -m cascade.validator.lane_d_privacy verify --report lane_d_report_<b>.json \
    --state /root/cascade/lane_d_state.json            # or --sidecar <path>
# --tokens also re-derives every opaque token (CASCADE_AUG_SALT in the env)
```

It checks the signed commitment, the id map against the signed copies, and
re-runs the encoding check (the signed encoded rows are the sidecar's real
scores encoded) on the sidecar. What a reader can no longer do from the
report alone: group copies by hidden transform, or read the raw per-copy
reference and model scores. Each copy's public parent and its encoded score
per judged model stay signed (they are the consensus rows).

### Missing-history mask (owner 2027-01-02; `[lane_d] history_mask_from_block`, default 0 = off)

The live pool (`pool_d`) fills a missing point inside a stored history by
linear interpolation between its real neighbours (past data only; a target
with any gap is refused, `target_gap`, and stays refused). The filled values
used to reach the model as if observed. With the mask:

- **The builder** (`pool_d_build --history-mask`, box-local builder arg) also
  writes `hmask.npz`: per series with filled points, their `[start, stop)`
  runs over its `hist.npz` row (int32, encoding `missing-runs/1`), bound by
  its sha256 in `metadata.json` (`history_mask`), as `clk.npz` is. It rides in
  the targets tar (box side) and is re-joined with it. `hist.npz` / `tgt.npz`
  are the same bytes with or without the flag. Without the flag nothing is
  written: the snapshot is byte for byte as before.
- **The live forecast input.** From the settlement at boundary >=
  `history_mask_from_block` (> 0), each live window's forecast history carries
  its filled points as missing (NaN), and the lane D scorer masks them exactly
  as it masks a NaN on the public half (`cascade.eval.pad_mask.observed_context`
  via `lane_d_scorer.observed_rows`: filled with 0 and unobserved in the
  scaler and in the pyramid's patch mask; a patch more than half missing is
  masked whole). A window whose last 32 points would all be missing keeps its
  filled input (`kept_filled`, counted), so no forecast is ever refused for
  lack of an observed point. The channel pick is made on the unmasked windows.
  The scoring side (targets, the MASE scale, eligibility, the draw) is
  unchanged, and so is the signed report's shape: only the live rows' numbers
  move. A snapshot without `hmask.npz` masks nothing.
- **The eval host.** The box sends `"history_mask": true` in the settle
  request only while the knob is active (absent otherwise, the request byte
  for byte as before) and refuses a reply without the echoed counts
  (`{masked, kept_filled, missing_points}`): an eval host on an older release
  would ignore the flag and forecast the filled history, so the settlement
  retries instead. The box and its eval hosts must run this release before
  the block.
- **Release-only.** Never an overlay (`netconfig_bounds`), left out of the
  judge record; only the main validator judges lane D, and every released
  satellite checker (09f19baa / 890fe6d1 / 0445a442) pays a masked report as an
  unmasked one (`tests/accept/w_hz/test_lane_d_history_mask.py`).

Rollback: set `history_mask_from_block = 0` (or remove it) in the deployed
`chain.toml` and restart the validator at a boundary; the next settlement's
forecast inputs are the filled histories again. Dropping `--history-mask` from
the builder args is independent (snapshots without `hmask.npz` mask nothing);
keep it while any pinned snapshot an open entry can still be judged on carries
the file, or the knob simply has nothing to mask on the older ones.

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
