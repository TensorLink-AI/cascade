# Lane B v2 — Track A (`arch`)

**Live status:** live on mainnet since block 9,723,600 via signed overlay
seq 14 (lane B's only slot is `arch`, share 0.35, paid to its holder
indefinitely). The repo template's `enabled = false` and the DRAFT overlay
wording below are historical. Entry is via the signed intake
(`https://submissions.cascadesub.net/v1/lane-b-arch/{submit,ready,queue}`); the
agent guide is [llms-model-design.txt](../cascade/website/llms-model-design.txt).

Lane B v2 judges miner **model code**: a small Python package built from the
repo's own `cascade_pyramid` MoE blocks, plus `weights.safetensors` and
`config.json`. One lane B slot (`["arch"]`), pure king of the hill. The code is
in `cascade/laneb_arch/`. **It is OFF by default**: nothing runs unless the
validator's `laneb_arch.toml` sets `enabled = true`, and the fold refuses while
`[lane_b]` is not the one-slot layout the frozen satellite checker pays
(`arch_slot_problems`).

## Encrypted uploads (owner 2026-12-26)

A lane B entry (6c976064) was copied out of the vault bucket
`cascade-lane-d-vault` (`lane-b-arch/<hotkey>/<digest>/`) before it was
judged. The bucket had only Hippius server-side encryption, so anyone with
the vault's S3 key, or Hippius itself, could read the plaintext. Every file a
miner uploads is now sealed to the validator's X25519 entry key
(`cascade/shared/entry_crypt.py`, scheme `cascade-entry/1`, the same scheme
as lane D: [LANE_D.md](LANE_D.md#uploads-are-encrypted-to-the-validator-owner-2026-12-26)).

- **Miner side.** `cascade lane-b arch-submit <intake> <entry_dir>` checks
  every file against `entry.json` and encrypts each one (`model/*.py`,
  `config.json`, `weights.safetensors`) to `[lane_d_ops] entry_pubkey` from
  `chain.toml` (`cascade entry-key` prints it). It signs the submit with
  `X-Entry-Encryption: cascade-entry/1:<key id>` and uploads the sealed
  copies through the grants. Ready and the reveal commitment are unchanged.
- **Unchanged:** `entry.json` (the intake writes it from the signed submit
  body; it holds only hashes, sizes, the format, the context and the side
  inputs), the digest and the commitment. All of them are over the plaintext.
- **Intake.** A new submit without the header is refused with
  `encryption_required`, which tells the miner to update the CLI. A submit
  sealed to another key is refused with `entry_key_mismatch`. The grants and
  the ready size check use the sealed sizes. At ready the intake reads each
  object's 76-byte header (`not_encrypted`). The lane B intake holds no
  private key and reads no uploaded file.
- **Validator.** The vault adapter decrypts on fetch into the box cache with
  `$CASCADE_ENTRY_KEY_FILE` and re-hashes the plaintext exactly as before, so
  judge pods get the same plaintext entry as before. A file that does not
  decrypt (`decrypt_failed` / `wrong_entry_key`) leaves
  `<work-dir>/entries/<digest>.refused.json` and is never downloaded again.
  A missing box key is `entry_key_unavailable` and is retried.
- **Publication.** The king is published decrypted (king_publish reads the
  vault through the same adapter, so the publish job needs
  `CASCADE_ENTRY_KEY_FILE`).
- **Cutover.** Entries submitted before the deploy carry no `sealed` field in
  the intake queue. They stay plaintext and keep working, and objects
  without the envelope magic pass through. `[lane_d_ops]
  allow_plaintext_uploads = true` (main-only, default false) is the
  emergency override. With no `entry_pubkey` configured the intake refuses
  every new submit (`entry_key_unconfigured`).
- **Operator commands.** `python -P -m cascade.shared.entry_crypt keygen
  --out PATH` writes a key file with mode 0600 and prints only the public
  key and key id. The same module has `public-key`, `inspect FILE`,
  `encrypt` and `decrypt --key PATH SRC DST`.

## How an entry is judged

Each job runs on an on-demand GPU judge pod: rented bare, credential-free, its
code proven by a handshake (git HEAD + package hash = the box's release
tree). Miner code only runs inside the sandbox (namespaces, chroot, nobody,
seccomp, cgroup caps).

- **Windows like lane D.** Lane B draws its own fresh live windows from the
  lane D live pool, or from lane B's own pool when one is configured (one
  window per series per job). Each window has its own GIFT band horizon,
  except that lane B's short band is shorter (see
  [Live windows](#live-windows-owner-2026-12-28)). A public half is drawn as
  well (below). A multichannel
  live-pool panel is one `(C, L)` window: one joint forecast over the channels,
  scored per channel, then averaged (`cascade.shared.lane_d_panels`).
- **Public half from the benchmark suites (owner 2026-12-23).** With
  `public_suites = ["gift", "boom", "time", "fev"]` in `laneb_arch.toml`,
  the public half is a rotating draw from the benchmark suites themselves
  (GIFT-Eval, BOOM, TIME, fev-bench at the bench gate's pinned revisions)
  instead of lane D's pretraining-corpus draw (GiftEvalPretrain + RMISC),
  where an entry that shipped its own weights scored near-perfect
  (memorisation). Each settlement's boundary block hash seeds the draw
  (`cascade.laneb_arch.bench_public`): ONE suite per settlement (owner
  2026-12-24 "rotate between the 4", like lane D's bench gate), picked
  uniformly from `sha256("laneb-arch-bench/1:suite:<block hash>")`, supplies
  all `public_windows`, spread evenly over its datasets (lane D's even
  split), one window per series with a GIFT band `h` and a uniform cut after
  128 history points. It draws twice that, so windows dropped by the data
  rules are replaced from its next windows in the keep rank. Every configured
  suite's data is checked every settlement (fail closed); the dispatcher's
  `public=bench` log line names the drawn suite. Windows are built
  by lane D's public window rule (history before the cut, NaN masked, channel
  pick at `max_channels`) and clustered by `<suite>|<dataset>`. The public
  guard, the combined statistic, the band rules and the signed row / report
  format are unchanged. The eval host reads its pinned copy under
  `public_bench_root` (default `/data/bench`) with pyarrow. A suite that is
  missing, incomplete or not at a pinned revision makes the host request fail
  as infra (retried, never charged). Without `public_suites`, the public half
  is lane D's public draw, as before.
- **Public half from lane D's public eval (owner 2026-12-29 ~07:45, "move lane
  B's whole public scoring to GIFT/rmisc").** `public_source = "lane_d_cut"`
  (with `public_suites = []`; default `"bench"` = the two rules above). See
  [Public source: the lane D cut](#public-source-the-lane-d-cut-owner-2026-12-29).
- **Base-model score.** The per-window gain is the CRPS gain in units of a
  pinned base model's CRPS (`statistic = "base_skill"`). The base model
  (Chronos-3 large) runs in its own pinned runtime image, never in the judge
  environment.
- **Verdict.** The LCB is the **combined** two-part cluster-bootstrap
  statistic `(1 - w) · live + w · public`, `w = public_weight` (**0.8**
  since 2026-12-22 08:18 UTC, matching lane D's seq 18; 0.75 from
  2026-12-12). An entry passes iff:
  - the combined LCB is at least `[lane_b] gain_margin` (0.03);
  - the combined point gain is positive;
  - the public half's own LCB is at least `-tau_public`;
  - the **live** half's own LCB is at least `-live_guard_tau` (0.01;
    `laneb_arch.toml`, main-only, since 2026-12-26). A large public-benchmark
    gain that comes with a live loss is the sign of training on the public
    series, so it never passes, whatever the combined LCB says. `< 0` = off.

  `public_weight = 0` is the earlier live-only rule. Rows carry `target_lcb`
  (the combined LCB), `live_lcb` and `public_weight`.
- **Multiple-testing correction for crowns (owner 2026-12-31, "lets add
  it"; lane B only).** Each challenger is judged in its own duel, so with
  many challengers in one settlement one of them can clear the bar by luck.
  (Lane D uses max-T across its cohort; lane B cannot, since every job draws
  its own windows.) The crown LCB (the combined LCB that must clear the bar,
  in the disguise duel and the plain path alike, the live-only rule
  included) is taken at `alpha_eff = alpha / m`, with `m = min(
  multiplicity_cap, the counted distinct hotkeys among the challenger jobs
  planned for that settlement boundary)` and `m >= 1`. `multiplicity_cap = 1`
  (default) is off: no record field, byte-identical rows. The owner's armed
  value is 10. The range is 1..20, and the config is refused unless the
  signed `bootstrap_B x alpha / cap >= 10` (enough bootstrap replicates
  beyond the stricter quantile: 10000 x 0.05 / 20 = 25 today). The validator
  checks this at startup, and every plan re-checks it against the terms in
  force.

  **Who is counted** (`service.multiplicity_count`, audit of #1167; the
  owner's choice is hotkeys, not coldkeys). A hotkey is not counted when any
  of these holds:
  - it is the sitting lane B king's hotkey, or a hotkey under the king's
    coldkey (the metagraph's coldkey or one the ledger recorded for it);
  - it is not registered (no UID) in the metagraph read at plan time;
  - its entry is refused before judging. The dispatcher runs the same
    artifact check `run_job` runs, before the lane B lock, for the
    candidates only and only when armed. A refused checkpoint is not
    counted. The result is kept in the boundary's `artifact.CheckCache`, keyed
    by the entry digest, its path and every file's size, mtime, ctime and
    inode. `run_job` reuses it, so no entry is hashed twice. Any change to
    the files since the plan misses the cache, and the entry is re-hashed
    and re-checked. Lineage refusals and floors waits are never planned, so they
    are never counted;
  - it had a faulted challenger job (a refused checkpoint, or a charged loss
    with an `entry_fault:` row) in the last 8 boundaries. These are the 8
    newest settlements the ledger holds before this one
    (`service.FAULT_LOOKBACK`, a constant, not a knob).

  Excluded jobs are still judged and get the boundary's `m`. The job record
  lists the excluded counts by reason.

  **Remaining exposure.** Someone who wants `m` high (a sitting king making
  crowns harder) needs several registered hotkeys, not under the king's
  coldkey. Each must submit a real entry that passes the artifact check and
  does not fault, so each costs a registration and a judge pod run. The cap
  bounds the effect: at most `alpha / 10`.

  **When m is fixed.** `m` is decided once per boundary, at the boundary's
  first plan (`service.stamp_multiplicity`), and stored on each job's ledger
  record as `multiplicity = {m, alpha_eff, cap, hotkeys, excluded}`.
  - An infra retry reads it from the record.
  - A job planned later in the same boundary (a dispatch retry, a late
    arrival) reuses the boundary's `m`, even when a recount would now give a
    smaller or larger number. That is intended: the alpha of a boundary never
    moves after its first plan.
  - **Armed mid-boundary:** when a challenger job of the boundary that could
    be judged (queued, running, failed, judged or folded) already exists
    without a stamp (it was planned before the cap was armed), the whole
    boundary is frozen at `m = 1` (`frozen = "armed_mid_boundary"` on the
    stamp). So arming never mixes `alpha` and `alpha / m` in one boundary.
  - The defence job is neither counted nor stamped.

  **Mixed alpha in one fold.** The fold ranks passing rows by `target_lcb`,
  and a row's `target_lcb` was taken at its own job's `alpha_eff`. Two cases
  can fold rows judged at different levels together:
  - a backlog, where judged jobs of more than one settlement fold at one
    boundary, each at its own boundary's `m`;
  - a disarm mid-boundary (`multiplicity_cap` back to 1), where jobs already
    stamped keep `alpha / m` and new ones are planned at `alpha`.

  Every passing row still cleared the bar at its own level, so no crown is
  unsound. Only the ranking compares numbers from different levels.
  Disarming between boundaries (after the fold) avoids the second case.

  **Guards keep the signed alpha:** the public / disguised-public LCB
  `>= -tau_public`, the live LCB `>= -live_guard_tau`, the augmentation guard
  and the real-data guard. The disguise retro never reads `m`. The
  `laneb_disguise` line and the job's disguise record carry `m` /
  `alpha_eff`.

  **Satellite-safe.** The signed row keeps its frozen single-target shape,
  with no new field. The frozen 890fe6d1 `_lane_b_row_verdict` re-derives
  nothing from `alpha` for a single-target row: it checks only `passed =>
  target_lcb >= gain_margin` and the guard LCBs. The pay check compares the
  pay record's `gain_lcb` with the best passing row's `target_lcb`, and both
  are the same stricter number. A lower LCB only turns passes into fails, so
  every signed row still passes (G2 covers a corrected crown).
- **Pinned reference (LIVE since 2026-12-22).** The main validator's
  `laneb_arch.toml` pins the trained **Cascade MoE Base - 69.02M** reference
  (see below). It replaced the lane D king in every role, and the
  competition is plain king of the hill: a challenger beats the sitting arch
  king, or the reference while the slot is vacant. There is no re-check
  against the lane D king.
- **Both kings** (the earlier lane D king rule, only when no reference is
  pinned). A challenger to a sitting arch king must also beat the current
  lane D king on the same windows, and the arch king is re-checked against
  the lane D king every settlement.
- **Blame.** An entry's own fault (NaN/inf, malformed output, timeout, caps,
  MoE rule) is a charged loss. Our side's failures are retried and never
  charged.
- **Lineage: no entries built from another miner's private entry (owner
  2026-12-26).** Before the eval host is asked for windows or a pod is
  rented, the dispatcher compares every open entry `E` with every entry `P`
  revealed before it by another coldkey that was not public at `E`'s reveal.
  Public means the pinned reference, or every lane B king crowned at or
  before `E`'s reveal block. The distance is `d(E,P) = ||E-P|| / ||P||`,
  taken over the float tensors that have the same name and shape in both.
  `E` is **flagged** when `d(E,P) <= lineage_max_rel_l2` (0.30) **and**
  `d(E,P) <= lineage_ratio` (0.5) × `d(E, nearest public model)`. The ratio
  guard protects honest miners: two independent fine-tunes of the reference
  are close to each other and to the reference, so neither is flagged.
  **Rule B (owner 2026-12-26):** a flagged entry is refused
  (`derived_from_private`) only when it also carries `P`'s **private design
  files**. A design file is private when its sha256 equals `P`'s and differs
  from the same file of every model public at `E`'s reveal.
  `lineage_design_match` sets how many design files must match:
  - `"all"` (the default): both `config.json` and `model/__init__.py` must
    be private matches.
  - `"any"`: one is enough. It would also refuse the two clusters that share
    one private `model/__init__.py` across coldkeys.

  Everything else is logged, never refused. The logged
  verdicts are `shadow_private` (flagged by distance only) and
  `shadow_public_finetune` (`d(E, nearest public) <= lineage_max_rel_l2`,
  a fine-tune of the reference or a published king). A refused entry is
  never judged and never paid, and the intake closes it.
  `lineage_mode` (main-only) is `off`, `shadow` or `enforce`:
  - `shadow` logs every verdict on a low-priority thread and refuses
    nothing.
  - `enforce` is the default. It applies rule B before any rental and logs
    the rest.
  - `lineage_check = false` is an alias for `off`.

  **The sitting king, retrospectively** (`lineage_vacate_king`, default
  false, main-only): in `enforce` mode the dispatcher judges the sitting
  king at its own reveal. If rule B refuses it, the dispatcher records a
  vacate in the ledger. The next fold pops the slot through the existing
  vacate path:
  - The receipt gets a `stale` row with `vacated = "derived_from_private"`.
    The frozen checker reads no vacate reason (G2 test).
  - The slot burns until the next crown, and new entries pair against the
    pinned reference.
  - The parent `P`'s folded verdicts against that king are voided
    (`job["voided"]`), so `entry_done` skips them. The intake reopens `P`,
    and `P` is judged against the reference by the normal rules.
  - Only `P` is reopened. Other entries that lost to the king keep their
    verdicts.

  With the knob off, or in `shadow` mode, the verdict is logged as
  `would_vacate`.

  **A vacated copy is not public** (owner 2026-12-27): a king vacated as
  derived from `P` is private to `P`. It is never a public model at a
  later entry's reveal (until `P` itself is public). As a parent it carries
  `P`'s identity, so `P`'s miner may build on it and the copier may not.
  An entry near it is flagged as derived from `P` (`parent` = `P`, `via` =
  the vacated king), and rule B compares it with `P`'s design files. A
  logged verdict whose nearest public model is a since-vacated king is not
  final, so that entry is checked again.

  Each entry is checked once, with an overall time cap
  (`lineage_entry_timeout_seconds`, 300). A timeout or fault is logged and
  the entry is judged as normal. Every verdict is a `laneb_arch_event
  stage=lineage` line (`status=fail` refused, `shadow` logged, `ok` clear)
  and one line in `laneb_arch_work/lineage_shadow.jsonl` (digest, hotkey,
  coldkey, private parent and d, nearest public and d, verdict). A refusal
  has no verdict row, so satellites never see it. Operators can print the
  table with `nice -n 19 python -P -m cascade.laneb_arch.lineage --digest
  <d>` (read only).

## External pretrained weights: the intake screen (2027-01-01; owner: ENFORCE)

**Eligibility rule (miner-facing).** Entry weights must not include, or be
derived from, any external pretrained model: Timestral, Chronos, Toto,
TimesFM, Moirai, TiRex, MOMENT, Lag-Llama or any other published checkpoint.
This covers every form:
- copied, fine-tuned or perturbed;
- renamed, reshaped, transposed, permuted, split or stacked;
- quantised or stored in another dtype;
- shipped whether or not the forward uses it.

The permitted initialisations are:
- random initialisation;
- the pinned Cascade MoE Base 69.02M reference;
- this competition's published lane B kings.

Small heads and adapters you train yourself are fine. The trusted side-input
encoders belong to the harness and are not part of your weights. Such an
entry is refused at intake with the typed code `external_pretrained_weights`:
it is never judged, counted or paid. Disclose every third-party component
(code or data) in a `model/NOTICE.py`. Disclosure does not make external
weights eligible.

Why: the 2027-01-01 design audit found an entry (61e2e963) that embeds a
public forecaster's weights and pools its forecast with the trunk's. The
owner's decision (2027-01-01): "we don't want anyone who has done this to be
crowned". The screen is a hard precondition for unpausing lane B and is armed
in `enforce`. The code default stays `off` (main-only config).

**What the screen does (operators).** `cascade/laneb_arch/external_screen.py`
(numpy + stdlib; miner code is parsed with `ast`, never imported or run):
- Rule 1 (weights; the only rule that refuses) compares every float and
  integer entry tensor with the pinned registry of public checkpoints
  (`cascade/laneb_arch/data/external_registry.json`, no weights). It
  compares by content, never by name. Each fetched registry tensor is
  sha256-checked against the pinned revision.
- Rule 2 (structure) and rule 3 (code lineage, NOTICE / licence text,
  embedded payloads) are recorded only.

The deployed thresholds and any extra registry live in the PRIVATE params
file (`external_screen_private`). The public defaults are safe.

**Knobs** (`[lane_b_arch]`, main-only; no signed field):

```toml
external_screen = "off"              # "off" (default) | "shadow" | "enforce"
external_screen_from = 0             # enforce acts at settlements >= this (shadow before)
external_screen_charged = false      # true: refusals of entries revealed >= external_screen_from are charged
external_screen_private = ""         # the PRIVATE params file (thresholds, extra registries)
external_screen_cache_dir = ""       # "" = <work_dir>/external_cache (registry tensors)
external_screen_cache_mb = 1536
external_screen_entry_timeout_seconds = 300.0
```

**Disposition under `enforce`** (at settlements >= `external_screen_from`):
- **When:** the screen runs in the dispatcher's intake pass, before any
  eval-host call or pod. It also runs while `judging_paused`.
- **Scope:** every revealed entry except the sitting king is screened,
  including entries already revealed, pending, or holding a verdict not yet
  folded.
- **Closing the entry's jobs:**
  - a judged, not yet folded verdict is barred (`barred_row`; it never folds,
    crowns or pays);
  - queued or failed jobs are refused;
  - `Ledger.to_fold` never folds a job of a refused entry.
- **Afterwards:** the entry is `entry_done`, so it is never planned, never
  counted in the multiplicity and never crowned. The intake closes it. A
  re-upload under a new digest is screened again.
- **Charging:** refusals are UNCHARGED by default. With
  `external_screen_charged = true`, only entries revealed at or after
  `external_screen_from` are charged.
- **What miners see:** only the typed code `external_pretrained_weights`.
  The evidence stays in the unsigned ledger record and the operator log
  `laneb_arch_work/external_screen.jsonl`.
- **Satellites:** a refusal has no row, so the frozen 890fe6d1 checker sees
  zero burn
  (`tests/accept/laneb_v2/test_laneb_v2_gates.py::test_g2_frozen_zero_burn_with_the_external_screen_on`).
- **Shadow:** `shadow`, and `enforce` before its boundary, only record the
  verdict in the unsigned job record.
- **Faults:** a timeout or fault is logged and the entry is screened again
  at the next boundary.
- **Box disk (2027-01-02):** entries are staged into `laneb_arch_work/entries`
  only when a step needs their files: the screen, a lineage check, a candidate
  job or the arch king. Each stage runs the LRU sweep first. It must then fit
  `ENTRIES_BUDGET_BYTES` (6 GiB) and the box disk check
  (`pod_scores.DiskReservation`: the entry's bytes plus the 6 GiB margin,
  counted beside every pull in flight). A stage that does not fit is
  **deferred**:
  - the entry is held for that boundary and is not screened, judged or charged;
  - it is never logged as clear;
  - it is staged again at the next boundary (`entry_deferred` event).

  Only the kings and the current boundary's candidates are protected from
  the sweep, so open entries are evicted and fetched again when needed. A
  restart no longer fetches every revealed entry. The LRU marker lives in
  `entries/.used/`, outside the entry dirs, so `check_entry` is unaffected.
- **Events:** `laneb_arch_event stage=external`.

**Arming.** Use a settlement block at or before the first boundary the new
config will see:

```toml
[lane_b_arch]
external_screen = "enforce"
external_screen_from = <the next lane B settlement block>
external_screen_private = "<the private params file>"
```

Registry tensors are fetched once into the cache, ~1.1 GB for the current
entries. Rebuild the registry with
`nice -n 19 python -P scripts/build_laneb_external_registry.py`. Check an
entry read-only with
`nice -n 19 python -P -m cascade.laneb_arch.external_screen --entry <dir>`
(exit 1 on a rule 1 flag).

### Screen hardening (2027-01-01; default off)

Two `[lane_b_arch]` knobs harden the screen. Both are main-only and act
only while `external_screen` is on, under its mode and `external_screen_from`.
The miner-facing rule above does not change: it already covers every form.

| Knob | Default | Effect |
|---|---|---|
| `external_screen_hardened` | `false` | Rule 1 also uses the packaged extended registry (`cascade/laneb_arch/data/external_registry_ext.json`, more public checkpoints, pinned, no weights), a content index of the registry's value streams (`cascade/laneb_arch/external_stream.py`) and an exact singular-value match. Coverage is counted per registry tensor across every route. Under `enforce`, an entry whose screen timed out, faulted or stayed `incomplete` is **held**: it is not judged at that boundary, and it is screened again at the next. |
| `external_screen_materialised` | `false` | The judge pod's trusted verifier (no miner code) also returns the tensors the entry's exported graph computes from its state before they meet the input (`cascade/laneb_arch/materialise.py`, `materialised.safetensors`). The box screens them with the hardened rule 1 right after the pull, before any verdict exists. Under `enforce`, a flag refuses the job with `external_pretrained_weights`; this refusal is always uncharged. A missing, unreadable or incomplete state fails the job as infra: it is retried, never judged, never charged. |

The hardening's parameters and the stream index path live in the PRIVATE
params file, in its `"harden"` section (`external_stream.HardenParams`). The
public defaults are safe. The stream index is built once per registry and
params change. It is sha256-checked against the pinned revisions, and it
streams every pinned checkpoint once:

```sh
nice -n 19 python -P -m cascade.laneb_arch.external_screen --hardened \
    --private <the private params file> --build-stream-index <its "harden" index dir>
```

If the index is missing, or was built for another registry or other params,
the screen logs it. Every unflagged entry is then `incomplete`, so under
`enforce` it is held. Build the index before arming. Rebuild the extended
registry with
`nice -n 19 python -P scripts/build_laneb_external_registry.py --ext`.

**Arming** (after the release carrying the code is on the box and the pods):

```toml
[lane_b_arch]
external_screen_hardened = true
external_screen_materialised = true
external_screen_private = "<a private params file with a \"harden\" section>"
```

A changed params file, registry or index re-screens every entry once.
`--hardened --private <file>` on the CLI screens an entry read-only with the
hardened rule.

## Live windows (owner 2026-12-28)

Lane B's live windows used lane D's rules unchanged, so few were eligible.
At snapshot `pool_d-1798437600` a waiting entry had about 150 to 195 of the
400 it needs. There were three causes:

- lane D's short band is 64 points, so an hourly series only qualified about
  67 h after the bound;
- the 6 h over-lag limit removed about 1,174 of the 2,515 series;
- lane D's pool holds only part of what the forge selects.

Three `[lane_b_arch]` knobs in `laneb_arch.toml` change this for lane B only.
They are main-only (the frozen satellites never read them). Lane D's pool,
its pins and its `[lane_d]` terms do not change.

| Knob | Default | Effect |
|---|---|---|
| `live_short_horizons` | `{ subdaily = 32, daily = 32 }` | The short band's horizon per frequency class (`subdaily`, `daily`, `weekly`, `monthly`, `quarterly`, `yearly`). A short-band window whose class is listed with a smaller `h` becomes its newest `h` points: the window lane D's band rule would cut at that horizon, with its history ending at the new cut. It only ever shortens. Values are multiples of 32 in [32, 2048]. `{}` keeps lane D's GIFT bands. |
| `live_max_mirror_lag_hours` | `168.0` | Lane B's `over_lag` limit (lane D's is 6 h). |
| `live_pool_pins`, `live_pool_root` | `""`, `""` | Lane B's own pool: its pins file on the box and its snapshot root on the lane D eval host. Set both or neither. Neither means lane D's `pool_pins` and `eval_pool_root`. |

Sub-daily series get 32 points. Daily stays at 32, which is already GIFT's
daily short band: 32 points (one model patch) is the shortest horizon any
lane B or lane D window has been scored at, and every band is a whole number
of patches, so an entry is never asked for a partial patch. Daily series
therefore still need about 32 days after the bound, so they add almost
nothing to the live half.

The looser lag limit is safe because every other window rule stays lane D's
(`lane_d_forward.window_reason`): missing clocks, unlisted feed, forecast
product, the per-point clock rule, S0 presence and backfill. Under the
per-point rule, every target point must have both its data time and its
first-seen time strictly after `max(T_E, T_K) + forward_margin`. A window
with any target point first seen at or before the bound is refused at any lag
limit (`tests/unit/test_laneb_arch_live_windows.py`). One window per series
per job (REVIEW lesson 1), the per-source cap and `live_windows` (2000) also
stay as they are.

The box sends the rules to the eval host in the windows request as a
`laneb-live-rules/1` record, but only when they differ from lane D's. The
eval host applies them and echoes the record. The box refuses a reply
without the echo (`check_live_rules_echo`), because an eval host on an older
release would silently cut lane D's windows. Every verdict row carries the
record, plus `pool` (`lane_b` or `lane_d`), as the additive field
`live_rules`. The frozen 890fe6d1 checker reads only a row's verdict fields,
so these rows pass it (`test_g2_frozen_passes_rows_judged_on_lane_b_s_own_live_rules`).

**Lane B's own pool.** With `[pool_d_builder] laneb_pool_prefix` set (for
example `"pool_b"`; see `deploy/laned/elastic.toml`), each builder run does
a second build once lane D's snapshot is published and its state pushed. That
build is a `pool_d/1` snapshot of every series the forge selected, built with
`laneb_build_args` only and never lane D's `build_args`. Refused and
quarantined series are still left out, because the builder never writes
them. It is published under that prefix in the same private bucket.

The second build keeps its own frontier priors in
`<work_root>/prior_<prefix>`, the newest `laneb_prior_keep` (56) on the
builder. A builder replaced without them starts with empty frontiers, so
windows fail closed as `absent_from_s0` until new priors accrue. Dropping old
priors only makes S0 later, which is stricter. If the lane B build fails, the
run only logs a warning; lane D's snapshot is already out.

The box pins the second build with `python -P -m cascade.pool.pool_d_publish
sync --prefix pool_b --pins <live_pool_pins> --local-root <dir> --from-block
<head>` and mirrors it to the eval host under `live_pool_root`, the same way
as lane D's pins. The host cuts lane B's windows from it through
`cascade.laneb_arch.host_windows`, given `--pool-root` = `live_pool_root`.

## Augmentation guard (edge retention, owner 2026-12-26)

The owner asked for "a guard that augments the evals and if it's over a
threshold it can't win". An entry that trained on the public benchmark series
has a large public edge that disappears once those series are changed. An
honest model keeps most of its edge. The guard gives the public half only the
credit that survives augmentation. A red-team pass the same day hardened the
first design, and this section describes the hardened one. It is main-only
and off by default (`aug_guard_mode = "off"`). When it is deployed it runs
in `shadow` for 24 h (8 settlements) first. `aug_credit_div` and
`aug_families` are provisional: they are to be calibrated on how Chronos-3,
Timestral and Toto 2 keep their edge under each transform (the shadow rows
log retention per transform). Since 2026-12-28 the transforms are the
owner's 2026-12-26 design (`tsmix` / `tirex` / `mvmix`, below).

- **Twins withheld.** A parent appears ONLY as its aug copy, never next to
  its original. The half must keep at least 2,000 windows
  (`public_windows >= 2000` whenever the guard is on).
  - **Two or more `public_suites`** (live: `["boom", "time"]`, owner
    2026-12-27). The public half takes the WHOLE drawn suite
    (`public_windows = 3000` is above BOOM's 2,722 and TIME's 2,204
    windows), so that suite has no series left to withhold. The aug parents
    therefore come from OUTSIDE the scored suite. The eval host is asked for
    the guard-off public half (`n_keep = public_windows`, unchanged) plus
    `aug_n_keep = aug_windows` candidates from the configured suites the
    settlement did NOT draw (`bench_public.aug_windows_from_suites`). That
    draw uses the same rule as the public half (split equally between those
    suites, a short suite filled from the others), seeded by
    `"<block hash>:laneb-arch-bench-aug/1"`. With BOOM and TIME, a BOOM
    settlement gets its 800 parents from TIME and a TIME settlement gets
    them from BOOM. The reply carries them as `aug_public` (with
    `aug_revisions`), and the box draws `aug_windows` parents from them with
    the job's `aug_parents` seed. The parents share no dataset cluster with
    the half, so `d_paired` is `None` on these rows.
  - **One suite, or lane D's public draw.** The eval host is asked for
    `public_windows + aug_windows` public candidates (`config.public_keep`).
    The public half draws its `public_windows` first. The aug parents are
    `aug_windows` (800) further series that the half did not take. A host
    that predates `aug_n_keep` also lands here, because it returns no
    `aug_public`.
- **Aug copies** (`cascade/laneb_arch/augment.py`, tag `laneb-arch-aug/2`;
  owner 2026-12-28: "implement the original augmentation design"). The
  copies use the transforms of the owner-approved 2026-12-26 memorisation
  test v2 (OPSLOG 2026-12-26 13:58 UTC). The code is
  `cascade/shared/aug_transforms.py`, which is that test's builder
  (`disguise2.py`, sha256 `c74c7e5d…`) verbatim; lane D uses the same
  module. Each transform is applied ON ITS OWN to the WHOLE parent window,
  its history and target concatenated, so the truth is the transformed
  series. Each transform is its own family and is reported per family. The
  parameters, as the 12-26 manifests record them (`aug_transforms.PARAMS`),
  are:
  - `tsmix`: TSMixup (Ansari et al. 2024, Chronos, Algorithm 1). It draws
    `k ~ U{1..3}` and weights `Dirichlet(1.5)`. Every component is
    mean-scaled (`x / mean|x|`), the components are END-aligned, and the mix
    is mapped back to the parent's `mean|x|`. A point is NaN where any
    component is NaN or does not reach back that far. The partners are
    OTHER PUBLIC series of the parent's SAME dataset (`source` and `family`)
    and channel count, drawn from the same withheld candidates. They never
    include a series the job scores, the parent's own series, or live pool
    data. A parent with no such partner gets no `tsmix` copy.
  - `tirex`: the TiRex pre-training augmentations (Auer et al. 2025, arXiv
    2505.23719), drawn per variate in this order:
    - amplitude modulation (`p = 0.5`): a piecewise-linear trend with
      `U{0..5}` change points at uniform positions and `N(1, 1)` knot
      amplitudes;
    - censoring (`p = 0.5`): clipping above or below (50/50) at the
      `U(0, 1)` quantile of the observed values;
    - spike injection (`p = 0.05`): periodic spikes with period
      `U{10..min(512, T)}`, a tophat / RBF / linear kernel, width
      `U(0.05 pi, 0.2 pi)` and height `U(0.5, 3)` x std.
  - `mvmix`: the Chronos-2 cotemporaneous multivariatizer (Ansari et al.
    2025, arXiv 2510.15821), on multivariate parents only. Each variate is
    z-scored, then `Y = A X` with `A ~ N(0, 1)` and unit-L2 rows. With
    `p = 0.5` a nonlinearity `y + 0.1 (y^2 - 1)` is added. Each variate is
    then mapped back to its own mean and std.

  There is no stacking and no affine map, because the 12-26 manifests have
  neither (the pre-2026-12-28 guard stacked an always-on affine map,
  `mix_live` and a random subset of `tirex` / `spikes`). Each parent tries
  its families in a seeded order and gets ONE copy, from the first family
  that applies and yields a scorable, changed copy. The families therefore
  share the parents at random, and no parent appears under two disguises in
  one launch. The seeds are `sha256("laneb-arch-aug/2:<boundary block
  hash>:<settlement>:<parent window id>:<family>")`, and the order seed
  ends in `:order`. A copy is therefore the same for every job of a
  settlement and different under another block hash, so it cannot be
  precomputed. Every data-dependent level (mean scale, censor quantile,
  spike std, z-score) is taken over the whole window, as on 12-26. A level
  can therefore depend on the target, but it is a global scalar of a series
  that is itself transformed, and that series is what gets scored.

  A copy is redrawn from the same stream (up to 16 draws) in two cases:
  - it is unchanged, i.e. `tsmix` drew `k = 1` or a `tirex` draw had no
    op. A copy equal to its parent is not a disguise;
  - it fails lane D's scorability: it needs a target with a finite point
    and scale, no dead target channel, and a finite history suffix of at
    least 128 points.

  Leading all-NaN columns are trimmed as `build_window` trims them. At most
  `aug_windows` copies are made per job. `tests/unit/test_aug_transforms.py`
  replays the 12-26 manifests bit for bit, and the lane B tests check that
  each copy is exactly that transform with the copy's own stream.
- **Live partners dropped (trade-off, owner 2026-12-28).** The
  pre-2026-12-28 guard mixed in 1-2 FRESH live-pool partners holding at
  least half of the weight, on the argument that "nobody could have trained
  on them". The owner's design does not need that: a memoriser recalls the
  PARENT, and mixing it with other public series of its dataset still
  disguises it. The 12-26 numbers show this: the lane B memoriser 3ef32578
  went from CRPS .285 to .320 (tsmix), .516 (tirex) and .425 (mvmix), while
  the honest models barely moved (d71f .484 / .472 / .486 / .521; the
  69.02M reference .542 / .525 / .541 / .575). A dry-run of the
  live-partner guard on 2026-12-28 flattened every lane D model to about
  .52 geomean, so it could not separate a memoriser from an honest model.

  What is given up is the bound against an ADAPTIVE memoriser, one trained
  to undo the transforms. Such a model could in principle:
  - identify public partners it also memorised and solve for the `tsmix`
    weights from the history;
  - regress a `mvmix` copy's history on the remembered original to recover
    `A` (the reason the red team dropped `mvmix` on 2026-12-26);
  - extend an amplitude envelope into the target when no knot falls there.

  The 12-26 test measures a model that recalls the series without undoing
  the transforms. The ideas that targeted the adaptive case (live partners,
  forced in-target envelope knots, the affine map) are not used.
- **Fresh launch** (pod, `pod_job.split_orders` / `_fresh_pass`). With the
  guard on, the request's main batches hold every window except the aug
  copies. A request `fresh` section holds the aug copies mixed with decoys
  (half as many plain windows, forecast again) and EVERY singleton audit
  re-run (`singleton_audit_fraction` of the plain windows,
  `aug_audit_fraction` (0.2) of the aug ones). Each miner model (the entry,
  and the sitting king) forecasts that section in a NEW sandbox launch: a
  new process with its own stage directory and tmpfs, after its main
  session has closed. A model that caches by input hash therefore gains
  nothing. A plain audit window is compared with its main-pass forecast, and
  so is every decoy. A difference above `singleton_tol` is `batch_coupled`
  (a charged loss). The trusted reference forecasts the main batches and
  then the fresh ones, so the wall caps line up batch for batch. Ids are
  `aug|<parent id>|<family>` on the box. The pod sees only per-job opaque ids
  in the shuffled order. Aug copies are never smoke windows. No model ever
  runs on a pod that holds a target: targets reach a pod only after its
  forecasts were pulled, for the pod's own scoring step (owner 2026-12-30,
  [Scaling across pods](#scaling-across-pods-owner-2026-12-30)).
- **Statistic and rule** (`stats.aug_guard`). The aug windows are scored
  with the VERDICT's own per-window statistic (`score_half`, base skill:
  `0.5` CRPS term `+ 0.5` MASE term, each clipped to `+-base_clip`) against
  the same bar. A model therefore cannot hide a memorised future in the
  median behind wide quantiles: the CRPS term alone shows no edge, but the
  MASE term does. The public half is credited at
  `credit = min(mean x_public, mean x_aug / aug_credit_div)`, with
  `aug_credit_div = 0.85`. `aug_combined_lcb` is the LCB of
  `(1 - public_weight) live + public_weight credit`. It comes from one
  joint cluster bootstrap: the live half is one draw, and the public and aug
  halves share one draw over the public half's dataset clusters
  (`stats.joint_boot`, which keeps negative weights, unlike
  `parts_linear_lcb`). A pass needs the frozen verdict AND
  `aug_combined_lcb >= gain_margin`. A sandbagged public half lowers the
  credit and never raises it. Under the both-kings rule there is one guard
  per bar, and both must hold. Fewer than `aug_min_windows` (300) usable aug
  windows is `aug_short`. That is our fault: it is retried and never
  charged. Under `enforce` it fails before any rental, and in `shadow` it
  is only recorded.
- **Shadow is log-only** (owner 2026-12-27). In `shadow` no guard failure
  ever fails a job: `aug_short`, `aug_unscorable` or any other error in the
  aug draw, the entry's guard or the king's guard is recorded as that
  guard's `{"ok": null, "reason": ...}` and the job is judged as if the
  guard were off. `aug_combined_lcb` is the smallest finite guard LCB, or
  `None` when any guard's LCB is not finite. It is never NaN.
- **Modes and row fields.** `shadow` writes `aug_guard`, `aug_guard_lane_d`
  (both-kings rule only), `aug_combined_lcb`, `aug_n`, `aug_decoys` and
  `king_aug_guard` (the sitting arch king's own numbers against the
  reference, `None` while the slot is vacant), and never changes `passed`.
  Each guard records the full public x (`x_public`), `x_aug`, `credit`,
  `retention`, `d` (`x_aug - x_public`), `d_paired` (the same, paired by
  dataset cluster, because the twins are withheld), `aug_combined_lcb`, and
  the mean x per family (`by_family`) and per transform (`by_transform`).
  Since 2026-12-28 both tables are keyed by `tsmix` / `tirex` / `mvmix`
  and are equal, because each copy has one family. Before that, the keys
  were stack labels such as `mix_live+tirex`, and the transforms
  `mix_live`, `tirex` and `spikes`. Only the key values changed; the row's
  shape did not. The pass math is unchanged.
  `enforce` turns a pass with a failing guard into a fail and appends the
  reason to `guard_reason`. This release never vacates a king on the guard.
- **Frozen-safe.** The signed row's existing fields and its
  frozen-derivable verdict are untouched. The guard only ever turns a pass
  into a fail and only adds fields, so every guarded row is still a
  frozen-format single-target row. G2 runs the frozen 890fe6d1 checker on
  guarded receipts.
- **Gaming.** Twins are withheld and the decoys are mixed in, so a model
  cannot pair a copy with its original. Opaque, shuffled ids hide which
  windows are copies. The fresh launch defeats hash caching. The higher
  audit rate on aug windows defeats batch-coupled detection. The min-credit
  rule makes sandbagging worthless. The verdict statistic defeats
  median-only memorisation. The families are pooled in the pass math rather
  than given a minimum each, and the row reports each family's mean.
- **Pod cost.** With `public_windows = 2000`, the main pass holds 4,000
  windows (2,000 live + 2,000 public). The fresh launch adds 1,200 batched
  windows (800 aug + 400 decoys), 30 % more batched forecasts per model.
  The singleton audits rise from about 200 (5 % of 4,000) to about 360,
  adding the 20 % of the aug copies. Each miner model also boots and loads
  one more time. The reference forecasts the 1,200 fresh windows too, and
  the base model forecasts the 800 copies. Size `job_timeout_seconds` from
  a shadow run's walls before enforcing.
- **Adaptive guard** (owner 2026-12-28; `cascade/laneb_arch/aug_adaptive.py`,
  the lane D design in `docs/LANE_D.md`, "The adaptive augmentation guard").
  It is SHADOW ONLY and needs `aug_guard_mode` shadow or enforce. Set
  `[lane_b_arch] aug_adaptive_mode = "shadow"` and `aug_private_dir` (the
  private transform directory on the box; lane B builds its copies on the
  box), with the salt in env `CASCADE_AUG_SALT`. Each job then adds up to
  `aug_adaptive_windows` (400) copies of OTHER withheld public series. They
  are drawn as on lane D under tag `laneb-arch-augx/1`, one copy per parent,
  never a parent the job scores or the 12-26 guard copied. They join the aug
  windows in the fresh launch, mixed with the aug windows and decoys, under
  the same opaque ids. They are not audited and not counted in `aug_n` or
  `aug_decoys`, and they add no row field: the row is unchanged. For an arch
  king with no surprise check yet, the held-back transforms are copied too,
  ONCE per king (recorded as sent when the first job plans it, so a parallel
  job of the same settlement never sends it again), and the king's edge over
  the reference on them is set against its edge on the main copies, less
  Chronos-3's gap on the same copies. Lane B withholds the twins, so a
  king's retention is its edge over the reference on a transform's copies
  divided by its edge on the public half. The `broken` flag (owner
  2026-12-28 21:40) reads only the OUTSIDE honest panel
  (`cascade/shared/aug_honest.py`): on lane B that is Chronos-3, the job's
  base model, which the judge pod already forecasts on every fresh-launch
  window. Its edge over the reference on a transform's copies, divided by
  its edge on the public half, below `aug_broken_retention` (0.25) for
  `aug_broken_settlements` (3) jobs in a row retires the transform from
  lane B's pool. A job without base forecasts adds no honest row. The entry
  test is the lane D one (`docs/LANE_D.md`): Chronos-3's entry-test scores
  are made in the judge image and fed to the offline `entry` tool.
  Records go to `<validator state dir>/laneb_arch_state_aug_adaptive/
  <settlement>/<job>.json`, the pool to `laneb_arch_state_aug_pool.json`.
  The same knobs as lane D apply (`aug_adaptive_draw` 4, `aug_heldback_size`
  3, `aug_reserve_size` 6, `aug_entry_edge_move` 0.05, `aug_entry_stability`
  0.10, `aug_entry_min_cuts` 2, `aug_entry_min_full_cuts` 1,
  `aug_learned_rise` 0.25, `aug_broken_retention` 0.25,
  `aug_broken_settlements` 3, `aug_gaming_alert` 0.05, `aug_honest_panel`
  Chronos-3 + Timestral-209M). Lane B's honest row is the panel model pinned
  to the base model (Chronos-3); other judge-image panel models are not
  forecast by the pod. Cost: each job forecasts the extra copies with
  the entry, the bar, the reference and the base model. Shadow, but not
  free: testnet first. The intakes refuse unknown `laneb_arch.toml` keys, so
  move them to a release with these knobs before adding the keys.

## Disguised public half and the retro chain replay (owner 2026-12-28 ~23:40)

"We need to get rid of the overfitting kings." Shared rule: `cascade/shared/disguise.py`;
lane B: `cascade/laneb_arch/disguise.py`. Main-only knobs in `[lane_b_arch]`, never a
signed field; default `disguise_mode = "off"` (nothing runs, nothing changes).

| knob | default | meaning |
|---|---|---|
| `disguise_mode` | `"off"` | `off` / `shadow` / `enforce` |
| `disguise_windows_per_family` | 1000 | copies per group (each family and each hidden transform; owner 2026-12-29 ~13:40); 0 = every parent. A hidden draw dropped on its target ends that parent's copy for the seed and uses the transform's slot, never moving the parent to another transform; the public families' copies (`augment.augment_windows`) follow the same rule (2027-01-01, as lane D, `docs/LANE_D.md`) |
| `disguise_min_per_family` | 100 | fewer scored copies in a family = `disguise_short` (ours, retried) |
| `disguise_families` | `["tsmix", "tirex"]` | the owner's 2026-12-26 disguises (mvmix dropped, owner 2026-12-29); `[]` (no public family) is allowed when `disguise_hidden_k >= 1` (owner 2026-12-31) |
| `disguise_public_k` | 0 | owner 2026-12-31: `k >= 1` draws `k` of `disguise_families` per settlement from the block hash (public, no salt; every job of the settlement the same; `cascade/shared/disguise.py` `public_families`); 0 = every family |
| `disguise_floor_reference` | `"timestral-209m"` | the statistic's unit (required when on) and the floor diagnostic |
| `disguise_margin` | 0.03 | the crown bar of the disguised verdict and of the retro (never below `gain_margin`) |
| `disguise_hidden_k` | (config) | how many private transforms one job's salted seed draws (several; 0 = public families only) |
| `disguise_hidden_strata` | `[]` | owner 2026-12-31 / 2027-01-01, the stratified hidden draw (identical to lane D, `docs/LANE_D.md`): one slot category per hidden transform, exactly `disguise_hidden_k` of them, from `value` / `temporal` / `regime` / `memory` / `blend` / `any`; each slot draws a transform of its private manifest category (`"disguise_category"`), the slots shuffled per settlement, a category with none left falling back to `any` (logged, counts only). `[]` = the uniform draw, byte for byte. Main-only; no category in a job record, row or receipt |
| (manifest) `"disguise_pool"` | absent = `"main"` | owner 2027-01-01 (review P0), the eligibility pools (identical to lane D, `docs/LANE_D.md`): a private manifest entry tagged `"challenge"` or `"reserve"` is never drawn by a job or the retro; only `"main"` (and untagged) transforms are; an unknown value is in no pool. With any tag present the job's unsigned disguise record carries `hidden_pool` (`{"rule": "main-only/1", "commitment"}`, a salted HMAC) and the retro's `draw_commitment` folds it in; no pool name or commitment in a row or receipt. Untagged = byte for byte as before |
| `[lane_b_arch.integrity]` | all `off` | owner 2027-01-01, CROWN INTEGRITY (identical keys and rules to lane D, `docs/LANE_D.md`; `cascade/shared/crown_integrity.py`): coverage, exposure, LOFO (point reversal vs confidence-only), advantage concentration and confirmation, each `off` / `shadow` / `enforce` with its own `*_from` activation settlement. Lane B applies the enforced disposition to the rule verdict: BLOCK = a fail (the entry's loss; frozen 890fe6d1 `passed => LCB >= margin` holds), INCONCLUSIVE = an inconclusive row (never crowned, never charged, the entry stays open; the `inconclusive_cap`-th for an entry is a block), CONFIRM = the combined statistic on the job's own confirmation copies (labels `c<j>`: their own HMAC draw `cascade-disguise-confirm/1`, forecast in the same pod run on the same pinned artifacts, implicated transforms left out; its result stands). Owner 2027-01-01 (#1175 follow-up): the confirmation is ADDITIONAL, never carved out of the verdict: it takes NO share of the verdict's parents (the verdict's deal, copies, groups and rows are byte for byte the confirmation-off ones, G2 `test_g2_integrity_confirm_on_keeps_*`); its parents are lane D's SPARE public windows (`crown_integrity.spare_ids`, the same rule as lane D: drawn windows the keep rule left out, no kept series, one per series, confirm-tag rank, at most `confirm_max_parents`, default 4000), served by the eval host from the same read as the kept cut (`public.confirm_spare`, reply `confirm_public`) and re-checked by the box against the rule. The confirmation copies never enter the verdict's seeded mix, decoys or batches: they ride AFTER every verdict batch of the fresh launch (their own seeded shuffle, `confirm_mix`; Timestral on them after the verdict's), so the verdict's request is the confirmation-off one with windows appended at the end, and the job's wall bound (`job_timeout_seconds`, the Lium TTL) grows by the confirmation's share of the windows (under `disguise_mode = "shadow"` no confirmation copies are built into the job); none served (a host one release behind) = unavailable, never a smaller verdict. Cost: ~2,740-3,035 extra copies per job (every usable spare window, one copy each), ~+23-25 min pod time on an A6000 (0.50 s per window, job 9841500:4d3b) / ~+16-17 min on an H100 (0.34 s), ONE job at a time as before; `confirm_max_parents` bounds it (at most that many parents, one copy each; 1000 = ~+7 min A6000, of which ~20% are data-rule drops). An enforced coverage shortfall of the BUILT copies is refused before any rental (`integrity_coverage`, ours). Failure table as lane D (pod infra / reference / host: retried on the same draw; an enforced check that cannot be computed: inconclusive). The job record carries `integrity`, `coverage`, `lofo`; rows and receipts carry none of it (G2 `test_g2_integrity_*`). Owner 2027-01-01 (leak fix): the row's `guard_reason` / `inconclusive` (signed; `receipts/index.json` and the miner dashboard show them) carry TYPED CODES only (`crown_integrity.public_reason`: `integrity: coverage`, `exposure`, `lofo_point`, `lofo_confidence`, `lofo_drop`, `advantage`, `real_guard`, `confirm`, `inconclusive:<mechanism>`, `inconclusive_cap`), never a hidden group label, a family name or a per-group count; the detailed reasons stay in the unsigned job record (`integrity.<tag>.reasons`, `signed_reason` beside them; G2 `test_g2_integrity_signed_and_miner_visible_fields_carry_no_hidden_label`) Owner 2027-01-01 (fail closed, go/no-go): an absent, empty, key-missing or non-finite measure record is not computed (inconclusive, never a pass or a charged block), and an absent / unknown / unresolved-confirm action under enforce is inconclusive. |
| `disguise_retro_seeds` | 3 | retro seeds; a crown stands on >= 2/3 |
| `disguise_retro_max_attempts` | 8 | incomplete enforce retro attempts before an absent king fails its crown |
| `disguise_retro_max_boundaries` | 4 | the wall: a retro is decided within this many boundaries of its first, at least `disguise_retro_max_attempts` + 1 and never while its pod is inside its own bound (undecided past kings keep their original verdict) |
| `disguise_retro_shadow_every` | 0 | shadow retro: one judge pod at the first shadow settlement, then every N settlements when N > 0 (0 = once; judge pods on demand) |
| `disguise_real_guard` | `"off"` | owner 2026-12-31, the real-data guard (below): `off` / `shadow` / `enforce` |
| `disguise_real_guard_k` | 1000 | raw parents the guard uses (capped at the job's parents) |
| `disguise_real_guard_tau` | 0.05 | a crown is blocked iff the guard's one-sided LCB exceeds this |

`shadow` / `enforce` need `statistic = "base_skill"`; the parents need lane D's public
indexes in the lane D inputs file (`public_indexes`, as lane D's own public half); the retro
needs the pinned `[lane_b_arch.reference]` (the genesis bar).

**The real-data guard (owner 2026-12-31, G1 "self-consistency against Timestral").** Refused
by the config unless `disguise_mode = "enforce"` and `public_source = "lane_d_cut"` (set the
guard `"off"` BEFORE taking `disguise_mode` off `"enforce"`). On up to `disguise_real_guard_k` of the job's public windows that
are parents of its copies (first in `sha256("disguise-real-guard/1:<block hash>:<parent>")`
order) the ENTRY's edge over Timestral on the copies is compared with its edge on the raw
parent itself: `delta(p)` = mean copy edge - raw edge, in the duel's units (`clip(y_T - y,
+-log 2)`, `y_T = 0`; the entry's own unscorable raw parent counts as its loss, `-log 2`), the
one-sided LCB (alpha 0.05, the public half's cluster draw on the linear scale; each parent's
cluster is the raw public window's own `<source>|<family>`) of `mean delta` against
`disguise_real_guard_tau`. Fewer distinct clusters than the public half's floor
`min_target_clusters` (or fewer than 2 parents) is `too_few`, never a block. The king never
decides (a memorising king cannot use it to block, and memorising the raw windows only helps a
model pass): the sitting king's (the bar's) own numbers are recorded beside the entry's
(`real_guard.king`, `record_only`, a `laneb_real_guard_king` log line) as calibration for tau
only, in shadow and enforce alike. **What it cannot catch:** a model that is BOTH tuned to the
disguises AND has memorised the raw public windows scores well on both sides, so its `delta`
stays small; only a live check (the live half) can catch that. The entry already forecasts those parents (they are the job's own public
windows); the judge pod forecasts Timestral on them after the copies (`timestral.idx`; its
time allowance grows by `TIMESTRAL_PER_WINDOW_S` a window), and the Timestral spot check and
the eval host override cover them too. `shadow`: recorded only. `enforce`: a pass whose LCB
exceeds tau becomes `passed = false` with the reason in `guard_reason` (the frozen 890fe6d1
checker only tests `passed => ...`); never a fail into a pass; **fail closed (go/no-go
2027-01-01):** under `enforce` a passing verdict whose guard is NOT `judged` or `too_few`
(`not_computed`: no raw parents, a judged record without a finite LCB, any other status) is an
INCONCLUSIVE row through the crown-integrity path (`apply_integrity`: never crowned, never
charged, the entry stays open; the `inconclusive_cap`-th for an entry a block), never a pass
(`crown_integrity.real_guard_problems`; `too_few` still passes, an open owner decision); for a verdict that passed before
the guard, an LCB within `NEAR_BAND` of tau re-scores the job on the box with the eval host's
Timestral. The disguised half's statistic and
the signed row's fields are unchanged in every mode; the record (`real_guard`: n, delta, LCB,
tau, mode, would_block, blocked) is in the job's disguise record with a `laneb_real_guard` log
line; the retro never uses it; `off` asks and records nothing.

**The parents (owner 2026-12-29).** ONLY lane D's public eval, GIFT-Eval pretrain + rmisc,
never BOOM / TIME (lane B's own public half stays the configured `public_suites`). The box
builds lane D's own public draw at the boundary block hash from its lane D public indexes
(`lane_d.public_draws`, the draw the lane D settlement makes) and sends it as the eval-host
request key `dis_public` (`{draws, series, n_keep = 5000 (lane D's PUBLIC_KEEP_TOTAL),
max_history = 4096}`); the eval host cuts it from its mirror to lane D's kept set (lane D's
keep rule) and cuts each history to its newest 4096 points (`disguise.PARENT_MAX_HISTORY`:
lane B's reference and kings run at context 4096; box memory). A host without this code
ignores the key: no parents (`enforce`: every job `disguise_short`, ours; the retro
incomplete). There is no fallback to the aug parents or the public candidates. Every copy
takes every data-dependent level (the tsmix rescale, the censor quantile, the spike std)
from the HISTORY only (`aug_transforms` `levels="history"`: a copy's history never depends
on its target).

**Box memory (2026-12-29 dry run).** The retro asks the eval host for the parents only (no
public half: it pulled 1.21 GB of npz at `public_windows` 3000 to use none of it). The reply's
npz is streamed into a box file and opened lazily (`HostWindows._fetch_npz`; it was held as
stdout bytes, a BytesIO and a dict of every array), and a pod's pull is streamed `ssh tar |
tar -x` (`Transport.pull`). Measured with `scripts/laneb_disguise_memory.py` (the real
`_retro_run` against a synthetic eval host): see the PR / OPSLOG entry of 2026-12-29.

**Scoring a reply (2026-12-30 07:43, the box OOM).** The live validator was OOM-killed
(anon RSS 2.0 -> 5.9 GB in ~60 s) scoring a finished retro reply: `forecasts.npz` was 11.3 GB
(the reference, the base model and six kings on 10,627 copies, 1.415 GB a model) and the box read every member
whole. Now every model's forecasts are read PER WINDOW from the stored npz member
(`stats.LazyRows`; `disguise.retro_forecasts` reads `lazy="strict"`: a member that cannot be
read that way is ours, retried, never read whole), a pick of windows stays lazy
(`stats.LazyPick`, also over the eval host's chunked reference forecasts), and a normal job's
reply (and its shadow `shadow_dis.npz`) is read the same way whatever the public source. Box
memory grows by one window's arrays, never by the file
(`tests/unit/test_laneb_retro_memory.py`, under `tracemalloc`).

**Rescue of a pulled reply.** A box killed after the pull leaves the attempt's directory
`<work_dir>/laneb_disguise_retro_*/` (`req/` as pushed, `out/` as pulled). At the next enforce
retro attempt, while the run record `disguise_retro:run` is `testing`, a complete reply there
(`out/reply.json` with key `disguise_retro:<B>` equal to `req/request.json`'s, no `infra`,
`out/forecasts.npz`, `B >=` the record's `started_at`) is scored instead of renting a pod:
the copies and kings are rebuilt at `B` (`Dispatcher.prepare(B)`: `B`'s block hash, the eval
host's lane D cut, the record's pinned `registry_sha256`), the rebuilt request must equal the
saved one (`disguise.same_request`: `request.json` and `side.json` byte for byte, every
`histories.npz` member, the reference's and every king's files by sha256), the Timestral
reference is asked as the attempt asked it, and the reply is scored and walked with `B`'s
seeds. A mismatch is `laneb_disguise_retro_rescue_rejected`: the directory is removed and
recorded in the run record (`rescue_rejected`, so a restart never re-proves it) and a fresh
attempt runs. Owner 2026-12-30 (audit 1161 MED-1 and LOWs):
- a failure of the saved reply itself (a member that cannot be read or scored) is counted
  per directory in the run record (`rescue`); after `RESCUE_MAX_FAILS` = 2 the directory is
  rejected like a mismatch and the next matching directory, or a fresh attempt, follows at
  once (never sticky). Audit 1163 B2: a failure of OUR side (the chain, the eval host or its
  lock, the vault, a king's refusal retry, the eval host's Timestral) is never counted: the
  same saved reply is retried next boundary (the wall still bounds the run). Final audit of
  #1163 (MED-4): neither is an INCOMPLETE score whose cause is the eval host (`cause:
  "eval_host"`: the Timestral spot check or a near step's Timestral could not run) nor a
  ValueError / KeyError / IndexError while the chain inputs are prepared or OUR request is
  rebuilt (`_rescue_built`); a dir that cannot be read right now (an OSError) is kept and
  tried next time;
- a rejected directory is never removed on the spot: it is renamed `rejected_*` and swept
  one boundary after the run's outcome is applied;
- a directory whose `forecasts.npz` is not a whole stored zip of `(rows, 9)` float64
  members of exactly its request's windows (a pull the box died in) is never tried and is
  swept;
- the proof re-verifies every cached king copy against its vault manifest (`entry.json`'s
  digest and every file's sha256; only a copy that fails is fetched again) and re-hashes the
  saved reference files against their pin once per directory; the per-rescue chain
  connection is closed;
- once no run is testing (decided / applied) the saved directories are removed.

**The host phase's bound (reaudit 1159f M-B2).** The off-thread retro's first bound is at
least twice one eval-host call's worst case (its own timeout + lane D's lock wait,
`HostWindows._wait`), and it is moved past every further host call (the windows request, the
Timestral spot check, a rescue's reference chunks), so a host phase waiting on lane D's
lock is never walled for it.

**Reads.** Every reply member is read per window or refused: a member that cannot be read
lazily (not stored, not these windows) is infra (`PodInfraError` / `DispatchError`, retried),
never read whole (audit 1161 LOW-1).

**Beside lane D (owner 2026-12-30; audit 1163).** No lane B JOB step needs the eval host's
lock to itself (the Timestral reference runs on the judge pods; every lane B eval-host call
polls the shared lock with lane D's priority), so the validator loop hands lane B a boundary
while a lane D step runs when (a) it holds no retro work (`Dispatcher.beside_lane_d_ok`: the
disguise off, or its enforce retro applied; never in shadow) and (b) the box has at least
3 GiB available. Beside lane D at most 2 jobs hold a pod at once (`BESIDE_LANE_D_WIDTH`),
re-evaluated before EVERY job attempt (`pod_scores.BesideLimiter`; final audit MED-6: a lane D
step starting mid-boundary narrows it, one ending widens it again), and each job re-checks
the memory before its start, its pull and any box re-score (`pod_scores.mem_guard`). Short of
it at the start, the job is deferred at once (ours, no attempt spent); at the pull and a box
re-score (the pod's work is already paid for) it re-checks every 30 s for up to 10 min
(`MEM_WAIT_S`; final audit MED-5) before it defers. A memory shortfall logs its own CRIT
`laneb_mem_short` (a disk one `laneb_disk_short`).

**The statistic.** Each challenger job also gets ONE copy per family of EVERY parent
WITHHELD from the job (the host's `dis_public`, above; at most `disguise_windows_per_family`
per family when that is > 0; never a series the job scores, never an aug-guard parent; one
per series; `mvmix`, when configured, served first since it needs a multivariate parent). Under `enforce` the
copies are scored windows: appended AFTER the job's shuffled windows, they ride the fresh
sandbox launch after its own batches with every check (walls, NaN, audits). Under `shadow`
they never enter the job's request: they travel in `req/shadow_dis/` and the pod runs them
AFTER the job's whole flow (its reply already written) in SEPARATE launches of the trusted
reference, the base model, the arch king when one sits and the entry; every fault, timeout or
skip (past 0.8 x `job_timeout_seconds`) is recorded only (`reply.shadow_dis`, arrays in
`shadow_dis.npz`), their walls never enter `wall_ratio` / `worst_batch_ratio` / `too_slow`,
and there is no audit, decoy, export or verifier for them (the box allows the pod 1.5 x the
job timeout so they can never time the job out). Per copy the verdict's own
`base_skill` statistic, entry vs bar on the same copy. Disguised point = the AVERAGE over
families of each family's mean. `target_lcb` = studentised LCB of `(1 - w) live + w
disguised` (`w = public_weight`) from ONE joint cluster bootstrap (`stats.joint_boot`: the
live half one draw, every family one joint draw over the parents' shared dataset clusters, so
a copy is resampled with its parent's cluster). Pass = `target_lcb >= gain_margin`, a
positive combined point, the disguised half's own LCB `>= -tau_public` and the live guard.
`enforce` signs it (the row's `target_lcb`, `public_lcbs.public`, `public_gain`,
`n_public` are the disguised half's; the frozen single-target shape is unchanged, so the
frozen 890fe6d1 `passed => target_lcb >= gain_margin and public LCB >= -tau` holds).
`shadow` signs the off row; the rule's verdict goes to
`<state_dir>/laneb_disguise/<settlement>/<sha256(job key)[:16]>.json` and one
`laneb_disguise` log line per job (signed vs rule passed / LCB, per-family `[n, mean]`,
copy counts, `would_change`, and the shadow launches' own records). A shadow job's request,
batches, audits, walls and signed row are those of the off job (tested with a NaN-on-copies
and a slow-on-copies entry).

**Floor diagnostic** (record only, never decides): the lane B judge image has no
Timestral-209M runner, so it is recorded `not computed` with that reason, plus the entry's
disguised edge over the pinned base model Chronos-3 (`base_q`, already forecast on every job)
as the proxy.

**The retro chain replay.** The chain = `LaneBState.history`'s arch wins in crown order
with each crowning job's signed row; genesis = the pinned reference. Vacates for a king's
OWN cause (could not run, window faults in `bar_fault_strikes` jobs, a lost re-check, the
lineage rule) are walk events at the settlement of their cause: a vacated survivor hands the
throne back to the reference. The judge pods (`pod_job` request `retro`; owner 2026-12-30:
one king per pod, in parallel, up to `max_parallel_pods`, see
[Scaling across pods](#scaling-across-pods-owner-2026-12-30)) score every past
king (each in its own sandbox launch) and the reference on fresh disguised copies drawn at
that settlement (no live, no public window), with the RUN CHECK a sitting king gets: every
batch, finite well-formed forecasts, and the hidden singleton audit (`retro.audit`,
`singleton_audit_fraction`; a difference beyond `singleton_tol` is `batch_coupled`). A failed
run check is a crash: that king's crown fails, so the walk falls back to the previous standing
king automatically (the per-king result is in the record's `run_checks`). Live half: lane B
stores no per-window live rows, so each step uses the crown's ORIGINAL signed `live_gain` /
`live_lcb` as `N(live_gain, se)`, `se = (live_gain - live_lcb) / 1.645`, independent of the
disguised draw (the 2026-12-28 crown replay's approximation; it reproduced all six signed
target LCBs within 0.001). A pair that never duelled takes a DIRECT signed job of that pair
when one exists, else the CHAINED mean (the challenger's live gain + `R(its opponent) -
R(the surviving king)`, `R` = the signed live means along the actual chain, a direct job
against the reference preferred); every step records `exact` / `direct` / `chained`. A
king's own crash fails its crown; anything else (pod, reference, base model, a vault fetch,
a short family) leaves the replay incomplete and it is retried next settlement. The retro
pod is scrubbed (`Transport.scrub`: the request with every king's weights, the output, the
sandbox stages) before it is terminated, like every judge job (2026-12-29 dry run).

`enforce` (once): the run record `disguise_retro:run` (lane B state, ledger fields that
every ledger walk skips) is written at the first enforce boundary; a complete replay is
`decided` (survivor, failed, passed, steps, vacates, run checks) and the NEXT fold applies it
first: the sitting king is vacated (`vacated = "disguise_retro_failed"`) unless it is the
survivor, the survivor is RESTORED from the history with its ORIGINAL crown (`merge_block`),
so the frozen checker sees a held slot (a `stale` info row carries `disguise_retro` when
nothing is vacated, e.g. into a vacant slot); no crown survives = the slot reopens against the
reference. While decided-not-folded, `sitting_bar` already names the survivor, so the queue
is planned against it. Never again once `applied`. Under `enforce` NO challenger job is
planned until a fold has APPLIED the outcome (`Dispatcher.retro_hold`: run record absent,
`testing` or `decided`; 2026-12-29 dry run: at the flip ~27 queued jobs ran against the
reference before the retro and all folded stale): the boundary runs the retro and plans
nothing (an earlier settlement's queued job is abandoned as stale, never charged; the entries
keep their place). `shadow`: at the first shadow settlement (then every
`disguise_retro_shadow_every` settlements when that is > 0) a COMPLETE run counts (a failed
run is retried at the next boundary; a re-call of the same boundary never re-runs), the
outcome is written to
`<state_dir>/laneb_disguise/retro/<settlement>.json` and logged (`laneb_disguise_retro`:
each step, the survivor, who would be vacated); nothing in state changes. The retro job is
not a challenger job and is exempt from `judging_paused` (#1154).

Arming sequence (owner decisions; flip order fixed 2026-12-29):

1. Deploy: the eval host first (its `host_windows` answers `dis_public`), then the box.
2. `disguise_mode = "shadow"`; review the job records and the shadow retro.
3. Flip WITH `judging_paused = true` KEPT: set `disguise_mode = "enforce"` only. The paused
   boundary still runs the retro (it is exempt from the pause), decides, and the next fold
   applies it (restore the survivor / reopen), paused or not. Nothing is judged meanwhile.
4. After the `laneb_disguise_retro ... applied` fold (run record `applied`): clear
   `judging_paused` (one change, a restart). The queue is then planned against the restored
   king under the disguised statistic.

Clearing the pause before step 4 is safe too (`retro_hold` keeps the queue waiting until the
fold), but it is not the documented order.

Tests: `tests/unit/test_laneb_arch_disguise.py`; G2 (frozen 890fe6d1):
`test_g2_frozen_passes_the_disguised_verdict_rows`,
`test_g2_frozen_passes_a_restore_into_the_vacant_slot_and_the_next_challenger`,
`test_g2_frozen_passes_the_disguise_retro_outcomes`.

### The duel rule (owner 2026-12-29; identical to lane D)

docs/LANE_D.md "The duel rule" is the rule; lane B specifics:

- **Timestral on the copies.** Owner 2026-12-30: the judge pod itself forecasts the pinned
  Timestral-209M on the copies (request `timestral`: the pin's repo, revision and both files'
  sha256, plus the copies' positions; `pod_job.compute_timestral`). The trusted parent fetches
  the pinned files like the base model's (`ensure_pinned`, sha256-checked) and runs
  `cascade.laneb_arch.host_reference` (the code the eval host ran) in its own process over
  that local snapshot (`--snapshot`; the weights' sha256 is checked again before load), on
  the judge image's frozen environment (its `uv sync --frozen --all-extras` carries the
  `[marketcast]` extra: timestral a534bdbd on torch 2.4.1). Only histories go in. The
  forecasts come back as `tim_q` (`shadow_dis.npz` under shadow) and the box scores them
  with lane B's own scorer, exactly as the entry's and the bar's. A failure is ours
  (enforce: the pod's `infra`, or `reference_unavailable` when `tim_q` is missing; retried,
  never charged; shadow: recorded). The box's bound on the pod grows by
  `timestral_allowance_s(copies)` (900 s + 0.12 s a copy: the weights fetch plus 4x the
  eval host's measured ~0.03 s a copy), and the pod stops its own Timestral run 300 s
  before that (`timestral.timeout_s`). Nothing of lane B waits on the lane D eval host's lock
  for the reference any more (before: chunks of 1,000 windows under the shared lock, serial
  across every lane B pod). `HostWindows.reference` is kept only for the rescue of a
  pre-fan-out retro reply. The floor's scale is the job's bar.
- **Rows.** A disguised verdict passes only at `LCB >= disguise_margin`
  (3%): a row with `1% <= LCB < 3%` is signed `passed = false`, so the
  frozen 890fe6d1 rule `passed => LCB >= gain_margin` holds.
- **Launch safety.** Every parent is shown under ONE group only (the groups
  take the parents in turn), and under `enforce` the copies are mixed with
  decoys (plain re-runs, never a copy's parent) in one seeded shuffle of the
  fresh launch, so no batch or position marks them.
- **Retro.** Hidden seeds as lane D, the registry pinned in the run record,
  a chained live half's se widened by the chain's own signed se (an unknown
  king is a retry, never a silent 0).
  - A rule changed since a crown is never a failed crown (owner 2026-12-29):
    an artifact refusal other than "cannot run" is retried and alerted; past
    `disguise_retro_max_attempts` for that king its crown KEEPS its original
    verdict (CRIT alert) and the replay goes on.
  - A survivor with no original win to restore is never decided; past the
    cap the STATUS QUO stands (the sitting king keeps the slot; nothing
    fails, nothing reopens).
  - Infrastructure (the vault, the pod, the reference, no hidden draw) is
    alerted and retried, never a failed crown; past the cap the retro
    completes with the status quo. The Timestral reference is forecast on
    the last retro pod (owner 2026-12-30); its failure is that pod's infra
    (the attempt is incomplete, one try).
  - A retro never stalls forever and never fails a crown for a cause that is
    not the king's own (coordinator policy 2026-12-29). An exception out of
    the retro (the windows build, a timeout, a state read) is an infra try.
  - Each king on the retro pod has its OWN total deadline, from the job's
    wall cap for its window count (`job_timeout_seconds` per job's worth of
    windows: its live draw + the 5,000-window public cut), times 1.5 for
    SKU and noise margin. Overrunning it is the king's own fault
    (`retro_deadline`: its crown fails, as a too-slow challenger loses).
    Every coupling-confirm call and both confirm launches' boots are bounded
    by the time the king has left. The box bound is above the reference
    plus every king's deadline, so a box timeout is only a dead pod.
  - Under enforce the retro pod runs off the dispatcher thread, so a slow
    or dead pod never blocks lane B boundaries. The boundaries while it
    runs are not tries. A finished infra attempt is counted and the next
    one starts at the same boundary (one try per boundary).
  - The retro rental's TTL covers the pod's own bound (the job pods keep
    `ttl_hours`). The retro fetches kings into its own directory, never a
    judge job's. A pause never terminates the live retro pod and never
    moves the wall; only the startup sweep terminates a recorded retro pod.
  - **The wall** (`disguise_retro_max_boundaries`, at least
    `disguise_retro_max_attempts` + 1 boundaries): whatever the counters
    say, the retro is decided within that many boundaries of its first.
    - A finished result is always read first, so a king's own fault in it
      fails its crown. That includes a result that finishes while the wall
      stops the thread. A finished result is written to the run record, so
      it survives a restart.
    - The wall never fires while the retro pod is inside its own bound.
    - At the wall the retro is cancelled and its pod terminated, then it is
      decided with the status quo (the sitting king keeps the slot, nothing
      fails, nothing reopens). The slot un-holds, and a CRIT
      `laneb_disguise_retro_stuck cause=wall` is logged.
  - A lane B call's lock wait is derived from lane D's
    `disguise_retro_step_seconds`: twice the step, plus one lane D call, plus
    a margin. Between `decided` and the
  next fold the slot still pays the sitting king for that one settlement
  while new jobs already pair against the survivor (`effective_win`).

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

## Public source: the lane D cut (owner 2026-12-29)

Owner 2026-12-29 ~07:45: "move lane B's whole public scoring to GIFT/rmisc" and "lane B and
lane D should be the same for augmentations". `[lane_b_arch] public_source = "lane_d_cut"`
(default `"bench"`: nothing changes until the deployed file sets it; it needs
`public_suites = []`, one source of the public half). Main-only; the signed row keeps its
frozen shape (no new field).

- **The public half** is lane D's public eval itself: the box sends lane D's own settlement
  draw at the boundary block hash (`lane_d.public_draws` from its lane D public indexes) with
  `n_keep` = lane D's keep total (`PUBLIC_KEEP_TOTAL`, 5000), and the eval host's existing
  lane D branch (`host_windows.serve`, `_cut_public_windows` with lane D's keep rule) serves
  EXACTLY the windows lane D keeps and scores at that block hash (GIFT-Eval pretrain + rmisc,
  ~5,000), with their WHOLE histories (up to 131,072 points: the models read their own
  context, MASE scales on the whole finite history as in lane D). No new request key, so an
  eval host one release behind answers it the same. Every kept window is scored
  (`public_windows` is not used), one window per series, never a live series (the live
  half's `series_key`s are taken first), for the challenger and for its bar with the
  verdict's statistic (`base_skill` against the pinned base model), clustered
  `<source>|<dataset>` as lane D clusters its public half. The public guard
  (`public LCB >= -tau_public`) and the combined statistic are unchanged.
- **Augmentation: lane D's rules.** The aug guard's copies are built by lane D's own guard
  function (`lane_d_aug.build_aug_windows`: lane D's parent order, families from
  `aug_families`, every level from the history, each history cut to lane D's
  `max_history` = min(longest context, 32,768)); the parents are the kept windows the job
  scores and the `tsmix` partners are the other kept windows of the same dataset and channel
  count (the BOOM / TIME "suite not drawn" and "twins withheld" rules do not apply). The
  disguised half's parents are the same scored windows, minus the aug parents, histories cut
  to 4096 as the eval host cuts `dis_public` (which is then not asked: the retro still asks
  it, the same cut). The adaptive guard's parents come from the same cut.
- **No launch sees an original next to its copy.** Twins are not withheld, so the fresh
  launch (aug, adaptive and enforce-disguised copies) never re-runs a parent of its copies:
  its decoys and singleton audits are drawn from the plain windows that are not parents
  (`service._rerun_pool`; with no copies it is every plain window, as before). The main
  pass sees the originals; the copies run in their own sandbox launch.
- **Box memory.** The public half is read LAZILY: each window is a `host_windows.LazyRecord`
  over the reply's npz (streamed to a box file, #1157); a field is read from the file only
  when used and never cached. The pod request's `histories.npz` is written one window at a
  time (`service.savez_streamed`), and the pod's forecasts are read per window from the
  stored npz member (`stats.LazyRows`, `os.pread`, the same float64 values `unpack` views).
  Measured with `scripts/laneb_public_cut_memory.py` (the real host request / reply / npz
  path against the real `host_windows.serve` in a separate process, then the real `run_job`
  with a pod in a separate process; see the PR for the numbers).

## Scaling across pods (owner 2026-12-30)

Owner 2026-12-30 ~07:10 UTC, after the one-time disguise retro took more than 2.5 h replaying
six kings on one pod and the queue of 28 challengers was capped at 6 parallel pods by the box:
"why is so fucking slow", "can we have 14 eval pods to clear the deck", "i mean on more pods".
`max_parallel_pods` is the ONLY knob (default 6, at most 16): the jobs of a boundary AND the
pods of the retro.

- **The retro fans out.** Each past king runs on its OWN judge pod, in parallel, up to
  `max_parallel_pods` pods (`disguise.retro_shards`; kings dealt to the pods in crown order;
  slots unchanged). Every pod gets the same copies, order, batches, hidden singleton audit
  and per-king deadline (`king_deadline_s`) as the one-pod request, and runs the 69.02M
  reference too (its walls give that pod's per-batch timeouts on its own GPU, as before; the
  genesis forecasts are the first pod's). The last pod (the fewest kings) also forecasts
  Timestral. No retro pod runs the base model (the replay never read it). Only the first pod
  returns the reference's forecasts (`retro.ref_out`; audit H1: the others still run it for
  their timeouts). The pods are rented FIRST, all at once (audit M1): a failed rent is
  retried (`RETRO_RENT_TRIES` = 2, each with the provider's own offer wait); with fewer pods
  than asked but at least half of them, the kings are dealt to the pods obtained (the
  rental TTL covers that many kings a pod: `retro_pod_timeout_s` for them, + the Timestral
  allowance); with fewer, the attempt is incomplete (one try) and the pods are terminated.
  Each pod's bound is its own; the wall waits while any pod is inside its bound. Any pod's
  infra makes the attempt incomplete and its siblings are terminated at once. The run record
  keeps every pod (`pods`, besides `pod`): the wall and the startup sweep terminate all of
  them. Kings on different pods (possibly different SKUs) are not bit-equal to a one-pod run
  (GPU numerics; audit L2): the result is the same rule on the same copies, and the
  Timestral numbers now come from the judge GPU. A king's result is the one-pod result: the test
  `test_the_retro_runs_one_king_per_pod_and_decides_as_one_pod_does` decides the same chain
  with 1 and 3 pods and compares the outcomes.
- **The pod scores its own windows; the box verifies and aggregates** (`pod_scores.py`). The
  box pulls every forecast first; only then it pushes the targets (`score/`), and the
  trusted parent runs `pod_job score` (numpy only: lane D's `score_window` per window and
  model, the plain history on a live window, `scale_history` on every other half). The box
  fetches the small `scores.npz`, binds every entry to its OWN copy of that forecast by a
  digest of its bytes, and re-scores a secret uniform sample (20 %, at least 400, at most
  50,000 entries) BIT FOR BIT (audit M2); a pod that forges `f` of the entries the verdict
  uses passes with probability at most 0.8^f, which is weak for a small `f` (audit M4), so a
  signed verdict whose LCB (or a guard's) is within `NEAR_BAND` = 0.03 of its threshold is
  re-scored ENTIRELY on the box (`pod_scores.near_threshold`; the retro: any step within the
  band of its bar, `near_steps`). Moving an LCB by 0.03 takes ~47 forged entries at 5,000
  windows (clip 2, weight 0.8), which pass the sample with probability < 3e-5. A table that
  fails its check is deleted (audit M8; the rescue only reloads a table marked verified, and
  checks it again). A table that fails the check beyond floating-point rounding (a mismatch at ULP
  scale is not forgery: the table is still not used, nobody is quarantined; audit 1163
  MED-A3) is a mismatch of its pod. Final audit of #1163 (MED-2/3): until a live
  pod-vs-eval-host comparison has been reviewed, a mismatch (a table, a Timestral sample, an
  unreadable `tim_q`) is LOG-ONLY (CRIT `laneb_pod_mismatch`); with `[lane_b_arch]
  laneb_quarantine_on_mismatch = true` (default false) the pod's executor id and NAT IP are
  excluded from LANE B rentals for 24 h (lane B's own `laneb_quarantine.json` beside its work
  dir; never the shared Lium records other lanes and the trainer rent from, never the
  executor's GPU / site identity). The verdict never depends on it: the eval host's numbers and
  the box's scores are used either way. A near verdict's
  re-decide reads the same Timestral override as the first pass and the job's records are
  written once (re-audit N1); every verdict `judge_both` combines is checked against the
  band, the non-binding one too (N6). Retro pods get the targets only after EVERY pod has
  pulled (audit M3), waiting at most until the slowest sibling's own deadline (its run bound
  + `RETRO_PULL_ALLOWANCE_S`) + `RETRO_SCORE_SLACK_S` (600 s; re-audit N5), else the box
  scores its forecasts; every retro pod's TTL covers the rent phase, the slowest sibling,
  the pull, that wait and its own score step (`retro_ttl_s`).
  Jobs (audit 1162 M3 residual, audit 1163 B1): the public half (lane D's public GIFT-Eval /
  rmisc cut) is shared by every job of the boundary, so a job's targets go to its pod only
  once EVERY other job of the boundary (started or still queued) has pulled or ended
  (`pod_scores.PullGate`); an earlier job never waits with a paid pod: its pod is released and
  the box scores it (in practice the boundary's last job is scored on its pod). Miner code
  never sees a target. Only a verified table is used, and only for the
  exact window, scale flag and forecast bytes it was computed for; anything else is scored
  on the box exactly as before. Any failure of the step is `laneb_pod_scores_rejected` and
  the box scores the job itself (never a verdict change, never a charge). The aggregation
  (halves, bootstraps, guards, the verdict, the signed row) is unchanged, so the frozen
  890fe6d1 checker passes every row (G2 tests), and
  `test_a_job_scored_on_its_pod_signs_the_row_the_box_would` checks that the pod-scored row
  is the box-scored row in off, shadow and enforce.
- **The Timestral spot check (audit M5, re-audit N2, audit 1163 MED-A2).** A secret sample of
  the copies (5 %, at least 64, at most 600) is re-forecast by the eval host's pinned Timestral (histories only; the normal lane
  D lock budget: the job's pod is already released, so waiting costs nothing) and must match
  the pod's `tim_q` within 2 % of the larger of the eval host forecast's mean 10-90 % band
  and the history's mean one-step change (plus 1e-6 of the level; never a share of the
  level). A mismatch: the eval host forecasts EVERY copy and its forecasts replace the pod's
  (`laneb_pod_timestral_mismatch`, CRIT; the pod's mismatch as above). A verdict (or a retro step) near its
  threshold always takes the eval host's Timestral for EVERY copy as well as the box's
  scores. The eval host returning fewer copies is the eval host's fault (unavailable), and an
  override of the wrong length is `reference_unavailable` (never the pod's). The check
  unavailable (the eval host, its lock, ssh) under enforce is `reference_unavailable` (ours:
  retried, never charged; never a pass); shadow logs it. Any other exception is a bug and
  raised.
- **Box disk (audit H1).** Before anything is rented, the box reserves the disk the pulled
  replies will take (`pod_scores.DiskReservation`: every model's flat float64 forecasts,
  from the request; a retro: each king + the reference once + Timestral once) on top of
  every other reservation in flight and a 6 GiB margin, and checks it again before each
  pull; a shortfall is ours and never spends a job's attempt (`Ledger.defer`) or the
  retro's attempt cap (the wall still bounds the run), one CRIT `laneb_disk_short` line per
  shortfall (re-audit N3). A job's reservation shrinks to zero once its reply has landed
  (re-audit N4). A retro attempt a killed box left half-pulled (never rescuable) or one older
  than the run's start is removed before the next attempt; a saved attempt, and a rejected
  one (renamed `rejected_*`, never removed on the spot), is removed one boundary after the
  run's outcome is APPLIED (`_retro_sweep`, audit M7, re-audit N3, audit 1163). The sweep never
  runs while a background retro attempt or rescue is in flight, and it removes a dir only on a
  positive proof (a pod never pulled, an unreadable / foreign / infra reply, at least 15 min
  old); any read error keeps it (final audit HIGH-1, MED-1). At each boundary's start the box
  removes stale
  `laneb_arch_job_*` dirs and keeps the `entries/` cache under 6 GiB (least recently USED
  first, by a touch file; never an open entry, a sitting / restored king or a `*.part`
  download; a removed entry is fetched again). Job pods' Lium TTL covers the job's whole bound
  (its run, the Timestral and score steps, push and pull; audit M6), and a job pod is
  terminated as soon as its scores are fetched (audit L3).
- **A job in flight holds no windows in box memory.** Right after the request is written,
  every window becomes a `pod_scores.SpilledRecord`: its history is read back from the
  request's own `histories.npz`, its target from `score/targets.npz`, only when used; its
  scalars and its forecast row count stay in memory. The pull no longer waits on the box
  lock (it is streamed to disk and every reply is read per window, #1161).
- **Cost and limits.** Lium only, never a Shadeform GPU; ~$0.5-0.8/h a judge pod (the SKU
  ladder's cheapest first, `max_price_per_hour` 2.0). The retro costs about the same pod-hours
  as before, in a fraction of the wall time; a boundary's challengers cost the same pod-hours
  whatever the width. What still grows with the width on the box is DISK: each job in flight
  keeps its request (histories) and its pulled forecasts until its verdict, ~1-2 GB at the
  lane D cut; the disk reservation refuses what does not fit (infra) instead of filling the
  disk. A 6-king retro at ~10.6k copies pulls (6 + 2) x 1.4 GB.
- **Timing (estimates from the 2026-12-30 run, not measurements of this code).** That retro:
  one A6000 pod 04:37 -> 07:42 (~3 h 05) for the reference, the base model and six kings on
  10,627 copies, i.e. ~23 min a model, after ~26 min of eval host windows + Timestral. At 6
  pods each pod runs the reference + one king (~45 min) plus boot / push / pull / its own
  scoring (~15-25 min), the last one also Timestral (~10-20 min): ~1-1.3 h for the whole
  retro. 28 challengers at N pods: ceil(28 / N) waves of one job each (a job is bounded by
  `job_timeout_seconds` 5,400 s; ~1-1.5 h): ~5 waves at 6 pods, 2 at 14 or 16.

## Judge-pod transport (2026-12-31)

On 2026-12-31 from 03:14 UTC, 5 of 9 lane B job runs failed as infra. Each failure
terminated the pod and threw away about an hour of finished GPU work. There were three
failure types:

- **`pull: TimeoutExpired` (twice).** `forecasts.npz` arrived at 0.7-1.4 MB/s from
  87.203.233.x pods, against a fixed 1800 s `ssh tar | tar -x` bound. Other pods delivered
  at about 50 MB/s at the same time.
- **`ssh: TimeoutExpired` (twice).** The run was one blocking ssh with a 5400 s bound
  (`job_timeout_seconds`). Both failures came exactly 5400 s after the push. A run on a
  healthy pod took about 42 min.
- **`ssh rc=255` (once).** The blocking run ssh dropped 14 min into the run.

`cascade/laneb_arch/pod.py` now works as follows:

- **The pull** asks the pod for each allowlisted file's size and sha256 first
  (`reply.json`, `forecasts.npz`, `shadow_dis.npz`; no other name is ever requested or
  written). It then fetches each file in 128 MiB byte-range chunks (`tail -c +N | head -c n`)
  appended to `<name>.part`. A failed chunk resumes from the bytes already on disk, on the
  same pod. The pull gives up after 4 consecutive failures without progress, or when its
  bound passes. The bound is `300 s + bytes / 0.5 MB/s`, which is under the day's slowest
  pod. The finished file must match the pod's size and sha256. A mismatch refetches the file
  once, then fails. A pod that delivers under 5 MB/s after 2 min is logged with its
  `host:port` and pod id (`lane B pod slow pull`).
- **The run is detached.** One launch command, guarded by an atomic `mkdir run/` lock,
  starts `pod_job run` under `setsid nohup`. Its exit code is written to `run/rc`. The box
  polls that file every 30 s. A re-sent launch, for example after an ssh that dropped after
  the job started, attaches to the running job instead of starting a second one. A dropped
  ssh no longer kills the run. Up to 10 consecutive unreachable polls are tolerated. The
  bound is unchanged. A run still going at the bound, or exiting non-zero (`run rc=N`), is
  infra as before, and the run log's tail is logged. A box restart that re-attaches a pod
  whose job is still running, or exited 0, does not re-push code or the request over it.
- **Repeats on the same pod.** Idempotent commands are repeated after an ssh rc 255 or an
  OSError, 3 tries with 30 s and 90 s backoff. These are hello, the code and request pushes,
  `fetch_file`, the pull manifest, the launch and the polls. The short ones (hello,
  `fetch_file`, manifest, launch, polls) are also repeated after a timeout. A bulk push that
  timed out has already spent its 30-60 min bound, so it is not repeated.
- **Never repeated.** The job itself runs only through the locked launch. The pod's `score`
  step is not repeated; if it fails, the box scores the job itself, as before. The scrub
  stays single-shot so it never delays the terminate.

The following are unchanged: verdicts and records, the allowlist and box-side checks, the
pod termination right after the pull or on the final failure, and `max_attempts`. `scrub`
now also removes `run/`. Tests: `tests/unit/test_laneb_arch_pod_transport.py`, which uses a
local `bash`-played pod, and the end-to-end cases at the end of
`tests/unit/test_laneb_arch_service.py`.

## Window independence: flips vs coupling (owner 2026-12-29)

The hidden singleton audit (and the fresh launch's decoys) compares a window's
batched forecast with its singleton re-run (relative mean-absolute difference
over the h x 9 quantiles). The base CascadeMoE network fails that on ~2.5e-4 to
7.5e-4 of windows: 1 - 5 of a window's ~130 tokens take a different top-k expert
set when the batch composition changes (a routing near-tie; max 2.4e-2; also in
the plain repo pyramid, no miner code). Under the old rule one such window was
`batch_coupled`, which vacated kings 462dd07f (9814500) and 1e4f581e (9823500)
and charged entries. Now (`cascade/laneb_arch/coupling.py`):

- a difference above `singleton_tol` (1e-3, unchanged; unflipped windows stay
  <= 2.6e-5) only FLAGS the window;
- after the model's launches close, every flagged window (up to 32, largest
  first) is re-run in two NEW launches: alone (`s2`), then in a batch of another
  composition (`b2`); across launches, so a cache by input hash cannot answer;
- a window is reproduced when `rel(b2, s2)` or `rel(s1, s2)` > `singleton_tol`;
  **gross** when either is > `coupled_gross_tol` (0.1, ~4x the largest flip) or
  the finite pattern / shape differs (at once, no re-run);
  **systematic** at >= `max(coupled_min_windows, ceil(coupled_max_fraction x
  audited))` = max(3, 1 %) reproduced windows; otherwise **flip** (noise);
- entry: gross / systematic = the charged `batch_coupled` loss; flip = nothing.
  Sitting king: gross = the hard strike (`king_could_not_run`); systematic = a
  SOFT strike (counts toward `bar_fault_strikes`, the job closes uncharged);
  flip = nothing, the job is judged on its batched forecasts;
- every reply carries `coupling` (values `d1` / `d2` / `s_rel`, phase, verdict);
  the box adds each flagged window's half and window id plus the pod GPU / SKU
  to the job record (and the row's `coupling` extension), keeps the fault
  detail on a bar fault, and keeps any faulted or flagged `reply.json` under
  `<state dir>/laneb_replies/<settlement>/`.

## Owner reinstate (`reinstate_king`, owner 2026-12-29)

`[lane_b_arch] reinstate_king = "<64-hex king digest>"` (optional
`reinstate_reason`) restores that king's ORIGINAL crown record (hotkey, uid,
round, `merge_block`, `target_lcb`, from the lane B history) into the VACANT
slot at the next fold, once (`cascade/laneb_arch/reinstate.py`), also while
`judging_paused = true`. Its `batch_coupled` bar faults settled before then are
forgiven (no strike). It never vacates a sitting king (recorded `refused`), never
re-queues, un-charges or re-judges a challenger. The record `reinstate:<digest>`
sits in lane B's state (`status = "refused"`, empty digests: every ledger walk
skips it); the receipt carries one `stale` row (`stale_reason =
"owner_reinstate"`, `reinstate` = the record) and the held slot, which the
frozen 890fe6d1 checker passes and pays in full. Remove the key once applied
(a later fold with it set does nothing). The intakes refuse unknown keys, so
the release that knows it must be on both intakes before the key is added.

## Pinned reference (`[lane_b_arch.reference]`)

**Live since 2026-12-22 08:04 UTC** (owner "push this model live as baseline
king"; main validator release rel1222a = rel1220b + #1105):

| | |
|---|---|
| Label | Cascade MoE Base - 69.02M |
| Preset | `cascade-moe-v2-7m` (69,018,208 total, 7,029,344 active parameters) |
| Training | the lane A king's generator corpus (uid 164), seed 824229856147703689, 23,842 steps (one pass over the 50.0B-point corpus), final weights (no LR cooldown) |
| Source | private lane D vault bucket, `key = "lane-b-arch/reference/69.02m-u164-r824229856147703689-leg1-uncooled"` |
| `config_sha256` | `d7c3edc63e8cfbe41023c778f847cc095b90f3f1b79c389c60e62bbcccfa4d67` |
| `weights_sha256` | `9443f53be7b95fb916a8cdba604e101ef9dce47de189278d0301b2f2d0542ad9` |
| `reference_digest` | `f9f797cb91f78f700c03c3611f3d682ec0870aa6ff24d94bdb95a890f868ae15` |
| Public copy | [https://hub.hippius.com/cascade/laneb-reference-69m](https://hub.hippius.com/cascade/laneb-reference-69m), revision `b249ba97657d7086c35d39f3d142a87f81c52587` (`config.json`, `weights.safetensors`, `model.py`, `forecast_wrapper.py`, `manifest.json`, `README.md`) |
| Pull it | `cascade lane-b pull-reference [--dest DIR]`: anonymous, every file checked against `manifest.json` and the validator's pinned sha256s; prints the digest, the stored elements and the cap |
| Parameter cap | `floor(1.10 x 69,020,896)` = **75,922,985** stored elements (the cap counts header elements: 69,018,208 parameters + 2,688 routing-bias buffers) |

From that restart on, the MoE geometry base, the parameter cap, the wall
reference and the vacant-slot bar come from this checkpoint, and nothing
is re-checked against the lane D king. Verdict rows carry
`reference_digest`, `reference_params` and `reference_label`.

Owner decision 2026-12-21: lane B moves to the **Cascade MoE Base - 69.02M**
(preset `deploy/presets/cascade-moe-v2-7m.toml`, alias `7m`: 69,018,208
total and 7,029,344 active parameters). The bar is a **pinned, trained
69.02M reference checkpoint**. Lane B entries then compete king of the hill
among themselves. They are not re-checked against the lane D king.

The rule is armed only by the main validator's `laneb_arch.toml` (lane B
arch is main-validator-only). It is not a consensus term, and nothing in
the signed overlays, `chain.toml` or the contract digest changes. Without
the table, every rule in this document is unchanged: the lane D king plays
every reference role.

```toml
[lane_b_arch.reference]
label = "Cascade MoE Base - 69.02M"
# ONE source: a public Hugging Face repo at a 40-hex commit ...
repo = "<org>/<name>"
revision = "<40-hex commit>"
# ... or an object prefix in the lane D vault bucket ([lane_d_ops] vault_bucket):
# key = "lane-b-arch/reference/69.02m"   (objects <key>/config.json, <key>/weights.safetensors)
config_sha256 = "<64 hex>"
weights_sha256 = "<64 hex>"
```

Every key is checked when the file loads (`reference_problems`), like every
other knob: loading refuses unknown keys, both sources or neither, a
non-commit revision, or a sha256 that is not 64 lowercase hex. The
checkpoint is in the lane D format: `config.json` written by
`pyramid_trainer.save_checkpoint` (`base_arch` + `moe`; the box checks it
with `lane_d.entry_config.check_entry_config`) and `weights.safetensors`.

When it is set, the reference takes these four roles from the lane D king:

| Role | Lane D king rule (no reference) | Pinned reference |
|---|---|---|
| MoE geometry base (`moe_rule`: block count, `d_model`, `expert_hidden`, `shared_hidden`, `top_k`, `experts_per_layer`) | the current lane D king's `config.json` `moe` | the reference's `config.json` `moe` |
| Parameter cap | `floor(param_cap_factor x` lane D king elements`)` | `floor(param_cap_factor x` reference elements`)`: 75,920,028 for a checkpoint of exactly 69,018,208 elements at the default 1.10 |
| Wall reference (`k_arch`, `batch_slack`; the pod's `ref/`) | the lane D king | the reference |
| Bar while the slot is vacant | the lane D king | the reference |
| Re-check vs the lane D king (defence jobs, `lcb_vs_lane_d`, stale on a lane D king change) | on | **off** |

Further details:

- **Fetch.** The dispatcher fetches the reference the way it fetches the
  lane D king. Files are streamed to the box cache
  (`laneb_arch_work/reference/<digest>`), each file is re-hashed against its
  pinned sha256, and they move into place only when both match. It then
  pushes them to the pod's `ref/` slot. The request carries both sha256s
  (`ref.sha256`), and the pod's trusted parent re-hashes `ref/` before
  anything loads it. A mismatch is an infra failure (ours, retried). A Hub
  source is fetched at the pinned revision with no credential.
- **Identity.** The reference's digest is the sha256 of the canonical JSON
  `{"config.json": <sha>, "weights.safetensors": <sha>}` (sorted keys,
  compact separators). It does not depend on the source or the label. Job
  keys use it where they use the lane D king's digest today
  (`<settlement>:<entry>:<reference digest>`, `king_kind = "reference"`).
  Rows and job pins carry `reference_digest`, `reference_params` and
  (rows) `reference_label` instead of `lane_d_digest` and
  `lane_d_king_params`.
- **Timing.** The reference has no reveal time. A job against it is bounded
  by the entry's own reveal: its eval delay and forward margin.
- **Plain KOTH.** A challenger to a sitting arch king has to beat that king
  only. While the slot is vacant (or a vacate is pending) it has to beat the
  reference. Bar faults still vacate a king.
- **Re-pinning.** A row judged under a different reference, or under the
  lane D king rule, is folded `stale` and never crowns. A sitting arch king
  keeps the slot when the reference is armed or re-pinned.

## Published kings

Every crowned lane B king is made public under `champions/lane_b/` (owner 2026-12-26): its model code
(`model/`), `config.json`, the trained `weights.safetensors` and its
`entry.json`. The main validator's `laneb-king-publish` job
(`python -P -m cascade.laneb_arch.king_publish`) copies each one out of the
private vault once it is crowned. Past kings are included.

| | |
|---|---|
| Which kings | every `arch` win in the validator's lane B state: the history (every crown the fold recorded) plus the sitting `wins["arch"]`. The crown block is the win's `merge_block`, the settlement boundary that crowned it. The index only grows, so a vacated or replaced king stays listed. A king vacated as derived from another miner's private entry is marked `"vacated": "derived_from_private"` and is not a public king: `pull-king` never picks it by default. One vacated before it was published is never published. |
| Weights + code | one **public** Hippius Hub model repo per king, `https://hub.hippius.com/cascade/laneb-king-<hotkey8>-<digest12>` (`hotkey8` = the first 8 characters of the miner hotkey, lowercased). It holds the entry's files at their entry paths, `entry.json` and a `README.md` card. A file downloads anonymously from `https://hub.hippius.com/<repo>/resolve/main/<file>`. |
| Signed index | `https://s3.hippius.com/cascade-manifests/champions/lane_b/index.json`, schema `lane-b-index/1`, signed (sr25519) by the main validator hotkey `[manifest] validator_hotkey`, the same key that signs the lane D index. |
| Per-king record | `https://s3.hippius.com/cascade-manifests/champions/lane_b/<digest>/PROVENANCE.json`: the index entry, the entry's files (sha256 + bytes) and the public links. |

The index looks like this (`kings` ordered by crown block; `sitting` is the
current king's digest, `null` while the slot is vacant):

```json
{"schema": "lane-b-index/1", "signer": "<validator hotkey>", "signature": "<128 hex>",
 "sitting": "<digest>",
 "kings": [{"digest": "<64 hex>", "hotkey": "<ss58>", "uid": 200, "crown_block": 9802800,
            "round_id": "...", "target_lcb": 0.2596, "bar_digest": "<digest it beat>",
            "format": "laneb-arch/1", "context": 4096,
            "hub_repo": "cascade/laneb-king-5ccz2myt-3ef325782e02"}]}
```

The signature covers the canonical JSON of the index without `signature`
(sorted keys, compact separators). The digest is the sha256 of the king's
canonical `entry.json`, the digest the intake assigned. A copy is genuine
when `entry.json` hashes to the signed digest and every file matches the
sha256 and byte count that `entry.json` lists.

From the miner CLI (read-only, no credential; nothing is imported or run):

```bash
cascade lane-b kings                       # every king, its uid, crown block and public links
cascade lane-b kings --json                # the same, plus each king's links object
cascade lane-b pull-king --out ./laneb-king   # the sitting king (else the newest crown)
cascade lane-b pull-king --digest 3ef325782e02 --out ./laneb-king-3ef3
```

`pull-king` verifies the index signature against `[manifest]
validator_hotkey` and then checks every file. It writes `--out` only when all
of them match, and adds `PROVENANCE.json`. The `model/` code is
miner-submitted, so read it before you run it.

Operator side: the `cascade-laneb-king-publish` service and timer
(`deploy/laned/systemd/`, docs/OPERATOR.md "Lane D recurring jobs").

## Images

Both images are built by CI (`.github/workflows/publish-laneb.yml`, on a
`laneb-v*` tag) and pinned by **digest**, never by tag.

| Image | Dockerfile | Pin | Contents |
|---|---|---|---|
| `ghcr.io/tensorlink-ai/cascade-laneb-judge` | `deploy/laneb_judge/Dockerfile` | `[lane_b_arch] pod_image` | Lium DinD base (pinned by digest) and the frozen `uv.lock` environment at `/opt/cascade/.venv` (torch 2.4.1+cu124, Python 3.11). No code, no credentials, no model files. A `.pth` puts the pushed release tree (`/workspace/laneb_arch/code`) on the path. |
| `ghcr.io/tensorlink-ai/cascade-laneb-base` | `deploy/laneb_base/Dockerfile` | `[lane_b_arch.base_model] runtime` | chronos-forecasting 3.0.0, transformers 5.27.0, torch 2.7.1+cu126 (pinned base). Runs with no network and a read-only root. |

Model files are not baked into either image. On the pod, the trusted parent
process (never the sandbox) fetches each pinned public file from the Hugging
Face Hub. It fetches at the pin's 40-hex `revision` and checks the sha256 of
every file (`pod_job.ensure_pinned`); a mismatch is an infra failure.
`CASCADE_LANEB_FETCH_PINNED=0` turns fetching off (pre-staged files only).

`deploy/laneb_arch.mainnet.toml` is the validator's config with these pins.
It ships with `enabled = false`, and the live `[lane_b_arch.reference]` values
sit there as a commented block (the template stays unarmed).

## Deploying and arming (all owner decisions, in order)

1. **Validator release.** Pick this code into the validator release line. It
   stays inert without `laneb_arch.toml`.
2. **Judge dispatcher** (`cascade.laneb_arch.dispatch`, built into the
   validator). On the MAIN validator with the track enabled and
   `--lane-d-inputs` set, the poll loop hands each settlement boundary to the
   dispatcher's own thread (never while lane D's step runs):
   - it reads the revealed entries from the intake's queue file and fetches
     each from the private vault, streamed to disk and re-hashed; it fetches
     the current lane D king (and a sitting arch king) the same way;
   - the lane D eval host cuts the windows (`cascade.laneb_arch.host_windows`,
     under the host's request lock): each job's lane B live draw from the
     newest pinned `pool_d` snapshot (lane B's own pool with `live_pool_pins`
     / `live_pool_root`), cut by lane B's live rules, and the public half: the benchmark
     suites' draw from the host's copy under `public_bench_root` when
     `public_suites` is set, else lane D's public draw read from the host's
     mirror. The box never loads a snapshot or a suite;
   - box memory (2026-12-28): the plan request (`stubs_only`) returns each
     job's candidates as stubs only (`window_id`, `source`, `series_id`,
     `pool_series_id`) and the drawn count, which is all the floors and the
     draw need. Each job fetches its own drawn windows (histories + targets)
     from the eval host when its attempt starts, under the box lock, and
     drops them when it returns. The host re-derives the candidates and the
     draw from the same snapshot, pins and live rules; `run_job` re-draws
     from the fetched list and checks the plan-time `window_ids_sha256`, so
     the fetched windows are the planned ones. A failed or short fetch is
     infra (retried, never charged). Box memory is one job's windows (~46 KB
     a window, ~190 MB transient at 2000), not one per waiting entry
     (`scripts/laneb_window_memory.py` measures it). An eval host one release
     behind ignores `stubs_only` and still sends every drawn window: the box
     drops them after planning and fetches per job as usual;
   - `service.plan_jobs` plans the jobs and `service.run_job` runs each on an
     on-demand Lium judge pod (any type on the ladder L40S / L40 / RTX 6000
     Ada / A6000 / A40 / A100 / H100, never Blackwell, cheapest $/h first;
     at least 44 GB VRAM and a host RAM floor scaled by Lium's pod cgroup;
     a price cap; the balance checked before every rent; a Lium TTL as
     backstop). An empty listing is re-polled for up to 15 minutes, a launch
     that loses its executor moves to the next offer, and an executor whose
     pod never readied or failed the handshake is not rented again. The
     entry and its bar run on the same pod, so the type never biases a
     verdict. The pod is terminated after its job. Before the terminate
     (success or failure), the box deletes the entry, any private king
     files and the job request from the pod (`Transport.scrub`, owner
     2026-12-26; event `stage=scrub`), so a failed terminate never leaves
     a miner's weights on a third-party host.
   - A boundary's jobs run in parallel, each on its own pod, up to
     `max_parallel_pods` (default 6, at most 16; owner 2026-12-30) at once, so they finish
     together and the next fold sees every verdict. On 2026-12-23 at 9785700
     three jobs ran one after another, only the first finished before the
     fold, and the other two folded stale. Two sibling rents never take the
     same executor: an executor is claimed under the provider's lock when it
     is launched and released when its pod is terminated. The box-side
     heavy steps (building the request; aggregating the verdict) run one
     job at a time under a box lock, so N pods do not multiply the box's
     memory; the pull (streamed to disk) and the pod's own scoring run
     outside it (owner 2026-12-30, see
     [Scaling across pods](#scaling-across-pods-owner-2026-12-30)). A job that raises does not stop its siblings. When every
     job has ended, any pod still recorded alive is terminated, then the
     boundary is retried as before.
   Our-side failures retry up to `max_attempts`, then the job is abandoned
   (never paid, never charged). Jobs of a passed settlement are abandoned at
   the next boundary. At startup, pods the ledger still records are
   terminated. A job runs on a shadow copy of its ledger record that is
   merged under the lane B state lock, and a merge never overwrites a folded
   job. Verdicts fold at the next settlement commit.
   **Judging pause** (owner 2026-12-28, `judging_paused = true`, default
   false; read at startup): no job is planned and no eval-host call or rental
   is made. Every open job (queued, running or failed) is abandoned as infra
   (never charged, event `judging_paused_abandoned`), so its entry stays open
   and keeps its place in the queue, and any pod the ledger still records
   alive is terminated. The fold crowns nothing: a due vacate still lands and
   judged defences close, but judged challenger rows stay judged and
   unfolded (no receipt row) and fold normally at the first fold after
   unpause. A vacant slot keeps burning and a sitting king keeps its slot.
   Main-only, no signed field. The intakes refuse unknown keys, so move them
   to a release that has the knob before adding it.
3. **Intake.** The private intake runs as its own service,
   `deploy/cascade-laneb-arch-intake.service`
   (`python -P -m cascade.laneb_arch.intake_main`, port 8792, loopback behind
   Caddy). It marks reveals and closes entries the arch ledger finished,
   reading the validator's lane B state read-only.

   **Real-data guard keys (owner 2026-12-31): release first, keys after.** `laneb_arch.toml`
   refuses unknown keys, so EVERY reader of it must run a release with the guard BEFORE any
   `disguise_real_guard*` key appears in the file, even `disguise_real_guard = "off"`; a reader
   on an older release refuses the whole file. The readers: the validator
   (`cascade/laneb_arch/runtime.py`), the intake (`cascade/laneb_arch/intake_main.py`, its own
   systemd unit), and the `cascade.laneb_arch.lineage` and
   `cascade.laneb_arch.bench_entry_drive` CLIs. Order: deploy the release to all of them and
   restart the validator and the intake (outside a scoring window); then add the keys
   (`"shadow"` first); `"enforce"` only after the shadow numbers, the king's included, were
   reviewed. The guard needs `disguise_mode = "enforce"` and `public_source = "lane_d_cut"`;
   set it `"off"` before taking the disguise off enforce.

   **Crown multiplicity (owner 2026-12-31): release first, key after.** The same rule applies
   to `multiplicity_cap`. Every `laneb_arch.toml` reader (the validator, the intake
   `cascade/laneb_arch/intake_main.py`, and the `cascade.laneb_arch.lineage` and
   `cascade.laneb_arch.bench_entry_drive` CLIs) must run the release before the key appears
   in the file, even `multiplicity_cap = 1`. Order: deploy the release to all of them, restart
   the validator and the intake (outside a scoring window), then add
   `multiplicity_cap = 10`. The knob is read at startup, so the validator needs one more
   restart (outside a scoring window, and best between boundaries). It takes effect at the
   next boundary's plan. A boundary that already has unstamped challenger jobs (armed
   mid-boundary) is frozen at `m = 1`, and jobs already planned keep the `m` on their
   records (none = 1). It is main-only: no signed field and no satellite change.
4. **Config.** Copy `deploy/laneb_arch.mainnet.toml` next to the validator's
   state db as `laneb_arch.toml`, then set `enabled = true`. To arm the
   pinned reference, fill in `[lane_b_arch.reference]` (commented out in the
   template) with the trained 69.02M checkpoint's source and sha256s, then
   restart the main validator outside a scoring window. To draw the public
   half from the benchmark suites, stage them on the lane D eval host
   (`gift-eval`, `boom`, `time` and `fev`, with their revision markers and the
   fev `manifest.json` / `tasks.yaml`, under `public_bench_root`), then add
   `public_suites = ["gift", "boom", "time", "fev"]`. The eval host's release
   must include `cascade.laneb_arch.bench_public`.
5. **King publication.** Install `cascade-laneb-king-publish.service` and
   `.timer` from `deploy/laned/systemd/` (they ship `--dry-run`; review the
   plan, then add a live drop-in). See [Published kings](#published-kings)
   and docs/OPERATOR.md.
6. **Go-live overlay.** Sign `deploy/overlays/laneb-v2-golive-DRAFT.mainnet.toml`
   (one `arch` slot, `gain_margin` 0.03, the split). Before anyone signs it,
   check it against the live overlay with
   `python -P -m cascade.laneb_arch.overlay_snapshot`.

## Full public bench of one entry (display only)

The verdict's public half is a rotating draw scored per window
(`stats.half_stat`). That is not the benchmark score. To get an entry's
official GIFT-Eval number (BOOM, TIME and FEV work the same way), which you
can compare with the lane D king bench (`lane_d_king_bench/<digest>.json`),
run this from a clean checkout of a release that includes
`cascade.laneb_arch.bench_entry`. Keep `LIUM_API_KEY` in the environment.

```bash
python -P -m cascade.laneb_arch.bench_entry_drive \
    --digest <entry digest> --hotkey <ss58> --suites gift --dry-run   # checks only
python -P -m cascade.laneb_arch.bench_entry_drive \
    --digest <entry digest> --hotkey <ss58> --suites gift
```

- **Pod.** The driver rents one judge pod through `LiumJudgeProvider`, with
  the same SKU ladder, floors, price cap and `min_balance_usd` as judging,
  and the pinned `pod_image`. It runs the lane B handshake. It terminates the
  pod when it finishes or fails, including on Ctrl-C or SIGTERM. A Lium TTL
  of the timeout plus 2 h is the backstop. Do not start it while a lane B
  settlement is judging, because the two compete for capacity.
- **What runs where.** The release code is streamed as a git bundle. The
  entry comes from `<work-dir>/entries/<digest>`, or from the vault when you
  pass `--chain-toml`. The data comes from `--data-src` (default
  `/root/bench_data`: GIFT-Eval, BOOM and TIME at the pinned revisions) or,
  with `--data-ssh user@host:port --data-root /data/bench`, from a host
  holding FEV as well. Everything is streamed with `tar | ssh`, so nothing
  is staged on the box. On the pod, `bench_entry` installs the sidecar's own
  venv: `uv sync --project benchmarks --frozen --extra time --extra fev` (the
  extras of the suites requested), with `UV_PROJECT_ENVIRONMENT`
  forced away from the judge venv. It opens the entry once in the lane B
  sandbox, as `pod_job` does. It runs `cascade-benchmark` with the lane D
  king bench settings: `--num-samples 100 --batch-size 512 --max-series 0
  --bench-method observed_mask/3`. The sidecar's `forecast_wrapper.py` is
  `bench_client.py`. It holds no model and forwards each batch over a
  root-only unix socket to the sandboxed session. Miner code runs only in the
  sandbox.
- **Masking.** The client sets `handles_missing`, so the sidecar never
  forward-fills or back-fills. Inside the sandbox, `bench_mask.py` applies
  the `observed_mask/3` code (`ObservedMaskWrapper`):
  - NaN and left padding become 0.0 and are unobserved in the input mask.
  - The scaler counts observed points only.
  - A patch that is more than half missing is masked as a whole.
  - Multivariate series are forecast jointly, with up to 32 channels per
    input.

  Leading padding is never an attention key. An entry whose `forward` takes
  `pad_mask` gets it natively at its full context (`pad_keys: "native"`).
  Any other entry is never given a patch that is entirely padding: its input
  stops at its own patch boundary (`pad_keys: "trimmed"`). The lane D king
  bench hooks the released pyramid attention instead. A miner's attention
  cannot be hooked safely.
- **Output.** `<work-dir>/bench/<digest>.json` (`laneb-entry-bench/1`) has
  the lane D king bench's fields:
  - `suites.<s>.{crps, mase, n_items, partial, status, bench_method,
    data_revision}`
  - the flat keys `gifteval_crps` and `gifteval_mase`
  - `data_revisions` and `complete`
  - the per-item `rows`
  - the forecast counters (`calls`, `errors`, `pad_keys`)

  The raw sidecar report is in `<digest>.report.json`. A suite with any
  skipped item is `partial` and gets no flat key.
- **The pinned reference.** `--reference --digest <reference digest>` benches
  the pinned `[lane_b_arch.reference]` (`<work-dir>/reference/<digest>`)
  instead of an entry. The judge opens it as `which = king`: the release's
  pyramid loaded from `config.json` and the weights, with no miner code.
  `--context` sets its context; the default is 4096, the lane D context
  the judge gives it.
- **Side inputs.** An entry that declares `calendar/1` or `graph/1` is
  benched with them supplied exactly as the judge supplies its PUBLIC half
  (`side.side_request`). A public window has no known origin or step, so
  `calendar/1` is all zeros (unknown) and `graph/1` is `[X, X, X]` of the
  window's own history (a singleton cohort, `side.graph_features`). Both are
  computed by the trusted bench server from the histories the sidecar sends.
  The server never receives a target, a timestamp or a series id. `text/1`
  and `vision/1` need the judge's pinned encoders and are refused. The result
  records the rule under `side_inputs`.
  `--side-calendar timestamps` is a labelled DIAGNOSTIC and is not the
  judge's rule. It applies to GIFT-Eval only and needs an entry that
  declares `calendar/1`. `calendar/1` then gets each window's real origin
  from GIFT-Eval's own metadata: item `start` + `freq`, the first target
  period (`bench_anchor.py`). The origin is looked up by the history, so
  target values are never read. The result says
  `side_calendar: "timestamps"`.
- **Disguised data (diagnostic).** `--data-revision-override <label>`
  benches a transformed copy of GIFT-Eval, BOOM or TIME (same layout and
  configs, each series mixed or augmented, e.g. for a memorisation test)
  instead of the pinned data. The copy's `_cascade_revision.json` must carry
  `<label>` as its revision (put the copy's manifest sha256 in the label). The
  driver refuses FEV, a label equal to a pinned revision and, for local data,
  a marker without the label. The result expects the label, keeps the real
  pins in `pinned_revisions` and is marked `disguised: true`. Pinned data
  under the flag is a revision mismatch, so the result is not `complete`.
  The default output is `<work-dir>/bench/<digest>.<label>.json`, so it never
  replaces the entry's real bench file.

## Tests

- **Box (torch-free, in CI `laneb-v2-gates`):** `tests/accept/laneb_v2` and
  `tests/unit/test_laneb_arch_*.py`. The torch half of the bench mask,
  `test_laneb_arch_bench_mask_torch.py`, runs in the full CI suite. King
  publication: `tests/unit/test_laneb_arch_king_publish.py`; the miner's
  `kings` / `pull-king`: `tests/unit/test_miner_lane_b_kings.py`.
- **Judge pod (torch):** `CASCADE_LANEB_POD=1 pytest tests/unit/test_laneb_arch_pod_v2.py`.
