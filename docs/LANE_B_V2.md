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
  lane D live pool (one window per series per job), each at its own GIFT band
  horizon, plus a public half (below). A multichannel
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
log retention per transform).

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
- **Aug copies** (`cascade/laneb_arch/augment.py`, tag `laneb-arch-aug/1`).
  Each parent gets one copy. Its seed is `sha256("laneb-arch-aug/1:<boundary
  block hash>:<settlement>:<parent window id>")`, so the copy is the same for
  every job of a settlement and different under another block hash. Every
  parameter is continuous and drawn from that seed. A copy is:
  1. a random affine map `a x + b`: `log a ~ U(-1.5, 1.5)`, `b ~ U(-2, 2) x`
     the history mean `|x|`. It is never undone. The statistic is
     affine-invariant: the base-skill CRPS term is a ratio of pinball losses
     over the same `sum |y|`, and MASE does not depend on scale or shift. A
     test checks this;
  2. then a stack of 1-3 transforms in a random order. `mix_live` is always
     in the stack when its partner pool is non-empty, and `tirex` and
     `spikes` join it as a random subset:
     - `mix_live` (TSMixup) mixes the series with 1-2 fresh live-pool
       partners. A partner is a series the job does NOT use as a live
       window, with `h' >= h`. It is aligned at the cut: its history ends at
       the cut and its first `h` target points fill the target span, so no
       partner target point is ever in the history. If the pool is empty,
       there is no `mix_live`; it never falls back to in-job partners.
       Components are mean-scaled. The public series gets
       `lambda ~ U(0.2, 0.5)`, so the partners always hold at least half,
       split `U(0, 1)` between two. The mix is rescaled to the public
       history's mean `|x|`. The partners' futures are post-reveal data that
       nobody could have trained on;
     - `tirex` is a piecewise-linear amplitude envelope with at least 3 knots
       inside the target span (plus 0-6 more anywhere, at continuous
       positions and levels in `[0.4, 1.6]`). With p = 0.5 it also censors
       at a continuous history quantile, so at most 25 % of the history
       points are clipped;
     - `spikes` adds 1-6 Gaussian bumps with a continuous centre, height
       (2-8 history standard deviations, either sign) and width (0.3-4
       steps).

  `mvmix` (the Chronos-2 multivariatizer) was dropped: a regression on the
  history identifies it completely.

  History and target are transformed together, then split at the cut. Every
  level comes from the history only. NaN stays NaN, and a mix is NaN
  wherever any component is. Leading all-NaN columns are trimmed as
  `build_window` trims them. The pod builds its observed mask from the NaNs.
  A copy is redrawn when it fails lane D's scorability (a target with a
  finite point and scale, no dead target channel, a finite history suffix
  of at least 128 points), when it is unchanged, or when its target is
  constant.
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
  `aug|<parent id>|<stack>` on the box. The pod sees only per-job opaque ids
  in the shuffled order. Aug copies are never smoke windows. Targets never
  leave the box.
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
  the mean x per stack (`by_family`) and per transform (`by_transform`).
  `enforce` turns a pass with a failing guard into a fail and appends the
  reason to `guard_reason`. A king crowned before the flip is re-tested once
  at the flip (next section).
- **Frozen-safe.** The signed row's existing fields and its
  frozen-derivable verdict are untouched. The guard only ever turns a pass
  into a fail and only adds fields, so every guarded row is still a
  frozen-format single-target row. G2 runs the frozen 890fe6d1 checker on
  guarded receipts.
- **Memorisation capacity** (`augment.memorisation_bits`). This is a lower
  bound on the seed-driven entropy of ONE copy. Each continuous parameter
  is read only at a 1 % resolution (6.6 bits), and a position at one step.
  - The affine map gives 13 bits.
  - `mix_live` gives about 24 bits with one partner from a pool of 2,000
    (11 bits for the pick, 13 for the weights), and more with two.
  - `tirex` gives about 50 bits at `h = 48` from its three forced
    in-target knots and the two end levels.
  - `spikes` gives about 25 bits for a single spike in a 4,096-point
    series.

  The smallest possible stack (the affine map + `mix_live`) carries at least
  37 bits per copy, about 2 x 10^11 versions. A typical stack carries 60-100
  bits. Pre-training on 10^9 augmented copies of every public series covers
  at most 0.5 % of the smallest stack's space, and far less of a typical
  60-100-bit stack. Every settlement draws a new block hash, so that
  training covers none of the next settlement's copies.

  Entropy is not the binding limit, though. A model can be trained to be
  INVARIANT to the transforms. It cannot know the live partners' futures:
  they did not exist at training time, and they hold at least half of every
  `mix_live` copy. The best an invariance-trained memoriser can do on a
  copy is its honest skill on the partners' share plus its memory of the
  public share. Its edge from memory is therefore bounded by the public
  component's weight (`lambda <= 0.5`, as the red team noted). Under the
  min-credit rule, that is all the public credit it can get.
- **Gaming.** Twins are withheld and the decoys are mixed in, so a model
  cannot pair a copy with its original. Opaque, shuffled ids hide which
  windows are copies. The fresh launch defeats hash caching. The higher
  audit rate on aug windows defeats batch-coupled detection. The min-credit
  rule makes sandbagging worthless. The verdict statistic defeats
  median-only memorisation. The families are pooled rather than given a
  minimum each.
- **Pod cost.** With `public_windows = 2000`, the main pass holds 4,000
  windows (2,000 live + 2,000 public). The fresh launch adds 1,200 batched
  windows (800 aug + 400 decoys), 30 % more batched forecasts per model.
  The singleton audits rise from about 200 (5 % of 4,000) to about 360,
  adding the 20 % of the aug copies. Each miner model also boots and loads
  one more time. The reference forecasts the 1,200 fresh windows too, and
  the base model forecasts the 800 copies. Size `job_timeout_seconds` from
  a shadow run's walls before enforcing.

## Retrospective aug re-test of the kings (owner 2026-12-27)

When `[lane_b_arch] aug_guard_mode` is first `enforce`, the king earning at
that settlement is re-tested once. A king that fails is burned
(`cascade/laneb_arch/retest.py`, `Dispatcher.aug_retest`, `crown.fold`).
While the mode is `off` or `shadow` nothing runs and nothing changes. There
is no extra knob and no activation block: the re-test arms with the mode.

- **What is re-tested.** Lane B pays one slot (pure KOTH), so only the
  sitting king earns. Owner 2026-12-28: every king (lanes B and D) is graded
  against ONE fixed reference, not the model it beat. The reference is
  `[lane_b_arch] aug_retest_reference = "timestral-209m"`:
  [mistralai/Timestral-209M](https://huggingface.co/mistralai/Timestral-209M)
  at revision `9874d252ab0aae16f7f7c999f98f98d6ad7d8365`. The pin is in
  `cascade/shared/retest_reference.py`:
  - `model.safetensors`: sha256 `1456effb…ad7d2b7fa`, 837,271,648 bytes.
  - `config.json`: sha256 `1764139b…4538bfd8`, 1,130 bytes.

  It runs on torch 2.4.1 through the `[marketcast]` extra (timestral at git
  commit a534bdbd). **Weights licence: Modified-MIT with a revenue
  restriction**, as with Timestral-28M (the code is Apache-2.0).
- **The rule.** The king sits in the entry slot and the reference in the
  bar slot. Each king is judged on an ordinary judge-pod job with the aug
  windows and a fresh draw. It passes when the augmentation guard's
  combined LCB reaches `aug_retest_bar`. The public half is credited at
  `min(public, aug / aug_credit_div)` (live `aug_credit_div = 0.3`). An
  absent bar means `gain_margin`, the rule a challenger meets under
  `enforce`. The frozen verdict is not re-run.
- **Dormant until wired.** No reference configured means the re-test never
  starts, even under `enforce`. The judge pod has no reference runner yet,
  so a configured reference is planned, logged (`reference_unavailable`)
  and retried at every settlement. It is never a fail. The reference is to
  be scored once per window set and cached.
- **Fail.** The king is vacated at the next fold through the existing vacate
  path: a `stale` receipt row with `vacated = "aug_retest_failed"` and the
  numbers under `aug_retest`. Its share goes to `burn_uid` (the empty
  slot's remainder burns). Nothing is redistributed.
- **The throne.** When the sitting king fails, the earlier arch kings are
  re-tested one at a time, newest crown first, each against the same
  reference, until one passes. That king goes back on the throne with its
  original crown block, so the frozen checker sees a held slot. If none
  passes, the slot reopens against the pinned reference, as with the
  3ef32578 lineage vacate. An earlier king vacated for a cause of its own is
  never a candidate: it could not run, it faulted in `bar_fault_strikes`
  jobs, it lost a re-check, or it was vacated as derived from private.
  Rows judged against the failed king fold `stale`. Once the outcome is
  recorded, new challengers pair against the king that goes back.
- **Pass.** Nothing changes. The numbers ride a `stale` info row
  (`stale_reason = "aug_retest"`, `passed = false`).
- **Once, restart-safe.** The run record `aug_retest:run` lives in lane B's
  state file beside the job ledger. It holds the king at the flip, the state
  (`testing`, `decided`, `applied`, `no_king` or `moot`) and the per-king
  results. It is never written twice. Each re-test job is
  `<settlement>:<king>:<bar>:aug_retest`. It is never folded, rate-limited
  or counted as a bar strike. A crown or another vacate during the walk
  makes the run `moot`: the new king was judged under `enforce`.
- **Retried, never failed.** A re-test that cannot be computed is planned
  again at the next settlement and is never counted as a fail. That covers
  a pod, eval-host or vault failure, floors short, too few aug windows,
  the bar's own fault, missing forecasts and a bar that is not available.
  The king's OWN fault is a fail, as it is for a challenger (a charged loss)
  and for a defence: it cannot run, or its forecasts are non-finite or
  malformed. While the walk is open the sitting king keeps the slot.
- **Cost.** One judge pod job per king tested, one at a time, before any
  challenger job of that settlement. It is about one challenger job's pod
  time (the same windows, the aug pass included). That is normally one job
  at the flip. Earlier kings cost one more job each, only after every newer
  king failed.
- **Logs.** Per king: `laneb_arch_event stage=aug_retest status=ok|fail`
  with the LCB, `x_public`, `x_aug`, `credit` and `n_aug`, plus a
  `lane B arch: aug re-test of king ...` line. The outcome has its own
  `key=aug_retest:run` event.
- **Frozen-safe.** G2 runs the frozen 890fe6d1 checker on the
  reinstate, reopen and pass receipts (`test_g2_frozen_passes_the_aug_retest_outcomes`).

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
     newest pinned `pool_d` snapshot, and the public half: the benchmark
     suites' draw from the host's copy under `public_bench_root` when
     `public_suites` is set, else lane D's public draw read from the host's
     mirror. The box never loads a snapshot or a suite;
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
     `max_parallel_pods` (default 4, at most 8) at once, so they finish
     together and the next fold sees every verdict. On 2026-12-23 at 9785700
     three jobs ran one after another, only the first finished before the
     fold, and the other two folded stale. Two sibling rents never take the
     same executor: an executor is claimed under the provider's lock when it
     is launched and released when its pod is terminated. The box-side
     heavy steps (building the request; pulling and scoring the forecasts)
     run one job at a time under a box lock, so N pods do not multiply the
     box's memory. A job that raises does not stop its siblings. When every
     job has ended, any pod still recorded alive is terminated, then the
     boundary is retried as before.
   Our-side failures retry up to `max_attempts`, then the job is abandoned
   (never paid, never charged). Jobs of a passed settlement are abandoned at
   the next boundary. At startup, pods the ledger still records are
   terminated. A job runs on a shadow copy of its ledger record that is
   merged under the lane B state lock, and a merge never overwrites a folded
   job. Verdicts fold at the next settlement commit.
3. **Intake.** The private intake runs as its own service,
   `deploy/cascade-laneb-arch-intake.service`
   (`python -P -m cascade.laneb_arch.intake_main`, port 8792, loopback behind
   Caddy). It marks reveals and closes entries the arch ledger finished,
   reading the validator's lane B state read-only.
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
