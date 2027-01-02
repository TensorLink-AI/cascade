# Lane D source-registry migration (voluntary, stake-gated)

Status: **built, activation DISABLED.** Nothing in this document is live.
`[lane_d] report_registry_from_block` ships as 0, the loader refuses any other
value unless it is explicitly acknowledged, and every signed report stays
`lane-d-report/1` byte for byte (golden body digests from main a44dbd01 are
pinned in `tests/accept/w_hz/test_lane_d_source_registry.py`). Owner
directive 2027-01-02: "Keep activation disabled. Existing v1 production must
continue unaffected. Prepare a voluntary upgrade and stake-adoption plan so we
can migrate gradually without urgency."

## 1. Why one migration

`lane-d-report/1` names its public sources through code constants that every
released satellite checker pins (09f19baa, 890fe6d1, 0445a442:
`cascade/audit/lane_d.py` `PUBLIC_PINS`). A new historical source under its
true name raises `ld_public_index` on every settlement on those checkers (a
permanent alert), and counting it outside `public.*` is an `ld_cohort` burn
(evidence: `corpus-expansion-20270102/report2`). Each new dataset would need a
satellite release, and satellites take weeks to update.

This migration moves the pin set from code into DATA once. After it, a new
source family is a registry revision plus a config change. No satellite
release is needed per dataset.

## 2. What is built

| Piece | Where | Behaviour |
|---|---|---|
| Registry format `lane-d-source-registry/1` | `cascade/shared/lane_d_source_registry.py` | One canonical-JSON document. Per source: `name`; `provenance` (`hf` at a 40-hex commit, or `snapshot` = `private:<name>` at revision = `files_sha256`; `publication` URL or `withheld`); `index_sha256`; `files_sha256`; `n_series`; `total_values`; `licence` (`class`: `redistributable` / `eval_only` / `per_item`, plus the licence name); `draw` (`n_windows`, `min_history`, `multi_window`); `quota` (`series` or `fixed`). Top level `keep` (`total`, `extra_share`, `source_cap`, `small_cap`, `small_values`). Its bytes must be its canonical serialisation, so `sha256(bytes)` is its address. |
| Store | same module, `RegistryStore` | Bytes by sha256: the release's `data/lane_d/source_registries/<sha>.json`, then the local cache `$CASCADE_LANE_D_REGISTRY_DIR` (default `~/.cache/cascade/lane_d_registries`), then (satellite pay path only) one HF download of the ref. Bytes that do not hash to the commitment are never used. |
| Builder | `scripts/laned_source_registry.py build`, `cascade/eval/lane_d_public_extra.build_registry` | Builds the document from VERIFIED indexes. Every pin, count and hash is read from the release and the index, never typed. A base source needs an explicit licence class. An extra source's class follows from its four-column licence matrix. |
| Config | `[lane_d] public_registry_ref`, `public_registry_sha256` (data keys, overlay-settable, `PINNED_REF_KEYS`); `report_registry_from_block`, `report_registry_ack` (release-only, box-local) | A block > 0 is refused unless ref, sha256 and `report_registry_ack = REGISTRY_ACK` are all set and `public_extra_from_block = 0`. Left out of the eval host's judge request. |
| Producer | `cascade/validator/lane_d.py`, `cascade/eval/lane_d_public_extra.public_plan` | From the block on: the in-force public sources are exactly the registry's. Each source must be one this release can draw, at the same pins. The fixed keep quotas follow from the registry's `keep`. The report is `lane-d-report/2` = /1 + `public.registry = {schema, ref, sha256}`. Before signing, the box re-checks the report against the registry and fails closed on any mismatch. |
| Report schema | `cascade/validator/schemas/lane_d_report_2.json` (derived from /1 by `derive_schema_2`, equality tested) | Changes from /1: open source name `^[a-z][a-z0-9_]{1,63}$`; revision 40 or 64 hex; verdict `sources` keys = `live` + the report's sources; required `public.registry`. |
| Dual-read checker | `cascade/audit/lane_d.py` `lane_d_findings(..., registries=)` | A /1 report is checked exactly as before and the store is never read. A /2 report is checked in these steps: (1) the commitment must equal the config's ref/sha (`ld_params`, burn); (2) the bytes are fetched by sha (unavailable or tampered: transient, retried, never paid); (3) the registry must parse (`ld_registry`, burn); (4) the public sources must be exactly the registry's, at its pins (`ld_registry`, burn). Then every /1 check runs with the registry's pin set, draw constants and fixed quotas, under the same codes. |
| Adoption tally | `python -P -m cascade.laned.registry_adoption` | Read-only. Computes the share of eligible permit stake attested on a dual-read release (section 4). |

### Fault codes (the same code for the same fault)

| Fault | /1 code | /2 code |
|---|---|---|
| unknown schema | `ld_schema` burn | `ld_schema` burn (an old checker on /2) |
| signature / params / seed / rows / cohort / crown / court | unchanged | unchanged |
| public source not at its pins | `ld_public_index` alert (code pins; index hashes unverifiable) | `ld_registry` burn: the registry pins every hash, so a mismatch means provenance the commitment does not back |
| commitment not the config's registry | n/a | `ld_params` burn (config echo) |
| keep rule / fixed quotas off the rule | `ld_draw` alert | `ld_draw` alert |
| registry bytes unavailable or not hashing | n/a | transient (retried; neither pay nor burn) |

## 3. The owner's hard requirements

| Requirement | How it holds |
|---|---|
| No mislabelled datasets | Every public window carries its own source label. Verdict `sources` keys are the report's own source names, and GIFT / RMISC keys are computed on their own windows only (attribution tested with an extra source). Provenance `kind` must match the source (`hf` for a base pin, `snapshot` for an extra one); the box refuses a mismatch. Licence classes come from the matrix, not from typing. |
| No bypassed verification | /1 is unchanged. For /2, every pin is checked against the committed registry. The registry bytes are verified by sha256 before use. The keep quotas are re-derived. |
| No fabricated provenance | The builder reads pins from the release and the index. A source outside the registry, or off its pins, burns. `publication` says whether a third party can fetch the bytes (`withheld` for private snapshots). |
| No weakened consensus guarantees | The registry is named by the owner's config (an overlay data key, stake-tally adopted), as strong as the code pins it replaces. Every /1 check still runs on /2. |
| No unexpected burns | Nothing changes while the block is 0, and the loader refuses a block without the acknowledgement. The only /2 burn on honest reports is `ld_schema` on satellites still on a /1-only checker. That cost is measured before arming (section 4) and stated in `REGISTRY_ACK`. |
| No permanent operational alerts | A /2 report raises no `ld_public_index` on the dual-read checker. Missing registry bytes are a transient that clears once the bytes are fetched (automatic on the satellite pay path). |

## 4. Adoption: measured by permit stake

Before the box signs /2, an old satellite and a dual-read one set identical
weights, and nothing on chain names a validator's release. (The readiness
note's primary segment names the rollover feature, not the release.) So
adoption is attested, then cross-checked once /2 is live:

1. **Attestation file** (`lane-d-registry-adoption/1`). It lists the dual-read
   release shas. For each satellite hotkey it records `{release, how}`: the
   operator's confirmation, with the evidence named.
2. **Stake.** `ChainClient.validator_stakes()` (read-only, the activation
   tally's float32 stake). Eligible = permit and stake > 0, and optionally
   weights set within `--dormant-after-blocks`. The eligible set is
   `activation.eligible_validators`.
3. **Tally.** `python -P -m cascade.laned.registry_adoption --attestations
   A.json --network finney --netuid 91 --history H.jsonl`. It prints the
   adopted share, the laggards by stake and the residual burn exposure (TAO
   and %, per hotkey). Exit 0 = the readiness notification is due (below).
   It never writes to the chain.
4. **Cross-check after arming** (read-only). A laggard burns lane D's share
   on every /2 report, so its weight on `burn_uid` rises by lane D's share
   from the first /2 boundary. Reading each validator's weights at the next
   settlements confirms the attestations.

### Adoption policy (owner decisions 2027-01-02)

Owner, verbatim: "Use 90% adoption for two era boundaries as a readiness
notification only. No automatic activation. Prefer at least 95% adoption
before considering activation and provide residual burn exposure." and "No
reward-affecting registry activation without explicit approval."

| Level | Rule | Effect |
|---|---|---|
| Readiness notification | at least **90%** of ACTIVE permit stake (permit, stake > 0, weights set within 7200 blocks) attested dual-read at **2 consecutive era boundaries** (3600-block grid; a missed or lower boundary restarts the count) | `readiness_notification: true`, exit 0. A notice to the owner, nothing else. |
| Activation consideration | at least **95%** at the current observation | `consideration_threshold_met: true`. The owner's preferred floor before activation is even considered. |
| Activation | always `"manual_only"` | Never automatic at any share. Arming is the owner's explicit `report_registry_from_block` + `report_registry_ack` in the box's deployed chain.toml at a settlement boundary, after explicit approval. |

Every run also reports the **residual burn exposure**: the active permit
stake NOT attested dual-read, in TAO and as a percentage, listed per
validator hotkey (`residual_burn_exposure.validators`). That is exactly the
stake whose lane D share `ld_schema` would burn from the first /2 boundary.

- Tally: `python -P -m cascade.laned.registry_adoption --attestations A.json
  --network finney --netuid 91 --history H.jsonl` (defaults: readiness 0.90,
  era 3600 blocks, active = weights within 7200 blocks). `--history` is a
  local JSONL log, one observation per run; run it once per era boundary.
- The tool is read-only toward the chain (`current_block`,
  `validator_stakes`) and a structural test pins that it cannot sign, write a
  config or touch the arming knobs.
- No timer is installed; a cascade-ops health check that runs the tally at
  each era boundary is a follow-up.
- Why these levels: laggard stake under 50% cannot move Yuma consensus on
  lane D's share, but every laggard's lane D share burns on /2. At 95% the
  burn is at most 5% of lane D's share of active permit stake; the exposure
  list names who carries it.

## 5. Voluntary satellite upgrade (operator steps)

No date, no urgency: a satellite can move at any time, and nothing changes
for it until the owner arms /2.

1. Install the dual-read release the way you install any release, with the
   same pins and your host's usual extras (for example `uv sync --frozen
   --extra train --extra hippius --extra chain`). No config change is needed,
   and the /1 behaviour is unchanged.
2. Restart the validator outside a settlement window.
3. Optional self-check: `python -P -c "from cascade.audit.lane_d import
   SCHEMA_2, REFUSAL_CODES; print(SCHEMA_2, REFUSAL_CODES['ld_registry'])"`
   prints `lane-d-report/2 burn`.
4. Tell the owner the hotkey and the release sha (the attestation).
5. Once an overlay sets `public_registry_ref` / `public_registry_sha256`, the
   registry is fetched on the first /2 report and cached by sha256. To
   pre-fetch it, download `lane_d_source_registry.json` at the ref into the
   cache as `<sha256>.json`. Check it with `scripts/laned_source_registry.py
   verify --file F --sha256 S`.

## 6. Staged steps, each with its rollback

| Stage | Action (owner) | Live effect | Exit check | Rollback |
|---|---|---|---|---|
| S0 | Merge this PR | none | CI green; w_hz matrix (section 7) | revert the PR |
| S1 | Deploy the release to the box and eval hosts, knob 0 | none: /1 byte for byte | signed reports' body digests and schema unchanged; old checkers pay | previous release |
| S2 | Announce the dual-read release to satellite operators (voluntary) | none | attestations collected; tally run weekly | none needed |
| S3 | Build the base-only registry from the deployed indexes (`build`, gift + rmisc, both `per_item` pending verification), publish it as an HF dataset revision, then a signed overlay sets `public_registry_ref` / `_sha256` | none (inert data keys; old nodes ignore them) | dual-read nodes resolve the bytes (`verify`) | overlay clearing both keys |
| S4 | Testnet: arm /2 base-only (`chain.testnet.toml`: block + ack) | testnet lane D only | the /2 reports pay on the dual-read checker; replay identical; old-checker `ld_schema` matches the laggards | block 0 |
| S5 | Mainnet, only with the owner's explicit approval (ideally at 95%+, the residual burn exposure stated): set `report_registry_from_block = B` (a settlement boundary) + `report_registry_ack` in the box's deployed chain.toml | /2 with base sources only (only `schema` and `public.registry` differ) | 2 settlements: dual-read satellites pay the court; laggards observed burning | block 0: /1 from the next boundary (signed /2 reports stay verifiable by the dual-read checker) |
| S6 | New source family: add it to the release's extra registry (box and host release, the owner's deploy; no satellite release), build a registry revision with it (`quota: fixed`, `keep.extra_share`), publish, overlay the new ref/sha | the source is judged at its capped quota | the dual-read checker pays; attribution per source key | overlay back to the previous registry ref/sha |

Lane B: since #1194 lane B's public half selects through `public_plan`, so in
registry mode it draws the same registry sources as lane D.

## 7. Test matrix (this PR)

`tests/accept/w_hz/test_lane_d_source_registry.py` (run locally; CI does not
run w_hz) and `tests/unit/test_lane_d_source_registry.py` (CI):

- **Knob off:** /1 body digests equal main's golden, with and without the
  data keys set; the /1 schema file's sha256 is unchanged.
- **Released checkers on /1:** no burn, nothing but the fixture's
  `ld_embargo`.
- **Dual-read checker on /1:** the same verdicts, and the store is never read.
- **Dual-read checker on /2** (base sources only; base + an extra source):
  - crown and blocked crown;
  - an extra source keyed truthfully at its fixed quota of 50;
  - /2 base-only = /1 plus the commitment.
- **Malformed /2:**
  - verdict LCB `ld_cohort`; public row `ld_rows_sha256`; gate flip
    `ld_crown`; unsigned tamper `ld_signature`;
  - registry sha or ref `ld_params`; a satellite without the registry config
    `ld_params`;
  - missing or wrong-schema commitment `ld_registry`; source revision / index
    hash / multi_window / name `ld_registry`; committed malformed registry
    `ld_registry`;
  - registry bytes missing or forged under the sha: transient, never paid;
  - fixed quotas off the registry: `ld_draw` alert.
- **The box** never signs a report off its registry.
- **Released checkers on /2:** `ld_schema` burn (the arming cost).
- **Loader:** arming refused without ref, sha or ack. The switch keys are
  release-only; the ref is a pinned data key; the shipped chain.toml and
  testnet both have it off.
- **Independent replay:**
  - the same inputs give an identical unsigned /2 report;
  - the dual-read checker run in a fresh isolated process pays it, reading
    the registry from the cache by sha;
  - an auditor re-draws the public half from the registry pins on its own
    index (unit).

## 8. Owner decisions

Decided 2027-01-02:

1. Threshold: 90% at 2 era boundaries = readiness notification only; 95%
   before activation is considered; no automatic activation (section 4).
2. Registry faults keep their own code, `ld_registry` (burn), separate from
   `ld_params`.
3. Licence classes: GiftEvalPretrain and RMISC are both `per_item` pending
   per-item verification (`BASE_LICENCES` in
   `cascade/eval/lane_d_public_extra.py`; the builder refuses another class).
4. Publication: an immutable, content-addressed registry publication and an
   operator upgrade announcement are prepared for review; nothing is
   published or announced yet.

Open:

1. Whether the extra snapshots' indexes are published for third-party re-draws.
2. When to announce the dual-read release (S2) and when, if ever, to arm (S5).
