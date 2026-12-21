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

## How an entry is judged

Each job runs on an on-demand GPU judge pod: rented bare, credential-free, its
code proven by a handshake (git HEAD + package hash = the box's release
tree). Miner code only runs inside the sandbox (namespaces, chroot, nobody,
seccomp, cgroup caps).

- **Windows like lane D.** Lane B draws its own fresh live windows from the
  lane D live pool (one window per series per job), each at its own GIFT band
  horizon, plus a public half from lane D's public draw. A multichannel
  live-pool panel is one `(C, L)` window: one joint forecast over the channels,
  scored per channel, then averaged (`cascade.shared.lane_d_panels`).
- **Base-model score.** The per-window gain is the CRPS gain in units of a
  pinned base model's CRPS (`statistic = "base_skill"`). The base model
  (Chronos-3 large) runs in its own pinned runtime image, never in the judge
  environment.
- **Verdict.** The LCB is the **combined** two-part cluster-bootstrap
  statistic `(1 - w) · live + w · public`, `w = public_weight` (**0.75**,
  owner 2026-12-12). An entry passes iff:
  - the combined LCB is at least `[lane_b] gain_margin` (0.03);
  - the combined point gain is positive;
  - the public half's own LCB is at least `-tau_public`.

  `public_weight = 0` is the earlier live-only rule. Rows carry `target_lcb`
  (the combined LCB), `live_lcb` and `public_weight`.
- **Both kings.** A challenger to a sitting arch king must also beat the
  current lane D king on the same windows. The arch king is re-checked
  against the lane D king every settlement.
- **Blame.** An entry's own fault (NaN/inf, malformed output, timeout, caps,
  MoE rule) is a charged loss. Our side's failures are retried and never
  charged.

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
It ships with `enabled = false`.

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
     newest pinned `pool_d` snapshot, and lane D's public draw read from the
     host's mirror. The box never loads a snapshot;
   - `service.plan_jobs` plans the jobs and `service.run_job` runs each on an
     on-demand Lium judge pod (`pod_sku` first, then L40 / A6000 / A100;
     at least 44 GB VRAM; a price cap; the balance checked before every rent;
     a Lium TTL as backstop). The pod is terminated after its job.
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
   state db as `laneb_arch.toml`, then set `enabled = true`.
5. **Go-live overlay.** Sign `deploy/overlays/laneb-v2-golive-DRAFT.mainnet.toml`
   (one `arch` slot, `gain_margin` 0.03, the split). Before anyone signs it,
   check it against the live overlay with
   `python -P -m cascade.laneb_arch.overlay_snapshot`.

## Tests

- **Box (torch-free, in CI `laneb-v2-gates`):** `tests/accept/laneb_v2` and
  `tests/unit/test_laneb_arch_*.py`.
- **Judge pod (torch):** `CASCADE_LANEB_POD=1 pytest tests/unit/test_laneb_arch_pod_v2.py`.
