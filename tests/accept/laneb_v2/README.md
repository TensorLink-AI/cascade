# Lane B v2, Track A ("arch")

Owner decisions 2026-12-07 / 2026-12-08: one lane B slot `["arch"]`, pure KOTH,
`gain_margin = 0.03` on the LCB, `alpha = 0.05`, split D 0.50 / B 0.35 / C 0.15 (seq 13's, unchanged — owner 2026-12-13).
Miners submit a small Python package (their model code), `weights.safetensors` and
`config.json`; the model must be built from the repo's own `cascade_pyramid` MoE
blocks. Track T (TTA) is deferred.

Owner decisions 2026-12-09 (built LOCAL): private intake (`intake.py`, digest-only
commitment, private vault), alpha stays 0.05, moe_rule rule 5 allows the embedding
(expert-bank shapes only), the opt-in `laneb-arch/2` side-information channel with our
pinned encoders (`side.py`, `encoders.py`; text / vision pins are a pod-time TODO), one
window per series per job + the hidden singleton audit, the arch king re-checked every
settlement against the current lane D king (a lost re-check vacates; challengers must beat
both kings), lane D timing + the param cap pinned to the current lane D king, re-read
every settlement, and replayable provenance on every row.

## Gates in CI (`laneb-v2-gates`)

* **Overlay verifier**: `python -P -m cascade.laneb_arch.overlay_snapshot --live
  <seq 13> --draft <go-live draft>`: every live key restated, only the decided keys
  changed, plus the frozen-satellite launch blockers (one `arch` slot,
  `horizon_targets = false`, `acceptance_from_block = 0`, the split).
* **G1**: invariants (one-slot layout, the arch king holds the full lane B share,
  the job ledger never moves the settlement state digest, the validator skips v1
  expert judging on the arch layout and folds arch jobs only when the layout is
  right, no box module imports torch).
* **G2**: the FROZEN 890fe6d1 `check_lane_b` and `_lane_b_paid_wins`, under the
  satellites' own config (their `chain.toml` + the draft through their own
  `validate_overlay`), on receipts the current code produces: crown, held king,
  failing / charged-loss / inconclusive rows, vacated king, a crown judged against both
  kings, a held king after a passed re-check, a king vacated by a lost re-check (rows carry
  the additive 2026-12-09 provenance keys). All PASS. Negative
  controls: an unpaid passing row FAILs; the deployed `acceptance_from_block =
  "v2"` FAILs.

## Needs a GPU pod (not run in CI)

`tests/unit/test_laneb_arch_pod_v2.py` (`CASCADE_LANEB_POD=1`) and
`cascade/laneb_arch/{sandbox_boot,sandbox,sandbox_child,moe_rule,verify,pod_job,encoders}.py`:
the sandbox boot (namespaces, chroot, nobody, seccomp, cgroup, GPU nodes), the
entry / king / verifier launches, `torch.export` of an entry, the trusted
verifier's deserialise + ablations, the wall / memory caps. See the OPSLOG entry
of 2026-12-08 for the commands.
