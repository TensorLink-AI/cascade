# W-MKTOFF acceptance tests: the MarketCast judge off the validator box

Owner 2026-11-28, after the third validator OOM kill that night: "NOTHING
heavy on the box."

**Incident.** 10:35 the MarketCast offload pod came up and the validator
uploaded the pinned base and the first lane C fine-tune (`5Cu2sx…`,
`mkt:market`, ten covariates). Only the forecasts ran on the pod. The
validator process cut every window and `_covariate_rows`
(`cascade/validator/marketcast.py`) built every window's covariate rows before
the first forecast: ~30k windows (58 assets x 9 horizons x 48, plus forward
windows) x 19 float64 rows (context, 7 past, 9 known) x 4096 steps ≈ 16 GB,
plus the snapshot bars (~0.44 GB). 16 minutes later (10:54:23) the kernel
killed it at anon-rss 5.39 GB. No log line in between.

## What runs where

| | before | after |
|---|---|---|
| snapshot fetch + verify, block hash, draw record | box | box |
| fine-tune fetch, structure / finiteness / meta checks, upload | box | box |
| snapshot bars, window cut, covariate rows | box | **pod** (snapshot uploaded once per digest) |
| forecasts | pod | pod |
| per-window scores, sidecar, near-duplicate + holder tests | box | **pod** |
| report, signature, sidecar publish | box | box |

The pod runs the in-process functions themselves (`compute_entry_rows`,
`near_dup_record`, `holder_record`) through the worker's `judge_*` ops. The
box binds the pod's snapshot view (digest + meta sha256) and config (sha256 of
the `[marketcast]` table's wire form) to its own, replays what `load_ft` gave
it (model, fault, or error) at the point the in-process path called it, and
checks every sidecar's sha256. Errors come back with the type the pod raised,
so infra-deferral reasons and red-team F7 faults are the same text.

## Byte identity

`test_w_mktoff_identity.py` judges one round twice, the in-process path
(`mkt_judge_on_pod = False`, forecasts on the worker as before) and the pod
judge, with the worker in a forked child, and compares the published report
bytes (deterministic signer) and every sidecar. The round has a covariate
fine-tune, a plain one, a load fault, a forward that raises (F7), a failed
load (infra deferral), the near-duplicate test and the holder pairing.

## The pod runs the validator's code (14:01 follow-up)

2026-11-28 14:01:35 the rc3 image's own worker answered `hello` without the
judge ops; the round fell to the in-process cap (~1 TiB estimate) and was
refused. `MktSession.start` now ships the validator's release `cascade`
package by content hash to `<workdir>/_mkt_code/<hash>` (lane B's
`code_bundle`; uploaded once, older copies pruned) and starts the worker with
`PYTHONPATH=<that dir> python -P` in the pod's venv; `hello` names the code
dir it imported and any other is refused. `test_w_mktoff_codeship.py`: the
pod (`helpers.pod_popen`) serves the image's judge-less worker unless started
from the shipped package; the judge then runs on the pod with the in-process
path's report bytes, the package ships once per hash, a shadowed worker is
refused.

## Guards

- **Round RSS**: every round logs `rss start / peak (+growth)`; growth over
  `MKT_ROUND_RSS_BUDGET_BYTES` (512 MiB) is an ERROR.
- **In-process cap**: without a pod judge, a round whose `box_judge_bytes`
  estimate exceeds `MKT_BOX_JUDGE_CAP_BYTES` (512 MiB) is refused (ERROR, the
  round waits). A pod whose worker predates the judge falls here.
- **IR010**: in `cascade/validator/marketcast*.py` / `mkt_*.py` a call to a
  window or covariate materialiser is a hit unless allowlisted.

No chain, storage, pod, torch or real key. Nothing here imports a module in
PATHS at import time.

## The judge is fast and memory-bounded (2026-11-28 20:35 follow-up)

Round 7488676168881524362 (2 entries, `mkt:market`, context 32768, ~223k
windows): the pod judge was still building covariate rows after 65 min at
42 GB RSS on a 60 GB pod, GPU idle. Per window the rows code recomputed the
asset's whole-history volume (`log_volume`, a Python loop over the full
bank) and cross-market series and built three `datetime`s per block for the
session flags (~0.3 s / window), and every window's rows were held at once.

* whole-series sources are computed once per snapshot (cached on the
  snapshot the worker keeps by digest: shared by every entry, horizon and
  round on that pod); a window takes a view;
* `session_rows` is vectorised (bit-identical: the same IEEE operations);
* the rows are validated up front (a covariate fault is still decided
  before any forecast) and then STREAMED: chunks of whole forecast batches
  (the forecaster sees the very batches it saw before), the next chunk built
  on a thread pool while the current one forecasts, at most two chunks
  alive; the budget is a quarter of `MemAvailable` (256 MiB .. 8 GiB,
  `CASCADE_MKT_JUDGE_ROWS_BYTES` overrides);
* the base-with-covariates baseline is forecast on each chunk while its rows
  are alive; an exception there is raised where it was raised before;
* the snapshot crosses as one gzip-1 archive (454 MB -> ~60 MB), unpacked on
  the pod (cached by digest as before).

`test_w_mktoff_fast.py` compares against `legacy_judge.py` (the row path as
it was, verbatim): the rows, the sidecars, every forecaster batch's input
bytes and the whole round's report.
