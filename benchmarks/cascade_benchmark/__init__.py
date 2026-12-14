"""cascade-benchmark — isolated sidecar for public time-series benchmarks.

Run *out of process* from the validator (its deps conflict with the cascade
core), this package loads a trained cascade checkpoint, wraps it as a gluonts
predictor, scores it on GIFT-Eval / BOOM / TIME, and writes the metrics to a
JSON file the validator reads back and logs. Nothing here is imported by the
cascade package itself.
"""

import sys as _sys

# CVE-2026-111182: orjson.loads() (2.0.10..3.13.0, unfixed upstream) reuses a
# cached object key on a 64-bit hash match without comparing the strings, so a
# crafted key can substitute fields. gift-eval requires orjson and gluonts.json
# prefers it whenever it imports. Blocking the import here, before any gluonts
# import, makes gluonts fall back to the standard-library json (same parsed
# values, so benchmark numbers are unchanged).
_sys.modules["orjson"] = None  # type: ignore[assignment]
