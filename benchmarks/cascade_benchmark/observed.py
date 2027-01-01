"""GIFT-Eval / GluonTS context convention for ``cascade_pyramid`` checkpoints.

The reference (GIFT-Eval's harness on gluonts 0.15.1, the pin in this
sidecar's ``uv.lock``):

* ``gift_eval.data.Dataset`` hands the raw target to the model's predictor.
  NaN stays NaN: it does not fill, pad or drop anything.
* The predictor's input transform (``AddObservedValuesIndicator``,
  gluonts ``transform/feature.py``) sets ``observed_values`` to 1 where the
  target is observed and 0 where it is NaN. It replaces the NaN with
  ``DummyValueImputation(0.0)``.
* ``InstanceSplitter`` (gluonts ``transform/split.py``) LEFT-pads a context
  shorter than ``past_length`` with ``dummy_value = 0.0``, in the target and
  in every split time-series field. So a padded step's observed indicator is
  0 too. It also sets ``past_is_pad = 1`` there.
* The model reads ``past_target`` with its ``past_observed_values`` mask and
  ``past_is_pad`` (Moirai, from the GIFT-Eval authors: ``past_observed_target``
  plus ``past_is_pad``). Padding and missing points are unobserved and never
  enter the scaler.

This module applies that convention to the release's byte-pinned
``pyramid_wrapper`` WITHOUT editing it. A checkpoint's
``forecast_wrapper.py`` must be byte-identical to the release's copy
(``cascade.eval.checkpoint_guard``), and the validator's private evaluation
(lane A) runs that file. Editing it would refuse every existing checkpoint
and would change consensus scoring. :class:`ObservedMaskWrapper` takes the
loaded wrapper and replaces its private ``_prep`` / ``_parameters`` step:

* unobserved = left padding | non-finite history value | forecast horizon;
* unobserved values hold :data:`FILL_VALUE`, 0.0 as in gluonts. The value
  is inert: ``causal_standardize`` weights every moment by the observed
  mask, and the stem reads ``values * (1 - mask)``;
* the scaler (``causal_standardize``) counts observed points only;
* a patch (the wrapper's grid, aligned to the context's right edge) whose
  real points are MORE than half non-finite is unobserved as a whole.
  Training only ever masks whole patches (CPM spans,
  ``pyramid_trainer.prediction``), so this is the closest match to it.
  Scattered NaN (most of GIFT-Eval's gaps are isolated points) stays per
  point, as in GluonTS / Moirai, because masking its patch would drop up to
  31 observed points per NaN. Left padding never triggers the rule: a very
  short series (M4 yearly) keeps all its points;
* NaN / inf never raises. A history with fewer than :data:`MIN_OBS`
  observed points (all-missing included) is still forecast, as GIFT-Eval
  requires one forecast per series. The scaler's own fallback handles it
  (all-missing: loc 0, scale 1). Each such history is COUNTED and logged.

A full-length, all-finite history produces exactly what the wrapper
produces: the mask is the same, so the forward pass is the same.

Leading padding is never an attention key (``observed_mask/2`` and later, owner
2026-11-27; TimesFM / Timestral / PatchTST-FM do the same). A patch that is
ENTIRELY left padding (no real point; it sits before the first real point)
is removed from the keys every other token attends to, on the time and the
variate axis. Each padding token still attends to itself, so no softmax row
is empty. Gaps inside the series (NaN, mostly-missing patches) and the
forecast horizon are unobserved but stay keys, exactly as before: the
padding mask is kept apart from the observed mask (:func:`leading_pad_points`
/ :func:`leading_pad_patches`). A batch without leading padding runs the
checkpoint's model untouched (bit-identical).

Every checkpoint carries its own byte-pinned ``model.py`` (the
``base_arch_digest`` and ``checkpoint_guard`` pin those bytes), so the rule is
applied here, from outside: :class:`LeadingPadKeys` replaces the ``forward``
of each attention module INSTANCE of the loaded model (never a file, never
the class). It installs only on a ``_GatedAttention`` whose source hashes to
one of :data:`KNOWN_ATTENTION_SHA256` (every pyramid ``model.py`` released so
far) and refuses any other. A future ``model.py`` whose forward takes a
``pad_mask`` is called with it natively instead.

The mechanics live in ``cascade/eval/pad_mask.py`` (shared with the scoring
paths, loaded by path below); this file keeps the bench method names and
:func:`adapt`. Pure numpy at import time. torch is imported lazily (the
wrapper already holds it), so the core repo's tests can load this file by
path.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

# ── the shared implementation (cascade/eval/pad_mask.py) ─────────────────────
# The observed mask, the leading-pad key hook and ObservedMaskWrapper live in
# ONE file the scoring paths use too (owner 2026-11-28 "we want mask not pad").
# The sidecar is its own project and never imports ``cascade``, so the file is
# loaded by path: ``_pad_mask.py`` beside this one (the sidecar image copies it
# in, benchmarks/Dockerfile), else the repo's ``cascade/eval/pad_mask.py``
# (``uv run --project benchmarks`` from a checkout). Pure numpy at import.
_HERE = Path(__file__).resolve()
SHARED_CANDIDATES = (_HERE.with_name("_pad_mask.py"),
                     _HERE.parents[2] / "cascade" / "eval" / "pad_mask.py")
_SHARED_NAME = "cascade_benchmark._pad_mask_shared"


def _load_shared():
    have = sys.modules.get(_SHARED_NAME)
    if have is not None:
        return have
    for path in SHARED_CANDIDATES:
        if path.is_file():
            spec = importlib.util.spec_from_file_location(_SHARED_NAME, path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[_SHARED_NAME] = mod
            spec.loader.exec_module(mod)
            return mod
    raise ImportError("cascade_benchmark.observed: the shared pad-mask code is missing "
                      f"(looked for {', '.join(str(p) for p in SHARED_CANDIDATES)})")


_shared = _load_shared()
SHARED_FILE = _shared.__file__
log = _shared.log
CONVENTION = _shared.CONVENTION
FILL_VALUE = _shared.FILL_VALUE
MIN_OBS = _shared.MIN_OBS
MOSTLY_MISSING = _shared.MOSTLY_MISSING
PYRAMID_MODULE = _shared.PYRAMID_MODULE
COUNT_KEYS = _shared.COUNT_KEYS
KNOWN_ATTENTION_SHA256 = _shared.KNOWN_ATTENTION_SHA256
is_pyramid_wrapper = _shared.is_pyramid_wrapper
observed_context = _shared.observed_context
leading_pad_points = _shared.leading_pad_points
leading_pad_patches = _shared.leading_pad_patches
attention_source_sha256 = _shared.attention_source_sha256
time_key_mask = _shared.time_key_mask
variate_key_mask = _shared.variate_key_mask
_masked_attention = _shared._masked_attention
takes_pad_mask = _shared.takes_pad_mask
LeadingPadKeys = _shared.LeadingPadKeys
ObservedMaskWrapper = _shared.ObservedMaskWrapper

# ``bench_method``: stamped on every report (results.BenchmarkReport) and,
# cascade-side, on every published rows suite, so an auditor reproduces a
# report with the method it was swept with. LEGACY_METHOD is the pre-#972
# behaviour (the pinned wrapper as loaded + ``impute_history``); a report
# without a stamp was swept with it. OBSERVED_MASK_V1 is #972's observed mask
# without the leading-pad attention rule; OBSERVED_MASK_V2 (owner 2026-11-27)
# adds it: a patch that is entirely left padding is never an attention KEY.
# METHOD = observed_mask/3 (owner 2026-11-30, "proper multivariate scoring"):
# observed_mask/2's contexts, and a multivariate series is forecast JOINTLY
# (all its channels one (C, L) model input, :data:`MAX_JOINT_CHANNELS` per
# input) and scored over all its variates by each benchmark's own metric
# convention; FEV multi-target tasks are scored instead of skipped
# (``multivariate.py``). Every older method keeps its own suite behaviour
# (univariate split, per-variate TIME forecasts, FEV scope skips), so an old
# report re-sweeps exactly as it was swept.
METHOD = "observed_mask/3"
OBSERVED_MASK_V2 = "observed_mask/2"
OBSERVED_MASK_V1 = "observed_mask/1"
LEGACY_METHOD = "impute/0"
METHODS = (METHOD, OBSERVED_MASK_V2, OBSERVED_MASK_V1, LEGACY_METHOD)
# The methods whose suites forecast a multivariate series jointly.
JOINT_METHODS = (METHOD,)
# The most channels one joint forecast takes: ``[generator] max_channels`` (32),
# the widest series the model trains on. A wider series is cut into
# ceil(V / 32) contiguous, near-equal channel groups in index order
# (``multivariate.channel_groups``), each forecast jointly.
MAX_JOINT_CHANNELS = 32
# The CLI's ``--bench-method`` lands here, so spawned sweep workers inherit it.
METHOD_ENV = "CASCADE_BENCH_METHOD"


def current_method() -> str:
    """This process's bench method (``$CASCADE_BENCH_METHOD``, default
    :data:`METHOD`). An unknown value raises: never a silent fallback."""
    import os

    method = os.environ.get(METHOD_ENV, "") or METHOD
    if method not in METHODS:
        raise ValueError(f"{METHOD_ENV}={method!r}: expected one of {METHODS}")
    return method


def joint_multivariate(method: str | None = None) -> bool:
    """Whether ``method`` (default: this process's) forecasts a multivariate
    series jointly and scores FEV multi-target tasks (:data:`JOINT_METHODS`)."""
    method = current_method() if method is None else method
    if method not in METHODS:
        raise ValueError(f"bench method {method!r}: expected one of {METHODS}")
    return method in JOINT_METHODS


def adapt(wrapper, method: str | None = None):
    """The wrapper every suite forecasts with. Under :data:`METHOD` and
    :data:`OBSERVED_MASK_V2` a ``cascade_pyramid`` wrapper gets the observed
    mask and the leading-pad attention rule; under :data:`OBSERVED_MASK_V1`
    the observed mask only.
    Under :data:`LEGACY_METHOD`, and for any other architecture, the wrapper
    is returned unchanged."""
    method = current_method() if method is None else method
    if method not in METHODS:
        raise ValueError(f"bench method {method!r}: expected one of {METHODS}")
    if method == LEGACY_METHOD:
        return wrapper
    if not is_pyramid_wrapper(wrapper):
        return wrapper
    return ObservedMaskWrapper(wrapper, pad_keys=method in (METHOD, OBSERVED_MASK_V2))
