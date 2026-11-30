"""Checkpoint ingest guard: a trained checkpoint is DATA, never code.

Every scorer of a checkpoint — the validator's verdict, the trainer's bench,
the audit replay — historically imported and executed two Python files
shipped INSIDE the checkpoint directory (``forecast_wrapper.py`` and
``model.py``) and built the model from the checkpoint's own ``config.json``.
That was sound while every checkpoint came off an operator pod. Under
miner-funded compute (DEC-CA-0036) the checkpoint is produced on a pod the
MINER controls, so an unguarded load is arbitrary code execution on every
validator and on the operator's king pod. This module closes that:

* the two Python files must be **byte-identical to this repo's own copies**
  (``toto2_model.py`` — whose bytes are already folded into the contract's
  ``base_arch_digest`` — and the wrapper template ``_FORECAST_WRAPPER_PY``);
  any other ``.py`` in the checkpoint is refused outright. Executing the
  checkpoint's copies after this check is exactly executing repo code;
* ``config.json``'s model config must equal the config the contract derives
  for the entry's size (``Toto2Config.from_contract``, or
  ``CascadeMoEConfig.from_contract`` for ``base_arch = "cascade_moe"``,
  DEC-CA-0050) — no shape games;
* ``weights.safetensors`` is checked by its HEADER (tensor names, dtypes,
  shapes must equal the pinned model's state dict) and by size (a byte
  budget from the pinned parameter count, PRISM's ``n_params × k`` shape)
  BEFORE anything is loaded — a header declaring absurd tensors is refused
  without allocating them.

Fail-closed: any deviation raises :class:`CheckpointTampered`. Callers map it
to their own failure class (the validator scores the entry as unloadable; the
trainer's funded leg settles it as ``tamper``).
"""

from __future__ import annotations

import hashlib
import json
import logging
import struct
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger("cascade.eval.checkpoint_guard")

# Wrapper templates shipped by PREVIOUS releases, by sha256 of their exact
# bytes. A checkpoint carrying one of these is an honest artifact of an older
# release (the warm-start baseline, the live lineage across an upgrade), not
# tampering — the guard REFRESHES it to this release's copy before anything
# loads it, so only current repo code ever executes and the fleet scores one
# wrapper semantics. ``model.py`` gets no such list: its bytes fold into
# base_arch_digest, so changing it is a contract cut, never a rolling upgrade.
_HISTORICAL_WRAPPER_SHA256 = frozenset({
    # pre-DEC-CA-0041 wrapper (no forecast_joint) — releases through 2026-09.
    "2f22cd49a201bbd73da5365625a5ff74f16c3ef377f9d38136f195d52dca8950",
})

__all__ = [
    "CheckpointDiverged",
    "CheckpointReport",
    "CheckpointTampered",
    "WEIGHTS_FILE",
    "expected_checkpoint_code",
    "lane_d_state_spec",
    "safetensors_header",
    "verify_checkpoint",
    "verify_checkpoint_code",
    "verify_lane_d_checkpoint",
    "verify_weights_finite",
]

WEIGHTS_FILE = "weights.safetensors"
# The safetensors header is JSON metadata; 4M-param models need a few KB.
MAX_HEADER_BYTES = 4 * 1024 * 1024
# Byte budget multiplier over fp32 param bytes: weights are fp32 (×4/param);
# the ×3 covers dtype/alignment/metadata slack with room to spare, and stays
# far below anything that could be a payload.
BYTES_PER_PARAM = 4
BUDGET_FACTOR = 3
# Floating dtypes a whole checkpoint may be pinned to (lane A: F32 only).
FLOAT_DTYPES = ("F32", "BF16")
_DTYPE_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4,
                "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}


class CheckpointTampered(RuntimeError):
    """The checkpoint deviates from what the contract could have produced."""


class CheckpointDiverged(RuntimeError):
    """The checkpoint's weights hold NaN/inf: the training run diverged.

    Not tampering — the contract's own loop produces this when a corpus
    overflows its numerics — but a checkpoint no scorer can
    use: NaN weights forecast NaN samples, and the validator's scorer refuses
    non-finite samples for the whole entry. Caught at ingest so it never
    reaches a manifest."""


@dataclass(frozen=True)
class CheckpointReport:
    n_params: int
    weights_bytes: int
    n_tensors: int


def expected_checkpoint_code(base_arch: str = "toto2") -> dict[str, bytes]:
    """The exact bytes this repo writes into a ``base_arch`` checkpoint's code
    files (DEC-CA-0050: ``cascade_moe`` ships ``moe_model.py`` + the MoE
    wrapper; every other value is the toto2 pair)."""
    from ..trainer import toto2_trainer

    if base_arch == "cascade_pyramid":
        return {"model.py": Path(__file__).parents[1].joinpath("trainer/pyramid_model.py").read_bytes(),
                "forecast_wrapper.py": Path(__file__).parents[1].joinpath("trainer/pyramid_wrapper.py").read_bytes()}
    if base_arch == "cascade_moe":
        from ..trainer import moe_model, moe_trainer

        return {
            "model.py": Path(moe_model.__file__).read_bytes(),
            "forecast_wrapper.py": moe_trainer._MOE_FORECAST_WRAPPER_PY.encode("utf-8"),
        }
    from ..trainer import toto2_model

    return {
        "model.py": Path(toto2_model.__file__).read_bytes(),
        "forecast_wrapper.py": toto2_trainer._FORECAST_WRAPPER_PY.encode("utf-8"),
    }


KNOWN_ARCHES = ("toto2", "cascade_moe", "cascade_pyramid")


def checkpoint_arch(checkpoint_dir: Path | str) -> str:
    """Which known architecture's ``model.py`` this checkpoint carries
    (byte-identity), or ``"toto2"`` when it matches none — the full check in
    :func:`verify_checkpoint_code` then refuses it."""
    p = Path(checkpoint_dir) / "model.py"
    got = p.read_bytes() if p.is_file() else b""
    for arch in KNOWN_ARCHES:
        if got == expected_checkpoint_code(arch)["model.py"]:
            return arch
    return "toto2"


def verify_checkpoint_code(checkpoint_dir: Path | str) -> str:
    """Refuse a checkpoint whose Python is not byte-identical to the repo's.

    The model file picks the architecture (toto2 or cascade_moe); the wrapper
    must then be THAT architecture's — no mixing. Also refuses ANY other
    ``.py`` file (there is no legitimate one) and a missing wrapper — the
    scorer would otherwise fail later with a less honest error. Returns the
    architecture.
    """
    d = Path(checkpoint_dir)
    arch = checkpoint_arch(d)
    expected = expected_checkpoint_code(arch)
    extra = sorted(p.name for p in d.rglob("*.py") if p.name not in expected)
    if extra:
        raise CheckpointTampered(f"unexpected python in checkpoint: {extra}")
    for name, want in expected.items():
        p = d / name
        if not p.is_file():
            raise CheckpointTampered(f"checkpoint is missing {name}")
        got = p.read_bytes()
        if got != want:
            if (arch == "toto2" and name == "forecast_wrapper.py"
                    and hashlib.sha256(got).hexdigest() in _HISTORICAL_WRAPPER_SHA256):
                # A previous release's exact wrapper: refresh it in place so
                # the load below executes THIS release's copy (same weights,
                # same model.py — forward-compat across an upgrade).
                p.write_bytes(want)
                log.info("checkpoint %s: refreshed pre-upgrade forecast_wrapper.py "
                         "to this release's copy", d)
                continue
            raise CheckpointTampered(
                f"{name} differs from this release's copy — a checkpoint's "
                "code is never executed unless it is byte-identical")
    return arch


# Non-finite ⇔ every exponent bit set (IEEE 754; BF16 is F32's top half). The
# check reads the raw bits, so it needs neither torch nor safetensors and is
# exactly torch.isfinite for these dtypes.
_FLOAT_EXP_MASK = {"F16": ("<u2", 0x7C00), "BF16": ("<u2", 0x7F80),
                   "F32": ("<u4", 0x7F800000), "F64": ("<u8", 0x7FF0000000000000)}
_FINITE_CHUNK_ELEMS = 1 << 22                  # 16 MiB of F32 per read: bounded RSS


def verify_weights_finite(checkpoint_dir: Path | str) -> None:
    """Refuse a checkpoint whose floating-point weights are not all finite.

    Reads the tensor bytes, so call it AFTER :func:`verify_checkpoint` has
    bounded the file by its header (never on an unverified file). Torch-free
    (box guard, retro P2): the header is parsed by :func:`safetensors_header`
    and each floating tensor is memory-mapped in bounded chunks and tested on
    its exponent bits. Raises :class:`CheckpointDiverged` naming the first
    offending tensors, ``ValueError`` on a malformed data region.
    """
    import numpy as np

    p = Path(checkpoint_dir) / WEIGHTS_FILE
    with open(p, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
    header = safetensors_header(p)
    base = 8 + int(n)
    size = p.stat().st_size
    bad: list[str] = []
    for name in sorted(header, key=lambda k: header[k].get("data_offsets", [0])[0]
                       if isinstance(header[k], dict) else 0):
        meta = header[name]
        dt = str(meta.get("dtype", "")) if isinstance(meta, dict) else ""
        if dt.startswith("F") and dt not in _FLOAT_EXP_MASK:
            raise ValueError(f"tensor {name!r}: no finiteness rule for dtype {dt!r}")
        if dt not in _FLOAT_EXP_MASK:
            continue                                   # ints / bool: always finite
        utype, mask = _FLOAT_EXP_MASK[dt]
        lo, hi = (int(x) for x in meta["data_offsets"])
        width = np.dtype(utype).itemsize
        if lo < 0 or hi < lo or (hi - lo) % width or base + hi > size:
            raise ValueError(f"tensor {name!r}: data_offsets outside the file")
        count = (hi - lo) // width
        if count == 0:
            continue
        bits = np.memmap(p, dtype=utype, mode="r", offset=base + lo, shape=(count,))
        m = bits.dtype.type(mask)
        for i in range(0, count, _FINITE_CHUNK_ELEMS):
            if bool(((bits[i:i + _FINITE_CHUNK_ELEMS] & m) == m).any()):
                bad.append(str(name))
                break
        del bits
    if bad:
        raise CheckpointDiverged(
            f"{WEIGHTS_FILE}: {len(bad)} tensor(s) hold non-finite values "
            f"(e.g. {bad[:3]}) — the training run diverged")


def safetensors_header(path: Path | str) -> dict:
    """The tensor header of a safetensors file, WITHOUT reading any tensor.

    Format: 8-byte little-endian header length, then that many bytes of
    JSON mapping tensor name → {dtype, shape, data_offsets} (plus an
    optional ``__metadata__`` entry).
    """
    p = Path(path)
    with open(p, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise CheckpointTampered(f"{p.name}: truncated safetensors header")
        (n,) = struct.unpack("<Q", raw)
        if n <= 0 or n > MAX_HEADER_BYTES:
            raise CheckpointTampered(f"{p.name}: safetensors header size {n} out of bounds")
        try:
            header = json.loads(f.read(n).decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as e:
            raise CheckpointTampered(f"{p.name}: unparseable safetensors header") from e
    if not isinstance(header, dict):
        raise CheckpointTampered(f"{p.name}: safetensors header is not an object")
    header.pop("__metadata__", None)
    return header


def _model_for_contract(contract):
    """The pinned model + its config dict for ``contract`` (no weights). The
    MoE model is built on the meta device — its shapes are all the guard
    needs, and 191M params need not be allocated per ingest.

    The one box path that still imports torch (the pinned model code IS
    torch modules): a named :func:`cascade.shared.box_guard.allow` window,
    holding no weights (meta device / the 4M CPU model's random init)."""
    from ..shared import box_guard

    with box_guard.allow("torch", why="checkpoint_guard: pinned model state spec"):
        return _model_for_contract_inner(contract)


def _model_for_contract_inner(contract):
    if str(getattr(contract, "base_arch", "") or "") == "cascade_pyramid":
        import torch

        from ..shared.lane_b_levers import model_contract
        from ..trainer.pyramid_model import CascadeMoEConfig, CascadeMoEModel

        # a lane B leg contract's context lever is a training window, not a
        # weight shape: the leg's checkpoint is the 4096 model (2026-11-30)
        cfg = CascadeMoEConfig.from_contract(model_contract(contract))
        with torch.device("meta"):
            return CascadeMoEModel(cfg), "moe", cfg.to_dict()
    if str(getattr(contract, "base_arch", "") or "") == "cascade_moe":
        import torch

        from ..trainer.moe_model import CascadeMoEConfig, CascadeMoEModel

        cfg = CascadeMoEConfig.from_contract(contract)
        with torch.device("meta"):
            return CascadeMoEModel(cfg), "moe", cfg.to_dict()
    from ..trainer.toto2_model import Toto2Config, Toto2Model

    cfg = Toto2Config.from_contract(contract)
    return Toto2Model(cfg), "toto2", cfg.to_dict()


def _expected_state_spec(contract) -> tuple[dict[str, tuple[str, tuple[int, ...]]], int]:
    """``{name: (dtype, shape)}`` of the pinned model for ``contract`` and its
    parameter count — built on CPU from the repo's own model code."""
    model, _, _ = _model_for_contract(contract)
    spec = {}
    n_params = 0
    for name, t in model.state_dict().items():
        dtype = str(t.dtype).replace("torch.", "")
        spec[name] = ({"float32": "F32", "float16": "F16", "bfloat16": "BF16",
                       "float64": "F64", "int64": "I64", "int32": "I32",
                       "bool": "BOOL"}.get(dtype, dtype.upper()), tuple(t.shape))
    n_params = sum(p.numel() for p in model.parameters())
    return spec, n_params


def verify_checkpoint(checkpoint_dir: Path | str, contract=None, *,
                      max_bytes: int | None = None,
                      float_dtype: str = "F32") -> CheckpointReport:
    """Full ingest check; returns what was verified, raises on any deviation.

    ``contract`` is the entry's ``TrainingContractConfig`` (the validator
    knows it from the entry's size). With ``None`` only the code-identity
    check runs — enough to make executing the checkpoint safe, but not to
    bound its shape; every live scorer should pass the contract.

    ``float_dtype`` is the safetensors dtype every floating tensor must carry.
    Lane A passes nothing and keeps the pinned F32 spec unchanged; only lane D
    ingest passes ``"BF16"`` (D14), through :func:`verify_lane_d_checkpoint`.
    """
    if float_dtype not in FLOAT_DTYPES:
        raise ValueError(f"float_dtype must be one of {FLOAT_DTYPES}; got {float_dtype!r}")
    d = Path(checkpoint_dir)
    arch = verify_checkpoint_code(d)
    if contract is not None:
        want_arch = str(getattr(contract, "base_arch", "") or "")
        if want_arch not in KNOWN_ARCHES:
            want_arch = "toto2"
        if arch != want_arch:
            raise CheckpointTampered(f"checkpoint carries the {arch} model; the "
                                     f"contract pins {want_arch}")
    weights = d / WEIGHTS_FILE
    if not weights.is_file():
        raise CheckpointTampered(f"checkpoint is missing {WEIGHTS_FILE}")
    header = safetensors_header(weights)
    size = weights.stat().st_size
    if contract is None:
        return CheckpointReport(n_params=0, weights_bytes=size, n_tensors=len(header))

    # config.json must be exactly what the contract derives — the validator
    # rebuilds the model from ITS config, never from the checkpoint's.
    _, cfg_key, want = _model_for_contract(contract)
    try:
        cfg_obj = json.loads((d / "config.json").read_text(encoding="utf-8"))
        shipped = dict(cfg_obj[cfg_key])
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise CheckpointTampered(f"config.json unreadable or malformed: {e}") from e
    if shipped != want:
        diff = sorted(k for k in set(shipped) | set(want) if shipped.get(k) != want.get(k))
        raise CheckpointTampered(f"config.json model config differs from the "
                                 f"contract on {diff}")

    spec, n_params = _expected_state_spec(contract)
    if float_dtype != "F32":
        spec = {k: ((float_dtype if dt == "F32" else dt), shape)
                for k, (dt, shape) in spec.items()}
    budget = max_bytes if max_bytes is not None else n_params * BYTES_PER_PARAM * BUDGET_FACTOR
    if size > budget:
        raise CheckpointTampered(f"{WEIGHTS_FILE} is {size} bytes; budget for "
                                 f"{n_params} params is {budget}")
    got = {}
    for name, meta in header.items():
        if not isinstance(meta, dict):
            raise CheckpointTampered(f"tensor {name!r}: malformed header entry")
        got[name] = (str(meta.get("dtype")), tuple(int(x) for x in meta.get("shape", ())))
        offs = meta.get("data_offsets")
        n_elem = 1
        for x in got[name][1]:
            n_elem *= x
        expect_bytes = n_elem * _DTYPE_BYTES.get(got[name][0], 0)
        if (not isinstance(offs, list) or len(offs) != 2
                or int(offs[1]) - int(offs[0]) != expect_bytes):
            raise CheckpointTampered(f"tensor {name!r}: data_offsets do not match "
                                     "its declared shape/dtype")
    if got != spec:
        missing = sorted(set(spec) - set(got))
        extra = sorted(set(got) - set(spec))
        wrong = sorted(k for k in set(spec) & set(got) if spec[k] != got[k])
        raise CheckpointTampered(
            f"{WEIGHTS_FILE} tensors differ from the pinned model: "
            f"missing={missing[:5]} extra={extra[:5]} shape/dtype={wrong[:5]}")
    return CheckpointReport(n_params=n_params, weights_bytes=size, n_tensors=len(got))


def verify_lane_d_checkpoint(checkpoint_dir: Path | str, contract, *,
                             dtype: str = "BF16") -> CheckpointReport:
    """Lane D's ingest check (LANE_D_PLAN §1.1, D14): the full
    :func:`verify_checkpoint` with every floating tensor in ``dtype`` (BF16)
    instead of lane A's pinned F32, then :func:`verify_weights_finite`. The
    code, config and shape rules are lane A's, unchanged."""
    if contract is None:
        raise CheckpointTampered("lane D ingest needs the entry's contract")
    report = verify_checkpoint(checkpoint_dir, contract, float_dtype=dtype)
    verify_weights_finite(checkpoint_dir)
    return report


def lane_d_state_spec(contract, *, dtype: str = "BF16"
                      ) -> tuple[dict[str, tuple[str, tuple[int, ...]]], int]:
    """Lane D's tensor spec for ``contract`` (W4, D14): lane A's pinned
    ``{name: (dtype, shape)}`` with every F32 replaced by ``dtype``, plus the
    tensor-data bytes of lane A's F32 file (the size anchor of lane D's
    budget). Lane A's own spec and :func:`verify_checkpoint` are unchanged."""
    if dtype not in FLOAT_DTYPES:
        raise ValueError(f"dtype must be one of {FLOAT_DTYPES}; got {dtype!r}")
    spec, _ = _expected_state_spec(contract)
    f32_bytes = 0
    for name, (dt, shape) in spec.items():
        if dt not in _DTYPE_BYTES:
            raise ValueError(f"tensor {name!r}: no byte width for dtype {dt!r}")
        n = 1
        for x in shape:
            n *= int(x)
        f32_bytes += n * _DTYPE_BYTES[dt]
    lane_d = {k: ((dtype if dt == "F32" else dt), tuple(shape)) for k, (dt, shape) in spec.items()}
    return lane_d, f32_bytes
