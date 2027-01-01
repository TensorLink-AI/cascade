"""Lane B v2 Track A entry artifacts: format registry, safetensors header,
caps and the static FIRST filter (box side, torch-free)."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from cascade.laneb_arch.artifact import (
    FORMATS,
    ArtifactRefused,
    base_param_count,
    check_entry,
    code_hash,
    path_blocked,
    safetensors_header,
    static_problems,
    write_entry_manifest,
)
from cascade.laneb_arch.config import ArchConfig

CFG = ArchConfig()
CONTEXTS = (2048, 4096)
GOOD_MODEL = '''
import math
import torch
from torch import nn


class Looped(nn.Module):
    def __init__(self, pm, cfg):
        super().__init__()
        self.inner = pm.CascadeMoEModel(cfg)

    def forward(self, patches, mask=None, with_parameters=True):
        return self.inner(patches, mask=mask, with_parameters=with_parameters)


def build_model(config, pyramid):
    cfg = pyramid.CascadeMoEConfig.from_dict(config["moe"])
    return Looped(pyramid, cfg)
'''


def write_safetensors(path: Path, tensors: dict[str, tuple[str, tuple[int, ...]]],
                      extra_tail: bytes = b"") -> None:
    width = {"F32": 4, "BF16": 2, "F16": 2, "I64": 8, "U8": 1}
    header, off = {}, 0
    for name, (dt, shape) in tensors.items():
        n = int(np.prod(shape)) * width[dt]
        header[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + n]}
        off += n
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * off + extra_tail)


def make_entry(root: Path, *, tensors=None, dtype="BF16", model_src=GOOD_MODEL,
               extra_files=None, context=4096) -> Path:
    (root / "model").mkdir(parents=True)
    (root / "model" / "__init__.py").write_text(model_src)
    (root / "config.json").write_text(json.dumps({"moe": {"d_model": 128}}))
    write_safetensors(root / "weights.safetensors",
                      tensors or {"a.weight": (dtype, (16, 16)), "b.w_in": (dtype, (8, 16, 4))})
    for rel, text in (extra_files or {}).items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    write_entry_manifest(root, context=context, weights_dtype=dtype)
    return root


def test_a_good_entry_checks(tmp_path):
    art = check_entry(make_entry(tmp_path / "e"), CFG, param_cap=10_000, contexts=CONTEXTS)
    assert art.format_id == "laneb-arch/1" and art.context == 4096
    assert art.declared_params == 16 * 16 + 8 * 16 * 4
    assert len(art.entry_digest) == 64 and art.code_hash == code_hash(art.files)
    assert set(FORMATS) == {"laneb-arch/1", "laneb-arch/2"}   # /2: opt-in side inputs


def test_code_hash_covers_only_the_model_package(tmp_path):
    a = check_entry(make_entry(tmp_path / "a"), CFG, param_cap=10_000, contexts=CONTEXTS)
    b = check_entry(make_entry(tmp_path / "b", model_src=GOOD_MODEL + "\n# v2\n"), CFG,
                    param_cap=10_000, contexts=CONTEXTS)
    assert a.code_hash != b.code_hash and a.entry_digest != b.entry_digest


@pytest.mark.parametrize("code,mutate", [
    ("files_mismatch", lambda r: (r / "config.json").write_text("{}")),
    ("files_mismatch", lambda r: (r / "stray.txt").write_text("x")),
    ("unknown_format", lambda r: _rewrite(r, format="laneb-tta/1")),
    ("context_not_armed", lambda r: _rewrite(r, context=1234)),
])
def test_manifest_problems_are_refused(tmp_path, code, mutate):
    root = make_entry(tmp_path / "e")
    mutate(root)
    with pytest.raises(ArtifactRefused) as ei:
        check_entry(root, CFG, param_cap=10_000, contexts=CONTEXTS)
    assert ei.value.code == code


def _rewrite(root: Path, **over) -> None:
    m = json.loads((root / "entry.json").read_text())
    m.update(over)
    (root / "entry.json").write_text(json.dumps(m))


def test_only_py_files_under_model_and_known_files(tmp_path):
    root = make_entry(tmp_path / "e", extra_files={"model/data.bin": "x"})
    with pytest.raises(ArtifactRefused, match="unexpected_file"):
        check_entry(root, CFG, param_cap=10_000, contexts=CONTEXTS)
    root = make_entry(tmp_path / "f", extra_files={"notes.md": "x"})
    with pytest.raises(ArtifactRefused, match="unexpected_file"):
        check_entry(root, CFG, param_cap=10_000, contexts=CONTEXTS)


def test_code_size_and_file_caps(tmp_path):
    big = {f"model/m{i}.py": "x = 1\n" for i in range(CFG.code_max_files + 1)}
    with pytest.raises(ArtifactRefused, match="code_too_large"):
        check_entry(make_entry(tmp_path / "e", extra_files=big), CFG, param_cap=10_000,
                    contexts=CONTEXTS)


def test_param_cap_counts_stored_elements_and_bytes(tmp_path):
    with pytest.raises(ArtifactRefused, match="param_cap"):
        check_entry(make_entry(tmp_path / "e"), CFG, param_cap=100, contexts=CONTEXTS)


def test_non_float_and_mixed_dtypes_are_refused(tmp_path):
    t = {"a.weight": ("BF16", (4, 4)), "smuggled": ("U8", (1000,))}
    with pytest.raises(ArtifactRefused, match="weights_dtype"):
        check_entry(make_entry(tmp_path / "e", tensors=t), CFG, param_cap=10_000,
                    contexts=CONTEXTS)
    t = {"a.weight": ("BF16", (4, 4)), "b": ("F32", (4,))}
    with pytest.raises(ArtifactRefused, match="weights_dtype"):
        check_entry(make_entry(tmp_path / "f", tensors=t), CFG, param_cap=10_000,
                    contexts=CONTEXTS)


def test_safetensors_header_refuses_gaps_tails_and_overlaps(tmp_path):
    p = tmp_path / "w.safetensors"
    write_safetensors(p, {"a": ("F32", (2, 2))}, extra_tail=b"junk")
    with pytest.raises(ArtifactRefused, match="trailing"):
        safetensors_header(p)
    raw = json.dumps({"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
                      "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]}}).encode()
    p.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * 12)
    with pytest.raises(ArtifactRefused, match="overlaps"):
        safetensors_header(p)
    p.write_bytes(struct.pack("<Q", 10 ** 12) + b"{}")
    with pytest.raises(ArtifactRefused, match="out of bounds"):
        safetensors_header(p)


def test_base_param_count_reads_the_king_header(tmp_path):
    p = tmp_path / "king.safetensors"
    write_safetensors(p, {"x": ("BF16", (10, 10)), "y": ("BF16", (5,))})
    assert base_param_count(p) == 105


# ── static first filter (audit 2026-12-08 items 5, incentive audit) ─────────


@pytest.mark.parametrize("src", [
    "from torch.utils.cpp_extension import load_inline",
    "from torch.serialization import load",
    "import torch\nk = torch.cuda.jiterator._create_jit_fn('x')",
    "import torch\ntorch.load('w')",
    "import torch\ntorch.ops.load_library('x.so')",
    "import ctypes", "import subprocess", "import os\nos.system('id')",
    "import importlib", "x = __import__('os')", "import time", "from time import perf_counter",
    "import datetime", "import torch\ntorch.cuda.synchronize()",
    "import torch\ne = torch.cuda.Event(enable_timing=True)",
    "from cascade.validator import lane_d", "import numpy as np\nnp.load('x')",
    "import torch.utils.checkpoint", "y = getattr(object, '__subclasses__')",
    "from torch import *",
])
def test_static_filter_catches_full_dotted_paths(src):
    assert static_problems(src, "model/__init__.py"), src


def test_static_filter_passes_ordinary_model_code():
    assert static_problems(GOOD_MODEL, "model/__init__.py") == []
    ok = ("import math\nimport torch\nimport torch.nn.functional as F\n"
          "from torch import nn\nfrom cascade.trainer.pyramid_model import MoEFFN\n"
          "def f(x):\n    return F.gelu(x).view(-1)\n")
    assert static_problems(ok, "model/x.py") == []


def test_path_blocked_prefix_and_part_rules():
    assert path_blocked("torch.utils.cpp_extension.load_inline")
    assert path_blocked("torch.serialization")
    assert path_blocked("foo.cpp_extension")
    assert not path_blocked("torch.nn.functional.gelu")


def test_a_blocked_entry_is_refused_as_static_guard(tmp_path):
    root = make_entry(tmp_path / "e", model_src=GOOD_MODEL + "\nimport socket\n")
    with pytest.raises(ArtifactRefused, match="static_guard"):
        check_entry(root, CFG, param_cap=10_000, contexts=CONTEXTS)


def test_no_build_model_is_refused(tmp_path):
    root = make_entry(tmp_path / "e", model_src="import torch\n")
    with pytest.raises(ArtifactRefused, match="no_build_model"):
        check_entry(root, CFG, param_cap=10_000, contexts=CONTEXTS)
