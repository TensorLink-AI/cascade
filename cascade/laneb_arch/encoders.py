"""The pinned, trusted side-information encoders (owner 2026-12-09). POD ONLY:
runs inside its own sandbox launch (``which = encode``) that never imports
miner code. torch / transformers are imported inside :func:`run` only.

Inputs (the staged model dir, read-only)::

    side.json        the box's side request (:func:`.side.side_request`)
    histories.npz    h0..h{n-1}: the job's histories (pre-cut only)
    text/            the pinned text encoder's files   (only when text/1 is used)
    vision/          the pinned vision encoder's files (only when vision/1 is used)

The trusted parent (:mod:`.pod_job`) staged ONLY files whose sha256 equals
the pin; :func:`run` re-hashes them before loading (fail closed). Models load
with ``local_files_only=True, trust_remote_code=False`` on the pinned stock
architectures, fp32, eval, deterministic algorithms, seeded; CPU by default.

Outputs: ``text`` ``(n, D_text)`` (L2-normalised sentence embedding of each
window's metadata string, read out per the pin's ``pooling``: ``last_token``
= Qwen3-Embedding's left-padded last token, ``mean`` = masked mean;
identical strings are encoded once), ``vision`` ``(n, D_vision)``
(``siglip_image`` = SigLIP 2's pooled, L2-normalised image features via its
own pinned processor; ``cls`` = the CLS / pooled output with ImageNet
normalisation) on the GASF image of each history, :func:`.side.series_image`. ``graph/1`` and
``calendar/1`` are numpy and computed elsewhere (parent / forecast recipe).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
BATCH = 32


class EncoderPinError(RuntimeError):
    """A staged encoder file does not match its pin (our fault: infra)."""


def check_files(directory: Path, files: dict) -> None:
    """Every pinned file present with its sha256, nothing else (pure)."""
    directory = Path(directory)
    have = sorted(p.name for p in directory.iterdir() if p.is_file()) if directory.is_dir() else []
    if have != sorted(files):
        raise EncoderPinError(f"{directory.name}: files {have} != pinned {sorted(files)}")
    for name, sha in files.items():
        h = hashlib.sha256((directory / name).read_bytes()).hexdigest()
        if h != sha:
            raise EncoderPinError(f"{directory.name}/{name}: sha256 differs from the pin")


def _deterministic(device: str):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HOME", "/tmp/hf")
    import torch

    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    if device == "cuda":
        torch.backends.cudnn.benchmark = False
    return torch


def _text(torch, root: Path, texts: list[str], device: str,
          pooling: str = "mean") -> np.ndarray:  # pragma: no cover
    from transformers import AutoModel, AutoTokenizer

    if pooling not in ("mean", "last_token"):
        raise ValueError(f"text pooling {pooling!r}")
    tok = AutoTokenizer.from_pretrained(str(root), local_files_only=True,
                                        trust_remote_code=False,
                                        padding_side="left" if pooling == "last_token" else "right")
    model = AutoModel.from_pretrained(str(root), local_files_only=True,
                                      trust_remote_code=False).to(device).float().eval()
    uniq = sorted(set(texts))
    emb: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for i in range(0, len(uniq), BATCH):
            chunk = uniq[i:i + BATCH]
            enc = tok(chunk, padding=True, truncation=True, max_length=128,
                      return_tensors="pt").to(device)
            hid = model(**enc).last_hidden_state
            if pooling == "last_token":       # left padding: the last position is real
                v = hid[:, -1]
            else:
                m = enc["attention_mask"].unsqueeze(-1).float()
                v = (hid * m).sum(1) / m.sum(1).clamp(min=1.0)
            v = torch.nn.functional.normalize(v, dim=-1)
            for s, row in zip(chunk, v.cpu().numpy(), strict=True):
                emb[s] = row.astype(np.float32)
    return np.stack([emb[t] for t in texts]) if texts else np.zeros((0, 1), np.float32)


def siglip_inputs(images: np.ndarray, patch: int = 16) -> dict:
    """SigLIP 2 (naflex) model inputs from series images ``(B, 3, S, S)``
    already in ``[-1, 1]``, WITHOUT its image processor (which needs
    torchvision + Pillow, not in uv.lock; owner contract: no dependency
    change). At ``S = IMAGE_SIZE = 256`` and the pinned preprocessor
    (patch 16, max_num_patches 256, mean = std = 0.5) the processor's resize
    is the identity and its normalisation maps our ``(x + 1) / 2`` back to
    ``x``, so this equals ``Siglip2ImageProcessorFast`` exactly (proved on
    the pod against transformers' own processor, OPSLOG 2026-12-10): patches
    in ``(rows, cols, p, p, C)`` order, every patch real, no padding."""
    x = np.asarray(images, dtype=np.float32)
    b, c, h, w = x.shape
    if h % patch or w % patch or (h // patch) * (w // patch) > 256:
        raise ValueError(f"series image {h}x{w} does not tile into <= 256 patches of {patch}")
    nh, nw = h // patch, w // patch
    pv = x.reshape(b, c, nh, patch, nw, patch).transpose(0, 2, 4, 3, 5, 1)
    pv = pv.reshape(b, nh * nw, patch * patch * c)
    return {"pixel_values": pv,
            "pixel_attention_mask": np.ones((b, nh * nw), dtype=np.int32),
            "spatial_shapes": np.tile(np.array([[nh, nw]], dtype=np.int64), (b, 1))}


def _siglip(torch, root: Path, hists: list, device: str) -> np.ndarray:  # pragma: no cover
    """SigLIP 2 image features from :func:`siglip_inputs` (no processor)."""
    from transformers import AutoModel

    from .side import series_image

    model = AutoModel.from_pretrained(str(root), local_files_only=True,
                                      trust_remote_code=False).to(device).float().eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(hists), BATCH):
            enc = siglip_inputs(np.stack([series_image(h) for h in hists[i:i + BATCH]]))
            enc = {k: torch.from_numpy(v).to(device) for k, v in enc.items()}
            res = model.get_image_features(**enc)
            v = getattr(res, "pooler_output", res)
            v = torch.nn.functional.normalize(v, dim=-1)
            out.append(v.cpu().numpy().astype(np.float32))
    return np.concatenate(out, axis=0)


def _vision(torch, root: Path, hists: list, device: str,
            pooling: str = "cls") -> np.ndarray:  # pragma: no cover
    from transformers import AutoModel

    from .side import series_image

    if pooling == "siglip_image":
        return _siglip(torch, root, hists, device)
    if pooling != "cls":
        raise ValueError(f"vision pooling {pooling!r}")
    model = AutoModel.from_pretrained(str(root), local_files_only=True,
                                      trust_remote_code=False).to(device).float().eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(hists), BATCH):
            imgs = np.stack([series_image(h) for h in hists[i:i + BATCH]])   # (b, 3, S, S) in [-1, 1]
            imgs = ((imgs + 1.0) / 2.0 - IMAGENET_MEAN[None, :, None, None]) \
                / IMAGENET_STD[None, :, None, None]
            res = model(pixel_values=torch.as_tensor(imgs, dtype=torch.float32, device=device))
            pooled = getattr(res, "pooler_output", None)
            v = pooled if pooled is not None else res.last_hidden_state[:, 0]
            out.append(v.cpu().numpy().astype(np.float32))
    return np.concatenate(out, axis=0)


def run(spec: dict, model_dir: str) -> dict:  # pragma: no cover — pod sandbox only (torch)
    from .side import TEXT, VISION

    root = Path(model_dir)
    side = json.loads((root / "side.json").read_text(encoding="utf-8"))
    chans = set(side["channels"])
    device = str(side.get("device") or "cpu")
    torch = _deterministic(device)
    out = {}
    with np.load(root / "histories.npz", allow_pickle=False) as z:
        hists = [np.array(z[f"h{i}"]) for i in range(int(spec["n"]))]
    if TEXT in chans:
        check_files(root / "text", side["pins"][TEXT]["files"])
        texts = list(side["text"])
        if len(texts) != len(hists):
            raise ValueError("text/1: one string per window")
        out["text"] = _text(torch, root / "text", texts, device,
                            str(side["pins"][TEXT].get("pooling") or "mean"))
    if VISION in chans:
        check_files(root / "vision", side["pins"][VISION]["files"])
        out["vision"] = _vision(torch, root / "vision", hists, device,
                                str(side["pins"][VISION].get("pooling") or "cls"))
    return out
