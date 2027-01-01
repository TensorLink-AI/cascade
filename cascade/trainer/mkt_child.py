"""The sealed MarketCast train-hook child (DEC-CA-0069).

Started ONLY by :func:`cascade.trainer.train_hook.launch_child`, inside the
boot's namespaces / chroot as ``nobody`` (:mod:`cascade.trainer.
train_hook_boot`); it sees ``/job`` (read-only: ``job.json``, the verified
base, an optional warm-start, the recipe tree), ``/snap`` (read-only: the
clipped training snapshot), ``/out`` (its only writable dir) and the GPU.

1. Setup (trusted code only — no miner code imported yet): the exact recipe
   and ``[marketcast]`` table from ``job.json``, the GPU, the base (+ init),
   the snapshot (re-checked clipped at the cutoff), the generator relay, the
   sampler. A failure here is reported as ``FAIL …`` on the status fd: OUR
   fault (the parent books it as infra).
2. ``READY`` on the status fd, then ``train.py`` is imported and the WHOLE
   loop runs here (:func:`cascade.trainer.marketcast_leg.finetune` with
   :class:`~cascade.trainer.marketcast_leg.TrainHooks`), then the LoRA merge
   and ``/out/model.safetensors`` (float32) + ``/out/summary.json``. Any
   failure from here on is the miner's: ``/out/error.json`` names the stage
   (``import`` / a hook name / ``train`` / ``export``) and the child exits 3.

The parent never trusts what comes back: it re-checks the weights' exact
structure, dtype and finiteness and writes the checkpoint + meta itself.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
from pathlib import Path

MINER_RC = 3
SETUP_FAIL_RC = 97


def _write_json(path: Path, d: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f, sort_keys=True)


def relay_series(fd: int):
    """The generator series the parent relays on ``fd`` (until EOF)."""
    from .train_hook import decode_series

    f = os.fdopen(fd, "rb", buffering=1 << 20)

    def read_exact(n: int) -> bytes:
        b = f.read(n)
        if len(b) != n:
            raise EOFError
        return b

    while True:
        try:
            yield decode_series(read_exact)
        except EOFError:
            return


class Setup:
    """Everything the loop needs, built before any miner code exists."""

    def __init__(self, job: Path, snap_dir: Path, relay_fd: int) -> None:
        import torch

        from ..eval.timestral_adapter import WEIGHTS_FILE, TimestralQuantileForecaster
        from ..pool.marketcast import load_snapshot
        from ..shared.config.marketcast import MarketCastConfig
        from ..shared.marketcast_recipe import MarketCastRecipe, dataclass_from_json
        from .marketcast_leg import MktSampler
        from .train_hook import assert_snapshot_clipped

        j = json.loads((job / "job.json").read_text(encoding="utf-8"))
        self.recipe = dataclass_from_json(MarketCastRecipe, j["recipe"])
        self.mc = dataclass_from_json(MarketCastConfig, j["mc"])
        self.recipe_json = dict(j["recipe_json"])
        self.seed, self.cutoff = int(j["seed"]), float(j["cutoff"])
        self.max_seconds = float(j["max_seconds"])
        dev = str(j["device"])
        if dev == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is not visible inside the sandbox")
            torch.zeros(1, device="cuda")
        self.base = TimestralQuantileForecaster.from_dir(job / "base", device=dev).inner
        if j.get("init"):
            from safetensors.torch import load_file

            sd = load_file(str(job / "init" / WEIGHTS_FILE))
            self.base.model.load_state_dict({k: v.to(dev) for k, v in sd.items()}, strict=True)
        snap = load_snapshot(Path(snap_dir), verify_signature=False)
        assert_snapshot_clipped(snap, self.cutoff)
        torch.manual_seed(self.seed)  # includes LoRA initialisation and training stochasticity
        synthetic = relay_series(relay_fd) if relay_fd >= 0 else None
        self.sampler = MktSampler(self.recipe, self.mc, snap, seed=self.seed, synthetic=synthetic)


def load_hooks(tree: Path, setup: Setup):
    """Import the miner's ``train.py`` (this is the first miner code)."""
    import importlib.util

    from .marketcast_leg import TrainHooks

    sys.path.insert(0, str(tree))
    spec = importlib.util.spec_from_file_location("train", str(tree / "train.py"))
    if spec is None or spec.loader is None:
        raise ImportError("train.py cannot be loaded")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["train"] = mod
    spec.loader.exec_module(mod)
    hooks = TrainHooks.from_module(mod, recipe_json=setup.recipe_json,
                                   total_steps=int(setup.recipe.steps),
                                   levels=tuple(setup.mc.quantile_knots), cutoff=setup.cutoff,
                                   seed=setup.seed)
    if not hooks.fns:
        raise ValueError("train.py defines none of the train hooks")
    return hooks


def train_and_export(setup: Setup, hooks, out: Path) -> dict:
    import torch
    from safetensors.torch import save_file

    from ..eval.timestral_adapter import (
        WEIGHTS_FILE,
        eval_forward_block,
        forward_block,
        merge_lora,
    )
    from .marketcast_leg import finetune

    inner = setup.base

    def _fwd(ctx, steps, past, known):
        return forward_block(inner, ctx, steps, past_covariates=past, known_covariates=known)

    def _eval_fwd(ctx, steps, past, known):
        return eval_forward_block(inner, ctx, steps, past_covariates=past,
                                  known_covariates=known)

    res = finetune(inner.model, _fwd, setup.sampler, setup.recipe,
                   levels=tuple(setup.mc.quantile_knots), max_seconds=setup.max_seconds,
                   hooks=hooks, eval_forward=_eval_fwd)
    hooks.stage = "export"
    model = inner.model
    merge_lora(model)
    sd = {k: v.detach().to("cpu", torch.float32).contiguous() for k, v in model.state_dict().items()}
    save_file(sd, str(out / WEIGHTS_FILE))
    return {"steps": int(res.steps), "final_loss": float(res.final_loss),
            "seconds": float(res.seconds), "synthetic_samples": int(res.synthetic_samples),
            "real_samples": int(res.real_samples), "input_digest": hooks.input_digest}


def main(argv: list[str]) -> int:
    job, snap, out = Path(argv[0]), Path(argv[1]), Path(argv[2])
    sfd, rfd = int(argv[3]), int(argv[4])

    def status(line: str) -> None:
        os.write(sfd, (line + "\n").encode("utf-8", "replace"))

    try:
        setup = Setup(job, snap, rfd)
    except BaseException as e:  # noqa: BLE001 — ours: no miner code imported yet
        status(f"FAIL {type(e).__name__}: {str(e)[:300]}")
        return SETUP_FAIL_RC
    status("READY")
    os.close(sfd)
    hooks = None
    try:
        hooks = load_hooks(job / "tree", setup)
        summary = train_and_export(setup, hooks, out)
        _write_json(out / "summary.json", summary)
        return 0
    except BaseException as e:  # noqa: BLE001 — the miner's from READY on
        stage = hooks.stage if hooks is not None else "import"
        with contextlib.suppress(Exception):
            _write_json(out / "error.json", {"stage": str(stage),
                                             "error": f"{type(e).__name__}: {e}"[:300]})
        return MINER_RC


__all__ = ["Setup", "load_hooks", "main", "relay_series", "train_and_export"]
