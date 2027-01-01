"""Run and result directories: saving configs, checkpoints, metrics and results.

A training run lives in ``runs/<name>/<YYYYmmdd_HHMMSS>/`` (Hydra creates it)::

    config.yaml            the fully resolved config, used to rebuild the model
    metrics.jsonl          one JSON line per log step and per epoch
    checkpoints/last.pt    {"model", "optimizers", "epoch", "step", ...} (resumable)
    checkpoints/best.pt    {"model", "epoch", "step", "val_total_loss"} (weights-only best val checkpoint)
    checkpoints/step_N.pt  {"model", "epoch", "step"} (weights-only snapshot every keep_every_steps)
    checkpoints/epoch_N.pt {"model", "epoch", "step"} (weights-only snapshot every save_every epochs)
    .hydra/                Hydra's own copy of the config and overrides

Every checkpoint written here stores plain tensors and metadata only, and is
loaded with ``weights_only=True`` (safe). Frozen pretrained backbones such as
SmolVLM-256M or SmolLM2-135M are excluded via ``model.trainable_state_dict()``
so checkpoints stay compact and missing frozen keys are allowed on load.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import time
from pathlib import Path
from typing import Any, Sequence

import torch
from omegaconf import DictConfig, OmegaConf


@dataclass(frozen=True)
class CheckpointState:
    """Progress metadata returned by ``load_checkpoint`` for resuming training."""

    epoch: int                            # 1-indexed epoch number of this checkpoint
    step: int                             # global optimizer step count completed so far
    step_in_epoch: int = 0                # batches already completed inside ``epoch`` (0 when ``epoch_done``)
    epoch_done: bool = True               # False for mid-epoch checkpoints; resume continues the same epoch
    best_val_loss: float | None = None    # lowest val_total_loss seen so far (for checkpoints/best.pt across resume)
    val_total_loss: float | None = None   # validation loss recorded on best.pt snapshots (None on last/step/epoch)


def output_dir() -> Path:
    """The folder Hydra made for this run (or the current folder outside Hydra)."""
    try:
        from hydra.core.hydra_config import HydraConfig             # lazy import so helpers work without initializing Hydra

        return Path(HydraConfig.get().runtime.output_dir)           # active Hydra run directory (e.g. runs/<name>/<timestamp>)
    except ValueError:                                              # HydraConfig.get() raises this outside Hydra (tests, notebooks)
        return Path.cwd()                                           # safe fallback directory when not launched via Hydra


def save_config(run_dir: Path, cfg: DictConfig) -> None:
    """Write the fully resolved config to <run_dir>/config.yaml (interpolations filled in)."""
    run_dir.mkdir(parents=True, exist_ok=True)                      # ensure directory exists when called outside Hydra
    # resolve=True expands ${...} interpolations so the saved YAML is completely self-contained.
    (run_dir / "config.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True))  # snapshot exact run settings to disk


def log_metrics(run_dir: Path, record: dict[str, Any]) -> None:
    """Append one JSON line (with a timestamp) to <run_dir>/metrics.jsonl. Tensors become numbers."""
    # Prepend wall-clock timestamp and convert scalar PyTorch tensors into JSON-serializable Python numbers.
    record = {"time": time.time(), **{k: (v.item() if torch.is_tensor(v) else v) for k, v in record.items()}}
    with open(run_dir / "metrics.jsonl", "a") as f:                 # append mode keeps one cumulative log for the whole run
        f.write(json.dumps(record) + "\n")                          # JSON Lines: one self-contained JSON object per line


def model_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Weights worth saving: models with frozen pretrained parts can leave them out."""
    # Duck typing: let models exclude frozen pretrained backbones via trainable_state_dict(), else save everything.
    fn = getattr(model, "trainable_state_dict", None)               # optional hook omitting frozen weights (e.g. SmolVLM)
    return fn() if fn is not None else model.state_dict()           # fall back to full state_dict for plain models


def _atomic_save(payload: dict[str, Any], path: Path) -> None:
    """Write ``payload`` to a temporary file and atomically replace ``path`` so crashes never leave a half-written file."""
    tmp = path.with_name(path.name + ".tmp")                        # same directory guarantees rename stays on one filesystem
    torch.save(payload, tmp)                                        # serialize completely before touching the live target
    tmp.replace(path)                                               # POSIX atomic rename over any previous checkpoint


def load_model_state(model: torch.nn.Module, state: dict[str, torch.Tensor]) -> None:
    """Load saved weights into ``model``, allowing only frozen pretrained keys (excluded by ``model_state``) to be absent."""
    # Use strict=False only so intentionally omitted frozen keys can be absent; check every other mismatch explicitly below.
    result = model.load_state_dict(state, strict=False)             # returns (missing_keys, unexpected_keys)
    frozen = set(model.state_dict()) - set(model_state(model))      # keys the model chose not to save (e.g. frozen SmolVLM/SmolLM2)
    bad_missing = [k for k in result.missing_keys if k not in frozen]  # trainable keys that should have been in the checkpoint
    if bad_missing or result.unexpected_keys:                       # a different architecture or config than the run trained
        raise RuntimeError(f"checkpoint does not match the model: missing {bad_missing}, unexpected {result.unexpected_keys}")


def save_checkpoint(run_dir: Path, model, optimizers, epoch: int, step: int, keep_epoch: bool = False,
                    step_in_epoch: int = 0, epoch_done: bool = True, keep_step: bool = False,
                    best_val_loss: float | None = None) -> Path:
    """Atomically save ``checkpoints/last.pt`` (with optimizers) and optional weights-only ``epoch_N.pt`` / ``step_N.pt``."""
    # Prepare checkpoint folder and extract only trainable weights once for all files written in this call.
    ckpt_dir = run_dir / "checkpoints"                              # runs/<name>/<timestamp>/checkpoints
    ckpt_dir.mkdir(parents=True, exist_ok=True)                     # create folder on the first save
    weights = model_state(model)                                    # trainable weights only (no frozen backbones)
    path = ckpt_dir / "last.pt"                                     # always the newest, resumable checkpoint

    # Atomically overwrite last.pt with full resume state, then write any requested weights-only archive snapshots.
    _atomic_save({"model": weights, "optimizers": [o.state_dict() for o in optimizers],  # weights + optimizer momentum/steps
                  "epoch": epoch, "step": step, "step_in_epoch": int(step_in_epoch),     # exact progress for mid-epoch resume
                  "epoch_done": bool(epoch_done), "best_val_loss": best_val_loss}, path)  # best val loss survives resume
    if keep_epoch:                                                  # periodic epoch snapshot: weights only (3x smaller than with AdamW)
        _atomic_save({"model": weights, "epoch": epoch, "step": step}, ckpt_dir / f"epoch_{epoch}.pt")
    if keep_step:                                                   # periodic step snapshot: weights only (for long-epoch runs)
        _atomic_save({"model": weights, "epoch": epoch, "step": step}, ckpt_dir / f"step_{step}.pt")
    return path                                                     # path to last.pt


def save_best_checkpoint(run_dir: Path, model, epoch: int, step: int, val_loss: float) -> Path:
    """Atomically save weights-only ``checkpoints/best.pt`` when validation loss sets a new best."""
    ckpt_dir = run_dir / "checkpoints"                              # runs/<name>/<timestamp>/checkpoints
    ckpt_dir.mkdir(parents=True, exist_ok=True)                     # ensure folder exists even if called before first last.pt
    path = ckpt_dir / "best.pt"                                     # lowest val_total_loss seen so far
    _atomic_save({"model": model_state(model), "epoch": epoch, "step": step, "val_total_loss": float(val_loss)}, path)  # weights-only best snapshot
    return path                                                     # path to best.pt


def load_checkpoint(path: str | Path, model: torch.nn.Module, optimizers: Sequence[torch.optim.Optimizer] | None = None,
                    map_location: str | torch.device = "cpu") -> CheckpointState:
    """Load model weights (and optimizer states, if requested) from a run checkpoint. Returns ``CheckpointState``."""
    # Load plain tensors safely (weights_only=True blocks arbitrary pickle execution) and restore trainable weights.
    payload = torch.load(Path(path), map_location=map_location, weights_only=True)  # safe plain-tensor checkpoint dict
    load_model_state(model, payload["model"])                       # validate keys and load trainable weights into model

    # Restore optimizer states when resuming training, reconciling fused flags and step-tensor placement for the active device.
    if optimizers is not None:                                      # eval loads pass None; training resumes pass live optimizers
        if "optimizers" not in payload:                             # weights-only snapshots (best/epoch/step) omit optimizer state
            raise KeyError(f"checkpoint {path} has no optimizer states (weights-only snapshot); resume from last.pt instead")
        if len(payload["optimizers"]) != len(optimizers):           # optimizer layout must match the live model
            raise RuntimeError(f"checkpoint {path} has {len(payload['optimizers'])} optimizers, model has {len(optimizers)}")
        for opt, state in zip(optimizers, payload["optimizers"], strict=True):  # restore each optimizer in lockstep
            # Apply the active machine's perf.fused_optimizer choice *before* load_state_dict so PyTorch
            # places optimizer state tensors according to the active fused flag, not the checkpoint's.
            orig_fused = [g.get("fused") for g in opt.param_groups]  # active device's fused setting per parameter group
            patched = dict(state)                                   # shallow copy so we do not mutate the loaded payload dict
            if "param_groups" in state and len(state["param_groups"]) == len(orig_fused):  # splice active fused flags into saved groups
                patched["param_groups"] = [                         # keep saved hyperparams while using active fused setting
                    ({**sg, "fused": fused} if fused is not None else dict(sg))
                    for sg, fused in zip(state["param_groups"], orig_fused, strict=True)
                ]
            opt.load_state_dict(patched)                            # move moment buffers to each parameter's device

            # Align Adam/AdamW scalar step tensors with fused/capturable rules: on param.device when
            # fused or capturable, and on CPU otherwise (avoids per-param CUDA syncs or device crashes).
            for g in opt.param_groups:                              # check every param group's execution mode
                need_param_dev = bool(g.get("fused") or g.get("capturable"))  # fused/capturable kernels require on-device fp32 step
                for p in g["params"]:                               # inspect each parameter's optimizer state entry
                    st = opt.state.get(p)                           # may be None if parameter has not stepped yet
                    if not isinstance(st, dict) or not isinstance(st.get("step"), torch.Tensor):  # skip stateless params or int steps
                        continue
                    step_t = st["step"]                             # scalar step counter tensor
                    if need_param_dev:                              # fused/capturable path: step must be float32 on param's device
                        if step_t.device != p.device or step_t.dtype != torch.float32:  # avoid redundant copy if already aligned
                            st["step"] = step_t.to(device=p.device, dtype=torch.float32)  # move and cast for fused AdamW
                    elif step_t.device.type != "cpu":               # unfused AdamW expects CPU scalar step to prevent GPU syncs
                        st["step"] = step_t.cpu()                   # move step tensor back to CPU

    # Package saved progress and validation tracking metadata into an immutable CheckpointState.
    best_raw = payload.get("best_val_loss")                         # None on older checkpoints or runs without validation
    val_raw = payload.get("val_total_loss")                         # set only on best.pt snapshots
    return CheckpointState(
        epoch=int(payload["epoch"]),                                # 1-indexed epoch number at save time
        step=int(payload["step"]),                                  # global optimizer step count
        step_in_epoch=int(payload.get("step_in_epoch", 0)),         # completed batches inside epoch (0 for end-of-epoch saves)
        epoch_done=bool(payload.get("epoch_done", True)),           # False for mid-epoch checkpoints; resume continues same epoch
        best_val_loss=(None if best_raw is None else float(best_raw)),  # lowest val_total_loss seen across prior training
        val_total_loss=(None if val_raw is None else float(val_raw)),   # validation loss recorded on best.pt
    )


def load_run(run_dir: str | Path, checkpoint: str = "last.pt", map_location: str = "cpu",
             overrides: Sequence[str] = (), *, return_state: bool = False):
    """Rebuild (config, model) from a run folder, with weights from checkpoints/<checkpoint>.

    ``overrides`` are dotted ``key=value`` strings such as
    ``model.dropout=0.0`` or ``data.root=/mnt/libero``, applied on top of the
    saved config before the model is built. A model key the model does not
    have fails when the model is built; one that changes the architecture
    fails when the weights are loaded.

    The model is built by name from the saved ``model`` config, then the
    saved weights are loaded. Keys missing from the checkpoint are allowed
    only if the model says they are frozen pretrained weights it loads
    itself (excluded by ``trainable_state_dict()``). Pass
    ``return_state=True`` to also receive the ``CheckpointState`` metadata as
    a third return element.
    """
    from keeper.registry import build_model                         # imported here to avoid a circular import at module load

    # Load the run's resolved config and apply any caller-supplied dotlist overrides.
    run_dir = Path(run_dir)                                         # accept a str too
    cfg = OmegaConf.load(run_dir / "config.yaml")                   # the resolved config the run was trained with
    if overrides:                                                   # apply command-line model.* / data.* overrides
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))  # merge cleanly on top of saved config
    model_cfg = OmegaConf.to_container(cfg.model, resolve=True)     # plain Python dict for build_model

    # If the run initialized from a base checkpoint, skip reloading that file:
    # checkpoints/<checkpoint> overwrites all trainable weights next.
    if isinstance(model_cfg, dict) and model_cfg.get("checkpoint"):  # avoid redundant base-checkpoint I/O or missing-path errors
        model_cfg["checkpoint"] = None                              # build fresh weights before loading this run's checkpoint

    # Rebuild the exact model architecture and load the requested checkpoint's trainable weights.
    model = build_model(model_cfg)                                  # same architecture, fresh weights
    state = load_checkpoint(run_dir / "checkpoints" / checkpoint, model, map_location=map_location)  # restore weights + metadata
    if return_state:                                                # optionally return CheckpointState alongside (cfg, model)
        return cfg, model, state
    return cfg, model                                               # default 2-tuple for eval and inference callers
