"""Model-agnostic training entry point for KEEPER: ``python -m keeper.train [overrides]``.

Trains every stage through one shared loop:

    # Stage 1: task-agnostic world model on cached LIBERO-90 tokens
    uv run python -m keeper.train model=world_model data=libero

    # Stage 2a: any swappable Policy plugin on a frozen Stage-1 WM
    uv run python -m keeper.train model=policy_train policy=mlp_policy model.wm_run=runs/wm_.../

    # Stage 2b: Value Tower on the same frozen Stage-1 WM
    uv run python -m keeper.train model=value_train value=vlm_value model.wm_run=runs/wm_.../

    # Stage 3a / 3b: switch model.target_mode=dmc|td or model.awr_alpha=... on mixed demos + rollouts

The loop expects the duck-typed model contract from ``AGENTS.md``:
``loss(batch) -> (loss, parts)``, ``configure_optimizers() -> [optimizers]``,
``train_window() -> (frames, frameskip)``, optional ``trainable_state_dict()``,
optional ``configure_perf(perf)``, optional ``set_stats(stats)``, and optional
``on_optimizer_step()`` (e.g. EMA target updates in Stage-3a TD).
"""

from __future__ import annotations

from functools import partial
import hashlib
import math
from pathlib import Path
import random
import time
from typing import Any

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf, open_dict
import torch
from torch.utils.data import DataLoader, Dataset, Sampler, Subset

from keeper.config.schema import LR_SCHEDULES, TrainSettings, register_schemas
from keeper.data.datasets import build_datasets, compute_train_stats
from keeper.data.stats import DatasetStats, RunningChannelStats
from keeper.perf import apply_perf, format_perf, resolve_perf
from keeper.progress import fmt_rate, fmt_time, log
from keeper.registry import build_model
from keeper.runs import (
    CheckpointState,
    load_checkpoint,
    log_metrics,
    output_dir,
    save_best_checkpoint,
    save_checkpoint,
    save_config,
)

register_schemas()                                                # must happen before @hydra.main composes configs


def lr_multiplier(step: int, total_steps: int, warmup_steps: int = 0, schedule: str = "constant") -> float:
    """Stateless LR multiplier for 1-indexed optimizer ``step`` (linear warmup, then constant or half-cosine)."""
    if step < 1:
        raise ValueError(f"step must be >= 1; got {step}")
    if total_steps < 1:
        raise ValueError(f"total_steps must be >= 1; got {total_steps}")
    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be >= 0; got {warmup_steps}")
    if schedule not in LR_SCHEDULES:
        raise ValueError(f"lr_schedule must be one of {LR_SCHEDULES}; got {schedule!r}")
    if warmup_steps > 0 and step <= warmup_steps:
        return step / warmup_steps
    if schedule == "constant":
        return 1.0
    decay_steps = max(total_steps - warmup_steps, 1)
    progress = min(max(step - warmup_steps - 1, 0) / decay_steps, 1.0)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def derive_seed(base_seed: int, *parts: object) -> int:
    """Derive a deterministic 63-bit seed from ``base_seed`` and ``parts`` via BLAKE2b."""
    payload = "|".join([str(base_seed), *(str(p) for p in parts)]).encode()
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "little") & ((1 << 63) - 1)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _init_dataloader_worker(base_seed: int, worker_id: int) -> None:
    """Seed one DataLoader worker deterministically (top-level so ``spawn`` can pickle it)."""
    wseed = derive_seed(base_seed, "dataloader_worker", worker_id)
    random.seed(wseed)
    np.random.seed(wseed % (2**32))
    torch.manual_seed(wseed)


def _make_worker_init_fn(base_seed: int):
    """Picklable deterministic worker seeder for multi-process DataLoaders."""
    return partial(_init_dataloader_worker, base_seed)


class _EpochShuffleSampler(Sampler[int]):
    """Deterministic per-epoch shuffle supporting mid-epoch resume without re-reading skipped batches."""

    def __init__(self, n: int, base_seed: int, batch_size: int) -> None:
        """Store dataset size, base seed, and batch size."""
        self.n = n
        self.base_seed = base_seed
        self.batch_size = batch_size
        self.epoch = 1
        self.start_batch = 0

    def set_epoch(self, epoch: int, start_batch: int = 0) -> None:
        """Set active epoch and number of leading full batches to skip on resume."""
        self.epoch = epoch
        self.start_batch = start_batch

    def __iter__(self):
        """Yield shuffled dataset indices for the current epoch."""
        gen = torch.Generator().manual_seed(derive_seed(self.base_seed, "train_loader", self.epoch))
        perm = torch.randperm(self.n, generator=gen)
        offset = self.start_batch * self.batch_size
        return iter(perm[offset:].tolist())

    def __len__(self) -> int:
        """Remaining samples from ``start_batch`` onward."""
        return max(self.n - self.start_batch * self.batch_size, 0)


def fixed_val_subset(dataset: Dataset, seed: int, n_batches: int | None, batch_size: int) -> Subset:
    """Deterministic shuffled validation subset so val curves stay comparable across epochs and resume."""
    if n_batches is not None and n_batches < 0:
        raise ValueError(f"train.val_batches must be >= 0 or None; got {n_batches}")
    gen = torch.Generator().manual_seed(derive_seed(seed, "val_subset"))
    order = torch.randperm(len(dataset), generator=gen)
    if n_batches is not None:
        order = order[: n_batches * batch_size]
    return Subset(dataset, order.tolist())


def pick_device(name: str) -> torch.device:
    """Resolve ``"auto"`` to CUDA if visible else CPU, or pass explicit device names through."""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def to_device(x: Any, device: torch.device) -> Any:
    """Move tensors (or nested dicts of tensors) to ``device``, leaving metadata strings/lists untouched."""
    if torch.is_tensor(x):
        return x.to(device, non_blocking=True)
    if isinstance(x, dict):
        return {k: to_device(v, device) for k, v in x.items()}
    return x


class _MetricWindow:
    """Accumulate scalar tensors over a ``log_every`` window and sync once on ``flush()``."""

    def __init__(self) -> None:
        """Start an empty metric window."""
        self._buf: dict[str, list[torch.Tensor]] = {}

    def __bool__(self) -> bool:
        """True if at least one step has been recorded."""
        return bool(self._buf)

    def update(self, values: dict[str, torch.Tensor]) -> None:
        """Record one step's detached scalar tensors."""
        for k, v in values.items():
            self._buf.setdefault(k, []).append(v.detach().float())

    def flush(self) -> dict[str, float]:
        """Return window mean for every key in a single device->host transfer and clear the buffer."""
        if not self._buf:
            return {}
        keys = list(self._buf)
        mat = torch.stack([torch.stack(self._buf[k]) for k in keys], dim=0)
        means = mat.mean(dim=1).tolist()
        self._buf.clear()
        return dict(zip(keys, means, strict=True))


def _total_grad_norm(params: list[torch.nn.Parameter], device: torch.device) -> torch.Tensor:
    """Read-only global L2 norm of non-None gradients."""
    norms = [p.grad.detach().float().norm(2) for p in params if p.grad is not None]
    if not norms:
        return torch.zeros((), device=device)
    return torch.linalg.vector_norm(torch.stack(norms), ord=2)


@torch.inference_mode()
def evaluate_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp: dict[str, Any],
    max_batches: int | None,
    *,
    seed: int | None = None,
) -> dict[str, float]:
    """Average ``total_loss`` and loss components over up to ``max_batches`` batches."""
    model.eval()
    totals: dict[str, float] = {}
    n = 0
    fork_devices = list(range(torch.cuda.device_count())) if device.type == "cuda" else []
    with torch.random.fork_rng(devices=fork_devices, enabled=seed is not None):
        if seed is not None:
            torch.manual_seed(seed)
        for i, batch in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            with torch.autocast(**amp):
                loss, parts = model.loss(to_device(batch, device))
            totals["total_loss"] = totals.get("total_loss", 0.0) + float(loss.item())
            for k, v in parts.items():
                totals[k] = totals.get(k, 0.0) + float(v.item())
            n += 1
    return {k: v / max(n, 1) for k, v in totals.items()}


def _resolve_train_stats(cfg: DictConfig, t: TrainSettings, run_dir: Path) -> DatasetStats:
    """Resolve frozen normalization stats: resume run > explicit path > Stage-1 ``wm_run`` > cache > train-only fit."""
    if t.resume and (run_dir / "stats.json").is_file():
        stats = DatasetStats.load(run_dir / "stats.json")
        log(f"[train] reusing resumed run stats from {run_dir / 'stats.json'}")
        return stats
    if t.stats_path:
        stats = DatasetStats.load(t.stats_path)
        log(f"[train] loaded stats from {t.stats_path}")
        return stats
    # Stage-2/3 runs pointing at a Stage-1 wm_run reuse its frozen stats so units match bit-for-bit.
    wm_run = cfg.model.get("wm_run") if isinstance(cfg.model, DictConfig) else None
    if wm_run:
        wm_stats = Path(str(wm_run)) / "stats.json"
        if wm_stats.is_file():
            stats = DatasetStats.load(wm_stats)
            log(f"[train] reusing frozen Stage-1 stats from {wm_stats}")
            return stats
    # Check if the cache folder already has train-scoped stats.json; otherwise fit strictly on train splits.
    data_dict = OmegaConf.to_container(cfg.data, resolve=True)
    if isinstance(data_dict, dict) and data_dict.get("use_cache") and data_dict.get("cache"):
        cand = Path(str(data_dict["cache"])).expanduser() / "stats.json"
        if cand.is_file():
            stats = DatasetStats.load(cand)
            log(f"[train] loaded cache stats from {cand}")
            return stats
    log("[train] computing train-only DatasetStats (zero val leakage)")
    return compute_train_stats(data_dict)


def _data_uses_raw_rgb(data_cfg: Any) -> bool:
    """True if ``data_cfg`` (or any source in a mixture) reads raw RGB frames (``use_cache=False``)."""
    d = OmegaConf.to_container(data_cfg, resolve=True) if isinstance(data_cfg, DictConfig) else data_cfg
    if not isinstance(d, dict):
        return False
    if d.get("name") == "mixture":
        for entry in d.get("train") or []:
            src = entry.get("source") if isinstance(entry, dict) else None
            if isinstance(src, dict) and not src.get("use_cache", False):
                return True
        for src in (d.get("val") or {}).values():
            if isinstance(src, dict) and not src.get("use_cache", False):
                return True
        return False
    return not bool(d.get("use_cache", False))


def _ensure_vision_encoder_if_uncached(cfg: DictConfig) -> None:
    """Auto-enable vision encoding on ``cfg.model`` when ``cfg.data`` streams raw RGB frames."""
    if not _data_uses_raw_rgb(cfg.data):
        return
    with open_dict(cfg):
        if "load_encoder" in cfg.model and not bool(cfg.model.load_encoder):
            cfg.model.load_encoder = True
            log("[train] data.use_cache=False -> enabling model.load_encoder=True for on-the-fly VLM encoding")
        elif "encoder" in cfg.model and cfg.model.encoder is not None and "load_vision" in cfg.model.encoder:
            if not bool(cfg.model.encoder.load_vision):
                cfg.model.encoder.load_vision = True
                log("[train] data.use_cache=False -> enabling model.encoder.load_vision=True (shared with frozen WM)")


@torch.inference_mode()
def _estimate_online_vlm_stats(
    train_ds: Dataset,
    encoder: Any,
    stats: DatasetStats,
    device: torch.device,
    amp: dict[str, Any],
    *,
    seed: int,
    max_windows: int = 16,
) -> DatasetStats:
    """Estimate ``(vlm_mean, vlm_std)`` on a deterministic train-only subset when training uncached."""
    n = min(len(train_ds), max_windows)
    if n == 0:
        return stats
    gen = torch.Generator().manual_seed(derive_seed(seed, "online_vlm_stats"))
    indices = torch.randperm(len(train_ds), generator=gen)[:n].tolist()
    acc = RunningChannelStats(int(encoder.visual_dim))
    for idx in indices:
        sample = train_ds[idx]
        vis = sample["obs"]["visual"]
        if vis.ndim != 5:                                         # (T, n_cam, 3, H, W) raw RGB expected
            return stats
        flat = vis.flatten(0, 1).to(device, non_blocking=True)    # (T * n_cam, 3, H, W)
        with torch.autocast(**amp):
            tokens = encoder.encode_images(flat)                  # (T * n_cam, P, visual_dim)
        acc.update(tokens.float())
    stats.vlm_mean, stats.vlm_std = acc.finalize()
    stats.n_vlm_tokens = acc.count
    log(f"[train] estimated train-only VLM token stats online ({acc.count:,} tokens from {n} windows)")
    return stats


def train(cfg: DictConfig, *, model: torch.nn.Module | None = None, stats: DatasetStats | None = None) -> dict[str, float]:
    """Train ``cfg.model`` on ``cfg.data`` and return the last logged train/val metrics.

    Tests can call ``train(cfg, model=..., stats=...)`` directly with injected
    offline fake models/encoders without launching Hydra from the CLI.
    """
    t: TrainSettings = OmegaConf.to_object(
        OmegaConf.merge(OmegaConf.structured(TrainSettings), OmegaConf.to_container(cfg.train, resolve=True))
    )
    seed_everything(int(cfg.seed))
    device = pick_device(str(cfg.device))
    perf = resolve_perf(cfg.perf, device)

    if model is None:
        _ensure_vision_encoder_if_uncached(cfg)

    run_dir = Path(t.resume) if t.resume else output_dir()
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(run_dir, cfg)

    gpu = f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""
    log(f"[train] run={run_dir} | model={cfg.model.name} | device={device}{gpu}")
    log(f"[train] perf: {format_perf(perf, include_train=True)}")

    if stats is None:
        stats = _resolve_train_stats(cfg, t, run_dir)
    stats.save(run_dir / "stats.json")

    if model is None:
        model = build_model(OmegaConf.to_container(cfg.model, resolve=True))
    if hasattr(model, "set_stats"):
        model.set_stats(stats)
    model = model.to(device)
    apply_perf(model, perf)

    num_frames, _frameskip = model.train_window()
    train_ds, val_datasets = build_datasets(
        OmegaConf.to_container(cfg.data, resolve=True),
        num_frames=num_frames,
        stats=stats,
    )
    if len(train_ds) == 0:
        raise ValueError("training dataset yielded 0 windows (check window_len vs episode lengths)")

    # Uncached Stage-1 training without a cache stats.json: estimate VLM channel scale on train windows only.
    if (
        stats.vlm_mean is None
        and _data_uses_raw_rgb(cfg.data)
        and getattr(model, "encoder", None) is not None
        and hasattr(model, "set_stats")
    ):
        stats = _estimate_online_vlm_stats(train_ds, model.encoder, stats, device, perf.amp, seed=int(cfg.seed))
        model.set_stats(stats)
        stats.save(run_dir / "stats.json")

    n_params = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"[train] params: {n_params / 1e6:.2f}M total ({n_train / 1e6:.2f}M trainable) | "
        f"train windows: {len(train_ds):,} | val splits: { {k: len(v) for k, v in val_datasets.items()} }")

    optimizers = model.configure_optimizers()
    opt_cfg = model.optimization_settings() if hasattr(model, "optimization_settings") else {}
    grad_clip = opt_cfg.get("grad_clip", None)
    warmup_steps = int(opt_cfg.get("warmup_steps", 0))
    lr_schedule = str(opt_cfg.get("lr_schedule", "constant"))
    base_lrs = [[float(g["lr"]) for g in opt.param_groups] for opt in optimizers]
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    # Resume state if requested.
    start_epoch = 1
    step = 0
    resume_step_in_epoch = 0
    best_val_loss: float | None = None
    if t.resume:
        ckpt_path = run_dir / "checkpoints" / "last.pt"
        state: CheckpointState = load_checkpoint(ckpt_path, model, optimizers=optimizers, map_location=device)
        step = state.step
        best_val_loss = state.best_val_loss
        if state.epoch_done:
            start_epoch = state.epoch + 1
            resume_step_in_epoch = 0
        else:
            start_epoch = state.epoch
            resume_step_in_epoch = state.step_in_epoch
        log(f"[train] resumed from {ckpt_path} (epoch={state.epoch}, step={step}, epoch_done={state.epoch_done})")

    steps_per_epoch = max(len(train_ds) // t.batch_size, 1)
    planned_total_steps = t.max_steps if t.max_steps is not None else t.epochs * steps_per_epoch

    sampler = _EpochShuffleSampler(len(train_ds), int(cfg.seed), t.batch_size)
    pin_mem = device.type == "cuda"
    worker_init = _make_worker_init_fn(int(cfg.seed)) if t.num_workers > 0 else None
    train_loader = DataLoader(
        train_ds,
        batch_size=t.batch_size,
        sampler=sampler,
        drop_last=(len(train_ds) >= t.batch_size),
        num_workers=t.num_workers,
        pin_memory=pin_mem,
        worker_init_fn=worker_init,
        persistent_workers=(t.num_workers > 0),
    )

    val_loaders: dict[str, DataLoader] = {}
    for split_name, vds in val_datasets.items():
        if len(vds) == 0:
            continue
        sub = fixed_val_subset(vds, int(cfg.seed), t.val_batches, t.batch_size)
        val_loaders[split_name] = DataLoader(
            sub,
            batch_size=t.batch_size,
            shuffle=False,
            num_workers=t.num_workers,
            pin_memory=pin_mem,
            worker_init_fn=worker_init,
        )

    last_metrics: dict[str, float] = {}
    t_run_start = time.perf_counter()
    stop_early = False
    try:
        for epoch in range(start_epoch, t.epochs + 1):
            if hasattr(train_ds, "set_epoch"):
                train_ds.set_epoch(epoch)
            skip_batches = resume_step_in_epoch if epoch == start_epoch else 0
            sampler.set_epoch(epoch, start_batch=skip_batches)
            model.train()

            win = _MetricWindow()
            t_win = time.perf_counter()
            steps_in_win = 0
            step_in_epoch = skip_batches

            for batch in train_loader:
                step += 1
                step_in_epoch += 1
                steps_in_win += 1

                mult = lr_multiplier(step, planned_total_steps, warmup_steps=warmup_steps, schedule=lr_schedule)
                for opt, lrs in zip(optimizers, base_lrs, strict=True):
                    for grp, base_lr in zip(opt.param_groups, lrs, strict=True):
                        grp["lr"] = base_lr * mult
                    opt.zero_grad(set_to_none=True)

                with torch.autocast(**perf.amp):
                    loss, parts = model.loss(to_device(batch, device))
                loss.backward()

                if grad_clip is not None:
                    grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=float(grad_clip))
                else:
                    grad_norm = _total_grad_norm(trainable_params, device)

                for opt in optimizers:
                    opt.step()
                if hasattr(model, "on_optimizer_step"):
                    model.on_optimizer_step()

                win.update({"total_loss": loss, "grad_norm": grad_norm, **parts})

                if step % t.log_every == 0:
                    means = win.flush()
                    dt = time.perf_counter() - t_win
                    lr_now = optimizers[0].param_groups[0]["lr"]
                    rec = {"split": "train", "epoch": epoch, "step": step, "lr": lr_now, **means}
                    log_metrics(run_dir, rec)
                    last_metrics.update(means)
                    log(f"[train] ep {epoch}/{t.epochs} | step {step} | loss {means['total_loss']:.4f} | "
                        f"grad {means['grad_norm']:.2f} | lr {lr_now:.2e} | {fmt_rate(dt / max(steps_in_win, 1), 'it')}")
                    t_win = time.perf_counter()
                    steps_in_win = 0

                if t.keep_every_steps > 0 and step % t.keep_every_steps == 0:
                    save_checkpoint(
                        run_dir, model, optimizers, epoch=epoch, step=step,
                        step_in_epoch=step_in_epoch, epoch_done=False, keep_step=True,
                        best_val_loss=best_val_loss,
                    )

                if t.max_steps is not None and step >= t.max_steps:
                    stop_early = True
                    break

            if win:                                                       # flush any trailing steps at epoch end
                means = win.flush()
                lr_now = optimizers[0].param_groups[0]["lr"]
                log_metrics(run_dir, {"split": "train", "epoch": epoch, "step": step, "lr": lr_now, **means})
                last_metrics.update(means)

            # Validation pass across all named val splits.
            run_val = bool(val_loaders) and (
                stop_early
                or (t.val_every_epochs > 0 and (epoch % t.val_every_epochs == 0 or epoch == t.epochs))
            )
            if run_val:
                primary_val_loss: float | None = None
                for split_name, vloader in val_loaders.items():
                    vmetrics = evaluate_loader(
                        model, vloader, device, perf.amp, t.val_batches,
                        seed=derive_seed(int(cfg.seed), "val_eval", split_name),
                    )
                    prefixed = {f"val_{split_name}_{k}": v for k, v in vmetrics.items()}
                    log_metrics(run_dir, {"split": f"val/{split_name}", "epoch": epoch, "step": step, **vmetrics})
                    last_metrics.update(prefixed)
                    log(f"[val]   ep {epoch} | {split_name} | total_loss {vmetrics['total_loss']:.4f}")
                    if primary_val_loss is None:
                        primary_val_loss = vmetrics["total_loss"]
                        last_metrics["val_total_loss"] = primary_val_loss
                if primary_val_loss is not None and (best_val_loss is None or primary_val_loss < best_val_loss):
                    best_val_loss = primary_val_loss
                    save_best_checkpoint(run_dir, model, epoch=epoch, step=step, val_loss=primary_val_loss)
                    log(f"[ckpt]  new best val_total_loss={best_val_loss:.4f} -> checkpoints/best.pt")

            keep_epoch = (t.save_every_epochs > 0 and epoch % t.save_every_epochs == 0)
            save_checkpoint(
                run_dir, model, optimizers, epoch=epoch, step=step,
                keep_epoch=keep_epoch, step_in_epoch=(step_in_epoch if stop_early else 0),
                epoch_done=not stop_early, best_val_loss=best_val_loss,
            )
            if stop_early:
                break

        log(f"[train] finished {step} steps in {fmt_time(time.perf_counter() - t_run_start)} -> {run_dir}")
        return last_metrics
    finally:
        if hasattr(train_ds, "close"):
            train_ds.close()
        for vds in val_datasets.values():
            if hasattr(vds, "close"):
                vds.close()


@hydra.main(version_base=None, config_path="../configs", config_name="train")
def main(cfg: DictConfig) -> None:
    """``python -m keeper.train``: Hydra composes ``configs/train.yaml`` and runs ``train(cfg)``."""
    train(cfg)


if __name__ == "__main__":  # run as `uv run python -m keeper.train`
    main()
