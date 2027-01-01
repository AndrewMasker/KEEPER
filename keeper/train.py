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
    # Validate inputs loudly so misconfigured schedules never produce NaN or negative LRs.
    if step < 1:                                                  # optimizer steps are 1-indexed so step 1 has non-zero warmup LR
        raise ValueError(f"step must be >= 1; got {step}")
    if total_steps < 1:                                           # need a positive horizon to compute decay progress
        raise ValueError(f"total_steps must be >= 1; got {total_steps}")
    if warmup_steps < 0:                                          # negative warmup has no meaning
        raise ValueError(f"warmup_steps must be >= 0; got {warmup_steps}")
    if schedule not in LR_SCHEDULES:                              # guard against unknown schedule strings
        raise ValueError(f"lr_schedule must be one of {LR_SCHEDULES}; got {schedule!r}")

    # Linear ramp during warmup, then hold at 1.0 or follow a half-cosine decay down to 0.
    if warmup_steps > 0 and step <= warmup_steps:                 # linear warmup phase: 1/W, 2/W, ..., W/W
        return step / warmup_steps
    if schedule == "constant":                                    # flat learning rate after warmup
        return 1.0
    decay_steps = max(total_steps - warmup_steps, 1)              # remaining steps after warmup (clamped >= 1)
    progress = min(max(step - warmup_steps - 1, 0) / decay_steps, 1.0)  # normalized decay fraction in [0, 1]
    return 0.5 * (1.0 + math.cos(math.pi * progress))             # smooth half-cosine decay from 1.0 -> 0.0


def derive_seed(base_seed: int, *parts: object) -> int:
    """Derive a deterministic 63-bit seed from ``base_seed`` and ``parts`` via BLAKE2b."""
    # Hash canonical string parts so independent streams (workers, epochs, val splits) never collide across OSes.
    payload = "|".join([str(base_seed), *(str(p) for p in parts)]).encode()  # deterministic UTF-8 key
    digest = hashlib.blake2b(payload, digest_size=8).digest()     # 64-bit platform-independent cryptographic hash
    return int.from_bytes(digest, "little") & ((1 << 63) - 1)     # mask to positive signed 63-bit int for torch.Generator


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs."""
    random.seed(seed)                                             # Python stdlib random (data splits, augmentations)
    np.random.seed(seed)                                          # NumPy global RNG (env/data sampling)
    torch.manual_seed(seed)                                       # PyTorch CPU + CUDA RNGs


def _init_dataloader_worker(base_seed: int, worker_id: int) -> None:
    """Seed one DataLoader worker deterministically (top-level so ``spawn`` can pickle it)."""
    wseed = derive_seed(base_seed, "dataloader_worker", worker_id)  # unique deterministic seed per worker process
    random.seed(wseed)                                            # seed worker's Python RNG
    np.random.seed(wseed % (2**32))                               # NumPy legacy seed requires unsigned 32-bit int
    torch.manual_seed(wseed)                                      # seed worker's PyTorch RNG


def _make_worker_init_fn(base_seed: int):
    """Picklable deterministic worker seeder for multi-process DataLoaders."""
    return partial(_init_dataloader_worker, base_seed)            # bind base_seed while keeping top-level picklability


class _EpochShuffleSampler(Sampler[int]):
    """Deterministic per-epoch shuffle supporting mid-epoch resume without re-reading skipped batches."""

    def __init__(self, n: int, base_seed: int, batch_size: int) -> None:
        """Store dataset size, base seed, and batch size."""
        self.n = n                                                # total number of windows in the training dataset
        self.base_seed = base_seed                                # run seed used to derive per-epoch permutations
        self.batch_size = batch_size                              # needed to translate skipped batch count -> sample offset
        self.epoch = 1                                            # active 1-indexed epoch
        self.start_batch = 0                                      # leading completed batches to skip on mid-epoch resume

    def set_epoch(self, epoch: int, start_batch: int = 0) -> None:
        """Set active epoch and number of leading full batches to skip on resume."""
        self.epoch = epoch                                        # selects the epoch's deterministic shuffle seed
        self.start_batch = start_batch                            # non-zero only on the resumed partial epoch

    def __iter__(self):
        """Yield shuffled dataset indices for the current epoch."""
        # Reconstruct the exact permutation for self.epoch and slice past already-completed batches.
        gen = torch.Generator().manual_seed(derive_seed(self.base_seed, "train_loader", self.epoch))  # epoch-specific RNG
        perm = torch.randperm(self.n, generator=gen)              # (n,) reproducible permutation of [0, n)
        offset = self.start_batch * self.batch_size               # number of samples already consumed before crash/pause
        return iter(perm[offset:].tolist())                       # yield remaining sample indices without re-reading skipped data

    def __len__(self) -> int:
        """Remaining samples from ``start_batch`` onward."""
        return max(self.n - self.start_batch * self.batch_size, 0)  # remaining sample count (clamped >= 0)


def fixed_val_subset(dataset: Dataset, seed: int, n_batches: int | None, batch_size: int) -> Subset:
    """Deterministic shuffled validation subset so val curves stay comparable across epochs and resume."""
    if n_batches is not None and n_batches < 0:                   # reject negative batch caps loudly
        raise ValueError(f"train.val_batches must be >= 0 or None; got {n_batches}")
    gen = torch.Generator().manual_seed(derive_seed(seed, "val_subset"))  # fixed seed independent of epoch
    order = torch.randperm(len(dataset), generator=gen)           # shuffle so a capped subset spans all tasks/episodes
    if n_batches is not None:                                     # cap validation cost to n_batches full batches
        order = order[: n_batches * batch_size]                   # keep the exact same validation indices every epoch
    return Subset(dataset, order.tolist())                        # wrap indices in a lightweight torch Subset


def pick_device(name: str) -> torch.device:
    """Resolve ``"auto"`` to CUDA if visible else CPU, or pass explicit device names through."""
    if name == "auto":                                            # prefer GPU when available, fall back seamlessly to CPU
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)                                     # honor explicit device strings like "cpu" or "cuda:1"


def to_device(x: Any, device: torch.device) -> Any:
    """Move tensors (or nested dicts of tensors) to ``device``, leaving metadata strings/lists untouched."""
    if torch.is_tensor(x):                                        # leaf tensor -> async H2D transfer when memory is pinned
        return x.to(device, non_blocking=True)
    if isinstance(x, dict):                                       # recurse into nested dicts such as batch["obs"]
        return {k: to_device(v, device) for k, v in x.items()}
    return x                                                      # leave strings, lists, and scalars untouched


class _MetricWindow:
    """Accumulate scalar tensors over a ``log_every`` window and sync once on ``flush()``."""

    def __init__(self) -> None:
        """Start an empty metric window."""
        self._buf: dict[str, list[torch.Tensor]] = {}             # metric name -> list of detached fp32 device scalars

    def __bool__(self) -> bool:
        """True if at least one step has been recorded."""
        return bool(self._buf)                                    # lets epoch-end check whether trailing steps remain

    def update(self, values: dict[str, torch.Tensor]) -> None:
        """Record one step's detached scalar tensors."""
        for k, v in values.items():                               # stay on GPU (no .item() sync) until flush()
            self._buf.setdefault(k, []).append(v.detach().float())  # detach from graph and cast to fp32 for accurate means

    def flush(self) -> dict[str, float]:
        """Return window mean for every key in a single device->host transfer and clear the buffer."""
        if not self._buf:                                         # nothing recorded since last flush
            return {}
        keys = list(self._buf)                                    # freeze key order to pair back after .tolist()
        mat = torch.stack([torch.stack(self._buf[k]) for k in keys], dim=0)  # (n_metrics, n_steps) on device
        means = mat.mean(dim=1).tolist()                          # single GPU->CPU synchronization for all metrics at once
        self._buf.clear()                                         # reset window for the next log_every interval
        return dict(zip(keys, means, strict=True))                # map each metric name -> Python float window mean


def _total_grad_norm(params: list[torch.nn.Parameter], device: torch.device) -> torch.Tensor:
    """Read-only global L2 norm of non-None gradients."""
    norms = [p.grad.detach().float().norm(2) for p in params if p.grad is not None]  # per-tensor fp32 L2 norms
    if not norms:                                                 # guard against steps with no gradients populated
        return torch.zeros((), device=device)                     # scalar 0 tensor on the same device
    return torch.linalg.vector_norm(torch.stack(norms), ord=2)    # sqrt(sum_i ||g_i||_2^2) without mutating grads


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
    # Run eval under an isolated RNG fork so stochastic val losses (e.g. dropout/sampling) never perturb train RNG.
    model.eval()                                                  # disable dropout and train-only stochastic layers
    totals: dict[str, float] = {}                                 # metric name -> running sum across val batches
    n = 0                                                         # count of evaluated batches
    fork_devices = list(range(torch.cuda.device_count())) if device.type == "cuda" else []  # save/restore CUDA RNG too
    with torch.random.fork_rng(devices=fork_devices, enabled=seed is not None):  # keep validation deterministic & isolated
        if seed is not None:                                      # re-seed inside the fork for epoch-to-epoch comparability
            torch.manual_seed(seed)
        for i, batch in enumerate(loader):                        # iterate sequentially over the fixed validation subset
            if max_batches is not None and i >= max_batches:      # enforce optional batch cap
                break
            with torch.autocast(**amp):                           # match training precision (bf16 on Ampere+, else fp32)
                loss, parts = model.loss(to_device(batch, device))  # forward-only loss and component dict
            totals["total_loss"] = totals.get("total_loss", 0.0) + float(loss.item())  # accumulate scalar total loss
            for k, v in parts.items():                            # accumulate every auxiliary loss/diagnostic term
                totals[k] = totals.get(k, 0.0) + float(v.item())
            n += 1                                                # count completed validation batch
    return {k: v / max(n, 1) for k, v in totals.items()}          # return batch-averaged validation metrics


def _resolve_train_stats(cfg: DictConfig, t: TrainSettings, run_dir: Path) -> DatasetStats:
    """Resolve frozen normalization stats: resume run > explicit path > Stage-1 ``wm_run`` > cache > train-only fit."""
    # Priority 1: on resume, reuse the exact stats.json saved in run_dir so units never drift mid-run.
    if t.resume and (run_dir / "stats.json").is_file():
        stats = DatasetStats.load(run_dir / "stats.json")         # load run's frozen normalization parameters
        log(f"[train] reusing resumed run stats from {run_dir / 'stats.json'}")
        return stats
    # Priority 2: explicit stats_path override provided by the user.
    if t.stats_path:
        stats = DatasetStats.load(t.stats_path)                   # load user-specified stats file
        log(f"[train] loaded stats from {t.stats_path}")
        return stats
    # Priority 3: Stage-2/3 runs pointing at a Stage-1 wm_run reuse its frozen stats so units match bit-for-bit.
    wm_run = cfg.model.get("wm_run") if isinstance(cfg.model, DictConfig) else None  # Stage-1 world-model run path if any
    if wm_run:
        wm_stats = Path(str(wm_run)) / "stats.json"               # expected stats path inside the Stage-1 run folder
        if wm_stats.is_file():
            stats = DatasetStats.load(wm_stats)                   # inherit exact Stage-1 action/proprio/VLM scaling
            log(f"[train] reusing frozen Stage-1 stats from {wm_stats}")
            return stats
    # Priority 4: check if the precomputed token cache already carries train-scoped stats.json; else fit strictly on train splits.
    data_dict = OmegaConf.to_container(cfg.data, resolve=True)    # plain dict to inspect use_cache / cache paths
    if isinstance(data_dict, dict) and data_dict.get("use_cache") and data_dict.get("cache"):
        cand = Path(str(data_dict["cache"])).expanduser() / "stats.json"  # train-only stats written by keeper.data.cache
        if cand.is_file():
            stats = DatasetStats.load(cand)                       # includes precomputed vlm_mean/vlm_std from cache build
            log(f"[train] loaded cache stats from {cand}")
            return stats
    log("[train] computing train-only DatasetStats (zero val leakage)")
    return compute_train_stats(data_dict)                         # fit action quantiles & proprio z-score on train episodes only


def _data_uses_raw_rgb(data_cfg: Any) -> bool:
    """True if ``data_cfg`` (or any source in a mixture) reads raw RGB frames (``use_cache=False``)."""
    d = OmegaConf.to_container(data_cfg, resolve=True) if isinstance(data_cfg, DictConfig) else data_cfg  # plain dict view
    if not isinstance(d, dict):                                   # non-dict configs cannot specify use_cache
        return False
    if d.get("name") == "mixture":                                # inspect every train and val source inside a mixture config
        for entry in d.get("train") or []:                        # check weighted training sources
            src = entry.get("source") if isinstance(entry, dict) else None
            if isinstance(src, dict) and not src.get("use_cache", False):  # any uncached train source requires live VLM vision
                return True
        for src in (d.get("val") or {}).values():                 # check named validation sources
            if isinstance(src, dict) and not src.get("use_cache", False):  # any uncached val source requires live VLM vision
                return True
        return False
    return not bool(d.get("use_cache", False))                    # single-source config: raw RGB iff use_cache is False


def _ensure_vision_encoder_if_uncached(cfg: DictConfig) -> None:
    """Auto-enable vision encoding on ``cfg.model`` when ``cfg.data`` streams raw RGB frames."""
    if not _data_uses_raw_rgb(cfg.data):                          # cached token runs skip loading the VLM vision tower
        return
    with open_dict(cfg):                                          # unlock struct-locked Hydra config for auto-wiring
        if "load_encoder" in cfg.model and not bool(cfg.model.load_encoder):  # Stage-1 WorldModel flag
            cfg.model.load_encoder = True                         # load frozen VLM vision tower for on-the-fly encoding
            log("[train] data.use_cache=False -> enabling model.load_encoder=True for on-the-fly VLM encoding")
        elif "encoder" in cfg.model and cfg.model.encoder is not None and "load_vision" in cfg.model.encoder:  # Stage-2/3 shared encoder
            if not bool(cfg.model.encoder.load_vision):           # vision tower needed alongside text/multimodal tower
                cfg.model.encoder.load_vision = True              # enable vision weights on shared frozen VLM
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
    # Sample up to max_windows train windows deterministically and stream raw projector tokens into Welford stats.
    n = min(len(train_ds), max_windows)                           # number of train windows to encode for channel stats
    if n == 0:                                                    # empty dataset guard (cannot estimate stats)
        return stats
    gen = torch.Generator().manual_seed(derive_seed(seed, "online_vlm_stats"))  # reproducible subset across runs
    indices = torch.randperm(len(train_ds), generator=gen)[:n].tolist()         # random train-only window indices
    acc = RunningChannelStats(int(encoder.visual_dim))            # streaming per-channel mean/variance accumulator (fp64)
    for idx in indices:                                           # encode each sampled window without gradients
        sample = train_ds[idx]                                    # load one canonical window dict
        vis = sample["obs"]["visual"]                             # expected raw RGB tensor (T, n_cam, 3, H, W)
        if vis.ndim != 5:                                         # abort if visual obs is already tokenized (not raw RGB)
            return stats
        flat = vis.flatten(0, 1).to(device, non_blocking=True)    # (T * n_cam, 3, H, W) batch all frames and cameras
        with torch.autocast(**amp):                               # match active precision for vision encoder forward
            tokens = encoder.encode_images(flat)                  # (T * n_cam, P, visual_dim) raw VLM projector scale
        acc.update(tokens.float())                                # accumulate channel statistics in fp32/fp64
    stats.vlm_mean, stats.vlm_std = acc.finalize()                # store per-channel mean/std vectors on DatasetStats
    stats.n_vlm_tokens = acc.count                                # record total token count used to fit the stats
    log(f"[train] estimated train-only VLM token stats online ({acc.count:,} tokens from {n} windows)")
    return stats


def train(cfg: DictConfig, *, model: torch.nn.Module | None = None, stats: DatasetStats | None = None) -> dict[str, float]:
    """Train ``cfg.model`` on ``cfg.data`` and return the last logged train/val metrics.

    Tests can call ``train(cfg, model=..., stats=...)`` directly with injected
    offline fake models/encoders without launching Hydra from the CLI.
    """
    # Parse validated TrainSettings, seed all RNGs, and resolve hardware/precision flags.
    t: TrainSettings = OmegaConf.to_object(                       # validate cfg.train against TrainSettings schema
        OmegaConf.merge(OmegaConf.structured(TrainSettings), OmegaConf.to_container(cfg.train, resolve=True))
    )
    seed_everything(int(cfg.seed))                                # lock Python/NumPy/PyTorch RNGs before model init
    device = pick_device(str(cfg.device))                         # resolve "auto" -> cuda if available else cpu
    perf = resolve_perf(cfg.perf, device)                         # resolve bf16/tf32/compile/fused_optimizer toggles

    if model is None:                                             # auto-enable VLM vision tower when streaming raw RGB
        _ensure_vision_encoder_if_uncached(cfg)

    # Create or reopen the run directory and write the fully resolved config.yaml.
    run_dir = Path(t.resume) if t.resume else output_dir()        # reuse existing dir on resume, else Hydra's output dir
    run_dir.mkdir(parents=True, exist_ok=True)                    # ensure run_dir exists outside Hydra (e.g. unit tests)
    save_config(run_dir, cfg)                                     # persist resolved config for exact model reconstruction

    gpu = f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""  # human-readable GPU label
    log(f"[train] run={run_dir} | model={cfg.model.name} | device={device}{gpu}")      # log run header
    log(f"[train] perf: {format_perf(perf, include_train=True)}")                      # log resolved precision/compile/fused flags

    # Resolve train-only normalization stats (zero val leakage) and freeze a copy into run_dir.
    if stats is None:                                             # skip resolution if tests injected DatasetStats directly
        stats = _resolve_train_stats(cfg, t, run_dir)
    stats.save(run_dir / "stats.json")                            # pin stats alongside checkpoints for downstream stages/eval

    # Build the model plugin, attach normalization stats, move to device, and apply runtime perf hooks.
    if model is None:                                             # skip build_model when tests inject a fake model
        model = build_model(OmegaConf.to_container(cfg.model, resolve=True))  # dynamic keeper.models.<name>.build
    if hasattr(model, "set_stats"):                               # optional contract hook to receive action/proprio/VLM stats
        model.set_stats(stats)
    model = model.to(device)                                      # move trainable + frozen modules to target device
    apply_perf(model, perf)                                       # configure fused AdamW flag and optional torch.compile

    # Build train and named validation window datasets using the model's required temporal window length.
    num_frames, _frameskip = model.train_window()                 # number of chunked frames per training window
    train_ds, val_datasets = build_datasets(                      # dataset-agnostic factory returning (train, {split: val})
        OmegaConf.to_container(cfg.data, resolve=True),           # resolved data config dict
        num_frames=num_frames,                                    # window length requested by model
        stats=stats,                                              # frozen train-only DatasetStats for normalization
    )
    if len(train_ds) == 0:                                        # fail loudly rather than silently training 0 steps
        raise ValueError("training dataset yielded 0 windows (check window_len vs episode lengths)")

    # Uncached Stage-1 training without a cache stats.json: estimate VLM channel scale on train windows only.
    if (
        stats.vlm_mean is None                                    # no precomputed VLM visual token mean/std yet
        and _data_uses_raw_rgb(cfg.data)                          # data streams raw RGB frames instead of cached tokens
        and getattr(model, "encoder", None) is not None           # model exposes a frozen VLM vision encoder
        and hasattr(model, "set_stats")                           # model accepts updated DatasetStats
    ):
        stats = _estimate_online_vlm_stats(train_ds, model.encoder, stats, device, perf.amp, seed=int(cfg.seed))  # fit on train subset
        model.set_stats(stats)                                    # push updated (vlm_mean, vlm_std) into model buffers
        stats.save(run_dir / "stats.json")                        # overwrite run_dir/stats.json so downstream stages match

    # Log parameter counts and dataset sizes so training scale is visible up front.
    n_params = sum(p.numel() for p in model.parameters())         # total parameters including frozen VLM/WM backbones
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)  # active trainable parameter count
    log(f"[train] params: {n_params / 1e6:.2f}M total ({n_train / 1e6:.2f}M trainable) | "
        f"train windows: {len(train_ds):,} | val splits: { {k: len(v) for k, v in val_datasets.items()} }")

    # Build model optimizers and extract LR schedule / gradient clipping settings from model contract.
    optimizers = model.configure_optimizers()                     # one or more optimizers configured by the model
    opt_cfg = model.optimization_settings() if hasattr(model, "optimization_settings") else {}  # optional schedule/clip dict
    grad_clip = opt_cfg.get("grad_clip", None)                    # optional global L2 grad norm cap (None = no clip)
    warmup_steps = int(opt_cfg.get("warmup_steps", 0))            # linear LR warmup duration in optimizer steps
    lr_schedule = str(opt_cfg.get("lr_schedule", "constant"))     # post-warmup schedule ("constant" | "cosine")
    base_lrs = [[float(g["lr"]) for g in opt.param_groups] for opt in optimizers]  # peak LR per optimizer & param group
    trainable_params = [p for p in model.parameters() if p.requires_grad]          # flat list for global grad norm/clipping

    # Restore model/optimizer weights and exact epoch/batch resume cursor when train.resume is set.
    start_epoch = 1                                               # 1-indexed starting epoch
    step = 0                                                      # global optimizer step counter across epochs
    resume_step_in_epoch = 0                                      # leading batches to skip if resuming mid-epoch
    best_val_loss: float | None = None                            # lowest primary val_total_loss seen so far
    if t.resume:                                                  # reload latest resumable checkpoint from run_dir
        ckpt_path = run_dir / "checkpoints" / "last.pt"           # standard resumable checkpoint path
        state: CheckpointState = load_checkpoint(ckpt_path, model, optimizers=optimizers, map_location=device)  # weights + Adam state
        step = state.step                                         # resume global step count for LR schedule continuity
        best_val_loss = state.best_val_loss                       # preserve best.pt threshold across restarts
        if state.epoch_done:                                      # checkpoint was written at clean epoch boundary
            start_epoch = state.epoch + 1                         # begin on the next epoch from batch 0
            resume_step_in_epoch = 0
        else:
            start_epoch = state.epoch                             # re-enter the interrupted epoch
            resume_step_in_epoch = state.step_in_epoch            # skip batches already stepped before interruption
        log(f"[train] resumed from {ckpt_path} (epoch={state.epoch}, step={step}, epoch_done={state.epoch_done})")

    # Compute total planned steps for cosine LR decay and construct deterministic train/val DataLoaders.
    steps_per_epoch = max(len(train_ds) // t.batch_size, 1)       # drop_last full batches per epoch (at least 1)
    planned_total_steps = t.max_steps if t.max_steps is not None else t.epochs * steps_per_epoch  # LR schedule horizon

    sampler = _EpochShuffleSampler(len(train_ds), int(cfg.seed), t.batch_size)  # deterministic resumable epoch shuffler
    pin_mem = device.type == "cuda"                               # page-locked host memory accelerates async H2D copies
    worker_init = _make_worker_init_fn(int(cfg.seed)) if t.num_workers > 0 else None  # deterministic worker RNGs
    train_loader = DataLoader(                                    # main training batch iterator
        train_ds,
        batch_size=t.batch_size,                                  # windows per optimizer step
        sampler=sampler,                                          # deterministic per-epoch permutation + resume skip
        drop_last=(len(train_ds) >= t.batch_size),                # drop tiny trailing batch except on tiny test datasets
        num_workers=t.num_workers,                                # background HDF5/disk loader processes
        pin_memory=pin_mem,                                       # pinned RAM for non_blocking GPU transfers
        worker_init_fn=worker_init,                               # seed each worker deterministically
        persistent_workers=(t.num_workers > 0),                   # keep worker processes & HDF5 handles alive across epochs
    )

    # Build one sequential DataLoader per non-empty validation split on a fixed shuffled subset.
    val_loaders: dict[str, DataLoader] = {}                       # split_name -> deterministic val DataLoader
    for split_name, vds in val_datasets.items():                  # preserve named val splits (e.g. val_in_dist, val_ood)
        if len(vds) == 0:                                         # skip empty validation splits
            continue
        sub = fixed_val_subset(vds, int(cfg.seed), t.val_batches, t.batch_size)  # identical val windows every epoch
        val_loaders[split_name] = DataLoader(                     # sequential loader over fixed subset
            sub,
            batch_size=t.batch_size,                              # same batch size as training
            shuffle=False,                                        # order already deterministically shuffled in Subset
            num_workers=t.num_workers,                            # reuse worker settings
            pin_memory=pin_mem,                                   # pinned host memory on CUDA
            worker_init_fn=worker_init,                           # deterministic worker RNGs
        )

    # Main epoch/step training loop with periodic logging, validation, and atomic checkpointing.
    last_metrics: dict[str, float] = {}                           # latest train & val metrics returned to caller/tests
    t_run_start = time.perf_counter()                             # wall-clock start for total training time
    stop_early = False                                            # set True when train.max_steps cap is reached
    try:
        for epoch in range(start_epoch, t.epochs + 1):            # 1-indexed epoch loop
            if hasattr(train_ds, "set_epoch"):                    # optional hook (e.g. MixtureWindowDataset epoch re-seeding)
                train_ds.set_epoch(epoch)
            skip_batches = resume_step_in_epoch if epoch == start_epoch else 0  # skip completed batches only on resumed epoch
            sampler.set_epoch(epoch, start_batch=skip_batches)    # advance sampler seed and mid-epoch skip offset
            model.train()                                         # enable dropout and train-mode batch/norm behavior

            win = _MetricWindow()                                 # GPU-side scalar accumulator flushed every log_every steps
            t_win = time.perf_counter()                           # window start timestamp for step-rate reporting
            steps_in_win = 0                                      # steps elapsed in current logging window
            step_in_epoch = skip_batches                          # batch cursor within this epoch (saved in mid-epoch ckpts)

            for batch in train_loader:                            # iterate through shuffled training windows
                step += 1                                         # advance 1-indexed global optimizer step
                step_in_epoch += 1                                # advance within-epoch batch counter
                steps_in_win += 1                                 # count step toward current logging window rate

                # Update stateless LR schedule across all optimizers and clear gradients cleanly.
                mult = lr_multiplier(step, planned_total_steps, warmup_steps=warmup_steps, schedule=lr_schedule)  # LR scale factor
                for opt, lrs in zip(optimizers, base_lrs, strict=True):            # apply multiplier to every optimizer
                    for grp, base_lr in zip(opt.param_groups, lrs, strict=True):   # preserve per-group relative LR ratios
                        grp["lr"] = base_lr * mult                # write current step learning rate
                    opt.zero_grad(set_to_none=True)               # set_to_none=True avoids zero-fill kernel overhead

                # Forward loss under resolved autocast (bf16/fp32), backward, and optional gradient clipping.
                with torch.autocast(**perf.amp):                  # bf16 on Ampere+ CUDA (losses stay fp32 inside models)
                    loss, parts = model.loss(to_device(batch, device))  # scalar loss + dict of component/diagnostic scalars
                loss.backward()                                   # populate gradients on trainable parameters

                if grad_clip is not None:                         # clip global L2 grad norm when configured by model
                    grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=float(grad_clip))  # returns pre-clip norm
                else:
                    grad_norm = _total_grad_norm(trainable_params, device)         # read-only global norm for logging

                # Step all optimizers and invoke optional post-step hook (e.g. EMA target update in Stage-3a TD).
                for opt in optimizers:                            # apply parameter updates
                    opt.step()
                if hasattr(model, "on_optimizer_step"):           # optional model hook after weights change
                    model.on_optimizer_step()

                win.update({"total_loss": loss, "grad_norm": grad_norm, **parts})  # stash scalars on GPU without syncing

                # Flush averaged training metrics to metrics.jsonl and console every log_every steps.
                if step % t.log_every == 0:                       # periodic GPU->CPU sync & logging boundary
                    means = win.flush()                           # single transfer for all accumulated window metrics
                    dt = time.perf_counter() - t_win              # elapsed wall-clock seconds for this window
                    lr_now = optimizers[0].param_groups[0]["lr"]  # representative current LR for log display
                    rec = {"split": "train", "epoch": epoch, "step": step, "lr": lr_now, **means}  # JSONL record
                    log_metrics(run_dir, rec)                     # append line to run_dir/metrics.jsonl
                    last_metrics.update(means)                    # track latest train means for return value
                    log(f"[train] ep {epoch}/{t.epochs} | step {step} | loss {means['total_loss']:.4f} | "
                        f"grad {means['grad_norm']:.2f} | lr {lr_now:.2e} | {fmt_rate(dt / max(steps_in_win, 1), 'it')}")
                    t_win = time.perf_counter()                   # reset window timer
                    steps_in_win = 0                              # reset window step counter

                # Optional mid-epoch step checkpoint (updates last.pt + writes weights-only step_N.pt).
                if t.keep_every_steps > 0 and step % t.keep_every_steps == 0:
                    save_checkpoint(
                        run_dir, model, optimizers, epoch=epoch, step=step,
                        step_in_epoch=step_in_epoch, epoch_done=False, keep_step=True,
                        best_val_loss=best_val_loss,
                    )

                if t.max_steps is not None and step >= t.max_steps:  # honor explicit step budget cap
                    stop_early = True                             # signal outer loop to run final val, save, and exit
                    break

            if win:                                               # flush any trailing steps at epoch end
                means = win.flush()                               # mean of remaining partial window
                lr_now = optimizers[0].param_groups[0]["lr"]      # current learning rate
                log_metrics(run_dir, {"split": "train", "epoch": epoch, "step": step, "lr": lr_now, **means})  # append JSONL
                last_metrics.update(means)                        # update return summary dict

            # Validation pass across all named val splits; track best.pt on the primary (first) val split.
            run_val = bool(val_loaders) and (                     # validate on schedule, final epoch, or early stop
                stop_early
                or (t.val_every_epochs > 0 and (epoch % t.val_every_epochs == 0 or epoch == t.epochs))
            )
            if run_val:                                           # run forward-only evaluation across every val split
                primary_val_loss: float | None = None             # first val split's total_loss drives checkpoints/best.pt
                for split_name, vloader in val_loaders.items():   # evaluate each named validation split independently
                    vmetrics = evaluate_loader(                   # deterministic eval under isolated RNG fork
                        model, vloader, device, perf.amp, t.val_batches,
                        seed=derive_seed(int(cfg.seed), "val_eval", split_name),  # split-specific eval seed
                    )
                    prefixed = {f"val_{split_name}_{k}": v for k, v in vmetrics.items()}  # flat keys for last_metrics
                    log_metrics(run_dir, {"split": f"val/{split_name}", "epoch": epoch, "step": step, **vmetrics})  # append JSONL
                    last_metrics.update(prefixed)                 # merge prefixed val metrics into return dict
                    log(f"[val]   ep {epoch} | {split_name} | total_loss {vmetrics['total_loss']:.4f}")  # print val summary
                    if primary_val_loss is None:                  # treat the first val split as primary for best.pt selection
                        primary_val_loss = vmetrics["total_loss"]
                        last_metrics["val_total_loss"] = primary_val_loss  # canonical top-level key for callers/tests
                if primary_val_loss is not None and (best_val_loss is None or primary_val_loss < best_val_loss):  # new best!
                    best_val_loss = primary_val_loss              # update best threshold
                    save_best_checkpoint(run_dir, model, epoch=epoch, step=step, val_loss=primary_val_loss)  # atomic best.pt
                    log(f"[ckpt]  new best val_total_loss={best_val_loss:.4f} -> checkpoints/best.pt")

            # Atomically save resumable last.pt (plus optional periodic weights-only epoch_N.pt).
            keep_epoch = (t.save_every_epochs > 0 and epoch % t.save_every_epochs == 0)  # periodic epoch snapshot flag
            save_checkpoint(
                run_dir, model, optimizers, epoch=epoch, step=step,
                keep_epoch=keep_epoch, step_in_epoch=(step_in_epoch if stop_early else 0),
                epoch_done=not stop_early, best_val_loss=best_val_loss,
            )
            if stop_early:                                        # exit epoch loop after final val and checkpoint
                break

        log(f"[train] finished {step} steps in {fmt_time(time.perf_counter() - t_run_start)} -> {run_dir}")  # final banner
        return last_metrics
    finally:
        # Always close dataset HDF5 file handles even if training raises or is interrupted.
        if hasattr(train_ds, "close"):                            # release training dataset file handles
            train_ds.close()
        for vds in val_datasets.values():                         # release all validation dataset file handles
            if hasattr(vds, "close"):
                vds.close()


@hydra.main(version_base=None, config_path="../configs", config_name="train")
def main(cfg: DictConfig) -> None:
    """``python -m keeper.train``: Hydra composes ``configs/train.yaml`` and runs ``train(cfg)``."""
    train(cfg)                                                    # delegate CLI entry point to the library function


if __name__ == "__main__":  # run as `uv run python -m keeper.train`
    main()
