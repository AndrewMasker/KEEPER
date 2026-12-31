"""Single source of truth for LIBERO normalization stats and boundary unit conversions.

See docs/keeper_training.md (Section 2) and AGENTS.md ("Units at boundaries")::

    Quantity          Env / Dataset units                     Model units
    ----------------  --------------------------------------  ---------------------------------------------------
    Actions           7-D OSC_POSE commands in [-1, 1]        quantile q01/q99 -> [-1, 1], clipped [-1.5, 1.5]
                                                              (binary gripper -1/+1 maps to -1/+1 automatically)
    Proprioception    meters, axis-angle rad, gripper width,  per-dimension z-score (stored per named field so
                      7-DoF joint rad (15-D default)          models can select any subset of proprio_keys)
    SmolVLM tokens    raw frozen SmolVLM-256M projector       dataset-standardized (x - mu_vlm) / sigma_vlm for
                      outputs (..., 64, 576), std ~5.5        D_vis MSE loss; MUST un-standardize back to raw
                                                              projector scale before feeding into frozen SmolVLM

All stats serialize to portable UTF-8 JSON (zero pickle, zero host-specific
absolute paths) so an external SSD cache works identically across Linux, macOS,
and Windows.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from typing import TypeVar

import h5py
import numpy as np
import torch

from keeper.data.config import DEFAULT_PROPRIO_KEYS
from keeper.data.libero import TaskFileInfo, extract_proprio_parts, list_demo_keys

ArrayT = TypeVar("ArrayT", np.ndarray, torch.Tensor)
STAT_EPS = 1e-6                                                   # numerical floor preventing division by zero


class RunningChannelStats:
    """Numerically stable float64 parallel accumulator (Chan's algorithm) for per-channel mean & std.

    Lets offline SmolVLM caching stream millions of ``(N, D)`` visual tokens
    without holding them in memory.
    """

    def __init__(self, dim: int):
        """Initialize empty channel statistics for vectors of width ``dim``."""
        if dim < 1:
            raise ValueError(f"dim must be >= 1; got {dim}")
        self.dim = dim
        self.count: int = 0
        self.mean = np.zeros((dim,), dtype=np.float64)
        self.m2 = np.zeros((dim,), dtype=np.float64)              # sum of squared deviations

    def update(self, values: np.ndarray | torch.Tensor) -> None:
        """Fold a batch of vectors ``(..., dim)`` into the running float64 mean and M2."""
        arr = values.detach().cpu().numpy() if torch.is_tensor(values) else np.asarray(values)
        if arr.shape[-1] != self.dim:
            raise ValueError(f"expected trailing dim {self.dim}, got {arr.shape[-1]}")
        flat = arr.reshape(-1, self.dim).astype(np.float64, copy=False)
        n_b = flat.shape[0]
        if n_b == 0:
            return
        mean_b = flat.mean(axis=0)
        m2_b = np.sum((flat - mean_b) ** 2, axis=0)
        if self.count == 0:
            self.count = n_b
            self.mean = mean_b
            self.m2 = m2_b
            return
        n_a = self.count
        n_tot = n_a + n_b
        delta = mean_b - self.mean
        self.mean = self.mean + delta * (n_b / n_tot)
        self.m2 = self.m2 + m2_b + (delta ** 2) * (n_a * n_b / n_tot)
        self.count = n_tot

    def finalize(self, eps: float = STAT_EPS) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(mean, std)`` as float32 arrays of shape ``(dim,)`` with ``std >= eps``."""
        if self.count == 0:
            raise ValueError("cannot finalize RunningChannelStats with 0 samples")
        var = np.maximum(self.m2 / self.count, 0.0)
        std = np.maximum(np.sqrt(var), eps)
        return self.mean.astype(np.float32), std.astype(np.float32)


def _match(stat: np.ndarray, like: ArrayT) -> ArrayT:
    """Convert a float32 1D stat array to match ``like``'s type, device, and float32 dtype."""
    if torch.is_tensor(like):
        return torch.as_tensor(stat, dtype=torch.float32, device=like.device)  # type: ignore[return-value]
    return stat.astype(np.float32, copy=False)  # type: ignore[return-value]


@dataclass
class LiberoStats:
    """Dataset-level normalization statistics for LIBERO actions, proprioception, and SmolVLM tokens."""

    action_q01: np.ndarray                                        # (action_dim,) float32 1st percentile
    action_q99: np.ndarray                                        # (action_dim,) float32 99th percentile
    proprio_mean: dict[str, np.ndarray]                           # field name -> (d_field,) float32
    proprio_std: dict[str, np.ndarray]                            # field name -> (d_field,) float32 (>= STAT_EPS)
    action_clip: float = 1.5                                      # post-quantile clip bound (docs/keeper_training.md)
    vlm_mean: np.ndarray | None = None                            # (d_vlm,) float32 per-channel mean of raw SmolVLM tokens
    vlm_std: np.ndarray | None = None                             # (d_vlm,) float32 per-channel std (>= STAT_EPS)
    n_action_frames: int = 0                                      # audit metadata: frames used for action/proprio stats
    n_vlm_tokens: int = 0                                         # audit metadata: tokens used for VLM stats

    # ------------------------------------------------------------ actions

    def _action_span(self) -> np.ndarray:
        """``q99 - q01``, floored to ``1.0`` on constant dimensions so normalization stays finite."""
        span = self.action_q99 - self.action_q01
        return np.where(np.abs(span) > STAT_EPS, span, 1.0).astype(np.float32)

    def normalize_actions(self, actions: ArrayT) -> ArrayT:
        """Env ``OSC_POSE`` actions -> quantile-normalized ``[-1, 1]``, clipped to ``[-action_clip, action_clip]``.

        Binary gripper commands in ``{-1, +1}`` have ``q01 = -1, q99 = +1``, so
        ``2 * (a - (-1)) / 2 - 1 = a`` maps ``-1 -> -1`` and ``+1 -> +1`` exactly.
        """
        if actions.shape[-1] != self.action_q01.shape[0]:
            raise ValueError(f"expected action dim {self.action_q01.shape[0]}, got {actions.shape[-1]}")
        q01 = _match(self.action_q01, actions)
        span = _match(self._action_span(), actions)
        x = actions.float() if torch.is_tensor(actions) else np.asarray(actions, dtype=np.float32)
        normed = 2.0 * (x - q01) / span - 1.0
        if torch.is_tensor(actions):
            return normed.clamp(-self.action_clip, self.action_clip)  # type: ignore[return-value]
        return np.clip(normed, -self.action_clip, self.action_clip).astype(np.float32)  # type: ignore[return-value]

    def denormalize_actions(self, actions_norm: ArrayT) -> ArrayT:
        """Quantile-normalized model actions -> raw env ``OSC_POSE`` scale."""
        if actions_norm.shape[-1] != self.action_q01.shape[0]:
            raise ValueError(f"expected action dim {self.action_q01.shape[0]}, got {actions_norm.shape[-1]}")
        q01 = _match(self.action_q01, actions_norm)
        span = _match(self._action_span(), actions_norm)
        x = actions_norm.float() if torch.is_tensor(actions_norm) else np.asarray(actions_norm, dtype=np.float32)
        return 0.5 * (x + 1.0) * span + q01  # type: ignore[return-value]

    # ----------------------------------------------------- proprioception

    def proprio_stats_for(self, proprio_keys: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """Concatenate ``(mean, std)`` for ``proprio_keys`` in exact order, failing loudly if any key is missing."""
        if not proprio_keys:
            raise ValueError("proprio_keys must be non-empty")
        means, stds = [], []
        for k in proprio_keys:
            if k not in self.proprio_mean or k not in self.proprio_std:
                raise KeyError(f"proprio key {k!r} missing from LiberoStats; available: {sorted(self.proprio_mean)}")
            means.append(self.proprio_mean[k])
            stds.append(np.maximum(self.proprio_std[k], STAT_EPS))
        return np.concatenate(means, axis=0).astype(np.float32), np.concatenate(stds, axis=0).astype(np.float32)

    def normalize_proprio(self, proprio: ArrayT, proprio_keys: Sequence[str]) -> ArrayT:
        """Raw concatenated proprioception ``(..., d_prop)`` -> per-dimension z-scored vector."""
        mean_np, std_np = self.proprio_stats_for(proprio_keys)
        if proprio.shape[-1] != mean_np.shape[0]:
            raise ValueError(f"expected proprio dim {mean_np.shape[0]} for keys {list(proprio_keys)}, got {proprio.shape[-1]}")
        mean, std = _match(mean_np, proprio), _match(std_np, proprio)
        x = proprio.float() if torch.is_tensor(proprio) else np.asarray(proprio, dtype=np.float32)
        return (x - mean) / std  # type: ignore[return-value]

    def denormalize_proprio(self, proprio_norm: ArrayT, proprio_keys: Sequence[str]) -> ArrayT:
        """Z-scored model proprioception ``(..., d_prop)`` -> raw physical units."""
        mean_np, std_np = self.proprio_stats_for(proprio_keys)
        if proprio_norm.shape[-1] != mean_np.shape[0]:
            raise ValueError(f"expected proprio dim {mean_np.shape[0]} for keys {list(proprio_keys)}, got {proprio_norm.shape[-1]}")
        mean, std = _match(mean_np, proprio_norm), _match(std_np, proprio_norm)
        x = proprio_norm.float() if torch.is_tensor(proprio_norm) else np.asarray(proprio_norm, dtype=np.float32)
        return x * std + mean  # type: ignore[return-value]

    # ---------------------------------------------- SmolVLM visual tokens

    def _require_vlm_stats(self, dim: int) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(vlm_mean, vlm_std)`` after checking they exist and match ``dim``."""
        if self.vlm_mean is None or self.vlm_std is None:
            raise RuntimeError("LiberoStats has no vlm_mean/vlm_std; run `python -m keeper.data.cache` first")
        if self.vlm_mean.shape[0] != dim:
            raise ValueError(f"expected VLM token dim {self.vlm_mean.shape[0]}, got {dim}")
        return self.vlm_mean, np.maximum(self.vlm_std, STAT_EPS)

    def normalize_vlm_tokens(self, tokens: ArrayT) -> ArrayT:
        """Raw frozen SmolVLM projector tokens ``(..., d_vlm)`` -> standardized targets for ``D_vis`` MSE loss."""
        mean_np, std_np = self._require_vlm_stats(tokens.shape[-1])
        mean, std = _match(mean_np, tokens), _match(std_np, tokens)
        x = tokens.float() if torch.is_tensor(tokens) else np.asarray(tokens, dtype=np.float32)
        return (x - mean) / std  # type: ignore[return-value]

    def unnormalize_vlm_tokens(self, tokens_std: ArrayT) -> ArrayT:
        """Standardized ``D_vis(K)`` output -> SmolVLM's raw projector scale before feeding into frozen SmolVLM."""
        mean_np, std_np = self._require_vlm_stats(tokens_std.shape[-1])
        mean, std = _match(mean_np, tokens_std), _match(std_np, tokens_std)
        x = tokens_std.float() if torch.is_tensor(tokens_std) else np.asarray(tokens_std, dtype=np.float32)
        return x * std + mean  # type: ignore[return-value]

    # ------------------------------------------------------ serialization

    def to_dict(self) -> dict:
        """Convert to a plain JSON-serializable dict (no host paths, no pickle)."""
        return {
            "action_q01": self.action_q01.astype(np.float32).tolist(),
            "action_q99": self.action_q99.astype(np.float32).tolist(),
            "action_clip": float(self.action_clip),
            "proprio_mean": {k: v.astype(np.float32).tolist() for k, v in sorted(self.proprio_mean.items())},
            "proprio_std": {k: v.astype(np.float32).tolist() for k, v in sorted(self.proprio_std.items())},
            "vlm_mean": None if self.vlm_mean is None else self.vlm_mean.astype(np.float32).tolist(),
            "vlm_std": None if self.vlm_std is None else self.vlm_std.astype(np.float32).tolist(),
            "n_action_frames": int(self.n_action_frames),
            "n_vlm_tokens": int(self.n_vlm_tokens),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "LiberoStats":
        """Reconstruct ``LiberoStats`` from a JSON dict."""
        return cls(
            action_q01=np.asarray(data["action_q01"], dtype=np.float32),
            action_q99=np.asarray(data["action_q99"], dtype=np.float32),
            action_clip=float(data.get("action_clip", 1.5)),
            proprio_mean={k: np.asarray(v, dtype=np.float32) for k, v in data["proprio_mean"].items()},
            proprio_std={k: np.asarray(v, dtype=np.float32) for k, v in data["proprio_std"].items()},
            vlm_mean=None if data.get("vlm_mean") is None else np.asarray(data["vlm_mean"], dtype=np.float32),
            vlm_std=None if data.get("vlm_std") is None else np.asarray(data["vlm_std"], dtype=np.float32),
            n_action_frames=int(data.get("n_action_frames", 0)),
            n_vlm_tokens=int(data.get("n_vlm_tokens", 0)),
        )

    def save(self, path: str | Path) -> Path:
        """Atomically write portable UTF-8 JSON to ``path`` (safe on external SSDs)."""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        tmp.replace(dest)
        return dest

    @classmethod
    def load(cls, path: str | Path) -> "LiberoStats":
        """Load ``LiberoStats`` from UTF-8 JSON."""
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def compute_action_proprio_stats(
    task_files: Sequence[TaskFileInfo],
    *,
    proprio_keys: Sequence[str] = DEFAULT_PROPRIO_KEYS,
    max_demos_per_task: int | None = None,
    action_clip: float = 1.5,
) -> LiberoStats:
    """Compute exact action ``q01``/``q99`` quantiles and per-field proprio mean/std across ``task_files``.

    Always computes stats for every field in ``proprio_keys`` (all 4 standard
    LIBERO fields by default) so downstream models can freely choose any subset
    of proprioception keys without recomputing stats.
    """
    if not task_files:
        raise ValueError("task_files must be non-empty")

    all_actions: list[np.ndarray] = []
    proprio_acc: dict[str, RunningChannelStats] = {}
    n_frames = 0

    for info in task_files:
        with h5py.File(info.path, "r") as f:
            demos = list_demo_keys(f)
            if max_demos_per_task is not None:
                demos = demos[:max_demos_per_task]
            for dk in demos:
                grp = f["data"][dk]
                act = np.asarray(grp["actions"][()], dtype=np.float32)    # (T, 7)
                all_actions.append(act)
                n_frames += act.shape[0]
                parts = extract_proprio_parts(grp["obs"], proprio_keys)
                for k, arr in parts.items():
                    if k not in proprio_acc:
                        proprio_acc[k] = RunningChannelStats(arr.shape[-1])
                    proprio_acc[k].update(arr)

    stacked = np.concatenate(all_actions, axis=0)                         # (N_frames, 7)
    q01 = np.quantile(stacked, 0.01, axis=0).astype(np.float32)
    q99 = np.quantile(stacked, 0.99, axis=0).astype(np.float32)

    proprio_mean: dict[str, np.ndarray] = {}
    proprio_std: dict[str, np.ndarray] = {}
    for k in proprio_keys:
        mean, std = proprio_acc[k].finalize()
        proprio_mean[k] = mean
        proprio_std[k] = std

    return LiberoStats(
        action_q01=q01,
        action_q99=q99,
        proprio_mean=proprio_mean,
        proprio_std=proprio_std,
        action_clip=action_clip,
        n_action_frames=n_frames,
    )
