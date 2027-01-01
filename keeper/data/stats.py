"""Single source of truth for dataset-agnostic normalization stats and boundary unit conversions.

See docs/keeper_training.md (Section 2) and AGENTS.md ("Units at boundaries")::

    Quantity          Env / Dataset units                     Model units
    ----------------  --------------------------------------  ---------------------------------------------------
    Actions           raw per-step env commands               quantile q01/q99 -> [-1, 1], clipped [-1.5, 1.5]
                                                              (binary gripper -1/+1 maps to -1/+1 automatically)
    Proprioception    raw physical units per named field      per-dimension z-score (stored per named field so
                                                              models can select any subset of proprio_keys)
    SmolVLM tokens    raw frozen SmolVLM-256M projector       dataset-standardized (x - mu_vlm) / sigma_vlm for
                      outputs (..., 64, 576), std ~5.5        D_vis MSE loss; MUST un-standardize back to raw
                                                              projector scale before feeding into frozen SmolVLM

All stats serialize to portable UTF-8 JSON (zero pickle, zero host-specific
absolute paths) so an external SSD cache works identically across Linux, macOS,
and Windows. Stats are always fit strictly on training splits—never on held-out
validation suites or episodes.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import TypeVar

import h5py
import numpy as np
import torch

from keeper.data.base import EpisodeMeta, EpisodeSource, cache_file_for_episode

ArrayT = TypeVar("ArrayT", np.ndarray, torch.Tensor)              # preserves NumPy vs. PyTorch container type across unit helpers
STAT_EPS = 1e-6                                                   # numerical floor preventing division by zero


class RunningChannelStats:
    """Numerically stable float64 parallel accumulator (Chan's algorithm) for per-channel mean & std.

    Lets offline SmolVLM caching stream millions of ``(N, D)`` visual tokens
    without holding them in memory.
    """

    def __init__(self, dim: int):
        """Initialize empty channel statistics for vectors of width ``dim``."""
        if dim < 1:                                               # guard non-positive channel width
            raise ValueError(f"dim must be >= 1; got {dim}")
        self.dim = dim                                            # channel dimension D
        self.count: int = 0                                       # total vector samples N folded in so far
        self.mean = np.zeros((dim,), dtype=np.float64)            # (D,) float64 running mean (float64 prevents drift over millions of tokens)
        self.m2 = np.zeros((dim,), dtype=np.float64)              # (D,) float64 sum of squared deviations from the running mean

    def update(self, values: np.ndarray | torch.Tensor) -> None:
        """Fold a batch of vectors ``(..., dim)`` into the running float64 mean and M2."""
        # Normalize input to a 2D float64 (N_b, D) view on CPU before accumulating.
        arr = values.detach().cpu().numpy() if torch.is_tensor(values) else np.asarray(values)  # detach/move tensor to CPU ndarray
        if arr.shape[-1] != self.dim:                             # verify trailing channel width matches accumulator
            raise ValueError(f"expected trailing dim {self.dim}, got {arr.shape[-1]}")
        flat = arr.reshape(-1, self.dim).astype(np.float64, copy=False)  # (N_b, D) float64: collapse leading batch/time/patch axes
        n_b = flat.shape[0]                                       # number of samples in this incoming batch
        if n_b == 0:                                              # skip empty batches without dividing by zero
            return

        # Compute batch mean and centered sum of squares, then merge via Chan's parallel formula.
        mean_b = flat.mean(axis=0)                                # (D,) float64 batch mean
        m2_b = np.sum((flat - mean_b) ** 2, axis=0)               # (D,) float64 centered sum of squared deviations for this batch
        if self.count == 0:                                       # first non-empty batch initializes the running state directly
            self.count = n_b
            self.mean = mean_b
            self.m2 = m2_b
            return
        n_a = self.count                                          # existing sample count before merge
        n_tot = n_a + n_b                                         # combined sample count after merge
        delta = mean_b - self.mean                                # (D,) float64 shift between incoming and running means
        self.mean = self.mean + delta * (n_b / n_tot)             # exact weighted mean update
        self.m2 = self.m2 + m2_b + (delta ** 2) * (n_a * n_b / n_tot)  # Chan's parallel M2 merge (avoids catastrophic cancellation)
        self.count = n_tot                                        # commit updated sample count

    def finalize(self, eps: float = STAT_EPS) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(mean, std)`` as float32 arrays of shape ``(dim,)`` with ``std >= eps``."""
        if self.count == 0:                                       # cannot compute variance with zero observations
            raise ValueError("cannot finalize RunningChannelStats with 0 samples")
        var = np.maximum(self.m2 / self.count, 0.0)               # (D,) float64 population variance, clamped >= 0 against tiny rounding noise
        std = np.maximum(np.sqrt(var), eps)                       # (D,) float64 std floored at eps for constant channels
        return self.mean.astype(np.float32), std.astype(np.float32)  # downcast to float32 for model/JSON boundary use


def _match(stat: np.ndarray, like: ArrayT) -> ArrayT:
    """Convert a float32 1D stat array to match ``like``'s type, device, and float32 dtype."""
    if torch.is_tensor(like):                                     # move stat onto the same device as the PyTorch input tensor
        return torch.as_tensor(stat, dtype=torch.float32, device=like.device)  # type: ignore[return-value]  # float32 tensor on like.device
    return stat.astype(np.float32, copy=False)                    # type: ignore[return-value]  # zero-copy float32 ndarray when already fp32


@dataclass
class DatasetStats:
    """Dataset-level normalization statistics for actions, proprioception, and SmolVLM tokens."""

    action_q01: np.ndarray                                        # (action_dim,) float32 1st percentile
    action_q99: np.ndarray                                        # (action_dim,) float32 99th percentile
    proprio_mean: dict[str, np.ndarray]                           # field name -> (d_field,) float32
    proprio_std: dict[str, np.ndarray]                            # field name -> (d_field,) float32 (>= STAT_EPS)
    action_clip: float = 1.5                                      # post-quantile clip bound (docs/keeper_training.md)
    vlm_mean: np.ndarray | None = None                            # (d_vlm,) float32 per-channel mean of raw SmolVLM tokens
    vlm_std: np.ndarray | None = None                             # (d_vlm,) float32 per-channel std (>= STAT_EPS)
    n_action_frames: int = 0                                      # audit metadata: frames used for action/proprio stats
    n_vlm_tokens: int = 0                                         # audit metadata: tokens used for VLM stats
    subsets: list[str] = field(default_factory=list)              # audit metadata: sorted "<source>/<subset>" splits fit on

    # ------------------------------------------------------------ actions

    def _action_span(self) -> np.ndarray:
        """``q99 - q01``, floored to ``1.0`` on constant dimensions so normalization stays finite."""
        span = self.action_q99 - self.action_q01                  # (action_dim,) interquartile range between q01 and q99
        return np.where(np.abs(span) > STAT_EPS, span, 1.0).astype(np.float32)  # avoid 0/0 on dead/constant action channels

    def normalize_actions(self, actions: ArrayT) -> ArrayT:
        """Env actions -> quantile-normalized ``[-1, 1]``, clipped to ``[-action_clip, action_clip]``.

        Binary gripper commands in ``{-1, +1}`` have ``q01 = -1, q99 = +1``, so
        ``2 * (a - (-1)) / 2 - 1 = a`` maps ``-1 -> -1`` and ``+1 -> +1`` exactly.
        """
        if actions.shape[-1] != self.action_q01.shape[0]:         # verify trailing action width matches stats
            raise ValueError(f"expected action dim {self.action_q01.shape[0]}, got {actions.shape[-1]}")
        # Affine map raw env actions [q01, q99] -> [-1, 1] in float32, then clip extreme outliers.
        q01 = _match(self.action_q01, actions)                    # (action_dim,) float32 lower quantile on caller's device/type
        span = _match(self._action_span(), actions)               # (action_dim,) float32 safe (q99 - q01) range
        x = actions.float() if torch.is_tensor(actions) else np.asarray(actions, dtype=np.float32)  # (..., action_dim) float32 raw actions
        normed = 2.0 * (x - q01) / span - 1.0                     # (..., action_dim) float32 mapped so q01 -> -1 and q99 -> +1
        if torch.is_tensor(actions):                              # preserve PyTorch tensor return type
            return normed.clamp(-self.action_clip, self.action_clip)  # type: ignore[return-value]  # bound outliers to [-action_clip, +action_clip]
        return np.clip(normed, -self.action_clip, self.action_clip).astype(np.float32)  # type: ignore[return-value]  # bounded float32 ndarray

    def denormalize_actions(self, actions_norm: ArrayT) -> ArrayT:
        """Quantile-normalized model actions -> raw env action scale."""
        if actions_norm.shape[-1] != self.action_q01.shape[0]:    # verify trailing action width matches stats
            raise ValueError(f"expected action dim {self.action_q01.shape[0]}, got {actions_norm.shape[-1]}")
        # Invert the affine quantile map: [-1, 1] -> [q01, q99] in raw env action units.
        q01 = _match(self.action_q01, actions_norm)               # (action_dim,) float32 lower quantile on caller's device/type
        span = _match(self._action_span(), actions_norm)          # (action_dim,) float32 safe (q99 - q01) range
        x = actions_norm.float() if torch.is_tensor(actions_norm) else np.asarray(actions_norm, dtype=np.float32)  # (..., action_dim) float32 model actions
        return 0.5 * (x + 1.0) * span + q01                       # type: ignore[return-value]  # (..., action_dim) float32 raw env actions

    # ----------------------------------------------------- proprioception

    def proprio_stats_for(self, proprio_keys: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """Concatenate ``(mean, std)`` for ``proprio_keys`` in exact order, failing loudly if any key is missing."""
        if not proprio_keys:                                      # guard empty field list before concatenation
            raise ValueError("proprio_keys must be non-empty")
        means, stds = [], []                                      # per-field 1D arrays collected in caller's exact key order
        for k in proprio_keys:
            if k not in self.proprio_mean or k not in self.proprio_std:  # fail loudly rather than silently skipping unknown fields
                raise KeyError(f"proprio key {k!r} missing from DatasetStats; available: {sorted(self.proprio_mean)}")
            means.append(self.proprio_mean[k])                    # (d_k,) float32 field mean
            stds.append(np.maximum(self.proprio_std[k], STAT_EPS))  # (d_k,) float32 field std floored against division by zero
        return np.concatenate(means, axis=0).astype(np.float32), np.concatenate(stds, axis=0).astype(np.float32)  # ((d_prop,), (d_prop,)) float32

    def normalize_proprio(self, proprio: ArrayT, proprio_keys: Sequence[str]) -> ArrayT:
        """Raw concatenated proprioception ``(..., d_prop)`` -> per-dimension z-scored vector."""
        mean_np, std_np = self.proprio_stats_for(proprio_keys)    # ((d_prop,), (d_prop,)) float32 stats for requested key subset
        if proprio.shape[-1] != mean_np.shape[0]:                 # ensure concatenated width matches requested proprio_keys
            raise ValueError(f"expected proprio dim {mean_np.shape[0]} for keys {list(proprio_keys)}, got {proprio.shape[-1]}")
        mean, std = _match(mean_np, proprio), _match(std_np, proprio)  # align stats to input type/device
        x = proprio.float() if torch.is_tensor(proprio) else np.asarray(proprio, dtype=np.float32)  # (..., d_prop) float32 raw physical units
        return (x - mean) / std                                   # type: ignore[return-value]  # (..., d_prop) float32 zero-mean unit-std

    def denormalize_proprio(self, proprio_norm: ArrayT, proprio_keys: Sequence[str]) -> ArrayT:
        """Z-scored model proprioception ``(..., d_prop)`` -> raw physical units."""
        mean_np, std_np = self.proprio_stats_for(proprio_keys)    # ((d_prop,), (d_prop,)) float32 stats for requested key subset
        if proprio_norm.shape[-1] != mean_np.shape[0]:            # ensure concatenated width matches requested proprio_keys
            raise ValueError(f"expected proprio dim {mean_np.shape[0]} for keys {list(proprio_keys)}, got {proprio_norm.shape[-1]}")
        mean, std = _match(mean_np, proprio_norm), _match(std_np, proprio_norm)  # align stats to input type/device
        x = proprio_norm.float() if torch.is_tensor(proprio_norm) else np.asarray(proprio_norm, dtype=np.float32)  # (..., d_prop) float32 z-scored units
        return x * std + mean                                     # type: ignore[return-value]  # (..., d_prop) float32 raw physical units

    # ---------------------------------------------- SmolVLM visual tokens

    def _require_vlm_stats(self, dim: int) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(vlm_mean, vlm_std)`` after checking they exist and match ``dim``."""
        if self.vlm_mean is None or self.vlm_std is None:         # stats were computed without a visual token cache
            raise RuntimeError("DatasetStats has no vlm_mean/vlm_std; run `python -m keeper.data.cache` first")
        if self.vlm_mean.shape[0] != dim:                         # visual width mismatch (e.g. wrong encoder plugin)
            raise ValueError(f"expected VLM token dim {self.vlm_mean.shape[0]}, got {dim}")
        return self.vlm_mean, np.maximum(self.vlm_std, STAT_EPS)  # ((d_vlm,), (d_vlm,)) float32 with floored std

    def normalize_vlm_tokens(self, tokens: ArrayT) -> ArrayT:
        """Raw frozen SmolVLM projector tokens ``(..., d_vlm)`` -> standardized targets for ``D_vis`` MSE loss."""
        mean_np, std_np = self._require_vlm_stats(tokens.shape[-1])  # validate VLM stats and trailing d_vlm width
        mean, std = _match(mean_np, tokens), _match(std_np, tokens)  # align stats to input type/device
        x = tokens.float() if torch.is_tensor(tokens) else np.asarray(tokens, dtype=np.float32)  # (..., d_vlm) float32 raw projector scale
        return (x - mean) / std                                   # type: ignore[return-value]  # (..., d_vlm) float32 unit-variance targets for D_vis

    def unnormalize_vlm_tokens(self, tokens_std: ArrayT) -> ArrayT:
        """Standardized ``D_vis(K)`` output -> SmolVLM's raw projector scale before feeding into frozen SmolVLM."""
        mean_np, std_np = self._require_vlm_stats(tokens_std.shape[-1])  # validate VLM stats and trailing d_vlm width
        mean, std = _match(mean_np, tokens_std), _match(std_np, tokens_std)  # align stats to input type/device
        x = tokens_std.float() if torch.is_tensor(tokens_std) else np.asarray(tokens_std, dtype=np.float32)  # (..., d_vlm) float32 standardized D_vis output
        return x * std + mean                                     # type: ignore[return-value]  # (..., d_vlm) float32 raw VLM projector scale

    # ------------------------------------------------------ serialization

    def to_dict(self) -> dict:
        """Convert to a plain JSON-serializable dict (no host paths, no pickle)."""
        # Convert NumPy arrays to plain Python lists and sort proprio keys for deterministic JSON output.
        return {
            "action_q01": self.action_q01.astype(np.float32).tolist(),  # [action_dim] lower action quantile
            "action_q99": self.action_q99.astype(np.float32).tolist(),  # [action_dim] upper action quantile
            "action_clip": float(self.action_clip),                     # scalar post-quantile clip bound
            "proprio_mean": {k: v.astype(np.float32).tolist() for k, v in sorted(self.proprio_mean.items())},  # field -> [d_k] mean
            "proprio_std": {k: v.astype(np.float32).tolist() for k, v in sorted(self.proprio_std.items())},    # field -> [d_k] std
            "vlm_mean": None if self.vlm_mean is None else self.vlm_mean.astype(np.float32).tolist(),          # [d_vlm] or null
            "vlm_std": None if self.vlm_std is None else self.vlm_std.astype(np.float32).tolist(),             # [d_vlm] or null
            "n_action_frames": int(self.n_action_frames),               # audit count of action/proprio frames
            "n_vlm_tokens": int(self.n_vlm_tokens),                     # audit count of VLM tokens
            "subsets": list(self.subsets),                              # sorted "<source>/<subset>" labels fit on
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DatasetStats":
        """Reconstruct ``DatasetStats`` from a JSON dict."""
        return cls(
            action_q01=np.asarray(data["action_q01"], dtype=np.float32),                                           # (action_dim,) float32
            action_q99=np.asarray(data["action_q99"], dtype=np.float32),                                           # (action_dim,) float32
            action_clip=float(data.get("action_clip", 1.5)),                                                       # fallback for legacy JSONs without action_clip
            proprio_mean={k: np.asarray(v, dtype=np.float32) for k, v in data["proprio_mean"].items()},            # field -> (d_k,) float32
            proprio_std={k: np.asarray(v, dtype=np.float32) for k, v in data["proprio_std"].items()},              # field -> (d_k,) float32
            vlm_mean=None if data.get("vlm_mean") is None else np.asarray(data["vlm_mean"], dtype=np.float32),     # (d_vlm,) float32 or None
            vlm_std=None if data.get("vlm_std") is None else np.asarray(data["vlm_std"], dtype=np.float32),        # (d_vlm,) float32 or None
            n_action_frames=int(data.get("n_action_frames", 0)),                                                   # audit count (0 if omitted)
            n_vlm_tokens=int(data.get("n_vlm_tokens", 0)),                                                         # audit count (0 if omitted)
            subsets=list(data.get("subsets", [])),                                                                 # audit split list
        )

    def save(self, path: str | Path) -> Path:
        """Atomically write portable UTF-8 JSON to ``path`` (safe on external SSDs)."""
        # Write to a sibling temp file first so interrupted writes never corrupt an existing stats.json.
        dest = Path(path)                                         # accept str or Path
        dest.parent.mkdir(parents=True, exist_ok=True)            # ensure parent directory exists
        tmp = dest.with_name(dest.name + ".tmp")                  # same directory keeps replace() atomic on one filesystem
        tmp.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")  # human-readable UTF-8 JSON
        tmp.replace(dest)                                         # atomic rename over any prior file
        return dest

    @classmethod
    def load(cls, path: str | Path) -> "DatasetStats":
        """Load ``DatasetStats`` from UTF-8 JSON."""
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))  # parse JSON and rebuild float32 arrays


def compute_mixture_action_proprio_stats(
    entries: Sequence[tuple[EpisodeSource, Sequence[EpisodeMeta]]],
    *,
    proprio_keys: Sequence[str] | None = None,
    action_clip: float = 1.5,
) -> DatasetStats:
    """Compute exact action ``q01``/``q99`` quantiles and per-field proprio mean/std across ``entries``.

    When ``proprio_keys`` is ``None``, computes stats for the intersection of
    ``source.all_proprio_keys`` across all sources (which equals all available
    fields for a single source) so downstream models can freely select any
    subset of proprioception keys without recomputing stats.
    """
    if not entries:                                               # guard empty source list
        raise ValueError("entries must be non-empty")

    # Resolve the ordered list of proprioception fields shared across every source in the mixture.
    if proprio_keys is None:                                      # default to the ordered intersection of all sources' available fields
        shared = list(entries[0][0].all_proprio_keys)             # start from the first source's canonical field order
        for source, _ in entries[1:]:
            allowed = set(source.all_proprio_keys)                # fields supported by this additional source
            shared = [k for k in shared if k in allowed]          # keep intersection while preserving first source's order
        if not shared:                                            # incompatible sources with disjoint proprio schemas
            raise ValueError("sources in mixture share no common proprioception keys")
        resolved_keys = tuple(shared)                             # immutable canonical key tuple
    else:
        resolved_keys = tuple(proprio_keys)                       # caller explicitly specified which fields to fit

    # Stream through every episode to collect raw actions (for exact quantiles) and fold proprio into Chan accumulators.
    all_actions: list[np.ndarray] = []                            # list of (T_i, action_dim) raw env action arrays
    proprio_acc: dict[str, RunningChannelStats] = {}              # field name -> float64 streaming mean/std accumulator
    subsets_seen: set[str] = set()                                # unique "<source>/<subset>" labels for audit metadata
    n_frames = 0                                                  # total env steps observed across all episodes

    for source, episodes in entries:
        for ep in episodes:
            act = source.read_actions(ep)                         # (T, action_dim) float32 raw env actions
            if all_actions and act.shape[-1] != all_actions[0].shape[-1]:  # enforce uniform action width across mixture
                raise ValueError(
                    f"action_dim mismatch across mixture: expected {all_actions[0].shape[-1]}, "
                    f"got {act.shape[-1]} in {ep.source}/{ep.subset}/{ep.task}/{ep.episode_id}"
                )
            all_actions.append(act)                               # keep raw actions for exact q01/q99 quantile calculation
            n_frames += int(act.shape[0])                         # accumulate total frame count
            subsets_seen.add(f"{ep.source}/{ep.subset}")          # record split provenance
            parts = source.read_proprio(ep, resolved_keys)        # {key: (T, d_k) float32} raw physical proprio fields
            for k, arr in parts.items():
                if k not in proprio_acc:                          # lazily allocate accumulator once field width d_k is known
                    proprio_acc[k] = RunningChannelStats(arr.shape[-1])
                proprio_acc[k].update(arr)                        # fold (T, d_k) into float64 running mean/M2

    if not all_actions:                                           # all entries had empty episode lists
        raise ValueError("cannot compute action/proprio stats over 0 episodes")

    # Compute exact 1st/99th action percentiles across all stacked frames and finalize per-field proprio stats.
    stacked = np.concatenate(all_actions, axis=0)                 # (N_frames, action_dim) float32 concatenated raw actions
    q01 = np.quantile(stacked, 0.01, axis=0).astype(np.float32)   # (action_dim,) float32 lower quantile
    q99 = np.quantile(stacked, 0.99, axis=0).astype(np.float32)   # (action_dim,) float32 upper quantile

    proprio_mean: dict[str, np.ndarray] = {}                      # field -> (d_k,) float32 mean
    proprio_std: dict[str, np.ndarray] = {}                       # field -> (d_k,) float32 std (>= STAT_EPS)
    for k in resolved_keys:
        mean, std = proprio_acc[k].finalize()                     # finalize float64 accumulator -> float32 (mean, std)
        proprio_mean[k] = mean
        proprio_std[k] = std

    return DatasetStats(
        action_q01=q01,
        action_q99=q99,
        proprio_mean=proprio_mean,
        proprio_std=proprio_std,
        action_clip=action_clip,
        n_action_frames=n_frames,
        subsets=sorted(subsets_seen),                             # deterministic alphabetical audit list
    )


def compute_action_proprio_stats(
    source: EpisodeSource,
    episodes: Sequence[EpisodeMeta],
    *,
    proprio_keys: Sequence[str] | None = None,
    action_clip: float = 1.5,
) -> DatasetStats:
    """Compute exact action ``q01``/``q99`` quantiles and per-field proprio mean/std for one ``EpisodeSource``."""
    return compute_mixture_action_proprio_stats(                  # single source is a 1-entry mixture
        [(source, episodes)],
        proprio_keys=proprio_keys,
        action_clip=action_clip,
    )


def compute_vlm_token_stats(
    episodes: Sequence[EpisodeMeta],
    cache_root: str | Path,
    *,
    cameras: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, int]:
    """Stream float64 per-channel ``(vlm_mean, vlm_std, n_tokens)`` strictly over ``episodes``.

    Groups ``episodes`` by ``cache_rel_path`` so each cached task HDF5 is
    opened once, and reads only the listed ``episode_id``s (guaranteeing
    held-out validation episodes never leak into VLM stats).
    """
    if not episodes:                                              # guard empty episode list
        raise ValueError("episodes must be non-empty to compute VLM token stats")

    # Group episodes by task cache file so each HDF5 is opened once while reading only train episode_ids.
    by_file: dict[Path, list[EpisodeMeta]] = {}                   # cache_path -> episodes stored in that task file
    for ep in episodes:
        by_file.setdefault(cache_file_for_episode(cache_root, ep), []).append(ep)

    # Stream raw float16 cached tokens per camera into one float64 Chan accumulator across all tasks.
    acc: RunningChannelStats | None = None                        # lazily initialized once d_vlm is read from the first dataset
    for cache_path, ep_list in by_file.items():
        if not cache_path.is_file():                              # fail loudly if any requested episode lacks a token cache
            raise FileNotFoundError(f"missing cached token file {cache_path}")
        with h5py.File(cache_path, "r") as cf:                    # open task cache read-only
            if "data" not in cf:                                  # verify expected top-level HDF5 group
                raise KeyError(f"{cache_path}: missing 'data' group")
            data_grp = cf["data"]                                 # per-episode HDF5 group container
            for ep in ep_list:
                if ep.episode_id not in data_grp:                 # ensure requested episode was encoded into this cache
                    raise KeyError(f"{cache_path}: missing cached episode {ep.episode_id!r}")
                dgrp = data_grp[ep.episode_id]                    # HDF5 group holding <cam>_tokens datasets
                for cam in cameras:
                    key = f"{cam}_tokens"                         # per-camera dataset name written by keeper.data.cache
                    if key not in dgrp:                           # ensure every configured camera is cached
                        raise KeyError(f"{cache_path}/{ep.episode_id}: missing {key!r}")
                    arr = np.asarray(dgrp[key][()], dtype=np.float32)  # (T_c, n_patches, d_vlm) float32 raw projector scale
                    if acc is None:                               # infer visual width d_vlm from the first token tensor
                        acc = RunningChannelStats(arr.shape[-1])
                    acc.update(arr)                               # fold (T_c * n_patches, d_vlm) into float64 running stats
    if acc is None:                                               # guard empty cameras list or zero token datasets
        raise ValueError("no cached visual tokens found to compute VLM stats")
    mean, std = acc.finalize()                                    # ((d_vlm,), (d_vlm,)) float32 per-channel mean & std
    return mean, std, acc.count                                   # return stats plus total token count for audit metadata
