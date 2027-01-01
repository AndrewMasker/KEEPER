"""Offline CPU tests verifying KEEPER's data pipeline is truly dataset-agnostic.

Registers a tiny synthetic non-LIBERO ``EpisodeSource`` plugin (custom camera
count, action dim, proprio keys, zero HDF5 files, zero LIBERO code) and tests:

1. Dynamic plugin loading via ``keeper.registry.build_data_source``.
2. Deterministic per-task random ``val_fraction`` splitting (seed sensitivity
   and invariance to adding other subsets).
3. Offline SmolVLM token caching + ``WindowDataset`` raw/cached parity on the
   non-LIBERO plugin with zero changes to core code.
4. Multi-source ``MixtureDataConfig`` + ``MixtureWindowDataset`` weighted
   stratified sampling, epoch refresh, train-only ``DatasetStats`` (no val
   leakage), and loud failure on shape mismatches.

Run offline on CPU::

    uv run pytest tests/test_data_agnostic.py
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import sys
import types
from typing import Any

import numpy as np
from omegaconf import OmegaConf
import pytest
import torch

from keeper.data.base import (
    EpisodeData,
    EpisodeMeta,
    EpisodeSource,
    concat_proprio,
    split_episodes_by_task,
)
from keeper.data.cache import build_token_cache
from keeper.data.config import BaseDataConfig, MixtureDataConfig, MixtureSourceEntry
from keeper.data.datasets import MixtureWindowDataset, WindowDataset, build_datasets, compute_train_stats
from keeper.encoders import SmolVLM, SmolVLMConfig
from keeper.registry import build_data_source
from tests.conftest import FakeSmolVLMBackbone, make_fake_libero


# --------------------------------------------------- synthetic non-LIBERO source


@dataclass
class _ToyDataConfig(BaseDataConfig):
    """Minimal non-LIBERO dataset config with custom cameras, action_dim=5, and custom proprio keys."""

    name: str = "toy_sim"
    subsets: list[str] = field(default_factory=lambda: ["subset_a"])
    val_subsets: list[str] = field(default_factory=list)
    cameras: list[str] = field(default_factory=lambda: ["front"])
    proprio_keys: list[str] = field(default_factory=lambda: ["pose", "vel"])
    action_dim: int = 5
    n_episodes_per_subset: int = 6
    n_steps: int = 20
    action_offset: float = 0.0                                    # lets tests inject distinct values per subset


class _ToySource:
    """In-memory ``EpisodeSource`` proving core KEEPER data code needs zero HDF5 or LIBERO specifics."""

    name: str = "toy_sim"
    control_hz: float = 10.0
    all_proprio_keys: tuple[str, ...] = ("pose", "vel")

    def __init__(self, cfg: _ToyDataConfig | Mapping[str, Any]):
        """Validate ``cfg`` and synthesize deterministic in-memory trajectories."""
        if not isinstance(cfg, _ToyDataConfig):
            cfg = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(_ToyDataConfig), dict(cfg)))
        self.cfg: _ToyDataConfig = cfg
        self._store: dict[tuple[str, str, str], dict[str, Any]] = {}

    def _ensure_episode(self, ep: EpisodeMeta) -> dict[str, Any]:
        """Generate deterministic synthetic arrays for ``ep`` on first read."""
        key = (ep.subset, ep.task, ep.episode_id)
        if key not in self._store:
            seed = sum(ord(c) for c in f"{ep.subset}|{ep.task}|{ep.episode_id}")
            rng = np.random.default_rng(seed)
            t = ep.length
            actions = rng.uniform(-0.5, 0.5, size=(t, self.cfg.action_dim)).astype(np.float32) + self.cfg.action_offset
            pose = rng.normal(loc=self.cfg.action_offset, scale=0.3, size=(t, 4)).astype(np.float32)
            vel = rng.normal(scale=0.1, size=(t, 2)).astype(np.float32)
            rgb = {
                cam: rng.integers(0, 256, size=(t, 32, 32, 3), dtype=np.uint8)
                for cam in self.cfg.cameras
            }
            self._store[key] = {"actions": actions, "pose": pose, "vel": vel, "rgb": rgb}
        return self._store[key]

    def discover_episodes(
        self,
        subsets: Sequence[str] | None = None,
        *,
        max_tasks: int | None = None,
        max_episodes_per_task: int | None = None,
    ) -> list[EpisodeMeta]:
        """Return deterministic synthetic ``EpisodeMeta`` records for ``subsets``."""
        active = list(self.cfg.subsets) if subsets is None else list(subsets)
        n_ep = self.cfg.n_episodes_per_subset if max_episodes_per_task is None else min(
            self.cfg.n_episodes_per_subset, max_episodes_per_task
        )
        out: list[EpisodeMeta] = []
        for sub in active:
            tasks = [f"{sub}_task0", f"{sub}_task1"]
            if max_tasks is not None:
                tasks = tasks[:max_tasks]
            for task in tasks:
                for i in range(n_ep):
                    out.append(EpisodeMeta(
                        source=self.name,
                        subset=sub,
                        task=task,
                        episode_id=f"ep_{i}",
                        prompt=f"solve {task}",
                        length=self.cfg.n_steps,
                        cache_rel_path=f"{self.name}/{sub}/{task}_tokens.h5",
                        source_rel_path=f"{sub}/{task}",
                    ))
        return out

    def get_splits(self) -> tuple[list[EpisodeMeta], dict[str, list[EpisodeMeta]]]:
        """Partition ``cfg.subsets`` randomly per task via ``val_fraction`` and add ``cfg.val_subsets``."""
        all_train = self.discover_episodes(self.cfg.subsets)
        train_eps, heldout_eps = split_episodes_by_task(
            all_train, val_fraction=self.cfg.val_fraction, seed=self.cfg.val_split_seed,
        )
        val_splits: dict[str, list[EpisodeMeta]] = {}
        if heldout_eps:
            val_splits["train_heldout"] = heldout_eps
        for vs in self.cfg.val_subsets:
            val_splits[vs] = self.discover_episodes([vs])
        return train_eps, val_splits

    def read_actions(self, ep: EpisodeMeta, indices: np.ndarray | None = None) -> np.ndarray:
        """Read synthetic actions."""
        arr = self._ensure_episode(ep)["actions"]
        return arr if indices is None else arr[indices]

    def read_proprio(
        self,
        ep: EpisodeMeta,
        proprio_keys: Sequence[str],
        indices: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Read requested synthetic proprio fields."""
        data = self._ensure_episode(ep)
        out: dict[str, np.ndarray] = {}
        for k in proprio_keys:
            if k not in ("pose", "vel"):
                raise KeyError(f"unknown toy proprio key {k!r}")
            arr = data[k]
            out[k] = arr if indices is None else arr[indices]
        return out

    def read_rgb(
        self,
        ep: EpisodeMeta,
        cameras: Sequence[str],
        indices: np.ndarray | None = None,
    ) -> np.ndarray:
        """Read synthetic upright RGB frames ``(T, n_cam, H, W, 3)``."""
        rgb_map = self._ensure_episode(ep)["rgb"]
        arrays = [rgb_map[c] if indices is None else rgb_map[c][indices] for c in cameras]
        return np.stack(arrays, axis=1)

    def read_episode(
        self,
        ep: EpisodeMeta,
        *,
        cameras: Sequence[str] | None = None,
        proprio_keys: Sequence[str] | None = None,
        load_rgb: bool = True,
    ) -> EpisodeData:
        """Read one full synthetic episode."""
        cams = self.cfg.cameras if cameras is None else cameras
        pkeys = self.cfg.proprio_keys if proprio_keys is None else proprio_keys
        acts = self.read_actions(ep)
        parts = self.read_proprio(ep, pkeys)
        rgb = self.read_rgb(ep, cams) if load_rgb else None
        return EpisodeData(
            meta=ep,
            actions=acts,
            proprio=concat_proprio(parts, pkeys),
            proprio_parts=parts,
            dones=np.zeros((ep.length,), dtype=bool),
            rewards=np.zeros((ep.length,), dtype=np.float32),
            rgb=rgb,
        )

    def close(self) -> None:
        """No-op close for in-memory source."""


@pytest.fixture
def register_toy_source(monkeypatch):
    """Register ``keeper.data.sources.toy_sim`` dynamically in ``sys.modules`` for the test duration."""
    mod = types.ModuleType("keeper.data.sources.toy_sim")
    mod.build = lambda cfg: _ToySource(cfg)
    monkeypatch.setitem(sys.modules, "keeper.data.sources.toy_sim", mod)
    return mod


# ------------------------------------------- deterministic random val_fraction


def test_split_episodes_by_task_is_random_deterministic_and_subset_invariant():
    """Random per-task val_fraction split is deterministic, seed-sensitive, and unaffected by adding other subsets."""
    eps_a = [
        EpisodeMeta("toy", "sub_a", "task0", f"ep_{i}", "p", 16, "toy/sub_a/task0_tokens.h5")
        for i in range(10)
    ]
    eps_b = [
        EpisodeMeta("toy", "sub_b", "task0", f"ep_{i}", "p", 16, "toy/sub_b/task0_tokens.h5")
        for i in range(10)
    ]

    tr0, va0 = split_episodes_by_task(eps_a, val_fraction=0.3, seed=0)
    tr0_again, va0_again = split_episodes_by_task(eps_a, val_fraction=0.3, seed=0)
    tr1, va1 = split_episodes_by_task(eps_a, val_fraction=0.3, seed=42)

    assert len(tr0) == 7 and len(va0) == 3
    assert [e.episode_id for e in va0] == [e.episode_id for e in va0_again]
    assert {e.episode_id for e in tr0}.isdisjoint({e.episode_id for e in va0})
    # Different seeds produce different random partitions (not always the trailing episodes).
    assert [e.episode_id for e in va0] != [e.episode_id for e in va1]
    assert [e.episode_id for e in va0] != ["ep_7", "ep_8", "ep_9"] or [e.episode_id for e in va1] != ["ep_7", "ep_8", "ep_9"]

    # Adding another subset must NOT alter which episodes of sub_a are held out.
    _tr_ab, va_ab = split_episodes_by_task(eps_a + eps_b, val_fraction=0.3, seed=0)
    va_a_from_ab = [e.episode_id for e in va_ab if e.subset == "sub_a"]
    assert va_a_from_ab == [e.episode_id for e in va0]


# ------------------------------------------- end-to-end non-LIBERO plugin test


def test_non_libero_plugin_works_with_registry_cache_and_window_dataset(register_toy_source, tmp_path):
    """A custom 1-cam 5-D action source runs through registry, cache, stats, and WindowDataset untouched."""
    cfg = _ToyDataConfig(
        subsets=["subset_a"],
        val_subsets=["subset_b"],
        val_fraction=0.2,
        val_split_seed=3,
        cameras=["front"],
        proprio_keys=["pose", "vel"],
        action_dim=5,
        frameskip=4,
    )
    src = build_data_source(cfg)
    assert isinstance(src, EpisodeSource)

    # Cache all subsets into <cache>/toy_sim/<subset>/<task>_tokens.h5, fitting stats strictly on train episodes.
    torch.manual_seed(0)
    fake_vlm = SmolVLM(SmolVLMConfig(load_vision=True, load_text=False), backbone=FakeSmolVLMBackbone())
    cache_dir = tmp_path / "toy_cache"
    train_eps, val_splits = src.get_splits()
    all_eps = train_eps + [e for eps in val_splits.values() for e in eps]
    stats = build_token_cache(src, cache_dir, episodes=all_eps, stats_episodes=train_eps, encoder=fake_vlm)
    assert stats is not None and stats.subsets == ["toy_sim/subset_a"]
    assert (cache_dir / "toy_sim" / "subset_a" / "subset_a_task0_tokens.h5").is_file()

    # Raw vs cached WindowDataset parity via build_datasets().
    cfg_cached = _ToyDataConfig(
        subsets=["subset_a"],
        val_subsets=["subset_b"],
        val_fraction=0.2,
        val_split_seed=3,
        use_cache=True,
        cache=str(cache_dir),
        cameras=["front"],
        proprio_keys=["pose", "vel"],
        action_dim=5,
        frameskip=4,
    )
    train_raw, val_raw = build_datasets(cfg, num_frames=3, stats=stats)
    train_cached, val_cached = build_datasets(cfg_cached, num_frames=3)

    assert isinstance(train_raw, WindowDataset) and isinstance(train_cached, WindowDataset)
    assert set(val_cached.keys()) == {"train_heldout", "subset_b"}
    assert len(train_raw) == len(train_cached)
    s_raw, s_cached = train_raw[0], train_cached[0]
    assert s_raw["source"] == "toy_sim" and s_raw["subset"] == "subset_a"
    assert s_raw["obs"]["visual"].shape == (3, 1, 3, 32, 32)
    assert s_cached["obs"]["visual"].shape == (3, 1, 16, 16)
    assert s_raw["obs"]["proprio"].shape == (3, 6) and s_raw["action"].shape == (3, 4, 5)
    assert torch.allclose(s_raw["action"], s_cached["action"], atol=1e-6)
    assert torch.allclose(s_cached["obs"]["visual"], fake_vlm.encode_images(s_raw["obs"]["visual"]), atol=1e-2)
    train_raw.close(); train_cached.close()
    for v in (*val_raw.values(), *val_cached.values()):
        v.close()


# ------------------------------------------- multi-source mixture & leakage test


def test_mixture_dataset_weighting_epoch_refresh_zero_val_leakage_and_shape_checks(register_toy_source, tmp_path):
    """MixtureDataConfig supports weighted mixtures, named val splits, train-only stats, and fails loudly on mismatches."""
    # Inject extreme action/proprio offset (+1000.0) in the val source to prove train stats never see val data.
    mix_cfg = MixtureDataConfig(
        train=[
            MixtureSourceEntry(
                source=_ToyDataConfig(subsets=["sub_major"], n_episodes_per_subset=4, action_offset=0.0),
                weight=0.75,
            ),
            MixtureSourceEntry(
                source=_ToyDataConfig(subsets=["sub_minor"], n_episodes_per_subset=2, action_offset=1.0),
                weight=0.25,
            ),
        ],
        val={
            "ood_extreme": _ToyDataConfig(subsets=["sub_val"], n_episodes_per_subset=2, action_offset=1000.0),
        },
        shared_stats=True,
        mix_seed=11,
        epoch_size=40,
    )

    train_mix, val_map = build_datasets(mix_cfg, num_frames=3)
    assert isinstance(train_mix, MixtureWindowDataset)
    assert list(val_map.keys()) == ["ood_extreme"]
    assert len(train_mix) == 40

    # Stratified counts match exact 75% / 25% mixture weights.
    subsets_ep0 = [train_mix[i]["subset"] for i in range(len(train_mix))]
    assert subsets_ep0.count("sub_major") == 30
    assert subsets_ep0.count("sub_minor") == 10

    # set_epoch(1) changes order deterministically; set_epoch(0) reproduces epoch 0 exactly.
    train_mix.set_epoch(1)
    subsets_ep1 = [train_mix[i]["subset"] for i in range(len(train_mix))]
    assert subsets_ep1.count("sub_major") == 30 and subsets_ep1 != subsets_ep0
    train_mix.set_epoch(0)
    assert [train_mix[i]["subset"] for i in range(len(train_mix))] == subsets_ep0

    # Train-only stats must be completely uncontaminated by the +1000.0 val split!
    stats = compute_train_stats(mix_cfg)
    assert stats.subsets == ["toy_sim/sub_major", "toy_sim/sub_minor"]
    assert np.all(np.abs(stats.action_q99) < 2.0)
    assert np.all(np.abs(stats.proprio_mean["pose"]) < 2.0)
    train_mix.close()
    val_map["ood_extreme"].close()

    # Mixing incompatible sources (different action_dim or camera count) fails loudly.
    bad_mix = MixtureDataConfig(
        train=[
            MixtureSourceEntry(source=_ToyDataConfig(subsets=["a"], action_dim=5), weight=1.0),
            MixtureSourceEntry(source=_ToyDataConfig(subsets=["b"], action_dim=7), weight=1.0),
        ],
        shared_stats=False,
    )
    with pytest.raises(ValueError, match="action_dim"):
        build_datasets(bad_mix, num_frames=3)

    # Also verify a LIBERO multi-suite weighted mixture works end-to-end (immediate real-world workflow).
    libero_root = make_fake_libero(
        tmp_path / "libero_mix",
        suites={
            "libero_spatial": ["KITCHEN_SCENE1_pick_bowl_demo.hdf5"],
            "libero_object": ["KITCHEN_SCENE2_pick_mug_demo.hdf5"],
            "libero_10": ["KITCHEN_SCENE3_stove_demo.hdf5"],
        },
        demos_per_task=3,
        n_steps=20,
    )
    libero_mix = MixtureDataConfig(
        train=[
            MixtureSourceEntry(
                source={"name": "libero", "root": str(libero_root), "suites": ["libero_spatial"], "val_suites": [], "val_fraction": 0.34},
                weight=0.6,
            ),
            MixtureSourceEntry(
                source={"name": "libero", "root": str(libero_root), "suites": ["libero_object"], "val_suites": []},
                weight=0.4,
            ),
        ],
        val={
            "libero_10": {"name": "libero", "root": str(libero_root), "suites": ["libero_10"], "val_suites": []},
        },
        epoch_size=20,
    )
    tr_lib, val_lib = build_datasets(libero_mix, num_frames=3)
    assert set(val_lib.keys()) == {"libero_0_train_heldout", "libero_10"}
    assert len(tr_lib) == 20
    assert [tr_lib[i]["subset"] for i in range(20)].count("libero_spatial") == 12
    assert [tr_lib[i]["subset"] for i in range(20)].count("libero_object") == 8
    tr_lib.close()
    for v in val_lib.values():
        v.close()
