"""Offline CPU tests verifying KEEPER's encoder and caching plumbing are truly VLM-agnostic.

Registers a tiny synthetic non-SmolVLM ``VLMEncoder`` plugin (custom token
count ``n_image_tokens=9``, distinct ``visual_dim=12`` and ``text_dim=20``,
zero HuggingFace or SmolVLM code) and verifies:

1. Dynamic plugin dispatch via ``keeper.registry.build_encoder`` and runtime
   ``VLMEncoder`` protocol conformance.
2. Offline token caching (``build_token_cache`` + ``cache_tokens`` + CLI
   ``--encoder``), ``DatasetStats`` streaming, and ``WindowDataset`` loading
   using the custom encoder plugin without passing ``encoder=`` manually.
3. Cache invalidation on ``model_id`` / ``encoder`` mismatches while keeping
   pre-plugin HDF5 caches (without ``attrs["encoder"]``) valid on resume.
4. Package boundary: ``keeper/data/`` never imports any concrete encoder
   plugin (such as ``keeper.encoders.smolvlm``).

Run offline on CPU::

    uv run pytest tests/test_encoder_agnostic.py
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
import subprocess
import sys
import types
from typing import Any

import h5py
from omegaconf import OmegaConf
import pytest
import torch
from torch import nn

from keeper.data.cache import build_token_cache, cache_tokens, main as cache_cli_main
from keeper.data.datasets import WindowDataset
from keeper.data.sources.libero.config import LiberoDataConfig
from keeper.data.sources.libero.source import LiberoSource
from keeper.encoders.base import VLMEncoder
from keeper.encoders.config import BaseEncoderConfig
from keeper.registry import build_encoder
from tests.conftest import make_fake_libero


# ------------------------------------------------- synthetic non-SmolVLM plugin


@dataclass
class _ToyEncoderConfig(BaseEncoderConfig):
    """Minimal non-SmolVLM encoder config with distinct visual (12) and text (20) widths."""

    name: str = "toy_vlm"
    model_id: str = "synthetic/toy-vlm-tiny"
    text_layers: list[int] = field(default_factory=lambda: [2, 4])
    n_image_tokens: int = 9                                       # 3 x 3 grid (distinct from SmolVLM's 64)
    visual_dim: int = 12                                          # distinct from SmolVLM's 576
    text_dim: int = 20                                            # distinct from visual_dim to test decoupled widths


class _ToyEncoder(nn.Module):
    """Frozen synthetic ``VLMEncoder`` with zero SmolVLM or HuggingFace dependencies."""

    name: str = "toy_vlm"

    def __init__(self, cfg: _ToyEncoderConfig | Mapping[str, Any]):
        """Validate ``cfg`` via OmegaConf and initialize deterministic frozen projections."""
        super().__init__()
        if not isinstance(cfg, _ToyEncoderConfig):
            cfg = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(_ToyEncoderConfig), dict(cfg)))
        self.cfg: _ToyEncoderConfig = cfg
        self.model_id = cfg.model_id
        self.n_image_tokens = cfg.n_image_tokens
        self.visual_dim = cfg.visual_dim
        self.text_dim = cfg.text_dim
        self.text_layers = tuple(cfg.text_layers) if cfg.load_text else ()

        # Tiny deterministic frozen projection: RGB mean per cell -> visual_dim tokens.
        torch.manual_seed(7)
        self.proj = nn.Linear(3, self.n_image_tokens * self.visual_dim)
        for p in self.parameters():
            p.requires_grad_(False)
        super().train(False)

    @property
    def n_taps(self) -> int:
        """Number of tapped LLM layers returned along axis 1."""
        return len(self.text_layers)

    def train(self, mode: bool = True) -> "_ToyEncoder":
        """Stay locked in eval mode."""
        return super().train(False)

    @torch.no_grad()
    def encode_images(self, images: torch.Tensor) -> torch.Tensor:
        """``(..., 3, H, W)`` uint8/float -> ``(..., n_image_tokens, visual_dim)`` deterministic tokens."""
        lead = images.shape[:-3]
        x = images.float() / 255.0 if images.dtype == torch.uint8 else images.float()
        rgb_mean = x.mean(dim=(-2, -1))                           # (..., 3)
        raw = self.proj(rgb_mean.to(self.proj.weight.device))     # (..., n_image_tokens * visual_dim)
        return raw.reshape(*lead, self.n_image_tokens, self.visual_dim)

    @torch.no_grad()
    def encode_text(self, texts: str | Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Return deterministic ``((B, n_taps, L, text_dim), (B, L) bool)`` features."""
        items = [texts] if isinstance(texts, str) else list(texts)
        lengths = [max(len(s.split()), 1) for s in items]
        max_len = max(lengths)
        feats = torch.zeros(len(items), self.n_taps, max_len, self.text_dim)
        mask = torch.zeros(len(items), max_len, dtype=torch.bool)
        for i, n in enumerate(lengths):
            mask[i, :n] = True
            feats[i, :, :n] = float(i + 1)
        return feats, mask

    @torch.no_grad()
    def encode_multimodal(
        self,
        vlm_tokens: torch.Tensor,
        texts: str | Sequence[str],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return deterministic multimodal hidden states ``((B, n_taps, L_seq, text_dim), mask)``."""
        g, g_mask = self.encode_text(texts)
        b = vlm_tokens.shape[0]
        n_vis = vlm_tokens.shape[1] * vlm_tokens.shape[2] if vlm_tokens.ndim == 4 else vlm_tokens.shape[1]
        vis_pad = torch.ones(b, self.n_taps, n_vis, self.text_dim)
        vis_mask = torch.ones(b, n_vis, dtype=torch.bool)
        return torch.cat([vis_pad, g], dim=2), torch.cat([vis_mask, g_mask], dim=1)

    @torch.no_grad()
    def generate_from_tokens(
        self,
        vlm_tokens: torch.Tensor,
        texts: str | Sequence[str],
        *,
        max_new_tokens: int = 64,
    ) -> list[str]:
        """Return one synthetic reply string per batch element."""
        return [f"toy-reply-{i}" for i in range(vlm_tokens.shape[0])]


@pytest.fixture
def register_toy_encoder(monkeypatch):
    """Register ``keeper.encoders.toy_vlm`` dynamically in ``sys.modules`` for the test duration."""
    mod = types.ModuleType("keeper.encoders.toy_vlm")
    mod.build = lambda cfg: _ToyEncoder(cfg)
    monkeypatch.setitem(sys.modules, "keeper.encoders.toy_vlm", mod)
    return mod


# -------------------------------------------- registry, caching, & dataset flow


def test_non_smolvlm_plugin_works_through_registry_cache_stats_and_dataset(register_toy_encoder, tmp_path):
    """A custom VLM plugin (9 tokens, 12-d visual, 20-d text) runs through registry, cache, stats, and WindowDataset."""
    enc = build_encoder({"name": "toy_vlm", "load_vision": True, "load_text": True})
    assert isinstance(enc, VLMEncoder)
    assert (enc.name, enc.n_image_tokens, enc.visual_dim, enc.text_dim, enc.n_taps) == ("toy_vlm", 9, 12, 20, 2)

    data_root = make_fake_libero(
        tmp_path / "libero",
        suites={"libero_spatial": ["KITCHEN_SCENE1_pick_up_the_black_bowl_demo.hdf5"]},
        demos_per_task=2,
        n_steps=16,
    )
    cache_dir = tmp_path / "cache_toy"
    src_cfg = LiberoDataConfig(root=str(data_root), cache=str(cache_dir), suites=["libero_spatial"], val_suites=[], use_cache=True)
    src = LiberoSource(src_cfg)
    try:
        # Call build_token_cache by encoder_name only (no encoder= passed): must dispatch via build_encoder.
        stats = build_token_cache(src, cache_dir, encoder_name="toy_vlm", device="cpu")
        assert stats is not None
        assert stats.vlm_mean is not None and stats.vlm_mean.shape == (12,)
        assert stats.vlm_std is not None and stats.vlm_std.shape == (12,)

        eps = src.discover_episodes()
        cache_file = cache_dir / eps[0].cache_rel_path
        with h5py.File(cache_file, "r") as cf:
            assert cf.attrs["encoder"] == "toy_vlm"
            assert cf.attrs["model_id"] == "synthetic/toy-vlm-tiny"

        # WindowDataset reads the custom encoder's (T, n_cam, 9, 12) cached tokens verbatim.
        ds = WindowDataset(src, eps, src_cfg, num_frames=3, stats=stats)
        sample = ds[0]
        assert sample["obs"]["visual"].shape == (3, 2, 9, 12)      # (T_w=3, n_cam=2, n_image_tokens=9, visual_dim=12)
        ds.close()

        # Re-running with the same encoder skips; changing model_id triggers a clean re-encode.
        encoded, skipped = cache_tokens(src, eps, cache_dir, encoder_name="toy_vlm", device="cpu")
        assert (encoded, skipped) == (0, 1)
        encoded2, skipped2 = cache_tokens(src, eps, cache_dir, encoder_name="toy_vlm", model_id="synthetic/toy-vlm-v2", device="cpu")
        assert (encoded2, skipped2) == (1, 0)
        with h5py.File(cache_file, "r") as cf:
            assert cf.attrs["model_id"] == "synthetic/toy-vlm-v2"

        # Pre-plugin HDF5 caches lacking attrs["encoder"] stay valid when model_id matches.
        with h5py.File(cache_file, "r+") as cf:
            del cf.attrs["encoder"]
        encoded3, skipped3 = cache_tokens(src, eps, cache_dir, encoder_name="toy_vlm", model_id="synthetic/toy-vlm-v2", device="cpu")
        assert (encoded3, skipped3) == (0, 1)
    finally:
        src.close()


def test_cache_cli_dispatches_custom_encoder_flag(register_toy_encoder, tmp_path):
    """keeper.data.cache CLI accepts --encoder and --model-id and caches via build_encoder."""
    data_root = make_fake_libero(
        tmp_path / "libero",
        suites={"libero_spatial": ["KITCHEN_SCENE1_pick_up_the_black_bowl_demo.hdf5"]},
        demos_per_task=2,
        n_steps=12,
    )
    cache_dir = tmp_path / "cli_cache"

    cache_cli_main([
        "--dataset", "libero",
        "--encoder", "toy_vlm",
        "--model-id", "synthetic/toy-cli-override",
        "--root", str(data_root),
        "--out", str(cache_dir),
        "--suites", "libero_spatial",
        "--device", "cpu",
    ])
    assert (cache_dir / "stats.json").is_file()
    h5_files = list(cache_dir.rglob("*_tokens.h5"))
    assert len(h5_files) == 1
    with h5py.File(h5_files[0], "r") as cf:
        assert cf.attrs["encoder"] == "toy_vlm"
        assert cf.attrs["model_id"] == "synthetic/toy-cli-override"


# ----------------------------------------------------------- package boundaries


def test_data_layer_never_imports_concrete_encoder_plugins():
    """Importing core keeper.data modules (including cache.py) never imports keeper.encoders.smolvlm."""
    code = (
        "import sys; "
        "import keeper.data.base, keeper.data.config, keeper.data.stats, "
        "keeper.data.datasets, keeper.data.cache, keeper.data.inspect; "
        "bad = [m for m in sys.modules if m == 'keeper.encoders.smolvlm' or m.startswith('keeper.encoders.smolvlm.')]; "
        "assert not bad, f'concrete encoder plugin imported by keeper.data: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr

    # Also verify no source file under keeper/data/ references keeper.encoders.smolvlm statically.
    data_dir = Path(__file__).resolve().parents[1] / "keeper" / "data"
    for py_file in sorted(data_dir.rglob("*.py")):
        src = py_file.read_text(encoding="utf-8")
        assert "keeper.encoders.smolvlm" not in src, f"{py_file} imports concrete SmolVLM encoder directly"
