"""Frozen SmolVLM-256M wrapper: visual token extraction, multi-layer LLM features, and VQA decode probe.

See docs/keeper_architecture.md (Section 3.2 & 3.7) and docs/keeper_training.md
(Section 3 exit gate #3). Settings and defaults live once in ``SmolVLMConfig``
(keeper/encoders/smolvlm/config.py).

How SmolVLM-256M is laid out inside HuggingFace ``transformers``
---------------------------------------------------------------
``HuggingFaceTB/SmolVLM-256M-Instruct`` loads via ``AutoModelForImageTextToText``
as an ``Idefics3ForConditionalGeneration`` (``SmolVLM2`` checkpoints share the
same inner submodule names)::

    backbone (Idefics3ForConditionalGeneration)
    ├── model
    │   ├── vision_model   SigLIP-B/16, 512 x 512 -> 32 x 32 = 1024 patches x 768
    │   ├── connector      4 x 4 pixel shuffle + Linear(12288 -> 576) -> 64 tokens x 576
    │   └── text_model     SmolLM2-135M (LlamaModel): embed_tokens, layers[0..29], norm
    └── lm_head            Linear(576 -> vocab_size), only needed for text generation

Image pipeline and units
------------------------
SmolVLM's default HF processor enables ``do_image_splitting=True`` (tiling each
frame into sub-crops plus a global view). KEEPER always uses a single 512 x 512
view per camera so every camera yields exactly **64 visual tokens** (8 x 8 grid)
of width **576**::

    raw frame                  (..., 3, H, W) uint8 in [0, 255] or float in [0, 1]
      preprocess_smolvlm_images -> (..., 3, 512, 512) float in [-1, 1]  (mean=0.5, std=0.5)
      vision_model + connector  -> (..., 64, 576) raw projector tokens (SmolLM2 input space)

Visual tokens returned by ``encode_images`` (and expected by
``encode_multimodal`` / ``generate_from_tokens``) are always in SmolVLM's **raw
projector scale**. Stage-1 world models standardize them for MSE training and
must un-standardize ``D_vis(K)`` back to raw projector scale before calling
this module.

Layer taps, physical truncation, and full-depth probes
------------------------------------------------------
``SmolVLMConfig.text_layers`` selects one or more 1-indexed SmolLM2 layers
(default ``[15]``, 50% depth), and ``encode_text`` / ``encode_multimodal``
always return ``(B, len(text_layers), L, hidden_dim)`` alongside a ``(B, L)``
boolean mask.

``SmolVLMConfig.load_lm_head`` is completely orthogonal to ``text_layers`` and
affects only the in-memory instance (never the HuggingFace cache or trained
checkpoints, which exclude all frozen SmolVLM weights):

- ``load_lm_head=False`` (default for training/planning): physically drops
  ``layers[max(text_layers):]`` and ``lm_head`` to save VRAM and compute, and
  replaces layer-30's final ``text_model.norm`` with ``nn.Identity()`` when
  ``max(text_layers) < 30`` so layer-``k`` outputs match raw ``hidden_states[k]``.
- ``load_lm_head=True`` (VQA decode probes, smoke test CLI): retains all 30
  layers + final ``RMSNorm`` + ``lm_head`` so ``generate_from_tokens`` runs at
  full depth, while ``encode_text`` / ``encode_multimodal`` still return the
  exact same bit-for-bit tensors at ``text_layers``.

Quick smoke test from the command line::

    uv run python -m keeper.encoders.smolvlm --image path/to/img.png --prompt "What is in this image?"
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch import nn

from .config import SmolVLMConfig

BOS_TOKEN = "<|im_start|>"                                # SmolVLM chat start token (also tokenizer.bos_token)
FAKE_IMAGE_TOKEN = "<fake_token_around_image>"            # boundary marker around each image block
GLOBAL_IMAGE_TAG = "<global-img>"                         # single-tile image tag (do_image_splitting=False)
IMAGE_TOKEN = "<image>"                                   # placeholder replaced by projector tokens
END_OF_UTTERANCE_TOKEN = "<end_of_utterance>"             # turn terminator in SmolVLM's chat template


def preprocess_smolvlm_images(images: torch.Tensor, image_size: int = 512) -> torch.Tensor:
    """Resize and normalize RGB frames to SmolVLM's ``[-1, 1]`` single-tile input scale.

    Matches ``HuggingFaceTB/SmolVLM-256M-Instruct``'s ``preprocessor_config.json``
    (``max_image_size=512``, ``image_mean=0.5``, ``image_std=0.5``,
    ``do_image_splitting=False``) in pure PyTorch so batches stay on GPU with
    no PIL round-trip.

    Args:
        images: ``(..., 3, H, W)`` tensor with at least 4 dims (e.g.
            ``(B, 3, H, W)`` or ``(B, n_cam, 3, H, W)``), either ``uint8`` in
            ``[0, 255]`` or floating-point in ``[0, 1]``.
        image_size: target square side length in pixels (512 for SmolVLM-256M).

    Returns:
        ``(..., 3, image_size, image_size)`` float32 tensor in ``[-1, 1]``.
    """
    if images.ndim < 4:                                                 # need at least (B, C, H, W)
        raise ValueError(f"expected images with shape (..., 3, H, W), got {tuple(images.shape)}")
    if images.shape[-3] != 3:                                           # RGB channels last-3 axis
        raise ValueError(f"expected 3 RGB channels at dim -3, got {images.shape[-3]}")
    if image_size < 1:                                                  # positive spatial target
        raise ValueError(f"image_size must be >= 1; got {image_size}")

    if images.dtype == torch.uint8:                                     # [0, 255] uint8 -> [0, 1] float32
        x = images.to(dtype=torch.float32) / 255.0
    elif images.is_floating_point():                                    # caller supplies [0, 1] floats
        x = images.to(dtype=torch.float32)
    else:
        raise ValueError(f"expected uint8 [0, 255] or float [0, 1] images, got dtype {images.dtype}")

    lead = x.shape[:-3]                                                 # e.g. (B,) or (B, n_cam)
    h, w = x.shape[-2], x.shape[-1]
    flat = x.reshape(-1, 3, h, w)                                       # (N, 3, H, W) for F.interpolate
    if (h, w) != (image_size, image_size):                              # resize to SmolVLM's square vision grid
        flat = F.interpolate(flat, size=(image_size, image_size), mode="bilinear", align_corners=False, antialias=True)
    flat = (flat - 0.5) / 0.5                                           # [0, 1] -> [-1, 1] (mean=0.5, std=0.5)
    return flat.reshape(*lead, 3, image_size, image_size)               # restore leading batch / camera dims


class SmolVLM(nn.Module):
    """Frozen SmolVLM-256M wrapper exposing visual tokens, multi-layer LLM states, and VQA generation.

    On first use with ``backbone=None``, downloads and caches weights and
    tokenizer from HuggingFace under ``~/.cache/huggingface/hub/`` so later
    runs work offline. Tests inject a lightweight fake ``backbone`` and
    ``tokenizer`` with zero network downloads.

    All parameters stay frozen (``requires_grad=False``) and the module stays
    in eval mode even when a parent model calls ``.train()``.

    Args:
        cfg: ``SmolVLMConfig`` instance (defaults to ``SmolVLMConfig()``).
        backbone: optional pre-built HF-compatible model (for offline tests).
        tokenizer: optional pre-built tokenizer or processor with ``.tokenizer``
            attribute (required when ``backbone`` is passed and ``cfg.load_text``).
    """

    name: str = "smolvlm"                                               # matches plugin package keeper/encoders/smolvlm/

    def __init__(
        self,
        cfg: SmolVLMConfig | None = None,
        *,
        backbone: nn.Module | None = None,
        tokenizer: Any | None = None,
    ):
        """Load (or take) SmolVLM from ``cfg``, prune unused submodules/layers, and freeze every parameter."""
        super().__init__()
        self.cfg = SmolVLMConfig() if cfg is None else cfg
        self.model_id = self.cfg.model_id                               # remembered for reference / logging

        if backbone is None:                                            # default path: HF cache (downloads on first use)
            from transformers import AutoModelForImageTextToText, AutoTokenizer  # lazy: avoid import cost until needed

            backbone = AutoModelForImageTextToText.from_pretrained(self.cfg.model_id)
            if self.cfg.load_text and tokenizer is None:
                tokenizer = AutoTokenizer.from_pretrained(self.cfg.model_id)

        # Accept either a raw tokenizer or a HuggingFace Processor carrying `.tokenizer`.
        self.tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
        if self.cfg.load_text and self.tokenizer is None:
            raise ValueError("tokenizer must be provided when backbone is injected and load_text=True")

        # Read architectural sizes from the model config (512, 16, 4 -> 64 tokens of width 576 on SmolVLM-256M).
        model_cfg = backbone.config
        vision_cfg = model_cfg.vision_config
        text_cfg = model_cfg.text_config
        self.image_size = int(vision_cfg.image_size)                    # 512 px
        self.patch_size = int(vision_cfg.patch_size)                    # 16 px -> 32 x 32 patches
        self.scale_factor = int(model_cfg.scale_factor)                 # 4x4 pixel shuffle -> 8 x 8 = 64 tokens
        patches_per_side = self.image_size // self.patch_size
        self.n_image_tokens = (patches_per_side // self.scale_factor) ** 2
        self.hidden_dim = int(text_cfg.hidden_size)                     # 576 for SmolVLM-256M
        self.visual_dim = self.hidden_dim                               # projector outputs live in LLM input embedding space
        self.text_dim = self.hidden_dim                                 # text_model hidden states width
        self.image_token_id = int(model_cfg.image_token_id)             # 49190 for SmolVLM-256M
        self.full_text_layers = int(text_cfg.num_hidden_layers)         # 30 for SmolLM2-135M

        inner = backbone.model                                          # Idefics3Model / SmolVLMModel
        self.vision_model: nn.Module | None = inner.vision_model if self.cfg.load_vision else None
        self.connector: nn.Module | None = inner.connector if self.cfg.load_vision else None

        if self.cfg.load_text:
            self.text_layers: tuple[int, ...] = tuple(self.cfg.text_layers)
            max_tap = self.text_layers[-1]                              # text_layers is strictly increasing
            if max_tap > self.full_text_layers:
                raise ValueError(f"smolvlm.text_layers max ({max_tap}) exceeds backbone depth ({self.full_text_layers})")
            text_model = inner.text_model
            if self.cfg.load_lm_head:                                   # full depth kept for untouched generation
                self.active_text_layers = self.full_text_layers
            else:                                                       # physical truncation in memory only (HF cache untouched)
                self.active_text_layers = max_tap
                if max_tap < self.full_text_layers:
                    text_model.layers = nn.ModuleList(list(text_model.layers)[:max_tap])
                    text_model.config.num_hidden_layers = max_tap
                    text_model.norm = nn.Identity()                     # raw hidden_states[max_tap], no layer-30 RMSNorm mismatch
            self.text_model: nn.Module | None = text_model
        else:
            self.text_layers = ()
            self.active_text_layers = 0
            self.text_model = None

        if self.cfg.load_lm_head:                                       # keep outer CausalLM wrapper for .generate()
            if not self.cfg.load_vision:                                # free unused vision weights inside inner model
                inner.vision_model = None
                inner.connector = None
            self.lm_model: nn.Module | None = backbone
        else:
            self.lm_model = None

        # Freeze every retained parameter and lock the wrapper in eval mode.
        for p in self.parameters():
            p.requires_grad_(False)
        super().train(False)

    @classmethod
    def from_config(
        cls,
        cfg: SmolVLMConfig | Mapping[str, Any],
        *,
        backbone: nn.Module | None = None,
        tokenizer: Any | None = None,
    ) -> "SmolVLM":
        """Build ``SmolVLM`` from a ``SmolVLMConfig`` or mapping, failing loudly on unknown keys or bad types."""
        if isinstance(cfg, SmolVLMConfig):
            return cls(cfg, backbone=backbone, tokenizer=tokenizer)
        # Merge onto the dataclass schema: unknown keys raise ConfigKeyError, bad types ValidationError.
        resolved = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(SmolVLMConfig), dict(cfg)))
        return cls(resolved, backbone=backbone, tokenizer=tokenizer)

    @property
    def n_taps(self) -> int:
        """Number of LLM layers returned along axis 1 by ``encode_text`` and ``encode_multimodal``."""
        return len(self.text_layers)

    def train(self, mode: bool = True) -> "SmolVLM":
        """Ignore ``mode``: SmolVLM stays in eval mode even when a parent model trains."""
        return super().train(False)

    # ---------------------------------------------------------- shared helpers

    def _device_and_dtype(self) -> tuple[torch.device, torch.dtype]:
        """Device and dtype of the active retained weights."""
        for p in self.parameters():
            return p.device, p.dtype
        return torch.device("cpu"), torch.float32

    def _normalize_texts(self, texts: str | Sequence[str], batch_size: int | None = None) -> list[str]:
        """Convert one string or a sequence of strings into a ``batch_size``-length list."""
        if isinstance(texts, str):
            return [texts] * (1 if batch_size is None else batch_size)
        items = list(texts)
        if not items:
            raise ValueError("texts must be non-empty")
        if batch_size is not None and len(items) != batch_size:
            if len(items) == 1:                                         # broadcast a single command across B rollouts
                return items * batch_size
            raise ValueError(f"expected {batch_size} text prompts (or 1 to broadcast), got {len(items)}")
        return items

    def _tokenize(self, strings: list[str], *, add_special_tokens: bool,
                  padding_side: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Tokenize ``strings`` with the requested padding side and move tensors to the model device."""
        device, _ = self._device_and_dtype()
        orig_side = getattr(self.tokenizer, "padding_side", "right")
        try:
            self.tokenizer.padding_side = padding_side
            encoded = self.tokenizer(
                strings,
                padding=True,
                add_special_tokens=add_special_tokens,
                return_tensors="pt",
            )
        finally:                                                        # restore caller's tokenizer state
            self.tokenizer.padding_side = orig_side
        input_ids = encoded["input_ids"].to(device=device)
        attention_mask = encoded["attention_mask"].to(device=device)
        return input_ids, attention_mask

    def _embed_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Look up token embeddings (B, L) -> (B, L, hidden_dim) from ``text_model``."""
        assert self.text_model is not None                              # callers check load_text first
        return self.text_model.get_input_embeddings()(input_ids)

    def _run_text_model(self, inputs_embeds: torch.Tensor,
                        attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the LLM on ``inputs_embeds`` and return ``((B, n_taps, L, hidden_dim), bool_mask)``.

        Shared by ``encode_text`` and ``encode_multimodal`` so both paths run
        the exact same layer extraction logic.
        """
        assert self.text_model is not None
        # Fast path: single tap right at the active model output needs no intermediate hidden-state capture.
        if len(self.text_layers) == 1 and self.text_layers[0] == self.active_text_layers:
            out = self.text_model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                use_cache=False,
                return_dict=True,
            )
            states = out.last_hidden_state.unsqueeze(1)                 # (B, 1, L, hidden_dim)
        else:
            out = self.text_model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                use_cache=False,
                output_hidden_states=True,
                return_dict=True,
            )
            # hidden_states[0] is embed_tokens; hidden_states[k] is the output after layer k (1-indexed).
            states = torch.stack([out.hidden_states[k] for k in self.text_layers], dim=1)  # (B, n_taps, L, hidden_dim)
        return states, attention_mask.to(dtype=torch.bool)

    def _format_multimodal_prompt(self, text: str, n_cam: int) -> str:
        """Build SmolVLM's native visual-first chat template for ``n_cam`` single-tile cameras + ``text``."""
        image_block = f"{FAKE_IMAGE_TOKEN}{GLOBAL_IMAGE_TAG}{IMAGE_TOKEN * self.n_image_tokens}{FAKE_IMAGE_TOKEN}"
        return f"{BOS_TOKEN}User:{image_block * n_cam}{text}{END_OF_UTTERANCE_TOKEN}\nAssistant:"

    def _build_multimodal_inputs(
        self,
        vlm_tokens: torch.Tensor,
        texts: str | Sequence[str],
        *,
        padding_side: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Splice raw projector tokens ``vlm_tokens`` into SmolVLM's chat embeddings for ``texts``.

        Shared by ``encode_multimodal`` and ``generate_from_tokens`` so both
        use the exact same visual-first prompt layout and placeholder scattering.

        Args:
            vlm_tokens: ``(B, 64, 576)`` for 1 camera or ``(B, n_cam, 64, 576)``
                for multi-view cameras, in SmolVLM's raw projector scale.
            texts: one prompt string (broadcast across ``B``) or ``B`` strings.
            padding_side: ``"right"`` for feature extraction, ``"left"`` for
                batched autoregressive generation.

        Returns:
            ``(inputs_embeds: (B, L_seq, hidden_dim), attention_mask: (B, L_seq))``.
        """
        if self.text_model is None:
            raise RuntimeError("text_model is not loaded (load_text=False); construct SmolVLM with load_text=True")
        if vlm_tokens.ndim == 3:                                        # single-camera shorthand: (B, 64, 576)
            vlm_tokens = vlm_tokens.unsqueeze(1)                        # -> (B, 1, 64, 576)
        if vlm_tokens.ndim != 4:
            raise ValueError(f"expected vlm_tokens with shape (B, [n_cam,] {self.n_image_tokens}, {self.hidden_dim}), "
                             f"got {tuple(vlm_tokens.shape)}")
        B, n_cam, n_tok, dim = vlm_tokens.shape
        if n_cam < 1:
            raise ValueError(f"vlm_tokens must have at least 1 camera, got {n_cam}")
        if n_tok != self.n_image_tokens:
            raise ValueError(f"expected {self.n_image_tokens} visual tokens per camera, got {n_tok}")
        if dim != self.hidden_dim:
            raise ValueError(f"expected visual token dim {self.hidden_dim}, got {dim}")

        prompts = [self._format_multimodal_prompt(t, n_cam) for t in self._normalize_texts(texts, batch_size=B)]
        # add_special_tokens=False because _format_multimodal_prompt already opens with BOS_TOKEN (<|im_start|>).
        input_ids, attention_mask = self._tokenize(prompts, add_special_tokens=False, padding_side=padding_side)
        inputs_embeds = self._embed_ids(input_ids)                      # (B, L_seq, hidden_dim)

        image_mask = input_ids == self.image_token_id                   # (B, L_seq) bool: True at every <image> slot
        expected_slots = B * n_cam * self.n_image_tokens
        found_slots = int(image_mask.sum().item())
        if found_slots != expected_slots:                               # tokenizer config mismatch
            raise RuntimeError(f"expected {expected_slots} <image> placeholder tokens (id={self.image_token_id}), "
                               f"found {found_slots}")

        flat_vis = vlm_tokens.reshape(-1, self.hidden_dim).to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
        # masked_scatter replaces all <image> placeholders in row-major order without modifying inputs_embeds in place.
        inputs_embeds = inputs_embeds.masked_scatter(image_mask.unsqueeze(-1), flat_vis)
        return inputs_embeds, attention_mask

    # -------------------------------------------------------------- public API

    @torch.no_grad()
    def encode_images(self, images: torch.Tensor) -> torch.Tensor:
        """Encode raw RGB frames into SmolVLM's projected visual tokens (64 tokens/image, width 576).

        Args:
            images: ``(..., 3, H, W)`` uint8 ``[0, 255]`` or float ``[0, 1]``
                frames (e.g. ``(B, 3, H, W)`` or ``(B, n_cam, 3, H, W)``).

        Returns:
            ``(..., n_image_tokens, hidden_dim)`` = ``(..., 64, 576)`` raw
            projector outputs in SmolLM2's input embedding space.
        """
        if self.vision_model is None or self.connector is None:
            raise RuntimeError("vision_model is not loaded (load_vision=False); construct SmolVLM with load_vision=True")
        device, dtype = self._device_and_dtype()
        x = preprocess_smolvlm_images(images, image_size=self.image_size)  # (..., 3, 512, 512) in [-1, 1]
        lead = x.shape[:-3]                                                # e.g. (B,) or (B, n_cam)
        flat = x.reshape(-1, 3, self.image_size, self.image_size).to(device=device, dtype=dtype)
        # Call vision_model + connector directly (avoiding get_image_features' all-zero image drop on blackouts).
        vision_out = self.vision_model(pixel_values=flat, return_dict=True)
        tokens = self.connector(vision_out.last_hidden_state)              # (N, 64, 576)
        return tokens.reshape(*lead, self.n_image_tokens, self.hidden_dim)

    @torch.no_grad()
    def encode_text(self, texts: str | Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode goal strings into cached text features ``G_llm`` at ``cfg.text_layers``.

        Args:
            texts: one goal string or a batch of ``B`` goal strings.

        Returns:
            ``(G_llm: (B, n_taps, L_g, hidden_dim), attention_mask: (B, L_g) bool)``
            where ``True`` marks real tokens and ``False`` marks right-padding.
        """
        if self.text_model is None:
            raise RuntimeError("text_model is not loaded (load_text=False); construct SmolVLM with load_text=True")
        strings = self._normalize_texts(texts)
        input_ids, attention_mask = self._tokenize(strings, add_special_tokens=True, padding_side="right")
        inputs_embeds = self._embed_ids(input_ids)                      # (B, L_g, hidden_dim)
        return self._run_text_model(inputs_embeds, attention_mask)

    @torch.no_grad()
    def encode_multimodal(self, vlm_tokens: torch.Tensor,
                          texts: str | Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Run SmolVLM on ``[vlm_tokens, texts]`` and return ``H_vlm`` at ``cfg.text_layers``.

        Args:
            vlm_tokens: ``(B, 64, 576)`` or ``(B, n_cam, 64, 576)`` visual
                tokens in SmolVLM's **raw projector scale** (un-standardized
                ``D_vis(K)`` or direct ``encode_images`` output).
            texts: one prompt string (broadcast across ``B``) or ``B`` strings.

        Returns:
            ``(H_vlm: (B, n_taps, L_seq, hidden_dim), attention_mask: (B, L_seq) bool)``.
        """
        inputs_embeds, attention_mask = self._build_multimodal_inputs(vlm_tokens, texts, padding_side="right")
        return self._run_text_model(inputs_embeds, attention_mask)

    @torch.no_grad()
    def generate_from_tokens(
        self,
        vlm_tokens: torch.Tensor,
        texts: str | Sequence[str],
        *,
        max_new_tokens: int = 64,
        do_sample: bool = False,
    ) -> list[str]:
        """Generate text replies directly from ``vlm_tokens`` and ``texts`` (Stage-1 VQA decode probe).

        Requires ``cfg.load_lm_head=True`` (which keeps all LLM layers + final
        RMSNorm + LM head loaded without affecting ``text_layers`` taps).

        Args:
            vlm_tokens: ``(B, 64, 576)`` or ``(B, n_cam, 64, 576)`` visual
                tokens in SmolVLM's raw projector scale.
            texts: one question string (broadcast across ``B``) or ``B`` strings.
            max_new_tokens: maximum assistant tokens to generate.
            do_sample: greedy decoding when False (default), sampling when True.

        Returns:
            List of ``B`` decoded assistant reply strings.
        """
        if self.lm_model is None:
            raise RuntimeError("lm_model is not loaded; construct SmolVLM with load_lm_head=True")
        inputs_embeds, attention_mask = self._build_multimodal_inputs(vlm_tokens, texts, padding_side="left")

        eos_ids = []                                                    # stop on <end_of_utterance> and tokenizer.eos_token_id
        eou_id = self.tokenizer.convert_tokens_to_ids(END_OF_UTTERANCE_TOKEN)
        if isinstance(eou_id, int) and eou_id >= 0:
            eos_ids.append(eou_id)
        if self.tokenizer.eos_token_id is not None and self.tokenizer.eos_token_id not in eos_ids:
            eos_ids.append(int(self.tokenizer.eos_token_id))
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else (eos_ids[0] if eos_ids else 0)

        generated_ids = self.lm_model.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            eos_token_id=eos_ids if eos_ids else None,
            pad_token_id=pad_id,
        )
        replies = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        return [r.strip() for r in replies]


# ------------------------------------------------------------------------- CLI


def _load_image_tensor(path: str) -> torch.Tensor:
    """Load an image file from disk as a ``(3, H, W)`` uint8 RGB tensor."""
    import numpy as np
    from PIL import Image

    arr = np.array(Image.open(path).convert("RGB"), copy=True)          # (H, W, 3) uint8, writable for torch.from_numpy
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()          # (3, H, W) uint8


def main(argv: Sequence[str] | None = None) -> None:
    """Smoke-test SmolVLM on one or more local images and a text prompt."""
    defaults = SmolVLMConfig()                                          # read single-source defaults from SmolVLMConfig
    parser = argparse.ArgumentParser(description="Smoke-test keeper.encoders.smolvlm on image(s) + text.")
    parser.add_argument("--image", action="append", required=True, help="Path to an RGB image (pass multiple times for multi-view).")
    parser.add_argument("--prompt", required=True, help="Question or task instruction.")
    parser.add_argument("--model-id", default=defaults.model_id, help="HuggingFace model ID.")
    parser.add_argument("--text-layers", nargs="+", type=int, default=list(defaults.text_layers),
                        help="1-indexed LLM layer(s) to tap (e.g. --text-layers 15 or --text-layers 8 15).")
    parser.add_argument("--no-generate", action="store_true", help="Skip lm_head/generation and physically truncate to max(text_layers).")
    parser.add_argument("--max-new-tokens", type=int, default=64, help="Max reply tokens when generating.")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"), help="Target device.")
    args = parser.parse_args(argv)

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    cfg = SmolVLMConfig(
        model_id=args.model_id,
        text_layers=args.text_layers,
        load_vision=True,
        load_text=True,
        load_lm_head=not args.no_generate,
    )

    print(f"[smolvlm] loading {cfg.model_id} on {device} (text_layers={cfg.text_layers}, load_lm_head={cfg.load_lm_head})")
    vlm = SmolVLM.from_config(cfg).to(device)

    # Encode each image individually so input files with different resolutions still work cleanly.
    imgs = [_load_image_tensor(p) for p in args.image]
    tokens = torch.stack([vlm.encode_images(img.unsqueeze(0)).squeeze(0) for img in imgs], dim=0).unsqueeze(0)  # (1, n_cam, 64, 576)
    g_llm, g_mask = vlm.encode_text(args.prompt)                        # (1, n_taps, L_g, 576)
    h_vlm, h_mask = vlm.encode_multimodal(tokens, args.prompt)          # (1, n_taps, L_seq, 576)

    print(f"[smolvlm] encode_images     : shape={tuple(tokens.shape)}, mean={tokens.float().mean().item():.4f}, std={tokens.float().std().item():.4f}")
    print(f"[smolvlm] encode_text       : shape={tuple(g_llm.shape)}, valid_tokens={int(g_mask.sum().item())}, taps={list(vlm.text_layers)} (active={vlm.active_text_layers}/{vlm.full_text_layers})")
    print(f"[smolvlm] encode_multimodal : shape={tuple(h_vlm.shape)}, valid_tokens={int(h_mask.sum().item())}, taps={list(vlm.text_layers)} (active={vlm.active_text_layers}/{vlm.full_text_layers})")

    if cfg.load_lm_head:
        reply = vlm.generate_from_tokens(tokens, args.prompt, max_new_tokens=args.max_new_tokens)[0]
        print(f"[smolvlm] reply             : {reply}")


if __name__ == "__main__":  # run as `uv run python -m keeper.encoders.smolvlm --image ... --prompt ...`
    main()
