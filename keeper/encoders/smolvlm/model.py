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
    # Validate input rank, RGB channel axis, and target spatial resolution eagerly.
    if images.ndim < 4:                                                 # need at least (B, C, H, W)
        raise ValueError(f"expected images with shape (..., 3, H, W), got {tuple(images.shape)}")
    if images.shape[-3] != 3:                                           # RGB channels live on the -3 axis
        raise ValueError(f"expected 3 RGB channels at dim -3, got {images.shape[-3]}")
    if image_size < 1:                                                  # spatial target must be positive
        raise ValueError(f"image_size must be >= 1; got {image_size}")

    # Convert uint8 [0, 255] or floating-point [0, 1] frames into float32 in [0, 1].
    if images.dtype == torch.uint8:                                     # [0, 255] uint8 -> [0, 1] float32
        x = images.to(dtype=torch.float32) / 255.0                      # scale byte pixels to unit range
    elif images.is_floating_point():                                    # caller already supplies [0, 1] floats
        x = images.to(dtype=torch.float32)                              # promote bf16/fp16 to fp32 for accurate resize
    else:
        raise ValueError(f"expected uint8 [0, 255] or float [0, 1] images, got dtype {images.dtype}")

    # Flatten leading dims, bilinearly resize to a square single-tile grid, and normalize to [-1, 1].
    lead = x.shape[:-3]                                                 # leading dims, e.g. (B,) or (B, n_cam)
    h, w = x.shape[-2], x.shape[-1]                                     # incoming spatial height and width in pixels
    flat = x.reshape(-1, 3, h, w)                                       # (N, 3, H, W) 4D view required by F.interpolate
    if (h, w) != (image_size, image_size):                              # resize only when frame size differs from target
        flat = F.interpolate(flat, size=(image_size, image_size), mode="bilinear", align_corners=False, antialias=True)  # anti-aliased resize
    flat = (flat - 0.5) / 0.5                                           # [0, 1] -> [-1, 1] matching HF mean=0.5, std=0.5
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
        self.cfg = SmolVLMConfig() if cfg is None else cfg              # fall back to dataclass config when omitted
        self.model_id = self.cfg.model_id                               # remembered for reference / logging

        # Load pretrained HF weights and tokenizer unless offline test doubles were injected.
        if backbone is None:                                            # standard path: HF cache (downloads on first use)
            from transformers import AutoModelForImageTextToText, AutoTokenizer  # lazy: avoid import cost until needed

            backbone = AutoModelForImageTextToText.from_pretrained(self.cfg.model_id)  # full Idefics3/SmolVLM model
            if self.cfg.load_text and tokenizer is None:                # tokenizer only needed when LLM paths are active
                tokenizer = AutoTokenizer.from_pretrained(self.cfg.model_id)           # matching chat/BPE tokenizer

        # Accept either a raw tokenizer or a HuggingFace Processor carrying `.tokenizer`.
        self.tokenizer = getattr(tokenizer, "tokenizer", tokenizer)     # unwrap Processor -> Tokenizer if needed
        if self.cfg.load_text and self.tokenizer is None:               # fail loudly when text path has no tokenizer
            raise ValueError("tokenizer must be provided when backbone is injected and load_text=True")

        # Read architectural sizes from the model config (512, 16, 4 -> 64 tokens of width 576 on SmolVLM-256M).
        model_cfg = backbone.config                                     # top-level HF model config
        vision_cfg = model_cfg.vision_config                            # SigLIP vision tower config
        text_cfg = model_cfg.text_config                                # SmolLM2 text backbone config
        self.image_size = int(vision_cfg.image_size)                    # 512 px square single-tile input
        self.patch_size = int(vision_cfg.patch_size)                    # 16 px -> 32 x 32 = 1024 raw patches
        self.scale_factor = int(model_cfg.scale_factor)                 # 4x4 pixel shuffle downsampling factor
        patches_per_side = self.image_size // self.patch_size           # 32 patches along each spatial axis
        self.n_image_tokens = (patches_per_side // self.scale_factor) ** 2  # (32 / 4)^2 = 64 projector tokens per camera
        self.hidden_dim = int(text_cfg.hidden_size)                     # 576 for SmolVLM-256M
        self.visual_dim = self.hidden_dim                               # projector outputs live in LLM input embedding space
        self.text_dim = self.hidden_dim                                 # text_model hidden states width
        self.image_token_id = int(model_cfg.image_token_id)             # token ID of <image> placeholder (49190)
        self.full_text_layers = int(text_cfg.num_hidden_layers)         # total transformer blocks in the full LLM (30)

        # Keep only the vision submodules requested by cfg.load_vision so text-only callers save VRAM.
        inner = backbone.model                                          # Idefics3Model / SmolVLMModel holding submodules
        self.vision_model: nn.Module | None = inner.vision_model if self.cfg.load_vision else None  # SigLIP encoder
        self.connector: nn.Module | None = inner.connector if self.cfg.load_vision else None        # pixel-shuffle projector

        # Keep the LLM backbone and physically drop unused upper layers when full-depth generation is disabled.
        if self.cfg.load_text:
            self.text_layers: tuple[int, ...] = tuple(self.cfg.text_layers)  # 1-indexed layers to tap
            max_tap = self.text_layers[-1]                              # text_layers is validated strictly increasing
            if max_tap > self.full_text_layers:                         # guard against tapping past the end of the LLM
                raise ValueError(f"smolvlm.text_layers max ({max_tap}) exceeds backbone depth ({self.full_text_layers})")
            text_model = inner.text_model                               # SmolLM2 (LlamaModel) stack
            if self.cfg.load_lm_head:                                   # retain all layers + final norm for VQA generation
                self.active_text_layers = self.full_text_layers         # full 30-layer depth stays resident
            else:                                                       # physical truncation in memory only (HF cache untouched)
                self.active_text_layers = max_tap                       # only run up through the deepest tapped layer
                if max_tap < self.full_text_layers:                     # prune unused upper layers to save VRAM and compute
                    text_model.layers = nn.ModuleList(list(text_model.layers)[:max_tap])  # drop layers[max_tap:]
                    text_model.config.num_hidden_layers = max_tap       # keep HF config consistent with truncated ModuleList
                    text_model.norm = nn.Identity()                     # raw hidden_states[max_tap], no layer-30 RMSNorm mismatch
            self.text_model: nn.Module | None = text_model              # active LLM module for encode_text / encode_multimodal
        else:
            self.text_layers = ()                                       # no LLM layers active in vision-only mode
            self.active_text_layers = 0                                 # zero active LLM blocks
            self.text_model = None                                      # drop LLM weights from this wrapper

        # Retain the outer CausalLM wrapper only when VQA text generation is requested.
        if self.cfg.load_lm_head:                                       # keep outer CausalLM wrapper for .generate()
            if not self.cfg.load_vision:                                # free unused vision weights inside inner model
                inner.vision_model = None                               # release SigLIP parameters
                inner.connector = None                                  # release projector parameters
            self.lm_model: nn.Module | None = backbone                  # full model with lm_head for generate_from_tokens
        else:
            self.lm_model = None                                        # drop lm_head when only hidden-state taps are needed

        # Freeze every retained parameter and lock the wrapper in eval mode.
        for p in self.parameters():                                     # prevent gradients and optimizer state on frozen VLM
            p.requires_grad_(False)
        super().train(False)                                            # disable dropout/eval-sensitive ops permanently

    @classmethod
    def from_config(
        cls,
        cfg: SmolVLMConfig | Mapping[str, Any],
        *,
        backbone: nn.Module | None = None,
        tokenizer: Any | None = None,
    ) -> "SmolVLM":
        """Build ``SmolVLM`` from a ``SmolVLMConfig`` or mapping, failing loudly on unknown keys or bad types."""
        if isinstance(cfg, SmolVLMConfig):                              # already validated by SmolVLMConfig.__post_init__
            return cls(cfg, backbone=backbone, tokenizer=tokenizer)
        # Merge onto the dataclass schema: unknown keys raise ConfigKeyError, bad types ValidationError.
        resolved = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(SmolVLMConfig), dict(cfg)))  # strict schema check
        return cls(resolved, backbone=backbone, tokenizer=tokenizer)    # instantiate from validated SmolVLMConfig

    @property
    def n_taps(self) -> int:
        """Number of LLM layers returned along axis 1 by ``encode_text`` and ``encode_multimodal``."""
        return len(self.text_layers)                                    # 0 when load_text=False, else len(text_layers)

    def train(self, mode: bool = True) -> "SmolVLM":
        """Ignore ``mode``: SmolVLM stays in eval mode even when a parent model trains."""
        return super().train(False)                                     # keep frozen backbone locked in eval mode

    # ---------------------------------------------------------- shared helpers

    def _device_and_dtype(self) -> tuple[torch.device, torch.dtype]:
        """Device and dtype of the active retained weights."""
        for p in self.parameters():                                     # inspect the first retained parameter
            return p.device, p.dtype
        return torch.device("cpu"), torch.float32                       # fallback if a test disables every submodule

    def _normalize_texts(self, texts: str | Sequence[str], batch_size: int | None = None) -> list[str]:
        """Convert one string or a sequence of strings into a ``batch_size``-length list."""
        if isinstance(texts, str):                                      # single prompt string: broadcast to batch_size
            return [texts] * (1 if batch_size is None else batch_size)
        items = list(texts)                                             # materialize arbitrary Sequence into a list
        if not items:                                                   # reject empty prompt sequences eagerly
            raise ValueError("texts must be non-empty")
        if batch_size is not None and len(items) != batch_size:         # validate batch alignment when batch_size is given
            if len(items) == 1:                                         # broadcast a single command across B rollouts
                return items * batch_size
            raise ValueError(f"expected {batch_size} text prompts (or 1 to broadcast), got {len(items)}")
        return items                                                    # list of B prompt strings

    def _tokenize(self, strings: list[str], *, add_special_tokens: bool,
                  padding_side: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Tokenize ``strings`` with the requested padding side and move tensors to the model device."""
        # Temporarily set padding_side (right for encoding, left for generation) and always restore it afterward.
        device, _ = self._device_and_dtype()                            # target device matching retained LLM weights
        orig_side = getattr(self.tokenizer, "padding_side", "right")    # remember caller's padding_side to restore later
        try:
            self.tokenizer.padding_side = padding_side                  # right-pad for taps, left-pad for batched .generate()
            encoded = self.tokenizer(
                strings,                                                # batch of B strings
                padding=True,                                           # pad to longest sequence in this batch -> (B, L)
                add_special_tokens=add_special_tokens,                  # False when prompt already starts with BOS_TOKEN
                return_tensors="pt",                                    # return PyTorch LongTensors
            )
        finally:                                                        # restore caller's tokenizer state even on error
            self.tokenizer.padding_side = orig_side
        input_ids = encoded["input_ids"].to(device=device)              # (B, L) int64 token IDs on model device
        attention_mask = encoded["attention_mask"].to(device=device)    # (B, L) int64 mask (1 = real token, 0 = pad)
        return input_ids, attention_mask

    def _embed_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Look up token embeddings (B, L) -> (B, L, hidden_dim) from ``text_model``."""
        assert self.text_model is not None                              # callers check load_text first
        return self.text_model.get_input_embeddings()(input_ids)        # (B, L) -> (B, L, hidden_dim)

    def _run_text_model(self, inputs_embeds: torch.Tensor,
                        attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the LLM on ``inputs_embeds`` and return ``((B, n_taps, L, hidden_dim), bool_mask)``.

        Shared by ``encode_text`` and ``encode_multimodal`` so both paths run
        the exact same layer extraction logic.
        """
        assert self.text_model is not None                              # callers guarantee load_text=True before entering
        # Fast path: single tap right at the active model output needs no intermediate hidden-state capture.
        if len(self.text_layers) == 1 and self.text_layers[0] == self.active_text_layers:
            out = self.text_model(
                inputs_embeds=inputs_embeds,                            # (B, L, hidden_dim) text or spliced multimodal embeds
                attention_mask=attention_mask,                          # (B, L) 1/0 padding mask
                use_cache=False,                                        # no KV cache needed for single-pass feature extraction
                return_dict=True,                                       # structured output with .last_hidden_state
            )
            states = out.last_hidden_state.unsqueeze(1)                 # (B, L, hidden_dim) -> (B, 1, L, hidden_dim)
        else:
            # Multi-tap or intermediate-layer tap (e.g. full-depth lm_head loaded): capture every layer's hidden state.
            out = self.text_model(
                inputs_embeds=inputs_embeds,                            # (B, L, hidden_dim)
                attention_mask=attention_mask,                          # (B, L)
                use_cache=False,                                        # skip KV-cache allocations
                output_hidden_states=True,                              # return tuple of (embed + layer_1 .. layer_N) states
                return_dict=True,
            )
            # hidden_states[0] is embed_tokens; hidden_states[k] is the output after layer k (1-indexed).
            states = torch.stack([out.hidden_states[k] for k in self.text_layers], dim=1)  # (B, n_taps, L, hidden_dim)
        return states, attention_mask.to(dtype=torch.bool)              # (B, n_taps, L, hidden_dim), (B, L) bool mask

    def _format_multimodal_prompt(self, text: str, n_cam: int) -> str:
        """Build SmolVLM's native visual-first chat template for ``n_cam`` single-tile cameras + ``text``."""
        image_block = f"{FAKE_IMAGE_TOKEN}{GLOBAL_IMAGE_TAG}{IMAGE_TOKEN * self.n_image_tokens}{FAKE_IMAGE_TOKEN}"  # 64 <image> slots per camera
        return f"{BOS_TOKEN}User:{image_block * n_cam}{text}{END_OF_UTTERANCE_TOKEN}\nAssistant:"  # visual-first chat turn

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
        # Validate visual token rank/dimensions and normalize single-camera inputs to 4D (B, n_cam, 64, 576).
        if self.text_model is None:                                     # fail loudly if LLM was not loaded
            raise RuntimeError("text_model is not loaded (load_text=False); construct SmolVLM with load_text=True")
        if vlm_tokens.ndim == 3:                                        # single-camera shorthand: (B, n_image_tokens, hidden_dim)
            vlm_tokens = vlm_tokens.unsqueeze(1)                        # -> (B, 1, n_image_tokens, hidden_dim)
        if vlm_tokens.ndim != 4:                                        # reject unexpected ranks before unpacking
            raise ValueError(f"expected vlm_tokens with shape (B, [n_cam,] {self.n_image_tokens}, {self.hidden_dim}), "
                             f"got {tuple(vlm_tokens.shape)}")
        B, n_cam, n_tok, dim = vlm_tokens.shape                         # batch size, cameras, visual tokens/cam, projector width
        if n_cam < 1:                                                   # must supply at least one camera view
            raise ValueError(f"vlm_tokens must have at least 1 camera, got {n_cam}")
        if n_tok != self.n_image_tokens:                                # must match <image> placeholder count per camera
            raise ValueError(f"expected {self.n_image_tokens} visual tokens per camera, got {n_tok}")
        if dim != self.hidden_dim:                                      # visual tokens must live in SmolLM2's input embedding width
            raise ValueError(f"expected visual token dim {self.hidden_dim}, got {dim}")

        # Format visual-first chat prompts, tokenize them, and embed the text + placeholder tokens.
        prompts = [self._format_multimodal_prompt(t, n_cam) for t in self._normalize_texts(texts, batch_size=B)]  # B chat strings
        # add_special_tokens=False because _format_multimodal_prompt already opens with BOS_TOKEN (<|im_start|>).
        input_ids, attention_mask = self._tokenize(prompts, add_special_tokens=False, padding_side=padding_side)  # (B, L_seq)
        inputs_embeds = self._embed_ids(input_ids)                      # (B, L_seq, hidden_dim) text + placeholder embeddings

        # Verify every <image> placeholder tokenized cleanly, then scatter raw projector tokens into those slots.
        image_mask = input_ids == self.image_token_id                   # (B, L_seq) bool: True at every <image> slot
        expected_slots = B * n_cam * self.n_image_tokens                # exact total visual token slots across the batch
        found_slots = int(image_mask.sum().item())                      # count tokenized <image> slots
        if found_slots != expected_slots:                               # catch tokenizer/image_token_id mismatch loudly
            raise RuntimeError(f"expected {expected_slots} <image> placeholder tokens (id={self.image_token_id}), "
                               f"found {found_slots}")

        flat_vis = vlm_tokens.reshape(-1, self.hidden_dim).to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)  # (B*n_cam*64, hidden_dim)
        # masked_scatter replaces all <image> placeholders in row-major order without modifying inputs_embeds in place.
        inputs_embeds = inputs_embeds.masked_scatter(image_mask.unsqueeze(-1), flat_vis)  # (B, L_seq, hidden_dim) spliced sequence
        return inputs_embeds, attention_mask                            # ready for _run_text_model or lm_model.generate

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
        if self.vision_model is None or self.connector is None:         # fail loudly if vision tower was pruned
            raise RuntimeError("vision_model is not loaded (load_vision=False); construct SmolVLM with load_vision=True")

        # Resize/normalize RGB frames to [-1, 1], flatten leading dims, and run SigLIP + pixel-shuffle connector.
        device, dtype = self._device_and_dtype()                        # active vision weight device and dtype
        x = preprocess_smolvlm_images(images, image_size=self.image_size)  # (..., 3, 512, 512) float32 in [-1, 1]
        lead = x.shape[:-3]                                             # preserve arbitrary leading dims, e.g. (B, n_cam)
        flat = x.reshape(-1, 3, self.image_size, self.image_size).to(device=device, dtype=dtype)  # (N, 3, 512, 512)
        # Call vision_model + connector directly (avoiding get_image_features' all-zero image drop on blackouts).
        vision_out = self.vision_model(pixel_values=flat, return_dict=True)  # SigLIP patch features: (N, 1024, 768)
        tokens = self.connector(vision_out.last_hidden_state)           # 4x4 pixel shuffle + Linear -> (N, 64, 576) raw projector scale
        return tokens.reshape(*lead, self.n_image_tokens, self.hidden_dim)  # (..., 64, 576) in raw projector scale

    @torch.no_grad()
    def encode_text(self, texts: str | Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode goal strings into cached text features ``G_llm`` at ``cfg.text_layers``.

        Args:
            texts: one goal string or a batch of ``B`` goal strings.

        Returns:
            ``(G_llm: (B, n_taps, L_g, hidden_dim), attention_mask: (B, L_g) bool)``
            where ``True`` marks real tokens and ``False`` marks right-padding.
        """
        if self.text_model is None:                                     # fail loudly if LLM was not loaded
            raise RuntimeError("text_model is not loaded (load_text=False); construct SmolVLM with load_text=True")
        strings = self._normalize_texts(texts)                          # coerce single string or sequence to list[str]
        input_ids, attention_mask = self._tokenize(strings, add_special_tokens=True, padding_side="right")  # (B, L_g) right-padded
        inputs_embeds = self._embed_ids(input_ids)                      # (B, L_g, hidden_dim) token embeddings
        return self._run_text_model(inputs_embeds, attention_mask)      # ((B, n_taps, L_g, hidden_dim), (B, L_g) bool)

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
        inputs_embeds, attention_mask = self._build_multimodal_inputs(vlm_tokens, texts, padding_side="right")  # splice raw projector tokens
        return self._run_text_model(inputs_embeds, attention_mask)      # ((B, n_taps, L_seq, hidden_dim), (B, L_seq) bool)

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
        if self.lm_model is None:                                       # generation requires full depth + lm_head
            raise RuntimeError("lm_model is not loaded; construct SmolVLM with load_lm_head=True")

        # Build left-padded multimodal embeddings (keeps prompt ends aligned right before generation) and gather stop IDs.
        inputs_embeds, attention_mask = self._build_multimodal_inputs(vlm_tokens, texts, padding_side="left")  # (B, L_seq, hidden_dim)

        eos_ids = []                                                    # stop on <end_of_utterance> and tokenizer.eos_token_id
        eou_id = self.tokenizer.convert_tokens_to_ids(END_OF_UTTERANCE_TOKEN)  # chat-turn terminator ID
        if isinstance(eou_id, int) and eou_id >= 0:                     # include <end_of_utterance> when present in vocab
            eos_ids.append(eou_id)
        if self.tokenizer.eos_token_id is not None and self.tokenizer.eos_token_id not in eos_ids:  # also stop on standard EOS
            eos_ids.append(int(self.tokenizer.eos_token_id))
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else (eos_ids[0] if eos_ids else 0)  # safe pad ID

        # Run autoregressive decoding directly from spliced embeddings and decode the generated assistant replies.
        generated_ids = self.lm_model.generate(
            inputs_embeds=inputs_embeds,                                # (B, L_seq, hidden_dim) spliced visual + prompt embeddings
            attention_mask=attention_mask,                              # (B, L_seq) left-padded attention mask
            max_new_tokens=max_new_tokens,                              # cap reply length
            do_sample=do_sample,                                        # greedy decoding when False, sampling when True
            eos_token_id=eos_ids if eos_ids else None,                  # stop tokens for assistant turn completion
            pad_token_id=pad_id,                                        # explicit pad ID avoids HF generate warnings
        )
        replies = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)  # token IDs -> human-readable strings
        return [r.strip() for r in replies]                             # trim leading/trailing whitespace per reply


# ------------------------------------------------------------------------- CLI


def _load_image_tensor(path: str) -> torch.Tensor:
    """Load an image file from disk as a ``(3, H, W)`` uint8 RGB tensor."""
    import numpy as np                                                  # lazy: CLI-only helper
    from PIL import Image                                               # lazy: avoid PIL dependency at library import

    arr = np.array(Image.open(path).convert("RGB"), copy=True)          # (H, W, 3) uint8, writable copy for torch.from_numpy
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()          # (3, H, W) uint8 channels-first tensor


def main(argv: Sequence[str] | None = None) -> None:
    """Smoke-test SmolVLM on one or more local images and a text prompt."""
    # Parse CLI arguments using SmolVLMConfig as the single source of default values.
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
    args = parser.parse_args(argv)                                      # parse CLI flags (or test argv)

    # Resolve compute device, instantiate frozen SmolVLM, and run vision/text/multimodal checks.
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    cfg = SmolVLMConfig(
        model_id=args.model_id,                                         # HF repo ID or local path
        text_layers=args.text_layers,                                   # 1-indexed LLM layer taps
        load_vision=True,                                               # load SigLIP + connector for image encoding
        load_text=True,                                                 # load SmolLM2 for text/multimodal encoding
        load_lm_head=not args.no_generate,                              # keep full depth + lm_head unless --no-generate
    )

    print(f"[smolvlm] loading {cfg.model_id} on {device} (text_layers={cfg.text_layers}, load_lm_head={cfg.load_lm_head})")
    vlm = SmolVLM.from_config(cfg).to(device)                           # load frozen model and place on target device

    # Encode each image individually so input files with different resolutions still work cleanly.
    imgs = [_load_image_tensor(p) for p in args.image]                  # list of (3, H_i, W_i) uint8 tensors
    tokens = torch.stack([vlm.encode_images(img.unsqueeze(0)).squeeze(0) for img in imgs], dim=0).unsqueeze(0)  # (1, n_cam, 64, 576)
    g_llm, g_mask = vlm.encode_text(args.prompt)                        # (1, n_taps, L_g, 576), (1, L_g) bool
    h_vlm, h_mask = vlm.encode_multimodal(tokens, args.prompt)          # (1, n_taps, L_seq, 576), (1, L_seq) bool

    # Print shape, scale, and active-depth diagnostics, followed by an optional VQA reply.
    print(f"[smolvlm] encode_images     : shape={tuple(tokens.shape)}, mean={tokens.float().mean().item():.4f}, std={tokens.float().std().item():.4f}")
    print(f"[smolvlm] encode_text       : shape={tuple(g_llm.shape)}, valid_tokens={int(g_mask.sum().item())}, taps={list(vlm.text_layers)} (active={vlm.active_text_layers}/{vlm.full_text_layers})")
    print(f"[smolvlm] encode_multimodal : shape={tuple(h_vlm.shape)}, valid_tokens={int(h_mask.sum().item())}, taps={list(vlm.text_layers)} (active={vlm.active_text_layers}/{vlm.full_text_layers})")

    if cfg.load_lm_head:                                                # run VQA decode probe when lm_head is loaded
        reply = vlm.generate_from_tokens(tokens, args.prompt, max_new_tokens=args.max_new_tokens)[0]  # single-batch reply
        print(f"[smolvlm] reply             : {reply}")


if __name__ == "__main__":  # run as `uv run python -m keeper.encoders.smolvlm --image ... --prompt ...`
    main()
