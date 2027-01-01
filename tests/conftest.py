"""Shared offline CPU pytest fixtures for KEEPER (zero network downloads)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from keeper.encoders.smolvlm.model import (
    BOS_TOKEN,
    END_OF_UTTERANCE_TOKEN,
    FAKE_IMAGE_TOKEN,
    GLOBAL_IMAGE_TAG,
    IMAGE_TOKEN,
)


class FakeSmolVLMTokenizer:
    """Minimal word/special-token tokenizer mimicking SmolVLM-256M's special tokens for offline CPU tests.

    Knows SmolVLM's exact special markers (``<|im_start|>``, ``<|im_end|>``,
    ``<fake_token_around_image>``, ``<global-img>``, ``<image>``,
    ``<end_of_utterance>``) and maps arbitrary words deterministically into a
    small vocabulary so tests never touch HuggingFace Hub.
    """

    def __init__(self, vocab_size: int = 64):
        """Initialize fixed special token IDs and deterministic word hashing."""
        self.vocab_size = vocab_size
        self.padding_side = "right"
        self._special = {
            "<|im_end|>": 0,
            BOS_TOKEN: 1,
            FAKE_IMAGE_TOKEN: 2,
            GLOBAL_IMAGE_TAG: 3,
            IMAGE_TOKEN: 4,
            END_OF_UTTERANCE_TOKEN: 5,
        }
        self._id_to_word = {
            0: "",
            1: "",
            2: "",
            3: "",
            4: "",
            5: "",
            6: "gripper",
            7: "bowl",
            8: "plate",
            9: "red",
            10: "yes",
        }
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 5

    def convert_tokens_to_ids(self, token: str) -> int:
        """Map a special token string to its integer ID (or -1 if unknown)."""
        return self._special.get(token, -1)

    def _encode_one(self, text: str, add_special_tokens: bool) -> list[int]:
        """Split ``text`` into special-token and whitespace word IDs."""
        # Pad special tokens with spaces so naive splitting isolates every marker cleanly.
        s = text
        for tok in self._special:
            s = s.replace(tok, f" {tok} ")
        ids = [self.bos_token_id] if add_special_tokens else []
        for piece in s.split():
            if piece in self._special:
                ids.append(self._special[piece])
            else:
                # Deterministic ID in [6, vocab_size - 1] outside special-token range.
                ids.append(6 + (sum(ord(c) for c in piece) % (self.vocab_size - 6)))
        return ids

    def __call__(self, texts: list[str], *, padding: bool = True,
                 add_special_tokens: bool = True, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        """Tokenize and pad a batch of strings, honoring ``self.padding_side``."""
        seqs = [self._encode_one(t, add_special_tokens=add_special_tokens) for t in texts]
        max_len = max(len(s) for s in seqs)
        padded_ids, masks = [], []
        for s in seqs:
            pad = max_len - len(s)
            if self.padding_side == "left":
                padded_ids.append([self.pad_token_id] * pad + s)
                masks.append([0] * pad + [1] * len(s))
            else:
                padded_ids.append(s + [self.pad_token_id] * pad)
                masks.append([1] * len(s) + [0] * pad)
        return {
            "input_ids": torch.tensor(padded_ids, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
        }

    def batch_decode(self, token_ids: torch.Tensor, skip_special_tokens: bool = True) -> list[str]:
        """Decode generated token IDs into readable toy words."""
        special_ids = set(self._special.values())
        out = []
        for row in token_ids.tolist():
            words = []
            for tid in row:
                if skip_special_tokens and tid in special_ids:
                    continue
                words.append(self._id_to_word.get(tid, f"tok{tid}"))
            out.append(" ".join(words))
        return out


class _FakeVisionModel(nn.Module):
    """Patch-averaging SigLIP stand-in: (N, 3, H, W) -> (N, (H/P)*(W/P), d_vis)."""

    def __init__(self, patch_size: int, hidden_size: int):
        """Build a strided conv mimicking patchify + vision transformer."""
        super().__init__()
        self.proj = nn.Conv2d(3, hidden_size, kernel_size=patch_size, stride=patch_size)

    def forward(self, pixel_values: torch.Tensor, return_dict: bool = True) -> SimpleNamespace:
        """Return ``last_hidden_state`` of shape ``(N, n_raw_patches, d_vis)``."""
        y = self.proj(pixel_values)                                     # (N, d_vis, gh, gw)
        y = y.flatten(2).transpose(1, 2)                                # (N, gh * gw, d_vis)
        return SimpleNamespace(last_hidden_state=y)


class _FakeConnector(nn.Module):
    """Pixel-shuffle + linear stand-in matching Idefics3Connector's ``scale_factor`` compression."""

    def __init__(self, vision_dim: int, text_dim: int, scale_factor: int):
        """Build the bias-free projection after ``scale_factor x scale_factor`` pooling."""
        super().__init__()
        self.scale_factor = scale_factor
        self.proj = nn.Linear(vision_dim * (scale_factor ** 2), text_dim, bias=False)

    def forward(self, image_hidden_states: torch.Tensor) -> torch.Tensor:
        """(N, S, d_vis) -> (N, S // scale_factor^2, d_text)."""
        b, s, d = image_hidden_states.shape
        g = int(s ** 0.5)
        sf = self.scale_factor
        x = image_hidden_states.view(b, g, g, d)
        x = x.view(b, g // sf, sf, g // sf, sf, d).permute(0, 1, 3, 2, 4, 5)
        x = x.reshape(b, (g // sf) ** 2, d * (sf ** 2))
        return self.proj(x)


class _FakeCausalLayer(nn.Module):
    """Lightweight causal residual block so later tokens genuinely attend to earlier visual tokens."""

    def __init__(self, hidden_size: int):
        """Build a causal mean-mix projection with a residual skip."""
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Causal masked prefix mean + linear residual update: ``(B, L, D) -> (B, L, D)``."""
        mask = attention_mask.to(dtype=x.dtype).unsqueeze(-1)           # (B, L, 1)
        valid_x = self.norm(x) * mask                                   # zero out padded positions
        # Causal average over all valid tokens at positions <= i.
        denom = mask.cumsum(dim=1).clamp(min=1.0)                       # (B, L, 1)
        causal_ctx = valid_x.cumsum(dim=1) / denom                      # (B, L, D)
        return x + 0.1 * torch.tanh(self.proj(causal_ctx)) * mask


class _FakeTextModel(nn.Module):
    """Tiny LlamaModel stand-in exposing ``embed_tokens``, ``layers``, ``norm``, and ``config``."""

    def __init__(self, vocab_size: int, hidden_size: int, num_hidden_layers: int):
        """Build token embeddings, ``num_hidden_layers`` causal layers, and a non-unit final RMSNorm."""
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size, num_hidden_layers=num_hidden_layers)
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList([_FakeCausalLayer(hidden_size) for _ in range(num_hidden_layers)])
        self.norm: nn.Module = nn.RMSNorm(hidden_size, eps=1e-6)
        # Non-unit gain makes skipping vs. applying the final RMSNorm clearly observable in tests.
        with torch.no_grad():
            self.norm.weight.fill_(2.5)

    def get_input_embeddings(self) -> nn.Embedding:
        """Return ``embed_tokens`` (matching HF ``PreTrainedModel``)."""
        return self.embed_tokens

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
        output_hidden_states: bool = False,
        return_dict: bool = True,
    ) -> SimpleNamespace:
        """Run ``layers[:config.num_hidden_layers]`` followed by ``self.norm``.

        When ``output_hidden_states=True``, returns a tuple matching HF
        ``LlamaModel``: index 0 is ``inputs_embeds``, indices ``1..N-1`` are
        raw post-layer outputs, and index ``N`` is the post-``self.norm`` output.
        """
        if attention_mask is None:
            attention_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=inputs_embeds.device)
        x = inputs_embeds
        all_states = (x,) if output_hidden_states else None
        active = self.layers[: self.config.num_hidden_layers]
        for idx, layer in enumerate(active):
            x = layer(x, attention_mask)
            if output_hidden_states and idx < len(active) - 1:          # intermediate layers are pre-final-norm
                all_states = (*all_states, x)
        x = self.norm(x)
        if output_hidden_states:                                        # final entry matches last_hidden_state (post-norm)
            all_states = (*all_states, x)
        return SimpleNamespace(last_hidden_state=x, hidden_states=all_states)


class FakeSmolVLMBackbone(nn.Module):
    """Lightweight offline stand-in matching HuggingFace ``Idefics3ForConditionalGeneration`` internals."""

    def __init__(
        self,
        *,
        image_size: int = 32,
        patch_size: int = 4,
        scale_factor: int = 2,
        vision_dim: int = 24,
        hidden_size: int = 16,
        num_hidden_layers: int = 6,
        vocab_size: int = 64,
        image_token_id: int = 4,
    ):
        """Build matching ``config``, ``model.{vision_model,connector,text_model}``, and ``lm_head``."""
        super().__init__()
        self.config = SimpleNamespace(
            vision_config=SimpleNamespace(image_size=image_size, patch_size=patch_size, hidden_size=vision_dim),
            text_config=SimpleNamespace(hidden_size=hidden_size, num_hidden_layers=num_hidden_layers, vocab_size=vocab_size),
            scale_factor=scale_factor,
            image_token_id=image_token_id,
        )
        self.model = nn.Module()
        self.model.vision_model = _FakeVisionModel(patch_size=patch_size, hidden_size=vision_dim)
        self.model.connector = _FakeConnector(vision_dim=vision_dim, text_dim=hidden_size, scale_factor=scale_factor)
        self.model.text_model = _FakeTextModel(vocab_size=vocab_size, hidden_size=hidden_size, num_hidden_layers=num_hidden_layers)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def generate(
        self,
        *,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        max_new_tokens: int = 8,
        do_sample: bool = False,
        eos_token_id: list[int] | int | None = None,
        pad_token_id: int = 0,
    ) -> torch.Tensor:
        """Greedy-decode ``max_new_tokens`` from ``inputs_embeds`` (returning new token IDs only, matching HF)."""
        embeds = inputs_embeds
        mask = attention_mask
        generated = []
        eos_set = set(eos_token_id) if isinstance(eos_token_id, list) else ({eos_token_id} if eos_token_id is not None else set())
        for _ in range(max_new_tokens):
            hidden = self.model.text_model(inputs_embeds=embeds, attention_mask=mask).last_hidden_state
            logits = self.lm_head(hidden[:, -1, :])                     # (B, vocab_size) from final prompt/gen position
            # Keep toy outputs in the printable word range [6, vocab_size - 1] so replies are non-empty.
            next_id = 6 + logits[:, 6:].argmax(dim=-1)                  # (B,)
            generated.append(next_id)
            if eos_set and all(int(i) in eos_set for i in next_id.tolist()):
                break
            next_emb = self.model.text_model.embed_tokens(next_id).unsqueeze(1)  # (B, 1, D)
            embeds = torch.cat([embeds, next_emb], dim=1)
            mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
        return torch.stack(generated, dim=1)                            # (B, new_len)


@pytest.fixture
def fake_smolvlm_parts():
    """Return a deterministic ``(FakeSmolVLMBackbone, FakeSmolVLMTokenizer)`` pair for offline tests."""
    torch.manual_seed(0)
    return FakeSmolVLMBackbone(), FakeSmolVLMTokenizer()


def make_fake_libero(
    root,
    *,
    suites: dict[str, list[str]] | None = None,
    demos_per_task: int = 3,
    n_steps: int = 24,
    img_size: int = 32,
    noop_steps: tuple[int, ...] = (0, 5, 6),
):
    """Write a tiny LIBERO-layout HDF5 dataset on disk for offline CPU tests.

    Frames encode a clear orientation marker in raw OpenGL (upside-down) layout:
    the **bottom-left** pixel block in raw HDF5 is bright red ``(255, 0, 0)``,
    so after a pure vertical flip (``orient_libero_frame``) it moves to the
    **top-left** (upright and un-mirrored).
    """
    import json
    from pathlib import Path
    import h5py
    import numpy as np

    root_path = Path(root)
    if suites is None:
        suites = {
            "libero_spatial": [
                "KITCHEN_SCENE1_pick_up_the_black_bowl_demo.hdf5",
                "KITCHEN_SCENE2_put_the_bowl_on_the_plate_demo.hdf5",
            ],
            "libero_10": [
                "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it_demo.hdf5",
            ],
        }

    rng = np.random.default_rng(0)
    for suite, filenames in suites.items():
        suite_dir = root_path / suite
        suite_dir.mkdir(parents=True, exist_ok=True)
        for fname in filenames:
            path = suite_dir / fname
            stem = fname.removesuffix("_demo.hdf5")
            instr = stem.split("_SCENE", 1)[-1].split("_", 1)[-1].replace("_", " ")
            with h5py.File(path, "w") as f:
                data_grp = f.create_group("data")
                data_grp.attrs["problem_info"] = json.dumps({"language_instruction": instr})
                for d_idx in range(demos_per_task):
                    dgrp = data_grp.create_group(f"demo_{d_idx}")
                    # Actions: smooth random deltas in [-0.8, 0.8] + binary gripper in {-1.0, +1.0}.
                    actions = rng.uniform(-0.8, 0.8, size=(n_steps, 7)).astype(np.float32)
                    actions[:, 6] = np.where(np.arange(n_steps) < n_steps // 2, -1.0, 1.0)
                    for t_noop in noop_steps:
                        if 0 <= t_noop < n_steps:
                            actions[t_noop, :6] = 0.0
                            if t_noop > 0:
                                actions[t_noop, 6] = actions[t_noop - 1, 6]

                    dgrp.create_dataset("actions", data=actions)
                    dones = np.zeros((n_steps,), dtype=np.int64)
                    dones[-1] = 1
                    dgrp.create_dataset("dones", data=dones)
                    rewards = np.zeros((n_steps,), dtype=np.float32)
                    rewards[-1] = 1.0
                    dgrp.create_dataset("rewards", data=rewards)
                    dgrp.create_dataset("states", data=rng.normal(size=(n_steps, 20)).astype(np.float64))

                    obs = dgrp.create_group("obs")
                    obs.create_dataset("ee_pos", data=rng.normal(scale=0.2, size=(n_steps, 3)).astype(np.float32))
                    obs.create_dataset("ee_ori", data=rng.normal(scale=0.5, size=(n_steps, 3)).astype(np.float32))
                    obs.create_dataset("gripper_states", data=rng.uniform(0.0, 0.04, size=(n_steps, 2)).astype(np.float32))
                    obs.create_dataset("joint_states", data=rng.normal(scale=1.0, size=(n_steps, 7)).astype(np.float32))

                    for cam_key, base_val in (("agentview_rgb", 40), ("eye_in_hand_rgb", 90)):
                        frames = np.full((n_steps, img_size, img_size, 3), base_val, dtype=np.uint8)
                        # Vary intensity slightly with time step so distinct frames have distinct tokens.
                        frames[:, :, :, 2] = (base_val + np.arange(n_steps)[:, None, None] * 5) % 256
                        # Bottom-left marker in raw OpenGL layout -> moves to top-left after pure vertical flip.
                        frames[:, -6:, :6, :] = np.array([255, 0, 0], dtype=np.uint8)
                        # Bottom-right marker -> moves to top-right (proves no horizontal mirror!).
                        frames[:, -6:, -6:, :] = np.array([0, 255, 0], dtype=np.uint8)
                        obs.create_dataset(cam_key, data=frames)
    return root_path


@pytest.fixture
def fake_libero(tmp_path):
    """Create a tiny multi-suite LIBERO HDF5 directory under ``tmp_path`` for offline tests."""
    return make_fake_libero(tmp_path / "libero")

