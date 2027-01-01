"""Task-agnostic Stage-1 WorldModel for KEEPER (see docs/keeper_architecture.md & docs/keeper_training.md).

Composes the predict-correct filter and task-agnostic grounding decoders:

- ``K_init``: learned initial belief table ``(1, n_K, d_K)``, projected onto
  ``K_norm`` and refined ``init_belief_steps`` times by C on O_0.
- ``slot_emb``: learned input-side slot anchor ``(1, n_K, d_K)`` added at the
  transformer inputs of P, C, and R (never inside the residual skip before
  ``K_norm``).
- ``predictor`` (P): rolls K forward one chunk step ``(K_t, a_t) -> K_hat_{t+1}``.
- ``corrector`` (C, containing multi-view readout R): corrects P's prediction
  from real multi-view observations ``(K_hat_{t+1}, O_{t+1}) -> (K_{t+1}, delta_K, z)``.
- ``proprio_readout`` (D_prop): reads normalized proprioception from K.
- ``decoder`` (D_vis): decodes all cameras' standardized VLM visual tokens from K.
- ``vlm_mean`` / ``vlm_std``: registered float32 buffers synced from
  ``DatasetStats`` so ``decode_visual_raw(K)`` un-standardizes back to the
  frozen VLM's exact raw projector scale.

The frozen ``VLMEncoder`` is optional (``load_encoder=False`` for fast cached
Stage-1 training, loaded lazily via ``keeper.registry.build_encoder`` when
encoding raw RGB frames). All frozen encoder weights are excluded from
``trainable_state_dict()``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf
import torch
import torch.nn.functional as F
from torch import nn

from keeper.data.stats import DatasetStats
from keeper.encoders.base import VLMEncoder
from keeper.models.blocks import K_coord_scale, K_dist_tau, K_var_gamma
from keeper.registry import build_encoder

from .config import WorldModelConfig
from .corrector import Corrector
from .decoder import MultiViewDecoder
from .predictor import Predictor
from .proprio import ProprioReadout


@dataclass
class Belief:
    """KEEPER's persistent latent belief state: indexed knowledge tokens ``K`` of shape ``(B, n_K, d_K)``."""

    K: torch.Tensor                                               # (B, n_K, d_K) indexed knowledge tokens on K_norm's manifold
    extras: dict[str, Any] = field(default_factory=dict)          # optional diagnostics (delta_K, z_obs, z_glob, attention maps)

    def __len__(self) -> int:
        """Batch size B of this belief."""
        return int(self.K.shape[0])                               # batch dimension B of the belief tensor

    def expand_one(self, index: int, n: int) -> "Belief":
        """Repeat batch element ``index`` ``n`` times as a zero-copy view (for parallel planning rollouts)."""
        return Belief(K=self.K[index : index + 1].expand(n, -1, -1))  # (1, n_K, d_K) -> (n, n_K, d_K) zero-copy view for n rollouts

    def select(self, indices: torch.Tensor) -> "Belief":
        """Gather batch elements by 1D integer tensor ``indices``."""
        return Belief(K=self.K[indices])                          # (len(indices), n_K, d_K) gathered subset of beliefs


@dataclass
class SampledBeliefs:
    """Flattened batch of closed-loop ``K`` and open-loop ``K_hat`` states extracted from a frozen ``WorldModel``.

    Consumed by Stage-2/3 policy and value trainers so both heads train on the
    exact same 50/50 mix of filtered and imagined states without duplicating
    world-model rollout logic.
    """

    K: torch.Tensor                                               # (N, n_K, d_K) sampled belief states (closed or open)
    K_next: torch.Tensor                                          # (N, n_K, d_K) next-step belief states (for TD / AWR)
    action: torch.Tensor                                          # (N, frameskip, action_dim) normalized target chunk at K
    progress: torch.Tensor                                        # (N,) float32 normalized task progress in [0, 1]
    step_index: torch.Tensor                                      # (N,) int64 raw env step index at K
    episode_length: torch.Tensor                                  # (N,) int64 usable episode length
    success: torch.Tensor                                         # (N,) float32 episode success indicator (1.0 or 0.0)
    is_open: torch.Tensor                                         # (N,) bool: True for open-loop K_hat, False for closed K
    prompts: list[str]                                            # length N natural-language goal prompts
    tasks: list[str]                                              # length N canonical task IDs (for cross-task negatives)
    outcomes: list[str]                                           # length N episode outcome tags ("demo", "online_*")


class WorldModel(nn.Module):
    """Task-agnostic predict-correct world model for KEEPER (Stage 1 & Stage 3a).

    Args:
        cfg: ``WorldModelConfig`` dataclass (defaults to ``WorldModelConfig()``).
        encoder: optional pre-built frozen ``VLMEncoder`` (tests inject a lightweight
            fake encoder; runtime ``KeeperAgent`` injects one shared VLM).
        load_encoder: override ``cfg.load_encoder`` when explicitly passed.
    """

    CONFIG_CLS = WorldModelConfig                                         # schema dataclass used by config/registry loaders

    def __init__(
        self,
        cfg: WorldModelConfig | None = None,
        *,
        encoder: VLMEncoder | None = None,
        load_encoder: bool | None = None,
    ):
        """Build K_init, slot_emb, P, C (with R), D_prop, D_vis, and VLM scale buffers from ``cfg``."""
        super().__init__()
        self.cfg = cfg = WorldModelConfig() if cfg is None else cfg       # store typed config (instantiate default schema if omitted)
        self._fused_optimizer = False                                     # toggled by configure_perf() when CUDA fused AdamW is enabled

        # Optionally load the frozen VLM vision tower when encoding raw RGB frames instead of cached tokens.
        use_enc = cfg.load_encoder if load_encoder is None else load_encoder  # explicit kwarg overrides cfg.load_encoder
        if encoder is None and use_enc:                                   # skip loading if caller injected an encoder or trains on cached tokens
            enc_cfg: dict[str, Any] = {                                   # Stage-1 world model only needs vision tokens (no text head)
                "name": cfg.encoder_name,                                 # plugin package name under keeper/encoders/
                "load_vision": True,                                      # load frozen vision backbone + projector
                "load_text": False,                                       # skip text backbone to save VRAM during Stage-1
            }
            if cfg.encoder_model_id is not None:                          # forward custom HuggingFace ID or local checkpoint path
                enc_cfg["model_id"] = cfg.encoder_model_id                # overrides the encoder plugin's built-in model_id
            encoder = build_encoder(enc_cfg)                              # build frozen VLMEncoder plugin via registry
        self.encoder: VLMEncoder | None = encoder                         # optional frozen encoder; excluded from trainable_state_dict()

        # Indexed knowledge slots: learned initial table K_init + input-side slot anchor slot_emb (0 weight decay).
        self.K_init = nn.Parameter(torch.randn(1, cfg.n_K, cfg.d_K))            # (1, n_K, d_K) raw initial table projected onto K_norm at t=0
        self.slot_emb = nn.Parameter(torch.randn(1, cfg.n_K, cfg.d_K) * 0.02)   # (1, n_K, d_K) input-only slot anchor (never inside residual skip)

        # Build the task-agnostic predict-correct filter: dynamics predictor P and multi-view corrector C (containing R).
        self.predictor = Predictor(                                       # P: (K_t, a_t, slot_emb) -> K_hat_{t+1}
            d_K=cfg.d_K,
            n_A=cfg.predictor.n_A,
            d_a=cfg.model_action_dim,
            depth=cfg.predictor.depth,
            n_heads=cfg.predictor.n_heads,
            norm=cfg.K_norm,
            hidden_ratio=cfg.predictor.hidden_ratio,
            dropout=cfg.predictor.dropout,
            noise_scale=cfg.predictor.noise_scale,
            qk_norm=cfg.qk_norm,
        )
        self.corrector = Corrector(                                       # C: (K_hat_{t+1}, O_{t+1}, slot_emb) -> (K_{t+1}, delta_K, z)
            d_obs=cfg.perception.d_obs,
            n_glob=cfg.perception.n_glob,
            d_K=cfg.d_K,
            n_heads_perception=cfg.perception.n_heads,
            num_cameras=cfg.num_cameras,
            n_patches=cfg.n_image_tokens,
            d_pos=cfg.perception.d_pos,
            d_viz=cfg.visual_dim,
            n_proprio=cfg.perception.n_proprio,
            d_proprio=cfg.proprio_dim,
            depth=cfg.corrector.depth,
            n_heads_corrector=cfg.corrector.n_heads,
            norm=cfg.K_norm,
            hidden_ratio=cfg.corrector.hidden_ratio,
            dropout=cfg.corrector.dropout,
            noise_scale=cfg.corrector.noise_scale,
            qk_norm=cfg.qk_norm,
        )

        # Build the task-agnostic grounding heads: proprioception readout D_prop and multi-view visual decoder D_vis.
        self.proprio_readout = ProprioReadout(                            # D_prop: K -> z-scored proprioception vector
            d_prop=cfg.proprio_readout.d_prop,
            depth=cfg.proprio_readout.depth,
            n_heads=cfg.proprio_readout.n_heads,
            d_K=cfg.d_K,
            d_proprio=cfg.proprio_dim,
            hidden_ratio=cfg.proprio_readout.hidden_ratio,
            dropout=cfg.proprio_readout.dropout,
            qk_norm=cfg.qk_norm,
        )
        self.decoder = MultiViewDecoder(                                  # D_vis: K -> dataset-standardized multi-view VLM tokens
            d_dec=cfg.decoder.d_dec,
            depth=cfg.decoder.depth,
            n_heads=cfg.decoder.n_heads,
            d_K=cfg.d_K,
            num_cameras=cfg.num_cameras,
            n_patches=cfg.n_image_tokens,
            d_pos=cfg.decoder.d_pos,
            d_viz=cfg.visual_dim,
            hidden_ratio=cfg.decoder.hidden_ratio,
            dropout=cfg.decoder.dropout,
            qk_norm=cfg.qk_norm,
        )

        # VLM token standardization buffers (saved inside checkpoints so decode_visual_raw works standalone).
        self.register_buffer("vlm_mean", torch.zeros(cfg.visual_dim, dtype=torch.float32))  # (visual_dim,) per-channel raw VLM token mean
        self.register_buffer("vlm_std", torch.ones(cfg.visual_dim, dtype=torch.float32))    # (visual_dim,) per-channel raw VLM token std

        if cfg.checkpoint:                                                # e.g. Stage-3a WM refresh starting from a Stage-1 checkpoint
            from keeper.runs import load_checkpoint                       # lazy import avoids circular dependency with keeper.runs

            load_checkpoint(Path(cfg.checkpoint), self, map_location="cpu")  # restore trainable weights + VLM buffers onto CPU before device move

    @classmethod
    def from_config(cls, cfg: WorldModelConfig | Mapping[str, Any], **kwargs: Any) -> "WorldModel":
        """Build ``WorldModel`` from a ``WorldModelConfig`` or mapping, failing loudly on unknown keys or bad types."""
        if isinstance(cfg, WorldModelConfig):                             # already validated typed dataclass
            return cls(cfg, **kwargs)
        # Merge raw mapping against the structured schema so unknown keys or bad types fail loudly.
        resolved = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(WorldModelConfig), dict(cfg)))  # validated WorldModelConfig
        return cls(resolved, **kwargs)

    def configure_perf(self, perf: Any) -> None:
        """Apply resolved runtime perf settings (fused AdamW and in-place compile of hot transformer stacks)."""
        self._fused_optimizer = bool(perf.fused_optimizer)                # read later by configure_optimizers() when constructing AdamW
        if perf.compile:                                                  # compile the four hot transformer stacks in place
            self.predictor.transformer.compile(mode=perf.compile_mode)        # dynamics self-attention stack (called every rollout step)
            self.corrector.transformer.compile(mode=perf.compile_mode)        # correction self-attention stack (called every closed step)
            self.proprio_readout.transformer.compile(mode=perf.compile_mode)  # proprioception cross-attention stack
            self.decoder.transformer.compile(mode=perf.compile_mode)          # multi-view visual decoder cross-attention stack

    # ---------------------------------------------- VLM scale & observations

    def set_stats(self, stats: DatasetStats) -> None:
        """Copy ``stats.vlm_mean`` and ``stats.vlm_std`` into registered buffers for D_vis standardization."""
        if stats.vlm_mean is None or stats.vlm_std is None:               # keep identity buffers (0 mean, 1 std) if visual stats were not computed
            return
        if stats.vlm_mean.shape != (self.cfg.visual_dim,) or stats.vlm_std.shape != (self.cfg.visual_dim,):  # verify channel width matches model
            raise ValueError(
                f"stats VLM shape ({stats.vlm_mean.shape}, {stats.vlm_std.shape}) does not match "
                f"model.visual_dim={self.cfg.visual_dim}"
            )
        # Copy in place so registered buffer identity and device placement remain unchanged.
        self.vlm_mean.copy_(torch.as_tensor(stats.vlm_mean, dtype=torch.float32, device=self.vlm_mean.device))  # (visual_dim,) float32 mean
        self.vlm_std.copy_(torch.as_tensor(stats.vlm_std, dtype=torch.float32, device=self.vlm_std.device))      # (visual_dim,) float32 std

    def normalize_visual(self, visual_raw: torch.Tensor) -> torch.Tensor:
        """Raw VLM projector tokens -> dataset-standardized targets for ``D_vis`` MSE loss (float32)."""
        return (visual_raw.float() - self.vlm_mean) / self.vlm_std        # float32 z-score so D_vis MSE loss starts near O(1)

    def unnormalize_visual(self, visual_std: torch.Tensor) -> torch.Tensor:
        """Dataset-standardized ``D_vis(K)`` outputs -> raw VLM projector scale for frozen VLM evaluation (float32)."""
        return visual_std.float() * self.vlm_std + self.vlm_mean          # float32 inverse z-score back to raw VLM projector scale

    def _flatten_action(self, action: torch.Tensor) -> torch.Tensor:
        """Accept ``(..., frameskip, action_dim)`` or ``(..., model_action_dim)`` -> ``(..., model_action_dim)``."""
        if action.shape[-1] == self.cfg.model_action_dim:                 # already flattened (..., frameskip * action_dim)
            return action
        if action.ndim >= 2 and action.shape[-2:] == (self.cfg.frameskip, self.cfg.action_dim):  # unflattened chunk (..., frameskip, action_dim)
            return action.flatten(-2, -1)                                 # (..., frameskip * action_dim) flattened chunk for Predictor
        raise ValueError(
            f"expected action trailing shape ({self.cfg.frameskip}, {self.cfg.action_dim}) "
            f"or ({self.cfg.model_action_dim},), got {tuple(action.shape)}"
        )

    def encode_obs(
        self,
        obs: Mapping[str, torch.Tensor],
        *,
        expected_cameras: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Encode window observations into raw-scale VLM tokens ``(B, T, n_cam, n_image_tokens, visual_dim)``.

        Accepts either:
        - Raw RGB frames: ``obs["visual"]`` of shape ``(B, T, n_cam, 3, H, W)`` (6D), encoded by ``self.encoder``;
        - Pre-cached raw tokens: ``obs["visual"]`` of shape ``(B, T, n_cam, n_image_tokens, visual_dim)`` (5D).
        """
        visual = obs["visual"]                                            # either 6D raw RGB frames or 5D pre-cached raw VLM tokens
        if visual.ndim == 6:                                              # (B, T, n_cam, 3, H, W) raw RGB path
            if self.encoder is None:                                      # cannot encode RGB without a loaded VLM vision tower
                raise ValueError(
                    "got raw RGB frames but world_model has no encoder (load_encoder=False); "
                    "pass cached tokens or enable model.load_encoder=True"
                )
            # Flatten batch, time, and camera axes so the frozen VLM encodes every frame in one batched pass.
            B, T, n_cam = visual.shape[:3]                                # batch size, window length, and camera count
            flat = visual.flatten(0, 2)                                   # (B * T * n_cam, 3, H, W)
            tokens = self.encoder.encode_images(flat)                     # (B * T * n_cam, n_image_tokens, visual_dim) raw projector scale
            visual = tokens.reshape(B, T, n_cam, self.cfg.n_image_tokens, self.cfg.visual_dim)  # restore (B, T, n_cam, P, D)
        elif visual.ndim != 5:                                            # reject any rank other than 5D cached tokens or 6D RGB
            raise ValueError(
                f"expected 5D cached tokens (B, T, n_cam, P, D) or 6D RGB (B, T, n_cam, 3, H, W), "
                f"got shape {tuple(visual.shape)}"
            )

        # Validate camera count and VLM token dimensions against model config (or caller's active camera subset).
        target_cams = self.cfg.num_cameras if expected_cameras is None else expected_cameras  # expected camera axis length
        if visual.shape[2] != target_cams:                                # catch camera count mismatch before PerceptionReadout
            raise ValueError(f"expected {target_cams} cameras, got {visual.shape[2]}")
        if visual.shape[3] != self.cfg.n_image_tokens or visual.shape[4] != self.cfg.visual_dim:  # catch encoder/cache geometry mismatch
            raise ValueError(
                f"expected visual tokens ({self.cfg.n_image_tokens}, {self.cfg.visual_dim}), "
                f"got {tuple(visual.shape[3:])}"
            )
        return {"visual": visual, "proprio": obs["proprio"]}              # visual: (B, T, n_cam, P, D) raw scale; proprio: (B, T, d_prop) z-scored

    def _encode_single_obs(
        self,
        obs: Mapping[str, torch.Tensor],
        *,
        camera_indices: Sequence[int] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Single-frame observation with optional time axis 1 -> ``{"visual": (B, n_cam, P, D), "proprio": (B, d_prop)}``."""
        vis = obs["visual"]                                               # single-frame visual tensor (with or without T=1 axis)
        prop = obs["proprio"]                                             # single-frame z-scored proprioception (with or without T=1 axis)
        expected_cams = None if camera_indices is None else len(camera_indices)  # subset length when partial cameras are supplied
        if vis.ndim in (5, 6) and prop.ndim == 3:                         # (B, 1, ...) time-indexed single-frame convention
            if vis.shape[1] != 1 or prop.shape[1] != 1:                   # reject multi-step windows passed to a single-frame filter step
                raise ValueError(
                    f"expected single-frame time axis of length 1; got visual {tuple(vis.shape)} "
                    f"and proprio {tuple(prop.shape)}"
                )
            encoded = self.encode_obs(obs, expected_cameras=expected_cams)  # validate and encode RGB -> raw VLM tokens
            return {"visual": encoded["visual"].squeeze(1), "proprio": encoded["proprio"].squeeze(1)}  # drop T=1 -> (B, n_cam, P, D) & (B, d_prop)
        # Allow direct 4D tokens (B, n_cam, P, D) or 5D RGB (B, n_cam, 3, H, W) alongside 2D proprio (B, d_prop).
        if vis.ndim in (4, 5) and prop.ndim == 2:                         # un-timed single-frame convention used by online env steps
            encoded = self.encode_obs({"visual": vis.unsqueeze(1), "proprio": prop.unsqueeze(1)}, expected_cameras=expected_cams)  # add temporary T=1 axis
            return {"visual": encoded["visual"].squeeze(1), "proprio": encoded["proprio"].squeeze(1)}  # drop T=1 -> (B, n_cam, P, D) & (B, d_prop)
        raise ValueError(f"unsupported single-frame obs shapes: visual={tuple(vis.shape)}, proprio={tuple(prop.shape)}")

    @staticmethod
    def extract_obs(obs: Mapping[str, torch.Tensor], at: int | slice | torch.Tensor) -> dict[str, torch.Tensor]:
        """Index along the time axis (dim=1) of every tensor in ``obs``."""
        return {k: v[:, at] for k, v in obs.items()}                      # slice or gather dim=1 (time) across every observation modality

    # ---------------------------------------------- decoding & readouts

    def read_proprio(self, K: torch.Tensor) -> torch.Tensor:
        """``D_prop(K)``: ``(..., n_K, d_K) -> (..., proprio_dim)`` normalized proprioception."""
        lead = K.shape[:-2]                                               # arbitrary leading batch/time/chunk axes (...)
        pred = self.proprio_readout(K.flatten(0, -3))                     # (N, n_K, d_K) -> (N, proprio_dim) z-scored proprioception
        return pred.unflatten(0, lead)                                    # restore leading axes -> (..., proprio_dim)

    def decode_visual(self, K: torch.Tensor) -> torch.Tensor:
        """``D_vis(K)``: ``(..., n_K, d_K) -> (..., num_cameras, n_image_tokens, visual_dim)`` standardized tokens."""
        lead = K.shape[:-2]                                               # arbitrary leading batch/time/chunk axes (...)
        pred = self.decoder(K.flatten(0, -3))                             # (N, n_K, d_K) -> (N, n_cam, P, visual_dim) standardized tokens
        return pred.unflatten(0, lead)                                    # restore leading axes -> (..., n_cam, P, visual_dim)

    def decode_visual_raw(self, K: torch.Tensor) -> torch.Tensor:
        """``unnorm(D_vis(K))``: raw VLM projector scale ready for frozen ``VLMEncoder.encode_multimodal``."""
        return self.unnormalize_visual(self.decode_visual(K))             # decode standardized tokens then un-standardize to raw VLM projector scale

    def decode(self, belief: Belief, *, raw_visual: bool = False) -> dict[str, torch.Tensor]:
        """Decode both visual tokens and proprioception from ``belief``."""
        vis = self.decode_visual_raw(belief.K) if raw_visual else self.decode_visual(belief.K)  # raw VLM scale for VLM/VQA or standardized for loss
        return {"visual": vis, "proprio": self.read_proprio(belief.K)}    # visual: (B, n_cam, P, D), proprio: (B, d_prop)

    # ---------------------------------------------- step-by-step filter

    def _init_K(
        self,
        obs_0: Mapping[str, torch.Tensor],
        *,
        camera_indices: Sequence[int] | None = None,
    ) -> torch.Tensor:
        """Initialize ``K_0`` from learned ``K_init`` projected onto ``K_norm`` and refined by C on O_0."""
        B = obs_0["proprio"].shape[0]                                     # batch size from initial observation
        # Project learned K_init onto K_norm for an on-manifold start, then refine with C on O_0.
        K = self.corrector.norm(self.K_init.expand(B, -1, -1))            # (B, n_K, d_K) deterministic on-manifold start
        for _ in range(self.cfg.init_belief_steps):                       # absorb frame 0 via one or more corrector passes
            K, _, _ = self.corrector(K, obs_0, slot_emb=self.slot_emb, camera_indices=camera_indices)  # (B, n_K, d_K) refined belief
        return K

    def init_belief(
        self,
        obs: Mapping[str, torch.Tensor],
        *,
        camera_indices: Sequence[int] | None = None,
    ) -> Belief:
        """First frame -> initial persistent belief ``K_0``."""
        return Belief(K=self._init_K(self._encode_single_obs(obs, camera_indices=camera_indices), camera_indices=camera_indices))  # encode O_0 then initialize K_0

    def predict(self, belief: Belief, action: torch.Tensor) -> Belief:
        """P: ``(K_t, a_t) -> K_hat_{t+1}`` (accepts ``(B, frameskip, d_a)`` or ``(B, model_action_dim)``)."""
        a_flat = self._flatten_action(action)                             # (B, frameskip, d_a) or (B, model_action_dim) -> (B, model_action_dim)
        return Belief(K=self.predictor(belief.K, a_flat, slot_emb=self.slot_emb))  # (B, n_K, d_K) one-step predicted belief K_hat_{t+1}

    def correct(
        self,
        belief: Belief,
        obs: Mapping[str, torch.Tensor] | None,
        *,
        camera_indices: Sequence[int] | None = None,
        record_diagnostics: bool = False,
        return_attn: bool = False,
    ) -> Belief:
        """C: ``(K_hat_{t+1}, O_{t+1}) -> K_{t+1}``. When ``obs is None``, returns ``belief`` unchanged (sensor dropout)."""
        if obs is None:                                                   # missing sensor packet (sensor dropout): P's prediction stands
            return belief
        obs_t = self._encode_single_obs(obs, camera_indices=camera_indices)  # single-frame raw VLM tokens + z-scored proprio
        K, delta_K, z = self.corrector(                                   # apply C: (K_hat, O_t) -> (K_t, residual delta, perception readouts)
            belief.K,
            obs_t,
            slot_emb=self.slot_emb,
            camera_indices=camera_indices,
            return_attn=return_attn,
        )
        if record_diagnostics or return_attn:                             # attach perception readouts and delta_K when caller inspects diagnostics
            return Belief(K=K, extras={"delta_K": delta_K, "z_obs": z["z_obs"], "z_glob": z["z_glob"], "attn": z["attn"]})
        return Belief(K=K)                                                # lightweight belief without diagnostic tensors

    def open_loop_rollout(self, K: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """P alone: ``K (B, n_K, d_K)`` and ``action (B, H, ...)`` -> ``K_hat (B, H, n_K, d_K)``."""
        a_flat = self._flatten_action(action)                             # (B, H, frameskip, d_a) or (B, H, model_action_dim) -> (B, H, model_action_dim)
        K_hats: list[torch.Tensor] = []                                   # collects imagined beliefs K_hat_1 .. K_hat_H
        # Roll P forward autoregressively for H chunk steps without any observation corrections.
        for j in range(a_flat.shape[1]):                                  # step index j = 0 .. H - 1 along the open-loop horizon
            K = self.predictor(K, a_flat[:, j], slot_emb=self.slot_emb)   # (B, n_K, d_K) advance belief with action chunk j
            K_hats.append(K)                                              # store imagined belief K_hat_{j+1}
        return torch.stack(K_hats, dim=1)                                 # (B, H, n_K, d_K) full imagined trajectory

    # ---------------------------------------------- Stage-1 training loss

    @staticmethod
    def token_dist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Paired token MSE in float32: ``(..., n_K, d_K)`` twice -> ``(...)``."""
        return (a.float() - b.float()).pow(2).mean(dim=(-2, -1))          # float32 mean squared error over (n_K, d_K) -> (...)

    def var_floor(self, x: torch.Tensor) -> torch.Tensor:
        """Across-batch std floor in float32 (scaled automatically by ``K_norm``)."""
        if x.shape[0] < 2:                                                # batch variance is undefined for batch size < 2
            return x.new_zeros((), dtype=torch.float32)                   # scalar 0.0 in float32 on x's device
        # Compute across-batch per-coordinate std in float32 and hinge-penalize dimensions falling below gamma.
        xf = x.float()                                                    # cast to float32 so var/sqrt stay accurate under bf16 autocast
        scale = K_coord_scale(self.cfg.K_norm, self.cfg.d_K)              # per-coordinate RMS scale of the active K_norm
        gamma = K_var_gamma(self.cfg.loss.gamma_var, self.cfg.K_norm, self.cfg.d_K)  # norm-scaled std floor
        std = (xf.var(dim=0) + 1e-4 * (scale * scale)).sqrt()             # (..., n_K, d_K) stabilized batch std (eps scaled to K_norm)
        return F.relu(gamma - std).mean()                                 # anti-collapse hinge active only where std < gamma

    def _visual_mse(self, pred_std: torch.Tensor, target_raw: torch.Tensor) -> torch.Tensor:
        """Standardized visual MSE in float32, applying optional per-camera loss weights."""
        target_std = self.normalize_visual(target_raw)                    # (..., n_cam, P, visual_dim) float32 standardized ground truth
        sq_err = (pred_std.float() - target_std).pow(2)                   # (..., n_cam, P, visual_dim) float32 squared error per coordinate
        if self.cfg.loss.camera_weights is None:                          # uniform weighting across all cameras
            return sq_err.mean()                                          # scalar float32 MSE over all cameras, patches, and channels
        # Per-camera weighted mean normalized by sum of camera weights so total scale stays O(1).
        cw = torch.tensor(self.cfg.loss.camera_weights, dtype=torch.float32, device=sq_err.device)  # (n_cam,) float32 camera weights
        per_cam = sq_err.mean(dim=(-2, -1))                               # (..., n_cam) mean squared error per camera view
        return (per_cam * cw).sum(dim=-1).mean() / cw.sum()               # weighted average normalized by total weight

    def loss(self, batch: Mapping[str, Any]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Stage-1 two-stage filter + symmetric ``(init|closed|open) x (pred|corr)`` grounding loss."""
        # Unpack config weights, encode/validate window observations, and verify window length constraints.
        w = self.cfg.loss                                                 # shorthand for WorldModelLossConfig weights and horizon settings
        obs = self.encode_obs(batch["obs"])                               # visual: (B, T, n_cam, P, D) raw scale; proprio: (B, T, d_p) z-scored
        action = self._flatten_action(batch["action"])                    # (B, T, model_action_dim) normalized flattened action chunks
        B, T = action.shape[:2]                                           # batch size B and chunk-spaced window length T
        if T < 2:                                                         # need at least one (t -> t+1) step for predict-correct filtering
            raise ValueError(f"WorldModel.loss needs at least 2 frames per window, got T={T}")
        if w.open_horizon > 0 and T <= w.open_horizon:                    # open-loop rollout of length h needs at least h + 1 frames
            raise ValueError(f"window length T={T} must be > loss.open_horizon ({w.open_horizon})")

        # ---------------------------------------- Stage 1: closed-loop filter
        # Initialize K_0 from frame 0, then roll the predict-correct filter across steps 0 .. T - 2.
        K = self._init_K(self.extract_obs(obs, 0))                        # K_0: (B, n_K, d_K) initialized from K_init and O_0
        Ks = [K]                                                          # collects corrected states K_0 .. K_{T-1}
        K_hats: list[torch.Tensor] = []                                   # collects one-step predictions K_hat_1 .. K_hat_{T-1}
        z_obs_list: list[torch.Tensor] = []                               # collects perception readouts for anti-collapse variance floor
        delta_Ks: list[torch.Tensor] = []                                 # collects raw C residual deltas (pre-noise) for K_rep and logging

        for t in range(T - 1):                                            # step filter from chunk index t to t + 1
            K_hat = self.predictor(K, action[:, t], slot_emb=self.slot_emb)                               # (B, n_K, d_K) predicted K_hat_{t+1}
            K, delta_K, z = self.corrector(K_hat, self.extract_obs(obs, t + 1), slot_emb=self.slot_emb)   # (B, n_K, d_K) corrected K_{t+1}
            Ks.append(K)                                                  # store corrected state K_{t+1} (with train-time noise)
            K_hats.append(K_hat)                                          # store P's one-step prediction for dynamics & pred grounding
            z_obs_list.append(z["z_obs"])                                 # store perception readout for variance regularization
            delta_Ks.append(delta_K)                                      # store noiseless residual delta_K for K_rep below

        K_closed = torch.stack(Ks, dim=1)                                 # (B, T, n_K, d_K) full closed-loop belief trajectory
        K_hat_closed = torch.stack(K_hats, dim=1)                         # (B, T - 1, n_K, d_K) one-step predictions K_hat_1 .. K_hat_{T-1}
        z_obs = torch.stack(z_obs_list, dim=1)                            # (B, T - 1, n_K, d_K) stacked perception readouts
        delta_K_stack = torch.stack(delta_Ks, dim=1)                      # (B, T - 1, n_K, d_K) stacked raw corrector updates

        # Filter consistency losses in float32 with opposite stop-gradients and a per-step tau free-bits floor.
        tau = K_dist_tau(w.tau, self.cfg.K_norm, self.cfg.d_K)            # norm-scaled squared-distance floor below which gradient is zero
        K_rep = self.corrector.norm(K_hat_closed.detach() + delta_K_stack)  # (B, T - 1, n_K, d_K) noiseless C mean with P skip detached
        d_dyn = self.token_dist(K_hat_closed, K_rep.detach())             # (B, T - 1) trains P to match sg(K_rep)
        d_rep = self.token_dist(K_hat_closed.detach(), K_rep)             # (B, T - 1) trains C to keep corrections predictable from sg(K_hat)
        L_closed_dyn = d_dyn.clamp(min=tau).mean()                        # scalar float32 dynamics consistency loss (free-bits clamped)
        L_closed_rep = d_rep.clamp(min=tau).mean()                        # scalar float32 representation consistency loss (free-bits clamped)
        L_var = self.var_floor(K_closed) + self.var_floor(z_obs)          # scalar float32 anti-collapse std floor on beliefs and readouts

        # Grounding on K_0 (init_corr) and K_hat_1..T-1 (closed_pred), plus optional K_1..T-1 (closed_corr); skip unused decoders.
        zero = K_closed.new_zeros((), dtype=torch.float32)                # reusable scalar 0.0 for zero-weighted terms
        L_init_corr_viz = (                                               # ground K_0 visual reconstruction on frame 0
            self._visual_mse(self.decode_visual(K_closed[:, 0]), obs["visual"][:, 0])
            if w.l_init_corr_viz > 0.0 else zero
        )
        L_init_corr_prop = (                                              # ground K_0 proprioception readout on frame 0
            F.mse_loss(self.read_proprio(K_closed[:, 0]).float(), obs["proprio"][:, 0].float())
            if w.l_init_corr_prop > 0.0 else zero
        )
        L_closed_pred_viz = (                                             # ground one-step predicted beliefs K_hat_1..T-1 against visual tokens
            self._visual_mse(self.decode_visual(K_hat_closed), obs["visual"][:, 1:])
            if w.l_closed_pred_viz > 0.0 else zero
        )
        L_closed_pred_prop = (                                            # ground one-step predicted beliefs K_hat_1..T-1 against proprioception
            F.mse_loss(self.read_proprio(K_hat_closed).float(), obs["proprio"][:, 1:].float())
            if w.l_closed_pred_prop > 0.0 else zero
        )
        L_closed_corr_viz = (                                             # optional grounding on corrected states K_1..T-1 (visual)
            self._visual_mse(self.decode_visual(K_closed[:, 1:]), obs["visual"][:, 1:])
            if w.l_closed_corr_viz > 0.0 else zero
        )
        L_closed_corr_prop = (                                            # optional grounding on corrected states K_1..T-1 (proprio)
            F.mse_loss(self.read_proprio(K_closed[:, 1:]).float(), obs["proprio"][:, 1:].float())
            if w.l_closed_corr_prop > 0.0 else zero
        )

        # ---------------------------------------- Stage 2: open-loop rollouts
        if w.open_horizon > 0:                                            # run multi-step open-loop rollouts with P alone when horizon > 0
            # Build strided rollout start indices and their (n_chunks, open_horizon) target frame indices.
            start_idx = torch.arange(0, T - w.open_horizon, w.open_stride, device=K_closed.device)  # (n_chunks,) valid starting frames
            steps = torch.arange(1, w.open_horizon + 1, device=K_closed.device)                     # (open_horizon,) relative step offsets 1 .. H
            target_idx = start_idx[:, None] + steps[None, :]              # (n_chunks, open_horizon) absolute target frame indices
            n_chunks = start_idx.shape[0]                                 # number of overlapping open-loop chunks per window

            # Gather starting beliefs from the closed-loop trajectory and unroll P in parallel across B * n_chunks.
            K_start = K_closed[:, start_idx]                              # (B, n_chunks, n_K, d_K) filtered starting states K_s
            if w.detach_open_start:                                       # ablation toggle: stop open-loop gradients from flowing back into C
                K_start = K_start.detach()                                # detach starting states so only P receives open-loop gradients
            act_open = action[:, target_idx - 1]                          # (B, n_chunks, open_horizon, model_action_dim) actions driving each step
            K_open = self.open_loop_rollout(K_start.flatten(0, 1), act_open.flatten(0, 1)).unflatten(0, (B, n_chunks))  # (B, n_chunks, H, n_K, d_K)

            # Match imagined open-loop states to detached closed-loop C means and ground decoded future observations.
            K_open_target = K_rep[:, target_idx - 1].detach()             # (B, n_chunks, H, n_K, d_K) detached future targets (offset -1: K_rep starts at t=1)
            L_open_match = self.token_dist(K_open, K_open_target).clamp(min=tau).mean()  # scalar float32 multi-step latent consistency loss

            obs_open = self.extract_obs(obs, target_idx)                  # visual: (B, n_chunks, H, n_cam, P, D), proprio: (B, n_chunks, H, d_p)
            L_open_pred_viz = (                                           # ground imagined multi-step beliefs against future visual tokens
                self._visual_mse(self.decode_visual(K_open), obs_open["visual"])
                if w.l_open_pred_viz > 0.0 else zero
            )
            L_open_pred_prop = (                                          # ground imagined multi-step beliefs against future proprioception
                F.mse_loss(self.read_proprio(K_open).float(), obs_open["proprio"].float())
                if w.l_open_pred_prop > 0.0 else zero
            )
        else:
            L_open_match = zero                                           # open-loop latent matching disabled when open_horizon == 0
            L_open_pred_viz = zero                                        # skip open-loop visual grounding
            L_open_pred_prop = zero                                       # skip open-loop proprio grounding

        # Combine weighted filter consistency, anti-collapse, and grounding losses into one float32 scalar.
        total = (
            w.l_closed_dyn       * L_closed_dyn       +                   # one-step dynamics match (trains P)
            w.l_closed_rep       * L_closed_rep       +                   # one-step predictability match (trains C)
            w.l_open_match       * L_open_match       +                   # multi-step open-loop latent match (trains P & live K_start)
            w.l_var              * L_var              +                   # batch std anti-collapse regularizer on K and z_obs
            w.l_init_corr_viz    * L_init_corr_viz    +                   # t=0 visual grounding on K_0
            w.l_init_corr_prop   * L_init_corr_prop   +                   # t=0 proprioception grounding on K_0
            w.l_closed_pred_viz  * L_closed_pred_viz  +                   # 1-step predicted visual grounding on K_hat
            w.l_closed_pred_prop * L_closed_pred_prop +                   # 1-step predicted proprio grounding on K_hat
            w.l_closed_corr_viz  * L_closed_corr_viz  +                   # optional corrected visual grounding on K_{1..T-1}
            w.l_closed_corr_prop * L_closed_corr_prop +                   # optional corrected proprio grounding on K_{1..T-1}
            w.l_open_pred_viz    * L_open_pred_viz    +                   # multi-step imagined visual grounding on K_open
            w.l_open_pred_prop   * L_open_pred_prop                       # multi-step imagined proprio grounding on K_open
        )

        # Pack unweighted loss components and filter diagnostics for training/validation logging.
        parts: dict[str, torch.Tensor] = {
            "L_closed_dyn": L_closed_dyn,                                 # clamped one-step dynamics loss
            "L_closed_rep": L_closed_rep,                                 # clamped one-step representation loss
            "L_open_match": L_open_match,                                 # clamped multi-step open-loop latent loss
            "L_var": L_var,                                               # batch std floor penalty
            "L_init_corr_viz": L_init_corr_viz,                           # t=0 standardized visual MSE
            "L_init_corr_prop": L_init_corr_prop,                         # t=0 z-scored proprio MSE
            "L_closed_pred_viz": L_closed_pred_viz,                       # 1-step predicted standardized visual MSE
            "L_closed_pred_prop": L_closed_pred_prop,                     # 1-step predicted z-scored proprio MSE
            "L_open_pred_viz": L_open_pred_viz,                           # multi-step imagined standardized visual MSE
            "L_open_pred_prop": L_open_pred_prop,                         # multi-step imagined z-scored proprio MSE
            "d_dyn": d_dyn.detach().mean(),                               # unclamped mean squared distance between K_hat and K_rep
            "delta_K_norm": delta_K_stack.detach().float().norm(dim=-1).mean(),  # mean per-token L2 norm of C's residual correction
        }
        if w.l_closed_corr_viz > 0.0:                                     # only log optional corrected visual grounding when enabled
            parts["L_closed_corr_viz"] = L_closed_corr_viz                # corrected standardized visual MSE
        if w.l_closed_corr_prop > 0.0:                                    # only log optional corrected proprio grounding when enabled
            parts["L_closed_corr_prop"] = L_closed_corr_prop              # corrected z-scored proprio MSE
        return total, parts

    # ------------------------------------ Stage-2/3 downstream belief helper

    @torch.no_grad()
    def sample_beliefs(
        self,
        batch: Mapping[str, Any],
        *,
        open_horizon: int | None = None,
        open_fraction: float = 0.5,
        samples_per_window: int = 2,
    ) -> SampledBeliefs:
        """Run the frozen filter + open-loop P on ``batch`` to extract a closed/open belief mix.

        Produces ``B * samples_per_window`` belief transitions ``(K, K_next)``
        aligned with ground-truth actions, progress, episode metadata, and
        prompts (docs/keeper_training.md §4: 50% closed-loop ``K`` and 50%
        open-loop ``K_hat`` uniformly over depth ``1 .. open_horizon``).
        """
        if not 0.0 <= open_fraction <= 1.0:                               # probability of drawing an open-loop state must be in [0, 1]
            raise ValueError(f"open_fraction must be in [0, 1]; got {open_fraction}")
        if samples_per_window < 1:                                        # must draw at least one transition per window
            raise ValueError(f"samples_per_window must be >= 1; got {samples_per_window}")

        # Temporarily force eval mode so dropout and manifold noise are disabled while rolling the frozen filter.
        was_training = self.training                                      # save caller's mode so finally restores it
        self.eval()                                                       # deterministic frozen filter + P
        try:
            obs = self.encode_obs(batch["obs"])                           # visual: (B, T, n_cam, P, D) raw scale; proprio: (B, T, d_p) z-scored
            raw_action = batch["action"]                                  # (B, T, frameskip, action_dim) kept unflattened for downstream policy
            a_flat = self._flatten_action(raw_action)                     # (B, T, model_action_dim) flattened chunks for Predictor
            B, T = a_flat.shape[:2]                                       # batch size B and chunk-spaced window length T
            if T < 2:                                                     # need at least one (K_t, K_{t+1}) transition pair
                raise ValueError(f"sample_beliefs needs T >= 2 frames per window, got T={T}")

            # 1. Closed-loop filter across the window: K_0 .. K_{T-1}.
            K = self._init_K(self.extract_obs(obs, 0))                    # (B, n_K, d_K) initial belief K_0 from frame 0
            Ks = [K]                                                      # collects deterministic filtered states K_0 .. K_{T-1}
            for t in range(T - 1):                                        # step predict-correct across frames 1 .. T - 1
                K_hat = self.predictor(K, a_flat[:, t], slot_emb=self.slot_emb)                               # (B, n_K, d_K) predicted K_hat_{t+1}
                K, _, _ = self.corrector(K_hat, self.extract_obs(obs, t + 1), slot_emb=self.slot_emb)         # (B, n_K, d_K) corrected K_{t+1}
                Ks.append(K)                                              # append filtered state K_{t+1}
            K_closed = torch.stack(Ks, dim=1)                             # (B, T, n_K, d_K) full closed-loop trajectory

            # Prepare open-loop depth limit and move per-step / per-episode metadata onto K_closed's device.
            device = K_closed.device                                      # target device for sampled states and index tensors
            max_h = self.cfg.loss.open_horizon if open_horizon is None else int(open_horizon)  # requested max open-loop depth
            # We need K at index t AND K_next at index t + 1, so t <= T - 2 -> max open depth <= T - 2.
            eff_h = min(max_h, max(T - 2, 0))                             # effective max depth guaranteeing a valid K_next at t + 1

            progress = batch["progress"].to(device=device, dtype=torch.float32)       # (B, T) float32 normalized task progress in [0, 1]
            step_indices = batch["step_indices"].to(device=device, dtype=torch.long)  # (B, T) int64 raw env step indices
            ep_lens = batch.get("episode_length")                         # optional (B,) usable episode lengths
            if ep_lens is None:                                           # fallback when omitted: infer lower bound from last step index
                ep_lens = step_indices[:, -1] + 1                         # (B,) int64 minimum implied episode length
            else:
                ep_lens = torch.as_tensor(ep_lens, device=device, dtype=torch.long)   # (B,) int64 on target device
            success = batch.get("success")                                # optional (B,) episode success indicator
            if success is None:                                           # default to 1.0 (successful demo) when omitted
                success = torch.ones((B,), device=device, dtype=torch.float32)        # (B,) float32 all-success vector
            else:
                success = torch.as_tensor(success, device=device, dtype=torch.float32)  # (B,) float32 on target device
            prompts_in = list(batch["prompt"])                            # length B natural-language task instructions
            tasks_in = list(batch["task"])                                # length B canonical task identifiers
            outcomes_in = list(batch.get("outcome", ["demo"] * B))        # length B episode outcome tags

            # Accumulators across samples_per_window draws (concatenated into N = B * samples_per_window).
            K_out: list[torch.Tensor] = []                                # list of (B, n_K, d_K) sampled current beliefs
            K_next_out: list[torch.Tensor] = []                           # list of (B, n_K, d_K) sampled next-step beliefs
            act_out: list[torch.Tensor] = []                              # list of (B, frameskip, action_dim) aligned target chunks
            prog_out: list[torch.Tensor] = []                             # list of (B,) float32 aligned progress values
            step_out: list[torch.Tensor] = []                             # list of (B,) int64 aligned raw env step indices
            len_out: list[torch.Tensor] = []                              # list of (B,) int64 episode lengths
            succ_out: list[torch.Tensor] = []                             # list of (B,) float32 episode success flags
            open_out: list[torch.Tensor] = []                             # list of (B,) bool open-loop vs closed-loop flags
            prompt_out: list[str] = []                                    # flat list of length N goal prompts
            task_out: list[str] = []                                      # flat list of length N task IDs
            outcome_out: list[str] = []                                   # flat list of length N episode outcome tags

            # 2. Draw samples_per_window mixed closed-loop / open-loop (K, K_next) transitions per batch element.
            for _ in range(samples_per_window):                           # independent random draw per batch element
                want_open = (torch.rand(B, device=device) < open_fraction) & (eff_h >= 1)  # (B,) bool: True -> draw open-loop K_hat
                K_sel = torch.empty((B, self.cfg.n_K, self.cfg.d_K), device=device, dtype=K_closed.dtype)  # (B, n_K, d_K) current belief buffer
                K_nxt = torch.empty_like(K_sel)                           # (B, n_K, d_K) next-step belief buffer
                t_sel = torch.empty((B,), device=device, dtype=torch.long)  # (B,) int64 window index t aligned with K_sel

                # Closed-loop samples: uniform t in [0, T - 2], pairing (K_t, K_{t+1}).
                closed_idx = torch.nonzero(~want_open, as_tuple=False).squeeze(-1)  # (n_c,) batch rows assigned closed-loop states
                if closed_idx.numel() > 0:                                # populate closed-loop rows when non-empty
                    tc = torch.randint(0, T - 1, (closed_idx.numel(),), device=device)  # (n_c,) uniform t in [0, T - 2]
                    K_sel[closed_idx] = K_closed[closed_idx, tc]          # (n_c, n_K, d_K) filtered state K_t
                    K_nxt[closed_idx] = K_closed[closed_idx, tc + 1]      # (n_c, n_K, d_K) next filtered state K_{t+1}
                    t_sel[closed_idx] = tc                                # aligned window index t for action/progress gather

                # Open-loop samples: uniform depth h in [1, eff_h], start s in [0, T - 2 - h], roll h + 1 steps.
                open_idx = torch.nonzero(want_open, as_tuple=False).squeeze(-1)  # (n_o,) batch rows assigned imagined states
                if open_idx.numel() > 0:                                  # populate open-loop rows when non-empty
                    n_o = open_idx.numel()                                # number of open-loop rows in this draw
                    depths = torch.randint(1, eff_h + 1, (n_o,), device=device)  # (n_o,) uniform rollout depth h in [1, eff_h]
                    max_starts = (T - 1 - depths).clamp(min=1)            # (n_o,) exclusive upper bound on start s so s + h <= T - 2
                    starts = (torch.rand(n_o, device=device) * max_starts.float()).long()  # (n_o,) uniform start s in [0, T - 2 - h]
                    K_cur = K_closed[open_idx, starts]                    # (n_o, n_K, d_K) filtered starting state K_s
                    # Roll up to max(depths) + 1 steps in one vectorized loop, capturing step h and step h + 1.
                    max_roll = int(depths.max().item()) + 1               # +1 extra step yields imagined K_next at depth h + 1
                    cur_K_list = [K_cur]                                  # trajectory buffer; index h holds depth-h imagined belief
                    for step_k in range(max_roll):                        # unroll P in lockstep across all n_o open-loop rows
                        t_act = (starts + step_k).clamp(max=T - 1)        # (n_o,) action index clamped for shorter-depth rows (unused past h + 1)
                        K_cur = self.predictor(K_cur, a_flat[open_idx, t_act], slot_emb=self.slot_emb)  # (n_o, n_K, d_K) next imagined belief
                        cur_K_list.append(K_cur)                          # append imagined belief at rollout step step_k + 1
                    K_traj = torch.stack(cur_K_list, dim=1)               # (n_o, max_roll + 1, n_K, d_K) imagined trajectories
                    row = torch.arange(n_o, device=device)                # (n_o,) row indices for per-sample depth indexing
                    K_sel[open_idx] = K_traj[row, depths]                 # (n_o, n_K, d_K) imagined belief at depth h
                    K_nxt[open_idx] = K_traj[row, depths + 1]             # (n_o, n_K, d_K) next imagined belief at depth h + 1
                    t_sel[open_idx] = starts + depths                     # (n_o,) window index aligned with K_sel

                # Gather action, progress, and episode metadata aligned with each sampled window index t_sel.
                b_idx = torch.arange(B, device=device)                    # (B,) batch row indices for advanced indexing
                K_out.append(K_sel)                                       # (B, n_K, d_K) current belief draw
                K_next_out.append(K_nxt)                                  # (B, n_K, d_K) next belief draw
                act_out.append(raw_action[b_idx, t_sel])                  # (B, frameskip, action_dim) ground-truth action at t_sel
                prog_out.append(progress[b_idx, t_sel])                   # (B,) float32 progress at t_sel
                step_out.append(step_indices[b_idx, t_sel])               # (B,) int64 raw env step index at t_sel
                len_out.append(ep_lens)                                   # (B,) int64 episode length
                succ_out.append(success)                                  # (B,) float32 episode success flag
                open_out.append(want_open)                                # (B,) bool open-loop indicator
                prompt_out.extend(prompts_in)                             # append B prompts for this draw
                task_out.extend(tasks_in)                                 # append B task IDs for this draw
                outcome_out.extend(outcomes_in)                           # append B outcome tags for this draw

            # Concatenate all draws along dim=0 into N = B * samples_per_window flat transitions.
            return SampledBeliefs(
                K=torch.cat(K_out, dim=0),                                # (N, n_K, d_K) sampled beliefs
                K_next=torch.cat(K_next_out, dim=0),                      # (N, n_K, d_K) next-step beliefs
                action=torch.cat(act_out, dim=0),                         # (N, frameskip, action_dim) normalized target chunks
                progress=torch.cat(prog_out, dim=0),                      # (N,) float32 normalized task progress
                step_index=torch.cat(step_out, dim=0),                    # (N,) int64 raw env step indices
                episode_length=torch.cat(len_out, dim=0),                 # (N,) int64 episode lengths
                success=torch.cat(succ_out, dim=0),                       # (N,) float32 success indicators
                is_open=torch.cat(open_out, dim=0),                       # (N,) bool open-loop flags
                prompts=prompt_out,                                       # length N prompts
                tasks=task_out,                                           # length N task IDs
                outcomes=outcome_out,                                     # length N outcome tags
            )
        finally:
            if was_training:                                              # restore caller's train mode if it was active before sampling
                self.train(True)                                          # re-enable dropout and train-time manifold noise

    # ---------------------------------------------------- framework contract

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        """State dict without the frozen ``encoder`` (keeps ``vlm_mean`` / ``vlm_std`` buffers)."""
        return {k: v for k, v in self.state_dict().items() if not k.startswith("encoder.")}  # drop frozen VLM weights; keep VLM scale buffers

    def train_window(self) -> tuple[int, int]:
        """``(window_len, frameskip)`` requested by ``keeper/train.py``."""
        return self.cfg.loss.window_len, self.cfg.frameskip               # (T, frameskip) consumed by dataset window builder

    def configure_optimizers(self) -> list[torch.optim.Optimizer]:
        """AdamW over trainable parameters; weight decay on linear/conv weights only (0 on biases, norms, embeddings)."""
        # Collect object IDs of linear/conv weight matrices; biases, norms, and learned embeddings get zero decay.
        decay_ids = {                                                     # parameter IDs eligible for weight decay
            id(mod.weight)
            for mod in self.modules()
            if isinstance(mod, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d))
        }
        decay, no_decay = [], []                                          # parameter buckets for the two AdamW param groups
        for p in self.parameters():                                       # partition trainable parameters (skip frozen encoder weights)
            if not p.requires_grad:                                       # frozen parameters (e.g. VLM encoder) are excluded from AdamW
                continue
            (decay if id(p) in decay_ids else no_decay).append(p)         # route weight matrices to decay, everything else to no_decay
        groups = []                                                       # assemble only non-empty param groups for AdamW
        if decay:                                                         # weight-decayed linear and conv weight matrices
            groups.append({"params": decay, "weight_decay": self.cfg.weight_decay})
        if no_decay:                                                      # biases, norms, K_init, slot_emb, cam_emb, and learned queries
            groups.append({"params": no_decay, "weight_decay": 0.0})
        return [torch.optim.AdamW(groups, lr=self.cfg.lr, fused=self._fused_optimizer)]  # single optimizer in list per trainer contract

    def optimization_settings(self) -> dict[str, Any]:
        """Training-loop controls read by ``keeper/train.py``."""
        return {                                                          # training-loop hyperparameters consumed by keeper/train.py
            "grad_clip": self.cfg.grad_clip,                              # max global gradient L2 norm
            "warmup_steps": self.cfg.warmup_steps,                        # linear LR warmup steps
            "lr_schedule": self.cfg.lr_schedule,                          # LR decay schedule name
        }
