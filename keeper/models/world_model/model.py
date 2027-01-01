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

    K: torch.Tensor
    extras: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        """Batch size B of this belief."""
        return int(self.K.shape[0])

    def expand_one(self, index: int, n: int) -> "Belief":
        """Repeat batch element ``index`` ``n`` times as a zero-copy view (for parallel planning rollouts)."""
        return Belief(K=self.K[index : index + 1].expand(n, -1, -1))

    def select(self, indices: torch.Tensor) -> "Belief":
        """Gather batch elements by 1D integer tensor ``indices``."""
        return Belief(K=self.K[indices])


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

    CONFIG_CLS = WorldModelConfig

    def __init__(
        self,
        cfg: WorldModelConfig | None = None,
        *,
        encoder: VLMEncoder | None = None,
        load_encoder: bool | None = None,
    ):
        """Build K_init, slot_emb, P, C (with R), D_prop, D_vis, and VLM scale buffers from ``cfg``."""
        super().__init__()
        self.cfg = cfg = WorldModelConfig() if cfg is None else cfg
        self._fused_optimizer = False                                     # toggled by configure_perf()

        use_enc = cfg.load_encoder if load_encoder is None else load_encoder
        if encoder is None and use_enc:
            enc_cfg: dict[str, Any] = {
                "name": cfg.encoder_name,
                "load_vision": True,
                "load_text": False,
            }
            if cfg.encoder_model_id is not None:
                enc_cfg["model_id"] = cfg.encoder_model_id
            encoder = build_encoder(enc_cfg)
        self.encoder: VLMEncoder | None = encoder                         # excluded from trainable_state_dict()

        # Indexed knowledge slots: learned initial table K_init + input-side slot anchor slot_emb (0 weight decay).
        self.K_init = nn.Parameter(torch.randn(1, cfg.n_K, cfg.d_K))      # projected onto K_norm at episode start
        self.slot_emb = nn.Parameter(torch.randn(1, cfg.n_K, cfg.d_K) * 0.02)

        self.predictor = Predictor(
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
        self.corrector = Corrector(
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
        self.proprio_readout = ProprioReadout(
            d_prop=cfg.proprio_readout.d_prop,
            depth=cfg.proprio_readout.depth,
            n_heads=cfg.proprio_readout.n_heads,
            d_K=cfg.d_K,
            d_proprio=cfg.proprio_dim,
            hidden_ratio=cfg.proprio_readout.hidden_ratio,
            dropout=cfg.proprio_readout.dropout,
            qk_norm=cfg.qk_norm,
        )
        self.decoder = MultiViewDecoder(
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
        self.register_buffer("vlm_mean", torch.zeros(cfg.visual_dim, dtype=torch.float32))
        self.register_buffer("vlm_std", torch.ones(cfg.visual_dim, dtype=torch.float32))

        if cfg.checkpoint:                                                # e.g. Stage-3a WM refresh from Stage-1 checkpoint
            from keeper.runs import load_checkpoint

            load_checkpoint(Path(cfg.checkpoint), self, map_location="cpu")

    @classmethod
    def from_config(cls, cfg: WorldModelConfig | Mapping[str, Any], **kwargs: Any) -> "WorldModel":
        """Build ``WorldModel`` from a ``WorldModelConfig`` or mapping, failing loudly on unknown keys or bad types."""
        if isinstance(cfg, WorldModelConfig):
            return cls(cfg, **kwargs)
        resolved = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(WorldModelConfig), dict(cfg)))
        return cls(resolved, **kwargs)

    def configure_perf(self, perf: Any) -> None:
        """Apply resolved runtime perf settings (fused AdamW and in-place compile of hot transformer stacks)."""
        self._fused_optimizer = bool(perf.fused_optimizer)
        if perf.compile:
            self.predictor.transformer.compile(mode=perf.compile_mode)
            self.corrector.transformer.compile(mode=perf.compile_mode)
            self.proprio_readout.transformer.compile(mode=perf.compile_mode)
            self.decoder.transformer.compile(mode=perf.compile_mode)

    # ---------------------------------------------- VLM scale & observations

    def set_stats(self, stats: DatasetStats) -> None:
        """Copy ``stats.vlm_mean`` and ``stats.vlm_std`` into registered buffers for D_vis standardization."""
        if stats.vlm_mean is None or stats.vlm_std is None:
            return
        if stats.vlm_mean.shape != (self.cfg.visual_dim,) or stats.vlm_std.shape != (self.cfg.visual_dim,):
            raise ValueError(
                f"stats VLM shape ({stats.vlm_mean.shape}, {stats.vlm_std.shape}) does not match "
                f"model.visual_dim={self.cfg.visual_dim}"
            )
        self.vlm_mean.copy_(torch.as_tensor(stats.vlm_mean, dtype=torch.float32, device=self.vlm_mean.device))
        self.vlm_std.copy_(torch.as_tensor(stats.vlm_std, dtype=torch.float32, device=self.vlm_std.device))

    def normalize_visual(self, visual_raw: torch.Tensor) -> torch.Tensor:
        """Raw VLM projector tokens -> dataset-standardized targets for ``D_vis`` MSE loss (float32)."""
        return (visual_raw.float() - self.vlm_mean) / self.vlm_std

    def unnormalize_visual(self, visual_std: torch.Tensor) -> torch.Tensor:
        """Dataset-standardized ``D_vis(K)`` outputs -> raw VLM projector scale for frozen VLM evaluation (float32)."""
        return visual_std.float() * self.vlm_std + self.vlm_mean

    def _flatten_action(self, action: torch.Tensor) -> torch.Tensor:
        """Accept ``(..., frameskip, action_dim)`` or ``(..., model_action_dim)`` -> ``(..., model_action_dim)``."""
        if action.shape[-1] == self.cfg.model_action_dim:
            return action
        if action.ndim >= 2 and action.shape[-2:] == (self.cfg.frameskip, self.cfg.action_dim):
            return action.flatten(-2, -1)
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
        visual = obs["visual"]
        if visual.ndim == 6:                                              # (B, T, n_cam, 3, H, W) raw RGB
            if self.encoder is None:
                raise ValueError(
                    "got raw RGB frames but world_model has no encoder (load_encoder=False); "
                    "pass cached tokens or enable model.load_encoder=True"
                )
            B, T, n_cam = visual.shape[:3]
            flat = visual.flatten(0, 2)                                   # (B * T * n_cam, 3, H, W)
            tokens = self.encoder.encode_images(flat)                     # (B * T * n_cam, n_image_tokens, visual_dim)
            visual = tokens.reshape(B, T, n_cam, self.cfg.n_image_tokens, self.cfg.visual_dim)
        elif visual.ndim != 5:
            raise ValueError(
                f"expected 5D cached tokens (B, T, n_cam, P, D) or 6D RGB (B, T, n_cam, 3, H, W), "
                f"got shape {tuple(visual.shape)}"
            )
        target_cams = self.cfg.num_cameras if expected_cameras is None else expected_cameras
        if visual.shape[2] != target_cams:
            raise ValueError(f"expected {target_cams} cameras, got {visual.shape[2]}")
        if visual.shape[3] != self.cfg.n_image_tokens or visual.shape[4] != self.cfg.visual_dim:
            raise ValueError(
                f"expected visual tokens ({self.cfg.n_image_tokens}, {self.cfg.visual_dim}), "
                f"got {tuple(visual.shape[3:])}"
            )
        return {"visual": visual, "proprio": obs["proprio"]}

    def _encode_single_obs(
        self,
        obs: Mapping[str, torch.Tensor],
        *,
        camera_indices: Sequence[int] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Single-frame observation with optional time axis 1 -> ``{"visual": (B, n_cam, P, D), "proprio": (B, d_prop)}``."""
        vis = obs["visual"]
        prop = obs["proprio"]
        expected_cams = None if camera_indices is None else len(camera_indices)
        if vis.ndim in (5, 6) and prop.ndim == 3:                         # (B, 1, ...) time-indexed convention
            if vis.shape[1] != 1 or prop.shape[1] != 1:
                raise ValueError(
                    f"expected single-frame time axis of length 1; got visual {tuple(vis.shape)} "
                    f"and proprio {tuple(prop.shape)}"
                )
            encoded = self.encode_obs(obs, expected_cameras=expected_cams)
            return {"visual": encoded["visual"].squeeze(1), "proprio": encoded["proprio"].squeeze(1)}
        # Allow direct 4D tokens (B, n_cam, P, D) or 5D RGB (B, n_cam, 3, H, W) alongside 2D proprio (B, d_prop).
        if vis.ndim in (4, 5) and prop.ndim == 2:
            encoded = self.encode_obs({"visual": vis.unsqueeze(1), "proprio": prop.unsqueeze(1)}, expected_cameras=expected_cams)
            return {"visual": encoded["visual"].squeeze(1), "proprio": encoded["proprio"].squeeze(1)}
        raise ValueError(f"unsupported single-frame obs shapes: visual={tuple(vis.shape)}, proprio={tuple(prop.shape)}")

    @staticmethod
    def extract_obs(obs: Mapping[str, torch.Tensor], at: int | slice | torch.Tensor) -> dict[str, torch.Tensor]:
        """Index along the time axis (dim=1) of every tensor in ``obs``."""
        return {k: v[:, at] for k, v in obs.items()}

    # ---------------------------------------------- decoding & readouts

    def read_proprio(self, K: torch.Tensor) -> torch.Tensor:
        """``D_prop(K)``: ``(..., n_K, d_K) -> (..., proprio_dim)`` normalized proprioception."""
        lead = K.shape[:-2]
        pred = self.proprio_readout(K.flatten(0, -3))                     # (N, proprio_dim)
        return pred.unflatten(0, lead)

    def decode_visual(self, K: torch.Tensor) -> torch.Tensor:
        """``D_vis(K)``: ``(..., n_K, d_K) -> (..., num_cameras, n_image_tokens, visual_dim)`` standardized tokens."""
        lead = K.shape[:-2]
        pred = self.decoder(K.flatten(0, -3))                             # (N, n_cam, P, visual_dim)
        return pred.unflatten(0, lead)

    def decode_visual_raw(self, K: torch.Tensor) -> torch.Tensor:
        """``unnorm(D_vis(K))``: raw VLM projector scale ready for frozen ``VLMEncoder.encode_multimodal``."""
        return self.unnormalize_visual(self.decode_visual(K))

    def decode(self, belief: Belief, *, raw_visual: bool = False) -> dict[str, torch.Tensor]:
        """Decode both visual tokens and proprioception from ``belief``."""
        vis = self.decode_visual_raw(belief.K) if raw_visual else self.decode_visual(belief.K)
        return {"visual": vis, "proprio": self.read_proprio(belief.K)}

    # ---------------------------------------------- step-by-step filter

    def _init_K(
        self,
        obs_0: Mapping[str, torch.Tensor],
        *,
        camera_indices: Sequence[int] | None = None,
    ) -> torch.Tensor:
        """Initialize ``K_0`` from learned ``K_init`` projected onto ``K_norm`` and refined by C on O_0."""
        B = obs_0["proprio"].shape[0]
        K = self.corrector.norm(self.K_init.expand(B, -1, -1))            # deterministic on-manifold start (B, n_K, d_K)
        for _ in range(self.cfg.init_belief_steps):
            K, _, _ = self.corrector(K, obs_0, slot_emb=self.slot_emb, camera_indices=camera_indices)
        return K

    def init_belief(
        self,
        obs: Mapping[str, torch.Tensor],
        *,
        camera_indices: Sequence[int] | None = None,
    ) -> Belief:
        """First frame -> initial persistent belief ``K_0``."""
        return Belief(K=self._init_K(self._encode_single_obs(obs, camera_indices=camera_indices), camera_indices=camera_indices))

    def predict(self, belief: Belief, action: torch.Tensor) -> Belief:
        """P: ``(K_t, a_t) -> K_hat_{t+1}`` (accepts ``(B, frameskip, d_a)`` or ``(B, model_action_dim)``)."""
        a_flat = self._flatten_action(action)                             # (B, model_action_dim)
        return Belief(K=self.predictor(belief.K, a_flat, slot_emb=self.slot_emb))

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
        if obs is None:                                                   # missing sensor packet: P's prediction stands
            return belief
        obs_t = self._encode_single_obs(obs, camera_indices=camera_indices)
        K, delta_K, z = self.corrector(
            belief.K,
            obs_t,
            slot_emb=self.slot_emb,
            camera_indices=camera_indices,
            return_attn=return_attn,
        )
        if record_diagnostics or return_attn:
            return Belief(K=K, extras={"delta_K": delta_K, "z_obs": z["z_obs"], "z_glob": z["z_glob"], "attn": z["attn"]})
        return Belief(K=K)

    def open_loop_rollout(self, K: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """P alone: ``K (B, n_K, d_K)`` and ``action (B, H, ...)`` -> ``K_hat (B, H, n_K, d_K)``."""
        a_flat = self._flatten_action(action)                             # (B, H, model_action_dim)
        K_hats: list[torch.Tensor] = []
        for j in range(a_flat.shape[1]):
            K = self.predictor(K, a_flat[:, j], slot_emb=self.slot_emb)
            K_hats.append(K)
        return torch.stack(K_hats, dim=1)                                 # (B, H, n_K, d_K)

    # ---------------------------------------------- Stage-1 training loss

    @staticmethod
    def token_dist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Paired token MSE in float32: ``(..., n_K, d_K)`` twice -> ``(...)``."""
        return (a.float() - b.float()).pow(2).mean(dim=(-2, -1))

    def var_floor(self, x: torch.Tensor) -> torch.Tensor:
        """Across-batch std floor in float32 (scaled automatically by ``K_norm``)."""
        if x.shape[0] < 2:
            return x.new_zeros((), dtype=torch.float32)
        xf = x.float()
        scale = K_coord_scale(self.cfg.K_norm, self.cfg.d_K)
        gamma = K_var_gamma(self.cfg.loss.gamma_var, self.cfg.K_norm, self.cfg.d_K)
        std = (xf.var(dim=0) + 1e-4 * (scale * scale)).sqrt()
        return F.relu(gamma - std).mean()

    def _visual_mse(self, pred_std: torch.Tensor, target_raw: torch.Tensor) -> torch.Tensor:
        """Standardized visual MSE in float32, applying optional per-camera loss weights."""
        target_std = self.normalize_visual(target_raw)                    # (..., n_cam, P, visual_dim) float32
        sq_err = (pred_std.float() - target_std).pow(2)
        if self.cfg.loss.camera_weights is None:
            return sq_err.mean()
        # Per-camera weighted mean normalized by sum of camera weights so total scale stays O(1).
        cw = torch.tensor(self.cfg.loss.camera_weights, dtype=torch.float32, device=sq_err.device)
        per_cam = sq_err.mean(dim=(-2, -1))                               # (..., n_cam)
        return (per_cam * cw).sum(dim=-1).mean() / cw.sum()

    def loss(self, batch: Mapping[str, Any]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Stage-1 two-stage filter + symmetric ``(init|closed|open) x (pred|corr)`` grounding loss."""
        w = self.cfg.loss
        obs = self.encode_obs(batch["obs"])                               # visual: (B, T, n_cam, P, D), proprio: (B, T, d_p)
        action = self._flatten_action(batch["action"])                    # (B, T, model_action_dim)
        B, T = action.shape[:2]
        if T < 2:
            raise ValueError(f"WorldModel.loss needs at least 2 frames per window, got T={T}")
        if w.open_horizon > 0 and T <= w.open_horizon:
            raise ValueError(f"window length T={T} must be > loss.open_horizon ({w.open_horizon})")

        # ---------------------------------------- Stage 1: closed-loop filter
        K = self._init_K(self.extract_obs(obs, 0))                        # K_0: (B, n_K, d_K)
        Ks = [K]                                                          # K_0 .. K_{T-1}
        K_hats: list[torch.Tensor] = []                                   # K_hat_1 .. K_hat_{T-1}
        z_obs_list: list[torch.Tensor] = []
        delta_Ks: list[torch.Tensor] = []

        for t in range(T - 1):
            K_hat = self.predictor(K, action[:, t], slot_emb=self.slot_emb)
            K, delta_K, z = self.corrector(K_hat, self.extract_obs(obs, t + 1), slot_emb=self.slot_emb)
            Ks.append(K)
            K_hats.append(K_hat)
            z_obs_list.append(z["z_obs"])
            delta_Ks.append(delta_K)

        K_closed = torch.stack(Ks, dim=1)                                 # (B, T, n_K, d_K)
        K_hat_closed = torch.stack(K_hats, dim=1)                         # (B, T - 1, n_K, d_K)
        z_obs = torch.stack(z_obs_list, dim=1)                            # (B, T - 1, n_K, d_K)
        delta_K_stack = torch.stack(delta_Ks, dim=1)                      # (B, T - 1, n_K, d_K)

        # Filter consistency losses (float32, opposite stop-gradients, per-step tau floor).
        tau = K_dist_tau(w.tau, self.cfg.K_norm, self.cfg.d_K)
        K_rep = self.corrector.norm(K_hat_closed.detach() + delta_K_stack)  # C's noiseless mean with skip detached from P
        d_dyn = self.token_dist(K_hat_closed, K_rep.detach())             # (B, T - 1)
        d_rep = self.token_dist(K_hat_closed.detach(), K_rep)             # (B, T - 1)
        L_closed_dyn = d_dyn.clamp(min=tau).mean()
        L_closed_rep = d_rep.clamp(min=tau).mean()
        L_var = self.var_floor(K_closed) + self.var_floor(z_obs)

        # Grounding on K_0 (init_corr) and K_hat_1..T-1 (closed_pred), plus optional K_1..T-1 (closed_corr).
        zero = K_closed.new_zeros((), dtype=torch.float32)
        L_init_corr_viz = (
            self._visual_mse(self.decode_visual(K_closed[:, 0]), obs["visual"][:, 0])
            if w.l_init_corr_viz > 0.0 else zero
        )
        L_init_corr_prop = (
            F.mse_loss(self.read_proprio(K_closed[:, 0]).float(), obs["proprio"][:, 0].float())
            if w.l_init_corr_prop > 0.0 else zero
        )
        L_closed_pred_viz = (
            self._visual_mse(self.decode_visual(K_hat_closed), obs["visual"][:, 1:])
            if w.l_closed_pred_viz > 0.0 else zero
        )
        L_closed_pred_prop = (
            F.mse_loss(self.read_proprio(K_hat_closed).float(), obs["proprio"][:, 1:].float())
            if w.l_closed_pred_prop > 0.0 else zero
        )
        L_closed_corr_viz = (
            self._visual_mse(self.decode_visual(K_closed[:, 1:]), obs["visual"][:, 1:])
            if w.l_closed_corr_viz > 0.0 else zero
        )
        L_closed_corr_prop = (
            F.mse_loss(self.read_proprio(K_closed[:, 1:]).float(), obs["proprio"][:, 1:].float())
            if w.l_closed_corr_prop > 0.0 else zero
        )

        # ---------------------------------------- Stage 2: open-loop rollouts
        if w.open_horizon > 0:
            start_idx = torch.arange(0, T - w.open_horizon, w.open_stride, device=K_closed.device)
            steps = torch.arange(1, w.open_horizon + 1, device=K_closed.device)
            target_idx = start_idx[:, None] + steps[None, :]              # (n_chunks, open_horizon)
            n_chunks = start_idx.shape[0]

            K_start = K_closed[:, start_idx]                              # (B, n_chunks, n_K, d_K)
            if w.detach_open_start:                                       # ablation toggle (default False = live starts)
                K_start = K_start.detach()
            act_open = action[:, target_idx - 1]                          # (B, n_chunks, open_horizon, model_action_dim)
            K_open = self.open_loop_rollout(K_start.flatten(0, 1), act_open.flatten(0, 1)).unflatten(0, (B, n_chunks))

            K_open_target = K_rep[:, target_idx - 1].detach()             # future targets always detached
            L_open_match = self.token_dist(K_open, K_open_target).clamp(min=tau).mean()

            obs_open = self.extract_obs(obs, target_idx)                  # (B, n_chunks, open_horizon, ...)
            L_open_pred_viz = (
                self._visual_mse(self.decode_visual(K_open), obs_open["visual"])
                if w.l_open_pred_viz > 0.0 else zero
            )
            L_open_pred_prop = (
                F.mse_loss(self.read_proprio(K_open).float(), obs_open["proprio"].float())
                if w.l_open_pred_prop > 0.0 else zero
            )
        else:
            L_open_match = zero
            L_open_pred_viz = zero
            L_open_pred_prop = zero

        total = (
            w.l_closed_dyn       * L_closed_dyn       +
            w.l_closed_rep       * L_closed_rep       +
            w.l_open_match       * L_open_match       +
            w.l_var              * L_var              +
            w.l_init_corr_viz    * L_init_corr_viz    +
            w.l_init_corr_prop   * L_init_corr_prop   +
            w.l_closed_pred_viz  * L_closed_pred_viz  +
            w.l_closed_pred_prop * L_closed_pred_prop +
            w.l_closed_corr_viz  * L_closed_corr_viz  +
            w.l_closed_corr_prop * L_closed_corr_prop +
            w.l_open_pred_viz    * L_open_pred_viz    +
            w.l_open_pred_prop   * L_open_pred_prop
        )

        parts: dict[str, torch.Tensor] = {
            "L_closed_dyn": L_closed_dyn,
            "L_closed_rep": L_closed_rep,
            "L_open_match": L_open_match,
            "L_var": L_var,
            "L_init_corr_viz": L_init_corr_viz,
            "L_init_corr_prop": L_init_corr_prop,
            "L_closed_pred_viz": L_closed_pred_viz,
            "L_closed_pred_prop": L_closed_pred_prop,
            "L_open_pred_viz": L_open_pred_viz,
            "L_open_pred_prop": L_open_pred_prop,
            "d_dyn": d_dyn.detach().mean(),
            "delta_K_norm": delta_K_stack.detach().float().norm(dim=-1).mean(),
        }
        if w.l_closed_corr_viz > 0.0:
            parts["L_closed_corr_viz"] = L_closed_corr_viz
        if w.l_closed_corr_prop > 0.0:
            parts["L_closed_corr_prop"] = L_closed_corr_prop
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
        if not 0.0 <= open_fraction <= 1.0:
            raise ValueError(f"open_fraction must be in [0, 1]; got {open_fraction}")
        if samples_per_window < 1:
            raise ValueError(f"samples_per_window must be >= 1; got {samples_per_window}")

        was_training = self.training
        self.eval()                                                       # deterministic frozen filter + P
        try:
            obs = self.encode_obs(batch["obs"])
            raw_action = batch["action"]                                  # (B, T, frameskip, action_dim)
            a_flat = self._flatten_action(raw_action)                     # (B, T, model_action_dim)
            B, T = a_flat.shape[:2]
            if T < 2:
                raise ValueError(f"sample_beliefs needs T >= 2 frames per window, got T={T}")

            # 1. Closed-loop filter across the window: K_0 .. K_{T-1}.
            K = self._init_K(self.extract_obs(obs, 0))
            Ks = [K]
            for t in range(T - 1):
                K_hat = self.predictor(K, a_flat[:, t], slot_emb=self.slot_emb)
                K, _, _ = self.corrector(K_hat, self.extract_obs(obs, t + 1), slot_emb=self.slot_emb)
                Ks.append(K)
            K_closed = torch.stack(Ks, dim=1)                             # (B, T, n_K, d_K)

            device = K_closed.device
            max_h = self.cfg.loss.open_horizon if open_horizon is None else int(open_horizon)
            # We need K at index t AND K_next at index t + 1, so t <= T - 2 -> max open depth <= T - 2.
            eff_h = min(max_h, max(T - 2, 0))

            progress = batch["progress"].to(device=device, dtype=torch.float32)       # (B, T)
            step_indices = batch["step_indices"].to(device=device, dtype=torch.long)  # (B, T)
            ep_lens = batch.get("episode_length")
            if ep_lens is None:
                ep_lens = step_indices[:, -1] + 1
            else:
                ep_lens = torch.as_tensor(ep_lens, device=device, dtype=torch.long)
            success = batch.get("success")
            if success is None:
                success = torch.ones((B,), device=device, dtype=torch.float32)
            else:
                success = torch.as_tensor(success, device=device, dtype=torch.float32)
            prompts_in = list(batch["prompt"])
            tasks_in = list(batch["task"])
            outcomes_in = list(batch.get("outcome", ["demo"] * B))

            K_out: list[torch.Tensor] = []
            K_next_out: list[torch.Tensor] = []
            act_out: list[torch.Tensor] = []
            prog_out: list[torch.Tensor] = []
            step_out: list[torch.Tensor] = []
            len_out: list[torch.Tensor] = []
            succ_out: list[torch.Tensor] = []
            open_out: list[torch.Tensor] = []
            prompt_out: list[str] = []
            task_out: list[str] = []
            outcome_out: list[str] = []

            for _ in range(samples_per_window):
                want_open = (torch.rand(B, device=device) < open_fraction) & (eff_h >= 1)
                K_sel = torch.empty((B, self.cfg.n_K, self.cfg.d_K), device=device, dtype=K_closed.dtype)
                K_nxt = torch.empty_like(K_sel)
                t_sel = torch.empty((B,), device=device, dtype=torch.long)

                # Closed-loop samples: uniform t in [0, T - 2], pairing (K_t, K_{t+1}).
                closed_idx = torch.nonzero(~want_open, as_tuple=False).squeeze(-1)
                if closed_idx.numel() > 0:
                    tc = torch.randint(0, T - 1, (closed_idx.numel(),), device=device)
                    K_sel[closed_idx] = K_closed[closed_idx, tc]
                    K_nxt[closed_idx] = K_closed[closed_idx, tc + 1]
                    t_sel[closed_idx] = tc

                # Open-loop samples: uniform depth h in [1, eff_h], start s in [0, T - 2 - h], roll h + 1 steps.
                open_idx = torch.nonzero(want_open, as_tuple=False).squeeze(-1)
                if open_idx.numel() > 0:
                    n_o = open_idx.numel()
                    depths = torch.randint(1, eff_h + 1, (n_o,), device=device)
                    max_starts = (T - 1 - depths).clamp(min=1)            # s + depth <= T - 2
                    starts = (torch.rand(n_o, device=device) * max_starts.float()).long()
                    K_cur = K_closed[open_idx, starts]                    # (n_o, n_K, d_K)
                    # Roll up to max(depths) + 1 steps in one vectorized loop, capturing step h and step h + 1.
                    max_roll = int(depths.max().item()) + 1
                    cur_K_list = [K_cur]
                    for step_k in range(max_roll):
                        t_act = (starts + step_k).clamp(max=T - 1)
                        K_cur = self.predictor(K_cur, a_flat[open_idx, t_act], slot_emb=self.slot_emb)
                        cur_K_list.append(K_cur)
                    K_traj = torch.stack(cur_K_list, dim=1)               # (n_o, max_roll + 1, n_K, d_K)
                    row = torch.arange(n_o, device=device)
                    K_sel[open_idx] = K_traj[row, depths]
                    K_nxt[open_idx] = K_traj[row, depths + 1]
                    t_sel[open_idx] = starts + depths

                b_idx = torch.arange(B, device=device)
                K_out.append(K_sel)
                K_next_out.append(K_nxt)
                act_out.append(raw_action[b_idx, t_sel])
                prog_out.append(progress[b_idx, t_sel])
                step_out.append(step_indices[b_idx, t_sel])
                len_out.append(ep_lens)
                succ_out.append(success)
                open_out.append(want_open)
                prompt_out.extend(prompts_in)
                task_out.extend(tasks_in)
                outcome_out.extend(outcomes_in)

            return SampledBeliefs(
                K=torch.cat(K_out, dim=0),
                K_next=torch.cat(K_next_out, dim=0),
                action=torch.cat(act_out, dim=0),
                progress=torch.cat(prog_out, dim=0),
                step_index=torch.cat(step_out, dim=0),
                episode_length=torch.cat(len_out, dim=0),
                success=torch.cat(succ_out, dim=0),
                is_open=torch.cat(open_out, dim=0),
                prompts=prompt_out,
                tasks=task_out,
                outcomes=outcome_out,
            )
        finally:
            if was_training:
                self.train(True)

    # ---------------------------------------------------- framework contract

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        """State dict without the frozen ``encoder`` (keeps ``vlm_mean`` / ``vlm_std`` buffers)."""
        return {k: v for k, v in self.state_dict().items() if not k.startswith("encoder.")}

    def train_window(self) -> tuple[int, int]:
        """``(window_len, frameskip)`` requested by ``keeper/train.py``."""
        return self.cfg.loss.window_len, self.cfg.frameskip

    def configure_optimizers(self) -> list[torch.optim.Optimizer]:
        """AdamW over trainable parameters; weight decay on linear/conv weights only (0 on biases, norms, embeddings)."""
        decay_ids = {
            id(mod.weight)
            for mod in self.modules()
            if isinstance(mod, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d))
        }
        decay, no_decay = [], []
        for p in self.parameters():
            if not p.requires_grad:
                continue
            (decay if id(p) in decay_ids else no_decay).append(p)
        groups = []
        if decay:
            groups.append({"params": decay, "weight_decay": self.cfg.weight_decay})
        if no_decay:
            groups.append({"params": no_decay, "weight_decay": 0.0})
        return [torch.optim.AdamW(groups, lr=self.cfg.lr, fused=self._fused_optimizer)]

    def optimization_settings(self) -> dict[str, Any]:
        """Training-loop controls read by ``keeper/train.py``."""
        return {
            "grad_clip": self.cfg.grad_clip,
            "warmup_steps": self.cfg.warmup_steps,
            "lr_schedule": self.cfg.lr_schedule,
        }
