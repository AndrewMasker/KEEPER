"""Typed, torch-free configuration dataclasses for KEEPER's Stage-1 WorldModel.

Single source of truth for every WorldModel architecture, loss, and
optimization setting (see docs/keeper_architecture.md & docs/keeper_training.md):

- ``PerceptionConfig``:     ``cfg.perception``      (perception.py)
- ``PredictorConfig``:      ``cfg.predictor``       (predictor.py)
- ``CorrectorConfig``:      ``cfg.corrector``       (corrector.py)
- ``ProprioReadoutConfig``: ``cfg.proprio_readout`` (proprio.py)
- ``DecoderConfig``:        ``cfg.decoder``         (decoder.py)
- ``WorldModelLossConfig``: ``cfg.loss``            (model.py)
- ``WorldModelConfig``:     top-level ``model`` group schema

Kept strictly ``torch``-free so Hydra schemas register and validate without
importing PyTorch or model code (see AGENTS.md).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from keeper.config.schema import LR_SCHEDULES

K_NORM_NAMES = ("layernorm", "rmsnorm", "sphericalnorm")          # mirrors keeper/models/blocks/norms.py (torch-free copy)


@dataclass
class PerceptionConfig:
    """Multi-view perception readout R and sensor embeddings (perception.py)."""

    d_obs: int = 384                                              # shared observation token width entering R's cross-attention
    n_glob: int = 8                                               # global query tokens catching unexpected scene events
    n_heads: int = 8                                              # attention heads in R; must divide d_K
    d_pos: int = 64                                               # width of 2D sin-cos patch position code; divisible by 4
    n_proprio: int = 4                                            # tokens proprioception vector is split into

    def __post_init__(self) -> None:
        """Validate positive widths/counts at construction."""
        if self.d_obs < 1:
            raise ValueError(f"perception.d_obs must be >= 1; got {self.d_obs}")
        if self.n_glob < 0:
            raise ValueError(f"perception.n_glob must be >= 0; got {self.n_glob}")
        if self.n_heads < 1:
            raise ValueError(f"perception.n_heads must be >= 1; got {self.n_heads}")
        if self.d_pos < 4 or self.d_pos % 4 != 0:
            raise ValueError(f"perception.d_pos must be positive and divisible by 4; got {self.d_pos}")
        if self.n_proprio < 1:
            raise ValueError(f"perception.n_proprio must be >= 1; got {self.n_proprio}")


@dataclass
class PredictorConfig:
    """Prediction model P and its action-chunk embedding (predictor.py)."""

    n_A: int = 4                                                  # number of action tokens representing one frameskip chunk
    depth: int = 6                                                # self-attention transformer depth
    n_heads: int = 8                                              # attention heads; must divide d_K
    hidden_ratio: float = 4.0                                     # MLP expansion factor
    dropout: float = 0.1                                          # MLP dropout rate during training
    noise_scale: float = 0.02                                     # train-time manifold noise ratio before re-norm (0 disables)

    def __post_init__(self) -> None:
        """Validate depth, dropout, and noise scale."""
        if self.n_A < 1:
            raise ValueError(f"predictor.n_A must be >= 1; got {self.n_A}")
        if self.depth < 1:
            raise ValueError(f"predictor.depth must be >= 1; got {self.depth}")
        if self.n_heads < 1:
            raise ValueError(f"predictor.n_heads must be >= 1; got {self.n_heads}")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"predictor.dropout must be in [0, 1); got {self.dropout}")
        if self.noise_scale < 0.0:
            raise ValueError(f"predictor.noise_scale must be >= 0; got {self.noise_scale}")


@dataclass
class CorrectorConfig:
    """Correction model C's transformer head (corrector.py)."""

    depth: int = 6                                                # self-attention transformer depth
    n_heads: int = 8                                              # attention heads; must divide d_K
    hidden_ratio: float = 4.0                                     # MLP expansion factor
    dropout: float = 0.1                                          # MLP dropout rate during training
    noise_scale: float = 0.05                                     # train-time manifold noise ratio (information price on L_closed_rep)

    def __post_init__(self) -> None:
        """Validate depth, dropout, and noise scale."""
        if self.depth < 1:
            raise ValueError(f"corrector.depth must be >= 1; got {self.depth}")
        if self.n_heads < 1:
            raise ValueError(f"corrector.n_heads must be >= 1; got {self.n_heads}")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"corrector.dropout must be in [0, 1); got {self.dropout}")
        if self.noise_scale < 0.0:
            raise ValueError(f"corrector.noise_scale must be >= 0; got {self.noise_scale}")


@dataclass
class ProprioReadoutConfig:
    """Proprioception readout head D_prop on K (proprio.py)."""

    d_prop: int = 128                                             # query width; divisible by n_heads
    depth: int = 1                                                # cross-attention transformer depth
    n_heads: int = 4                                              # attention heads
    hidden_ratio: float = 4.0                                     # MLP expansion factor
    dropout: float = 0.1                                          # MLP dropout rate

    def __post_init__(self) -> None:
        """Validate dimensions and dropout."""
        if self.d_prop < 1 or self.n_heads < 1 or self.d_prop % self.n_heads != 0:
            raise ValueError(f"proprio_readout.d_prop ({self.d_prop}) must be divisible by n_heads ({self.n_heads})")
        if self.depth < 1:
            raise ValueError(f"proprio_readout.depth must be >= 1; got {self.depth}")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"proprio_readout.dropout must be in [0, 1); got {self.dropout}")


@dataclass
class DecoderConfig:
    """Multi-view visual token decoder D_vis on K (decoder.py)."""

    d_dec: int = 256                                              # query width; divisible by n_heads
    depth: int = 4                                                # cross-attention transformer depth (no query self-attention)
    n_heads: int = 8                                              # attention heads
    d_pos: int = 64                                               # width of 2D sin-cos patch position code; divisible by 4
    hidden_ratio: float = 4.0                                     # MLP expansion factor
    dropout: float = 0.1                                          # MLP dropout rate

    def __post_init__(self) -> None:
        """Validate dimensions, position width, and dropout."""
        if self.d_dec < 1 or self.n_heads < 1 or self.d_dec % self.n_heads != 0:
            raise ValueError(f"decoder.d_dec ({self.d_dec}) must be divisible by n_heads ({self.n_heads})")
        if self.depth < 1:
            raise ValueError(f"decoder.depth must be >= 1; got {self.depth}")
        if self.d_pos < 4 or self.d_pos % 4 != 0:
            raise ValueError(f"decoder.d_pos must be positive and divisible by 4; got {self.d_pos}")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"decoder.dropout must be in [0, 1); got {self.dropout}")


@dataclass
class WorldModelLossConfig:
    """Stage-1 world-model loss settings using the symmetric ``(init|closed|open) x (pred|corr)`` scheme.

    See docs/keeper_training.md (Section 3 & Appendix A).
    """

    # Windows and open-loop rollouts
    window_len: int = 16                                          # chunk-spaced frames per Stage-1 training window
    open_horizon: int = 8                                         # open-loop P rollout steps h_train (0 disables open-loop)
    open_stride: int = 2                                          # step stride between open-loop rollout start indices
    detach_open_start: bool = False                               # False: live K_s grads train C; True: detached-start ablation

    # Filter consistency and collapse backstop weights
    l_closed_dyn: float = 0.5                                     # K_hat_closed vs sg(K_mean[1:T])
    l_closed_rep: float = 0.1                                     # sg(K_hat_closed) vs norm(sg(K_hat_closed) + delta_K)
    l_open_match: float = 0.5                                     # open-loop K_open vs sg(K_mean)
    l_var: float = 0.1                                            # batch std floor on K_closed and z_obs

    # Symmetric grounding weights: (init | closed | open) x (pred | corr) x (viz | prop)
    l_init_corr_viz: float = 1.0                                  # D_vis(K_0) vs standardized O_vlm[0]
    l_init_corr_prop: float = 0.1                                 # D_prop(K_0) vs o_prop[0]
    l_closed_pred_viz: float = 1.0                                # D_vis(K_hat_closed) vs standardized O_vlm[1:T]
    l_closed_pred_prop: float = 0.1                               # D_prop(K_hat_closed) vs o_prop[1:T]
    l_closed_corr_viz: float = 0.0                                # optional posterior visual ablation on K_closed[1:T]
    l_closed_corr_prop: float = 0.0                               # optional posterior proprio ablation on K_closed[1:T]
    l_open_pred_viz: float = 1.0                                  # D_vis(K_open) vs standardized future O_vlm
    l_open_pred_prop: float = 0.05                                # D_prop(K_open) vs future o_prop

    # Optional per-camera loss weights (None = equal 1.0 per camera)
    camera_weights: Optional[list[float]] = None                  # e.g. [1.0, 1.5] to upweight wrist camera

    # Dimensionless floors (scaled automatically for active K_norm via norms.py)
    tau: float = 1e-3                                             # free paired-token distance floor
    gamma_var: float = 0.5                                        # across-batch std floor on K and z_obs

    def __post_init__(self) -> None:
        """Reject invalid window lengths, rollout horizons, negative weights, or invalid floors."""
        if self.window_len < 2:
            raise ValueError(f"loss.window_len must be >= 2; got {self.window_len}")
        if self.open_horizon < 0:
            raise ValueError(f"loss.open_horizon must be >= 0; got {self.open_horizon}")
        if self.open_horizon > 0 and self.window_len <= self.open_horizon:
            raise ValueError(f"loss.window_len ({self.window_len}) must be > loss.open_horizon ({self.open_horizon})")
        if self.open_stride < 1:
            raise ValueError(f"loss.open_stride must be >= 1; got {self.open_stride}")
        for name in (
            "l_closed_dyn", "l_closed_rep", "l_open_match", "l_var",
            "l_init_corr_viz", "l_init_corr_prop",
            "l_closed_pred_viz", "l_closed_pred_prop",
            "l_closed_corr_viz", "l_closed_corr_prop",
            "l_open_pred_viz", "l_open_pred_prop",
            "tau", "gamma_var",
        ):
            val = getattr(self, name)
            if val < 0.0:
                raise ValueError(f"loss.{name} must be >= 0; got {val}")
        if self.camera_weights is not None:
            if not self.camera_weights or any(w <= 0.0 for w in self.camera_weights):
                raise ValueError(f"loss.camera_weights must contain positive floats; got {self.camera_weights!r}")


@dataclass
class WorldModelConfig:
    """Top-level configuration for KEEPER's task-agnostic Stage-1 WorldModel."""

    name: str = "world_model"                                     # module name under keeper/models/world_model/

    # Optional frozen vision encoder (False for cached tokens; True for raw RGB images)
    load_encoder: bool = False                                    # False avoids loading VLM during cached Stage-1 training
    encoder_name: str = "smolvlm"                                 # encoder plugin under keeper/encoders/<name>/
    encoder_model_id: Optional[str] = None                        # optional checkpoint override for encoder plugin

    # Optional initialization checkpoint (e.g. Stage-3a world-model refresh from Stage-1 weights)
    checkpoint: Optional[str] = None                              # path to checkpoints/*.pt (trainable weights only)

    # Knowledge state K (docs/keeper_architecture.md Section 3.1)
    n_K: int = 64                                                 # number of indexed knowledge slots
    d_K: int = 256                                                # slot width (divisible by P, R, C n_heads)
    K_norm: str = "rmsnorm"                                       # layernorm | rmsnorm | sphericalnorm
    qk_norm: bool = True                                          # per-head RMSNorm on Q/K for long BPTT stability
    init_belief_steps: int = 3                                    # C passes on O_0 starting from learned K_init

    # Sensor and action dimensions (linked from data and encoder groups in YAML)
    num_cameras: int = 2                                          # number of camera views (e.g. agentview + eye_in_hand)
    n_image_tokens: int = 64                                      # visual tokens per camera (square grid, e.g. 8x8=64)
    visual_dim: int = 576                                         # encoder visual token width (576 for SmolVLM-256M)
    proprio_dim: int = 15                                         # concatenated proprioception width
    action_dim: int = 7                                           # single env step action width
    frameskip: int = 4                                            # env steps per P step (aligned 1:1 with policy chunks)

    # Submodule architectures
    perception: PerceptionConfig = field(default_factory=PerceptionConfig)
    predictor: PredictorConfig = field(default_factory=PredictorConfig)
    corrector: CorrectorConfig = field(default_factory=CorrectorConfig)
    proprio_readout: ProprioReadoutConfig = field(default_factory=ProprioReadoutConfig)
    decoder: DecoderConfig = field(default_factory=DecoderConfig)
    loss: WorldModelLossConfig = field(default_factory=WorldModelLossConfig)

    # Optimization (read by configure_optimizers & optimization_settings)
    lr: float = 1e-4                                              # peak AdamW learning rate
    weight_decay: float = 1e-2                                    # AdamW decay on linear/conv weights only
    grad_clip: Optional[float] = 1.0                              # max global L2 grad norm (null disables)
    warmup_steps: int = 1000                                      # linear LR warmup steps
    lr_schedule: str = "cosine"                                   # constant | cosine

    @property
    def model_action_dim(self) -> int:
        """Flattened action chunk width entering P: ``frameskip * action_dim``."""
        return self.action_dim * self.frameskip

    def __post_init__(self) -> None:
        """Validate dimensions, norm names, head divisibility, and optimization settings."""
        if self.name != "world_model":
            raise ValueError(f"WorldModelConfig.name must be 'world_model'; got {self.name!r}")
        if self.n_K < 1 or self.d_K < 1:
            raise ValueError(f"n_K ({self.n_K}) and d_K ({self.d_K}) must be >= 1")
        if self.K_norm not in K_NORM_NAMES:
            raise ValueError(f"K_norm must be one of {K_NORM_NAMES}; got {self.K_norm!r}")
        if self.init_belief_steps < 1:
            raise ValueError(f"init_belief_steps must be >= 1; got {self.init_belief_steps}")
        if self.num_cameras < 1 or self.n_image_tokens < 1 or self.visual_dim < 1:
            raise ValueError("num_cameras, n_image_tokens, and visual_dim must be >= 1")
        if self.proprio_dim < 1 or self.action_dim < 1 or self.frameskip < 1:
            raise ValueError("proprio_dim, action_dim, and frameskip must be >= 1")
        for sub_name, sub_heads in (
            ("perception", self.perception.n_heads),
            ("predictor", self.predictor.n_heads),
            ("corrector", self.corrector.n_heads),
        ):
            if self.d_K % sub_heads != 0:
                raise ValueError(f"d_K ({self.d_K}) must be divisible by {sub_name}.n_heads ({sub_heads})")
        if self.loss.camera_weights is not None and len(self.loss.camera_weights) != self.num_cameras:
            raise ValueError(f"loss.camera_weights length ({len(self.loss.camera_weights)}) "
                             f"must match num_cameras ({self.num_cameras})")
        if self.lr <= 0.0:
            raise ValueError(f"lr must be > 0; got {self.lr}")
        if self.weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0; got {self.weight_decay}")
        if self.grad_clip is not None and self.grad_clip <= 0.0:
            raise ValueError(f"grad_clip must be > 0 or None; got {self.grad_clip}")
        if self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0; got {self.warmup_steps}")
        if self.lr_schedule not in LR_SCHEDULES:
            raise ValueError(f"lr_schedule must be one of {LR_SCHEDULES}; got {self.lr_schedule!r}")
