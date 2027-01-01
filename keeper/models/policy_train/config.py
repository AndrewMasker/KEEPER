"""Typed, torch-free configuration dataclass for Stage-2/3b Policy training (``policy_train``).

Kept strictly ``torch``-free so Hydra schemas register without importing
PyTorch (see AGENTS.md).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from keeper.config.schema import LR_SCHEDULES


@dataclass
class PolicyTrainConfig:
    """Configuration for training any ``Policy`` plugin on top of a frozen ``WorldModel``.

    Supports both:
    - **Stage 2 (offline BC):** ``awr_alpha = 0.0`` (default), ``value_run = None``;
      trains on 50% closed-loop ``K`` and 50% open-loop ``K_hat`` with cached
      frozen LLM text features ``G_llm``.
    - **Stage 3b (Expert Iteration / AWR):** set ``checkpoint`` to the Stage-2
      policy checkpoint, optionally enable ``filter_success_only=True``, and/or
      point ``value_run`` at a Stage-3a value run with ``awr_alpha > 0`` to
      weight each chunk by ``min(awr_max_weight, exp(awr_alpha * (V(K_next) - V(K))))``.
    """

    name: str = "policy_train"                                    # runnable model name under keeper/models/policy_train/

    # Frozen Stage-1 world model & optional Stage-3a value run / Stage-2 policy init checkpoint
    wm_run: Optional[str] = None                                  # path to frozen Stage-1 WorldModel run dir
    wm_checkpoint: str = "best.pt"                                # checkpoint filename inside <wm_run>/checkpoints/
    value_run: Optional[str] = None                               # optional frozen ValueTrainModel run dir (for Stage-3b AWR)
    value_checkpoint: str = "best.pt"                             # checkpoint filename inside <value_run>/checkpoints/
    checkpoint: Optional[str] = None                              # optional policy weights init (e.g. Stage-2 -> Stage-3b)

    # Nested plugin configs (linked to encoder / policy Hydra groups in YAML)
    encoder: dict[str, Any] = field(default_factory=lambda: {
        "name": "smolvlm",
        "load_vision": False,
        "load_text": True,
        "load_lm_head": False,
    })
    policy: dict[str, Any] = field(default_factory=lambda: {"name": "mlp_policy"})

    # Belief sampling from the frozen WorldModel (docs/keeper_training.md §4)
    window_len: int = 16                                          # chunk-spaced frames per data window
    frameskip: int = 4                                            # env steps per chunk
    open_horizon: int = 8                                         # max open-loop rollout depth h_train
    open_fraction: float = 0.5                                    # fraction of training states drawn from open-loop K_hat
    samples_per_window: int = 2                                   # belief states sampled per window per step
    paraphrases_path: Optional[str] = None                        # optional JSON {prompt: [paraphrases...]}

    # Stage-3b Expert Iteration & Advantage-Weighted Regression (AWR)
    awr_alpha: float = 0.0                                        # 0.0 = Stage-2 unweighted BC; >0 = AWR exp(alpha * adv)
    awr_max_weight: float = 20.0                                  # upper clip w_max on AWR sample weights
    filter_success_only: bool = False                             # True: zero out failed episodes (Expert Iteration)

    # Optimization (policy parameters only)
    lr: float = 3e-4                                              # peak AdamW learning rate
    weight_decay: float = 1e-2                                    # AdamW weight decay on linear/conv weights only
    grad_clip: Optional[float] = 1.0                              # max global L2 grad norm (null disables)
    warmup_steps: int = 500                                       # linear LR warmup steps
    lr_schedule: str = "cosine"                                   # constant | cosine

    def __post_init__(self) -> None:
        """Validate window, belief-sampling, AWR, and optimization settings."""
        if self.name != "policy_train":
            raise ValueError(f"PolicyTrainConfig.name must be 'policy_train'; got {self.name!r}")
        if self.window_len < 2:
            raise ValueError(f"model.window_len must be >= 2; got {self.window_len}")
        if self.frameskip < 1:
            raise ValueError(f"model.frameskip must be >= 1; got {self.frameskip}")
        if self.open_horizon < 0:
            raise ValueError(f"model.open_horizon must be >= 0; got {self.open_horizon}")
        if not 0.0 <= self.open_fraction <= 1.0:
            raise ValueError(f"model.open_fraction must be in [0, 1]; got {self.open_fraction}")
        if self.samples_per_window < 1:
            raise ValueError(f"model.samples_per_window must be >= 1; got {self.samples_per_window}")
        if self.awr_alpha < 0.0:
            raise ValueError(f"model.awr_alpha must be >= 0; got {self.awr_alpha}")
        if self.awr_max_weight <= 0.0:
            raise ValueError(f"model.awr_max_weight must be > 0; got {self.awr_max_weight}")
        if self.lr <= 0.0:
            raise ValueError(f"model.lr must be > 0; got {self.lr}")
        if self.weight_decay < 0.0:
            raise ValueError(f"model.weight_decay must be >= 0; got {self.weight_decay}")
        if self.grad_clip is not None and self.grad_clip <= 0.0:
            raise ValueError(f"model.grad_clip must be > 0 or None; got {self.grad_clip}")
        if self.warmup_steps < 0:
            raise ValueError(f"model.warmup_steps must be >= 0; got {self.warmup_steps}")
        if self.lr_schedule not in LR_SCHEDULES:
            raise ValueError(f"model.lr_schedule must be one of {LR_SCHEDULES}; got {self.lr_schedule!r}")
