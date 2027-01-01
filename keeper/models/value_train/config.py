"""Typed, torch-free configuration dataclass for Stage-2/3a Value training (``value_train``)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from keeper.config.schema import LR_SCHEDULES

VALUE_TARGET_MODES = ("progress", "dmc", "td")                    # Stage 2 progress | Stage 3a DMC | Stage 3a TD


@dataclass
class ValueTrainConfig:
    """Configuration for training any ``ValueHead`` plugin on top of a frozen ``WorldModel`` + frozen ``VLMEncoder``.

    Supports all value training stages via ``target_mode``:
    - ``"progress"`` (Stage 2): normalized task progress ``t / (T - 1)`` on
      positive demo pairs, ``0.0`` on cross-task negatives.
    - ``"dmc"`` (Stage 3a v1): discounted Monte Carlo ``gamma^(rem_chunks) * R``
      on mixed demos + online rollouts (``0.0`` on failures and cross-task negs).
    - ``"td"`` (Stage 3a upgrade): 1-step bootstrapped TD
      ``r + gamma * (1 - done) * V_ema(K_next, g)`` using an EMA target tower.
    """

    name: str = "value_train"                                     # runnable model name under keeper/models/value_train/

    # Frozen Stage-1 world model & optional Stage-2 value init checkpoint
    wm_run: Optional[str] = None                                  # path to frozen Stage-1 WorldModel run dir
    wm_checkpoint: str = "best.pt"                                # checkpoint filename inside <wm_run>/checkpoints/
    checkpoint: Optional[str] = None                              # optional value weights init (e.g. Stage-2 -> Stage-3a)

    # Nested plugin configs (linked to encoder / value Hydra groups in YAML)
    encoder: dict[str, Any] = field(default_factory=lambda: {
        "name": "smolvlm",
        "load_vision": False,
        "load_text": True,
        "load_lm_head": False,
    })
    value: dict[str, Any] = field(default_factory=lambda: {"name": "vlm_value"})

    # Belief sampling from the frozen WorldModel (docs/keeper_training.md §4)
    window_len: int = 16                                          # chunk-spaced frames per data window
    frameskip: int = 4                                            # env steps per chunk
    open_horizon: int = 8                                         # max open-loop rollout depth h_train
    open_fraction: float = 0.5                                    # fraction of states drawn from open-loop K_hat
    samples_per_window: int = 1                                   # lower default than policy (multimodal VLM prefill cost)
    paraphrases_path: Optional[str] = None                        # optional JSON {prompt: [paraphrases...]}

    # Value target & cross-task negative settings (docs/keeper_training.md §4 & §5)
    target_mode: str = "progress"                                 # progress | dmc | td
    gamma: float = 0.98                                           # per-chunk discount factor for dmc and td
    p_neg: float = 0.25                                           # probability of pairing K with a different task's prompt -> 0
    ema_tau: float = 0.005                                        # Polyak EMA rate for target value head in target_mode='td'

    # Optimization (value head parameters only)
    lr: float = 3e-4                                              # peak AdamW learning rate
    weight_decay: float = 1e-2                                    # AdamW weight decay on linear/conv weights only
    grad_clip: Optional[float] = 1.0                              # max global L2 grad norm (null disables)
    warmup_steps: int = 500                                       # linear LR warmup steps
    lr_schedule: str = "cosine"                                   # constant | cosine

    def __post_init__(self) -> None:
        """Validate target mode, discount, cross-task negative rate, and optimization settings."""
        if self.name != "value_train":
            raise ValueError(f"ValueTrainConfig.name must be 'value_train'; got {self.name!r}")
        if self.window_len < 2 or self.frameskip < 1:
            raise ValueError("model.window_len must be >= 2 and frameskip >= 1")
        if self.open_horizon < 0:
            raise ValueError(f"model.open_horizon must be >= 0; got {self.open_horizon}")
        if not 0.0 <= self.open_fraction <= 1.0:
            raise ValueError(f"model.open_fraction must be in [0, 1]; got {self.open_fraction}")
        if self.samples_per_window < 1:
            raise ValueError(f"model.samples_per_window must be >= 1; got {self.samples_per_window}")
        if self.target_mode not in VALUE_TARGET_MODES:
            raise ValueError(f"model.target_mode must be one of {VALUE_TARGET_MODES}; got {self.target_mode!r}")
        if not 0.0 < self.gamma <= 1.0:
            raise ValueError(f"model.gamma must be in (0, 1]; got {self.gamma}")
        if not 0.0 <= self.p_neg < 1.0:
            raise ValueError(f"model.p_neg must be in [0, 1); got {self.p_neg}")
        if not 0.0 < self.ema_tau <= 1.0:
            raise ValueError(f"model.ema_tau must be in (0, 1]; got {self.ema_tau}")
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
