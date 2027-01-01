"""Typed, torch-free dataclass schemas for Hydra configs.

Hydra merges these schemas under the YAML (each YAML lists its schema first in
``defaults:``), so a misspelled key or wrong type fails at startup instead of
being silently ignored.

Every setting, its type and its default lives once in a dataclass here (or in
its component's own torch-free ``config.py`` module). ``register_schemas()``
must run before Hydra composes any config.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from hydra.core.config_store import ConfigStore

PRECISIONS = ("auto", "bf16", "tf32", "fp32")                                               # allowed perf.precision values
TOGGLES = ("auto", "on", "off")                                                             # allowed perf.* toggle values
COMPILE_MODES = ("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs")  # torch.compile modes
LR_SCHEDULES = ("constant", "cosine")                                                       # allowed lr_schedule values


@dataclass
class PerfSettings:
    """Hardware and kernel speedups shared by training and evaluation (keeper/perf.py).

    These knobs change only speed, memory, or float rounding—never the model
    architecture or checkpoint layout. ``"auto"`` picks the fastest option
    supported by the active device (CUDA vs. CPU).
    """

    precision: str = "auto"         # auto (bf16 on Ampere+ CUDA, else fp32) | bf16 | tf32 | fp32
    compile: str = "auto"           # auto (on on CUDA, off on CPU) | on | off
    compile_mode: str = "default"   # default | reduce-overhead | max-autotune | max-autotune-no-cudagraphs

    def __post_init__(self) -> None:
        """Reject unknown precision, toggle, or compile mode strings at construction."""
        if self.precision not in PRECISIONS:
            raise ValueError(f"perf.precision must be one of {PRECISIONS}; got {self.precision!r}")
        if self.compile not in TOGGLES:
            raise ValueError(f"perf.compile must be one of {TOGGLES}; got {self.compile!r}")
        if self.compile_mode not in COMPILE_MODES:
            raise ValueError(f"perf.compile_mode must be one of {COMPILE_MODES}; got {self.compile_mode!r}")


@dataclass
class TrainPerfSettings(PerfSettings):
    """The ``perf:`` block for training: shared speedups plus optimizer fusion."""

    fused_optimizer: str = "auto"   # auto (fused AdamW on CUDA, unfused on CPU) | on | off

    def __post_init__(self) -> None:
        """Validate shared perf settings plus ``fused_optimizer``."""
        super().__post_init__()
        if self.fused_optimizer not in TOGGLES:
            raise ValueError(f"perf.fused_optimizer must be one of {TOGGLES}; got {self.fused_optimizer!r}")


@dataclass
class TrainSettings:
    """Generic training loop hyperparameters for ``keeper/train.py``."""

    epochs: int = 50                                              # total epochs over the training dataset
    batch_size: int = 32                                          # minibatch size per optimizer step
    num_workers: int = 4                                          # DataLoader worker processes (0 = main process)
    log_every: int = 50                                           # optimizer steps between console/JSONL log flushes
    val_every_epochs: int = 1                                     # epochs between validation passes (0 disables)
    val_batches: Optional[int] = 50                               # max validation batches per split (null = full split)
    save_every_epochs: int = 10                                   # save weights-only epoch_N.pt every N epochs (0 disables)
    keep_every_steps: int = 0                                     # save weights-only step_N.pt every N steps (0 disables)
    max_steps: Optional[int] = None                               # optional hard cap on total optimizer steps (smoke tests)
    resume: Optional[str] = None                                  # path to existing run dir to resume from checkpoints/last.pt
    stats_path: Optional[str] = None                              # optional explicit stats.json (else Stage-1 wm_run or computed)

    def __post_init__(self) -> None:
        """Validate positive loop counts and non-negative intervals."""
        if self.epochs < 1:
            raise ValueError(f"train.epochs must be >= 1; got {self.epochs}")
        if self.batch_size < 1:
            raise ValueError(f"train.batch_size must be >= 1; got {self.batch_size}")
        if self.num_workers < 0:
            raise ValueError(f"train.num_workers must be >= 0; got {self.num_workers}")
        if self.log_every < 1:
            raise ValueError(f"train.log_every must be >= 1; got {self.log_every}")
        if self.val_every_epochs < 0:
            raise ValueError(f"train.val_every_epochs must be >= 0; got {self.val_every_epochs}")
        if self.val_batches is not None and self.val_batches < 1:
            raise ValueError(f"train.val_batches must be >= 1 or None; got {self.val_batches}")
        if self.save_every_epochs < 0 or self.keep_every_steps < 0:
            raise ValueError("train.save_every_epochs and keep_every_steps must be >= 0")
        if self.max_steps is not None and self.max_steps < 1:
            raise ValueError(f"train.max_steps must be >= 1 or None; got {self.max_steps}")


@dataclass
class WMDiagnosticsSuiteConfig:
    """Settings for the Stage-1 world-model offline diagnostics suite (keeper/suites/wm_diagnostics.py)."""

    name: str = "wm_diagnostics"                                  # suite module under keeper/suites/wm_diagnostics.py
    split: Optional[str] = None                                   # val split name (None = first available val split)
    batch_size: int = 16                                          # evaluation batch size
    max_batches: int = 10                                         # max batches evaluated for rollout & health metrics
    rollout_horizon: int = 12                                     # open-loop rollout horizon (tests extrapolation past h_train)
    vqa_prompt: Optional[str] = None                              # optional prompt for untouched VLM zero-shot VQA decode probe
    vqa_max_new_tokens: int = 48                                  # max tokens generated for VQA probe

    def __post_init__(self) -> None:
        """Validate suite name and positive counts."""
        if self.name != "wm_diagnostics":
            raise ValueError(f"WMDiagnosticsSuiteConfig.name must be 'wm_diagnostics'; got {self.name!r}")
        if self.batch_size < 1 or self.max_batches < 1 or self.rollout_horizon < 1:
            raise ValueError("batch_size, max_batches, and rollout_horizon must be >= 1")


@dataclass
class ValueDiagnosticsSuiteConfig:
    """Settings for the Stage-2/3 offline value calibration suite (keeper/suites/value_diagnostics.py)."""

    name: str = "value_diagnostics"                               # suite module under keeper/suites/value_diagnostics.py
    split: Optional[str] = None                                   # val split name (None = first available val split)
    batch_size: int = 16                                          # evaluation batch size
    max_batches: int = 10                                         # max batches evaluated
    open_horizon: int = 8                                         # open-loop rollout depth for K_hat calibration checks

    def __post_init__(self) -> None:
        """Validate suite name and positive counts."""
        if self.name != "value_diagnostics":
            raise ValueError(f"ValueDiagnosticsSuiteConfig.name must be 'value_diagnostics'; got {self.name!r}")
        if self.batch_size < 1 or self.max_batches < 1 or self.open_horizon < 0:
            raise ValueError("batch_size and max_batches must be >= 1; open_horizon >= 0")


@dataclass
class RolloutEvalSuiteConfig:
    """Settings for closed-loop online evaluation and Stage-3 rollout collection (keeper/suites/rollout_eval.py)."""

    name: str = "rollout_eval"                                    # suite module under keeper/suites/rollout_eval.py
    env_name: str = "libero"                                      # simulator module under keeper/envs/<env_name>.py
    env_suite: str = "libero_10"                                  # benchmark suite name passed to the env module
    task_indices: Optional[list[int]] = None                      # optional subset of task indices (None = all tasks)
    episodes_per_task: int = 5                                    # episodes evaluated per task
    max_steps: int = 300                                          # max env steps per episode
    render_size: int = 256                                        # simulator render resolution
    blackout_camera: Optional[str] = None                         # optional camera name to black out during occlusion test
    blackout_start_step: int = 0                                  # env step at which blackout begins
    blackout_steps: int = 0                                       # duration of camera blackout in env steps (0 = off)
    save_rollouts_dir: Optional[str] = None                       # optional directory to write collected RolloutSource HDF5s

    def __post_init__(self) -> None:
        """Validate suite name and episode/blackout parameters."""
        if self.name != "rollout_eval":
            raise ValueError(f"RolloutEvalSuiteConfig.name must be 'rollout_eval'; got {self.name!r}")
        if self.episodes_per_task < 1 or self.max_steps < 1 or self.render_size < 1:
            raise ValueError("episodes_per_task, max_steps, and render_size must be >= 1")
        if self.blackout_start_step < 0 or self.blackout_steps < 0:
            raise ValueError("blackout_start_step and blackout_steps must be >= 0")


@dataclass
class TrainSchema:
    """Top-level Hydra schema for ``configs/train.yaml``."""

    name: str = "keeper_wm"                                       # run folder prefix under runs/<name>/<timestamp>/
    seed: int = 0                                                 # global RNG seed
    device: str = "auto"                                          # auto | cuda | cpu | cuda:0 ...
    train: TrainSettings = field(default_factory=TrainSettings)
    perf: TrainPerfSettings = field(default_factory=TrainPerfSettings)
    model: Any = None                                             # populated by model config group
    data: Any = None                                              # populated by data config group
    encoder: Any = None                                           # populated by encoder config group
    policy: Any = None                                            # populated by policy config group (policy_train)
    value: Any = None                                             # populated by value config group (value_train)


@dataclass
class EvalSchema:
    """Top-level Hydra schema for ``configs/eval.yaml``."""

    name: str = "keeper_eval"                                     # results folder prefix
    seed: int = 0                                                 # global RNG seed
    device: str = "auto"                                          # auto | cuda | cpu
    results_dir: str = "results"                                  # root output directory for results.json
    run: Optional[str] = None                                     # single run dir (WM or Value diagnostics)
    checkpoint: str = "best.pt"                                   # checkpoint inside <run>/checkpoints/
    wm_run: Optional[str] = None                                  # WM run dir for composed KeeperAgent eval
    policy_run: Optional[str] = None                              # Policy run dir for composed KeeperAgent eval
    value_run: Optional[str] = None                               # optional Value run dir for composed KeeperAgent eval
    wm_checkpoint: str = "best.pt"
    policy_checkpoint: str = "best.pt"
    value_checkpoint: str = "best.pt"
    perf: PerfSettings = field(default_factory=PerfSettings)
    model: Any = None
    data: Any = None
    encoder: Any = None
    policy: Any = None
    value: Any = None
    planner: Any = None
    suite: Any = None


def register_schemas() -> None:
    """Store all registered dataclass schemas in Hydra's ``ConfigStore``."""
    cs = ConfigStore.instance()                                                   # Hydra's global registry of in-code configs
    cs.store(name="train_schema", node=TrainSchema)
    cs.store(name="eval_schema", node=EvalSchema)
    cs.store(name="perf_schema", node=PerfSettings)                               # shared perf settings block
    cs.store(name="train_perf_schema", node=TrainPerfSettings)                    # training perf settings block

    from keeper.encoders.smolvlm.config import SmolVLMConfig                      # torch-free
    cs.store(group="encoder", name="smolvlm_schema", node=SmolVLMConfig)          # frozen SmolVLM encoder group schema

    from keeper.data.config import MixtureDataConfig                              # torch-free
    cs.store(group="data", name="mixture_schema", node=MixtureDataConfig)         # multi-source weighted mixture data schema
    from keeper.data.sources.libero.config import LiberoDataConfig                # torch-free
    cs.store(group="data", name="libero_schema", node=LiberoDataConfig)           # LIBERO HDF5 + cache data group schema
    from keeper.data.sources.rollouts.config import RolloutDataConfig             # torch-free
    cs.store(group="data", name="rollouts_schema", node=RolloutDataConfig)        # Stage-3 online rollout buffer schema

    from keeper.models.world_model.config import WorldModelConfig                 # torch-free
    cs.store(group="model", name="world_model_schema", node=WorldModelConfig)     # Stage-1 world model schema
    from keeper.models.policy_train.config import PolicyTrainConfig               # torch-free
    cs.store(group="model", name="policy_train_schema", node=PolicyTrainConfig)   # Stage-2/3b policy trainer schema
    from keeper.models.value_train.config import ValueTrainConfig                 # torch-free
    cs.store(group="model", name="value_train_schema", node=ValueTrainConfig)     # Stage-2/3a value trainer schema

    from keeper.models.policies.mlp_policy.config import MLPPolicyConfig          # torch-free
    cs.store(group="policy", name="mlp_policy_schema", node=MLPPolicyConfig)      # minimal MLP reference policy schema

    from keeper.models.values.vlm_value.config import VLMValueConfig              # torch-free
    cs.store(group="value", name="vlm_value_schema", node=VLMValueConfig)         # Perceiver HL-Gauss value head schema

    from keeper.planning.config import RolloutPlannerConfig                       # torch-free
    cs.store(group="planner", name="rollout_ranking_schema", node=RolloutPlannerConfig)

    cs.store(group="suite", name="wm_diagnostics_schema", node=WMDiagnosticsSuiteConfig)
    cs.store(group="suite", name="value_diagnostics_schema", node=ValueDiagnosticsSuiteConfig)
    cs.store(group="suite", name="rollout_eval_schema", node=RolloutEvalSuiteConfig)
