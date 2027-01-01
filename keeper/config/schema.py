"""Typed, torch-free dataclass schemas for Hydra configs.

Hydra merges these schemas under the YAML (each YAML lists its schema first in
``defaults:``), so a misspelled key or wrong type fails at startup instead of
being silently ignored.

Every setting, its type and its default lives once in a dataclass here (or in
its component's own torch-free ``config.py`` module). ``register_schemas()``
must run before Hydra composes any config.
"""

from __future__ import annotations

from dataclasses import dataclass

from hydra.core.config_store import ConfigStore

PRECISIONS = ("auto", "bf16", "tf32", "fp32")                                          # allowed perf.precision values
TOGGLES = ("auto", "on", "off")                                                        # allowed perf.* toggle values
COMPILE_MODES = ("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs")  # torch.compile modes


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


def register_schemas() -> None:
    """Store all registered dataclass schemas in Hydra's ``ConfigStore``."""
    cs = ConfigStore.instance()                                                   # Hydra's global registry of in-code configs
    cs.store(name="perf_schema", node=PerfSettings)                               # shared perf settings block
    cs.store(name="train_perf_schema", node=TrainPerfSettings)                    # training perf settings block
    from keeper.encoders.config import SmolVLMConfig                              # torch-free
    cs.store(name="smolvlm_schema", node=SmolVLMConfig)                           # frozen SmolVLM-256M encoder settings block
    from keeper.data.config import MixtureDataConfig                              # torch-free
    cs.store(group="data", name="mixture_schema", node=MixtureDataConfig)         # multi-source weighted mixture data schema
    from keeper.data.sources.libero.config import LiberoDataConfig                # torch-free
    cs.store(group="data", name="libero_schema", node=LiberoDataConfig)           # LIBERO HDF5 + cache data group schema
