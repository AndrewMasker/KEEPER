"""Runtime performance controls: precision, torch.compile and fused optimizers.

All hardware/execution speedups live under ``cfg.perf`` (``PerfSettings`` /
``TrainPerfSettings`` in keeper/config/schema.py) instead of being scattered
across train, eval, model and planner configs. This module resolves ``"auto"``
values for the active device, applies global PyTorch flags, and configures any
model through an optional duck-typed ``model.configure_perf(perf)`` hook.

Why separate from ``cfg.model``:
- Architecture settings (depth, heads, widths) define the weights and travel
  with a run's saved ``config.yaml``.
- Performance settings (bf16 vs. fp32, torch.compile, fused AdamW) depend on
  the GPU running *now* and never change checkpoint keys, so they can be
  changed freely on the command line even when evaluating a saved run.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any

import torch
from torch import nn

from keeper.config.schema import COMPILE_MODES, PRECISIONS, TOGGLES


@dataclass(frozen=True)
class ResolvedPerf:
    """Concrete, device-resolved performance settings active for a run (no ``"auto"`` left)."""

    precision: str          # "bf16" | "tf32" | "fp32"
    compile: bool           # whether torch.compile is enabled
    compile_mode: str       # passed to Module.compile(mode=...)
    fused_optimizer: bool   # whether AdamW uses fused=True
    amp: dict[str, Any]     # kwargs for torch.autocast(**perf.amp)


def _cuda_bf16_supported(device: torch.device) -> bool:
    """True on CUDA GPUs with native bfloat16 Tensor Cores (Ampere / sm_80 and newer)."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    with torch.cuda.device(device):                         # query the requested GPU, not always cuda:0
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))


def configure_precision(precision: str, device: torch.device) -> tuple[str, dict[str, Any]]:
    """Validate and resolve ``precision``, set global TF32 flags, and return ``(resolved, autocast_kwargs)``.

    ``"auto"`` selects ``"bf16"`` on Ampere+ CUDA GPUs and ``"fp32"`` on CPU or
    pre-Ampere GPUs. Calling this with ``"fp32"`` resets global TF32 flags so
    an earlier ``"tf32"`` / ``"bf16"`` call in the same process does not leak.
    """
    if precision not in PRECISIONS:
        raise ValueError(f"perf.precision must be one of {PRECISIONS}; got {precision!r}")

    if precision == "auto":                                 # highest precision speedup supported on this device
        resolved = "bf16" if _cuda_bf16_supported(device) else "fp32"
    elif precision == "bf16" and device.type != "cuda":     # CPU runs fp32 so GPU configs still run cleanly in tests
        resolved = "fp32"
    elif precision == "bf16" and not _cuda_bf16_supported(device):
        raise RuntimeError("perf.precision=bf16 was requested, but this CUDA GPU does not support native bfloat16; "
                           "use perf.precision=auto or perf.precision=fp32")
    else:
        resolved = precision

    allow_tf32 = resolved in ("tf32", "bf16")               # TF32 accelerates any remaining fp32 matmuls on Ampere+
    # Reset on fp32 too so an earlier tf32/bf16 call in the same process does not leak.
    torch.set_float32_matmul_precision("high" if allow_tf32 else "highest")
    if torch.cuda.is_available():                           # cuDNN convolutions
        torch.backends.cudnn.allow_tf32 = allow_tf32
    amp = {
        "device_type": device.type,
        "dtype": torch.bfloat16,
        # On CPU, resolved is already "fp32" above so logs and results.json match actual execution.
        "enabled": resolved == "bf16" and device.type == "cuda",
    }
    return resolved, amp


def _resolve_toggle(value: str, name: str, auto_value: bool) -> bool:
    """Validate a ``"auto" | "on" | "off"`` toggle and return a concrete bool."""
    if value not in TOGGLES:
        raise ValueError(f"perf.{name} must be one of {TOGGLES}; got {value!r}")
    if value == "auto":
        return auto_value
    return value == "on"


def resolve_perf(perf_cfg: Any, device: torch.device) -> ResolvedPerf:
    """Validate ``cfg.perf``, configure global precision flags, and resolve every ``"auto"`` option."""
    precision_raw = perf_cfg["precision"]
    compile_raw = perf_cfg["compile"]
    compile_mode = perf_cfg["compile_mode"]

    if compile_mode not in COMPILE_MODES:
        raise ValueError(f"perf.compile_mode must be one of {COMPILE_MODES}; got {compile_mode!r}")

    # Precision also sets the global TF32 matmul / cuDNN flags.
    precision, amp = configure_precision(precision_raw, device)

    # Compile on CUDA by default; leave off on CPU so tests and laptop runs skip C++ Inductor startup.
    use_compile = _resolve_toggle(compile_raw, "compile", auto_value=(device.type == "cuda"))
    if use_compile:
        # Triton 3.9 warns when TRITON_DEFAULT_FP_FUSION is unset (default changes in 3.10).
        # Keep FMA fusion enabled for speed unless the user explicitly set the env var.
        os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

    # TrainPerfSettings carries fused_optimizer; shared PerfSettings omits it.
    fused_raw = perf_cfg["fused_optimizer"] if "fused_optimizer" in perf_cfg else "off"
    fused_optimizer = _resolve_toggle(fused_raw, "fused_optimizer", auto_value=(device.type == "cuda"))

    return ResolvedPerf(
        precision=precision,
        compile=use_compile,
        compile_mode=compile_mode,
        fused_optimizer=fused_optimizer,
        amp=amp,
    )


def apply_perf(model: nn.Module, perf: ResolvedPerf) -> None:
    """Apply resolved runtime settings to ``model`` via its optional ``configure_perf`` hook.

    Models that implement ``configure_perf(perf)`` record ``fused_optimizer``
    and compile only their hot transformer stacks in-place so checkpoint
    ``state_dict`` keys stay clean. Models without the hook still get in-place
    ``model.compile(...)`` when asked.
    """
    hook = getattr(model, "configure_perf", None)
    if hook is not None:
        hook(perf)
    elif perf.compile:
        model.compile(mode=perf.compile_mode)


def format_perf(perf: ResolvedPerf, include_train: bool = False) -> str:
    """One-line human-readable summary of the resolved perf settings for startup logs."""
    parts = [
        f"precision={perf.precision}",
        f"compile={'on (' + perf.compile_mode + ')' if perf.compile else 'off'}",
    ]
    if include_train:
        parts.append(f"fused_optimizer={'on' if perf.fused_optimizer else 'off'}")
    return ", ".join(parts)


def perf_summary_dict(perf: ResolvedPerf) -> dict[str, Any]:
    """JSON-friendly record of the active perf settings for results files."""
    return {
        "precision": perf.precision,
        "compile": perf.compile,
        "compile_mode": perf.compile_mode,
    }
