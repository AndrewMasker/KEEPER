# Performance Guide

This guide explains the runtime speedups implemented in [`keeper/perf.py`](../keeper/perf.py), how the dedicated `perf:` schema works, and the precision invariants required across KEEPER.

Every `perf.*` setting, its type, and its default live once in [`keeper/config/schema.py`](../keeper/config/schema.py) (`PerfSettings` and `TrainPerfSettings`).

---

## 1. Design: One Dedicated `perf:` Surface

Hardware and execution controls live under `perf:` rather than inside model architecture configs:

- **Model configs** hold architecture settings (widths, depths, heads, `text_layers`) that define weights and travel with a run's saved `config.yaml`.
- **`perf:`** holds hardware-dependent speedups (`precision`, `compile`, `compile_mode`, `fused_optimizer`) that trade only speed, memory, or float rounding—never checkpoint layout.

### How `perf:` wires into models

1. `resolve_perf(cfg.perf, device)` ([`keeper/perf.py`](../keeper/perf.py)) validates every key, sets global PyTorch TF32 flags, and resolves every `"auto"` value into a frozen `ResolvedPerf` dataclass for the active device.
2. `format_perf(perf, include_train=...)` and `perf_summary_dict(perf)` produce human-readable startup log lines and JSON-friendly metadata so there is never ambiguity about what `"auto"` chose.
3. `apply_perf(model, perf)` invokes the model's optional duck-typed `model.configure_perf(perf)` hook (or falls back to in-place `model.compile(mode=perf.compile_mode)` when compiling a model without the hook).

### Implemented `perf.*` settings

See [`keeper/config/schema.py`](../keeper/config/schema.py) for exact defaults.

| Key | Where | Valid values | What it controls |
| --- | --- | --- | --- |
| `perf.precision` | shared (`PerfSettings`) | `auto \| bf16 \| tf32 \| fp32` | Global TF32 matmul/cuDNN flags and CUDA `bfloat16` autocast |
| `perf.compile` | shared (`PerfSettings`) | `auto \| on \| off` | Enables `torch.compile` (`auto` -> on on CUDA, off on CPU) |
| `perf.compile_mode` | shared (`PerfSettings`) | `default \| reduce-overhead \| max-autotune \| max-autotune-no-cudagraphs` | TorchInductor compilation mode |
| `perf.fused_optimizer` | training (`TrainPerfSettings`) | `auto \| on \| off` | Single-kernel fused `AdamW` on CUDA (`auto` -> on on CUDA, off on CPU) |

---

## 2. Numerical precision (`perf.precision`)

Handled by `configure_precision(precision, device)` in [`keeper/perf.py`](../keeper/perf.py):

| Mode | Behavior on CUDA | Behavior on CPU | Notes |
| --- | --- | --- | --- |
| `fp32` | Full float32 everywhere; TF32 explicitly reset to `"highest"` / `allow_tf32=False`. | Full float32. | Safe reference baseline; resetting global flags prevents leakage from earlier runs in the same process. |
| `tf32` | Enables TF32 for fp32 matmuls (`"high"`) and cuDNN convolutions; autocast disabled. | Float32 (TF32 is CUDA-only). | Faster fp32 matmuls on Ampere+ with full fp32 activation memory. |
| `bf16` | Enables `torch.autocast("cuda", dtype=torch.bfloat16)` + TF32 on Ampere+ (`sm_80+`). Raises `RuntimeError` on pre-Ampere GPUs. | Gracefully resolves to `fp32` with autocast disabled so GPU configs still run cleanly in CPU tests. | Fastest mode (~½ activation VRAM, no `GradScaler` needed since `bf16` keeps fp32's exponent range). |
| `auto` | Picks `bf16` when native CUDA `bfloat16` is supported (`including_emulation=False`), else `fp32`. | Resolves to `fp32`. | Portable default across laptops, CPU CI, and Ampere/Hopper GPUs. |

### Float32 invariants under `bf16` autocast

Per [`AGENTS.md`](../AGENTS.md) and [`docs/keeper_training.md`](keeper_training.md):
- **Losses and scores stay float32:** All loss terms, paired token distances, variance floors, HL-Gauss targets/logits, and planner scores must be computed in float32.
- **Explicit `eps=1e-6` on `RMSNorm`:** Both [`MultiHeadAttention`](../keeper/models/blocks/blocks.py) (per-head QK-Norm) and [`make_K_norm`](../keeper/models/blocks/norms.py) (`"rmsnorm"`) pass explicit `eps=1e-6` so `bf16` does not fall back to PyTorch's dtype-dependent epsilon (`~7.8e-3` in `bf16` vs. `~1.2e-7` in `fp32`).

---

## 3. Compilation and CUDA Graphs (`perf.compile`, `mark_cudagraph_step`)

- When `perf.compile` resolves to `True`, [`resolve_perf`](../keeper/perf.py) sets `os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")` to keep FMA fusion enabled and silence Triton 3.9 deprecation warnings.
- Models should compile hot inner transformer stacks **in place** (`mod.compile(...)`) rather than wrapping the outer model so checkpoint `state_dict` keys remain clean (`_orig_mod.` never leaks into checkpoints).
- [`mark_cudagraph_step`](../keeper/models/blocks/blocks.py) calls `torch.compiler.cudagraph_mark_step_begin()` before repeatedly invoking an in-place compiled module inside recurrent training windows or multi-step rollouts, preventing `reduce-overhead` / `max-autotune` CUDA Graph output buffers from being overwritten across steps.

---

## 4. Fused optimizers and cross-device checkpoint resume (`perf.fused_optimizer`)

- `perf.fused_optimizer` lets CUDA runs use single-kernel fused `AdamW` while CPU runs stay unfused.
- [`load_checkpoint`](../keeper/runs.py) patches each optimizer group's `fused` flag to the **active machine's** setting *before* calling `opt.load_state_dict(...)` and aligns scalar `step` tensors onto `param.device` (for fused/capturable) or CPU (for unfused). That means a `last.pt` saved on a fused CUDA GPU resumes cleanly on CPU or another GPU with a different `perf.fused_optimizer` setting.
