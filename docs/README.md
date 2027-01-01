# Docs

Codebase guides, CLI recipes, design documents, and contributor conventions for **KEEPER**.

## Contents

| File | What it holds |
| --- | --- |
| [general_architecture.md](general_architecture.md) | End-to-end walkthrough of everything implemented today: data/cache/inspect pipeline, SmolVLM internals, schemas, registry, checkpoints, units, and offline CPU tests |
| [cli_guide.md](cli_guide.md) | Practical CLI recipes for downloading datasets (`--dataset libero`), inspecting/replaying episodes, smoke-testing SmolVLM, building namespaced token caches with train-only `stats.json`, and moving an external SSD across machines |
| [configs.md](configs.md) | How `torch`-free dataclasses, Hydra's `ConfigStore`, strict `from_config` validation, and portable SSD path resolution work |
| [performance.md](performance.md) | Runtime speedups (`keeper/perf.py`), `bf16`/`tf32`/`fp32` precision invariants, `mark_cudagraph_step`, and cross-device fused optimizer resume |
| [style.md](style.md) | Code, comments, docstrings, configs, tests, Markdown, and git conventions |
| [keeper_architecture.md](keeper_architecture.md) | Full architecture design: task-agnostic predict–correct world model (**K**, **P**, **C**, **R**, **D**\_prop, **D**\_vis), Conditional Flow Matching policy prior (**π**), frozen SmolVLM-256M + Perceiver Value Tower (**V**), and horizon-agnostic rollout ranking planner |
| [keeper_training.md](keeper_training.md) | Three-stage training strategy (Stage 1 LIBERO-90 WM pretraining, Stage 2 multi-suite **π**/**V** training, Stage 3a/3b online buffer refinement and Expert Iteration), unit boundaries, rollout stability, and evaluation plan |
