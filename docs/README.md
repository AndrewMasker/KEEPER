# Docs

Design documents and contributor guidelines for **KEEPER**.

## Contents

| File | What it holds |
| --- | --- |
| [keeper_architecture.md](keeper_architecture.md) | Full architecture design: task-agnostic predict–correct world model (**K**, **P**, **C**, **R**, **D**\_prop, **D**\_vis), Conditional Flow Matching policy prior (**π**), frozen SmolVLM-256M + Perceiver Value Tower (**V**), and horizon-agnostic rollout ranking planner |
| [keeper_training.md](keeper_training.md) | Three-stage training strategy (Stage 1 LIBERO-90 WM pretraining, Stage 2 multi-suite **π**/**V** training, Stage 3a/3b online buffer refinement and Expert Iteration), unit boundaries, rollout stability, and evaluation plan |
| [style.md](style.md) | Code, comments, docstrings, configs, tests, Markdown, and git conventions |
