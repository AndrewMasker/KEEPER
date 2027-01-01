# KEEPER

**KEEPER** (*Knowledge Estimation and Evaluation for Policy-guided Efficient Rollouts*) is a fast, language-conditioned robotic manipulation controller built on a task-agnostic predict–correct latent belief world model.

- Codebase architecture: [docs/general_architecture.md](docs/general_architecture.md)
- CLI guide: [docs/cli_guide.md](docs/cli_guide.md)
- Configs: [docs/configs.md](docs/configs.md)
- Performance: [docs/performance.md](docs/performance.md)
- Method design: [docs/keeper_architecture.md](docs/keeper_architecture.md) & [docs/keeper_training.md](docs/keeper_training.md)
- Code & docs style: [docs/style.md](docs/style.md)

## Overview

KEEPER separates modeling the physical world from solving a task into four modular components:

1. **Task-agnostic world model (Stage 1):** A predict–correct filter (**P**, **C**, **R**) tracks multi-view frozen **VLMEncoder** visual tokens (default **SmolVLM-256M**) and proprioception into a persistent latent belief **K** with learned `K_init` and input-side `slot_emb`, grounded by **D**\_prop and **D**\_vis (`keeper/models/world_model/`).
2. **Swappable policy head `π` (Stage 2 / 3b):** Plugin slot under `keeper/models/policies/` (`Policy` protocol + `BasePolicyConfig`) with a tiny `mlp_policy` reference baseline and the `PolicyTrainModel` harness (`keeper/models/policy_train/`) supporting BC, cached prompt text features, and Stage-3b AWR weighting—ready for plugging in a Conditional Flow Matching policy without touching the rest of the stack.
3. **VLM-grounded value head `V` (Stage 2 / 3a):** Decodes **K** back into raw VLM projector scale (`decode_visual_raw(K)`), runs frozen truncated **VLMEncoder**, and scores progress via a Perceiver-style Value Tower (`keeper/models/values/vlm_value/`) outputting 51-bin float32 **HL-Gauss** logits with optional conservative ensembling, trained by `ValueTrainModel` (`progress`, `dmc`, and `td` modes + cross-task negatives).
4. **Horizon-agnostic planner & runtime agent:** `RolloutRankingPlanner` (`keeper/planning/`) runs batched closed-loop `N × H` rollouts of **π** + **P** ranked in a single batched **V** pass, composed inside `KeeperAgent` (`keeper/agent.py`) sharing one frozen `VLMEncoder` in VRAM.

## Quick start

```bash
uv sync && uv run ruff check . && uv run pytest
```

A single `uv sync` installs everything—including PyTorch, SmolVLM (`transformers`), HDF5 tools, and the LIBERO simulator stack (`hf-libero`, `robosuite`, `mujoco < 3.4`) with no CMake or C++ build step.

## Code layout

```text
configs/              Hydra YAMLs (schemas listed first in defaults:, never duplicating defaults)
keeper/
  agent.py            runtime KeeperAgent sharing one frozen VLMEncoder across WM, Policy, Value, Planner
  download.py         resumable HTTP downloader & dataset-dispatched CLI (python -m keeper.download)
  eval.py             Hydra eval entry point (python -m keeper.eval)
  perf.py             device-resolved precision, torch.compile, and fused AdamW controls
  progress.py         console status lines and timed stages without extra GPU syncs
  registry.py         dynamic model/policy/value/encoder/data-source/suite/env loader (name == module)
  runs.py             run folders: config.yaml, metrics.jsonl, atomic weights_only=True checkpoints
  train.py            Hydra train entry point (python -m keeper.train) for Stage 1, 2, and 3
  config/             torch-free Hydra dataclass schemas and register_schemas()
  data/               dataset- and encoder-agnostic window/mixture datasets, DatasetStats, cache, inspect
    sources/libero/   LIBERO HDF5 EpisodeSource plugin, downloader, and lazy MuJoCo replay
    sources/rollouts/ Stage-3 online rollout HDF5 EpisodeSource plugin, writer, and buffer auditor
  encoders/           encoder-agnostic VLMEncoder protocol, BaseEncoderConfig, and VLM plugins
    smolvlm/          default frozen SmolVLM-256M plugin (vision tokens, truncated LLM states, VQA probe)
  envs/               simulator-agnostic ManipEnv protocol and lazy-imported simulator adapters (libero.py)
  models/
    blocks/           shared pre-norm Transformer (with kv_mask), idempotent K norms, token embeddings
    world_model/      Stage-1 predict–correct WorldModel (P, R, C, D_prop, D_vis, learned K_init)
    policies/         Policy protocol, BasePolicyConfig, and swappable plugins (mlp_policy reference)
    policy_train/     Stage-2 BC / Stage-3b AWR policy trainer saving only policy weights
    values/           ValueHead protocol, BaseValueConfig, and VLMValueHead (HL-Gauss + ensemble)
    value_train/      Stage-2 / Stage-3a value trainer (progress / dmc / td + cross-task negatives)
  planning/           horizon-agnostic batched closed-loop RolloutRankingPlanner
  suites/             eval suites (wm_diagnostics, value_diagnostics, rollout_eval)
docs/                 architecture, CLI, config, performance, method design, and style guides
tests/                offline CPU test suite (zero network downloads, no MuJoCo/OpenGL launch)
```
