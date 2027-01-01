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

1. **Task-agnostic world model (Stage 1):** A predict–correct filter (**P**, **C**, **R**) tracks multi-view frozen **SmolVLM-256M** visual tokens (`64` tokens/cam, `d_vlm = 576`) and proprioception into a persistent latent belief **K** (`n_K = 64, d_K = 256`), grounded by **D**\_prop and **D**\_vis.
2. **Probabilistic policy prior `π` (Stage 2):** A Conditional Flow Matching head predicting one **P**-aligned action chunk (`frameskip = 4`) from **K** and once-per-command cached **SmolLM2-135M** (layer 15) text features.
3. **VLM-grounded value head `V` (Stage 2 & 3a):** Decodes **K** back into SmolVLM-256M's raw projector scale (`unnorm(D_vis(K))`), runs frozen **SmolVLM-256M** truncated at 50% depth (`15` of `30` layers), and scores progress with a Perceiver-style Value Tower outputting 51-bin **HL-Gauss** logits.
4. **Horizon-agnostic planner:** Batched closed-loop rollouts of **π** + **P** ranked in a single batched **V** pass.

## Quick start

```bash
uv sync && uv run ruff check . && uv run pytest
```

A single `uv sync` installs everything—including PyTorch, SmolVLM (`transformers`), HDF5 tools, and the LIBERO simulator stack (`hf-libero`, `robosuite`, `mujoco < 3.4`) with no CMake or C++ build step.

## Code layout

This repository is being built milestone by milestone; only implemented modules exist on disk (see [docs/keeper_architecture.md](docs/keeper_architecture.md) and [docs/keeper_training.md](docs/keeper_training.md) for the full design):

```text
keeper/
  download.py         resumable HTTP downloader & dataset-dispatched CLI (python -m keeper.download)
  perf.py             device-resolved precision, torch.compile, and fused AdamW controls
  progress.py         console status lines and timed stages without extra GPU syncs
  registry.py         dynamic model/encoder/data-source/suite loader (config name == module name)
  runs.py             run folders: config.yaml, metrics.jsonl, atomic weights_only=True checkpoints
  config/             torch-free Hydra dataclass schemas and register_schemas()
  data/               dataset- and encoder-agnostic window/mixture datasets, DatasetStats, cache, inspect
    sources/libero/   LIBERO HDF5 EpisodeSource plugin, downloader, and lazy MuJoCo replay
  encoders/           encoder-agnostic VLMEncoder protocol, BaseEncoderConfig, and VLM plugins
    smolvlm/          default frozen SmolVLM-256M plugin (vision tokens, truncated LLM states, VQA probe)
  models/
    blocks/           shared pre-norm Transformer, idempotent K norms, and token embeddings
docs/                 architecture, training/evaluation design docs, and style guide
tests/                offline CPU test suite (zero network downloads)
```
