# `keeper`

Main Python package for **KEEPER** (*Knowledge Estimation and Evaluation for Policy-guided Efficient Rollouts*). See [`docs/keeper_architecture.md`](../docs/keeper_architecture.md) and [`docs/keeper_training.md`](../docs/keeper_training.md) for the full design.

## Core modules

| File | What it does |
| --- | --- |
| [agent.py](agent.py) | Runtime `KeeperAgent` composing frozen `WorldModel`, `Policy`, `ValueHead`, `RolloutRankingPlanner`, and one shared `VLMEncoder` |
| [download.py](download.py) | Generic HTTP Range resume file downloader and dataset-dispatched CLI (`python -m keeper.download --dataset libero ...`) |
| [eval.py](eval.py) | Hydra CLI (`python -m keeper.eval`) dispatching evaluation suites (`wm_diagnostics`, `value_diagnostics`, `rollout_eval`) |
| [perf.py](perf.py) | Resolves and applies `cfg.perf` runtime controls (precision, TF32/bf16 autocast, `torch.compile`, fused AdamW) |
| [progress.py](progress.py) | Console status lines (`Progress` with warmup-aware EMA ETA) and timed `stage()` blocks without extra GPU syncs |
| [registry.py](registry.py) | Dynamic component loader: `build_model`, `build_policy`, `build_value`, `build_encoder`, `build_data_source`, `get_suite`, and `get_env_hook` |
| [runs.py](runs.py) | Run directory utilities: saving resolved `config.yaml`, appending `metrics.jsonl`, atomic `weights_only=True` checkpoints (`last.pt`, `best.pt`, `epoch_N.pt`, `step_N.pt`), and `load_run()` |
| [train.py](train.py) | Hydra CLI (`python -m keeper.train`) supporting Stage-1 world model, Stage-2/3b policy, and Stage-2/3a value training with resume & frozen Stage-1 stats |
| [`__init__.py`](__init__.py) | Package marker |

## Subpackages

| Folder | What it holds |
| --- | --- |
| [config/](config/README.md) | `torch`-free Hydra dataclass schemas and `register_schemas()` |
| [data/](data/README.md) | Dataset- and encoder-agnostic window/mixture datasets, `DatasetStats`, offline token caching, episode inspection, and source plugins (`sources/libero/`, `sources/rollouts/`) |
| [encoders/](encoders/README.md) | Encoder-agnostic `VLMEncoder` protocol, `BaseEncoderConfig`, and frozen VLM plugins (`smolvlm/`) |
| [envs/](envs/README.md) | Simulator-agnostic `ManipEnv` protocol and lazy-imported simulator adapters (`libero.py`) |
| [models/](models/README.md) | Shared neural blocks, Stage-1 `world_model`, `policies/` plugin slot, `values/` plugin slot, and thin Stage-2/3 trainers (`policy_train/`, `value_train/`) |
| [planning/](planning/README.md) | Horizon-agnostic batched closed-loop `RolloutRankingPlanner` (`N × H` rollouts + single batched `V` pass) |
| [suites/](suites/README.md) | Dataset-, encoder-, and simulator-agnostic evaluation suites (`wm_diagnostics`, `value_diagnostics`, `rollout_eval`) |
