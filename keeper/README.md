# `keeper`

Main Python package for **KEEPER** (*Knowledge Estimation and Evaluation for Policy-guided Efficient Rollouts*). See [`docs/keeper_architecture.md`](../docs/keeper_architecture.md) and [`docs/keeper_training.md`](../docs/keeper_training.md) for the full design.

## Core modules

| File | What it does |
| --- | --- |
| [perf.py](perf.py) | Resolves and applies `cfg.perf` runtime controls (precision, TF32/bf16 autocast, `torch.compile`, fused AdamW) |
| [progress.py](progress.py) | Console status lines (`Progress` with warmup-aware EMA ETA) and timed `stage()` blocks without extra GPU syncs |
| [registry.py](registry.py) | Dynamic component loader: `build_model` imports `keeper/models/<name>/` and calls `build(cfg)`, and `get_suite` imports `keeper/suites/<name>.py` and returns `run` |
| [runs.py](runs.py) | Run directory utilities: saving resolved `config.yaml`, appending `metrics.jsonl`, atomic `weights_only=True` checkpoints (`last.pt`, `best.pt`, `epoch_N.pt`, `step_N.pt`), and `load_run()` |
| [`__init__.py`](__init__.py) | Package marker |

## Subpackages

| Folder | What it holds |
| --- | --- |
| [config/](config/README.md) | `torch`-free Hydra dataclass schemas and `register_schemas()` |
| [encoders/](encoders/README.md) | Frozen pretrained multimodal encoders (`SmolVLM` wrapper around `SmolVLM-256M-Instruct`) |
| [models/](models/README.md) | Shared neural building blocks and model implementations |
