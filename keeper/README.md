# `keeper`

Main Python package for **KEEPER** (*Knowledge Estimation and Evaluation for Policy-guided Efficient Rollouts*). See [`docs/keeper_architecture.md`](../docs/keeper_architecture.md) and [`docs/keeper_training.md`](../docs/keeper_training.md) for the full design.

## Core modules

| File | What it does |
| --- | --- |
| [download.py](download.py) | Generic HTTP Range resume file downloader and dataset-dispatched CLI (`python -m keeper.download --dataset libero ...`) |
| [perf.py](perf.py) | Resolves and applies `cfg.perf` runtime controls (precision, TF32/bf16 autocast, `torch.compile`, fused AdamW) |
| [progress.py](progress.py) | Console status lines (`Progress` with warmup-aware EMA ETA) and timed `stage()` blocks without extra GPU syncs |
| [registry.py](registry.py) | Dynamic component loader: `build_model` (`keeper/models/<name>/`), `build_encoder` (`keeper/encoders/<name>/`), `build_data_source` (`keeper/data/sources/<name>/`), and `get_suite` (`keeper/suites/<name>.py`) |
| [runs.py](runs.py) | Run directory utilities: saving resolved `config.yaml`, appending `metrics.jsonl`, atomic `weights_only=True` checkpoints (`last.pt`, `best.pt`, `epoch_N.pt`, `step_N.pt`), and `load_run()` |
| [`__init__.py`](__init__.py) | Package marker |

## Subpackages

| Folder | What it holds |
| --- | --- |
| [config/](config/README.md) | `torch`-free Hydra dataclass schemas and `register_schemas()` |
| [data/](data/README.md) | Dataset- and encoder-agnostic window/mixture datasets, `DatasetStats`, offline token caching, episode inspection, and source plugins (`sources/libero/`) |
| [encoders/](encoders/README.md) | Encoder-agnostic `VLMEncoder` protocol, `BaseEncoderConfig`, and frozen VLM plugins (`smolvlm/`) |
| [models/](models/README.md) | Shared neural building blocks and model implementations |
