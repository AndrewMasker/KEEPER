# `keeper/data/sources/rollouts`

Stage-3 online rollout buffer [`EpisodeSource`](../../base.py) plugin (`data.name = "rollouts"`). Stores collected online success and failure rollouts as upright, portable HDF5 files (`<root>/<outcome>/<task>_rollouts.h5`) so they plug directly into `keeper.data.cache`, `WindowDataset`, `MixtureWindowDataset`, and `keeper.data.inspect`.

## Contents

| File | What it holds |
| --- | --- |
| [config.py](config.py) | `torch`-free `RolloutDataConfig(BaseDataConfig)` and `ROLLOUT_OUTCOMES` |
| [source.py](source.py) | `RolloutSource`, `write_rollout_episode()`, and `audit_rollout_buffer()` |
| [`__init__.py`](__init__.py) | Lazy `build(cfg)` and `build_cli_source(...)` hooks |
