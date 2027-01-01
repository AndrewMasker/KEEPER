# `keeper/data/sources`

Dataset source plugins dynamically loaded by [`keeper/registry.py`](../../registry.py) (`build_data_source(cfg)`).

Every source plugin is a package under `keeper/data/sources/<name>/` whose `__init__.py` exports `build(cfg) -> EpisodeSource` and whose `config.py` defines a `torch`-free dataclass inheriting `BaseDataConfig` ([`keeper/data/config.py`](../config.py)). Core data utilities (`WindowDataset`, `MixtureWindowDataset`, `DatasetStats`, `cache.py`, `inspect.py`) and all models/training loops never import from this package directly.

## Contents

| Folder | What it holds |
| --- | --- |
| [libero/](libero/README.md) | LIBERO HDF5 `EpisodeSource` plugin, `LiberoDataConfig`, resumable HuggingFace downloader, and lazy-imported MuJoCo replay |
| [rollouts/](rollouts/README.md) | Stage-3 online rollout HDF5 `EpisodeSource` plugin (`online_success`, `online_failure`), atomic episode writer, and buffer outcome auditor |
