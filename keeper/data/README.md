# `keeper/data`

Dataset- and encoder-agnostic trajectory window loading, weighted multi-source mixtures, normalization statistics, episode inspection, and offline VLM visual token caching.

Kept strictly free of `keeper.models.*` and concrete `keeper.encoders.<name>` imports (`AGENTS.md`); core modules below never import from `keeper/data/sources/*` directly. All cached token files and `stats.json` use portable POSIX relative paths (`<cache>/<source>/<subset>/<task>_tokens.h5`) and UTF-8 JSON so an external SSD dataset/cache moves cleanly across Linux, macOS, and Windows.

## Contents

| File / Folder | What it holds |
| --- | --- |
| [base.py](base.py) | `torch`-free `EpisodeMeta`, `EpisodeData`, `EpisodeSource` protocol, `cache_file_for_episode()`, deterministic random `split_episodes_by_task()`, `detect_noop_steps()`, and `concat_proprio()` |
| [config.py](config.py) | `torch`-free `BaseDataConfig`, `MixtureSourceEntry`, `MixtureDataConfig` (`data/mixture_schema`), and `resolve_data_path()` (`KEEPER_DATA_ROOT` / `KEEPER_CACHE_DIR` env-var fallback) |
| [stats.py](stats.py) | Single source of truth for boundary unit conversions: `DatasetStats` (quantile `q01`/`q99` actions, per-field z-scored proprioception, VLM token standardize & un-standardize), `RunningChannelStats`, `compute_action_proprio_stats()`, `compute_mixture_action_proprio_stats()`, and `compute_vlm_token_stats()` |
| [datasets.py](datasets.py) | Worker-safe `WindowDataset`, stratified weighted `MixtureWindowDataset`, train-only `compute_train_stats()`, and `build_datasets()` returning `(train_dataset, named_val_datasets)` |
| [inspect.py](inspect.py) | Dataset-agnostic episode inspection CLI (`python -m keeper.data.inspect`): prints prompt/shapes/ranges/no-ops, saves upright contact sheets & GIFs, plays looping multi-camera OpenCV previews (`--viewer`), and delegates optional simulator replay (`--replay` / `--mujoco`) to the source plugin |
| [cache.py](cache.py) | Dataset- and encoder-agnostic resumable offline VLM token caching CLI (`python -m keeper.data.cache --encoder ...`) writing namespaced per-task float16 HDF5 caches and train-scoped portable `stats.json` |
| [sources/](sources/README.md) | Concrete `EpisodeSource` dataset plugins loaded dynamically by `keeper.registry.build_data_source` (currently [libero/](sources/libero/README.md)) |
| [`__init__.py`](__init__.py) | Package marker |
