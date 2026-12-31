# `keeper/data`

LIBERO HDF5 dataset loading, normalization statistics, demo inspection (with optional MuJoCo replay), and offline SmolVLM-256M visual token caching.

Kept free of `keeper.models.*` imports (`AGENTS.md`); all saved paths and stats use portable POSIX relative paths and UTF-8 JSON so an external SSD dataset/cache moves cleanly across Linux, macOS, and Windows.

## Contents

| File | What it holds |
| --- | --- |
| [config.py](config.py) | `torch`-free `LiberoDataConfig` Hydra schema, suite/camera/proprio constants (`LIBERO_SUITES`, `CAMERA_HDF5_KEYS`, `PROPRIO_DIMS`), and `resolve_data_path()` (`KEEPER_DATA_ROOT` / `KEEPER_CACHE_DIR` env-var fallback) |
| [libero.py](libero.py) | Pure HDF5/NumPy reader: upright un-mirrored `orient_libero_frame()` (pure vertical flip), `parse_task_prompt()`, `detect_noop_steps()`, `discover_task_files()`, `extract_proprio_parts()`, and `read_demo()` |
| [stats.py](stats.py) | Single source of truth for boundary unit conversions: `LiberoStats` (quantile `q01`/`q99` actions, per-field z-scored proprioception, SmolVLM token standardize & un-standardize), `RunningChannelStats`, and `compute_action_proprio_stats()` |
| [datasets.py](datasets.py) | Worker-safe `LiberoWindowDataset` supporting raw HDF5 RGB and cached SmolVLM tokens, arbitrary start offsets (`cache_stride=1` default, `cache_stride > 1` supported), optional on-the-fly `filter_noops`, and suite-level or per-task splits |
| [inspect.py](inspect.py) | Standalone demo inspection CLI (`python -m keeper.data.inspect`): prints prompt/shapes/ranges/no-ops, saves upright contact sheets & GIFs, and optionally replays demos in MuJoCo (`--mujoco` / `--viewer`, lazy-importing `libero`/`robosuite`) |
| [cache.py](cache.py) | Standalone resumable offline SmolVLM token caching CLI (`python -m keeper.data.cache`) writing per-task float16 HDF5 caches and portable `stats.json` |
| [`__init__.py`](__init__.py) | Package marker |
