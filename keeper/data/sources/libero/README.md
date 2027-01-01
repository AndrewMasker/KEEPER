# `keeper/data/sources/libero`

LIBERO HDF5 dataset source plugin for **KEEPER**.

Owns all LIBERO-specific details—suite allowlists (`libero_spatial`, `libero_object`, `libero_goal`, `libero_10`, `libero_90`), HDF5 camera and proprioception key mappings, MuJoCo's pure vertical orientation flip (`orient_libero_frame`), HuggingFace downloading, and lazy-imported MuJoCo replay—so nothing outside this package knows about LIBERO's on-disk format.

## Contents

| File | What it holds |
| --- | --- |
| [`__init__.py`](__init__.py) | Exports `build(cfg)` (for `keeper.registry.build_data_source`) plus CLI hooks `build_cli_source` and `read_file_episode` |
| [config.py](config.py) | `torch`-free `LiberoDataConfig` (`data/libero_schema`) and `LIBERO_SUITES`, `TARGET_SUITES`, `CAMERA_HDF5_KEYS`, `PROPRIO_DIMS`, `LIBERO_HZ` |
| [source.py](source.py) | `LiberoSource` implementing `EpisodeSource` (lazy per-worker HDF5 handles, upright RGB flipping, suite + seeded random `val_fraction` splits) and HDF5 reader helpers |
| [download.py](download.py) | Resumable HuggingFace LIBERO HDF5 suite downloader dispatched by `python -m keeper.download --dataset libero` |
| [replay.py](replay.py) | Lazy-imported offscreen MuJoCo replay (`replay_episode`) rendering all cameras with optional live `on_step` streaming for `python -m keeper.data.inspect --mujoco` |
