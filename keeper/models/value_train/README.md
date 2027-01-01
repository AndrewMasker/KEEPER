# `keeper/models/value_train`

Thin Stage-2 / Stage-3a training wrapper (`model.name = "value_train"`) that trains any swappable [`ValueHead`](../values/README.md) plugin on top of a frozen [`WorldModel`](../world_model/README.md) and frozen truncated [`VLMEncoder`](../../encoders/README.md).

Saves **only** `value.*` weights in `trainable_state_dict()`.

## Contents

| File | What it holds |
| --- | --- |
| [config.py](config.py) | `torch`-free `ValueTrainConfig` (`wm_run`, `value` plugin config, `target_mode` in `progress | dmc | td`, `p_neg`, `gamma`, `ema_tau`) |
| [model.py](model.py) | `ValueTrainModel`, `apply_cross_task_negatives()`, EMA target tower (`on_optimizer_step()`), and optimizer/checkpoint hooks |
| [`__init__.py`](__init__.py) | Lazy `build(cfg)` entry point for `keeper.registry.build_model` |
