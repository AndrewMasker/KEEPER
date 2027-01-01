# `keeper/models/policy_train`

Thin Stage-2 / Stage-3b training wrapper (`model.name = "policy_train"`) that trains any swappable [`Policy`](../policies/README.md) plugin on top of a frozen [`WorldModel`](../world_model/README.md) and cached frozen text features `G_llm`.

Saves **only** `policy.*` weights in `trainable_state_dict()`, so trained policies load cleanly into `KeeperAgent.from_runs`.

## Contents

| File | What it holds |
| --- | --- |
| [config.py](config.py) | `torch`-free `PolicyTrainConfig` (`wm_run`, optional `value_run` / `awr_alpha`, `policy` plugin config, belief-sampling mix, optimization) |
| [model.py](model.py) | `PolicyTrainModel`: frozen WM belief sampling, in-memory `G_llm` prompt cache, optional Stage-3b AWR / Expert Iteration weights, and optimizer/checkpoint hooks |
| [`__init__.py`](__init__.py) | Lazy `build(cfg)` entry point for `keeper.registry.build_model` |
