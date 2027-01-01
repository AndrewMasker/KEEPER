# `keeper/models/values/vlm_value`

Perceiver-style HL-Gauss Value Tower plugin (`value.name = "vlm_value"`) from [`docs/keeper_architecture.md`](../../../../docs/keeper_architecture.md) §3.7.

## Contents

| File | What it holds |
| --- | --- |
| [config.py](config.py) | `torch`-free `VLMValueConfig(BaseValueConfig)` (`d_V`, `n_q_V`, `depth`, `n_bins`, `hl_sigma_ratio`, `n_ensemble`, `ensemble_beta`, `bootstrap_prob`) |
| [model.py](model.py) | `VLMValueHead`, `hl_gauss_targets()`, and `hl_gauss_expected()` |
| [`__init__.py`](__init__.py) | Lazy `build(cfg)` entry point for `keeper.registry.build_value` |
