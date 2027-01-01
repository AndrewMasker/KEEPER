# `keeper/models/policies/mlp_policy`

Minimal mean-pooling MLP reference baseline (`policy.name = "mlp_policy"`), providing a fast runnable end-to-end smoke baseline and a clean template for custom policies (see [`../README.md`](../README.md)).

## Contents

| File | What it holds |
| --- | --- |
| [config.py](config.py) | `torch`-free `MLPPolicyConfig(BasePolicyConfig)` |
| [model.py](model.py) | `MLPPolicy` implementing `Policy` (`loss` with optional AWR `weights`, `sample` with optional `noise` / `noise_scale`) |
| [`__init__.py`](__init__.py) | Lazy `build(cfg)` entry point for `keeper.registry.build_policy` |
