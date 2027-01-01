# `keeper/models`

Shared neural building blocks and model implementations for **KEEPER**.

Runnable models are packages under `keeper/models/<name>/` whose `__init__.py` exports `build(cfg)` (see [`keeper/registry.py`](../registry.py)). Shared libraries like [`blocks/`](blocks/README.md) deliberately omit `build()`.

## Contents

| Folder | What it holds |
| --- | --- |
| [blocks/](blocks/README.md) | Shared pre-norm `Transformer` stack (with optional `kv_mask`), idempotent knowledge-state normalizations (`K_norm`), and patch/vector token embeddings |
| [policies/](policies/README.md) | `Policy` protocol, `BasePolicyConfig`, and swappable policy plugins (working `mlp_policy` reference baseline + slot for your custom policy) |
| [policy_train/](policy_train/README.md) | Thin Stage-2 BC / Stage-3b AWR trainer wrapping frozen `WorldModel`, cached text-only `VLMEncoder`, optional frozen `ValueHead`, and any `Policy` plugin |
| [values/](values/README.md) | `ValueHead` protocol, `BaseValueConfig`, and value head plugins (`vlm_value/` Perceiver-style 51-bin HL-Gauss tower + optional ensemble) |
| [value_train/](value_train/README.md) | Thin Stage-2 / Stage-3a trainer (`progress`, `dmc`, `td` modes, cross-task negative sampling, EMA target tower) wrapping any `ValueHead` plugin |
| [world_model/](world_model/README.md) | Stage-1 task-agnostic predict–correct belief world model (`P`, `R`, `C`, `D_prop`, `D_vis`, learned `K_init`, input-side `slot_emb`) |
