# `keeper/models`

Shared neural building blocks and model implementations for **KEEPER**.

Runnable models are packages under `keeper/models/<name>/` whose `__init__.py` exports `build(cfg)` (see [`keeper/registry.py`](../registry.py)). Shared libraries like [`blocks/`](blocks/README.md) deliberately omit `build()`.

## Contents

| Folder | What it holds |
| --- | --- |
| [blocks/](blocks/README.md) | Shared pre-norm `Transformer` stack, idempotent knowledge-state normalizations (`K_norm`), and patch/vector token embeddings |
