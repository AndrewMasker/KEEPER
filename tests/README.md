# `tests`

Offline CPU test suite (`uv run pytest`) requiring zero network downloads.

## Contents

| File | What it holds |
| --- | --- |
| [test_blocks.py](test_blocks.py) | Unit tests for `keeper.models.blocks`: idempotent `K_norm` layers and norm-invariant scale helpers, `MultiHeadAttention` (SDPA vs. explicit attention, QK-Norm), `Transformer`, `mark_cudagraph_step`, `make_2d_sincos`, and token embeddings |
| [test_foundation.py](test_foundation.py) | Unit tests for core infrastructure: `torch`-free Hydra schemas (`keeper.config.schema`), `keeper.perf`, `keeper.progress`, `keeper.registry`, and `keeper.runs` (`weights_only=True` checkpoints, `trainable_state_dict()`, `load_run`) |
| [`__init__.py`](__init__.py) | Package marker |
