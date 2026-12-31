# `keeper/config`

Typed Hydra configuration schemas for top-level entry points and shared config groups.

This package stays `torch`-free so Hydra schemas can be registered and validated without importing PyTorch or model code.

## Contents

| File | What it holds |
| --- | --- |
| [schema.py](schema.py) | Shared `torch`-free config dataclasses (`PerfSettings`, `TrainPerfSettings`), allowed-value constants (`PRECISIONS`, `TOGGLES`, `COMPILE_MODES`), and `register_schemas()` (also registering `smolvlm_schema` from [`keeper/encoders/config.py`](../encoders/config.py)) |
| [`__init__.py`](__init__.py) | Package marker |
