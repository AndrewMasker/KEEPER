# `keeper/encoders/smolvlm`

Default frozen **SmolVLM-256M-Instruct** encoder plugin (`encoder.name = "smolvlm"`), loaded dynamically by `keeper.registry.build_encoder`.

## Contents

| File | What it holds |
| --- | --- |
| [config.py](config.py) | `torch`-free `SmolVLMConfig(BaseEncoderConfig)` dataclass and `SMOLVLM_MODEL_ID` |
| [model.py](model.py) | Frozen `SmolVLM` wrapper implementing `VLMEncoder`, pure-PyTorch `preprocess_smolvlm_images`, and CLI smoke test |
| [`__init__.py`](__init__.py) | Lazy `build(cfg)` entry point for `keeper.registry.build_encoder` and lazy public exports |
| [`__main__.py`](__main__.py) | CLI entry point for `uv run python -m keeper.encoders.smolvlm` |
