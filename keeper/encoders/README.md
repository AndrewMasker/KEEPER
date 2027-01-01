# `keeper/encoders`

Encoder-agnostic frozen VLM plugin layer for **KEEPER** (loaded dynamically by [`keeper/registry.py`](../registry.py) via `build_encoder(cfg)`). Every encoder plugin stays frozen (`requires_grad=False`), locked in `.eval()` mode, and excluded from `trainable_state_dict()` checkpoints.

To add a new VLM backend, add a package under `keeper/encoders/<name>/` whose `config.py` inherits `BaseEncoderConfig` (staying `torch`-free) and whose `__init__.py` exports `build(cfg)` returning a `VLMEncoder`.

## Contents

| File / Folder | What it holds |
| --- | --- |
| [base.py](base.py) | `torch`-free `VLMEncoder` runtime-checkable protocol (`encode_images`, `encode_text`, `encode_multimodal`, `generate_from_tokens`, plus `name`, `model_id`, `n_image_tokens`, `visual_dim`, `text_dim`, `n_taps`) |
| [config.py](config.py) | `torch`-free `BaseEncoderConfig` dataclass shared by all encoder plugins (`name`, `model_id`, `text_layers`, `load_vision`, `load_text`, `load_lm_head`) |
| [smolvlm/](smolvlm/README.md) | Default frozen `SmolVLM-256M-Instruct` plugin (`SmolVLMConfig`, `SmolVLM`, `preprocess_smolvlm_images`, and CLI smoke test) |
| [`__init__.py`](__init__.py) | Lazy public exports (`BaseEncoderConfig`, `VLMEncoder`, `SMOLVLM_MODEL_ID`, `SmolVLMConfig`, `SmolVLM`, `preprocess_smolvlm_images`) |
