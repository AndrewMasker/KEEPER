# `keeper/encoders`

Frozen pretrained multimodal encoder wrappers for **KEEPER** (always in `.eval()` mode, never receive gradients, excluded from `trainable_state_dict()` checkpoints).

## Contents

| File | What it holds |
| --- | --- |
| [config.py](config.py) | `torch`-free `SmolVLMConfig` dataclass (`model_id`, `text_layers`, `load_vision`, `load_text`, `load_lm_head`) and `SMOLVLM_MODEL_ID` |
| [smolvlm.py](smolvlm.py) | `SmolVLM` wrapper around HuggingFace `SmolVLM-256M-Instruct` (`from_config`, `encode_images`, multi-layer `encode_text` & `encode_multimodal`, `generate_from_tokens`), pure-PyTorch `preprocess_smolvlm_images`, and a CLI smoke script (`python -m keeper.encoders.smolvlm`) |
| [`__init__.py`](__init__.py) | Lazy public exports (`SMOLVLM_MODEL_ID`, `SmolVLMConfig`, `SmolVLM`, `preprocess_smolvlm_images`) |
