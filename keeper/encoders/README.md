# `keeper/encoders`

Frozen pretrained multimodal encoder wrappers for **KEEPER** (always in `.eval()` mode, never receive gradients, excluded from `trainable_state_dict()` checkpoints).

## Contents

| File | What it holds |
| --- | --- |
| [smolvlm.py](smolvlm.py) | `SmolVLM` wrapper around HuggingFace `SmolVLM-256M-Instruct` (`encode_images`, `encode_text`, `encode_multimodal`, `generate_from_tokens`), pure-PyTorch `preprocess_smolvlm_images`, and a CLI smoke script (`python -m keeper.encoders.smolvlm`) |
| [`__init__.py`](__init__.py) | Public exports (`SMOLVLM_MODEL_ID`, `SmolVLM`, `preprocess_smolvlm_images`) |
