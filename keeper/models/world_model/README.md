# `keeper/models/world_model`

Task-agnostic Stage-1 predict–correct latent belief world model (`model.name = "world_model"`), ported from `K-WM` with multi-view VLM visual grounding, learned `K_init`, input-side `slot_emb`, and symmetric `(init | closed | open) × (pred | corr)` losses (see [`docs/keeper_architecture.md`](../../../docs/keeper_architecture.md) and [`docs/keeper_training.md`](../../../docs/keeper_training.md)).

## Contents

| File | What it holds |
| --- | --- |
| [config.py](config.py) | `torch`-free `WorldModelConfig`, submodule configs (`PerceptionConfig`, `PredictorConfig`, `CorrectorConfig`, `ProprioReadoutConfig`, `DecoderConfig`), and `WorldModelLossConfig` |
| [predictor.py](predictor.py) | Prediction model **P**: `(K_t, a_t, slot_emb) -> K_hat_{t+1}` with zero-initialized residual and raw-`K` skip |
| [perception.py](perception.py) | Multi-view perception readout **R**: per-camera `cam_emb`, proprio tokens, global queries, and missing-camera support |
| [corrector.py](corrector.py) | Correction model **C**: pairs `(K_hat, z_obs)` with input-side `slot_emb`, zero-initialized residual, and manifold noise |
| [proprio.py](proprio.py) | Proprioception readout **D**\_prop: learned content query cross-attending into `K` |
| [decoder.py](decoder.py) | Multi-view visual token decoder **D**\_vis: full-grid `(n_cam, n_image_tokens, visual_dim)` decoding from `K` |
| [model.py](model.py) | `WorldModel`, `Belief`, `SampledBeliefs`, Stage-1 loss, `decode_visual_raw(K)`, and frozen `sample_beliefs()` helper |
| [`__init__.py`](__init__.py) | Lazy `build(cfg)` entry point for `keeper.registry.build_model` and lazy public exports |
