# `tests`

Offline CPU test suite (`uv run pytest`) requiring zero network downloads.

## Contents

| File | What it holds |
| --- | --- |
| [conftest.py](conftest.py) | Shared offline CPU fixtures (`FakeSmolVLMBackbone`, `FakeSmolVLMTokenizer`, `fake_smolvlm_parts`, `make_fake_libero`, `fake_libero`) |
| [test_blocks.py](test_blocks.py) | Unit tests for `keeper.models.blocks`: idempotent `K_norm` layers and norm-invariant scale helpers, `MultiHeadAttention` (SDPA vs. explicit attention, QK-Norm), `Transformer`, `mark_cudagraph_step`, `make_2d_sincos`, and token embeddings |
| [test_data_agnostic.py](test_data_agnostic.py) | Offline CPU unit tests verifying dataset-agnosticism with a synthetic non-LIBERO `EpisodeSource`, deterministic random `val_fraction` splits, weighted `MixtureWindowDataset`, train-only `DatasetStats` isolation, and shape compatibility checks |
| [test_encoder_agnostic.py](test_encoder_agnostic.py) | Offline CPU unit tests verifying VLM/encoder-agnosticism with a synthetic non-SmolVLM `VLMEncoder` plugin, `build_encoder` dispatch, `keeper.data.cache` CLI `--encoder` / `--model-id` caching, `WindowDataset` parity, and strict import boundaries |
| [test_foundation.py](test_foundation.py) | Unit tests for core infrastructure: `torch`-free Hydra schemas (`keeper.config.schema`), `keeper.perf`, `keeper.progress`, `keeper.registry` (`build_model`, `build_policy`, `build_value`, `build_encoder`, `build_data_source`, `get_suite`, `get_env_hook`), and `keeper.runs` (`weights_only=True` checkpoints, `trainable_state_dict()`, `load_run`) |
| [test_libero_data.py](test_libero_data.py) | Offline CPU unit tests for the LIBERO data source plugin: `torch`-free `LiberoDataConfig`, upright un-mirrored `orient_libero_frame`, no-op detection, `DatasetStats` unit round-trips, resumable HTTP Range `keeper.download`, `keeper.data.inspect`, offline `keeper.data.cache`, `WindowDataset`, and strict package boundaries |
| [test_pipeline_e2e.py](test_pipeline_e2e.py) | End-to-end offline CPU pipeline test: Hydra schema composition, Stage-1 WM train + resume + `wm_diagnostics`, Stage-2 Policy & Value training with frozen Stage-1 stats, `value_diagnostics`, `KeeperAgent` + `RolloutRankingPlanner` + `rollout_eval` (with camera blackout & `RolloutSource` capture), Stage-3a `MixtureDataConfig`, and package import boundaries |
| [test_policy_and_value.py](test_policy_and_value.py) | Unit tests for `MLPPolicy`, `PolicyTrainModel` (BC + AWR + prompt caching + trainable checkpoint isolation), `hl_gauss_targets` / `VLMValueHead` (single + conservative ensemble), `ValueTrainModel` (`progress`, `dmc`, `td`, cross-task negatives, EMA target), and `RolloutRankingPlanner` |
| [test_smolvlm.py](test_smolvlm.py) | Offline CPU unit tests for the `keeper.encoders.smolvlm` plugin: `VLMEncoder` protocol conformance, pure-PyTorch image preprocessing, freezing/eval lock, physical layer truncation without final RMSNorm, `encode_images` / `encode_text` / `encode_multimodal` / `generate_from_tokens`, stage pruning, and CLI smoke test |
| [test_world_model.py](test_world_model.py) | Unit tests for Stage-1 `WorldModel`: `torch`-free config validation, learned `K_init`, zero-init residual identity with input-side `slot_emb`, missing-camera `camera_indices`, `set_stats` / `decode_visual_raw` round-trip, symmetric closed/open loss + gradients, and `sample_beliefs()` |
| [`__init__.py`](__init__.py) | Package marker |
