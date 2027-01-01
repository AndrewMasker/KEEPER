# General Architecture

This guide explains how the **KEEPER** repository is organized today and how every implemented module connects end to end. It assumes no prior familiarity with the codebase.

For the full multi-stage research design (including modules not implemented yet), see [keeper_architecture.md](keeper_architecture.md) and [keeper_training.md](keeper_training.md).

---

## 1. Big picture: decoupled components + thin trainers + runtime composer

**KEEPER** (*Knowledge Estimation and Evaluation for Policy-guided Efficient Rollouts*) builds a fast, language-conditioned System-1 robotic manipulation controller on top of a task-agnostic predict–correct latent belief world model.

The codebase separates **pure neural components** from **stage-specific training wrappers** and **runtime composition** so you can train one Stage-1 world model and iterate rapidly on many different policies, value heads, and planners on top of it:

- **Core infrastructure (`keeper/perf.py`, `keeper/progress.py`, `keeper/registry.py`, `keeper/runs.py`, `keeper/config/`, `keeper/train.py`, `keeper/eval.py`):** `torch`-free Hydra config schemas, device-resolved precision / `torch.compile` / fused-AdamW controls, dynamic component loading (`name == module name`), atomic `weights_only=True` checkpoints with frozen-backbone exclusion, and Hydra training/evaluation entry points.
- **Shared neural building blocks (`keeper/models/blocks/`):** Pre-norm `MultiHeadAttention` (fused SDPA + explicit attention weight readout + optional boolean `kv_mask` + per-head QK-Norm), `TransformerMLP`, `TransformerBlock`, `Transformer`, `mark_cudagraph_step`, `make_2d_sincos`, idempotent parameter-free `K_norm` layers (`rmsnorm`, `layernorm`, `sphericalnorm`) with norm-invariant scale helpers, and bias-free token embeddings (`PatchPositionEmbedding`, `VisualEmbedding`, `Vec2TokensEmbedding`).
- **Encoder-agnostic VLM plugin layer (`keeper/encoders/`) + SmolVLM-256M plugin (`keeper/encoders/smolvlm/`):** `torch`-free `VLMEncoder` protocol (`base.py`) and `BaseEncoderConfig` (`config.py`), loaded dynamically via `build_encoder(cfg)`.
- **Dataset- and encoder-agnostic data pipeline (`keeper/download.py`, `keeper/data/`) + source plugins (`libero/`, `rollouts/`):** Duck-typed `EpisodeSource` plugin interface, deterministic per-task random holdout splitting (`split_episodes_by_task`), single-source-of-truth train-only `DatasetStats`, worker-safe `WindowDataset` and weighted `MixtureWindowDataset`, source-agnostic inspection and offline VLM token caching, plus concrete plugins for LIBERO HDF5 suites and Stage-3 online rollout buffers.
- **Stage-1 World Model (`keeper/models/world_model/`):** Task-agnostic predict–correct belief filter (**P**, **R**, **C**, **D**\_prop, **D**\_vis) with learned `K_init`, input-side `slot_emb`, zero-init residual outputs, registered VLM stats buffers (`decode_visual_raw`), and a frozen `sample_beliefs()` helper for downstream training.
- **Swappable Policy plugin slot (`keeper/models/policies/`) + `PolicyTrainModel` (`keeper/models/policy_train/`):** `Policy` protocol + `BasePolicyConfig`, a minimal `mlp_policy` reference baseline, and the Stage-2 BC / Stage-3b AWR trainer that wraps frozen `WorldModel` + cached text-only `VLMEncoder` (+ optional frozen `ValueHead`) and saves **only** `policy.*` weights.
- **Swappable Value plugin slot (`keeper/models/values/`) + `ValueTrainModel` (`keeper/models/value_train/`):** `ValueHead` protocol + `BaseValueConfig`, the Perceiver-style 51-bin float32 HL-Gauss `VLMValueHead` (`vlm_value`, with optional conservative ensembling), and the Stage-2 / Stage-3a trainer (`progress`, `dmc`, `td` modes, cross-task negative sampling, EMA target tower) that saves **only** `value.*` weights.
- **Horizon-agnostic planner, runtime agent, envs, & eval suites (`keeper/planning/`, `keeper/agent.py`, `keeper/envs/`, `keeper/suites/`):** `RolloutRankingPlanner` (`N × H` batched closed-loop rollouts + single batched `V` pass), `KeeperAgent` sharing **one** frozen `VLMEncoder` across all components, simulator-agnostic `ManipEnv` protocol + lazy-imported `LiberoEnv`, and three eval suites (`wm_diagnostics`, `value_diagnostics`, `rollout_eval`).

---

## 2. How the pieces pipe together

### End-to-end training & runtime flow

```text
Stage 0 — Offline cache & train-only stats (keeper.data.cache)
  EpisodeSource -> frozen vision-only VLMEncoder -> <cache>/<source>/<subset>/<task>_tokens.h5
  Train-only episodes -> <cache>/stats.json (action q01/q99, proprio mean/std, VLM token mean/std)

Stage 1 — World Model (python -m keeper.train model=world_model)
  Cached tokens + proprio + action -> WorldModel (P, R, C, D_prop, D_vis)
  Saves: runs/<wm_run>/{config.yaml, stats.json, checkpoints/{last,best}.pt}

Stage 2a — Policy (python -m keeper.train model=policy_train policy=<name> model.wm_run=...)
  Reuses frozen <wm_run>/stats.json + frozen WorldModel.sample_beliefs() + text-only VLMEncoder (prompt cache)
  Saves ONLY policy.* weights -> runs/<policy_run>/checkpoints/{last,best}.pt

Stage 2b — Value Head (python -m keeper.train model=value_train value=vlm_value model.wm_run=...)
  Reuses frozen <wm_run>/stats.json + frozen WorldModel.sample_beliefs() -> decode_visual_raw(K)
  -> frozen text+connector VLMEncoder.encode_multimodal() -> VLMValueHead (HL-Gauss + cross-task negatives)
  Saves ONLY value.* weights -> runs/<value_run>/checkpoints/{last,best}.pt

Inference & Stage 3 Online Collection (python -m keeper.eval suite=rollout_eval ...)
  KeeperAgent.from_runs(wm_run=..., policy_run=..., value_run=...)
    -> loads ONE shared VLMEncoder in VRAM (vision + truncated text)
    -> step_belief(obs, action) via WorldModel (P, R, C)
    -> act(belief) via RolloutRankingPlanner (N x H closed-loop pi+P rollouts -> 1 batched V pass)
    -> optionally saves episodes to RolloutSource HDF5 (online_success / online_failure)
    -> cache rollouts with keeper.data.cache -> mix with demos via MixtureDataConfig -> Stage 3a/3b
```

### Dataset-agnostic data, caching, and inspection flow

Core data code (`base.py`, `config.py`, `stats.py`, `datasets.py`, `cache.py`, `inspect.py`) never imports any concrete dataset plugin or concrete VLM encoder plugin. Every dataset lives under `keeper/data/sources/<name>/` and implements the `EpisodeSource` protocol ([`keeper/data/base.py`](../keeper/data/base.py)), returning upright, un-mirrored `uint8` RGB frames alongside raw actions and named proprioception fields:

```text
1. Download (dispatched by --dataset <name>; stdlib HTTP Range resume):
   uv run python -m keeper.download --dataset libero --suites ... --out <root>

2. Inspect & optional simulator replay (source-agnostic; lazy simulator imports):
   uv run python -m keeper.data.inspect --dataset libero --root <root> --suite ... --episode 0

3. Offline VLM token cache & train-only stats (source- and encoder-agnostic; vision encoder only):
   uv run python -m keeper.data.cache --dataset libero --encoder smolvlm --root <root> --out <cache> ...

4. Window & mixture loading for training/eval (PyTorch Datasets):
   train_ds, val_datasets = build_datasets(cfg, num_frames=..., stats=...)
     -> canonical batch keys: obs.{visual, proprio}, action, progress, step_indices,
        prompt, source, subset, task, episode, success, episode_length, outcome
```

### SmolVLM internal flow

Inside HuggingFace `transformers`, `HuggingFaceTB/SmolVLM-256M-Instruct` loads via `AutoModelForImageTextToText` as an `Idefics3ForConditionalGeneration`:

```text
Idefics3ForConditionalGeneration
├── model (Idefics3Model)
│   ├── vision_model   SigLIP-B/16, 512 x 512 -> 32 x 32 = 1024 patches x 768
│   ├── connector      4 x 4 pixel shuffle + Linear(12288 -> 576) -> 64 tokens x 576
│   └── text_model     SmolLM2-135M (LlamaModel): embed_tokens -> layers[0..29] -> norm
└── lm_head            Linear(576 -> vocab_size), retained only when load_lm_head=True
```

[`SmolVLM`](../keeper/encoders/smolvlm/model.py) implements [`VLMEncoder`](../keeper/encoders/base.py) with four public methods (`encode_images`, `encode_text`, `encode_multimodal`, `generate_from_tokens`) composing two shared internal helpers (`_run_text_model` and `_build_multimodal_inputs`). When `load_lm_head=False`, upper layers past `max(text_layers)` and `lm_head` are physically dropped **in memory only** (and layer-30's final `RMSNorm` is replaced with `nn.Identity()` when `max(text_layers) < 30`) so layer-$k$ outputs match exact raw `hidden_states[k]`.

---

## 3. How configs work (`torch`-free dataclasses + Hydra `ConfigStore`)

Every setting, its type, and its default live once in a `torch`-free Python dataclass registered in [`register_schemas()`](../keeper/config/schema.py). YAMLs under [`configs/`](../configs/README.md) only select defaults and cross-group interpolations (`${data.frameskip}`, `${encoder.visual_dim}`, etc.). See [configs.md](configs.md) for the full table of registered schemas.

All schema modules are verified `torch`-free in automated subprocess tests so Hydra composition and validation never require importing PyTorch or model code. Unknown keys fail loudly via OmegaConf `ConfigKeyError`, and invalid values fail loudly in dataclass `__post_init__` checks.

---

## 4. Plugin architecture, runtime perf, and checkpoints

- **Names are modules ([`keeper/registry.py`](../keeper/registry.py)):**
  - `build_model(cfg)` imports `keeper/models/<cfg["name"]>/` and calls `build(cfg)`.
  - `build_policy(cfg)` imports `keeper/models/policies/<cfg["name"]>/` and calls `build(cfg)` returning a `Policy`.
  - `build_value(cfg)` imports `keeper/models/values/<cfg["name"]>/` and calls `build(cfg)` returning a `ValueHead`.
  - `build_encoder(cfg)` imports `keeper/encoders/<cfg["name"]>/` and calls `build(cfg)` returning a `VLMEncoder`.
  - `build_data_source(cfg)` imports `keeper/data/sources/<cfg["name"]>/` and calls `build(cfg)` returning an `EpisodeSource`.
  - `get_suite(name)` imports `keeper/suites/<name>.py` and returns `run(cfg, model, device)`.
  - `get_env_hook(env_name, attr)` lazily imports `keeper/envs/<env_name>.py` and returns the requested factory/hook.
- **Duck-typed model contract:** Training and checkpoint utilities expect `from_config(cfg)`, `loss(batch) -> (loss, parts)`, `configure_optimizers() -> list[Optimizer]`, `train_window() -> (frames, frameskip)`, optional `trainable_state_dict()`, optional `set_stats(stats)`, optional `on_optimizer_step()`, and optional `configure_perf(perf)`.
- **Dedicated `perf:` surface ([`keeper/perf.py`](../keeper/perf.py)):** Hardware speedups (`precision`, `compile`, `compile_mode`, `fused_optimizer`) stay decoupled from model architecture configs; see [performance.md](performance.md).
- **Safe plain checkpoints & frozen Stage-1 stats ([`keeper/runs.py`](../keeper/runs.py), [`keeper/train.py`](../keeper/train.py)):** Every run saves `config.yaml`, `stats.json`, `metrics.jsonl`, and atomic `weights_only=True` checkpoints (`last.pt`, `best.pt`, `epoch_N.pt`, `step_N.pt`). Stage-2/3 runs automatically reuse `<wm_run>/stats.json` so action, proprioception, and VLM token normalization match Stage-1 bit-for-bit, and `trainable_state_dict()` ensures policy runs save only `policy.*` and value runs save only `value.*` (excluding frozen WM/VLM weights).

---

## 5. Subsystems

### Shared building blocks (`keeper/models/blocks/`)
- [`blocks.py`](../keeper/models/blocks/blocks.py): `MultiHeadAttention` (fused SDPA default + explicit `return_attn=True` fallback + optional boolean `kv_mask` + optional per-head `RMSNorm` QK-Norm), `TransformerMLP`, `TransformerBlock`, `Transformer`, `mark_cudagraph_step`, and `make_2d_sincos`.
- [`norms.py`](../keeper/models/blocks/norms.py): parameter-free idempotent `K_norm` layers (`make_K_norm`, `SphericalNorm`) guaranteeing `norm(K + 0) = K` at initialization, plus norm-invariant scale helpers (`K_coord_scale`, `K_noise_sigma`, `K_var_gamma`, `K_dist_tau`).
- [`embeddings.py`](../keeper/models/blocks/embeddings.py): bias-free `PatchPositionEmbedding`, `VisualEmbedding`, and `Vec2TokensEmbedding`.

### Stage-1 World Model (`keeper/models/world_model/`)
- [`config.py`](../keeper/models/world_model/config.py): `torch`-free `WorldModelConfig`, submodule configs (`PerceptionConfig`, `PredictorConfig`, `CorrectorConfig`, `ProprioReadoutConfig`, `DecoderConfig`), and `WorldModelLossConfig`.
- [`predictor.py`](../keeper/models/world_model/predictor.py): `Predictor` (**P**) with input-side `slot_emb` outside the residual skip before `K_norm`, zero-init `out_proj`, and train-time manifold noise.
- [`perception.py`](../keeper/models/world_model/perception.py): `MultiViewPerceptionReadout` (**R**) fusing multi-view visual tokens (`cam_emb` + 2D patch positions), proprioception tokens, and global queries into slot-aligned `z_obs`, supporting partial-camera `camera_indices`.
- [`corrector.py`](../keeper/models/world_model/corrector.py): `Corrector` (**C**) updating raw `K_hat` from slot-wise `(K_hat, z_obs)` pairs with input-side `slot_emb`, zero-init `out_proj`, and train-time manifold noise.
- [`proprio.py`](../keeper/models/world_model/proprio.py) & [`decoder.py`](../keeper/models/world_model/decoder.py): `ProprioReadout` (**D**\_prop) and `MultiViewDecoder` (**D**\_vis) decoding the full multi-camera visual grid.
- [`model.py`](../keeper/models/world_model/model.py): `WorldModel` owning learned `K_init` and `slot_emb` (`weight_decay=0.0`), registered float32 `vlm_mean`/`vlm_std` buffers synced via `set_stats()`, `decode_visual_raw(K)`, full Stage-1 loss (`init` / `closed` / `open` × `pred` / `corr` + dynamics/representation/variance terms), and frozen `sample_beliefs()` helper returning 50/50 closed-loop `K` and open-loop `K_hat` transitions.

### Swappable Policies (`keeper/models/policies/`) & Trainer (`keeper/models/policy_train/`)
- [`policies/base.py`](../keeper/models/policies/base.py): `torch`-free `BasePolicyConfig` and `Policy` protocol requiring just two methods: `loss(K, G_llm, G_mask, action, *, weights=None)` and `sample(K, G_llm, G_mask, *, noise=None, noise_scale=1.0)`.
- [`policies/mlp_policy/`](../keeper/models/policies/mlp_policy/README.md): tiny deterministic cross-attention + MLP reference plugin used as a working baseline and template for building custom policies (such as Conditional Flow Matching). See [`keeper/models/policies/README.md`](../keeper/models/policies/README.md) for the exact step-by-step recipe to plug in a new policy.
- [`policy_train/`](../keeper/models/policy_train/README.md): `PolicyTrainModel` loading frozen `WorldModel` + text-only `VLMEncoder` (with an in-memory prompt cache) + optional frozen `ValueHead` (for Stage-3b AWR weighting and `filter_success_only`), exposing only `policy.*` in `trainable_state_dict()`.

### Swappable Value Heads (`keeper/models/values/`) & Trainer (`keeper/models/value_train/`)
- [`values/base.py`](../keeper/models/values/base.py): `torch`-free `BaseValueConfig` and `ValueHead` protocol (`forward`, `score`, `loss`).
- [`values/vlm_value/`](../keeper/models/values/vlm_value/README.md): `VLMValueHead` Perceiver-style Value Tower reading `[H_vlm, K]` (supporting multi-tap `H_vlm` and padding masks), float32 51-bin HL-Gauss (`hl_gauss_targets`, `hl_gauss_expected`), and optional multi-tower conservative ensemble (`mu_V - beta * sigma_V` with minibatch bootstrap).
- [`value_train/`](../keeper/models/value_train/README.md): `ValueTrainModel` handling cross-task negative sampling, Stage-2 `progress` and Stage-3a `dmc` / `td` target modes, frozen EMA target tower updates (`on_optimizer_step()`), and exposing only `value.*` in `trainable_state_dict()`.

### Planner, Runtime Agent, Envs, & Eval Suites
- [`keeper/planning/rollout_ranking.py`](../keeper/planning/rollout_ranking.py): horizon-agnostic `RolloutRankingPlanner` executing `N × H` batched closed-loop rollouts (`π` + `P`) followed by one batched `V` pass (with an `N=1` raw-policy fast path skipping `V`).
- [`keeper/agent.py`](../keeper/agent.py): `KeeperAgent` loading independent WM, Policy, and Value runs while instantiating **one** shared frozen `VLMEncoder` in VRAM (`from_runs`, `set_goal`, `init_belief`, `act`, `step_belief`).
- [`keeper/envs/`](../keeper/envs/README.md): `torch`-free `ManipEnv` protocol (`base.py`) and lazy-imported `LiberoEnv` (`libero.py`).
- [`keeper/suites/`](../keeper/suites/README.md): offline `wm_diagnostics.py` (multi-horizon rollout error, copy baseline, RankMe, attention entropy, optional VQA probe), offline `value_diagnostics.py` (closed vs. open progress ranking accuracy, goal-match AUC, success-vs-failure AUC), and online `rollout_eval.py` (simulator rollout evaluation, optional camera blackout tests, and Stage-3 `RolloutSource` HDF5 recording).

### Frozen VLM encoders (`keeper/encoders/`) & Data pipeline (`keeper/data/`)
- [`keeper/encoders/`](../keeper/encoders/README.md): `VLMEncoder` protocol (`base.py`), `BaseEncoderConfig` (`config.py`), and `smolvlm/` plugin.
- [`keeper/data/`](../keeper/data/README.md): `EpisodeSource` protocol (`base.py`), `BaseDataConfig` / `MixtureDataConfig` (`config.py`), `DatasetStats` (`stats.py`), `WindowDataset` / `MixtureWindowDataset` (`datasets.py`), `inspect.py`, `cache.py`, `sources/libero/`, and `sources/rollouts/` (Stage-3 HDF5 writer, `RolloutSource`, and buffer outcome auditor).

---

## 6. Units at boundaries

Every boundary conversion lives once in [`keeper/data/stats.py`](../keeper/data/stats.py), while source-specific frame orientation (such as LIBERO's OpenGL vertical flip) is encapsulated inside each plugin's `read_rgb()`:

| Quantity | Dataset / Env units | Model units | Notes |
| --- | --- | --- | --- |
| **RGB frames** | Source-native uint8 frames (e.g. MuJoCo OpenGL bottom-row-first in LIBERO) | Upright, un-mirrored `(3, H, W)` preprocessed inside the active `VLMEncoder` | Each `EpisodeSource.read_rgb()` delivers upright uint8 frames (`orient_libero_frame` flips height only, never mirroring left↔right) |
| **VLM visual tokens** | Raw frozen encoder projector outputs `(n_cam, n_image_tokens, visual_dim)` | Raw scale into **R**; standardized `(x - mu_vlm) / sigma_vlm` for **D**\_vis MSE loss | `WorldModel.decode_visual_raw(K)` un-standardizes via saved `vlm_mean`/`vlm_std` buffers before entering frozen VLM |
| **Actions** | Raw per-step env commands (e.g. LIBERO 7-D `OSC_POSE` in `[-1, 1]`) | Quantile `q01`/`q99` -> `[-1, 1]`, clipped `[-1.5, 1.5]`, chunked `(frameskip, action_dim)` | Binary gripper `{-1, +1}` maps `-1 -> -1`, `+1 -> +1`; fit strictly on Stage-1 train splits and reused across Stage 2/3 |
| **Proprioception** | Raw physical fields per source (e.g. LIBERO `ee_pos`, `ee_ori`, `gripper_states`, `joint_states`) | Per-dimension z-scored vector concatenated in `proprio_keys` order | `stats.json` stores stats by field name so models can pick any subset and fail loudly if a field is absent |

### Cross-OS external SSD portability
Nothing written to disk by `keeper.download`, `keeper.data.cache`, or `DatasetStats` stores absolute host paths or symlinks: cache files live under `<cache>/<source>/<subset>/<task>_tokens.h5` with POSIX relative `source_rel_path` metadata, stats serialize as UTF-8 JSON, and writes commit atomically via `.tmp`/`.part` renames. Pointing `data.root` / `data.cache` (or `KEEPER_DATA_ROOT` / `KEEPER_CACHE_DIR`) at an external SSD mount works across Linux, macOS, and Windows.

---

## 7. Offline CPU testing (`tests/`)

All tests run on CPU with zero network downloads and without launching MuJoCo or OpenGL (`uv run pytest`). [`tests/conftest.py`](../tests/conftest.py) provides reusable offline fixtures (`FakeSmolVLMBackbone`, `FakeSmolVLMTokenizer`, `make_fake_libero` / `fake_libero`).

Test suites cover every layer and strict package import boundaries: [`test_blocks.py`](../tests/test_blocks.py), [`test_foundation.py`](../tests/test_foundation.py), [`test_smolvlm.py`](../tests/test_smolvlm.py), [`test_encoder_agnostic.py`](../tests/test_encoder_agnostic.py), [`test_libero_data.py`](../tests/test_libero_data.py), [`test_data_agnostic.py`](../tests/test_data_agnostic.py), [`test_world_model.py`](../tests/test_world_model.py), [`test_policy_and_value.py`](../tests/test_policy_and_value.py), and [`test_pipeline_e2e.py`](../tests/test_pipeline_e2e.py) (full Hydra composition + Stage 1 -> Stage 2 -> `KeeperAgent` + `RolloutRankingPlanner` + `rollout_eval` + `RolloutSource` -> Stage 3a `MixtureDataConfig` + import boundary verification).
