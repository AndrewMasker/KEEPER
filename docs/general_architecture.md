# General Architecture

This guide explains how the **KEEPER** repository is organized today and how every implemented module connects end to end. It assumes no prior familiarity with the codebase.

For the full multi-stage research design (including modules not implemented yet), see [keeper_architecture.md](keeper_architecture.md) and [keeper_training.md](keeper_training.md).

---

## 1. Big picture: what exists today

**KEEPER** (*Knowledge Estimation and Evaluation for Policy-guided Efficient Rollouts*) builds a fast, language-conditioned System-1 robotic manipulation controller on top of a task-agnostic predict–correct latent belief world model.

The repository is built vertically, milestone by milestone, with no placeholder stubs. Today, four foundations are implemented and CPU-tested:

- **Core infrastructure (`keeper/perf.py`, `keeper/progress.py`, `keeper/registry.py`, `keeper/runs.py`, `keeper/config/`):** `torch`-free Hydra config schemas, device-resolved precision / `torch.compile` / fused-AdamW controls, dynamic component loading (`name == module name` for models, VLM encoders, data sources, and eval suites), atomic `weights_only=True` checkpointing with frozen-backbone exclusion, and console progress utilities.
- **Shared neural building blocks (`keeper/models/blocks/`):** Pre-norm `MultiHeadAttention` (fused SDPA + explicit attention weight readout + per-head QK-Norm), `TransformerMLP`, `TransformerBlock`, `Transformer`, `mark_cudagraph_step`, `make_2d_sincos`, idempotent parameter-free `K_norm` layers (`rmsnorm`, `layernorm`, `sphericalnorm`) with norm-invariant scale helpers, and bias-free token embeddings (`PatchPositionEmbedding`, `VisualEmbedding`, `Vec2TokensEmbedding`).
- **Encoder-agnostic VLM plugin layer (`keeper/encoders/`) + SmolVLM-256M plugin (`keeper/encoders/smolvlm/`):** `torch`-free `VLMEncoder` protocol (`base.py`) and `BaseEncoderConfig` (`config.py`), loaded dynamically via `build_encoder(cfg)`. The default `smolvlm` plugin wraps HuggingFace `SmolVLM-256M-Instruct` (`Idefics3ForConditionalGeneration`), always frozen and eval-locked, exposing visual token extraction (`encode_images`), multi-layer LLM feature extraction (`encode_text`, `encode_multimodal`), full-depth text generation (`generate_from_tokens`), and a CLI smoke test.
- **Dataset- and encoder-agnostic data pipeline (`keeper/download.py`, `keeper/data/`) + LIBERO source plugin (`keeper/data/sources/libero/`):** Duck-typed `EpisodeSource` plugin interface, deterministic per-task random holdout splitting (`split_episodes_by_task`), single-source-of-truth train-only `DatasetStats`, worker-safe `WindowDataset` and stratified weighted `MixtureWindowDataset`, source-agnostic episode inspection and offline VLM token caching (dispatched by `--encoder` / `--dataset`, namespaced by source on disk), and the first concrete plugin for LIBERO HDF5 suites (with resumable HuggingFace downloads and lazy-imported MuJoCo replay).

The trainable Stage-1 world model (**P**, **R**, **C**, **D**\_prop, **D**\_vis), Stage-2 policy/value heads (**π**, **V**), planner, and `train.py` / `eval.py` entry points are designed in [keeper_architecture.md](keeper_architecture.md) and [keeper_training.md](keeper_training.md) and will plug directly onto this foundation.

---

## 2. How the implemented pieces pipe together

### Dataset-agnostic data, caching, and inspection flow

Core data code (`base.py`, `config.py`, `stats.py`, `datasets.py`, `cache.py`, `inspect.py`) never imports any concrete dataset plugin or concrete VLM encoder plugin. Every dataset lives under `keeper/data/sources/<name>/` and implements the `EpisodeSource` protocol ([`keeper/data/base.py`](../keeper/data/base.py)), returning upright, un-mirrored `uint8` RGB frames alongside raw actions and named proprioception fields:

```text
1. Download (dispatched by --dataset <name>; stdlib HTTP Range resume):
   uv run python -m keeper.download --dataset libero --suites ... --out <root>
     -> delegates to keeper/data/sources/<dataset>/download.py
     -> writes files atomically via .part -> rename

2. Inspect & optional simulator replay (source-agnostic; lazy simulator imports):
   uv run python -m keeper.data.inspect --dataset libero --root <root> --suite ... --episode 0
     -> prints source/subset/task/prompt/action/proprio/no-op stats
     -> writes upright contact-sheet PNG / animated GIF
     -> --replay / --mujoco / --viewer lazily loads keeper/data/sources/<dataset>/replay.py

3. Offline VLM token cache & train-only stats (source- and encoder-agnostic; vision encoder only):
   uv run python -m keeper.data.cache --dataset libero --encoder smolvlm --root <root> --out <cache> --suites all --no-stats
     -> loads keeper/encoders/<encoder>/ via build_encoder (load_vision=True, load_text=False)
     -> writes resumable per-task float16 <cache>/<source>/<subset>/<task>_tokens.h5
   uv run python -m keeper.data.cache --dataset libero --root <root> --out <cache> --suites libero_90 --stats-only
     -> computes exact action q01/q99, per-field proprio mean/std, and streams float64 (vlm_mean, vlm_std)
        strictly on training suites/episodes (zero val leakage) -> portable <cache>/stats.json

4. Window & mixture loading for training/eval (PyTorch Datasets):
   train_ds, val_datasets = build_datasets(cfg, num_frames=..., stats=...)
     -> single source (e.g. LiberoDataConfig)  -> (WindowDataset, {split_name: WindowDataset})
     -> weighted mixture (MixtureDataConfig)   -> (MixtureWindowDataset, {val_name: WindowDataset})
     -> use_cache=False: reads upright uint8 RGB from EpisodeSource
     -> use_cache=True : reads raw-scale float32 tokens from <cache>/<source>/<subset>/<task>_tokens.h5
     -> canonical batch keys: obs.{visual, proprio}, action, progress, step_indices, prompt, source, subset, task, episode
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

[`SmolVLM`](../keeper/encoders/smolvlm/model.py) implements [`VLMEncoder`](../keeper/encoders/base.py) with four public methods that compose two shared internal helpers (`_run_text_model` and `_build_multimodal_inputs`) with no duplicated code:

```text
encode_images(images)                preprocess (512x512, [-1, 1]) -> vision_model -> connector -> (..., 64, 576)
encode_text(texts)                   tokenize -> embed_tokens -> _run_text_model                -> (B, n_taps, L_g, 576), mask
encode_multimodal(vlm_tokens, texts) _build_multimodal_inputs -> _run_text_model                -> (B, n_taps, L_seq, 576), mask
generate_from_tokens(vlm_tokens, t)  _build_multimodal_inputs -> lm_model.generate(...)         -> list[str]
```

- **Multi-layer taps & non-permanent truncation:** `SmolVLMConfig.text_layers` selects one or more 1-indexed LLM layers (e.g. `[15]` or `[8, 15]`). When `load_lm_head=False`, upper layers past `max(text_layers)` and `lm_head` are physically dropped **in memory only** (and layer-30's final `RMSNorm` is replaced with `nn.Identity()` when `max(text_layers) < 30`) so layer-$k$ outputs match exact raw `hidden_states[k]` at half the LLM memory and compute. Because HuggingFace's disk cache is untouched and frozen SmolVLM weights are excluded from checkpoints, reloading any trained checkpoint with `load_lm_head=True` (for Stage-1 VQA probes or multi-layer probes) works seamlessly and produces bit-for-bit identical tapped features.

---

## 3. How configs work (`torch`-free dataclasses + Hydra `ConfigStore`)

Every setting, its type, and its default live once in a `torch`-free Python dataclass. See [configs.md](configs.md) for the full walkthrough.

- [`keeper/config/schema.py`](../keeper/config/schema.py): `PerfSettings`, `TrainPerfSettings`, allowed-value tuples (`PRECISIONS`, `TOGGLES`, `COMPILE_MODES`), and `register_schemas()`.
- [`keeper/encoders/config.py`](../keeper/encoders/config.py) & [`keeper/encoders/smolvlm/config.py`](../keeper/encoders/smolvlm/config.py): `BaseEncoderConfig`, `SmolVLMConfig` (`encoder/smolvlm_schema`), and `SMOLVLM_MODEL_ID`.
- [`keeper/data/config.py`](../keeper/data/config.py): `BaseDataConfig`, `MixtureSourceEntry`, `MixtureDataConfig` (`data/mixture_schema`), and `resolve_data_path()`.
- [`keeper/data/sources/libero/config.py`](../keeper/data/sources/libero/config.py): `LiberoDataConfig` (`data/libero_schema`), suite/camera/proprio constants, and `LIBERO_HZ`.

All schema modules are verified `torch`-free in automated subprocess tests so Hydra composition and validation never require importing PyTorch or model code. Unknown keys fail loudly via OmegaConf `ConfigKeyError`, and invalid values fail loudly in dataclass `__post_init__` checks.

---

## 4. Plugin architecture, runtime perf, and checkpoints

- **Names are modules ([`keeper/registry.py`](../keeper/registry.py)):**
  - `build_model(cfg)` imports `keeper/models/<cfg["name"]>/` and calls `build(cfg)`.
  - `build_encoder(cfg)` imports `keeper/encoders/<cfg["name"]>/` and calls `build(cfg)` returning a `VLMEncoder`.
  - `build_data_source(cfg)` imports `keeper/data/sources/<cfg["name"]>/` and calls `build(cfg)` returning an `EpisodeSource`.
  - `get_suite(name)` imports `keeper/suites/<name>.py` and returns `run(cfg, model, device)`.
  - Shared libraries such as [`keeper/models/blocks/`](../keeper/models/blocks/README.md), [`keeper/encoders/base.py`](../keeper/encoders/base.py), and [`keeper/encoders/config.py`](../keeper/encoders/config.py) deliberately omit `build()` so they cannot be instantiated as runnable plugins.
- **Duck-typed model contract:** Training and checkpoint utilities expect `from_config(cfg)`, `loss(batch) -> (loss, parts)`, `configure_optimizers() -> list[Optimizer]`, `train_window() -> (frames, frameskip)`, optional `trainable_state_dict()`, and optional `configure_perf(perf)`.
- **Dedicated `perf:` surface ([`keeper/perf.py`](../keeper/perf.py)):** Hardware speedups (`precision`, `compile`, `compile_mode`, `fused_optimizer`) stay decoupled from model architecture configs; see [performance.md](performance.md).
- **Safe plain checkpoints ([`keeper/runs.py`](../keeper/runs.py)):** `save_checkpoint`, `save_best_checkpoint`, `load_checkpoint`, and `load_run` write atomically via `.tmp -> replace()` and load strictly with `weights_only=True`. Frozen pretrained weights excluded by `trainable_state_dict()` are the *only* keys allowed to be absent on load; any missing trainable key or unexpected key raises `RuntimeError`.
- **Console progress ([`keeper/progress.py`](../keeper/progress.py)):** `log`, `stage`, and `Progress` (warmup-aware EMA ETA and rate) run purely on Python floats with zero GPU syncs.

---

## 5. Subsystems implemented so far

### Shared building blocks (`keeper/models/blocks/`)
- [`blocks.py`](../keeper/models/blocks/blocks.py): `MultiHeadAttention` (fused SDPA default + explicit `return_attn=True` fallback + optional per-head `RMSNorm` QK-Norm with `eps=1e-6`), `TransformerMLP`, `TransformerBlock`, `Transformer` (with trailing LayerNorm), `mark_cudagraph_step`, and `make_2d_sincos`.
- [`norms.py`](../keeper/models/blocks/norms.py): parameter-free idempotent `K_norm` layers (`make_K_norm`, `SphericalNorm`) guaranteeing `norm(K + 0) = K` at initialization, plus norm-invariant scale helpers (`K_coord_scale`, `K_noise_sigma`, `K_var_gamma`, `K_dist_tau`) so one noise/variance/distance setting behaves identically across `rmsnorm`, `layernorm`, and `sphericalnorm`.
- [`embeddings.py`](../keeper/models/blocks/embeddings.py): bias-free `PatchPositionEmbedding` (fixed 2D sin-cos grid buffer + learned projection + modality offset), `VisualEmbedding`, and `Vec2TokensEmbedding`.

### Frozen VLM encoder plugins (`keeper/encoders/`)
- [`base.py`](../keeper/encoders/base.py): `torch`-free `VLMEncoder` runtime-checkable protocol (`name`, `model_id`, `n_image_tokens`, `visual_dim`, `text_dim`, `n_taps`, `encode_images`, `encode_text`, `encode_multimodal`, `generate_from_tokens`).
- [`config.py`](../keeper/encoders/config.py): `torch`-free `BaseEncoderConfig` shared across all encoder plugins (`name`, `model_id`, `text_layers`, `load_vision`, `load_text`, `load_lm_head`).
- [`smolvlm/`](../keeper/encoders/smolvlm/README.md): default frozen `SmolVLM-256M-Instruct` plugin (`SmolVLMConfig`, pure-PyTorch `preprocess_smolvlm_images` at `512×512` `[-1, 1]`, `SmolVLM` calling `vision_model` + `connector` directly so all-zero blackout frames are never dropped, `build(cfg)`, and `python -m keeper.encoders.smolvlm` CLI smoke test).

### Dataset-agnostic data pipeline (`keeper/download.py`, `keeper/data/`)
- [`keeper/download.py`](../keeper/download.py): stdlib-only HTTP `Range` resumable `download_file()` and `--dataset`-dispatched CLI.
- [`keeper/data/base.py`](../keeper/data/base.py): `torch`-free `EpisodeMeta`, `EpisodeData`, `EpisodeSource` protocol, `cache_file_for_episode`, per-task BLAKE2b-seeded random `split_episodes_by_task`, `detect_noop_steps`, and `concat_proprio`.
- [`keeper/data/config.py`](../keeper/data/config.py): `torch`-free `BaseDataConfig`, `MixtureSourceEntry`, `MixtureDataConfig`, and portable `resolve_data_path`.
- [`keeper/data/stats.py`](../keeper/data/stats.py): `DatasetStats`, `RunningChannelStats` (float64 Chan parallel accumulator), `compute_action_proprio_stats`, `compute_mixture_action_proprio_stats`, and episode-scoped `compute_vlm_token_stats`, serializing to portable UTF-8 JSON with zero host paths.
- [`keeper/data/datasets.py`](../keeper/data/datasets.py): worker-safe `WindowDataset`, stratified weighted `MixtureWindowDataset`, train-only `compute_train_stats`, and `build_datasets() -> (train_ds, val_datasets)`.
- [`keeper/data/inspect.py`](../keeper/data/inspect.py): dataset-agnostic episode inspection CLI (metadata, no-op audit, upright contact sheets & GIFs) delegating optional simulator replay (`--replay` / `--mujoco` / `--viewer`) to the source plugin.
- [`keeper/data/cache.py`](../keeper/data/cache.py): dataset- and encoder-agnostic resumable per-task `float16` VLM token cache + train-scoped `stats.json` builder.
- [`keeper/data/sources/libero/`](../keeper/data/sources/libero/README.md): concrete LIBERO HDF5 plugin (`LiberoDataConfig`, `LiberoSource`, `orient_libero_frame`, HuggingFace downloader, and lazy-imported MuJoCo replay).

---

## 6. Units at boundaries

Every boundary conversion lives once in [`keeper/data/stats.py`](../keeper/data/stats.py), while source-specific frame orientation (such as LIBERO's OpenGL vertical flip) is encapsulated inside each plugin's `read_rgb()`:

| Quantity | Dataset / Env units | Model units | Notes |
| --- | --- | --- | --- |
| **RGB frames** | Source-native uint8 frames (e.g. MuJoCo OpenGL bottom-row-first in LIBERO) | Upright, un-mirrored `(3, H, W)` preprocessed inside the active `VLMEncoder` (e.g. `512×512` `[-1, 1]` for SmolVLM) | Each `EpisodeSource.read_rgb()` delivers upright uint8 frames (`orient_libero_frame` flips height only, never mirroring left↔right) |
| **VLM visual tokens** | Raw frozen encoder projector outputs `(n_cam, n_image_tokens, visual_dim)` (e.g. `(n_cam, 64, 576)`, std ~5.5 for SmolVLM) | Raw scale into **R**; standardized `(x - mu_vlm) / sigma_vlm` for **D**\_vis MSE loss | `WindowDataset(use_cache=True)` returns raw scale to match `encode_images()`; **D**\_vis outputs **must** call `stats.unnormalize_vlm_tokens()` before frozen VLM |
| **Actions** | Raw per-step env commands (e.g. LIBERO 7-D `OSC_POSE` in `[-1, 1]`) | Quantile `q01`/`q99` -> `[-1, 1]`, clipped `[-1.5, 1.5]`, chunked `(frameskip, action_dim)` | Binary gripper `{-1, +1}` maps `-1 -> -1`, `+1 -> +1` automatically; fit strictly on train splits |
| **Proprioception** | Raw physical fields per source (e.g. LIBERO `ee_pos`, `ee_ori`, `gripper_states`, `joint_states`) | Per-dimension z-scored vector concatenated in `proprio_keys` order | `stats.json` stores stats by field name so models can pick any subset and fail loudly if a field is absent |

### Cross-OS external SSD portability
Nothing written to disk by `keeper.download`, `keeper.data.cache`, or `DatasetStats` stores absolute host paths or symlinks: cache files live under `<cache>/<source>/<subset>/<task>_tokens.h5` with POSIX relative `source_rel_path` metadata, stats serialize as UTF-8 JSON, and writes commit atomically via `.tmp`/`.part` renames. Pointing `data.root` / `data.cache` (or `KEEPER_DATA_ROOT` / `KEEPER_CACHE_DIR`) at an external SSD mount works across Linux, macOS, and Windows.

---

## 7. Offline CPU testing (`tests/`)

All tests run on CPU with zero network downloads and without launching MuJoCo or OpenGL (`uv run pytest`). [`tests/conftest.py`](../tests/conftest.py) provides reusable offline fixtures:

- `FakeSmolVLMBackbone` and `FakeSmolVLMTokenizer`: mirror HuggingFace `Idefics3ForConditionalGeneration` internals (vision conv, pixel-shuffle connector, causal LLM with `output_hidden_states` and non-unit final `RMSNorm`, greedy `generate`) at tiny dimensions.
- `make_fake_libero` / `fake_libero`: write realistic multi-suite LIBERO HDF5 files with orientation corner markers, binary grippers, intentional no-op transitions, and all four proprioception fields.

Test suites: [`test_blocks.py`](../tests/test_blocks.py), [`test_foundation.py`](../tests/test_foundation.py), [`test_smolvlm.py`](../tests/test_smolvlm.py), [`test_encoder_agnostic.py`](../tests/test_encoder_agnostic.py) (proving a synthetic non-SmolVLM `VLMEncoder` plugin runs through `build_encoder`, `keeper.data.cache`, `DatasetStats`, and `WindowDataset` with zero concrete encoder imports in `keeper/data/`), [`test_libero_data.py`](../tests/test_libero_data.py), and [`test_data_agnostic.py`](../tests/test_data_agnostic.py) (proving a synthetic non-LIBERO `EpisodeSource` plugin, multi-source mixtures, deterministic random `val_fraction` holdouts, and train-only stats isolation work end to end without modifying core code).
