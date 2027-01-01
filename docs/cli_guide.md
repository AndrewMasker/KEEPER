# CLI Guide

Practical command-line recipes for everything implemented in **KEEPER** today: environment setup, downloading datasets, inspecting and replaying episodes, smoke-testing and inspecting SmolVLM hidden states, building namespaced offline SmolVLM token caches with train-only `stats.json`, and loading single-source or weighted mixture datasets.

All commands run from the repository root through `uv run`. Every setting and its default lives once in its `torch`-free dataclass (see [configs.md](configs.md)):

- Runtime `perf.*`: [`keeper/config/schema.py`](../keeper/config/schema.py) (`PerfSettings`, `TrainPerfSettings`)
- Frozen VLM encoders: [`keeper/encoders/config.py`](../keeper/encoders/config.py) (`BaseEncoderConfig`) & [`keeper/encoders/smolvlm/config.py`](../keeper/encoders/smolvlm/config.py) (`SmolVLMConfig`)
- Dataset-agnostic data & mixtures: [`keeper/data/config.py`](../keeper/data/config.py) (`BaseDataConfig`, `MixtureDataConfig`)
- LIBERO data source plugin: [`keeper/data/sources/libero/config.py`](../keeper/data/sources/libero/config.py) (`LiberoDataConfig`)

---

## 1. Environment setup, tests, and external SSD paths

```bash
# Install everything (PyTorch, transformers, h5py, hydra, hf-libero + robosuite + mujoco < 3.4, pytest, ruff):
uv sync

# Lint and run the offline CPU test suite (zero network downloads, no OpenGL/MuJoCo launch):
uv run ruff check .
uv run pytest
```

### Portable external SSD setup (Linux, macOS, Windows)

All CLIs accept explicit `--root` / `--out` paths and also honor two optional environment variables so an external SSD can move between machines without editing configs:

```bash
# Example on Linux Mint (point at your SSD mount):
export KEEPER_DATA_ROOT=/media/$USER/SSD/libero
export KEEPER_CACHE_DIR=/media/$USER/SSD/cache_smolvlm256m
```

Passing `--root` or `--out` on the command line always overrides the environment variable. Nothing inside the downloaded files, cached token files (`<cache>/<source>/<subset>/<task>_tokens.h5`), or `stats.json` records host-specific absolute paths or symlinks.

---

## 2. Downloading datasets (`keeper.download`)

[`keeper/download.py`](../keeper/download.py) dispatches by `--dataset <name>` (default `libero`) to `keeper/data/sources/<dataset>/download.py` using stdlib HTTP `Range` resume (`.part` -> atomic rename) and skips files whose size already matches. It requires no PyTorch, SmolVLM, or simulator packages.

### LIBERO suite sizes on disk (uncompressed HDF5)

| `--suites` value | Tasks | Demos | Size |
| --- | ---: | ---: | ---: |
| `libero_spatial` | 10 | 500 | 6.24 GB |
| `libero_object` | 10 | 500 | 7.44 GB |
| `libero_goal` | 10 | 500 | 6.37 GB |
| `libero_10` | 10 | 500 | 13.73 GB |
| `target` *(alias: 4 suites above)* | 40 | 2,000 | 33.78 GB |
| `libero_90` *(Stage-1 pretraining)* | 90 | 4,500 | 66.66 GB |
| `all` *(alias: all 5 suites)* | 130 | 6,500 | 100.44 GB |

### Common commands

```bash
# Preview remote files, sizes, and local [present]/[missing] status without downloading:
uv run python -m keeper.download --suites all --dry-run

# Small smoke download (first 2 tasks of libero_spatial, ~1.1 GB):
uv run python -m keeper.download --suites libero_spatial --max-tasks 2 --out /media/$USER/SSD/libero

# Download the 4 target suites (33.8 GB) or all 5 suites (100.4 GB):
uv run python -m keeper.download --suites target --out /media/$USER/SSD/libero
uv run python -m keeper.download --suites all --out /media/$USER/SSD/libero
```

Set `HF_TOKEN` in your environment if you hit HuggingFace Hub rate limits. Re-running the same command after an interruption automatically resumes partial `.part` files and skips completed `.hdf5` files.

---

## 3. Inspecting episodes and optional simulator replay (`keeper.data.inspect`)

[`keeper/data/inspect.py`](../keeper/data/inspect.py) works on any dataset plugin under `keeper/data/sources/` (`--dataset libero` by default)—no token cache required.

### Inspection and upright previews (base CPU deps only)

```bash
# Inspect episode 0 of task 0 in libero_spatial, and save an upright contact-sheet PNG + animated GIF:
uv run python -m keeper.data.inspect \
  --root /media/$USER/SSD/libero \
  --suite libero_spatial \
  --task-index 0 \
  --episode 0 \
  --save-grid preview.png \
  --save-gif preview.gif

# Or point directly at any LIBERO *_demo.hdf5 file:
uv run python -m keeper.data.inspect \
  --file /media/$USER/SSD/libero/libero_spatial/pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate_demo.hdf5 \
  --demo demo_5 \
  --save-grid demo5.png
```

What it prints and checks:
- Source, subset/suite, task name, extracted natural-language prompt, total episodes in the task, step count and duration at the source's `control_hz`, and exact **no-op step count and percentage**.
- Action shape and `[min, max]` ranges (including the trailing gripper dimension).
- Every available proprioception field with its shape and `[min, mean, max]`.
- Preview images come straight from the source's upright `read_rgb()` (for LIBERO, [`orient_libero_frame`](../keeper/data/sources/libero/source.py) applies a pure vertical flip). Pass `--no-flip` only if you want to inspect raw bottom-row-first OpenGL frames.

### Multi-camera looping playback & simulator replay (`--viewer`, `--replay` / `--mujoco`)

- **`--viewer`** opens an interactive OpenCV window displaying **all configured cameras side-by-side** (e.g. `agentview | eye_in_hand`), looping continuously at the source's `control_hz` until you close the window or press `q` / `Esc` (`Space` toggles pause; `--viewer-size` sets per-camera panel height in pixels).
- Works **standalone** on recorded episodes with zero simulator launch, or combined with **`--mujoco` / `--replay`** to stream the live MuJoCo pass (recorded cameras on top, simulator cameras underneath) and then loop smoothly until closed:

```bash
# Watch all recorded cameras loop directly (no simulator needed):
uv run python -m keeper.data.inspect \
  --root /media/$USER/SSD/libero --suite libero_spatial --task-index 0 --demo 1 \
  --viewer

# Headless replay in MuJoCo: prints success + max ee_pos drift and saves recorded vs. sim comparison media:
uv run python -m keeper.data.inspect \
  --root /media/$USER/SSD/libero --suite libero_spatial --task-index 0 --demo 0 \
  --mujoco --save-grid compare.png --save-gif compare.gif

# Live MuJoCo replay + looping multi-camera playback (recorded row on top, sim row below):
uv run python -m keeper.data.inspect \
  --root /media/$USER/SSD/libero --suite libero_spatial --task-index 0 --demo 1 \
  --mujoco --viewer
```

---

## 4. Smoke-testing and inspecting SmolVLM (`keeper.encoders.smolvlm`)

[`keeper/encoders/smolvlm/model.py`](../keeper/encoders/smolvlm/model.py) downloads and caches `HuggingFaceTB/SmolVLM-256M-Instruct` under `~/.cache/huggingface/hub/` on first run.

```bash
# Single image + prompt (prints visual token stats, G_llm / H_vlm shapes, and full-depth reply):
uv run python -m keeper.encoders.smolvlm \
  --image path/to/img.png \
  --prompt "What objects are on the table?"

# Multi-view (e.g. agentview + wrist camera) and multi-layer taps [8, 15]:
uv run python -m keeper.encoders.smolvlm \
  --image cam1.png --image cam2.png \
  --prompt "Where is the robot gripper?" \
  --text-layers 8 15 \
  --max-new-tokens 128

# Test physical truncation without loading lm_head (drops layers > max(text_layers)):
uv run python -m keeper.encoders.smolvlm \
  --image path/to/img.png \
  --prompt "pick up the black bowl" \
  --text-layers 15 \
  --no-generate

# Compare against SmolVLM-500M-Instruct (drop-in, same 64 visual tokens/camera):
uv run python -m keeper.encoders.smolvlm \
  --model-id HuggingFaceTB/SmolVLM-500M-Instruct \
  --image path/to/img.png \
  --prompt "Where is the mug handle?"
```

*Prompting note for 256M VQA probes:* SmolLM2-135M handles short, direct questions (*"Where is the gripper?"*, *"Is the bowl on the plate?"*) much better than bundled multi-question meta-prompts.

### Inspecting per-layer hidden-state values in Python

```bash
uv run python -c '
from keeper.encoders import SmolVLM, SmolVLMConfig

vlm = SmolVLM.from_config(SmolVLMConfig(text_layers=[8, 15, 30], load_vision=False))
prompt = "pick up the black bowl and place it on the plate"
g_llm, mask = vlm.encode_text(prompt)              # (1, n_taps, L_g, 576)

print("tokens:", vlm.tokenizer.tokenize(prompt))
print("shape :", tuple(g_llm.shape))
for i, layer in enumerate(vlm.text_layers):
    h = g_llm[0, i].float()                        # (L_g, 576)
    norms = h.norm(dim=-1)
    print(f"layer {layer:2d} | mean={h.mean():+.4f} std={h.std():.4f} "
          f"min={h.min():+.2f} max={h.max():+.2f} | token L2 norm mean={norms.mean():.2f}")
'
```

---

## 5. Building the offline VLM token cache and train-only `stats.json` (`keeper.data.cache`)

[`keeper/data/cache.py`](../keeper/data/cache.py) is a dataset- and encoder-agnostic, resumable CLI that loads the requested vision-only encoder plugin via `keeper.registry.build_encoder` (`--encoder smolvlm` by default, with optional `--model-id` override), writes one atomic `float16` HDF5 per task under `<out>/<source>/<subset>/<task>_tokens.h5`, and writes portable train-scoped `stats.json`.

Token caching and `stats.json` fitting are cleanly decoupled so you can cache all suites once and fit `stats.json` strictly on whichever training suites/mixture you use (preventing validation leakage):

### Estimated LIBERO cache disk footprint (`float16`, 2 cameras × 64 × 576 = 147.5 KB/frame)

| Scope | `--stride 1` (every frame, any window start) | `--stride 4` (`frameskip`-aligned only) |
| --- | ---: | ---: |
| 4 target suites (`target`) | ~48 GB | ~12 GB |
| `libero_90` | ~114 GB | ~28 GB |
| All 5 suites (`all`) | ~160 GB | ~40 GB |

### Common commands

```bash
# Recommended workflow: cache ALL suites once without writing mixed stats.json:
uv run python -m keeper.data.cache \
  --root /media/$USER/SSD/libero \
  --out /media/$USER/SSD/cache_smolvlm256m \
  --suites all --no-stats --batch-size 64

# Fit train-only stats.json on libero_90 (reuses cached tokens for vlm_mean/vlm_std, zero GPU encode):
uv run python -m keeper.data.cache \
  --root /media/$USER/SSD/libero \
  --out /media/$USER/SSD/cache_smolvlm256m \
  --suites libero_90 --stats-only

# Or do both in one pass (cache all suites, fit stats.json strictly on libero_90):
uv run python -m keeper.data.cache \
  --root /media/$USER/SSD/libero \
  --out /media/$USER/SSD/cache_smolvlm256m \
  --suites all --stats-suites libero_90

# Smoke-test caching on 2 tasks, 3 episodes each:
uv run python -m keeper.data.cache \
  --root /media/$USER/SSD/libero \
  --out /tmp/keeper_cache_smoke \
  --suites libero_spatial --max-tasks 2 --max-episodes 3
```

---

## 6. Loading single-source and mixture datasets from Python (`build_datasets`)

Until `keeper.train` lands, you can test single-source or weighted mixture loading directly via [`build_datasets`](../keeper/data/datasets.py):

```bash
uv run python -c '
from keeper.data.datasets import build_datasets, compute_train_stats
from keeper.data.sources.libero.config import LiberoDataConfig

# Single source: train on libero_90 + libero_spatial (with 10% random per-task holdout) and validate on libero_10
cfg = LiberoDataConfig(
    root="/media/$USER/SSD/libero",
    cache="/media/$USER/SSD/cache_smolvlm256m",
    suites=["libero_90", "libero_spatial"],
    val_suites=["libero_10"],
    val_fraction=0.1,
    val_split_seed=0,
    use_cache=True,
)
stats = compute_train_stats(cfg)                              # strictly train-only (no heldout or libero_10)
train_ds, val_datasets = build_datasets(cfg, num_frames=8, stats=stats)
sample = train_ds[0]
print("train windows:", len(train_ds), "| val splits:", {k: len(v) for k, v in val_datasets.items()})
print("meta   :", sample["source"], sample["subset"], sample["task"], sample["episode"])
print("visual :", tuple(sample["obs"]["visual"].shape), sample["obs"]["visual"].dtype)
print("proprio:", tuple(sample["obs"]["proprio"].shape), "| action:", tuple(sample["action"].shape))
train_ds.close()
for v in val_datasets.values():
    v.close()
'
```

To train on a **weighted mixture** across suites or multiple dataset plugins, pass a `MixtureDataConfig` (`keeper/data/config.py`) to the exact same `build_datasets(mix_cfg, num_frames=...)` call. To test Stage-2 policy-style loading on the exact same `stride=1` cache without re-caching, set `filter_noops=True` and select any subset of `proprio_keys`.
