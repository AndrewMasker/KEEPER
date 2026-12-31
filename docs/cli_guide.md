# CLI Guide

Practical command-line recipes for everything implemented in **KEEPER** today: environment setup, downloading LIBERO HDF5 suites, inspecting and replaying demos in MuJoCo, smoke-testing and inspecting SmolVLM hidden states, and building the offline SmolVLM visual token cache.

All commands run from the repository root through `uv run`. Every setting and its default lives once in its `torch`-free dataclass (see [configs.md](configs.md)):

- Runtime `perf.*`: [`keeper/config/schema.py`](../keeper/config/schema.py) (`PerfSettings`, `TrainPerfSettings`)
- Frozen SmolVLM encoder: [`keeper/encoders/config.py`](../keeper/encoders/config.py) (`SmolVLMConfig`)
- LIBERO data pipeline: [`keeper/data/config.py`](../keeper/data/config.py) (`LiberoDataConfig`)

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

Passing `--root` or `--out` on the command line always overrides the environment variable. Nothing inside the downloaded HDF5s, cached token files, or `stats.json` records host-specific absolute paths or symlinks.

---

## 2. Downloading LIBERO datasets (`keeper.download`)

[`keeper/download.py`](../keeper/download.py) downloads standard LIBERO `.hdf5` suites from HuggingFace (`yifengzhu-hf/LIBERO-datasets`) with HTTP `Range` resume (`.part` -> atomic rename) and skips files whose size already matches. It requires no PyTorch, SmolVLM, or simulator packages.

### Suite sizes on disk (uncompressed HDF5)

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

## 3. Inspecting LIBERO demos and MuJoCo replay (`keeper.data.inspect`)

[`keeper/data/inspect.py`](../keeper/data/inspect.py) works directly on downloaded HDF5 files—no token cache required.

### HDF5 inspection and upright previews (base CPU deps only)

```bash
# Inspect demo 0 of task 0 in libero_spatial, and save an upright contact-sheet PNG + animated GIF:
uv run python -m keeper.data.inspect \
  --root /media/$USER/SSD/libero \
  --suite libero_spatial \
  --task-index 0 \
  --demo 0 \
  --save-grid preview.png \
  --save-gif preview.gif

# Or point directly at any *_demo.hdf5 file:
uv run python -m keeper.data.inspect \
  --file /media/$USER/SSD/libero/libero_spatial/pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate_demo.hdf5 \
  --demo demo_5 \
  --save-grid demo5.png
```

What it prints and checks:
- Suite, task name, extracted natural-language prompt, total demos in the file, step count and duration at 20 Hz, and exact **no-op step count and percentage**.
- Action shape and `[min, max]` ranges (including binary gripper `[-1.0, 1.0]`).
- Every available proprioception field (`ee_pos`, `ee_ori`, `gripper_states`, `joint_states`) with its shape and `[min, mean, max]`.
- Preview images apply [`orient_libero_frame`](../keeper/data/libero.py) (pure vertical flip, upright and un-mirrored). Pass `--no-flip` only if you want to inspect MuJoCo's raw bottom-row-first OpenGL layout.

### Live MuJoCo replay (`--mujoco`, `--viewer`)

Works out of the box after `uv sync` (`hf-libero` fetches LIBERO's 3D scene meshes/textures from HuggingFace Hub into its local cache on first sim launch):

```bash
# Headless replay in MuJoCo: prints success + max ee_pos drift and renders HDF5 vs. sim comparison rows:
uv run python -m keeper.data.inspect \
  --root /media/$USER/SSD/libero --suite libero_spatial --task-index 0 --demo 0 \
  --mujoco --save-grid compare.png --save-gif compare.gif

# Open an interactive onscreen MuJoCo window to watch the demo replay live:
uv run python -m keeper.data.inspect \
  --root /media/$USER/SSD/libero --suite libero_spatial --task-index 0 --demo 0 \
  --mujoco --viewer
```

---

## 4. Smoke-testing and inspecting SmolVLM (`keeper.encoders.smolvlm`)

[`keeper/encoders/smolvlm.py`](../keeper/encoders/smolvlm.py) downloads and caches `HuggingFaceTB/SmolVLM-256M-Instruct` under `~/.cache/huggingface/hub/` on first run.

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

To inspect actual hidden-state statistics (`mean`, `std`, `min`/`max`, per-token L2 norms) produced by any `SmolVLMConfig`:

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

## 5. Building the offline SmolVLM token cache and `stats.json` (`keeper.data.cache`)

[`keeper/data/cache.py`](../keeper/data/cache.py) is a standalone, resumable CLI that runs only the frozen vision tower + connector (`SmolVLM(load_vision=True, load_text=False)`), writes one atomic `float16` HDF5 per task (`<out>/<suite>/<task>_tokens.h5`), and saves portable `<out>/stats.json`.

### Estimated cache disk footprint (`float16`, 2 cameras × 64 × 576 = 147.5 KB/frame)

| Scope | `--stride 1` (every frame, any window start) | `--stride 4` (`frameskip`-aligned only) |
| --- | ---: | ---: |
| 4 target suites (`target`) | ~48 GB | ~12 GB |
| `libero_90` | ~114 GB | ~28 GB |
| All 5 suites (`all`) | ~160 GB | ~40 GB |

### Common commands

```bash
# Cache libero_spatial at stride=1 (default: allows windows to start on any env frame):
uv run python -m keeper.data.cache \
  --root /media/$USER/SSD/libero \
  --out /media/$USER/SSD/cache_smolvlm256m \
  --suites libero_spatial

# Smoke-test caching on 2 tasks, 3 demos each:
uv run python -m keeper.data.cache \
  --root /media/$USER/SSD/libero \
  --out /tmp/keeper_cache_smoke \
  --suites libero_spatial --max-tasks 2 --max-demos 3

# Compute action quantiles and all-4-field proprio stats.json only (no SmolVLM forward passes):
uv run python -m keeper.data.cache \
  --root /media/$USER/SSD/libero \
  --out /media/$USER/SSD/cache_smolvlm256m \
  --suites libero_90 --stats-only

# Re-run to resume after an interruption (skips completed tasks; pass --overwrite to rebuild):
uv run python -m keeper.data.cache \
  --root /media/$USER/SSD/libero \
  --out /media/$USER/SSD/cache_smolvlm256m \
  --suites all --batch-size 64
```

---

## 6. Loading training windows from Python (`LiberoWindowDataset`)

Until `keeper.train` lands, you can test data loading directly against your downloaded HDF5s or token cache:

```bash
uv run python -c '
from keeper.data.config import LiberoDataConfig
from keeper.data.datasets import LiberoWindowDataset

# Stage-1 style: cached tokens, all 4 proprio fields (15-D), true 20 Hz (filter_noops=False)
cfg = LiberoDataConfig(
    root="/media/$USER/SSD/libero",
    cache="/media/$USER/SSD/cache_smolvlm256m",
    suites=["libero_spatial"],
    val_suites=[],
    val_fraction=0.1,
    use_cache=True,
)
ds = LiberoWindowDataset(cfg, num_frames=8, split="train")
sample = ds[0]
print("windows:", len(ds), "| prompt:", sample["prompt"])
print("visual :", tuple(sample["obs"]["visual"].shape), sample["obs"]["visual"].dtype)
print("proprio:", tuple(sample["obs"]["proprio"].shape))
print("action :", tuple(sample["action"].shape))
ds.close()
'
```

To test Stage-2 policy-style loading on the **exact same `stride=1` cache** (no re-caching), set `filter_noops=True` and optionally choose a subset of `proprio_keys` such as `["ee_pos", "ee_ori", "gripper_states"]`.
