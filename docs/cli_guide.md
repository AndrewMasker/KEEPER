# CLI Guide

Practical command-line recipes for everything in **KEEPER**: environment setup, downloading datasets, inspecting and replaying episodes, smoke-testing SmolVLM, building offline VLM token caches with train-only `stats.json`, training Stage-1/2/3 models (`keeper.train`), and running offline diagnostics or online rollout evaluation (`keeper.eval`).

All commands run from the repository root through `uv run`. Every setting and its default lives once in its `torch`-free dataclass (see [configs.md](configs.md)):

- Runtime `perf.*`, `train.*`, and eval suites: [`keeper/config/schema.py`](../keeper/config/schema.py)
- Frozen VLM encoders: [`keeper/encoders/config.py`](../keeper/encoders/config.py) & [`keeper/encoders/smolvlm/config.py`](../keeper/encoders/smolvlm/config.py)
- Dataset sources & mixtures: [`keeper/data/config.py`](../keeper/data/config.py), [`keeper/data/sources/libero/config.py`](../keeper/data/sources/libero/config.py), [`keeper/data/sources/rollouts/config.py`](../keeper/data/sources/rollouts/config.py)
- Models, policies, values, & planner: [`keeper/models/world_model/config.py`](../keeper/models/world_model/config.py), [`keeper/models/policies/base.py`](../keeper/models/policies/base.py), [`keeper/models/policy_train/config.py`](../keeper/models/policy_train/config.py), [`keeper/models/values/base.py`](../keeper/models/values/base.py), [`keeper/models/value_train/config.py`](../keeper/models/value_train/config.py), [`keeper/planning/config.py`](../keeper/planning/config.py)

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

## 6. Training (`keeper.train`)

[`keeper/train.py`](../keeper/train.py) runs all three stages through Hydra (`configs/train.yaml`). Every run writes `config.yaml`, `stats.json`, `metrics.jsonl`, and atomic `checkpoints/{last,best}.pt` under `hydra.run.dir`. Pass `resume=<run_dir>` to resume an interrupted run cleanly.

### Stage 1: Task-agnostic World Model

```bash
# Train WorldModel on cached libero_90 tokens, validating on libero_10:
uv run python -m keeper.train \
  model=world_model \
  data=libero \
  data.root=/media/$USER/SSD/libero \
  data.cache=/media/$USER/SSD/cache_smolvlm256m \
  data.suites='[libero_90]' \
  data.val_suites='[libero_10]' \
  data.use_cache=true

# Resume an existing run:
uv run python -m keeper.train resume=runs/world_model_20270101_120000
```

### Stage 2: Decoupled Policy and Value Head (on top of a frozen Stage-1 WM)

Both Stage-2 runs point `model.wm_run` at a Stage-1 run directory. `keeper.train` automatically reuses `<wm_run>/stats.json`, freezes the Stage-1 `WorldModel`, and saves **only** `policy.*` or `value.*` weights in checkpoints—so you can train many policies and value heads on top of one world model:

```bash
# Stage 2a — Train any Policy plugin (swap policy=<your_policy> once implemented):
uv run python -m keeper.train \
  model=policy_train \
  policy=mlp_policy \
  model.wm_run=runs/<stage1_wm_run> \
  data.suites='[libero_spatial,libero_object,libero_goal,libero_10]' \
  data.val_fraction=0.1 \
  data.filter_noops=true \
  data.use_cache=true

# Stage 2b — Train VLMValueHead (51-bin HL-Gauss + cross-task negatives):
uv run python -m keeper.train \
  model=value_train \
  value=vlm_value \
  model.wm_run=runs/<stage1_wm_run> \
  data.suites='[libero_spatial,libero_object,libero_goal,libero_10]' \
  data.val_fraction=0.1 \
  data.use_cache=true
```

*Uncached on-the-fly training (`data.use_cache=false`):* Works across Stage 1 and Stage 2 without building a disk token cache. `keeper.train` automatically enables vision encoding (`model.load_encoder=true` in Stage 1; a single shared `model.encoder.load_vision=true` attached to the frozen WM in Stage 2 even if Stage 1 had no encoder) and estimates train-only `(vlm_mean, vlm_std)` online when absent from `stats.json`. Cached tokens (`use_cache=true`) remain much faster for full runs.

---

## 7. Evaluation & Stage-3 Online Rollout Collection (`keeper.eval`)

[`keeper/eval.py`](../keeper/eval.py) dispatches three suites (`configs/eval.yaml`):

```bash
# 1. Offline Stage-1 WorldModel diagnostics (multi-horizon rollout MSE, copy baseline, RankMe, attn entropy):
uv run python -m keeper.eval \
  run=runs/<stage1_wm_run> \
  suite=wm_diagnostics \
  suite.vqa_prompt="Where is the robot gripper?"

# 2. Offline Stage-2/3 Value calibration diagnostics (closed vs. open progress accuracy, goal-match AUC):
uv run python -m keeper.eval \
  run=runs/<stage2_value_run> \
  suite=value_diagnostics

# 3. Online closed-loop LIBERO rollout eval (shares one frozen SmolVLM in VRAM):
uv run python -m keeper.eval \
  suite=rollout_eval \
  wm_run=runs/<stage1_wm_run> \
  policy_run=runs/<stage2_policy_run> \
  value_run=runs/<stage2_value_run> \
  planner.n_samples=32 planner.horizon=8 \
  suite.env_suite=libero_10 \
  suite.episodes_per_task=5

# Raw policy fast path (N=1 skips value scoring):
uv run python -m keeper.eval \
  suite=rollout_eval \
  wm_run=runs/<stage1_wm_run> \
  policy_run=runs/<stage2_policy_run> \
  planner.n_samples=1 \
  suite.env_suite=libero_10

# Collect Stage-3 online rollout HDF5 episodes (and optional camera blackout test):
uv run python -m keeper.eval \
  suite=rollout_eval \
  wm_run=runs/<stage1_wm_run> \
  policy_run=runs/<stage2_policy_run> \
  value_run=runs/<stage2_value_run> \
  suite.save_rollouts_dir=data/rollouts_iter1 \
  suite.blackout_camera=agentview suite.blackout_start_step=40 suite.blackout_steps=16
```

### Stage-3 online cache, DMC value refresh, and AWR policy update

```bash
# Cache newly collected online rollouts with the same vision-only encoder:
uv run python -m keeper.data.cache \
  --dataset rollouts \
  --root data/rollouts_iter1 \
  --out data/cache_rollouts_iter1 \
  --no-stats

# Stage 3a — Retrain ValueHead with DMC (or TD) on online rollouts (or a MixtureDataConfig with demos):
uv run python -m keeper.train \
  model=value_train \
  model.wm_run=runs/<stage1_wm_run> \
  model.target_mode=dmc \
  data=rollouts \
  data.root=data/rollouts_iter1 \
  data.cache=data/cache_rollouts_iter1 \
  data.use_cache=true

# Stage 3b — AWR policy update using the Stage-3a ValueHead:
uv run python -m keeper.train \
  model=policy_train \
  policy=mlp_policy \
  model.wm_run=runs/<stage1_wm_run> \
  model.value_run=runs/<stage3a_value_run> \
  model.filter_success_only=true \
  data=rollouts \
  data.root=data/rollouts_iter1 \
  data.cache=data/cache_rollouts_iter1 \
  data.use_cache=true
```

---

## 8. Loading single-source and mixture datasets from Python (`build_datasets`)

To inspect or compose single-source or weighted mixture datasets directly in Python via [`build_datasets`](../keeper/data/datasets.py):

```bash
uv run python -c '
from keeper.data.datasets import build_datasets, compute_train_stats
from keeper.data.sources.libero.config import LiberoDataConfig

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
