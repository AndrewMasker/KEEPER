# AGENTS.md
Project: **KEEPER** (*Knowledge Estimation and Evaluation for Policy-guided Efficient Rollouts*), a language-conditioned latent belief world model and manipulation controller built on a task-agnostic predict–correct knowledge filter.

## Always loaded context
- Architecture: @docs/keeper_architecture.md (read `docs/keeper_architecture.md` directly if your agent does not expand `@` includes)
- Training & Evaluation: @docs/keeper_training.md (read `docs/keeper_training.md` directly if your agent does not expand `@` includes)

## Reference (read when relevant)
- Code and docs style (naming, docstrings, comments, types, errors, tests, Markdown, commits): `docs/style.md`. Read it before writing or editing code or docs.
- Codebase and CLI guides: `docs/general_architecture.md`, `docs/cli_guide.md`, `docs/configs.md`, `docs/performance.md`
- Docs index: `docs/README.md`
- Code layout: `README.md`

## General workflow notes
- **Submit changes as a PR.** Generally if I ask you to make a change, I would like you to submit it as a PR (on a `bot/<topic>` branch, never directly on `master`). If not, I'll make a more refined statement.

## Rules for every change
These exist because earlier sessions broke them; follow them even when a task seems to call for an exception, and say so if it truly does.

- **Each setting is defined once.** A component's settings, types and defaults live in one `torch`-free config dataclass (`keeper/config/schema.py` for top-level / shared groups, `keeper/models/<name>/config.py` for models, `keeper/planning/config.py` for planners, etc.). The dataclass is registered as its group's Hydra schema, and the group's YAML only links values to other groups or sets ones that differ. Never copy a default into a YAML, a doc or a comment.
- **No config key without code that reads it.** Add a key in the same change as the code that uses it, and remove keys when their code goes. Unknown keys must fail loudly (schemas, `from_config`, env factories), never be filtered out silently.
- **No placeholder files.** Do not create empty modules, empty tests or configs for code that does not exist yet. Plans and designs go in `docs/`; a file is created when its code is written.
- **Design lives in the docs, the code describes itself.** `docs/keeper_architecture.md` and `docs/keeper_training.md` hold KEEPER's design numbers until code exists; then each number moves to that code's config and the docs point to it. Comments and docstrings describe the code as it is, not code that is planned.
- **Keep docs up to date.** Any substantive change that adds or modifies modules, configs, CLIs, interfaces, data formats, or behavior must update the relevant guides (`docs/general_architecture.md`, `docs/cli_guide.md`, `docs/configs.md`, `docs/performance.md`, `docs/README.md`, and `README.md`) in the same style (`docs/style.md`): explain how the pieces fit together, point to config dataclasses instead of duplicating defaults, and add or update CLI recipes when flags or workflows change. Minor refactors, typos, or internal tweaks that do not change how things function do not need doc updates.
- **Ask on open design questions.** When implementation hits an open question or `Decide` item in `docs/` (or an unexpected blocker), ask Andrew instead of silently picking an answer.
- **The defaults must run.** Once `keeper.train` and `keeper.eval` exist, `uv run python -m keeper.train` and `uv run python -m keeper.eval` with no arguments must run the default experiment end to end. Do not make anything the default until it runs.
- **Comments teach.** Andrew reads this code to learn it: keep the existing style of docstrings and trailing comments that explain shapes, units and why, not just what (`docs/style.md` describes it). Align trailing comments into one column per function/block, and do not run `ruff format` or rewrap comment lines (`pyproject.toml` ignores `E501`/`E702` for this reason).
- **Spelling.** Keep spelling American for the most part, except for the word `grey` which should always be spelled with an `e`.
- **Check before handing back.** Run `uv run ruff check .` and `uv run pytest` (matching `.github/workflows/ci.yml`). Always run commands through `uv run`, and refresh `uv.lock` whenever `pyproject.toml` changes (CI runs `uv sync --frozen`). For changes to entry points or configs, also run the command line (`uv run python -m keeper.train` / `keeper.eval` with small overrides, redirecting `hydra.run.dir` / `results_dir` to a temp dir or cleaning up `runs/` and `results/` afterward), because the tests call Python functions directly and skip Hydra's command-line handling.

## How the pieces plug in
- **Schemas stay `torch`-free.** `keeper/config/schema.py` and `keeper/models/*/config.py` must not import `torch`, so Hydra schemas load without model code. Register every schema in `register_schemas()` (`keeper/config/schema.py`) and list it first in the group YAML's `defaults:` (above `_self_`).
- **A component's `name` is its module's name.** `keeper/registry.py` imports `keeper/models/<model.name>/` and calls its `build(cfg)`, and imports `keeper/suites/<suite.name>.py` and calls its `run(cfg, model, device)`. To add a model, add a package whose `__init__.py` exports `build`; to add a suite, add a module that defines `run`. Library-only packages like `keeper/models/blocks/` deliberately omit `build()`. There is no registration step and no central list. `train.py` and `eval.py` never branch on component `name`.
- **Model contract (duck-typed).** Training and checkpointing (`keeper/train.py`, `keeper/runs.py`) expect `from_config(cfg)`, `loss(batch) -> (loss, parts)`, `configure_optimizers() -> list[Optimizer]`, `train_window() -> (frames, frameskip)`, optional `trainable_state_dict()` (which also defines which frozen pretrained keys may be missing on load), and optional `configure_perf(perf)`. Step-by-step world-model methods (`init_belief`, `predict`, `correct`, `decode`) follow `docs/keeper_architecture.md`.
- **Package boundaries.** Keep `keeper/data/` free of `keeper.models.*` imports; keep `keeper/config/`, `keeper/data/config.py`, `keeper/encoders/config.py`, and `keeper/models/*/config.py` free of `torch`; keep simulator imports (`mujoco`, `robosuite`, `libero`) isolated to `keeper/envs/` (or lazy-imported only when explicitly requested, as in `keeper/data/inspect.py --mujoco`) so offline CPU tests and HDF5 tools never initialize MuJoCo or OpenGL.

## Testing and invariants
- **Offline CPU tests.** All tests must run on CPU with zero network downloads (never download HuggingFace checkpoints or datasets in tests). Use lightweight fake fixtures for SmolVLM-256M and LIBERO HDF5 data.
- **Units at boundaries.** Every boundary conversion is defined once in the dataset stats module and checked whenever crossing env, dataset, and model boundaries:
  - *Actions:* LIBERO 7-D `OSC_POSE` commands in `[-1, 1]` ↔ quantile-normalized (`q01`/`q99` → `[-1, 1]`, clipped `[-1.5, 1.5]`), chunked `(frameskip, 7)` (`frameskip = 4`, uniform across **P** and **π**).
  - *Proprioception:* meters / orientation / gripper width (and optional joints) ↔ per-dimension z-scored vectors shared between **R** and **D**\_prop.
  - *SmolVLM visual tokens:* raw frozen SmolVLM-256M projector outputs `(n_cam, 64, 576)` ↔ dataset-standardized `(mu_vlm, sigma_vlm)` for **D**\_vis MSE training. **D**\_vis outputs **must be un-standardized** back to raw projector scale before feeding into frozen SmolVLM-256M inside **V** or VQA probes.
- **Safe plain checkpoints.** Run checkpoints (`runs/.../checkpoints/last.pt`, `best.pt`, `epoch_N.pt`, `step_N.pt`) store plain state dicts loaded with `weights_only=True` in `keeper/runs.py`. Frozen pretrained backbones (SmolVLM-256M / SmolLM2-135M) are excluded via `trainable_state_dict()`.
- **Float32 losses and scores.** Under bf16 autocast, all loss terms, paired token distances, variance floors, HL-Gauss targets/logits, and planner scores must be computed in float32.
