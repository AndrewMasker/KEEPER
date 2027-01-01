# How Configs Work

This guide explains how typed Python dataclasses, OmegaConf, and Hydra's `ConfigStore` work together in **KEEPER**.

The central rule is **single source of truth**: every setting, its type, and its default value are defined once in a `torch`-free Python dataclass—never duplicated in YAML files, docs, or comments (see [`AGENTS.md`](../AGENTS.md)).

### Implemented config dataclasses

| Dataclass(es) | Module | Registered `ConfigStore` name | What it configures |
| --- | --- | --- | --- |
| `PerfSettings`, `TrainPerfSettings`, `TrainSettings`, `TrainSchema`, `EvalSchema`, `WMDiagnosticsSuiteConfig`, `ValueDiagnosticsSuiteConfig`, `RolloutEvalSuiteConfig` | [`keeper/config/schema.py`](../keeper/config/schema.py) | `perf_schema`, `train_perf_schema`, `train_schema`, `eval_schema`, `suite/wm_diagnostics_schema`, `suite/value_diagnostics_schema`, `suite/rollout_eval_schema` | Hardware perf ([performance.md](performance.md)), training loop controls, top-level train/eval schemas, and eval suites |
| `BaseEncoderConfig` | [`keeper/encoders/config.py`](../keeper/encoders/config.py) | *(inherited by encoder plugins)* | Shared frozen VLM settings (`name`, `model_id`, 1-indexed `text_layers`, `load_vision`, `load_text`, `load_lm_head`) |
| `SmolVLMConfig` | [`keeper/encoders/smolvlm/config.py`](../keeper/encoders/smolvlm/config.py) | `encoder/smolvlm_schema` | Default SmolVLM plugin settings (`name="smolvlm"`, HuggingFace `model_id`, 50%-depth `text_layers`) |
| `BaseDataConfig`, `MixtureSourceEntry`, `MixtureDataConfig` | [`keeper/data/config.py`](../keeper/data/config.py) | `data/mixture_schema` | Shared dataset settings (`cameras`, `proprio_keys`, `frameskip`, `cache_stride`, `filter_noops`, seeded random `val_fraction`) and multi-source weighted mixtures |
| `LiberoDataConfig` | [`keeper/data/sources/libero/config.py`](../keeper/data/sources/libero/config.py) | `data/libero_schema` | LIBERO suites / `val_suites`, camera/proprio allowlists, and `flip_vertical` |
| `RolloutDataConfig` | [`keeper/data/sources/rollouts/config.py`](../keeper/data/sources/rollouts/config.py) | `data/rollouts_schema` | Stage-3 online rollout buffer subsets (`online_success`, `online_failure`) |
| `WorldModelConfig` (+ submodule & loss configs) | [`keeper/models/world_model/config.py`](../keeper/models/world_model/config.py) | `model/world_model_schema` | Stage-1 world model (`P`, `R`, `C`, `D_prop`, `D_vis`, `K_init`, `slot_emb`, Stage-1 loss weights) |
| `BasePolicyConfig`, `MLPPolicyConfig` | [`keeper/models/policies/base.py`](../keeper/models/policies/base.py), [`keeper/models/policies/mlp_policy/config.py`](../keeper/models/policies/mlp_policy/config.py) | `policy/mlp_policy_schema` | Shared policy shape contract and the reference `mlp_policy` plugin |
| `PolicyTrainConfig` | [`keeper/models/policy_train/config.py`](../keeper/models/policy_train/config.py) | `model/policy_train_schema` | Stage-2 BC / Stage-3b AWR policy training harness (`wm_run`, `value_run`, `awr_beta`, `filter_success_only`) |
| `BaseValueConfig`, `VLMValueConfig` | [`keeper/models/values/base.py`](../keeper/models/values/base.py), [`keeper/models/values/vlm_value/config.py`](../keeper/models/values/vlm_value/config.py) | `value/vlm_value_schema` | Shared value shape contract and Perceiver-style 51-bin HL-Gauss Value Tower (+ ensemble) |
| `ValueTrainConfig` | [`keeper/models/value_train/config.py`](../keeper/models/value_train/config.py) | `model/value_train_schema` | Stage-2 / Stage-3a value training harness (`wm_run`, `target_mode`, cross-task negatives, EMA target) |
| `RolloutPlannerConfig` | [`keeper/planning/config.py`](../keeper/planning/config.py) | `planner/rollout_ranking_schema` | Horizon-agnostic `RolloutRankingPlanner` (`n_samples`, `horizon`, `noise_scale`, `beta_uncertainty`) |

---

## 1. Why schemas stay `torch`-free

None of the modules in the table above import `torch`, `transformers`, or `h5py`. That lets Hydra compose, validate, and print configs without waiting for PyTorch or GPU initialization, and lets lightweight utilities such as [`keeper/download.py`](../keeper/download.py) share constants (`LIBERO_SUITES`, `TARGET_SUITES`, `resolve_data_path`) with zero ML dependencies.

This invariant is enforced automatically in [`tests/test_foundation.py`](../tests/test_foundation.py), [`tests/test_smolvlm.py`](../tests/test_smolvlm.py), [`tests/test_libero_data.py`](../tests/test_libero_data.py), and [`tests/test_world_model.py`](../tests/test_world_model.py) by importing the schema modules in a fresh Python subprocess and asserting `"torch" not in sys.modules`.

---

## 2. Schema registration (`register_schemas()`) & `configs/` YAMLs

[`register_schemas()`](../keeper/config/schema.py) loads every schema dataclass into Hydra's global `ConfigStore`, and every YAML under [`configs/`](../configs/README.md) lists its registered schema **first** in `defaults:` (above `_self_`). YAMLs only select sibling groups and cross-group interpolations (e.g. `frameskip: ${data.frameskip}`, `action_dim: ${data.action_dim}`), never copying dataclass defaults. Because Hydra starts from the dataclass, any misspelled key (e.g. `data.frameksip=4`) or wrong type (e.g. `text_layers="fifteen"`) fails immediately at startup instead of being silently ignored.

---

## 3. Strict `from_config` validation

Components that accept either a dataclass or a plain mapping (such as [`SmolVLM.from_config`](../keeper/encoders/smolvlm/model.py), [`LiberoSource`](../keeper/data/sources/libero/source.py), and [`build_datasets`](../keeper/data/datasets.py)) merge the input onto `OmegaConf.structured(<ConfigCls>)` and convert back via `OmegaConf.to_object(...)`:

```python
resolved = OmegaConf.to_object(
    OmegaConf.merge(OmegaConf.structured(SmolVLMConfig), dict(cfg))
)
```

This gives three guarantees in two lines:
1. **Unknown keys raise `ConfigKeyError`** (never silently filtered out).
2. **Wrong types raise `ValidationError`**.
3. **Invariant checks in `__post_init__` run automatically** (for example, checking that `text_layers` is strictly increasing, `suites` and `val_suites` do not overlap, `frameskip % cache_stride == 0`, and `filter_noops=True` with `use_cache=True` has `cache_stride == 1`).

---

## 4. Separating data availability, splits, and model choices

Three config patterns carry through the repository:

- **Dataset plugins & mixtures (`BaseDataConfig` / `MixtureDataConfig`):** Single-source configs (such as `LiberoDataConfig`) support both suite/subset holdouts (`val_suites`) and deterministic per-task random episode holdouts (`val_fraction` + `val_split_seed`) simultaneously—returning a named dict of validation datasets (`{"train_heldout": ..., "libero_10": ...}`). `MixtureDataConfig` composes any combination of weighted training sources and named validation sources while verifying shape compatibility (`action_dim`, `proprio_dim`, `num_cameras`, `frameskip`) and computing `DatasetStats` strictly on training splits.
- **Proprioception keys (`BaseDataConfig.proprio_keys`):** Raw datasets and `stats.json` store **all** available proprioception fields (`source.all_proprio_keys`). Selecting a subset (e.g. 8-D without `joint_states`) is controlled via `proprio_keys` without re-downloading or recomputing stats, and requesting any field not present on disk or in `stats.json` fails loudly with `KeyError`.
- **Non-permanent SmolVLM truncation (`SmolVLMConfig.text_layers` vs. `load_lm_head`):** `text_layers` selects which 1-indexed LLM layers `encode_text` and `encode_multimodal` return; `load_lm_head` controls whether the in-memory instance keeps all layers + `lm_head` for `generate_from_tokens` or physically truncates to `max(text_layers)`. Because truncation only affects the live instance (never the HuggingFace cache or checkpoints), a checkpoint trained with truncated SmolVLM can always be reloaded with `load_lm_head=True` or different `text_layers` for later probes.

---

## 5. Portable paths for external SSDs

[`resolve_data_path`](../keeper/data/config.py) resolves dataset and cache directories in a fixed priority order:

1. Explicit path argument (`--root`, `--out`, or `cfg.root` / `cfg.cache`), if provided.
2. Environment variable (`KEEPER_DATA_ROOT` for raw datasets, `KEEPER_CACHE_DIR` for offline SmolVLM caches), if set.
3. Local fallback (`data/libero` or `data/cache/smolvlm256m`).

Every path is handled through `pathlib.Path.expanduser()` and all on-disk metadata uses POSIX relative paths (`<cache>/<source>/<subset>/<task>_tokens.h5`), so moving an external SSD between Linux, macOS, and Windows requires only updating the path argument or environment variable.
