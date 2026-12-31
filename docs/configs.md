# How Configs Work

This guide explains how typed Python dataclasses, OmegaConf, and Hydra's `ConfigStore` work together in **KEEPER**.

The central rule is **single source of truth**: every setting, its type, and its default value are defined once in a `torch`-free Python dataclass—never duplicated in YAML files, docs, or comments (see [`AGENTS.md`](../AGENTS.md)).

### Implemented config dataclasses

| Dataclass(es) | Module | Registered `ConfigStore` name | What it configures |
| --- | --- | --- | --- |
| `PerfSettings`, `TrainPerfSettings` | [`keeper/config/schema.py`](../keeper/config/schema.py) | `perf_schema`, `train_perf_schema` | Hardware precision, `torch.compile`, fused AdamW ([performance.md](performance.md)) |
| `SmolVLMConfig` | [`keeper/encoders/config.py`](../keeper/encoders/config.py) | `smolvlm_schema` | HuggingFace model ID, 1-indexed multi-layer `text_layers`, submodule pruning, orthogonal `load_lm_head` |
| `LiberoDataConfig` | [`keeper/data/config.py`](../keeper/data/config.py) | `data/libero_schema` | LIBERO suites/splits, cameras, `proprio_keys`, `frameskip`, `cache_stride`, `filter_noops`, orientation flip |

---

## 1. Why schemas stay `torch`-free

None of the modules in the table above import `torch` or `transformers`. That lets Hydra compose, validate, and print configs without waiting for PyTorch or GPU initialization, and lets lightweight utilities such as [`keeper/download.py`](../keeper/download.py) share constants (`LIBERO_SUITES`, `TARGET_SUITES`, `resolve_data_path`) with zero ML dependencies.

This invariant is enforced automatically in [`tests/test_foundation.py`](../tests/test_foundation.py), [`tests/test_smolvlm.py`](../tests/test_smolvlm.py), and [`tests/test_libero_data.py`](../tests/test_libero_data.py) by importing the schema modules in a fresh Python subprocess and asserting `"torch" not in sys.modules`.

---

## 2. Schema registration (`register_schemas()`)

[`register_schemas()`](../keeper/config/schema.py) loads every schema dataclass into Hydra's global `ConfigStore`:

```python
from hydra.core.config_store import ConfigStore
from keeper.config.schema import register_schemas

register_schemas()
cs = ConfigStore.instance()
```

When future YAML configs under `configs/` are added alongside `train.py` and `eval.py`, each YAML lists its registered schema first in `defaults:` (above `_self_`). Because Hydra starts from the dataclass, any misspelled key (e.g. `data.frameksip=4`) or wrong type (e.g. `text_layers="fifteen"`) fails immediately at startup instead of being silently ignored.

---

## 3. Strict `from_config` validation

Components that accept either a dataclass or a plain mapping (such as [`SmolVLM.from_config`](../keeper/encoders/smolvlm.py) and [`LiberoWindowDataset`](../keeper/data/datasets.py)) merge the input onto `OmegaConf.structured(<ConfigCls>)` and convert back via `OmegaConf.to_object(...)`:

```python
resolved = OmegaConf.to_object(
    OmegaConf.merge(OmegaConf.structured(SmolVLMConfig), dict(cfg))
)
```

This gives three guarantees in two lines:
1. **Unknown keys raise `ConfigKeyError`** (never silently filtered out).
2. **Wrong types raise `ValidationError`**.
3. **Invariant checks in `__post_init__` run automatically** (for example, checking that `text_layers` is strictly increasing, `frameskip % cache_stride == 0`, and `filter_noops=True` with `use_cache=True` has `cache_stride == 1`).

---

## 4. Separating data availability from model choices

Two config patterns carry through the repository:

- **Proprioception keys (`LiberoDataConfig.proprio_keys`):** Raw LIBERO HDF5 downloads and `stats.json` store **all** available proprioception fields (`ee_pos`, `ee_ori`, `gripper_states`, `joint_states`). Selecting a subset (e.g. 8-D without `joint_states`) is controlled via `proprio_keys` without re-downloading or recomputing stats, and requesting any field not present on disk or in `stats.json` fails loudly with `KeyError`.
- **Non-permanent SmolVLM truncation (`SmolVLMConfig.text_layers` vs. `load_lm_head`):** `text_layers` selects which 1-indexed LLM layers `encode_text` and `encode_multimodal` return; `load_lm_head` controls whether the in-memory instance keeps all layers + `lm_head` for `generate_from_tokens` or physically truncates to `max(text_layers)`. Because truncation only affects the live instance (never the HuggingFace cache or checkpoints), a checkpoint trained with truncated SmolVLM can always be reloaded with `load_lm_head=True` or different `text_layers` for later probes.

---

## 5. Portable paths for external SSDs

[`resolve_data_path`](../keeper/data/config.py) resolves dataset and cache directories in a fixed priority order:

1. Explicit path argument (`--root`, `--out`, or `cfg.root` / `cfg.cache`), if provided.
2. Environment variable (`KEEPER_DATA_ROOT` for raw LIBERO HDF5s, `KEEPER_CACHE_DIR` for offline SmolVLM caches), if set.
3. Local fallback (`data/libero` or `data/cache/smolvlm256m`).

Every path is handled through `pathlib.Path.expanduser()` and all on-disk metadata uses POSIX relative paths, so moving an external SSD between Linux, macOS, and Windows requires only updating the path argument or environment variable.
