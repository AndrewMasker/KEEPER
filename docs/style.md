# Code and Docs Style

How code, comments and docs are written in this repository. Match it in every change, so a new file reads like the files around it.

The rules in [`AGENTS.md`](../AGENTS.md) come first; this guide covers the look and feel they leave open. When this guide and the code around a change disagree, follow the surrounding code and mention the mismatch.

Andrew reads this code to learn it. Most of the conventions below come from that: code that explains itself, comments that teach, and docstrings that say what shapes and units go in and out.

## Contents

1. [Formatting and linting](#1-formatting-and-linting)
2. [Naming](#2-naming)
3. [Module layout](#3-module-layout)
4. [Docstrings](#4-docstrings)
5. [Comments](#5-comments)
6. [Types, dataclasses and interfaces](#6-types-dataclasses-and-interfaces)
7. [Tensors, shapes and units](#7-tensors-shapes-and-units)
8. [Errors and validation](#8-errors-and-validation)
9. [Console output](#9-console-output)
10. [Configs](#10-configs)
11. [Tests](#11-tests)
12. [Markdown docs](#12-markdown-docs)
13. [Git and pull requests](#13-git-and-pull-requests)

---

## 1. Formatting and linting

- **Ruff lints, nothing formats.** `uv run ruff check .` runs rules `E`, `F`, `W` and `B` (`pyproject.toml`). Never run `ruff format`, Black or isort, and never rewrap existing comments: they would break the aligned comment columns.
- **Line length is not capped** (`E501` is ignored). Code lines run to about 120 characters and lines with a trailing comment to about 150. Wrap when a line stops being readable, not at a fixed column. Docstring prose is the exception: wrap it at about 78 characters (see [Docstrings](#4-docstrings)).
- **Indentation** is 4 spaces. **Strings** use double quotes; single quotes appear only inside f-strings that already use double quotes (`f"{cfg.name}_{time.strftime('%Y%m%d_%H%M%S')}"`).
- **Blank lines.** Two between top-level definitions, one between methods. A module-level section divider has two blank lines on each side.
- **Continuation lines** use either style, whichever reads better:
  - aligned with the opening bracket, for signatures and calls that fit on two or three lines:
    ```python
    def __init__(self, d_x_q: int, d_x_kv: int, dim: int,
                 n_heads: int, qk_norm: bool = True):
    ```
  - one item per line with a trailing comma, for long argument lists and nested structures.
- **One statement per line**, with one exception: two short related statements may share a line in tests (`a = x.clone(); a[0] = 1.0`). `E702` is ignored for this.
- **Tuple assignment** of closely related attributes on one line is fine: `self.prefix, self.total = prefix, max(int(total), 1)`.

## 2. Naming

| What | Convention | Examples |
| --- | --- | --- |
| Packages and modules | short `snake_case` nouns | `keeper/runs.py`, `keeper/models/blocks/norms.py`, `keeper/models/world_model/` |
| Classes | `PascalCase`; acronyms keep the casing of their usual spelling | `MultiHeadAttention`, `SphericalNorm`, `ResolvedPerf`, `CheckpointState` |
| Config dataclasses | `<Thing>Config` for a config group, `<Thing>Schema` for a top-level entry config, `<Thing>Settings` for a block inside one | `PerfSettings`, `TrainPerfSettings`, `TrainSchema`, `WorldModelConfig` |
| Functions and methods | `snake_case`, usually a verb phrase | `build_model`, `load_run`, `resolve_perf`, `make_K_norm` |
| Factory classmethods | `from_<source>` | `WorldModel.from_config` |
| Private helpers | a leading underscore; module-private ones too | `_atomic_save`, `_load`, `_resolve_toggle` |
| Constants | `UPPER_SNAKE_CASE` at module level, tuples for allowed values | `K_NORMS`, `PRECISIONS`, `TOGGLES`, `COMPILE_MODES` |
| Variables | descriptive `snake_case`; short names for tensors and their sizes (see [Tensors](#7-tensors-shapes-and-units)) | `run_dir`, `K_hat`, `z_obs`, `delta_K`, `B, n_q, d_K` |
| Counts | `n_<things>` for new names; `num_<things>` only where a library already uses it | `n_K`, `n_heads`, `n_cam`, `n_patches`, `n_tokens`; `num_workers` |
| Booleans | a state or a choice, not `is_` by default | `qk_norm`, `keep_epoch`, `epoch_done`, `detach_open_start` |
| Config keys | `snake_case`, the same name as the dataclass field | `perf.precision`, `perf.fused_optimizer` |
| Component, group and file names | `snake_case` strings; a model or suite's `name` is its module's name (`keeper/registry.py`); a group's schema is `<name>_schema` | `"world_model"` (`keeper/models/world_model/`), `"diagnostics"` (`keeper/suites/diagnostics.py`), `world_model_schema` |
| Tests | `test_<what must hold>`, phrased as the claim | `test_k_norms_are_idempotent_and_have_expected_scale`, `test_load_model_state_rejects_unexpected_keys` |
| Branches | `bot/<topic>` (bot account), `docs/<topic>` (docs only) | `bot/repo-foundation`, `docs/architecture-notes` |

**Spelling.** Use American spelling throughout (`normalize`, `optimize`, `initialize`, `color`, `behavior`), except for the word `grey`, which is always spelled with an `e` (`AGENTS.md`).

## 3. Module layout

A module reads top to bottom in this order:

1. **Module docstring** (see [Docstrings](#4-docstrings)).
2. `from __future__ import annotations` in every module with code. Package `__init__.py` files are the exception.
3. **Imports**, in three groups separated by a blank line: standard library, third party, then this package. Inside a subpackage (`keeper/models/blocks/`), sibling modules are imported relatively (`from .blocks import make_2d_sincos`); everything else uses absolute `keeper.` imports. Order within a group is roughly alphabetical, without running an import sorter.
4. **Module constants**, each with a trailing comment saying what it is:
   ```python
   K_NORMS = ("layernorm", "rmsnorm", "sphericalnorm")  # allowed names for make_K_norm
   ```
5. **Definitions**, ordered so a reader meets the building blocks before what uses them (in `blocks.py`: `MultiHeadAttention`, `TransformerMLP`, `TransformerBlock`, `Transformer`).
6. `if __name__ == "__main__":` last, with a trailing comment: ``if __name__ == "__main__":  # run as `python -m keeper.train` ``.

**Section dividers** split long modules and test files into named parts. The label is lowercase and the dashes end near column 78. Inside a class, the divider is indented and has no blank line after it:

```python
# -------------------------------------------------------------------- norms


def test_k_norms_are_idempotent():

    # --------------------------------------------------------------- encoding
    def encode_obs(self, obs):
```

A larger break inside one module uses a three-line banner with a title, followed by a comment block that explains the whole section:

```python
# ---------------------------------------------------------------------------
# Checkpoint loading helpers
# ---------------------------------------------------------------------------
```

**Lazy imports** go inside the function that needs them, with a comment saying why: heavy or optional dependencies (`import mujoco`, `from transformers import ...`), or imports that would otherwise be circular (`from keeper.registry import build_model  # imported here to avoid a circular import at module load`).

**Package `__init__.py`** files hold a one-line docstring and nothing else, unless the package has a public library API. Then, like `keeper/models/blocks/__init__.py`, the docstring lists each file with one line about it, and the module re-exports the public names and lists them in `__all__`.

Each code folder also has a `README.md` (see [Markdown docs](#12-markdown-docs)).

## 4. Docstrings

Every module, class, function and method gets a docstring, private helpers included (all but tiny nested lambdas/closures have one). Use triple double quotes, with the closing quotes on their own line when there is more than one line.

### Module docstrings

- **First line:** what the module is, ending with a period, often with a pointer to the doc that explains the design: `"""Idempotent per-token normalizations for the knowledge state K (see docs/keeper_architecture.md).`
- **Body:** the background a reader needs before the code. How the pieces work, the data layout on disk, the units that cross its boundaries, a usage example, and how the module is used by the rest of the repo. Long bodies are split into titled sections with reStructuredText underlines (`----` for sections).
- **Diagrams and examples** go in literal blocks: end the line before with `::`, leave a blank line and indent by 4.

### Class docstrings

A one-line summary, then what an instance holds or does, then any of these sections, in this order:

```python
class Progress:
    """A status line for ``total`` units of work: done/total, percent, elapsed, EMA ETA and rate.

    Args:
        prefix: printed at the start of every line, e.g. "[train] epoch 1".
        total: units of work, e.g. optimizer steps or episodes.
        warmup: ignore the first ``warmup`` completed units when computing the
            ETA rate.
    """
```

- `Args:` documents the constructor's arguments in the class docstring, one `name: description.` per line, continuation lines indented 4 more. Write `Args (keyword only):` when they are keyword-only.
- `Shapes:` gives input and output shapes for modules.

`__init__` gets a short docstring of its own that points back: `"""Build the pre-norms, Q/KV/output projections, and optional QK-Norm (see the class docstring)."""`

### Function and method docstrings

- **First line:** what it returns or does, in one line, as long as it needs to be. Mapping-style summaries are common and welcome: `"""Seconds -> "42s", "3:05" or "1:02:03"."""`
- **Body** (if needed): the shapes of every tensor argument and the return value, units, what is checked and what raises, and *why* it works this way. Write plain sentences, not just headings.
- `Args:` and `Returns:` sections are used when there are several arguments or a structured return.

### Markup

- Double backticks (reStructuredText) for code inside docstrings: ``` ``cfg`` ```, ``` ``weights_only=True`` ```, ``` ``"auto"`` ```.
- Paths and dotted names are written bare: `keeper/runs.py`, `keeper/config/schema.py`, `keeper.models.blocks`.
- Emphasis with `*asterisks*`, used sparingly for the word that carries the point.
- Docstring prose wraps at about 78 characters; summary lines and literal blocks may run longer.

## 5. Comments

Comments teach. Andrew reads this code to learn how every piece works from top to bottom without having to reverse-engineer dense blocks of code. **Write thorough, line-by-line explanatory comments throughout all code**—do not leave multi-line stretches of uncommented logic, tensor math, training/eval loops, I/O, or control flow.

### Line-by-line trailing comments, aligned

Every meaningful executable line (tensor ops, indexing/slicing, branching, loop headers, helper calls, state updates, config wiring, I/O) carries an aligned trailing comment explaining what that step accomplishes, its shape/units, or why it is there. Only genuinely trivial boilerplate (like `super().__init__()`, `else:`, closing brackets, or a bare `return` whose value was just explained on the previous line) needs no comment. **Within a function or block, trailing comments line up in one column**, set by the longest line in that block:

```python
run_dir = Path(run_dir)                        # accept a str too
cfg = OmegaConf.load(run_dir / "config.yaml")  # the resolved config the run was trained with
if overrides:                                  # command-line model.* / data.* changes
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))  # apply dotlist overrides cleanly
```

- A new block or function may start a new column. A single very long line may overrun the column rather than pushing the whole block right.
- When editing, keep the column: pad new comments to it, and re-pad the block if a new line is longer. Never reflow by running a formatter.
- Trailing comments are short fragments, usually starting lowercase, without a final period: `# (B, n_q, dim)`, `# atomic rename over any previous file`.
- The same aligned column is used for dataclass fields, constants, `nn.Sequential` layers and YAML keys.

### Full-line comments

Full sentences, capitalized, placed above a multi-line block or tricky step to frame the big-picture goal or invariant before the line-by-line comments walk through the details:

```python
# Explicit eps avoids PyTorch's dtype-dependent default (~7.8e-3 in bf16 vs ~1.2e-7 in fp32).
return nn.RMSNorm(d_K, eps=1e-6, elementwise_affine=False)
```

### What comments say

- **What this step does in plain English**, especially in loops, orchestration, I/O, and branching: `# skip already-completed batches when resuming mid-epoch`.
- **Shapes and dtypes** after every reshape, slice, concatenation, reduction, or new tensor: `# (B, n_q, dim) -> (B, n_q, d_x_q)`.
- **Units** wherever a value crosses a boundary: `# un-standardize back to raw SmolVLM-256M projector scale`.
- **Why**, especially for anything that looks subtle or non-obvious: `# out of place, so the caller's tensor (and autograd) is untouched`.
- Describe the code as it is. No `TODO`, `FIXME`, or comments about planned code; plans go in `docs/`.
- Never copy a config default value into a comment (see `AGENTS.md`).

### Lint suppressions

`# noqa: <code>` with the code named, plus the reason when it is not obvious.

## 6. Types, dataclasses and interfaces

- **Annotate public signatures** (arguments and return type). Local variables are annotated only when the type is not obvious (`totals: dict[str, float] = {}`).
- **Modern syntax:** `X | None`, `str | Path`, and built-in generics (`dict[str, Any]`, `tuple[int, int]`, `list[str]`). Use `Mapping` and `Sequence` from `collections.abc` or `typing` for read-only inputs.
- **`Optional[...]` only in Hydra schema dataclasses** (`keeper/config/schema.py`, `keeper/models/*/config.py`), where OmegaConf reads the annotations.
- **Dataclasses** for config schemas and plain records (`CheckpointState`); `@dataclass(frozen=True)` for resolved settings that must not change (`ResolvedPerf`). Mutable defaults use `field(default_factory=...)`. Validation goes in `__post_init__`. Derived values are `@property` methods with a docstring.
- **Duck typing over base classes.** Interfaces are `typing.Protocol`s or documented method contracts (the model contract in `AGENTS.md`); optional hooks are looked up with `getattr(model, "trainable_state_dict", None)`. Do not add abstract base classes.
- **Swappable components are found by name** (`keeper/registry.py`): a model package exports `build(cfg)` and a suite module defines `run(cfg, model, device)`. Never `if cfg.name == ...` in `train.py` or `eval.py`.
- `zip(..., strict=True)` whenever the inputs must have the same length (bugbear `B905`).

## 7. Tensors, shapes and units

- **Shape notation** is a tuple in parentheses with named or concrete sizes: `(B, n_K, d_K)`, `(B, n_cam, 64, 576)`, `(B, 4, 7)`. Use `->` for a transformation: `(B, d_vec) -> (B, n_tokens, d_token)`.
- **Size letters:**

  | Letter | Meaning | Where |
  | --- | --- | --- |
  | `B`, `T` | batch / episodes, time (chunk steps) | model, data, rollout, eval |
  | `n_K`, `d_K` | knowledge slots (`64`), slot width (`256`) | world model, policy, value |
  | `n_cam`, `n_patches`, `d_vlm` | cameras (`2`), tokens per camera (`64`), SmolVLM width (`576`) | perception, visual decoder, value |
  | `n_q`, `n_kv`, `d_x_q`, `d_x_kv` | query/KV lengths and widths | attention and transformer blocks |
  | `N`, `H` | planner candidate rollouts, planning horizon | planning and eval |

  Unpack sizes into the same short names: `B, n_q, _ = x_q.shape  # batch size and number of query tokens`.
- **Units at boundaries** (LIBERO `OSC_POSE` commands vs. quantile-normalized chunked actions, raw vs. z-scored proprioception, raw vs. dataset-standardized SmolVLM visual tokens) are written out wherever a value crosses one, and modules that convert between them keep a units table in their docstring.
- **Never modify a caller's tensor in place.** Clone first and say so.

## 8. Errors and validation

- **Fail loudly.** Check inputs and config values where they enter and raise with a clear message; never silently filter, clamp or ignore. Unknown config keys must raise (`AGENTS.md`).
- **Exception types:**

  | Raise | When |
  | --- | --- |
  | `ValueError` | a bad argument or config value (most cases) |
  | `KeyError` | a missing or duplicate name: registry lookups, checkpoint keys |
  | `RuntimeError` | state that does not match: checkpoint vs. model, hardware that lacks a requested feature |
  | `IndexError`, `FileNotFoundError` | their usual meanings |

- **Messages** are f-strings that start lowercase, name the thing, and say what was expected and what was got. Quote names with `!r`:
  ```python
  raise ValueError(f"perf.precision must be one of {PRECISIONS}; got {precision!r}")
  raise ValueError(f"expected {self.n_patches} visual tokens, got {x.shape[1]}")
  ```
- `assert` is for tests. Prefer an explicit `raise` in library code.
- Comment the branch that raises with the reason it can happen: `if bad_missing or result.unexpected_keys:  # a different architecture than the run trained`.

## 9. Console output

- Training, suites, and evaluation print through `keeper/progress.py`: `log(msg)` for a line, `with stage(msg):` for a timed step, `Progress` for a status line with an ETA. Prefix lines with a bracketed tag: `[train]`, `[val]`, `[ckpt]`, `[eval]`, `[plan]`, `[cache]`.
- Printing must not add GPU syncs: pass values that are already Python floats.
- Number formats: `:.4f` for losses and scores, `:.1%` for rates, `:,` for large counts, and `fmt_time` for durations.

## 10. Configs

- Each setting lives once, in a `torch`-free dataclass field with its type, default and a trailing comment (units, allowed values, or where the default comes from). Allowed values for a string field are listed with ` | `:
  ```python
  precision: str = "auto"         # auto (bf16 on Ampere+ CUDA, else fp32) | bf16 | tf32 | fp32
  ```
- Group related fields under a comment header inside the dataclass.
- Schema modules stay `torch`-free (`AGENTS.md`).
- **YAML files** open with a comment block: what the file is, which dataclass holds its settings and defaults, and one or two example overrides. Then `defaults:` with the schema first and `_self_` after it. The body only links values to other groups, with aligned trailing comments.

## 11. Tests

- **Offline and on CPU**, with zero network downloads (`AGENTS.md`).
- **One test per claim.** The name states the claim (`test_k_norms_are_idempotent_and_have_expected_scale`) and the docstring restates it in a sentence.
- Test files have a module docstring saying what they cover and how to run them, and are split by section dividers (`norms`, `attention`, `embeddings`, ...).
- Tests double as worked examples, so they get the same aligned trailing comments as library code, explaining expected numbers and shapes.
- Check against a hand computation or an independent path where possible (e.g. fused SDPA vs. explicit attention weights, exact sphere norms, round-trip checkpoints).
- Use plain `assert`, with a message when the failure would otherwise be unclear. Use `pytest.raises(..., match="...")` for errors and `pytest.mark.parametrize` for the same check over several settings.
- Shared helpers in a test module are small functions with docstrings; fixtures shared across files live in `tests/conftest.py`.

## 12. Markdown docs

- **Folder READMEs.** Every folder under `keeper/`, `configs/`, `docs/` and `tests/` has a `README.md`: a `#` title, a short paragraph on what the folder is for, and a `## Contents` table (`| File | What it holds |` or `| File | What it does |`) with one row per file, linked. Add a row when adding a file.
- **Titles** are Title Case (`# Code and Docs Style`); section headings below them are sentence case (`## Formatting and linting`). Long guides number their `##` sections and separate them with `---`.
- **Links** are relative Markdown links (`[keeper_architecture.md](keeper_architecture.md)`). Paths, commands, config keys and code are in backticks.
- **Notation** in the method docs: bold for the model's parts on first use (**K**, **P**, **C**, **π**, **V**), Unicode subscripts in prose (Kₜ₊₁), `$$ ... $$` for displayed equations, sg(·) for stop-gradient. Pseudocode and data flow go in fenced code blocks.
- **Design numbers** live in `docs/keeper_architecture.md` and `docs/keeper_training.md` until code exists; then each number moves to that code's config and the docs point to it (`AGENTS.md`).
- **Open decisions** are marked **Decide** and collected under a closing `## Open questions`. Ask Andrew before resolving one.
- Write plainly: short sentences, concrete numbers, the reason behind each choice.

## 13. Git and pull requests

- Work on a branch, never on `master`: `bot/<topic>` for work done with the bot account, `docs/<topic>` for doc-only changes.
- **Commit messages:** imperative, sentence case, no trailing period, no type prefix, saying what the change does: `Add repository foundation, core utilities, and shared transformer blocks`.
- Changes reach `master` through a pull request that Andrew merges. Run the checks in `AGENTS.md` (`uv run ruff check .`, `uv run pytest`) before opening it.
