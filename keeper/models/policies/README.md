# `keeper/models/policies`

Swappable **Policy** (`π`) plugins for **KEEPER**, loaded dynamically by `keeper.registry.build_policy`.

Every policy is a pure PyTorch `nn.Module` implementing the two-method [`Policy`](base.py) protocol—zero world-model loading, rollout extraction, text-embedding caching, or checkpoint-filtering boilerplate (all of that is handled by [`keeper/models/policy_train/`](../policy_train/README.md) during training and [`keeper/agent.py`](../../agent.py) at runtime).

## Contents

| File / Folder | What it holds |
| --- | --- |
| [base.py](base.py) | `torch`-free `BasePolicyConfig` and runtime-checkable `Policy` protocol (`loss` and `sample`) |
| [mlp_policy/](mlp_policy/README.md) | Minimal mean-pooling MLP reference baseline (used for smoke tests and as a template) |
| [`__init__.py`](__init__.py) | Public re-exports (`BasePolicyConfig`, `Policy`) |

## How to implement your own policy (e.g. Conditional Flow Matching)

1. Create a folder `keeper/models/policies/<your_name>/` with three files:
   - `config.py`: `torch`-free `@dataclass` inheriting `BasePolicyConfig` with `name: str = "<your_name>"` and your hyperparameters (depth, heads, flow ODE steps, readout queries, etc.).
   - `model.py`: `nn.Module` implementing:
     - `from_config(cls, cfg)` (strict OmegaConf merge onto your config dataclass)
     - `loss(self, K, G_llm, G_mask, action, *, weights=None) -> (loss, parts)`
       - `K`: `(B, n_K, d_K)` closed-loop or imagined belief tokens
       - `G_llm`: `(B, n_taps, L_g, text_dim)` cached frozen LLM text features
       - `G_mask`: `(B, L_g)` bool padding mask (`True` = valid token; pass directly to `Transformer(..., kv_mask=...)`)
       - `action`: `(B, frameskip, action_dim)` quantile-normalized target chunk
       - `weights`: optional `(B,)` non-negative AWR weights (`None` in Stage 2 BC; weighted average in Stage 3b)
     - `sample(self, K, G_llm, G_mask, *, noise=None, noise_scale=1.0) -> (B, frameskip, action_dim)`
   - `__init__.py`: lazy `build(cfg)` calling `YourPolicy.from_config(cfg)`.
2. Register your schema in [`keeper/config/schema.py`](../../config/schema.py):
   ```python
   cs.store(group="policy", name="<your_name>_schema", node=YourPolicyConfig)
   ```
3. Add a tiny YAML `configs/policy/<your_name>.yaml` linking dimensions (`d_K`, `text_dim`, `action_dim`, `frameskip`) to your model/data/encoder groups.
4. Train it directly on any frozen Stage-1 world model (Stage 2 BC or Stage 3b AWR) and plug it straight into `KeeperAgent` and `keeper.eval`:
   ```bash
   uv run python -m keeper.train model=policy_train policy=<your_name> model.wm_run=runs/wm_.../
   ```
