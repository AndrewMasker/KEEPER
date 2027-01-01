# `configs`

Hydra YAML configs for `keeper.train` and `keeper.eval`. Every setting and default lives once in its `torch`-free dataclass registered in [`keeper/config/schema.py`](../keeper/config/schema.py); YAML files only bind schemas and cross-group interpolations (`${...}`).

## Contents

| File / Folder | What it holds |
| --- | --- |
| [train.yaml](train.yaml) | Top-level Hydra config for `python -m keeper.train` |
| [eval.yaml](eval.yaml) | Top-level Hydra config for `python -m keeper.eval` |
| `model/` | Runnable training targets (`world_model.yaml`, `policy_train.yaml`, `value_train.yaml`) |
| `encoder/` | Frozen VLM plugins (`smolvlm.yaml`) |
| `data/` | Dataset plugins (`libero.yaml`, `rollouts.yaml`) |
| `policy/` | Swappable Policy plugins (`mlp_policy.yaml`; add your own here!) |
| `value/` | Swappable ValueHead plugins (`vlm_value.yaml`) |
| `planner/` | Receding-horizon planners (`rollout_ranking.yaml`) |
| `suite/` | Evaluation suites (`wm_diagnostics.yaml`, `value_diagnostics.yaml`, `rollout_eval.yaml`) |
