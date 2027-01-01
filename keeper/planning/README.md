# `keeper/planning`

Horizon-agnostic receding-horizon MPC planners for **KEEPER** (see [`docs/keeper_architecture.md`](../../docs/keeper_architecture.md) §3.8).

## Contents

| File | What it holds |
| --- | --- |
| [config.py](config.py) | `torch`-free `RolloutPlannerConfig` (`n_samples`, `horizon`, `noise_scale`) |
| [rollout_ranking.py](rollout_ranking.py) | `RolloutRankingPlanner` and `PlanResult`: closed-loop `(π, P)` imagination + single batched `V` scoring (with `n_samples=1` raw-policy fast path) |
| [`__init__.py`](__init__.py) | Lazy public exports (`RolloutPlannerConfig`, `RolloutRankingPlanner`, `PlanResult`) |
