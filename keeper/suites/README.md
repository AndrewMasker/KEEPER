# `keeper/suites`

Evaluation and diagnostic suites loaded dynamically by `keeper.registry.get_suite` (`suite.name == module name`).

## Contents

| File | What it does |
| --- | --- |
| [wm_diagnostics.py](wm_diagnostics.py) | Stage-1 world-model exit gates: open-loop visual/proprio rollout MSE vs. copy-last-frame baseline, `delta_K_norm`, `d_dyn`, RankMe effective rank, readout attention entropy, and optional untouched VLM zero-shot VQA decode probe |
| [value_diagnostics.py](value_diagnostics.py) | Stage-2/3 offline value calibration on both closed-loop `K` and open-loop `K_hat`: temporal progress ordering accuracy, matched vs. cross-task negative ROC-AUC, and success vs. failure ROC-AUC |
| [rollout_eval.py](rollout_eval.py) | Closed-loop online evaluation of `KeeperAgent` across `n_samples` / `horizon` with optional camera blackout stress tests and `RolloutSource` episode saving for Stage 3 |
| [`__init__.py`](__init__.py) | Package marker |
