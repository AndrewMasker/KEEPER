"""Stage-2/3 offline value calibration & ranking diagnostics suite (docs/keeper_training.md §7).

Measures value-head quality on both **closed-loop** ``K`` and **open-loop**
``K_hat`` states across three pairwise ranking / ROC-AUC checks:

1. **Temporal progress accuracy:** fraction of pairs within successful windows
   where a later state scores strictly higher than an earlier state.
2. **Goal-matching ROC-AUC:** separating matched ``(K, g)`` pairs from
   cross-task mismatched ``(K, g_other)`` pairs.
3. **Success vs. failure ROC-AUC:** when the split contains both successful
   and failed rollouts, separating terminal states of successes vs. failures.
"""

from __future__ import annotations

from typing import Any

from omegaconf import DictConfig, OmegaConf
import torch
from torch.utils.data import DataLoader

from keeper.data.datasets import build_datasets
from keeper.data.stats import DatasetStats
from keeper.models.value_train import ValueTrainModel
from keeper.models.value_train.model import apply_cross_task_negatives
from keeper.progress import log
from keeper.train import to_device


def binary_roc_auc(pos_scores: list[float], neg_scores: list[float]) -> float | None:
    """Exact pairwise Mann-Whitney ROC-AUC in ``[0, 1]`` (``None`` if either class is empty)."""
    if not pos_scores or not neg_scores:
        return None
    wins = 0.0
    total = len(pos_scores) * len(neg_scores)
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / total


@torch.no_grad()
def _score_states(model: ValueTrainModel, K: torch.Tensor, prompts: list[str]) -> torch.Tensor:
    """Decode ``K`` to raw VLM scale, run frozen VLM multimodal pass, and score via ``model.value.score``."""
    o_raw = model.world_model.decode_visual_raw(K)
    h_vlm, h_mask = model.encoder.encode_multimodal(o_raw, prompts)
    return model.value.score(K, h_vlm, h_mask).float()


@torch.no_grad()
def run(
    cfg: DictConfig,
    model: ValueTrainModel,
    device: torch.device,
    *,
    dataset: Any | None = None,
    stats: DatasetStats | None = None,
) -> dict[str, Any]:
    """Run offline value calibration metrics on closed-loop K and open-loop K_hat."""
    s = cfg.suite
    num_frames, _fs = model.train_window()

    if dataset is None:
        data_cfg = OmegaConf.to_container(cfg.data, resolve=True)
        train_ds, val_datasets = build_datasets(data_cfg, num_frames=num_frames, stats=stats)
        if s.split is not None:
            if s.split not in val_datasets:
                raise KeyError(f"val split {s.split!r} not found; available: {sorted(val_datasets)}")
            dataset = val_datasets[s.split]
        elif val_datasets:
            dataset = val_datasets[next(iter(val_datasets))]
        else:
            dataset = train_ds
        close_after = [train_ds, *val_datasets.values()]
    else:
        close_after = []

    loader = DataLoader(dataset, batch_size=int(s.batch_size), shuffle=False)
    model.eval()

    results_by_mode: dict[str, dict[str, Any]] = {}
    try:
        for mode_name, open_frac in (("closed_K", 0.0), ("open_K_hat", 1.0)):
            order_correct = 0
            order_total = 0
            matched_scores: list[float] = []
            mismatched_scores: list[float] = []
            succ_scores: list[float] = []
            fail_scores: list[float] = []

            for b_idx, batch in enumerate(loader):
                if b_idx >= int(s.max_batches):
                    break
                batch = to_device(batch, device)
                sampled = model.world_model.sample_beliefs(
                    batch,
                    open_horizon=int(s.open_horizon),
                    open_fraction=open_frac,
                    samples_per_window=1,
                )
                v_cur = _score_states(model, sampled.K, sampled.prompts)
                v_nxt = _score_states(model, sampled.K_next, sampled.prompts)

                # 1. Temporal progress ordering on successful episodes: K_next should score >= K_cur.
                succ_mask = sampled.success > 0.5
                if succ_mask.any():
                    order_correct += int((v_nxt[succ_mask] > v_cur[succ_mask]).sum().item())
                    order_total += int(succ_mask.sum().item())
                    succ_scores.extend(v_nxt[succ_mask].cpu().tolist())
                fail_mask = ~succ_mask
                if fail_mask.any():
                    fail_scores.extend(v_nxt[fail_mask].cpu().tolist())

                # 2. Cross-task negative discrimination.
                neg_prompts, _, is_neg = apply_cross_task_negatives(
                    sampled.prompts, sampled.tasks, torch.ones_like(v_cur), p_neg=1.0,
                )
                if is_neg.any():
                    v_neg = _score_states(model, sampled.K[is_neg], [p for p, flg in zip(neg_prompts, is_neg.tolist(), strict=True) if flg])
                    matched_scores.extend(v_cur[is_neg].cpu().tolist())
                    mismatched_scores.extend(v_neg.cpu().tolist())

            results_by_mode[mode_name] = {
                "progress_pair_acc": (order_correct / order_total) if order_total > 0 else None,
                "goal_match_auc": binary_roc_auc(matched_scores, mismatched_scores),
                "success_vs_failure_auc": binary_roc_auc(succ_scores, fail_scores),
                "n_pairs": order_total,
            }
    finally:
        for ds in close_after:
            if hasattr(ds, "close"):
                ds.close()

    log(f"[eval] value_diagnostics | closed={results_by_mode['closed_K']} | open={results_by_mode['open_K_hat']}")
    return results_by_mode
