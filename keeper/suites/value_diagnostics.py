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
    # Compute exact Mann-Whitney U statistic: probability a random positive outranks a random negative.
    if not pos_scores or not neg_scores:                            # ROC-AUC is undefined when one class has zero samples
        return None
    wins = 0.0                                                      # count of concordant (pos > neg) pairs + half ties
    total = len(pos_scores) * len(neg_scores)                       # total positive-negative comparison pairs
    for p in pos_scores:                                            # iterate over every positive-class scalar score
        for n in neg_scores:                                        # compare against every negative-class scalar score
            if p > n:                                               # positive strictly outranks negative -> full credit
                wins += 1.0
            elif p == n:                                            # exact tie -> standard Mann-Whitney half credit
                wins += 0.5
    return wins / total                                             # fraction of pairs ordered correctly in [0, 1]


@torch.no_grad()
def _score_states(model: ValueTrainModel, K: torch.Tensor, prompts: list[str]) -> torch.Tensor:
    """Decode ``K`` to raw VLM scale, run frozen VLM multimodal pass, and score via ``model.value.score``."""
    # Un-standardize decoded visual tokens before feeding them into the frozen VLM multimodal backbone.
    o_raw = model.world_model.decode_visual_raw(K)                   # (B, n_cam, P, D) raw VLM projector scale
    h_vlm, h_mask = model.encoder.encode_multimodal(o_raw, prompts)  # tapped VLM hidden states + attention validity mask
    return model.value.score(K, h_vlm, h_mask).float()               # (B,) scalar expected value in fp32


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
    # Resolve the model's window length and open the target validation split (unless tests injected a dataset).
    s = cfg.suite                                                   # suite config (split, batch_size, max_batches, open_horizon)
    num_frames, _fs = model.train_window()                          # chunked window length required by the value trainer

    if dataset is None:                                             # standard CLI path: construct splits from cfg.data
        data_cfg = OmegaConf.to_container(cfg.data, resolve=True)   # plain dict with Hydra interpolations resolved
        train_ds, val_datasets = build_datasets(data_cfg, num_frames=num_frames, stats=stats)  # build train + named val splits
        if s.split is not None:                                     # explicit validation split requested
            if s.split not in val_datasets:                         # fail loudly if requested split is absent
                raise KeyError(f"val split {s.split!r} not found; available: {sorted(val_datasets)}")
            dataset = val_datasets[s.split]                         # select requested named val split
        elif val_datasets:                                          # default to the first held-out validation split
            dataset = val_datasets[next(iter(val_datasets))]        # evaluate on primary val split
        else:
            dataset = train_ds                                      # fallback when data config defines no val split
        close_after = [train_ds, *val_datasets.values()]            # track HDF5 handles opened here for cleanup
    else:
        close_after = []                                            # caller owns injected dataset lifecycle

    loader = DataLoader(dataset, batch_size=int(s.batch_size), shuffle=False)  # sequential deterministic evaluation pass
    model.eval()                                                    # disable dropout / training-only behavior

    # Evaluate separately on closed-loop filtered states (K) and open-loop imagined states (K_hat).
    results_by_mode: dict[str, dict[str, Any]] = {}                 # {"closed_K": {...}, "open_K_hat": {...}}
    try:
        for mode_name, open_frac in (("closed_K", 0.0), ("open_K_hat", 1.0)):  # compare real filtered vs pure imagined beliefs
            order_correct = 0                                       # count of successful pairs where V(K_{t+1}) > V(K_t)
            order_total = 0                                         # total successful consecutive pairs tested
            matched_scores: list[float] = []                        # V(K, g) scores for true task prompts
            mismatched_scores: list[float] = []                     # V(K, g_other) scores for swapped cross-task prompts
            succ_scores: list[float] = []                           # V(K_next, g) scores on successful episodes
            fail_scores: list[float] = []                           # V(K_next, g) scores on failed episodes

            for b_idx, batch in enumerate(loader):                  # iterate over held-out windows
                if b_idx >= int(s.max_batches):                     # cap batch count for bounded eval runtime
                    break
                batch = to_device(batch, device)                    # move nested tensors to target device
                sampled = model.world_model.sample_beliefs(         # extract paired (K, K_next) beliefs in closed or open mode
                    batch,                                          # batch containing obs, actions, prompts, tasks, success
                    open_horizon=int(s.open_horizon),               # rollout steps when open_frac > 0
                    open_fraction=open_frac,                        # 0.0 = all closed-loop K, 1.0 = all open-loop K_hat
                    samples_per_window=1,                           # one (K, K_next) pair per window for clean statistics
                )
                v_cur = _score_states(model, sampled.K, sampled.prompts)       # (B,) fp32 value at earlier state K_t
                v_nxt = _score_states(model, sampled.K_next, sampled.prompts)  # (B,) fp32 value at later state K_{t+1}

                # 1. Temporal progress ordering on successful episodes: K_next should score > K_cur.
                succ_mask = sampled.success > 0.5                   # (B,) bool mask selecting successful trajectories
                if succ_mask.any():                                 # accumulate ordering accuracy & positive-outcome scores
                    order_correct += int((v_nxt[succ_mask] > v_cur[succ_mask]).sum().item())  # strictly increasing value count
                    order_total += int(succ_mask.sum().item())      # denominator for progress_pair_acc
                    succ_scores.extend(v_nxt[succ_mask].cpu().tolist())  # positive class for success-vs-failure AUC
                fail_mask = ~succ_mask                              # (B,) bool mask selecting failed trajectories
                if fail_mask.any():                                 # collect negative-outcome scores if failures exist
                    fail_scores.extend(v_nxt[fail_mask].cpu().tolist())  # negative class for success-vs-failure AUC

                # 2. Cross-task negative discrimination: swap every prompt with a different task in the batch.
                neg_prompts, _, is_neg = apply_cross_task_negatives(  # returns mismatched prompts + mask of swappable items
                    sampled.prompts, sampled.tasks, torch.ones_like(v_cur), p_neg=1.0,
                )
                if is_neg.any():                                    # skip batches containing only a single unique task
                    v_neg = _score_states(model, sampled.K[is_neg], [p for p, flg in zip(neg_prompts, is_neg.tolist(), strict=True) if flg])  # mismatched values
                    matched_scores.extend(v_cur[is_neg].cpu().tolist())    # true (K, g) scores for swappable items
                    mismatched_scores.extend(v_neg.cpu().tolist())         # mismatched (K, g_other) scores

            # Summarize calibration and ranking metrics for this belief mode.
            results_by_mode[mode_name] = {                          # JSON-serializable metrics for closed_K or open_K_hat
                "progress_pair_acc": (order_correct / order_total) if order_total > 0 else None,  # monotonic progress accuracy
                "goal_match_auc": binary_roc_auc(matched_scores, mismatched_scores),              # matched vs mismatched goal AUC
                "success_vs_failure_auc": binary_roc_auc(succ_scores, fail_scores),               # success vs failure AUC (None if single-class)
                "n_pairs": order_total,                             # number of successful temporal pairs scored
            }
    finally:
        for ds in close_after:                                      # close any HDF5 datasets opened inside this suite
            if hasattr(ds, "close"):
                ds.close()

    log(f"[eval] value_diagnostics | closed={results_by_mode['closed_K']} | open={results_by_mode['open_K_hat']}")  # report both modes
    return results_by_mode
