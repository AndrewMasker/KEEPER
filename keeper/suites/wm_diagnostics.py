"""Stage-1 world-model offline diagnostics suite (docs/keeper_training.md §3 exit gates & §7).

Measures all three Stage-1 exit gates on a held-out validation split:

1. **Open-loop rollout curves (``h = 1 .. rollout_horizon``):** standardized
   visual token MSE and proprioception MSE vs. horizon compared against the
   copy-last-frame baseline.
2. **Correction & representation health:** ``delta_K_norm`` on step 0 vs.
   steps ``1..T-1``, paired dynamics distance ``d_dyn``, **RankMe** effective
   rank of ``K``, and perception readout ``R`` attention entropy.
3. **Optional untouched VLM zero-shot VQA decode probe:** when
   ``suite.vqa_prompt`` is set and an encoder with ``load_lm_head=True`` is
   available, feeds ``unnorm(D_vis(K_hat_h))`` into ``generate_from_tokens``.
"""

from __future__ import annotations

import math
from typing import Any

from omegaconf import DictConfig, OmegaConf
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from keeper.data.datasets import build_datasets
from keeper.data.stats import DatasetStats
from keeper.models.world_model import WorldModel
from keeper.progress import log
from keeper.train import to_device


def rankme(embeddings: torch.Tensor, eps: float = 1e-7) -> float:
    """RankMe effective rank of 2D feature matrix ``(N, D)``: ``exp(-sum p_i log p_i)``."""
    x = embeddings.detach().float()
    if x.ndim != 2 or x.shape[0] < 2:
        return 0.0
    s = torch.linalg.svdvals(x)                                   # singular values >= 0
    s_sum = s.sum()
    if s_sum <= eps:
        return 0.0
    p = s / s_sum + eps
    entropy = -(p * p.log()).sum()
    return float(torch.exp(entropy).item())


def attention_entropy(attn: torch.Tensor, eps: float = 1e-9) -> float:
    """Mean normalized Shannon entropy ``H(attn) / log(n_kv)`` in ``[0, 1]``."""
    p = attn.detach().float().clamp(min=eps)
    n_kv = p.shape[-1]
    if n_kv <= 1:
        return 0.0
    h = -(p * p.log()).sum(dim=-1).mean()
    return float((h / math.log(n_kv)).item())


@torch.no_grad()
def run(
    cfg: DictConfig,
    model: WorldModel,
    device: torch.device,
    *,
    dataset: Any | None = None,
    stats: DatasetStats | None = None,
    vqa_encoder: Any | None = None,
) -> dict[str, Any]:
    """Run Stage-1 world-model diagnostics and return a JSON-serializable summary dict."""
    s = cfg.suite
    horizon = int(s.rollout_horizon)
    num_frames = horizon + 2                                      # frame 0 + at least 1 closed step + H open steps

    if dataset is None:
        data_cfg = OmegaConf.to_container(cfg.data, resolve=True)
        train_ds, val_datasets = build_datasets(data_cfg, num_frames=num_frames, stats=stats)
        if s.split is not None:
            if s.split not in val_datasets:
                raise KeyError(f"val split {s.split!r} not found; available: {sorted(val_datasets)}")
            dataset = val_datasets[s.split]
        elif val_datasets:
            first_key = next(iter(val_datasets))
            dataset = val_datasets[first_key]
        else:
            dataset = train_ds
        close_after = [train_ds, *val_datasets.values()]
    else:
        close_after = []

    loader = DataLoader(dataset, batch_size=int(s.batch_size), shuffle=False)
    model.eval()

    viz_mse_by_h = [0.0] * horizon
    prop_mse_by_h = [0.0] * horizon
    copy_viz_by_h = [0.0] * horizon
    copy_prop_by_h = [0.0] * horizon
    d_dyn_sum = 0.0
    delta_step1_sum = 0.0
    delta_later_sum = 0.0
    attn_ent_sum = 0.0
    n_batches = 0
    k_samples: list[torch.Tensor] = []
    vqa_replies: list[str] = []

    try:
        for batch in loader:
            if n_batches >= int(s.max_batches):
                break
            batch = to_device(batch, device)
            obs = model.encode_obs(batch["obs"])
            action = model._flatten_action(batch["action"])       # (B, T, model_action_dim)
            T = action.shape[1]
            eff_h = min(horizon, T - 2)
            if eff_h < 1:
                continue

            # Closed-loop filter across the window, recording delta_K and readout attention entropy.
            K = model._init_K(model.extract_obs(obs, 0))
            Ks = [K]
            step_deltas: list[float] = []
            step_dyn: list[float] = []
            step_ent: list[float] = []
            for t in range(T - 1):
                K_hat = model.predictor(K, action[:, t], slot_emb=model.slot_emb)
                K, delta_K, z = model.corrector(
                    K_hat, model.extract_obs(obs, t + 1), slot_emb=model.slot_emb, return_attn=True,
                )
                Ks.append(K)
                step_deltas.append(float(delta_K.float().norm(dim=-1).mean().item()))
                step_dyn.append(float(model.token_dist(K_hat, K).mean().item()))
                if z["attn"] is not None:
                    step_ent.append(attention_entropy(z["attn"]))

            d_dyn_sum += sum(step_dyn) / len(step_dyn)
            delta_step1_sum += step_deltas[0]
            delta_later_sum += sum(step_deltas[1:]) / max(len(step_deltas) - 1, 1)
            attn_ent_sum += sum(step_ent) / max(len(step_ent), 1)
            k_samples.append(torch.stack(Ks, dim=1).reshape(-1, model.cfg.d_K).cpu())

            # Open-loop rollout from K_1 for eff_h steps and compare against copy-last-frame baseline.
            K_open = model.open_loop_rollout(Ks[1], action[:, 1 : 1 + eff_h])  # (B, eff_h, n_K, d_K)
            pred_vis = model.decode_visual(K_open)                             # (B, eff_h, n_cam, P, D) standardized
            pred_prop = model.read_proprio(K_open)                             # (B, eff_h, d_prop)
            base_vis_std = model.normalize_visual(obs["visual"][:, 1])         # copy-last-frame anchor at t=1
            base_prop = obs["proprio"][:, 1].float()

            for h in range(eff_h):
                tgt_vis_std = model.normalize_visual(obs["visual"][:, 2 + h])
                tgt_prop = obs["proprio"][:, 2 + h].float()
                viz_mse_by_h[h] += float(F.mse_loss(pred_vis[:, h].float(), tgt_vis_std).item())
                prop_mse_by_h[h] += float(F.mse_loss(pred_prop[:, h].float(), tgt_prop).item())
                copy_viz_by_h[h] += float(F.mse_loss(base_vis_std, tgt_vis_std).item())
                copy_prop_by_h[h] += float(F.mse_loss(base_prop, tgt_prop).item())

            # Optional untouched VLM zero-shot VQA decode probe on the first batch's terminal imagined state.
            enc_vqa = vqa_encoder or model.encoder
            if s.vqa_prompt and n_batches == 0 and enc_vqa is not None and getattr(enc_vqa, "lm_model", None) is not None:
                o_raw = model.decode_visual_raw(K_open[:1, eff_h - 1])
                vqa_replies = enc_vqa.generate_from_tokens(
                    o_raw, str(s.vqa_prompt), max_new_tokens=int(s.vqa_max_new_tokens),
                )

            n_batches += 1
    finally:
        for ds in close_after:
            if hasattr(ds, "close"):
                ds.close()

    denom = max(n_batches, 1)
    k_mat = torch.cat(k_samples, dim=0)[:4096] if k_samples else torch.zeros((2, model.cfg.d_K))
    res = {
        "n_batches": n_batches,
        "open_loop_viz_mse": [v / denom for v in viz_mse_by_h],
        "open_loop_prop_mse": [v / denom for v in prop_mse_by_h],
        "copy_baseline_viz_mse": [v / denom for v in copy_viz_by_h],
        "copy_baseline_prop_mse": [v / denom for v in copy_prop_by_h],
        "d_dyn_mean": d_dyn_sum / denom,
        "delta_K_norm_step1": delta_step1_sum / denom,
        "delta_K_norm_later": delta_later_sum / denom,
        "readout_attn_entropy": attn_ent_sum / denom,
        "k_rankme": rankme(k_mat),
        "vqa_replies": vqa_replies,
    }
    log(
        f"[eval] wm_diagnostics | h1_viz={res['open_loop_viz_mse'][0]:.4f} "
        f"(copy={res['copy_baseline_viz_mse'][0]:.4f}) | "
        f"h{horizon}_viz={res['open_loop_viz_mse'][-1]:.4f} | "
        f"rankme={res['k_rankme']:.1f} | attn_ent={res['readout_attn_entropy']:.3f}"
    )
    return res
