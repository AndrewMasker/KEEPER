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
    # Compute the Shannon entropy of normalized singular values in fp32 to detect latent collapse.
    x = embeddings.detach().float()                               # (N, D) fp32 matrix for accurate SVD
    if x.ndim != 2 or x.shape[0] < 2:                             # need at least two rows to measure spectrum rank
        return 0.0
    s = torch.linalg.svdvals(x)                                   # (min(N, D),) non-negative singular values
    s_sum = s.sum()                                               # L1 norm of spectrum for probability normalization
    if s_sum <= eps:                                              # all-zero matrix has zero effective rank
        return 0.0
    p = s / s_sum + eps                                           # normalized singular-value distribution (+eps avoids log(0))
    entropy = -(p * p.log()).sum()                                # Shannon entropy H(p) in nats
    return float(torch.exp(entropy).item())                       # exp(H(p)) in [1, min(N, D)]: effective dimensionality


def attention_entropy(attn: torch.Tensor, eps: float = 1e-9) -> float:
    """Mean normalized Shannon entropy ``H(attn) / log(n_kv)`` in ``[0, 1]``."""
    # Compute mean normalized Shannon entropy across attention rows in fp32.
    p = attn.detach().float().clamp(min=eps)                      # (..., n_kv) attention probabilities clamped above 0
    n_kv = p.shape[-1]                                            # number of key/value tokens attended over
    if n_kv <= 1:                                                 # log(1) = 0; single-token attention has trivial 0 entropy
        return 0.0
    h = -(p * p.log()).sum(dim=-1).mean()                         # mean per-query Shannon entropy in nats
    return float((h / math.log(n_kv)).item())                     # divide by max entropy log(n_kv) -> [0, 1] (0=peaked, 1=uniform)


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
    # Resolve rollout horizon and open the target validation split (unless tests injected a dataset).
    s = cfg.suite                                                 # suite config namespace (rollout_horizon, split, max_batches, VQA)
    horizon = int(s.rollout_horizon)                              # number of open-loop rollout steps H to score
    num_frames = horizon + 2                                      # frame 0 + at least 1 closed step + H open steps

    if dataset is None:                                             # standard CLI path: build dataset splits from cfg.data
        data_cfg = OmegaConf.to_container(cfg.data, resolve=True)   # plain dict with Hydra interpolations resolved
        train_ds, val_datasets = build_datasets(data_cfg, num_frames=num_frames, stats=stats)  # build train + named val splits
        if s.split is not None:                                     # explicit validation split requested
            if s.split not in val_datasets:                         # fail loudly if split name is missing
                raise KeyError(f"val split {s.split!r} not found; available: {sorted(val_datasets)}")
            dataset = val_datasets[s.split]                         # select requested named val split
        elif val_datasets:                                          # default to the first held-out validation split
            first_key = next(iter(val_datasets))                    # deterministic insertion order from build_datasets
            dataset = val_datasets[first_key]                       # evaluate on primary val split
        else:
            dataset = train_ds                                      # fallback when data config defines no val split
        close_after = [train_ds, *val_datasets.values()]            # remember HDF5 handles opened here so finally closes them
    else:
        close_after = []                                            # caller owns injected dataset lifecycle

    loader = DataLoader(dataset, batch_size=int(s.batch_size), shuffle=False)  # deterministic sequential pass over windows
    model.eval()                                                    # disable dropout / training-only behavior

    # Initialize per-horizon rollout MSE accumulators and filter-health totals.
    viz_mse_by_h = [0.0] * horizon                                  # model standardized visual-token MSE at each open step h
    prop_mse_by_h = [0.0] * horizon                                 # model z-scored proprioception MSE at each open step h
    copy_viz_by_h = [0.0] * horizon                                 # copy-last-frame baseline visual MSE at each step h
    copy_prop_by_h = [0.0] * horizon                                # copy-last-frame baseline proprio MSE at each step h
    d_dyn_sum = 0.0                                                 # running sum of paired dynamics distance d(K_hat, K)
    delta_step1_sum = 0.0                                           # running sum of ||delta_K|| on first correction step (cold start)
    delta_later_sum = 0.0                                           # running sum of ||delta_K|| on steady-state steps 1..T-2
    attn_ent_sum = 0.0                                              # running sum of perception readout R attention entropy
    n_batches = 0                                                   # number of evaluated batches (denominator for averages)
    k_samples: list[torch.Tensor] = []                              # pooled K slot vectors on CPU for RankMe effective rank
    vqa_replies: list[str] = []                                     # optional zero-shot VQA strings decoded from imagined state

    try:
        for batch in loader:                                        # iterate over held-out trajectory windows
            if n_batches >= int(s.max_batches):                     # cap batch count for bounded eval runtime
                break
            batch = to_device(batch, device)                        # move nested obs/action tensors to target device
            obs = model.encode_obs(batch["obs"])                    # ensure visual tokens are in raw VLM scale + z-scored proprio
            action = model._flatten_action(batch["action"])         # (B, T, model_action_dim) flattened chunked actions
            T = action.shape[1]                                     # available chunk steps in this window
            eff_h = min(horizon, T - 2)                             # effective open horizon bounded by remaining ground-truth frames
            if eff_h < 1:                                           # skip windows too short for even 1 open-loop step
                continue

            # Closed-loop filter across the window, recording delta_K and readout attention entropy.
            K = model._init_K(model.extract_obs(obs, 0))            # (B, n_K, d_K) initial belief from frame t=0
            Ks = [K]                                                # store closed-loop belief trajectory [K_0, ..., K_{T-1}]
            step_deltas: list[float] = []                           # mean L2 correction norm ||delta_K|| per step
            step_dyn: list[float] = []                              # mean paired dynamics error d(K_hat, K) per step
            step_ent: list[float] = []                              # normalized readout attention entropy per step
            for t in range(T - 1):                                  # advance predict -> correct across all T-1 transitions
                K_hat = model.predictor(K, action[:, t], slot_emb=model.slot_emb)  # (B, n_K, d_K) predicted next belief
                K, delta_K, z = model.corrector(                    # fuse new observation O_{t+1} into predicted belief
                    K_hat, model.extract_obs(obs, t + 1), slot_emb=model.slot_emb, return_attn=True,
                )
                Ks.append(K)                                        # record corrected belief K_{t+1}
                step_deltas.append(float(delta_K.float().norm(dim=-1).mean().item()))  # fp32 mean slot correction magnitude
                step_dyn.append(float(model.token_dist(K_hat, K).mean().item()))       # fp32 paired token distance (predict vs correct)
                if z["attn"] is not None:                           # readout exposes attention weights when return_attn=True
                    step_ent.append(attention_entropy(z["attn"]))   # [0, 1] spatial focus of perception readout R

            d_dyn_sum += sum(step_dyn) / len(step_dyn)              # batch-mean paired dynamics error
            delta_step1_sum += step_deltas[0]                       # step-1 correction magnitude (should be larger than steady state)
            delta_later_sum += sum(step_deltas[1:]) / max(len(step_deltas) - 1, 1)  # mean steady-state correction magnitude
            attn_ent_sum += sum(step_ent) / max(len(step_ent), 1)   # batch-mean readout attention entropy
            k_samples.append(torch.stack(Ks, dim=1).reshape(-1, model.cfg.d_K).cpu())  # (B*T*n_K, d_K) on CPU for RankMe SVD

            # Open-loop rollout from K_1 for eff_h steps and compare against copy-last-frame baseline.
            K_open = model.open_loop_rollout(Ks[1], action[:, 1 : 1 + eff_h])  # (B, eff_h, n_K, d_K) pure imagination (no obs)
            pred_vis = model.decode_visual(K_open)                             # (B, eff_h, n_cam, P, D) standardized VLM tokens
            pred_prop = model.read_proprio(K_open)                             # (B, eff_h, d_prop) predicted z-scored proprio
            base_vis_std = model.normalize_visual(obs["visual"][:, 1])         # (B, n_cam, P, D) copy-last-frame anchor at t=1
            base_prop = obs["proprio"][:, 1].float()                           # (B, d_prop) fp32 copy-last-frame proprio anchor

            for h in range(eff_h):                                             # score each future horizon h -> frame index 2 + h
                tgt_vis_std = model.normalize_visual(obs["visual"][:, 2 + h])  # (B, n_cam, P, D) ground-truth standardized tokens
                tgt_prop = obs["proprio"][:, 2 + h].float()                    # (B, d_prop) ground-truth z-scored proprio in fp32
                viz_mse_by_h[h] += float(F.mse_loss(pred_vis[:, h].float(), tgt_vis_std).item())  # fp32 imagined visual MSE
                prop_mse_by_h[h] += float(F.mse_loss(pred_prop[:, h].float(), tgt_prop).item())   # fp32 imagined proprio MSE
                copy_viz_by_h[h] += float(F.mse_loss(base_vis_std, tgt_vis_std).item())           # fp32 static visual baseline MSE
                copy_prop_by_h[h] += float(F.mse_loss(base_prop, tgt_prop).item())                # fp32 static proprio baseline MSE

            # Optional untouched VLM zero-shot VQA decode probe on the first batch's terminal imagined state.
            enc_vqa = vqa_encoder or model.encoder                  # prefer injected VQA encoder (with LM head), else model's encoder
            if s.vqa_prompt and n_batches == 0 and enc_vqa is not None and getattr(enc_vqa, "lm_model", None) is not None:
                o_raw = model.decode_visual_raw(K_open[:1, eff_h - 1])  # (1, n_cam, P, D) un-standardized back to raw projector scale
                vqa_replies = enc_vqa.generate_from_tokens(         # query frozen VLM LM head directly on imagined visual tokens
                    o_raw, str(s.vqa_prompt), max_new_tokens=int(s.vqa_max_new_tokens),
                )

            n_batches += 1                                          # count completed diagnostic batch
    finally:
        for ds in close_after:                                      # close any HDF5 datasets opened inside this suite
            if hasattr(ds, "close"):
                ds.close()

    # Normalize accumulated sums into batch means, compute RankMe on pooled K slots, and log summary.
    denom = max(n_batches, 1)                                       # guard against empty split division by zero
    k_mat = torch.cat(k_samples, dim=0)[:4096] if k_samples else torch.zeros((2, model.cfg.d_K))  # cap SVD rows at 4096 for speed
    res = {                                                         # JSON-serializable Stage-1 exit-gate report
        "n_batches": n_batches,                                     # number of held-out batches evaluated
        "open_loop_viz_mse": [v / denom for v in viz_mse_by_h],     # model visual token MSE curve over h=1..H
        "open_loop_prop_mse": [v / denom for v in prop_mse_by_h],   # model proprioception MSE curve over h=1..H
        "copy_baseline_viz_mse": [v / denom for v in copy_viz_by_h],    # static copy baseline visual MSE curve
        "copy_baseline_prop_mse": [v / denom for v in copy_prop_by_h],  # static copy baseline proprio MSE curve
        "d_dyn_mean": d_dyn_sum / denom,                            # mean closed-loop predict-vs-correct distance
        "delta_K_norm_step1": delta_step1_sum / denom,              # initial correction step magnitude
        "delta_K_norm_later": delta_later_sum / denom,              # steady-state correction step magnitude
        "readout_attn_entropy": attn_ent_sum / denom,               # [0, 1] perception readout spatial focus
        "k_rankme": rankme(k_mat),                                  # effective rank of K slots (high = no collapse)
        "vqa_replies": vqa_replies,                                 # zero-shot VQA text outputs if probe ran
    }
    log(                                                            # print concise Stage-1 gate summary to console
        f"[eval] wm_diagnostics | h1_viz={res['open_loop_viz_mse'][0]:.4f} "
        f"(copy={res['copy_baseline_viz_mse'][0]:.4f}) | "
        f"h{horizon}_viz={res['open_loop_viz_mse'][-1]:.4f} | "
        f"rankme={res['k_rankme']:.1f} | attn_ent={res['readout_attn_entropy']:.3f}"
    )
    return res
