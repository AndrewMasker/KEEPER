"""Perceiver-style HL-Gauss Value Tower(s) reading both frozen VLM semantics and raw belief K.

See docs/keeper_architecture.md (§3.7) and docs/keeper_training.md (§4):

1. **Key/value memory pool:** Project frozen VLM hidden states ``H_vlm``
   (combining multi-layer taps via learned softmax weights when ``n_taps > 1``)
   to width ``d_V`` + ``mod_vlm``, project raw ``K`` to ``d_V`` + ``mod_K``,
   and concatenate into a single read-only pool ``[H_vlm_proj, K_proj]`` with
   validity mask ``[H_mask, ones(B, n_K)]``.
2. **Perceiver query stack:** ``n_q_V`` learned value queries ``q_val`` run
   through ``depth`` blocks where each block cross-attends into
   ``[H_vlm_proj, K_proj]``, self-attends across ``q_val``, and applies an MLP.
3. **Distributional HL-Gauss head:** Mean-pool ``q_val`` -> MLP -> ``n_bins``
   logits over ``[0, 1]`` (51 bins by default). Targets convert to smooth
   Gaussian histograms via CDF differences in float32, and expected values are
   ``sum_j softmax(z)_j * c_j``.
4. **Optional multi-tower ensemble (``n_ensemble > 1``):** ``M`` independently
   initialized towers share one ``H_vlm`` pass and score conservatively via
   ``mu_V - beta * sigma_V``.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

from omegaconf import OmegaConf
import torch
import torch.nn.functional as F
from torch import nn

from keeper.models.blocks import MultiHeadAttention, TransformerMLP

from .config import VLMValueConfig


def hl_gauss_targets(y: torch.Tensor, n_bins: int, sigma_ratio: float = 0.75) -> torch.Tensor:
    """Convert scalar targets ``y`` in ``[0, 1]`` (shape ``(...)``) into HL-Gauss histograms ``(..., n_bins)`` in float32."""
    # Compute Gaussian histogram targets over [0, 1] via exact CDF differences in float32.
    yf = y.float().clamp(0.0, 1.0)                                                    # (...) float32 targets clamped to bin support
    bin_width = 1.0 / n_bins                                                          # uniform width of each histogram bin
    sigma = sigma_ratio * bin_width                                                   # smoothing std scaled relative to bin width
    edges = torch.linspace(0.0, 1.0, n_bins + 1, device=yf.device, dtype=torch.float32)  # (n_bins + 1,) float32 bin boundaries
    # Gaussian CDF Phi((edge - y) / sigma) = 0.5 * (1 + erf((edge - y) / (sigma * sqrt(2)))).
    inv_denom = 1.0 / (sigma * math.sqrt(2.0))                                        # precomputed reciprocal for erf scaling
    cdf = 0.5 * (1.0 + torch.erf((edges - yf.unsqueeze(-1)) * inv_denom))             # (..., n_bins + 1) cumulative mass at every edge
    probs = (cdf[..., 1:] - cdf[..., :-1]).clamp(min=0.0)                             # (..., n_bins) per-bin mass; clamp guards -0 rounding
    return probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)                    # renormalize truncated tails to sum to 1


def hl_gauss_expected(logits: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
    """Compute float32 expected value ``sum_j softmax(logits)_j * c_j`` over the last axis."""
    probs = F.softmax(logits.float(), dim=-1)                                         # (..., n_bins) float32 bin probabilities
    return (probs * centers.to(device=probs.device, dtype=torch.float32)).sum(dim=-1)  # (...) float32 expected value in [0, 1]


class _PerceiverValueBlock(nn.Module):
    """One Perceiver readout block: cross-attend into ``[H_vlm, K]``, self-attend across ``q_val``, then MLP."""

    def __init__(self, d_V: int, n_heads: int, hidden_ratio: float, dropout: float, qk_norm: bool):
        """Build cross-attention, query self-attention, and MLP sublayers."""
        super().__init__()
        self.cross_attn = MultiHeadAttention(d_x_q=d_V, d_x_kv=d_V, dim=d_V, n_heads=n_heads, qk_norm=qk_norm)  # queries read from [H_vlm, K]
        self.self_attn = MultiHeadAttention(d_x_q=d_V, d_x_kv=d_V, dim=d_V, n_heads=n_heads, qk_norm=qk_norm)   # queries exchange info with each other
        self.mlp = TransformerMLP(dim=d_V, hidden_ratio=hidden_ratio, dropout=dropout)                          # per-query feed-forward refinement

    def forward(self, q: torch.Tensor, mem: torch.Tensor, mem_mask: torch.Tensor) -> torch.Tensor:
        """Update value queries ``q (B, n_q_V, d_V)`` from masked memory ``mem (B, L_mem, d_V)``."""
        # Pre-norm residual Perceiver update: cross-read memory -> self-mix queries -> MLP.
        cross_out, _ = self.cross_attn(q, mem, kv_mask=mem_mask)                      # (B, n_q_V, d_V) masked read from [H_vlm, K]
        q = q + cross_out                                                             # residual update into query stream
        self_out, _ = self.self_attn(q)                                               # (B, n_q_V, d_V) all-to-all self-attention over queries
        q = q + self_out                                                              # residual update
        return q + self.mlp(q)                                                        # (B, n_q_V, d_V) residual FFN output


class _ValueTower(nn.Module):
    """One Perceiver Value Tower mapping ``(K, H_vlm, H_mask) -> logits (B, n_bins)``."""

    def __init__(self, cfg: VLMValueConfig):
        """Build input projections, learned modality offsets, query stack, and HL-Gauss head."""
        super().__init__()
        self.cfg = cfg                                                                # store tower hyperparameters
        # Input projections, optional multi-layer tap mixer, and learned modality/query tokens.
        self.tap_logits = nn.Parameter(torch.zeros(cfg.n_taps)) if cfg.n_taps > 1 else None  # learned softmax weights over tapped VLM layers
        self.vlm_proj = nn.Linear(cfg.text_dim, cfg.d_V, bias=False)                  # (B, L_seq, text_dim) -> (B, L_seq, d_V)
        self.k_proj = nn.Linear(cfg.d_K, cfg.d_V, bias=False)                         # (B, n_K, d_K) -> (B, n_K, d_V)
        self.mod_vlm = nn.Parameter(torch.randn(1, 1, cfg.d_V) * 0.02)                # modality tag distinguishing VLM tokens in memory
        self.mod_K = nn.Parameter(torch.randn(1, 1, cfg.d_V) * 0.02)                  # modality tag distinguishing belief slots K in memory
        self.q_val = nn.Parameter(torch.randn(1, cfg.n_q_V, cfg.d_V) * 0.02)          # learned Perceiver readout queries

        # Perceiver readout stack followed by mean-pooling and an HL-Gauss logit head.
        self.blocks = nn.ModuleList([                                                 # depth stacked cross/self-attention blocks
            _PerceiverValueBlock(
                d_V=cfg.d_V,
                n_heads=cfg.n_heads,
                hidden_ratio=cfg.hidden_ratio,
                dropout=cfg.dropout,
                qk_norm=cfg.qk_norm,
            )
            for _ in range(cfg.depth)
        ])
        self.final_norm = nn.LayerNorm(cfg.d_V)                                       # stabilize query features before mean pooling
        self.head = nn.Sequential(                                                    # maps pooled query summary -> HL-Gauss bin logits
            nn.Linear(cfg.d_V, cfg.d_V),                                              # (B, d_V) -> (B, d_V) hidden projection
            nn.GELU(),                                                                # smooth nonlinearity
            nn.Linear(cfg.d_V, cfg.n_bins),                                           # (B, d_V) -> (B, n_bins) raw bin logits
        )

    def forward(self, K: torch.Tensor, H_vlm: torch.Tensor, H_mask: torch.Tensor) -> torch.Tensor:
        """``(K (B, n_K, d_K), H_vlm (B, n_taps, L_seq, text_dim), H_mask (B, L_seq)) -> logits (B, n_bins)``."""
        # Validate H_vlm shape and collapse tapped VLM layers into one sequence.
        if H_vlm.ndim != 4:                                                           # guard against missing tap axis
            raise ValueError(f"expected 4D H_vlm (B, n_taps, L_seq, text_dim), got {tuple(H_vlm.shape)}")
        if H_vlm.shape[1] != self.cfg.n_taps:                                         # catch encoder/value tap-count mismatch early
            raise ValueError(f"expected n_taps={self.cfg.n_taps} in H_vlm, got {H_vlm.shape[1]}")
        B, n_K, _ = K.shape                                                           # batch size and number of knowledge slots

        if self.tap_logits is None:                                                   # single-tap fast path: drop singleton tap axis
            h_seq = H_vlm[:, 0]                                                       # (B, L_seq, text_dim)
        else:
            w = F.softmax(self.tap_logits, dim=0).view(1, -1, 1, 1)                   # (1, n_taps, 1, 1) normalized layer mixing weights
            h_seq = (H_vlm * w).sum(dim=1)                                            # (B, L_seq, text_dim) weighted sum across VLM taps

        # Project VLM semantics and raw belief K into one tagged read-only memory pool.
        h_mem = self.vlm_proj(h_seq) + self.mod_vlm                                   # (B, L_seq, d_V) semantic memory tokens
        k_mem = self.k_proj(K) + self.mod_K                                           # (B, n_K, d_V) fine-grained belief tokens
        mem = torch.cat([h_mem, k_mem], dim=1)                                        # (B, L_seq + n_K, d_V) joint key/value memory
        k_mask = torch.ones((B, n_K), dtype=torch.bool, device=H_mask.device)         # (B, n_K) every belief slot is valid
        mem_mask = torch.cat([H_mask.to(dtype=torch.bool), k_mask], dim=1)            # (B, L_seq + n_K) True at valid memory positions

        # Broadcast learned value queries, attend into memory, and project to bin logits.
        q = self.q_val.expand(B, -1, -1)                                              # (B, n_q_V, d_V) zero-copy broadcast across batch
        for block in self.blocks:                                                     # iteratively distill memory into value queries
            q = block(q, mem, mem_mask)                                               # (B, n_q_V, d_V)
        pooled = self.final_norm(q).mean(dim=1)                                       # (B, d_V) mean-pool normalized queries
        return self.head(pooled)                                                      # (B, n_bins) unnormalized HL-Gauss bin logits


class VLMValueHead(nn.Module):
    """Perceiver HL-Gauss Value Head (single tower or conservative multi-tower ensemble)."""

    def __init__(self, cfg: VLMValueConfig | None = None):
        """Build ``cfg.n_ensemble`` independent Value Towers and register HL-Gauss bin centers."""
        super().__init__()
        self.cfg = cfg = VLMValueConfig() if cfg is None else cfg                     # fall back to default config dataclass when omitted
        self.towers = nn.ModuleList([_ValueTower(cfg) for _ in range(cfg.n_ensemble)])  # M independently initialized value towers
        # Bin centers at midpoints of n_bins uniform intervals spanning [0, 1].
        edges = torch.linspace(0.0, 1.0, cfg.n_bins + 1, dtype=torch.float32)         # (n_bins + 1,) float32 bin boundaries
        self.register_buffer("bin_centers", 0.5 * (edges[:-1] + edges[1:]))           # (n_bins,) float32 midpoints moved with module

    @classmethod
    def from_config(cls, cfg: VLMValueConfig | Mapping[str, Any]) -> "VLMValueHead":
        """Build ``VLMValueHead`` from a ``VLMValueConfig`` or mapping, failing loudly on unknown keys."""
        if isinstance(cfg, VLMValueConfig):                                           # already a validated dataclass; construct directly
            return cls(cfg)
        resolved = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(VLMValueConfig), dict(cfg)))  # strict schema merge rejects unknown keys
        return cls(resolved)

    def forward(self, K: torch.Tensor, H_vlm: torch.Tensor, H_mask: torch.Tensor) -> torch.Tensor:
        """Return logits ``(B, n_bins)`` when ``n_ensemble == 1`` else ``(B, M, n_bins)``."""
        if self.cfg.n_ensemble == 1:                                                  # single-tower fast path omits ensemble axis
            return self.towers[0](K, H_vlm, H_mask)                                   # (B, n_bins)
        return torch.stack([t(K, H_vlm, H_mask) for t in self.towers], dim=1)         # (B, M, n_bins) stack M independent towers

    def predict_distribution(
        self,
        K: torch.Tensor,
        H_vlm: torch.Tensor,
        H_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return float32 ``(mean (B,), std (B,))`` across ensemble towers (``std = 0`` when ``n_ensemble == 1``)."""
        logits = self.forward(K, H_vlm, H_mask)                                       # (B, n_bins) or (B, M, n_bins)
        vals = hl_gauss_expected(logits, self.bin_centers)                            # (B,) or (B, M) float32 expected values in [0, 1]
        if self.cfg.n_ensemble == 1:                                                  # single tower reports zero epistemic std
            return vals, torch.zeros_like(vals)
        mean = vals.mean(dim=1)                                                       # (B,) ensemble mean mu_V
        std = vals.std(dim=1, unbiased=False)                                         # (B,) population std sigma_V across M towers
        return mean, std

    def score(self, K: torch.Tensor, H_vlm: torch.Tensor, H_mask: torch.Tensor) -> torch.Tensor:
        """Return float32 scalar score ``(B,)``: ``mu_V`` for single tower, ``mu_V - beta * sigma_V`` for ensemble."""
        mean, std = self.predict_distribution(K, H_vlm, H_mask)                       # (B,), (B,) float32 ensemble mean and spread
        if self.cfg.n_ensemble == 1:                                                  # single tower: return expected value directly
            return mean
        return mean - self.cfg.ensemble_beta * std                                    # (B,) conservative LCB penalizing OOD disagreement

    def loss(
        self,
        K: torch.Tensor,
        H_vlm: torch.Tensor,
        H_mask: torch.Tensor,
        target: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Distributional HL-Gauss cross-entropy loss in float32 against scalar targets ``(B,)`` in ``[0, 1]``."""
        # Convert scalar targets into float32 HL-Gauss target histograms and compute tower logits.
        target_f = target.float().clamp(0.0, 1.0)                                     # (B,) float32 targets clamped to [0, 1]
        target_hist = hl_gauss_targets(target_f, self.cfg.n_bins, self.cfg.hl_sigma_ratio)  # (B, n_bins) float32 smooth bin targets
        logits = self.forward(K, H_vlm, H_mask).float()                               # (B, n_bins) or (B, M, n_bins) cast to float32 for CE

        # Single-tower HL-Gauss cross-entropy and diagnostic point-estimate MAE.
        if self.cfg.n_ensemble == 1:                                                  # single-tower training branch
            log_probs = F.log_softmax(logits, dim=-1)                                 # (B, n_bins) log probabilities over bins
            ce = -(target_hist * log_probs).sum(dim=-1).mean()                        # scalar soft cross-entropy loss
            pred = hl_gauss_expected(logits.detach(), self.bin_centers)               # (B,) detached point estimates for logging
            parts = {                                                                 # scalar training diagnostics
                "L_value": ce,                                                        # distributional cross-entropy loss
                "v_pred_mean": pred.mean(),                                           # mean predicted value across batch
                "v_target_mean": target_f.mean(),                                     # mean scalar target across batch
                "v_mae": (pred - target_f).abs().mean(),                              # point-estimate mean absolute error
            }
            return ce, parts

        # Multi-tower ensemble: each tower gets its own optional minibatch bootstrap mask during training.
        log_probs = F.log_softmax(logits, dim=-1)                                     # (B, M, n_bins) per-tower log probabilities
        ce_per = -(target_hist.unsqueeze(1) * log_probs).sum(dim=-1)                  # (B, M) soft CE per sample and tower
        if self.training and self.cfg.bootstrap_prob < 1.0:                           # bootstrap mask diversifies ensemble members
            mask = (torch.rand_like(ce_per) < self.cfg.bootstrap_prob).float()        # (B, M) independent Bernoulli mask per tower
            # Guard against an all-zero mask on tiny batches.
            mask = torch.where(mask.sum(dim=0, keepdim=True) > 0, mask, torch.ones_like(mask))  # ensure every tower sees >= 1 sample
            ce = ((ce_per * mask).sum(dim=0) / mask.sum(dim=0).clamp(min=1.0)).mean()  # per-tower masked mean, then averaged over M
        else:
            ce = ce_per.mean()                                                        # unweighted mean across batch and M towers

        # Compute detached ensemble mean, MAE, and inter-tower epistemic spread for monitoring.
        vals = hl_gauss_expected(logits.detach(), self.bin_centers)                   # (B, M) detached per-tower expected values
        pred_mean = vals.mean(dim=1)                                                  # (B,) ensemble mean prediction
        pred_std = vals.std(dim=1, unbiased=False)                                    # (B,) epistemic disagreement across towers
        parts = {                                                                     # scalar training diagnostics
            "L_value": ce,                                                            # ensemble distributional cross-entropy loss
            "v_pred_mean": pred_mean.mean(),                                          # mean ensemble prediction across batch
            "v_target_mean": target_f.mean(),                                         # mean scalar target across batch
            "v_mae": (pred_mean - target_f).abs().mean(),                             # ensemble-mean absolute error
            "v_ensemble_std": pred_std.mean(),                                        # mean epistemic std across towers
        }
        return ce, parts
