"""Shared transformer and positional building blocks for KEEPER (see docs/keeper_architecture.md).

Pre-norm attention, MLP and transformer stacks shared across every trainable
transformer in KEEPER (P, R, C, D_prop, D_vis, pi, and V's Value Tower):

- ``MultiHeadAttention``: one layer that runs either self-attention (``x_kv``
  omitted) or cross-attention (``x_kv`` given), using PyTorch's fused SDPA by
  default and falling back to an explicit softmax when the caller asks for the
  attention weights (e.g. for entropy diagnostics in perception readout R).
- ``TransformerMLP``: pre-norm two-layer GELU feed-forward network.
- ``TransformerBlock`` / ``Transformer``: stacked pre-norm attention + MLP
  blocks with a final LayerNorm. Passing ``x_kv`` makes every block
  cross-attend from ``x_q`` to ``x_kv`` with no self-attention among the
  queries; omitting ``x_kv`` gives a standard self-attention transformer.
- ``mark_cudagraph_step``: CUDA Graph step-boundary marker for repeatedly
  invoked compiled transformer stacks.
- ``make_2d_sincos``: fixed 2D sine-cosine coordinates for a row-major patch
  grid, used by ``PatchPositionEmbedding`` in embeddings.py.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class MultiHeadAttention(nn.Module):
    """Pre-norm multi-head self- or cross-attention, with optional weight readout.

    Queries have width ``d_x_q``, keys and values have width ``d_x_kv``, the
    inner attention runs at width ``dim`` across ``n_heads`` heads, and the
    output is projected back to ``d_x_q``. Both inputs get their own LayerNorm
    before projection; ``to_q`` and ``to_kv`` have no bias, and ``to_out`` has
    a bias.

    Args:
        d_x_q: query token width (also the output width).
        d_x_kv: key/value token width.
        dim: inner attention width; must be divisible by ``n_heads``.
        n_heads: number of attention heads.
        qk_norm: apply per-head ``RMSNorm`` to Q and K before dot products to
            keep attention logits bounded during long recurrent BPTT (default True).

    Shapes:
        x_q:  (B, n_q, d_x_q)
        x_kv: (B, n_kv, d_x_kv), or None for self-attention (uses x_q)
        out:  ((B, n_q, d_x_q), (B, n_heads, n_q, n_kv) | None)
    """

    def __init__(self, d_x_q: int, d_x_kv: int, dim: int, n_heads: int, qk_norm: bool = True):
        """Build the pre-norms, Q/KV/output projections, and optional QK-Norm (see the class docstring)."""
        super().__init__()
        if dim % n_heads != 0:                                          # heads must partition dim evenly
            raise ValueError(f"dim of {dim} must be divisible by the number of heads of {n_heads}")
        self.n_heads = n_heads                                          # number of parallel attention heads
        self.d_head = dim // n_heads                                    # per-head feature width

        # Separate query and key/value pre-norms support cross-attention across mismatched widths.
        self.norm_x_q = nn.LayerNorm(d_x_q)                             # pre-norm on the query side
        self.norm_x_kv = nn.LayerNorm(d_x_kv)                           # pre-norm on the key/value side
        self.to_q = nn.Linear(d_x_q, dim, bias=False)                   # (B, n_q, d_x_q) -> (B, n_q, dim)
        self.to_kv = nn.Linear(d_x_kv, dim * 2, bias=False)             # (B, n_kv, d_x_kv) -> (B, n_kv, 2 * dim)
        # Explicit eps=1e-6 keeps bf16 from falling back to PyTorch's large dtype-dependent default.
        self.q_norm = nn.RMSNorm(self.d_head, eps=1e-6) if qk_norm else None  # per-head RMSNorm on Q
        self.k_norm = nn.RMSNorm(self.d_head, eps=1e-6) if qk_norm else None  # per-head RMSNorm on K
        self.to_out = nn.Linear(dim, d_x_q)                             # (B, n_q, dim) -> (B, n_q, d_x_q)

    def forward(self, x_q: torch.Tensor, x_kv: torch.Tensor | None = None,
                return_attn: bool = False,
                kv_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """(x_q, x_kv) -> (attended tokens, softmax weights or None).

        When ``return_attn`` is False, uses ``F.scaled_dot_product_attention``
        (Flash / memory-efficient kernels on GPU). When True, computes the
        attention matrix explicitly so callers can inspect entropy.

        Args:
            x_q: query tokens ``(B, n_q, d_x_q)``.
            x_kv: optional key/value tokens ``(B, n_kv, d_x_kv)`` (defaults to ``x_q``).
            return_attn: if True, compute explicit softmax weights ``(B, n_heads, n_q, n_kv)``.
            kv_mask: optional boolean validity mask ``(B, n_kv)`` where ``True``
                means attend and ``False`` masks out padding positions.
        """
        # Resolve self- vs. cross-attention inputs, unpack token counts, and validate any key/value mask.
        if x_kv is None:                                                # self-attention: keys and values come from x_q
            x_kv = x_q
        B, n_q, _ = x_q.shape                                           # batch size and number of query tokens
        n_kv = x_kv.shape[1]                                            # number of key/value tokens
        if kv_mask is not None:                                         # validate key/value padding mask eagerly
            if kv_mask.shape != (B, n_kv) or kv_mask.dtype != torch.bool:  # catch shape/dtype mistakes before broadcasting
                raise ValueError(f"kv_mask must be bool of shape {(B, n_kv)}, got {kv_mask.dtype} {tuple(kv_mask.shape)}")

        # Project normalized inputs and move the head axis before sequence length for SDPA.
        q = self.to_q(self.norm_x_q(x_q)).reshape(B, n_q, self.n_heads, self.d_head).transpose(1, 2)  # (B, n_heads, n_q, d_head)

        # Split the fused KV projection into K and V, each shaped (B, n_heads, n_kv, d_head).
        k, v = self.to_kv(self.norm_x_kv(x_kv)).chunk(2, dim=-1)        # two (B, n_kv, dim) tensors
        k = k.reshape(B, n_kv, self.n_heads, self.d_head).transpose(1, 2)  # (B, n_heads, n_kv, d_head)
        v = v.reshape(B, n_kv, self.n_heads, self.d_head).transpose(1, 2)  # (B, n_heads, n_kv, d_head)

        if self.q_norm is not None:                                     # QK-Norm: bound attention logits across long BPTT
            q = self.q_norm(q)                                          # normalize each query head vector along d_head
            k = self.k_norm(k)                                          # normalize each key head vector along d_head

        # Run explicit softmax when weights are requested (e.g. entropy diagnostics), else use fused SDPA.
        if return_attn:                                                 # explicit attention path for weight/entropy readout
            logits = q @ k.transpose(-2, -1) * (self.d_head ** -0.5)    # (B, n_heads, n_q, n_kv) scaled dot-product logits
            if kv_mask is not None:                                     # zero out padded KV positions before softmax
                logits = logits.masked_fill(~kv_mask[:, None, None, :], float("-inf"))  # broadcast mask across heads and queries
            attn = logits.softmax(dim=-1)                               # (B, n_heads, n_q, n_kv) probability weights over KV
            out = attn @ v                                              # (B, n_heads, n_q, d_head) weighted sum of values
        else:                                                           # fast path: Flash / memory-efficient SDPA kernel
            attn = None                                                 # weights not materialized in fused SDPA
            sdpa_mask = None if kv_mask is None else kv_mask[:, None, None, :]  # (B, 1, 1, n_kv); SDPA True=attend, False=mask
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=sdpa_mask)  # (B, n_heads, n_q, d_head)

        out = out.transpose(1, 2).reshape(B, n_q, -1)                   # merge heads back: (B, n_q, dim)
        return self.to_out(out), attn                                   # project to query token width: (B, n_q, d_x_q)


class TransformerMLP(nn.Module):
    """Pre-norm two-layer GELU MLP: ``dim -> round(dim * hidden_ratio) -> dim``.

    Args:
        dim: input and output token width.
        hidden_ratio: expansion factor for the inner layer (default 4.0).
        dropout: dropout rate applied after the activation and after the output
            projection.

    Shapes:
        (B, n, dim) -> (B, n, dim)
    """

    def __init__(self, dim: int, hidden_ratio: float = 4.0, dropout: float = 0.0):
        """Build the LayerNorm, linear layers and dropout (see the class docstring for the arguments)."""
        super().__init__()
        self.d_hidden = int(round(dim * hidden_ratio))                  # inner MLP expansion width
        self.norm = nn.LayerNorm(dim)                                   # pre-norm before the expansion
        self.expand = nn.Linear(dim, self.d_hidden)                     # (B, n, dim) -> (B, n, d_hidden)
        self.contract = nn.Linear(self.d_hidden, dim)                   # (B, n, d_hidden) -> (B, n, dim)
        self.dropout = nn.Dropout(dropout)                              # shared dropout after GELU and after contraction

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, n, dim) -> (B, n, dim) MLP update (caller adds the residual)."""
        x = F.gelu(self.expand(self.norm(x)))                           # pre-norm -> expand -> GELU: (B, n, d_hidden)
        x = self.dropout(x)                                             # regularize hidden activations
        return self.dropout(self.contract(x))                           # contract back to (B, n, dim) + output dropout


class TransformerBlock(nn.Module):
    """One pre-norm transformer block: attention residual followed by MLP residual.

    When ``x_kv`` is omitted at forward time, runs self-attention over ``x_q``.
    When ``x_kv`` is passed, runs cross-attention from ``x_q`` to ``x_kv`` with
    no self-attention among the queries.

    Args:
        dim: query token width (also the inner attention and output width).
        n_heads: number of attention heads; must divide ``dim``.
        d_x_kv: key/value token width; defaults to ``dim``.
        hidden_ratio: MLP expansion factor.
        dropout: MLP dropout rate.
        qk_norm: apply per-head QK-Norm inside ``MultiHeadAttention``.

    Shapes:
        x_q:  (B, n_q, dim)
        x_kv: (B, n_kv, d_x_kv), or None for self-attention
        out:  (B, n_q, dim)
    """

    def __init__(self, dim: int, n_heads: int, d_x_kv: int | None = None,
                 hidden_ratio: float = 4.0, dropout: float = 0.0, qk_norm: bool = True):
        """Build the attention and MLP sublayers (see the class docstring for the arguments)."""
        super().__init__()
        if d_x_kv is None:                                              # self-attention or matched-width cross-attention
            d_x_kv = dim                                                # key/value width defaults to query width
        self.attention = MultiHeadAttention(d_x_q=dim, d_x_kv=d_x_kv, dim=dim, n_heads=n_heads, qk_norm=qk_norm)  # pre-norm MHA
        self.mlp = TransformerMLP(dim=dim, hidden_ratio=hidden_ratio, dropout=dropout)  # pre-norm GELU FFN

    def forward(self, x_q: torch.Tensor, x_kv: torch.Tensor | None = None,
                kv_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Apply attention residual then MLP residual to ``x_q``, returning (B, n_q, dim)."""
        if x_kv is None:                                                # self-attention when no external context is passed
            x_kv = x_q
        attention_out, _ = self.attention(x_q, x_kv, kv_mask=kv_mask)   # (B, n_q, dim); discard unused attention weights
        x_q = x_q + attention_out                                       # attention residual connection
        return x_q + self.mlp(x_q)                                      # MLP residual connection: (B, n_q, dim)


class Transformer(nn.Module):
    """Stack of ``depth`` pre-norm ``TransformerBlock`` layers followed by a final LayerNorm.

    Args:
        dim: query token width (and output width).
        depth: number of ``TransformerBlock`` layers.
        n_heads: attention heads per block; must divide ``dim``.
        d_x_kv: key/value token width; defaults to ``dim``.
        hidden_ratio: MLP expansion factor per block.
        dropout: MLP dropout rate per block.
        qk_norm: apply per-head QK-Norm inside each block's attention.

    Shapes:
        x_q:  (B, n_q, dim)
        x_kv: (B, n_kv, d_x_kv), or None for self-attention
        out:  (B, n_q, dim)
    """

    def __init__(self, dim: int, depth: int, n_heads: int, d_x_kv: int | None = None,
                 hidden_ratio: float = 4.0, dropout: float = 0.0, qk_norm: bool = True):
        """Build ``depth`` blocks and the trailing LayerNorm (see the class docstring for the arguments)."""
        super().__init__()
        if depth < 1:                                                   # a 0-layer stack cannot mix tokens
            raise ValueError(f"depth must be >= 1; got {depth}")
        if d_x_kv is None:                                              # self-attention or matched-width cross-attention
            d_x_kv = dim                                                # match key/value width to query width
        self.blocks = nn.ModuleList([                                   # sequential stack of pre-norm attention + MLP blocks
            TransformerBlock(dim=dim, n_heads=n_heads, d_x_kv=d_x_kv, hidden_ratio=hidden_ratio,
                             dropout=dropout, qk_norm=qk_norm)
            for _ in range(depth)
        ])
        self.final_norm = nn.LayerNorm(dim)                             # pre-norm stacks end with one final LayerNorm

    def forward(self, x_q: torch.Tensor, x_kv: torch.Tensor | None = None,
                kv_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Pass ``x_q`` through every block (attending to ``x_kv`` if given) and ``final_norm``."""
        for block in self.blocks:                                       # apply each block sequentially
            x_q = block(x_q, x_kv, kv_mask=kv_mask)                     # (B, n_q, dim)
        return self.final_norm(x_q)                                     # (B, n_q, dim) normalized stack output


def mark_cudagraph_step(module: nn.Module) -> None:
    """Mark a CUDA Graph step boundary before calling an in-place compiled ``nn.Module``.

    KEEPER calls compiled ``Transformer`` stacks repeatedly inside one training
    window and across imagined planning rollouts. Marking each invocation keeps
    ``perf.compile_mode="reduce-overhead"`` and ``"max-autotune"`` from
    overwriting live output buffers across calls.
    """
    # Only signal a fresh CUDA Graph step when module was compiled in-place and this PyTorch version exposes the API.
    if getattr(module, "_compiled_call_impl", None) is not None and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
        torch.compiler.cudagraph_mark_step_begin()                      # prevent CUDA Graph output buffer aliasing across calls


def make_2d_sincos(h: int, w: int, dim: int) -> torch.Tensor:
    """Fixed 2D sine-cosine position codes for an ``h x w`` grid in row-major order: (h * w, dim).

    Coordinates run linearly from -1 to +1 along each axis. Frequencies span
    ``pi / 2`` to ``4 * pi`` logarithmically across ``dim // 4`` bands per
    axis: ``pi / 2`` makes ``sin`` strictly monotonic across [-1, 1] so
    opposite borders never collide (even for small ``dim`` like 4, 8 or 16).

    Args:
        h: grid height (rows).
        w: grid width (columns).
        dim: output width; must be divisible by 4 (sin + cos for both x and y).

    Returns:
        (h * w, dim) float tensor, row 0 left to right, then row 1, etc.
    """
    # Validate output width and construct normalized [-1, 1] 2D grid coordinates in row-major order.
    if dim <= 0 or dim % 4 != 0:                                        # 4 channels per frequency: sin(x), cos(x), sin(y), cos(y)
        raise ValueError(f"dim must be positive and divisible by 4; got {dim}")
    x = torch.linspace(-1.0, 1.0, w)                                    # (w,) column coordinates spanning left=-1 to right=+1
    y = torch.linspace(-1.0, 1.0, h)                                    # (h,) row coordinates spanning top=-1 to bottom=+1
    gy, gx = torch.meshgrid(y, x, indexing="ij")                        # each (h, w): gy varies down rows, gx across cols
    gx = gx.reshape(-1, 1)                                              # (h * w, 1) flattened row-major x coordinates
    gy = gy.reshape(-1, 1)                                              # (h * w, 1) flattened row-major y coordinates

    # Project x and y coordinates through log-spaced frequencies from pi/2 (monotonic on [-1, 1]) to 4*pi.
    freqs = (math.pi / 2.0) * (2.0 ** torch.linspace(0.0, 3.0, dim // 4))  # (dim // 4,) frequency bands per axis

    x_emb = torch.cat([torch.sin(gx * freqs), torch.cos(gx * freqs)], dim=-1)  # (h * w, dim // 2) horizontal sin+cos code
    y_emb = torch.cat([torch.sin(gy * freqs), torch.cos(gy * freqs)], dim=-1)  # (h * w, dim // 2) vertical sin+cos code

    return torch.cat([x_emb, y_emb], dim=-1)                            # (h * w, dim) full 2D positional encoding
