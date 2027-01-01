"""Multi-view perception readout R: knowledge tokens query multi-camera visual tokens + proprioception.

See docs/keeper_architecture.md (§3.4 Stage 1). Extends K-WM's
``PerceptionReadout`` to multi-camera VLM tokens with per-camera learned
embeddings ``cam_emb`` and input-side ``slot_emb`` on the query tokens:

    obs["visual"]  (B, n_cam, n_patches, d_viz) -> VisualEmbedding + cam_emb -> (B, n_cam * n_patches, d_obs)
    obs["proprio"] (B, d_proprio)               -> Vec2TokensEmbedding       -> (B, n_proprio, d_obs)
                                                   concat keys/values        -> (B, N_obs, d_obs)
    [K_hat + slot_emb, x_q_glob]                                             -> queries (B, n_K + n_glob, d_K)
    one cross-attention (no query self-attention)                            -> (B, n_K + n_glob, d_K)
    split + z_norm                                                           -> z_obs (B, n_K, d_K), z_glob (B, n_glob, d_K)

Passing a subset of ``camera_indices`` (or omitting ``obs["visual"]``) drops
missing cameras cleanly from the key/value pool without altering shapes of
``z_obs`` or ``z_glob``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from torch import nn

from keeper.models.blocks import MultiHeadAttention, Vec2TokensEmbedding, VisualEmbedding, make_K_norm


class MultiViewPerceptionReadout(nn.Module):
    """Multi-view perception readout R: one perception token per knowledge slot + global queries.

    Args (keyword only):
        d_obs: shared observation token width entering cross-attention KV.
        n_glob: number of learned global queries (>= 0).
        d_K: knowledge token width (also attention inner and output width).
        n_heads: attention heads; must divide ``d_K``.
        num_cameras: maximum number of camera slots supported (e.g. 2 on LIBERO).
        n_patches: visual tokens per camera (square grid, e.g. 64 = 8 x 8).
        d_pos: width of 2D sin-cos position code; divisible by 4.
        d_viz: frozen encoder visual token width (e.g. 576 for SmolVLM-256M).
        n_proprio: tokens proprioception is split into (>= 1).
        d_proprio: concatenated proprioception width.
        norm: idempotent per-token norm applied to ``z_obs`` and ``z_glob``.
        qk_norm: apply per-head RMSNorm on Q and K inside attention.
    """

    def __init__(
        self,
        *,
        d_obs: int,
        n_glob: int,
        d_K: int,
        n_heads: int,
        num_cameras: int,
        n_patches: int,
        d_pos: int,
        d_viz: int,
        n_proprio: int,
        d_proprio: int,
        norm: str,
        qk_norm: bool = True,
    ):
        """Build multi-view visual/proprio embeddings, cross-attention, and global queries."""
        super().__init__()
        if n_glob < 0:                                                                                            # zero global queries is valid; negative is not
            raise ValueError(f"n_glob must be >= 0; got {n_glob}")
        if num_cameras < 1:                                                                                       # at least one camera slot is required for cam_emb
            raise ValueError(f"num_cameras must be >= 1; got {num_cameras}")
        self.n_glob = n_glob                                                                                      # number of learned scene-wide global query tokens
        self.num_cameras = num_cameras                                                                            # maximum number of camera views supported by cam_emb
        self.n_patches = n_patches                                                                                # spatial VLM tokens per camera

        # Build shared visual patch embedding (linear proj + 2D sin-cos + mod_vlm), per-camera offset, and proprio tokenizer.
        self.visual_embedding = VisualEmbedding(n_patches=n_patches, d_obs=d_obs, d_pos=d_pos, d_viz=d_viz)       # (B * n_cam, P, d_viz) -> (B * n_cam, P, d_obs)
        self.cam_emb = nn.Parameter(torch.randn(1, num_cameras, 1, d_obs) * 0.02)                                 # (1, num_cameras, 1, d_obs) learned per-camera identity
        self.proprio_embedding = Vec2TokensEmbedding(d_token=d_obs, n_tokens=n_proprio, d_vec=d_proprio)          # (B, d_proprio) -> (B, n_proprio, d_obs)

        # Build single-layer cross-attention readout and scale-matching norm for z_obs and z_glob.
        self.attention = MultiHeadAttention(d_x_q=d_K, d_x_kv=d_obs, dim=d_K, n_heads=n_heads, qk_norm=qk_norm)   # queries in d_K attend to sensor KV in d_obs
        self.z_norm = make_K_norm(name=norm, d_K=d_K)                                                             # idempotent norm putting readouts on K's scale
        self.x_q_glob = nn.Parameter(torch.randn(1, n_glob, d_K) * 0.02)                                          # (1, n_glob, d_K) learned global queries for unpredicted events

    def forward(
        self,
        K: torch.Tensor,
        obs: Mapping[str, torch.Tensor | None],
        slot_emb: torch.Tensor | None = None,
        *,
        camera_indices: Sequence[int] | None = None,
        return_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """``(K_hat, obs) -> (z_obs (B, n_K, d_K), z_glob (B, n_glob, d_K), attn | None)``."""
        if K.ndim != 3:                                                                 # reject unbatched or malformed belief tensors
            raise ValueError(f"expected 3D K (B, n_K, d_K), got shape {tuple(K.shape)}")
        B = K.shape[0]                                                                  # batch size

        # Embed whichever sensor modalities are present (multi-view visual tokens and/or proprioception) into one KV pool.
        kv_parts: list[torch.Tensor] = []                                               # collects (B, N_mod, d_obs) token blocks across active modalities
        vis = obs.get("visual")                                                         # optional (B, n_cam_present, P, d_viz) raw-scale VLM tokens
        if vis is not None:                                                             # omit visual KV tokens cleanly when cameras are absent
            if vis.ndim != 4:                                                           # (B, n_cam_present, n_patches, d_viz) required for single-frame readout
                raise ValueError(f"expected 4D visual tokens (B, n_cam, n_patches, d_viz), got shape {tuple(vis.shape)}")
            n_cam_in = vis.shape[1]                                                     # number of camera views supplied in this observation
            if camera_indices is None:                                                  # default path: all num_cameras present in canonical order
                if n_cam_in != self.num_cameras:                                        # guard against silently mismatched camera counts
                    raise ValueError(f"expected {self.num_cameras} cameras (or pass camera_indices), got {n_cam_in}")
                cam_emb = self.cam_emb                                                  # (1, num_cameras, 1, d_obs) full camera embedding table
            else:
                if len(camera_indices) != n_cam_in:                                     # each supplied view must map to one camera index
                    raise ValueError(f"camera_indices length ({len(camera_indices)}) != visual n_cam ({n_cam_in})")
                idx = torch.as_tensor(list(camera_indices), dtype=torch.long, device=vis.device)  # (n_cam_in,) int64 camera slot indices
                if idx.numel() > 0 and (idx.min().item() < 0 or idx.max().item() >= self.num_cameras):  # validate camera index bounds
                    raise ValueError(f"camera_indices {list(camera_indices)} out of range [0, {self.num_cameras})")
                cam_emb = self.cam_emb[:, idx]                                          # (1, n_cam_in, 1, d_obs) embeddings for active cameras only
            if n_cam_in > 0:                                                            # skip visual projection when an empty camera subset is passed
                # Flatten (B, n_cam, n_patches, d_viz) -> (B * n_cam, n_patches, d_viz) so all cameras share one VisualEmbedding.
                emb_vis = self.visual_embedding(vis.flatten(0, 1)).unflatten(0, (B, n_cam_in))  # (B, n_cam_in, P, d_obs)
                emb_vis = (emb_vis + cam_emb).flatten(1, 2)                                     # (B, n_cam_in * P, d_obs) add view tags then flatten to KV tokens
                kv_parts.append(emb_vis)                                                        # add visual tokens to observation KV pool

        prop = obs.get("proprio")                                                       # optional (B, d_proprio) z-scored proprioception vector
        if prop is not None:                                                            # embed proprioception into n_proprio KV tokens when present
            kv_parts.append(self.proprio_embedding(prop))                               # (B, n_proprio, d_obs)

        if not kv_parts:                                                                # cross-attention requires at least one key/value token
            raise ValueError("obs must provide at least one non-empty modality ('visual' or 'proprio')")
        x_kv = torch.cat(kv_parts, dim=1)                                               # (B, N_obs, d_obs) unified multi-modal sensor KV pool

        # Form queries from slot-anchored knowledge tokens plus learned global queries, then cross-attend once into x_kv.
        K_q = K if slot_emb is None else K + slot_emb                                   # (B, n_K, d_K) anchor slot identity on query input only
        x_q_glob = self.x_q_glob.expand(B, -1, -1)                                      # (B, n_glob, d_K) zero-copy view across batch
        x_q = torch.cat([K_q, x_q_glob], dim=1)                                         # (B, n_K + n_glob, d_K) combined query sequence

        z, attn = self.attention(x_q, x_kv, return_attn=return_attn)                    # (B, n_K + n_glob, d_K) readout + optional attention weights
        z_obs, z_glob = z.split([K.shape[1], self.n_glob], dim=1)                       # split slot readouts (B, n_K, d_K) and global readouts (B, n_glob, d_K)
        return self.z_norm(z_obs), self.z_norm(z_glob), attn                            # normalize both readouts onto K's scale before fusion in Corrector
