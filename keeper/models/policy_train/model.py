"""Thin Stage-2 / Stage-3b training wrapper for any swappable ``Policy`` plugin.

Keeps every ``Policy`` plugin under ``keeper/models/policies/<name>/`` focused
strictly on action modeling while ``PolicyTrainModel`` owns all shared stage
plumbing:

1. Loads and freezes the Stage-1 ``WorldModel`` (from ``cfg.wm_run`` or
   injected directly in tests) and runs ``world_model.sample_beliefs(batch)``
   for the 50% closed-loop ``K`` / 50% open-loop ``K_hat`` supervision mix.
2. Loads and freezes the text-only ``VLMEncoder`` via ``build_encoder`` and
   caches ``G_llm`` per unique prompt string in memory so the text backbone
   runs only once per prompt across the entire training run.
3. Optionally loads a frozen Stage-3a ``ValueHead`` (``cfg.value_run``) when
   ``cfg.awr_alpha > 0`` to compute advantage weights
   ``w_t = min(w_max, exp(alpha * (V(K_next, g) - V(K, g))))`` for Stage-3b
   Advantage-Weighted Regression (AWR).
4. Saves **only** ``self.policy`` weights in ``trainable_state_dict()`` so any
   trained policy run loads cleanly into ``KeeperAgent.from_runs``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path
import random
from typing import Any

from omegaconf import OmegaConf
import torch
from torch import nn

from keeper.data.stats import DatasetStats
from keeper.encoders.base import VLMEncoder
from keeper.models.policies.base import Policy
from keeper.models.world_model import WorldModel
from keeper.registry import build_encoder, build_policy

from .config import PolicyTrainConfig


def _load_paraphrases(path: str | Path | None) -> dict[str, list[str]]:
    """Load optional JSON mapping ``{prompt: [paraphrase_1, ...]}`` for prompt augmentation."""
    if not path:
        return {}
    raw = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"paraphrases file {path} must contain a JSON object mapping prompt -> list[str]")
    out: dict[str, list[str]] = {}
    for k, v in raw.items():
        if not isinstance(v, list) or not all(isinstance(s, str) and s for s in v):
            raise ValueError(f"paraphrases[{k!r}] must be a list of non-empty strings")
        out[str(k)] = list(v)
    return out


def _sample_prompts(prompts: Sequence[str], paraphrases: Mapping[str, list[str]], *, training: bool) -> list[str]:
    """Optionally swap prompts with random paraphrases during training."""
    if not training or not paraphrases:
        return list(prompts)
    out: list[str] = []
    for p in prompts:
        alts = paraphrases.get(p)
        out.append(random.choice(alts) if alts else p)
    return out


def _freeze_module(mod: nn.Module) -> None:
    """Freeze all parameters and put ``mod`` into eval mode."""
    for p in mod.parameters():
        p.requires_grad_(False)
    mod.eval()


def _load_frozen_world_model(run_dir: str | Path, checkpoint: str) -> WorldModel:
    """Load a Stage-1 ``WorldModel`` from ``run_dir`` without its own VLM copy and freeze it."""
    from keeper.runs import load_run

    run_path = Path(run_dir)
    # Never instantiate a duplicate VLM inside the frozen WM; callers share their single VLMEncoder if needed.
    _cfg, wm = load_run(run_path, checkpoint=checkpoint, map_location="cpu", overrides=["model.load_encoder=false"])
    stats_path = run_path / "stats.json"
    if stats_path.is_file() and hasattr(wm, "set_stats"):
        wm.set_stats(DatasetStats.load(stats_path))
    _freeze_module(wm)
    return wm


def _load_frozen_value_head(run_dir: str | Path, checkpoint: str) -> nn.Module:
    """Load only the trainable ``ValueHead`` weights from a Stage-2/3a ``value_train`` run and freeze it."""
    from keeper.registry import build_value
    from keeper.runs import load_model_state

    run_path = Path(run_dir)
    cfg = OmegaConf.load(run_path / "config.yaml")
    val_cfg = OmegaConf.to_container(cfg.model.value, resolve=True)
    value_head = build_value(val_cfg)
    payload = torch.load(run_path / "checkpoints" / checkpoint, map_location="cpu", weights_only=True)
    # Strip the "value." prefix written by ValueTrainModel.trainable_state_dict().
    stripped = {
        (k.removeprefix("value.") if k.startswith("value.") else k): v
        for k, v in payload["model"].items()
    }
    load_model_state(value_head, stripped)
    _freeze_module(value_head)
    return value_head


class PolicyTrainModel(nn.Module):
    """Runnable ``keeper/train.py`` wrapper for training any ``Policy`` plugin on a frozen ``WorldModel``.

    Args:
        cfg: ``PolicyTrainConfig`` dataclass.
        world_model: optional pre-built frozen ``WorldModel`` (overrides ``cfg.wm_run``; used in tests).
        encoder: optional pre-built frozen ``VLMEncoder`` (overrides ``cfg.encoder``; used in tests).
        value_head: optional pre-built frozen ``ValueHead`` (overrides ``cfg.value_run``; used in tests).
        policy: optional pre-built ``Policy`` (overrides ``cfg.policy``; used in tests).
    """

    CONFIG_CLS = PolicyTrainConfig

    def __init__(
        self,
        cfg: PolicyTrainConfig | None = None,
        *,
        world_model: WorldModel | None = None,
        encoder: VLMEncoder | None = None,
        value_head: nn.Module | None = None,
        policy: Policy | None = None,
    ):
        """Load/freeze WM + encoder (+ optional ValueHead for AWR) and build the trainable Policy plugin."""
        super().__init__()
        self.cfg = cfg = PolicyTrainConfig() if cfg is None else cfg
        self._fused_optimizer = False
        self._paraphrases = _load_paraphrases(cfg.paraphrases_path)
        self._text_cache: dict[str, torch.Tensor] = {}            # prompt -> (n_taps, L_p, text_dim) on CPU

        if world_model is None:
            if not cfg.wm_run:
                raise ValueError("policy_train requires model.wm_run (or an injected world_model)")
            world_model = _load_frozen_world_model(cfg.wm_run, cfg.wm_checkpoint)
        else:
            _freeze_module(world_model)
        self.world_model: WorldModel = world_model

        enc_injected = encoder is not None
        if encoder is None:
            encoder = build_encoder(cfg.encoder)
        _freeze_module(encoder)                                   # type: ignore[arg-type]
        self.encoder: VLMEncoder = encoder
        # Share the single VLM encoder with the frozen WM when vision is loaded (supports uncached RGB training).
        enc_has_vision = (
            bool(getattr(getattr(encoder, "cfg", None), "load_vision", True))
            if enc_injected
            else bool(cfg.encoder.get("load_vision", False))
        )
        if self.world_model.encoder is None and enc_has_vision:
            self.world_model.encoder = self.encoder

        if value_head is None and cfg.value_run:
            value_head = _load_frozen_value_head(cfg.value_run, cfg.value_checkpoint)
        elif value_head is not None:
            _freeze_module(value_head)
        self.value_head: nn.Module | None = value_head
        if cfg.awr_alpha > 0.0 and self.value_head is None:
            raise ValueError("model.awr_alpha > 0 requires model.value_run (or an injected value_head)")

        self.policy: Policy = build_policy(cfg.policy) if policy is None else policy

        if cfg.checkpoint:                                        # optional Stage-2 -> Stage-3b policy init
            from keeper.runs import load_model_state

            payload = torch.load(Path(cfg.checkpoint), map_location="cpu", weights_only=True)
            state = payload["model"]
            # Accept either "policy.*" keys (from PolicyTrainModel) or bare policy keys.
            if all(k.startswith("policy.") for k in state):
                state = {k.removeprefix("policy."): v for k, v in state.items()}
            load_model_state(self.policy, state)                  # type: ignore[arg-type]

    @classmethod
    def from_config(cls, cfg: PolicyTrainConfig | Mapping[str, Any], **kwargs: Any) -> "PolicyTrainModel":
        """Build ``PolicyTrainModel`` from a ``PolicyTrainConfig`` or mapping, failing loudly on unknown keys."""
        if isinstance(cfg, PolicyTrainConfig):
            return cls(cfg, **kwargs)
        resolved = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(PolicyTrainConfig), dict(cfg)))
        return cls(resolved, **kwargs)

    def train(self, mode: bool = True) -> "PolicyTrainModel":
        """Keep frozen WM, encoder, and optional value_head in eval mode while toggling ``self.policy``."""
        super().train(mode)
        self.world_model.eval()
        if isinstance(self.encoder, nn.Module):
            self.encoder.eval()
        if self.value_head is not None:
            self.value_head.eval()
        return self

    def configure_perf(self, perf: Any) -> None:
        """Apply resolved perf settings (fused AdamW flag and optional policy compile hook)."""
        self._fused_optimizer = bool(perf.fused_optimizer)
        hook = getattr(self.policy, "configure_perf", None)
        if hook is not None:
            hook(perf)

    def _encode_prompts_cached(self, prompts: Sequence[str], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Return right-padded ``(G_llm (B, n_taps, L_max, text_dim), G_mask (B, L_max) bool)`` using an in-memory cache."""
        missing = sorted({p for p in prompts if p not in self._text_cache})
        if missing:
            with torch.no_grad():
                feats, mask = self.encoder.encode_text(missing)   # (M, n_taps, L_m, text_dim), (M, L_m) bool
            feats_cpu = feats.detach().cpu()
            mask_cpu = mask.detach().cpu()
            for i, text in enumerate(missing):
                valid_len = int(mask_cpu[i].sum().item())
                self._text_cache[text] = feats_cpu[i, :, :valid_len].clone()

        cached = [self._text_cache[p] for p in prompts]
        n_taps = cached[0].shape[0]
        text_dim = cached[0].shape[2]
        max_len = max(t.shape[1] for t in cached)
        B = len(cached)
        G_llm = torch.zeros((B, n_taps, max_len, text_dim), dtype=cached[0].dtype, device=device)
        G_mask = torch.zeros((B, max_len), dtype=torch.bool, device=device)
        for i, t in enumerate(cached):
            L_i = t.shape[1]
            G_llm[i, :, :L_i] = t.to(device=device, non_blocking=True)
            G_mask[i, :L_i] = True
        return G_llm, G_mask

    @torch.no_grad()
    def _compute_awr_weights(
        self,
        K: torch.Tensor,
        K_next: torch.Tensor,
        prompts: Sequence[str],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute Stage-3b AWR weights ``min(w_max, exp(alpha * (V(K_next, g) - V(K, g))))``."""
        assert self.value_head is not None
        O_cur = self.world_model.decode_visual_raw(K)
        O_nxt = self.world_model.decode_visual_raw(K_next)
        H_cur, M_cur = self.encoder.encode_multimodal(O_cur, prompts)
        H_nxt, M_nxt = self.encoder.encode_multimodal(O_nxt, prompts)
        v_cur = self.value_head.score(K, H_cur, M_cur).float()    # (N,)
        v_nxt = self.value_head.score(K_next, H_nxt, M_nxt).float()  # (N,)
        adv = v_nxt - v_cur
        weights = torch.exp((self.cfg.awr_alpha * adv).clamp(max=20.0)).clamp(max=self.cfg.awr_max_weight)
        return weights, adv

    def loss(self, batch: Mapping[str, Any]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Extract 50/50 closed/open beliefs from frozen WM, fetch cached G_llm, and delegate to ``self.policy.loss``."""
        sampled = self.world_model.sample_beliefs(
            batch,
            open_horizon=self.cfg.open_horizon,
            open_fraction=self.cfg.open_fraction,
            samples_per_window=self.cfg.samples_per_window,
        )
        prompts = _sample_prompts(sampled.prompts, self._paraphrases, training=self.training)
        G_llm, G_mask = self._encode_prompts_cached(prompts, device=sampled.K.device)

        weights: torch.Tensor | None = None
        extra_parts: dict[str, torch.Tensor] = {}
        if self.cfg.awr_alpha > 0.0:
            weights, adv = self._compute_awr_weights(sampled.K, sampled.K_next, prompts)
            extra_parts["awr_adv_mean"] = adv.detach().mean()
            extra_parts["awr_weight_mean"] = weights.detach().mean()

        if self.cfg.filter_success_only:
            succ_w = sampled.success.float()
            weights = succ_w if weights is None else weights * succ_w
            extra_parts["success_frac"] = succ_w.detach().mean()

        loss, parts = self.policy.loss(
            sampled.K,
            G_llm,
            G_mask,
            sampled.action,
            weights=weights,
        )
        out_parts = {**parts, **extra_parts, "open_frac": sampled.is_open.float().mean()}
        return loss, out_parts

    # ---------------------------------------------------- framework contract

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        """Save only ``self.policy`` weights (frozen WM, encoder, and optional value_head are excluded)."""
        return {k: v for k, v in self.state_dict().items() if k.startswith("policy.")}

    def train_window(self) -> tuple[int, int]:
        """``(window_len, frameskip)`` requested by ``keeper/train.py``."""
        return self.cfg.window_len, self.cfg.frameskip

    def configure_optimizers(self) -> list[torch.optim.Optimizer]:
        """AdamW over ``self.policy`` parameters only (weight decay on linear/conv weights only)."""
        assert isinstance(self.policy, nn.Module)
        decay_ids = {
            id(mod.weight)
            for mod in self.policy.modules()
            if isinstance(mod, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d))
        }
        decay, no_decay = [], []
        for p in self.policy.parameters():
            if not p.requires_grad:
                continue
            (decay if id(p) in decay_ids else no_decay).append(p)
        groups = []
        if decay:
            groups.append({"params": decay, "weight_decay": self.cfg.weight_decay})
        if no_decay:
            groups.append({"params": no_decay, "weight_decay": 0.0})
        return [torch.optim.AdamW(groups, lr=self.cfg.lr, fused=self._fused_optimizer)]

    def optimization_settings(self) -> dict[str, Any]:
        """Training-loop controls read by ``keeper/train.py``."""
        return {
            "grad_clip": self.cfg.grad_clip,
            "warmup_steps": self.cfg.warmup_steps,
            "lr_schedule": self.cfg.lr_schedule,
        }
