"""Thin Stage-2 / Stage-3a training wrapper for any swappable ``ValueHead`` plugin.

Keeps every ``ValueHead`` plugin under ``keeper/models/values/<name>/`` focused
strictly on scoring ``(K, H_vlm, H_mask)`` while ``ValueTrainModel`` handles:

1. Frozen ``WorldModel.sample_beliefs(batch)`` for the 50/50 closed-loop ``K``
   / open-loop ``K_hat`` supervision mix.
2. Un-standardizing ``D_vis(K)`` back to the frozen VLM's exact raw projector
   scale via ``world_model.decode_visual_raw(K)`` before calling
   ``encoder.encode_multimodal(O_hat_vlm, prompts)``.
3. Cross-task negative sampling (pairing ``K`` with a different task's prompt
   with probability ``p_neg`` and assigning target ``0.0``).
4. Stage-2/3a target computation: ``progress``, ``dmc`` (discounted Monte
   Carlo), and ``td`` (1-step bootstrapped TD with an EMA target tower updated
   via ``on_optimizer_step()``).
5. Saving **only** ``self.value`` weights in ``trainable_state_dict()``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
from pathlib import Path
import random
from typing import Any

from omegaconf import OmegaConf
import torch
from torch import nn

from keeper.encoders.base import VLMEncoder
from keeper.models.policy_train.model import _freeze_module, _load_frozen_world_model, _load_paraphrases, _sample_prompts
from keeper.models.values.base import ValueHead
from keeper.models.world_model import WorldModel
from keeper.registry import build_encoder, build_value

from .config import ValueTrainConfig


def apply_cross_task_negatives(
    prompts: Sequence[str],
    tasks: Sequence[str],
    targets: torch.Tensor,
    *,
    p_neg: float,
) -> tuple[list[str], torch.Tensor, torch.Tensor]:
    """With probability ``p_neg``, pair item ``i`` with a prompt from a different task and set target ``0.0``.

    Items whose batch contains no other task are left untouched so same-task
    batches never create false negatives.

    Returns ``(new_prompts, new_targets, is_neg_mask)``.
    """
    # Clone inputs so caller lists and tensors are never mutated in place.
    n = len(prompts)                                                          # batch size N
    out_prompts = list(prompts)                                               # mutable copy of prompt strings
    out_targets = targets.clone()                                             # (N,) cloned targets so negative zeros stay out of place
    is_neg = torch.zeros((n,), dtype=torch.bool, device=targets.device)       # (N,) bool mask tracking corrupted negative pairs
    if p_neg <= 0.0 or n < 2:                                                 # disabled or singleton batch cannot swap tasks
        return out_prompts, out_targets, is_neg

    # Map each unique task to donor indices with a *different* task.
    by_task: dict[str, list[int]] = {}                                        # task ID -> batch indices belonging to that task
    for i, t in enumerate(tasks):                                             # bucket indices by canonical task ID
        by_task.setdefault(t, []).append(i)                                   # record index i under its task
    if len(by_task) < 2:                                                      # single-task batch: cannot form cross-task negatives
        return out_prompts, out_targets, is_neg

    # Independently replace each item's prompt with a different task's prompt with probability p_neg.
    all_idx = list(range(n))                                                  # candidate donor indices [0, ..., N-1]
    for i in range(n):                                                        # draw per-sample negative augmentation
        if random.random() >= p_neg:                                          # keep original matched prompt and target
            continue
        donors = [j for j in all_idx if tasks[j] != tasks[i]]                 # indices guaranteed to belong to another task
        if not donors:                                                        # defensive guard (len(by_task) >= 2 already holds)
            continue
        j = random.choice(donors)                                             # pick a random mismatched task donor
        out_prompts[i] = prompts[j]                                           # pair belief K[i] with donor's mismatched goal prompt
        out_targets[i] = 0.0                                                  # mismatched goal has zero task progress/value
        is_neg[i] = True                                                      # flag for logging neg_frac
    return out_prompts, out_targets, is_neg


class ValueTrainModel(nn.Module):
    """Runnable ``keeper/train.py`` wrapper for training any ``ValueHead`` plugin on a frozen ``WorldModel``.

    Args:
        cfg: ``ValueTrainConfig`` dataclass.
        world_model: optional pre-built frozen ``WorldModel`` (overrides ``cfg.wm_run``).
        encoder: optional pre-built frozen ``VLMEncoder`` (overrides ``cfg.encoder``).
        value: optional pre-built ``ValueHead`` (overrides ``cfg.value``).
    """

    CONFIG_CLS = ValueTrainConfig                                             # schema dataclass for config introspection

    def __init__(
        self,
        cfg: ValueTrainConfig | None = None,
        *,
        world_model: WorldModel | None = None,
        encoder: VLMEncoder | None = None,
        value: ValueHead | None = None,
    ):
        """Load/freeze WM + encoder, build trainable ValueHead, and optionally create an EMA target tower."""
        super().__init__()
        self.cfg = cfg = ValueTrainConfig() if cfg is None else cfg           # fall back to default config dataclass when omitted
        self._fused_optimizer = False                                         # enabled later by configure_perf() on supported CUDA setups
        self._paraphrases = _load_paraphrases(cfg.paraphrases_path)           # optional prompt paraphrase map for training augmentation

        # Load and freeze the Stage-1 WorldModel (or freeze a test-injected instance).
        if world_model is None:                                               # standard training path loads from a saved Stage-1 run
            if not cfg.wm_run:                                                # fail loudly when neither run dir nor injected WM is given
                raise ValueError("value_train requires model.wm_run (or an injected world_model)")
            world_model = _load_frozen_world_model(cfg.wm_run, cfg.wm_checkpoint)  # load WM without VLM copy and freeze
        else:
            _freeze_module(world_model)                                       # ensure injected WM is also frozen and in eval mode
        self.world_model: WorldModel = world_model                            # frozen belief producer and visual decoder

        # Load and freeze ONE shared VLMEncoder, attaching it to WM when vision is enabled.
        enc_injected = encoder is not None                                    # track whether caller supplied a custom/fake encoder
        if encoder is None:                                                   # build configured VLM plugin when none injected
            encoder = build_encoder(cfg.encoder)                              # instantiate frozen VLM backbone via registry
        _freeze_module(encoder)                                               # type: ignore[arg-type]  # Protocol may not declare nn.Module
        self.encoder: VLMEncoder = encoder                                    # single frozen VLM used for multimodal value scoring
        # Share the single VLM encoder with the frozen WM when vision is loaded (supports uncached RGB training).
        enc_has_vision = (                                                    # check whether this VLM instance has its vision tower loaded
            bool(getattr(getattr(encoder, "cfg", None), "load_vision", True))
            if enc_injected
            else bool(cfg.encoder.get("load_vision", False))
        )
        if self.world_model.encoder is None and enc_has_vision:               # wire shared VLM into WM so VRAM never holds two copies
            self.world_model.encoder = self.encoder

        # Build the trainable ValueHead plugin and optionally warm-start from a Stage-2 checkpoint.
        self.value: ValueHead = build_value(cfg.value) if value is None else value  # only trainable submodule in this wrapper

        if cfg.checkpoint:                                                    # optional Stage-2 -> Stage-3a value warm start
            from keeper.runs import load_model_state                          # lazy import for strict state-dict verification

            payload = torch.load(Path(cfg.checkpoint), map_location="cpu", weights_only=True)  # safe plain-tensor load on CPU
            state = payload["model"]                                          # extract saved model weights
            if all(k.startswith("value.") for k in state):                    # wrapper checkpoint format
                state = {k.removeprefix("value."): v for k, v in state.items()}  # strip wrapper prefix to match self.value
            load_model_state(self.value, state)                               # type: ignore[arg-type]  # strictly load value weights

        # Optional frozen EMA target tower for Stage-3a TD bootstrapping (excluded from checkpoints).
        self.ema_value: nn.Module | None = None                               # stays None for progress and dmc modes
        if cfg.target_mode == "td":                                           # 1-step TD mode needs a slow-moving target critic
            self.ema_value = copy.deepcopy(self.value)                        # type: ignore[arg-type]  # initialize EMA copy from self.value
            _freeze_module(self.ema_value)                                    # updated only via Polyak lerp in on_optimizer_step()

    @classmethod
    def from_config(cls, cfg: ValueTrainConfig | Mapping[str, Any], **kwargs: Any) -> "ValueTrainModel":
        """Build ``ValueTrainModel`` from a ``ValueTrainConfig`` or mapping, failing loudly on unknown keys."""
        if isinstance(cfg, ValueTrainConfig):                                 # already a validated dataclass; construct directly
            return cls(cfg, **kwargs)
        resolved = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(ValueTrainConfig), dict(cfg)))  # strict schema merge rejects unknown keys
        return cls(resolved, **kwargs)

    def train(self, mode: bool = True) -> "ValueTrainModel":
        """Keep frozen WM, encoder, and optional EMA target tower in eval mode while toggling ``self.value``."""
        super().train(mode)                                                   # toggle self.training and self.value train/eval mode
        self.world_model.eval()                                               # pin frozen WM dropout/norms to deterministic eval mode
        if isinstance(self.encoder, nn.Module):                               # guard for non-nn.Module fake encoders in tests
            self.encoder.eval()                                               # pin frozen VLM backbone to eval mode
        if self.ema_value is not None:                                        # guard when not in TD target mode
            self.ema_value.eval()                                             # pin EMA target tower to eval mode
        return self

    def configure_perf(self, perf: Any) -> None:
        """Apply resolved perf settings (fused AdamW flag and optional value compile hook)."""
        self._fused_optimizer = bool(perf.fused_optimizer)                    # enable fused CUDA AdamW when supported
        hook = getattr(self.value, "configure_perf", None)                    # optional hook for value-head torch.compile / tuning
        if hook is not None:                                                  # forward perf settings if the value head implements it
            hook(perf)

    @torch.no_grad()
    def on_optimizer_step(self) -> None:
        """Polyak-update the frozen EMA target tower after each optimizer step (active when ``target_mode == 'td'``)."""
        if self.ema_value is None:                                            # no-op for progress and dmc target modes
            return
        tau = self.cfg.ema_tau                                                # Polyak averaging rate per optimizer step
        assert isinstance(self.value, nn.Module)                              # ValueHead must expose parameters()
        for p_ema, p in zip(self.ema_value.parameters(), self.value.parameters(), strict=True):  # lock-step param pairs
            p_ema.lerp_(p.data, tau)                                          # p_ema <- (1 - tau) * p_ema + tau * p in place

    @torch.no_grad()
    def _compute_targets(
        self,
        sampled: Any,
        prompts: Sequence[str],
    ) -> torch.Tensor:
        """Compute scalar float32 value targets ``(N,)`` in ``[0, 1]`` for the active ``target_mode``."""
        mode = self.cfg.target_mode                                           # "progress" | "dmc" | "td"
        if mode == "progress":                                                # Stage-2 dense progress target, zeroed on failed episodes
            return sampled.progress.float().clamp(0.0, 1.0) * sampled.success.float()  # (N,) float32 in [0, 1]

        # Remaining chunk steps to the end of the episode.
        rem_env = (sampled.episode_length - 1 - sampled.step_index).clamp(min=0).float()  # (N,) remaining raw env steps
        rem_chunks = rem_env / float(self.cfg.frameskip)                      # (N,) remaining control chunks
        if mode == "dmc":                                                     # Stage-3a discounted Monte Carlo return gamma^(rem_chunks)
            return (self.cfg.gamma ** rem_chunks) * sampled.success.float()   # (N,) float32 in [0, 1]

        # mode == "td": 1-step bootstrapped TD using the frozen EMA target tower on K_next.
        assert self.ema_value is not None                                     # instantiated in __init__ whenever target_mode == "td"
        is_terminal = rem_env <= float(self.cfg.frameskip)                    # (N,) bool: episode ends within this control chunk
        reward = torch.where(is_terminal, sampled.success.float(), torch.zeros_like(rem_env))  # (N,) sparse terminal reward
        done = is_terminal.float()                                            # (N,) 1.0 at terminal step to mask bootstrap term
        O_next = self.world_model.decode_visual_raw(sampled.K_next)           # (N, n_cam, P, visual_dim) un-standardized raw VLM scale
        H_next, M_next = self.encoder.encode_multimodal(O_next, prompts)      # (N, n_taps, L, text_dim), (N, L) bool at K_next
        v_next = self.ema_value.score(sampled.K_next, H_next, M_next).float().clamp(0.0, 1.0)  # (N,) conservative EMA bootstrap value
        return (reward + self.cfg.gamma * (1.0 - done) * v_next).clamp(0.0, 1.0)  # (N,) float32 1-step Bellman target in [0, 1]

    def loss(self, batch: Mapping[str, Any]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Extract 50/50 closed/open beliefs, decode to raw VLM scale, run frozen VLM, and train ``self.value``."""
        # Sample mixed closed-loop (K) and open-loop (K_hat) beliefs, compute targets, and inject cross-task negatives.
        sampled = self.world_model.sample_beliefs(                            # flattened batch of N belief transitions + metadata
            batch,
            open_horizon=self.cfg.open_horizon,                               # rollout length for open-loop K_hat samples
            open_fraction=self.cfg.open_fraction,                             # fraction of open-loop vs closed-loop states
            samples_per_window=self.cfg.samples_per_window,                   # states sampled per dataset window
        )
        prompts = _sample_prompts(sampled.prompts, self._paraphrases, training=self.training)  # optional paraphrase augmentation
        targets = self._compute_targets(sampled, prompts)                     # (N,) float32 scalar targets in [0, 1]
        prompts, targets, is_neg = apply_cross_task_negatives(                # replace p_neg prompts with wrong tasks (target = 0.0)
            prompts, sampled.tasks, targets, p_neg=self.cfg.p_neg,
        )

        # Decode K -> un-standardized raw VLM projector scale -> frozen truncated VLM multimodal pass.
        with torch.no_grad():                                                 # frozen decoder + VLM need no autograd graph
            O_hat_vlm = self.world_model.decode_visual_raw(sampled.K)         # (N, n_cam, P, visual_dim) raw projector scale
            H_vlm, H_mask = self.encoder.encode_multimodal(O_hat_vlm, prompts)  # (N, n_taps, L_seq, text_dim), (N, L_seq) bool

        # Train the ValueHead on (K, H_vlm, H_mask) and attach negative/open-loop ratios to logs.
        loss, parts = self.value.loss(sampled.K, H_vlm, H_mask, targets)      # scalar HL-Gauss CE loss + ValueHead diagnostics
        out_parts = {                                                         # merge ValueHead metrics with sampling ratios
            **parts,
            "neg_frac": is_neg.float().mean(),                                # realized fraction of cross-task negative pairs
            "open_frac": sampled.is_open.float().mean(),                      # realized fraction of open-loop K_hat states
        }
        return loss, out_parts

    # ---------------------------------------------------- framework contract

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        """Save only ``self.value`` weights (frozen WM, encoder, and EMA copy are excluded)."""
        return {k: v for k, v in self.state_dict().items() if k.startswith("value.")}  # exclude all frozen backbones and EMA target

    def train_window(self) -> tuple[int, int]:
        """``(window_len, frameskip)`` requested by ``keeper/train.py``."""
        return self.cfg.window_len, self.cfg.frameskip                        # chunk count and control frameskip for WindowDataset

    def configure_optimizers(self) -> list[torch.optim.Optimizer]:
        """AdamW over ``self.value`` parameters only (weight decay on linear/conv weights only)."""
        assert isinstance(self.value, nn.Module)                              # ValueHead plugin must be an nn.Module to optimize
        # Collect weight tensor IDs of Linear/Conv layers so norms, biases, and learned tokens skip weight decay.
        decay_ids = {                                                         # parameter object IDs eligible for weight decay
            id(mod.weight)
            for mod in self.value.modules()
            if isinstance(mod, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d))
        }
        decay, no_decay = [], []                                              # separate AdamW param groups
        for p in self.value.parameters():                                     # partition trainable value-head parameters only
            if not p.requires_grad:                                           # skip any frozen sub-parameters inside the value head
                continue
            (decay if id(p) in decay_ids else no_decay).append(p)             # route matrix/kernel weights vs biases/norms/queries
        groups = []                                                           # build non-empty optimizer parameter groups
        if decay:                                                             # decayed Linear/Conv weights
            groups.append({"params": decay, "weight_decay": self.cfg.weight_decay})
        if no_decay:                                                          # biases, norms, and learned tokens with zero decay
            groups.append({"params": no_decay, "weight_decay": 0.0})
        return [torch.optim.AdamW(groups, lr=self.cfg.lr, fused=self._fused_optimizer)]  # single AdamW optimizer for train.py

    def optimization_settings(self) -> dict[str, Any]:
        """Training-loop controls read by ``keeper/train.py``."""
        return {                                                              # consumed by keeper/train.py scheduler & grad clipping
            "grad_clip": self.cfg.grad_clip,                                  # max gradient L2 norm
            "warmup_steps": self.cfg.warmup_steps,                            # linear LR warmup steps
            "lr_schedule": self.cfg.lr_schedule,                              # cosine or constant LR schedule
        }
