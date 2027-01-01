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
    if not path:                                                              # no paraphrase file configured; keep prompts unchanged
        return {}
    raw = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))     # parse JSON table from disk (supporting ~ paths)
    if not isinstance(raw, dict):                                             # reject malformed top-level JSON
        raise ValueError(f"paraphrases file {path} must contain a JSON object mapping prompt -> list[str]")
    # Validate every entry so corrupted paraphrase lists fail loudly at startup.
    out: dict[str, list[str]] = {}                                            # validated {canonical_prompt: [alt_1, ...]} map
    for k, v in raw.items():                                                  # inspect each prompt's paraphrase list
        if not isinstance(v, list) or not all(isinstance(s, str) and s for s in v):  # require non-empty string entries
            raise ValueError(f"paraphrases[{k!r}] must be a list of non-empty strings")
        out[str(k)] = list(v)                                                 # defensive copy of paraphrase list
    return out


def _sample_prompts(prompts: Sequence[str], paraphrases: Mapping[str, list[str]], *, training: bool) -> list[str]:
    """Optionally swap prompts with random paraphrases during training."""
    if not training or not paraphrases:                                       # keep canonical prompts at eval or when augmentation is off
        return list(prompts)
    out: list[str] = []                                                       # augmented prompts aligned with batch items
    for p in prompts:                                                         # replace each prompt that has registered paraphrases
        alts = paraphrases.get(p)                                             # candidate rewrites for p, or None
        out.append(random.choice(alts) if alts else p)                        # draw uniformly from paraphrases; fall back to original
    return out


def _freeze_module(mod: nn.Module) -> None:
    """Freeze all parameters and put ``mod`` into eval mode."""
    for p in mod.parameters():                                                # walk every parameter in the module subtree
        p.requires_grad_(False)                                               # disable autograd to save gradient memory and compute
    mod.eval()                                                                # lock dropout/norm layers into deterministic inference mode


def _load_frozen_world_model(run_dir: str | Path, checkpoint: str) -> WorldModel:
    """Load a Stage-1 ``WorldModel`` from ``run_dir`` without its own VLM copy and freeze it."""
    from keeper.runs import load_run                                          # lazy import avoids circular dependency at module load

    run_path = Path(run_dir)                                                  # accept a str or Path
    # Never instantiate a duplicate VLM inside the frozen WM; callers share their single VLMEncoder if needed.
    _cfg, wm = load_run(run_path, checkpoint=checkpoint, map_location="cpu", overrides=["model.load_encoder=false"])  # restore Stage-1 WM on CPU
    stats_path = run_path / "stats.json"                                      # train-only normalization stats saved with the WM run
    if stats_path.is_file() and hasattr(wm, "set_stats"):                     # attach stats so decode_visual_raw(K) un-standardizes accurately
        wm.set_stats(DatasetStats.load(stats_path))                           # sync (vlm_mean, vlm_std) buffers on WM
    _freeze_module(wm)                                                        # freeze WM weights for downstream Stage-2/3
    return wm


def _load_frozen_value_head(run_dir: str | Path, checkpoint: str) -> nn.Module:
    """Load only the trainable ``ValueHead`` weights from a Stage-2/3a ``value_train`` run and freeze it."""
    from keeper.registry import build_value                                   # lazy import avoids circular dependency at module load
    from keeper.runs import load_model_state                                  # strict loader rejecting missing/unexpected keys

    run_path = Path(run_dir)                                                  # accept a str or Path
    cfg = OmegaConf.load(run_path / "config.yaml")                            # load the resolved config the value run trained with
    val_cfg = OmegaConf.to_container(cfg.model.value, resolve=True)           # resolve interpolations into plain dict for build_value
    value_head = build_value(val_cfg)                                         # instantiate the exact ValueHead plugin from the run
    payload = torch.load(run_path / "checkpoints" / checkpoint, map_location="cpu", weights_only=True)  # safe tensor-only checkpoint load
    # Strip the "value." prefix written by ValueTrainModel.trainable_state_dict().
    stripped = {                                                              # map wrapper keys back to bare ValueHead parameter names
        (k.removeprefix("value.") if k.startswith("value.") else k): v
        for k, v in payload["model"].items()
    }
    load_model_state(value_head, stripped)                                    # strictly verify and load ValueHead weights
    _freeze_module(value_head)                                                # freeze critic weights and lock eval mode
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

    CONFIG_CLS = PolicyTrainConfig                                            # schema dataclass for config introspection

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
        self.cfg = cfg = PolicyTrainConfig() if cfg is None else cfg          # fall back to default config dataclass when omitted
        self._fused_optimizer = False                                         # enabled later by configure_perf() on supported CUDA setups
        self._paraphrases = _load_paraphrases(cfg.paraphrases_path)           # optional prompt paraphrase map for training augmentation
        self._text_cache: dict[str, torch.Tensor] = {}                        # prompt -> (n_taps, L_p, text_dim) unpadded CPU cache

        # Load and freeze the Stage-1 WorldModel (or freeze a test-injected instance).
        if world_model is None:                                               # standard training path loads from a saved Stage-1 run
            if not cfg.wm_run:                                                # fail loudly when neither run dir nor injected WM is given
                raise ValueError("policy_train requires model.wm_run (or an injected world_model)")
            world_model = _load_frozen_world_model(cfg.wm_run, cfg.wm_checkpoint)  # load WM without VLM copy and freeze
        else:
            _freeze_module(world_model)                                       # ensure injected WM is also frozen and in eval mode
        self.world_model: WorldModel = world_model                            # frozen belief producer for sample_beliefs()

        # Load and freeze ONE shared VLMEncoder, attaching it to WM when vision is enabled.
        enc_injected = encoder is not None                                    # track whether caller supplied a custom/fake encoder
        if encoder is None:                                                   # build configured VLM plugin when none injected
            encoder = build_encoder(cfg.encoder)                              # instantiate frozen VLM backbone via registry
        _freeze_module(encoder)                                               # type: ignore[arg-type]  # Protocol may not declare nn.Module
        self.encoder: VLMEncoder = encoder                                    # single frozen VLM shared across text, AWR, and optional RGB
        # Share the single VLM encoder with the frozen WM when vision is loaded (supports uncached RGB training).
        enc_has_vision = (                                                    # check whether this VLM instance has its vision tower loaded
            bool(getattr(getattr(encoder, "cfg", None), "load_vision", True))
            if enc_injected
            else bool(cfg.encoder.get("load_vision", False))
        )
        if self.world_model.encoder is None and enc_has_vision:               # wire shared VLM into WM so VRAM never holds two copies
            self.world_model.encoder = self.encoder

        # Optionally load and freeze a Stage-3a ValueHead for Stage-3b Advantage-Weighted Regression (AWR).
        if value_head is None and cfg.value_run:                              # load saved ValueHead from Stage-2/3a run directory
            value_head = _load_frozen_value_head(cfg.value_run, cfg.value_checkpoint)
        elif value_head is not None:                                          # freeze test-injected ValueHead
            _freeze_module(value_head)
        self.value_head: nn.Module | None = value_head                        # optional frozen critic for computing AWR advantages
        if cfg.awr_alpha > 0.0 and self.value_head is None:                   # AWR weighting requires a critic to score V(K_next) - V(K)
            raise ValueError("model.awr_alpha > 0 requires model.value_run (or an injected value_head)")

        # Build the trainable Policy plugin and optionally warm-start it from a Stage-2 checkpoint.
        self.policy: Policy = build_policy(cfg.policy) if policy is None else policy  # only trainable submodule in this wrapper

        if cfg.checkpoint:                                                    # optional Stage-2 -> Stage-3b policy warm start
            from keeper.runs import load_model_state                          # lazy import for strict state-dict verification

            payload = torch.load(Path(cfg.checkpoint), map_location="cpu", weights_only=True)  # safe plain-tensor load on CPU
            state = payload["model"]                                          # extract saved model weights
            # Accept either "policy.*" keys (from PolicyTrainModel) or bare policy keys.
            if all(k.startswith("policy.") for k in state):                   # wrapper checkpoint format
                state = {k.removeprefix("policy."): v for k, v in state.items()}  # strip wrapper prefix to match self.policy
            load_model_state(self.policy, state)                              # type: ignore[arg-type]  # strictly load policy weights

    @classmethod
    def from_config(cls, cfg: PolicyTrainConfig | Mapping[str, Any], **kwargs: Any) -> "PolicyTrainModel":
        """Build ``PolicyTrainModel`` from a ``PolicyTrainConfig`` or mapping, failing loudly on unknown keys."""
        if isinstance(cfg, PolicyTrainConfig):                                # already a validated dataclass; construct directly
            return cls(cfg, **kwargs)
        resolved = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(PolicyTrainConfig), dict(cfg)))  # strict schema merge rejects unknown keys
        return cls(resolved, **kwargs)

    def train(self, mode: bool = True) -> "PolicyTrainModel":
        """Keep frozen WM, encoder, and optional value_head in eval mode while toggling ``self.policy``."""
        super().train(mode)                                                   # toggle self.training and self.policy train/eval mode
        self.world_model.eval()                                               # pin frozen WM dropout/norms to deterministic eval mode
        if isinstance(self.encoder, nn.Module):                               # guard for non-nn.Module fake encoders in tests
            self.encoder.eval()                                               # pin frozen VLM backbone to eval mode
        if self.value_head is not None:                                       # guard when AWR critic is not attached
            self.value_head.eval()                                            # pin frozen critic to eval mode
        return self

    def configure_perf(self, perf: Any) -> None:
        """Apply resolved perf settings (fused AdamW flag and optional policy compile hook)."""
        self._fused_optimizer = bool(perf.fused_optimizer)                    # enable fused CUDA AdamW when supported
        hook = getattr(self.policy, "configure_perf", None)                   # optional hook for policy-level torch.compile / tuning
        if hook is not None:                                                  # forward perf settings if the policy implements it
            hook(perf)

    def _encode_prompts_cached(self, prompts: Sequence[str], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Return right-padded ``(G_llm (B, n_taps, L_max, text_dim), G_mask (B, L_max) bool)`` using an in-memory cache."""
        # Encode only prompts not yet cached and store their unpadded hidden states on CPU.
        missing = sorted({p for p in prompts if p not in self._text_cache})   # deduplicated sorted misses for deterministic encoding
        if missing:                                                           # skip VLM text forward pass completely on cache hits
            with torch.no_grad():                                             # frozen text backbone requires no autograd graph
                feats, mask = self.encoder.encode_text(missing)               # (M, n_taps, L_m, text_dim), (M, L_m) bool
            feats_cpu = feats.detach().cpu()                                  # move to CPU so cache never consumes VRAM
            mask_cpu = mask.detach().cpu()                                    # validity mask on CPU to trim right-padding
            for i, text in enumerate(missing):                                # slice each prompt down to its valid token length
                valid_len = int(mask_cpu[i].sum().item())                     # unpadded token count L_p
                self._text_cache[text] = feats_cpu[i, :, :valid_len].clone()  # (n_taps, L_p, text_dim) compact CPU tensor

        # Gather cached tensors for this batch and right-pad them into dense tensors on device.
        cached = [self._text_cache[p] for p in prompts]                       # B unpadded CPU tensors (n_taps, L_i, text_dim)
        n_taps = cached[0].shape[0]                                           # number of tapped LLM layers
        text_dim = cached[0].shape[2]                                         # LLM hidden width
        max_len = max(t.shape[1] for t in cached)                             # longest prompt in this batch (L_max)
        B = len(cached)                                                       # batch size
        G_llm = torch.zeros((B, n_taps, max_len, text_dim), dtype=cached[0].dtype, device=device)  # (B, n_taps, L_max, text_dim) zero-padded
        G_mask = torch.zeros((B, max_len), dtype=torch.bool, device=device)   # (B, L_max) False at padded positions
        for i, t in enumerate(cached):                                        # copy each unpadded prompt into its leading slice
            L_i = t.shape[1]                                                  # valid token length for item i
            G_llm[i, :, :L_i] = t.to(device=device, non_blocking=True)        # transfer hidden states to target device
            G_mask[i, :L_i] = True                                            # mark valid non-pad positions
        return G_llm, G_mask

    @torch.no_grad()
    def _compute_awr_weights(
        self,
        K: torch.Tensor,
        K_next: torch.Tensor,
        prompts: Sequence[str],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute Stage-3b AWR weights ``min(w_max, exp(alpha * (V(K_next, g) - V(K, g))))``."""
        # Decode K and K_next to raw VLM projector scale and score both with the frozen ValueHead.
        assert self.value_head is not None                                    # guaranteed by __init__ when awr_alpha > 0
        O_cur = self.world_model.decode_visual_raw(K)                         # (N, n_cam, P, visual_dim) un-standardized raw scale
        O_nxt = self.world_model.decode_visual_raw(K_next)                    # (N, n_cam, P, visual_dim) raw scale at next chunk
        H_cur, M_cur = self.encoder.encode_multimodal(O_cur, prompts)         # (N, n_taps, L, text_dim), (N, L) bool at current belief
        H_nxt, M_nxt = self.encoder.encode_multimodal(O_nxt, prompts)         # (N, n_taps, L, text_dim), (N, L) bool at next belief
        v_cur = self.value_head.score(K, H_cur, M_cur).float()                # (N,) float32 current value V(K, g)
        v_nxt = self.value_head.score(K_next, H_nxt, M_nxt).float()           # (N,) float32 next-chunk value V(K_next, g)
        # Exponentiate 1-step advantage in float32 with pre-exp clamping to avoid overflow.
        adv = v_nxt - v_cur                                                   # (N,) 1-step TD advantage estimate
        weights = torch.exp((self.cfg.awr_alpha * adv).clamp(max=20.0)).clamp(max=self.cfg.awr_max_weight)  # (N,) capped AWR weights
        return weights, adv

    def loss(self, batch: Mapping[str, Any]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Extract 50/50 closed/open beliefs from frozen WM, fetch cached G_llm, and delegate to ``self.policy.loss``."""
        # Sample mixed closed-loop (K) and open-loop (K_hat) beliefs from the frozen WorldModel.
        sampled = self.world_model.sample_beliefs(                            # flattened batch of N belief states + actions/metadata
            batch,
            open_horizon=self.cfg.open_horizon,                               # rollout length for open-loop K_hat samples
            open_fraction=self.cfg.open_fraction,                             # fraction of open-loop vs closed-loop states
            samples_per_window=self.cfg.samples_per_window,                   # states sampled per dataset window
        )
        prompts = _sample_prompts(sampled.prompts, self._paraphrases, training=self.training)  # optional paraphrase augmentation
        G_llm, G_mask = self._encode_prompts_cached(prompts, device=sampled.K.device)          # (N, n_taps, L_max, text_dim), (N, L_max)

        # Assemble optional per-sample loss weights from AWR advantages and/or episode success filtering.
        weights: torch.Tensor | None = None                                   # None => unweighted average inside self.policy.loss
        extra_parts: dict[str, torch.Tensor] = {}                             # auxiliary scalar diagnostics for training logs
        if self.cfg.awr_alpha > 0.0:                                          # Stage-3b Advantage-Weighted Regression active
            weights, adv = self._compute_awr_weights(sampled.K, sampled.K_next, prompts)  # (N,) AWR weights and advantages
            extra_parts["awr_adv_mean"] = adv.detach().mean()                 # monitor mean 1-step advantage
            extra_parts["awr_weight_mean"] = weights.detach().mean()          # monitor mean weight for saturation / collapse

        if self.cfg.filter_success_only:                                      # mask out failed episodes (e.g. mixed online rollouts)
            succ_w = sampled.success.float()                                  # (N,) 1.0 for successful episodes, 0.0 for failures
            weights = succ_w if weights is None else weights * succ_w         # combine multiplicatively with AWR weights if active
            extra_parts["success_frac"] = succ_w.detach().mean()              # log fraction of retained successful samples

        # Delegate action-chunk loss computation to the swappable Policy plugin.
        loss, parts = self.policy.loss(                                       # scalar loss + policy-specific metric dict
            sampled.K,
            G_llm,
            G_mask,
            sampled.action,
            weights=weights,
        )
        out_parts = {**parts, **extra_parts, "open_frac": sampled.is_open.float().mean()}  # append open-loop mix ratio to logs
        return loss, out_parts

    # ---------------------------------------------------- framework contract

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        """Save only ``self.policy`` weights (frozen WM, encoder, and optional value_head are excluded)."""
        return {k: v for k, v in self.state_dict().items() if k.startswith("policy.")}  # exclude all frozen backbones from checkpoints

    def train_window(self) -> tuple[int, int]:
        """``(window_len, frameskip)`` requested by ``keeper/train.py``."""
        return self.cfg.window_len, self.cfg.frameskip                        # chunk count and control frameskip for WindowDataset

    def configure_optimizers(self) -> list[torch.optim.Optimizer]:
        """AdamW over ``self.policy`` parameters only (weight decay on linear/conv weights only)."""
        assert isinstance(self.policy, nn.Module)                             # Policy plugin must be an nn.Module to optimize
        # Collect weight tensor IDs of Linear/Conv layers so norms, biases, and embeddings skip weight decay.
        decay_ids = {                                                         # parameter object IDs eligible for weight decay
            id(mod.weight)
            for mod in self.policy.modules()
            if isinstance(mod, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d))
        }
        decay, no_decay = [], []                                              # separate AdamW param groups
        for p in self.policy.parameters():                                    # partition trainable policy parameters only
            if not p.requires_grad:                                           # skip any frozen sub-parameters inside the policy
                continue
            (decay if id(p) in decay_ids else no_decay).append(p)             # route matrix/kernel weights vs biases/norms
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
