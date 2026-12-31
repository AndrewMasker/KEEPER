# KEEPER — Architecture

> **Status: design draft (pre-code).** **KEEPER** (*Knowledge Estimation and Evaluation for Policy-guided Efficient Rollouts*) builds on the predict–correct latent belief filter from `K-WM` and turns it into a fast, language-conditioned System-1 controller for robotic manipulation. This document covers the architecture and test-time planning loop; training objectives, staged curriculum, and evaluation live in [keeper_training.md](keeper_training.md).

---

## 1. High-level overview

KEEPER splits robotic control into four modular parts with a strict boundary between **modeling the physical world** and **solving a task**:

1. **Knowledge estimation (world model — task-agnostic):** A predict–correct filter (**P**, **C**, **R**) maintains a persistent latent belief state **K** from multi-view cameras and robot proprioception. Neither **P**, **C**, nor **K** ever sees a task prompt, so the physical world model is completely independent of the task. Two decoders ground **K**: **D**\_prop predicts proprioception and **D**\_vis predicts frozen visual tokens from **SmolVLM-256M** (with frozen DINOv2 kept as a clean future ablation if needed).
2. **Policy (**π** — fast probabilistic action prior):** Given the current belief **K** and cached text features **G**\_llm (computed once per command by frozen SmolLM2-135M truncated at 50% depth), a lightweight action-chunking policy samples smooth, multimodal action chunks $a_t \sim \pi(\cdot \mid \mathbf{K}_t, \mathbf{G}_{\mathrm{llm}})$ aligned 1:1 with one **P** step.
3. **Evaluation (**V** — VLM-grounded progress/value head):** To score whether an imagined future state makes progress on the goal, **D**\_vis decodes **K** back into SmolVLM-256M's native visual-token space. A frozen **SmolVLM-256M** truncated at 50% depth (15 of 30 LLM layers) processes `[D_vis(K), goal_text]` into semantic hidden states **H**\_vlm, and a separate lightweight **Value Tower** uses a small set of learned value queries `q_val` to cross-attend into both **H**\_vlm and raw **K**, mix via self-attention, and project to a progress/value score (with optional multi-tower ensembling sharing one SmolVLM pass).
4. **Planning (receding-horizon MPC):** Every module (**P**, **C**, **π**, **V**) is architecturally independent of the planning horizon $H_{\mathrm{plan}}$. At each replan, **π** and **P** roll out $N$ closed-loop imagined futures for $H_{\mathrm{plan}}$ steps in parallel, **V** scores the terminal imagined states in a single batched pass, and the robot executes the first action chunk of the winning trajectory before **C** corrects **K** with the real observation that follows.

### How the pieces pipe together at runtime

One receding-horizon control cycle runs in four steps:

```text
Once per command:
  goal_text ──► Frozen SmolLM2-135M (15 layers) ──► cached G_llm

Every replan (at current belief K_t):
  1. Imagine (N candidates x H_plan steps, closed-loop in imagination):
       for tau = 0 .. H_plan - 1:
           a_tau ~ pi(K_hat_tau, G_llm)         # fast policy head on K_hat
           K_hat_{tau+1} = P(K_hat_tau, a_tau)  # unchanged K-WM predictor

  2. Evaluate (one batched pass over N terminal states):
       O_hat_vlm = unnorm(D_vis(K_hat_H))       # decode belief to SmolVLM token space
       H_vlm     = SmolVLM_trunc([O_hat_vlm, goal_text])
       scores    = ValueTower(K_hat_H, H_vlm)   # scalar score (or opt. ensemble mean - beta * std)

  3. Act:
       execute a_0 of the highest-scoring rollout on the robot

  4. Filter (real loop, no task prompt):
       K_hat_{t+1} = P(K_t, a_0)
       K_{t+1}     = C(K_hat_{t+1}, O_{t+1})    # update belief with real sensors
```

### Compute allocation by call frequency

KEEPER targets a fast System-1 controller for short, concrete tasks (~2–15 s). Each component's size matches how often it runs:

| Component | Called how often | Parameter scale | Why |
| --- | --- | --- | --- |
| Frozen SmolLM2-135M (15 layers, text) | **Once per command** | ~70M frozen | Zero inner-loop latency; gives **π** rich compositional language features |
| Frozen SmolVLM-256M vision + proj | **Once per real frame** | ~93M (SigLIP-B/16) | Produces compact 64 visual tokens (`d_vlm = 576`) per camera at control rate |
| **C** (with **R**) | **Once per real step** | Small (~5–15M) | Tracks real sensors into **K** |
| **P** and **π** | **$N \times H_{\mathrm{plan}}$ times per replan** | Small (~5–15M each) | Batched GPU rollouts stay in the single-digit milliseconds |
| **D**\_vis + Frozen SmolVLM-256M (15 layers) + Value Tower | **Once per replan** (batch $N$) | ~70M frozen + ~3–10M trainable | One batched prefill over $N$ terminal states gives open-vocab semantic evaluation |

### Core ideas

- **Strict world–task separation.** The world does not depend on the task. Keeping **P**, **C**, **R**, **D**\_prop, **D**\_vis, and **K** task-agnostic lets the world model pretrain on unlabeled play data, multi-task demonstrations, and failed rollouts alike.
- **Persistent belief across occlusions.** Carrying **K** forward through **P** and **C** tracks velocities, contact state, and temporarily occluded objects—things memoryless single-frame VLAs lose.
- **Decoded VLM visual grounding for zero-shot semantics.** Because **D**\_vis predicts SmolVLM-256M's exact projected visual tokens, `D_vis(K)` (and imagined `D_vis(K̂)`) land directly in SmolVLM's pretrained multimodal embedding space. The frozen VLM can interpret imagined futures from step 0 without fine-tuning or catastrophic forgetting.
- **Lossless raw **K** alongside compressed VLM features.** Compressed VLM visual tokens (64/cam) carry rich semantics ("red bowl behind mug") but can soften millimeter-level grasp geometry. Feeding raw **K** directly into both **π** and **V**'s Value Tower preserves fine physical state while still tapping VLM semantics.
- **On-manifold, horizon-agnostic planning via a probabilistic policy prior.** High-DoF robot action chunks break uninformed Gaussian CEM. Sampling closed-loop rollouts from a multimodal policy **π** keeps every candidate physically plausible and on **P**'s training support, while keeping all modules independent of the test-time planning horizon $H_{\mathrm{plan}}$.

---

## 2. Notation and time convention

### States, observations, and embeddings

| Symbol | Name | Shape (per batch item) | Role |
| --- | --- | --- | --- |
| **K**ₜ | Knowledge state | `(64, 256)` (`n_K=64, d_K=256`) | Persistent belief after seeing **O**ₜ, normalized on `K_norm`'s manifold |
| **K̂**ₜ₊₁ | Predicted knowledge state | `(64, 256)` | **P**'s prediction from **K**ₜ and aₜ before seeing **O**ₜ₊₁ |
| **Δ**ₜ₊₁ | Correction residual | `(64, 256)` | Pre-norm innovation output by **C** from **O**ₜ₊₁ |
| aₜ | Action chunk | `(4, 7)` (flat `28` for `frameskip=4`) | One **P**-step chunk of robot commands, uniform across **P** and **π** |
| **O**ₜ | Multimodal observation | Dict of sensors | Non-task-specific sensors at step *t*: multi-view SmolVLM tokens + proprioception |
| **O**ₜ^vlm | VLM visual tokens | `(n_cam, 64, 576)` | Frozen SmolVLM-256M vision + pixel-shuffle MLP tokens (64/cam) |
| **o**ₜ^prop | Proprioception | `(d_prop,)` | Normalized robot state (EE pose, gripper width, optionally joint angles) |
| **Z**ᵒᵇˢₜ₊₁, **Z**ᵍˡᵒᵇₜ₊₁ | Perception tokens | `(64, 256)`, `(n_glob, 256)` | Read out of **O**ₜ₊₁ by **R**; input to **C** only |
| g | Goal text | Token IDs `(L_g,)` | Short concrete natural-language command |
| **G**\_llm | Cached text features | `(L_g, 576)` | Frozen SmolLM2-135M layer-15 hidden states of g, computed once per command |
| **H**\_vlm | VLM semantic states | `(n_cam * 64 + L_g, 576)` | Frozen SmolVLM-256M layer-15 hidden states over `[D_vis(K), g]` |

### Models

| Symbol | Name | Signature | Trainable? |
| --- | --- | --- | --- |
| **P** | Prediction model | **K̂**ₜ₊₁ = P(**K**ₜ, aₜ) | Yes (Stage 1, 3a) |
| **R** | Perception readout | (**Z**ᵒᵇˢₜ₊₁, **Z**ᵍˡᵒᵇₜ₊₁, attn) = R(**K̂**ₜ₊₁, **O**ₜ₊₁) | Yes (Stage 1, 3a) |
| **C** | Correction model | (**K**ₜ₊₁, **Δ**ₜ₊₁, z) = C(**K̂**ₜ₊₁, **O**ₜ₊₁) | Yes (Stage 1, 3a) |
| **D**\_prop | Proprioception readout | **ô**ₜ^prop = D\_prop(**K**ₜ) | Yes (Stage 1, 3a) |
| **D**\_vis | Visual token decoder | **Ô**ₜ^vlm = D\_vis(**K**ₜ) | Yes (Stage 1, 3a) |
| **π** | Policy prior head | aₜ ~ π(· \| **K**ₜ, **G**\_llm) | Yes (Stage 2, 3b) |
| **V** | Value head (frozen SmolVLM + Value Tower) | vₜ = V(**K**ₜ, g) | Frozen VLM + trainable Value Tower (Stage 2, 3a) |

### Time, chunking, and horizon decoupling

KEEPER keeps `K-WM`'s RL/dataset time convention: each step runs **O**ₜ → **K**ₜ → aₜ (see, know, act).

```text
O_0 K_0 a_0 | O_1 K_1 a_1 | O_2 K_2 a_2 | ...

One filter step crosses a chunk boundary:
K_t ──P(·, a_t)──► K_hat_{t+1} ──C(·, O_{t+1})──► K_{t+1} = norm(K_hat_{t+1} + Delta_{t+1})
```

- **Uniform chunk length (`L_step = frameskip`):** One model step of **P** and one predicted chunk of **π** both span `frameskip` low-level control steps (`frameskip = 4`, i.e. 0.2 s/chunk at 20 Hz on LIBERO). Aligning **π**'s chunk length to **P**'s step size lets imagination loop cleanly without re-slicing or re-packing actions.
- **Horizon-independent architecture:** Neither **P**, **C**, **π**, nor **V** hardcodes a planning horizon. `open_horizon` (training rollout depth) and `plan_horizon` ($H_{\mathrm{plan}}$, test-time rollout depth) are decoupled runtime choices: **π** only ever sees a single state **K** and outputs one chunk, and $H_{\mathrm{plan}}$ can be scaled freely at test time subject only to compute and **P**'s open-loop accuracy.
- **Replanning cadence:** At each replan, the planner rolls out $N$ candidates for $H_{\mathrm{plan}}$ chunks, executes the first chunk a₀ (all 4 low-level commands), and steps **P** + **C** on the executed chunk and resulting observation before replanning.

---

## 3. Subsystem details (coarse to fine)

All trainable transformer stacks (**P**, **C**, **D**\_prop, **D**\_vis, **π**'s conditioning/velocity blocks, and **V**'s Value Tower) share the same pre-norm building blocks from `K-WM` (`MultiHeadAttention` with fused SDPA and optional per-head QK-Norm, `TransformerMLP`, `TransformerBlock`, `Transformer` with trailing LayerNorm).

### 3.1 Knowledge state **K**

**K** consists of `n_K = 64` continuous tokens in $\mathbb{R}^{d_K}$ (`d_K = 256`):

$$
\mathbf{K}_t = \big(\mathbf{k}_t^1, \dots, \mathbf{k}_t^{n_K}\big), \qquad \mathbf{k}_t^i \in \mathbb{R}^{d_K}
$$

- **Learned initial slot embeddings & input-side `slot_emb` (indexed **K**):** Unlike `K-WM`'s `torch.randn` unordered-set initialization, KEEPER initializes each episode from a learned parameter table `K_init` of shape `(1, 64, 256)` projected onto `K_norm`, then applies **C** `init_belief_steps` times on **O**₀ (no **P** step precedes **O**₀).
  - *Why:* Eliminates random-start variance across episodes, breaks symmetry deterministically from step 0, and lets slots specialize naturally by role (e.g., robot kinematics, third-person workspace regions, wrist-view contact details).
  - *Long-horizon slot anchoring:* Because real-robot deployment keeps **K** online far longer than any training window, a learned `slot_emb` `(1, 64, 256)` (zero weight decay) is added to **K** at the **transformer input** of every **P** and **C** call (and to **R**'s query input `K_hat + slot_emb`)—**never** inside the residual skip before `K_norm`. This keeps slot identity anchored indefinitely without forcing **K** to burn capacity self-maintaining its slot index and without breaking `norm(K + 0) = K` at initialization.
  - *Slot identity over time:* Both **P** and **C** update each slot *i* in place, so slot *i* of **K̂**ₜ₊₁ and slot *i* of **K**ₜ₊₁ always pair without matching.
- **Idempotent, parameter-free normalization (`K_norm`):** Every update by **P** and **C** ends with a parameter-free per-token norm (`"rmsnorm"`, `"layernorm"`, or `"sphericalnorm"`, default `"rmsnorm"` with `eps=1e-6` so bf16 and fp32 match).
  - *Why:* Prevents norm drift over open-loop rollouts, fixes the scale of token distances, and—because `K_norm` has no learned affine scale/shift and **P**/**C** end with zero-initialized residual projections—guarantees `norm(K + 0) = K` strictly at initialization ("nothing changes" is the exact identity).
  - Under `"sphericalnorm"`, per-coordinate scale shrinks by $1/\sqrt{d_K}$ relative to `"rmsnorm"`/`"layernorm"`; train-time noise $\sigma$, variance floor $\gamma_{\mathrm{var}}$, and distance floor $\tau$ scale automatically via the same `K_coord_scale` helpers as `K-WM`.

### 3.2 Frozen multimodal encoders

All raw sensor encoders stay frozen during all training stages:

1. **VLM visual encoder + projector (`SmolVLM-256M-Instruct`):**
   - Each camera frame passes through SmolVLM-256M's frozen 93M SigLIP-B/16 vision tower, pixel-shuffle compression, and frozen multimodal MLP projector.
   - Output per camera: **64 visual tokens** `(64, 576)` living directly in SmolLM2-135M's native input embedding space (`d_vlm = 576`).
   - For two cameras (`agentview` + `eye_in_hand`), this yields 128 visual tokens total—compact enough for full-token `D_vis` decoding (no patch subsampling needed) and fast batched SmolVLM scoring during planning.
   - *(Future ablation: a parallel frozen DINOv2 ViT-S/14 geometric stream can be concatenated into **R** and decoded as a separate head slice in **D**\_vis if wrist-cam object pose probes show a fine-geometry gap, without touching **P**, **C**, **π**, or **V**.)*
2. **Frozen text encoder (same SmolLM2-135M backbone, 50% depth):**
   - Runs **once per command** on the tokenized goal string $g$, extracting hidden states **G**\_llm `(L_g, 576)` at layer $L_{\mathrm{cut}} = 15$ (50% of SmolLM2-135M's 30 layers, matching **V**'s truncation depth).
   - Keeping the full token sequence preserves word order, attribute bindings (*"red bowl on left plate"*), and spatial prepositions even under causal attention.

### 3.3 Prediction model **P**

**P** imagines one chunk step forward from **K**ₜ and candidate action chunk aₜ with no observations:

$$
\hat{\mathbf{K}}^{\mathrm{mean}}_{t+1} = \mathrm{norm}\!\big(\mathbf{K}_t + \Delta_P(\mathbf{K}_t, a_t)\big), \qquad \hat{\mathbf{K}}_{t+1} = \mathrm{norm}\!\big(\hat{\mathbf{K}}^{\mathrm{mean}}_{t+1} + \sigma_P\,\boldsymbol{\epsilon}\big)
$$

1. **Action embedding:** `Vec2TokensEmbedding` maps the flattened normalized action chunk `a_t` `(B, frameskip * d_a)` (`28` for `frameskip = 4, d_a = 7`) via a bias-free linear layer into `n_A` action tokens of width `d_K`, adding a learned per-token embedding `mod_emb`.
2. **Joint self-attention:** Concatenate `[K_t + slot_emb, A_t]` (`n_K + n_A` tokens) and pass through a pre-norm `Transformer` (`predictor.depth` blocks, per-head QK-Norm, trailing LayerNorm).
3. **Zero-initialized residual, norm, and train-time noise:** Slice the `n_K` knowledge rows, apply zero-initialized `out_proj` to produce $\Delta_P$, add to the raw **K**ₜ (without `slot_emb`), and apply `K_norm` to obtain the noiseless on-manifold mean $\hat{\mathbf{K}}^{\mathrm{mean}}_{t+1}$. In `train()` mode when `predictor.noise_scale > 0`, add isotropic Gaussian noise $\sigma_P \boldsymbol{\epsilon}$ and re-apply `K_norm`. Normalizing *before* adding noise prevents radial inflation of $\Delta_P$ from shrinking the effective noise scale. In `eval()` mode (and during planning), **P** is deterministic.

### 3.4 Multi-view perception readout **R** and correction model **C**

**C** updates **P**'s prediction **K̂**ₜ₊₁ using the real observation **O**ₜ₊₁ that followed the executed action:

$$
(\mathbf{Z}^{\mathrm{obs}}_{t+1}, \mathbf{Z}^{\mathrm{glob}}_{t+1}) = \mathcal{R}(\hat{\mathbf{K}}_{t+1}, \mathbf{O}_{t+1}), \qquad \mathbf{K}^{\mathrm{mean}}_{t+1} = \mathrm{norm}\!\big(\hat{\mathbf{K}}_{t+1} + \boldsymbol{\Delta}_{t+1}\big), \qquad \mathbf{K}_{t+1} = \mathrm{norm}\!\big(\mathbf{K}^{\mathrm{mean}}_{t+1} + \sigma_C\,\boldsymbol{\epsilon}\big)
$$

**Stage 1 — Multi-view perception readout **R**:**
1. **Embed every available modality to shared width `d_obs`:**
   - *VLM visual tokens (per camera $c$):* bias-free projection `576 -> d_obs` + 2D sin-cos `PatchPositionEmbedding` (8×8 grid for 64 tokens) + learned camera embedding `cam_emb[c]` + modality embedding `mod_vlm`.
   - *Proprioception:* `Vec2TokensEmbedding` splits normalized `obs["proprio"]` into `n_proprio` tokens of width `d_obs`, each with its own learned `mod_emb`.
   - Concatenate all present sensor tokens into keys/values `(B, N_obs, d_obs)`. Missing cameras are simply omitted from the concatenation.
2. **Query with predicted belief + globals:** Concatenate `K_hat_{t+1} + slot_emb` `(B, n_K, d_K)` with `n_glob` learned global queries `x_q_glob` (which catch unexpected objects or events no knowledge slot asked for).
3. **One cross-attention layer:** Single pre-norm `MultiHeadAttention` (`d_x_q = d_K`, `d_x_kv = d_obs`, optional QK-Norm, no self-attention among queries, no residual added to **K̂**). Split into `z_obs` `(B, n_K, d_K)` and `z_glob` `(B, n_glob, d_K)` and apply `K_norm` (`z_norm`) to both.

**Stage 2 — Correction head (**C**):**
1. Pair each $(\hat{\mathbf{k}}^i, \mathbf{z}_{\mathrm{obs}}^i)$ along the feature axis (`2 * d_K`), project back to `d_K` via `pair_proj`, and add `slot_emb` at the transformer input.
2. Add `glob_emb` to `z_glob`, concatenate `[K_pairs + slot_emb, glob_tokens]` (`n_K + n_glob` tokens), and run a pre-norm self-attention `Transformer` (`corrector.depth` blocks, trailing LayerNorm).
3. Slice the `n_K` knowledge rows, apply zero-initialized `out_proj` to get pre-norm residual **Δ**ₜ₊₁, normalize $\mathbf{K}^{\mathrm{mean}}_{t+1} = \mathrm{norm}(\hat{\mathbf{K}}_{t+1} + \boldsymbol{\Delta}_{t+1})$ (raw **K̂**ₜ₊₁ skip, without `slot_emb`), and in `train()` mode add manifold noise $\sigma_C \boldsymbol{\epsilon}$ and re-normalize.

- **Information price via manifold noise:** Adding Gaussian noise *after* normalizing $\mathbf{K}^{\mathrm{mean}}_{t+1}$ turns the squared distance $d(\hat{\mathbf{K}}, \mathbf{K}^{\mathrm{mean}})$ into a Gaussian KL scaled by $2\sigma_C^2$, stopping **C** from smuggling arbitrarily dense unpredictable detail in tiny displacements.
- **Action-free **C** in v1:** **C** does not take aₜ directly (`C(K̂, O)`), encouraging **K̂** to retain any action-relevant memory needed to interpret the incoming observation. Passing aₜ into **C** remains an explicit ablation if contact/stiffness inference later benefits from it.
- **Missing observations:** If a sensor packet drops on a real robot, **P**'s prediction stands directly ($\mathbf{K}_{t+1} = \hat{\mathbf{K}}_{t+1}$).

### 3.5 Grounding decoders (`D_prop` and `D_vis`)

Both decoders are strictly task-agnostic and ground **K** in physical observations:

1. **Proprioception readout **D**\_prop (`ProprioReadout`):**
   - A learned query (or small query set) cross-attends into **K** through a shallow pre-norm `Transformer` and linear head to predict normalized `obs["proprio"]` `(B, d_prop)`.
2. **Multi-view visual token decoder **D**\_vis (`MultiViewDecoder`):**
   - **Queries:** For each camera $c$ and spatial token index $p \in \{0, \dots, 63\}$, form query `pos_emb(p) + cam_emb[c]` of width `d_dec`. All 64 tokens per camera (128 total for 2 cameras) are decoded every step during both training and planning—no patch subsampling needed.
   - **Cross-attention stack:** Pre-norm cross-attention `Transformer` (`decoder.depth` blocks into `x_kv = K`, no self-attention among queries, trailing LayerNorm) followed by a linear head predicting `(B, n_cam * 64, 576)`.
   - **Scale fidelity for frozen SmolVLM (critical):** Because `D_vis(K)` feeds directly into a *frozen* SmolVLM-256M inside **V**, its output distribution must match SmolVLM's exact projector output scale—not an arbitrary per-token LayerNorm scale. During training, **D**\_vis predicts targets standardized by fixed dataset per-channel (or scalar) mean/std $(\mu_{\mathrm{vlm}}, \sigma_{\mathrm{vlm}})$ so MSE starts near $O(1)$, and **un-standardizes** via $\hat{\mathbf{O}}^{\mathrm{vlm}} = \hat{\mathbf{O}}^{\mathrm{std}} \cdot \sigma_{\mathrm{vlm}} + \mu_{\mathrm{vlm}}$ before feeding into SmolVLM.

### 3.6 Policy prior head (**π**)

**π** maps the current belief **K**ₜ and cached LLM text features **G**\_llm to a multimodal distribution over one **P**-step action chunk aₜ $\in \mathbb{R}^{4 \times d_a}$ (`L_step = frameskip = 4`) using **Conditional Flow Matching** (following $\pi_0$ / Diffusion Policy):

1. **Task-conditioned belief readout (computed once per state **K**ₜ):**
   - Project cached text tokens once per command: $\tilde{\mathbf{G}} = \mathrm{Proj}(\mathbf{G}_{\mathrm{llm}}) \in \mathbb{R}^{L_g \times d_\pi}$ (shallow linear + LayerNorm to preserve pretrained text geometry).
   - Concatenate $n_{q,\pi}$ learned policy readout tokens (e.g. 8–16 tokens) with $\tilde{\mathbf{G}}$, and run `policy.readout_depth` (2–4) lightweight transformer blocks that **self-attend** across `[q_pi, G_tilde]` and **cross-attend into Kₜ**.
   - Retain the readout tokens `c_pi` `(B, n_q_pi, d_pi)` as the compact conditioning context for flow denoising. Because `c_pi` does not depend on flow time $s$, this readout runs **once** per imagined state—not inside the ODE loop.
2. **Flow-matching action expert (small velocity network):**
   - **Noisy action tokens:** Embed each step of the interpolated chunk $a^{(s)} \in \mathbb{R}^{4 \times d_a}$ to width $d_\pi$ with a sinusoidal step positional encoding, plus a sinusoidal embedding of flow time $s \in [0, 1]$ (via AdaLN-Zero / FiLM or a time token).
   - **Velocity network $v_\theta(a^{(s)}, s \mid c_\pi)$:** Small 3–4 layer transformer (self-attention over the `L_step = 4` action tokens + cross-attention into `c_pi`, ~3–10M parameters) outputting the predicted velocity $\hat{v} \in \mathbb{R}^{4 \times d_a}$.
   - **Sampling at inference / planning:** Draw $\epsilon \sim \mathcal{N}(0, I)$ of shape `(B, 4, d_a)` and integrate from $s = 0$ to $s = 1$ with $K_{\mathrm{ode}} = 4\text{--}8$ Euler steps:

     $$
     a^{(s + \Delta s)} = a^{(s)} + \Delta s \cdot v_\theta\!\big(a^{(s)}, s \mid c_\pi\big), \qquad a^{(0)} = \boldsymbol{\epsilon}, \qquad \Delta s = \frac{1}{K_{\mathrm{ode}}}
     $$

- *Why flow matching over a single Gaussian:* Robot manipulation trajectories are multimodal (e.g. approaching a mug handle from left vs. right); a single Gaussian blurs modes, whereas flow matching captures sharp, smooth trajectories in 4–8 cheap steps and exposes $\epsilon$ for latent-noise planning.

### 3.7 VLM-grounded value head (**V**)

**V** separates **semantic interpretation** (frozen VLM) from **precise physical progress scoring** (trainable Value Tower), keeping SmolVLM-256M untouched so internet-scale semantics cannot overfit away on small robot datasets:

1. **Decode belief to VLM visual tokens:**
   - Run **D**\_vis(**K**) and un-standardize to SmolVLM-256M's exact projector output scale: $\hat{\mathbf{O}}^{\mathrm{vlm}}$ of shape `(B, n_cam * 64, 576)`.
2. **Frozen truncated SmolVLM-256M pass (50% depth):**
   - Assemble the sequence in SmolVLM's native chat/media token layout with **decoded visual tokens first and goal text second**:
     `[media_prefix, O_hat_cam1, media_sep, O_hat_cam2, media_suffix, goal_text_tokens]`
   - *Why visual-first:* SmolLM2-135M uses causal attention. Placing the decoded visual tokens before the goal text guarantees that every text token's hidden state has attended over all decoded camera views.
   - Run the first $L_{\mathrm{cut}} = 15$ of SmolLM2-135M's 30 layers (50% depth, skipping the upper 15 layers and LM head) to obtain **H**\_vlm `(B, L_seq, 576)`.
3. **Lightweight Value Tower (Perceiver-style readout):**
   - **Key/value pool:** Project **H**\_vlm (`576 -> d_V`) + learned modality embedding `mod_vlm`, and project **K** (`256 -> d_V`) + learned modality embedding `mod_K`, then concatenate into one shared read-only memory `[H_vlm_proj, K_proj]`. *(Variant: separate sequential cross-attention into **H**\_vlm and **K** per block.)*
   - **Query stack:** Start from a small set of $n_{q,V}$ learned value queries `q_val` (e.g. 4–8 tokens of width `d_V`). Run `value.depth` (2–4) lightweight transformer blocks where `q_val` **cross-attends into `[H_vlm_proj, K_proj]`** (pulling both semantic goal progress from SmolVLM and exact physical/contact state from **K**), then **self-attends** across the $n_{q,V}$ queries and passes through an MLP.
   - **Distributional HL-Gauss output head:** Pool `q_val` (mean or flatten) through a small MLP outputting logits $z \in \mathbb{R}^{B_V}$ over $B_V = 51$ uniform bins spanning $[0, 1]$ with centers $c_0, \dots, c_{B_V - 1}$. At inference, the scalar value is the expected value $\hat{v} = \sum_{j} \mathrm{softmax}(z)_j \, c_j \in [0, 1]$.
   - *Why queries-only on the query side:* Keeping **K** read-only in the key/value pool avoids updating all `n_K` tokens every layer only to discard them—cutting Value Tower FLOPs by ~10× and matching `K-WM`'s `ProprioReadout` / Perceiver IO readout pattern.
4. **Optional multi-tower ensembling (`n_ensemble`, default `1`):**
   - By default, **V** uses a single Value Tower (`n_ensemble = 1`) and scores candidates directly with $V(\hat{\mathbf{K}}_{H_{\mathrm{plan}}}, g)$.
   - When `n_ensemble > 1` (e.g. $M = 3\text{--}5$), independently initialized Value Towers run in parallel on top of the **same single** frozen SmolVLM pass (**H**\_vlm) at negligible extra cost, scoring conservatively to guard against planner exploitation:

     $$
     S(\hat{\mathbf{K}}_{H_{\mathrm{plan}}}, g) = \mu_V(\hat{\mathbf{K}}_{H_{\mathrm{plan}}}, g) - \beta \cdot \sigma_V(\hat{\mathbf{K}}_{H_{\mathrm{plan}}}, g)
     $$

### 3.8 Planner (receding-horizon MPC)

Initial planning uses **simple rollout ranking** (one pass of closed-loop policy rollouts scored by **V**), keeping latency low and candidates strictly on **π**'s support. Iterative **CEM** refinement is left as a future extension once the ranking loop and failure-trained **V** are validated.

#### Initial planner: simple ranking over closed-loop imagined rollouts

1. Expand current belief **K**ₜ into $N$ parallel rollouts (e.g. $N = 16\text{--}64$).
2. For $\tau = 0, \dots, H_{\mathrm{plan}} - 1$ (any runtime horizon $H_{\mathrm{plan}}$):
   - Draw fresh flow noise $\epsilon_\tau^{(i)} \sim \mathcal{N}(0, I)$ and sample $a_\tau^{(i)} = f_\pi(\hat{\mathbf{K}}_\tau^{(i)}, \mathbf{G}_{\mathrm{llm}}, \epsilon_\tau^{(i)})$.
   - Step the predictor: $\hat{\mathbf{K}}_{\tau+1}^{(i)} = \mathcal{P}(\hat{\mathbf{K}}_\tau^{(i)}, a_\tau^{(i)})$.
3. Score all $N$ terminal states $\hat{\mathbf{K}}_{H_{\mathrm{plan}}}^{(i)}$ in **one batched call** to **V** (one `D_vis` call + one truncated SmolVLM prefill + Value Tower, or optional ensemble).
4. Rank the $N$ rollouts by their score $S(\hat{\mathbf{K}}_{H_{\mathrm{plan}}}^{(i)}, g)$, pick the top-ranked rollout $i^* = \arg\max_i S(\hat{\mathbf{K}}_{H_{\mathrm{plan}}}^{(i)}, g)$, and execute its first chunk $a_0^{(i^*)}$.
   - *Why simple ranking first:* Runs SmolVLM only **once** per replan, avoids mode-averaging incompatible trajectories (e.g. going left vs. right around an obstacle), stays strictly on **π**'s action manifold, and gives clean test-time scaling curves over both sample count $N$ ($N = 1$ reduces identically to raw **π**) and horizon $H_{\mathrm{plan}}$.

#### Future extension: iterative CEM refinement

- If simple ranking hits a ceiling because **π** rarely draws the exact recovery trajectory needed, the same rollout engine can be extended with multi-iteration **CEM**—most cleanly as **latent-noise CEM** over the flow noise $\boldsymbol{\epsilon}_{0..H_{\mathrm{plan}}-1} \in \mathbb{R}^{H_{\mathrm{plan}} \times 4 \times d_a}$:
  - Iteration 0 draws $\epsilon \sim \mathcal{N}(0, I)$ (identical to simple ranking).
  - Subsequent iterations refit $(\mu_\epsilon, \sigma_\epsilon)$ to the top-`topk` elite latents (with a mild pull toward $\mathcal{N}(0, I)$ so refined candidates stay inside the flow model's support rather than exploiting **P** or **V**).
- Because each CEM iteration requires another batched SmolVLM pass, this is deferred until after simple ranking is working and **V** is calibrated on real failure rollouts.

---

## 4. Embodiment and sensor modularity (future scaling)

The initial proof of concept targets a single embodiment (Franka Panda in LIBERO, 2 cameras, 7-D `OSC_POSE` relative EE deltas). Keeping cross-embodiment seams clean from day 1 requires almost no extra complexity:

- **Shared across all robots:** **K**, **P**'s transformer, **C**'s transformer, **D**\_vis's transformer, frozen SmolVLM-256M, and the entire Value head **V**.
- **Embodiment seam (lightweight I/O layers only):**
  - *Cameras:* Fixed role slots (`ext_1`, `ext_2`, `wrist_l`, `wrist_r`) with per-slot `cam_emb`; missing views omitted from **R** and masked out of SmolVLM.
  - *Proprioception & actions:* Normalized vectors entering/leaving `Vec2TokensEmbedding`, **D**\_prop, and **π**'s input/output projections—easily swapped to joint-space targets (e.g. SO-100 / ALOHA), per-embodiment MLP adapters (GR00T/HPT style), or zero-padded vectors ($\pi_0$ style) without touching the core model.
  - *Control frequency:* Match `frameskip` per dataset to a consistent wall-clock duration $\Delta t \approx 0.2\text{ s}$ per **P** step.

---

## 5. Planned v1 ablations and future extensions

All core v1 architectural decisions are settled above. Planned ablations once the v1 baseline runs:

1. **SmolVLM scale & depth:** Compare `SmolVLM-256M` at 50% depth (`L_cut = 15`) against 75% depth or `SmolVLM-500M`.
2. **Geometric vision stream:** Add frozen DINOv2 ViT-S/14 alongside SmolVLM-256M if wrist-camera object pose probes or grasp accuracy show a fine-geometry gap.
3. **Action input to **C**:** Compare default action-free `C(K̂, O)` against passing aₜ into **C** for contact-rich manipulation.
4. **Multi-tower Value ensemble & iterative CEM:** Enable `n_ensemble = 3–5` (sharing one SmolVLM pass) and latent-noise CEM refinement if simple ranking saturates on long-horizon tasks.
