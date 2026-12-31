# KEEPER — Training, Rollout Stability, and Evaluation

> **Status: design draft (pre-code).** This document covers how **KEEPER** (*Knowledge Estimation and Evaluation for Policy-guided Efficient Rollouts*) is trained, stabilized, and evaluated—starting with a single-embodiment LIBERO proof of concept. The architecture and test-time planning loop live in [keeper_architecture.md](keeper_architecture.md).

---

## 1. High-level training strategy

KEEPER trains in **three staged phases** so each capability—world dynamics, language-conditioned control/scoring, and failure-aware online improvement—can be verified before adding the next:

| Stage | Trainable modules | Frozen modules | Data | Purpose |
| --- | --- | --- | --- | --- |
| **Stage 1** | **P**, **C** (with **R**), **D**\_prop, **D**\_vis, `K_init` | SmolVLM-256M vision+proj | LIBERO-90 (unlabeled) | Learn general 3D manipulation dynamics and VLM-aligned visual decoding |
| **Stage 2** | **π**, **V** Value Tower | Entire Stage-1 WM + SmolVLM-256M | All 4 LIBERO target suites (40 tasks) + cross-task negatives | Validate whether frozen **K** supports diverse multi-suite control and progress scoring |
| **Stage 3a** | **V** Value Tower, plus **P** / **C** / **D**\_prop / **D**\_vis | SmolVLM-256M, **π** | Mixed demos + online rollout buffer (success + failure) | Eliminate $V$ planner exploitation on failures; teach **P** off-expert / collision physics |
| **Stage 3b** | **π** | WM + **V** + SmolLM2-135M | Planner-executed rollouts / advantage-weighted buffer | Distill planning gains back into a tighter, stronger policy prior |

### Why stage it this way?

- **Fast, isolated debugging:** Freezing the Stage-1 world model during Stage 2 lets you iterate on **π**, **V**, and planner hyperparameters in minutes (you can even pre-cache or stream **K** under `no_grad`), and directly tests the core hypothesis that task-agnostic **K** holds enough geometry and semantics for control.
- **No reward-hacking early:** Separating Stage 2 (offline imitation + progress initialization) from Stage 3a (real failure rollouts) ensures **π** can already reach objects before online collection starts, while preventing Stage-2 progress regression from masquerading as a failure-proof value function.
- **Safe RL without unstable policy gradients:** Stage 3b improves **π** through AlphaZero-style Expert Iteration / advantage-weighted flow matching rather than raw PPO/SAC on a flow-matching head, keeping **π** multimodal and stable.

---

## 2. Proof-of-concept benchmark and data pipeline

### Benchmark: single-embodiment LIBERO (Franka Panda)

- **Simulator:** MuJoCo + `robosuite` (pin `mujoco < 3.4` to avoid a known LIBERO initial-state regression).
- **Camera views:** `agentview` (3rd-person) and `robot0_eye_in_hand` (wrist), resized to SmolVLM-256M's vision input resolution and encoded offline into cached visual tokens `(T, 2, 64, 576)` for fast Stage-1/2 window loading.
- **Proprioception (`obs["proprio"]`):** `ee_pos` (3) + `ee_ori` (axis-angle or Rot6D) + `gripper_states` (2), optionally concatenated with 7-DoF `joint_states` so **P** knows elbow/link configuration in the 3rd-person view.
- **Action space & chunking:** Native 7-D `OSC_POSE` relative end-effector delta + gripper (`[dx, dy, dz, ax, ay, az, gripper]`), chunked at uniform `frameskip = L_step = 4` (0.2 s per **P** step and per **π** chunk at 20 Hz).
- **Suites & splits:**
  - *World-model pretraining corpus (Stage 1):* **LIBERO-90** (90 tasks × 50 demos = 4,500 trajectories), stripped of language labels.
  - *Target training & evaluation suites (Stage 2 & 3):* All four LIBERO evaluation suites trained together—**LIBERO-Spatial**, **LIBERO-Object**, **LIBERO-Goal**, and **LIBERO-10 (`LIBERO-Long`)** (40 tasks × 50 demos = 2,000 trajectories)—to maximize policy and value diversity, reporting per-suite scores (with **LIBERO-10** as the headline planning suite and optional low-demo 5–10 demos/task ablations).

### Units and normalization at boundaries

Every boundary conversion is defined once in the dataset stats module (never scattered across models):

| Quantity | Dataset / Env units | Model units | Notes |
| --- | --- | --- | --- |
| Actions $a$ | `OSC_POSE` env commands in `[-1, 1]` | Quantile-normalized (`q01`/`q99` → `[-1, 1]`, clipped to `[-1.5, 1.5]`), chunked `(4, 7)` | Binary gripper maps `-1 -> -1`, `+1 -> +1` automatically; stats frozen after Stage 1 |
| Proprioception `o_prop` | Meters, radians / Rot6D, gripper width | Z-scored per dimension | Shared between **R** and **D**\_prop |
| VLM visual tokens `O_vlm` | Raw frozen SmolVLM-256M projector outputs (`576`-d) | Standardized by fixed $(\mu_{\mathrm{vlm}}, \sigma_{\mathrm{vlm}})$ for MSE loss | **Must be un-standardized** back to raw projector scale before feeding `D_vis(K)` into frozen SmolVLM |

---

## 3. Stage 1 — Task-agnostic world model pretraining

Stage 1 builds on `K-WM`'s two-stage filter pass over windows of `window_len` chunk steps (`T` frames spaced by `frameskip` env steps), backpropagating through the whole window. Every window starts fresh from `K_init` refined by `init_belief_steps` applications of **C** on **O**₀.

### Loss taxonomy: `(init | closed | open) × (pred | corr)`

In `kwm_patch`, visual grounding was predictive (**K̂**) while proprioception was posterior (**K**), and open-loop terms mixed `rec` and `roll` labels. KEEPER replaces that with one symmetric naming scheme across every grounding modality (`viz`, `prop`, or future modalities):

- **Loop / stage (`init` vs. `closed` vs. `open`):**
  - `init` — initial belief **K**₀ after `init_belief_steps` passes of **C** on **O**₀ (no **P** step exists yet, so `init` is always `corr`).
  - `closed` — single-step closed-loop transitions (`t = 1 .. T - 1`), which yield both a predicted state **K̂**ₜ (`pred`) and a corrected state **K**ₜ (`corr`).
  - `open` — multi-step open-loop rollouts of **P** alone from live starting states **K**ₛ (no **C** steps occur during the rollout, so `open` is always `pred`).
- **State evaluated (`pred` vs. `corr`):**
  - `pred` — evaluated on **K̂** (predicted by **P** *before* seeing **O**ₜ).
  - `corr` — evaluated on **K** (corrected by **C** *after* seeing **O**ₜ).

Every observation-grounding term therefore has the uniform form `L_<loop>_<state>_<mod>`:

| Loop × State | Evaluated on | `viz` (`D_vis`) | `prop` (`D_prop`) | Default active? |
| --- | --- | --- | --- | --- |
| `init_corr` | **K**₀ (`K_closed[0]`) | `L_init_corr_viz` | `L_init_corr_prop` | **On** (grounds frame 0 directly in **C**/**R**/`K_init`) |
| `closed_pred` | **K̂**₁..**K̂**ₜ₋₁ (`K_hat_closed`) | `L_closed_pred_viz` | `L_closed_pred_prop` | **On** (one-step predictive grounding on both modalities) |
| `closed_corr` | **K**₁..**K**ₜ₋₁ (`K_closed[1:]`) | `L_closed_corr_viz` | `L_closed_corr_prop` | **Off (`0.0`)** *(optional posterior ablation)* |
| `open_pred` | **K̂**\_open (`K_open`, live start **K**ₛ) | `L_open_pred_viz` | `L_open_pred_prop` | **On** (multi-step rollout grounding; backprops into **P** and **K**ₛ) |

Filter-consistency losses follow the same `closed` / `open` split (`L_closed_dyn`, `L_closed_rep`, `L_open_match`), alongside the collapse backstop `L_var`.

### Objective

$$
\mathcal{L}_{\mathrm{WM}} = \mathcal{L}_{\mathrm{filter}} + \mathcal{L}_{\mathrm{ground}}(\mathrm{viz}) + \mathcal{L}_{\mathrm{ground}}(\mathrm{prop})
$$

$$
\mathcal{L}_{\mathrm{filter}} = \lambda_{\mathrm{closed\_dyn}}\mathcal{L}_{\mathrm{closed\_dyn}} + \lambda_{\mathrm{closed\_rep}}\mathcal{L}_{\mathrm{closed\_rep}} + \lambda_{\mathrm{open\_match}}\mathcal{L}_{\mathrm{open\_match}} + \lambda_{\mathrm{var}}\mathcal{L}_{\mathrm{var}}
$$

$$
\mathcal{L}_{\mathrm{ground}}(m) = \lambda_{\mathrm{init\_corr}\_m}\mathcal{L}_{\mathrm{init\_corr}\_m} + \lambda_{\mathrm{closed\_pred}\_m}\mathcal{L}_{\mathrm{closed\_pred}\_m} + \lambda_{\mathrm{closed\_corr}\_m}\mathcal{L}_{\mathrm{closed\_corr}\_m} + \lambda_{\mathrm{open\_pred}\_m}\mathcal{L}_{\mathrm{open\_pred}\_m}
$$

*(By default $\lambda_{\mathrm{closed\_corr\_viz}} = \lambda_{\mathrm{closed\_corr\_prop}} = 0$.)*

#### Paired token distance and KL-like balancing

Because **P** and **C** update each slot *i* in place, paired token distance is the float32 mean squared difference averaged over slots and features:

$$
d(\hat{\mathbf{K}}, \mathbf{K}) = \frac{1}{n_K\, d_K} \sum_{i=1}^{n_K} \|\hat{\mathbf{k}}^i - \mathbf{k}^i\|^2
$$

Computed against **C**'s **noiseless corrected mean** $\mathbf{K}^{\mathrm{mean}}_{t+1} = \mathrm{norm}(\hat{\mathbf{K}}_{t+1} + \boldsymbol{\Delta}_{t+1})$ while the noisy sample **K**ₜ₊₁ flows forward into subsequent steps and readouts:

$$
\mathcal{L}_{\mathrm{closed\_dyn}} = \mathrm{mean}\!\Big(\max\big(\tau,\; d(\hat{\mathbf{K}}_{t+1},\; \mathrm{sg}(\mathbf{K}^{\mathrm{mean}}_{t+1}))\big)\Big)
$$

$$
\mathcal{L}_{\mathrm{closed\_rep}} = \mathrm{mean}\!\Big(\max\big(\tau,\; d(\mathrm{sg}(\hat{\mathbf{K}}_{t+1}),\; \mathrm{norm}(\mathrm{sg}(\hat{\mathbf{K}}_{t+1}) + \boldsymbol{\Delta}_{t+1}))\big)\Big)
$$

Detaching **K̂** inside **C**'s residual skip in $\mathcal{L}_{\mathrm{closed\_rep}}$ keeps the value identical to $d_{\mathrm{dyn}}$ while preventing the skip connection from sending an opposing gradient back into **P**. The per-step free-distance floor $\tau$ prevents quiet frames from zeroing gradients on contact frames.

#### All Stage-1 loss terms

| Term | Compares | Role |
| --- | --- | --- |
| `L_closed_dyn` | `K_hat_closed` vs. `sg(K_mean[1:T])`, floored at $\tau$ | Trains **P** to anticipate **C** |
| `L_closed_rep` | `sg(K_hat_closed)` vs. `norm(sg(K_hat_closed) + delta_K)`, floored at $\tau$ | Prices **C**'s corrections so **C** does not encode unpredictable noise |
| `L_open_match` | Open-loop **P** rollouts `K_open` (live start **K**ₛ) vs. `sg(K_mean)` | Grounds multi-step open-loop **P** rollouts and trains **C** at step *s* to produce rollout-ready beliefs (future targets `K_mean` stay detached so future **C** is not pulled toward **P**) |
| `L_var` | Across-batch std of `K_closed` and `z_obs` against $\gamma_{\mathrm{var}}$ | Backstop against constant perception or knowledge slots |
| `L_init_corr_viz` | **D**\_vis(`K_closed[0]`) vs. standardized `O_vlm[0]` | Direct visual grounding on **K**₀ so **C**, **R**, and `K_init` get an immediate visual gradient on frame 0 |
| `L_init_corr_prop` | **D**\_prop(`K_closed[0]`) vs. measured `obs["proprio"][0]` | Direct proprioception grounding on **K**₀ |
| `L_closed_pred_viz` | **D**\_vis(`K_hat_closed`) vs. standardized `O_vlm[1:T]` | One-step predictive visual grounding on **K̂**₁..**K̂**ₜ₋₁ without rewarding **C** for copying unpredictable clutter |
| `L_closed_pred_prop` | **D**\_prop(`K_hat_closed`) vs. measured `obs["proprio"][1:T]` | One-step predictive proprioception grounding on **K̂**₁..**K̂**ₜ₋₁ (symmetric with `viz`) |
| `L_closed_corr_viz` / `_prop` | **D**\_vis / **D**\_prop(`K_closed[1:T]`) vs. `O[1:T]` | Optional posterior reconstruction ablations (`0.0` by default) |
| `L_open_pred_viz` | **D**\_vis(`K_open`) vs. standardized future `O_vlm_open` | Keeps multi-step imagined visual tokens sharp for frozen SmolVLM inside **V**; live starts **K**ₛ train **C** to pack multi-step-predictable scene state into **K** |
| `L_open_pred_prop` | **D**\_prop(`K_open`) vs. future `obs_open["proprio"]` | Grounds multi-step open-loop proprioception and backpropagates through **P** into **K**ₛ |

- **Why `L_init_corr_*` + live open-loop starts (instead of `L_closed_corr_*`):** Pure `L_closed_pred_*` starves **C** of direct visual gradients (especially on frame 0 and early in training while **P**'s zero-initialized residual is small). Adding `L_init_corr_*` grounds **K**₀ directly on frame 0, and keeping the open-loop start **K**ₛ live lets multi-step rollout losses (`L_open_pred_viz`, `L_open_pred_prop`, `L_open_match`) backpropagate into **C**—giving **C** strong gradients to encode everything that stays predictable $1 \dots h_{\mathrm{train}}$ steps ahead while still never rewarding **C** for copying single-frame unpredictable clutter on steps $1 \dots T-1$.
  - *Monitoring note:* Because live gradients from `L_open_*` into **K**ₛ change what **C** chooses to pack into **K** (and can potentially push **C** to inflate `delta_K` or pack horizon-specific shortcuts), monitor `delta_K_norm`, `L_closed_rep`, RankMe effective rank of **K**, and open-loop vs. closed-loop probe accuracy closely, and keep a `detach_open_start` ablation toggle in config so it can be cleanly compared against detached starts.
- **Full visual token decoding & camera weights:** **D**\_vis decodes all 64 VLM tokens per camera (128 tokens total for 2 cameras) on every training step—no patch subsampling needed. Camera loss weights start equal (`1.0` for `agentview` and `1.0` for `eye_in_hand`), exposed as per-camera config weights if wrist grasp precision later warrants upweighting.

### Stage-1 window pass (pseudocode)

```python
# Stage 1: closed loop (real filter)
K = norm(K_init.expand(B, -1, -1))
for _ in range(init_belief_steps):
    K, _, _ = C(K, O[0])                                  # K_0: grounded by L_init_corr_viz & L_init_corr_prop (no L_closed_rep)

Ks, K_hats, K_means, z_obs = [K], [], [], []
for t in range(T - 1):
    K_hat = P(K, a[t])                                    # closed-loop pred: K_hat_{t+1}
    K, delta_K, z = C(K_hat, O[t + 1])                    # closed-loop corr: K_{t+1}
    K_mean = norm(K_hat.detach() + delta_K)               # noiseless mean, skip detached
    Ks.append(K); K_hats.append(K_hat); K_means.append(K_mean); z_obs.append(z["z_obs"])

# Stage 2: open loop (P alone; starts Ks[s] stay live by default, with detach_open_start ablation flag)
for s in range(0, T - open_horizon, stride):              # vectorized across all chunks
    K_start = Ks[s].detach() if detach_open_start else Ks[s]
    K_open = open_loop_rollout(P, K_start, a[s : s + open_horizon])

# Filter consistency + symmetric grounding across init_corr, closed_pred, (opt. closed_corr), open_pred
L_wm = (
    L_filter(K_hats, K_means, delta_K, K_open, Ks, z_obs)
    + L_ground(D_vis,  Ks[0], K_hats, Ks[1:], K_open, O["viz"])
    + L_ground(D_prop, Ks[0], K_hats, Ks[1:], K_open, O["prop"])
)
```

### Stage-1 exit gates (before starting Stage 2)

Do not move to Stage 2 until all three checks pass on held-out **LIBERO-10** episodes:

1. **Open-loop rollout curve:** Visual token MSE and proprioception MSE over horizon $1 \dots h_{\mathrm{train}}$ (and extrapolated beyond $h_{\mathrm{train}}$) stay well below the copy-last-frame and mean-token baselines.
2. **Correction health:** `delta_K_norm` is large on step 0, small during free-space transit, and spikes cleanly at grasp/contact events; `d_dyn` sits above $\tau$ without runaway drift; live open-loop gradients do not cause `L_closed_rep` or **K** effective rank to degrade.
3. **Untouched SmolVLM zero-shot decode probe:** Feed un-standardized `D_vis(K_hat_h)` from open-loop rollouts into the *untouched* pretrained SmolVLM-256M and ask basic scene questions (*"Where is the gripper?"*, *"Is the bowl on the plate?"*). If SmolVLM answers accurately, `D_vis(K)` has landed cleanly inside SmolVLM's semantic manifold. *(If a target suite introduces brand-new visual scenes where LIBERO-90 drifts, run a short unsupervised Stage-1 adaptation pass on unlabeled target-suite trajectories before freezing.)*

---

## 4. Stage 2 — Policy (**π**) and value (**V**) training with a frozen world model

In Stage 2, all Stage-1 world-model weights (**P**, **C**, **R**, **D**\_prop, **D**\_vis, `K_init`) and SmolVLM-256M are **frozen** (`eval()` mode, `torch.no_grad()`). Only **π** and **V**'s Value Tower train, across all 4 LIBERO target suites (40 tasks).

### Supervise on 50% closed-loop **K** and 50% imagined **K̂** (horizon-agnostic)

Neither **π** nor **V** takes a horizon argument—both operate on a single state **K**—so the test-time planning horizon $H_{\mathrm{plan}}$ is architecturally unconstrained. Still, during planning **π** and **V** are evaluated on multi-step open-loop predictions $\hat{\mathbf{K}}$ produced by **P**, not just clean filtered states **K**ₜ from **C**. For each training window:

1. Run the frozen filter (`P` + `C`) across the window to produce closed-loop states $\mathbf{K}_{0..T-1}$.
2. From sampled start offsets $s$, roll frozen **P** open-loop for $1 \dots h_{\mathrm{train}}$ steps (`open_horizon = 8` chunks = 1.6 s by default; reducible to 6 or 4 if VRAM is tight) along the demo's actions to produce imagined states $\hat{\mathbf{K}}_{s+1 \dots s+h_{\mathrm{train}}}$.
3. Train both **π** and **V** on a **50% / 50% mixture** of closed-loop **K** and open-loop **K̂** (sampled uniformly over rollout depth $1 \dots h_{\mathrm{train}}$). This closes the distribution shift between filtered states and imagined planning states while keeping both heads independent of $H_{\mathrm{plan}}$.

### Policy loss (Conditional Flow Matching)

For each state $\mathbf{K}$ (closed-loop or imagined) paired with ground-truth next action chunk $a_1 \in \mathbb{R}^{4 \times d_a}$ (`L_step = frameskip = 4`) and cached text features **G**\_llm:

1. Sample noise $a_0 = \boldsymbol{\epsilon} \sim \mathcal{N}(0, I)$ and flow time $s \in [0, 1]$ (uniform or shifted-beta emphasizing noisier $s$, as in $\pi_0$).
2. Form the linear interpolation and target velocity:

   $$
   a^{(s)} = (1 - s)\,a_0 + s\,a_1, \qquad u = a_1 - a_0
   $$

3. Minimize mean squared velocity error:

   $$
   \mathcal{L}_{\pi} = \mathbb{E}_{a_0, s}\Big[\,\big\|v_\theta(a^{(s)}, s \mid \mathbf{K}, \mathbf{G}_{\mathrm{llm}}) - u\big\|^2\,\Big]
   $$

### Value head loss (Stage-2 HL-Gauss progress + cross-task negatives)

On offline successful demonstrations of length $T_{\mathrm{ep}}$:

- **Positive pairs (matched goal $g$):** Label state at episode step $t$ with normalized task progress $y_t = t / (T_{\mathrm{ep}} - 1) \in [0, 1]$ (or discounted completion $\gamma^{T_{\mathrm{ep}} - 1 - t}$).
- **Cross-task negatives (semantic mismatches):** With probability $p_{\mathrm{neg}}$ (e.g. 25–33%), pair the exact same state **K**ₜ with a *different* task's goal text $g_{\mathrm{other}}$ from the batch and assign target $y = 0$.
  - *Why:* Without cross-task negatives, **V** can cheat on clean demos by measuring *"how far has the arm moved from its home pose?"* while ignoring the goal text $g$. (Note: cross-task negatives teach **V** semantic mismatch—wrong object/goal—whereas Stage 3a adds physical near-miss failures on the *right* goal.)
- **Distributional HL-Gauss loss:** Convert scalar target $y \in [0, 1]$ into a smooth histogram $p(y) \in \Delta^{B_V}$ across $B_V = 51$ uniform bins (bin width $\Delta$, Gaussian smoothing $\sigma_{\mathrm{bin}} = 0.75\,\Delta$ via CDF differences `Phi((e_{j+1} - y)/sigma) - Phi((e_j - y)/sigma)`, normalized to sum to 1), and minimize cross-entropy $-\sum_j p_j(y) \log \mathrm{softmax}(z)_j$. When optional ensembling is enabled (`n_ensemble > 1`), each Value Tower trains independently (distinct init / minibatch bootstrap masks) on the exact same frozen SmolVLM features **H**\_vlm.
- **Paraphrase augmentation:** Offline-generate 10–20 LLM paraphrases per LIBERO task prompt and sample uniformly during Stage 2 so **π** and **V** learn the semantic geometry of **G**\_llm and **H**\_vlm rather than memorizing exact template strings.

### Stage-2 diagnostic check

Evaluate raw policy **π** ($N = 1$, no planning) and Stage-2 planning ($N = 16, 32$) across all 4 LIBERO suites:
- **If frozen-WM **π** ($N=1$) matches a pure-vision BC baseline:** **K** is confirmed lossless enough for control—proceed straight to Stage 3.
- **If frozen-WM **π** lags on millimeter-level grasps:** Inspect wrist-cam `D_vis` error maps and proprio probes first; if needed, test upweighting wrist-cam visual loss, adding frozen DINOv2, or a controlled ablation that unfreezes **R**/**C**/**P** at $0.1\times$ LR while keeping $\mathcal{L}_{\mathrm{WM}}$ active so dynamics do not drift.

---

## 5. Stage 3 — Online rollouts and RL refinement

Stage-2 demos contain only successful expert trajectories (plus semantic cross-task negatives), so **V** has never seen real on-task physical failures (dropped objects, missed grasps), and **P** has never seen collisions or off-expert recovery physics. Stage 3 fixes both in two clean steps.

### Stage 3a — Online rollout buffer: refining **V** and **P** (highest ROI)

1. **Collect and categorize online episodes:**
   - Roll out Stage-2 **π** across all 40 LIBERO tasks (initial budget: **25–50 episodes/task = 1,000–2,000 episodes total**), recording full observations, executed chunks, language goal $g$, terminal success $R \in \{0, 1\}$, and metadata `(task_id, outcome ∈ {demo, online_success, online_failure}, noise_level)`.
   - Use **adaptive exploration noise**: run raw **π** cleanly first, and on tasks where raw **π** already exceeds ~80% success, add mild flow/action noise on a subset of episodes so the buffer also contains realistic near-misses.
   - **Pre-training buffer audit & stratified sampling (critical):** Before fine-tuning, log exact per-task pass/fail counts and buffer composition. Never sample the raw replay buffer uniformly (which reflects whatever skewed pass/fail ratio **π** happened to produce); instead use **stratified minibatch sampling** enforcing explicit target fractions across `{demo, online_success, online_failure}` (plus cross-task negatives) balanced across tasks.
2. **Refine **V** on real outcomes ($\mathcal{D}_{\mathrm{demo}} \cup \mathcal{D}_{\mathrm{online}}$):**
   - **Initial v1 target (discounted Monte Carlo / DMC):** Start with $y_t = \gamma^{T_{\mathrm{ep}} - 1 - t} \cdot R$ under the HL-Gauss cross-entropy loss (successful episodes ramp smoothly to 1; failed episodes receive 0 everywhere; cross-task negatives receive 0). DMC has zero bootstrapping instability and gets the end-to-end Stage-3a loop working cleanly first.
   - **Planned upgrade once the pipeline is running (TD / $n$-step TD / IQL):** Because DMC labels every earlier step of a failed trajectory `0`—smoothing over fine-grained progress on multi-stage **LIBERO-10** tasks when a late subtask fails—upgrade the Stage-3a value target (via a clean `value_target` switch, still feeding HL-Gauss cross-entropy) to bootstrapped TD ($y_t = r_t + \gamma (1 - d_t) V_{\bar{\phi}}(\mathbf{K}_{t+1}, g)$ with an EMA target tower $\bar{\phi}$, or $n$-step TD / TD($\lambda$) / IQL expectile regression) to preserve partial credit on near-misses and estimate $V^*$ rather than $V^\beta$.
   - Train the Value Tower (or optional ensemble when `n_ensemble > 1`) on the stratified buffer; verify calibration on held-out failed vs. successful rollouts before planning.
3. **Refine the world model (**P**, **C**, **R**, **D**\_prop, **D**\_vis) on $\mathcal{D}_{\mathrm{demo}} \cup \mathcal{D}_{\mathrm{online}}$:**
   - Mix online episodes (say 30–50% of each batch, stratified across successes and failures) with LIBERO-90 + target demos under the exact same Stage-1 $\mathcal{L}_{\mathrm{WM}}$ objective.
   - Teaches **P** what happens when the gripper misses a handle, bumps a bowl, or knocks an object over—closing the off-expert model error right where planning searches. *(Keep the world model frozen again once refreshed, or alternate refresh rounds with Stage 3b.)*

### Stage 3b — Policy improvement via Expert Iteration / AWR

Once Stage-3a planning (simple ranking over $N = 32\text{--}64$ rollouts) clearly outperforms raw **π** ($N = 1$):

1. **Planner-to-policy distillation (Expert Iteration):** Run the Stage-3a planner in LIBERO, store the executed trajectories in $\mathcal{D}_{\mathrm{plan}}$, and retrain/fine-tune **π** via flow matching on successful planned episodes (mixed with $\mathcal{D}_{\mathrm{demo}}$ to prevent forgetting).
2. **Advantage-Weighted Flow Matching (AWR, optional weighting):** Weight each training chunk $(\mathbf{K}_t, a_t, g)$ by its estimated value advantage:

   $$
   w_t = \min\!\Big(w_{\max},\; \exp\!\big(\alpha_{\mathrm{awr}} \cdot (V(\mathbf{K}_{t+1}, g) - V(\mathbf{K}_t, g))\big)\Big)
   $$

   so **π** sharpens around chunks that actually advance task progress while staying smoothly multimodal.
3. Repeat Stage 3a → 3b for 1–3 rounds; each round gives a tighter policy prior, which in turn makes test-time planning cover better trajectories with the same sample budget $N$.

---

## 6. Optimization and rollout stability

### Optimization defaults

- **Optimizer:** AdamW (`lr`, `weight_decay` on linear/conv weights only; biases, norms, `K_init`, `slot_emb`, `cam_emb`, `mod_emb`, `x_q_glob`, `q_pi`, `q_val` at `weight_decay = 0.0`), linear warmup + cosine decay, gradient clipping, bf16 autocast with float32 losses and float32 distance/variance math (matching `K-WM`).
- **Frozen weights:** SmolVLM-256M vision encoder, projector, and truncated SmolLM2-135M parameters have `requires_grad = False` and are excluded from `trainable_state_dict()` checkpoints.

### Failure modes and mitigations

| Risk | What goes wrong | Mitigation |
| --- | --- | --- |
| Compounding rollout error | **P** drifts over multi-step open-loop rollouts | `L_open_match`, `L_open_pred_prop`, `L_open_pred_viz` with `open_horizon = 8`, zero-init residual update, train-time manifold noise on **P**, chunked `frameskip = 4` steps |
| Moving target between **P** and **C** | **P** chases moving **C** targets | Opposite stop-gradients (`L_closed_dyn`, `L_closed_rep`) with $\lambda_{\mathrm{closed\_dyn}} > \lambda_{\mathrm{closed\_rep}}$ |
| Latent collapse | Constant **K** gives zero `L_closed_dyn`/`L_closed_rep` | Frozen visual targets (`L_init_corr_viz`, `L_closed_pred_viz`, `L_open_pred_viz`), proprio grounding (`L_*_prop`), and `L_var` floor on **K** and `z_obs` |
| **C** gradient starvation vs. live-start distortion | Pure `L_closed_pred_*` starves **C** of visual gradients; conversely, live `L_open_*` gradients into **K**ₛ could distort what **C** packs into **K** | Direct `L_init_corr_*` on **K**₀ + live open-loop starts **K**ₛ by default, actively monitored via `delta_K_norm`, `L_closed_rep`, RankMe, and a `detach_open_start` ablation flag |
| Long-deployment slot drift | Online **K** runs far longer than training windows, eroding slot specialization | Input-side `slot_emb` added on every **P**, **C**, and **R** call (outside the residual skip so `norm(K + 0) = K` holds strictly) |
| Correction shrinkage / hidden detail | **C** either ignores **O** ($\Delta \to 0$) or smuggles unpredictable detail in tiny $\Delta$ | Free-distance floor $\tau$ prevents shrinkage; post-norm manifold noise $\sigma_C$ bounds bits per step |
| SmolVLM input scale mismatch | `D_vis(K)` lands outside frozen SmolVLM-256M's projector norm/distribution and VLM outputs garbage | Train `D_vis` on dataset-standardized targets and **un-standardize** before SmolVLM; verify with the untouched SmolVLM VQA probe at the end of Stage 1 |
| Filtered vs. imagined shift for **π**/**V** | **π** and **V** work on clean **K** but degrade on **P**'s imagined **K̂** | Supervise **π** and **V** on a 50/50 mix of closed-loop **K** and open-loop **K̂** in Stage 2 |
| **V** ignores goal text | On single-task demos, **V** predicts elapsed time instead of goal completion | Mix cross-task negative pairs $(\mathbf{K}_t, g_{\mathrm{other}}) \to 0$ and paraphrase task prompts |
| Skewed Stage-3a pass/fail ratios | Uniform sampling from raw online rollouts over-trains **V** on easy successes or hard failures | Categorize buffer by `(task_id, outcome, noise_level)`, audit per-task pass/fail rates before training, and enforce stratified minibatch sampling |
| Planner exploitation of **V** / **P** | Search finds OOD states where **P** hallucinates high $V$ | Initial simple ranking stays strictly on **π**'s support; Stage-3a trains **V** on real failures and **P** on off-expert rollouts; optional multi-tower Value ensemble (`n_ensemble > 1`) scores $\mu_V - \beta \sigma_V$ |

---

## 7. Diagnostics and evaluation plan

### Diagnostic suites (offline & fast)

- **Stage-1 WM diagnostics:** Open-loop visual & proprio rollout error vs. horizon $h = 1 \dots 8$ (and extrapolated beyond 8 to measure long-horizon decay); `delta_K_norm` and `L_closed_rep` over time; live vs. detached open-loop start comparison; readout attention entropy in **R**; RankMe effective rank of **K**; stop-gradient object/EE pose probes on **K**; untouched SmolVLM-256M zero-shot VQA check on `D_vis(K̂)`.
- **Stage-2/3 Value & buffer diagnostics:** Per-task online pass/fail rates and categorized buffer counts (`demo` / `online_success` / `online_failure` by task and noise level); ROC-AUC / pairwise ranking accuracy of $V(\mathbf{K}_t, g)$ separating (a) later vs. earlier steps of successful episodes, (b) matched vs. mismatched task prompts, and (c) real successful vs. failed online rollouts—measured on both closed-loop **K** and open-loop **K̂**.

### Closed-loop LIBERO evaluations (what proves KEEPER works)

1. **Test-time compute scaling curves (headline result):** Evaluate the *exact same* checkpoint across both sample count $N = 1$ (raw **π**) vs. $N = 4, 8, 16, 32, 64$ and runtime planning horizon $H_{\mathrm{plan}}$ on all 4 LIBERO suites (highlighting **LIBERO-10**), measuring task success rate and wall-clock replan latency (ms). *(Future extension: add multi-iteration latent-noise CEM once simple ranking is established.)*
2. **Low-data transfer ablation:** Compare Stage-1-pretrained KEEPER vs. from-scratch KEEPER vs. pure-vision BC when given only **5 or 10 demos per task**.
3. **Occlusion & perturbation stress test:** Inject temporary camera blackouts (1–2 s wrist or 3rd-person dropout) or initial-state perturbations in MuJoCo to directly demonstrate the value of KEEPER's persistent predict–correct belief **K** and online replanning over memoryless policies.
4. **Stage-by-stage ablation:** Stage 2 ($N=1$) → Stage 2 (planned) → Stage 3a (failure-trained $V$ + off-expert WM, planned) → Stage 3b (Expert Iteration distilled **π**, $N=1$ and planned).

---

## 8. Planned training ablations and upgrades

All core v1 training decisions are settled above. Planned ablations once the v1 Stage 1 → 2 → 3 pipeline runs:

1. **Live vs. detached open-loop starts (`detach_open_start`):** Verify whether live gradients from `L_open_*` into **K**ₛ help or distort **K** compared to detached starts.
2. **Stage-3a Value bootstrapping (DMC → TD):** Start Stage 3a with discounted Monte Carlo (DMC) returns to validate the full pipeline with zero bootstrapping instability, then upgrade to TD / $n$-step TD / IQL expectile bootstrapping (under the same HL-Gauss loss) to recover fine-grained credit assignment on multi-stage **LIBERO-10** near-misses.
3. **Camera loss weighting:** Test upweighting `eye_in_hand` visual loss ($1.5\text{--}2\times$) if wrist-camera grasp precision becomes the bottleneck.
4. **Training open-loop horizon (`open_horizon`):** Trim `open_horizon = 8` to `6` or `4` only if Stage-1 VRAM requires it (or apply gradient checkpointing / larger open-loop `stride` first).

---

## Appendix A — World-model loss comparison with `kwm_patch`

This table tracks every naming and behavioral change between `K-WM`'s `kwm_patch` (`KWMBase._run_filter_losses` + `KWMPatch.loss`) and KEEPER Stage 1:

| `kwm_patch` term | `kwm_patch` behavior | KEEPER term(s) | What changed and why |
| --- | --- | --- | --- |
| `L_dyn` | `K_hat_closed` vs. `sg(K_mean[1:T])` | `L_closed_dyn` | Identical math; renamed with `closed_` prefix for symmetry with `open_` |
| `L_rep` | `sg(K_hat_closed)` vs. `norm(sg(K_hat_closed) + delta_K)` | `L_closed_rep` | Identical math; renamed with `closed_` prefix |
| `L_var` | Batch std floor on `K_closed` and `z_obs` | `L_var` | Unchanged |
| `L_roll_match` | `K_open` (**detached** start `sg(K_s)`) vs. `sg(K_mean)` | `L_open_match` | Start `K_s` is now **live** (not detached) so open-loop error trains **C** at step *s* to write rollout-ready state; future targets `sg(K_mean)` stay detached |
| *(none — `L_rec_viz` covered 0..T-1 when on, off by default)* | No direct visual loss on **K**₀ under default `l_rec_viz = 0` | `L_init_corr_viz` (**On**) | Added direct visual grounding on corrected **K**₀ to eliminate **C**/**R**/`K_init` gradient starvation on frame 0 without turning on clutter-prone posterior loss on steps $1 \dots T-1$ |
| `L_pred_viz` | **D**\_vis(`K_hat_closed`) vs. `O_vis[1:T]` | `L_closed_pred_viz` | Identical math; explicit `closed_pred` naming |
| `L_rec_viz` (`0.0` default) | **D**\_vis(`K_closed[0:T]`) vs. `O_vis[0:T]` | `L_closed_corr_viz` (`0.0` default) | Split frame 0 out into `L_init_corr_viz`; `L_closed_corr_viz` now covers only steps $1 \dots T-1$ as a clean posterior ablation |
| `L_roll_rec_viz` | **D**\_vis(`K_open`, **detached** start) vs. `O_vis_open` | `L_open_pred_viz` | Renamed `roll_rec` → `open_pred` (since `K_open` is predicted, not reconstructed), and start `K_s` is now **live** so multi-step visual prediction trains **C** |
| `L_prop` | **D**\_prop(`K_closed[0:T]`) vs. `o_prop[0:T]` (posterior on **K**) | `L_init_corr_prop` (**On**) + `L_closed_pred_prop` (**On**) + `L_closed_corr_prop` (`0.0` default) | Aligned proprioception with the exact same predictive rule as vision: direct on **K**₀ (`init_corr`), predictive on **K̂**₁..ₜ₋₁ (`closed_pred`), and optional posterior (`closed_corr`) off by default |
| `L_roll_prop` | **D**\_prop(`K_open`, **detached** start) vs. `o_prop_open` | `L_open_pred_prop` | Renamed to `open_pred`, and start `K_s` is now **live** so multi-step proprio prediction also trains **C** |

