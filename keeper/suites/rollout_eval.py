"""Closed-loop online evaluation and Stage-3 rollout collection suite (docs/keeper_training.md §5 & §7).

Runs ``KeeperAgent`` closed-loop inside any ``ManipEnv`` (defaulting to
``LiberoEnv`` via lazy import, or an injected ``env_factory`` in offline CPU
tests):

- Evaluates test-time compute scaling over ``planner.n_samples`` (N=1 raw
  policy vs. N=4..64 planned) and ``planner.horizon`` (H_plan), logging
  per-task success rate and mean replan latency (ms).
- Supports temporary camera blackouts (``blackout_camera``,
  ``blackout_start_step``, ``blackout_steps``) for occlusion stress tests.
- When ``suite.save_rollouts_dir`` is set, records every completed episode
  directly into a portable ``RolloutSource`` HDF5 buffer (``online_success``
  and ``online_failure``) for Stage-3a/3b training.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from omegaconf import DictConfig
import torch

from keeper.agent import KeeperAgent
from keeper.envs.base import ManipEnv
from keeper.progress import log
from keeper.registry import get_data_source_hook, get_env_hook


def run_episode(
    agent: KeeperAgent,
    env: ManipEnv,
    *,
    max_steps: int,
    init_state_idx: int | None = None,
    blackout_camera: str | None = None,
    blackout_start_step: int = 0,
    blackout_steps: int = 0,
) -> dict[str, Any]:
    """Execute one closed-loop episode with receding-horizon chunk replanning and belief filtering."""
    # Reset the simulator, cache goal conditioning in the agent, and initialize belief K_0 from O_0.
    obs = env.reset(init_state_idx=init_state_idx)                  # upright canonical obs dict {rgb, proprio} at t=0
    agent.set_goal(env.prompt)                                      # encode & cache task language instruction once per episode
    belief = agent.init_belief(obs)                                 # (1, n_K, d_K) initial belief state K_0 from O_0

    # Allocate trajectory buffers to record clean (O_t, a_t, r_t, done_t) tuples for optional Stage-3 saving.
    rgb_hist: dict[str, list[np.ndarray]] = {c: [] for c in env.cameras}          # per-camera list of (H, W, 3) uint8 frames
    prop_hist: dict[str, list[np.ndarray]] = {k: [] for k in env.proprio_keys}    # per-field list of raw float32 proprio arrays
    act_hist: list[np.ndarray] = []                                 # list of raw env action vectors executed at each step
    rew_hist: list[float] = []                                      # per-step scalar simulator rewards
    done_hist: list[bool] = []                                      # per-step episode termination flags
    plan_ms_list: list[float] = []                                  # wall-clock planning latency (ms) per replanning cycle

    # Closed-loop receding-horizon control: plan chunk -> execute in env -> update belief K.
    t = 0                                                           # current simulator environment step count
    succeeded = False                                               # sticky task-success flag (True once goal predicate fires)
    while t < max_steps:                                            # loop until episode succeeds, terminates, or hits max_steps
        chunk_env, plan = agent.act(belief)                         # (frameskip, action_dim) raw env commands + planner stats
        plan_ms_list.append(plan.plan_ms)                           # record replanning time in milliseconds

        # Execute each low-level action in the planned chunk sequentially against the environment.
        executed: list[np.ndarray] = []                             # actions actually stepped in this chunk (<= frameskip)
        done_flag = False                                           # tracks whether env terminated or succeeded mid-chunk
        for step_a in chunk_env:                                    # iterate over individual control steps in the chunk
            if t >= max_steps:                                      # respect episode step budget strictly
                break
            # Record state BEFORE executing step_a (matches O_t -> a_t time convention).
            for c in env.cameras:                                   # snapshot clean upright RGB from every active camera
                rgb_hist[c].append(np.asarray(obs["rgb"][c], dtype=np.uint8))      # (H, W, 3) uint8
            for k in env.proprio_keys:                              # snapshot raw physical proprioception fields
                prop_hist[k].append(np.asarray(obs["proprio"][k], dtype=np.float32))  # (d_k,) fp32

            next_obs, reward, done, _info = env.step(step_a)        # step MuJoCo/sim forward by 1 control tick
            executed.append(np.asarray(step_a, dtype=np.float32))   # retain executed command for belief predictor input
            act_hist.append(np.asarray(step_a, dtype=np.float32))   # append raw env action to episode history
            rew_hist.append(float(reward))                          # record scalar reward
            succeeded = succeeded or bool(env.check_success())      # latch success once task goal is achieved
            done_flag = bool(done) or succeeded                     # stop episode immediately upon success or env done
            done_hist.append(done_flag)                             # record terminal flag for this step
            obs = next_obs                                          # advance current observation to O_{t+1}
            t += 1                                                  # increment step counter
            if done_flag:                                           # abort remaining chunk actions once episode ends
                break

        if done_flag or t >= max_steps:                             # skip belief update if episode already finished
            break

        # Apply optional camera blackout stress test by zeroing that camera's RGB frame for the filter only.
        filter_obs = obs                                            # default: pass real observation directly to filter
        if (
            blackout_camera is not None                             # occlusion test enabled
            and blackout_steps > 0                                  # non-zero blackout window duration
            and blackout_start_step <= t < blackout_start_step + blackout_steps  # current step inside blackout window
            and blackout_camera in obs["rgb"]                       # named camera exists in observation dict
        ):
            masked_rgb = dict(obs["rgb"])                           # shallow copy so clean obs dict is never mutated in place
            masked_rgb[blackout_camera] = np.zeros_like(obs["rgb"][blackout_camera])  # black out target camera frame
            filter_obs = {"rgb": masked_rgb, "proprio": obs["proprio"]}               # keep proprio intact while camera is occluded

        # Advance the predict-correct belief filter when a complete action chunk was executed.
        exec_arr = np.stack(executed, axis=0)                       # (n_exec, action_dim) raw executed env actions
        if exec_arr.shape[0] == chunk_env.shape[0]:                 # full frameskip chunk matches predictor's action width
            belief = agent.step_belief(belief, exec_arr, filter_obs)  # predict(K, chunk) -> correct(K_hat, O_new)

    # Package episode outcome, latency stats, and stacked trajectory arrays for metrics and Stage-3 storage.
    return {
        "task": env.task,                                           # task identifier string
        "prompt": env.prompt,                                       # natural-language goal instruction
        "success": bool(succeeded),                                 # whether task predicate fired during the episode
        "steps": t,                                                 # total executed environment steps
        "mean_plan_ms": (sum(plan_ms_list) / len(plan_ms_list)) if plan_ms_list else 0.0,  # average replanning time (ms)
        "actions": np.stack(act_hist, axis=0) if act_hist else np.zeros((0, 1), dtype=np.float32),  # (T, action_dim) raw actions
        "rgb": {c: np.stack(v, axis=0) for c, v in rgb_hist.items() if v},          # cam -> (T, H, W, 3) uint8
        "proprio": {k: np.stack(v, axis=0) for k, v in prop_hist.items() if v},     # key -> (T, d_k) fp32
        "dones": np.asarray(done_hist, dtype=bool),                 # (T,) bool termination flags
        "rewards": np.asarray(rew_hist, dtype=np.float32),          # (T,) fp32 step rewards
    }


def run(
    cfg: DictConfig,
    agent: KeeperAgent,
    device: torch.device,
    *,
    env_factory: Callable[[int], ManipEnv] | None = None,
    task_indices: list[int] | None = None,
) -> dict[str, Any]:
    """Evaluate ``KeeperAgent`` closed-loop across tasks and optionally save rollouts for Stage 3."""
    _ = device                                                      # unused: KeeperAgent already holds its target device
    s = cfg.suite                                                   # suite config (env_name, env_suite, episodes_per_task, blackout)

    # Resolve environment factory and active task indices via lazy registry hooks (keeps suite simulator-agnostic).
    if env_factory is None:                                         # production path: load simulator plugin by cfg.suite.env_name
        list_tasks = get_env_hook(str(s.env_name), "list_tasks")    # lazily import keeper.envs.<env_name>.list_tasks
        make_env = get_env_hook(str(s.env_name), "make_env")        # lazily import keeper.envs.<env_name>.make_env
        all_tasks = list_tasks(str(s.env_suite))                    # [(idx, task_name, prompt), ...] for benchmark suite
        active_indices = [idx for idx, _, _ in all_tasks] if s.task_indices is None else list(s.task_indices)  # all or subset

        def _make(tidx: int) -> ManipEnv:                           # build one simulator env matching the agent's obs spec
            return make_env({                                       # pass agent-required obs spec into simulator plugin
                "suite": str(s.env_suite),                          # benchmark suite name (e.g. libero_spatial)
                "task_idx": tidx,                                   # 0-based task index within suite
                "cameras": agent.cameras,                           # camera order expected by the agent's world model
                "proprio_keys": agent.proprio_keys,                 # proprio field order expected by stats/world model
                "render_size": int(s.render_size),                  # square offscreen render resolution (px)
            })

        env_factory = _make                                         # bind closure as the task -> ManipEnv builder
    else:
        active_indices = list(task_indices) if task_indices is not None else (
            list(s.task_indices) if s.task_indices is not None else [0]  # default to single task index 0 for mock envs
        )

    # Lazily load the RolloutSource HDF5 writer only when Stage-3 rollout collection is requested.
    write_rollout = get_data_source_hook("rollouts", "write_rollout_episode") if s.save_rollouts_dir else None  # Stage-3 HDF5 writer
    per_task: dict[str, dict[str, Any]] = {}                        # task_name -> {success_rate, successes, episodes, mean_steps}
    all_success = 0                                                 # total successful episodes across all tasks
    all_episodes = 0                                                # total evaluated episodes across all tasks
    plan_ms_all: list[float] = []                                   # per-episode mean replanning latencies (ms)

    # Run all requested episodes for each task, closing simulator contexts cleanly on exit.
    for tidx in active_indices:                                     # iterate through selected benchmark task indices
        env = env_factory(tidx)                                     # build simulator instance for this task
        try:
            task_succ = 0                                           # successes achieved on this task
            task_steps: list[int] = []                              # episode lengths on this task
            for ep_i in range(int(s.episodes_per_task)):            # run deterministic benchmark init states 0..episodes_per_task-1
                ep = run_episode(                                     # execute one closed-loop episode
                    agent,                                            # composed WM + Policy (+ Value + Planner) agent
                    env,                                              # active ManipEnv instance
                    max_steps=int(s.max_steps),                       # maximum control steps before timeout
                    init_state_idx=ep_i,                              # deterministic benchmark initial state index
                    blackout_camera=s.blackout_camera,                # optional camera name to zero during occlusion test
                    blackout_start_step=int(s.blackout_start_step),   # step at which blackout begins
                    blackout_steps=int(s.blackout_steps),             # blackout duration in control steps
                )
                task_succ += int(ep["success"])                     # accumulate per-task success count
                all_success += int(ep["success"])                   # accumulate overall success count
                all_episodes += 1                                   # count completed episode
                task_steps.append(int(ep["steps"]))                 # track episode step count
                plan_ms_all.append(float(ep["mean_plan_ms"]))       # track episode mean replan latency (ms)

                if write_rollout is not None and ep["steps"] > 0:   # persist non-empty episodes into Stage-3 rollout HDF5 buffer
                    write_rollout(
                        s.save_rollouts_dir,                        # target root dir for online_success / online_failure HDF5s
                        task=ep["task"],                            # task identifier stored in HDF5 metadata
                        prompt=ep["prompt"],                        # natural-language goal prompt
                        success=ep["success"],                      # routes episode to online_success vs online_failure split
                        actions=ep["actions"],                      # (T, action_dim) raw env commands
                        rgb=ep["rgb"],                              # cam -> (T, H, W, 3) clean upright uint8 frames
                        proprio=ep["proprio"],                      # key -> (T, d_k) raw physical proprio arrays
                        dones=ep["dones"],                          # (T,) bool terminal flags
                        rewards=ep["rewards"],                      # (T,) fp32 step rewards
                        noise_level=float(agent.planner.cfg.noise_scale),  # planner exploration noise tag for Stage-3 filtering
                        control_hz=float(env.control_hz),           # simulator control frequency metadata
                    )
            per_task[env.task] = {                                  # store per-task summary metrics
                "success_rate": task_succ / int(s.episodes_per_task),  # fraction of episodes solved in [0, 1]
                "successes": task_succ,                             # raw success count
                "episodes": int(s.episodes_per_task),               # number of episodes evaluated
                "mean_steps": sum(task_steps) / max(len(task_steps), 1),  # average episode length in control steps
            }
            log(f"[eval] task={env.task} | success={task_succ}/{int(s.episodes_per_task)} "  # report per-task score
                f"({per_task[env.task]['success_rate']:.1%})")
        finally:
            env.close()                                             # always free MuJoCo / OpenGL context even on exception

    # Aggregate overall success rate and mean replan latency across all tasks and return JSON report.
    overall_rate = (all_success / all_episodes) if all_episodes > 0 else 0.0  # aggregate success rate in [0, 1]
    mean_ms = (sum(plan_ms_all) / len(plan_ms_all)) if plan_ms_all else 0.0   # mean replan latency across episodes (ms)
    log(f"[eval] rollout_eval | overall={all_success}/{all_episodes} ({overall_rate:.1%}) | "  # print final summary line
        f"mean_plan_ms={mean_ms:.2f}ms | N={agent.planner.cfg.n_samples}, H={agent.planner.cfg.horizon}")
    return {
        "success_rate": overall_rate,                               # overall fraction of solved episodes
        "successes": all_success,                                   # total solved episodes
        "episodes": all_episodes,                                   # total evaluated episodes
        "mean_plan_ms": mean_ms,                                    # mean per-replan wall-clock latency (ms)
        "n_samples": int(agent.planner.cfg.n_samples),              # planner candidate count N used in this eval
        "horizon": int(agent.planner.cfg.horizon),                  # planner rollout horizon H used in this eval
        "per_task": per_task,                                       # nested per-task breakdown dict
    }
