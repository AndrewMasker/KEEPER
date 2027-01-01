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
    obs = env.reset(init_state_idx=init_state_idx)
    agent.set_goal(env.prompt)
    belief = agent.init_belief(obs)

    rgb_hist: dict[str, list[np.ndarray]] = {c: [] for c in env.cameras}
    prop_hist: dict[str, list[np.ndarray]] = {k: [] for k in env.proprio_keys}
    act_hist: list[np.ndarray] = []
    rew_hist: list[float] = []
    done_hist: list[bool] = []
    plan_ms_list: list[float] = []

    t = 0
    succeeded = False
    while t < max_steps:
        chunk_env, plan = agent.act(belief)                       # (frameskip, action_dim) raw env commands
        plan_ms_list.append(plan.plan_ms)

        executed: list[np.ndarray] = []
        done_flag = False
        for step_a in chunk_env:
            if t >= max_steps:
                break
            # Record state BEFORE executing step_a (matches O_t -> a_t time convention).
            for c in env.cameras:
                rgb_hist[c].append(np.asarray(obs["rgb"][c], dtype=np.uint8))
            for k in env.proprio_keys:
                prop_hist[k].append(np.asarray(obs["proprio"][k], dtype=np.float32))

            next_obs, reward, done, _info = env.step(step_a)
            executed.append(np.asarray(step_a, dtype=np.float32))
            act_hist.append(np.asarray(step_a, dtype=np.float32))
            rew_hist.append(float(reward))
            succeeded = succeeded or bool(env.check_success())
            done_flag = bool(done) or succeeded
            done_hist.append(done_flag)
            obs = next_obs
            t += 1
            if done_flag:
                break

        if done_flag or t >= max_steps:
            break

        # Apply optional camera blackout stress test by zeroing that camera's RGB frame.
        filter_obs = obs
        if (
            blackout_camera is not None
            and blackout_steps > 0
            and blackout_start_step <= t < blackout_start_step + blackout_steps
            and blackout_camera in obs["rgb"]
        ):
            masked_rgb = dict(obs["rgb"])
            masked_rgb[blackout_camera] = np.zeros_like(obs["rgb"][blackout_camera])
            filter_obs = {"rgb": masked_rgb, "proprio": obs["proprio"]}

        # Pad partial trailing chunk only if truncated mid-chunk; normally len(executed) == frameskip.
        exec_arr = np.stack(executed, axis=0)
        if exec_arr.shape[0] == chunk_env.shape[0]:
            belief = agent.step_belief(belief, exec_arr, filter_obs)

    return {
        "task": env.task,
        "prompt": env.prompt,
        "success": bool(succeeded),
        "steps": t,
        "mean_plan_ms": (sum(plan_ms_list) / len(plan_ms_list)) if plan_ms_list else 0.0,
        "actions": np.stack(act_hist, axis=0) if act_hist else np.zeros((0, 1), dtype=np.float32),
        "rgb": {c: np.stack(v, axis=0) for c, v in rgb_hist.items() if v},
        "proprio": {k: np.stack(v, axis=0) for k, v in prop_hist.items() if v},
        "dones": np.asarray(done_hist, dtype=bool),
        "rewards": np.asarray(rew_hist, dtype=np.float32),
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
    _ = device
    s = cfg.suite

    if env_factory is None:
        list_tasks = get_env_hook(str(s.env_name), "list_tasks")
        make_env = get_env_hook(str(s.env_name), "make_env")
        all_tasks = list_tasks(str(s.env_suite))
        active_indices = [idx for idx, _, _ in all_tasks] if s.task_indices is None else list(s.task_indices)

        def _make(tidx: int) -> ManipEnv:
            return make_env({
                "suite": str(s.env_suite),
                "task_idx": tidx,
                "cameras": agent.cameras,
                "proprio_keys": agent.proprio_keys,
                "render_size": int(s.render_size),
            })

        env_factory = _make
    else:
        active_indices = list(task_indices) if task_indices is not None else (
            list(s.task_indices) if s.task_indices is not None else [0]
        )

    write_rollout = get_data_source_hook("rollouts", "write_rollout_episode") if s.save_rollouts_dir else None
    per_task: dict[str, dict[str, Any]] = {}
    all_success = 0
    all_episodes = 0
    plan_ms_all: list[float] = []

    for tidx in active_indices:
        env = env_factory(tidx)
        try:
            task_succ = 0
            task_steps: list[int] = []
            for ep_i in range(int(s.episodes_per_task)):
                ep = run_episode(
                    agent,
                    env,
                    max_steps=int(s.max_steps),
                    init_state_idx=ep_i,
                    blackout_camera=s.blackout_camera,
                    blackout_start_step=int(s.blackout_start_step),
                    blackout_steps=int(s.blackout_steps),
                )
                task_succ += int(ep["success"])
                all_success += int(ep["success"])
                all_episodes += 1
                task_steps.append(int(ep["steps"]))
                plan_ms_all.append(float(ep["mean_plan_ms"]))

                if write_rollout is not None and ep["steps"] > 0:
                    write_rollout(
                        s.save_rollouts_dir,
                        task=ep["task"],
                        prompt=ep["prompt"],
                        success=ep["success"],
                        actions=ep["actions"],
                        rgb=ep["rgb"],
                        proprio=ep["proprio"],
                        dones=ep["dones"],
                        rewards=ep["rewards"],
                        noise_level=float(agent.planner.cfg.noise_scale),
                        control_hz=float(env.control_hz),
                    )
            per_task[env.task] = {
                "success_rate": task_succ / int(s.episodes_per_task),
                "successes": task_succ,
                "episodes": int(s.episodes_per_task),
                "mean_steps": sum(task_steps) / max(len(task_steps), 1),
            }
            log(f"[eval] task={env.task} | success={task_succ}/{int(s.episodes_per_task)} "
                f"({per_task[env.task]['success_rate']:.1%})")
        finally:
            env.close()

    overall_rate = (all_success / all_episodes) if all_episodes > 0 else 0.0
    mean_ms = (sum(plan_ms_all) / len(plan_ms_all)) if plan_ms_all else 0.0
    log(f"[eval] rollout_eval | overall={all_success}/{all_episodes} ({overall_rate:.1%}) | "
        f"mean_plan_ms={mean_ms:.2f}ms | N={agent.planner.cfg.n_samples}, H={agent.planner.cfg.horizon}")
    return {
        "success_rate": overall_rate,
        "successes": all_success,
        "episodes": all_episodes,
        "mean_plan_ms": mean_ms,
        "n_samples": int(agent.planner.cfg.n_samples),
        "horizon": int(agent.planner.cfg.horizon),
        "per_task": per_task,
    }
