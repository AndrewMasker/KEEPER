"""Evaluation entry point for KEEPER: ``python -m keeper.eval [suite=...] [run=...]``."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import time
from typing import Any

import hydra
from omegaconf import DictConfig, OmegaConf, open_dict
import torch

from keeper.agent import KeeperAgent
from keeper.config.schema import register_schemas
from keeper.data.stats import DatasetStats
from keeper.perf import apply_perf, format_perf, perf_summary_dict, resolve_perf
from keeper.progress import fmt_time, log, stage
from keeper.registry import build_model, get_suite
from keeper.runs import load_run, save_config
from keeper.train import pick_device, seed_everything

register_schemas()                                                # must happen before @hydra.main composes configs


def evaluate(
    cfg: DictConfig,
    *,
    target: Any | None = None,
) -> dict[str, Any]:
    """Load run(s), run ``keeper.suites.<cfg.suite.name>.run(cfg, target, device)``, and save ``results.json``.

    Supports two clean modes:
    1. **Single-run diagnostics (``cfg.run``):** loads ``WorldModel`` or
       ``ValueTrainModel`` (with saved ``stats.json``) for offline suites
       (``wm_diagnostics``, ``value_diagnostics``).
    2. **Composed runtime agent (``cfg.wm_run`` + ``cfg.policy_run`` + optional
       ``cfg.value_run``):** assembles a ``KeeperAgent`` sharing ONE frozen
       ``VLMEncoder`` for closed-loop evaluation and Stage-3 rollout collection
       (``rollout_eval``).

    Tests can pass ``target=...`` directly to skip loading from disk.
    """
    t0 = time.perf_counter()
    seed_everything(int(cfg.seed))
    device = pick_device(str(cfg.device))
    perf = resolve_perf(cfg.perf, device)
    suite_fn = get_suite(str(cfg.suite.name))

    log(f"[eval] suite={cfg.suite.name} | device={device} | {format_perf(perf)}")

    if target is None:
        if cfg.wm_run is not None:
            with stage(f"[eval] assembling KeeperAgent (wm={cfg.wm_run}, policy={cfg.policy_run}, value={cfg.value_run})"):
                enc_cfg = OmegaConf.to_container(cfg.encoder, resolve=True) if cfg.encoder is not None else None
                plan_cfg = OmegaConf.to_container(cfg.planner, resolve=True) if cfg.planner is not None else None
                target = KeeperAgent.from_runs(
                    wm_run=cfg.wm_run,
                    policy_run=cfg.policy_run,
                    value_run=cfg.value_run,
                    wm_checkpoint=str(cfg.wm_checkpoint),
                    policy_checkpoint=str(cfg.policy_checkpoint),
                    value_checkpoint=str(cfg.value_checkpoint),
                    planner_cfg=plan_cfg,
                    encoder_cfg=enc_cfg,
                    device=device,
                )
        elif cfg.run is not None:
            run_path = Path(str(cfg.run))
            with stage(f"[eval] loading run {run_path} ({cfg.checkpoint})"):
                run_cfg, model = load_run(run_path, checkpoint=str(cfg.checkpoint), map_location=device)
                if (run_path / "stats.json").is_file() and hasattr(model, "set_stats"):
                    model.set_stats(DatasetStats.load(run_path / "stats.json"))
                with open_dict(cfg):
                    cfg.model = run_cfg.model
                    if "data" in run_cfg and run_cfg.data is not None:
                        cfg.data = run_cfg.data
                target = model.to(device).eval()
                apply_perf(target, perf)
        else:
            with stage(f"[eval] building {cfg.model.name} (fresh weights)"):
                model = build_model(OmegaConf.to_container(cfg.model, resolve=True))
                target = model.to(device).eval()
                apply_perf(target, perf)

    stem = Path(str(cfg.results_dir)) / f"{cfg.name}_{cfg.suite.name}_{time.strftime('%Y%m%d_%H%M%S')}"
    stem.mkdir(parents=True, exist_ok=True)
    with open_dict(cfg):
        cfg.out_stem = str(stem)

    with torch.inference_mode(), torch.autocast(**perf.amp):
        suite_results = suite_fn(cfg, target, device)

    results = {
        "name": str(cfg.name),
        "suite": str(cfg.suite.name),
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "run": cfg.run,
        "wm_run": cfg.wm_run,
        "policy_run": cfg.policy_run,
        "value_run": cfg.value_run,
        "perf": perf_summary_dict(perf),
        "elapsed_seconds": time.perf_counter() - t0,
        **suite_results,
    }
    save_config(stem, cfg)
    out = stem / "results.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    log(f"[eval] wrote {out} ({fmt_time(results['elapsed_seconds'])})")
    return results


@hydra.main(version_base=None, config_path="../configs", config_name="eval")
def main(cfg: DictConfig) -> None:
    """``python -m keeper.eval``: Hydra composes ``configs/eval.yaml`` and runs ``evaluate(cfg)``."""
    evaluate(cfg)


if __name__ == "__main__":  # run as `uv run python -m keeper.eval`
    main()
