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
    # Initialize RNGs, resolve hardware/precision settings, and look up the suite plugin.
    t0 = time.perf_counter()                                      # wall-clock start for total eval elapsed_seconds
    seed_everything(int(cfg.seed))                                # lock Python/NumPy/PyTorch RNGs for reproducible evals
    device = pick_device(str(cfg.device))                         # resolve "auto" -> cuda if available else cpu
    perf = resolve_perf(cfg.perf, device)                         # resolve bf16/tf32/compile flags for the active device
    suite_fn = get_suite(str(cfg.suite.name))                     # dynamically import keeper.suites.<name>.run

    log(f"[eval] suite={cfg.suite.name} | device={device} | {format_perf(perf)}")  # announce active suite, device, and precision

    # Resolve the evaluation target: composed KeeperAgent (multi-run), single saved run, or fresh model.
    if target is None:                                            # skip disk loading when tests inject a target directly
        if cfg.wm_run is not None:                                # mode 2: assemble a closed-loop KeeperAgent from saved stage runs
            with stage(f"[eval] assembling KeeperAgent (wm={cfg.wm_run}, policy={cfg.policy_run}, value={cfg.value_run})"):
                enc_cfg = OmegaConf.to_container(cfg.encoder, resolve=True) if cfg.encoder is not None else None    # optional VLM encoder override dict
                plan_cfg = OmegaConf.to_container(cfg.planner, resolve=True) if cfg.planner is not None else None   # optional planner override dict (N, H, noise)
                target = KeeperAgent.from_runs(                     # load WM + policy (+ optional value) sharing one frozen VLM
                    wm_run=cfg.wm_run,                              # Stage-1 world-model run directory
                    policy_run=cfg.policy_run,                      # Stage-2a/3b policy run directory
                    value_run=cfg.value_run,                        # optional Stage-2b/3a value-tower run directory
                    wm_checkpoint=str(cfg.wm_checkpoint),           # checkpoint filename inside wm_run/checkpoints/
                    policy_checkpoint=str(cfg.policy_checkpoint),   # checkpoint filename inside policy_run/checkpoints/
                    value_checkpoint=str(cfg.value_checkpoint),     # checkpoint filename inside value_run/checkpoints/
                    planner_cfg=plan_cfg,                           # runtime test-time planning budget overrides
                    encoder_cfg=enc_cfg,                            # runtime VLM encoder overrides
                    device=device,                                  # target device for all agent submodules
                )
        elif cfg.run is not None:                                 # mode 1: load a single Stage-1 WM or Stage-2/3 Value run
            run_path = Path(str(cfg.run))                         # directory holding config.yaml, stats.json, checkpoints/
            with stage(f"[eval] loading run {run_path} ({cfg.checkpoint})"):
                run_cfg, model = load_run(run_path, checkpoint=str(cfg.checkpoint), map_location=device)  # rebuild model from saved config.yaml + weights
                if (run_path / "stats.json").is_file() and hasattr(model, "set_stats"):                   # restore frozen train-only normalization stats
                    model.set_stats(DatasetStats.load(run_path / "stats.json"))                           # attach action/proprio/VLM channel scale so units match training
                with open_dict(cfg):                              # Hydra configs are struct-locked; unlock to graft run's model/data
                    cfg.model = run_cfg.model                     # pass the trained architecture config down to the suite
                    if "data" in run_cfg and run_cfg.data is not None:  # inherit training data config so offline suites open the same dataset
                        cfg.data = run_cfg.data                   # suite can still select split/batch_size via cfg.suite
                target = model.to(device).eval()                  # move to device and disable dropout / train-only behavior
                apply_perf(target, perf)                          # apply torch.compile / model perf hook if enabled
        else:
            with stage(f"[eval] building {cfg.model.name} (fresh weights)"):
                model = build_model(OmegaConf.to_container(cfg.model, resolve=True))  # build randomly initialized model for smoke tests
                target = model.to(device).eval()                  # move to device in eval mode
                apply_perf(target, perf)                          # apply resolved runtime perf settings

    # Create a timestamped results directory and execute the suite under inference + autocast.
    stem = Path(str(cfg.results_dir)) / f"{cfg.name}_{cfg.suite.name}_{time.strftime('%Y%m%d_%H%M%S')}"  # unique output folder per eval run
    stem.mkdir(parents=True, exist_ok=True)                       # ensure folder exists before the suite writes artifacts
    with open_dict(cfg):                                          # unlock struct config to inject runtime output path
        cfg.out_stem = str(stem)                                  # suites can write extra outputs next to results.json

    with torch.inference_mode(), torch.autocast(**perf.amp):      # disable autograd & version tracking; match resolved bf16/fp32
        suite_results = suite_fn(cfg, target, device)             # invoke plugin suite -> JSON-serializable metric dict

    # Bundle run provenance with suite metrics and persist config.yaml + results.json.
    results = {                                                   # top-level summary payload written to results.json
        "name": str(cfg.name),                                    # experiment label from cfg.name
        "suite": str(cfg.suite.name),                             # evaluated suite plugin name
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),  # local ISO-8601 completion time
        "run": cfg.run,                                           # single-run path (None in KeeperAgent mode)
        "wm_run": cfg.wm_run,                                     # Stage-1 WM run path (None in single-run mode)
        "policy_run": cfg.policy_run,                             # Stage-2a/3b policy run path
        "value_run": cfg.value_run,                               # Stage-2b/3a value run path
        "perf": perf_summary_dict(perf),                          # resolved precision/compile flags for reproducibility
        "elapsed_seconds": time.perf_counter() - t0,              # total end-to-end wall-clock duration in seconds
        **suite_results,                                          # merge suite-specific metrics into top-level JSON
    }
    save_config(stem, cfg)                                        # snapshot fully resolved eval config next to results.json
    out = stem / "results.json"                                   # machine-readable metrics file for tables and plots
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")  # write pretty-printed UTF-8 JSON
    log(f"[eval] wrote {out} ({fmt_time(results['elapsed_seconds'])})")  # report output path and total duration
    return results


@hydra.main(version_base=None, config_path="../configs", config_name="eval")
def main(cfg: DictConfig) -> None:
    """``python -m keeper.eval``: Hydra composes ``configs/eval.yaml`` and runs ``evaluate(cfg)``."""
    evaluate(cfg)                                                 # delegate CLI entry point to the library function


if __name__ == "__main__":  # run as `uv run python -m keeper.eval`
    main()
