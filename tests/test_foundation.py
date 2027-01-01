"""Unit tests for KEEPER core infrastructure: config schemas, perf, progress, registry, and runs.

Run offline on CPU::

    uv run pytest tests/test_foundation.py
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
import types

import pytest
import torch
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf
from omegaconf.errors import ConfigKeyError
from torch import nn

from keeper.config.schema import PerfSettings, TrainPerfSettings, register_schemas
from keeper.perf import (
    ResolvedPerf,
    apply_perf,
    configure_precision,
    format_perf,
    perf_summary_dict,
    resolve_perf,
)
from keeper.progress import Progress, fmt_rate, fmt_time, stage
from keeper.registry import (
    build_data_source,
    build_encoder,
    build_model,
    build_policy,
    build_value,
    get_env_hook,
    get_suite,
)
from keeper.runs import (
    load_checkpoint,
    load_model_state,
    load_run,
    log_metrics,
    model_state,
    save_best_checkpoint,
    save_checkpoint,
    save_config,
)


# ----------------------------------------------------------- config schemas


def test_config_schema_module_stays_torch_free():
    """Importing keeper.config.schema must never pull in PyTorch (AGENTS.md invariant)."""
    code = (
        "import sys; "
        "import keeper.config.schema; "
        "keeper.config.schema.register_schemas(); "
        "assert 'torch' not in sys.modules, 'torch was imported by keeper.config.schema'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_perf_schemas_validate_values_and_reject_unknown_keys():
    """PerfSettings / TrainPerfSettings validate allowed values and fail loudly on unknown keys via OmegaConf."""
    from keeper.encoders.smolvlm.config import SmolVLMConfig

    register_schemas()
    cs = ConfigStore.instance()
    assert cs.load("perf_schema.yaml").node == OmegaConf.structured(PerfSettings)
    assert cs.load("train_perf_schema.yaml").node == OmegaConf.structured(TrainPerfSettings)
    assert cs.load("encoder/smolvlm_schema.yaml").node == OmegaConf.structured(SmolVLMConfig)

    cfg = OmegaConf.structured(TrainPerfSettings)
    assert cfg.precision == "auto" and cfg.fused_optimizer == "auto"
    with pytest.raises(ConfigKeyError):
        OmegaConf.merge(cfg, {"precison": "fp32"})                 # typo must fail loudly

    with pytest.raises(ValueError, match="perf.precision"):
        PerfSettings(precision="fp16")
    with pytest.raises(ValueError, match="perf.compile"):
        PerfSettings(compile="maybe")
    with pytest.raises(ValueError, match="perf.compile_mode"):
        PerfSettings(compile_mode="turbo")
    with pytest.raises(ValueError, match="perf.fused_optimizer"):
        TrainPerfSettings(fused_optimizer="yes")


# --------------------------------------------------------------------- perf


def test_perf_resolves_auto_for_cpu_and_validates():
    """On CPU, auto/bf16 resolve to fp32 with autocast disabled and compile/fused off."""
    cpu = torch.device("cpu")
    perf = resolve_perf(OmegaConf.structured(TrainPerfSettings), cpu)
    assert perf == ResolvedPerf(
        precision="fp32",
        compile=False,
        compile_mode="default",
        fused_optimizer=False,
        amp={"device_type": "cpu", "dtype": torch.bfloat16, "enabled": False},
    )
    assert format_perf(perf, include_train=True) == "precision=fp32, compile=off, fused_optimizer=off"
    assert perf_summary_dict(perf) == {"precision": "fp32", "compile": False, "compile_mode": "default"}

    # Requesting bf16 on CPU gracefully degrades to fp32 so GPU configs run in CPU tests.
    resolved, amp = configure_precision("bf16", cpu)
    assert resolved == "fp32" and amp["enabled"] is False

    # PerfSettings without fused_optimizer defaults fused_optimizer to False.
    eval_perf = resolve_perf(OmegaConf.structured(PerfSettings), cpu)
    assert eval_perf.fused_optimizer is False

    with pytest.raises(ValueError, match="perf.precision"):
        configure_precision("fp8", cpu)
    with pytest.raises(ValueError, match="perf.compile_mode"):
        resolve_perf({"precision": "fp32", "compile": "off", "compile_mode": "bad"}, cpu)


def test_apply_perf_calls_configure_perf_hook():
    """apply_perf dispatches to model.configure_perf(perf) when the hook exists."""
    seen: list[ResolvedPerf] = []

    class DummyModel(nn.Module):
        def configure_perf(self, perf: ResolvedPerf) -> None:
            seen.append(perf)

    perf = resolve_perf(OmegaConf.structured(TrainPerfSettings), torch.device("cpu"))
    apply_perf(DummyModel(), perf)
    assert seen == [perf]


# ----------------------------------------------------------------- progress


def test_fmt_time_and_fmt_rate():
    """fmt_time formats s / m:ss / h:mm:ss; fmt_rate formats s/unit or unit/s and guards <= 0."""
    assert (fmt_time(4.4), fmt_time(185), fmt_time(3723)) == ("4s", "3:05", "1:02:03")
    assert fmt_rate(2.34, "it") == "2.3s/it"
    assert fmt_rate(1.0, "ep") == "1.0s/ep"
    assert fmt_rate(0.25, "it") == "4.0it/s"
    assert fmt_rate(0.0, "it") == "--it/s"
    assert fmt_rate(-0.5, "ep") == "--ep/s"


def test_stage_reports_start_duration_and_ends_tty_line_on_error():
    """stage() logs start/end off a terminal and closes partial TTY lines when an exception is raised."""
    out = io.StringIO()
    with stage("[cache] encoding", stream=out):
        pass
    assert out.getvalue().splitlines() == ["[cache] encoding ...", "[cache] encoding: done in 0s"]

    class FakeTTY(io.StringIO):
        def isatty(self) -> bool:
            return True

    buf = FakeTTY()
    with pytest.raises(RuntimeError, match="boom"):
        with stage("[train] step", stream=buf):
            raise RuntimeError("boom")
    assert buf.getvalue() == "[train] step ... \n"


def test_progress_throttling_warmup_ema_and_cumulative_average(monkeypatch):
    """Progress throttles off-TTY output, skips warmup spikes, adapts via EMA, and supports cumulative average."""
    out = io.StringIO()
    bar = Progress("[train] ep1", total=100, every=3600, stream=out)
    for done in range(1, 101):
        bar.update(done, f"step {done}")
    bar.finish("ok")
    lines = out.getvalue().splitlines()
    assert len(lines) == 3                                         # first update, 100% update, final line
    assert "step 1 " in lines[0] and "ETA" in lines[0]
    assert "100%" in lines[1] and "ETA" not in lines[1]
    assert lines[2].startswith("[train] ep1 done in") and lines[2].endswith("| ok")

    # Warmup skips compile spike on unit 1 and EMA adapts when steps slow down.
    now = [0.0]
    monkeypatch.setattr("keeper.progress.time.time", lambda: now[0])
    out2 = io.StringIO()
    bar2 = Progress("[train] ep2", total=30, every=0.0, stream=out2, warmup=1, smoothing=0.3)
    now[0] = 20.0                                                  # unit 1: 20s compile warmup
    bar2.update(1, "it 1/30")
    for done in range(2, 5):                                       # units 2..4: 1.5s/it
        now[0] += 1.5
        bar2.update(done, f"it {done}/30")
    for done in range(5, 15):                                      # units 5..14: throttled to 6.0s/it
        now[0] += 6.0
        bar2.update(done, f"it {done}/30")
    lines2 = out2.getvalue().splitlines()
    assert "20s elapsed" in lines2[0] and "ETA" not in lines2[0]
    assert "ETA 42s (1.5s/it)" in lines2[1]
    assert "5.9s/it" in lines2[-1]

    # smoothing=0.0 falls back to post-warmup cumulative average.
    now[0] = 0.0
    out3 = io.StringIO()
    bar3 = Progress("[train] ep3", total=10, every=0.0, stream=out3, warmup=1, smoothing=0.0)
    now[0] = 10.0; bar3.update(1, "it 1")
    now[0] = 12.0; bar3.update(2, "it 2")
    now[0] = 18.0; bar3.update(3, "it 3")                          # cumulative avg = 8 / 2 = 4s/it -> 7 * 4 = 28s
    assert "ETA 28s (4.0s/it)" in out3.getvalue().splitlines()[2]

    with pytest.raises(ValueError, match="smoothing"):
        Progress("[t]", total=5, smoothing=1.5)


# ----------------------------------------------------------------- registry


def test_registry_validates_names_rejects_library_packages_and_loads_components(monkeypatch):
    """registry rejects bad identifiers, missing modules, and library packages like blocks, and loads valid ones."""
    with pytest.raises(KeyError, match="not a valid component name"):
        build_model({"name": "blocks.norms"})                      # dotted traversal rejected
    with pytest.raises(KeyError, match="no keeper.models.nonexistent_xyz"):
        build_model({"name": "nonexistent_xyz"})
    with pytest.raises(KeyError, match="has no build\\(\\)"):
        build_model({"name": "blocks"})                            # shared library is not a runnable model
    with pytest.raises(KeyError, match="no keeper.suites.nonexistent_xyz"):
        get_suite("nonexistent_xyz")
    with pytest.raises(KeyError, match="no keeper.data.sources.nonexistent_xyz"):
        build_data_source({"name": "nonexistent_xyz"})
    with pytest.raises(KeyError, match="non-empty string 'name'"):
        build_data_source({})
    with pytest.raises(KeyError, match="not a valid component name"):
        build_encoder({"name": "smolvlm.model"})                   # dotted traversal rejected
    with pytest.raises(KeyError, match="no keeper.encoders.nonexistent_xyz"):
        build_encoder({"name": "nonexistent_xyz"})
    with pytest.raises(KeyError, match="has no build\\(\\)"):
        build_encoder({"name": "base"})                            # protocol module is not an encoder plugin
    with pytest.raises(KeyError, match="has no build\\(\\)"):
        build_encoder({"name": "config"})                          # base config module is not an encoder plugin
    with pytest.raises(KeyError, match="non-empty string 'name'"):
        build_encoder({})
    with pytest.raises(KeyError, match="has no build\\(\\)"):
        build_policy({"name": "base"})                             # policy protocol is not a policy plugin
    with pytest.raises(KeyError, match="has no build\\(\\)"):
        build_value({"name": "base"})                              # value protocol is not a value plugin
    with pytest.raises(KeyError, match="no keeper.envs.nonexistent_xyz"):
        get_env_hook("nonexistent_xyz", "make_env")

    # Dynamically inject a fake model, encoder, data source, and suite module to test the happy path cleanly.
    fake_model_mod = types.ModuleType("keeper.models._fake_test_model")
    fake_model_mod.build = lambda cfg: ("built", cfg["width"])
    fake_encoder_mod = types.ModuleType("keeper.encoders._fake_test_encoder")
    fake_encoder_mod.build = lambda cfg: ("encoder", cfg["model_id"])
    fake_data_mod = types.ModuleType("keeper.data.sources._fake_test_source")
    fake_data_mod.build = lambda cfg: ("source", cfg["root"])
    fake_suite_mod = types.ModuleType("keeper.suites._fake_test_suite")
    fake_suite_mod.run = lambda cfg, model, device: {"ok": True}
    monkeypatch.setitem(sys.modules, "keeper.models._fake_test_model", fake_model_mod)
    monkeypatch.setitem(sys.modules, "keeper.encoders._fake_test_encoder", fake_encoder_mod)
    monkeypatch.setitem(sys.modules, "keeper.data.sources._fake_test_source", fake_data_mod)
    monkeypatch.setitem(sys.modules, "keeper.suites._fake_test_suite", fake_suite_mod)

    assert build_model({"name": "_fake_test_model", "width": 32}) == ("built", 32)
    assert build_encoder({"name": "_fake_test_encoder", "model_id": "fake/vlm"}) == ("encoder", "fake/vlm")
    assert build_policy({"name": "mlp_policy", "d_K": 8, "text_dim": 8}).cfg.name == "mlp_policy"
    assert build_value({"name": "vlm_value", "d_K": 8, "text_dim": 8, "d_V": 8, "n_heads": 2}).cfg.name == "vlm_value"
    assert build_data_source({"name": "_fake_test_source", "root": "/tmp/x"}) == ("source", "/tmp/x")
    assert get_suite("_fake_test_suite")(None, None, None) == {"ok": True}


# --------------------------------------------------------------------- runs


class _ToyModelWithFrozen(nn.Module):
    """Small model with one trainable layer and one frozen pretrained layer omitted from trainable_state_dict()."""

    def __init__(self, width: int = 8):
        """Build a trainable linear head and a frozen backbone."""
        super().__init__()
        self.frozen = nn.Linear(width, width)
        for p in self.frozen.parameters():
            p.requires_grad_(False)
        self.head = nn.Linear(width, width)

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        """Return only trainable head parameters, mimicking excluded SmolVLM weights."""
        return {k: v for k, v in self.state_dict().items() if not k.startswith("frozen.")}


def test_runs_save_load_checkpoints_and_load_run_roundtrip(tmp_path, monkeypatch):
    """save_config, log_metrics, save/load_checkpoint (with frozen keys), save_best_checkpoint, and load_run work end to end."""
    run_dir = tmp_path / "run_0"
    cfg = OmegaConf.create({
        "base": 8,
        "model": {"name": "_toy_run_model", "width": "${base}"},
    })
    save_config(run_dir, cfg)
    loaded_yaml = OmegaConf.load(run_dir / "config.yaml")
    assert loaded_yaml.model.width == 8                            # interpolation resolved on save

    log_metrics(run_dir, {"step": 1, "loss": torch.tensor(0.25)})
    lines = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    assert len(lines) == 1 and lines[0]["step"] == 1 and lines[0]["loss"] == pytest.approx(0.25)

    torch.manual_seed(0)
    model = _ToyModelWithFrozen(width=8)
    assert set(model_state(model)) == {"head.weight", "head.bias"}  # frozen keys omitted

    opt = torch.optim.AdamW(model.head.parameters(), lr=1e-2)
    loss = model.head(model.frozen(torch.randn(2, 8))).pow(2).mean()
    loss.backward()
    opt.step()

    ckpt_path = save_checkpoint(
        run_dir, model, [opt], epoch=3, step=42, keep_epoch=True,
        step_in_epoch=12, epoch_done=False, keep_step=True, best_val_loss=0.15,
    )
    assert ckpt_path == run_dir / "checkpoints" / "last.pt"
    assert (run_dir / "checkpoints" / "epoch_3.pt").exists()
    assert (run_dir / "checkpoints" / "step_42.pt").exists()

    # Fresh model with different head weights loads trainable weights cleanly while keeping its own frozen weights.
    fresh = _ToyModelWithFrozen(width=8)
    frozen_before = fresh.frozen.weight.clone()
    fresh_opt = torch.optim.AdamW(fresh.head.parameters(), lr=1e-2)
    state = load_checkpoint(ckpt_path, fresh, [fresh_opt])
    assert state.epoch == 3 and state.step == 42 and state.step_in_epoch == 12
    assert state.epoch_done is False and state.best_val_loss == pytest.approx(0.15)
    assert torch.allclose(fresh.head.weight, model.head.weight)
    assert torch.allclose(fresh.frozen.weight, frozen_before)      # frozen weights untouched

    # Weights-only best.pt records val_total_loss and rejects optimizer resume.
    best_path = save_best_checkpoint(run_dir, model, epoch=3, step=42, val_loss=0.12)
    best_state = load_checkpoint(best_path, fresh)
    assert best_state.val_total_loss == pytest.approx(0.12)
    with pytest.raises(KeyError, match="no optimizer states"):
        load_checkpoint(best_path, fresh, [fresh_opt])

    # Missing trainable keys or unexpected keys fail loudly.
    with pytest.raises(RuntimeError, match="checkpoint does not match"):
        load_model_state(fresh, {"head.weight": model.head.weight})             # missing head.bias
    with pytest.raises(RuntimeError, match="checkpoint does not match"):
        load_model_state(fresh, {**model_state(model), "extra.weight": torch.zeros(1)})

    # load_run rebuilds via registry, applies overrides, and loads weights + CheckpointState.
    fake_mod = types.ModuleType("keeper.models._toy_run_model")
    fake_mod.build = lambda mcfg: _ToyModelWithFrozen(width=int(mcfg["width"]))
    monkeypatch.setitem(sys.modules, "keeper.models._toy_run_model", fake_mod)

    rebuilt_cfg, rebuilt_model, rebuilt_state = load_run(
        run_dir, checkpoint="last.pt", overrides=["extra_flag=true"], return_state=True,
    )
    assert rebuilt_cfg.extra_flag is True
    assert rebuilt_state.step == 42
    assert torch.allclose(rebuilt_model.head.weight, model.head.weight)
