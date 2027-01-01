"""Offline CPU tests for the LIBERO data source plugin, downloader, inspector, caching, and datasets.

Zero network downloads and zero simulator dependencies required.

Run offline on CPU::

    uv run pytest tests/test_libero_data.py
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import pickle
import subprocess
import sys
import threading
import types

import h5py
import numpy as np
import pytest
import torch
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf
from PIL import Image
from torch.utils.data import DataLoader

from keeper.config.schema import register_schemas
from keeper.data.base import cache_file_for_episode, detect_noop_steps
from keeper.data.cache import build_token_cache
from keeper.data.config import ENV_DATA_ROOT, MixtureDataConfig, resolve_data_path
from keeper.data.datasets import WindowDataset, build_datasets, compute_train_stats
from keeper.data.inspect import main as inspect_cli_main
from keeper.data.sources.libero.config import DEFAULT_PROPRIO_KEYS, LiberoDataConfig
from keeper.data.sources.libero.download import download_libero, expand_suite_names
from keeper.data.sources.libero.replay import _ensure_libero_config, replay_episode
from keeper.data.sources.libero.source import (
    LiberoSource,
    discover_task_files,
    list_demo_keys,
    orient_libero_frame,
    parse_task_prompt,
    read_demo,
)
from keeper.data.stats import DatasetStats, RunningChannelStats, compute_action_proprio_stats
from keeper.download import download_file
from keeper.encoders import SmolVLM, SmolVLMConfig
from tests.conftest import FakeSmolVLMBackbone, make_fake_libero


# ----------------------------------------------------------- config & boundaries


def test_libero_config_stays_torch_free_and_validates():
    """Data config and LIBERO source modules never import torch, register schemas, and validate invariants."""
    code = (
        "import sys; "
        "import keeper.data.base; "
        "import keeper.data.config; "
        "import keeper.data.sources.libero.config; "
        "import keeper.data.sources.libero.source; "
        "assert 'torch' not in sys.modules, 'torch was imported by data config/source modules'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr

    register_schemas()
    cs = ConfigStore.instance()
    assert cs.load("data/libero_schema.yaml").node == OmegaConf.structured(LiberoDataConfig)
    assert cs.load("data/mixture_schema.yaml").node == OmegaConf.structured(MixtureDataConfig)

    cfg = LiberoDataConfig()
    assert cfg.proprio_keys == list(DEFAULT_PROPRIO_KEYS) and cfg.proprio_dim == 15 and cfg.num_cameras == 2
    assert cfg.cache_stride == 1 and cfg.filter_noops is False and cfg.flip_vertical is True

    with pytest.raises(ValueError, match="unknown LIBERO suite"):
        LiberoDataConfig(suites=["libero_fake"])
    with pytest.raises(ValueError, match="both data.suites and data.val_suites"):
        LiberoDataConfig(suites=["libero_spatial"], val_suites=["libero_spatial"])
    with pytest.raises(ValueError, match="unknown camera"):
        LiberoDataConfig(cameras=["overhead"])
    with pytest.raises(ValueError, match="unknown proprio key"):
        LiberoDataConfig(proprio_keys=["ee_pos", "torques"])
    with pytest.raises(ValueError, match="divisible"):
        LiberoDataConfig(frameskip=4, cache_stride=3)
    with pytest.raises(ValueError, match="cache_stride=1"):
        LiberoDataConfig(use_cache=True, filter_noops=True, cache_stride=2)


def test_resolve_data_path_prefers_explicit_then_env_then_fallback(monkeypatch, tmp_path):
    """Explicit path overrides env var, which overrides fallback (portable external SSD pathing)."""
    ssd_dir = tmp_path / "external_ssd" / "libero"
    monkeypatch.setenv(ENV_DATA_ROOT, str(ssd_dir))
    assert resolve_data_path(None, ENV_DATA_ROOT, "data/libero") == ssd_dir
    explicit = tmp_path / "explicit"
    assert resolve_data_path(explicit, ENV_DATA_ROOT, "data/libero") == explicit
    monkeypatch.delenv(ENV_DATA_ROOT)
    assert resolve_data_path(None, ENV_DATA_ROOT, "data/libero").name == "libero"


# ----------------------------------------------------------- HDF5 reader


def test_orient_libero_frame_flips_vertically_without_horizontal_mirror(fake_libero):
    """Pure vertical flip moves bottom-left red to top-left and bottom-right green to top-right (no L/R mirror)."""
    task = discover_task_files(fake_libero, ["libero_spatial"])[0]
    ep = read_demo(task.path, "demo_0", flip_vertical=True)
    assert ep.rgb is not None and ep.rgb.flags["C_CONTIGUOUS"]
    frame = ep.rgb[0, 0]                                          # (32, 32, 3) upright agentview
    assert tuple(frame[0, 0]) == (255, 0, 0)                      # red stayed on the LEFT (top-left)
    assert tuple(frame[0, -1]) == (0, 255, 0)                     # green stayed on the RIGHT (top-right)

    # Disabling flip_vertical preserves raw OpenGL orientation (markers at bottom).
    raw_ep = read_demo(task.path, "demo_0", flip_vertical=False)
    assert tuple(raw_ep.rgb[0, 0, -1, 0]) == (255, 0, 0)
    with pytest.raises(ValueError, match="expected RGB"):
        orient_libero_frame(np.zeros((16, 16), dtype=np.uint8))


def test_detect_noop_steps_keeps_gripper_transitions_and_parses_prompts(tmp_path):
    """detect_noop_steps marks still-arm + unchanged-gripper steps only, keeping stationary gripper open/close."""
    actions = np.array([
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0],                     # t=0: settling no-op -> True
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0],                     # t=1: still + same gripper -> True
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, +1.0],                     # t=2: arm still, gripper closes -> False (keep!)
        [0.2, 0.0, 0.0, 0.0, 0.0, 0.0, +1.0],                     # t=3: arm moves -> False (keep!)
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, +1.0],                     # t=4: still + same gripper -> True
    ], dtype=np.float32)
    assert detect_noop_steps(actions, eps=1e-4).tolist() == [True, True, False, False, True]

    # Filename fallback strips scene prefix and _demo suffix cleanly.
    p = tmp_path / "LIVING_ROOM_SCENE2_put_both_the_cream_cheese_and_the_butter_in_the_basket_demo.hdf5"
    assert parse_task_prompt(p) == "put both the cream cheese and the butter in the basket"


def test_list_demo_keys_sorts_numerically_and_missing_proprio_fails_loudly(tmp_path):
    """list_demo_keys orders demo_2 before demo_10, and requesting an absent proprio key raises KeyError."""
    p = tmp_path / "sample_demo.hdf5"
    with h5py.File(p, "w") as f:
        data = f.create_group("data")
        for idx in (0, 10, 2):
            g = data.create_group(f"demo_{idx}")
            g.create_dataset("actions", data=np.zeros((4, 7), dtype=np.float32))
            obs = g.create_group("obs")
            obs.create_dataset("ee_pos", data=np.zeros((4, 3), dtype=np.float32))
            obs.create_dataset("agentview_rgb", data=np.zeros((4, 8, 8, 3), dtype=np.uint8))

    with h5py.File(p, "r") as f:
        assert list_demo_keys(f) == ["demo_0", "demo_2", "demo_10"]

    with pytest.raises(KeyError, match="missing proprioception key 'joint_states'"):
        read_demo(p, "demo_0", cameras=["agentview"], proprio_keys=["ee_pos", "joint_states"])


# ----------------------------------------------------------- stats & units


def test_running_channel_stats_and_dataset_stats_unit_roundtrips(fake_libero, tmp_path):
    """RunningChannelStats matches exact mean/std; DatasetStats normalizes/denormalizes actions, proprio subsets, and VLM tokens."""
    rng = np.random.default_rng(42)
    chunks = [rng.normal(loc=2.5, scale=4.0, size=(37, 16)), rng.normal(loc=-1.0, scale=2.0, size=(89, 16))]
    acc = RunningChannelStats(16)
    for c in chunks:
        acc.update(c)
    mean, std = acc.finalize()
    combined = np.concatenate(chunks, axis=0)
    assert np.allclose(mean, combined.mean(axis=0), atol=1e-5)
    assert np.allclose(std, combined.std(axis=0), atol=1e-5)

    src = LiberoSource(LiberoDataConfig(root=str(fake_libero), suites=["libero_spatial"], val_suites=[]))
    eps = src.discover_episodes()
    stats = compute_action_proprio_stats(src, eps)
    src.close()
    assert set(stats.proprio_mean) == set(DEFAULT_PROPRIO_KEYS)
    assert stats.subsets == ["libero/libero_spatial"]
    # Binary gripper {-1, +1} has q01=-1, q99=+1 -> maps -1 -> -1 and +1 -> +1 automatically.
    assert stats.action_q01[6] == pytest.approx(-1.0) and stats.action_q99[6] == pytest.approx(1.0)
    sample_act = torch.tensor([[0.0, 0.1, -0.2, 0.0, 0.0, 0.0, -1.0],
                               [0.1, -0.1, 0.2, 0.0, 0.0, 0.0, +1.0]], dtype=torch.float32)
    norm_act = stats.normalize_actions(sample_act)
    assert norm_act[0, 6].item() == pytest.approx(-1.0) and norm_act[1, 6].item() == pytest.approx(1.0)
    assert torch.allclose(stats.denormalize_actions(norm_act), sample_act, atol=1e-5)
    # Outliers clip cleanly to [-1.5, 1.5].
    huge = np.full((2, 7), 100.0, dtype=np.float32)
    assert np.all(stats.normalize_actions(huge) <= 1.5)

    # Proprio subset (8-D without joint_states) and full 15-D both round-trip cleanly; unknown key fails loudly.
    subset_keys = ["ee_pos", "ee_ori", "gripper_states"]
    raw_p8 = torch.randn(3, 8)
    assert torch.allclose(stats.denormalize_proprio(stats.normalize_proprio(raw_p8, subset_keys), subset_keys), raw_p8, atol=1e-5)
    with pytest.raises(KeyError, match="missing from DatasetStats"):
        stats.normalize_proprio(raw_p8, ["ee_pos", "nonexistent"])

    # VLM token standardization fails before vlm_mean/vlm_std exist, then round-trips once populated.
    with pytest.raises(RuntimeError, match="no vlm_mean/vlm_std"):
        stats.normalize_vlm_tokens(torch.randn(2, 16, 16))
    stats.vlm_mean = np.full((16,), 0.5, dtype=np.float32)
    stats.vlm_std = np.full((16,), 5.5, dtype=np.float32)
    raw_vlm = torch.randn(2, 16, 16) * 5.5 + 0.5
    assert torch.allclose(stats.unnormalize_vlm_tokens(stats.normalize_vlm_tokens(raw_vlm)), raw_vlm, atol=1e-5)

    # Portable JSON save/load round-trip.
    saved = stats.save(tmp_path / "stats.json")
    reloaded = DatasetStats.load(saved)
    assert np.allclose(reloaded.action_q01, stats.action_q01)
    assert np.allclose(reloaded.vlm_std, stats.vlm_std)
    assert reloaded.subsets == ["libero/libero_spatial"]


# ----------------------------------------------------------- download CLI


def test_download_libero_supports_dry_run_skip_and_http_range_resume(tmp_path, capsys):
    """keeper.download lists HF files, streams byte progress, resumes partial .part via HTTP 206, and skips completed files."""
    payload = b"HDF5-FAKE-CONTENT-" * 200                           # 3600 bytes
    rel = "libero_spatial/task_a_demo.hdf5"
    tree_entries = [{"type": "file", "path": rel, "size": len(payload)}]
    requests_seen: list[tuple[str, str | None]] = []

    class _FakeHFHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass                                                   # keep pytest output quiet

        def do_GET(self):
            rng_hdr = self.headers.get("Range")
            requests_seen.append((self.path, rng_hdr))
            if self.path.endswith("/tree/main/libero_spatial"):
                body = json.dumps(tree_entries).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path.endswith(f"/resolve/main/{rel}"):
                if rng_hdr and rng_hdr.startswith("bytes="):
                    start = int(rng_hdr.removeprefix("bytes=").split("-")[0])
                    chunk = payload[start:]
                    self.send_response(206)
                    self.send_header("Content-Length", str(len(chunk)))
                    self.end_headers()
                    self.wfile.write(chunk)
                else:
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
            else:
                self.send_response(404)
                self.end_headers()

    server = HTTPServer(("127.0.0.1", 0), _FakeHFHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        out_dir = tmp_path / "ssd_libero"

        # 1. Dry-run writes nothing to disk.
        download_libero(["libero_spatial"], out_dir, base_url=base, dry_run=True)
        dest = out_dir / "libero_spatial" / "task_a_demo.hdf5"
        assert not dest.exists()
        capsys.readouterr()

        # 2. Seed a partial .part file -> downloader resumes with Range: bytes=1000- and streams byte progress.
        part = dest.with_name(dest.name + ".part")
        part.parent.mkdir(parents=True, exist_ok=True)
        part.write_bytes(payload[:1000])
        paths = download_libero(["libero_spatial"], out_dir, base_url=base)
        out = capsys.readouterr().out
        assert paths == [dest] and dest.read_bytes() == payload and not part.exists()
        assert any(hdr == "bytes=1000-" for _, hdr in requests_seen)
        assert "[download] listing" in out
        assert f"1000/{len(payload)} B" in out and f"{len(payload)}/{len(payload)} B" in out

        # 3. Direct download_file on_progress callback receives start and completion byte counts.
        ticks: list[tuple[int, int]] = []
        direct_dest = tmp_path / "direct.hdf5"
        assert download_file(f"{base}/datasets/r/resolve/main/{rel}", direct_dest,
                             expected_size=len(payload), on_progress=lambda w, t: ticks.append((w, t))) == "downloaded"
        assert ticks[0] == (0, len(payload)) and ticks[-1] == (len(payload), len(payload))

        # 4. Re-running skips the already-complete file without issuing another file GET.
        requests_seen.clear()
        download_libero(["libero_spatial"], out_dir, base_url=base)
        assert not any("/resolve/main/" in p for p, _ in requests_seen)
    finally:
        server.shutdown()
        server.server_close()

    assert expand_suite_names(["target"]) == ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
    assert len(expand_suite_names(["all"])) == 5


# ----------------------------------------------------------- inspect CLI


def test_inspect_cli_prints_summary_saves_preview_media_and_reports_missing_sim(fake_libero, tmp_path, capsys, monkeypatch):
    """keeper.data.inspect prints demo stats, writes upright PNG/GIF previews, initializes LIBERO config cleanly, and checks imports."""
    grid_path = tmp_path / "grid.png"
    gif_path = tmp_path / "anim.gif"
    inspect_cli_main([
        "--root", str(fake_libero),
        "--suite", "libero_spatial",
        "--task-index", "0",
        "--demo", "0",
        "--save-grid", str(grid_path),
        "--save-gif", str(gif_path),
    ])
    out = capsys.readouterr().out
    assert "source : libero" in out
    assert "subset : libero_spatial" in out
    assert "prompt : 'pick up the black bowl'" in out
    assert "no-ops: 3" in out                                      # default noop_steps=(0, 5, 6)
    assert "proprio[joint_states  ]" in out
    assert grid_path.is_file() and Image.open(grid_path).size[0] > 0
    assert gif_path.is_file()

    # --file direct shortcut also works cleanly.
    task = discover_task_files(fake_libero, ["libero_spatial"])[0]
    inspect_cli_main(["--file", str(task.path), "--demo", "0"])
    file_out = capsys.readouterr().out
    assert "episode: demo_0" in file_out

    # _ensure_libero_config writes default config.yaml without importing libero/robosuite/mujoco.
    cfg_dir = tmp_path / "libero_cfg"
    monkeypatch.setenv("LIBERO_CONFIG_PATH", str(cfg_dir))
    _ensure_libero_config()
    assert "libero" not in sys.modules
    cfg_text = (cfg_dir / "config.yaml").read_text(encoding="utf-8")
    for key in ("benchmark_root:", "bddl_files:", "init_states:", "datasets:", "assets:"):
        assert key in cfg_text

    # If `libero` is unavailable (ModuleNotFoundError), replay_episode raises a helpful RuntimeError.
    ep = read_demo(task.path, "demo_0")
    monkeypatch.setitem(sys.modules, "libero", None)
    monkeypatch.setitem(sys.modules, "libero.libero", None)
    with pytest.raises(RuntimeError, match="uv sync"):
        replay_episode(ep)

    # A broken symbol import inside an installed package must surface as ImportError, not a fake "run uv sync".
    fake_pkg = types.ModuleType("libero")
    fake_sub = types.ModuleType("libero.libero")
    fake_envs = types.ModuleType("libero.libero.envs")             # missing OffScreenRenderEnv
    monkeypatch.setitem(sys.modules, "libero", fake_pkg)
    monkeypatch.setitem(sys.modules, "libero.libero", fake_sub)
    monkeypatch.setitem(sys.modules, "libero.libero.envs", fake_envs)
    with pytest.raises(ImportError):
        replay_episode(ep)


# ------------------------------------------------- offline cache & datasets


def test_cache_and_window_dataset_raw_cached_strided_noops_and_splits(fake_libero, tmp_path):
    """build_token_cache + build_datasets work end to end for raw RGB, stride=1/2 caches, no-ops, and named splits."""
    torch.manual_seed(0)
    fake_vlm = SmolVLM(SmolVLMConfig(load_vision=True, load_text=False), backbone=FakeSmolVLMBackbone())
    cache_s1 = tmp_path / "cache_s1"

    # 1. Cache tokens for BOTH suites, while scoping stats.json strictly to training suite libero_spatial!
    all_src = LiberoSource(LiberoDataConfig(root=str(fake_libero), suites=["libero_spatial", "libero_10"], val_suites=[]))
    train_eps = all_src.discover_episodes(subsets=["libero_spatial"])
    all_eps = all_src.discover_episodes()
    stats = build_token_cache(
        all_src, cache_s1, episodes=all_eps, stats_episodes=train_eps,
        cache_stride=1, batch_size=8, encoder=fake_vlm,
    )
    assert stats is not None and stats.vlm_mean is not None and stats.vlm_mean.shape == (16,)
    assert stats.subsets == ["libero/libero_spatial"]              # libero_10 never leaked into stats.json
    assert (cache_s1 / "stats.json").is_file()

    # Cache path is namespaced under <cache>/<source>/<subset>/<task>_tokens.h5 with portable relative attrs.
    sample_cache = cache_file_for_episode(cache_s1, train_eps[0])
    assert sample_cache == cache_s1 / "libero" / "libero_spatial" / "KITCHEN_SCENE1_pick_up_the_black_bowl_tokens.h5"
    with h5py.File(sample_cache, "r") as cf:
        assert str(cf.attrs["source"]) == "libero"
        assert str(cf.attrs["source_rel_path"]) == "libero_spatial/KITCHEN_SCENE1_pick_up_the_black_bowl_demo.hdf5"
        assert cf["data/demo_0/agentview_tokens"].dtype == np.float16
        assert cf["data/demo_0/agentview_tokens"].shape == (24, 16, 16)

    # Re-running cache without overwrite skips all already-encoded tasks cleanly.
    build_token_cache(all_src, cache_s1, episodes=all_eps, stats_episodes=train_eps, cache_stride=1, encoder=fake_vlm)
    all_src.close()

    # 2. Compare raw RGB dataset vs. stride=1 cached dataset via build_datasets(): identical windows, actions, proprio, tokens!
    raw_cfg = LiberoDataConfig(
        root=str(fake_libero), suites=["libero_spatial"], val_suites=["libero_10"],
        use_cache=False, frameskip=4, cache_stride=1,
    )
    cached_cfg = LiberoDataConfig(
        root=str(fake_libero), suites=["libero_spatial"], val_suites=["libero_10"],
        use_cache=True, cache=str(cache_s1), frameskip=4, cache_stride=1,
    )
    ds_raw, val_raw = build_datasets(raw_cfg, num_frames=3, stats=stats)
    ds_cached, val_cached = build_datasets(cached_cfg, num_frames=3)  # auto-loads cache/stats.json

    # 2 tasks x 3 demos x (24 - 12 + 1 = 13 start frames per demo) = 78 windows.
    assert len(ds_raw) == len(ds_cached) == 2 * 3 * (24 - 12 + 1)
    assert list(val_cached.keys()) == ["libero_10"]
    assert ds_cached[0]["step_indices"].tolist() == [0, 4, 8]
    assert ds_cached[1]["step_indices"].tolist() == [1, 5, 9]

    item_raw = ds_raw[1]
    item_cached = ds_cached[1]
    assert item_raw["source"] == "libero" and item_raw["subset"] == "libero_spatial" and item_raw["episode"] == "demo_0"
    assert item_raw["obs"]["visual"].shape == (3, 2, 3, 32, 32) and item_raw["obs"]["visual"].dtype == torch.uint8
    assert item_cached["obs"]["visual"].shape == (3, 2, 16, 16) and item_cached["obs"]["visual"].dtype == torch.float32
    assert item_raw["obs"]["proprio"].shape == (3, 15)
    assert item_raw["action"].shape == (3, 4, 7)
    assert torch.allclose(item_raw["action"], item_cached["action"], atol=1e-6)
    assert torch.allclose(item_raw["obs"]["proprio"], item_cached["obs"]["proprio"], atol=1e-6)

    # Cached tokens match running fake_vlm.encode_images on the raw RGB window (within float16 storage precision).
    encoded_live = fake_vlm.encode_images(item_raw["obs"]["visual"])
    assert torch.allclose(item_cached["obs"]["visual"], encoded_live, atol=1e-2)

    # 3. Named val split reads libero_10 only; DataLoader batching & pickling work cleanly.
    ds_val = val_cached["libero_10"]
    assert all(ep.meta.subset == "libero_10" for ep in ds_val.episodes)
    batch = next(iter(DataLoader(ds_cached, batch_size=4, shuffle=False)))
    assert batch["obs"]["visual"].shape == (4, 3, 2, 16, 16) and batch["action"].shape == (4, 3, 4, 7)
    unpickled = pickle.loads(pickle.dumps(ds_cached))
    assert unpickled._cache_handles == {} and unpickled.source._handles == {}
    assert unpickled[0]["action"].shape == (3, 4, 7)
    ds_raw.close(); ds_cached.close()
    for v in (*val_raw.values(), *val_cached.values()):
        v.close()

    # 4. Combined val_suites + deterministic random val_fraction + on-the-fly filter_noops on the SAME stride=1 cache!
    noop_cfg = LiberoDataConfig(
        root=str(fake_libero), suites=["libero_spatial"], val_suites=["libero_10"],
        val_fraction=0.34, val_split_seed=7,
        use_cache=True, cache=str(cache_s1), frameskip=4, cache_stride=1, filter_noops=True,
        proprio_keys=["ee_pos", "ee_ori", "gripper_states"],       # 8-D proprio subset from the same stats.json!
    )
    ds_noop_train, noop_vals = build_datasets(noop_cfg, num_frames=3)
    assert set(noop_vals.keys()) == {"train_heldout", "libero_10"}
    ds_heldout = noop_vals["train_heldout"]
    # Every task has 3 demos: 2 train + 1 heldout, strictly disjoint per task.
    train_pairs = {(e.meta.task, e.meta.episode_id) for e in ds_noop_train.episodes}
    val_pairs = {(e.meta.task, e.meta.episode_id) for e in ds_heldout.episodes}
    assert len(train_pairs) == 4 and len(val_pairs) == 2 and train_pairs.isdisjoint(val_pairs)
    assert len(ds_noop_train) == 2 * 2 * (21 - 12 + 1)             # 24 - 3 no-ops = 21 steps -> 10 starts/demo
    sample_noop = ds_noop_train[0]
    assert sample_noop["obs"]["proprio"].shape == (3, 8)
    assert 0 not in sample_noop["step_indices"].tolist()
    # compute_train_stats respects val_fraction too (only 4 train episodes, never heldout or libero_10).
    t_stats = compute_train_stats(noop_cfg)
    assert t_stats.n_action_frames == 4 * 24 and t_stats.vlm_mean is not None
    ds_noop_train.close()
    for v in noop_vals.values():
        v.close()

    # 5. cache_stride=2 works end to end and rejects stride mismatches loudly.
    cache_s2 = tmp_path / "cache_s2"
    s2_src = LiberoSource(LiberoDataConfig(root=str(fake_libero), suites=["libero_spatial"], val_suites=[]))
    build_token_cache(s2_src, cache_s2, cache_stride=2, encoder=fake_vlm)
    s2_src.close()
    s2_cfg = LiberoDataConfig(
        root=str(fake_libero), suites=["libero_spatial"], val_suites=[],
        use_cache=True, cache=str(cache_s2), frameskip=4, cache_stride=2,
    )
    ds_s2, _ = build_datasets(s2_cfg, num_frames=3)
    assert isinstance(ds_s2, WindowDataset)
    assert ds_s2[0]["step_indices"].tolist() == [0, 4, 8]
    assert ds_s2[1]["step_indices"].tolist() == [2, 6, 10]         # starts step by cache_stride=2
    ds_s2.close()

    # Loading a stride=2 cache with cache_stride=1 config fails loudly at construction.
    bad_stride_cfg = LiberoDataConfig(
        root=str(fake_libero), suites=["libero_spatial"], val_suites=[],
        use_cache=True, cache=str(cache_s2), frameskip=4, cache_stride=1,
    )
    with pytest.raises(ValueError, match="cache_stride is 2"):
        build_datasets(bad_stride_cfg, num_frames=3)


def test_stats_only_cache_no_stats_flag_and_package_boundaries(tmp_path):
    """--no-stats skips stats, --stats-only computes stats (reusing cache if present), and core data stays isolated."""
    root = make_fake_libero(tmp_path / "libero", suites={"libero_spatial": ["KITCHEN_SCENE1_test_demo.hdf5"]},
                            demos_per_task=2, n_steps=16)
    src = LiberoSource(LiberoDataConfig(root=str(root), suites=["libero_spatial"], val_suites=[]))

    # 1. stats_only without any existing cache writes action/proprio stats with vlm_mean=None.
    out_stats_only = tmp_path / "stats_only"
    stats = build_token_cache(src, out_stats_only, stats_only=True)
    assert stats is not None and stats.vlm_mean is None and (out_stats_only / "stats.json").is_file()
    assert not list(out_stats_only.rglob("*_tokens.h5"))

    # 2. write_stats=False (--no-stats) caches tokens only, then a follow-up stats_only=True streams VLM stats with zero GPU work!
    torch.manual_seed(0)
    fake_vlm = SmolVLM(SmolVLMConfig(load_vision=True, load_text=False), backbone=FakeSmolVLMBackbone())
    out_split = tmp_path / "split_cache"
    assert build_token_cache(src, out_split, write_stats=False, encoder=fake_vlm) is None
    assert not (out_split / "stats.json").exists()
    stats_reused = build_token_cache(src, out_split, stats_only=True)  # no encoder passed!
    assert stats_reused is not None and stats_reused.vlm_mean is not None and stats_reused.n_vlm_tokens > 0
    src.close()

    # 3. Package boundary check (AGENTS.md): core keeper.data.* never imports keeper.models.* or keeper.data.sources.*.
    code = (
        "import sys; "
        "import keeper.data.base, keeper.data.config, keeper.data.stats, "
        "keeper.data.datasets, keeper.data.cache, keeper.data.inspect; "
        "bad_m = [m for m in sys.modules if m.startswith('keeper.models')]; "
        "bad_s = [m for m in sys.modules if m.startswith('keeper.data.sources')]; "
        "assert not bad_m, f'keeper.data imported keeper.models: {bad_m}'; "
        "assert not bad_s, f'core keeper.data imported keeper.data.sources: {bad_s}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
