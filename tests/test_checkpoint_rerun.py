"""Mock test for training checkpoint resume pipeline.

Verifies the SFT → GRPO checkpoint handoff end-to-end:
  - SFT writes projector.pt + config.yaml to its run directory
  - GRPO discovers, validates, inherits config, and loads the checkpoint
  - SaveProjectorCallback fires at each Trainer step and saves to the right path
  - build_run_dir creates the expected subdirectory tree

Uses 2 synthetic samples, no model downloads.  Artifacts go to temp/.

Run with:
    pytest tests/test_checkpoint_rerun.py -v
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
from unittest.mock import MagicMock, call

import pytest
import torch
import yaml

from src.config import GRPOConfig, ModelConfig, SFTConfig
from src.model import Projector
from src.train_grpo import (
    _inherit_projector_config,
    build_run_dir as grpo_build_run_dir,
    find_latest_sft_checkpoint,
    resolve_sft_checkpoint_for_grpo,
    validate_sft_checkpoint,
)
from src.train_sft import SaveProjectorCallback, build_run_dir as sft_build_run_dir

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

TEMP_DIR = Path("temp") / "test_checkpoint_rerun"


def _make_projector() -> Projector:
    """Tiny projector for fast weight serialisation (no GPU needed)."""
    return Projector(in_dim=16, hidden_dim=32, out_dim=32)


def _fake_sft_run(
    runs_dir: Path,
    seed: int = 42,
    lr: float = 1e-4,
    projector_type: str = "mlp",
    num_queries: int = 32,
    use_2d_pos_embed: bool = False,
    run_suffix: str = "",
) -> Path:
    """Build a minimal fake SFT run directory with projector.pt + config.yaml.

    Mirrors the layout created by train_sft.run_sft():
        runs/<name>/checkpoints/best/projector.pt
        runs/<name>/config.yaml

    The "run_" prefix ensures the name matches find_latest_sft_checkpoint's
    glob pattern  "*_sft_seed{n}_*"  (requires an underscore before "sft_").
    """
    name = f"run_sft_seed{seed}_lr{lr:.0e}{run_suffix}"
    run_dir = runs_dir / name
    ckpt_dir = run_dir / "checkpoints" / "best"
    ckpt_dir.mkdir(parents=True)

    # Save a real projector so load_projector can verify dtype / shape
    proj = _make_projector()
    torch.save(proj.state_dict(), ckpt_dir / "projector.pt")

    # Write a minimal SFT config.yaml (what _inherit_projector_config reads)
    cfg = SFTConfig(model=ModelConfig(
        projector_type=projector_type,
        num_queries=num_queries,
        use_2d_pos_embed=use_2d_pos_embed,
    ))
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(dataclasses.asdict(cfg), sort_keys=False)
    )
    return run_dir


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def runs_dir(tmp_path: Path) -> Path:
    """Isolated runs/ subtree inside pytest's tmp_path — no cross-test pollution."""
    d = tmp_path / "runs"
    d.mkdir()
    return d


# ---------------------------------------------------------------------------
# 1. validate_sft_checkpoint
# ---------------------------------------------------------------------------


def test_validate_passes_when_projector_exists(runs_dir: Path) -> None:
    run_dir = _fake_sft_run(runs_dir)
    ckpt = run_dir / "checkpoints" / "best"
    result = validate_sft_checkpoint(ckpt)
    assert result == ckpt


def test_validate_raises_when_projector_missing(runs_dir: Path) -> None:
    empty = runs_dir / "no_projector"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="projector.pt"):
        validate_sft_checkpoint(empty)


def test_validate_raises_on_nonexistent_path(runs_dir: Path) -> None:
    with pytest.raises(FileNotFoundError):
        validate_sft_checkpoint(runs_dir / "ghost_run" / "checkpoints" / "best")


# ---------------------------------------------------------------------------
# 2. find_latest_sft_checkpoint
# ---------------------------------------------------------------------------


def test_find_returns_none_when_no_runs(runs_dir: Path) -> None:
    assert find_latest_sft_checkpoint(seed=42, runs_dir=runs_dir) is None


def test_find_returns_checkpoint_for_matching_seed(runs_dir: Path) -> None:
    _fake_sft_run(runs_dir, seed=42)
    result = find_latest_sft_checkpoint(seed=42, runs_dir=runs_dir)
    assert result is not None
    assert (result / "projector.pt").is_file()


def test_find_ignores_wrong_seed(runs_dir: Path) -> None:
    _fake_sft_run(runs_dir, seed=7)
    result = find_latest_sft_checkpoint(seed=42, runs_dir=runs_dir)
    assert result is None


def test_find_returns_latest_of_multiple_runs(runs_dir: Path) -> None:
    """When two SFT runs share the same seed, the alphabetically-last one wins."""
    _fake_sft_run(runs_dir, seed=42, run_suffix="")
    _fake_sft_run(runs_dir, seed=42, run_suffix="_run2")
    result = find_latest_sft_checkpoint(seed=42, runs_dir=runs_dir)
    assert result is not None
    # _run2 sorts after the base name — it should win
    assert "run2" in str(result)


def test_find_ignores_run_without_projector(runs_dir: Path) -> None:
    """A run directory without projector.pt must not be returned."""
    # Build a run dir but omit projector.pt
    bad_run = runs_dir / "sft_seed42_lr1e-04_bad"
    (bad_run / "checkpoints" / "best").mkdir(parents=True)
    # No projector.pt written here
    assert find_latest_sft_checkpoint(seed=42, runs_dir=runs_dir) is None


# ---------------------------------------------------------------------------
# 3. _inherit_projector_config
# ---------------------------------------------------------------------------


def test_inherit_copies_projector_type(runs_dir: Path) -> None:
    run_dir = _fake_sft_run(runs_dir, projector_type="cross_attn")
    ckpt = run_dir / "checkpoints" / "best"
    cfg = GRPOConfig()
    assert cfg.model.projector_type == "mlp"  # default before inheritance
    _inherit_projector_config(cfg, ckpt)
    assert cfg.model.projector_type == "cross_attn"


def test_inherit_copies_num_queries(runs_dir: Path) -> None:
    run_dir = _fake_sft_run(runs_dir, num_queries=64)
    ckpt = run_dir / "checkpoints" / "best"
    cfg = GRPOConfig()
    _inherit_projector_config(cfg, ckpt)
    assert cfg.model.num_queries == 64


def test_inherit_copies_2d_pos_embed(runs_dir: Path) -> None:
    run_dir = _fake_sft_run(runs_dir, use_2d_pos_embed=True)
    ckpt = run_dir / "checkpoints" / "best"
    cfg = GRPOConfig()
    _inherit_projector_config(cfg, ckpt)
    assert cfg.model.use_2d_pos_embed is True


def test_inherit_is_noop_when_config_missing(runs_dir: Path) -> None:
    """If config.yaml is absent, inherit must not crash and leave defaults intact."""
    run_dir = _fake_sft_run(runs_dir, projector_type="cross_attn")
    ckpt = run_dir / "checkpoints" / "best"
    (run_dir / "config.yaml").unlink()  # remove config
    cfg = GRPOConfig()
    _inherit_projector_config(cfg, ckpt)  # must not raise
    assert cfg.model.projector_type == "mlp"  # unchanged


# ---------------------------------------------------------------------------
# 4. resolve_sft_checkpoint_for_grpo
# ---------------------------------------------------------------------------


def test_resolve_uses_explicit_checkpoint(runs_dir: Path) -> None:
    run_dir = _fake_sft_run(runs_dir, seed=42)
    ckpt = run_dir / "checkpoints" / "best"
    cfg = GRPOConfig(model=ModelConfig(sft_checkpoint=str(ckpt)))
    resolved = _resolve_with_custom_runs(cfg, runs_dir)
    assert resolved == ckpt


def _resolve_with_custom_runs(cfg: GRPOConfig, runs_dir: Path) -> Path:
    """Call resolve_sft_checkpoint_for_grpo but redirect runs/ discovery to runs_dir."""
    import src.train_grpo as tg
    original = tg.find_latest_sft_checkpoint

    def patched(seed, runs_dir=runs_dir):  # noqa: ARG001 (override default)
        return original(seed, runs_dir=runs_dir)

    tg.find_latest_sft_checkpoint = patched
    try:
        return resolve_sft_checkpoint_for_grpo(cfg)
    finally:
        tg.find_latest_sft_checkpoint = original


def test_resolve_auto_discovers_sft_checkpoint(runs_dir: Path) -> None:
    run_dir = _fake_sft_run(runs_dir, seed=42)
    ckpt = run_dir / "checkpoints" / "best"
    cfg = GRPOConfig(model=ModelConfig(sft_checkpoint=None), seed=42)
    resolved = _resolve_with_custom_runs(cfg, runs_dir)
    assert resolved == ckpt
    assert cfg.model.sft_checkpoint == str(ckpt)  # stored back in config


def test_resolve_raises_when_no_checkpoint_anywhere(runs_dir: Path) -> None:
    cfg = GRPOConfig(model=ModelConfig(sft_checkpoint=None), seed=42)
    with pytest.raises((ValueError, FileNotFoundError)):
        _resolve_with_custom_runs(cfg, runs_dir)


def test_resolve_falls_back_to_auto_when_configured_path_missing(runs_dir: Path) -> None:
    """If the configured dir doesn't exist but auto-discovery finds one, no error."""
    run_dir = _fake_sft_run(runs_dir, seed=42)
    ckpt = run_dir / "checkpoints" / "best"
    # sft_checkpoint must be a directory path (validate_sft_checkpoint looks for
    # projector.pt inside it), not a file path
    cfg = GRPOConfig(
        model=ModelConfig(sft_checkpoint="/nonexistent/run/checkpoints/best"),
        seed=42,
    )
    resolved = _resolve_with_custom_runs(cfg, runs_dir)
    assert resolved == ckpt


# ---------------------------------------------------------------------------
# 5. SaveProjectorCallback
# ---------------------------------------------------------------------------


def test_save_projector_callback_creates_step_checkpoint(tmp_path: Path) -> None:
    """on_save must call model.save_projector with the correct step directory."""
    run_dir = tmp_path / "run"
    callback = SaveProjectorCallback(run_dir)

    model = MagicMock()
    state = MagicMock()
    state.global_step = 100

    callback.on_save(args=None, state=state, control=None, model=model)

    expected_dir = run_dir / "checkpoints" / "step-100"
    model.save_projector.assert_called_once_with(expected_dir)


def test_save_projector_callback_skips_when_model_is_none(tmp_path: Path) -> None:
    """on_save must not crash when model=None (Trainer sometimes passes None)."""
    callback = SaveProjectorCallback(tmp_path / "run")
    callback.on_save(args=None, state=MagicMock(), control=None, model=None)
    # No exception — test passes implicitly


def test_save_projector_callback_increments_step(tmp_path: Path) -> None:
    """Multiple on_save calls must produce distinct step directories."""
    run_dir = tmp_path / "run"
    callback = SaveProjectorCallback(run_dir)
    model = MagicMock()

    for step in [100, 200, 300]:
        state = MagicMock()
        state.global_step = step
        callback.on_save(args=None, state=state, control=None, model=model)

    assert model.save_projector.call_count == 3
    calls = [c.args[0] for c in model.save_projector.call_args_list]
    assert calls == [
        run_dir / "checkpoints" / "step-100",
        run_dir / "checkpoints" / "step-200",
        run_dir / "checkpoints" / "step-300",
    ]


# ---------------------------------------------------------------------------
# 6. build_run_dir creates the expected subdirectory tree
# ---------------------------------------------------------------------------


def test_sft_build_run_dir_creates_subdirs(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    run_dir = sft_build_run_dir(seed=42, lr=1e-4)
    assert (run_dir / "checkpoints").is_dir()
    assert (run_dir / "tensorboard").is_dir()
    assert (run_dir / "eval").is_dir()


def test_grpo_build_run_dir_creates_subdirs(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    run_dir = grpo_build_run_dir(seed=42, lr=5e-6)
    assert (run_dir / "checkpoints").is_dir()
    assert (run_dir / "tensorboard").is_dir()
    assert (run_dir / "eval").is_dir()


def test_sft_run_dir_suffix_avoids_collision(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    dir1 = sft_build_run_dir(seed=42, lr=1e-4)
    dir2 = sft_build_run_dir(seed=42, lr=1e-4)
    assert dir1 != dir2, "Second run should get a _run2 suffix"
    assert "run2" in dir2.name


# ---------------------------------------------------------------------------
# 7. End-to-end: SFT checkpoint → GRPO inherits and loads
# ---------------------------------------------------------------------------


def test_e2e_sft_to_grpo_checkpoint_handoff(runs_dir: Path, tmp_path: Path) -> None:
    """Full mock pipeline: SFT run → GRPO resolves + inherits → projector loads."""
    # 1. Simulate a finished SFT run with cross_attn projector
    run_dir = _fake_sft_run(
        runs_dir, seed=42, projector_type="cross_attn", num_queries=16
    )
    ckpt_dir = run_dir / "checkpoints" / "best"

    # 2. GRPO config with no explicit checkpoint (auto-discovery path)
    cfg = GRPOConfig(model=ModelConfig(sft_checkpoint=None), seed=42)

    # 3. Resolve — should find and inherit from the SFT run
    resolved = _resolve_with_custom_runs(cfg, runs_dir)
    assert resolved == ckpt_dir
    assert cfg.model.projector_type == "cross_attn"
    assert cfg.model.num_queries == 16

    # 4. Verify the projector weights can actually be loaded into a matching model
    proj = Projector(in_dim=16, hidden_dim=32, out_dim=32)

    class _FakeVLM:
        save_projector = None  # not needed here

        def __init__(self):
            self.projector = proj
            self.cfg = MagicMock()
            self.cfg.projector_type = "mlp"

        def load_projector(self, path):
            from src.model import DocVLM
            DocVLM.load_projector(self, path)

    fake = _FakeVLM()
    fake.load_projector(ckpt_dir)

    # Weights now match what was saved
    saved = torch.load(ckpt_dir / "projector.pt", map_location="cpu", weights_only=True)
    for key, param in fake.projector.named_parameters():
        assert torch.allclose(param.data, saved[key]), f"Param {key} mismatch after load"

    # 5. Log a summary to temp/
    log_dir = TEMP_DIR / "e2e"
    log_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "sft_run": str(run_dir),
        "resolved_ckpt": str(resolved),
        "inherited_projector_type": cfg.model.projector_type,
        "inherited_num_queries": cfg.model.num_queries,
        "projector_pt_size_bytes": (ckpt_dir / "projector.pt").stat().st_size,
    }
    import json
    (log_dir / "handoff_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nHandoff summary written to {log_dir / 'handoff_summary.json'}")
    for k, v in summary.items():
        print(f"  {k}: {v}")
