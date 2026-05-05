from __future__ import annotations

from src.config import GRPOConfig, SFTConfig, load_grpo_config, load_sft_config
from src.train_grpo import (
    find_latest_sft_checkpoint,
    resolve_grpo_config,
    resolve_sft_checkpoint_for_grpo,
)
from src.train_sft import resolve_sft_config


def test_sft_config_defaults_without_path():
    cfg = load_sft_config()
    assert isinstance(cfg, SFTConfig)
    assert cfg.model.llm == "TinyLlama/TinyLlama-1.1B-Chat-v1.0"


def test_grpo_config_defaults_without_path():
    cfg = load_grpo_config()
    assert isinstance(cfg, GRPOConfig)
    assert cfg.training.num_generations == 4


def test_sft_config_loads_from_path():
    cfg, source = resolve_sft_config("configs/sft.yaml")
    assert isinstance(cfg, SFTConfig)
    assert source == "configs/sft.yaml"


def test_sft_config_accepts_dataclass_object():
    cfg, source = resolve_sft_config(SFTConfig(seed=123))
    assert cfg.seed == 123
    assert source == "dataclass object"


def test_grpo_config_loads_from_path():
    cfg, source = resolve_grpo_config("configs/grpo.yaml")
    assert isinstance(cfg, GRPOConfig)
    assert source == "configs/grpo.yaml"


def test_grpo_config_defaults_to_project_yaml():
    cfg, source = resolve_grpo_config()
    assert isinstance(cfg, GRPOConfig)
    assert source == "configs/grpo.yaml"
    # sft_checkpoint may be set to a run path in the project yaml — just verify
    # it's either None or a non-empty string (both are valid for this test)
    assert cfg.model.sft_checkpoint is None or isinstance(cfg.model.sft_checkpoint, str)


def test_find_latest_sft_checkpoint_matches_seed(tmp_path):
    # Names match the format produced by build_run_dir: sft_seed{seed}_lr{lr}
    older = tmp_path / "sft_seed42_lr1e-04" / "checkpoints" / "best"
    newer = tmp_path / "sft_seed42_lr3e-04" / "checkpoints" / "best"
    other_seed = tmp_path / "sft_seed123_lr3e-04" / "checkpoints" / "best"
    for path in (older, newer, other_seed):
        path.mkdir(parents=True)
        (path / "projector.pt").write_bytes(b"")

    assert find_latest_sft_checkpoint(seed=42, runs_dir=tmp_path) == newer


def test_resolve_sft_checkpoint_for_grpo_sets_config(tmp_path, monkeypatch):
    checkpoint = tmp_path / "runs" / "sft_seed42_lr3e-04" / "checkpoints" / "best"
    checkpoint.mkdir(parents=True)
    (checkpoint / "projector.pt").write_bytes(b"")
    monkeypatch.chdir(tmp_path)

    cfg = GRPOConfig(seed=42)

    assert resolve_sft_checkpoint_for_grpo(cfg) == checkpoint.relative_to(tmp_path)
    assert cfg.model.sft_checkpoint == str(checkpoint.relative_to(tmp_path))


def test_grpo_config_accepts_dataclass_object():
    cfg, source = resolve_grpo_config(GRPOConfig(seed=123))
    assert cfg.seed == 123
    assert source == "dataclass object"
