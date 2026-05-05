"""GRPO training phase: align projector to produce strict JSON via verifiable rewards.

Implements GRPO directly using a HuggingFace Trainer subclass to avoid TRL API
incompatibilities with DocVLM's inputs_embeds-based visual token injection.

Usage:
    python -m src.train_grpo
    python -m src.train_grpo --config configs/grpo.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer, SiglipImageProcessor, TrainingArguments

from src.config import GRPOConfig, load_grpo_config, load_sft_config
from src.data import load_cord_splits
from src.grpo_trainer import (
    VLMGRPOTrainer, grpo_collate, cord_to_hf_dataset, make_weighted_reward_fns,
)
from src.model import build_model
from src.run_utils import save_run_metadata


# ---------------------------------------------------------------------------
# Run hygiene
# ---------------------------------------------------------------------------

def _experiment_tag(cfg: GRPOConfig) -> str:
    parts = []
    if cfg.model.projector_type != "mlp":
        parts.append(cfg.model.projector_type)
    if cfg.model.use_2d_pos_embed:
        parts.append("2dpos")
    if cfg.training.baseline_type != "grpo":
        parts.append(cfg.training.baseline_type)
    return ("_" + "_".join(parts)) if parts else ""


def build_run_dir(seed: int, lr: float, cfg: GRPOConfig | None = None) -> Path:
    tag = _experiment_tag(cfg) if cfg is not None else ""
    base = f"grpo_seed{seed}_lr{float(lr):.0e}{tag}"
    run_dir = Path("runs") / base
    if run_dir.exists():
        i = 2
        while (Path("runs") / f"{base}_run{i}").exists():
            i += 1
        run_dir = Path("runs") / f"{base}_run{i}"
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run_dir / "tensorboard").mkdir(parents=True, exist_ok=True)
    (run_dir / "eval").mkdir(parents=True, exist_ok=True)
    return run_dir


GRPOConfigInput = GRPOConfig | str | Path | None
DEFAULT_GRPO_CONFIG_PATH = Path("configs/grpo.yaml")


def resolve_grpo_config(config: GRPOConfigInput = None) -> tuple[GRPOConfig, str | None]:
    if config is None:
        if DEFAULT_GRPO_CONFIG_PATH.exists():
            return load_grpo_config(DEFAULT_GRPO_CONFIG_PATH), str(DEFAULT_GRPO_CONFIG_PATH)
        return GRPOConfig(), None
    if isinstance(config, GRPOConfig):
        return config, "dataclass object"
    return load_grpo_config(config), str(config)


def validate_sft_checkpoint(path: str | Path) -> Path:
    checkpoint_dir = Path(path)
    projector_path = checkpoint_dir / "projector.pt"
    if not projector_path.is_file():
        raise FileNotFoundError(
            f"SFT checkpoint must point to a directory containing projector.pt; "
            f"missing {projector_path}"
        )
    return checkpoint_dir


def find_latest_sft_checkpoint(seed: int, runs_dir: str | Path = "runs") -> Path | None:
    """Find the newest SFT best checkpoint for the GRPO seed."""
    runs_dir = Path(runs_dir)
    candidates = [
        path
        for path in runs_dir.glob(f"*sft_seed{seed}_*/checkpoints/best")
        if (path / "projector.pt").is_file()
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.parents[1].name)


def _inherit_projector_config(cfg: GRPOConfig, checkpoint: Path) -> None:
    """Copy projector architecture fields from the SFT run's config into cfg.model."""
    sft_run_dir = checkpoint.parent.parent
    sft_config_path = sft_run_dir / "config.yaml"
    if not sft_config_path.exists():
        return
    try:
        sft_cfg = load_sft_config(sft_config_path)
    except Exception:
        return
    cfg.model.projector_type = sft_cfg.model.projector_type
    cfg.model.num_queries = sft_cfg.model.num_queries
    cfg.model.num_heads = sft_cfg.model.num_heads
    cfg.model.use_2d_pos_embed = sft_cfg.model.use_2d_pos_embed
    print(
        f"  projector config inherited from SFT: "
        f"type={cfg.model.projector_type}, "
        f"num_queries={cfg.model.num_queries}, "
        f"use_2d_pos_embed={cfg.model.use_2d_pos_embed}"
    )


def resolve_sft_checkpoint_for_grpo(cfg: GRPOConfig) -> Path:
    """Resolve and store the SFT checkpoint that GRPO should load."""
    if cfg.model.sft_checkpoint:
        try:
            checkpoint = validate_sft_checkpoint(cfg.model.sft_checkpoint)
        except FileNotFoundError as exc:
            latest = find_latest_sft_checkpoint(cfg.seed)
            if latest is None:
                raise FileNotFoundError(
                    f"{exc}\nNo automatic SFT checkpoint found under "
                    f"runs/*_sft_seed{cfg.seed}_*/checkpoints/best."
                ) from exc
            print(f"Configured SFT checkpoint is unavailable: {cfg.model.sft_checkpoint}")
            print(f"Auto-selected latest SFT checkpoint for seed {cfg.seed}: {latest}")
            cfg.model.sft_checkpoint = str(latest)
            _inherit_projector_config(cfg, latest)
            return latest
        cfg.model.sft_checkpoint = str(checkpoint)
        _inherit_projector_config(cfg, checkpoint)
        return checkpoint

    latest = find_latest_sft_checkpoint(cfg.seed)
    if latest is None:
        raise ValueError(
            f"No SFT checkpoint configured and none found under "
            f"runs/*_sft_seed{cfg.seed}_*/checkpoints/best. "
            "Run SFT first or set model.sft_checkpoint."
        )
    print(f"Auto-selected latest SFT checkpoint for seed {cfg.seed}: {latest}")
    cfg.model.sft_checkpoint = str(latest)
    _inherit_projector_config(cfg, latest)
    return latest


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_grpo(config: GRPOConfigInput = None) -> Path:
    cfg, cfg_source = resolve_grpo_config(config)

    import random as _random
    import numpy as _np

    _random.seed(cfg.seed)
    _np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    sft_checkpoint = resolve_sft_checkpoint_for_grpo(cfg)

    run_dir = build_run_dir(cfg.seed, cfg.training.learning_rate, cfg)
    save_run_metadata(run_dir, cfg, cfg_source)
    print(f"Run directory: {run_dir}")

    tokenizer = AutoTokenizer.from_pretrained(cfg.model.llm)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    processor = SiglipImageProcessor.from_pretrained(cfg.model.vision)

    model = build_model(cfg.model, tokenizer)
    model.load_projector(sft_checkpoint)
    print(f"Loaded SFT checkpoint: {sft_checkpoint}")

    train_ds, _ = load_cord_splits(cfg.data, processor, tokenizer, seed=cfg.seed)
    hf_train = cord_to_hf_dataset(train_ds, tokenizer)
    print(f"GRPO train set: {len(hf_train)} samples")

    reward_fns = make_weighted_reward_fns(cfg)

    training_args = TrainingArguments(
        output_dir=str(run_dir / "hf_output"),
        num_train_epochs=cfg.training.num_train_epochs,
        per_device_train_batch_size=cfg.training.per_device_batch_size,
        gradient_accumulation_steps=cfg.training.gradient_accumulation_steps,
        learning_rate=cfg.training.learning_rate,
        max_grad_norm=cfg.training.max_grad_norm,
        bf16=cfg.training.bf16,
        logging_steps=cfg.training.logging_steps,
        logging_dir=str(run_dir / "tensorboard"),
        report_to=["tensorboard"],
        remove_unused_columns=False,
        seed=cfg.seed,
        dataloader_num_workers=0,
        label_names=[],
    )

    trainer = VLMGRPOTrainer(
        model=model,
        args=training_args,
        train_dataset=hf_train,
        data_collator=grpo_collate,
        tokenizer=tokenizer,
        reward_funcs=reward_fns,
        num_generations=cfg.training.num_generations,
        beta=cfg.training.beta,
        max_completion_length=cfg.training.max_completion_length,
        temperature=cfg.training.temperature,
        top_p=cfg.training.top_p,
        baseline_type=cfg.training.baseline_type,
        ema_baseline_alpha=cfg.training.ema_baseline_alpha,
    )

    trainer.train()

    best_dir = run_dir / "checkpoints" / "best"
    model.save_projector(best_dir)
    print(f"Projector saved to {best_dir}")
    print(f"Run complete: {run_dir}")
    return run_dir


def main(config: GRPOConfigInput = None) -> Path:
    return run_grpo(config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    main(args.config)
