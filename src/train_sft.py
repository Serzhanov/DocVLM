"""SFT training phase: bootstrap basic JSON output from CORD-v2.

Usage:
    python -m src.train_sft
    python -m src.train_sft --config configs/sft.yaml
"""
from __future__ import annotations

import argparse
import functools
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import (
    AutoTokenizer,
    SiglipImageProcessor,
    TrainingArguments,
    Trainer,
    TrainerCallback,
)

from src.config import SFTConfig, load_sft_config
from src.data import collate_fn, load_cord_splits
from src.model import DocVLM, build_model
from src.run_utils import save_run_metadata


# ---------------------------------------------------------------------------
# Run hygiene
# ---------------------------------------------------------------------------

def _experiment_tag(cfg: SFTConfig) -> str:
    parts = []
    if cfg.model.projector_type != "mlp":
        parts.append(cfg.model.projector_type)
    if cfg.model.use_2d_pos_embed:
        parts.append("2dpos")
    return ("_" + "_".join(parts)) if parts else ""


def build_run_dir(seed: int, lr: float, cfg: SFTConfig | None = None) -> Path:
    tag = _experiment_tag(cfg) if cfg is not None else ""
    base = f"sft_seed{seed}_lr{lr:.0e}{tag}"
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


SFTConfigInput = SFTConfig | str | Path | None


def resolve_sft_config(config: SFTConfigInput = None) -> tuple[SFTConfig, str | None]:
    if config is None:
        return SFTConfig(), None
    if isinstance(config, SFTConfig):
        return config, "dataclass object"
    return load_sft_config(config), str(config)


# ---------------------------------------------------------------------------
# Custom Trainer that understands DocVLM's extra inputs
# ---------------------------------------------------------------------------

class VLMTrainer(Trainer):
    """Trainer subclass that forwards pixel_values to DocVLM.forward."""

    def __init__(
        self,
        *args,
        diversity_reg_weight: float = 0.1,
        contrastive_weight: float = 0.0,
        contrastive_temperature: float = 0.07,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.diversity_reg_weight = diversity_reg_weight
        self.contrastive_weight = contrastive_weight
        self.contrastive_temperature = contrastive_temperature

    def compute_loss(self, model: DocVLM, inputs: dict[str, Any], return_outputs: bool = False, **kwargs):
        pixel_values = inputs.pop("pixel_values")
        # ground_truth is only needed by reward fns, not SFT loss
        inputs.pop("ground_truth", None)

        outputs = model(
            pixel_values=pixel_values,
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            labels=inputs.get("labels"),
        )
        loss = outputs.loss

        proj = getattr(model, "_last_projected", None)
        if proj is not None and proj.shape[0] > 1:
            proj_mean = F.normalize(proj.float().mean(dim=1), dim=-1)  # (B, D)
            B = proj_mean.shape[0]
            sim_mat = proj_mean @ proj_mean.T  # (B, B)
            mask = ~torch.eye(B, dtype=torch.bool, device=sim_mat.device)
            off_diag = sim_mat[mask]

            # Diversity regularization: soft penalty on mean pairwise similarity
            if self.diversity_reg_weight > 0:
                loss = loss + self.diversity_reg_weight * off_diag.mean()

            # InfoNCE contrastive loss: treat each image as its own positive,
            # push all off-diagonal pairs apart via cross-entropy over similarities.
            if self.contrastive_weight > 0:
                scaled = sim_mat / self.contrastive_temperature
                labels = torch.arange(B, device=proj_mean.device)
                loss = loss + self.contrastive_weight * F.cross_entropy(scaled, labels)

        return (loss, outputs) if return_outputs else loss

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        if torch.cuda.is_available():
            device = next(self.model.parameters()).device
            logs["gpu_mem_gb"] = torch.cuda.memory_allocated(device) / 1024 ** 3
        super().log(logs)

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        inputs = self._prepare_inputs(inputs)
        pixel_values = inputs.pop("pixel_values")
        inputs.pop("ground_truth", None)
        with torch.no_grad():
            outputs = model(
                pixel_values=pixel_values,
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                labels=inputs.get("labels"),
            )
        loss = outputs.loss
        return loss.detach(), None, None


class SaveProjectorCallback(TrainerCallback):
    """Save only projector weights at each checkpoint and track the eval-best."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.best_eval_loss = float("inf")

    def on_save(self, args, state, control, model=None, **kwargs):
        if model is not None:
            ckpt_dir = self.run_dir / "checkpoints" / f"step-{state.global_step}"
            model.save_projector(ckpt_dir)

    def on_evaluate(self, args, state, control, model=None, metrics=None, **kwargs):
        if model is None or metrics is None:
            return
        eval_loss = metrics.get("eval_loss", float("inf"))
        if eval_loss < self.best_eval_loss:
            self.best_eval_loss = eval_loss
            model.save_projector(self.run_dir / "checkpoints" / "best")
            print(f"  ↑ new best eval_loss {eval_loss:.4f} — projector saved to checkpoints/best")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_sft(config: SFTConfigInput = None) -> Path:
    cfg, cfg_source = resolve_sft_config(config)

    import random as _random
    import numpy as _np

    _random.seed(cfg.seed)
    _np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    run_dir = build_run_dir(cfg.seed, cfg.training.learning_rate, cfg)
    save_run_metadata(run_dir, cfg, cfg_source)

    print(f"Run directory: {run_dir}")

    # Tokenizer + processor
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.llm)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    processor = SiglipImageProcessor.from_pretrained(cfg.model.vision)

    # Model
    model = build_model(cfg.model, tokenizer)

    # Data
    train_ds, val_ds = load_cord_splits(cfg.data, processor, tokenizer, seed=cfg.seed)
    print(f"Train: {len(train_ds)} samples, Val: {len(val_ds)} samples")

    pad_id = tokenizer.pad_token_id
    my_collate = functools.partial(collate_fn, pad_token_id=pad_id)

    training_args = TrainingArguments(
        output_dir=str(run_dir / "hf_output"),
        num_train_epochs=cfg.training.num_epochs,
        per_device_train_batch_size=cfg.training.per_device_batch_size,
        per_device_eval_batch_size=cfg.training.per_device_batch_size,
        gradient_accumulation_steps=cfg.training.gradient_accumulation_steps,
        learning_rate=cfg.training.learning_rate,
        lr_scheduler_type=cfg.training.lr_scheduler_type,
        warmup_ratio=cfg.training.warmup_ratio,
        weight_decay=cfg.training.weight_decay,
        max_grad_norm=cfg.training.max_grad_norm,
        bf16=cfg.training.bf16,
        logging_steps=cfg.training.logging_steps,
        eval_strategy="steps",
        eval_steps=cfg.training.eval_steps,
        save_steps=cfg.training.save_steps,
        save_total_limit=3,
        logging_dir=str(run_dir / "tensorboard"),
        report_to=["tensorboard"],
        dataloader_num_workers=0,
        remove_unused_columns=False,
        label_names=["labels"],
        seed=cfg.seed,
    )

    ckpt_cb = SaveProjectorCallback(run_dir)
    trainer = VLMTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=my_collate,
        callbacks=[ckpt_cb],
        diversity_reg_weight=cfg.training.diversity_reg_weight,
        contrastive_weight=cfg.training.contrastive_weight,
        contrastive_temperature=cfg.training.contrastive_temperature,
    )

    trainer.train()

    best_dir = run_dir / "checkpoints" / "best"
    if (best_dir / "projector.pt").exists():
        print(f"Best projector (eval_loss {ckpt_cb.best_eval_loss:.4f}) already saved to {best_dir}")
    else:
        # eval_steps never fired (e.g. training set smaller than eval_steps) — save final weights
        model.save_projector(best_dir)
        print(f"Projector saved to {best_dir} (final epoch — no eval ran)")
    print(f"Run complete: {run_dir}")
    return run_dir


def main(config: SFTConfigInput = None) -> Path:
    return run_sft(config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    main(args.config)
