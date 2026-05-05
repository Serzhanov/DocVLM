"""Configuration dataclasses loaded from YAML files."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    llm: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    vision: str = "google/siglip-base-patch16-224"
    load_in_4bit: bool = True
    num_visual_tokens: int = 196
    sft_checkpoint: str | None = None
    projector_type: str = "mlp"       # "mlp" | "cross_attn"
    num_queries: int = 32             # cross_attn: learned query tokens output to LLM
    num_heads: int = 8                # cross_attn: attention heads
    use_2d_pos_embed: bool = False    # add 2D sin/cos position embeddings to patch tokens


@dataclass
class DataConfig:
    dataset: str = "naver-clova-ix/cord-v2"
    revision: str | None = None
    train_size: int = 400
    val_size: int = 50
    max_prompt_length: int = 512
    max_target_length: int = 256


@dataclass
class SFTTrainingConfig:
    num_epochs: int = 2
    per_device_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    learning_rate: float = 1e-4
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.1
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    bf16: bool = True
    logging_steps: int = 10
    eval_steps: int = 100
    save_steps: int = 100
    diversity_reg_weight: float = 0.1
    contrastive_weight: float = 0.0
    contrastive_temperature: float = 0.07


@dataclass
class RewardWeights:
    parse: float = 1.0
    schema: float = 1.0
    coverage: float = 3.0
    value_match: float = 2.0
    anti_hack: float = 1.0


@dataclass
class GRPOTrainingConfig:
    num_train_epochs: int = 1
    per_device_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    learning_rate: float = 5e-6
    num_generations: int = 4
    max_completion_length: int = 256
    beta: float = 0.04
    temperature: float = 1.0
    top_p: float = 0.95
    max_grad_norm: float = 0.5
    bf16: bool = True
    logging_steps: int = 5
    baseline_type: str = "grpo"         # "grpo" (within-group std) | "reinforce" (EMA)
    ema_baseline_alpha: float = 0.9     # EMA smoothing factor; only used when baseline_type=reinforce


@dataclass
class SFTConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: SFTTrainingConfig = field(default_factory=SFTTrainingConfig)
    seed: int = 42


@dataclass
class GRPOConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: GRPOTrainingConfig = field(default_factory=GRPOTrainingConfig)
    reward: RewardWeights = field(default_factory=RewardWeights)
    seed: int = 42


def _from_dict(cls: type, d: dict[str, Any]):
    """Recursively instantiate a dataclass from a nested dict."""
    import dataclasses
    if not dataclasses.is_dataclass(cls):
        return d
    field_types = {f.name: f.type for f in dataclasses.fields(cls)}
    kwargs: dict[str, Any] = {}
    for f in dataclasses.fields(cls):
        if f.name not in d:
            continue
        val = d[f.name]
        # Resolve string annotations
        ft = field_types[f.name]
        if isinstance(ft, str):
            import sys
            ft = eval(ft, sys.modules[cls.__module__].__dict__)  # noqa: S307
        if dataclasses.is_dataclass(ft) and isinstance(val, dict):
            val = _from_dict(ft, val)
        elif ft in (int, float, bool) and not isinstance(val, ft):
            val = ft(val)
        kwargs[f.name] = val
    return cls(**kwargs)


def load_sft_config(path: str | Path | None = None) -> SFTConfig:
    if path is None:
        return SFTConfig()
    raw = yaml.safe_load(Path(path).read_text()) or {}
    return _from_dict(SFTConfig, raw)


def load_grpo_config(path: str | Path | None = None) -> GRPOConfig:
    if path is None:
        return GRPOConfig()
    raw = yaml.safe_load(Path(path).read_text()) or {}
    if isinstance(raw.get("reward"), dict) and isinstance(raw["reward"].get("weights"), dict):
        raw["reward"] = raw["reward"]["weights"]
    return _from_dict(GRPOConfig, raw)
