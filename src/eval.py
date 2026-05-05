"""Evaluation script: compute Format Adherence Rate on held-out CORD-v2 samples.

Usage:
    python -m src.eval --ckpt runs/<run_id>/checkpoints/best --config configs/sft.yaml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer, SiglipImageProcessor

from src.config import load_sft_config
from src.data import load_cord_splits
from src.model import DocVLM, build_model
from src.rewards import (
    reward_parse, reward_schema, reward_coverage,
    reward_value_match, reward_anti_hack,
)


class DatasetSlice:
    """A fixed-size view over the first n items of a dataset."""

    def __init__(self, ds, n: int) -> None:
        self._ds, self._n = ds, min(n, len(ds))

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, i: int):
        return self._ds[i]


@torch.inference_mode()
def run_eval(
    model: DocVLM,
    dataset,
    tokenizer: AutoTokenizer,
    device: torch.device,
    max_new_tokens: int = 300,
    batch_size: int = 16,
) -> list[dict[str, Any]]:
    """Run evaluation with batched generation for GPU efficiency.

    Batching amortises the cost of loading 1.1B LLM weights across multiple
    sequences simultaneously, reducing wall-clock time by ~3-4x vs batch_size=1.
    max_new_tokens=300 covers any valid target JSON without burning the full
    512-token budget on repetition floods.
    """
    results = []
    pad_id = tokenizer.pad_token_id

    for batch_start in range(0, len(dataset), batch_size):
        batch_end = min(batch_start + batch_size, len(dataset))
        samples = [dataset[i] for i in range(batch_start, batch_end)]

        # Stack pixel values: (B, 3, 224, 224)
        pixel_values = torch.stack(
            [s["pixel_values"] for s in samples]
        ).to(device, dtype=torch.bfloat16)

        # Extract prompt-only ids and left-pad to uniform length within the batch
        prompt_ids_list = [
            s["input_ids"][: int((s["labels"] == -100).sum().item())]
            for s in samples
        ]
        max_prompt_len = max(ids.size(0) for ids in prompt_ids_list)

        padded_ids, padded_mask = [], []
        for ids in prompt_ids_list:
            pad_len = max_prompt_len - ids.size(0)
            padded_ids.append(
                torch.cat([torch.full((pad_len,), pad_id, dtype=torch.long), ids])
            )
            padded_mask.append(
                torch.cat([torch.zeros(pad_len, dtype=torch.long), torch.ones(ids.size(0), dtype=torch.long)])
            )

        input_ids = torch.stack(padded_ids).to(device)
        attention_mask = torch.stack(padded_mask).to(device)

        # Batched generate — returns (B, T_new), new tokens only
        output_ids = model.generate(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
            eos_token_id=tokenizer.eos_token_id,
        )

        for i, sample in enumerate(samples):
            idx = batch_start + i
            ground_truth = sample["ground_truth"]
            completion = tokenizer.decode(output_ids[i], skip_special_tokens=True).strip()

            parse_r = reward_parse([completion])[0]
            schema_r = reward_schema([completion])[0]
            coverage_r = reward_coverage([completion], ground_truth=[ground_truth])[0]
            value_r = reward_value_match([completion], ground_truth=[ground_truth])[0]
            anti_r = reward_anti_hack([completion], prompts=[""], ground_truth=[ground_truth])[0]

            results.append({
                "idx": idx,
                "completion": completion,
                "ground_truth": ground_truth,
                "reward_parse": parse_r,
                "reward_schema": schema_r,
                "reward_coverage": coverage_r,
                "reward_value_match": value_r,
                "reward_anti_hack": anti_r,
                "format_adherent": parse_r == 1.0 and schema_r == 1.0,
            })

        print(f"  [{batch_end}/{len(dataset)}]")

    return results


def print_summary(results: list[dict[str, Any]]) -> None:
    n = len(results)
    far = sum(1 for r in results if r["format_adherent"]) / n * 100

    print("\n=== Evaluation Results ===")
    print(f"Samples evaluated : {n}")
    print(f"Format Adherence Rate: {far:.1f}%")
    print(f"  reward_parse    : {sum(r['reward_parse'] for r in results)/n:.3f}")
    print(f"  reward_schema   : {sum(r['reward_schema'] for r in results)/n:.3f}")
    print(f"  reward_coverage : {sum(r['reward_coverage'] for r in results)/n:.3f}")
    print(f"  reward_value_match: {sum(r['reward_value_match'] for r in results)/n:.3f}")
    print(f"  reward_anti_hack: {sum(r['reward_anti_hack'] for r in results)/n:.3f}")

    # Print 3 sample outputs
    print("\n--- Sample outputs ---")
    for r in results[:3]:
        print(f"[{r['idx']}] GT:   {r['ground_truth'][:120]}")
        print(f"[{r['idx']}] Pred: {r['completion'][:120]}")
        print()


def main(ckpt: str, cfg_path: str, num_samples: int = 50) -> None:
    cfg = load_sft_config(cfg_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(cfg.model.llm)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    processor = SiglipImageProcessor.from_pretrained(cfg.model.vision)

    model = build_model(cfg.model, tokenizer)
    model.load_projector(ckpt)
    model.eval()
    # __init__ already co-locates all components on the LLM's device.
    # Only call .to() for non-quantized models; 4-bit bitsandbytes models
    # cannot be moved after loading and are already on the correct device.
    if not cfg.model.load_in_4bit:
        model = model.to(device)

    # Use val split for evaluation
    _, val_ds = load_cord_splits(cfg.data, processor, tokenizer, seed=cfg.seed)
    eval_ds = DatasetSlice(val_ds, num_samples)
    print(f"Evaluating {len(eval_ds)} samples from val split...")

    results = run_eval(model, eval_ds, tokenizer, device)
    print_summary(results)

    # Save per-sample jsonl
    ckpt_path = Path(ckpt)
    run_dir = ckpt_path.parent.parent
    eval_dir = run_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    out_path = eval_dir / "results.jsonl"
    with out_path.open("w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Per-sample results saved to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--config", default="configs/sft.yaml")
    parser.add_argument("--num_samples", type=int, default=50)
    args = parser.parse_args()
    main(args.ckpt, args.config, args.num_samples)
