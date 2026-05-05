"""Evaluate every best checkpoint in runs/ with a single consistent config.

Discovers all runs/*/checkpoints/best/projector.pt automatically, reads each
run's saved config.yaml for model architecture, evaluates on the same val
split, and writes a JSON summary with per-checkpoint stats and a `best` pointer.

Usage:
    python scripts/eval_all_checkpoints.py
    python scripts/eval_all_checkpoints.py --runs_dir runs/ --n 50 --out eval_summary.json
    python scripts/eval_all_checkpoints.py --skip 2026-05-03_16-57-47  # skip a run by name fragment
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import yaml
from transformers import AutoTokenizer, SiglipImageProcessor

from src.config import DataConfig, ModelConfig, _from_dict
from src.data import load_cord_splits
from src.eval import run_eval, DatasetSlice
from src.model import build_model

# Reward weights applied consistently across all checkpoints
REWARD_WEIGHTS = {
    "reward_parse": 0.1,
    "reward_schema": 0.1,
    "reward_coverage": 8.0,
    "reward_value_match": 4.0,
    "reward_anti_hack": 3.0,
}

# Base data config — same val split for every checkpoint
BASE_DATA = DataConfig(
    dataset="naver-clova-ix/cord-v2",
    revision="7f0115a4b758a71d6473b8d085751692da2fef98",
    val_size=50,
)


def find_checkpoints(runs_dir: Path) -> list[Path]:
    """Return all runs/*/checkpoints/best directories that have projector.pt."""
    return sorted(
        p.parent
        for p in runs_dir.glob("*/checkpoints/best/projector.pt")
    )


def load_run_config(ckpt_path: Path) -> tuple[ModelConfig, int]:
    """Read ModelConfig and seed from the run's saved config.yaml."""
    run_dir = ckpt_path.parent.parent
    cfg_file = run_dir / "config.yaml"
    if not cfg_file.exists():
        raise FileNotFoundError(f"No config.yaml in {run_dir}")
    raw = yaml.safe_load(cfg_file.read_text()) or {}
    model_cfg = _from_dict(ModelConfig, raw.get("model", {}))
    seed = int(raw.get("seed", 42))
    return model_cfg, seed


def score_results(results: list[dict[str, Any]]) -> dict[str, float]:
    n = len(results)
    keys = ["reward_parse", "reward_schema", "reward_coverage", "reward_value_match", "reward_anti_hack"]
    raw = {k: sum(r[k] for r in results) / n for k in keys}
    weighted_total = sum(raw[k] * REWARD_WEIGHTS[k] for k in keys)
    far = sum(1 for r in results if r["format_adherent"]) / n * 100
    return {
        "far": far,
        "weighted_total": weighted_total,
        "raw_parse": raw["reward_parse"],
        "raw_schema": raw["reward_schema"],
        "raw_coverage": raw["reward_coverage"],
        "raw_value_match": raw["reward_value_match"],
        "raw_anti_hack": raw["reward_anti_hack"],
    }


def eval_checkpoint(
    ckpt_path: Path,
    device: torch.device,
    n_samples: int,
) -> dict[str, Any]:
    run_dir = ckpt_path.parent.parent
    label = run_dir.name

    print(f"\n{'─'*60}")
    print(f"  {label}")

    model_cfg, seed = load_run_config(ckpt_path)
    print(f"  projector={model_cfg.projector_type}  2d_pos={model_cfg.use_2d_pos_embed}  seed={seed}")

    tokenizer = AutoTokenizer.from_pretrained(model_cfg.llm)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    processor = SiglipImageProcessor.from_pretrained(model_cfg.vision)

    # Use consistent val split (BASE_DATA config, run-specific seed)
    data_cfg = BASE_DATA
    _, val_ds = load_cord_splits(data_cfg, processor, tokenizer, seed=seed)

    eval_ds = DatasetSlice(val_ds, n_samples)

    model = build_model(model_cfg, tokenizer)
    model.load_projector(ckpt_path)
    model.eval()
    model = model.to(device)

    results = run_eval(model, eval_ds, tokenizer, device)
    stats = score_results(results)

    print(
        f"  FAR={stats['far']:.1f}%  cov={stats['raw_coverage']:.3f}"
        f"  vm={stats['raw_value_match']:.3f}  anti={stats['raw_anti_hack']:.3f}"
        f"  weighted={stats['weighted_total']:.3f}"
    )

    del model
    torch.cuda.empty_cache()

    return {
        "run": label,
        "checkpoint": str(ckpt_path),
        "projector_type": model_cfg.projector_type,
        "use_2d_pos_embed": model_cfg.use_2d_pos_embed,
        "seed": seed,
        "n_samples": len(eval_ds),
        **stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Eval all best checkpoints")
    parser.add_argument("--runs_dir", default="runs", help="Root runs directory")
    parser.add_argument("--n", type=int, default=50, help="Samples per checkpoint")
    parser.add_argument("--out", default="eval_summary.json", help="Output JSON path")
    parser.add_argument("--skip", nargs="*", default=[], help="Skip runs whose name contains any of these strings")
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  |  Samples per checkpoint: {args.n}")

    checkpoints = find_checkpoints(runs_dir)
    if args.skip:
        checkpoints = [
            c for c in checkpoints
            if not any(s in str(c) for s in args.skip)
        ]
    print(f"Found {len(checkpoints)} checkpoints")

    all_results: list[dict[str, Any]] = []
    for ckpt in checkpoints:
        try:
            result = eval_checkpoint(ckpt, device, args.n)
            all_results.append(result)
        except Exception as e:
            print(f"  ERROR: {e} — skipping")

    if not all_results:
        print("No results collected.")
        return

    # Rank by weighted_total (primary), FAR (secondary)
    ranked = sorted(all_results, key=lambda r: (r["weighted_total"], r["far"]), reverse=True)
    best = ranked[0]

    summary = {
        "timestamp": datetime.now().isoformat(),
        "n_samples": args.n,
        "reward_weights": REWARD_WEIGHTS,
        "n_checkpoints": len(all_results),
        "best": best,
        "ranking": [
            {"rank": i + 1, "run": r["run"], "weighted_total": r["weighted_total"], "far": r["far"]}
            for i, r in enumerate(ranked)
        ],
        "checkpoints": all_results,
    }

    out_path = Path(args.out)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n{'='*60}")
    print(f"Best checkpoint: {best['run']}")
    print(f"  FAR={best['far']:.1f}%  weighted_total={best['weighted_total']:.3f}")
    print(f"\nFull ranking:")
    for entry in summary["ranking"]:
        print(f"  #{entry['rank']:2d}  {entry['weighted_total']:.3f}  FAR={entry['far']:.1f}%  {entry['run']}")
    print(f"\nSummary saved to {out_path}")


if __name__ == "__main__":
    main()
