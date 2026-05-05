"""Re-run training for existing runs using their saved config.yaml files.

Each re-run creates a fresh timestamped directory under runs/ — nothing is overwritten.
For GRPO runs the saved sft_checkpoint path is used; if it no longer exists the script
falls back to the latest SFT checkpoint for that seed (existing auto-resolution logic).

Usage:
    # Re-run all SFT and GRPO runs found in runs/
    python scripts/rerun_checkpoints.py

    # Re-run only SFT runs
    python scripts/rerun_checkpoints.py --phase sft

    # Re-run specific runs matching a name fragment
    python scripts/rerun_checkpoints.py --filter seed41 cross_attn

    # Dry-run: print what would be executed without training
    python scripts/rerun_checkpoints.py --dry_run

    # Skip runs matching a name fragment
    python scripts/rerun_checkpoints.py --skip reinforce
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def find_runs(runs_dir: Path, phase: str | None) -> list[tuple[str, Path, Path]]:
    """Return (phase, run_dir, config_path) for each run that has a config.yaml."""
    results = []
    for run_dir in sorted(runs_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        cfg_path = run_dir / "config.yaml"
        if not cfg_path.exists():
            continue
        name = run_dir.name
        if "_sft_" in name:
            detected = "sft"
        elif "_grpo_" in name:
            detected = "grpo"
        else:
            continue
        if phase is not None and detected != phase:
            continue
        results.append((detected, run_dir, cfg_path))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-run training from saved run configs")
    parser.add_argument("--runs_dir", default="runs", help="Root runs directory")
    parser.add_argument(
        "--phase", choices=["sft", "grpo"], default=None,
        help="Only re-run this phase (default: both)",
    )
    parser.add_argument(
        "--filter", nargs="*", default=[],
        help="Only include runs whose name contains ALL of these strings",
    )
    parser.add_argument(
        "--skip", nargs="*", default=[],
        help="Exclude runs whose name contains any of these strings",
    )
    parser.add_argument(
        "--dry_run", action="store_true",
        help="Print what would be run without executing training",
    )
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    runs = find_runs(runs_dir, args.phase)

    # Apply --filter and --skip
    if args.filter:
        runs = [(p, d, c) for p, d, c in runs if all(f in d.name for f in args.filter)]
    if args.skip:
        runs = [(p, d, c) for p, d, c in runs if not any(s in d.name for s in args.skip)]

    if not runs:
        print("No matching runs found.")
        return

    print(f"Found {len(runs)} run(s) to re-run:\n")
    for phase, run_dir, cfg_path in runs:
        print(f"  [{phase.upper()}]  {run_dir.name}")
    print()

    if args.dry_run:
        print("--dry_run: stopping here, no training executed.")
        return

    # Lazy imports so --dry_run works without GPU/model weights
    from src.train_sft import run_sft
    from src.train_grpo import run_grpo

    for i, (phase, run_dir, cfg_path) in enumerate(runs, 1):
        print(f"\n{'='*60}")
        print(f"[{i}/{len(runs)}] Re-running {phase.upper()}: {run_dir.name}")
        print(f"  Config: {cfg_path}")
        print(f"{'='*60}")

        try:
            if phase == "sft":
                new_run_dir = run_sft(cfg_path)
            else:
                new_run_dir = run_grpo(cfg_path)
            print(f"  -> New run: {new_run_dir}")
        except Exception as exc:
            print(f"  ERROR: {exc}")
            print("  Continuing with next run...")

    print(f"\nDone. {len(runs)} run(s) attempted.")


if __name__ == "__main__":
    main()
