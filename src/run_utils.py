"""Shared run metadata utilities for SFT and GRPO training."""
from __future__ import annotations

import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml


def save_run_metadata(run_dir: Path, cfg: Any, cfg_source: str | None) -> None:
    """Persist config, git sha, pip env, and launch command for reproducibility."""
    (run_dir / "config.yaml").write_text(yaml.safe_dump(asdict(cfg), sort_keys=False))
    (run_dir / "config_source.txt").write_text(cfg_source or "dataclass defaults")

    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except subprocess.CalledProcessError:
        sha = "no-git"
    (run_dir / "git_sha.txt").write_text(sha)

    try:
        env = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    except subprocess.CalledProcessError:
        env = "pip freeze failed"
    env += f"\nsys.version={sys.version}"
    try:
        import torch as _torch
        env += f"\ntorch.version.cuda={_torch.version.cuda}"
        env += f"\ntorch.cuda.get_device_name={_torch.cuda.get_device_name(0) if _torch.cuda.is_available() else 'N/A'}"
    except Exception:
        pass
    (run_dir / "env.txt").write_text(env)

    (run_dir / "cmd.txt").write_text(" ".join(sys.argv))
