"""Smoke tests — run before any real training to verify the environment.

test_imports and test_versions_pinned require no GPU.
test_cuda_available is skipped on CPU-only machines (training requires CUDA).
"""
import pytest

def test_imports():
    """Critical imports work — no GPU required."""
    import torch
    import transformers
    import trl
    import datasets
    import bitsandbytes  # noqa


@pytest.mark.skipif(
    not __import__("torch").cuda.is_available(),
    reason="CUDA not present — training will not run, but imports are fine",
)
def test_cuda_available():
    """CUDA is reachable — required for any training run."""
    import torch
    assert torch.cuda.is_available()


def test_versions_pinned():
    """All critical deps have exact versions in pyproject.toml."""
    import re
    with open("pyproject.toml") as f:
        content = f.read()
    critical = ["torch", "transformers", "trl", "peft", "accelerate", "bitsandbytes"]
    for dep in critical:
        # Match "torch==X.Y.Z" but not "torch>=X.Y" or "torch ~="
        assert re.search(rf'"{dep}==', content), f"{dep} not pinned with == in pyproject.toml"
