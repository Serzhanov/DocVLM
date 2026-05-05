"""Shape and gradient tests for DocVLM. Run before any training.

All tests use CPU + tiny random tensors to avoid requiring GPU or downloaded weights.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from src.model import Projector, DocVLM, IMG_TOKEN


# ---------------------------------------------------------------------------
# Projector unit tests (no LLM/vision needed)
# ---------------------------------------------------------------------------

def test_projector_shape():
    proj = Projector(in_dim=768, hidden_dim=2048, out_dim=2048)
    x = torch.randn(2, 196, 768)
    out = proj(x)
    assert out.shape == (2, 196, 2048), f"Expected (2, 196, 2048), got {out.shape}"


def test_projector_is_trainable():
    proj = Projector()
    assert sum(p.numel() for p in proj.parameters() if p.requires_grad) > 0


# ---------------------------------------------------------------------------
# Splice unit test (isolated, no models)
# ---------------------------------------------------------------------------

class _MinimalSplicer(nn.Module):
    """Minimal stand-in to test _splice without loading real models."""

    def __init__(self, img_token_id: int, num_visual_tokens: int = 4):
        super().__init__()
        self.img_token_id = img_token_id
        self.num_visual_tokens = num_visual_tokens
        # Dummy projector so named_parameters exist
        self.projector = nn.Linear(1, 1)

    _splice = DocVLM._splice  # borrow the method


def test_splice_output_length():
    """Spliced sequence length must equal T - 1 + N_v."""
    N_v = 4
    splicer = _MinimalSplicer(img_token_id=99, num_visual_tokens=N_v)

    B, T, D = 2, 6, 8
    text_embeds = torch.randn(B, T, D)
    visual = torch.randn(B, N_v, D)
    # Place placeholder at position 2
    input_ids = torch.zeros(B, T, dtype=torch.long)
    input_ids[:, 2] = 99
    attention_mask = torch.ones(B, T, dtype=torch.long)
    labels = torch.full((B, T), -100, dtype=torch.long)
    labels[:, 3:] = 1  # some non-masked positions after placeholder

    out_embeds, out_mask, out_labels = splicer._splice(
        text_embeds, visual, input_ids, attention_mask, labels
    )

    expected_len = T - 1 + N_v
    assert out_embeds.shape == (B, expected_len, D)
    assert out_mask.shape == (B, expected_len)
    assert out_labels is not None and out_labels.shape == (B, expected_len)


def test_splice_visual_positions_are_masked_in_labels():
    """Visual token positions must be -100 in labels."""
    N_v = 4
    splicer = _MinimalSplicer(img_token_id=99, num_visual_tokens=N_v)

    B, T, D = 1, 6, 8
    text_embeds = torch.randn(B, T, D)
    visual = torch.randn(B, N_v, D)
    input_ids = torch.zeros(B, T, dtype=torch.long)
    input_ids[:, 2] = 99
    attention_mask = torch.ones(B, T, dtype=torch.long)
    labels = torch.arange(T).unsqueeze(0).expand(B, T).clone()

    _, _, out_labels = splicer._splice(
        text_embeds, visual, input_ids, attention_mask, labels
    )

    assert out_labels is not None
    # Positions 2..2+N_v must be -100
    assert (out_labels[0, 2 : 2 + N_v] == -100).all(), (
        f"Visual positions not masked: {out_labels[0, 2:2+N_v]}"
    )


def test_splice_attention_mask_ones_at_visual_positions():
    N_v = 4
    splicer = _MinimalSplicer(img_token_id=99, num_visual_tokens=N_v)

    B, T, D = 1, 6, 8
    text_embeds = torch.randn(B, T, D)
    visual = torch.randn(B, N_v, D)
    input_ids = torch.zeros(B, T, dtype=torch.long)
    input_ids[:, 2] = 99
    # Simulate some padding (zeros) after the placeholder
    attention_mask = torch.tensor([[1, 1, 1, 0, 0, 0]], dtype=torch.long)

    _, out_mask, _ = splicer._splice(
        text_embeds, visual, input_ids, attention_mask, labels=None
    )

    assert (out_mask[0, 2 : 2 + N_v] == 1).all(), "Visual positions must be attended"


def test_splice_no_labels_returns_none():
    N_v = 4
    splicer = _MinimalSplicer(img_token_id=99, num_visual_tokens=N_v)
    B, T, D = 1, 5, 8
    text_embeds = torch.randn(B, T, D)
    visual = torch.randn(B, N_v, D)
    input_ids = torch.zeros(B, T, dtype=torch.long)
    input_ids[:, 1] = 99
    attention_mask = torch.ones(B, T, dtype=torch.long)

    _, _, out_labels = splicer._splice(
        text_embeds, visual, input_ids, attention_mask, labels=None
    )
    assert out_labels is None


# ---------------------------------------------------------------------------
# DocVLM integration tests (skip if no CUDA / weights unavailable)
# ---------------------------------------------------------------------------

pytestmark_gpu = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="GPU required for full model tests"
)


@pytest.fixture(scope="module")
def small_model():
    """Load real DocVLM (downloads ~1.5GB — only runs when GPU present)."""
    pytest.importorskip("bitsandbytes")
    from transformers import AutoTokenizer
    from src.config import ModelConfig
    from src.model import build_model

    tokenizer = AutoTokenizer.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    cfg = ModelConfig(load_in_4bit=True)
    model = build_model(cfg, tokenizer)
    return model, tokenizer


@pytestmark_gpu
def test_forward_shape(small_model):
    model, tokenizer = small_model
    B = 2
    fake_img = torch.randn(B, 3, 224, 224, device="cuda", dtype=torch.bfloat16)
    enc = tokenizer(
        [f"{IMG_TOKEN} Extract data:", f"{IMG_TOKEN} Extract data:"],
        return_tensors="pt",
        padding=True,
    ).to("cuda")
    out = model(pixel_values=fake_img, input_ids=enc.input_ids, attention_mask=enc.attention_mask)
    T = enc.input_ids.shape[1]
    expected_seq = T - 1 + model.num_visual_tokens
    assert out.logits.shape[:2] == (B, expected_seq), f"Got {out.logits.shape}"


@pytestmark_gpu
def test_only_projector_grads(small_model):
    model, tokenizer = small_model
    fake_img = torch.randn(1, 3, 224, 224, device="cuda", dtype=torch.bfloat16)
    enc = tokenizer(f"{IMG_TOKEN} data", return_tensors="pt").to("cuda")
    labels = enc.input_ids.clone()
    out = model(
        pixel_values=fake_img,
        input_ids=enc.input_ids,
        attention_mask=enc.attention_mask,
        labels=labels,
    )
    out.loss.backward()
    for name, p in model.named_parameters():
        if "projector" in name:
            assert p.grad is not None and p.grad.abs().sum() > 0, f"{name} has no grad"
        else:
            assert p.grad is None, f"Frozen param {name} has gradient (leak!)"


@pytestmark_gpu
def test_visual_signal_flows(small_model):
    model, tokenizer = small_model
    model.eval()
    img_a = torch.randn(1, 3, 224, 224, device="cuda", dtype=torch.bfloat16)
    img_b = torch.randn(1, 3, 224, 224, device="cuda", dtype=torch.bfloat16)
    enc = tokenizer(f"{IMG_TOKEN} data", return_tensors="pt").to("cuda")
    with torch.no_grad():
        out_a = model(pixel_values=img_a, **enc)
        out_b = model(pixel_values=img_b, **enc)
    diff = (out_a.logits - out_b.logits).abs().mean().item()
    assert diff > 1e-4, f"Visual signal not flowing (diff={diff})"
