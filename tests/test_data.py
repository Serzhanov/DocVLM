"""Tests for data loading, normalization, and collation."""
from __future__ import annotations

import json

import torch

from src.data import normalize_cord_gt, build_target, collate_fn, IMG_TOKEN, PROMPT_TEMPLATE


# ---------------------------------------------------------------------------
# normalize_cord_gt
# ---------------------------------------------------------------------------

SAMPLE_GT = {
    "menu": [
        {"nm": "Latte", "price": "4.50"},
        {"nm": "Muffin", "price": {"unitprice": "2.00", "total": "2.00"}},
        {"nm": "", "price": ""},  # empty — should still be included if either is non-empty... or not
    ],
    "total": {"total_price": "6.50"},
}


def test_normalize_extracts_line_items():
    result = normalize_cord_gt(SAMPLE_GT)
    names = [item["name"] for item in result["line_items"]]
    assert "Latte" in names
    assert "Muffin" in names


def test_normalize_extracts_total():
    result = normalize_cord_gt(SAMPLE_GT)
    assert result["total"] == "6.50"


def test_normalize_price_dict():
    result = normalize_cord_gt(SAMPLE_GT)
    muffin = next(i for i in result["line_items"] if i["name"] == "Muffin")
    assert muffin["price"] == "2.00"


def test_normalize_empty_gt():
    result = normalize_cord_gt({})
    assert result["line_items"] == []
    assert result["total"] == ""


def test_build_target_is_valid_json():
    target = build_target(SAMPLE_GT)
    obj = json.loads(target)
    assert "line_items" in obj
    assert "total" in obj


# ---------------------------------------------------------------------------
# Collate function
# ---------------------------------------------------------------------------

def _make_item(seq_len: int, pad_id: int = 0):
    return {
        "pixel_values": torch.randn(3, 224, 224),
        "input_ids": torch.randint(1, 100, (seq_len,)),
        "attention_mask": torch.ones(seq_len, dtype=torch.long),
        "labels": torch.randint(-100, 100, (seq_len,)),
        "ground_truth": '{"line_items":[],"total":""}',
    }


def test_collate_pads_to_max_length():
    batch = [_make_item(5), _make_item(8), _make_item(3)]
    out = collate_fn(batch, pad_token_id=0)
    assert out["input_ids"].shape == (3, 8)
    assert out["attention_mask"].shape == (3, 8)
    assert out["labels"].shape == (3, 8)


def test_collate_padding_is_masked():
    batch = [_make_item(3), _make_item(6)]
    out = collate_fn(batch, pad_token_id=0)
    # First item: positions 3..5 should be padding (mask=0, label=-100)
    assert (out["attention_mask"][0, 3:] == 0).all()
    assert (out["labels"][0, 3:] == -100).all()


def test_collate_pixel_values_stacked():
    batch = [_make_item(4), _make_item(4)]
    out = collate_fn(batch, pad_token_id=0)
    assert out["pixel_values"].shape == (2, 3, 224, 224)


def test_collate_ground_truths_preserved():
    items = [_make_item(4), _make_item(4)]
    items[0]["ground_truth"] = '{"line_items":[{"name":"x","price":"1"}],"total":"1"}'
    out = collate_fn(items, pad_token_id=0)
    assert out["ground_truth"][0] == '{"line_items":[{"name":"x","price":"1"}],"total":"1"}'


# ---------------------------------------------------------------------------
# Prompt structure
# ---------------------------------------------------------------------------

def test_prompt_contains_img_token():
    assert IMG_TOKEN in PROMPT_TEMPLATE


def test_tokenizer_sees_img_token():
    """After adding <IMG> as special token, tokenizer should encode it as single id."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    tok.add_special_tokens({"additional_special_tokens": [IMG_TOKEN]})
    img_id = tok.convert_tokens_to_ids(IMG_TOKEN)
    ids = tok.encode(IMG_TOKEN, add_special_tokens=False)
    assert ids == [img_id], f"<IMG> should encode as single token, got {ids}"
