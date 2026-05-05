"""CORD-v2 dataset loading, normalization, and collation for DocVLM training."""
from __future__ import annotations

import json
import random
from typing import Any, Optional

import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, SiglipImageProcessor

from src.config import DataConfig

IMG_TOKEN = "<IMG>"

# TinyLlama-Chat format: <|system|>...</s><|user|>...</s><|assistant|>
# The model generates content immediately after <|assistant|>\n
_SYSTEM = "You are a document data extraction assistant. Output only valid JSON, no preamble."
_USER = (
    f"{IMG_TOKEN}\n"
    "Extract all tabular data from this receipt. "
    "Output ONLY a JSON object with keys 'line_items' "
    "(a list of objects with 'name' and 'price') and 'total' (a string)."
)
PROMPT_TEMPLATE = f"<|system|>\n{_SYSTEM}</s>\n<|user|>\n{_USER}</s>\n<|assistant|>\n"


def normalize_cord_gt(gt_parse: dict[str, Any]) -> dict[str, Any]:
    """Flatten CORD-v2 nested gt_parse into {"line_items": [...], "total": "..."}.

    CORD-v2 structure:
      gt_parse.menu[].nm        -> line item name
      gt_parse.menu[].price     -> line item price (may be a string or sub-dict)
      gt_parse.total.total_price -> receipt total
    """
    line_items: list[dict[str, str]] = []

    menu_raw = gt_parse.get("menu", [])
    menu_list = [menu_raw] if isinstance(menu_raw, dict) else (menu_raw if isinstance(menu_raw, list) else [])
    for entry in menu_list:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("nm", "")).strip()
        # price may be a plain string, a sub-dict with unitprice/total, or absent
        # (some entries only have unitprice at the top level — fall back to it)
        price_raw = entry.get("price", entry.get("unitprice", ""))
        if isinstance(price_raw, dict):
            price = str(price_raw.get("total", price_raw.get("unitprice", ""))).strip()
        else:
            price = str(price_raw).strip()

        if name or price:
            line_items.append({"name": name, "price": price})

    total_block = gt_parse.get("total", {})
    if isinstance(total_block, dict):
        total = str(
            total_block.get("total_price", total_block.get("creditcardprice", ""))
        ).strip()
    else:
        total = str(total_block).strip()

    return {"line_items": line_items, "total": total}


def build_target(gt_parse: dict[str, Any]) -> str:
    """Return compact JSON string of the normalized ground truth."""
    return json.dumps(normalize_cord_gt(gt_parse), ensure_ascii=False, separators=(",", ":"))


class CordDataset(Dataset):
    """CORD-v2 split wrapped for DocVLM.

    Each item returns:
      pixel_values   : FloatTensor (3, 224, 224) — SigLIP-preprocessed
      input_ids      : LongTensor (T,)
      attention_mask : LongTensor (T,)
      labels         : LongTensor (T,) — prompt positions are -100
      ground_truth   : str — compact JSON for reward functions
    """

    def __init__(
        self,
        hf_split,
        processor: SiglipImageProcessor,
        tokenizer: AutoTokenizer,
        cfg: DataConfig,
    ) -> None:
        self.data = hf_split
        self.processor = processor
        self.tokenizer = tokenizer
        self.max_prompt_length = cfg.max_prompt_length
        self.max_target_length = cfg.max_target_length
        self.prompt = PROMPT_TEMPLATE

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = self.data[idx]

        # Image → pixel_values
        image = sample["image"].convert("RGB")
        pv = self.processor(images=image, return_tensors="pt").pixel_values.squeeze(0)
        # pv: (3, 224, 224) float32; model casts to bfloat16 internally

        # CORD-v2 stores everything in a 'ground_truth' JSON string:
        # {"gt_parse": {"menu": [...], "total": {...}}, "meta": {...}}
        raw_gt = sample.get("ground_truth", "{}")
        if isinstance(raw_gt, str):
            raw_gt = json.loads(raw_gt)
        gt_parse = raw_gt.get("gt_parse", {})
        target = build_target(gt_parse)
        ground_truth = target  # kept as string for reward functions

        # Tokenize prompt
        prompt_enc = self.tokenizer(
            self.prompt,
            add_special_tokens=True,
            max_length=self.max_prompt_length,
            truncation=True,
        )
        prompt_ids: list[int] = prompt_enc["input_ids"]

        # Tokenize target (no special tokens — it's a continuation)
        target_enc = self.tokenizer(
            target,
            add_special_tokens=False,
            max_length=self.max_target_length,
            truncation=True,
        )
        target_ids: list[int] = target_enc["input_ids"]

        # Add EOS after target
        eos = self.tokenizer.eos_token_id or self.tokenizer.pad_token_id
        if eos is not None:
            target_ids = target_ids + [eos]

        # Concatenate: full sequence = prompt + target
        input_ids = prompt_ids + target_ids
        # Labels: -100 for prompt tokens, actual ids for target tokens
        labels = ([-100] * len(prompt_ids)) + target_ids

        attention_mask = [1] * len(input_ids)

        return {
            "pixel_values": pv,
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "ground_truth": ground_truth,
        }


def collate_fn(batch: list[dict[str, Any]], pad_token_id: int) -> dict[str, Any]:
    """Right-pad input_ids, attention_mask, labels to batch-max length."""
    pixel_values = torch.stack([x["pixel_values"] for x in batch])
    ground_truths = [x["ground_truth"] for x in batch]

    max_len = max(x["input_ids"].shape[0] for x in batch)

    padded_ids = []
    padded_mask = []
    padded_labels = []

    for x in batch:
        seq_len = x["input_ids"].shape[0]
        pad_len = max_len - seq_len

        padded_ids.append(
            torch.cat([x["input_ids"], torch.full((pad_len,), pad_token_id, dtype=torch.long)])
        )
        padded_mask.append(
            torch.cat([x["attention_mask"], torch.zeros(pad_len, dtype=torch.long)])
        )
        padded_labels.append(
            torch.cat([x["labels"], torch.full((pad_len,), -100, dtype=torch.long)])
        )

    return {
        "pixel_values": pixel_values,
        "input_ids": torch.stack(padded_ids),
        "attention_mask": torch.stack(padded_mask),
        "labels": torch.stack(padded_labels),
        "ground_truth": ground_truths,
    }


def load_cord_splits(
    cfg: DataConfig,
    processor: SiglipImageProcessor,
    tokenizer: AutoTokenizer,
    seed: int = 42,
) -> tuple[CordDataset, CordDataset]:
    """Download CORD-v2 from HF hub, slice to cfg sizes, return train+val datasets."""
    from datasets import load_dataset

    kwargs: dict[str, Any] = {"path": cfg.dataset}
    if cfg.revision:
        kwargs["revision"] = cfg.revision

    raw = load_dataset(**kwargs)

    rng = random.Random(seed)

    def _slice(split_name: str, n: int):
        split = raw[split_name]
        indices = list(range(len(split)))
        rng.shuffle(indices)
        return split.select(indices[:n])

    train_hf = _slice("train", cfg.train_size)
    # CORD-v2 has a "validation" split
    val_split = "validation" if "validation" in raw else "test"
    val_hf = _slice(val_split, cfg.val_size)

    train_ds = CordDataset(train_hf, processor, tokenizer, cfg)
    val_ds = CordDataset(val_hf, processor, tokenizer, cfg)

    return train_ds, val_ds
