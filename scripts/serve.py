"""FastAPI inference server for DocVLM receipt extraction.

Requires (not in pyproject.toml — install separately):
    pip install fastapi uvicorn python-multipart

Usage:
    python scripts/serve.py --ckpt runs/<run>/checkpoints/best
    python scripts/serve.py --ckpt runs/<run>/checkpoints/best --host 0.0.0.0 --port 8000

UI:
    Open http://localhost:8000 in a browser to use the upload interface.

Resolution note:
    SiglipImageProcessor squash-resizes any input to 224×224 (the model's training resolution).
    No error is raised for other resolutions, but quality degrades when:
      - The image is very large (>896px) — fine text is lost in downscaling.
      - The aspect ratio is far from 1:1 — squash distorts the image.
    The server returns a resolution_warning field with actionable advice when these
    conditions are detected.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import yaml
from PIL import Image

from src.config import ModelConfig, _from_dict
from src.data import PROMPT_TEMPLATE
from src.model import build_model
from src.rewards import (
    reward_parse, reward_schema, reward_coverage,
    reward_value_match, reward_anti_hack,
)

try:
    import uvicorn
    from fastapi import FastAPI, File, HTTPException, UploadFile
    from fastapi.responses import HTMLResponse
    from pydantic import BaseModel
except ImportError:
    raise SystemExit(
        "FastAPI not installed.\n"
        "Run: pip install fastapi uvicorn python-multipart"
    )

# ---------------------------------------------------------------------------
# Global model state and serialisation lock
# ---------------------------------------------------------------------------

_state: dict[str, Any] = {}
# One inference at a time — prevents OOM from concurrent GPU requests
_lock = Lock()

_STATIC_DIR = Path(__file__).resolve().parent / "static"

# Resolution thresholds that trigger user-facing warnings
_LARGE_DIM_THRESHOLD = 896   # 4× model input; meaningful detail loss below this
_ASPECT_RATIO_THRESHOLD = 2.5

# ---------------------------------------------------------------------------
# Response schema
# ---------------------------------------------------------------------------

class ExtractionResponse(BaseModel):
    extraction: dict | None         # parsed JSON dict, or null if output was malformed
    raw: str                        # raw model output string
    format_adherent: bool
    scores: dict[str, float]        # individual reward component scores
    image_original_size: list[int]  # [width, height] of the uploaded image
    resolution_warning: str | None  # advisory message when resolution causes quality risk

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(title="DocVLM Receipt Extractor", version="0.1")


@app.get("/", response_class=HTMLResponse)
def ui() -> HTMLResponse:
    html_path = _STATIC_DIR / "index.html"
    if not html_path.exists():
        return HTMLResponse("<h1>UI not found</h1><p>scripts/static/index.html is missing.</p>", status_code=404)
    return HTMLResponse(html_path.read_text())


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "checkpoint": _state.get("ckpt_path", ""),
        "device": str(_state.get("device", "")),
    }


@app.post("/extract", response_model=ExtractionResponse)
async def extract(image: UploadFile = File(...)) -> ExtractionResponse:
    if not (image.content_type or "").startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail=f"Expected an image file, got content-type={image.content_type!r}",
        )

    image_bytes = await image.read()
    loop = asyncio.get_event_loop()
    try:
        result = await loop.run_in_executor(None, _run_inference, image_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return ExtractionResponse(**result)


# ---------------------------------------------------------------------------
# Resolution analysis
# ---------------------------------------------------------------------------

def _resolution_warning(w: int, h: int) -> str | None:
    """Return an actionable warning string if image resolution will hurt quality."""
    max_dim = max(w, h)
    aspect = max_dim / max(min(w, h), 1)
    msgs = []

    if max_dim > _LARGE_DIM_THRESHOLD:
        factor = max_dim / 224
        msgs.append(
            f"Image is {w}×{h}px — {factor:.1f}× larger than the model's 224×224 input. "
            f"SigLIP downscales to 224×224, so fine text detail is lost. "
            f"Crop to just the receipt area for better results."
        )

    if aspect > _ASPECT_RATIO_THRESHOLD:
        msgs.append(
            f"Aspect ratio is {aspect:.1f}:1. "
            f"SigLIP squash-resizes to 224×224 (no letterboxing), which distorts "
            f"non-square images and may hurt extraction quality."
        )

    return " | ".join(msgs) if msgs else None


# ---------------------------------------------------------------------------
# Inference (runs in thread-pool executor to avoid blocking the event loop)
# ---------------------------------------------------------------------------

def _run_inference(image_bytes: bytes) -> dict[str, Any]:
    tok = _state["tokenizer"]
    proc = _state["processor"]
    model = _state["model"]
    device = _state["device"]

    try:
        pil = Image.open(BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:
        raise ValueError(f"Cannot decode image: {exc}") from exc

    orig_w, orig_h = pil.size
    warning = _resolution_warning(orig_w, orig_h)

    # SiglipImageProcessor squash-resizes to 224×224 — consistent with training
    pixel_values = proc(images=pil, return_tensors="pt").pixel_values.to(device, dtype=torch.bfloat16)

    enc = tok(PROMPT_TEMPLATE, return_tensors="pt", add_special_tokens=True)
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    with _lock:
        output_ids = model.generate(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=300,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )

    raw = tok.decode(output_ids[0], skip_special_tokens=True).strip()

    try:
        extraction = json.loads(raw)
        if not isinstance(extraction, dict):
            extraction = None
    except (json.JSONDecodeError, ValueError):
        extraction = None

    scores = {
        "parse":       reward_parse([raw])[0],
        "schema":      reward_schema([raw])[0],
        "coverage":    reward_coverage([raw])[0],
        "value_match": reward_value_match([raw])[0],
        "anti_hack":   reward_anti_hack([raw], prompts=[""])[0],
    }

    return {
        "extraction": extraction,
        "raw": raw,
        "format_adherent": scores["parse"] == 1.0 and scores["schema"] == 1.0,
        "scores": scores,
        "image_original_size": [orig_w, orig_h],
        "resolution_warning": warning,
    }


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------

def _load_model(ckpt_path: Path) -> None:
    from transformers import AutoTokenizer, SiglipImageProcessor

    cfg_file = ckpt_path.parent.parent / "config.yaml"
    if not cfg_file.exists():
        raise FileNotFoundError(f"No config.yaml found in {ckpt_path.parent.parent}")

    raw = yaml.safe_load(cfg_file.read_text()) or {}
    model_cfg = _from_dict(ModelConfig, raw.get("model", {}))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading model on {device} from {ckpt_path} ...")

    tokenizer = AutoTokenizer.from_pretrained(model_cfg.llm)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    processor = SiglipImageProcessor.from_pretrained(model_cfg.vision)

    model = build_model(model_cfg, tokenizer)
    model.load_projector(ckpt_path)
    model.eval()
    model = model.to(device)

    _state.update({
        "tokenizer": tokenizer,
        "processor": processor,
        "model": model,
        "device": device,
        "ckpt_path": str(ckpt_path),
    })
    print("Model ready.")


def main() -> None:
    parser = argparse.ArgumentParser(description="DocVLM inference server")
    parser.add_argument(
        "--ckpt", required=True,
        help="Path to checkpoint directory containing projector.pt",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    _load_model(Path(args.ckpt))
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
