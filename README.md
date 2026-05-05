# Doc VLM — Receipt JSON Extraction with RL Alignment

A custom Vision-Language Model that pulls tabular data out of scanned receipt images into strict JSON. A frozen vision encoder and a frozen LLM, bridged by a trainable projection layer — first trained with SFT, then aligned with GRPO.

## Architecture

```
[Receipt image (B, 3, 224, 224)]
            │
            ▼
┌───────────────────────────────┐
│  SigLIP-base-patch16-224      │  FROZEN — google/siglip-base-patch16-224
│  outputs (B, 196, 768)        │  86M params, not in optimizer
└───────────────────────────────┘
            │  196 patch tokens, dim=768
            ▼
┌───────────────────────────────┐
│  Projector MLP                │  TRAINABLE — only component with gradients
│  768 → 2048 → 2048 (GELU)    │  ~5.7M params (~0.8% of total)
└───────────────────────────────┘
            │  (B, 196, 2048), cast to LLM dtype
            ▼
┌──────────────────────────────────────────────────────────┐
│  [system prompt] [<IMG>] [user instruction]              │
│                    │                                     │
│         replaced by 196 visual tokens                    │
│              via inputs_embeds splice                    │
│                                                          │
│  TinyLlama/TinyLlama-1.1B-Chat-v1.0        FROZEN        │
│  714M params (4-bit NF4), not in optimizer               │
└──────────────────────────────────────────────────────────┘
            │
            ▼
  {"line_items": [{"name": "Latte", "price": "4.50"}], "total": "4.50"}
```

About 0.8% of parameters are trainable. The vision encoder and LLM are strictly frozen across both training phases.

## Design Decisions

### Vision encoder — why SigLIP over CLIP

SigLIP (`google/siglip-base-patch16-224`) uses a sigmoid pairwise loss instead of softmax contrastive. In practice that gives better-calibrated patch-level features for document images: CLIP is tuned for natural-image / caption retrieval, while SigLIP's objective lets locally discriminative patches (individual characters, price digits) contribute signal independently. The image processor also normalizes for the contrast ranges typical of scanned documents.

### LLM — why TinyLlama-1.1B-Chat

TinyLlama-1.1B-Chat is instruction-tuned, so it already follows prompt formats like `"Extract EVERY line item..."` without SFT having to teach prompt compliance from scratch. Its hidden dimension is 2048, which lines up exactly with the projector output — no extra up/down-projection. Loading in 4-bit NF4 (bitsandbytes) keeps it under 1GB of GPU memory, leaving room for the projector, optimizer state, and GRPO completions.

### Visual token routing — how `_splice()` works

A standard LLM forward pass takes integer token IDs and looks them up in an embedding table. Visual tokens have no vocabulary entry, so I skip the embedding table and work directly at the `inputs_embeds` level:

1. Tokenize the prompt with a single `<IMG>` placeholder → `input_ids (B, T)`
2. Look up text embeddings: `llm.get_input_embeddings()(input_ids)` → `(B, T, 2048)`
3. Find the `<IMG>` position in each sequence
4. Replace it with the 196 projected visual embeddings → sequence length becomes `T - 1 + 196`
5. Build attention mask of matching length; splice labels in lockstep with visual positions masked to `-100` (excluded from loss)
6. Call `llm(inputs_embeds=..., attention_mask=..., labels=...)`

The splice is implemented in `DocVLM._splice()` ([src/model.py](src/model.py)) and tested for shape correctness and gradient flow in `tests/test_model.py`.

### Projector — MLP vs cross-attention resampler

Two projector architectures, implemented and compared head to head:

**MLP** (`projector_type: mlp`): the same two-layer MLP applied independently to each of the 196 patch tokens. Simple, 5.7M params, passes all 196 tokens to the LLM. The risk is collapse — without a structural reason to differentiate across images, it can settle on near-constant output.

**Cross-attention resampler** (`projector_type: cross_attn`): 32 learned query vectors that cross-attend to the 196 SigLIP patches via multi-head attention. Outputs 32 tokens instead of 196. Structurally resists collapse — each query has to attend to different visual regions to reduce cross-entropy. Costs ~16M params, and the LLM gets less visual context per token.

The final best SFT checkpoint uses the MLP with InfoNCE contrastive loss. It hits the same coverage as the cross-attention resampler while keeping the full 196-token visual context (see Findings).

### Alignment — why GRPO and why a custom trainer

GRPO (Group Relative Policy Optimization) generates G=4 completions per prompt, normalizes rewards within each group to produce advantages, and updates the policy with a KL-penalized objective against a frozen reference. No value network (unlike PPO), no chosen/rejected oracle pairs (unlike DPO) — well suited for verifiable format rewards.

TRL's `GRPOTrainer` doesn't support `inputs_embeds`-based forward passes — it assumes token-ID inputs. So I implemented GRPO as a `transformers.Trainer` subclass (`VLMGRPOTrainer`, ~300 lines in `src/grpo_trainer.py`), overriding only `compute_loss`. The rest of the loop (optimizer, scheduler, gradient accumulation, checkpointing) is handled by HF Trainer.

Reference policy: a `deepcopy` of the projector weights at GRPO start. The LLM and vision encoder are identical between current and reference (frozen), so the KL term is only measuring projector drift.

## Reward Design

Five decomposed reward functions in `src/rewards.py`, each unit-tested:

| Function | Weight | What it measures |
|---|---|---|
| `reward_parse` | 0.1 | Strict JSON parse — no prose wrappers, no truncation |
| `reward_schema` | 0.1 | Required keys `line_items` (list) and `total` (string) present |
| `reward_coverage` | 8.0 | F1 fuzzy name match of predicted items vs ground truth (SequenceMatcher ≥ 0.7) |
| `reward_value_match` | 4.0 | Soft string similarity of item names + total string vs ground truth |
| `reward_anti_hack` | 3.0 | Penalties: empty output, repetition, prompt echo, duplicate items |

**Why format weights are 0.1, not 1.0.** The weights reflect the division of labor between the two training phases. SFT already handles format — by the end of SFT, the model has seen hundreds of teacher-forced `{"line_items": [...], "total": "..."}` examples and understands the task. The best SFT checkpoint hits 98% FAR with full schema compliance. Format is essentially solved. What SFT *doesn't* solve is content — pulling the right item names and prices out of the image without hallucinating or repeating. That's what GRPO is for. So the reward weights are deliberately tilted toward content (coverage 8.0, value_match 4.0, anti_hack 3.0) with format relegated to a sanity gate at 0.1 each. I tried 1.0 first and got exactly what you'd predict: format accounted for ~50% of max reward, the model output a valid empty JSON skeleton (scoring ~2.7/4.0 on format), and ignored the image. At 0.1 each, format-only gaming caps at 0.2 out of ~15 max — worthless. The optimizer has to engage with content to improve.

**Why coverage uses F1, not a count ratio.** First version of `reward_coverage` was `min(len(predicted_items) / len(gt_items), 1.0)`. A flood of 50 unique fake item names against 2 ground-truth items scored `min(50/2, 1.0) = 1.0` — perfect reward for total fabrication. F1 with fuzzy matching pushes precision to ~0 on a flood of fake names, collapsing the score.

**Anti-hack cap.** The duplicate-item penalty was originally `−1.0 × dup_count` with no bound. A 50-item flood scored −49, which produces extreme outliers in GRPO's within-group advantage normalization. Capped at −3.0.

## Setup

```bash
# 1. Create venv and install all pinned deps
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"

# 2. Verify environment
pytest tests/test_smoke.py -v                            # no GPU needed
pytest tests/test_data.py tests/test_rewards.py -v      # no GPU needed
pytest tests/test_model.py -v                           # requires CUDA GPU
```

## Hardware

Everything in this report ran on a single **RTX 3060 (12GB VRAM)**. A full SFT run (800 samples × 10 epochs) followed by GRPO (~300 steps) takes less than **2 hours per checkpoint on a 3080 or 4080**, and about 2 hours on the 3060 I used.

The 12GB envelope shaped a few decisions you'll see in the configs:

- **Batch size B=2.** MLP-mode forward pass with 196 visual tokens + prompt + target + 4-bit LLM activations + GRPO group-of-4 completions is tight at 12GB. B=2 is what fits.
- **Modest hyperparameter sweeps.** Each end-to-end run took several hours, so I ran one config at a time rather than gridding over many values.

If you have a 16GB card, increasing `per_device_train_batch_size` from 2 to 4 or 8 is the first thing I'd try — many of the small-batch limitations described in [TRAINING_JOURNEY.md](TRAINING_JOURNEY.md) get easier with a larger effective batch size.

## Running

### Phase 1 — SFT

```bash
python -m src.train_sft --config configs/sft.yaml
```

Trains the projector for 10 epochs on 800 CORD-v2 receipt images with InfoNCE contrastive loss (weight=1.0). Checkpoints saved under `runs/{date}_sft_seed{seed}_lr{lr}/`.

### Phase 2 — GRPO

```bash
python -m src.train_grpo --config configs/grpo.yaml
```

GRPO auto-selects the latest matching SFT checkpoint for the configured seed. The resolved path is snapshotted in the run's `config.yaml` for reproducibility.

### Evaluation

Each run saves its config to `runs/<run>/config.yaml`. Pass that config to `eval.py` so the projector architecture matches the checkpoint weights.

```bash
# Best SFT-only checkpoint (seed 41, MLP + InfoNCE):
python -m src.eval \
    --ckpt runs/sft_seed41_lr3e-04/checkpoints/best \
    --config runs/sft_seed41_lr3e-04/config.yaml \
    --num_samples 50

# Best overall checkpoint (seed 41, MLP + InfoNCE → GRPO):
python -m src.eval \
    --ckpt runs/grpo_seed41_lr5e-06/checkpoints/best \
    --config runs/grpo_seed41_lr5e-06/config.yaml \
    --num_samples 50
```

`configs/sft.yaml` can also be used as the config argument for any run that uses the default MLP projector. For cross_attn checkpoints, always use the run's own `config.yaml`.

Prints Format Adherence Rate and per-reward averages. Saves per-sample JSONL to `runs/<run>/eval/results.jsonl`.

> **Note:** `runs/` is gitignored. The paths above are from my training run and will not exist on a fresh clone. Train SFT then GRPO first, then substitute your own run names. The downloadable tar is https://mega.nz/file/29JhRbBa#Y3K8RLJkHGM90-ATJsT4XH9ccR1gJes1Q_uQne7Rusg



### TensorBoard

```bash
tensorboard --logdir runs/
```

## Deployment

`scripts/serve.py` is a FastAPI inference server with a browser UI. It requires three extra packages not listed in `pyproject.toml`:

```bash
pip install fastapi uvicorn python-multipart
```

Launch against any checkpoint:

```bash
python scripts/serve.py --ckpt runs/grpo_seed41_lr5e-06/checkpoints/best

# Or bind to all interfaces for remote access:
python scripts/serve.py --ckpt runs/<run>/checkpoints/best --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000` in a browser to use the drag-and-drop upload UI. The server also exposes two API endpoints:

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Returns checkpoint path and device |
| `/extract` | POST | Accepts a multipart image upload, returns `ExtractionResponse` |

`ExtractionResponse` fields: `extraction` (parsed JSON dict or null), `raw` (model output string), `format_adherent` (bool), `scores` (per-reward floats), `image_original_size` ([w, h]), `resolution_warning` (string or null).

Inference is serialised with a threading lock — one GPU request at a time — to prevent OOM from concurrent requests.

### Resolution handling

`SiglipImageProcessor` squash-resizes any uploaded image to exactly 224×224 via bilinear interpolation — no crop, no padding, no error. The model always receives a 224×224 tensor. Quality impact depends on the source image:

| Input | What happens | Impact |
|-------|-------------|--------|
| Phone photo 3000×4000px | Downscaled ~15×, fine text compressed to 1–2 pixels | High — OCR detail lost |
| Scanned receipt 800×1200px | Downscaled ~5× | Moderate |
| 224×224 image | No resize | None |
| Wide receipt 300×150px | Squashed to 224×224, 2:1 aspect → 1:1 | Distortion — item hallucination risk |

**How the server handles this:**

- **Client-side warning** — the browser UI reads `naturalWidth`/`naturalHeight` from the image preview and shows an ⚠️ banner before upload if `max_dim > 896px` or `aspect_ratio > 2.5:1`.
- **Server-side warning** — `_resolution_warning()` runs the same check after decoding and returns a `resolution_warning` string in the response, displayed in the results panel.
- **No preprocessing change** — the model still receives the squash-resized image, consistent with how it was trained. Letterboxing would introduce out-of-distribution padding.

The proper architectural fix for high-resolution inputs is AnyRes/tiling: split the image into overlapping 224×224 tiles, encode each with SigLIP, aggregate tile tokens before the LLM. See the Scaling section.

## Results

*All numbers from 50-sample held-out eval on the CORD-v2 val split.*

| Run | Seed | Phase | FAR | Coverage | Value Match | Anti-hack | Notes |
|-----|------|-------|-----|----------|-------------|-----------|-------|
| `sft_seed41_lr3e-04_v1` | 41 | SFT | 86.0% | 0.123 | 0.376 | −0.556 | MLP, no InfoNCE, 10 epochs, 800 samples |
| `sft_seed42_lr3e-04` | 42 | SFT | 92.0% | 0.109 | 0.370 | −0.112 | MLP, 4 epochs, 400 samples |
| `sft_seed42_lr3e-04_cross_attn` | 42 | SFT | 80.0% | 0.107 | 0.313 | −0.060 | Cross-attn, 4 epochs, 400 samples |
| `sft_seed42_lr3e-04_cross_attn_2dpos` | 42 | SFT | 84.0% | 0.122 | 0.344 | −0.148 | Cross-attn + 2D pos embed, 4 epochs, 400 samples |
| `grpo_seed42_lr5e-06` | 42 | GRPO | 94.0% | 0.115 | 0.370 | −0.112 | MLP → GRPO |
| `grpo_seed42_lr5e-06_reinforce` | 42 | GRPO | 94.0% | 0.116 | 0.379 | −0.092 | MLP → REINFORCE baseline |
| `grpo_seed42_lr5e-06_cross_attn_2dpos_reinforce` | 42 | GRPO | 94.0% | 0.098 | 0.360 | −0.060 | Cross-attn + 2D pos → REINFORCE |
| `sft_seed41_lr3e-04_cross_attn` | 41 | SFT | 96.0% | 0.197 | 0.485 | −0.366 | Cross-attn, 10 epochs, 800 samples |
| `sft_seed41_lr3e-04` | 41 | SFT | **98.0%** | 0.205 | **0.512** | −0.336 | MLP + InfoNCE, 10 epochs, 800 samples |
| `grpo_seed41_lr5e-06_cross_attn` | 41 | GRPO | 96.0% | 0.198 | 0.472 | −0.282 | Cross-attn → GRPO |
| `grpo_seed41_lr5e-06_cross_attn_reinforce` | 41 | GRPO | 94.0% | 0.187 | 0.471 | −0.462 | Cross-attn → REINFORCE baseline |
| **`grpo_seed41_lr5e-06`** | 41 | GRPO | 96.0% | **0.209** | 0.506 | **−0.272** | **MLP + InfoNCE → GRPO (best overall)** |


*Coverage is F1-based fuzzy name matching (SequenceMatcher ≥ 0.7), not a raw count ratio. Fake item name floods score near zero. Anti-hack is the mean per-sample penalty (negative = penalised repetition/duplicates; closer to 0 is better).*

### Before / After GRPO — sample 1 (seed 41, cross_attn)

**SFT checkpoint** — correct schema but severe item repetition:
```json
{"line_items":[{"name":"TMP TM","price":"18.000"},{"name":"TMP TM","price":"18.000"},{"name":"TMP TM","price":"18.000"}],"total":"54.000"}
```

**After GRPO** — duplicate count reduced, format preserved:
```json
{"line_items":[{"name":"TMP TM","price":"18.000"},{"name":"TMP TM","price":"18.000"}],"total":"36.000"}
```

Ground truth: `{"line_items":[{"name":"SAYAP","price":"13,636"},{"name":"PAHA BAWAH","price":"13,636"}],"total":"30,000"}`

**GRPO exact match — sample 4:**
```json
{"line_items":[{"name":"BBQ Chicken","price":"41,000"}],"total":"41,000"}
```
Ground truth: `{"line_items":[{"name":"BBQ Chicken","price":"41,000"}],"total":"41,000"}` ✓

## Findings

### Projector collapse is the binding constraint

The core quality limit across all experiments was projector collapse. The MLP learned to map all receipt images to nearly identical embeddings — cosine similarity 0.97–0.99 between different receipts. The LLM saw indistinguishable visual tokens and fell back to language priors, generating plausible-looking JSON with recycled generic item names ("Coffee", "CUSTARD", "KOMPAS BLUE") regardless of what was on the receipt. High FAR (the format was right), near-zero content accuracy.

Diversity regularization (linear penalty on off-diagonal cosine similarity) wasn't enough at batch size B=2 — only one pair per batch, not enough gradient signal.

### InfoNCE contrastive loss broke through the collapse ceiling

Adding InfoNCE contrastive loss (`contrastive_weight: 1.0`, τ=0.07) to the SFT objective fixed the collapse. The reason is gradient shape — InfoNCE's gradient scales as `exp(similarity/τ)`. At near-collapse (sim → 1), that's exponentially larger than the linear diversity penalty. With 800 training samples over 10 epochs and InfoNCE on, the plain MLP projector hit:

- **Coverage 0.205** — beats the cross-attention resampler (0.197).
- **Value match 0.512** — 2.7pp above the resampler (0.485). 196 patch tokens give the LLM more visual context than 32 resampler queries.
- **FAR 98%** — highest of any run.

The MLP isn't architecturally doomed to collapse; it just needs an objective that gives it strong gradient signal at the collapse fixed point. Running the same config without InfoNCE (`sft_seed41_lr3e-04_v1`) caps out at 86% FAR and weighted total 0.994 — confirming that data scale alone doesn't get you there.

### What GRPO actually contributed

Less than the reward function might suggest, but the best overall checkpoint by weighted total is still `grpo_seed41_lr5e-06` (MLP + InfoNCE → GRPO):

- **Repetition reduction.** Cross-attn SFT anti-hack: −0.366 → −0.282 (+23%). MLP+InfoNCE SFT anti-hack: −0.336 → −0.272 (+19%). This is the cleanest behavioral change GRPO produces — it penalizes the duplicate-item flooding pattern that extended SFT introduces.
- **Format recovery.** Where architecture changes pushed FAR down to 80% at SFT (cross-attn at 4 epochs / 400 samples), GRPO pulled it back to 94–96%.
- **Modest coverage gains.** Cross-attn: +0.1pp (0.197 → 0.198). MLP+InfoNCE: +0.4pp (0.205 → 0.209). Reading specific item text out of an image needs the projector to encode spatially discriminative content. 300 RL steps don't teach new visual grounding — they sharpen the policy SFT already encoded.

GRPO's biggest wins come when SFT has a clear, correctable flaw. The cross-attn run's heavy repetition gave GRPO real reward variance across completions (within-group std ≈ 0.8–0.9) and a concrete target. On the cleaner MLP+InfoNCE SFT, per-metric gains are smaller, but the combined effect — slightly cleaner repetition plus a small coverage bump — gives the best weighted total of any checkpoint.

### GRPO advantage collapse — near-zero loss is a diagnostic

Early GRPO runs from a collapsed MLP showed loss ≈ 0.000 throughout training. I chased this in the trainer code for a while before realizing what was actually going on. Within-group advantage normalization produces exactly zero gradient when all G=4 completions score identically, which happens when collapsed visual tokens cause the LLM to generate the same output for every prompt. Near-zero loss is a symptom of upstream collapse, not a code bug.

Switching to REINFORCE with an EMA baseline unblocked gradient flow (cross-step signal instead of within-group), but didn't improve content extraction. Gradient now flows through the text path, but the visual path is still dead.

## Scaling to Multi-Page Bills of Lading

**Multi-page encoding.** The current architecture processes one 224×224 image. For multi-page documents: encode each page independently with SigLIP, then aggregate with a cross-page attention layer over page embeddings before projection. For layout-sensitive documents, Donut or LayoutLMv3 natively handle multi-page content with 2D spatial embeddings that preserve table structure across page breaks.

**Higher resolution.** 224×224 loses fine-grained text. Two approaches: tiling (AnyRes-style — divide the document into overlapping tiles at native resolution, encode each with SigLIP, concatenate tile tokens; used by LLaVA-1.6), or higher-resolution encoders (SigLIP2/InternViT-6B support 448×448+ natively).

**Schema variability.** Bills of lading have heterogeneous fields (HS codes, consignee, port, weight). Solutions: schema-as-prompt (inject the target JSON schema into the prompt so the model conditions on structure at inference time); or hierarchical extraction (classify document type first, then use a type-specific extraction prompt).

**Throughput.** Batched inference with continuous batching (vLLM) for the LLM decode step. Cache vision encoder outputs for duplicate or near-duplicate pages. Distill the projector + quantized LLM into a smaller student model once quality is validated.

**Quality assurance.** Log token-level probabilities and flag extractions below a confidence threshold for human review. Post-process outputs through a JSON schema validator — reject and re-run with higher temperature if invalid. Route low-confidence extractions to a review queue; use accepted corrections as additional SFT data.

**Drift.** Periodic re-evaluation on a stratified sample of production documents. Continual fine-tuning on review queue corrections using low-rank adaptation on the projector only, to avoid catastrophic forgetting of base LLM capabilities.

## Known Limitations

- **Single-page only.** Multi-page documents require the architectural changes above.
- **Low resolution.** SigLIP at 224×224 loses fine-grained text. Receipts with very small print need tiling or a higher-resolution encoder for production use.
- **1B parameter LLM.** TinyLlama-1.1B is intentionally small for the training budget. Complex documents with many line items or unusual formats push the model's capacity limits. Larger LLMs improve extraction quality significantly.
- **CORD-v2 domain.** Trained on structured receipt images; bills of lading and other document types require domain adaptation.
- **Single item per output.** `max_completion_length: 128` in early GRPO runs caused the model to learn a 1-item shortcut (one item fits in 128 tokens, reliably passes format rewards). Corrected to 256 in the final GRPO config, but the policy retrained on that shortcut for most runs.
- **Dataset revision.** Set `revision` in the YAML configs to a specific CORD-v2 commit hash for bit-exact reproducibility. The current `null` uses the latest HF Hub revision.

## Repository Structure

```
src/
  config.py         # Dataclasses loaded from YAML — all hyperparams here, none hardcoded
  model.py          # DocVLM: SigLIP encoder + projector + TinyLlama, _splice() routing
  data.py           # CORD-v2 loading, GT normalization, collation
  rewards.py        # 5 decomposed GRPO reward functions
  train_sft.py      # SFT loop (HF Trainer subclass with InfoNCE contrastive loss)
  train_grpo.py     # GRPO entry point — config loading, run directory setup
  grpo_trainer.py   # VLMGRPOTrainer: compute_loss, advantage normalization, KL penalty
  eval.py           # Evaluation: FAR, per-reward averages, per-sample JSONL output
  run_utils.py      # Run hygiene: config/git/env snapshot, run directory naming
configs/
  sft.yaml          # SFT hyperparameters (projector type, InfoNCE weight, data size)
  grpo.yaml         # GRPO hyperparameters + reward weights
scripts/
  serve.py          # FastAPI inference server (GET /health, POST /extract)
  rerun_checkpoints.py   # Re-run existing runs from their saved config.yaml
  eval_all_checkpoints.py  # Batch eval across all run directories
tests/
  test_smoke.py     # Import + dep-pin checks
  test_model.py     # Shape correctness, gradient flow, splice alignment
  test_data.py      # GT normalization, collation, tokenization
  test_rewards.py   # Reward unit tests + hack-resistance ceiling checks
  test_config.py    # Config loading, YAML round-trip, type coercion
runs/               # Training outputs — gitignored; each run contains config.yaml,
                    # git_sha.txt, env.txt, cmd.txt, train.log, checkpoints/, eval/
```

Full experiment history — all runs with configs, metrics, and iteration rationale — is in [TRAINING_JOURNEY.md](TRAINING_JOURNEY.md).
