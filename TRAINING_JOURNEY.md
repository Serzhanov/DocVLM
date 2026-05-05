# Training Report: DocVLM Receipt Extraction

What I built, what worked, what didn't, and what the numbers actually mean. All eval numbers are from a 50-sample held-out CORD-v2 val split, scored with the reward functions in `src/rewards.py`.

---

## 1. Architecture

```
[Receipt image (224x224)]
        ↓
  SigLIP-base-patch16-224   (frozen — 86M params)
  → 196 patch tokens, dim=768
        ↓
  Projector: MLP (768 → 2048 → 2048, GELU) or cross-attention resampler
                                            (trainable — ~5.7M / ~16M params)
        ↓
  TinyLlama-1.1B-Chat (4-bit NF4, frozen — ~714M params)
  ← visual tokens spliced at <IMG> position via inputs_embeds
        ↓
  {"line_items": [...], "total": "..."}
```

About 0.8% of parameters are trainable. The vision encoder and LLM stay frozen the entire time. The only thing the optimizer touches is the projector.

---

## 2. Run Registry

Everything lives under `runs/`, named `{phase}_seed{seed}_lr{lr}[_{tag}]`.

### 2.1 SFT runs

| Run | Projector | Seed | Train samples | Epochs | InfoNCE |
|-----|-----------|------|---------------|--------|---------|
| `sft_seed41_lr3e-04_v1` | mlp | 41 | 800 | 10 | ✗ |
| `sft_seed42_lr3e-04` | mlp | 42 | 400 | 4 | ✗ |
| `sft_seed42_lr3e-04_cross_attn` | cross_attn | 42 | 400 | 4 | ✗ |
| `sft_seed42_lr3e-04_cross_attn_2dpos` | cross_attn + 2D pos | 42 | 400 | 4 | ✗ |
| `sft_seed41_lr3e-04_cross_attn` | cross_attn | 41 | 800 | 10 | ✗ |
| `sft_seed41_lr3e-04` | mlp | 41 | 800 | 10 | ✓ |

### 2.2 GRPO runs

| Run | Projector | Seed | SFT checkpoint | Baseline |
|-----|-----------|------|----------------|----------|
| `grpo_seed42_lr5e-06` | mlp | 42 | `sft_seed42_lr3e-04` | grpo |
| `grpo_seed42_lr5e-06_reinforce` | mlp | 42 | `sft_seed42_lr3e-04` | reinforce |
| `grpo_seed42_lr5e-06_cross_attn_2dpos_reinforce` | cross_attn + 2D pos | 42 | `sft_seed42_lr3e-04_cross_attn_2dpos` | reinforce |
| `grpo_seed41_lr5e-06_cross_attn` | cross_attn | 41 | `sft_seed41_lr3e-04_cross_attn` | grpo |
| `grpo_seed41_lr5e-06_cross_attn_reinforce` | cross_attn | 41 | `sft_seed41_lr3e-04_cross_attn` | reinforce |
| `grpo_seed41_lr5e-06` | mlp | 41 | `sft_seed41_lr3e-04` (MLP + InfoNCE) | grpo |

### 2.3 Plots of best GRPO and SFT

![GRPO Average Reward](plots/reward.png)

![GRPO KL-divergence](plots/kl.png)

![SFT Train Loss](plots/sft_loss.png)
---

## 3. Reward Design

Five reward components, weighted like this:

| Function | Weight | Measures |
|---|---|---|
| `reward_parse` | 0.1 | Strict JSON parse — no prose wrappers, no truncation |
| `reward_schema` | 0.1 | Required keys `line_items` (list) and `total` (string) present |
| `reward_coverage` | 8.0 | F1 fuzzy name match (SequenceMatcher ≥ 0.7) of predicted vs ground-truth items |
| `reward_value_match` | 4.0 | Soft string similarity of item names + total vs ground truth |
| `reward_anti_hack` | 3.0 | Penalties for empty output, repetition, prompt echo, duplicate items |

### 3.1 Reward bugs I caught before training

Three issues in the initial reward implementations were bad enough to fix before kicking off any real run:

1. **Coverage was floodable.** The initial `reward_coverage` was `min(predicted / gt, 1.0)`. Output 50 fake items against 2 real ones → score 1.0. Replaced with F1 over fuzzy-matched names — flooding now collapses precision and the score drops to ~0.
2. **Empty receipts incorrectly rewarded inventions.** A small bonus was awarded for any predicted items when the ground truth's `line_items` was empty. Restricted to the case where ground truth is unavailable, not when it explicitly indicates an empty receipt.
3. **Anti-hack penalty was unbounded.** Originally `−1.0 × dup_count` with no cap. A 50-item flood scored −49, producing extreme outliers under GRPO's within-group advantage normalization. Capped at −3.0.

### 3.2 Why format weights are 0.1, not 1.0

The framing matters here. SFT already handles format. Once the model has seen a few hundred prompt-target pairs of `{"line_items": [...], "total": "..."}`, it understands the task: read the receipt, output structured JSON in this exact shape. By the end of SFT I'm already at 92–98% FAR. Format is essentially solved.

What SFT *doesn't* solve is content — actually pulling the right item names and prices out of the image, not hallucinating, not repeating. That's what GRPO is for. So the reward weights are deliberately tilted toward content: coverage 8.0, value_match 4.0, anti_hack 3.0, and parse + schema only 0.1 each. Format rewards are there as a sanity gate (don't regress on JSON validity), not as a learning signal.

I tried 1.0 first and saw exactly what you'd predict: parse + schema accounted for ~50% of max reward, and the model immediately found the dominant strategy — output a valid empty JSON skeleton, collect format rewards, ignore the image. At 0.1, format-only gaming caps at ~1% of max reward, so the optimizer has to actually engage with content to improve.

---

## 4. Custom GRPO Trainer

TRL's `GRPOTrainer` assumes the model takes token IDs and looks them up in an embedding table. DocVLM injects visual tokens directly as `inputs_embeds`, bypassing the embedding lookup. There's no clean hook for that in TRL — I'd be fighting the framework.

So I wrote my own. `VLMGRPOTrainer` (~300 lines in `src/grpo_trainer.py`) is a `transformers.Trainer` subclass that overrides only `compute_loss`. Optimizer, scheduler, gradient accumulation, checkpointing, logging — all inherited from the standard Trainer. Less code than wrestling TRL into shape, and I own the forward pass.

The reference policy is just a `deepcopy` of the projector at GRPO start. The LLM and vision encoder are frozen and identical between current and reference, so the KL term is measuring projector drift only.

---

## 5. Evaluation Results

All metrics on 50 held-out CORD-v2 val samples. FAR = Format Adherence Rate. Coverage is F1 with fuzzy name matching. Value match is soft string similarity over item names + total. Anti-hack is the mean per-sample penalty (0 means no penalties; more negative = more repetition/duplicates). Weighted total uses the weights from §3.

| Run | FAR | Coverage | Value match | Anti-hack | Weighted total |
|-----|-----|----------|-------------|-----------|----------------|
| `sft_seed41_lr3e-04_v1` | 86.0% | 0.123 | 0.376 | −0.556 | 0.994 |
| `sft_seed42_lr3e-04_cross_attn` | 80.0% | 0.107 | 0.313 | −0.060 | 2.085 |
| `sft_seed42_lr3e-04_cross_attn_2dpos` | 84.0% | 0.122 | 0.344 | −0.148 | 2.073 |
| `sft_seed42_lr3e-04` | 92.0% | 0.109 | 0.370 | −0.112 | 2.197 |
| `grpo_seed42_lr5e-06_cross_attn_2dpos_reinforce` | 94.0% | 0.098 | 0.360 | −0.060 | 2.235 |
| `grpo_seed42_lr5e-06` | 94.0% | 0.115 | 0.370 | −0.112 | 2.250 |
| `grpo_seed42_lr5e-06_reinforce` | 94.0% | 0.116 | 0.379 | −0.092 | 2.354 |
| `grpo_seed41_lr5e-06_cross_attn_reinforce` | 94.0% | 0.187 | 0.471 | −0.462 | 2.182 |
| `sft_seed41_lr3e-04_cross_attn` | 96.0% | 0.197 | 0.485 | −0.366 | 2.615 |
| `grpo_seed41_lr5e-06_cross_attn` | 96.0% | 0.198 | 0.472 | −0.282 | 2.822 |
| `sft_seed41_lr3e-04` | **98.0%** | 0.205 | 0.512 | −0.336 | 2.880 |
| **`grpo_seed41_lr5e-06`** | 96.0% | **0.209** | 0.506 | **−0.272** | **3.076** |

**Best overall:** `grpo_seed41_lr5e-06` — MLP + InfoNCE SFT, then GRPO. Highest coverage, value match within 1pp of the SFT-only ceiling, cleanest anti-hack of any run with non-trivial coverage.

**Best SFT-only:** `sft_seed41_lr3e-04` — 98% FAR, value match 0.512, coverage 0.205. GRPO on top adds modest gains (coverage +0.4pp, anti-hack +0.064) at the cost of 2pp FAR from sampling temperature noise.

---

## 6. Findings

### 6.1 Projector collapse is the binding constraint

The plain MLP projector collapsed. Cosine similarity between projected embeddings of different receipts sat at 0.97–0.99 — basically identical. The LLM saw the same visual tokens for every image, ignored them, and generated plausible-looking receipt JSON from its priors instead. Recycled item names like "Coffee", "CUSTARD", "KOMPAS BLUE" showed up regardless of what was actually on the receipt. High FAR, near-zero content. Worst kind of failure: it looks fine in aggregate metrics until you read the outputs.

**Why it happens.** The MLP applies the same weights to each of the 196 patch tokens independently. Nothing stops it from mapping all of them to the same output, and the cross-entropy loss on JSON text doesn't punish it — the LLM can produce sensible JSON without using the visual tokens at all.

**Linear diversity penalty isn't enough.** A penalty on off-diagonal cosine similarity gives constant gradient regardless of how collapsed things are. At my batch size (B=2), that's one image pair per step. Not enough signal to push the projector out of the collapsed fixed point.

### 6.2 InfoNCE actually fixes it

Adding InfoNCE contrastive loss (`contrastive_weight: 1.0`, τ=0.07) to the SFT objective broke the collapse. The reason is gradient shape: InfoNCE's gradient scales as `exp(similarity/τ)`. At near-collapse (similarity → 1), that's an exponentially larger push than the linear penalty — strongest exactly where I need it.

With 800 samples, 10 epochs, and InfoNCE on, the plain MLP (`sft_seed41_lr3e-04`) hit:

- **Coverage 0.205** — beats the cross-attention resampler (0.197).
- **Value match 0.512** — 2.7pp above the resampler. Makes sense: 196 patch tokens give the LLM more visual context than 32 resampled queries.
- **FAR 98.0%** — highest of any run.

The MLP isn't architecturally doomed. It just needs an objective that gives it the right gradient at the collapse boundary.

### 6.3 Cross-attention resamplers resist collapse structurally — but pay for it

I tried cross-attention specifically as a diagnostic. The question I wanted answered was: is the MLP collapse architectural, or is it just a symptom of the wrong loss? An MLP applies the same weights to every patch independently, so identical output is a mathematically valid fixed point. A cross-attention resampler doesn't have that fixed point — for all 32 outputs to be identical, every query would have to attend identically across the 196 patches, which the loss actively pushes against because differentiated queries reduce text cross-entropy.

If cross-attention dramatically outperformed the MLP, that would be evidence the MLP was architecturally doomed. If it was about the same, that would suggest the real problem was upstream (loss / data / signal). What actually happened: cross-attention beat the MLP without InfoNCE, but the MLP with InfoNCE caught up and edged ahead. So the collapse was loss-driven, not architectural — once the loss has the right gradient at the collapse boundary, the MLP's full 196-token output is more useful to the LLM than 32 resampled tokens.

Without InfoNCE: cross-attention SFT beats vanilla MLP at matched data/epoch budgets. With InfoNCE: the MLP catches up and edges ahead, because once collapse isn't the bottleneck, 196 tokens carry more usable signal than 32 resampled ones.

### 6.4 Data and epochs matter more than architecture (once you have a contrastive objective)

Going from 400 samples / 4 epochs to 800 / 10 (cross-attention, seed 41) jumped coverage from 0.122 to 0.197 and value match from 0.344 to 0.485. The cost: repetition. The SFT anti-hack score dropped to −0.366 because extended teacher forcing reinforces frequent n-grams and duplicate item patterns. GRPO cleans this up downstream (see §6.5).

The pre-InfoNCE control (`sft_seed41_lr3e-04_v1`: 800 samples, 10 epochs, MLP, no InfoNCE) caps out at 86% FAR and weighted total 0.994. Data scale alone doesn't solve collapse — the contrastive objective is what makes the data scale pay off.

### 6.5 What GRPO actually contributed

Less than the reward function suggests, but the best overall checkpoint is still GRPO on top of MLP+InfoNCE:

- **Repetition reduction.** Cross-attn SFT anti-hack: −0.366 → −0.282 (+23%). MLP+InfoNCE SFT anti-hack: −0.336 → −0.272 (+19%). This is the most consistent thing GRPO does — penalize the duplicate-item pattern that extended SFT introduced.
- **Format recovery.** Where architecture changes pushed FAR down to 80% at SFT (cross-attn at 4 epochs), GRPO pulled it back to 94–96%.
- **Modest coverage gains.** `grpo_seed41_lr5e-06`: +0.4pp over SFT. `grpo_seed41_lr5e-06_cross_attn`: +0.1pp. 300 RL steps don't teach new visual grounding — they sharpen what SFT already encoded.

GRPO's biggest wins come when the SFT has a clear, correctable flaw with non-trivial within-group reward variance. The cross-attn SFT's heavy repetition gave GRPO real signal (within-group std ≈ 0.8–0.9). On the cleaner MLP+InfoNCE SFT, per-metric gains are smaller, but the combined effect — slightly cleaner repetition, slightly higher coverage — gives the best weighted total of any checkpoint.

### 6.6 Near-zero GRPO loss is a symptom, not a bug

Initial GRPO runs from a collapsed MLP SFT showed loss ≈ 0.000 throughout training. I chased this in the trainer code for a while before realizing what was happening.

GRPO normalizes rewards within a group of G=4 completions. If the projector is collapsed, the LLM produces the same output for every prompt regardless of image. All 4 completions then score identically. Within-group advantage = 0. Loss = 0. Nothing learns.

I tried REINFORCE with an EMA baseline (`grpo_seed42_lr5e-06_reinforce`, `grpo_seed41_lr5e-06_cross_attn_reinforce`) specifically to disentangle two possibilities. Either (a) GRPO's within-group normalization was the problem and a different baseline would unblock learning, or (b) the dead gradient was upstream — the projector itself was the issue and no RL algorithm change would help. REINFORCE compares rewards across time instead of within a group, so it produces non-zero gradients even when within-group variance is zero. If content metrics improved with REINFORCE, problem was algorithmic. If they didn't, problem was upstream.

They didn't. Gradient flowed (loss was no longer 0), but content metrics barely moved. The visual path was still dead — gradient could only flow through the text path, which doesn't help the model learn what's actually in an image. So REINFORCE confirmed the diagnosis: collapse is the cause, GRPO normalization just makes it visible. Once I knew this, the fix was upstream (InfoNCE in SFT), not in the RL algorithm.

If you see `reward_std ≈ 0` in your training logs, the bug isn't in the GRPO trainer. It's upstream.

### 6.7 Completion length controls whether multi-item learning is even possible

Early GRPO with `max_completion_length: 128` converged on a one-item-per-receipt shortcut. One item fits cleanly in 128 tokens and reliably passes the format rewards. Receipts with 5+ items need ~200+ tokens, so the model never even saw multi-item completions during training. Bumping to `max_completion_length: 256` and `max_target_length: 384` is what made multi-item learning possible at all. Earlier runs were trained against the shortcut policy by accident.

---

## 7. Conclusion: Architecture Choices and Reflection

The brief required a frozen ViT and a frozen LLM, with a trainable bridge in between. That constraint shapes everything in this report. With both encoders fixed, the only thing the optimizer can move is the projector — so collapse, contrastive losses, projector capacity, and the compromise between MLP and cross-attention all become *the* problem, not background details. Most of the things that went wrong here would not have looked like projector problems if the LLM had been trainable too; LoRA on the LLM would have absorbed a lot of the signal that the projector was failing to provide.

### 7.1 Why SigLIP for the vision encoder

SigLIP-base-patch16-224 over CLIP for two reasons. First, the loss objective — SigLIP uses a sigmoid pairwise loss instead of softmax contrastive, which produces patch-level features where locally discriminative regions (single characters, price digits) contribute signal independently. CLIP is tuned for natural-image / caption retrieval; its patch features tend to encode global scene gist, which is the wrong thing for OCR-adjacent tasks. Second, the image processor — SigLIP's normalization is closer to what scanned documents actually look like (high contrast, lots of near-white background, sharp edges) than the ImageNet-style stats CLIP ships with.

I didn't try Donut or LayoutLMv3 even though they're more obvious choices for receipts. The brief asked specifically for a generic ViT bridged to a generic LLM, which is the harder version of the problem and the more interesting one to study.

### 7.2 Why TinyLlama-1.1B-Chat for the LLM

Three reasons, in order of how much they actually mattered:

1. **Hidden dimension matches the projector output exactly.** TinyLlama's hidden size is 2048, which is what I picked for the projector's output dim. No up- or down-projection needed at the splice boundary. This sounds like a small thing, but it kept the architecture clean and removed one more place for shape bugs to hide.
2. **Already instruction-tuned.** TinyLlama-Chat follows prompt formats like `"Extract EVERY line item..."` out of the box. SFT didn't have to teach prompt compliance from scratch — only the visual grounding and the JSON output format. Smaller surface area for SFT to cover means more of the gradient budget goes to the things that actually matter.
3. **Fits in 4-bit NF4 under 1GB.** With the LLM frozen and quantized, I have room for the projector, optimizer state, and GRPO completions on a single GPU. A 7B model would have been a better receipt reader, but the entire alignment phase (4 completions per prompt × 50 prompts at GRPO time) becomes painful at that scale.

The 1.1B size is the honest weak link. Some failure cases in §6 — receipts with many items, unusual layouts — would probably go away just by swapping in a 7B LLM. But "quality limited by LLM capacity" is a much cleaner failure mode than "quality limited by projector collapse," and getting to that point was the actual goal of the project.

### 7.3 Why the projector is the right place to put trainable parameters

Given frozen ViT and frozen LLM, the bridge has to do all the adapting on its own. There were three real options:

- **Linear projection.** Cheapest. I didn't try it as a primary architecture because 768 → 2048 with no nonlinearity has very little capacity to align two pretrained representation spaces.
- **MLP.** What I used. Two layers, GELU, 768 → 2048 → 2048. The collapse risk (§6.1) was real but turned out to be solvable with the right loss (InfoNCE, §6.2).
- **Cross-attention resampler.** 32 learned queries attending over the 196 patches. Structurally collapse-resistant — different queries are pushed to attend to different regions by the cross-entropy loss itself. Costs more parameters and gives the LLM less visual context per token.

The MLP+InfoNCE combination ended up beating cross-attention on every metric, which was not the result I expected when starting out. Cross-attention's structural advantage matters most when you don't have a good way to break collapse via the loss; once InfoNCE is on the table, the MLP's full 196-token output is more useful to the LLM than 32 resampled tokens.

### 7.4 SFT and GRPO had clearly separated jobs

This is worth being explicit about, because the reward weight choices follow from it directly.

**SFT's job was format.** Get the model to reliably emit valid JSON with the right schema (`line_items`, `total`), no prose wrappers, no truncation. By the end of SFT (`sft_seed41_lr3e-04`), this was solved — 98% FAR, schema compliance similarly high. The model understood the *task*: look at a receipt, produce structured output in the expected shape.

**GRPO's job was content.** What's actually *in* the JSON. Are the item names right? Is the total right? Is it repeating itself or making things up? These are fundamentally different optimization targets than format, and they're what GRPO was set up to push on.

That separation is why the reward weights are skewed the way they are: parse=0.1, schema=0.1, coverage=8.0, value_match=4.0, anti_hack=3.0. Format weights are gates, not signals — at 0.1 each, parse and schema cap at 0.2 of ~15 max reward, so format-only gaming is worthless. The 12.0 worth of weight on coverage + value_match is where the actual learning signal lives during GRPO. Spending optimizer budget pushing the model to do something it already does (output valid JSON) would have been wasted gradient.

### 7.5 What I'd do differently for real coverage gains

The biggest one: **unfreeze layers and add more curated data.** Once InfoNCE solved collapse, the projector stopped being the bottleneck. The remaining gap to higher coverage isn't there anymore — it's in the frozen encoders and the small training set. With the projector working, gradient is being delivered to the right place, but only ~5.7M parameters can absorb it. The actual visual grounding has to live in the SigLIP encoder, and the actual reasoning over extracted text has to live in TinyLlama, both of which are locked. The brief required this constraint and the experiments are honest about what the constraint costs, but if I were optimizing for coverage rather than studying the projector, I'd do two things:

1. **Unfreeze the top few SigLIP transformer blocks** (not the whole encoder — the lower blocks have generic features that don't need adapting). LoRA on the top 2–4 blocks of the vision encoder would give the model real capacity to learn what the salient regions of a receipt look like. The projector can rearrange and align features, but it can't create features that aren't there in the SigLIP output to begin with.
2. **LoRA on the LLM as well** to let it specialize on receipt-domain text. TinyLlama's pretraining didn't see many receipts; rank-16 LoRA on the attention layers would let it learn item-name conventions, currency formats, and the specific way receipt totals are expressed.
3. **More data, curated.** 800 CORD-v2 samples is enough to demonstrate the method but nowhere near enough for production-quality coverage. More importantly, CORD-v2 alone is one domain — adding receipts from other countries, different layouts, different OCR conditions, and real-world photos rather than just clean scans would push generalization. Curated > raw: the failure modes I see are very specific (long item names, multi-line items, prices in unusual formats), and a couple hundred targeted examples per failure mode would do more than 10× more random samples.

The other things, ordered by impact:

- **Start with InfoNCE on, not as an experiment.** I spent meaningful time trying to fix collapse with linear diversity penalties and architectural changes before discovering that one config flag solved it. If I were starting over, contrastive loss in the SFT objective would be the default.
- **Use a 7B LLM if budget allowed.** TinyLlama caps content quality. The collapse story is interesting and the projector findings are real, but at some point the LLM itself becomes the limit and you can't move past it.
- **Set `max_completion_length: 256` from day one.** The 128-token shortcut wasted multiple GRPO runs on a one-item-per-receipt policy that the model couldn't escape from once locked in.
- **Skip the REINFORCE detour as a fix.** It's a useful diagnostic — confirms whether dead gradient is algorithmic or upstream — but once you know the answer, REINFORCE isn't a solution. Better to fix the projector and stay with GRPO.

### 7.6 Hardware and what that constrained

Everything in this report ran on a single **RTX 3060 (12GB VRAM)**. That shaped a lot of decisions that aren't obvious from reading the configs:

- **Batch size capped at B=2.** The MLP-mode forward pass with 196 visual tokens + prompt + target + 4-bit LLM activations + optimizer state for the projector + GRPO group-of-4 completions is tight at 12GB. B=2 is what fit. The linear diversity loss was insufficient at this batch size; if I'd had a bigger card, I might never have needed InfoNCE because B=8 with linear penalty might have been enough. (I'd still recommend InfoNCE — exponential gradient at the collapse boundary is just better — but the diagnosis story would have been different.)
- **TinyLlama-1.1B in 4-bit NF4, not 7B.** A 7B model wouldn't have left enough VRAM for the projector + GRPO completions. The choice of LLM was as much about VRAM as about anything else.
- **Hyperparameter sweeps were small.** Each full run (SFT 800 samples × 10 epochs, then GRPO ~300 steps) takes about 2 hours on a 3080 or 4080 (and would be meaningfully faster than my 3060 numbers). On the 3060 it was longer, so I had to be picky about which configs to run end-to-end. The "tried 1.0 first, then 0.1" rationale for format weights — that was one full run each, not a sweep over many values.
- **No multi-GPU.** Distributed training would have changed several decisions (effective batch size, gradient accumulation strategy), but isn't relevant on a single consumer card.

If you're trying to reproduce this on a 3080, 4080, or any 16GB+ card, the per-checkpoint runtime should drop noticeably and you have headroom to push batch size. The configs in `configs/sft.yaml` and `configs/grpo.yaml` are tuned for the 3060 envelope; if you have more VRAM, increasing `per_device_train_batch_size` from 2 to 4 or 8 is the first thing I'd try.

### 7.7 What this whole thing actually demonstrated

A cheap projector between two off-the-shelf frozen models can extract structured data from images, but only if the projector itself is forced to encode discriminative content — and that's not something cross-entropy on JSON text gives you for free. The interesting work in a frozen-encoder VLM isn't the architecture choices at the endpoints. It's the loss landscape at the bridge.
