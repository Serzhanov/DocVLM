"""VLMGRPOTrainer and data utilities for the GRPO training phase."""
from __future__ import annotations

import copy
from collections import defaultdict
from typing import Any

import torch
from datasets import Dataset as HFDataset
from transformers import AutoTokenizer, Trainer

from src.config import GRPOConfig
from src.data import CordDataset
from src.model import DocVLM
from src.rewards import REWARD_FNS


# ---------------------------------------------------------------------------
# Data collation: stack tensors, keep strings as lists
# ---------------------------------------------------------------------------

def grpo_collate(features: list[dict]) -> dict:
    pv = [f["pixel_values"] for f in features]
    pv = [torch.tensor(p) if not isinstance(p, torch.Tensor) else p for p in pv]
    return {
        "pixel_values": torch.stack(pv),
        "prompt": [f["prompt"] for f in features],
        "ground_truth": [f["ground_truth"] for f in features],
    }


# ---------------------------------------------------------------------------
# Dataset conversion: CordDataset → HF Dataset for Trainer
# ---------------------------------------------------------------------------

def cord_to_hf_dataset(cord_ds: CordDataset, tokenizer: AutoTokenizer) -> HFDataset:
    """Convert CordDataset to HF Dataset with columns: prompt, ground_truth, pixel_values.

    Extracts prompt-only tokens (labels == -100) to avoid including target JSON in the prompt.
    """
    prompts, ground_truths, pixel_values_list = [], [], []

    for i in range(len(cord_ds)):
        sample = cord_ds[i]
        # Only the prompt portion: labels == -100 marks prompt positions
        prompt_len = int((sample["labels"] == -100).sum().item())
        prompt_ids = sample["input_ids"][:prompt_len].tolist()
        prompt_text = tokenizer.decode(prompt_ids, skip_special_tokens=False)
        prompts.append(prompt_text)
        ground_truths.append(sample["ground_truth"])
        pixel_values_list.append(sample["pixel_values"])

    return HFDataset.from_dict({
        "prompt": prompts,
        "ground_truth": ground_truths,
        "pixel_values": pixel_values_list,
    })


# ---------------------------------------------------------------------------
# Reward wrapper that weights by grpo.yaml reward.weights
# ---------------------------------------------------------------------------

def make_weighted_reward_fns(cfg: GRPOConfig) -> list:
    weights = {
        "reward_parse": cfg.reward.parse,
        "reward_schema": cfg.reward.schema,
        "reward_coverage": cfg.reward.coverage,
        "reward_value_match": cfg.reward.value_match,
        "reward_anti_hack": cfg.reward.anti_hack,
    }
    weighted = []
    for fn in REWARD_FNS:
        w = weights.get(fn.__name__, 1.0)
        if w == 1.0:
            weighted.append(fn)
        else:
            def _make_scaled(f, scale):
                def scaled(completions, **kw):
                    return [v * scale for v in f(completions, **kw)]
                scaled.__name__ = f.__name__
                return scaled
            weighted.append(_make_scaled(fn, w))
    return weighted


# ---------------------------------------------------------------------------
# Custom GRPO trainer for DocVLM
# ---------------------------------------------------------------------------

class VLMGRPOTrainer(Trainer):
    """GRPO training for DocVLM.

    Implements the GRPO update rule directly in compute_loss, handling visual
    token injection (inputs_embeds splicing) that standard TRL trainers cannot.

    Reference model: frozen copy of the initial projector weights. The frozen
    LLM and vision encoder are shared — only the projector generates gradient.
    """

    def __init__(
        self,
        *args,
        tokenizer: AutoTokenizer,
        reward_funcs: list,
        num_generations: int = 4,
        beta: float = 0.04,
        max_completion_length: int = 256,
        temperature: float = 1.0,
        top_p: float = 0.95,
        baseline_type: str = "grpo",
        ema_baseline_alpha: float = 0.9,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._tokenizer = tokenizer
        self.reward_funcs = reward_funcs
        self.num_generations = num_generations
        self.beta = beta
        self.max_completion_length = max_completion_length
        self.temperature = temperature
        self.top_p = top_p
        self._baseline_type = baseline_type
        self._ema_alpha = ema_baseline_alpha
        self._ema_mean = 0.0   # running mean baseline for reinforce
        self._ema_std = 1.0    # running std for reinforce (avoids rescaling the lr)
        self._metrics: dict[str, list] = defaultdict(list)

        # Frozen reference projector (copy of initial weights)
        model = self.model
        self._ref_projector = copy.deepcopy(model.projector)
        self._ref_projector.eval()
        for p in self._ref_projector.parameters():
            p.requires_grad = False
        device = next(model.llm.parameters()).device
        self._ref_projector = self._ref_projector.to(device)

    # ------------------------------------------------------------------
    # Core GRPO loss
    # ------------------------------------------------------------------

    def compute_loss(
        self,
        model: DocVLM,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        device = next(model.llm.parameters()).device
        tok = self._tokenizer
        G = self.num_generations

        pixel_values: torch.Tensor = inputs["pixel_values"].to(device, dtype=torch.bfloat16)
        prompts_text: list[str] = inputs["prompt"]
        ground_truths: list[str | None] = inputs["ground_truth"]
        B = pixel_values.size(0)

        # Tokenize prompts (left-padded)
        enc = tok(
            prompts_text,
            return_tensors="pt",
            padding=True,
            padding_side="left",
            add_special_tokens=False,
        )
        prompt_ids: torch.Tensor = enc["input_ids"].to(device)       # (B, Tp)
        prompt_mask: torch.Tensor = enc["attention_mask"].to(device)  # (B, Tp)
        Tp = prompt_ids.size(1)

        # Expand for G generations per prompt
        pv_rep = pixel_values.repeat_interleave(G, dim=0)
        ids_rep = prompt_ids.repeat_interleave(G, dim=0)
        mask_rep = prompt_mask.repeat_interleave(G, dim=0)

        # Generate G completions per prompt (inputs_embeds → only new tokens returned)
        with torch.no_grad():
            gen_ids = model.generate(
                pixel_values=pv_rep,
                input_ids=ids_rep,
                attention_mask=mask_rep,
                max_new_tokens=self.max_completion_length,
                do_sample=True,
                temperature=self.temperature,
                top_p=self.top_p,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )  # (B*G, Tc) — only new tokens
        gen_ids = gen_ids.clone()  # escape inference_mode so tensors can be saved for backward

        Tc = gen_ids.size(1)

        # Decode completions
        completions = [
            tok.decode(gen_ids[i], skip_special_tokens=True).strip()
            for i in range(B * G)
        ]

        # Compute rewards
        gt_rep = [gt for gt in ground_truths for _ in range(G)]
        prompts_rep = [p for p in prompts_text for _ in range(G)]

        rewards = torch.zeros(B * G, device=device)
        reward_components: dict[str, float] = {}
        for fn in self.reward_funcs:
            r = torch.tensor(
                fn(completions, ground_truth=gt_rep, prompts=prompts_rep),
                device=device, dtype=torch.float32,
            )
            rewards += r
            reward_components[fn.__name__] = r.mean().item()

        # Compute advantages: GRPO (within-group norm) or REINFORCE (EMA baseline)
        if self._baseline_type == "reinforce":
            alpha = self._ema_alpha
            self._ema_mean = alpha * self._ema_mean + (1 - alpha) * rewards.mean().item()
            self._ema_std = alpha * self._ema_std + (1 - alpha) * rewards.std().clamp(min=1e-4).item()
            advantages = (rewards - self._ema_mean) / self._ema_std  # (B*G,)
        else:
            rewards_grouped = rewards.view(B, G)
            mean_r = rewards_grouped.mean(1).repeat_interleave(G)
            std_r = rewards_grouped.std(1).clamp(min=1e-4).repeat_interleave(G)
            advantages = (rewards - mean_r) / std_r  # (B*G,)

        # Completion mask: 1 up to and including EOS, 0 after
        is_eos = gen_ids == tok.eos_token_id
        eos_idx = torch.where(
            is_eos.any(1),
            is_eos.int().argmax(1),
            torch.full((B * G,), Tc - 1, device=device),
        )
        seq_idx = torch.arange(Tc, device=device).unsqueeze(0).expand(B * G, -1)
        compl_mask = (seq_idx <= eos_idx.unsqueeze(1)).float()  # (B*G, Tc)

        # Forward pass: prompt + completion for log-prob computation
        full_ids = torch.cat([ids_rep, gen_ids], dim=1)              # (B*G, Tp + Tc)
        full_mask = torch.cat([mask_rep, compl_mask.long()], dim=1)  # (B*G, Tp + Tc)

        # Current-policy log-probs
        outputs = model(pixel_values=pv_rep, input_ids=full_ids, attention_mask=full_mask)
        logits = outputs.logits  # (B*G, Tp + Tc + Nv - 1, V)
        Nv = model.num_visual_tokens  # 196

        # Completion starts at spliced position Tp + Nv - 1.
        # Logit at spliced index i predicts token i+1, so logit predicting
        # completion[0] is at spliced index Tp + Nv - 2.
        start = Tp + Nv - 2
        compl_logits = logits[:, start : start + Tc, :]              # (B*G, Tc, V)
        log_probs = compl_logits.log_softmax(-1)
        per_token_logps = torch.gather(log_probs, 2, gen_ids.unsqueeze(2)).squeeze(2)

        # Reference-policy log-probs (frozen projector, shared LLM + vision)
        with torch.no_grad():
            vis = model._encode_visual(pv_rep)
            ref_proj_dtype = next(self._ref_projector.parameters()).dtype
            ref_vis = self._ref_projector(vis.to(ref_proj_dtype)).to(model.llm.dtype)
            txt_emb = model.llm.get_input_embeddings()(full_ids)
            ref_emb, ref_mask_sp, _ = model._splice(txt_emb, ref_vis, full_ids, full_mask, None)
            ref_out = model.llm(inputs_embeds=ref_emb, attention_mask=ref_mask_sp)
            ref_compl_logits = ref_out.logits[:, start : start + Tc, :]
            ref_log_probs = ref_compl_logits.log_softmax(-1)
            ref_per_token_logps = torch.gather(
                ref_log_probs, 2, gen_ids.unsqueeze(2)
            ).squeeze(2)

        # GRPO loss: policy-gradient term + KL penalty
        # KL(π_θ || π_ref): exp(logp - logp_ref) - (logp - logp_ref) - 1
        per_token_kl = (
            torch.exp(per_token_logps - ref_per_token_logps)
            - (per_token_logps - ref_per_token_logps)
            - 1
        )
        # Importance ratio π_θ / π_ref weighted by advantage (unclipped GRPO)
        ratio = torch.exp(per_token_logps - ref_per_token_logps.detach())
        policy_term = ratio * advantages.unsqueeze(1)
        per_token_loss = -(policy_term - self.beta * per_token_kl)
        seq_lens = compl_mask.sum(1).clamp(min=1)
        loss = ((per_token_loss * compl_mask).sum(1) / seq_lens).mean()

        # Metrics
        self._metrics["reward"].append(rewards.mean().item())
        self._metrics["reward_std"].append(rewards.std().item())
        self._metrics["kl"].append(
            ((per_token_kl * compl_mask).sum(1) / seq_lens).mean().item()
        )
        self._metrics["completion_length"].append(compl_mask.sum(1).float().mean().item())
        for k, v in reward_components.items():
            self._metrics[f"rewards/{k}"].append(v)
        if torch.cuda.is_available():
            self._metrics["gpu_mem_gb"].append(
                torch.cuda.memory_allocated(device) / 1024 ** 3
            )

        return loss

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        metrics = {k: sum(v) / len(v) for k, v in self._metrics.items() if v}
        self._metrics.clear()
        logs = {**logs, **metrics}
        super().log(logs)

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        return (torch.tensor(0.0), None, None)
