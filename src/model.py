"""DocVLM: frozen SigLIP + trainable Projector + frozen TinyLlama.

Visual tokens are injected via inputs_embeds splicing: the <IMG> placeholder
token in the prompt is replaced by 196 patch embeddings from the projector
before the LLM forward pass. Only projector parameters receive gradients.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    SiglipVisionModel,
    SiglipImageProcessor,
)
from transformers.generation.logits_process import LogitsProcessor, LogitsProcessorList
from transformers.modeling_outputs import CausalLMOutputWithPast

from src.config import ModelConfig


def build_2d_sincos_pos_embed(h: int, w: int, dim: int, device: torch.device | None = None) -> Tensor:
    """Fixed 2D sin/cos positional embedding for an h×w patch grid."""
    assert dim % 4 == 0, "dim must be divisible by 4"
    half = dim // 4
    omega = 1.0 / (10000.0 ** (torch.arange(half, dtype=torch.float32) / half))
    grid_h = torch.arange(h, dtype=torch.float32)
    grid_w = torch.arange(w, dtype=torch.float32)
    grid_h, grid_w = torch.meshgrid(grid_h, grid_w, indexing="ij")
    ph = grid_h.reshape(-1, 1) * omega  # (h*w, dim//4)
    pw = grid_w.reshape(-1, 1) * omega
    embed = torch.cat([ph.sin(), ph.cos(), pw.sin(), pw.cos()], dim=-1)  # (h*w, dim)
    return embed.to(device) if device is not None else embed


IMG_TOKEN = "<IMG>"


class _NanLogitsProcessor(LogitsProcessor):
    """Replace NaN/inf logits with a large-negative value before sampling.

    The cross-attention projector with bfloat16 can occasionally produce
    logit values that overflow to inf/NaN in later LLM layers. This processor
    acts as a last-resort guard so torch.multinomial never sees bad values.
    """
    def __call__(self, input_ids: Tensor, scores: Tensor) -> Tensor:
        return torch.nan_to_num(scores, nan=-1e4, posinf=1e4, neginf=-1e4)


class Projector(nn.Module):
    """2-layer MLP: vision_dim → hidden_dim → llm_dim, GELU activation."""

    def __init__(self, in_dim: int = 768, hidden_dim: int = 2048, out_dim: int = 2048) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class CrossAttentionProjector(nn.Module):
    """Learned-query cross-attention resampler.

    M query vectors cross-attend to the N_v SigLIP patch tokens, compressing
    them to M tokens in LLM embedding space. Harder to collapse than a shared
    MLP because distinct queries must specialise to different image regions.
    """

    def __init__(self, vis_dim: int = 768, llm_dim: int = 2048, num_queries: int = 32, num_heads: int = 8) -> None:
        super().__init__()
        self.num_queries = num_queries
        self.queries = nn.Parameter(torch.randn(num_queries, llm_dim) * 0.02)
        self.kv_proj = nn.Linear(vis_dim, llm_dim)
        self.cross_attn = nn.MultiheadAttention(llm_dim, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(llm_dim)
        self.out_proj = nn.Linear(llm_dim, llm_dim)

    def forward(self, x: Tensor) -> Tensor:
        B = x.size(0)
        kv = self.kv_proj(x)                              # (B, N_v, llm_dim)
        q = self.queries.unsqueeze(0).expand(B, -1, -1)   # (B, M, llm_dim)
        out, _ = self.cross_attn(q, kv, kv)               # (B, M, llm_dim)
        return self.norm(self.out_proj(out))               # (B, M, llm_dim)


class DocVLM(nn.Module):
    """Frozen SigLIP + trainable Projector + frozen TinyLlama.

    Only self.projector parameters are in the optimizer. The vision encoder
    and LLM are frozen and set to eval mode at init.
    """

    def __init__(self, cfg: ModelConfig, tokenizer: AutoTokenizer) -> None:
        super().__init__()
        self.cfg = cfg
        self.tokenizer = tokenizer

        # Vision encoder (frozen)
        self.vision_encoder: SiglipVisionModel = SiglipVisionModel.from_pretrained(
            cfg.vision, torch_dtype=torch.bfloat16
        )

        # LLM (frozen, optionally 4-bit)
        bnb_config = None
        if cfg.load_in_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
        self.llm: AutoModelForCausalLM = AutoModelForCausalLM.from_pretrained(
            cfg.llm,
            quantization_config=bnb_config,
            torch_dtype=torch.bfloat16 if not cfg.load_in_4bit else None,
            device_map="auto" if cfg.load_in_4bit else None,
        )

        # Projector (trainable) — MLP or cross-attention resampler
        llm_hidden = self.llm.config.hidden_size
        vision_hidden = self.vision_encoder.config.hidden_size
        if cfg.projector_type == "cross_attn":
            self.projector: nn.Module = CrossAttentionProjector(
                vis_dim=vision_hidden, llm_dim=llm_hidden,
                num_queries=cfg.num_queries, num_heads=cfg.num_heads,
            )
            self.num_visual_tokens = cfg.num_queries
        else:
            self.projector = Projector(in_dim=vision_hidden, hidden_dim=llm_hidden, out_dim=llm_hidden)
            self.num_visual_tokens = cfg.num_visual_tokens
        # MLP projector: cast to bfloat16 to match LLM dtype.
        # CrossAttentionProjector stays in float32 — bfloat16 overflows in MHA
        # at head_dim=256 and the float32 output is cast to LLM dtype in forward().
        if cfg.projector_type != "cross_attn":
            self.projector = self.projector.to(torch.bfloat16)
        self._use_2d_pos_embed = cfg.use_2d_pos_embed

        # Freeze base models
        for p in self.vision_encoder.parameters():
            p.requires_grad = False
        for p in self.llm.parameters():
            p.requires_grad = False

        self.vision_encoder.eval()
        self.llm.eval()

        # Co-locate vision encoder + projector with the LLM's primary device.
        # When load_in_4bit=True the LLM is placed on CUDA via device_map="auto";
        # without this the vision encoder stays on CPU and pixel_values mismatch.
        llm_device = next(self.llm.parameters()).device
        self.vision_encoder = self.vision_encoder.to(llm_device)
        self.projector = self.projector.to(llm_device)

        # Register <IMG> special token. The new embedding row is random-init and never
        # used directly — _splice() always replaces it with visual tokens before forward.
        # We still must resize the LLM embedding table so token ID lookup doesn't OOB.
        tokenizer.add_special_tokens({"additional_special_tokens": [IMG_TOKEN]})
        self.img_token_id: int = tokenizer.convert_tokens_to_ids(IMG_TOKEN)
        self.llm.resize_token_embeddings(len(tokenizer))

        # Re-freeze LLM: resize_token_embeddings may add an unfrozen row
        for p in self.llm.parameters():
            p.requires_grad = False

        self._assert_frozen()
        self.print_trainable_parameters()

    def train(self, mode: bool = True) -> "DocVLM":
        """Keep frozen backbone in eval mode regardless of Trainer's model.train() call.

        HuggingFace Trainer calls model.train() before every training step, which
        recursively sets all submodules — including the frozen 4-bit NF4 LLM — to
        training mode. NF4 dequantization behaves differently in train vs eval mode
        and produces NaN logits when given non-trivial visual token inputs.
        """
        super().train(mode)
        self.vision_encoder.eval()
        self.llm.eval()
        return self

    def _assert_frozen(self) -> None:
        for name, p in self.named_parameters():
            if p.requires_grad:
                assert "projector" in name, (
                    f"Only projector params should be trainable, found: {name}"
                )

    def print_trainable_parameters(self) -> None:
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(f"Trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.3f}%)")

    def _splice(
        self,
        text_embeds: Tensor,
        visual: Tensor,
        input_ids: Tensor,
        attention_mask: Tensor,
        labels: Optional[Tensor],
    ) -> tuple[Tensor, Tensor, Optional[Tensor]]:
        """Replace <IMG> placeholder with N_v visual embeddings.

        Returns tensors of length T - 1 + N_v, with visual positions masked
        from labels (-100) so the LLM is not asked to predict image tokens.
        """
        B, T, D = text_embeds.shape
        N_v = visual.shape[1]
        new_len = T - 1 + N_v

        device = text_embeds.device
        dtype = text_embeds.dtype

        new_embeds = torch.zeros(B, new_len, D, device=device, dtype=dtype)
        new_mask = torch.zeros(B, new_len, device=device, dtype=attention_mask.dtype)
        new_labels: Optional[Tensor] = None
        if labels is not None:
            new_labels = torch.full((B, new_len), -100, device=device, dtype=labels.dtype)

        for b in range(B):
            positions = (input_ids[b] == self.img_token_id).nonzero(as_tuple=True)[0]
            assert len(positions) == 1, (
                f"Expected exactly 1 <IMG> token, found {len(positions)} in batch item {b}"
            )
            pos = positions[0].item()

            new_embeds[b, :pos] = text_embeds[b, :pos]
            new_embeds[b, pos : pos + N_v] = visual[b]
            new_embeds[b, pos + N_v :] = text_embeds[b, pos + 1 :]

            new_mask[b, :pos] = attention_mask[b, :pos]
            new_mask[b, pos : pos + N_v] = 1
            new_mask[b, pos + N_v :] = attention_mask[b, pos + 1 :]

            if labels is not None and new_labels is not None:
                new_labels[b, :pos] = labels[b, :pos]
                # visual positions stay -100
                new_labels[b, pos + N_v :] = labels[b, pos + 1 :]

        return new_embeds, new_mask, new_labels

    def _encode_visual(self, pixel_values: Tensor) -> Tensor:
        """Run the frozen vision encoder and optional 2D positional embedding."""
        with torch.no_grad():
            visual = self.vision_encoder(pixel_values=pixel_values).last_hidden_state
        if self._use_2d_pos_embed:
            h = w = int(visual.shape[1] ** 0.5)  # 14×14 for SigLIP-base 224px
            pos = build_2d_sincos_pos_embed(h, w, visual.shape[-1], visual.device)
            visual = visual + pos.to(visual.dtype)
        return visual

    def _project_visual(self, pixel_values: Tensor) -> Tensor:
        """Encode and project pixel_values to LLM embedding space."""
        visual = self._encode_visual(pixel_values)
        proj_dtype = next(self.projector.parameters()).dtype
        projected = self.projector(visual.to(proj_dtype))
        self._last_projected = projected  # SFT trainer reads this for diversity loss
        return projected.to(self.llm.dtype)

    def forward(
        self,
        pixel_values: Tensor,
        input_ids: Tensor,
        attention_mask: Tensor,
        labels: Optional[Tensor] = None,
    ) -> CausalLMOutputWithPast:
        visual = self._project_visual(pixel_values)
        text_embeds = self.llm.get_input_embeddings()(input_ids)
        inputs_embeds, new_mask, new_labels = self._splice(
            text_embeds, visual, input_ids, attention_mask, labels
        )
        return self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=new_mask,
            labels=new_labels,
            return_dict=True,
        )

    @torch.inference_mode()
    def generate(
        self,
        pixel_values: Tensor,
        input_ids: Tensor,
        attention_mask: Tensor,
        max_new_tokens: int = 256,
        **gen_kwargs,
    ) -> Tensor:
        """Generate text given image + prompt. Returns token ids (B, T_new)."""
        visual = self._project_visual(pixel_values)
        text_embeds = self.llm.get_input_embeddings()(input_ids)
        inputs_embeds, new_mask, _ = self._splice(
            text_embeds, visual, input_ids, attention_mask, labels=None
        )
        # Inject NaN guard so torch.multinomial never sees bad logits
        processors = gen_kwargs.pop("logits_processor", LogitsProcessorList())
        processors.insert(0, _NanLogitsProcessor())
        return self.llm.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=new_mask,
            max_new_tokens=max_new_tokens,
            logits_processor=processors,
            **gen_kwargs,
        )

    def save_projector(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.projector.state_dict(), path / "projector.pt")

    def load_projector(self, path: str | Path) -> None:
        path = Path(path)
        state = torch.load(path / "projector.pt", map_location="cpu")
        self.projector.load_state_dict(state)
        # load_state_dict adopts the checkpoint dtype (bfloat16); restore float32
        # for cross_attn so its weights always match the inputs we cast to float32.
        if self.cfg.projector_type == "cross_attn":
            self.projector.to(torch.float32)


def build_model(cfg: ModelConfig, tokenizer: AutoTokenizer) -> DocVLM:
    """Instantiate DocVLM from config. Tokenizer is mutated to add <IMG> token."""
    return DocVLM(cfg, tokenizer)
