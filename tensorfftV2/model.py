"""
tensorfftV2.model — FixedSpectralLM backbone + generation.

The backbone stacks N spectral blocks (FixedSpectralBlock, FrequencyNativeBlock,
or BicameralBlock) on top of a byte-level embedding (vocab=256) and produces
logits via weight-tied output projection.

Supports two embedding modes:
  - ``use_freq_embed=False``: Standard ``nn.Embedding`` (default, weight-tied output).
  - ``use_freq_embed=True``: ``FrequencyEmbedding`` — learnable spectral signatures
    with position encoded via phase rotation.  Output head is a separate linear.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from tensorfftV2.blocks import BicameralBlock, FixedSpectralBlock, FrequencyNativeBlock
from tensorfftV2.freq_embed import FrequencyEmbedding


@dataclass
class ModelConfig:
    vocab_size: int = 256
    d_model: int = 512
    n_layers: int = 6
    seq_len: int = 1024
    kernel_len: int = 128
    transition_bins: int = 32
    dropout: float = 0.1
    frequency_native: bool = False
    bicameral: bool = False
    use_freq_embed: bool = False


class FixedSpectralLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.use_freq_embed = cfg.use_freq_embed

        if cfg.use_freq_embed:
            self.freq_embed = FrequencyEmbedding(
                vocab_size=cfg.vocab_size,
                d_model=cfg.d_model,
                max_seq_len=cfg.seq_len + 64,
            )
            # Separate output projection (can't weight-tie with spectral embed)
            self.out_proj = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
            nn.init.normal_(self.out_proj.weight, std=0.02)
            # Keep a dummy .embed for compatibility with ChunkLM
            self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
            self.embed.weight.requires_grad = False  # not used
        else:
            self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
            self.freq_embed = None
            self.out_proj = None

        if cfg.bicameral:
            block_cls = BicameralBlock
        elif cfg.frequency_native:
            block_cls = FrequencyNativeBlock
        else:
            block_cls = FixedSpectralBlock

        self.blocks = nn.ModuleList([
            block_cls(
                cfg.d_model,
                seq_len=cfg.seq_len,
                kernel_len=cfg.kernel_len,
                transition_bins=cfg.transition_bins,
                dropout=cfg.dropout,
            )
            for _ in range(cfg.n_layers)
        ])
        self.ln_f = nn.LayerNorm(cfg.d_model)

    def forward(self, x: torch.Tensor, cutoff: int | None = None) -> torch.Tensor:
        """``x: [B, T] long`` → logits ``[B, T, V]``."""
        h = self.forward_hidden(x, cutoff=cutoff)
        if self.out_proj is not None:
            return self.out_proj(h)
        return torch.matmul(h, self.embed.weight.t())

    def forward_hidden(self, x: torch.Tensor, cutoff: int | None = None) -> torch.Tensor:
        if self.use_freq_embed and self.freq_embed is not None:
            h = self.freq_embed(x)
        else:
            h = self.embed(x)
        for blk in self.blocks:
            h = blk(h, cutoff=cutoff)
        return self.ln_f(h)


# ------------------------------------------------------------------
# Generation
# ------------------------------------------------------------------

@torch.no_grad()
def generate(
    model: FixedSpectralLM,
    prompt: str,
    *,
    max_new: int = 400,
    temperature: float = 0.8,
    top_p: float = 0.9,
    top_k: int = 0,
    repetition_penalty: float = 1.25,
    repetition_window: int = 256,
    max_run_length: int = 6,
    ascii_only: bool = True,
    cutoff: int | None = None,
    device: str = "cuda",
) -> str:
    model.eval()
    seq_len = model.cfg.seq_len
    ctx = list(prompt.encode("utf-8", errors="ignore")) or [32]

    def _top_p(logits_1d, p):
        sorted_logits, sorted_idx = torch.sort(logits_1d, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cdf = torch.cumsum(probs, dim=-1)
        keep = cdf <= p
        keep[0] = True
        n_keep = keep.sum().item()
        masked = torch.full_like(logits_1d, -float("inf"))
        masked[sorted_idx[:n_keep]] = logits_1d[sorted_idx[:n_keep]]
        return masked

    for _ in range(max_new):
        x = torch.tensor([ctx[-seq_len:]], dtype=torch.long, device=device)
        logits = model(x, cutoff=cutoff)[0, -1].float()

        # Repetition penalty
        recent = ctx[-repetition_window:]
        for tok in set(recent):
            logits[tok] /= repetition_penalty

        # ASCII filter
        if ascii_only:
            banned = torch.ones_like(logits, dtype=torch.bool)
            banned[10] = False
            banned[32:127] = False
            logits[banned] = -float("inf")

        # Anti-stutter
        if len(ctx) >= max_run_length and all(b == ctx[-1] for b in ctx[-max_run_length:]):
            logits[ctx[-1]] = -float("inf")

        logits /= temperature

        if top_p < 1.0:
            logits = _top_p(logits, top_p)
        if top_k > 0:
            v, _ = torch.topk(logits, min(top_k, logits.numel()))
            logits[logits < v[-1]] = -float("inf")

        probs = F.softmax(logits, dim=-1)
        ctx.append(int(torch.multinomial(probs, 1).item()))

    return bytes(ctx).decode("utf-8", errors="replace")
