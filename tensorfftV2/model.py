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
from tensorfftV2.resonance import ResonanceBlock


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
    resonance: bool = False
    resonance_heads: int = 4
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

        if cfg.resonance:
            block_cls = ResonanceBlock
        elif cfg.bicameral:
            block_cls = BicameralBlock
        elif cfg.frequency_native:
            block_cls = FrequencyNativeBlock
        else:
            block_cls = FixedSpectralBlock

        block_kwargs = dict(
            seq_len=cfg.seq_len,
            kernel_len=cfg.kernel_len,
            transition_bins=cfg.transition_bins,
            dropout=cfg.dropout,
        )
        if cfg.resonance:
            block_kwargs["n_heads"] = cfg.resonance_heads

        self.blocks = nn.ModuleList([
            block_cls(cfg.d_model, **block_kwargs)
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
    ngram_penalty: int = 12,
    ngram_penalty_strength: float = 2.0,
    ascii_only: bool = True,
    cutoff: int | None = None,
    device: str = "cuda",
) -> str:
    """Generate text with repetition, n-gram, and anti-stutter penalties.

    Parameters
    ----------
    ngram_penalty : int
        N-gram size for the no-repeat penalty.  Any token that would create
        a repeated n-gram of this length is penalised.  Set to 0 to disable.
        Default 12 (byte-level: ~2 words, preserving all common English
        subword patterns while preventing phrase-level repetition).
    ngram_penalty_strength : float
        Logit penalty for repeated n-grams.  Default 2.0 (gentle nudge).
        Use ``inf`` for hard ban.
    """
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

    def _ngram_banned_tokens(context: list[int], n: int) -> set[int]:
        """Return set of token IDs that would create a repeated n-gram."""
        if n <= 1 or len(context) < n - 1:
            return set()
        # Collect all (n-1)-grams and their continuations
        ngrams: dict[tuple[int, ...], set[int]] = {}
        for i in range(len(context) - n + 1):
            prefix = tuple(context[i : i + n - 1])
            continuation = context[i + n - 1]
            if prefix not in ngrams:
                ngrams[prefix] = set()
            ngrams[prefix].add(continuation)
        # Check what the current (n-1)-gram suffix is
        current_prefix = tuple(context[-(n - 1) :])
        return ngrams.get(current_prefix, set())

    for _ in range(max_new):
        x = torch.tensor([ctx[-seq_len:]], dtype=torch.long, device=device)
        logits = model(x, cutoff=cutoff)[0, -1].float()

        # Repetition penalty
        recent = ctx[-repetition_window:]
        for tok in set(recent):
            logits[tok] /= repetition_penalty

        # N-gram penalty: penalise tokens that would create repeated n-grams
        if ngram_penalty > 0:
            banned = _ngram_banned_tokens(ctx, ngram_penalty)
            for tok in banned:
                if ngram_penalty_strength == float("inf"):
                    logits[tok] = -float("inf")
                else:
                    logits[tok] -= ngram_penalty_strength

        # ASCII filter
        if ascii_only:
            banned_mask = torch.ones_like(logits, dtype=torch.bool)
            banned_mask[10] = False
            banned_mask[32:127] = False
            logits[banned_mask] = -float("inf")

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
