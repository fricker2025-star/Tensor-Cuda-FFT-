"""
tensorfftV2.heads — Prediction heads for the spectral language model.

Provides:
  - DualHead: Character (256) + Token (50257) multi-scale supervision.
  - SegmentationHead: 1-neuron word-boundary detector.
  - PhaseClockHead: 2-neuron word-as-wave phase predictor.
  - ChunkLM: Non-autoregressive chunk prediction wrapper.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from tensorfftV2.ssm import SpectralEMA, EMAConfig


# ======================================================================
# DualHead — character + token supervision
# ======================================================================

class DualHead(nn.Module):
    """Character head (next byte) + token head (BPE token, training only)."""

    def __init__(self, d_model: int, vocab_size: int = 256, token_vocab_size: int = 50257):
        super().__init__()
        self.char_head = nn.Linear(d_model, vocab_size)
        self.token_head = nn.Linear(d_model, token_vocab_size)
        for h in (self.char_head, self.token_head):
            nn.init.normal_(h.weight, std=0.02)
            nn.init.zeros_(h.bias)

    def forward(self, hidden: torch.Tensor, return_token_logits: bool = True):
        char_logits = self.char_head(hidden)
        if return_token_logits:
            return char_logits, self.token_head(hidden)
        return char_logits


def compute_dual_loss(
    char_logits: torch.Tensor,
    token_logits: torch.Tensor,
    char_targets: torch.Tensor,
    token_targets: torch.Tensor,
    char_weight: float = 1.0,
    token_weight: float = 0.5,
):
    char_loss = nn.functional.cross_entropy(char_logits.reshape(-1, 256), char_targets.reshape(-1))
    token_loss = nn.functional.cross_entropy(
        token_logits.reshape(-1, token_logits.size(-1)),
        token_targets.reshape(-1),
        ignore_index=0,
    )
    return char_weight * char_loss + token_weight * token_loss, char_loss, token_loss


# ======================================================================
# SegmentationHead — 1-neuron word boundary
# ======================================================================

class SegmentationHead(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.head = nn.Linear(d_model, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.head(hidden).squeeze(-1)


def get_word_boundaries(text_bytes: torch.Tensor) -> torch.Tensor:
    """``[B, T]`` bytes → ``[B, T]`` float boundary labels."""
    B, T = text_bytes.shape
    boundaries = torch.zeros_like(text_bytes, dtype=torch.float32)
    for t in range(T - 1):
        nc = text_bytes[:, t + 1]
        is_boundary = (
            (nc == 32)
            | ((nc >= 33) & (nc <= 47))
            | ((nc >= 58) & (nc <= 64))
            | ((nc >= 91) & (nc <= 96))
            | ((nc >= 123) & (nc <= 126))
            | (nc == 10) | (nc == 13)
        )
        boundaries[:, t] = is_boundary.float()
    boundaries[:, -1] = 1.0
    return boundaries


# ======================================================================
# PhaseClockHead — 2-neuron word-as-wave
# ======================================================================

class PhaseClockHead(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.head = nn.Linear(d_model, 2)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.head(hidden)


# ======================================================================
# ChunkLM — non-autoregressive chunk prediction
# ======================================================================

class ChunkLM(nn.Module):
    """Backbone + chunk head.  Predicts N future bytes at once."""

    def __init__(
        self,
        backbone: nn.Module,
        chunk: int,
        *,
        use_ema: bool = False,
        ema_chunk_len: int = 16,
        ema_rho_init: float = 0.95,
        ema_mode: str = "aligned",
    ):
        super().__init__()
        self.backbone = backbone
        self.chunk = int(chunk)
        d_model = backbone.embed.weight.shape[1]
        self.head = nn.Linear(d_model, 256 * self.chunk)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)

        self.use_ema = bool(use_ema)
        self.ema_chunk_len = int(ema_chunk_len)
        if self.use_ema:
            n_freqs = self.ema_chunk_len // 2 + 1
            self.ema = SpectralEMA(EMAConfig(n_freqs=n_freqs, rho_init=ema_rho_init, mode=ema_mode))
            self.ema_proj = nn.Linear(2 * n_freqs, d_model)
            nn.init.normal_(self.ema_proj.weight, std=0.01)
            nn.init.zeros_(self.ema_proj.bias)

    def forward(self, x: torch.Tensor, cutoff: int | None = None) -> torch.Tensor:
        """``x: [B, T]`` → logits ``[B, chunk, 256]``."""
        h = self.backbone.forward_hidden(x, cutoff=cutoff)
        last = h[:, -1, :]

        if self.use_ema:
            B, T = x.shape
            L = self.ema_chunk_len
            n_chunks = T // L
            if n_chunks > 0:
                xx = x[:, : n_chunks * L].reshape(B, n_chunks, L).to(torch.float32)
                xx = (xx / 127.5) - 1.0
                fft_chunks = torch.fft.rfft(xx, dim=-1)
                ema_state = self.ema.scan(fft_chunks)
                feat = torch.view_as_real(ema_state).reshape(B, -1)
                last = last + self.ema_proj(feat.to(last.dtype))

        return self.head(last).view(x.size(0), self.chunk, 256)
