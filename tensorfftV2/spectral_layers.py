"""
tensorfftV2.spectral_layers — O(n log n) spectral mixing layers.

Provides:
  - SpectralMixingLayer: FFT → learnable filter → IFFT along sequence dim.
  - SpectralMLPBlock: Spectral mixing + MLP with residual connections.
  - HybridSpectralAttention: Spectral mixing + windowed local attention.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralMixingLayer(nn.Module):
    """O(n log n) global context mixing via FFT along the sequence dimension.

    Mental model:
      - Token embeddings stay real (semantics preserved).
      - FFT across sequence captures global structure.
      - Learnable complex filters amplify/attenuate frequencies.
      - IFFT returns to time domain.

    If ``learnable=False`` the layer is parameter-free (pure FFT mixing).
    """

    def __init__(
        self,
        embed_dim: int,
        num_filters: Optional[int] = None,
        dropout: float = 0.0,
        learnable: bool = True,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_filters = num_filters or (embed_dim // 2)
        self.learnable = learnable

        if learnable:
            self.weight_real = nn.Parameter(torch.ones(embed_dim, self.num_filters))
            self.weight_imag = nn.Parameter(torch.zeros(embed_dim, self.num_filters))
            self.bias = nn.Parameter(torch.zeros(embed_dim))
        else:
            self.register_parameter("weight_real", None)
            self.register_parameter("weight_imag", None)
            self.register_parameter("bias", None)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, T, D)`` → ``(B, T, D)``."""
        B, T, D = x.shape
        assert D == self.embed_dim

        x_freq = torch.fft.fft(x, dim=1)  # complex

        if self.learnable and self.weight_real is not None:
            k = min(self.num_filters, T // 2)
            weight = torch.complex(self.weight_real, self.weight_imag)
            filtered = torch.zeros_like(x_freq)
            filtered[:, :k, :] = x_freq[:, :k, :] * weight[:, :k].T.unsqueeze(0)
            x_freq = filtered

        y = torch.fft.ifft(x_freq, dim=1).real

        if self.learnable and self.bias is not None:
            y = y + self.bias

        return self.dropout(y)


class SpectralMLPBlock(nn.Module):
    """Spectral mixing (global) + MLP (local) with pre-norm residuals."""

    def __init__(self, embed_dim: int, mlp_ratio: int = 4, dropout: float = 0.1):
        super().__init__()
        self.spectral_mix = SpectralMixingLayer(embed_dim, dropout=dropout, learnable=True)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        hidden = embed_dim * mlp_ratio
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.spectral_mix(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class HybridSpectralAttention(nn.Module):
    """Spectral mixing for global context + multi-head attention for local detail."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 8,
        window_size: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.spectral = SpectralMixingLayer(embed_dim, dropout=dropout)
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        global_ctx = self.spectral(x)
        qkv = self.qkv(self.norm(x + global_ctx))
        qkv = qkv.reshape(B, T, 3, self.num_heads, D // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(D // self.num_heads)
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        out = (attn @ v).transpose(1, 2).reshape(B, T, D)
        out = self.proj(out)
        return x + self.dropout(out)
