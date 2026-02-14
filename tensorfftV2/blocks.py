"""
tensorfftV2.blocks — Backbone blocks for the spectral language model.

Provides three block variants (all share the same ``forward(x, cutoff)`` API):
  - FixedSpectralBlock: Causal FFT-conv + time-domain FFN (baseline).
  - FrequencyNativeBlock: Causal FFT-conv + frequency-domain FFN (experimental).
  - BicameralBlock: Dual-path (frequency global + time local) with fusion.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from tensorfftV2.frequency_native import (
    FrequencyConvFunc,
    PhaseShift,
    SpectralFFN,
)


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p *= 2
    return p


def _apply_cutoff(y_freq: torch.Tensor, cutoff: int | None, transition_bins: int) -> torch.Tensor:
    """Hann-windowed cutoff with wide transition band to suppress Gibbs ringing.

    Instead of a sharp cosine roll-off over `transition_bins`, we use a full
    Hann window over a wider band (2x transition_bins) which has much better
    sidelobe suppression (-31 dB vs -13 dB for rectangular).
    """
    if cutoff is None:
        return y_freq
    Fbins = y_freq.size(1)
    cutoff_idx = min(int(cutoff), Fbins)
    if cutoff_idx >= Fbins:
        return y_freq
    # Use 2x wider transition for smoother roll-off
    trans = min(transition_bins * 2, cutoff_idx)
    mask = torch.ones(Fbins, device=y_freq.device, dtype=y_freq.real.dtype)
    start = max(0, cutoff_idx - trans)
    if trans > 0:
        # Hann window (raised cosine squared) — much better sidelobe suppression
        t = torch.linspace(0, 1, steps=trans, device=y_freq.device, dtype=mask.dtype)
        hann = 0.5 * (1.0 + torch.cos(torch.pi * t))
        mask[start:cutoff_idx] = hann[:cutoff_idx - start]
    mask[cutoff_idx:] = 0.0
    return y_freq * mask.unsqueeze(0).unsqueeze(-1)


def _spectral_dropout(y_freq: torch.Tensor, p: float = 0.1, training: bool = True) -> torch.Tensor:
    """Randomly zero entire frequency bins during training.

    This prevents the model from relying on narrow-band resonances (which
    cause character repetition like "eeeee").  Each frequency bin is
    independently dropped with probability `p`.

    Unlike standard dropout which drops individual values, this drops
    entire frequency *rows* — forcing the model to distribute information
    across multiple frequencies.
    """
    if not training or p <= 0:
        return y_freq
    B, F, C = y_freq.shape
    # Per-frequency mask (same across batch and channels)
    keep = torch.rand(F, device=y_freq.device) > p
    # Always keep DC (bin 0) and first few bins
    keep[:3] = True
    mask = keep.float().unsqueeze(0).unsqueeze(-1)  # [1, F, 1]
    return y_freq * mask / (1.0 - p + 1e-8)  # Scale to preserve expected magnitude


# ======================================================================
# FixedSpectralBlock — causal FFT-conv + time-domain FFN
# ======================================================================

class FixedSpectralBlock(nn.Module):
    """Causal spectral mixing via zero-padded FFT convolution + gating + FFN."""

    def __init__(
        self,
        d_model: int,
        seq_len: int,
        kernel_len: int,
        transition_bins: int,
        dropout: float = 0.1,
        spectral_dropout: float = 0.1,
    ):
        super().__init__()
        self.kernel_len = kernel_len
        self.transition_bins = max(1, int(transition_bins))
        self.spectral_dropout = spectral_dropout
        self.ln = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

        # Learnable causal kernel
        self.kernel = nn.Parameter(torch.zeros(kernel_len))
        nn.init.normal_(self.kernel, std=0.001)
        self.gain = nn.Parameter(torch.ones(d_model))

        # Gating
        max_n_fft = _next_pow2(seq_len + kernel_len - 1)
        self.max_freq_bins = max_n_fft // 2 + 1
        self.gate_freq_logits = nn.Parameter(torch.ones(self.max_freq_bins) * 2.0)
        self.gate_ctx = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.gate_ctx.weight)
        nn.init.constant_(self.gate_ctx.bias, 2.0)

        # FFN
        hidden = d_model * 2
        self.ffn_ln = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
        )
        for m in self.ffn:
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, cutoff: int | None = None) -> torch.Tensor:
        residual = x
        x = self.ln(x)
        B, T, C = x.shape

        n_fft = _next_pow2(T + self.kernel_len - 1)
        k = torch.zeros(n_fft, device=x.device, dtype=x.dtype)
        k[: self.kernel_len] = self.kernel
        k_freq = torch.fft.rfft(k)

        x_pad = F.pad(x, (0, 0, 0, n_fft - T))
        x_freq = torch.fft.rfft(x_pad, dim=1)
        y_freq = x_freq * k_freq.unsqueeze(0).unsqueeze(-1) * self.gain.unsqueeze(0).unsqueeze(0)

        # Gating
        Fbins = y_freq.size(1)
        g_freq = torch.sigmoid(self.gate_freq_logits[:Fbins]).to(y_freq.real.dtype)
        pooled = x.mean(dim=1)
        g_ctx = torch.sigmoid(self.gate_ctx(pooled)).to(y_freq.real.dtype)
        y_freq = y_freq * g_freq.unsqueeze(0).unsqueeze(-1) * g_ctx.unsqueeze(1)

        y_freq = _apply_cutoff(y_freq, cutoff, self.transition_bins)
        y_freq = _spectral_dropout(y_freq, p=self.spectral_dropout, training=self.training)

        y = torch.fft.irfft(y_freq, n=n_fft, dim=1)[:, :T, :]
        x = residual + self.drop(y)
        x = x + self.drop(self.ffn(self.ffn_ln(x)))
        return x


# ======================================================================
# FrequencyNativeBlock — causal FFT-conv + frequency-domain FFN
# ======================================================================

class FrequencyNativeBlock(nn.Module):
    """Like FixedSpectralBlock but the FFN stays in frequency domain."""

    def __init__(
        self,
        d_model: int,
        seq_len: int,
        kernel_len: int,
        transition_bins: int,
        dropout: float = 0.1,
        spectral_dropout: float = 0.1,
    ):
        super().__init__()
        self.kernel_len = kernel_len
        self.transition_bins = max(1, int(transition_bins))
        self.spectral_dropout = spectral_dropout
        self.ln = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

        self.kernel = nn.Parameter(torch.zeros(kernel_len))
        nn.init.normal_(self.kernel, std=0.001)
        self.gain = nn.Parameter(torch.ones(d_model))

        max_n_fft = _next_pow2(seq_len + kernel_len - 1)
        self.max_freq_bins = max_n_fft // 2 + 1
        self.gate_freq_logits = nn.Parameter(torch.ones(self.max_freq_bins) * 2.0)
        self.gate_ctx = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.gate_ctx.weight)
        nn.init.constant_(self.gate_ctx.bias, 2.0)

        self.ffn = SpectralFFN(d_model, self.max_freq_bins, expansion=2, dropout=dropout)

    def forward(self, x: torch.Tensor, cutoff: int | None = None) -> torch.Tensor:
        residual = x
        x = self.ln(x)
        B, T, C = x.shape

        n_fft = _next_pow2(T + self.kernel_len - 1)
        k = torch.zeros(n_fft, device=x.device, dtype=x.dtype)
        k[: self.kernel_len] = self.kernel
        k_freq = torch.fft.rfft(k)

        x_pad = F.pad(x, (0, 0, 0, n_fft - T))
        x_freq = torch.fft.rfft(x_pad, dim=1).to(torch.complex64)

        y_freq = FrequencyConvFunc.apply(x_freq, k_freq, self.gain)

        Fbins = y_freq.size(1)
        g_freq = torch.sigmoid(self.gate_freq_logits[:Fbins]).to(y_freq.real.dtype)
        pooled = x.mean(dim=1)
        g_ctx = torch.sigmoid(self.gate_ctx(pooled)).to(y_freq.real.dtype)
        y_freq = y_freq * g_freq.unsqueeze(0).unsqueeze(-1) * g_ctx.unsqueeze(1)

        y_freq = _apply_cutoff(y_freq, cutoff, self.transition_bins)
        y_freq = _spectral_dropout(y_freq, p=self.spectral_dropout, training=self.training)

        ffn_out = self.ffn(y_freq).contiguous()
        y_freq = (y_freq + ffn_out).contiguous()

        y = torch.fft.irfft(y_freq, n=n_fft, dim=1)[:, :T, :]
        return residual + self.drop(y)


# ======================================================================
# BicameralBlock — dual-path: frequency (global) + time (local)
# ======================================================================

class BicameralBlock(nn.Module):
    """Two-hemisphere architecture.

    Right brain (frequency): Global context via FFT convolution + PhaseShift.
    Left brain (time): Local detail via depthwise causal Conv1D.
    Corpus callosum: Learnable weighted fusion + cross-hemisphere linear.
    """

    def __init__(
        self,
        d_model: int,
        seq_len: int,
        kernel_len: int,
        transition_bins: int,
        dropout: float = 0.1,
        spectral_dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.kernel_len = kernel_len
        self.transition_bins = max(1, int(transition_bins))
        self.spectral_dropout = spectral_dropout
        self.ln = nn.LayerNorm(d_model)

        # --- Right brain (frequency) ---
        max_n_fft = _next_pow2(seq_len + kernel_len - 1)
        self.max_freq_bins = max_n_fft // 2 + 1
        self.kernel_freq = nn.Parameter(torch.zeros(kernel_len))
        nn.init.normal_(self.kernel_freq, std=0.001)
        self.gain_freq = nn.Parameter(torch.ones(d_model))
        self.gate_freq_logits = nn.Parameter(torch.ones(self.max_freq_bins) * 2.0)
        self.gate_ctx_freq = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.gate_ctx_freq.weight)
        nn.init.constant_(self.gate_ctx_freq.bias, 2.0)
        self.phase_activation = PhaseShift(d_model, self.max_freq_bins)

        # --- Left brain (time) ---
        self.conv1d = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        nn.init.normal_(self.conv1d.weight, std=0.01)
        nn.init.zeros_(self.conv1d.bias)
        self.gate_time = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.gate_time.weight)
        nn.init.constant_(self.gate_time.bias, 2.0)

        # --- Fusion ---
        self.alpha_freq = nn.Parameter(torch.tensor(0.5))
        self.alpha_time = nn.Parameter(torch.tensor(0.5))
        self.cross_interact = nn.Linear(d_model * 2, d_model)
        nn.init.normal_(self.cross_interact.weight, std=0.01)
        nn.init.zeros_(self.cross_interact.bias)

        # --- Shared FFN ---
        hidden = d_model * 2
        self.ffn_ln = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
        )
        for m in self.ffn:
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.zeros_(m.bias)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, cutoff: int | None = None) -> torch.Tensor:
        residual = x
        x = self.ln(x)
        B, T, C = x.shape
        pooled = x.mean(dim=1)

        # --- Right brain ---
        n_fft = _next_pow2(T + self.kernel_len - 1)
        x_pad = F.pad(x, (0, 0, 0, n_fft - T))
        x_freq = torch.fft.rfft(x_pad, dim=1).to(torch.complex64)
        k = torch.zeros(n_fft, device=x.device, dtype=x.dtype)
        k[: self.kernel_len] = self.kernel_freq
        k_freq = torch.fft.rfft(k)
        y_freq = x_freq * k_freq.unsqueeze(0).unsqueeze(-1) * self.gain_freq.unsqueeze(0).unsqueeze(0)
        Fbins = y_freq.size(1)
        g_freq = torch.sigmoid(self.gate_freq_logits[:Fbins]).to(y_freq.real.dtype)
        g_ctx = torch.sigmoid(self.gate_ctx_freq(pooled)).to(y_freq.real.dtype)
        y_freq = y_freq * g_freq.unsqueeze(0).unsqueeze(-1) * g_ctx.unsqueeze(1)
        y_freq = self.phase_activation(y_freq)
        y_freq = _apply_cutoff(y_freq, cutoff, self.transition_bins)
        y_freq = _spectral_dropout(y_freq, p=self.spectral_dropout, training=self.training)
        y_spectral = torch.fft.irfft(y_freq, n=n_fft, dim=1)[:, :T, :]

        # --- Left brain ---
        x_conv = F.pad(x.transpose(1, 2)[:, :, :-1], (1, 0))
        y_time = self.conv1d(x_conv).transpose(1, 2)
        g_time = torch.sigmoid(self.gate_time(pooled)).unsqueeze(1)
        y_time = y_time * g_time

        # --- Fusion ---
        af = torch.sigmoid(self.alpha_freq)
        at = torch.sigmoid(self.alpha_time)
        total = af + at + 1e-8
        y_base = (af / total) * y_spectral + (at / total) * y_time
        y_cross = self.cross_interact(torch.cat([y_spectral, y_time], dim=-1))
        y = y_base + 0.1 * y_cross

        out = residual + self.drop(y)
        out = out + self.drop(self.ffn(self.ffn_ln(out)))
        return out
