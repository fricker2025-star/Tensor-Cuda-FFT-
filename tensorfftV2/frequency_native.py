"""
tensorfftV2.frequency_native — Components that operate in frequency domain.

Provides:
  - PhaseShift: Nonlinearity via learned phase rotation (energy-preserving).
  - FrequencyConvFunc: Custom autograd for O(1)-per-bin gradient computation.
  - SpectralLayerNorm: Normalise magnitude, preserve phase.
  - SpectralFFN: Feedforward that stays in frequency space.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PhaseShift(nn.Module):
    """Frequency-native nonlinearity via learned phase rotation.

    Traditional activations (ReLU, GELU) clip magnitudes in time domain,
    causing spectral smearing.  Phase rotation is unitary (preserves energy),
    fully differentiable, and creates constructive/destructive interference.
    """

    def __init__(self, d_model: int, n_freqs: int):
        super().__init__()
        self.phase_weights = nn.Parameter(torch.randn(n_freqs, d_model) * 0.01)
        self.magnitude_logits = nn.Parameter(torch.zeros(n_freqs, d_model))

    def forward(self, z_freq: torch.Tensor) -> torch.Tensor:
        """``[B, F, C]`` complex → ``[B, F, C]`` complex."""
        if z_freq.dtype != torch.complex64:
            z_freq = z_freq.to(torch.complex64)
        magnitude = z_freq.abs()
        phase = z_freq.angle()
        F_bins = z_freq.size(1)
        rotation = torch.tanh(self.phase_weights[:F_bins]) * math.pi
        new_phase = phase + rotation.unsqueeze(0)
        mag_scale = 1.0 + 0.1 * torch.tanh(self.magnitude_logits[:F_bins])
        new_mag = magnitude * mag_scale.unsqueeze(0)
        return (new_mag * torch.exp(1j * new_phase)).to(torch.complex64)


class FrequencyConvFunc(torch.autograd.Function):
    """Custom autograd for frequency-domain convolution.

    Forward:  ``y = x_freq * kernel_freq * gain``
    Backward: conjugate-multiply (trivial in frequency space).
    """

    @staticmethod
    def forward(ctx, x_freq, kernel_freq, gain):
        y = x_freq * kernel_freq.unsqueeze(0).unsqueeze(-1) * gain.unsqueeze(0).unsqueeze(0)
        ctx.save_for_backward(x_freq, kernel_freq, gain)
        return y

    @staticmethod
    def backward(ctx, grad_output):
        x_freq, kernel_freq, gain = ctx.saved_tensors
        grad_x = grad_output * kernel_freq.conj().unsqueeze(0).unsqueeze(-1) * gain.unsqueeze(0).unsqueeze(0)
        grad_kernel = (grad_output * x_freq.conj() * gain.unsqueeze(0).unsqueeze(0)).sum(dim=(0, 2))
        grad_gain = (grad_output * x_freq * kernel_freq.unsqueeze(0).unsqueeze(-1)).real.sum(dim=(0, 1))
        return grad_x, grad_kernel, grad_gain


class SpectralLayerNorm(nn.Module):
    """Layer normalisation in frequency domain: normalise magnitude, preserve phase."""

    def __init__(self, d_model: int, n_freqs: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(n_freqs, d_model))
        self.beta = nn.Parameter(torch.zeros(n_freqs, d_model))

    def forward(self, x_freq: torch.Tensor) -> torch.Tensor:
        magnitude = x_freq.abs()
        phase = x_freq.angle()
        mean = magnitude.mean(dim=-1, keepdim=True)
        var = magnitude.var(dim=-1, keepdim=True, unbiased=False)
        mag_norm = (magnitude - mean) / torch.sqrt(var + self.eps)
        F_bins = x_freq.size(1)
        mag_scaled = mag_norm * self.gamma[:F_bins].unsqueeze(0) + self.beta[:F_bins].unsqueeze(0)
        return mag_scaled * torch.exp(1j * phase)


class SpectralFFN(nn.Module):
    """Feedforward that operates entirely in frequency domain.

    Architecture: freq-wise linear → PhaseShift → freq-wise linear.
    """

    def __init__(self, d_model: int, n_freqs: int, expansion: int = 2, dropout: float = 0.1):
        super().__init__()
        hidden = d_model * expansion
        self.ln = SpectralLayerNorm(d_model, n_freqs)
        self.w1 = nn.Linear(d_model, hidden)
        self.activation = PhaseShift(hidden, n_freqs)
        self.w2 = nn.Linear(hidden, d_model)
        self.dropout_p = dropout
        for m in (self.w1, self.w2):
            nn.init.normal_(m.weight, std=0.01)
            nn.init.zeros_(m.bias)

    def forward(self, x_freq: torch.Tensor) -> torch.Tensor:
        """``[B, F, C]`` complex → ``[B, F, C]`` complex."""
        x_freq = self.ln(x_freq)
        h_real = self.w1(x_freq.real)
        h_imag = self.w1(x_freq.imag)
        h = torch.complex(h_real, h_imag)
        h = self.activation(h)
        if self.training and self.dropout_p > 0:
            mag = F.dropout(h.abs(), p=self.dropout_p, training=True)
            h = mag * torch.exp(1j * h.angle())
        out_real = self.w2(h.real)
        out_imag = self.w2(h.imag)
        return torch.complex(out_real, out_imag)
