"""
tensorfftV2.wirtinger — Wirtinger calculus for complex-valued gradients.

Standard PyTorch autograd treats real and imaginary parts independently,
which violates the Cauchy-Riemann equations and prevents learning phase
relationships.  Wirtinger derivatives treat z and z̄ as independent:

    ∂L/∂z  = ½(∂L/∂x − i·∂L/∂y)
    ∂L/∂z̄ = ½(∂L/∂x + i·∂L/∂y)

For element-wise complex multiply f(z, w) = z·w:
    ∂L/∂z = grad_output · conj(w)
    ∂L/∂w = grad_output · conj(z)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.autograd import Function


class WirtingerGradient(Function):
    """Custom autograd for element-wise complex multiply with Wirtinger derivatives."""

    @staticmethod
    def forward(ctx, x_freq: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x_freq, weight)
        return x_freq * weight

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_freq, weight = ctx.saved_tensors
        grad_x = grad_output * torch.conj(weight)
        grad_w = (grad_output * torch.conj(x_freq)).sum(dim=0, keepdim=True)
        return grad_x, grad_w


class ComplexParameter(nn.Module):
    """Learnable complex parameter stored as separate real/imag ``nn.Parameter``s.

    Supports Xavier, Kaiming, uniform-on-unit-circle, and identity (ones) init.
    """

    def __init__(self, shape: tuple, init_mode: str = "xavier"):
        super().__init__()
        if init_mode == "xavier":
            fan = shape[0] + (shape[1] if len(shape) > 1 else shape[0])
            bound = np.sqrt(3.0 / fan)
            self.real = nn.Parameter(torch.empty(shape).uniform_(-bound, bound))
            self.imag = nn.Parameter(torch.empty(shape).uniform_(-bound, bound))
        elif init_mode == "kaiming":
            std = np.sqrt(2.0 / shape[0])
            self.real = nn.Parameter(torch.randn(shape) * std)
            self.imag = nn.Parameter(torch.randn(shape) * std)
        elif init_mode == "uniform":
            self.real = nn.Parameter(torch.empty(shape).uniform_(-1, 1))
            self.imag = nn.Parameter(torch.empty(shape).uniform_(-1, 1))
            with torch.no_grad():
                mag = torch.sqrt(self.real ** 2 + self.imag ** 2).clamp(min=1e-8)
                self.real /= mag
                self.imag /= mag
        elif init_mode == "ones":
            self.real = nn.Parameter(torch.ones(shape))
            self.imag = nn.Parameter(torch.zeros(shape))
        else:
            raise ValueError(f"Unknown init_mode: {init_mode}")

    def forward(self) -> torch.Tensor:
        return torch.complex(self.real, self.imag)

    def magnitude(self) -> torch.Tensor:
        return torch.sqrt(self.real ** 2 + self.imag ** 2)

    def phase(self) -> torch.Tensor:
        return torch.atan2(self.imag, self.real)


class WirtingerSpectralFilter(nn.Module):
    """Learnable frequency filter with proper Wirtinger gradients.

    Applies per-channel, per-frequency complex weights to the low-frequency
    portion of the input spectrum.
    """

    def __init__(self, num_channels: int, num_frequencies: int):
        super().__init__()
        self.num_channels = num_channels
        self.num_frequencies = num_frequencies
        self.weight = ComplexParameter(
            shape=(num_channels, num_frequencies), init_mode="ones"
        )

    def forward(self, x_freq: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x_freq: ``(B, T, D)`` complex tensor in frequency domain.
        Returns:
            Filtered ``(B, T, D)`` complex tensor.
        """
        B, T, D = x_freq.shape
        assert D == self.num_channels
        k = min(self.num_frequencies, T // 2)
        w = self.weight()[:, :k].T.unsqueeze(0)  # (1, k, D)
        filtered = WirtingerGradient.apply(x_freq[:, :k, :], w)
        out = torch.zeros_like(x_freq)
        out[:, :k, :] = filtered
        return out
