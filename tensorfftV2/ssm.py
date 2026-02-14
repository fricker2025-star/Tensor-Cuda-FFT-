"""
tensorfftV2.ssm — Spectral State-Space Model (EMA in frequency domain).

Implements a stable complex-valued recurrence:
    H_t = a ⊙ H_{t-1} + (1 − ρ) ⊙ F_t
where a = ρ · exp(i θ), ρ ∈ (0,1).

Modes:
  - "aligned": Phase-aligned averaging (prevents destructive interference).
  - "polar": Magnitude EMA with phase from current chunk.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class EMAConfig:
    n_freqs: int
    rho_init: float = 0.95
    theta_init: float = 0.0
    mode: str = "aligned"  # "aligned" | "polar"


class SpectralEMA(nn.Module):
    def __init__(self, cfg: EMAConfig):
        super().__init__()
        self.n_freqs = int(cfg.n_freqs)
        self.mode = str(cfg.mode)
        rho_init = float(max(1e-4, min(cfg.rho_init, 1 - 1e-4)))
        rho_logit = math.log(rho_init / (1 - rho_init))
        self.rho_logit = nn.Parameter(torch.full((self.n_freqs,), rho_logit))
        self.theta_raw = nn.Parameter(torch.full((self.n_freqs,), float(cfg.theta_init)))

    def _decay(self, device=None, dtype=None):
        rho = torch.sigmoid(self.rho_logit)
        theta = math.pi * torch.tanh(self.theta_raw)
        if device is not None:
            rho, theta = rho.to(device), theta.to(device)
        if dtype is not None:
            rho, theta = rho.to(dtype), theta.to(dtype)
        a = rho * torch.exp(1j * theta)
        return a, rho, 1.0 - rho

    @torch.no_grad()
    def init_state(self, batch: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch, self.n_freqs, device=device, dtype=torch.complex64)

    def update(self, state: torch.Tensor, fft_chunk: torch.Tensor) -> torch.Tensor:
        """Single-step update.  ``state, fft_chunk: [B, F] complex``."""
        a, rho, one_m_rho = self._decay(device=fft_chunk.device, dtype=torch.float32)
        a = a.to(torch.complex64)
        one_m_rho = one_m_rho.to(torch.float32)

        if self.mode == "polar":
            m_prev = state.abs().to(torch.float32)
            m_cur = fft_chunk.abs().to(torch.float32)
            m_new = rho.unsqueeze(0) * m_prev + one_m_rho.unsqueeze(0) * m_cur
            phi = fft_chunk.angle().to(torch.float32)
            return m_new.to(torch.complex64) * torch.exp(1j * phi).to(torch.complex64)

        # aligned mode
        prev_ang = state.angle().to(torch.float32)
        cur_ang = fft_chunk.angle().to(torch.float32)
        rot = torch.exp(1j * (cur_ang - prev_ang)).to(torch.complex64)
        state_aligned = state * rot
        return a.unsqueeze(0) * state_aligned + one_m_rho.unsqueeze(0).to(torch.complex64) * fft_chunk

    def scan(self, fft_chunks: torch.Tensor, init: torch.Tensor | None = None) -> torch.Tensor:
        """EMA scan.  ``fft_chunks: [B, S, F] complex`` → ``[B, F] complex``."""
        B, S, F = fft_chunks.shape
        assert F == self.n_freqs
        state = init if init is not None else torch.zeros(B, F, device=fft_chunks.device, dtype=torch.complex64)
        for t in range(S):
            state = self.update(state, fft_chunks[:, t, :])
        return state
