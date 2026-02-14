"""
tensorfftV2.freq_embed — Frequency-Domain Embeddings.

Instead of standard nn.Embedding (lookup table → real vectors), each token
gets a **learnable complex spectral signature**.  Position is encoded via
phase rotation (like RoPE but natively complex).

Architecture:
  1. Token → complex spectral vector  [vocab_size, n_freqs] complex
  2. Position → phase rotation         e^(i · pos · θ_k)
  3. Combine → per-position complex spectrum
  4. IFFT → real-valued time-domain embedding  [B, T, d_model]

Why this is different from the old ByteSpectralEncoder:
  - Old: FFT of the byte *values* (treats text as a 1-D signal — wrong axis).
  - New: Each token has its OWN learnable frequency signature.  Position is
    encoded in the *phase*, not the magnitude.  The IFFT at the end produces
    a d_model-dimensional real vector that the rest of the model consumes.

Benefits:
  - Tokens with similar meaning can share low-frequency structure.
  - Position is encoded continuously via phase (no discrete position table).
  - The embedding itself is a spectral operation — natural fit for spectral blocks.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class FrequencyEmbedding(nn.Module):
    """Learnable frequency-domain token + position embedding.

    Each token ID maps to a complex spectral vector of shape ``(n_freqs,)``.
    Position is encoded by rotating the phase: ``z_pos = z_tok * e^(i·pos·θ)``.
    The result is IFFT'd to produce a real ``d_model``-dim vector per position.

    Parameters
    ----------
    vocab_size : int
        Number of tokens (256 for byte-level).
    d_model : int
        Output embedding dimension (must be even).
    n_freqs : int, optional
        Number of frequency components to learn per token.
        Defaults to ``d_model // 2`` (Nyquist for real output of length d_model).
    max_seq_len : int
        Maximum sequence length for position phase cache.
    base : float
        Base for the geometric frequency spacing (like RoPE).
    """

    def __init__(
        self,
        vocab_size: int = 256,
        d_model: int = 512,
        n_freqs: int | None = None,
        max_seq_len: int = 4096,
        base: float = 10000.0,
    ):
        super().__init__()
        assert d_model % 2 == 0, "d_model must be even for IRFFT output"
        self.vocab_size = vocab_size
        self.d_model = d_model
        # n_freqs = d_model // 2 + 1 gives exactly d_model real outputs via irfft
        self.n_freqs = n_freqs or (d_model // 2 + 1)

        # --- Token spectral signatures (learnable) ---
        # Magnitude: initialised with Xavier-like scale, decaying for higher freqs
        # Phase: initialised uniformly random in [-π, π]
        mag_init = torch.randn(vocab_size, self.n_freqs) * math.sqrt(2.0 / d_model)
        # Apply frequency decay prior: low freqs get more energy
        freq_decay = torch.exp(-torch.arange(self.n_freqs).float() / (self.n_freqs / 4))
        mag_init = mag_init * freq_decay.unsqueeze(0)

        phase_init = torch.empty(vocab_size, self.n_freqs).uniform_(-math.pi, math.pi)

        self.mag = nn.Parameter(mag_init)       # [V, F]
        self.phase = nn.Parameter(phase_init)   # [V, F]

        # --- Position phase rotation (fixed geometric frequencies, like RoPE) ---
        inv_freq = 1.0 / (base ** (torch.arange(0, self.n_freqs).float() / self.n_freqs))
        self.register_buffer("inv_freq", inv_freq)  # [F]

        # Pre-compute position rotations for max_seq_len
        pos = torch.arange(max_seq_len).float()
        angles = torch.outer(pos, inv_freq)  # [max_seq_len, F]
        self.register_buffer("pos_rotation", torch.polar(torch.ones_like(angles), angles))  # complex

        # --- Learnable per-frequency gain (post-position) ---
        self.freq_gain = nn.Parameter(torch.ones(self.n_freqs))

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            token_ids: ``[B, T]`` long tensor of token IDs.

        Returns:
            embeddings: ``[B, T, d_model]`` real tensor.
        """
        B, T = token_ids.shape

        # 1. Look up spectral signatures → complex vectors
        mag = self.mag[token_ids]       # [B, T, F]
        phase = self.phase[token_ids]   # [B, T, F]
        # Clamp magnitudes to prevent spectral blow-up during training
        clamped_mag = mag.abs().clamp(max=4.0)
        z_tok = torch.polar(clamped_mag, phase)  # [B, T, F] complex

        # 2. Apply position-dependent phase rotation
        pos_rot = self.pos_rotation[:T]  # [T, F] complex
        z_pos = z_tok * pos_rot.unsqueeze(0)  # [B, T, F] complex

        # 3. Apply learnable frequency gain
        z_pos = z_pos * self.freq_gain.unsqueeze(0).unsqueeze(0)

        # 4. IRFFT to get real d_model-dimensional embedding
        # irfft with n=d_model expects input of shape [..., d_model//2+1]
        embeddings = torch.fft.irfft(z_pos, n=self.d_model, dim=-1)  # [B, T, d_model]

        return embeddings

    def spectral_similarity(self, id_a: int, id_b: int) -> float:
        """Compute spectral similarity between two tokens (for debugging)."""
        with torch.no_grad():
            za = torch.polar(self.mag[id_a].abs(), self.phase[id_a])
            zb = torch.polar(self.mag[id_b].abs(), self.phase[id_b])
            # Complex inner product magnitude
            sim = torch.abs(torch.sum(za * torch.conj(zb))).item()
            norm_a = torch.sqrt(torch.sum(za.abs() ** 2)).item()
            norm_b = torch.sqrt(torch.sum(zb.abs() ** 2)).item()
            return sim / (norm_a * norm_b + 1e-8)
