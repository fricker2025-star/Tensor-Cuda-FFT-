"""
tensorfftV2.tensor — Sparse Spectral Tensor (SST)

Stores tensors in frequency domain, keeping only the top-K modes.
All arithmetic operates on sparse coefficients directly where possible.
Falls back to PyTorch FFT (no fake CUDA backend references).
"""
from __future__ import annotations

import gc
from typing import Optional, Tuple, Union

import torch
import torch.fft as fft


class SparseSpectralTensor:
    """Frequency-domain tensor that stores only the top-K Fourier modes.

    Parameters
    ----------
    data : torch.Tensor, optional
        Spatial tensor to convert (FFT + top-K sparsification).
    freq_coeffs, indices, shape : optional
        Pre-computed sparse representation.
    sparsity : float
        Fraction of frequency modes to keep (0 < sparsity <= 1).
    device : str
        ``'cuda'`` or ``'cpu'``.
    dtype : torch.dtype
        Spatial dtype (coefficients are always complex64).
    """

    def __init__(
        self,
        data: Optional[torch.Tensor] = None,
        freq_coeffs: Optional[torch.Tensor] = None,
        indices: Optional[torch.Tensor] = None,
        shape: Optional[Tuple[int, ...]] = None,
        sparsity: float = 0.05,
        device: str = "cuda",
        dtype: torch.dtype = torch.float32,
    ):
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        self.device = device
        self.dtype = dtype
        self.sparsity = sparsity

        if data is not None:
            self._from_spatial(data)
        elif freq_coeffs is not None and indices is not None and shape is not None:
            self.freq_coeffs = freq_coeffs.to(device=device, dtype=torch.complex64)
            self.indices = indices.to(device=device, dtype=torch.long)
            self.shape = tuple(shape)
        else:
            raise ValueError("Provide either `data` or (`freq_coeffs`, `indices`, `shape`).")

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    def _from_spatial(self, data: torch.Tensor) -> None:
        if not isinstance(data, torch.Tensor):
            data = torch.tensor(data)
        self.shape = tuple(data.shape)
        data = data.to(device=self.device, dtype=self.dtype)
        freq = fft.fftn(data.to(torch.complex64))
        self._sparsify(freq)
        del data, freq
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()

    def _sparsify(self, freq: torch.Tensor) -> None:
        magnitude = torch.abs(freq)
        k = max(1, int(magnitude.numel() * self.sparsity))
        _, flat_idx = torch.topk(magnitude.flatten(), k)
        self.freq_coeffs = freq.flatten()[flat_idx]
        self.indices = flat_idx  # 1-D flat indices

    # ------------------------------------------------------------------
    # Reconstruction
    # ------------------------------------------------------------------

    def to_spatial(self) -> torch.Tensor:
        """Reconstruct the dense spatial tensor via IFFT."""
        freq = torch.zeros(self.shape, dtype=torch.complex64, device=self.device)
        freq.flatten()[self.indices] = self.freq_coeffs
        return fft.ifftn(freq).real.to(dtype=self.dtype)

    # ------------------------------------------------------------------
    # True sparse arithmetic (no unnecessary materialisation)
    # ------------------------------------------------------------------

    def __add__(self, other: SparseSpectralTensor) -> SparseSpectralTensor:
        if self.shape != other.shape:
            raise ValueError(f"Shape mismatch: {self.shape} vs {other.shape}")
        # Merge index sets and sum overlapping coefficients
        all_idx = torch.cat([self.indices, other.indices])
        all_val = torch.cat([self.freq_coeffs, other.freq_coeffs])
        # Scatter-add into a flat buffer, then re-sparsify
        buf = torch.zeros(
            int(torch.tensor(self.shape).prod().item()),
            dtype=torch.complex64,
            device=self.device,
        )
        buf.scatter_add_(0, all_idx, all_val)
        # Re-sparsify to target budget
        k = max(1, int(buf.numel() * self.sparsity))
        _, top_idx = torch.topk(buf.abs(), k)
        return SparseSpectralTensor(
            freq_coeffs=buf[top_idx],
            indices=top_idx,
            shape=self.shape,
            sparsity=self.sparsity,
            device=self.device,
            dtype=self.dtype,
        )

    def __mul__(self, other: Union[SparseSpectralTensor, float, int]) -> SparseSpectralTensor:
        if isinstance(other, (int, float)):
            return SparseSpectralTensor(
                freq_coeffs=self.freq_coeffs * other,
                indices=self.indices.clone(),
                shape=self.shape,
                sparsity=self.sparsity,
                device=self.device,
                dtype=self.dtype,
            )
        if not isinstance(other, SparseSpectralTensor):
            return NotImplemented
        if self.shape != other.shape:
            raise ValueError(f"Shape mismatch: {self.shape} vs {other.shape}")
        # Hadamard product: only indices present in *both* tensors survive
        # Build lookup for other's indices → coefficients
        numel = int(torch.tensor(self.shape).prod().item())
        other_dense = torch.zeros(numel, dtype=torch.complex64, device=self.device)
        other_dense[other.indices] = other.freq_coeffs
        product = self.freq_coeffs * other_dense[self.indices]
        # Keep only non-zero results
        mask = product.abs() > 0
        return SparseSpectralTensor(
            freq_coeffs=product[mask],
            indices=self.indices[mask],
            shape=self.shape,
            sparsity=self.sparsity,
            device=self.device,
            dtype=self.dtype,
        )

    def __rmul__(self, other: Union[float, int]) -> SparseSpectralTensor:
        return self.__mul__(other)

    def matmul(self, other: SparseSpectralTensor) -> SparseSpectralTensor:
        """Matrix multiply (materialises — honest about it)."""
        a = self.to_spatial()
        b = other.to_spatial()
        return SparseSpectralTensor(
            data=torch.matmul(a, b),
            sparsity=self.sparsity,
            device=self.device,
            dtype=self.dtype,
        )

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def compress_ratio(self) -> float:
        total = 1
        for s in self.shape:
            total *= s
        n = len(self.freq_coeffs)
        return total / n if n > 0 else 0.0

    def memory_mb(self) -> float:
        cb = self.freq_coeffs.element_size() * self.freq_coeffs.numel()
        ib = self.indices.element_size() * self.indices.numel()
        return (cb + ib) / (1024 ** 2)

    def __repr__(self) -> str:
        return (
            f"SparseSpectralTensor(shape={self.shape}, sparsity={self.sparsity:.3f}, "
            f"n_coeffs={len(self.freq_coeffs)}, compression={self.compress_ratio():.1f}x, "
            f"memory={self.memory_mb():.2f}MB)"
        )


# ------------------------------------------------------------------
# Convenience constructors
# ------------------------------------------------------------------

def sst(data: torch.Tensor, sparsity: float = 0.05, device: str = "cuda") -> SparseSpectralTensor:
    return SparseSpectralTensor(data=data, sparsity=sparsity, device=device)


def zeros_sst(shape: Tuple[int, ...], sparsity: float = 0.05, device: str = "cuda") -> SparseSpectralTensor:
    return sst(torch.zeros(shape), sparsity=sparsity, device=device)


def randn_sst(shape: Tuple[int, ...], sparsity: float = 0.05, device: str = "cuda") -> SparseSpectralTensor:
    return sst(torch.randn(shape), sparsity=sparsity, device=device)
