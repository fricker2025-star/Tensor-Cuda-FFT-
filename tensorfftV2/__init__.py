"""
TensorFFT V2 — Clean spectral tensor library for PyTorch.

Provides:
  - SparseSpectralTensor: Frequency-domain tensor with top-K sparsification
  - SpectralMixingLayer / BicameralBlock: O(n log n) sequence mixing
  - Wirtinger calculus: Proper complex gradients for phase learning
  - Frequency-native ops: PhaseShift, SpectralFFN, SpectralLayerNorm
  - Language model: ChunkLM, SpectralEMA, DualHead, training loop
"""

__version__ = "2.0.0"
