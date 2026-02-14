"""tensorfftV2 — Clean spectral tensor library for PyTorch."""
from setuptools import setup, find_packages

setup(
    name="tensorfftV2",
    version="2.0.0",
    description="O(n log n) spectral mixing layers with Wirtinger calculus for PyTorch",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.21.0",
    ],
    extras_require={
        "dev": ["pytest>=7.0", "black", "mypy"],
    },
)
