"""
tensorfftV2.ckpt — Checkpoint save / load with SHA-256 integrity verification.
"""
from __future__ import annotations

import hashlib
import os
from typing import Any

import torch


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_checkpoint(obj: Any, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(obj, path)
    with open(path + ".sha256", "w") as f:
        f.write(_sha256(path) + "\n")


def verify_checkpoint(path: str) -> bool:
    sha_path = path + ".sha256"
    if not os.path.exists(sha_path):
        return False
    expected = open(sha_path).read().strip().splitlines()[0]
    actual = _sha256(path)
    if expected != actual:
        raise RuntimeError(f"Checkpoint integrity failed for {path}")
    return True


def load_checkpoint(path: str, *, map_location: str = "cpu") -> Any:
    verify_checkpoint(path)
    return torch.load(path, map_location=map_location)
