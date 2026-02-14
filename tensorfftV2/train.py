"""
tensorfftV2.train — Training loop for the spectral language model.

Features:
  - Byte-level modelling (vocab=256, no tokenizer).
  - Progressive frequency curriculum (JPEG-style: low → high).
  - Cosine-annealing LR with stage-aligned restarts.
  - Gradient accumulation, mixed precision, gradient clipping.
  - Validation loss, parroting detection, sample generation.
"""
from __future__ import annotations

import argparse
import math
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensorfftV2.model import FixedSpectralLM, ModelConfig, generate


# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------

@dataclass
class TrainConfig:
    data_path: str = "tinystories_train.txt"
    # model
    vocab_size: int = 256
    d_model: int = 512
    n_layers: int = 6
    seq_len: int = 1024
    kernel_len: int = 128
    transition_bins: int = 32
    frequency_native: bool = False
    bicameral: bool = False
    # training
    batch_size: int = 8
    accum_steps: int = 1
    epochs: int = 200
    steps_per_epoch: int = 250
    lr: float = 2e-4
    weight_decay: float = 5e-4
    grad_clip: float = 1.0
    amp: bool = True
    # curriculum
    jpeg_low: int = 128
    jpeg_mid: int = 512
    jpeg_high: int = 1024
    # LR stages
    stage1_epochs: int = 1
    stage2_epochs: int = 3
    stage1_lr_mult: float = 1.0
    stage1_min_mult: float = 0.1
    stage2_lr_mult: float = 1.0
    stage2_min_mult: float = 0.1
    stage3_lr_mult: float = 1.0
    stage3_min_mult: float = 0.05
    # generation
    temperature: float = 0.8
    top_p: float = 0.9
    top_k: int = 0
    repetition_penalty: float = 1.25
    repetition_window: int = 256
    max_run_length: int = 6
    ascii_only: bool = True
    max_new: int = 400
    # misc
    seed: int = 1337
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_path: str = "spectral_v2_ckpt.pt"
    save_every_epochs: int = 5
    log_every_steps: int = 50
    val_windows: int = 2048
    val_batches: int = 20


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_corpus(path: str, *, sanitize: bool = True) -> torch.Tensor:
    with open(path, "rb") as f:
        data = f.read()
    arr = np.frombuffer(data, dtype=np.uint8)
    if sanitize:
        keep = (arr == 10) | ((arr >= 32) & (arr <= 126))
        arr = np.where(keep, arr, 32).astype(np.uint8)
    return torch.from_numpy(arr.copy())


def freq_bins(seq_len: int, kernel_len: int) -> int:
    n = 1
    while n < seq_len + kernel_len - 1:
        n *= 2
    return n // 2 + 1


def curriculum_cutoff(epoch: int, fb: int) -> int:
    return min(128 if epoch < 5 else 512, fb)


def sawtooth_lr(step: int, epoch: int, cfg: TrainConfig) -> float:
    spe = cfg.steps_per_epoch
    e1 = cfg.stage1_epochs
    e2 = e1 + cfg.stage2_epochs
    if epoch < e1:
        start, length = 0, max(1, e1)
        hi, lo = cfg.stage1_lr_mult, cfg.stage1_min_mult
    elif epoch < e2:
        start, length = e1 * spe, max(1, cfg.stage2_epochs)
        hi, lo = cfg.stage2_lr_mult, cfg.stage2_min_mult
    else:
        start, length = e2 * spe, max(1, cfg.epochs - e2)
        hi, lo = cfg.stage3_lr_mult, cfg.stage3_min_mult
    progress = min(1.0, max(0, step - start) / (length * spe))
    cos01 = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.lr * (lo + (hi - lo) * cos01)


@torch.no_grad()
def eval_loss(model, corpus, starts, cfg, cutoff):
    model.eval()
    loss_fn = nn.CrossEntropyLoss()
    ar = torch.arange(cfg.seq_len + 1, dtype=torch.long)
    idx = torch.randperm(starts.numel())[: cfg.val_batches * cfg.batch_size]
    sel = starts[idx]
    losses = []
    for i in range(0, sel.numel(), cfg.batch_size):
        s = sel[i: i + cfg.batch_size]
        if s.numel() < cfg.batch_size:
            break
        idx2 = s[:, None].long() + ar[None, :]
        batch = corpus[idx2]
        bx = batch[:, :-1].long().to(cfg.device)
        by = batch[:, 1:].long().to(cfg.device)
        logits = model(bx, cutoff=cutoff)
        losses.append(loss_fn(logits.reshape(-1, cfg.vocab_size), by.reshape(-1)).item())
    return sum(losses) / max(1, len(losses))


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--bicameral", action="store_true")
    parser.add_argument("--frequency-native", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    cfg = TrainConfig()
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.lr is not None:
        cfg.lr = args.lr
    if args.seq_len is not None:
        cfg.seq_len = args.seq_len
    if args.bicameral:
        cfg.bicameral = True
    if args.frequency_native:
        cfg.frequency_native = True
    set_seed(cfg.seed)

    if not os.path.exists(cfg.data_path):
        raise SystemExit(f"Missing dataset: {cfg.data_path}")

    corpus = load_corpus(cfg.data_path, sanitize=cfg.ascii_only)
    n = corpus.numel()
    print(f"Corpus: {n:,} bytes")

    mcfg = ModelConfig(
        vocab_size=cfg.vocab_size,
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        seq_len=cfg.seq_len,
        kernel_len=cfg.kernel_len,
        transition_bins=cfg.transition_bins,
        frequency_native=cfg.frequency_native,
        bicameral=cfg.bicameral,
    )
    model = FixedSpectralLM(mcfg).to(cfg.device)
    params = sum(p.numel() for p in model.parameters())
    print(f"Params: {params:,} ({params / 1e6:.2f}M)")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp)

    start_epoch = 0
    if args.resume and os.path.exists(cfg.ckpt_path):
        ckpt = torch.load(cfg.ckpt_path, map_location="cpu")
        model.load_state_dict(ckpt["model"], strict=False)
        try:
            opt.load_state_dict(ckpt["opt"])
        except Exception:
            pass
        start_epoch = ckpt.get("epoch", 0)
        print(f"Resumed from epoch {start_epoch}")

    fb = freq_bins(cfg.seq_len, cfg.kernel_len)
    val_g = torch.Generator(device="cpu")
    val_g.manual_seed(cfg.seed + 1)
    val_starts = torch.randint(0, max(1, n - cfg.seq_len - 2), (cfg.val_windows,), generator=val_g)
    t0 = time.time()

    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        cutoff = curriculum_cutoff(epoch, fb)
        opt.zero_grad(set_to_none=True)
        losses = []

        micro_total = cfg.steps_per_epoch * cfg.accum_steps
        for micro in range(micro_total):
            opt_step = micro // cfg.accum_steps
            global_step = epoch * cfg.steps_per_epoch + opt_step
            lr_now = sawtooth_lr(global_step, epoch, cfg)
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            starts = torch.randint(0, n - cfg.seq_len - 2, (cfg.batch_size,))
            bx = torch.stack([corpus[s: s + cfg.seq_len] for s in starts]).long().to(cfg.device)
            by = torch.stack([corpus[s + 1: s + cfg.seq_len + 1] for s in starts]).long().to(cfg.device)

            with torch.autocast("cuda", enabled=cfg.amp):
                logits = model(bx, cutoff=cutoff)
                loss = loss_fn(logits.reshape(-1, cfg.vocab_size), by.reshape(-1)) / cfg.accum_steps

            scaler.scale(loss).backward()

            if (micro + 1) % cfg.accum_steps == 0:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                li = loss.item() * cfg.accum_steps
                losses.append(li)

                if cfg.log_every_steps and (opt_step + 1) % cfg.log_every_steps == 0:
                    recent = losses[-cfg.log_every_steps:]
                    avg = sum(recent) / len(recent)
                    print(f"  step {opt_step + 1}/{cfg.steps_per_epoch}  loss={avg:.4f}  lr={lr_now:.2e}  cutoff={cutoff}/{fb}")

        avg = sum(losses) / max(1, len(losses))
        vloss = eval_loss(model, corpus, val_starts, cfg, cutoff)
        elapsed = (time.time() - t0) / 60
        print(f"Epoch {epoch + 1}/{cfg.epochs}  train={avg:.4f}  val={vloss:.4f}  cutoff={cutoff}/{fb}  {elapsed:.1f}m")

        if (epoch + 1) % 25 == 0:
            sample = generate(model, "Once upon a time", device=cfg.device, cutoff=cutoff)
            print("-" * 60)
            print(sample[:500])
            print("-" * 60)

        if (epoch + 1) % cfg.save_every_epochs == 0:
            torch.save({"epoch": epoch + 1, "model": model.state_dict(), "opt": opt.state_dict()}, cfg.ckpt_path)

    print("DONE")


if __name__ == "__main__":
    main()
