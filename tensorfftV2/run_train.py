"""
tensorfftV2.run_train — Self-contained training demo.

Generates a small synthetic dataset (repeated nursery-rhyme text) and trains
the spectral LM with frequency embeddings enabled.  Runs on CPU if no GPU.

Usage:
    python -m tensorfftV2.run_train
    python -m tensorfftV2.run_train --freq-embed        # use frequency embeddings
    python -m tensorfftV2.run_train --bicameral          # use bicameral blocks
    python -m tensorfftV2.run_train --freq-embed --bicameral  # both
"""
from __future__ import annotations

import argparse
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from tensorfftV2.model import FixedSpectralLM, ModelConfig, generate


# ------------------------------------------------------------------
# Synthetic dataset (no external files needed)
# ------------------------------------------------------------------

CORPUS_TEXT = """Once upon a time there was a little cat named Whiskers.
Whiskers loved to play in the garden every morning.
The sun was warm and the flowers were bright and colorful.
One day Whiskers found a tiny mouse hiding under a leaf.
Hello little mouse said Whiskers. Do you want to play?
The mouse was scared at first but then smiled.
They played together all day long in the sunshine.
When evening came they sat under the big oak tree.
The stars came out one by one twinkling in the dark sky.
Whiskers yawned and curled up next to the little mouse.
Good night little friend whispered Whiskers softly.
The moon shone bright above the sleeping garden.
Tomorrow we will have another adventure said the mouse.
And they both fell asleep dreaming of wonderful things.
The next morning Whiskers woke up early feeling happy.
The birds were singing and the dew was fresh on the grass.
Come on said Whiskers lets go explore the forest today.
The mouse jumped up excited for a new adventure.
They walked through tall trees and over mossy rocks.
A butterfly landed on the nose of the little mouse.
Look said Whiskers that butterfly likes you very much.
The mouse giggled and the butterfly flew away dancing.
Deep in the forest they found a sparkling stream.
The water was cool and clear flowing over smooth stones.
Whiskers dipped a paw in and splashed the mouse playfully.
Hey laughed the mouse splashing back with tiny paws.
They spent the whole afternoon by the stream having fun.
A friendly frog hopped over and joined their game.
Ribbit said the frog. Can I play too please?
Of course said Whiskers. Everyone is welcome here.
The three friends played until the sun began to set.
Orange and pink colors painted the sky above them.
Time to go home said the mouse feeling tired but happy.
They walked back through the forest together as friends.
Whiskers carried the sleepy mouse on his soft warm back.
When they reached the garden the stars were already out.
What a wonderful day sighed Whiskers contentedly.
The best day ever agreed the little mouse with a smile.
And so every day Whiskers and the mouse had new adventures.
They explored meadows and hills and streams and gardens.
Each day brought something new and exciting to discover.
And they lived happily together as the very best of friends.
""" * 20  # Repeat to get ~20K bytes


def make_corpus(text: str, device: str) -> torch.Tensor:
    """Convert text to byte tensor."""
    raw = text.encode("utf-8", errors="ignore")
    arr = torch.tensor(list(raw), dtype=torch.uint8)
    # Sanitize: keep newline + printable ASCII
    keep = (arr == 10) | ((arr >= 32) & (arr <= 126))
    arr = torch.where(keep, arr, torch.tensor(32, dtype=torch.uint8))
    return arr


# ------------------------------------------------------------------
# Training
# ------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="TensorFFT V2 Training Demo")
    parser.add_argument("--freq-embed", action="store_true", help="Use frequency embeddings")
    parser.add_argument("--bicameral", action="store_true", help="Use bicameral blocks")
    parser.add_argument("--frequency-native", action="store_true", help="Use frequency-native blocks")
    parser.add_argument("--resonance", action="store_true", help="Use resonance attention blocks")
    parser.add_argument("--resonance-heads", type=int, default=4, help="Number of resonance attention heads")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--steps-per-epoch", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--kernel-len", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Freq embed: {args.freq_embed}")
    print(f"Bicameral: {args.bicameral}")
    print(f"Freq-native: {args.frequency_native}")
    print(f"Resonance: {args.resonance}")

    # Build corpus
    corpus = make_corpus(CORPUS_TEXT, device)
    n = corpus.numel()
    print(f"Corpus: {n:,} bytes")

    # Build model
    cfg = ModelConfig(
        vocab_size=256,
        d_model=args.d_model,
        n_layers=args.n_layers,
        seq_len=args.seq_len,
        kernel_len=args.kernel_len,
        transition_bins=8,
        dropout=0.1,
        frequency_native=args.frequency_native,
        bicameral=args.bicameral,
        resonance=args.resonance,
        resonance_heads=args.resonance_heads,
        use_freq_embed=args.freq_embed,
    )
    model = FixedSpectralLM(cfg).to(device)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params: {params:,} ({params / 1e6:.2f}M)")

    if args.freq_embed:
        print(f"  FrequencyEmbedding: {cfg.vocab_size} tokens × {cfg.d_model // 2 + 1} freqs")
        # Show initial spectral similarity between 'a' and 'b' vs 'a' and 'z'
        sim_ab = model.freq_embed.spectral_similarity(ord('a'), ord('b'))
        sim_az = model.freq_embed.spectral_similarity(ord('a'), ord('z'))
        print(f"  Initial spectral sim: a<->b = {sim_ab:.4f}, a<->z = {sim_az:.4f}")

    # Optimizer
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=1e-4,
    )
    loss_fn = nn.CrossEntropyLoss()

    # Frequency curriculum
    def _next_pow2(x):
        p = 1
        while p < x:
            p *= 2
        return p
    freq_bins = _next_pow2(args.seq_len + args.kernel_len - 1) // 2 + 1

    print(f"Freq bins: {freq_bins}")
    print("=" * 60)

    # Original staged curriculum (hard jumps work better for generation quality)
    # with brief LR warmup after each stage transition to prevent blow-up.
    stage_transitions = {0, 10, 25}  # Epochs where curriculum changes

    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        # Hard staged curriculum (proven to work for generation quality)
        cutoff = min(32 if epoch < 10 else 128 if epoch < 25 else freq_bins, freq_bins)

        # Brief LR warmup (3 steps) after stage transitions
        is_transition = epoch in stage_transitions
        warmup_steps = 10 if is_transition else 0

        losses = []
        for step in range(args.steps_per_epoch):
            # Constant LR with brief warmup after transitions
            if is_transition and step < warmup_steps:
                current_lr = args.lr * (step + 1) / warmup_steps
            else:
                current_lr = args.lr
            for pg in opt.param_groups:
                pg["lr"] = current_lr

            # Random windows from corpus
            starts = torch.randint(0, n - args.seq_len - 2, (args.batch_size,))
            bx = torch.stack([corpus[s: s + args.seq_len] for s in starts]).long().to(device)
            by = torch.stack([corpus[s + 1: s + args.seq_len + 1] for s in starts]).long().to(device)

            logits = model(bx, cutoff=cutoff)
            loss = loss_fn(logits.reshape(-1, 256), by.reshape(-1))

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            losses.append(loss.item())

        avg = sum(losses) / len(losses)
        elapsed = time.time() - t0

        # Print progress
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch + 1:3d}/{args.epochs}  loss={avg:.4f}  cutoff={cutoff}/{freq_bins}  {elapsed:.1f}s")

        # Generate sample every 10 epochs
        if (epoch + 1) % 10 == 0:
            sample = generate(
                model, "Once upon a time",
                max_new=200,
                temperature=0.8,
                top_p=0.9,
                device=device,
                cutoff=cutoff,
            )
            print("-" * 60)
            print(sample[:300])
            print("-" * 60)

            if args.freq_embed:
                # Show how spectral similarities evolved
                sim_ab = model.freq_embed.spectral_similarity(ord('a'), ord('b'))
                sim_az = model.freq_embed.spectral_similarity(ord('a'), ord('z'))
                sim_space_e = model.freq_embed.spectral_similarity(ord(' '), ord('e'))
                print(f"  Spectral sim: a<->b={sim_ab:.4f}  a<->z={sim_az:.4f}  ' '<->e={sim_space_e:.4f}")

    # Final generation
    print("\n" + "=" * 60)
    print("FINAL GENERATION:")
    print("=" * 60)
    for prompt in ["Once upon a time", "The little mouse", "Whiskers loved"]:
        sample = generate(
            model, prompt,
            max_new=300,
            temperature=0.7,
            top_p=0.9,
            device=device,
            cutoff=freq_bins,
        )
        print(f"\nPrompt: '{prompt}'")
        print(sample[:400])
        print()

    # Save checkpoint
    ckpt_path = "spectral_v2_demo.pt"
    torch.save({
        "model": model.state_dict(),
        "cfg": cfg.__dict__,
        "epoch": args.epochs,
    }, ckpt_path)
    print(f"Saved checkpoint to {ckpt_path}")


if __name__ == "__main__":
    main()
