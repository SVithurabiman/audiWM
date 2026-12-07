"""Embed a 16-bit ID.

    python scripts/embed.py input.wav output.wav --bits 1011001110001111 --ckpt checkpoints/last.pt
"""
import argparse
import os
import sys

import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wm import load_config, load_watermarker


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--bits", required=True, help="16 characters of 0/1")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    assert len(args.bits) == cfg.payload.K and set(args.bits) <= {"0", "1"}, "bits must be 16 chars of 0/1"

    wm = load_watermarker(cfg, args.ckpt, cfg.device)
    audio, sr = sf.read(args.input, dtype="float32", always_2d=True)
    bits = torch.tensor([int(b) for b in args.bits])
    x_wm = wm.embed(torch.from_numpy(audio).mean(1), sr, bits)
    sf.write(args.output, x_wm.numpy(), cfg.audio.sample_rate)
    print(f"wrote {args.output} (16 kHz)")


if __name__ == "__main__":
    main()
