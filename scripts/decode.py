"""Decode a 16-bit ID.

    python scripts/decode.py input.wav --ckpt checkpoints/last.pt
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
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)

    wm = load_watermarker(cfg, args.ckpt, cfg.device)
    audio, sr = sf.read(args.input, dtype="float32", always_2d=True)
    bits, conf = wm.decode(torch.from_numpy(audio).mean(1), sr)
    print("bits:", "".join(str(b) for b in bits.tolist()))
    print(f"confidence: {conf:.4f}")


if __name__ == "__main__":
    main()
