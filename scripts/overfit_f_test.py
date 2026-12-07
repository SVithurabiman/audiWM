"""Can the INN learn to write bits? 8 clips, fixed SNR, bit + leftover loss only (no quality loss, no attacks).
By default fixed bits; --random_bits draws new bits every step (no memorising).
At the end the INN is tested on NEW random bits for the same clips.

    CUDA_VISIBLE_DEVICES=1 python scripts/overfit_f_test.py --random_bits --steps 5000 --lr 1e-4
"""
import argparse
import os
import random
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wm import build_embedder, load_config
from wm.attacks import check_attacks
from wm.backbones import FrozenDAC
from wm.data import AudioClips
from wm.keys import bits_to_signs, random_bits, signs_to_bits
from wm.losses import bit_loss
from wm.pipeline import embed_residual_inn, extract_scores_inn, set_snr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr", type=float, nargs="+", default=[1e-4, 1e-3])
    ap.add_argument("--snr", type=float, default=25)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--clips", type=int, default=8)
    ap.add_argument("--random_bits", action="store_true", help="new random bits every step")
    ap.add_argument("--attack_check", action="store_true",
                    help="after training, report accuracy under the shared check attacks (wm.attacks.check_attacks)")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config("configs/default.yaml", args.overrides)
    random.seed(0)
    torch.manual_seed(0)
    dev = "cuda"

    dac = FrozenDAC(cfg.backbones.dac).to(dev)
    margin = cfg.loss.margin
    data = AudioClips(cfg.data.val, cfg.audio.segment, cfg.audio.sample_rate, cfg.data.domain_weights)
    x = torch.stack([data[i] for i in range(args.clips)]).to(dev)
    bits = random_bits(args.clips, cfg.payload.K, dev)

    def run(f, bits_, attack=lambda y: y):
        """Embed bits_ into x, apply attack, decode. Returns (scores (B, K), signs, leftover mean(m_out^2))."""
        signs_ = bits_to_signs(bits_)
        r, m_out = embed_residual_inn(dac, f, x, signs_)
        y = attack(x + set_snr(r, x, args.snr))
        return extract_scores_inn(dac, f, y), signs_, m_out.pow(2).mean()

    def decode_acc(f, bits_, attack=lambda y: y):
        with torch.no_grad():
            s_, _, _ = run(f, bits_, attack)
        return (signs_to_bits(s_) == bits_).float().mean().item()

    print(f"clips {args.clips} | bits {'NEW random every step' if args.random_bits else 'fixed'} | "
          f"SNR {args.snr} dB | margin {margin}", flush=True)
    for lr in args.lr:
        print(f"\n===== lr {lr:g} =====", flush=True)
        torch.manual_seed(0)
        f = build_embedder(cfg, dac.latent_dim).to(dev)
        print(f"f params: {sum(p.numel() for p in f.parameters()) / 1e6:.2f}M", flush=True)
        opt = torch.optim.AdamW(f.parameters(), lr=lr, weight_decay=cfg.train.weight_decay)
        for step in range(1, args.steps + 1):
            if args.random_bits:
                bits = random_bits(args.clips, cfg.payload.K, dev)
            s, signs, leftover = run(f, bits)
            loss = bit_loss(s, signs, margin) + cfg.weights.leftover * leftover
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(f.parameters(), cfg.train.grad_clip)
            opt.step()
            if step % 25 == 0 or step == 1:
                acc = (signs_to_bits(s) == bits).float().mean().item()
                print(f"step {step:4d} | loss {loss.item():.3f} | acc {acc:.3f} | "
                      f"mean b*s {(signs * s).mean().item():+.3f} | leftover {leftover.item():.3f}", flush=True)

        new_bits = random_bits(args.clips, cfg.payload.K, dev)
        print(f"-- lr {lr:g}: acc on trained bits {decode_acc(f, bits):.3f} | "
              f"acc on NEW random bits (same clips) {decode_acc(f, new_bits):.3f}", flush=True)
        if args.attack_check:
            print("-- attack check (NEW bits; f was not trained against attacks):", flush=True)
            for name, attack in check_attacks().items():
                print(f"   {name:<20} acc {decode_acc(f, new_bits, attack):.3f}", flush=True)


if __name__ == "__main__":
    main()
