"""Evaluate a checkpoint on long clips with the full embed()/decode() pipeline.
Runs every Eval-column attack plus the held-out codecs, and logs a table to W&B.

    python scripts/eval.py --config configs/default.yaml --ckpt checkpoints/step100000.pt
"""
import argparse
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import torch
import wandb
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wm import load_config, load_watermarker
from wm.attacks import apply_eval_attack, apply_held_out_codec
from wm.data import load_audio, read_split


def random_clip(rows, seconds, sr):
    """A random `seconds`-long clip from one of rows [(path, start, duration)] (reads only that part)."""
    path, start, dur = random.choice(rows)
    wav = load_audio(path, sr, start + random.uniform(0, max(0.0, dur - seconds)), seconds)
    n = int(seconds * sr)
    return torch.nn.functional.pad(wav[:n], (0, max(0, n - len(wav))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    # Results go into the checkpoint's experiment folder (results/<exp>/checkpoints/x.pt -> results/<exp>/).
    ckpt = Path(args.ckpt).resolve()
    exp_dir = ckpt.parent.parent if ckpt.parent.name == "checkpoints" else Path(cfg.exp_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)
    run_name = f"eval-{exp_dir.name}-{ckpt.stem}"
    wandb.init(entity=cfg.wandb.entity, project=cfg.wandb.project, name=run_name,
               dir=str(exp_dir), mode=cfg.wandb.mode, job_type="eval", config=OmegaConf.to_container(cfg))
    wm = load_watermarker(cfg, args.ckpt, cfg.device)
    sr, ev = cfg.audio.sample_rate, cfg.eval

    # Test split, grouped by domain; eval.num_clips clips per domain.
    by_domain = defaultdict(list)
    for path, domain, start, dur in read_split(cfg.data.test):
        if dur >= ev.clip_seconds:
            by_domain[domain].append((path, start, dur))
    all_rows = [r for rows in by_domain.values() for r in rows]

    attacks = {name: (lambda x, n=name, p=p, o=None: apply_eval_attack(n, x, p, o)) for name, p in ev.attacks.items()}
    for codec in ev.held_out_codecs:
        attacks[codec] = lambda x, c=codec, o=None: apply_held_out_codec(c, x, ev.codec_paths)

    acc, exact, snr = defaultdict(list), defaultdict(list), defaultdict(list)
    for domain, rows in by_domain.items():
        for i in range(ev.num_clips):
            x = random_clip(rows, ev.clip_seconds, sr)
            other = random_clip(all_rows, ev.clip_seconds, sr)         # background for the "mix" attack
            bits = torch.randint(0, 2, (cfg.payload.K,))

            x_wm = wm.embed(x, sr, bits)
            snr[domain].append((10 * torch.log10(x.pow(2).mean() / (x_wm - x).pow(2).mean().clamp(min=1e-12))).item())

            for name, attack in attacks.items():
                with torch.no_grad():
                    y = attack(x_wm[None, None].to(cfg.device), o=other[None, None].to(cfg.device))[0, 0]
                bits_hat, _ = wm.decode(y, sr)
                acc[(domain, name)].append((bits_hat == bits).float().mean().item())
                exact[(domain, name)].append(float((bits_hat == bits).all()))
            print(f"\r{domain}: clip {i + 1}/{ev.num_clips}", end="")
        print()

    mean = lambda v: sum(v) / len(v)
    table = wandb.Table(columns=["attack", "domain", "bit_acc", "exact_match"])
    domains = list(by_domain)
    lines = [f"checkpoint: {ckpt}", "mean SNR (dB): " + "  ".join(f"{d} {mean(snr[d]):.1f}" for d in domains), "",
             f"{'attack':<16}" + "".join(f"{d:>22}" for d in domains) + "   (bit acc / exact match)"]
    for name in attacks:
        cells = []
        for d in domains:
            a, e = mean(acc[(d, name)]), mean(exact[(d, name)])
            table.add_data(name, d, a, e)
            cells.append(f"{a:>13.3f} / {e:.3f}")
        lines.append(f"{name:<16}" + "".join(cells))
    report = "\n".join(lines)
    print("\n" + report)
    (exp_dir / f"eval_{ckpt.stem}.txt").write_text(report + "\n")
    wandb.log({"eval/table": table, **{f"eval/snr_db/{d}": mean(snr[d]) for d in domains}})


if __name__ == "__main__":
    main()
