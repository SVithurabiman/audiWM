"""Semantic-deflection audio watermark (INN on the frozen DAC latent)."""
import time
from pathlib import Path

import torch
from omegaconf import OmegaConf

from .backbones import FrozenDAC
from .inn import INN
from .pipeline import Watermarker
from .warp_estimator import WarpEstimator

ROOT = Path(__file__).resolve().parents[1]          # the repo folder (ours/)

# Config entries that are paths. Relative ones are taken relative to ROOT, so the
# scripts work from any folder.
PATH_KEYS = ["data.train", "data.val", "data.test", "train.resume", "results_dir"]


def load_config(path="configs/default.yaml", overrides=()):
    """Load a yaml config; `overrides` are dotlist strings like 'train.lr=3e-4'.
    `path` is looked up in the current folder first, then in the repo folder.
    Adds the experiment folders: results/<exp_name>/ with checkpoints/ and wandb/ inside."""
    path = Path(path) if Path(path).exists() else ROOT / path
    cfg = OmegaConf.merge(OmegaConf.load(path), OmegaConf.from_dotlist(list(overrides)))
    for key in PATH_KEYS:
        value = OmegaConf.select(cfg, key)
        if value and str(value).lower() != "none" and not Path(str(value)).expanduser().is_absolute():
            OmegaConf.update(cfg, key, str(ROOT / value))
        elif value:
            OmegaConf.update(cfg, key, str(Path(str(value)).expanduser()))

    if not cfg.get("exp_name"):
        cfg.exp_name = time.strftime("exp-%Y%m%d-%H%M%S")
    exp_dir = Path(cfg.results_dir) / cfg.exp_name
    cfg.exp_dir = str(exp_dir)
    cfg.train.ckpt_dir = str(exp_dir / "checkpoints")
    cfg.wandb.name = cfg.exp_name
    cfg.wandb.dir = str(exp_dir)                     # W&B adds its own wandb/ subfolder
    return cfg


def build_embedder(cfg, latent_dim):
    """Invertible INN(z, m). out_init_std > 0: needs a non-zero start (set_snr cannot rescale r = 0)."""
    e = cfg.embedder
    return INN(latent_dim, cfg.payload.K, e.inn_blocks, e.inn_width, e.out_init_std)


def load_watermarker(cfg, ckpt_path, device="cuda"):
    """Frozen DAC + trained INN (and g, if the checkpoint has it)."""
    dac = FrozenDAC(cfg.backbones.dac).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    f = build_embedder(cfg, dac.latent_dim).to(device).eval()
    f.load_state_dict(ckpt["f"])
    g = None
    if ckpt.get("g") is not None:
        g = WarpEstimator(cfg.audio.sample_rate).to(device).eval()
        g.load_state_dict(ckpt["g"])
    return Watermarker(dac, f, g, cfg, device)
