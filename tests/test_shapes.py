import math

import pytest
import torch
from omegaconf import OmegaConf

from wm.attacks import AttackSampler, apply_eval_attack
from wm.attacks import signal as S
from wm.template import add_template
from wm.warp_estimator import WarpEstimator, unwarp, warp_loss

CFG = OmegaConf.load("configs/default.yaml")
T = 16000


def test_warp_estimator_shapes():
    g = WarpEstimator()
    log_tau, pitch, (tl, pl) = g(torch.randn(3, 1, T))
    assert log_tau.shape == pitch.shape == (3,)
    assert tl.shape == pl.shape == (3, 81)
    loss = warp_loss(g, (log_tau, pitch, (tl, pl)), torch.ones(3), torch.zeros(3))
    loss.backward()
    print(f"g params: {sum(p.numel() for p in g.parameters()) / 1e6:.2f}M")


def test_unwarp_snaps_identity_and_keeps_length():
    y = torch.randn(2, 1, T)
    out = unwarp(y, torch.tensor([1.001, 1.0]), torch.tensor([0.0, 0.01]), T)
    assert torch.equal(out, y)
    out = unwarp(y, torch.tensor([1 / 1.2, 1.1]), torch.tensor([12 * math.log2(1.2), -1.0]), T)
    assert out.shape == y.shape


def test_speed_then_unwarp_restores_signal():
    t = torch.arange(2 * T) / T
    x = torch.sin(2 * math.pi * 440 * t)[None, None]
    s = 1.1
    y = S.speed(x, s)
    assert abs(y.shape[-1] - x.shape[-1] / s) < 20             # sped up: shorter
    back = unwarp(y, torch.tensor([1 / s]), torch.tensor([12 * math.log2(s)]), x.shape[-1])
    assert back.shape == x.shape
    # Pitch restored: the dominant frequency is back at 440 Hz (bin width 0.5 Hz on 2 s).
    # (Not a sample-exact comparison: 20 Hz rate snapping leaves a <0.05% drift.)
    peak_hz = torch.fft.rfft(back[0, 0, :30000], n=2 * T).abs().argmax().item() / 2
    assert abs(peak_hz - 440) < 2


def test_template_adds_quiet_signal():
    x = torch.randn(2, 1, T) * 0.1
    y = add_template(x, CFG.template)
    ratio_db = 10 * torch.log10((y - x).pow(2).mean() / x.pow(2).mean())
    assert abs(ratio_db - CFG.template.level_db) < 1.0


@pytest.mark.parametrize("name", [n for n in CFG.attacks.probs if n not in ("aac", "mp3", "encodec", "dac44")])
def test_train_attacks_keep_length(name):
    x = torch.randn(2, 1, T, requires_grad=True) * 0.1
    y, tau, pitch, raw = AttackSampler(CFG.attacks).apply(name, x, progress=1.0)
    assert y.shape == x.shape
    y.sum().backward()                                # gradient reaches the input


@pytest.mark.parametrize("name", [n for n in CFG.eval.attacks if n not in ("aac", "mp3", "encodec", "dac44")])
def test_eval_attacks_run(name):
    x = torch.randn(1, 1, 3 * T) * 0.1
    y = apply_eval_attack(name, x, CFG.eval.attacks[name], other=torch.randn_like(x))
    assert y.dim() == 3 and y.shape[-1] > 0


@pytest.mark.parametrize("s", [0.8, 0.9, 1.1, 1.2])
def test_speed_attack_and_exact_undo_cancel_sample_by_sample(s):
    # The undo must be the exact reverse of the attack: same snapped resampling rate, no cropping before it.
    x = torch.randn(1, 1, 3 * T) * 0.1
    x = S.lowpass(x, 3000)                                     # band-limited, so resampling is lossless
    back = unwarp(S.speed(x, s), torch.tensor([1 / s]), torch.tensor([12 * math.log2(s)]), x.shape[-1])
    mid = slice(2000, 3 * T - 2000)
    err = (back[..., mid] - x[..., mid]).pow(2).mean() / x[..., mid].pow(2).mean()
    assert err < 1e-3
