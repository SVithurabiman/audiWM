import torch
import torch.nn as nn
from omegaconf import OmegaConf

from wm.inn import INN
from wm.pipeline import Watermarker
from wm.warp_estimator import WarpEstimator

CFG = OmegaConf.load("configs/default.yaml")


class FakeDAC(nn.Module):
    """Tiny stand-in for the DAC (no download)."""
    latent_dim, hop = 32, 320

    def __init__(self):
        super().__init__()
        self.enc = nn.Conv1d(1, 32, 320, stride=320)
        self.dec = nn.ConvTranspose1d(32, 1, 320, stride=320)

    def encode(self, x):
        return self.enc(x)

    def decode(self, z, length):
        return self.dec(z)[..., :length]


def test_inn_is_exactly_invertible():
    torch.manual_seed(0)
    inn = INN(latent_dim=1024, msg_ch=16, n_blocks=8, width=64, out_init_std=1e-2)
    for block in inn.blocks:                                   # non-trivial rho / eta for the test
        for net in (block.rho, block.eta):
            torch.nn.init.normal_(net[-1].weight, std=1e-2)
    z, m = torch.randn(2, 1024, 50), torch.sign(torch.randn(2, 16, 50))
    z_wm, m_out = inn(z, m)
    z_back, m_back = inn.inverse(z_wm, m_out)
    assert torch.allclose(z_back, z, atol=1e-4) and torch.allclose(m_back, m, atol=1e-4)


def test_inn_changes_z_at_start_and_gradient_flows():
    inn = INN(latent_dim=1024, msg_ch=16, n_blocks=8, width=64, out_init_std=1e-3)
    z, m = torch.randn(2, 1024, 50), torch.sign(torch.randn(2, 16, 50))
    z_wm, m_out = inn(z, m)
    assert (z_wm - z).abs().max() > 0                          # set_snr needs a non-zero residual
    (z_wm.pow(2).sum() + m_out.pow(2).sum()).backward()
    assert all(p.grad is not None for p in inn.parameters())


def make_wm(with_g=True):
    inn = INN(FakeDAC.latent_dim, CFG.payload.K, n_blocks=2, width=16, out_init_std=1e-3).eval()
    g = WarpEstimator().eval() if with_g else None
    return Watermarker(FakeDAC().eval(), inn, g, CFG, device="cpu")


def test_inn_long_audio_embed_and_decode():
    for with_g in (True, False):
        wm = make_wm(with_g)
        x = torch.randn(int(2.5 * 16000)) * 0.1
        x_wm = wm.embed(x, 16000, torch.randint(0, 2, (16,)))
        assert x_wm.shape == x.shape
        bits, conf = wm.decode(x_wm, 16000)
        assert bits.shape == (16,) and set(bits.tolist()) <= {0, 1} and isinstance(conf, float)


def test_embed_resamples_input():
    x_wm = make_wm().embed(torch.randn(44100 * 2) * 0.1, 44100, torch.zeros(16, dtype=torch.long))
    assert abs(len(x_wm) - 32000) <= 1
