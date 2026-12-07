import torch

from wm.losses import Balancer, MultiScaleMelLoss, TFLoudnessRatio
from wm.pipeline import set_snr


def test_set_snr_hits_target_and_ignores_scale_of_r():
    x = torch.randn(3, 1, 16000) * torch.tensor([0.01, 0.1, 0.5]).view(3, 1, 1)
    r = torch.randn_like(x) * 1e-3
    out = set_snr(r, x, 25.0)
    snr = 10 * torch.log10(x.pow(2).mean(-1) / out.pow(2).mean(-1))
    assert torch.allclose(snr, torch.full_like(snr, 25.0), atol=1e-3)
    assert torch.allclose(set_snr(100 * r, x, 25.0), out, atol=1e-6)   # f cannot change the level by scaling r

T = 16000


def test_msspec_zero_for_identical_and_grows_with_residual():
    loss = MultiScaleMelLoss()
    x = torch.randn(2, 1, T) * 0.1
    assert loss(x, x).item() == 0
    small, large = loss(x + 0.001 * torch.randn_like(x), x), loss(x + 0.01 * torch.randn_like(x), x)
    assert 0 < small < large


def test_loudness_ratio_tracks_snr_and_is_level_independent():
    loss = TFLoudnessRatio()
    x = torch.randn(2, 1, T) * 0.1
    r = torch.randn_like(x) * 0.1
    vals = {snr: loss(x + r * 10 ** (-snr / 20), x).item() for snr in (20, 30, 40)}
    assert vals[20] > vals[30] > vals[40]                       # quieter watermark -> lower loss
    assert abs((vals[20] - vals[40]) - 20) < 1.0                # in dB: 20 dB apart
    assert abs(loss(10 * (x + r * 0.01), 10 * x).item() - loss(x + r * 0.01, x).item()) < 1e-3


def test_loudness_ratio_has_gradient():
    x = torch.randn(2, 1, T) * 0.1
    r = (torch.randn_like(x) * 0.001).requires_grad_(True)
    TFLoudnessRatio()(x + r, x).backward()
    assert r.grad.abs().sum() > 0


def test_balancer_sets_gradient_shares_regardless_of_scale():
    # Two losses on disjoint halves of y, with very different raw scales.
    y = torch.randn(4, 1, 100, requires_grad=True)
    out = y * 1.0
    losses = {"big": 1e4 * out[..., :50].pow(2).sum(), "small": 1e-4 * out[..., 50:].sum()}
    norms = Balancer().backward(losses, out, total_norm=2.0, shares={"big": 3.0, "small": 1.0})
    assert norms["big"] > 1e6 * norms["small"]                  # raw gradients: wildly different
    g_big = y.grad[..., :50].flatten(1).norm(dim=1).mean()
    g_small = y.grad[..., 50:].flatten(1).norm(dim=1).mean()
    assert torch.isclose(g_big, torch.tensor(1.5), rtol=1e-3)   # 2.0 * 3/4
    assert torch.isclose(g_small, torch.tensor(0.5), rtol=1e-3)  # 2.0 * 1/4


def test_balancer_projection_removes_conflict():
    torch.manual_seed(0)
    target = torch.randn(2, 1, 50)

    def run(project):
        y = torch.randn(2, 1, 50, generator=torch.Generator().manual_seed(1)).requires_grad_(True)
        out = y * 1.0
        losses = {"wm": (out * target).sum(), "msspec": -(out * target).sum() + 0.1 * out.pow(2).sum()}
        # wm active (so it is the projection reference) but with a negligible share in the mix
        stats = Balancer().backward(losses, out, total_norm=1.0, shares={"wm": 1e-9, "msspec": 1.0},
                                    ref="wm", project=project)
        dot = (y.grad.flatten(1) * target.flatten(1)).sum(1)      # direction vs the wm gradient
        return stats, dot

    stats, dot_raw = run(project=())
    assert stats["cos_wm_msspec"] < 0 and (dot_raw < 0).all()      # raw: msspec pulls against wm
    _, dot_proj = run(project=("msspec",))
    assert (dot_proj > -1e-4).all()                                # projected: no longer against wm
