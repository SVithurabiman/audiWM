"""Invertible embedder: affine coupling blocks on (z, m).

z: DAC latent (B, C, T'). m: message, the bit signs (+-1) repeated over the frames (B, K, T').
Each block:   z <- z + phi(m)
              m <- m * exp(clamp(rho(z), -2, 2)) + eta(z)
Embed:   (z_wm, m_out) = INN(z, m)          (m_out is discarded; a loss keeps it near 0)
Extract: (_, m_hat)    = INN.inverse(z', 0)  with z' = DAC.encode(received audio)
"""
import torch
import torch.nn as nn


def small_net(c_in, c_out, width):
    return nn.Sequential(nn.Conv1d(c_in, width, 3, padding=1), nn.GELU(), nn.Conv1d(width, c_out, 3, padding=1))


class Coupling(nn.Module):
    def __init__(self, latent_dim, msg_ch, width, out_init_std):
        super().__init__()
        self.phi = small_net(msg_ch, latent_dim, width)      # m -> z update
        self.rho = small_net(latent_dim, msg_ch, width)      # z -> log-scale of m
        self.eta = small_net(latent_dim, msg_ch, width)      # z -> shift of m
        # phi: small random last layer, so z_wm != z at the start (set_snr cannot rescale 0).
        nn.init.normal_(self.phi[-1].weight, std=out_init_std)
        nn.init.zeros_(self.phi[-1].bias)
        # rho, eta: zero last layer, so the block starts as the identity on m.
        for net in (self.rho, self.eta):
            nn.init.zeros_(net[-1].weight)
            nn.init.zeros_(net[-1].bias)

    def forward(self, z, m):
        z = z + self.phi(m)
        m = m * torch.exp(self.rho(z).clamp(-2, 2)) + self.eta(z)
        return z, m

    def inverse(self, z, m):
        m = (m - self.eta(z)) * torch.exp(-self.rho(z).clamp(-2, 2))
        z = z - self.phi(m)
        return z, m


class INN(nn.Module):
    def __init__(self, latent_dim, msg_ch=16, n_blocks=8, width=256, out_init_std=1e-3):
        super().__init__()
        self.msg_ch = msg_ch
        self.blocks = nn.ModuleList([Coupling(latent_dim, msg_ch, width, out_init_std) for _ in range(n_blocks)])

    def forward(self, z, m):
        for block in self.blocks:
            z, m = block(z, m)
        return z, m

    def inverse(self, z, m):
        for block in reversed(self.blocks):
            z, m = block.inverse(z, m)
        return z, m
