"""Training losses and the AudioSeal-style gradient balancer."""
import math
import warnings

import julius
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torchaudio.functional import highpass_biquad, treble_biquad


# ---------------------------------------------------------------- watermark loss

def bit_loss(s, signs, margin):
    """Hinge: mean_k max(0, m - b_k * s_k)."""
    return F.relu(margin - signs * s).mean()


# ---------------------------------------------------------------- quality losses (balanced)

class MultiScaleMelLoss(nn.Module):
    """AudioSeal's `msspec`: for n_fft = 64 ... 1024, L1 on the mel spectrogram
    plus MSE on log10(mel + floor). The floor keeps silent bins from dominating."""

    def __init__(self, sample_rate=16000, n_mels=64, f_min=64, floor=1e-5):
        super().__init__()
        self.floor = floor
        with warnings.catch_warnings():               # small n_fft -> some empty mel filters (harmless)
            warnings.simplefilter("ignore")
            self.mels = nn.ModuleList([
                torchaudio.transforms.MelSpectrogram(sample_rate, n_fft=2**i, win_length=2**i, hop_length=2**i // 4,
                                                     n_mels=n_mels, f_min=f_min, normalized=True)
                for i in range(6, 11)
            ])

    def forward(self, x_wm, x):
        loss = 0.0
        for mel in self.mels:
            a, b = mel(x_wm.float()), mel(x.float())
            loss = loss + F.l1_loss(a, b) + F.mse_loss(torch.log10(a + self.floor), torch.log10(b + self.floor))
        return loss / (2 * len(self.mels))


class TFLoudnessRatio(nn.Module):
    """AudioSeal's TF-loudness ratio: loudness (dB, K-weighted) of the watermark minus that of
    the original, in n_bands x time-window cells. A softmax puts the weight on the cells where
    the watermark is most audible. The value is roughly -SNR in dB.
    Difference from AudioSeal: the original's loudness in a cell is floored at `floor_db` below
    the clip's loudness, so near-silent cells don't give meaningless ~0 dB ratios (keeps the
    loss level-independent, and still penalises watermark energy put into silence)."""

    def __init__(self, sample_rate=16000, n_bands=16, segment=0.5, overlap=0.5, temperature=1.0, floor_db=60.0):
        super().__init__()
        self.sr, self.temperature, self.floor_db = sample_rate, temperature, floor_db
        self.frame = int(segment * sample_rate)
        self.stride = int(self.frame * (1 - overlap))
        self.bands = julius.SplitBands(sample_rate, n_bands=n_bands)

    def k_weight(self, x):
        x = treble_biquad(x, self.sr, 4.0, 1500.0, 1 / math.sqrt(2))
        return highpass_biquad(x, self.sr, 38.0, 0.5)

    def loudness(self, x):
        """(..., T) -> (..., frames) in dB."""
        energy = x.unfold(-1, self.frame, self.stride).pow(2).mean(-1)
        return 10 * torch.log10(energy + 1e-20)      # only avoids log(0); must sit far below any real level

    def forward(self, x_wm, x):
        x_wm, x = x_wm.float(), x.float()
        B = x.shape[0]
        # torchaudio's biquads clamp to [-1, 1]; scale both signals well below that.
        # (A common scale factor does not change the ratio.)
        scale = 1 / (4 * x.abs().amax(dim=-1, keepdim=True).detach() + 1e-8)
        r, x = (x_wm - x) * scale, x * scale
        xk = self.k_weight(x)
        l_wm = self.loudness(self.bands(self.k_weight(r)))           # (bands, B, 1, frames)
        l_x = self.loudness(self.bands(xk))
        clip_db = 10 * torch.log10(xk.pow(2).mean(-1, keepdim=True) + 1e-20)   # (B, 1, 1)
        l_x = torch.maximum(l_x, clip_db - self.floor_db)
        ratio = (l_wm - l_x).movedim(1, 0).reshape(B, -1)             # (B, cells)
        weights = torch.softmax(ratio / self.temperature, dim=1)
        return (weights * ratio).sum(1).mean()


# ---------------------------------------------------------------- balancer

class Balancer:
    """AudioSeal-style loss balancer, applied to ALL losses that train f.
    Each loss's gradient w.r.t. `input` (the watermarked audio) is divided by a running average of its
    norm and scaled by its share, so `shares` set the fraction of f's gradient each loss gets, whatever
    its raw scale. The mixed gradient has norm ~`total_norm` per clip and is back-propagated into f.
    The running average is floored at `floor` x its own peak, so a loss whose gradient fades
    (e.g. a satisfied hinge) is not blown up to a full share of noise."""

    def __init__(self, ema_decay=0.999, floor=0.05):
        self.decay, self.floor = ema_decay, floor
        self.num, self.den, self.peak = {}, {}, {}

    def backward(self, losses, input, total_norm, shares, ref="wm", project=()):
        """Back-propagates the balanced gradient through `input`. Losses with share 0 (or no gradient)
        are skipped. Returns the raw gradient norms and, per loss, the cosine with the `ref` loss's
        gradient (per clip, averaged; < 0 means the two losses pull against each other).
        `project`: losses whose gradient is projected (PCGrad) so it never points against `ref`:
        per clip, if <g, g_ref> < 0, the component along g_ref is removed."""
        active = {k: v for k, v in losses.items() if shares.get(k, 0) > 0 and v.requires_grad}
        total_share = sum(shares[k] for k in active)
        grads = {name: torch.autograd.grad(loss, [input], retain_graph=True)[0] for name, loss in active.items()}

        stats = {}
        g_ref = grads[ref].flatten(1) if ref in grads else None
        if g_ref is not None:
            ref_sq = g_ref.pow(2).sum(1, keepdim=True)
            for name, g in grads.items():
                if name == ref:
                    continue
                gf = g.flatten(1)
                dot = (gf * g_ref).sum(1, keepdim=True)
                cos = dot / (gf.norm(dim=1, keepdim=True) * ref_sq.sqrt() + 1e-12)
                stats[f"cos_{ref}_{name}"] = cos.mean().item()
                if name in project:                     # remove the conflicting component (per clip)
                    gf = gf - torch.clamp(dot, max=0) / (ref_sq + 1e-12) * g_ref
                    grads[name] = gf.view_as(g)

        out_grad = torch.zeros_like(input)
        for name, grad in grads.items():
            norm = grad.flatten(1).norm(dim=1).mean().item()
            self.num[name] = self.decay * self.num.get(name, 0.0) + norm
            self.den[name] = self.decay * self.den.get(name, 0.0) + 1
            avg = self.num[name] / self.den[name]
            self.peak[name] = max(self.peak.get(name, 0.0), avg)
            avg = max(avg, self.floor * self.peak[name])
            out_grad.add_(grad, alpha=total_norm * shares[name] / total_share / (avg + 1e-12))
            stats[name] = norm
        input.backward(out_grad)
        return stats

    def state_dict(self):
        return {"num": self.num, "den": self.den, "peak": self.peak}

    def load_state_dict(self, d):
        self.num, self.den, self.peak = d["num"], d["den"], d.get("peak", {})
