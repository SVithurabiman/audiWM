"""Learned warp estimator g (predicts time factor and pitch shift) and the unwarper."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attacks import ste
from .attacks.signal import fix_length, phase_vocoder, resample_inverse

N_CLASSES = 81
PITCH_RANGE = (-4.0, 4.0)                          # semitones, 0.1 steps
LOGTAU_RANGE = (math.log(0.75), math.log(1.33))    # log(output length / input length)


def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.GELU(),
        nn.Conv2d(c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.GELU(),
    )


class WarpEstimator(nn.Module):
    def __init__(self, sample_rate=16000):
        super().__init__()
        from nnAudio.features import CQT1992v2
        self.cqt = CQT1992v2(sr=sample_rate, hop_length=sample_rate // 100, fmin=50, n_bins=168,
                             bins_per_octave=24, output_format="Complex", verbose=False)
        chans = [1, 32, 64, 128, 128]
        pools = [(2, 2), (2, 2), (1, 2), (1, 2)]    # (freq, time): 168 -> 42 freq bins
        layers = []
        for i in range(4):
            layers += [conv_block(chans[i], chans[i + 1]), nn.MaxPool2d(pools[i])]
        self.backbone = nn.Sequential(*layers)

        self.pitch_head = nn.Sequential(nn.Flatten(), nn.Linear(128 * 42, 256), nn.GELU(), nn.Linear(256, N_CLASSES))
        self.time_conv = nn.Sequential(nn.Conv1d(128, 128, 5, padding=2), nn.GELU(),
                                       nn.Conv1d(128, 128, 5, padding=2), nn.GELU())
        self.time_head = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, N_CLASSES))

        self.register_buffer("pitch_bins", torch.linspace(*PITCH_RANGE, N_CLASSES))
        self.register_buffer("logtau_bins", torch.linspace(*LOGTAU_RANGE, N_CLASSES))

    def forward(self, y):
        """y (B, 1, T) -> (log_tau (B,), pitch_semitones (B,), (time_logits, pitch_logits))."""
        # Magnitude with an epsilon: nnAudio's own "Magnitude" has none, so silent (zero-padded)
        # regions give an infinite gradient -> NaN.
        c = self.cqt(y.squeeze(1).float())                           # (B, 168, frames, 2)
        c = torch.log1p(torch.sqrt(c.pow(2).sum(-1) + 1e-8))         # (B, 168, frames)
        c = (c - c.mean((1, 2), keepdim=True)) / (c.std((1, 2), keepdim=True) + 1e-5)
        h = self.backbone(c.unsqueeze(1))                             # (B, 128, 42, T/16)

        pitch_logits = self.pitch_head(h.mean(-1))
        time_logits = self.time_head(self.time_conv(h.mean(2)).mean(-1))

        pitch = pitch_logits.softmax(-1) @ self.pitch_bins
        log_tau = time_logits.softmax(-1) @ self.logtau_bins
        return log_tau, pitch, (time_logits, pitch_logits)


def _soft_ce(logits, target, bins):
    """Cross-entropy against a Gaussian target (sigma = 1 class) centred on `target`."""
    step = bins[1] - bins[0]
    idx = ((target.clamp(bins[0], bins[-1]) - bins[0]) / step)[:, None]
    k = torch.arange(len(bins), device=logits.device)[None]
    soft = torch.exp(-0.5 * (k - idx) ** 2)
    soft = soft / soft.sum(-1, keepdim=True)
    return -(soft * logits.float().log_softmax(-1)).sum(-1).mean()


def warp_loss(g, out, tau_true, pitch_true):
    """CE on both heads + L1 on both soft-argmax values."""
    log_tau, pitch, (time_logits, pitch_logits) = out
    log_tau_true = tau_true.log()
    ce = _soft_ce(time_logits, log_tau_true, g.logtau_bins) + _soft_ce(pitch_logits, pitch_true, g.pitch_bins)
    l1 = (log_tau - log_tau_true).abs().mean() + (pitch - pitch_true).abs().mean()
    return ce + l1


def unwarp(y, tau, pitch, length, snap_tau=0.005, snap_pitch=0.05):
    """Undo an estimated warp per clip. y (B, 1, T); tau, pitch (B,) detached estimates."""
    outs = [_unwarp_one(y[i:i + 1], float(tau[i]), float(pitch[i]), length, snap_tau, snap_pitch)
            for i in range(y.shape[0])]
    return torch.cat(outs)


def _unwarp_one(y, tau, pitch, length, snap_tau, snap_pitch):
    if abs(math.log(tau)) < snap_tau and abs(pitch) < snap_pitch:
        return fix_length(y, length)
    # 1) Undo pitch by resampling: lowers the pitch by `pitch` and lengthens the audio by r.
    #    resample_inverse uses the same snapped rate as the attack's resample_ratio(., 1/r), so they cancel.
    r = 2 ** (pitch / 12)
    y1 = resample_inverse(y, r)
    # 2) Fix the duration with a phase vocoder (pitch kept). A pure speed change gives rho = 1.
    rho = r * tau
    if abs(math.log(rho)) > 1e-3:
        with torch.no_grad():
            y2 = phase_vocoder(y1, rho)
        return ste(fix_length(y1, length), fix_length(y2, length))
    return fix_length(y1, length)
