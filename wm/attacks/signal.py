"""Signal-level attacks and DSP helpers. All take and return (B, 1, T) at 16 kHz."""
import math
import random

import julius
import torch
import torch.nn.functional as F
import torchaudio.functional as AF

SR = 16000


# ---------------------------------------------------------------- helpers

def fix_length(x, length, random_offset=False):
    """Crop or pad the last dim to `length` (at a random offset if asked)."""
    T = x.shape[-1]
    if T > length:
        start = random.randint(0, T - length) if random_offset else 0
        return x[..., start:start + length]
    if T < length:
        left = random.randint(0, length - T) if random_offset else 0
        return F.pad(x, (left, length - T - left))
    return x


def resample_ratio(x, ratio, sr=SR, step=20):
    """Resample so the output is `ratio` times longer. The new rate is snapped to a
    multiple of `step` Hz, which keeps torchaudio's resampling kernel small."""
    new_sr = int(round(sr * ratio / step) * step)
    if new_sr == sr:
        return x
    return AF.resample(x, sr, new_sr)


def resample_inverse(x, ratio, sr=SR, step=20):
    """Exact inverse of resample_ratio(x, 1 / ratio): maps the same snapped rate back to sr.
    Output is `ratio` times longer (used by the undo, so attack and undo cancel exactly)."""
    mid_sr = int(round(sr / ratio / step) * step)
    if mid_sr == sr:
        return x
    return AF.resample(x, mid_sr, sr)


def phase_vocoder(x, rate, n_fft=512, hop=128):
    """Time-stretch keeping pitch. rate > 1 -> shorter (faster)."""
    shape = x.shape
    flat = x.reshape(-1, shape[-1]).float()
    win = torch.hann_window(n_fft, device=x.device)
    spec = torch.stft(flat, n_fft, hop, window=win, return_complex=True)
    phase_adv = torch.linspace(0, math.pi * hop, spec.shape[-2], device=x.device)[..., None]
    spec = AF.phase_vocoder(spec, rate, phase_adv)
    out = torch.istft(spec, n_fft, hop, window=win, length=round(shape[-1] / rate))
    return out.reshape(*shape[:-1], -1)


# ---------------------------------------------------------------- filters / levels

def bandpass(x, low, high, sr=SR):
    return julius.bandpass_filter(x, low / sr, high / sr)


def highpass(x, cutoff, sr=SR):
    return julius.highpass_filter(x, cutoff / sr)


def lowpass(x, cutoff, sr=SR):
    return julius.lowpass_filter(x, cutoff / sr)


def resample(x, mid_sr, sr=SR):
    """sr -> mid_sr -> sr."""
    return fix_length(AF.resample(AF.resample(x, sr, mid_sr), mid_sr, sr), x.shape[-1])


def gain(x, g):
    return x * g


def echo(x, delay_s, volume, sr=SR):
    d = int(delay_s * sr)
    y = x + volume * F.pad(x, (d, 0))[..., :x.shape[-1]]
    peak_x = x.abs().amax(dim=-1, keepdim=True)
    peak_y = y.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    return y * peak_x / peak_y


def white_noise(x, std):
    return x + torch.randn_like(x) * std


def pink_noise(x, std):
    """1/f noise made by shaping white noise in the frequency domain."""
    spec = torch.fft.rfft(torch.randn_like(x))
    f = torch.arange(spec.shape[-1], device=x.device, dtype=torch.float32).clamp(min=1)
    noise = torch.fft.irfft(spec / f.sqrt(), n=x.shape[-1])
    noise = noise / noise.std(dim=-1, keepdim=True).clamp(min=1e-8)
    return x + noise * std


def smooth(x, window):
    window = int(window)
    kernel = torch.ones(1, 1, window, device=x.device, dtype=x.dtype) / window
    y = F.conv1d(F.pad(x, (window // 2, window - 1 - window // 2), mode="replicate"), kernel)
    return y


# ---------------------------------------------------------------- time edits

def time_shift(x, shift):
    """Shift by `shift` samples (positive = delay), keeping the length."""
    T = x.shape[-1]
    if shift >= 0:
        return F.pad(x, (shift, 0))[..., :T]
    return F.pad(x[..., -shift:], (0, -shift))


def crop(x, keep_frac):
    """Keep a random region; the rest is zeroed or filled with another clip of the batch."""
    T = x.shape[-1]
    n = int(T * keep_frac)
    start = random.randint(0, T - n)
    mask = torch.zeros_like(x)
    mask[..., start:start + n] = 1
    filler = x.roll(1, dims=0) if (random.random() < 0.5 and x.shape[0] > 1) else torch.zeros_like(x)
    return x * mask + filler * (1 - mask)


def mix(x, other, snr_db):
    """Add `other` (e.g. music/speech from another clip) at the given SNR."""
    p_x = x.pow(2).mean(dim=-1, keepdim=True)
    p_o = other.pow(2).mean(dim=-1, keepdim=True).clamp(min=1e-8)
    return x + other * (p_x / p_o / 10 ** (snr_db / 10)).sqrt()


# ---------------------------------------------------------------- desync

def speed(x, s):
    """Resample-based speed change: tempo and pitch change together. Length -> T / s."""
    return resample_ratio(x, 1 / s)


def pitch_shift(x, semitones):
    """Pitch shift keeping the length: stretch by r, then resample by 1/r."""
    r = 2 ** (semitones / 12)
    return fix_length(resample_ratio(phase_vocoder(x, 1 / r), 1 / r), x.shape[-1])


def time_stretch(x, rate):
    """Phase-vocoder stretch, pitch kept. rate > 1 -> shorter. Length -> T / rate."""
    return phase_vocoder(x, rate)
