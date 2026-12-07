"""Attack sampler (training), eval attacks, and the straight-through helper."""
import math
import random

import torch

from . import codecs as C
from . import signal as S
from .signal import SR, fix_length


def ste(x, y):
    """Straight-through: forward gives y, backward passes the gradient to x unchanged."""
    return x + (y - x).detach()


def _lerp(a, b, p):
    return [lo + p * (hi - lo) for lo, hi in zip(a, b)]


class AttackSampler:
    """Picks one training attack per batch.
    Returns (y, name, tau, pitch, raw): y has the input length (1 s, the warp estimator's input);
    tau / pitch are the true warp (tau = output length / input length, pitch in semitones);
    raw is the un-cropped attacked audio for desync attacks (None otherwise). The undo must work on
    raw - cropping/padding a speed or stretch clip to 1 s before the undo would damage it."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.names = list(cfg.probs.keys())
        self.weights = [cfg.probs[n] for n in self.names]

    def __call__(self, x, attack_prob, progress):
        if random.random() >= attack_prob:
            return x, "none", 1.0, 0.0, None
        name = random.choices(self.names, self.weights)[0]
        y, tau, pitch, raw = self.apply(name, x, progress)
        return y, name, tau, pitch, raw

    def apply(self, name, x, progress):
        """-> (y, tau, pitch, raw). raw: un-cropped attacked audio for desync attacks, else None."""
        y, tau, pitch, raw = self._apply(name, x, progress)
        return y, tau, pitch, raw

    def _apply(self, name, x, progress):
        t, T, U = self.cfg.train, x.shape[-1], random.uniform

        if name == "bandpass":   return S.bandpass(x, *t.bandpass), 1.0, 0.0, None
        if name == "highpass":   return S.highpass(x, t.highpass), 1.0, 0.0, None
        if name == "lowpass":    return S.lowpass(x, t.lowpass), 1.0, 0.0, None
        if name == "resample":   return S.resample(x, random.choice(t.resample)), 1.0, 0.0, None
        if name == "boost":      return S.gain(x, t.boost), 1.0, 0.0, None
        if name == "duck":       return S.gain(x, t.duck), 1.0, 0.0, None
        if name == "echo":       return S.echo(x, U(*t.echo_delay), U(*t.echo_volume)), 1.0, 0.0, None
        if name == "pink_noise": return S.pink_noise(x, t.pink_noise), 1.0, 0.0, None
        if name == "white_noise": return S.white_noise(x, t.white_noise), 1.0, 0.0, None
        if name == "smooth":     return S.smooth(x, random.randint(*t.smooth)), 1.0, 0.0, None
        if name == "crop":       return S.crop(x, U(*t.crop_keep)), 1.0, 0.0, None
        if name == "time_shift": return S.time_shift(x, int(U(-1, 1) * t.time_shift * SR)), 1.0, 0.0, None

        # Non-differentiable codecs: straight-through.
        if name == "aac":     return ste(x, C.aac(x, t.aac)), 1.0, 0.0, None
        if name == "mp3":     return ste(x, C.mp3(x, t.mp3)), 1.0, 0.0, None
        if name == "encodec": return ste(x, C.encodec(x, random.choice(t.encodec_bandwidths))), 1.0, 0.0, None
        if name == "dac44":   return ste(x, C.dac44(x, random.randint(*t.dac44_codebooks))), 1.0, 0.0, None

        # Desync attacks. Ranges widen from narrow to full with the Phase-2 progress.
        speed_rng = _lerp(self.cfg.desync_narrow.speed, self.cfg.desync_full.speed, progress)
        pitch_rng = _lerp(self.cfg.desync_narrow.pitch, self.cfg.desync_full.pitch, progress)
        stretch_rng = _lerp(self.cfg.desync_narrow.stretch, self.cfg.desync_full.stretch, progress)

        if name == "speed":      # differentiable, no STE
            s = U(*speed_rng)
            raw = S.speed(x, s)                                       # length T / s
            return fix_length(raw, T, random_offset=True), 1 / s, 12 * math.log2(s), raw
        if name == "pitch":
            n = U(*pitch_rng)
            with torch.no_grad():
                raw = S.pitch_shift(x, n)                             # length T
            return ste(x, raw), 1.0, n, raw
        if name == "stretch":
            rate = U(*stretch_rng)
            with torch.no_grad():
                raw = S.time_stretch(x, rate)                         # length T / rate
            return ste(x, fix_length(raw, T, random_offset=True)), 1 / rate, 0.0, raw
        raise ValueError(f"unknown attack {name}")


def apply_eval_attack(name, x, p, other=None):
    """Eval-column attacks. Output length may differ from the input (desync attacks)."""
    if name == "none":        return x
    if name == "bandpass":    return S.bandpass(x, *p)
    if name == "highpass":    return S.highpass(x, p)
    if name == "lowpass":     return S.lowpass(x, p)
    if name.startswith("resample"): return S.resample(x, p)
    if name in ("boost", "duck"): return S.gain(x, p)
    if name == "echo":        return S.echo(x, *p)
    if name == "pink_noise":  return S.pink_noise(x, p)
    if name == "white_noise": return S.white_noise(x, p)
    if name == "smooth":      return S.smooth(x, p)
    if name == "aac":         return C.aac(x, p)
    if name == "mp3":         return C.mp3(x, p)
    if name == "encodec":     return C.encodec(x, p)
    if name == "dac44":       return C.dac44(x, p)
    if name == "crop":        return S.crop(x, p)
    if name == "time_shift":  return S.time_shift(x, int(random.choice([-1, 1]) * p * SR))
    if name == "speed":       return S.speed(x, p)
    if name.startswith("pitch"):   return S.pitch_shift(x, p)
    if name.startswith("stretch"): return S.time_stretch(x, p)
    if name == "mix":         return S.mix(x, other, random.uniform(*p))
    raise ValueError(f"unknown eval attack {name}")


def apply_held_out_codec(name, x, paths):
    if name == "mimi":            return C.mimi(x)
    if name == "snac":            return C.snac(x)
    if name == "speechtokenizer": return C.speechtokenizer(x, paths.speechtokenizer_config, paths.speechtokenizer_ckpt)
    if name == "wavtokenizer":    return C.wavtokenizer(x, paths.wavtokenizer_config, paths.wavtokenizer_ckpt)
    raise ValueError(f"unknown codec {name}")


def check_attacks():
    """Quick robustness check (name -> fn on (B, 1, T) audio). Not used in training.
    Desync attacks are undone with the TRUE factors, so they measure what the warp-and-undo
    round trip does to the watermark (g's estimation error is not included)."""
    from ..warp_estimator import unwarp                      # local import: warp_estimator imports attacks

    def undone(attack, tau, pitch):
        def fn(y):
            B, T = y.shape[0], y.shape[-1]
            return unwarp(attack(y), torch.full((B,), tau), torch.full((B,), pitch), T)
        return fn

    return {
        "none":               lambda y: y,
        "white_noise_0.001":  lambda y: S.white_noise(y, 0.001),
        "lowpass_5k":         lambda y: S.lowpass(y, 5000),
        "resample_8k":        lambda y: S.resample(y, 8000),
        "mp3_128k":           lambda y: C.mp3(y, "128k"),
        "aac_128k":           lambda y: C.aac(y, "128k"),
        "encodec_12k":        lambda y: C.encodec(y, 12.0),
        "time_shift_200ms":   lambda y: S.time_shift(y, int(0.2 * SR)),
        "speed_1.1 (undo)":   undone(lambda y: S.speed(y, 1.1), 1 / 1.1, 12 * math.log2(1.1)),
        "pitch_+1st (undo)":  undone(lambda y: S.pitch_shift(y, 1.0), 1.0, 1.0),
        "stretch_1.1 (undo)": undone(lambda y: S.time_stretch(y, 1.1), 1 / 1.1, 0.0),
    }
