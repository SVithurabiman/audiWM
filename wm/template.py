"""Optional hand-designed cue: pilot tones switched on/off in a fixed rhythm."""
import math

import torch
import torch.nn.functional as F


def template_signal(length, freqs, pattern, slot_ms=100, fade_ms=10, sample_rate=16000, offset=0):
    """Unit-RMS template of `length` samples. `offset` = start position (samples) inside the pattern."""
    t = (torch.arange(length) + offset) / sample_rate
    tones = sum(torch.sin(2 * math.pi * f * t) for f in freqs)

    slot = int(sample_rate * slot_ms / 1000)
    pattern = torch.tensor(pattern, dtype=torch.float32)
    idx = ((torch.arange(length) + offset) // slot) % len(pattern)
    gate = pattern[idx]

    fade = int(sample_rate * fade_ms / 1000)            # smooth the on/off edges
    if fade > 1:
        kernel = torch.ones(1, 1, fade) / fade
        gate = F.conv1d(gate.view(1, 1, -1), kernel, padding=fade // 2)[0, 0, :length]

    sig = tones * gate
    return sig / sig.pow(2).mean().sqrt().clamp(min=1e-8)


def add_template(x, cfg, sample_rate=16000, offset=0):
    """x (B, 1, T). Adds the template `level_db` below each clip's RMS."""
    if not cfg.enabled:
        return x
    T = x.shape[-1]
    tpl = template_signal(T, cfg.freqs, cfg.pattern, cfg.slot_ms, cfg.fade_ms, sample_rate, offset).to(x)
    rms = x.detach().pow(2).mean(dim=-1, keepdim=True).sqrt()
    return x + tpl * rms * 10 ** (cfg.level_db / 20)
