"""INN embedding / extraction of one segment (shared with training) and the long-audio embed() / decode()."""
import math

import torch
import torchaudio.functional as AF

from .keys import bits_to_signs, signs_to_bits
from .template import add_template
from .warp_estimator import unwarp


def set_snr(r, x, snr_db, eps=1e-8):
    """Rescale r (B, 1, T) so each clip has 10*log10(P_x / P_r) = snr_db.
    The INN then controls the watermark's shape (where in time/frequency), not its loudness."""
    rms_x = x.pow(2).mean(-1, keepdim=True).sqrt()
    rms_r = r.pow(2).mean(-1, keepdim=True).sqrt()
    return r * (rms_x * 10 ** (-snr_db / 20) / (rms_r + eps))


def message_frames(signs, frames):
    """Bit signs (B, K) -> message m (B, K, frames), the signs repeated over the frames."""
    return signs.float().unsqueeze(-1).expand(-1, -1, frames)


def embed_residual_inn(dac, inn, x, signs):
    """(z_wm, m_out) = INN(z, m); r = DAC.dec(z_wm) - DAC.dec(z). Returns (r, m_out).
    Runs in fp32 with TF32 off: the INN must stay exactly invertible and the decodes must cancel."""
    T = x.shape[-1]
    no_tf32 = lambda: torch.backends.cudnn.flags(enabled=True, allow_tf32=False)
    with torch.no_grad(), no_tf32():
        z = dac.encode(x)
        base = dac.decode(z, T)
    with no_tf32():
        z_wm, m_out = inn(z, message_frames(signs, z.shape[-1]))
        return dac.decode(z_wm, T) - base, m_out


def extract_scores_inn(dac, inn, y):
    """s = mean over time of m_hat, with (_, m_hat) = INN.inverse(DAC.enc(y), 0). y (B, 1, T) -> (B, K)."""
    with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
        z = dac.encode(y)
        _, m_hat = inn.inverse(z, z.new_zeros(z.shape[0], inn.msg_ch, z.shape[-1]))
    return m_hat.mean(dim=-1)


class Watermarker:
    def __init__(self, dac, inn, g, cfg, device="cuda"):
        self.dac, self.f, self.g = dac, inn, g
        self.cfg, self.device = cfg, device
        self.sr = cfg.audio.sample_rate
        self.L = cfg.audio.segment

    def _to_16k(self, audio, sr):
        audio = torch.as_tensor(audio, dtype=torch.float32).reshape(-1)
        if sr != self.sr:
            audio = AF.resample(audio, sr, self.sr)
        return audio.to(self.device)

    @torch.no_grad()
    def embed(self, audio, sr, bits, xfade_ms=10, chunk=16):
        """audio (T,) at `sr`, bits (16,) of 0/1 -> watermarked audio (T',) at 16 kHz."""
        x = self._to_16k(audio, sr)
        T, L = len(x), self.L
        X = int(self.sr * xfade_ms / 1000)
        hop = L - X
        n_seg = max(1, math.ceil((T - X) / hop))
        x_pad = torch.nn.functional.pad(x, (0, n_seg * hop + X - T))

        signs = bits_to_signs(torch.as_tensor(bits, device=self.device))[None].expand(n_seg, -1)
        segs = torch.stack([x_pad[t * hop: t * hop + L] for t in range(n_seg)])[:, None]
        r = torch.cat([embed_residual_inn(self.dac, self.f, segs[i:i + chunk], signs[i:i + chunk])[0]
                       for i in range(0, n_seg, chunk)])                          # (n_seg, 1, L)
        if self.cfg.strength.fixed_snr:                                           # final training level
            r = set_snr(r, segs, self.cfg.strength.snr_target)
        r = r[:, 0]                                                               # (n_seg, L)

        # Overlap-add the residuals with a short linear crossfade.
        w = torch.ones(L, device=self.device)
        w[:X] = torch.linspace(0, 1, X, device=self.device)
        w[-X:] = torch.linspace(1, 0, X, device=self.device)
        out, norm = torch.zeros_like(x_pad), torch.zeros_like(x_pad)
        for t in range(n_seg):
            out[t * hop: t * hop + L] += r[t] * w
            norm[t * hop: t * hop + L] += w
        r_full = torch.where(norm > 0, out / norm.clamp(min=1e-8), torch.zeros_like(out))

        x_wm = add_template((x_pad + r_full)[None, None], self.cfg.template, self.sr)
        return x_wm[0, 0, :T].cpu()

    @torch.no_grad()
    def estimate_warp(self, x):
        """Median (tau, pitch) of g over 1 s windows with a 0.5 s hop. x (T,) at 16 kHz."""
        hop = int(self.cfg.decode.warp_hop_s * self.sr)
        log_tau, pitch, _ = self.g(self._windows(x, hop))
        return float(log_tau.median().exp()), float(pitch.median())

    def _windows(self, x, hop):
        x = torch.nn.functional.pad(x, (0, max(0, self.L - len(x))))
        return x.unfold(0, self.L, hop)[:, None]                                 # (W, 1, L)

    @torch.no_grad()
    def decode(self, audio, sr, chunk=32):
        """audio (T,) at `sr` -> (bits (16,), confidence)."""
        x = self._to_16k(audio, sr)

        # 1) estimate and undo the warp
        if self.g is not None:
            tau, pitch = self.estimate_warp(x)
            x = unwarp(x[None, None], [tau], [pitch], round(len(x) / tau),
                       self.cfg.warp.undo_snap, self.cfg.warp.pitch_snap)[0, 0]

        # 2) per-window scores (W, K) from the INN inverse
        wins = self._windows(x, int(self.sr * self.cfg.decode.hop_ms / 1000))
        s = torch.cat([extract_scores_inn(self.dac, self.f, wins[i:i + chunk]) for i in range(0, len(wins), chunk)])
        conf = s.abs().sum(-1)

        # 3) keep the most confident windows and soft-combine their scores
        top = conf.topk(min(self.cfg.decode.top_k, len(conf))).indices
        S = s[top].sum(0)
        return signs_to_bits(S).cpu(), float(conf[top].mean())
