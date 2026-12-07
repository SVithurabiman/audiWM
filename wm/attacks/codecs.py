"""Codec round trips. Each takes (B, 1, T) at 16 kHz and returns (B, 1, T) at 16 kHz.
Models are loaded lazily and cached. All run without gradients (use STE in training)."""
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import soundfile as sf
import torch
import torchaudio.functional as AF

from .signal import fix_length

SR = 16000
_MODELS = {}


def _cached(name, loader, device):
    if name not in _MODELS:
        _MODELS[name] = loader().eval()
    return _MODELS[name].to(device)


def _round_trip(x, model_sr, fn):
    """Resample to the codec rate, run fn, resample back, keep the length."""
    with torch.no_grad():
        y = fn(AF.resample(x.float(), SR, model_sr))
        y = AF.resample(y.float(), model_sr, SR)
    return fix_length(y, x.shape[-1])


# ---------------------------------------------------------------- ffmpeg codecs

_DELAYS = {}

# ffmpeg from PATH, else the one installed next to the running Python (the conda env's bin/),
# so the codec attacks also work when the env is not activated (e.g. `nohup .../envs/X/bin/python`).
_env_ffmpeg = os.path.join(os.path.dirname(sys.executable), "ffmpeg")
FFMPEG = shutil.which("ffmpeg") or (_env_ffmpeg if os.path.exists(_env_ffmpeg) else "ffmpeg")


def _ffmpeg_one(clip, codec_args, ext):
    """Encode + decode one clip (numpy, 16 kHz). Returns the raw decoded tensor (1, T')."""
    with tempfile.TemporaryDirectory() as d:
        src, enc, dec = (os.path.join(d, n) for n in ("in.wav", f"enc.{ext}", "out.wav"))
        sf.write(src, clip, SR)
        run = lambda *a: subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-threads", "1", *a], check=True)
        run("-i", src, *codec_args, enc)
        run("-i", enc, "-ar", str(SR), "-ac", "1", dec)
        y, _ = sf.read(dec, dtype="float32")
    return torch.from_numpy(y)[None]


def _codec_delay(codec_args, ext):
    """Samples of delay the codec adds (e.g. MP3's 529-sample decoder delay, which ffmpeg
    does not remove). Measured once by cross-correlating a test signal, then cached."""
    key = (tuple(codec_args), ext)
    if key not in _DELAYS:
        g = torch.Generator().manual_seed(0)
        probe = 0.1 * torch.randn(2 * SR, generator=g)
        y = _ffmpeg_one(probe.numpy(), codec_args, ext)[0]
        n = min(len(y), len(probe))
        corr = torch.fft.irfft(torch.fft.rfft(y[:n], 2 * n) * torch.fft.rfft(probe[:n], 2 * n).conj(), 2 * n)
        _DELAYS[key] = int(corr[:SR // 4].argmax())             # search 0 .. 250 ms
    return _DELAYS[key]


def _ffmpeg(x, codec_args, ext, workers=16):
    """Encode/decode each clip with ffmpeg (clips in parallel; ffmpeg runs as separate processes).
    The codec's own delay is removed, so the attack is pure compression, not a time shift."""
    delay = _codec_delay(codec_args, ext)
    clips = [c[0].numpy() for c in x.detach().float().cpu()]
    with ThreadPoolExecutor(min(workers, len(clips))) as pool:
        out = list(pool.map(lambda c: _ffmpeg_one(c, codec_args, ext), clips))
    out = [fix_length(y[:, delay:], x.shape[-1]) for y in out]
    return torch.stack(out).to(x.device)


def mp3(x, bitrate="128k"):
    return _ffmpeg(x, ["-c:a", "libmp3lame", "-b:a", bitrate], "mp3")


def aac(x, bitrate="128k"):
    return _ffmpeg(x, ["-c:a", "aac", "-b:a", bitrate], "m4a")


# ---------------------------------------------------------------- neural codecs (train)

def encodec(x, bandwidth=12.0):
    """EnCodec 24 kHz. 12 kbps = 16 codebooks."""
    from encodec import EncodecModel
    model = _cached("encodec", EncodecModel.encodec_model_24khz, x.device)
    model.set_target_bandwidth(bandwidth)
    return _round_trip(x, 24000, lambda w: model.decode(model.encode(w)))


def dac44(x, n_codebooks=9):
    import dac
    model = _cached("dac44", lambda: dac.DAC.load(dac.utils.download("44khz")), x.device)

    def fn(w):
        z = model.encode(w, n_quantizers=n_codebooks)[0]
        return model.decode(z)
    return _round_trip(x, 44100, fn)


# ---------------------------------------------------------------- neural codecs (held out, eval only)

def mimi(x):
    from transformers import MimiModel
    model = _cached("mimi", lambda: MimiModel.from_pretrained("kyutai/mimi"), x.device)
    return _round_trip(x, 24000, lambda w: model.decode(model.encode(w).audio_codes).audio_values)


def snac(x):
    from snac import SNAC
    model = _cached("snac", lambda: SNAC.from_pretrained("hubertsiuzdak/snac_24khz"), x.device)
    return _round_trip(x, 24000, lambda w: model.decode(model.encode(w)))


def speechtokenizer(x, config, ckpt):
    from speechtokenizer import SpeechTokenizer
    model = _cached("speechtokenizer", lambda: SpeechTokenizer.load_from_checkpoint(config, ckpt), x.device)
    return _round_trip(x, model.sample_rate, lambda w: model.decode(model.encode(w)))


def wavtokenizer(x, config, ckpt):
    from decoder.pretrained import WavTokenizer      # from the WavTokenizer repo
    model = _cached("wavtokenizer", lambda: WavTokenizer.from_pretrained0802(config, ckpt), x.device)

    def fn(w):
        features, _ = model.encode_infer(w[:, 0], bandwidth_id=torch.tensor([0], device=w.device))
        return model.decode(features, bandwidth_id=torch.tensor([0], device=w.device))[:, None]
    return _round_trip(x, 24000, fn)
