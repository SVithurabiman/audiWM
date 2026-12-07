"""Audio clips for training: random 1 s mono crops at 16 kHz, from a split list or a folder."""
import csv
import random
from itertools import accumulate
from pathlib import Path

import soundfile as sf
import torch
import torchaudio.functional as AF
from torch.utils.data import Dataset

EXTS = {".wav", ".flac", ".mp3", ".ogg"}


def list_audio(folder):
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in EXTS)


def read_split(source):
    """Rows (path, domain, start_s, duration_s) from a make_splits.py .tsv, or from a folder of
    audio (domain "all", whole files). An entry is the region [start_s, start_s + duration_s]."""
    if str(source).endswith(".tsv"):
        with open(source, newline="") as f:
            return [(r["path"], r["domain"], float(r.get("start_s", 0)), float(r["duration_s"]))
                    for r in csv.DictReader(f, delimiter="\t")]
    return [(str(p), "all", 0.0, sf.info(str(p)).duration) for p in list_audio(source)]


def load_audio(path, sample_rate=16000, start_s=0.0, dur_s=None):
    """Load a mono float tensor (T,) at `sample_rate`. Optionally only a part of the file."""
    info = sf.info(str(path))
    start = int(start_s * info.samplerate)
    stop = None if dur_s is None else start + int(dur_s * info.samplerate)
    wav, sr = sf.read(str(path), start=start, stop=stop, dtype="float32", always_2d=True)
    wav = torch.from_numpy(wav).mean(dim=1)
    if sr != sample_rate:
        wav = AF.resample(wav, sr, sample_rate)
    return wav


class AudioClips(Dataset):
    """Pick a domain by `domain_weights`, then a file in it with probability proportional to
    its duration, then a random 1 s crop (near-silent crops are skipped)."""

    def __init__(self, source, segment=16000, sample_rate=16000, domain_weights=None, length=100_000):
        by_domain = {}
        for path, domain, start, dur in read_split(source):
            by_domain.setdefault(domain, []).append((path, start, dur))
        assert by_domain, f"no audio in {source}"
        weights = dict(domain_weights or {})
        self.domains = [d for d in by_domain if weights.get(d, 1.0) > 0]
        self.domain_w = [weights.get(d, 1.0) for d in self.domains]
        self.files = {d: by_domain[d] for d in self.domains}
        self.cum = {d: list(accumulate(dur for _, _, dur in self.files[d])) for d in self.domains}
        self.segment, self.sr, self.length = segment, sample_rate, length

    def __len__(self):
        return self.length                       # random crops: the epoch length is arbitrary

    def __getitem__(self, _):
        seg_s = self.segment / self.sr
        wav = torch.zeros(self.segment)
        for _ in range(20):                      # skip near-silent crops and unreadable files
            d = random.choices(self.domains, self.domain_w)[0]
            path, start, dur = random.choices(self.files[d], cum_weights=self.cum[d])[0]
            offset = start + random.uniform(0, max(0.0, dur - seg_s))
            try:
                wav = load_audio(path, self.sr, offset, seg_s + 0.05)[: self.segment]
            except Exception as e:               # e.g. a badly corrupted MP3 in FMA
                print(f"[AudioClips] skipping unreadable crop of {path}: {type(e).__name__}", flush=True)
                continue
            wav = torch.nn.functional.pad(wav, (0, self.segment - len(wav)))
            if wav.pow(2).mean().sqrt() > 1e-3:
                break
        return wav[None]                         # (1, T)
