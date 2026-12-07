"""Make train / val / test lists for LibriSpeech, FMA-medium and VoxPopuli.

    python scripts/make_splits.py --root ~/Dataset --out data/splits

  LibriSpeech (train-clean-100): split by speaker, ~80/10/10, gender-balanced.
  FMA medium:                    FMA's official split (artist-disjoint), from fma_metadata/tracks.csv.
  VoxPopuli (unlabelled, raw):   English channel only. Each sitting goes to one split (by a hash of
                                 its session id, so re-running after more downloads is stable).
                                 Sittings are cut into 10-min chunks and chunks are taken evenly
                                 across a split's sittings until its hour budget (--vp_hours).

Writes <out>/{train,val,test}.tsv with columns: path, domain, start_s, duration_s, group
(an entry is the region [start_s, start_s + duration_s] of the file).
"""
import argparse
import csv
import hashlib
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import soundfile as sf

SPLITS = ("train", "val", "test")


def duration(path):
    try:
        return sf.info(str(path)).duration
    except Exception:
        return None


def librispeech(root):
    root = Path(root) / "LibriSpeech"
    gender = {}
    for line in (root / "SPEAKERS.TXT").read_text().splitlines():
        cols = [c.strip() for c in line.split("|")]
        if not line.startswith(";") and len(cols) >= 3 and cols[2] == "train-clean-100":
            gender[cols[0]] = cols[1]

    split_of = {}
    for g in ("F", "M"):                                       # gender-balanced speaker split
        spk = sorted(s for s, x in gender.items() if x == g)
        random.Random(0).shuffle(spk)
        n = round(0.1 * len(spk))
        for i, s in enumerate(spk):
            split_of[s] = "val" if i < n else "test" if i < 2 * n else "train"

    rows = []
    for p in sorted((root / "train-clean-100").rglob("*.flac")):
        spk = p.relative_to(root / "train-clean-100").parts[0]
        rows.append((split_of[spk], p, "speech_ls", f"spk{spk}", 0.0, None))
    return rows


def fma(root):
    root = Path(root)
    with open(root / "fma_metadata" / "tracks.csv", newline="") as f:
        reader = csv.reader(f)
        top, sub = next(reader), next(reader)
        next(reader)                                           # "track_id" row
        cols, last = {}, ""
        for i, (a, b) in enumerate(zip(top, sub)):
            last = a or last
            cols[(last, b)] = i
        i_subset, i_split, i_artist = cols[("set", "subset")], cols[("set", "split")], cols[("artist", "id")]
        meta = {int(r[0]): r for r in reader if r and r[i_subset] in ("small", "medium")}

    name = {"training": "train", "validation": "val", "test": "test"}
    rows = []
    for tid, r in sorted(meta.items()):
        p = root / "fma_medium" / f"{tid:06d}"[:3] / f"{tid:06d}.mp3"
        rows.append((name[r[i_split]], p, "music", f"artist{r[i_artist]}", 0.0, None))
    return rows


def voxpopuli(root, lang, hours, chunk_s=600.0):
    files = sorted((Path(root) / "voxpopuli" / "DATA").rglob(f"*_{lang}.ogg"))
    by_split = {s: [] for s in SPLITS}
    for p, d in zip(files, ThreadPoolExecutor(16).map(duration, files)):
        m = re.match(r"(\d{8}-\d{4}-[A-Z]+)", p.name)          # session id, e.g. 20190715-0900-PLENARY
        if not m or not d:
            continue
        h = int(hashlib.md5(m.group(1).encode()).hexdigest(), 16) % 10
        by_split["val" if h == 0 else "test" if h == 1 else "train"].append((p, m.group(1), d))

    rng = random.Random(0)
    rows = []
    for split, sessions in by_split.items():
        # chunk start times per sitting, in random order
        queues = []
        for p, session, d in sessions:
            starts = [i * chunk_s for i in range(int(d // chunk_s))] or ([0.0] if d >= 60 else [])
            rng.shuffle(starts)
            queues.append([(p, session, s, min(chunk_s, d - s)) for s in starts])
        rng.shuffle(queues)
        budget, total = hours[split] * 3600, 0.0
        while total < budget and any(queues):                  # round-robin over sittings
            for q in queues:
                if q and total < budget:
                    p, session, s, length = q.pop()
                    rows.append((split, p, "speech_vp", session, s, length))
                    total += length
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path.home() / "Dataset"))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "data" / "splits"))
    ap.add_argument("--vp_lang", default="en")
    ap.add_argument("--vp_hours", type=float, nargs=3, default=[100, 10, 10], metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--min_seconds", type=float, default=1.0)
    args = ap.parse_args()

    rows = librispeech(args.root) + fma(args.root)
    with ThreadPoolExecutor(32) as pool:                       # file durations (first read is slow)
        durs = list(pool.map(duration, [r[1] for r in rows]))
    rows = [r[:5] + (d,) for r, d in zip(rows, durs)]
    rows += voxpopuli(args.root, args.vp_lang, dict(zip(SPLITS, args.vp_hours)))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = {s: open(out / f"{s}.tsv", "w") for s in SPLITS}
    for f in files.values():
        f.write("path\tdomain\tstart_s\tduration_s\tgroup\n")
    stats, bad = {}, []
    for split, path, domain, group, start, d in rows:
        if d is None or d < args.min_seconds:
            bad.append(path)
            continue
        files[split].write(f"{path}\t{domain}\t{start:.2f}\t{d:.2f}\t{group}\n")
        st = stats.setdefault((domain, split), [0, 0.0, set()])
        st[0], st[1] = st[0] + 1, st[1] + d
        st[2].add(group)
    for f in files.values():
        f.close()

    lines = [f"{'domain':<10} {'split':<6} {'entries':>8} {'hours':>8} {'groups':>7}"]
    for domain in ("speech_ls", "music", "speech_vp"):
        for split in SPLITS:
            n, d, g = stats.get((domain, split), [0, 0.0, set()])
            lines.append(f"{domain:<10} {split:<6} {n:>8} {d / 3600:>8.1f} {len(g):>7}")
    for split in SPLITS:
        d = sum(v[1] for (_, s), v in stats.items() if s == split)
        lines.append(f"{'ALL':<10} {split:<6} {'':>8} {d / 3600:>8.1f}")
    lines.append(f"skipped (unreadable or < {args.min_seconds}s): {len(bad)}")
    lines += [f"  {p}" for p in bad[:20]]
    summary = "\n".join(lines)
    (out / "summary.txt").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
