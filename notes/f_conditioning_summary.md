# Semantic-deflection audio watermark — status and open problem (2026-12-05)

## The system (short)
- Goal: embed a 16-bit ID in audio, robust to codecs (incl. unseen neural codecs), MP3/AAC, noise, filtering, cropping, desync.
- Audio: 16 kHz, 1 s segments. Frozen **DAC-16kHz** (generator) and frozen **MuQ** (`OpenMuQ/MuQ-large-msd-iter`, feature dim F = 1024).
- **Keys:** 16 orthonormal directions `D_k` in MuQ feature space from a seed. Bits → signs `b_k ∈ {−1,+1}`; target vector `u = Σ_k b_k D_k`.
- **Embedding:** `z = DAC.enc(x)`, `δ = f(z, u)`, `r = DAC.dec(z+δ) − DAC.dec(z)`, `x_wm = x + r`.
- **Decoding:** `v = mean_t MuQ(y) − μ`, scores `s_k = <v, D_k>`, `bit_k = 1 if s_k > 0`.
- **Bit loss:** hinge `mean_k max(0, m − b_k s_k)`, margin m = 0.5 (clean-audio score std ≈ 0.23).
- **Watermark level:** `r` is rescaled per clip to a fixed SNR (25 dB in Phase 1, ramping to a target in Phase 2), so f controls the watermark's shape, not its loudness. (Without this, the quality loss shrank `r` to ~90 dB SNR and training collapsed.)
- Quality losses (multi-scale mel + TF-loudness ratio) go through an AudioSeal-style gradient balancer; bit/set/warp losses are a plain weighted sum.
- Training data: LibriSpeech (speaker split), FMA-medium (official artist split), VoxPopuli-en (session split, 100/10/10 h). Total ≈ 346 / 41 / 41 h.

## Current embedder f (~5.65M params)
```
u (1024) → MLP 1024→512→512 → c
z (1024×50) → Conv1d 1024→256 (k=1)
  → 6 × ResBlock [GroupNorm → FiLM(c) → GELU → Conv1d 256→256 k=3, dil 1,2,4,1,2,4] + skip
  → 2 × [Transformer layer (256, 4 heads, ff 512) → FiLM(c)]
  → Conv1d 256→1024 (k=1) → δ
FiLM(c): Linear(c) → per-channel γ, β (zero-initialised); h·(1+γ)+β
```

## Observations from training
- Two 100k-step runs (with / without a key curriculum), batch 32, lr 1e-4, fixed SNR 25 dB:
  clean bit accuracy stayed at **~0.50 for 20k+ steps**; bit loss stuck at ~0.5 (scores ≈ 0).

## Diagnostic tests (8 validation clips, one fixed key, 25 dB, bit loss only)

| Test | What is optimised | Result |
|---|---|---|
| **Upper bound** | δ itself, one free tensor per clip (Adam, lr 1e-2, 500 steps) | **0.94** acc (still rising); `mean b·s` +0.38 |
| **f, fixed bits** | f's weights; same bits every step | **0.92** (lr 1e-4), **1.00** (lr 1e-3) |
| **f, fixed bits → tested on NEW bits** | — | **0.52** at both lrs (chance) |
| **f, random bits every step** | f's weights; new bits each step | **0.56–0.59** after 1000 steps (lr 1e-4); ~0.5 at lr 1e-3 |

Upper bound at 35 dB: 0.79 after 500 steps.

Robustness of the upper-bound watermark (attacks NOT optimised against), 25 dB / 35 dB:
none 0.94/0.78, white noise 0.90/0.73, lowpass 5k 0.85/0.72, resample 8k 0.84/0.69,
MP3 128k 0.91/0.77, AAC 128k 0.89/0.73, **EnCodec 12k 0.64/0.55**.

## Diagnosis
1. The core idea works: MuQ's time-averaged features *can* be moved to carry 16 bits at 25 dB.
2. f has enough capacity and the gradient path works (it fits a fixed batch perfectly).
3. **f does not learn to take the bits from `u`.** With fixed bits it memorises from `z` and ignores `u`;
   with random bits it barely learns. The bottleneck is the **conditioning path**:
   - `u` enters only through FiLM, which is zero-initialised → at the start f's output is identical for every `u`,
     and the gradient to change that is tiny.
   - FiLM only modulates existing features (global per-channel scale/shift); a watermark needs to *inject* a
     message-dependent signal.
   - Nothing forces δ to depend on `u`; f can output `g(z)` alone (the memorising shortcut).

## Why the ideal δ is "Jacobian-transpose times u"
For small changes, `Δv ≈ M(z) δ`, with `M(z)` = MuQ Jacobian × DAC-decoder Jacobian (clip-dependent).
We want to increase `Σ_k b_k s_k = <v, u>`; its change is `<M(z)δ, u> = <δ, M(z)ᵀu>`.
For a fixed size of δ (fixed SNR) this is maximised by **`δ* ∝ M(z)ᵀ u`** (what a gradient step computes).
Properties of δ*:
- **linear in u**: `δ* = Σ_k b_k M(z)ᵀ D_k` — each bit adds its own ± push;
- **odd in u**: `δ*(−u) = −δ*(u)`; `u = 0 → δ* = 0` (no part without the message);
- **clip-dependent** through `M(z)`.

## Proposed fixes (not yet implemented)
1. **Additive message injection (AudioSeal-style), replacing FiLM:** project `u` with a small MLP to the hidden
   width (256), broadcast over time, and *add* it to the hidden features at the input and in each block.
2. **Bilinear output head:** `δ_t = A_t(z) · (W u)`, where `W u` is a learned r-dim code (e.g. r = 64–256) and
   `A_t(z)` is a per-frame 1024×r matrix computed from the audio. This has the same form as `M(z)ᵀ u`:
   δ is linear and odd in `u` for *any* weights, so f cannot ignore `u` (no `z`-only term exists).
   `set_snr(−r) = −set_snr(r)`, so oddness survives the SNR rescaling (to first order through the decoder).
3. Quick fallback: make the current f odd, `δ = h(z,u) − h(z,−u)`, with non-zero FiLM init.

Plan: implement 1 + 2 behind a config switch (`embedder.conditioning: film | additive`), then re-run the
**random-bits test** (f must read `u`); only if accuracy climbs there, start a new long training run.

## Other open points
- Neural codecs are the weakest attack (EnCodec 0.55–0.64 without training against it).
- 35 dB is much harder than 25 dB; a final target around 30 dB may be more realistic.
- Upper-bound and tests are on 8 clips; generalisation across many clips and random keys is untested.
