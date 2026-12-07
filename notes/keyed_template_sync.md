# Design note: private watermark with an n-bit key that builds the sync template

## Goal and setting
- **Purpose: copyright protection** (ownership claims, takedowns, disputes, leak tracing). Verification is done by the
  owner or a trusted verifier holding the key.

## Current system (context)
- 16-bit payload, 16 kHz, 1 s segments, frozen DAC-16kHz codec.
- Embedder: an INN (8 affine coupling blocks) on (DAC latent z, message m). Embed: (z_wm, m_out) = INN(z, m);
  decode: m_hat = INN.inverse(DAC.encode(audio), 0). The INN itself has no key (anyone with the model can read the bits).
- Desync (speed / pitch / time stretch) handled before decoding:
  1. **Warp estimator g** (learned CNN on a CQT) predicts time factor tau and pitch shift p - blind guessing.
  2. **Unwarp** (fixed DSP): resampling + phase-vocoder stretch with g's (tau, p).
- **Template**: 3 fixed pilot tones (1.5 / 2.4 / 3.6 kHz), on/off in a fixed 100 ms rhythm, -30 dB. Not keyed;
  helps g only implicitly.
- Measured weak spots: with the **exact** warp factors, the unwarp round trip still costs accuracy (untrained INN,
  25 dB): speed 1.1x -> 0.84, pitch +1 st -> 0.70, stretch 1.1x -> 0.61 (clean 1.00).

## The change: the key is an n-bit string that builds the template
- **Key** = n bits (0/1), e.g. n = 64-128, generated per owner (or per customer / batch).
- The key bits act as an **operator that constructs the template**:
  - which time slots are on/off (pseudo-random rhythm, much longer than 10 slots),
  - which tone / frequency band is used per slot (frequency hopping within a robust band, ~1-4 kHz),
  - sign / phase flips per slot.
- **Constructed** (deterministic function of the key bits): reproducible, analysable, no training. First choice.
- **Learned** (option): a small generator maps the key bits to a template waveform, trained jointly with the
  matching for inaudibility and robustness. Must generalise to unseen keys (a known hard problem - try after the
  constructed version).

## How the decoder uses it (key holder only)
1. **Rebuild** the exact reference template from the key.
2. **Sync by template matching**: search a grid of warps (tau in 0.75-1.33, p in +-4 semitones), warp the reference,
   correlate with the received audio (e.g. CQT / spectrogram or onset envelope of the rhythm); the best match gives
   (tau, p). Matched filtering, cheap with FFTs. Can refine g's coarse estimate or replace g.
3. **Verify**: the correlation peak vs a calibrated threshold = "this audio carries *my* watermark".
4. **Undo** the warp, optionally **subtract** the (now known, aligned) template, then **decode** the payload with the INN.


## Things to watch
- Stationary tones are visible in a spectrogram even without the key -> long pseudo-random rhythm + hopping.
- The template must survive attacks (lowpass / bandpass / neural codecs can remove high tones) -> robust band.
- Rhythm length vs precision: 1 s with 100 ms slots is coarse; use longer patterns / several seconds.
- Template matching fixes the **estimate**, not the **undo**: the phase-vocoder round trip still costs accuracy
  even with perfect factors (needs a better undo, or a watermark trained to survive it).
- Audibility: the template is outside the quality losses; its level (-30 dB) sets audibility. With the watermark at
  30 dB SNR the template is as loud as the watermark.
- Detection threshold: calibrate on unwatermarked audio and wrong keys for a target false-positive rate.
