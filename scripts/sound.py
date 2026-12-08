"""sound.py - synthesized soft SFX and a generative, rights-free music bed.

Everything is synthesized here with numpy, so the result carries no
third-party copyright. Original code for mapcraft.

Audio rules baked in (user's standing preference for his videos):
  - no heavy beat, no "breathing" pads that pump, no falling-pitch pops,
    no repeated whooshes
  - small sounds stay: paper, taps, marker scribbles - kept soft
  - the bed sits under the voice and ducks when the voice speaks
"""
import math
import struct
import wave

import numpy as np

SR = 44100


# ------------------------------------------------------------------ utils
def _env(n, a, d, shape=3.0):
    t = np.arange(n) / SR
    env = np.minimum(1.0, t / max(a, 1e-4))
    env *= np.exp(-shape * t / max(d, 1e-4))
    return env.astype(np.float32)


def _adsr(n, a=0.02, r=0.3, sustain=0.7):
    t = np.arange(n) / SR
    env = np.minimum(1.0, t / max(a, 1e-4))
    rel = np.clip((t[-1] - t) / max(r, 1e-4), 0, 1)
    env *= np.maximum(sustain * np.ones_like(t), np.minimum(1.0, rel / max(1 - sustain, .01)))
    env *= np.clip((t[-1] - t) / max(r, 1e-4), 0, 1)
    return env.astype(np.float32)


def note(freq, dur, kind="sine", bright=0.0, n=None):
    """One soft note: fundamental + gentle harmonics."""
    if n is None:
        n = int(SR * dur)
    t = np.arange(n) / SR
    sig = np.sin(2 * np.pi * freq * t)
    sig += 0.30 * np.sin(2 * np.pi * freq * 2 * t)
    sig += 0.12 * np.sin(2 * np.pi * freq * 3 * t)
    if bright > 0:
        sig += bright * 0.10 * np.sin(2 * np.pi * freq * 4.01 * t)
    return (sig / 1.5).astype(np.float32)


def lowpass(x, alpha):
    """One-pole lowpass."""
    y = np.empty_like(x)
    acc = 0.0
    for i in range(len(x)):
        acc += alpha * (x[i] - acc)
        y[i] = acc
    return y


def lowpass_fft(x, cutoff_hz):
    """Zero-phase-ish brickwall via FFT (fast, fine for offline)."""
    X = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(len(x), 1 / SR)
    X[freqs > cutoff_hz] = 0
    return np.fft.irfft(X, len(x)).astype(np.float32)


def delay(x, time_s=0.32, feedback=0.28, mix=0.25):
    """Simple echo."""
    d = int(SR * time_s)
    out = x.copy()
    taps = x.copy()
    for _ in range(3):
        taps = np.roll(taps, d) * feedback
        taps[:d] = 0
        out += taps * mix
    return out.astype(np.float32)


# ------------------------------------------------------------------ SFX
def sfx(kind, gain=1.0, rng=None):
    """Soft one-shot sounds. All short, muffled, low level."""
    rng = rng or np.random.default_rng(4)
    if kind == "paper":      # paper rustle: filtered noise swish
        n = int(SR * 0.28)
        x = rng.normal(0, 1, n).astype(np.float32)
        x = lowpass_fft(x, 3800)
        x *= _env(n, 0.02, 0.22, 4.0)
        return x * 0.30 * gain
    if kind == "tap":        # soft muted thump
        n = int(SR * 0.18)
        t = np.arange(n) / SR
        f = 150 - 70 * t / 0.18
        x = np.sin(2 * np.pi * f * t).astype(np.float32)
        x = lowpass_fft(x, 900)
        x *= _env(n, 0.004, 0.12, 5.0)
        return x * 0.5 * gain
    if kind == "mark":       # marker scribble
        n = int(SR * 0.22)
        x = rng.normal(0, 1, n).astype(np.float32)
        X = np.fft.rfft(x)
        fr = np.fft.rfftfreq(n, 1 / SR)
        X[(fr < 900) | (fr > 2600)] = 0
        x = np.fft.irfft(X, n).astype(np.float32)
        x *= _env(n, 0.03, 0.16, 3.0)
        return x * 0.22 * gain
    if kind == "swipe":      # paint swipe, soft
        n = int(SR * 0.30)
        x = rng.normal(0, 1, n).astype(np.float32)
        x = lowpass_fft(x, 2000)
        x *= _env(n, 0.06, 0.24, 3.0)
        return x * 0.25 * gain
    raise ValueError(kind)


# ------------------------------------------------------------- music bed
CHORD_SETS = {
    "warm":   [("Am", [220.0, 261.63, 329.63]), ("F", [174.61, 220.0, 261.63]),
               ("C", [130.81, 164.81, 196.0]), ("G", [196.0, 246.94, 293.66])],
    "bright": [("C", [261.63, 329.63, 392.0]), ("G", [196.0, 246.94, 293.66]),
               ("Am", [220.0, 261.63, 329.63]), ("F", [174.61, 220.0, 261.63])],
    "calm":   [("F", [174.61, 220.0, 261.63]), ("C", [196.0, 261.63, 329.63]),
               ("Dm", [220.0, 293.66, 349.23]), ("Bb", [233.08, 293.66, 349.23])],
}


def bed(duration, bpm=88, style="warm", seed_n=9, level=0.30):
    """Generative loop: soft pad + root bass + short arps + light shaker.

    Steady level on purpose: no pumping, no heavy beat (user's rule).
    """
    rng = np.random.default_rng(seed_n)
    n = int(SR * duration)
    out = np.zeros(n, np.float32)
    beat = 60.0 / bpm
    bar = beat * 4
    chords = CHORD_SETS[style]
    pent = [220.0, 261.63, 293.66, 329.63, 392.0, 440.0, 523.25]

    t_all = np.arange(n) / SR
    n_bars = int(math.ceil(duration / bar))
    for bi in range(n_bars):
        name, freqs = chords[bi % len(chords)]
        s0 = int(bi * bar * SR)
        s1 = min(n, int((bi + 1) * bar * SR))
        seg = np.arange(s1 - s0) / SR
        # pad: chord tones with slow attack, constant sustain (no swelling)
        seglen = s1 - s0
        pad = np.zeros(seglen, np.float32)
        for f in freqs:
            pad += note(f, seglen / SR, n=seglen)
        pad *= np.minimum(1.0, seg / 0.6)          # slow fade-in only
        pad *= np.clip(((s1 - s0) / SR - seg) / 0.4, 0, 1)
        out[s0:s1] += pad * 0.16
        # bass: root one octave down, soft pulse each bar
        bass = note(freqs[0] / 2, seglen / SR, n=seglen)
        bass *= _adsr(seglen, a=0.03, r=0.5, sustain=0.55)
        out[s0:s1] += bass * 0.20
        # arpeggio: short plucks on 8ths, sparse
        for k in range(8):
            if rng.random() < 0.35:
                continue
            at = s0 + int(k * (bar / 8) * SR)
            if at >= n:
                continue
            f = pent[rng.integers(0, len(pent))]
            pl = note(f, 0.22, bright=0.6) * _env(int(SR * 0.22), 0.005, 0.16, 5)
            e = min(n, at + len(pl))
            out[at:e] += pl[:e - at] * 0.10
        # shaker: very light noise tick on offbeats
        for k in range(4):
            at = s0 + int((k + 0.5) * beat * SR)
            if at >= n:
                continue
            L = int(SR * 0.05)
            tick = rng.normal(0, 1, L).astype(np.float32)
            X = np.fft.rfft(tick)
            fr = np.fft.rfftfreq(L, 1 / SR)
            X[fr < 5000] = 0
            tick = np.fft.irfft(X, L)
            tick *= _env(L, 0.004, 0.04, 6)
            e = min(n, at + L)
            out[at:e] += tick[:e - at] * 0.05

    out = delay(out, time_s=beat * 0.75, feedback=0.22, mix=0.18)
    # overall fades
    fi = int(SR * 1.5)
    fo = int(SR * 3.0)
    out[:fi] *= np.linspace(0, 1, fi)
    out[-fo:] *= np.linspace(1, 0, fo)
    peak = np.max(np.abs(out)) or 1.0
    return (out / peak * level).astype(np.float32)


# ------------------------------------------------------------------ mix
def read_wav(path):
    """Read a mono/stereo 16-bit wav via ffmpeg-free stdlib; else use ffmpeg."""
    import subprocess
    import tempfile
    import os
    try:
        with wave.open(path, "rb") as w:
            ch, sw, fr, nf = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
            raw = w.readframes(nf)
        x = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
        if ch == 2:
            x = x.reshape(-1, 2).mean(axis=1)
        if fr != SR:
            x = resample(x, fr, SR)
        return x
    except Exception:
        tmp = tempfile.mktemp(suffix=".wav")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", path,
                        "-ar", str(SR), "-ac", "1", tmp], check=True)
        x = read_wav(tmp)
        os.unlink(tmp)
        return x


def resample(x, sr0, sr1):
    n1 = int(len(x) * sr1 / sr0)
    return np.interp(np.linspace(0, len(x) - 1, n1), np.arange(len(x)), x).astype(np.float32)


def write_wav(path, x):
    x = np.clip(x, -1, 1)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((x * 32767).astype(np.int16).tobytes())


def duck_amount(voice, thresh=0.02, depth=0.55):
    """Smooth ducking envelope from the voice level (0 = voice silent)."""
    v = np.abs(voice)
    win = int(SR * 0.05)
    env = np.convolve(v, np.ones(win) / win, mode="same")
    gate = np.clip((env - thresh) / thresh, 0, 1)
    # smooth attack/release
    out = np.empty_like(gate)
    acc = 0.0
    for i, g in enumerate(gate):
        a = 0.35 if g > acc else 0.002
        acc += a * (g - acc)
        out[i] = acc
    return 1.0 - depth * out


def mix(voice, music, sfx_events, duration):
    """voice + sfx + music ducked under voice -> float32 mono."""
    n = int(SR * duration)
    out = np.zeros(n, np.float32)
    v = np.zeros(n, np.float32)
    L = min(n, len(voice))
    v[:L] = voice[:L]
    out += v
    for t0, wave_ in sfx_events:
        at = int(t0 * SR)
        e = min(n, at + len(wave_))
        if at < n:
            out[at:e] += wave_[:e - at]
    m = np.zeros(n, np.float32)
    L = min(n, len(music))
    m[:L] = music[:L]
    out += m * duck_amount(v)
    return out
