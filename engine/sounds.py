"""Bori Baba's own sound kit, synthesised from scratch (no licences needed).

    python engine/sounds.py      # (re)writes brand/music/*.wav and brand/sfx/*.wav

Music beds (loopable): drone (default: low, dark, deadpan), hum (lighter, for stories).
Effects: clank (padlock tap), boom (punchline), whoosh (cut), ting (small glint/realisation),
bloom (smooth end-card reveal: a soft air swell into a warm low chord, no hit).
Everything is deterministic (fixed seeds), so re-running gives the same files.
"""
from pathlib import Path
import numpy as np
import soundfile as sf

SR = 44100
ROOT = Path(__file__).resolve().parents[1]


def _env(n, a, d, sr=SR):
    t = np.arange(n) / sr
    return np.minimum(1, t / max(a, 1e-4)) * np.exp(-t / d)


def _lowpass(x, cutoff):
    """One-pole low-pass (cheap, enough for noise colouring)."""
    a = np.exp(-2 * np.pi * cutoff / SR)
    y = np.empty_like(x); acc = 0.0
    for i, v in enumerate(x):
        acc = (1 - a) * v + a * acc; y[i] = acc
    return y


def _norm(x, peak=0.9):
    return x / (np.abs(x).max() + 1e-9) * peak


def drone(seconds=48.0, root=73.42, seed=1):
    """Low two-note drone (root + fifth + octave) with slow breathing and a little air."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR); t = np.arange(n) / SR
    out = np.zeros(n)
    for mult, amp in [(1, 1.0), (1.5, 0.55), (2, 0.35), (3, 0.12), (4, 0.06)]:
        for det in (-0.12, 0.0, 0.13):
            ph = rng.uniform(0, 2 * np.pi)
            out += amp * np.sin(2 * np.pi * (root * mult + det) * t + ph)
    swell = 0.75 + 0.25 * np.sin(2 * np.pi * t / 12.0) * np.sin(2 * np.pi * t / 7.0 + 1)
    out *= swell
    air = _lowpass(rng.standard_normal(n), 900) * (0.5 + 0.5 * np.sin(2 * np.pi * t / 9.0))
    out = _norm(out, 0.7) + _norm(air, 0.12)
    # loop seam: crossfade the last 2 s into the start
    f = int(2 * SR); w = np.linspace(0, 1, f)
    out[:f] = out[:f] * w + out[-f:] * (1 - w)
    out = out[:-f]
    return _norm(out, 0.8)


def hum(seconds=40.0, seed=2):
    """Lighter bed: soft plucked notes over a quiet drone (for Baba Ki Kahaniyan)."""
    rng = np.random.default_rng(seed)
    base = drone(seconds + 2, root=110.0, seed=seed) * 0.6
    n = len(base); out = base.copy()
    notes = [220.0, 246.9, 293.7, 329.6, 392.0]
    step = int(1.5 * SR)
    for k, start in enumerate(range(0, n - step, step)):
        f = notes[rng.integers(len(notes))]
        m = int(1.4 * SR); tt = np.arange(m) / SR
        pl = (np.sin(2 * np.pi * f * tt) + 0.3 * np.sin(4 * np.pi * f * tt)) * _env(m, 0.005, 0.35)
        out[start:start + m] += pl * (0.25 if k % 2 else 0.18)
    return _norm(out, 0.8)


def clank(seed=3):
    """Metal padlock tapped: inharmonic partials, fast decay, a click on top."""
    rng = np.random.default_rng(seed)
    n = int(0.9 * SR); t = np.arange(n) / SR
    out = np.zeros(n)
    for f, a, d in [(612, 1.0, 0.22), (1187, 0.7, 0.16), (1933, 0.5, 0.11), (2861, 0.35, 0.08), (4170, 0.2, 0.05)]:
        out += a * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28)) * np.exp(-t / d)
    click = rng.standard_normal(n) * np.exp(-t / 0.004)
    out = out + 0.6 * click
    # second, softer bounce
    b = int(0.11 * SR)
    out[b:] += 0.35 * out[:n - b]
    return _norm(out, 0.85)


def boom():
    """Punchline boom: falling sine with a little saturation and a soft tail."""
    n = int(1.4 * SR); t = np.arange(n) / SR
    f = 45 + 95 * np.exp(-t / 0.12)
    ph = 2 * np.pi * np.cumsum(f) / SR
    out = np.sin(ph) * _env(n, 0.003, 0.45)
    out = np.tanh(2.2 * out)
    rng = np.random.default_rng(4)
    out += 0.25 * _lowpass(rng.standard_normal(n), 300) * _env(n, 0.002, 0.08)
    return _norm(out, 0.9)


def whoosh():
    rng = np.random.default_rng(5)
    n = int(0.55 * SR); t = np.arange(n) / SR
    x = rng.standard_normal(n)
    sweep = np.sin(np.pi * t / t[-1]) ** 2
    y = _lowpass(x, 2500) - _lowpass(x, 300)
    return _norm(y * sweep, 0.7)


def ting():
    n = int(1.2 * SR); t = np.arange(n) / SR
    out = sum(a * np.sin(2 * np.pi * f * t) * np.exp(-t / d)
              for f, a, d in [(2093, 1.0, 0.35), (3136, 0.4, 0.25), (4186, 0.25, 0.18)])
    return _norm(out, 0.6)


def bloom(seconds=2.8, seed=9):
    """Smooth end-card reveal (Naresh, 22 Dec 2026: the clank "should be smooth"): a soft swell of
    air that rises into a warm, open low chord (D + A, no third), which blooms and fades. No
    transient anywhere: every part fades in and out on smooth curves."""
    from scipy.signal import butter, sosfilt
    rng = np.random.default_rng(seed)
    n = int(seconds * SR); t = np.arange(n) / SR
    land = 0.7                                                    # where the chord arrives (after a long, soft swell)
    air = sosfilt(butter(2, [300, 2200], 'bandpass', fs=SR, output='sos'), rng.standard_normal(n))
    swell = np.where(t < land, (t / land) ** 2.5, np.exp(-(t - land) / 0.3))
    out = 0.22 * _norm(air) * swell
    smooth = lambda x: x * x * (3 - 2 * x)
    a = smooth(np.clip((t - land + 0.1) / 0.35, 0, 1)) * np.exp(-np.clip(t - land, 0, None) / 1.2)
    chord = np.zeros(n)
    for f, amp in [(73.42, 1.0), (110.0, 0.6), (146.83, 0.45), (220.0, 0.18), (293.66, 0.08)]:
        for det in (-0.22, 0.22):                                 # two slightly detuned voices: warmth
            chord += amp * np.sin(2 * np.pi * (f + det) * t + rng.uniform(0, 2 * np.pi))
    out += 0.5 * _norm(chord) * a
    shim = sum(np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) for f in (587.33, 880.0))
    out += 0.04 * shim * smooth(np.clip((t - land) / 0.6, 0, 1)) * np.exp(-np.clip(t - land, 0, None) / 0.9)
    out *= smooth(np.clip((seconds - t) / 0.4, 0, 1))             # soft tail, never cut off
    return _norm(out, 0.8)


def build():
    (ROOT / 'brand' / 'music').mkdir(parents=True, exist_ok=True)
    (ROOT / 'brand' / 'sfx').mkdir(parents=True, exist_ok=True)
    sf.write(ROOT / 'brand/music/drone.wav', drone().astype(np.float32), SR)
    sf.write(ROOT / 'brand/music/hum.wav', hum().astype(np.float32), SR)
    for name, fn in [('clank', clank), ('boom', boom), ('whoosh', whoosh), ('ting', ting), ('bloom', bloom)]:
        sf.write(ROOT / f'brand/sfx/{name}.wav', fn().astype(np.float32), SR)
    print('sound kit written to brand/music and brand/sfx')


if __name__ == '__main__':
    build()
