"""Baba's hall echo, applied locally (free, no extra clip on the ElevenLabs card).

Naresh, 22 Dec 2026: "you gave me four audio samples despite I locked the voice": running an
audio-effects node also shows its dry take, so every take appeared twice. ElevenLabs' hall effect
(environment hall, distance 0.2) is a fixed linear filter, so it was measured once from a dry/echo
pair of the same take (brand/hall_ir.npy, stereo impulse response with a 50 ms lead). Measured from
take 2 of reel 3 it reproduces take 1's ElevenLabs echo with the difference ~30 dB down.

    python engine/hall.py dry.wav out.wav      # mono or stereo dry voice in, stereo hall voice out
"""
import sys
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve

IR = Path(__file__).resolve().parent.parent / 'brand' / 'hall_ir.npy'
LEAD = int(0.05 * 44100)        # samples of pre-ring kept in front of the IR
TAIL = 3.0                      # seconds of echo kept after the dry audio ends


def hall(dry, sr=44100):
    assert sr == 44100, 'resample to 44.1 kHz first'
    if dry.ndim > 1:
        dry = dry.mean(1)
    ir = np.load(IR)
    n = len(dry) + int(TAIL * sr)
    out = np.stack([fftconvolve(dry, ir[c])[LEAD:LEAD + n] for c in range(2)], 1)
    return out


if __name__ == '__main__':
    x, sr = sf.read(sys.argv[1])
    y = hall(x, sr)
    sf.write(sys.argv[2], y, sr)
    print(f'{sys.argv[2]}: {len(y) / sr:.2f} s, peak {20 * np.log10(np.abs(y).max()):.1f} dBFS')
