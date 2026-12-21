"""Body movement for Bori Baba's still image (no AI video): a 2.5D puppet made of smooth
displacement fields over the master image.

Parts (positions in character/baba.yaml -> motion, sizes in brand/theme.yaml -> motion):
  sway        the whole seated body leans slowly around the base
  breath      chest, shoulders and head rise and fall
  tilt        the head tilts around the neck: a different side each line, straight on punchlines
  nod         the head dips and comes back on the padlock line and on the punchline, and
              bobs a little with the voice
  left/right  hands lift off the knees: small taps on the beats of speech, a bigger lift on
              the padlock line (right) and the punchline (both)

Each part is a unit field (dx, dy) at quarter canvas resolution; a frame's field is the
weighted sum. Fields are masked to the figure, so the background never moves.
"""
import math

import cv2
import numpy as np

Q = 4   # fields live at 1/4 canvas resolution


def _pulse(x, dur):
    """0 -> 1 -> 0 over dur seconds (smooth)."""
    if x < 0 or x > dur:
        return 0.0
    return math.sin(math.pi * x / dur) ** 2


def _lift(x, up=0.22, hold=0.30, down=0.45):
    """Raise, hold, lower (0..1)."""
    if x < 0:
        return 0.0
    if x < up:
        return math.sin(0.5 * math.pi * x / up) ** 2
    if x < up + hold:
        return 1.0
    x -= up + hold
    return math.cos(0.5 * math.pi * min(x / down, 1)) ** 2 if x < down else 0.0


class Motion:
    def __init__(self, ch, th, canvas_size, iy):
        self.m, self.amp = ch['motion'], th['motion']
        W, H = canvas_size
        w, h = W // Q, H // Q
        Y, X = np.mgrid[0:h, 0:w].astype(np.float32) * Q
        Ym = Y - iy                                    # master coordinates
        m = self.m
        # figure mask (feathered polygon)
        poly = np.array([[x / Q, (y + iy) / Q] for x, y in m['figure']], np.int32)
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [poly], 255)
        mask = cv2.GaussianBlur(mask.astype(np.float32) / 255, (0, 0), m.get('feather', 40) / Q)
        rad = math.pi / 180
        bx, by = m['base']
        nx, ny = m['neck']
        hc, hr = m['head']['center'], m['head']['radius']
        # head weight: inside the hood, fading out below the neck
        hd = ((X - hc[0]) / hr[0]) ** 2 + ((Ym - hc[1]) / hr[1]) ** 2
        head = np.clip(1.4 - hd, 0, 1) * np.clip((ny + 60 - Ym) / 120, 0, 1)
        head = cv2.GaussianBlur(head.astype(np.float32), (0, 0), 6) * mask
        top_y = m.get('top_y', 0)
        rise = np.clip((by - Ym) / (by - top_y), 0, 1)
        self.basis = {
            'sway': np.stack([-(Ym - by) * rad * mask, (X - bx) * rad * mask], -1),
            'breath': np.stack([np.zeros_like(X), -rise * mask], -1),
            'tilt': np.stack([-(Ym - ny) * rad * head, (X - nx) * rad * head], -1),
            'nod': np.stack([np.zeros_like(X), head], -1),
        }
        for side in ('left', 'right'):
            hcx, hcy = m['hands'][side]['center']
            s = m['hands'][side]['radius'] / 1.5
            wgt = np.exp(-((X - hcx) ** 2 + (Ym - hcy) ** 2) / (2 * s * s)) * mask
            self.basis[side] = np.stack([np.zeros_like(X), -wgt], -1)
        self.basis = {k: v.astype(np.float32) for k, v in self.basis.items()}
        self.plan = None

    # ---- the performance, from the reel's timing
    def make_plan(self, times, words, punches, locks, voice, sr, fps, n_frames):
        a = self.amp
        beats = []
        for (t0, t1), wt in zip(times, words):
            last = -9.0
            for j, (ws, we, w) in enumerate(wt):
                prev_gap = ws - wt[j - 1][1] if j else 9
                prev_p = wt[j - 1][2].endswith(tuple(',.?!।…')) if j else True
                if (prev_gap > 0.12 or prev_p or ws - last > 2.2) and ws - last > 1.1:
                    beats.append(ws); last = ws
        # voice envelope -> head bob (fast minus slow)
        hop = sr // fps
        rms = np.array([np.sqrt(np.mean(voice[i * hop:(i + 1) * hop] ** 2) + 1e-12) for i in range(n_frames)])
        rms /= np.percentile(rms[rms > 0], 95) + 1e-9
        fast = np.convolve(rms, np.ones(4) / 4, 'same')
        slow = np.convolve(rms, np.ones(18) / 18, 'same')
        bob = np.clip(fast - slow, -1, 1)
        line_tilt = []
        punch_lines = {i for i, (t0, t1) in enumerate(times) for tp in punches if t0 - 0.1 <= tp <= t1 + 0.1}
        for i in range(len(times)):
            line_tilt.append(0.0 if i in punch_lines else a['head_tilt_deg'] * (1 if i % 2 == 0 else -1) * (0.6 if i == 0 else 1))
        self.plan = dict(beats=beats, bob=bob, times=times, tilt=line_tilt, punches=punches, locks=locks)

    def amplitudes(self, t, f):
        a, p = self.amp, self.plan
        out = {}
        out['sway'] = a['sway_deg'] * (0.7 * math.sin(2 * math.pi * t / 6.4) + 0.3 * math.sin(2 * math.pi * t / 2.9 + 1.3))
        out['breath'] = a['breath_px'] * (0.5 - 0.5 * math.cos(2 * math.pi * t / a.get('breath_period', 3.8)))
        # tilt: ease toward each line's side; idle drift on top
        tilt, prev = 0.0, 0.0
        for (t0, t1), tg in zip(p['times'], p['tilt']):
            if t >= t0 - 0.15:
                k = min(max((t - (t0 - 0.15)) / 0.5, 0), 1)
                k = k * k * (3 - 2 * k)
                tilt = prev + (tg - prev) * k
                prev = tg
        out['tilt'] = tilt + 0.3 * math.sin(2 * math.pi * t / 5.1)
        nod = a['speech_bob_px'] * float(p['bob'][min(f, len(p['bob']) - 1)])
        for te in p['locks']:
            nod += a['head_nod_px'] * 0.7 * _pulse(t - te + 0.05, 0.5)
        for te in p['punches']:
            nod += a['head_nod_px'] * _pulse(t - te + 0.08, 0.6)
        out['nod'] = nod
        left = right = 0.0
        for k, tb in enumerate(p['beats']):
            v = a['hand_tap_px'] * _pulse(t - tb + 0.05, 0.42)
            if k % 3 == 2:
                right += v
            else:
                left += v
        for te in p['locks']:
            right += a['hand_raise_px'] * _lift(t - te + 0.25)
        for te in p['punches']:
            right += a['hand_raise_px'] * 0.8 * _lift(t - te + 0.1, 0.18, 0.25, 0.5)
            left += a['hand_raise_px'] * 0.5 * _lift(t - te + 0.05, 0.18, 0.2, 0.5)
        out['left'], out['right'] = left, right
        return out

    def field(self, amps):
        d = None
        for k, v in amps.items():
            if v:
                d = self.basis[k] * v if d is None else cv2.scaleAdd(self.basis[k], float(v), d)
        return d if d is not None else np.zeros_like(self.basis['sway'])

    def at(self, d, x, y):
        """Displacement (dx, dy) at canvas point (x, y)."""
        h, w = d.shape[:2]
        i, j = int(min(max(y / Q, 0), h - 1)), int(min(max(x / Q, 0), w - 1))
        return float(d[i, j, 0]), float(d[i, j, 1])
