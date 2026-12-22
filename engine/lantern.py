"""A softly living lantern flame for avatar reels.

The avatar model animates only Baba, so the painted lantern flame would sit still (Naresh,
22 Dec 2026: "make the lantern flame bit move softly, not too much"). This finds the flame (the
brightest warm blob right of Baba) on the first frame and, on every frame:
  - sways the flame tip a few pixels, anchored at the wick (the base never moves),
  - lets the flame grow and shrink a little in height,
  - flickers the flame's brightness and, more gently, the glow it throws on the glass and rock.
The lantern's wire guard in front of the flame is kept still: it is painted out of a copy before
the warp and put back on top after it. Motion comes only from t (no randomness per frame), so a
re-render gives the same video. Sizes live in brand/theme.yaml -> avatar.lantern.
"""
import numpy as np
import cv2


def _noise(t, seed, freqs):
    """Smooth, deterministic flicker in about -1..1 (sum of slow sines with random phases)."""
    rng = np.random.default_rng(seed)
    ph = rng.uniform(0, 2 * np.pi, len(freqs))
    amp = 1 / np.sqrt(np.arange(1, len(freqs) + 1))
    v = sum(a * np.sin(2 * np.pi * f * t + p) for a, f, p in zip(amp, freqs, ph))
    return float(v / amp.sum())


class LanternFlame:
    def __init__(self, frame, sway_px=3.5, stretch=0.06, flicker=0.06, glow=0.03):
        self.ok = False
        self.k = dict(sway_px=sway_px, stretch=stretch, flicker=flicker, glow=glow)
        H, W = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        b, r = frame[..., 0].astype(np.int16), frame[..., 2].astype(np.int16)
        m = (hsv[..., 2] > 235) & (r >= b + 20)
        reg = np.zeros((H, W), bool)
        reg[int(.38 * H):int(.9 * H), int(.5 * W):] = True
        m = (m & reg).astype(np.uint8)
        n, _, st, _ = cv2.connectedComponentsWithStats(m)
        if n < 2:
            return
        i = 1 + int(np.argmax(st[1:, 4]))
        x, y, w, h, area = st[i]
        if area < 120 or h < 25:
            return
        self.ok = True
        self.base = y + h                                   # the wick: the flame grows from here
        self.cx = x + w / 2
        self.h = h
        # small box for the flame warp, bigger box for the glow
        fx0, fx1 = int(max(0, x - 1.2 * w)), int(min(W, x + w + 1.2 * w))
        fy0, fy1 = int(max(0, y - 0.8 * h)), int(min(H, self.base + 0.25 * h))
        self.fbox = (fx0, fy0, fx1, fy1)
        X, Y = np.meshgrid(np.arange(fx0, fx1, dtype=np.float32), np.arange(fy0, fy1, dtype=np.float32))
        self.X, self.Y = X, Y
        cy = y + 0.45 * h
        wgt = np.exp(-(((X - self.cx) / (1.1 * w)) ** 2 + ((Y - cy) / (0.95 * h)) ** 2))
        self.wgt = np.where(Y <= self.base, wgt, wgt * np.clip(1 - (Y - self.base) / (0.25 * h), 0, 1))
        self.up = np.clip((self.base - Y) / (1.3 * h), 0, 1)          # 0 at the wick, 1 at the tip
        roi = frame[fy0:fy1, fx0:fx1]
        g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        # only the flame moves, not the glass round it: the warp is limited to the bright flame
        # (spread a few pixels past its edge so the outline itself can sway)
        fm = np.clip((g.astype(np.float32) - 170) / 60, 0, 1)
        fm = cv2.GaussianBlur(cv2.dilate(fm, np.ones((7, 7), np.uint8)), (0, 0), 4)
        self.mv = self.wgt * fm
        self.flame_a = (self.wgt * np.clip((g.astype(np.float32) - 150) / 90, 0, 1))[..., None]
        # the wire guard: thin dark lines over the bright glass (black-hat), kept still
        bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        wire = (bh > 30).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(wire)
        keep = np.zeros(n, bool)
        keep[1:] = (st[1:, 4] >= 12) & (np.maximum(st[1:, 2], st[1:, 3]) >= 8)   # line-like, not specks
        self.wire = cv2.dilate(keep[lab].astype(np.uint8), np.ones((3, 3), np.uint8))
        self.wire &= (self.mv > 0.02).astype(np.uint8)
        self.wire_a = cv2.GaussianBlur(self.wire.astype(np.float32), (0, 0), 0.8)[..., None]
        # glow: a wide soft circle around the flame
        sg = 2.2 * h
        gx0, gx1 = int(max(0, self.cx - 3 * sg)), int(min(W, self.cx + 3 * sg))
        gy0, gy1 = int(max(0, cy - 3 * sg)), int(min(H, cy + 3 * sg))
        self.gbox = (gx0, gy0, gx1, gy1)
        GX, GY = np.meshgrid(np.arange(gx0, gx1, dtype=np.float32), np.arange(gy0, gy1, dtype=np.float32))
        self.glow_a = np.exp(-(((GX - self.cx) ** 2 + (GY - cy) ** 2) / (2 * sg ** 2)))[..., None]

    def frame(self, fr, t):
        if not self.ok:
            return fr
        k = self.k
        n1 = _noise(t, 11, [0.55, 1.1, 1.9, 3.3])        # height + brightness (they go together)
        n2 = _noise(t, 23, [0.3, 0.75, 1.45])            # sideways sway
        # glow first (whole area, gentle)
        gx0, gy0, gx1, gy1 = self.gbox
        reg = fr[gy0:gy1, gx0:gx1].astype(np.float32)
        reg *= 1 + k['glow'] * n1 * self.glow_a
        fr[gy0:gy1, gx0:gx1] = np.clip(reg, 0, 255).astype(np.uint8)
        # then the flame: wires out, warp, brighten, wires back
        fx0, fy0, fx1, fy1 = self.fbox
        roi = fr[fy0:fy1, fx0:fx1].copy()
        clean = cv2.inpaint(roi, self.wire, 3, cv2.INPAINT_TELEA)
        dx = k['sway_px'] * n2 * self.up ** 1.6 * self.mv
        s = 1 + k['stretch'] * n1
        src_y = self.base - (self.base - self.Y) / s
        map_y = self.Y + self.mv * np.where(self.Y < self.base, src_y - self.Y, 0)
        map_x = self.X - dx
        warped = cv2.remap(clean, (map_x - fx0).astype(np.float32), (map_y - fy0).astype(np.float32),
                           cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        warped *= 1 + k['flicker'] * n1 * self.flame_a
        out = warped * (1 - self.wire_a) + roi.astype(np.float32) * self.wire_a
        fr[fy0:fy1, fx0:fx1] = np.clip(out, 0, 255).astype(np.uint8)
        return fr
