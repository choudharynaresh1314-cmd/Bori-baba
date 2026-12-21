"""A living night sky for avatar clips whose background is a still picture.

The avatar model only animates Baba, so a storm painted into the scene image sits frozen.
`LivingSky` fixes that on the clip's own frames, with no extra credits:
  - finds the painted lightning bolt (bright, colourless, thin, above the ridge) and hides it
    between flashes (inpainted plate, its glow on the clouds dimmed)
  - on each flash: the bolt and its glow come back for a split second, the clouds light up
  - the clouds drift slowly (more at the top, parallax) and billow a little
Baba is never touched: the sky mask stops at warm/saturated pixels and at the ridge line.
"""
import cv2
import numpy as np


class LivingSky:
    def __init__(self, frame, drift_px_s=2.2, billow_px=3.0, glow_dim=0.55, others=()):
        """frame: the first frame; others: more frames of the clip, so Baba's outline covers
        everywhere he moves to (the sky is never drawn over him)."""
        self.H, self.W = frame.shape[:2]
        H, W = self.H, self.W
        f = frame.astype(np.float32)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        sat = hsv[..., 1].astype(np.float32)
        lum = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        warm = self._outline(frame)
        for o in others:                                           # everywhere he moves to during the clip
            warm |= self._outline(o)
        not_baba = cv2.GaussianBlur((~warm).astype(np.float32), (0, 0), 4)   # soft, tight: 0 on Baba

        # horizon: per column, the strongest bright-above / dark-below edge in the middle band
        # (dark storm clouds are dark too, so darkness alone can't find it), median-smoothed
        bl = cv2.GaussianBlur(lum, (0, 0), 4)
        y0, y1 = int(H * 0.22), int(H * 0.50)
        grad = bl[y0 - 8:y1 - 8] - bl[y0 + 8:y1 + 8]
        ridge = y0 + np.argmax(grad, axis=0)
        k = 151
        pad = np.pad(ridge, k // 2, mode='edge')
        ridge = np.array([np.median(pad[i:i + k]) for i in range(W)])
        ridge = cv2.GaussianBlur(ridge.astype(np.float32)[None], (0, 0), 60).ravel().astype(int)   # no steps
        yy = np.arange(H)[:, None]
        above = yy < ridge[None, :] - 4
        # wide margin: the moonlit rim on his hood is pale, not warm; it must never drift into the sky
        sky = above & ~cv2.dilate(warm.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))).astype(bool)
        fade = np.clip((ridge[None, :] - 4 - yy) / 40.0, 0, 1)            # drift fades out toward the ridge
        self.sky = cv2.GaussianBlur(sky.astype(np.float32), (0, 0), 3) * fade
        # the flash lights everything up there that isn't Baba (no wide margin, or he gets a dark halo)
        self.above = above
        self.ridge = ridge

        # the painted bolt: much brighter than its surroundings, colourless, thin, in the sky
        local = cv2.GaussianBlur(lum, (0, 0), 10)
        bolt = (lum - local > 10) & (lum > 85) & (sat < 80) & sky.astype(bool)
        n, lab, st, _ = cv2.connectedComponentsWithStats(bolt.astype(np.uint8), 8)
        keep = np.zeros((H, W), np.uint8)
        for i in range(1, n):
            x, y, w, h, a = st[i]
            thin = a <= 0.35 * w * h or max(w, h) >= 3 * min(w, h)        # bolts are thin; cloud highlights are blobs
            if a >= 12 and max(w, h) >= 10 and thin:
                keep[lab == i] = 1
        self.has_bolt = keep.sum() > 40
        self.bolt_mask = cv2.dilate(keep, np.ones((9, 9), np.uint8))
        clean = cv2.inpaint(frame, self.bolt_mask, 9, cv2.INPAINT_TELEA) if self.has_bolt else frame.copy()
        # the bolt's glow on the clouds: a soft blob around it, dimmed while there's no flash
        glow = np.zeros((H, W), np.float32)
        if self.has_bolt:
            # the glow belongs to the main bolt only (its biggest piece and what's near it),
            # not to every bright cloud edge, or half the sky gets dimmed
            n2, lab2, st2, cen2 = cv2.connectedComponentsWithStats(keep, 8)
            big = 1 + int(np.argmax(st2[1:, 4]))
            near = [i for i in range(1, n2) if np.hypot(*(cen2[i] - cen2[big])) < 260]
            sel = np.isin(lab2, near)
            self.bolt_mask = cv2.dilate(sel.astype(np.uint8), np.ones((9, 9), np.uint8))
            ys, xs = np.nonzero(sel)
            cx, cy = xs.mean(), ys.mean()
            rx, ry = max(70, (xs.max() - xs.min()) * 0.8), max(70, (ys.max() - ys.min()) * 0.8)
            g = np.exp(-(((np.arange(W)[None] - cx) / rx) ** 2 + ((np.arange(H)[:, None] - cy) / ry) ** 2))
            above_f = cv2.GaussianBlur(above.astype(np.float32), (0, 0), 6)
            glow = (g * above_f * not_baba).astype(np.float32)
            self.flash_center = (cx, cy)
        else:
            self.flash_center = (W * 0.7, H * 0.25)
        self.glow = glow
        self.hide = (np.clip(cv2.GaussianBlur(self.bolt_mask.astype(np.float32), (0, 0), 2) + glow, 0, 1) * not_baba).astype(np.float32)
        self.original = frame.copy()
        self.dark_plate = (clean.astype(np.float32) * (1 - glow_dim * glow[..., None])).astype(np.uint8)
        # the drift source is the sky itself; the drift fades to nothing near Baba (within ~170 px),
        # so nothing ever has to be invented behind him (an invented fill showed as a pale ring)
        self.src = self.dark_plate
        far = cv2.distanceTransform((~warm).astype(np.uint8), cv2.DIST_L2, 5)
        self.taper = np.clip((far - 12) / 160.0, 0, 1).astype(np.float32)
        self.drift, self.billow = drift_px_s, billow_px
        top = max(1, int(self.ridge.max()))
        self.depth = np.clip(1 - np.arange(H, dtype=np.float32) / top, 0, 1)[:, None]   # 1 at top, 0 at ridge
        self.top = top

    def _outline(self, img):
        """Baba's whole outline in one frame: warm pixels (him, the stick, lantern light; not the
        lavender storm glow), closed, with the holes (the dark hood opening, his face) filled."""
        H, W = img.shape[:2]
        hv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        lu = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hu, sa = hv[..., 0], hv[..., 1]
        w = ((hu <= 35) | (hu >= 172)) & (sa > 50) & (lu > 30)
        cl = cv2.morphologyEx(w.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
        ff = cl.copy(); m2 = np.zeros((H + 2, W + 2), np.uint8)
        cv2.floodFill(ff, m2, (0, 0), 1)
        return w | (cl > 0) | (ff == 0)

    def frame(self, fr, t, flash=0.0):
        """Return fr with the living sky (flash 0..1 from the compositor's lightning timing)."""
        H, W, top = self.H, self.W, self.top
        gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(top, dtype=np.float32))
        d = self.depth[:top]
        dx = -self.drift * t * (0.35 + 0.65 * d) + self.billow * np.sin(gy / 140 + t * 0.35) * np.cos(gx / 210 - t * 0.22)
        dy = 0.6 * self.billow * np.sin(gx / 170 + t * 0.28)
        tp = self.taper[:top]
        dx, dy = dx * tp, dy * tp
        moved = cv2.remap(self.src[:top], gx - dx, gy - dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        out = fr.copy()
        # hide the painted bolt everywhere it is (also its base at the horizon), dim its glow
        hb = self.hide[:top, :, None]
        out[:top] = (fr[:top] * (1 - hb) + self.dark_plate[:top] * hb).astype(np.uint8)
        a = self.sky[:top, :, None]
        out[:top] = (out[:top] * (1 - a) + moved * a).astype(np.uint8)
        if flash > 0.01:
            # the painted bolt and its lit clouds come back for the flash (soft, at their place)
            rev = np.clip(self.glow * 1.3 + cv2.GaussianBlur(self.bolt_mask.astype(np.float32), (0, 0), 2), 0, 1)
            ra = (rev[:top] * min(1.0, flash * 1.3))[..., None]
            out[:top] = (out[:top] * (1 - ra) + self.original[:top] * ra).astype(np.uint8)
            cx, cy = self.flash_center
            rad = np.exp(-(((gx - cx) / (W * 0.6)) ** 2 + ((gy - cy) / (H * 0.25)) ** 2))[..., None]
            fm = cv2.GaussianBlur((self.above[:top] & ~self._outline(fr)[:top]).astype(np.float32), (0, 0), 2)
            lift = (0.22 * rad + 0.05) * flash * fm[..., None]           # up to his outline in this very frame
            o = out[:top].astype(np.float32)
            o = 255 - (255 - o) * (1 - lift * np.array([1.0, 0.97, 0.93], np.float32))
            out[:top] = np.clip(o, 0, 255).astype(np.uint8)
            out = np.clip(out.astype(np.float32) * (1 + 0.08 * flash), 0, 255).astype(np.uint8)   # the land catches it too
        return out
