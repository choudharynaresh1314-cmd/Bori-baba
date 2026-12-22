"""Calm a head that moves too much in an avatar clip (Naresh, 22 Dec 2026: "he is moving his head
too much"; he chose to try a free fix before regenerating).

reel.yaml:  steady_head: {box: [x, y, w, h], amount: 0.6}

  box     the hood and face on the first frame (pixels in the 1080x1920 frame)
  amount  how much of the quick head movement to hold back (0 = none, 1 = all)

The head is tracked through the clip (template matching on the hood and beard). Its slow drift is
kept; only the quicker nods and sways around it are reduced. Each frame is then warped locally: the
head area moves back by `amount` of its quick offset, and the correction fades to nothing over the
neck and shoulders, so the body and the rest of the scene stay where they were. Lips, hands and
everything outside the head are left as the avatar made them.
"""
import numpy as np
import cv2


def _smooth(x, sigma):
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.pad(x, ((r, r), (0, 0)), mode='edge')
    return np.stack([np.convolve(pad[:, i], k, mode='valid') for i in range(x.shape[1])], 1)


def steady_head(frames, box, amount=0.6, fps=25, slow_s=1.2, search=80, feather=150):
    x, y, w, h = [int(v) for v in box]
    H, W = frames[0].shape[:2]
    tpl = cv2.cvtColor(frames[0][y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
    pos = []
    for fr in frames:
        x0, y0 = max(0, x - search), max(0, y - search)
        win = cv2.cvtColor(fr[y0:min(H, y + h + search), x0:min(W, x + w + search)], cv2.COLOR_BGR2GRAY)
        r = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
        _, _, _, (mx, my) = cv2.minMaxLoc(r)
        # sub-pixel peak (parabola through the neighbours)
        def sub(a, b, c):
            d = a - 2 * b + c
            return 0.0 if abs(d) < 1e-6 else 0.5 * (a - c) / d
        dx = sub(r[my, mx - 1], r[my, mx], r[my, mx + 1]) if 0 < mx < r.shape[1] - 1 else 0.0
        dy = sub(r[my - 1, mx], r[my, mx], r[my + 1, mx]) if 0 < my < r.shape[0] - 1 else 0.0
        pos.append((x0 + mx + dx - x, y0 + my + dy - y))
    pos = _smooth(np.array(pos, float), 1.0)                 # take the tracking jitter out
    slow = _smooth(pos, slow_s * fps)                       # the slow drift we keep
    corr = -amount * (pos - slow)                           # what we take back each frame
    # weight: 1 over the head, fading to 0 over the neck/shoulders and the rock around it
    m = np.zeros((H, W), np.float32)
    cv2.ellipse(m, (x + w // 2, y + h // 2), (int(w * 0.55), int(h * 0.55)), 0, 0, 360, 1.0, -1)
    m = cv2.GaussianBlur(m, (0, 0), feather / 2.5)
    m /= m.max()
    ys, xs = np.nonzero(m > 0.003)                          # warp only where the weight is felt
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    m = m[y0:y1, x0:x1]
    X, Y = np.meshgrid(np.arange(x0, x1, dtype=np.float32), np.arange(y0, y1, dtype=np.float32))
    for i, fr in enumerate(frames):
        cx, cy = np.float32(corr[i][0]), np.float32(corr[i][1])
        if abs(cx) < 0.3 and abs(cy) < 0.3:
            continue
        out = fr.copy()
        out[y0:y1, x0:x1] = cv2.remap(fr, X - cx * m, Y - cy * m, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        frames[i] = out
    q = pos - slow
    return dict(before=float(np.abs(q).max()), after=float(np.abs(q + corr).max()),
                speed_before=float(np.abs(np.diff(pos, axis=0)).sum(1).mean() * fps),
                speed_after=float(np.abs(np.diff(pos + corr, axis=0)).sum(1).mean() * fps))
