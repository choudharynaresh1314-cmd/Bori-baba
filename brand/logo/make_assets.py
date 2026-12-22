"""Builds the video brand marks from Naresh's Instagram profile picture (dp_original.png, 22 Dec 2026).

  dp_round.png   the round logo with a transparent outside (end card)
  wordmark.png   his gold "BORI BABA" lettering cut out of the logo, transparent (watermark)
  watermark.png  the corner mark: small round logo + wordmark, with a soft shadow so it reads on
                 any sky

His artwork is used as it is: nothing is redrawn or retyped. Run: python brand/logo/make_assets.py
"""
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    im = cv2.imread(str(HERE / 'dp_original.png'))
    H, W = im.shape[:2]
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)

    # round logo: the circle is everything that isn't the pure-black corner
    inside = (g > 0).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(inside)
    ys, xs = np.nonzero(lab == 1 + int(np.argmax(st[1:, 4])))
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    r = (xs.max() - xs.min() + ys.max() - ys.min()) / 4 - 2
    Y, X = np.mgrid[0:H, 0:W]
    a = np.clip(r - np.hypot(X - cx, Y - cy) + 0.5, 0, 1)            # 1 px antialiased edge
    x0, y0, s = int(cx - r - 2), int(cy - r - 2), int(2 * r + 4)
    rgba = np.dstack([im, (a * 255).astype(np.uint8)])[y0:y0 + s, x0:x0 + s]
    cv2.imwrite(str(HERE / 'dp_round.png'), rgba)

    # wordmark: the lettering under the hood, keyed off the dark background
    rows = np.nonzero((g[int(H * .75):] > 150).sum(1) > 5)[0] + int(H * .75)
    breaks = np.nonzero(np.diff(rows) > 3)[0]                          # keep the lowest run of rows:
    rows = rows[breaks[-1] + 1:] if len(breaks) else rows              # the lettering, not the rope
    cols = np.nonzero((g[rows.min():rows.max() + 1] > 150).any(0))[0]
    t0, t1, l0, l1 = rows.min() - 6, rows.max() + 7, cols.min() - 6, cols.max() + 7
    crop = im[t0:t1, l0:l1].astype(np.float32)
    lum = cv2.cvtColor(crop.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    alpha = np.clip((lum - 12) / (np.percentile(lum[lum > 150], 60) - 12), 0, 1)
    ink = crop[lum > 170].mean(0)                                     # his gold, as in the logo
    wm = np.dstack([np.broadcast_to(ink, crop.shape).astype(np.uint8), (alpha * 255).astype(np.uint8)])
    cv2.imwrite(str(HERE / 'wordmark.png'), wm)

    # corner mark: round logo (badge) + wordmark, soft dark shadow behind both
    badge_d, text_h, gap, pad = 76, 26, 14, 18
    badge = cv2.resize(rgba, (badge_d, badge_d), interpolation=cv2.INTER_AREA)
    tw = int(round(wm.shape[1] * text_h / wm.shape[0]))
    text = cv2.resize(wm, (tw, text_h), interpolation=cv2.INTER_AREA)
    w, h = pad + badge_d + gap + tw + pad, pad + badge_d + pad
    lock = np.zeros((h, w, 4), np.float32)

    def put(src, x, y):
        sa = src[..., 3:4].astype(np.float32) / 255
        dst = lock[y:y + src.shape[0], x:x + src.shape[1]]
        dst[..., :3] = src[..., :3] * sa + dst[..., :3] * (1 - sa)
        dst[..., 3:4] = 255 * (sa + dst[..., 3:4] / 255 * (1 - sa))

    shadow = np.zeros((h, w), np.float32)
    shadow[pad:pad + badge_d, pad:pad + badge_d] = badge[..., 3] / 255
    shadow[pad + (badge_d - text_h) // 2:pad + (badge_d + text_h) // 2, pad + badge_d + gap:pad + badge_d + gap + tw] = \
        np.maximum(text[..., 3] / 255, 0)
    shadow = cv2.GaussianBlur(cv2.dilate(shadow, np.ones((7, 7), np.uint8)), (0, 0), 6) * 0.55
    lock[..., 3] = shadow * 255
    put(badge, pad, pad)
    put(text, pad + badge_d + gap, pad + (badge_d - text_h) // 2)
    cv2.imwrite(str(HERE / 'watermark.png'), np.clip(lock, 0, 255).astype(np.uint8))
    print(f'dp_round {s}x{s}, wordmark {wm.shape[1]}x{wm.shape[0]}, watermark {w}x{h}')


if __name__ == '__main__':
    main()
