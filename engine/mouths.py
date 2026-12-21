"""Photoreal mouth shapes for Bori Baba, made from the master image itself.

The master has a closed mouth in a beard. Each lip-sync state is made by warping only the
mouth area: the lower lip and jaw drop by `drop` pixels, the upper lip lifts a little, the
mouth narrows for round sounds, and the gap is painted as a dark mouth inside the hood's shadow.
No other part of the image changes, so the character always matches the master.

States (Rhubarb): closed, slight, open, wide, rounded (oh), pucker (oo/w), fv (f/v).
All numbers are master-image pixels and live in character/baba.yaml -> mouth.
"""
import cv2
import numpy as np

STATES = ['closed', 'slight', 'open', 'wide', 'rounded', 'pucker', 'fv']


def _smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def make_state(img, m, state):
    """Return a copy of img (H, W, 3 uint8 RGB) with the mouth in `state`."""
    if state == 'closed':
        return img.copy()
    spec = m['states'][state]
    drop, width = float(spec['drop']), float(spec.get('width', 1.0))
    cx, ly = float(m['center'][0]), float(m['lip_line'])
    half = float(m['half_width'])                   # half the mouth width at the lip line
    jaw_half = float(m.get('jaw_half_width', half * 2.2))
    x0, y0, x1, y1 = m['roi']
    roi = img[y0:y1, x0:x1].astype(np.float32)
    h, w = roi.shape[:2]
    X, Y = np.meshgrid(np.arange(w, dtype=np.float32) + x0, np.arange(h, dtype=np.float32) + y0)
    dx = X - cx

    a = half * width                                 # half-width of the opening
    lens = np.clip(1 - (dx / a) ** 2, 0, 1) ** 0.8                  # opening shape across x
    jaw = 1 - _smoothstep(jaw_half * 0.45, jaw_half, np.abs(dx))     # whole jaw block

    # lower lip + jaw move down; right at the lip it follows the opening shape, below it the jaw
    lip_band = 1 - _smoothstep(ly, ly + float(m.get('lower_lip', 16)), Y)
    fade_low = 1 - _smoothstep(ly + float(m.get('jaw_hold', 70)), ly + float(m.get('jaw_end', 160)), Y)
    d_low = drop * (lip_band * lens + (1 - lip_band) * jaw) * fade_low
    # upper lip lifts a little
    up = drop * float(m.get('upper_lift', 0.28)) * lens * _smoothstep(ly - float(m.get('upper_band', 30)), ly, Y)

    lower = Y >= ly
    src_y = np.where(lower, Y - d_low, Y + up)

    # narrow the lips for round sounds (content pulled toward the centre)
    if width < 1.0:
        band = (1 - _smoothstep(10, 26, np.abs(Y - ly))) * (1 - _smoothstep(half * 1.3, half * 2.4, np.abs(dx)))
        k = 1 - (1 - width) * 0.55 * band
        src_x = cx + dx / k
    else:
        src_x = X
    out = cv2.remap(roi, src_x - x0, src_y - y0, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    # paint the inside of the mouth in the gap between the lips
    d_lip = drop * lens                                 # gap below the lip line, per column
    u_lip = drop * float(m.get('upper_lift', 0.28)) * lens
    top, bot = ly - u_lip, ly + d_lip
    inside = np.clip(np.minimum(Y - top + 0.5, bot - Y + 0.5), 0, 1)   # 1px antialiased edges
    inside *= (d_lip > 0.6)
    depth = np.clip((Y - top) / np.maximum(bot - top, 1), 0, 1)
    dark = np.array(m.get('inside_color', [22, 11, 9]), np.float32)
    col = np.broadcast_to(dark, out.shape).copy()
    if spec.get('teeth', False):                       # faint upper teeth, in shadow
        teeth = np.array(m.get('teeth_color', [70, 62, 55]), np.float32)
        t = (1 - _smoothstep(0.12, 0.38, depth)) * _smoothstep(0.55, 0.9, lens) * 0.6
        t = cv2.GaussianBlur(t.astype(np.float32), (0, 0), 0.8)[..., None]
        col = col * (1 - t) + teeth * t
    # the lower corners of the opening are a touch lighter (lower lip's inner edge)
    lipin = _smoothstep(0.75, 1.0, depth)[..., None] * 0.35
    col = col * (1 - lipin) + np.array([70, 34, 30], np.float32) * lipin
    inside = cv2.GaussianBlur(inside.astype(np.float32), (0, 0), 0.6)[..., None]
    out = out * (1 - inside) + col * inside

    res = img.copy()
    res[y0:y1, x0:x1] = np.clip(out + 0.5, 0, 255).astype(np.uint8)
    return res


def make_all(img, m):
    return {s: make_state(img, m, s) for s in STATES}


def mouth_diffs(states, m):
    """Mean absolute change of each state vs closed inside the mouth box (QA number)."""
    x0, y0, x1, y1 = m['box']
    base = states['closed'][y0:y1, x0:x1].astype(np.int16)
    return {s: float(np.abs(states[s][y0:y1, x0:x1].astype(np.int16) - base).mean()) for s in STATES}
