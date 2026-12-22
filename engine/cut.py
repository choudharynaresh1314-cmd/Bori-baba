"""Cut a word (or any short stretch) out of an avatar clip, smoothly (Naresh, 22 Dec 2026: "just
remove that word beta smoothly, keep the rest as it is").

reel.yaml:  cuts: [[13.40, 13.96]]      # seconds in the clip; snapped to whole frames

For each cut:
  - picture: the frames in the cut are dropped and the jump is hidden by a short optical-flow
    morph (Baba's head and hands glide from the pose before the cut to the pose after it, no
    ghosting double image);
  - voice: the same stretch is removed with a short equal-power crossfade (no click);
  - words: words whose middle falls inside the cut are dropped, later words move earlier;
  - anything timed after the cut (flashes) is moved earlier by the same amount.
Pick cut points in a dip of the voice (a stop closure or a pause), so the join is inaudible.
"""
import numpy as np
import cv2


def _morph(a, b, s, flow_ab, flow_ba):
    """In-between frame at s (0 = a, 1 = b), warping both towards each other along the flow."""
    H, W = a.shape[:2]
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    wa = cv2.remap(a, gx - s * flow_ab[..., 0], gy - s * flow_ab[..., 1], cv2.INTER_LINEAR,
                   borderMode=cv2.BORDER_REPLICATE)
    wb = cv2.remap(b, gx - (1 - s) * flow_ba[..., 0], gy - (1 - s) * flow_ba[..., 1], cv2.INTER_LINEAR,
                   borderMode=cv2.BORDER_REPLICATE)
    return cv2.addWeighted(wa, 1 - s, wb, s, 0)


def _flow(a, b, scale=0.5):
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    ga = cv2.cvtColor(cv2.resize(a, None, fx=scale, fy=scale), cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(cv2.resize(b, None, fx=scale, fy=scale), cv2.COLOR_BGR2GRAY)
    f = dis.calc(ga, gb, None)
    return cv2.resize(f, (a.shape[1], a.shape[0])) / scale


def apply_cuts(frames, voice, words, cuts, fps, sr, morph_frames=5, xfade=0.04):
    """Returns frames, voice, words and a function that moves a clip time to the cut timeline."""
    removed = []                                            # (start, length) in clip seconds
    for c0, c1 in sorted(cuts, reverse=True):               # last cut first: earlier times stay valid
        af, bf = int(round(c0 * fps)), int(round(c1 * fps))
        a, b = af / fps, bf / fps
        # picture: drop [af, bf) and morph across the join
        k = morph_frames
        pre, post = frames[af - k // 2 - 1], frames[min(bf + k - k // 2, len(frames) - 1)]
        fab, fba = _flow(pre, post), _flow(post, pre)
        new = frames[:af] + frames[bf:]
        for i in range(k):
            j = af - k // 2 + i
            new[j] = _morph(pre, post, (i + 1) / (k + 1), fab, fba)
        frames = new
        # voice: drop the same stretch, equal-power crossfade centred on the join
        sa, sb, x = int(a * sr), int(b * sr), int(xfade * sr)
        t = np.linspace(0, np.pi / 2, x, dtype=np.float32)
        head, tail = voice[:sa + x // 2].copy(), voice[sb - x // 2:].copy()
        head[-x:] *= np.cos(t)
        tail[:x] *= np.sin(t)
        voice = np.concatenate([head[:-x], head[-x:] + tail[:x], tail[x:]])
        # words
        d = b - a
        kept = []
        for w in words:
            mid = (w['start'] + w['end']) / 2
            if a <= mid < b:
                print(f'  cut {a:.2f}-{b:.2f} s: removed "{w["text"]}"')
                continue
            if w['start'] >= b:
                w = dict(w, start=w['start'] - d, end=w['end'] - d)
            kept.append(w)
        words = kept
        removed.append((a, d))

    def moved(t):
        return t - sum(d for a, d in removed if t >= a)
    return frames, voice, words, moved
