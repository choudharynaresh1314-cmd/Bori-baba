"""Audio assembly and timing: line start/end, word times, mouth states.
(Taken from BrightDose Studio's engine; Rhubarb runs without dialog text for Hindi.)"""
import re
import numpy as np
import librosa

SR = 44100


def speech_segments(y, sr, top_db=40, min_gap=0.25):
    """Voiced intervals [(start, end)] separated by silences of at least min_gap seconds."""
    iv = librosa.effects.split(y, top_db=top_db, frame_length=1024, hop_length=256)
    segs = []
    for a, b in iv:
        a, b = a / sr, b / sr
        if segs and a - segs[-1][1] < min_gap:
            segs[-1] = (segs[-1][0], b)
        else:
            segs.append((a, b))
    return segs


def assemble(lines, ep_dir, gap):
    """Return (audio array @SR, list of (start, end) per line)."""
    if all(l.get('audio') for l in lines):
        parts, times, t = [], [], 0.0
        for l in lines:
            y, _ = librosa.load(ep_dir / l['audio'], sr=SR, mono=True)
            yt, idx = librosa.effects.trim(y, top_db=45)
            parts.append(yt)
            times.append((t, t + len(yt) / SR))
            t += len(yt) / SR + gap
            parts.append(np.zeros(int(gap * SR)))
        return np.concatenate(parts[:-1]), times
    return None, None


def split_single(y, lines):
    """Split one audio file into lines: snap expected boundaries (by text length) to silences."""
    segs = speech_segments(y, SR)
    start, end = segs[0][0], segs[-1][1]
    cands = [(segs[i][1] + segs[i + 1][0]) / 2 for i in range(len(segs) - 1)]
    lens = np.array([len(l['say']) for l in lines], float)
    expected = start + np.cumsum(lens)[:-1] / lens.sum() * (end - start)
    n, m = len(expected), len(cands)
    if m < n:
        raise SystemExit(f'Only {m} pauses found for {len(lines)} lines - add per-line audio or start/end times.')
    INF = 1e18
    dp = np.full((n + 1, m + 1), INF)
    dp[0, :] = 0
    for i in range(1, n + 1):
        for j in range(i, m + 1):
            dp[i, j] = min(dp[i, j - 1], dp[i - 1, j - 1] + (cands[j - 1] - expected[i - 1]) ** 2)
    picks, i, j = [], n, m
    while i > 0:
        if dp[i, j] == dp[i, j - 1] and j > i:
            j -= 1
        else:
            picks.append(cands[j - 1]); i -= 1; j -= 1
    b = sorted(picks)
    edges = [start] + b + [end]
    times = []
    for k in range(len(lines)):
        inside = [s for s in segs if s[0] >= edges[k] - 1e-3 and s[1] <= edges[k + 1] + 1e-3]
        times.append((inside[0][0], inside[-1][1]) if inside else (edges[k], edges[k + 1]))
    return times


def word_times(text, y, t0, t1):
    """Approximate word timings inside a line using its voiced segments."""
    words = text.split()
    sub = y[int(t0 * SR):int(t1 * SR)]
    segs = [(a + t0, b + t0) for a, b in speech_segments(sub, SR, min_gap=0.18)] or [(t0, t1)]
    phrases = [p.strip() for p in re.split(r'(?<=[.!?,;:])\s+', text) if p.strip()]
    out = []
    if len(phrases) == len(segs):
        groups = [(p.split(), s) for p, s in zip(phrases, segs)]
    else:
        groups = [(words, None)]
    for ws, seg in groups:
        wt = np.array([len(w) + 2 for w in ws], float)
        wt /= wt.sum()
        if seg is not None:
            a, b = seg; t = a
            for w, f in zip(ws, wt):
                out.append((t, t + (b - a) * f, w)); t += (b - a) * f
        else:  # spread over voiced time, skipping pauses
            total = sum(b - a for a, b in segs)
            pos = 0.0
            def at(p):
                for a, b in segs:
                    if p <= b - a:
                        return a + p
                    p -= b - a
                return segs[-1][1]
            for w, f in zip(ws, wt):
                out.append((at(pos), at(pos + total * f), w)); pos += total * f
    return out


def mouth_states(y, fps, n_frames):
    hop = SR // fps
    rms = librosa.feature.rms(y=y, frame_length=hop * 2, hop_length=hop, center=True)[0]
    rms = rms / (np.percentile(rms, 95) + 1e-9)
    states, prev, hold = [], 'closed', 0
    for i in range(n_frames):
        v = rms[i] if i < len(rms) else 0
        s = 'closed' if v < 0.10 else 'slight' if v < 0.35 else 'open' if v < 0.7 else 'wide'
        if s != prev and hold < 2:
            s = prev
        hold = hold + 1 if s == prev else 0
        states.append(s); prev = s
    for i in range(2, n_frames):
        if states[i] == states[i - 1] == states[i - 2] == 'wide' and i % 4 == 0:
            states[i] = 'open'
    return states


# ---------- phoneme lip sync (Rhubarb) ----------
RHUBARB = {'A': 'closed', 'B': 'slight', 'C': 'open', 'D': 'wide', 'E': 'rounded',
           'F': 'pucker', 'G': 'fv', 'H': 'open', 'X': 'closed'}


def rhubarb_states(y, times, lines, fps, n_frames):
    """Per-frame mouth states from Rhubarb (phoneme-based). Returns None if Rhubarb or
    Node is unavailable, so the caller can fall back to loudness-based states."""
    import json, shutil, subprocess, tempfile
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    if not shutil.which('node') or not (root / 'node_modules' / 'rhubarb-lip-sync-wasm').exists():
        return None
    states = ['closed'] * n_frames
    with tempfile.TemporaryDirectory() as td:
        for k, (l, (a, b)) in enumerate(zip(lines, times)):
            a0 = max(0.0, a - 0.05)
            seg = librosa.resample(y[int(a0 * SR):int((b + 0.05) * SR)], orig_sr=SR, target_sr=16000)
            pcm = Path(td) / f'{k}.pcm'; out = Path(td) / f'{k}.json'
            (np.clip(seg, -1, 1) * 32767).astype('<i2').tofile(pcm)
            r = subprocess.run(['node', str(root / 'engine' / 'lipsync.mjs'), str(pcm), str(out)],
                               cwd=root, capture_output=True, text=True, timeout=600)
            if r.returncode != 0 or not out.exists():
                return None
            for cue in json.loads(out.read_text()):
                s = RHUBARB.get(cue['value'], 'closed')
                f0, f1 = int((a0 + cue['start']) * fps), int((a0 + cue['end']) * fps)
                for f in range(max(0, f0), min(n_frames, max(f1, f0 + 1))):
                    states[f] = s
    return refine_states(states, y, fps)


LEAD_FRAMES = 1   # mouths lead the sound by one frame - reads as in-sync to the eye


MIN_HOLD = 1      # extra minimum hold (frames); 1 = keep Rhubarb's own natural pace


def refine_states(states, y, fps):
    """Light polish on Rhubarb's natural pace (no extra mouth changes are added):
    - close the mouth in real silences (>= 3 quiet frames)
    - hold every shape at least MIN_HOLD frames, so lips never flicker
    - shift one frame earlier (animation convention)"""
    hop = SR // fps
    rms = librosa.feature.rms(y=y, frame_length=hop * 2, hop_length=hop, center=True)[0]
    rms = rms / (np.percentile(rms, 95) + 1e-9)
    out = list(states)
    quiet = [(rms[i] if i < len(rms) else 0.0) < 0.05 for i in range(len(out))]
    i = 0
    while i < len(out):
        if quiet[i]:
            j = i
            while j < len(out) and quiet[j]:
                j += 1
            if j - i >= 3:
                out[i:j] = ['closed'] * (j - i)
            i = j
        else:
            i += 1
    # merge too-short segments into the previous shape
    segs = []
    for s_ in out:
        if segs and segs[-1][0] == s_:
            segs[-1][1] += 1
        else:
            segs.append([s_, 1])
    merged = []
    for st, n in segs:
        if merged and n < MIN_HOLD:
            merged[-1][1] += n
        elif merged and merged[-1][1] < MIN_HOLD:
            merged[-1][1] += n if merged[-1][0] == st else 0
            if merged[-1][0] != st:
                merged.append([st, n])
        else:
            merged.append([st, n])
    out = [st for st, n in merged for _ in range(n)][:len(states)]
    out += ['closed'] * (len(states) - len(out))
    return out[LEAD_FRAMES:] + ['closed'] * LEAD_FRAMES
