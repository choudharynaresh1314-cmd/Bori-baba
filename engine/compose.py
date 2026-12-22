"""Finish a Bori Baba reel from an ElevenLabs avatar clip (HeyGen Avatar 6 Turbo).

    python engine/compose.py reels/<folder>             # -> output/<folder>.mp4 (+ _check.jpg)
    python engine/compose.py reels/<folder> --preview   # half size, faster

The clip already has Baba talking with his voice (Hall echo). This adds, in the locked look:
  - vertical 1080x1920 framing (a 9:16 clip is scaled; anything wider sits on a blurred
    extension of itself, never cropped at the sides: the stick and lantern sit at the edges)
  - a softly moving lantern flame (engine/lantern.py; theme avatar.lantern; `lantern: false` in a
    reel whose scene has no lantern, or has a fire or sun the finder could mistake for one)
  - an optional storm intro: the first frame held with a slow settle, lightning flashes in the
    sky and synthesised thunder (no licence needed), plus a second roll after the last word
  - word-by-word captions timed from the ElevenLabs word timings (words.json), the spoken word
    in jute gold, the small "बोरी बाबा" name at the top
  - background music from brand/music/library, low under Baba's voice, up where nobody speaks
  - optional end card; master to -14 LUFS

reel.yaml (kind: avatar), content only:
  kind: avatar
  title: "..."
  clip: clip.mp4              # the MP4 Naresh downloads from the ElevenLabs card
  words: words.json           # [{text, start, end}] from the voice generation (seconds)
  intro: 2.0                  # seconds of storm before he speaks (0 = none)
  storm: true                 # lightning + thunder (intro and after the last word)
  living_sky: true            # the scene image has a painted storm: hide the frozen bolt between
                              # flashes, light the clouds on each flash, drift the clouds
  music: <file in brand/music/library>
  music_start: 10             # seconds into the track
  end_card: false
  cuts: [[13.40, 13.96]]      # optional: remove stretches of the clip (seconds), e.g. a word (engine/cut.py)
  trim: true                  # cut the clip to the dialogue: starts on the first word, ends just
                              # after the last one (Naresh: no pauses before or after)
  flashes: [[5.9, 1.0], [12.4, 0.8]]   # optional: [time s, strength] of each lightning strike
  steady_head: {box: [x, y, w, h], amount: 0.6}   # optional: hold back quick head sway (engine/steady.py)
  hook: "line 1\nline 2"      # optional: big hook text from the very first frame (also the cover),
                              # gone after his first sentence (theme avatar.hook)
  hold_after: 1.6             # optional: seconds kept after his last word before the end card
                              # words.json entries with "nocap": true (a laugh) count as speech, no caption
                              # (e.g. his small smile at the end); default theme trim_tail 0.35
  end_strike: true            # one more strike just after the last word; the reel runs on until
                              # its roll fades (theme avatar.end_strike_tail), then ends
  caption: "..."              # post caption (for the delivery note)
  hashtags: [...]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import librosa
import numpy as np
import soundfile as sf
import yaml
from scipy.signal import butter, sosfilt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'engine'))
from render import Fonts, text_line_image, blend, end_card_images, PUNCT   # noqa: E402
from sky import LivingSky   # noqa: E402
from lantern import LanternFlame   # noqa: E402

SR = 44100
KEYS = {'kind', 'title', 'clip', 'words', 'intro', 'storm', 'living_sky', 'music', 'music_start', 'end_card',
        'caption', 'hashtags', 'notes', 'flashes', 'trim', 'end_strike', 'cuts', 'lantern', 'hold_after', 'hook', 'steady_head'}


def load(folder):
    reel = yaml.safe_load((folder / 'reel.yaml').read_text(encoding='utf-8'))
    bad = set(reel) - KEYS
    if bad:
        raise SystemExit(f'reel.yaml: unknown keys {sorted(bad)} (styling lives in brand/theme.yaml)')
    if reel.get('kind') != 'avatar':
        raise SystemExit('reel.yaml: kind must be avatar (use engine/render.py for still-image reels)')
    return reel


# ---------------------------------------------------------------- audio helpers
def ff_audio(path, offset=0.0, duration=None, af=None):
    """Decode any audio/video file to mono float32 at SR with ffmpeg (optional filter)."""
    cmd = ['ffmpeg', '-v', 'error']
    if offset:
        cmd += ['-ss', f'{offset}']
    cmd += ['-i', str(path)]
    if duration:
        cmd += ['-t', f'{duration}']
    if af:
        cmd += ['-af', af]
    cmd += ['-vn', '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-']
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def movavg(x, k):
    """Centred moving average (cumulative sum, fast for long kernels)."""
    k = max(1, int(k))
    c = np.cumsum(np.concatenate([np.zeros(k // 2 + 1, x.dtype), x, np.zeros(k, x.dtype)]))
    return ((c[k:k + len(x)] - c[:len(x)]) / k).astype(np.float32)


def lufs_gain(y, target):
    """Gain (linear) to bring y to roughly `target` LUFS, via a K-weighting-free RMS proxy."""
    r = np.sqrt(np.mean(y ** 2)) + 1e-9
    return 10 ** ((target - (20 * np.log10(r) - 0.7)) / 20)


def thunder(seed, seconds=4.5, crack=True):
    """A distant thunder roll: a short crack, then a low rumble that swells and dies away."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    brown = np.cumsum(rng.standard_normal(n)); brown -= movavg(brown, 4001)
    low = sosfilt(butter(4, 160, 'low', fs=SR, output='sos'), brown)
    mid = sosfilt(butter(2, [90, 420], 'band', fs=SR, output='sos'), rng.standard_normal(n))
    env = (1 - np.exp(-t / 0.35)) * np.exp(-t / 1.6)
    wob = 0.6 + 0.4 * np.abs(movavg(rng.standard_normal(n), 2205)) * 12
    y = (low / (np.abs(low).max() + 1e-9) * 0.9 + mid / (np.abs(mid).max() + 1e-9) * 0.35) * env * np.clip(wob, 0, 1.6)
    if crack:
        k = int(0.09 * SR)
        c = sosfilt(butter(2, 900, 'high', fs=SR, output='sos'), rng.standard_normal(k)) * np.exp(-np.arange(k) / (0.018 * SR))
        y[:k] += c / (np.abs(c).max() + 1e-9) * 0.55
        for _ in range(7):                                    # crackle tail
            i = int(rng.uniform(0.05, 0.45) * SR); m = int(0.02 * SR)
            y[i:i + m] += sosfilt(butter(2, 600, 'high', fs=SR, output='sos'), rng.standard_normal(m)) * rng.uniform(0.05, 0.18) * np.hanning(m)
    y = np.tanh(2.2 * y / (np.abs(y).max() + 1e-9)) / np.tanh(2.2)
    return y.astype(np.float32)


def speech_env(words, n, offset, bridge=0.45, tail=0.15, ramp=0.3):
    """1 while Baba speaks (gaps under `bridge` s bridged), 0 elsewhere; smooth ramps."""
    e = np.zeros(n, np.float32)
    spans = []
    for w in words:
        a, b = w['start'] + offset, w['end'] + offset
        if spans and a - spans[-1][1] < bridge:
            spans[-1][1] = b
        else:
            spans.append([a, b])
    for a, b in spans:
        e[int(a * SR):int((b + tail) * SR)] = 1
    k = max(1, int(ramp * SR))
    return movavg(e, k), spans


# ---------------------------------------------------------------- picture helpers
def fit_vertical(img, W, H):
    """Scale to width W; taller -> centre crop; shorter -> blurred self-extension."""
    h, w = img.shape[:2]
    s = W / w
    im = cv2.resize(img, (W, int(round(h * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    ih = im.shape[0]
    if ih >= H:
        y0 = (ih - H) // 2
        return im[y0:y0 + H]
    bg = cv2.resize(img, (int(w * H / h), H))
    x0 = (bg.shape[1] - W) // 2
    bg = bg[:, x0:x0 + W] if bg.shape[1] >= W else cv2.resize(bg, (W, H))
    small = cv2.resize(bg, (W // 4, H // 4))
    bg = cv2.resize(cv2.GaussianBlur(small, (0, 0), 9), (W, H))
    bg = (bg * 0.45).astype(np.uint8)
    y0 = (H - ih) // 2
    bg[y0:y0 + ih] = im
    return bg


def flash_env(t, flashes):
    """Lightning brightness 0..1 at time t: a hit, a dip, a second flicker, a fade."""
    v = 0.0
    for t0, k in flashes:
        d = t - t0
        if d < 0 or d > 0.8:
            continue
        if d < 0.06:
            f = 1.0
        elif d < 0.11:
            f = 0.25
        elif d < 0.18:
            f = 0.8
        else:
            f = 0.8 * np.exp(-(d - 0.18) / 0.12)
        v = max(v, f * k)
    return v


def apply_flash(frame, mask, v):
    if v <= 0.01:
        return frame
    tint = np.array([235, 222, 205], np.float32)          # cold white (BGR)
    a = (mask * v)[..., None]
    f = frame.astype(np.float32)
    f = 255 - (255 - f) * (1 - a * tint / 255)            # screen blend in the sky
    f *= 1 + 0.18 * v                                      # whole scene lifts a little
    return np.clip(f, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- captions
def caption_chunks(fonts, th, texts):
    c = th['captions']
    f = fonts.get(c['size'], c['weight'])
    from PIL import Image, ImageDraw
    tmp = ImageDraw.Draw(Image.new('L', (8, 8)))
    chunks, cur = [], []
    for i, w in enumerate(texts):
        trial = ' '.join([texts[j] for j in cur] + [w])
        if cur and (len(cur) >= c['max_words'] or tmp.textlength(trial, font=f) > c['max_width']):
            chunks.append(cur); cur = []
        cur.append(i)
        if w.endswith(PUNCT) or w.endswith(".'"):
            chunks.append(cur); cur = []
    if cur:
        chunks.append(cur)
    return chunks


def clean(w):
    return w.strip("'\"‘’“”")


# ---------------------------------------------------------------- main
def compose(folder, preview=False):
    folder = Path(folder).resolve()
    reel = load(folder)
    th = yaml.safe_load((ROOT / 'brand/theme.yaml').read_text(encoding='utf-8'))
    av = th['avatar']
    W, H = th['video']['width'], th['video']['height']
    sc = 0.5 if preview else 1.0
    Wo, Ho = int(W * sc) // 2 * 2, int(H * sc) // 2 * 2
    fonts = Fonts(ROOT / th['font'])

    clip = folder / reel['clip']
    cap = cv2.VideoCapture(str(clip))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fit_vertical(fr, W, H))
    cap.release()
    if not frames:
        raise SystemExit(f'could not read {clip}')
    clip_dur = len(frames) / fps
    intro = float(reel.get('intro', 0) or 0)
    storm = bool(reel.get('storm', False))
    ecfg = av.get('end_card') or {}                 # the signature end card (Naresh's logo), 22 Dec 2026
    end_s = float(ecfg.get('seconds', 2.6)) if reel.get('end_card') else 0.0
    total = intro + clip_dur + end_s
    nF = int(round(total * fps))
    print(f'clip {clip.name}: {len(frames)} frames @ {fps:g} fps = {clip_dur:.2f} s; intro {intro:.1f} s; total {total:.2f} s')

    # ---- voice from the clip, and where speech really starts (align words.json to it)
    voice_raw = ff_audio(clip)
    # even out Baba's voice on its own (not the whole mix), so the master limiter barely works
    # Naresh, 22 Dec 2026: "the audio is too loud ... fix it without changing the voice at all":
    # the voice goes in exactly as ElevenLabs made it (no compressor) unless the theme asks for one
    voice = ff_audio(clip, af=av['voice_compressor']) if av.get('voice_compressor') else voice_raw.copy()
    words = json.loads((folder / reel['words']).read_text(encoding='utf-8'))
    rms = librosa.feature.rms(y=voice_raw, frame_length=1024, hop_length=256)[0]
    on = np.argmax(rms > rms.max() * 0.12) * 256 / SR
    shift = on - words[0]['start']
    if abs(shift) > 0.08:
        print(f'  word timings shifted by {shift:+.2f} s to match the clip audio')
        for w in words:
            w['start'] += shift; w['end'] += shift
    moved = lambda t: t
    if reel.get('cuts'):                                 # Naresh, 22 Dec 2026: remove a word smoothly
        from cut import apply_cuts
        frames, voice, words, moved = apply_cuts(frames, voice, words, reel['cuts'], fps, SR)
        clip_dur = len(frames) / fps
        total = intro + clip_dur + end_s
        nF = int(round(total * fps))
    if reel.get('trim'):
        head, tail = av.get('trim_head', 0.04), av.get('trim_tail', 0.35)
        if reel.get('end_strike'):                   # with an end card the card takes over sooner
            tail = ecfg.get('after_last_word', 1.0) if end_s else av.get('end_strike_tail', 2.5)
        elif reel.get('hold_after'):                 # keep a moment after his last word (e.g. a smile)
            tail = float(reel['hold_after'])
        s0 = max(0.0, words[0]['start'] - head)
        e0 = min(clip_dur, words[-1]['end'] + tail)
        f0, f1 = int(round(s0 * fps)), int(round(e0 * fps))
        frames = frames[f0:f1]
        voice = voice[int(s0 * SR):int(e0 * SR)].copy()
        k = int(min(tail, 0.3) * SR)                              # fade the echo out, no click
        voice[-k:] *= np.linspace(1, 0, k, dtype=np.float32) ** 2
        for w in words:
            w['start'] -= s0; w['end'] -= s0
        clip_dur = len(frames) / fps
        intro = 0.0
        total = clip_dur + end_s
        nF = int(round(total * fps))
        print(f'  trimmed to the dialogue: {s0:.2f}-{e0:.2f} s of the clip -> {clip_dur:.2f} s')
    # entries with "nocap" (e.g. his scoff-laugh, reel 3) count as speech for trim, music and the
    # end card, but get no caption
    talk = words
    words = [w for w in talk if not w.get('nocap')]
    speech_end = talk[-1]['end'] + intro

    # ---- audio mix
    n = int(total * SR) + SR // 10
    mixb = np.zeros(n, np.float32)
    i0 = int(intro * SR)
    mixb[i0:i0 + len(voice)] += voice[:n - i0]
    env, spans = speech_env(talk, n, intro)
    sp = np.concatenate([mixb[int(a * SR):int(b * SR)] for a, b in spans]) if spans else mixb
    v_db = 20 * np.log10(np.sqrt(np.mean(sp ** 2)) + 1e-9)          # Baba's speaking level
    rel = lambda y, db: 10 ** ((v_db + db - 20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-9)) / 20)
    flashes = [(moved(x[0]), x[1]) for x in reel.get('flashes', [])]   # clip times -> after any cut
    if reel.get('end_strike'):                       # Naresh, 22 Dec 2026: a strike when he finishes
        flashes.append((speech_end + av.get('end_strike_after', 0.2), 1.0))
    if storm:
        if not flashes:
            flashes = [(0.25, 1.0)] if intro > 0.5 else []
            flashes.append((min(speech_end + 0.35, total - 1.2), 0.7))
        real = ROOT / 'brand/sfx/library/lightning-237994.mp3'   # Pixabay (see brand/sfx/LICENSES.md)
        if real.exists():
            strike = ff_audio(real)
            crack = 1.70                                          # the strike sits 1.7 s into the file
            pre = 0.25                                            # keep a little of the build-up before it
            strike = strike[int((crack - pre) * SR):int((crack + 7.5) * SR)]
            strike *= np.minimum(1, np.arange(len(strike)) / (0.08 * SR))
            strike *= np.minimum(1, (len(strike) - np.arange(len(strike))) / (2.0 * SR))
        # a strike inside the dialogue lands its crack in a pause (Naresh, 22 Dec 2026: the strikes
        # weren't heard): the crack is set against Baba's voice (strike_db) and only the words
        # themselves duck it (no bridging of short pauses), so the crack sounds in the pause and the
        # roll stays low under the next words
        env_w, _ = speech_env(words, n, intro, bridge=0.0, tail=0.03, ramp=0.04)
        for k, (t0, strength) in enumerate(flashes):
            inside = spans and spans[0][0] < t0 < spans[-1][1]
            after = spans and t0 >= spans[-1][1]
            if real.exists() and after:                           # the closing strike: its loudest
                th_y = strike                                     # moment set against his voice
                d = int((t0 - pre + 0.05) * SR)
                body = th_y[int(pre * SR):int((pre + 2.5) * SR)]
                w = int(0.25 * SR)
                loud = max((body[i:i + w] for i in range(0, len(body) - w, w // 2)),
                           key=lambda y: float(np.mean(y ** 2)))
            elif real.exists():
                th_y = strike
                d = int((t0 - pre + 0.05) * SR)                   # crack lands with the flash
                loud = th_y[int(pre * SR):int((pre + (0.3 if inside else 2.5)) * SR)]
            else:
                th_y = thunder(seed=7 + k)
                d = int((t0 + 0.12) * SR)                         # sound follows the flash a little
                loud = th_y[:int((0.3 if inside else 1.5) * SR)]
            db = av['strike_db'] if inside else av['end_strike_db'] if (after and real.exists()) else av['thunder_db']
            th_y = th_y * rel(loud, db) * strength
            if d < 0:
                th_y, d = th_y[-d:], 0
            seg = th_y[:max(0, n - d)]
            if inside or after:                                   # the crack may sound in a short pause,
                ew = env_w[d:d + len(seg)]                        # but the roll after it stays under the
                late = np.arange(len(seg)) > int((pre + 0.6) * SR)   # bridged speech envelope, so it
                ew = np.where(late, np.maximum(ew, env[d:d + len(seg)]), ew)   # never pops up between words
                duck = 1 - av['strike_duck'] * ew
            else:
                duck = 1 - 0.7 * env[d:d + len(seg)]              # never fights the voice
            if after and end_s:                                   # the end card's sound takes over:
                tt = (d + np.arange(len(seg))) / SR               # the roll eases down (smoothly) under
                c0 = intro + clip_dur - ecfg.get('roll_fade_lead', 0.5)   # it, so its late burst
                x = np.clip((tt - c0) / ecfg.get('roll_fade', 0.9), 0, 1) # doesn't land as a hit
                duck = duck * (1 - ecfg.get('roll_under_card', 0.85) * x * x * (3 - 2 * x))
            mixb[d:d + len(seg)] += seg * duck
    mname = reel.get('music')
    if mname and mname != 'none':
        mp = ROOT / 'brand/music/library' / mname
        m = ff_audio(mp, offset=float(reel.get('music_start', 0)), duration=total + 1)
        if len(m) < n:
            m = np.tile(m, int(np.ceil(n / max(len(m), 1))) + 1)
        m = m[:n]
        g_gap, g_under = rel(m, av['music_gap_db']), rel(m, av['music_under_db'])
        gain = g_gap + (g_under - g_gap) * env
        t = np.arange(n) / SR
        fade = np.minimum(1, t / 0.8) * np.minimum(1, (total - t) / 1.2).clip(0, 1)
        if end_s:                                          # music leaves before the end card, so the
            x = np.clip((t - (intro + clip_dur - ecfg.get('music_fade_lead', 0.4))) /   # card has only its
                        ecfg.get('music_fade', 0.55), 0, 1)                             # smooth bloom (no beat
            fade = fade * (1 - x * x * (3 - 2 * x))                                     # landing on it)
        mixb += m * gain * fade
    if end_s:                                              # the padlock clank as the logo lands
        ck = ROOT / 'brand/sfx' / f"{ecfg.get('sfx', 'clank')}.wav"
        if not ck.exists():                                # the synthesised kit isn't committed
            import sounds
            sounds.build()
        if ck.exists():
            y = ff_audio(ck)
            d = int((intro + clip_dur + ecfg.get('sfx_at', 0.3)) * SR)
            y = y * rel(y, ecfg.get('sfx_db', -10))
            mixb[d:d + len(y)] += y[:max(0, n - d)]
    if reel.get('trim'):                                   # the roll fades out with the last frame
        kf = int(0.6 * SR); e1 = int(total * SR)
        mixb[max(0, e1 - kf):e1] *= np.linspace(1, 0, min(kf, e1), dtype=np.float32) ** 1.5
        mixb[e1:] = 0
    tmp_wav = ROOT / 'output' / f'{folder.name}_mix.wav'
    tmp_wav.parent.mkdir(exist_ok=True)
    pk = np.abs(mixb).max()
    if pk > 0.98:
        mixb *= 0.98 / pk
    sf.write(tmp_wav, mixb, SR)

    # ---- captions (word-by-word, current word gold)
    texts = [clean(w['text']) for w in words]
    chunks = caption_chunks(fonts, th, texts)
    c = th['captions']; col = th['colors']
    cap_cache = {}

    def caption_at(t):
        tt = t - intro
        for ci, idx in enumerate(chunks):
            a = words[idx[0]]['start'] - 0.05
            b = words[chunks[ci + 1][0]]['start'] - 0.05 if ci + 1 < len(chunks) else words[-1]['end'] + 0.6
            if a <= tt < b:
                hi = 0
                for j, wi in enumerate(idx):
                    if tt >= words[wi]['start'] - 0.03:
                        hi = j
                return ci, hi
        return None, None

    name = th['name']
    name_img = text_line_image(fonts, name['text'].split(), name['size'], name['weight'], 5, col,
                               gold_words=[True] * len(name['text'].split()))
    cap_y = av.get('captions_center_y', c['center_y'])

    # sky mask for lightning: strongest at the top, gone by ~55% height, only in dark pixels
    yy = np.linspace(0, 1, H, dtype=np.float32)[:, None]
    sky_v = np.clip(1 - yy / 0.55, 0, 1) ** 1.3
    wm = None                                             # corner mark (Naresh, 22 Dec 2026)
    wcfg = av.get('watermark') or {}
    if wcfg.get('show'):
        wim = cv2.imread(str(ROOT / wcfg['file']), cv2.IMREAD_UNCHANGED)
        ws_ = float(wcfg.get('scale', 1.0))
        wim = cv2.resize(wim, None, fx=ws_, fy=ws_, interpolation=cv2.INTER_AREA)
        wpad = int(round(wcfg.get('pad', 18) * ws_))
        wm = (wim, wcfg['right'] - wim.shape[1] + wpad, wcfg['top'] - wpad, float(wcfg.get('alpha', 0.9)))
    ec = None
    if end_s:
        logo = cv2.imread(str(ROOT / ecfg['logo']), cv2.IMREAD_UNCHANGED)
        ld, ring, m = int(ecfg['logo_d']), int(ecfg.get('ring', 3)), 8
        logo = cv2.resize(logo, (ld, ld), interpolation=cv2.INTER_AREA)
        ink = cv2.imread(str(ROOT / 'brand/logo/wordmark.png'), cv2.IMREAD_UNCHANGED)
        ink = [int(v) for v in ink[ink[..., 3] > 200][:, :3].mean(0)]
        card = np.zeros((ld + 2 * m, ld + 2 * m, 4), np.uint8)
        card[m:m + ld, m:m + ld] = logo
        if ring:
            ringc = np.zeros_like(card)
            cv2.circle(ringc, (m + ld // 2, m + ld // 2), ld // 2 + ring // 2, ink + [255], ring, cv2.LINE_AA)
            a = ringc[..., 3:4] / 255.0
            card = (ringc * a + card * (1 - a)).astype(np.uint8)
            card[..., 3] = np.maximum(card[..., 3], ringc[..., 3])
        lines = []                                       # the words under the logo (theme end_card.lines)
        for L in ecfg.get('lines', []):
            ws = str(L['text']).split()
            img = text_line_image(fonts, ws, L['size'], L.get('weight', 600), L.get('stroke', 4), col,
                                  gold_words=[bool(L.get('gold'))] * len(ws))[..., [2, 1, 0, 3]]
            lines.append((img, L['y'], float(L.get('at', 0.4))))
        ec = (card, lines)
    ease = lambda x: 1 - (1 - min(1.0, max(0.0, x))) ** 3
    hook = None                                           # Naresh, 22 Dec 2026: the opening question as
    if reel.get('hook'):                                  # big text from frame 1, for sound-off scrollers
        hz = av.get('hook') or {}
        lines = [ln.split() for ln in str(reel['hook']).split('\n') if ln.strip()]
        size = hz.get('size', 64)
        while True:                                       # shrink to fit the safe width, never wrap
            imgs = [text_line_image(fonts, ws, size, hz.get('weight', 800), hz.get('stroke', 6), col,
                                    gold_words=[k == hz.get('gold_line', 0)] * len(ws))[..., [2, 1, 0, 3]]
                    for k, ws in enumerate(lines)]
            if max(im.shape[1] for im in imgs) <= hz.get('max_width', 940) or size <= 44:
                break
            size -= 2
        first_end = next((w['end'] for w in words if w['text'].rstrip().endswith(('?', '।', '!'))), 3.0)
        hook = (imgs, intro + first_end + hz.get('hold', 0.3), hz.get('fade', 0.35), hz.get('y', 470),
                hz.get('gap', 14))

    out = ROOT / 'output' / f'{folder.name}.mp4'
    target = av.get('loudness', th['audio']['loudness'])

    def integrated(path, af=None):
        cmd = ['ffmpeg', '-hide_banner', '-nostats', '-i', str(path)]
        cmd += ['-af', (af + ',' if af else '') + 'ebur128', '-f', 'null', '-']
        err = subprocess.run(cmd, capture_output=True, text=True).stderr
        return float([ln for ln in err.splitlines() if ln.strip().startswith('I:')][-1].split()[1])

    # Levels are already balanced against Baba's voice above, so no compressor here (it would
    # squash the voice and push the thunder/music up): gain to the target, then a peak limiter.
    lim = f'alimiter=limit={av.get("limit", 0.7)}:attack=3:release=80:level=false'   # peak ceiling (AAC headroom)
    g = target - integrated(tmp_wav)
    for _ in range(3):                                                     # the limiter eats a little: correct for it
        got = integrated(tmp_wav, f'volume={g:.2f}dB,{lim}')
        if abs(got - target) < 0.4:
            break
        g += target - got
    af = f'volume={g:.2f}dB,{lim}'
    print(f'  master: gain {g:+.2f} dB -> {got:.1f} LUFS (target {target})')
    cmd = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{Wo}x{Ho}',
           '-r', f'{fps:g}', '-i', '-', '-i', str(tmp_wav),
           '-af', af,
           '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20', '-pix_fmt', 'yuv420p',
           '-c:a', 'aac', '-b:a', '192k', '-ar', '48000', '-shortest', '-movflags', '+faststart', str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    check_times = sorted({0.1, 0.3, intro + 0.05} | {intro + (words[ch[0]]['start'] + words[ch[-1]]['end']) / 2 for ch in chunks} | {total - 0.3})
    checks = {}
    if reel.get('steady_head'):                         # Naresh, 22 Dec 2026: "moving his head too much"
        from steady import steady_head
        sh = reel['steady_head']
        st = steady_head(frames, sh['box'], float(sh.get('amount', 0.6)), fps)
        print(f"  head calmed: quick sway {st['before']:.0f} -> {st['after']:.0f} px, "
              f"head speed {st['speed_before']:.0f} -> {st['speed_after']:.0f} px/s")
    first = frames[0]
    living = LivingSky(first, others=frames[::5]) if reel.get('living_sky') else None
    if living is not None:
        print(f'  living sky: painted bolt {"found, hidden between flashes" if living.has_bolt else "none"}; '
              f'horizon y {living.ridge.min()}-{living.ridge.max()}')
    lz = av.get('lantern') or {}
    lamp = LanternFlame(first, **{k: lz[k] for k in ('sway_px', 'stretch', 'flicker', 'glow') if k in lz}) \
        if reel.get('lantern', lz.get('show', True)) else None   # `lantern: false` for a scene with no lantern
    if lamp is not None:
        print(f'  lantern flame: {"found at x %d, wick y %d, moving softly" % (lamp.cx, lamp.base) if lamp.ok else "not found (left still)"}')
    for fi in range(nF):
        t = fi / fps
        v = flash_env(t, flashes) if storm else 0.0
        if t < intro:                                       # storm intro: first frame, settling zoom
            p = t / intro
            z = 1 + av['intro_zoom'] * (1 - p) ** 2
            src = living.frame(first, t, v) if living is not None else first
            M = cv2.getRotationMatrix2D((W / 2, H * 0.55), 0, z)
            fr = cv2.warpAffine(src, M, (W, H), borderMode=cv2.BORDER_REFLECT)
        else:
            k = min(int((t - intro) * fps), len(frames) - 1)
            fr = frames[k].copy()
            if living is not None:
                fr = living.frame(fr, t, v)
        if lamp is not None:
            fr = lamp.frame(fr, t)
        if storm and living is None:
            if v > 0.01:
                dark = 1 - cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
                fr = apply_flash(fr, sky_v * dark, v)
        te = t - intro - clip_dur
        if end_s and te >= 0:                               # signature end card over the last frame
            p = ease(te / 0.45)
            fr = (fr.astype(np.float32) * (1 - ecfg.get('dim', 0.82) * p)).astype(np.uint8)
            card, lines = ec
            zs = 0.9 + 0.1 * ease(te / 0.6)
            cimg = cv2.resize(card, None, fx=zs, fy=zs, interpolation=cv2.INTER_AREA)
            blend(fr, cimg, (W - cimg.shape[1]) // 2, int(ecfg['logo_cy'] - cimg.shape[0] / 2), min(1, te / 0.35))
            for img, ly, at in lines:
                blend(fr, img, (W - img.shape[1]) // 2, int(ly - img.shape[0] / 2), ease((te - at) / 0.35))
            if wm is not None and p < 1:
                blend(fr, wm[0], wm[1], wm[2], wm[3] * (1 - p))
        else:
            if wm is not None:
                blend(fr, wm[0], wm[1], wm[2], wm[3])
            if hook is not None and t < hook[1]:
                himgs, hend, hfade, hy, hgap = hook
                a = min(1.0, (hend - t) / hfade)
                for im in himgs:
                    blend(fr, im, (W - im.shape[1]) // 2, hy, a)
                    hy += im.shape[0] + hgap
            ci, hi = caption_at(t)
            if ci is not None:
                key = (ci, hi)
                if key not in cap_cache:
                    ws = [texts[i] for i in chunks[ci]]
                    cap_cache[key] = text_line_image(fonts, ws, c['size'], c['weight'], c['stroke'], col, hi=hi)[..., [2, 1, 0, 3]]
                im = cap_cache[key]
                blend(fr, im, (W - im.shape[1]) // 2, int(cap_y - im.shape[0] / 2))
        if av.get('show_name', True):
            blend(fr, name_img[..., [2, 1, 0, 3]], (W - name_img.shape[1]) // 2, name['y'], name['alpha'])
        for ct in check_times:
            if abs(t - ct) < 0.5 / fps and ct not in checks:
                checks[ct] = cv2.resize(fr, (W // 3, H // 3))
        if sc != 1.0:
            fr = cv2.resize(fr, (Wo, Ho), interpolation=cv2.INTER_AREA)
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    proc.wait()
    if proc.returncode:
        raise SystemExit('ffmpeg failed')
    if checks:
        row = [checks[k] for k in sorted(checks)]
        cols = 4
        while len(row) % cols:
            row.append(np.zeros_like(row[0]))
        grid = np.vstack([np.hstack(row[i:i + cols]) for i in range(0, len(row), cols)])
        cv2.imwrite(str(ROOT / 'output' / f'{folder.name}_check.jpg'), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
    tmp_wav.unlink(missing_ok=True)
    print(f'speech {spans[0][0]:.2f}-{spans[-1][1]:.2f} s, {len(chunks)} caption chunks, flashes {flashes}')
    print(f'  -> {out.relative_to(ROOT)}  (+ _check.jpg)')
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('reel')
    ap.add_argument('--preview', action='store_true')
    a = ap.parse_args()
    compose(a.reel, a.preview)
