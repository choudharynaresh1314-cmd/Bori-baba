"""Render one Bori Baba reel.

    python engine/render.py reels/<folder>              # -> output/<folder>.mp4 (+ QA sheets)
    python engine/render.py reels/<folder> --preview    # half-size, faster, for a quick look

Reads reels/<folder>/reel.yaml (content only: words, audio, shots, effects) and the locked
look in brand/theme.yaml. Baba's mouth follows the voice with Rhubarb phoneme lip sync, using
seven mouth shapes made from character/master.png (engine/mouths.py). Around him: slow camera
drift, breathing, drifting smoke, a flickering lantern, dust in the light, grain, Hindi
word-by-word captions, a hook or a follower's question at the top, and the end card.

Outputs (output/ is not committed):
  <folder>.mp4         the reel (1080x1920, 30 fps, H.264 + AAC, -14 LUFS)
  <folder>_check.jpg   one frame per line + the end card
  <folder>_lips.jpg    mouth close-ups every 0.1 s, one row per line
  <folder>_cover.jpg   a cover frame with the hook (for the Reels cover picker)
"""
import argparse
import math
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import librosa
import numpy as np
import soundfile as sf
import yaml
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'engine'))
import mouths   # noqa: E402
from motion import Motion   # noqa: E402
import sounds   # noqa: E402
import timing   # noqa: E402

SR = timing.SR
REEL_KEYS = {'title', 'format', 'hook', 'question', 'asked_by', 'audio', 'music', 'music_db',
             'end_card', 'lines', 'caption', 'hashtags', 'notes'}
LINE_KEYS = {'say', 'captions', 'audio', 'shot', 'punch', 'lock', 'sfx', 'start', 'end', 'note'}
PUNCT = tuple(',.?!।…:;—')


# ---------------------------------------------------------------- loading
def load_yaml(p):
    return yaml.safe_load(Path(p).read_text(encoding='utf-8'))


def load_reel(folder):
    reel = load_yaml(folder / 'reel.yaml')
    bad = set(reel) - REEL_KEYS
    if bad:
        raise SystemExit(f'reel.yaml: unknown keys {sorted(bad)} (reels carry content only; the look is in brand/theme.yaml)')
    if not reel.get('lines'):
        raise SystemExit('reel.yaml: no lines')
    for i, l in enumerate(reel['lines'], 1):
        bad = set(l) - LINE_KEYS
        if bad:
            raise SystemExit(f'line {i}: unknown keys {sorted(bad)}')
        if not str(l.get('say', '')).strip():
            raise SystemExit(f'line {i}: empty say')
    return reel


class Fonts:
    def __init__(self, path):
        self.path = str(path); self.cache = {}

    def get(self, size, weight):
        k = (size, weight)
        if k not in self.cache:
            f = ImageFont.truetype(self.path, size, layout_engine=ImageFont.Layout.RAQM)
            f.set_variation_by_axes([weight, 100])
            self.cache[k] = f
        return self.cache[k]


# ---------------------------------------------------------------- text images (RGBA numpy)
def _parse_marks(text):
    """'[[word]]' marks a gold word. Returns [(word, gold)]."""
    out = []
    for w in text.split():
        g = w.startswith('[[') or w.endswith(']]')
        out.append((w.replace('[[', '').replace(']]', ''), g))
    return out


def text_line_image(fonts, words, size, weight, stroke, colors, hi=None, gold_words=None):
    """One line of words; word index `hi` (or words flagged gold) drawn in gold."""
    f = fonts.get(size, weight)
    tmp = ImageDraw.Draw(Image.new('L', (8, 8)))
    space = tmp.textlength(' ', font=f)
    widths = [tmp.textlength(w, font=f) for w in words]
    W = int(sum(widths) + space * (len(words) - 1) + 2 * stroke + 8)
    H = int(size * 1.75 + 2 * stroke)
    im = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    x = stroke + 4
    for i, (w, wd) in enumerate(zip(words, widths)):
        gold = (i == hi) or (gold_words is not None and gold_words[i])
        col = tuple(colors['gold'] if gold else colors['cream']) + (255,)
        d.text((x, stroke + size * 0.18), w, font=f, fill=col, stroke_width=stroke,
               stroke_fill=tuple(colors['ink']) + (255,))
        x += wd + space
    return np.asarray(im)


def blend(frame, rgba, x, y, opacity=1.0):
    """Alpha-composite rgba (h, w, 4 uint8) onto frame at top-left (x, y)."""
    h, w = rgba.shape[:2]
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0 or opacity <= 0:
        return
    src = rgba[y0 - y:y1 - y, x0 - x:x1 - x]
    a = src[..., 3:4].astype(np.float32) * (opacity / 255.0)
    roi = frame[y0:y1, x0:x1].astype(np.float32)
    frame[y0:y1, x0:x1] = (roi * (1 - a) + src[..., :3].astype(np.float32) * a + 0.5).astype(np.uint8)


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


# ---------------------------------------------------------------- the studio
class Studio:
    def __init__(self, scale=1.0):
        self.th = load_yaml(ROOT / 'brand/theme.yaml')
        self.ch = load_yaml(ROOT / 'character/baba.yaml')
        self.fonts = Fonts(ROOT / self.th['font'])
        v = self.th['video']
        self.k = scale                                   # 0.5 for previews
        self.W, self.H, self.fps = int(v['width'] * scale), int(v['height'] * scale), v['fps']
        self.colors = self.th['colors']
        self._build_canvases()
        self._build_layers()

    # ---- art
    def _build_canvases(self):
        c = self.th['canvas']
        W, H, iy = c['width'], c['height'], c['image_y']
        self.iy = iy
        img = np.asarray(Image.open(ROOT / 'character' / self.ch['image']).convert('RGB'))
        blur = cv2.GaussianBlur(img, (0, 0), 1.2)                     # gentle sharpen for close shots
        img = cv2.addWeighted(img, 1.5, blur, -0.5, 0)
        ih, iw = img.shape[:2]
        small = cv2.resize(img, (W // 8, H // 8), interpolation=cv2.INTER_AREA)
        bg = cv2.resize(cv2.GaussianBlur(small, (0, 0), 6), (W, H), interpolation=cv2.INTER_LINEAR)
        bg = cv2.convertScaleAbs(bg, alpha=0.38)
        a = np.ones((ih, 1), np.float32)
        ft, fb = 90, 140
        a[:ft, 0] = np.linspace(0, 1, ft) ** 1.5
        a[-fb:, 0] = np.linspace(1, 0, fb) ** 1.5
        a = a[..., None]
        states = mouths.make_all(img, self.ch['mouth'])
        states = {k: mouths.apply_cover(v, self.ch.get('cover')) for k, v in states.items()}
        self.mouth_change = mouths.mouth_diffs(states, self.ch['mouth'])
        self.canvas = {}
        for s, im in states.items():
            cv = bg.copy()
            cv[iy:iy + ih, :iw] = (im.astype(np.float32) * a + cv[iy:iy + ih, :iw].astype(np.float32) * (1 - a)).astype(np.uint8)
            self.canvas[s] = cv
        self.canvas_size = (W, H)
        self.floor = iy + self.ch['floor_y']
        # lantern glow (quarter resolution, canvas space)
        q = 4
        lx, ly = self.ch['lantern'][0] / q, (self.ch['lantern'][1] + iy) / q
        r = self.th['ambient']['lantern']['radius'] / q
        Y, X = np.mgrid[0:H // q, 0:W // q].astype(np.float32)
        d2 = (X - lx) ** 2 + (Y - ly) ** 2
        self.glow_q = (np.exp(-d2 / (r * r)) + 0.35 * np.exp(-d2 / ((r * 2.4) ** 2))).astype(np.float32)
        self.motion = Motion(self.ch, self.th, (W, H), iy)

    def _build_layers(self):
        W, H, k = self.W, self.H, self.k
        rng = np.random.default_rng(7)
        amb = self.th['ambient']
        # smoke: periodic fractal noise (FFT), two layers, quarter resolution
        qh, qw = H // 4, W // 4
        self.smoke_tiles = []
        for seed in (11, 12):
            r = np.random.default_rng(seed)
            n = r.standard_normal((qh * 2, qw))
            fy = np.fft.fftfreq(qh * 2)[:, None]; fx = np.fft.fftfreq(qw)[None, :]
            f = np.sqrt(fx ** 2 + (fy * 1.6) ** 2); f[0, 0] = 1
            n = np.real(np.fft.ifft2(np.fft.fft2(n) / f ** 1.35))
            n = (n - n.min()) / (n.max() - n.min())
            self.smoke_tiles.append(np.clip((n - 0.42) * 2.4, 0, 1) ** 1.4)
        Yq, Xq = np.mgrid[0:qh, 0:qw].astype(np.float32)
        top = 1 - ease_arr(Yq / qh / 0.55)
        right = ease_arr((Xq / qw - 0.45) / 0.55)
        face_hole = 1 - 0.75 * np.exp(-(((Xq / qw - 0.5) / 0.22) ** 2 + ((Yq / qh - 0.33) / 0.12) ** 2))
        self.smoke_mask = (np.clip(0.35 + 0.65 * np.maximum(top, right), 0, 1) * face_hole).astype(np.float32)
        # dust specks
        n = amb['dust']['count']
        self.dust = dict(x=rng.uniform(0, W, n), y=rng.uniform(0, H, n), v=rng.uniform(8, 26, n) * k,
                         ph=rng.uniform(0, 6.28, n), r=rng.choice([1, 1, 2, 2, 3], n) * max(k, 0.5),
                         tw=rng.uniform(0.4, 1.6, n))
        self.dust_layer = np.zeros((H, W, 3), np.uint8)
        self.xs = np.arange(W, dtype=np.float32)
        self.ys = np.arange(H, dtype=np.float32)
        # vignette
        Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
        rr = ((X - W / 2) / (W * 0.62)) ** 2 + ((Y - H * 0.45) / (H * 0.62)) ** 2
        v = np.clip(1 - amb['vignette'] * rr, 0.25, 1)
        self.vignette = cv2.merge([(v * 255).astype(np.uint8)] * 3)
        # grain
        self.grain = [cv2.merge([np.clip(128 + rng.standard_normal((H, W)) * 22, 0, 255).astype(np.uint8)] * 3)
                      for _ in range(6)]
        # flicker curve
        self.flick_ph = rng.uniform(0, 6.28, 4)
        # name watermark
        nm = self.th['name']
        self.name_img = self._scaled(text_line_image(self.fonts, nm['text'].split(), nm['size'], nm['weight'], 4, self.colors,
                                                     gold_words=[True] * len(nm['text'].split())))

    def _scaled(self, rgba):
        if self.k == 1.0:
            return rgba
        return cv2.resize(rgba, None, fx=self.k, fy=self.k, interpolation=cv2.INTER_AREA)

    # ---- camera
    def matrix(self, shot, zoom=1.0, breath=1.0, shake=(0.0, 0.0)):
        s = self.th['shots'][shot]
        S = s['scale'] * zoom * self.k
        cx, cy = s['center']
        fl = self.floor
        return np.float32([[S, 0, -S * cx + self.W / 2 + shake[0]],
                           [0, S * breath, S * (fl - breath * fl - cy) + self.H / 2 + shake[1]]])

    @staticmethod
    def apply(M, p):
        return (M[0, 0] * p[0] + M[0, 1] * p[1] + M[0, 2], M[1, 0] * p[0] + M[1, 1] * p[1] + M[1, 2])

    def flicker(self, t):
        p = self.flick_ph
        return (0.80 + 0.09 * math.sin(2 * math.pi * 1.3 * t + p[0]) + 0.06 * math.sin(2 * math.pi * 3.7 * t + p[1])
                + 0.05 * math.sin(2 * math.pi * 7.9 * t + p[2]) * math.sin(2 * math.pi * 0.6 * t + p[3]))

    # ---- one frame
    def frame(self, t, state, M, glint=0.0, disp=None):
        W, H = self.W, self.H
        amb = self.th['ambient']
        if disp is None:
            fr = cv2.warpAffine(self.canvas[state], M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        else:   # camera (scale + shift) and body movement in one remap
            Mi = cv2.invertAffineTransform(M)
            px = np.tile((Mi[0, 0] * self.xs + Mi[0, 2])[None, :], (H, 1))
            py = np.tile((Mi[1, 1] * self.ys + Mi[1, 2])[:, None], (1, W))
            d = cv2.remap(disp, px / 4, py / 4, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            fr = cv2.remap(self.canvas[state], px - d[..., 0], py - d[..., 1], cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)
        # lantern glow
        Mq = M.copy(); Mq[:, 2] /= 4; Mq[:, :2] *= 1.0
        g = cv2.warpAffine(self.glow_q, Mq, (W // 4, H // 4), flags=cv2.INTER_LINEAR)
        g = cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR)
        lvl = amb['lantern']['strength'] * self.flicker(t)
        glow = cv2.merge([cv2.convertScaleAbs(g, alpha=255 * lvl * c) for c in (1.0, 0.58, 0.22)])
        fr = cv2.add(fr, glow)
        # smoke (screen blend)
        off = int(t * amb['smoke']['speed'] * self.k / 4)
        sm = 0
        for i, tile in enumerate(self.smoke_tiles):
            o = (off * (1 + 0.6 * i)) % tile.shape[0]
            sl = np.roll(tile, -int(o), axis=0)[:H // 4]
            sm = sm + sl * 0.5
        sm = (sm * self.smoke_mask * (255 * amb['smoke']['alpha'])).astype(np.uint8)
        sm = cv2.resize(sm, (W, H), interpolation=cv2.INTER_LINEAR)
        smoke = cv2.merge([cv2.convertScaleAbs(sm, alpha=a) for a in (0.78, 0.70, 0.62)])
        fr = cv2.add(fr, cv2.multiply(cv2.bitwise_not(fr), smoke, scale=1 / 255))
        # dust
        d = self.dust
        self.dust_layer.fill(0)
        xs = d['x'] + 16 * self.k * np.sin(0.35 * t + d['ph'])
        ys = (d['y'] - d['v'] * t) % H
        tw = 0.5 + 0.5 * np.sin(d['tw'] * t * 2 + d['ph'])
        for x, y, r, b in zip(xs, ys, d['r'], tw):
            c = int(200 * b * amb['dust']['alpha'])
            cv2.circle(self.dust_layer, (int(x), int(y)), int(max(1, r)), (c, int(c * 0.85), int(c * 0.62)), -1, cv2.LINE_AA)
        fr = cv2.add(fr, self.dust_layer)
        # padlock glint
        if glint > 0:
            gx, gy = self.ch['padlock'][0] - 22, self.ch['padlock'][1] + self.iy - 30
            if disp is not None:
                ddx, ddy = self.motion.at(disp, gx, gy); gx += ddx; gy += ddy
            px, py = self.apply(M, (gx, gy))
            L = int(70 * self.k * glint) + 1
            star = np.zeros_like(fr)
            c = (int(255 * glint), int(235 * glint), int(190 * glint))
            cv2.line(star, (int(px - L), int(py)), (int(px + L), int(py)), c, max(1, int(3 * self.k)), cv2.LINE_AA)
            cv2.line(star, (int(px), int(py - L)), (int(px), int(py + L)), c, max(1, int(3 * self.k)), cv2.LINE_AA)
            cv2.circle(star, (int(px), int(py)), max(2, int(9 * self.k * glint)), c, -1, cv2.LINE_AA)
            star = cv2.GaussianBlur(star, (0, 0), 1.5)
            fr = cv2.add(fr, star)
        # vignette + grain
        fr = cv2.multiply(fr, self.vignette, scale=1 / 255)
        gk = amb['grain']
        fr = cv2.addWeighted(fr, 1.0, self.grain[int(t * self.fps) % len(self.grain)], gk, -128 * gk)
        return fr


def ease_arr(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


# ---------------------------------------------------------------- captions
def chunk_words(fonts, th, words):
    """Group words into caption chunks: <= max_words, <= max_width, break after punctuation."""
    c = th['captions']
    f = fonts.get(c['size'], c['weight'])
    tmp = ImageDraw.Draw(Image.new('L', (8, 8)))
    chunks, cur = [], []
    for i, w in enumerate(words):
        trial = ' '.join([words[j] for j in cur] + [w])
        if cur and (len(cur) >= c['max_words'] or tmp.textlength(trial, font=f) > c['max_width']):
            chunks.append(cur); cur = []
        cur.append(i)
        if w.endswith(PUNCT):
            chunks.append(cur); cur = []
    if cur:
        chunks.append(cur)
    return chunks


# ---------------------------------------------------------------- audio
def load_audio(p):
    y, _ = librosa.load(p, sr=SR, mono=True)
    return y


def find_word(words, key):
    key = str(key).strip().lower()
    for i, w in enumerate(words):
        if key and key in w.lower():
            return i
    return None


def build_timeline(reel, folder, th):
    """Voice track with lead-in, line times, word times (all in program seconds)."""
    au = th['audio']
    lines = reel['lines']
    if all(l.get('audio') for l in lines):
        voice, times = timing.assemble(lines, folder, au['gap'])
    elif reel.get('audio'):
        y = load_audio(folder / reel['audio'])
        yt, idx = librosa.effects.trim(y, top_db=45)
        voice = yt
        times = timing.split_single(voice, lines) if len(lines) > 1 else [(0.0, len(voice) / SR)]
    else:
        raise SystemExit('No audio: set `audio:` on every line, or one `audio:` for the whole reel.')
    for i, l in enumerate(lines):          # manual overrides (seconds in the voice file)
        a, b = times[i]
        times[i] = (float(l.get('start', a)), float(l.get('end', b)))
    lead = au['lead_in']
    end_s = th['end_card']['seconds'] if reel.get('end_card', True) else 0.0
    voice_end = lead + len(voice) / SR
    total = voice_end + au['tail'] + end_s
    y = np.zeros(int(total * SR) + SR // 10, np.float32)
    y[int(lead * SR):int(lead * SR) + len(voice)] = voice
    times = [(a + lead, b + lead) for a, b in times]
    words = []
    for l, (a, b) in zip(lines, times):
        text = str(l.get('captions', l['say']))
        words.append(timing.word_times(text, y, a, b))
    return y, times, words, voice_end + au['tail'], total


def mix(th, reel, voice, sfx_events, total, music_name):
    au = th['audio']
    n = len(voice)
    out = voice.astype(np.float32).copy()
    mpath = ROOT / 'brand/music' / f'{music_name}.wav'
    if music_name and music_name != 'none':
        if not mpath.exists():
            sounds.build()
        m, _ = librosa.load(mpath, sr=SR, mono=True)
        m = np.tile(m, int(np.ceil(n / len(m))) + 1)[:n]
        hop = 512
        rms = librosa.feature.rms(y=voice, frame_length=2048, hop_length=hop)[0]
        env = np.clip(rms / (np.percentile(rms, 90) + 1e-9) * 3, 0, 1)
        env = np.convolve(env, np.ones(25) / 25, mode='same')
        env = np.interp(np.arange(n), np.arange(len(env)) * hop, env)
        gain_db = float(reel.get('music_db', au['music_db'])) + au['duck_db'] * env
        fade = np.minimum(1, np.arange(n) / (0.6 * SR)) * np.minimum(1, (n - np.arange(n)) / (1.2 * SR))
        out += m * (10 ** (gain_db / 20)) * fade
    for t, name in sfx_events:
        p = ROOT / 'brand/sfx' / f'{name}.wav'
        if not p.exists():
            sounds.build()
        if not p.exists():
            print(f'  WARNING: unknown sound effect {name!r} (skipped)'); continue
        s, _ = librosa.load(p, sr=SR, mono=True)
        g = 10 ** (au['sfx_db'].get(name, -10) / 20)
        i = int(t * SR)
        if i >= n:
            continue
        s = s[:n - i]
        out[i:i + len(s)] += s * g
    peak = np.abs(out).max()
    if peak > 0.98:
        out *= 0.98 / peak
    return out


# ---------------------------------------------------------------- main render
def render(folder, preview=False):
    folder = Path(folder).resolve()
    reel = load_reel(folder)
    studio = Studio(scale=0.5 if preview else 1.0)
    th, fps, W, H, k = studio.th, studio.fps, studio.W, studio.H, studio.k
    lines = reel['lines']
    name = folder.name + ('_preview' if preview else '')
    out_dir = ROOT / 'output'; out_dir.mkdir(exist_ok=True)

    y, times, words, speech_end, total = build_timeline(reel, folder, th)
    nF = int(total * fps)
    print(f'{folder.name}: {len(lines)} lines, {total:.1f} s, {nF} frames')
    for i, ((a, b), l) in enumerate(zip(times, lines), 1):
        print(f'  line {i}: {a:5.2f}-{b:5.2f}s  {l["say"][:60]}')

    # lip sync
    states = timing.rhubarb_states(y, times, [{'say': ''} for _ in lines], fps, nF)
    if states is None:
        print('  lip sync: loudness-based (Rhubarb unavailable - run `npm install`)')
        states = timing.mouth_states(y, fps, nF)
    else:
        print('  lip sync: Rhubarb phonemes')
    for i, (a, b) in enumerate(times, 1):
        f0, f1 = int(a * fps), int(b * fps)
        seg = states[f0:f1]
        ch = sum(1 for p, q in zip(seg, seg[1:]) if p != q)
        pace = ch / max(b - a, 0.1)
        flag = '  WARNING: too fast' if pace > 8 else ('  WARNING: mouth barely moves' if pace < 2 else '')
        print(f'  mouth pace line {i}: {pace:.1f} changes/s{flag}')
    print('  mouth change vs closed: ' + ', '.join(f'{s} {v:.1f}' for s, v in studio.mouth_change.items()))
    covered = studio.ch.get('cover', {}).get('enabled', False)    # hood over the mouth: only the jaw shows
    for s_, lo in ((('slight', 2), ('open', 3), ('wide', 3.5)) if covered else (('slight', 4), ('open', 7), ('wide', 9))):
        if studio.mouth_change[s_] < lo:
            print(f'  lip sync WARNING: {s_} mouth too subtle ({studio.mouth_change[s_]:.1f} < {lo}) - raise its drop in character/baba.yaml')

    # shots per line
    cyc = th['cycle']
    shots = []
    for i, l in enumerate(lines):
        s = l.get('shot') or ('close' if l.get('punch') else cyc[i % len(cyc)])
        if s not in th['shots']:
            raise SystemExit(f'line {i + 1}: unknown shot {s!r} (wide, medium, close)')
        shots.append(s)
    cut = [a - 0.06 for a, b in times]

    # effects + sounds
    sfx, punches, glints = [], [], []
    for i, (l, (a, b), wt) in enumerate(zip(lines, times, words)):
        wl = [w for _, _, w in wt]
        def at_time(key, default):
            if key in (None, True):
                return default
            j = find_word(wl, key)
            if j is None:
                print(f'  WARNING line {i + 1}: word {key!r} not found, using line start')
                return default
            return wt[j][0]
        if l.get('punch'):
            tp = at_time(l['punch'], a)
            punches.append(tp); sfx.append((max(0, tp - 0.03), 'boom'))
        if l.get('lock'):
            tl = at_time(l['lock'], a + 0.1)
            glints.append(tl); sfx.append((tl, 'clank'))
        items = l.get('sfx') or []
        if isinstance(items, str):
            items = [items]
        for it in items:
            if isinstance(it, str):
                sfx.append((a, it))
            else:
                sfx.append((at_time(it.get('at'), a), it['name']))
    if reel.get('end_card', True):
        sfx.append((speech_end + 0.05, 'clank'))

    studio.motion.make_plan(times, words, punches, glints, y, SR, fps, nF)
    audio = mix(th, reel, y, sfx, total, reel.get('music', 'drone'))
    wav = out_dir / f'{name}_audio.wav'
    sf.write(wav, audio, SR)

    # overlays
    colors, fonts = studio.colors, studio.fonts
    cap = th['captions']
    cap_cache = {}
    line_chunks = [chunk_words(fonts, th, [w for _, _, w in wt]) for wt in words]

    def caption_img(li, ci, hi):
        key = (li, ci, hi)
        if key not in cap_cache:
            ws = [words[li][j][2] for j in line_chunks[li][ci]]
            cap_cache[key] = studio._scaled(text_line_image(fonts, ws, cap['size'], cap['weight'], cap['stroke'], colors, hi=hi))
        return cap_cache[key]

    top_img = None
    if reel.get('question'):
        top_img = studio._scaled(question_card(fonts, th, reel['question'], reel.get('asked_by')))
    elif reel.get('hook'):
        top_img = studio._scaled(hook_image(fonts, th, reel['hook']))
    top_until = times[0][1] + 0.2
    end_imgs = end_card_images(fonts, th) if reel.get('end_card', True) else None
    end_imgs = [studio._scaled(e) for e in end_imgs] if end_imgs else None

    # QA sample frames
    check_at = [int(((a + b) / 2) * fps) for a, b in times] + [nF - int(0.3 * fps)]
    lips_rows = {i: [int(f) for f in np.arange(a, b, 0.1) * fps][:30] for i, (a, b) in enumerate(times)}
    lip_frames = {f: i for i, fs in lips_rows.items() for f in fs}
    checks, lips = {}, {i: [] for i in lips_rows}
    cover = None

    ff = shutil.which('ffmpeg')
    if not ff:
        raise SystemExit('ffmpeg not found')
    mp4 = out_dir / f'{name}.mp4'
    COMP = 'acompressor=threshold=-20dB:ratio=3:attack=4:release=90:makeup=2,alimiter=limit=0.8:level=false'
    LN = f'loudnorm=I={th["audio"]["loudness"]}:TP=-1.5:LRA=11'
    r = subprocess.run([ff, '-hide_banner', '-i', str(wav), '-af', COMP + ',' + LN + ':print_format=json', '-f', 'null', '-'],
                       capture_output=True, text=True)
    try:                                     # two-pass loudness: measure, then apply linearly
        import json
        js = json.loads(r.stderr[r.stderr.rindex('{'):r.stderr.rindex('}') + 1])
        LN += (f":measured_I={js['input_i']}:measured_TP={js['input_tp']}:measured_LRA={js['input_lra']}"
               f":measured_thresh={js['input_thresh']}:offset={js['target_offset']}:linear=true")
    except Exception:
        print('  WARNING: loudness measurement failed, using one-pass loudnorm')
    cmd = [ff, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(fps),
           '-i', '-', '-i', str(wav),
           '-af', COMP + ',' + LN, '-ar', '48000',
           '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '19' if not preview else '24', '-pix_fmt', 'yuv420p',
           '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart', str(mp4)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    amb = th['ambient']
    mbox = studio.ch['mouth']['box']
    end_t0 = speech_end
    try:
        for f in range(nF):
            t = f / fps
            li = max([i for i, c in enumerate(cut) if c <= t] or [0])
            shot = shots[li]
            a, b = times[li]
            seg_end = times[li + 1][0] if li + 1 < len(times) else total
            zoom = 1 + th['drift'] * ease((t - max(cut[li], 0)) / max(seg_end - cut[li], 0.5))
            shake = (0.0, 0.0)
            for tp in punches:
                if 0 <= t - tp < 0.45:
                    d = math.exp(-(t - tp) / 0.12)
                    zoom *= 1 + 0.07 * d
                    shake = (14 * k * d * math.sin(2 * math.pi * 17 * (t - tp)), 9 * k * d * math.sin(2 * math.pi * 13 * (t - tp) + 1))
            M = studio.matrix(shot, zoom, 1.0, shake)
            disp = studio.motion.field(studio.motion.amplitudes(t, f))
            gl = 0.0
            for tg in glints:
                if 0 <= t - tg < 0.6:
                    gl = max(gl, math.sin(math.pi * (t - tg) / 0.6))
            fr = studio.frame(t, states[f] if f < len(states) else 'closed', M, glint=gl, disp=disp)

            in_end = end_imgs is not None and t >= end_t0
            # name
            if not in_end:
                nm = th['name']
                blend(fr, studio.name_img, (W - studio.name_img.shape[1]) // 2, int(nm['y'] * k), nm['alpha'])
            # hook / question
            if top_img is not None and t < top_until:
                op = ease(t / 0.25) * (1 - ease((t - (top_until - 0.3)) / 0.3))
                ty = int((th['question']['top'] if reel.get('question') else th['hook']['top']) * k)
                blend(fr, top_img, (W - top_img.shape[1]) // 2, ty, op)
            # captions
            if not in_end:
                ci, hi = caption_at(words, line_chunks, times, t)
                if ci is not None:
                    im = caption_img(ci[0], ci[1], hi)
                    blend(fr, im, (W - im.shape[1]) // 2, int(cap['center_y'] * k - im.shape[0] / 2))
            # end card
            if in_end:
                p = ease((t - end_t0) / 0.35)
                dim = th['end_card']['dim'] * p
                fr = cv2.convertScaleAbs(fr, alpha=1 - dim)
                ttl, line_im, sub_im = end_imgs
                yy = int(H * 0.40 + (1 - p) * 30 * k)
                blend(fr, ttl, (W - ttl.shape[1]) // 2, yy - ttl.shape[0] // 2, p)
                blend(fr, line_im, (W - line_im.shape[1]) // 2, yy + int(ttl.shape[0] * 0.55), ease((t - end_t0 - 0.25) / 0.3))
                blend(fr, sub_im, (W - sub_im.shape[1]) // 2, yy + int(ttl.shape[0] * 0.55) + line_im.shape[0],
                      ease((t - end_t0 - 0.5) / 0.3) * 0.9)
            proc.stdin.write(np.ascontiguousarray(fr).tobytes())
            # QA captures
            if f in check_at:
                checks[f] = cv2.resize(fr, (270, 480), interpolation=cv2.INTER_AREA)
            if f in lip_frames:
                p0 = studio.apply(M, (mbox[0] - 25, mbox[1] + studio.iy - 25))
                p1 = studio.apply(M, (mbox[2] + 25, mbox[3] + studio.iy + 25))
                x0, y0, x1, y1 = int(p0[0]), int(p0[1]), int(p1[0]), int(p1[1])
                crop = fr[max(0, y0):y1, max(0, x0):x1]
                if crop.size:
                    lips[lip_frames[f]].append(cv2.resize(crop, (96, 64), interpolation=cv2.INTER_AREA))
            if cover is None and t >= min(0.9, times[0][1] - 0.1):
                cover = fr.copy()
    finally:
        proc.stdin.close()
        proc.wait()
    if proc.returncode != 0:
        raise SystemExit('ffmpeg failed')
    wav.unlink(missing_ok=True)

    # QA sheets
    labels = [f'line {i + 1} ({shots[i]})' for i in range(len(lines))] + ['end card']
    tiles = []
    for (f, im), lab in zip(sorted(checks.items()), labels):
        im = im.copy()
        cv2.putText(im, lab, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1, cv2.LINE_AA)
        tiles.append(im)
    cols = min(4, len(tiles))
    rows = [np.hstack(tiles[r:r + cols] + [np.zeros_like(tiles[0])] * (cols - len(tiles[r:r + cols])))
            for r in range(0, len(tiles), cols)]
    Image.fromarray(np.vstack(rows)).save(out_dir / f'{name}_check.jpg', quality=88)
    maxn = max(len(v) for v in lips.values()) or 1
    lrows = []
    for i in sorted(lips):
        row = lips[i] + [np.zeros((64, 96, 3), np.uint8)] * (maxn - len(lips[i]))
        lab = np.zeros((64, 60, 3), np.uint8)
        cv2.putText(lab, f'L{i + 1}', (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2, cv2.LINE_AA)
        lrows.append(np.hstack([lab] + row))
    Image.fromarray(np.vstack(lrows)).save(out_dir / f'{name}_lips.jpg', quality=88)
    if cover is not None:
        Image.fromarray(cover).save(out_dir / f'{name}_cover.jpg', quality=90)
    print(f'  -> {mp4.relative_to(ROOT)}  (+ _check.jpg, _lips.jpg, _cover.jpg)')
    return mp4


def caption_at(words, chunks, times, t):
    """((line, chunk), highlighted word index in chunk) for time t, or (None, None)."""
    for li, ((a, b), wt) in enumerate(zip(times, words)):
        if not (a - 0.05 <= t < b + 0.25):
            continue
        ch = chunks[li]
        for ci, idx in enumerate(ch):
            start = wt[idx[0]][0] - 0.05
            nxt = wt[ch[ci + 1][0]][0] - 0.05 if ci + 1 < len(ch) else b + 0.25
            if start <= t < nxt or (ci == 0 and t < start):
                hi = 0
                for j, wi in enumerate(idx):
                    if t >= wt[wi][0] - 0.03:
                        hi = j
                return (li, ci), hi
    return None, None


def hook_image(fonts, th, text):
    h = th['hook']
    lines = [ln for ln in str(text).split('\n') if ln.strip()][:2]
    for ln in lines:
        if len(ln.replace('[[', '').replace(']]', '')) > h['max_chars']:
            raise SystemExit(f'hook line too long ({h["max_chars"]} chars max): {ln}')
    ims = []
    for ln in lines:
        pw = _parse_marks(ln)
        ims.append(text_line_image(fonts, [w for w, _ in pw], h['size'], h['weight'], 9, th['colors'], gold_words=[g for _, g in pw]))
    w = max(i.shape[1] for i in ims)
    out = np.zeros((sum(i.shape[0] for i in ims), w, 4), np.uint8)
    yy = 0
    for i in ims:
        x = (w - i.shape[1]) // 2
        out[yy:yy + i.shape[0], x:x + i.shape[1]] = i; yy += i.shape[0] - 18
    return out[:yy + 18]


def question_card(fonts, th, question, asked_by=None):
    """Baba Se Sawaal: a cream card with the follower's question (wrapped, up to 3 lines)."""
    q = th['question']; col = th['colors']
    f = fonts.get(q['size'], q['weight'])
    lab_f = fonts.get(int(q['size'] * 0.72), 800)
    by_f = fonts.get(int(q['size'] * 0.62), 500)
    tmp = ImageDraw.Draw(Image.new('L', (8, 8)))
    words, lines, cur = str(question).split(), [], ''
    maxw = q['max_width'] - 80
    for w in words:
        trial = (cur + ' ' + w).strip()
        if cur and tmp.textlength(trial, font=f) > maxw:
            lines.append(cur); cur = w
        else:
            cur = trial
    lines.append(cur)
    if len(lines) > 3:
        raise SystemExit('question too long for the card (3 lines max): shorten it')
    lh = int(q['size'] * 1.35)
    H = 40 + int(q['size'] * 1.1) + 14 + lh * len(lines) + (int(q['size'] * 0.9) if asked_by else 0) + 34
    Wd = q['max_width']
    im = Image.new('RGBA', (Wd + 20, H + 20), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((12, 14, Wd + 12, H + 14), 34, fill=(0, 0, 0, 110))        # shadow
    d.rounded_rectangle((4, 4, Wd + 4, H + 4), 34, fill=tuple(col['card']) + (245,), outline=tuple(col['gold']) + (255,), width=4)
    lab = 'सवाल'
    lw = tmp.textlength(lab, font=lab_f)
    d.rounded_rectangle((40, 30, 40 + lw + 44, 30 + int(q['size'] * 1.1)), 22, fill=tuple(col['ink']) + (255,))
    d.text((62, 30 + int(q['size'] * 0.12)), lab, font=lab_f, fill=tuple(col['gold']) + (255,))
    y = 30 + int(q['size'] * 1.1) + 14
    for ln in lines:
        d.text((44, y), ln, font=f, fill=tuple(col['ink']) + (255,)); y += lh
    if asked_by:
        d.text((44, y + 2), str(asked_by), font=by_f, fill=(110, 80, 50, 255))
    return np.asarray(im)


def end_card_images(fonts, th):
    e = th['end_card']; col = th['colors']
    title = text_line_image(fonts, e['title'].split(), e['title_size'], 800, 10, col, gold_words=[True] * len(e['title'].split()))
    line = text_line_image(fonts, e['line'].split(), e['line_size'], 700, 7, col)
    sub = text_line_image(fonts, e['sub'].split(), e['sub_size'], 500, 5, col)
    return title, line, sub


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('reel')
    ap.add_argument('--preview', action='store_true', help='half size, faster')
    a = ap.parse_args()
    render(a.reel, preview=a.preview)
