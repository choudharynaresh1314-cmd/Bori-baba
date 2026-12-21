"""Still previews of the locked look (run after any change to brand/theme.yaml or character/).

    python engine/preview.py     # -> output/preview_theme.png (wide / medium / close + end card)
                                 #    output/preview_mouths.png (the 7 lip-sync mouth shapes)
"""
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'engine'))
import mouths  # noqa: E402
from render import Studio, blend, text_line_image, end_card_images, hook_image  # noqa: E402


def main():
    st = Studio(scale=0.5)
    th, W, H = st.th, st.W, st.H
    out = ROOT / 'output'; out.mkdir(exist_ok=True)
    tiles = []
    cap = th['captions']
    sample = text_line_image(st.fonts, 'बाबा का [[ज्ञान]] फ़्री है'.replace('[[', '').replace(']]', '').split(),
                             cap['size'], cap['weight'], cap['stroke'], st.colors, hi=2)
    sample = st._scaled(sample)
    hook = st._scaled(hook_image(st.fonts, th, 'रिश्तेदार और\n[[सैलरी]] का सवाल'))
    for shot in ('wide', 'medium', 'close'):
        fr = st.frame(1.0, 'open', st.matrix(shot))
        blend(fr, st.name_img, (W - st.name_img.shape[1]) // 2, int(th['name']['y'] * st.k), th['name']['alpha'])
        if shot == 'wide':
            blend(fr, hook, (W - hook.shape[1]) // 2, int(th['hook']['top'] * st.k))
        blend(fr, sample, (W - sample.shape[1]) // 2, int(cap['center_y'] * st.k - sample.shape[0] / 2))
        cv2.putText(fr, shot, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2, cv2.LINE_AA)
        tiles.append(fr)
    fr = cv2.convertScaleAbs(st.frame(1.0, 'closed', st.matrix('close')), alpha=1 - th['end_card']['dim'])
    t_, l_, s_ = [st._scaled(e) for e in end_card_images(st.fonts, th)]
    yy = int(H * 0.40)
    blend(fr, t_, (W - t_.shape[1]) // 2, yy - t_.shape[0] // 2)
    blend(fr, l_, (W - l_.shape[1]) // 2, yy + int(t_.shape[0] * 0.55))
    blend(fr, s_, (W - s_.shape[1]) // 2, yy + int(t_.shape[0] * 0.55) + l_.shape[0], 0.9)
    tiles.append(fr)
    Image.fromarray(np.hstack(tiles)).save(out / 'preview_theme.png')
    m = st.ch['mouth']
    x0, y0, x1, y1 = m['box'][0] - 40, m['box'][1] - 40, m['box'][2] + 40, m['box'][3] + 60
    img = np.asarray(Image.open(ROOT / 'character' / st.ch['image']).convert('RGB'))
    states = {k: mouths.apply_cover(v, st.ch.get('cover')) for k, v in mouths.make_all(img, m).items()}
    row = []
    for s in mouths.STATES:
        c = cv2.resize(states[s][y0:y1, x0:x1], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        cv2.putText(c, s, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2, cv2.LINE_AA)
        row.append(c)
    Image.fromarray(np.hstack(row)).save(out / 'preview_mouths.png')
    print('mouth change vs closed: ' + ', '.join(f'{k} {v:.1f}' for k, v in mouths.mouth_diffs(states, m).items()))
    print('-> output/preview_theme.png, output/preview_mouths.png')


if __name__ == '__main__':
    main()
