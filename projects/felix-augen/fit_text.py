"""Schrift der Vorlage neu setzen (Regel 12): je Zeile Schriftgröße/Lage so suchen, dass die gerenderte Zeile die
gelbe Schrift der Vorlage bestmöglich deckt (IoU der Masken). Ergebnis: Schriftschnitt, Größe, linker Rand, Grundlinie
je Zeile, gemessene Farbe.  python3 fit_text.py VORLAGE.webp OUT.json "Zeile 1|Zeile 2|…" """
import json
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONTS = {'500': '../../edit-toolkit/TikTokSans-500.ttf', '600': '../../edit-toolkit/TikTokSans-600.ttf'}


def text_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, w = img.shape[:2]
    m = (hsv[..., 0] >= 18) & (hsv[..., 0] <= 34) & (hsv[..., 1] > 55) & (hsv[..., 2] > 190)
    m[:, int(w * 0.72):] = False        # TikTok-Name rechts
    return m.astype(np.uint8)


def line_boxes(m, n):
    rows = m.sum(1) > 3
    runs, s = [], None
    for y in range(len(rows)):
        if rows[y] and s is None:
            s = y
        if not rows[y] and s is not None:
            if y - s > 12:
                runs.append((s, y))
            s = None
    return runs[:n]


def render(txt, font, size, w, h, x, base):
    im = Image.new('L', (w, h), 0)
    f = ImageFont.truetype(font, size)
    ImageDraw.Draw(im).text((x, base), txt, fill=255, font=f, anchor='ls')
    return np.asarray(im, np.float32) / 255


def glyphs(txt, font, size):
    """Zeile als Maske; Rückgabe Maske und Lage des Ankers (linker Rand, Grundlinie) in der Maske"""
    f = ImageFont.truetype(font, size)
    l, t, r, bt = f.getbbox(txt, anchor='ls')
    pad = 4
    im = Image.new('L', (r - l + 2 * pad, bt - t + 2 * pad), 0)
    ImageDraw.Draw(im).text((pad - l, pad - t), txt, fill=255, font=f, anchor='ls')
    return (np.asarray(im) > 127).astype(np.float32), pad - l, pad - t


def fit_line(m, box, txt, font, size):
    y0, y1 = box
    xs = np.where(m[y0:y1].any(0))[0]
    g, ax, ay = glyphs(txt, font, size)
    mg = 30
    a, c = max(0, y0 - mg), min(m.shape[0], y1 + mg)
    l, r = max(0, xs[0] - mg), min(m.shape[1], xs[-1] + mg)
    reg = m[a:c, l:r].astype(np.float32)
    if reg.shape[0] < g.shape[0] or reg.shape[1] < g.shape[1]:
        return 0.0, None
    cc = cv2.matchTemplate(reg, g, cv2.TM_CCORR_NORMED)
    _, _, _, (px, py) = cv2.minMaxLoc(cc)
    win = reg[py:py + g.shape[0], px:px + g.shape[1]] > 0
    inter = (win & (g > 0)).sum()
    iou = inter / max(1, (g > 0).sum() + reg.sum() - inter)
    return float(iou), dict(size=int(size), x=float(l + px + ax), base=float(a + py + ay))


def main():
    src, out, txt = sys.argv[1], sys.argv[2], sys.argv[3].split('|')
    img = cv2.imread(src)
    h, w = img.shape[:2]
    m = text_mask(img)
    boxes = line_boxes(m, len(txt))
    col = np.median(img[m > 0], 0)[::-1]
    res = {}
    for name, font in FONTS.items():
        best = None
        for size in range(50, 100):
            fits = [fit_line(m, bx, t, font, size) for bx, t in zip(boxes, txt)]
            sc = np.mean([f[0] for f in fits])
            if best is None or sc > best[0]:
                best = (sc, fits)
        fits = best[1]
        res[name] = dict(iou=float(np.mean([f[0] for f in fits])), lines=[dict(text=t, **f[1], iou=round(float(f[0]), 3)) for t, f in zip(txt, fits)])
        print(name, 'IoU', round(res[name]['iou'], 3), [l['size'] for l in res[name]['lines']], [l['iou'] for l in res[name]['lines']])
    best = max(res, key=lambda k: res[k]['iou'])
    json.dump(dict(src_size=[w, h], font=FONTS[best], weight=best, color=[int(c) for c in col], lines=res[best]['lines']), open(out, 'w'), indent=1)
    print('gewählt', best, 'Farbe RGB', col)


if __name__ == '__main__':
    main()
