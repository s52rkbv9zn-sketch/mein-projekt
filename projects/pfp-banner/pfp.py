"""Pfp + Banner-Edit nach der TikTok-Vorlage „Kpop Idol Pfp + Banners idea !!“.

Je Mitglied ein Bild 1080×1920: oben „Profile“ + quadratisches Foto im Farb-Look, unten „Banner“ +
selbst gerechneter Banner in derselben Farbwelt. Schrift neu gesetzt (Open Sans, wie die Vorlage),
kein TikTok-Name der Vorlage.

    python3 pfp.py SRC_DIR OUT_DIR [--only felix,han] [--fonts DIR]

SRC_DIR enthält <id>.jpg je Mitglied (Liste in members.json)."""
import argparse
import json
import math
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import banners as B  # noqa: E402

W, H = 1080, 1920
LAYOUT = dict(title1_top=300, prof=(212, 424, 656, 656), title2_top=1149, ban=(175, 1272, 730, 411))
HERE = os.path.dirname(os.path.abspath(__file__))


def font(fonts, size):
    return ImageFont.truetype(os.path.join(fonts, 'OpenSans-400.ttf'), size)


def draw_title(img, text, top, fnt):
    """Text mittig, Oberkante der Buchstaben genau bei top (wie in der Vorlage gemessen)"""
    d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = d.textbbox((0, 0), text, font=fnt)
    d.text(((W - (x1 - x0)) / 2 - x0, top - y0), text, font=fnt, fill=(0, 0, 0))


# ------------------------------------------------------------------ Looks für das Profilbild
def lum(rgb):
    return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114


def gradient_map(L, stops):
    """stops: [(pos, (r,g,b)), …] mit pos 0..1"""
    pos = np.array([p for p, _ in stops], np.float32)
    cols = np.array([c for _, c in stops], np.float32) / 255.0
    out = np.stack([np.interp(L, pos, cols[:, k]) for k in range(3)], -1)
    return out.astype(np.float32)


def levels(L, lo, hi, gamma=1.0):
    return np.clip((L - lo) / (hi - lo), 0, 1) ** gamma


def halftone(L, ink, paper, cell=6.0, angle=45):
    h, w = L.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    a = math.radians(angle)
    u = (xx * math.cos(a) + yy * math.sin(a)) / cell
    v = (-xx * math.sin(a) + yy * math.cos(a)) / cell
    ur, vr = np.round(u), np.round(v)
    cx = (ur * math.cos(a) - vr * math.sin(a)) * cell
    cy = (ur * math.sin(a) + vr * math.cos(a)) * cell
    Lb = cv2.GaussianBlur(L, (0, 0), cell * 0.4)
    Lc = cv2.remap(Lb, cx.astype(np.float32), cy.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    r = cell * np.sqrt(np.clip(1 - Lc, 0, 1) / math.pi) * 1.15
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    cov = B.sstep(r + 0.7, r - 0.7, dist)
    cov = np.maximum(cov, np.clip(1 - Lc - 0.78, 0, 1) * 4.5)      # ganz dunkle Stellen voll
    ink, paper = np.array(ink, np.float32) / 255, np.array(paper, np.float32) / 255
    return paper * (1 - cov[..., None]) + ink * cov[..., None]


def look(rgb, m, rng):
    st = m['look']
    L = lum(rgb)
    if st == 'tone':                            # Duo-/Tritone mit Korn (Vorlage Bild 2/3/6)
        L2 = levels(L, *m.get('levels', (0.04, 0.96, 1.0)))
        out = gradient_map(L2, m['stops'])
        keep = m.get('keep_color', 0.0)          # etwas Originalfarbe darunter mischen
        if keep > 0:
            out = out * (1 - keep) + rgb * keep
        if m.get('glow', 0) > 0:
            g = cv2.GaussianBlur(out, (0, 0), 14)
            out = 1 - (1 - out) * (1 - g * m['glow'])
    elif st == 'bw':                            # hartes Schwarz-Weiß (Vorlage Bild 4)
        L2 = levels(L, *m.get('levels', (0.08, 0.88, 1.1)))
        L2 = L2 * L2 * (3 - 2 * L2) * 0.6 + L2 * 0.4
        out = np.repeat(L2[..., None], 3, 2)
    elif st == 'halftone':                      # Rasterpunkte (Vorlage Bild 5)
        L2 = levels(L, *m.get('levels', (0.05, 0.92, 0.9)))
        out = halftone(L2, m['ink'], m['paper'], m.get('cell', 6.0))
        tint = gradient_map(L2, m['stops'])
        out = out * 0.7 + tint * 0.3
    elif st == 'warm':                          # Naturfarben, warm und weich (Vorlage Bild 7)
        out = rgb.copy()
        out = np.clip((out - 0.03) / 0.95, 0, 1)
        out[..., 0] = np.clip(out[..., 0] * 1.06 + 0.02, 0, 1)
        out[..., 2] = np.clip(out[..., 2] * 0.90, 0, 1)
        out = out * 0.88 + 0.12 * np.array([1.0, 0.86, 0.72], np.float32)
        g = cv2.GaussianBlur(out, (0, 0), 16)
        out = 1 - (1 - out) * (1 - g * 0.25)
    else:
        raise ValueError(st)
    return B.grain(np.clip(out, 0, 1), rng, m.get('grain', 0.03), 0.6)


def crop_profile(img, box, size):
    x, y, s = box
    c = img[y:y + s, x:x + s]
    if c.shape[0] != s or c.shape[1] != s:
        raise ValueError('Ausschnitt außerhalb des Bildes: %s %s' % (box, img.shape))
    interp = cv2.INTER_AREA if s > size else cv2.INTER_LANCZOS4
    return cv2.resize(c, (size, size), interpolation=interp)


def render_member(m, src_dir, fonts, rng_seed=7):
    rng = np.random.default_rng(rng_seed + sum(map(ord, m['id'])))
    img = cv2.imread(os.path.join(src_dir, m['id'] + '.jpg'))[..., ::-1].astype(np.float32) / 255
    px, py, pw, ph = LAYOUT['prof']
    prof = crop_profile(img, m['crop'], pw)
    prof = look(prof, m, rng)
    bx, by, bw, bh = LAYOUT['ban']
    ban = B.BANNERS[m['banner']](bw * 2, bh * 2, rng)
    ban = cv2.resize(ban, (bw, bh), interpolation=cv2.INTER_AREA)
    canvas = np.ones((H, W, 3), np.float32)
    canvas[py:py + ph, px:px + pw] = prof
    canvas[by:by + bh, bx:bx + bw] = ban
    out = Image.fromarray((np.clip(canvas, 0, 1) * 255 + 0.5).astype(np.uint8))
    f = font(fonts, 83)
    draw_title(out, 'Profile', LAYOUT['title1_top'], f)
    draw_title(out, 'Banner', LAYOUT['title2_top'], f)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src')
    ap.add_argument('out')
    ap.add_argument('--only', default='')
    ap.add_argument('--fonts', default=os.environ.get('PFP_FONTS', os.path.join(HERE, 'fonts')))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    members = json.load(open(os.path.join(HERE, 'members.json')))
    only = set(filter(None, a.only.split(',')))
    for k, m in enumerate(members):
        if only and m['id'] not in only:
            continue
        im = render_member(m, a.src, a.fonts)
        p = os.path.join(a.out, '%02d_%s.png' % (k + 2, m['id']))
        im.save(p)
        print('fertig', p)


if __name__ == '__main__':
    main()
