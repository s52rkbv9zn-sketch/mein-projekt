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
import cutout as C  # noqa: E402

W, H = 1080, 1920
LAYOUT = dict(title1_top=300, prof=(212, 424, 656, 656), title2_top=1149, ban=(175, 1272, 730, 411))
HERE = os.path.dirname(os.path.abspath(__file__))

# Start- und Schlussbild, Lage aus der Vorlage gemessen (Glyphen-Oberkante, Mitte x)
INTRO_TEXT = dict(size=64, lines=[('Kpop', 1003, 236), ('Idol', 1090, 238), ('Pfp +', 1180, 228),
                                  ('Banners', 1273, 236), ('idea !!', 1360, 234)],
                  small=('(Stray Kids Vers.)', 87, 1444, 28),
                  sparkles=[(126, 979, 44, 46), (365, 1420, 44, 46)])
OUTRO_TEXT = dict(size=73, lines=[('Thanks', 1002, 274), ('for', 1102, 284), ('watching !!', 1205, 280)],
                  bubbles=[(116, 973, 'o'), (141, 956, '.'), (173, 942, 'o'),
                           (445, 1297, 'o'), (475, 1282, '.'), (497, 1258, 'o')])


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
    elif st == 'none':                          # Profilbild unverändert (z. B. fertiges Profilbild eines Followers)
        return rgb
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
    img = cv2.imread(os.path.join(src_dir, m.get('photo', m['id']) + '.jpg'))[..., ::-1].astype(np.float32) / 255
    px, py, pw, ph = LAYOUT['prof']
    prof = crop_profile(img, m['crop'], pw)
    prof = look(prof, m, rng)
    if m.get('circle'):                          # rundes Profilbild auf Weiß (Kreis füllt das Quadrat)
        yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
        d = np.sqrt((xx - (pw - 1) / 2) ** 2 + (yy - (ph - 1) / 2) ** 2)
        cm = np.clip(pw / 2 - 0.5 - d, 0, 1)[..., None]
        prof = prof * cm + (1 - cm)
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


# ------------------------------------------------------------------ Start- und Schlussbild
def ink_sparkle(cov, cx, cy, rx, ry, width=2.7, k=2.7, ss=4):
    """Umriss-Stern mit vier Spitzen (nach innen gewölbte Seiten, Strich zu den Spitzen dünner)"""
    pad = int(width * 2) + 3
    x0, y0 = int(cx - rx - pad), int(cy - ry - pad)
    w, h = int(2 * rx + 2 * pad), int(2 * ry + 2 * pad)
    m = np.zeros((h * ss, w * ss), np.uint8)
    t = np.linspace(0, 2 * np.pi, 1600)
    c, s_ = np.cos(t), np.sin(t)
    xs = (cx - x0 + rx * np.sign(c) * np.abs(c) ** k) * ss
    ys = (cy - y0 + ry * np.sign(s_) * np.abs(s_) ** k) * ss
    wid = width * (0.35 + 0.65 * np.abs(np.sin(2 * t)) ** 0.35) * ss
    for i in range(len(t) - 1):
        cv2.line(m, (int(xs[i]), int(ys[i])), (int(xs[i + 1]), int(ys[i + 1])), 255,
                 max(1, int(round(wid[i]))), lineType=cv2.LINE_AA)
    sm = cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    cov[y0:y0 + h, x0:x0 + w] = np.maximum(cov[y0:y0 + h, x0:x0 + w], sm)


def ink_bubble(cov, cx, cy, kind, ss=4):
    """'o' = Kreis-Umriss (außen 12,7 px, Strich 4 px), '.' = Punkt (9,3 px), wie in der Vorlage"""
    r = 16
    x0, y0 = int(cx) - r, int(cy) - r
    m = np.zeros((2 * r * ss, 2 * r * ss), np.uint8)
    c = (int((cx - x0) * ss), int((cy - y0) * ss))
    if kind == 'o':
        cv2.circle(m, c, int(10.7 * ss), 255, int(4.0 * ss), lineType=cv2.LINE_AA)
    else:
        cv2.circle(m, c, int(9.3 * ss), 255, -1, lineType=cv2.LINE_AA)
    sm = cv2.resize(m, (2 * r, 2 * r), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    cov[y0:y0 + 2 * r, x0:x0 + 2 * r] = np.maximum(cov[y0:y0 + 2 * r, x0:x0 + 2 * r], sm)


def text_cover(spec, fonts, dx=0, dy=0):
    """Deckung (0..1) aller Schrift- und Schmuckelemente einer Folie"""
    im = Image.new('L', (W, H), 0)
    d = ImageDraw.Draw(im)
    f = font(fonts, spec['size'])
    for text, top, cx in spec['lines']:
        x0, y0, x1, y1 = d.textbbox((0, 0), text, font=f)
        d.text((cx + dx - (x1 - x0) / 2 - x0, top + dy - y0), text, font=f, fill=255)
    if 'small' in spec:
        text, left, top, size = spec['small']
        fs = font(fonts, size)
        x0, y0, x1, y1 = d.textbbox((0, 0), text, font=fs)
        d.text((left + dx - x0, top + dy - y0), text, font=fs, fill=255)
    cov = np.asarray(im, np.float32) / 255
    for cx, cy, rx, ry in spec.get('sparkles', []):
        ink_sparkle(cov, cx + dx, cy + dy, rx, ry)
    for cx, cy, kind in spec.get('bubbles', []):
        ink_bubble(cov, cx + dx, cy + dy, kind)
    return cov


def render_cover(conf, spec, src_dir, fonts, cache):
    """Weiße Folie mit freigestellter Person/Gruppe und Text wie in der Vorlage.
    Gibt das Bild und den kleinsten Abstand Schrift ↔ Person (px) zurück."""
    rgba = C.cutout(os.path.join(src_dir, conf['photo'] + '.jpg'), cache, fade=conf.get('fade'),
                    close=conf.get('close'), fill=conf.get('fill'), exclude=conf.get('exclude'),
                    holes=conf.get('holes', 0))
    if 'vers' in conf and 'small' in spec:       # kleine Zeile, z. B. '(ENHYPEN Vers.)'
        spec = dict(spec, small=(conf['vers'],) + tuple(spec['small'][1:]))
    canvas = np.ones((H, W, 3), np.float32)
    al = C.place(canvas, rgba, conf['scale'], conf['x'], conf['y'])
    cov = text_cover(spec, fonts, conf.get('text_dx', 0), conf.get('text_dy', 0))
    canvas *= (1 - cov[..., None])
    free = (al < 0.05).astype(np.uint8)
    dist = cv2.distanceTransform(free, cv2.DIST_L2, 5)
    gap = float(dist[cov > 0.3].min()) if (cov > 0.3).any() else 1e9
    return Image.fromarray((np.clip(canvas, 0, 1) * 255 + 0.5).astype(np.uint8)), gap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src')
    ap.add_argument('out')
    ap.add_argument('--only', default='')
    ap.add_argument('--fonts', default=os.environ.get('PFP_FONTS', os.path.join(HERE, 'fonts')))
    ap.add_argument('--members', default=os.path.join(HERE, 'members.json'),
                    help='Liste der Folien (z. B. wuensche/purple_han.json)')
    ap.add_argument('--slides', default=None,
                    help='Start-/Schlussbild (Standard: slides.json, nur zusammen mit members.json)')
    ap.add_argument('--cache', default=None, help='Ordner für die KI-Matten (Standard: OUT/matte)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    members = json.load(open(a.members))
    if a.slides:
        slides = json.load(open(a.slides))
    elif os.path.abspath(a.members) == os.path.join(HERE, 'members.json'):
        slides = json.load(open(os.path.join(HERE, 'slides.json')))
    else:
        slides = {}
    only = set(filter(None, a.only.split(',')))
    cache = a.cache or os.path.join(a.out, 'matte')
    for key, spec, name in (('intro', INTRO_TEXT, '01_intro'), ('outro', OUTRO_TEXT, '%02d_outro' % (len(members) + 2))):
        if (only and key not in only) or key not in slides:
            continue
        im, gap = render_cover(slides[key], spec, a.src, a.fonts, cache)
        p = os.path.join(a.out, name + '.png')
        im.save(p)
        print('fertig', p, 'Abstand Schrift-Person %.0f px' % gap)
    for k, m in enumerate(members):
        if only and m['id'] not in only:
            continue
        im = render_member(m, a.src, a.fonts)
        p = os.path.join(a.out, '%02d_%s.png' % (k + 2, m['id']))
        im.save(p)
        print('fertig', p)


if __name__ == '__main__':
    main()
