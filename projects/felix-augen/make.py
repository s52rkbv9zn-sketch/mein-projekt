"""Zwei TikTok-Bilder nach der Vorlage „when someone asks me who my BTS bias is but.. / I see my reflection in your
eyes“, mit Felix (Stray Kids). Schrift neu gesetzt (TikTok Sans 600, Größe/Lage/Farbe aus fit_text.py), kein TikTok-Name.

Bild 1 (frage): Hintergrund der Vorlage, alte Schrift und TikTok-Name an festen Stellen entfernt, Text mit „SKZ“.
Bild 2 (augen): Felix' Augenfoto, zweimal per RealESRGAN_x4plus hochgerechnet (8×, edit-toolkit/ai/realesrgan_plus.py) und auf
die Bildgröße verkleinert, Mikrokontrast + Nachschärfen mit Halo-Begrenzung,
Sommersprossen aus dem Original zurückgeholt (nur Flecken, keine JPEG-Kanten), feine Hautstruktur, um 90° gedreht wie die Vorlage (Kopf oben → rechts), deckend skaliert.

python3 make.py frage VORLAGE1 OUT.png
python3 make.py augen AUGENFOTO OUT.png --ai-models DIR
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'edit-toolkit', 'ai'))
from fit_text import text_mask  # noqa: E402

OUT_W, OUT_H = 1080, 1920


def halo(img_bgr, fit, strength):
    """Lesbarkeit auf hellem Grund (blonde Haare): weicher, kaum sichtbarer Dunkelhof nur hinter der Schrift,
    nur wo der Grund hell ist (keine sichtbare Kontur)"""
    if strength <= 0:
        return img_bgr
    g = Image.new('L', (img_bgr.shape[1], img_bgr.shape[0]), 0)
    dr = ImageDraw.Draw(g)
    for l in fit['lines']:
        dr.text((l['x'], l['base']), l['text'], fill=255, font=ImageFont.truetype(os.path.join(HERE, fit['font']), l['size']), anchor='ls')
    g = np.asarray(g, np.float32) / 255
    h = cv2.GaussianBlur(cv2.dilate(g, np.ones((9, 9), np.uint8)), (0, 0), 9)
    h = np.clip(h * 1.6, 0, 1)
    y = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    bright = np.clip((cv2.GaussianBlur(y, (0, 0), 6) - 0.76) / 0.08, 0, 1)   # nur helles Haar (Haut ~0,72, Haar ~0,86), nicht die Haut
    k = 1 - strength * h * bright
    return np.clip(img_bgr.astype(np.float32) * k[..., None], 0, 255).astype(np.uint8)


def draw_lines(img_bgr, fit, replace=None):
    """Zeilen aus fit_*.json zeichnen; replace = {alter Text: neuer Text} (Mitte der Zeile bleibt)"""
    im = Image.fromarray(img_bgr[..., ::-1].copy())
    dr = ImageDraw.Draw(im)
    for l in fit['lines']:
        f = ImageFont.truetype(os.path.join(HERE, fit['font']), l['size'])
        txt, x = l['text'], l['x']
        if replace and txt in replace:
            mid = x + f.getlength(txt) / 2
            txt = replace[txt]
            x = mid - f.getlength(txt) / 2
        dr.text((x, l['base']), txt, fill=tuple(fit['color']), font=f, anchor='ls')
    return np.asarray(im)[..., ::-1].copy()


def patch_fill(img, mask, box):
    """Stelle mit einem Stück aus derselben Autoreihe füllen (waagerecht versetzt), Versatz mit dem kleinsten Fehler
    am Rand, weich eingeblendet; danach Helligkeit an die Umgebung angleichen"""
    x0, y0, x1, y1 = box
    pad = 14
    a, b, c, d = y0 - pad, y1 + pad, x0 - pad, x1 + pad
    m = cv2.GaussianBlur(cv2.dilate(mask, np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 2.5)[a:b, c:d]
    ring = (cv2.dilate((m > 0.02).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) & (m < 0.02)
    tgt = img[a:b, c:d].astype(np.float32)
    best = None
    for dx in range(-700, -40, 4):
        for dy in (-4, -2, 0, 2, 4):
            if c + dx < 0:
                continue
            src = img[a + dy:b + dy, c + dx:d + dx].astype(np.float32)
            e = ((src - tgt)[ring] ** 2).mean()
            if best is None or e < best[0]:
                best = (e, dx, dy)
    _, dx, dy = best
    src = img[a + dy:b + dy, c + dx:d + dx].astype(np.float32)
    src += (tgt[ring].mean(0) - src[ring].mean(0)) * 0.7
    out = img.copy()
    out[a:b, c:d] = np.clip(tgt * (1 - m[..., None]) + src * m[..., None], 0, 255).astype(np.uint8)
    print('TikTok-Name gefüllt aus Versatz', dx, dy, 'Randfehler %.0f' % best[0])
    return out


def frage(src, out):
    fit = json.load(open(os.path.join(HERE, 'fit_frage.json')))
    img = cv2.imread(src)
    h, w = img.shape[:2]
    # alte Schrift: Maske nur im Textblock
    m = text_mask(img)
    ys = [l['base'] for l in fit['lines']]
    blk = np.zeros_like(m)
    blk[int(min(ys) - 90):int(max(ys) + 35), 360:820] = 1
    m = cv2.dilate(m * blk, np.ones((9, 9), np.uint8))
    # TikTok-Name (feste Stelle, weiß + weicher Schatten)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    wm = np.zeros_like(m)
    x0, y0, x1, y1 = 850, 1522, 1165, 1582
    wm[y0:y1, x0:x1] = ((hsv[y0:y1, x0:x1, 2] > 150) & (hsv[y0:y1, x0:x1, 1] < 70)).astype(np.uint8)
    wm = cv2.dilate(wm, np.ones((7, 7), np.uint8))
    clean = cv2.inpaint(img, m, 6, cv2.INPAINT_TELEA)
    clean = patch_fill(clean, wm, (x0, y0, x1, y1))
    cv2.imwrite(out.replace('.png', '_hintergrund.png'), clean)
    res = draw_lines(clean, fit, {'my BTS': 'my SKZ'})
    res = cv2.resize(res, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)
    cv2.imwrite(out, res)


def freckles(orig, base):
    """Sommersprossen aus dem Original: kleine dunkle Flecken (Hessian-Blob, keine Linien/JPEG-Kanten), nur auf Haut,
    als Abdunklung auf das KI-Bild"""
    H, W = base.shape[:2]
    o = cv2.cvtColor(cv2.resize(orig, (W, H), interpolation=cv2.INTER_LANCZOS4), cv2.COLOR_BGR2GRAY).astype(np.float32)
    dark = cv2.GaussianBlur(o, (0, 0), 2.0) - cv2.GaussianBlur(o, (0, 0), 11)
    g = cv2.GaussianBlur(o, (0, 0), 5.0)
    hxx = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=5)
    hyy = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=5)
    hxy = cv2.Sobel(g, cv2.CV_32F, 1, 1, ksize=5)
    det, tr = hxx * hyy - hxy ** 2, hxx + hyy
    blob = np.clip(det / (np.percentile(det[det > 0], 90) + 1e-6), 0, 1) * (tr > 0)
    lum = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY).astype(np.float32)
    skin = np.clip((cv2.GaussianBlur(lum, (0, 0), 8) - 115) / 30, 0, 1)
    f = np.minimum(dark, 0) * cv2.GaussianBlur(blob, (0, 0), 3) * skin
    f = np.maximum(cv2.GaussianBlur(f, (0, 0), 1.2), -45)
    k = 1 + f / np.maximum(cv2.GaussianBlur(o, (0, 0), 11), 40)
    tint = np.array([0.92, 1.0, 1.06], np.float32)          # Sommersprossen etwas bräunlich (BGR)
    return base.astype(np.float32) * (1 - (1 - k[..., None]) * tint)


def crisp(img, amount=1.0, clahe=0.4):
    """„Ganz klar“: Mikrokontrast (CLAHE auf L, gemischt) und zweistufiges Nachschärfen mit Halo-Begrenzung
    (Ergebnis bleibt innerhalb des lokalen 3×3-Minimums/Maximums ± 6, also keine hellen/dunklen Säume)"""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    L = lab[..., 0]
    Lc = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8)).apply(L)
    L = (1 - clahe) * L.astype(np.float32) + clahe * Lc.astype(np.float32)
    s1 = L + amount * 1.1 * (L - cv2.GaussianBlur(L, (0, 0), 0.8)) + amount * 0.6 * (L - cv2.GaussianBlur(L, (0, 0), 2.2))
    lo = cv2.erode(L, np.ones((3, 3), np.uint8)) - 6
    hi = cv2.dilate(L, np.ones((3, 3), np.uint8)) + 6
    lab[..., 0] = np.clip(np.clip(s1, lo, hi), 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def eyes_hq(src, ai_models, model='plus2', scale=4.0, cache=None):
    """KI-Hochrechnen auf den Zielmaßstab `scale`:
    plus2 = RealESRGAN_x4plus zweimal (4× → auf 2× verkleinern → nochmal 4× = 8×), dann auf den Zielmaßstab verkleinert
    (überabgetastet = klarer), Hautstruktur aus dem ersten Durchgang; plus = einmal; general = kleines Modell.
    Danach Sommersprossen aus dem Original, feine Poren nur auf Haut, Mikrokontrast und Nachschärfen."""
    os.environ.setdefault('AI_MODELS', ai_models)
    im = cv2.imread(src)
    h, w = im.shape[:2]
    tgt = (int(round(w * scale)), int(round(h * scale)))
    if model in ('plus', 'plus2'):
        from realesrgan_plus import upscale
        c1 = cache and cache + '_ki4.png'
        p1 = cv2.imread(c1) if c1 and os.path.exists(c1) else upscale(im[..., ::-1].copy())[..., ::-1]
        if c1:
            cv2.imwrite(c1, p1)
        e = cv2.resize(p1, tgt, interpolation=cv2.INTER_LANCZOS4)
        if model == 'plus2':
            c2 = cache and cache + '_ki8.png'
            if c2 and os.path.exists(c2):
                p2 = cv2.imread(c2)
            else:
                mid = cv2.resize(p1, (w * 2, h * 2), interpolation=cv2.INTER_AREA)
                p2 = upscale(mid[..., ::-1].copy())[..., ::-1]
                if c2:
                    cv2.imwrite(c2, p2)
            e2 = cv2.resize(p2, tgt, interpolation=cv2.INTER_AREA).astype(np.float32)
            e1 = e.astype(np.float32)
            # Kanten aus dem 2. Durchgang, Hautstruktur (mittleres Band) aus dem 1.
            band = lambda x: cv2.GaussianBlur(x, (0, 0), 1.5) - cv2.GaussianBlur(x, (0, 0), 6)
            e = np.clip(e2 + 0.6 * (band(e1) - band(e2)), 0, 255).astype(np.uint8)
    else:
        from realesrgan import upscale
        e = cv2.resize(upscale(im[..., ::-1].copy(), denoise=0.3)[..., ::-1], tgt, interpolation=cv2.INTER_LANCZOS4)
    r = freckles(im, e)
    lum = cv2.cvtColor(e, cv2.COLOR_BGR2GRAY).astype(np.float32)
    sat = cv2.GaussianBlur(cv2.cvtColor(e, cv2.COLOR_BGR2HSV)[..., 1].astype(np.float32), (0, 0), 6)
    skin = np.clip((cv2.GaussianBlur(lum, (0, 0), 6) - 90) / 40, 0, 1) * np.clip((sat - 45) / 25, 0, 1)   # kein Augenweiß, kein Haar
    rng = np.random.default_rng(7)
    n = cv2.GaussianBlur(rng.normal(0, 1, lum.shape).astype(np.float32), (0, 0), 0.6) * 3.5
    n2 = cv2.GaussianBlur(rng.normal(0, 1, lum.shape).astype(np.float32), (0, 0), 1.4) * 3.0   # Poren
    r = np.clip(r + ((n + n2) * skin)[..., None], 0, 255).astype(np.uint8)
    return crisp(r)


def augen(src, out, ai_models, eyes_x, halo_s, model='plus2'):
    fit = json.load(open(os.path.join(HERE, 'fit_augen.json')))
    H0, W0 = cv2.imread(src).shape[:2]
    big = eyes_hq(src, ai_models, model, scale=OUT_W / H0, cache=out.replace('.png', ''))   # gleich im Zielmaßstab
    rot = cv2.rotate(big, cv2.ROTATE_90_CLOCKWISE)        # Kopf oben → rechts, wie die Vorlage
    rot = cv2.resize(rot, (OUT_W, int(round(rot.shape[0] * OUT_W / rot.shape[1]))), interpolation=cv2.INTER_AREA)
    # Fenster mittig über beiden Augen (Augenwinkel im Original: eyes_x = [außen links, außen rechts])
    k = rot.shape[0] / W0
    mid = (eyes_x[0] + eyes_x[1]) / 2 * k
    y0 = int(np.clip(round(mid - OUT_H / 2), 0, rot.shape[0] - OUT_H))
    span = (eyes_x[1] - eyes_x[0]) * k
    print('Augen: Breite im Bild %.0f px von %d, Augenwinkel bei y %.0f und %.0f' % (span, OUT_H, eyes_x[0] * k - y0, eyes_x[1] * k - y0))
    img = rot[y0:y0 + OUT_H]
    cv2.imwrite(out.replace('.png', '_ohne_text.png'), img)
    cv2.imwrite(out, draw_lines(halo(img, fit, halo_s), fit))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('which', choices=['frage', 'augen'])
    ap.add_argument('src')
    ap.add_argument('out')
    ap.add_argument('--ai-models', default=os.environ.get('AI_MODELS', ''))
    ap.add_argument('--model', default='plus2', choices=['plus2', 'plus', 'general'], help='KI-Modell zum Hochrechnen')
    ap.add_argument('--halo', type=float, default=0.3, help='Dunkelhof hinter der Schrift auf hellem Grund (0 = aus)')
    ap.add_argument('--eyes-x', default='95,575', help='äußere Augenwinkel im Augenfoto (x links, x rechts)')
    a = ap.parse_args()
    if a.which == 'frage':
        frage(a.src, a.out)
    else:
        augen(a.src, a.out, a.ai_models, [float(v) for v in a.eyes_x.split(',')], a.halo, a.model)


if __name__ == '__main__':
    main()
