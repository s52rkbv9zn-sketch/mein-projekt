"""Stray-Kids-Porträt-Edit nach der Vorlage 424409e9: 8 Schwarz-Weiß-Porträts auf Schwarz, je eins pro Mitglied,
Einblenden/Halten/Ausblenden genau zu den Zeiten der Vorlage (linear, wie gemessen), Lage und Gesichtsgröße
je Platz wie in der Vorlage (YuNet-Messung dort und hier), langsames Heranfahren statt der KI-Bewegung der Vorlage.

python3 render.py CACHE AUDIO.wav OUT.mp4 [--stills SHEET.jpg]   (CACHE aus prep.py, AUDIO aus audio.py)"""
import argparse
import json
import os
import subprocess

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
W, H, FPS = 1920, 1080, 30
END = 29.70
# Vorlage je Platz (YuNet auf 1024×576): Augenmitte x/y und Gesichtshöhe, Anteil am Bild
SLOT = [(0.541, 0.392, 0.542), (0.543, 0.277, 0.510), (0.499, 0.406, 0.538), (0.518, 0.322, 0.568),
        (0.510, 0.354, 0.440), (0.457, 0.372, 0.532), (0.520, 0.445, 0.457), (0.595, 0.295, 0.521)]
# mittlere Helligkeit (Y, 16–235) beim Halten je Platz in der Vorlage, TikTok-Zeichen ausgespart
REF_Y = [48.0, 46.4, 38.8, 50.0, 58.9, 57.7, 53.7, 47.4]
ZOOM = 1.045            # Heranfahren über die ganze Szene
BG = 15 / 255           # Schwarz der Vorlage ist leicht angehoben (Y 29 statt 16, matter Look), auch in den Schwarzbildern
FACE_MED = 0.66         # Median der Gesichtsmitte (0–1), Vorlage 0,48–0,72 (Mitte 0,68), gemessen mit YuNet-Box


def sstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def style(img, alpha, f, m):
    """Schwarz-Weiß-Porträt im Look der Vorlage: tiefes Schwarz, glänzende Lichter, weiches Seitenlicht,
    Körper läuft nach unten/außen ins Schwarz aus. Arbeitet in Quellkoordinaten."""
    h, w = alpha.shape
    b, g, r = [img[..., i].astype(np.float32) / 255 for i in range(3)]
    y = 0.40 * r + 0.50 * g + 0.10 * b                       # Haut etwas heller (Rotanteil), wie S/W-Filmlook
    a8 = alpha > 0.5
    # lokaler Kontrast (Struktur in Haar/Kleidung) + Glanz
    cl = cv2.createCLAHE(clipLimit=m.get('clahe', 1.8), tileGridSize=(8, 8)).apply((y * 65535).astype(np.uint16))
    y = 0.45 * y + 0.55 * cl.astype(np.float32) / 65535
    fh = f['box'][3]
    bl = cv2.GaussianBlur(y, (0, 0), fh * 0.006)
    y = np.clip(y + m.get('detail', 0.6) * (y - bl), 0, 1)
    # Tonwerte der Person normieren, dann harte S-Kurve
    lo, hi = np.percentile(y[a8], [3, 99.5])
    y = np.clip((y - lo) / (hi - lo), 0, 1)
    y = y ** m.get('gamma', 1.15)
    y = sstep(0.0, 1.0, y) * 0.55 + y * 0.45
    # Licht: Seitenlicht um das Gesicht, Abfall nach unten/außen
    ex, ey = f['eyes']
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    side = -1 if m.get('light', 'left') == 'left' else 1
    sx = (xx - ex) / fh * side                                 # >0 = Schattenseite
    lside = 1.0 - m.get('side', 0.48) * sstep(-0.45, 0.9, sx)
    dy = (yy - (ey + 0.25 * fh)) / fh
    r2 = np.sqrt((sx * 0.85) ** 2 + np.maximum(dy, 0) ** 2 * 1.0)
    fall = 1.0 - m.get('fall', 0.82) * sstep(m.get('fall_r', 0.55), 2.2, r2)
    light = lside * fall
    out = y * light * alpha
    # Fotoränder (Person dort abgeschnitten) weich ins Schwarz
    edge = np.minimum.reduce([xx, w - 1 - xx, yy, h - 1 - yy]) / (0.55 * fh)
    out *= sstep(0.0, 1.0, edge)
    return out


def layout(f, slot, m, size):
    """Affine Abbildung Quelle → Ausgabe für Zoom 1: Augenmitte auf den Vorbild-Platz, Gesichtshöhe wie Vorbild"""
    ex, ey, fh = SLOT[slot]
    s = fh * H / f['box'][3] * m.get('zoom', 1.0)
    ang = m.get('tilt', 0.0)
    M = cv2.getRotationMatrix2D(tuple(f['eyes']), ang, s)
    M[0, 2] += ex * W + m.get('dx', 0) * W - f['eyes'][0]
    M[1, 2] += ey * H + m.get('dy', 0) * H - f['eyes'][1]
    return M


def frame_at(M, z, center, drift):
    A = np.vstack([M, [0, 0, 1]])
    cx, cy = center
    Z = np.array([[z, 0, cx * (1 - z) + drift], [0, z, cy * (1 - z)], [0, 0, 1]])
    return (Z @ A)[:2]


def to_luma(v):
    return 16 + 219 * v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cache')
    ap.add_argument('audio')
    ap.add_argument('out')
    ap.add_argument('--stills', default=None)
    ap.add_argument('--crf', type=int, default=14)
    a = ap.parse_args()
    conf = json.load(open(os.path.join(HERE, 'members.json')))
    tl = json.load(open(os.path.join(HERE, 'timeline.json')))
    faces = json.load(open(os.path.join(a.cache, 'faces.json')))
    plates = []
    for i, m in enumerate(conf['members']):
        img = cv2.imread(os.path.join(a.cache, m['id'] + '.png'))
        al = cv2.imread(os.path.join(a.cache, m['id'] + '_1024_alpha.png'), 0).astype(np.float32) / 255
        al = sstep(0.08, 0.92, al)
        f = faces[m['id']]
        p = style(img, al, f, m)
        M = layout(f, i, m, p.shape)
        # Belichtung: Gesichtsmitte auf den Median der Vorlage (Gamma, begrenzt)
        x, y0, bw, bh = [int(v) for v in f['box']]
        med = float(np.median(p[y0 + bh // 4:y0 + 3 * bh // 4, x + bw // 4:x + 3 * bw // 4]))
        gam = float(np.clip(np.log(m.get('face', FACE_MED)) / np.log(max(med, 1e-3)), 0.7, 2.6))
        p = p ** gam
        # Helligkeit des ganzen Bilds wie die Vorlage an diesem Platz: Gesicht bleibt, Haare/Kleidung/Schultern
        # werden heller oder dunkler (k begrenzt)
        hh, ww = p.shape
        yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
        cx, cy = x + bw / 2, y0 + bh / 2
        fw = 1 - sstep(0.8, 1.25, np.sqrt(((xx - cx) / (0.75 * bw)) ** 2 + ((yy - cy) / (0.8 * bh)) ** 2))
        want = ((m.get('ref_y', REF_Y[i]) - 16) / 219 - BG) / (1 - BG)
        fa = cv2.warpAffine(p * fw, M, (W, H), flags=cv2.INTER_AREA).mean()
        fb = cv2.warpAffine(p * (1 - fw), M, (W, H), flags=cv2.INTER_AREA).mean()
        k = float(np.clip((want - fa) / max(fb, 1e-4), 0.55, 1.35))
        p = np.clip(p * (fw + (1 - fw) * k), 0, 1)
        plates.append((p, M, gam))
        yv = 16 + 219 * (BG + (1 - BG) * np.mean(cv2.warpAffine(p, M, (W, H), flags=cv2.INTER_AREA)))
        print(m['id'], 'Gesicht vorher %.2f  Gamma %.2f  Körper ×%.2f  Helligkeit Y %.1f (Vorlage %.1f)' % (med, gam, k, yv, REF_Y[i]), flush=True)
    rng = np.random.default_rng(7)

    def render(t, grain=True):
        img = np.zeros((H, W), np.float32)
        for i, (fi, fe) in enumerate(zip(tl['fade'], plates)):
            t0, t1, t2, t3 = fi
            if not (t0 <= t <= t3):
                continue
            op = np.clip((t - t0) / (t1 - t0), 0, 1) * np.clip((t3 - t) / (t3 - t2), 0, 1)
            u = (t - t0) / (t3 - t0)
            z = 1 + (ZOOM - 1) * u
            ex, ey, _ = SLOT[i]
            drift = (u - 0.5) * 14 * (1 if i % 2 else -1)
            p, M, _ = fe
            M2 = frame_at(M, z, (ex * W, ey * H), drift)
            img += op * cv2.warpAffine(p, M2, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
        if grain:
            img = img + rng.normal(0, 0.9 / 255, img.shape).astype(np.float32) * (img > 0.004)
        return np.clip(BG + (1 - BG) * img, 0, 1)

    if a.stills:
        mids = [(f[1] + f[2]) / 2 for f in tl['fade']]
        tiles = [cv2.resize((render(t, False) * 255).astype(np.uint8), (640, 360), interpolation=cv2.INTER_AREA) for t in mids]
        sheet = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, 8, 2)])
        cv2.imwrite(a.stills, sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
        for i, t in enumerate(mids):
            cv2.imwrite(a.stills.replace('.jpg', '_%d.jpg' % i), (render(t, False) * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 92])
        return
    n = int(round(END * FPS))
    cmd = ['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'gray', '-s', '%dx%d' % (W, H), '-r', str(FPS), '-i', '-',
           '-i', a.audio, '-map', '0:v', '-map', '1:a', '-c:v', 'libx264', '-preset', 'slow', '-crf', str(a.crf),
           '-pix_fmt', 'yuv420p', '-color_range', 'tv', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709',
           '-c:a', 'aac', '-b:a', '320k', '-shortest', '-movflags', '+faststart', a.out]
    pr = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for k in range(n):
        pr.stdin.write((render(k / FPS) * 255 + 0.5).astype(np.uint8).tobytes())
    pr.stdin.close()
    pr.wait()
    print('fertig', a.out)


if __name__ == '__main__':
    main()
