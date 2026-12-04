#!/usr/bin/env python3
"""Hyunjin-Bibliothek vermessen: je Szene Gesichtsspur (Mitte, Höhe), Helligkeit, Schärfe, Bewegung mit 6 Bildern/s.

Bildschirmaufnahmen (hyunjin_0x) werden mit dem Videobereich-Zuschnitt der Konzert-Projekte geöffnet
(crop=2096:1180:230:0, ffmpeg dreht automatisch). Koordinaten in Pixeln dieses Zuschnitts.
Die TikTok-Clips B, C, D und die Aufnahme M werden aus den schon gemessenen Werten (srcparams.npz, 30 fps) übernommen.

    python3 measure_lib.py          ->  lib_measure.npz, check/lib_*.jpg (Vorschaubilder)
"""
import os, sys, subprocess, numpy as np, cv2
sys.path.insert(0, '/home/user/mein-projekt/edit-toolkit')
from face_track import FaceTracker, track

HERE = os.path.dirname(os.path.abspath(__file__)) + '/'
MEDIA = '/home/user/mein-projekt/projects/skz-material/media/'
BASE = 'crop=2096:1180:230:0'
# Szene: Datei, von, bis (s), sicherer Bereich (x0, y0, x1, y1) im Zuschnitt (ohne Logos, Untertitel, Ränder), Stimmung
LIB = {
    'stage_look': ('hyunjin_03.mov', 0.00, 6.08, (240, 0, 1750, 1180)),
    'stage_calm': ('hyunjin_03.mov', 6.08, 10.37, (240, 0, 1750, 1180)),
    'vlog':       ('hyunjin_02.mov', 0.00, 8.54, (0, 0, 1920, 1000)),
    'heart':      ('hyunjin_05.mov', 4.03, 10.18, (0, 0, 1920, 1000)),
    'concert_mic': ('hyunjin_06.mov', 10.20, 11.96, (360, 0, 1735, 990)),
    'crest':      ('hyunjin_05.mov', 10.18, 11.66, (40, 90, 2056, 1150)),
    'glasses':    ('hyunjin_05.mov', 0.00, 1.52, (0, 0, 1340, 1090)),
    'mirror':     ('hyunjin_01.mov', 0.00, 5.53, (116, 0, 1978, 1180)),
    'kiss':       ('hyunjin_04.mov', 7.06, 8.50, (0, 0, 2096, 1020)),
    'concert':    ('hyunjin_06.mov', 0.00, 4.80, (214, 0, 1881, 990)),
    'hood':       ('hyunjin_04.mov', 3.90, 7.06, (0, 0, 1800, 1180)),
    'green_pose': ('hyunjin_04.mov', 8.50, 10.37, (0, 0, 2096, 1180)),
    'hood_cap':   ('hyunjin_04.mov', 0.00, 3.90, (0, 120, 1800, 1000)),
    'green_cam':  ('hyunjin_04.mov', 10.37, 11.55, (0, 0, 2096, 1180)),
    'grey_hood':  ('hyunjin_04.mov', 11.55, 12.86, (0, 0, 2096, 1180)),
}
FPS_M = 6.0


def measure(name):
    f, t0, t1, safe = LIB[name]
    vf = '%s,fps=%g,scale=1000:-2,format=rgb24' % (BASE, FPS_M)
    r = subprocess.run(['ffmpeg', '-v', 'error', '-ss', '%.3f' % t0, '-t', '%.3f' % (t1 - t0), '-i', MEDIA + f, '-vf', vf,
                        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True)
    h = 563
    arr = np.frombuffer(r.stdout, np.uint8)
    n = len(arr) // (1000 * h * 3)
    frames = arr[:n * 1000 * h * 3].reshape(n, h, 1000, 3)
    k = 2096 / 1000.0
    hint = ((safe[0] + safe[2]) / 2 / k, (safe[1] + safe[3]) / 2 / k)
    raw = track(list(frames), hint=hint, tracker=TR, max_jump=0.35)
    t = t0 + np.arange(n) / FPS_M
    fx, fy, fh = raw[:, 0] * k, raw[:, 1] * k, raw[:, 2] * k
    L = np.zeros(n); G = np.zeros(n); D = np.zeros(n)
    prev = None
    for i in range(n):
        im = frames[i]
        lab = cv2.cvtColor(im, cv2.COLOR_RGB2LAB)
        L[i] = lab[..., 0].mean() * 100 / 255 * 2.55          # Lab-L im 0..255-Maß wie bei der Vorlage
        g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32)
        G[i] = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)).mean()
        small = cv2.resize(g, (96, 54), interpolation=cv2.INTER_AREA)
        D[i] = 0.0 if prev is None else float(np.abs(small - prev).mean())
        prev = small
    # Vorschau: 4 Bilder
    idx = np.linspace(0, n - 1, 4).astype(int)
    thumbs = []
    for i in idx:
        th = cv2.resize(cv2.cvtColor(frames[i], cv2.COLOR_RGB2BGR), (240, 135), interpolation=cv2.INTER_AREA)
        x0, y0, x1, y1 = [int(v / k * 0.24) for v in safe]
        cv2.rectangle(th, (x0, y0), (x1 - 1, y1 - 1), (0, 255, 255), 1)
        if not np.isnan(fx[i]):
            cv2.circle(th, (int(fx[i] / k * 0.24), int(fy[i] / k * 0.24)), 3, (0, 0, 255), -1)
        cv2.putText(th, '%s t=%.1f' % (name, t[i]), (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        thumbs.append(th)
    return dict(t=t, fx=fx, fy=fy, fh=fh, L=L, G=G, D=D, safe=np.array(safe)), np.hstack(thumbs)


if __name__ == '__main__':
    os.makedirs(HERE + 'check', exist_ok=True)
    TR = FaceTracker(score=0.5)
    res, rows = {}, []
    for name in LIB:
        d, th = measure(name)
        res[name] = d
        rows.append(th)
        ok = int((~np.isnan(d['fx'])).sum())
        print('%-12s %2d Messpunkte, Gesicht in %2d, Höhe %s px, L %.0f' % (name, len(d['t']), ok, np.round(np.nanpercentile(d['fh'], [10, 50, 90])), np.median(d['L'])), flush=True)
    flat = {}
    for name, d in res.items():
        for k, v in d.items():
            flat['%s__%s' % (name, k)] = v
    np.savez(HERE + 'lib_measure.npz', **flat)
    half = (len(rows) + 1) // 2
    cv2.imwrite(HERE + 'check/lib_a.jpg', np.vstack(rows[:half]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    cv2.imwrite(HERE + 'check/lib_b.jpg', np.vstack(rows[half:]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print('fertig')
