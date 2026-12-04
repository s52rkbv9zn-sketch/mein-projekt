"""Gesichtsgröße (Anteil der Bildhöhe), Kopf-Oberkante und Lage je 0,33 s (YuNet). Aufruf: gesichter.py VIDEO [VIDEO2]"""
import subprocess, sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'edit-toolkit'))
from face_track import FaceTracker

S = 540


def faces(path, step=10):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-vf', 'fps=30,scale=%d:%d' % (S, S), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                         capture_output=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, S, S, 3)
    ft = FaceTracker(score=0.5)
    out = []
    for i in range(0, len(fr)):
        d = ft.detect(fr[i])
        if d:
            cx, cy, w, h, sc = max(d, key=lambda z: z[2] * z[3])
            # Kopf-Oberkante: Gesichtsbox (Augenbrauen bis Kinn) + ca. 0,6 Gesichtshöhen für Stirn/Haare
            out.append((i, cx / S, cy / S, h / S, (cy - h / 2 - 0.6 * h) / S))
        else:
            out.append((i, np.nan, np.nan, np.nan, np.nan))
    return np.array(out)


if __name__ == '__main__':
    res = [faces(p) for p in sys.argv[1:]]
    print('t     ' + '  '.join('Höhe  x    Kopf' for _ in res))
    n = max(len(r) for r in res)
    for i in range(0, n, 10):
        row = ['%5.2f' % (i / 30.0)]
        for r in res:
            blk = r[i:i + 10]
            with np.errstate(all='ignore'):
                h = np.nanmedian(blk[:, 3]) if len(blk) else np.nan
                x = np.nanmedian(blk[:, 1]) if len(blk) else np.nan
                top = np.nanmin(blk[:, 4]) if len(blk) else np.nan
            row.append('%4.0f%% %4.2f %5.2f' % (100 * h, x, top) if h == h else '   -          ')
        print('  '.join(row))
