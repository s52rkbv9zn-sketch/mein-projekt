"""Vergleich Edit ↔ Vorlage: Helligkeit je 0,1 s (Y, TikTok-Zeichen ausgespart), Bewegung im Porträt je Platz
(DIS-Fluss, p90 je Bild und Gesamtweg des Kopfes, gemessen auf 1024×576), Ton (Pegel je Name, Musik zwischen
den Namen gleich?).  python3 check.py VORLAGE EDIT.mp4"""
import json
import os
import subprocess
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
W, H, FPS = 1024, 576, 30


def frames(p):
    r = subprocess.run(['ffmpeg', '-v', 'error', '-i', p, '-vf', 'fps=30:start_time=0,scale=%d:%d:flags=area' % (W, H),
                        '-t', '29.7', '-f', 'rawvideo', '-pix_fmt', 'gray', '-'], capture_output=True).stdout
    a = np.frombuffer(r, np.uint8)
    return a[:len(a) // (W * H) * (W * H)].reshape(-1, H, W)


def audio(p):
    r = subprocess.run(['ffmpeg', '-v', 'error', '-i', p, '-t', '29.7', '-f', 's16le', '-ac', '1', '-ar', '44100', '-'], capture_output=True).stdout
    return np.frombuffer(r, np.int16).astype(np.float64) / 32768


def motion(fr, k0, k1, mask_wm=False):
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    p90, path = [], np.zeros(2)
    for k in range(k0, k1):
        a, b = fr[k], fr[k + 1]
        fl = dis.calc(a, b, None)
        m = a > 40
        if mask_wm:
            m[400:, 800:] = False
            m[:80, :160] = False
        if m.sum() < 500:
            continue
        p90.append(np.percentile(np.linalg.norm(fl, axis=2)[m], 90))
        path += np.abs(np.median(fl[m], 0))
    return np.mean(p90), np.max(p90), path.sum()


def main():
    ref, ed = sys.argv[1:3]
    tl = json.load(open(os.path.join(HERE, 'timeline.json')))
    A, B = frames(ref), frames(ed)
    n = min(len(A), len(B))
    a = A[:n].astype(np.float32).copy()
    a[:, 400:, 800:] = 15
    a[:, :80, :160] = 15
    la, lb = a.reshape(n, -1).mean(1), B[:n].reshape(n, -1).mean(1)
    print('Helligkeit: Korrelation %.3f, Mittel %.1f / %.1f' % (np.corrcoef(la[::3], lb[::3])[0, 1], la.mean(), lb.mean()))
    print('Bewegung im Halten (p90 px je Bild Mittel/Max, Weg der Bildmitte px) Vorlage | Edit:')
    for i, f in enumerate(tl['fade']):
        k0, k1 = int(f[1] * FPS) + 2, int(f[2] * FPS) - 2
        ma, mb = motion(A, k0, k1, True), motion(B, k0, k1)
        print('  %d  %.2f/%.2f/%.0f | %.2f/%.2f/%.0f' % (i + 1, *ma, *mb))
    xa, xb = audio(ref), audio(ed)
    m = min(len(xa), len(xb))
    xa, xb = xa[:m], xb[:m]
    L = lambda y: 10 * np.log10(np.mean(y ** 2) + 1e-12)
    print('Ton gesamt %.1f / %.1f dB' % (L(xa), L(xb)))
    print('Pegel je Name:', ' '.join('%.1f/%.1f' % (L(xa[int(v['a'] * 44100):int(v['b'] * 44100)]), L(xb[int(v['a'] * 44100):int(v['b'] * 44100)])) for v in tl['voice']))
    cs = []
    for v0, v1 in zip(tl['voice'][:-1], tl['voice'][1:]):
        i, j = int((v0['b'] + 0.8) * 44100), int((v1['a'] - 0.15) * 44100)
        if j > i:
            cs.append(np.corrcoef(xa[i:j], xb[i:j])[0, 1])
    print('Musik zwischen den Namen: Korrelation min %.3f' % min(cs))


if __name__ == '__main__':
    main()
