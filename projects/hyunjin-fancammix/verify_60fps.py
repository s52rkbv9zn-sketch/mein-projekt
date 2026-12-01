#!/usr/bin/env python3
"""Prüfung eines 60-fps-Edits (zwei Ausgabebilder je Vorlagenbild):
  - doppelte Bilder (außer Schwarzbildern): echte 60 fps heißt, jedes Bild ist neu
  - Gleichmäßigkeit der Halbschritte: Bewegung (optischer Fluss) von Bild 2i -> 2i+1 gegen 2i+1 -> 2i+2,
    Schnitte und Schwarzbilder ausgenommen. 1 = perfekt gleichmäßig; Version 3: Median 1,18, nur 6 von 231 Paaren über 2.
  - optional Bildblätter im 60er-Takt an gewählten Stellen (Vorlagenbild-Nummern)
    python3 verify_60fps.py EDIT.mp4 [AUSGABEORDNER Vorlagenbild ...]
"""
import os, subprocess, sys
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__)) + '/'
sys.path.insert(0, HERE)
from render import SCENES, LOOP_OFF, LOOP_FROM, LOOP_TO, N_TOTAL

EDIT = sys.argv[1]
OUTD = sys.argv[2] if len(sys.argv) > 2 else None
SHEETS = [int(x) for x in sys.argv[3:]]
r = subprocess.run(['ffmpeg', '-v', 'error', '-i', EDIT, '-vf', 'scale=288:288:flags=area', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'],
                   capture_output=True).stdout
E = np.frombuffer(r, np.uint8).reshape(-1, 288, 288, 3)
n = len(E)
G = np.array([cv2.cvtColor(e, cv2.COLOR_BGR2GRAY) for e in E])
lum = G.reshape(n, -1).mean(1)
dark = lum < 12
print('Bilder: %d (Soll %d)' % (n, N_TOTAL * 2))

d = np.abs(np.diff(G.astype(np.float32), axis=0)).mean(axis=(1, 2))
END = 2 * 480                                                 # ab dem Schleier (480) und den Flächen 481-500: gewollt stehende Bilder
dup = [k for k in range(min(n - 1, END)) if d[k] < 0.15 and not dark[k] and not dark[k + 1]]
print('Doppelte Bilder außer Schwarzbildern und Schluss: %d %s' % (len(dup), dup[:30]))

dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)


def norm(g):
    g = g.astype(np.float32)
    return np.clip((g - g.mean()) / max(g.std(), 1) * 40 + 128, 0, 255).astype(np.uint8)


mag = np.zeros(n - 1)
for k in range(n - 1):
    f = dis.calc(norm(G[k]), norm(G[k + 1]), None)
    mag[k] = np.median(np.hypot(f[..., 0], f[..., 1])[24:-24, 24:-24])

cuts = {sc[1] for sc in SCENES}
cuts |= {c + LOOP_OFF for c in list(cuts) if LOOP_FROM <= c < LOOP_TO}
cuts |= {LOOP_FROM + LOOP_OFF, LOOP_TO, 481}
skip = set()
for c in cuts:
    skip |= {c - 1, c}
res = []
for i in range(n // 2 - 1):
    if i in skip or i + 1 in skip or dark[2 * i] or dark[2 * i + 1] or dark[2 * i + 2]:
        continue
    a, b = mag[2 * i], mag[2 * i + 1]
    if max(a, b) < 0.6:
        continue
    res.append((i, a, b, max(a, b) / max(min(a, b), 0.05)))
R = np.array([x[3] for x in res])
print('Halbschritte (Bewegung): %d Paare, Verhältnis Median %.2f, 90%% %.2f, über 2: %d' % (len(R), np.median(R), np.percentile(R, 90), (R > 2).sum()))
print('ungleichmäßigste (Vorlagenbild, 1. Hälfte, 2. Hälfte):', [(x[0], round(float(x[1]), 2), round(float(x[2]), 2)) for x in sorted(res, key=lambda x: -x[3])[:10]])

if OUTD and SHEETS:
    os.makedirs(OUTD, exist_ok=True)
    for c in SHEETS:
        ids = list(range(2 * c - 6, 2 * c + 10))
        tiles = [cv2.resize(E[i], (200, 200)) if 0 <= i < n else np.zeros((200, 200, 3), np.uint8) for i in ids]
        for t, i in zip(tiles, ids):
            cv2.putText(t, '%d (%d)' % (i, i // 2), (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
        img = np.vstack([np.hstack(tiles[:8]), np.hstack(tiles[8:])])
        path = os.path.join(OUTD, 'f60_%d.jpg' % c)
        cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print('Blatt:', path)
