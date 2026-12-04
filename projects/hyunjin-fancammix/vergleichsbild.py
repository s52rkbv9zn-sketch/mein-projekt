#!/usr/bin/env python3
"""Vergleichsbild für den Nutzer: je Gruppe oben die Vorlage, unten das Edit, an den Schnitten und Sonder-Übergängen.
    python3 vergleichsbild.py EDIT.mp4 A.raw AUSGABE.jpg
"""
import subprocess, sys
import numpy as np
import cv2

EDIT, RAW, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
A = np.memmap(RAW, dtype=np.uint8, mode='r', shape=(621, 576, 576, 3))
r = subprocess.run(['ffmpeg', '-v', 'error', '-i', EDIT, '-vf', 'fps=30:start_time=0,scale=576:576:flags=area', '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'],
                   capture_output=True).stdout
E = np.frombuffer(r, np.uint8).reshape(-1, 576, 576, 3)
GROUPS = [
    ('Einleitung: Schnitt, Schwarzbild, Schwarz-Weiß-Blitz', [21, 22, 38, 39, 85, 87, 121, 123]),
    ('Unschärfe-Einblendung, weißer Schleier', [146, 149, 153, 166, 167, 169, 171, 185]),
    ('Schwenk-Unschärfe, Vorhang, Schwarzbild', [186, 204, 205, 224, 226, 245, 265, 267]),
    ('Schwarz-Weiß, Schleier, Ende', [290, 293, 315, 318, 323, 480, 482, 490]),
]
TW = 170
rows = []
for title, ids in GROUPS:
    head = np.full((26, TW * len(ids), 3), 30, np.uint8)
    cv2.putText(head, title + '   (oben: Vorlage, unten: mein Edit)', (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    top = np.hstack([cv2.resize(np.ascontiguousarray(A[i]), (TW, TW), interpolation=cv2.INTER_AREA) for i in ids])
    bot = np.hstack([cv2.resize(np.ascontiguousarray(E[i]), (TW, TW), interpolation=cv2.INTER_AREA) for i in ids])
    for j, i in enumerate(ids):
        for img in (top, bot):
            cv2.putText(img, str(i), (j * TW + 4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    rows += [head, top, bot]
cv2.imwrite(OUT, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
print('Vergleichsbild:', OUT, np.vstack(rows).shape)
