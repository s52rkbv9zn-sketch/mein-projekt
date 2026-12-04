#!/usr/bin/env python3
"""Kamerazoom der Vorlage je Szene messen (dichtes Bewegungsfeld über das ganze Bild, nur scharfe Bilder).

Je Szene: Kette der Schritte von Bild zu Bild (DIS-Bewegungsfeld, Ähnlichkeitsabbildung mit RANSAC), nur über scharfe
Bilder (Schärfe über 75 % des Szenen-Medians). Ausgabe: Gesamt-Zoomfaktor über die Spanne (erstes bis letztes scharfes
Bild). Die Werte stehen als SCENE_ZOOM in build.py. Die Wiederholungen der Szenen in der zweiten Hälfte der Vorlage
liefern ähnliche Werte (z. B. 89-103: +11,9 %, 243-257: +12,3 %), das spricht für eine verlässliche Messung.

    python3 refzoom.py          (liest A.raw und refparams.npz im selben Ordner)
"""
import os
import numpy as np
import cv2

W = os.path.dirname(os.path.abspath(__file__)) + '/'
SEG = [(0, 47), (47, 67), (67, 86), (86, 105), (105, 125), (125, 145), (145, 183), (183, 201), (201, 221),
       (221, 240), (240, 259), (259, 279), (279, 299), (299, 335)]
A = np.memmap(W + 'A.raw', dtype=np.uint8, mode='r', shape=(488, 576, 576, 3))
G = np.load(W + 'refparams.npz')['G']
DIS = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
YY, XX = np.mgrid[24:552:16, 24:552:16]
PTS = np.stack([XX.ravel(), YY.ravel()], 1).astype(np.float32)


def gray(t):
    return cv2.cvtColor(np.ascontiguousarray(A[t]), cv2.COLOR_BGR2GRAY)


def pair(ta, tb):
    flow = DIS.calc(gray(ta), gray(tb), None)
    dst = PTS + flow[PTS[:, 1].astype(int), PTS[:, 0].astype(int)]
    M, inl = cv2.estimateAffinePartial2D(PTS, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if M is None or inl is None or inl.mean() < 0.25:
        return None
    return M


def main():
    print('SCENE_ZOOM = [')
    for j, (s, e) in enumerate(SEG):
        sharp = [t for t in range(s, e) if G[t] > 0.75 * np.median(G[s:e])]
        a, b = sharp[0], sharp[-1]
        sc, ok = 1.0, 0
        for t in range(a + 1, b + 1):
            if t - 1 in sharp and t in sharp:
                M = pair(t - 1, t)
                if M is not None:
                    ok += 1
                    sc *= float(np.hypot(M[0, 0], M[1, 0]))
        print('    (%.3f, %d, %d),   # Szene %d (%d-%d): %+.1f %%' % (sc, a, b, j, s, e - 1, (sc - 1) * 100))
    print(']')


if __name__ == '__main__':
    main()
