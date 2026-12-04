#!/usr/bin/env python3
"""Kamerabewegung der Vorlage je Bildpaar (t, t+1) messen: Zoom s und Verschiebung (dx, dy) in 576er Pixeln.
(Inhalt von Bild t+1, um s vergrößert und um (dx, dy) verschoben, ergibt Bild t; s < 1 heißt: es wird hineingezoomt.)

Zwei Verfahren, weil keines überall trägt:
  * Bewegungsfeld (DIS) über das ganze Bild + Ähnlichkeitsabbildung (RANSAC): genau, solange die Bilder scharf sind
    (Anteil passender Punkte ab 35 %).
  * Vorlagenvergleich (Bildmitte, Zoom in 0,5-%-Schritten): trägt auch in verwischten Wisch-Bildern; sein Zoom ist dort aber
    überschätzt und wird halbiert.
Ruhige Abschnitte bekommen den gleichmäßigen Szenenzoom (Tabelle SCENES im Renderer, gemessen über die scharfen Bilder);
nur deutliche Abweichungen davon (Zoom-Stöße, Wischer, Schwenks) werden einzeln übernommen.

    python3 measure_motion.py [A.raw]       ->  ref_motion.json
"""
import json, os, sys
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__)) + '/'
RAW = sys.argv[1] if len(sys.argv) > 1 else HERE + 'A.raw'
CUTS = [22, 43, 64, 85, 105, 125, 146, 167, 185, 205, 224, 246, 265, 284, 304, 318, 324]
SKIP = (166, 167, 168, 169, 170, 171, 204, 205)


def main():
    sys.path.insert(0, HERE)
    from render import SCENES
    A = np.memmap(RAW, dtype=np.uint8, mode='r', shape=(621, 576, 576, 3))
    L = np.load(HERE + 'refparams.npz')['L']
    gray = lambda t: cv2.cvtColor(np.ascontiguousarray(A[t]), cv2.COLOR_BGR2GRAY)
    # Bewegungsfeld
    DIS = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    YY, XX = np.mgrid[24:552:12, 24:552:12]
    P = np.stack([XX.ravel(), YY.ravel()], 1).astype(np.float32)
    keep = ~(((P[:, 0] < 200) & (P[:, 1] > 420)) | ((P[:, 0] < 140) & (P[:, 1] < 70)) | ((P[:, 0] > 470) & (P[:, 1] > 470)))
    P = P[keep]
    # Vorlagenvergleich
    N = 192
    SC = np.exp(np.linspace(np.log(0.84), np.log(1.2), 72))
    small = lambda t: cv2.resize(gray(t).astype(np.float32), (N, N), interpolation=cv2.INTER_AREA)

    def tpl(t, u):
        a = cv2.GaussianBlur(small(t), (0, 0), 2.0)
        b0 = small(u)
        best = None
        for s in SC:
            M = np.array([[s, 0, N / 2 * (1 - s)], [0, s, N / 2 * (1 - s)]], np.float32)
            b = cv2.GaussianBlur(cv2.warpAffine(b0, M, (N, N), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT), (0, 0), 2.0)
            res = cv2.matchTemplate(a, b[44:148, 44:148], cv2.TM_CCOEFF_NORMED)
            _, mx, _, loc = cv2.minMaxLoc(res)
            if best is None or mx > best[0]:
                best = (mx, s, (loc[0] - 44) * 576 / N, (loc[1] - 44) * 576 / N)
        return best

    steady = {}
    for name, a, b, f_t, yf, (Z, ma, mb) in SCENES:
        for t in range(a, b - 1):
            steady[t] = float(np.exp(-np.log(Z) / max(mb - ma, 1)))
    out = {}
    for t in range(323):
        u = t + 1
        if u in CUTS or L[t] < 10 or L[u] < 10 or t in SKIP or u in (166, 323):
            continue
        flow = DIS.calc(gray(u), gray(t), None)
        dst = P + flow[P[:, 1].astype(int), P[:, 0].astype(int)]
        M, inl = cv2.estimateAffinePartial2D(P, dst, method=cv2.RANSAC, ransacReprojThreshold=2.0)
        if M is not None and inl.mean() >= 0.35:
            s = float(np.hypot(M[0, 0], M[1, 0]))
            d = M[:, :2] @ np.array([288.0, 288.0]) + M[:, 2] - 288.0
            src = 'fluss'
        else:
            q, s, dx, dy = tpl(t, u)
            if q < 0.75:
                continue
            s, d, src = float(np.exp(0.5 * np.log(s))), np.array([dx, dy]), 'vergleich'
        st = steady.get(t, 1.0)
        if abs(np.log(s) - np.log(st)) < 0.025:
            s = st
        out[str(t)] = [round(s, 4), round(float(d[0]), 1), round(float(d[1]), 1), src]
    json.dump(out, open(HERE + 'ref_motion.json', 'w'))
    print(len(out), 'Bildpaare gemessen')


if __name__ == '__main__':
    main()
