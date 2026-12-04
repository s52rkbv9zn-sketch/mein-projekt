#!/usr/bin/env python3
"""Die beiden GTA-Zeichen der Vorlage (unten links) herauslösen: Einleitung (Bild 0-166) das bunte „VI“-Zeichen, Hauptteil
(Bild 167-480) das „San Andreas“-Zeichen. Auf Wunsch des Nutzers bleiben sie im Edit stehen.

Die Zeichen stehen fest, der Hintergrund wechselt: Pixel des Zeichens ändern sich über die Zeit kaum (Streuung klein), Hintergrund-
Pixel stark. Daraus ergibt sich die Deckkraft (alpha). Die Farbe kommt aus den Schwarzbildern der Vorlage (dort liegt das Zeichen
auf Schwarz, also Farbe x Deckkraft = vormultiplizierte Farbe). Beides wird auf die Ausgabegröße 1080 gebracht.

    python3 logos.py [A.raw]       ->  logos.npz (je Zeichen: vormultiplizierte Farbe, alpha, Lage im 1080er Bild)
"""
import os, sys
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__)) + '/'
RAW = sys.argv[1] if len(sys.argv) > 1 else HERE + 'A.raw'
OUT = 1080
K = OUT / 576.0
Y0, Y1, X0, X1 = 380, 576, 0, 200                  # Suchbereich unten links (576er Bild)
SECTIONS = {
    'vi': (list(range(0, 166)), [37, 38, 120, 121, 122]),
    'sa': ([i for i in range(172, 323) if i not in (204, 205)], [245, 290, 291, 292, 315, 316, 317]),
}


def main():
    A = np.memmap(RAW, dtype=np.uint8, mode='r', shape=(621, 576, 576, 3))
    L = np.load(HERE + 'refparams.npz')['L']
    res = {}
    for name, (frames, blacks) in SECTIONS.items():
        ids = [i for i in frames if L[i] >= 8]
        S = np.stack([np.ascontiguousarray(A[i][Y0:Y1, X0:X1]).astype(np.float32) for i in ids])
        sd = S.std(0).mean(2)
        alpha = np.clip((20.0 - sd) / 14.0, 0.0, 1.0)              # Streuung unter 6: Zeichen, über 20: Hintergrund
        # nur die zusammenhängende Fläche des Zeichens (keine zufällig ruhigen Hintergrund-Stellen)
        core = (alpha > 0.5).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(core, 8)
        keep = np.zeros_like(core)
        for k in range(1, n):
            if stats[k, cv2.CC_STAT_AREA] >= 40:
                keep[lab == k] = 1
        keep = cv2.dilate(keep, np.ones((5, 5), np.uint8))
        alpha *= keep
        prem = np.stack([np.ascontiguousarray(A[i][Y0:Y1, X0:X1]).astype(np.float32) for i in blacks]).mean(0)
        prem = np.minimum(prem, alpha[..., None] * 255.0)
        ys, xs = np.nonzero(alpha > 0.02)
        y0, y1, x0, x1 = max(ys.min() - 3, 0), ys.max() + 4, max(xs.min() - 3, 0), xs.max() + 4
        a_c, p_c = alpha[y0:y1, x0:x1], prem[y0:y1, x0:x1]
        # auf Ausgabegröße: weich vergrößern, Kanten leicht nachschärfen
        size = (int(round((x1 - x0) * K)), int(round((y1 - y0) * K)))
        a_b = cv2.resize(a_c, size, interpolation=cv2.INTER_CUBIC)
        p_b = cv2.resize(p_c, size, interpolation=cv2.INTER_CUBIC)
        a_b = np.clip(a_b + 0.6 * (a_b - cv2.GaussianBlur(a_b, (0, 0), 1.2)), 0, 1)
        p_b = np.clip(p_b + 0.6 * (p_b - cv2.GaussianBlur(p_b, (0, 0), 1.2)), 0, 255)
        p_b = np.minimum(p_b, a_b[..., None] * 255.0)
        res[name + '_p'] = np.round(p_b).astype(np.uint8)
        res[name + '_a'] = np.round(a_b * 255).astype(np.uint8)
        res[name + '_xy'] = np.array([int(round((X0 + x0) * K)), int(round((Y0 + y0) * K))])
        print('%s: %d Bilder, Zeichen %dx%d px bei x %d, y %d (1080er Bild)' % (name, len(ids), size[0], size[1], *res[name + '_xy']))
    np.savez_compressed(HERE + 'logos.npz', **res)


if __name__ == '__main__':
    main()
