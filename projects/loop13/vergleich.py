"""python3 vergleich.py VORLAGE EDIT ORDNER – je Schnitt die Bilder −2 … +3, Vorlage oben / Edit unten (6 Bögen), dazu Kennzahlen."""
import json, os, sys
import cv2
import numpy as np
from messen import bilder, maske

HIER = os.path.dirname(os.path.abspath(__file__))


def main():
    v, e, d = sys.argv[1:4]
    os.makedirs(d, exist_ok=True)
    A, B = bilder(v, 522), bilder(e, 522, 576)
    tl = json.load(open(os.path.join(HIER, 'timeline.json')))
    cuts = [35] + sorted([s['runde1'] for s in tl['slots'][1:]] + [s['runde2'] for s in tl['slots']]) + [486]
    t = 176
    zeilen = []
    for c in cuts:
        r = []
        for X, n in ((A, 'V'), (B, 'E')):
            z = []
            for f in range(c - 2, c + 4):
                im = cv2.resize(X[f], (t, t), interpolation=cv2.INTER_AREA)
                cv2.putText(im, f'{n}{f}', (3, 14), 0, .45, (0, 0, 0), 3); cv2.putText(im, f'{n}{f}', (3, 14), 0, .45, (0, 255, 255), 1)
                z.append(im)
            r.append(np.hstack(z))
        zeilen.append(np.vstack(r + [np.full((6, t * 6, 3), 90, np.uint8)]))
    for i in range(0, len(zeilen), 9):
        teil = zeilen[i:i + 9]
        while len(teil) < 9:
            teil.append(np.zeros_like(teil[0]))
        cv2.imwrite(f'{d}/schnitte_{i // 9 + 1}.jpg', np.vstack([np.hstack(teil[j:j + 3]) for j in range(0, 9, 3)]), [1, 88])
    m = maske(576) > 0
    g = lambda X: np.array([float(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)[m].mean()) for f in X])
    a, b = g(A), g(B)
    print('Helligkeit: Korrelation %.3f, mittlere Abweichung %.1f, größte %.1f bei Bild %d' % (np.corrcoef(a, b)[0, 1], abs(a - b).mean(), abs(a - b).max(), abs(a - b).argmax()))
    dd = lambda X: np.array([0] + [float(np.abs(cv2.resize(X[i], (96, 96), interpolation=cv2.INTER_AREA).astype(float) - cv2.resize(X[i - 1], (96, 96), interpolation=cv2.INTER_AREA)).mean()) for i in range(1, 522)])
    da, db = dd(A), dd(B)
    fehl = [c for c in cuts if max(db[c - 1:c + 2]) < 0.4 * max(da[c - 1:c + 2])]
    print('Bildwechsel: Korrelation %.3f, zu schwache Schnitte %s, zusätzliche Sprünge %s' % (
        np.corrcoef(da, db)[0, 1], fehl, [i for i in range(1, 522) if db[i] > 18 and max(da[max(0, i - 1):i + 2]) < 9]))


if __name__ == '__main__':
    main()
