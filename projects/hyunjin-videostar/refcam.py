#!/usr/bin/env python3
"""Kamerabewegung der Vorlage a07d7d2d je Bild messen (nur der Hintergrund, ohne die Person).

Je Szene wird ein Bezugsbild r gewählt (erstes Bild nach dem Schnitt mit genug Hintergrund-Punkten). Für jedes Bild t der
Szene wird die Ähnlichkeitsabbildung (Verschiebung, Zoom, Drehung) von r nach t geschätzt: ORB-Punkte am Rand, RANSAC.
Bilder ohne brauchbare Punkte (Blitz, Blende, Unschärfe) werden zwischen den gültigen Nachbarn gerade gezogen.

    python3 refcam.py          (liest A.raw im selben Ordner, schreibt refcam.npz)

Ergebnis: M[t] (2x3) für t = 0..334, je Szene bezogen auf ihr Bezugsbild.
"""
import os
import numpy as np
import cv2

W = os.path.dirname(os.path.abspath(__file__)) + '/'
SCENE_START = [0, 47, 67, 86, 105, 125, 145, 183, 201, 221, 240, 259, 279, 299]
ENDS = SCENE_START[1:] + [335]
A = np.memmap(W + 'A.raw', dtype=np.uint8, mode='r', shape=(488, 576, 576, 3))
MASK = np.zeros((576, 576), np.uint8)
MASK[:, :130] = 255          # linker Rand
MASK[:, 446:] = 255          # rechter Rand
MASK[:66, :] = 255           # oberer Rand (Himmel, Gebäude); die Person in der Mitte bleibt außen vor
ORB = cv2.ORB_create(1500)
BF = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
_cache = {}


def feats(t):
    if t not in _cache:
        g = cv2.cvtColor(np.ascontiguousarray(A[t]), cv2.COLOR_BGR2GRAY)
        _cache[t] = ORB.detectAndCompute(g, MASK)
    return _cache[t]


def estimate(ta, tb):
    """Ähnlichkeitsabbildung von Bild ta nach Bild tb (2x3) oder None"""
    (ka, da), (kb, db) = feats(ta), feats(tb)
    if da is None or db is None or len(ka) < 12 or len(kb) < 12:
        return None
    m = BF.match(da, db)
    if len(m) < 12:
        return None
    a = np.float32([ka[x.queryIdx].pt for x in m])
    b = np.float32([kb[x.trainIdx].pt for x in m])
    M, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=2.0)
    if M is None or inl is None or int(inl.sum()) < 12:
        return None
    s = float(np.hypot(M[0, 0], M[1, 0]))
    if not (0.92 < s < 1.08) or max(abs(M[0, 2]), abs(M[1, 2])) > 60:
        return None
    return M


def main():
    M_all = np.zeros((335, 2, 3))
    valid = np.zeros(335, bool)
    for s, e in zip(SCENE_START, ENDS):
        r = s + 2
        for cand in range(s + 2, min(e, s + 9)):
            if len(feats(cand)[0]) >= 60:
                r = cand
                break
        for t in range(s, e):
            M = np.array([[1.0, 0, 0], [0, 1.0, 0]]) if t == r else estimate(r, t)
            if M is not None:
                M_all[t] = M
                valid[t] = True
        # Lücken zwischen den gültigen Bildern gerade ziehen
        idx = np.arange(s, e)
        ok = valid[s:e]
        vals = M_all[s:e].reshape(-1, 6).copy()
        if ok.any():
            for j in range(6):
                vals[:, j] = np.interp(idx, idx[ok], vals[ok, j])
        else:
            vals[:] = [1, 0, 0, 0, 1, 0]
        M_all[s:e] = vals.reshape(-1, 2, 3)
        print('Szene %3d-%3d: Bezug %d, gültig %2d von %2d, Verschiebung mittel x %4.1f y %4.1f px, Zoom-Schwankung %.2f %%' % (
            s, e - 1, r, int(ok.sum()), e - s, np.abs(vals[:, 2]).mean(), np.abs(vals[:, 5]).mean(),
            np.std(np.hypot(vals[:, 0], vals[:, 3]) - 1) * 100))
    np.savez(W + 'refcam.npz', M=M_all, valid=valid)
    print('gespeichert:', W + 'refcam.npz')


if __name__ == '__main__':
    main()
