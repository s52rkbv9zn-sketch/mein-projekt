"""mplot.py OUT.png A.npz B.npz [t0 t1] : tx, ty (px/Bild bei 256), Zoom (%/Bild), Rotation je Bildpaar (cv2-Zeichnung)
blau = A (Vorlage), rot = B"""
import sys, numpy as np, cv2
out, fa, fb = sys.argv[1:4]
t0, t1 = (float(sys.argv[4]), float(sys.argv[5])) if len(sys.argv) > 5 else (0, 10.22)
TR = [0.53, 1.20, 2.42, 3.01, 3.87, 4.33, 5.16, 5.71, 6.38, 7.60, 8.19, 8.92, 9.51, 9.91]
Wd, Hp = 1600, 200
rngs = [('tx px', 20), ('ty px', 20), ('Zoom %', 5), ('Rot deg', 1.5)]
img = np.full((Hp * 4 + 30, Wd + 60, 3), 255, np.uint8)
X = lambda tt: (60 + (tt - t0) / (t1 - t0) * Wd).astype(np.int32)
for i, (nm, R) in enumerate(rngs):
    y0 = i * Hp
    for c in TR:
        if t0 <= c <= t1: cv2.rectangle(img, (int(X(np.array(c))), y0), (int(X(np.array(c + 0.1))), y0 + Hp - 4), (225, 225, 225), -1)
    cv2.line(img, (60, y0 + Hp // 2), (60 + Wd, y0 + Hp // 2), (180, 180, 180), 1)
    for s in np.arange(np.ceil(t0 * 2) / 2, t1, 0.5):
        cv2.line(img, (int(X(np.array(s))), y0), (int(X(np.array(s))), y0 + Hp - 4), (235, 235, 235), 1)
        cv2.putText(img, '%.1f' % s, (int(X(np.array(s))) + 2, y0 + Hp - 8), 0, 0.35, (120, 120, 120), 1)
    cv2.putText(img, '%s +-%g' % (nm, R), (2, y0 + 14), 0, 0.4, (0, 0, 0), 1)
for f, col in ((fa, (200, 80, 0)), (fb, (0, 0, 220))):
    d = np.load(f); M = d['raw'][:613].reshape(-1, 2, 3)
    t = np.arange(len(M)) / 60
    vals = [M[:, 0, 2], M[:, 1, 2], (np.array([(x[0, 0] + x[1, 1]) / 2 for x in M]) - 1) * 100, np.degrees(np.arctan2(M[:, 1, 0], M[:, 0, 0]))]
    sel = (t >= t0) & (t <= t1) & ~np.isnan(vals[0])
    for i, ((nm, R), v) in enumerate(zip(rngs, vals)):
        y = i * Hp + Hp / 2 - np.clip(v[sel] / R, -1, 1) * (Hp / 2 - 6)
        pts = np.stack([X(t[sel]), y.astype(np.int32)], 1)
        cv2.polylines(img, [pts], False, col, 1, cv2.LINE_AA)
cv2.imwrite(out, img)
