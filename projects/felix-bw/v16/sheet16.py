"""sheet16.py OUT.jpg REF PIECE:T0 ... --frames n1,n2,... : Vorlage oben, Teststück unten"""
import sys, cv2, numpy as np
out = sys.argv[1]; ref = sys.argv[2]
pieces = [a.split(':') for a in sys.argv[3:-1]]
frames = [int(x) for x in sys.argv[-1].split(',')]
def grab(path, idxs, crop=1.0):
    cap = cv2.VideoCapture(path); res = {}; i = 0
    while i <= max(idxs):
        ok, f = cap.read()
        if not ok: break
        if i in idxs: res[i] = f[:, :int(f.shape[1] * crop)]
        i += 1
    return res
R = grab(ref, frames, 0.8)
E = {}
for p, t0 in pieces:
    n0 = int(round(float(t0) * 60))
    want = [n - n0 for n in frames if n >= n0]
    g = grab(p, [w for w in want if w >= 0]) if want else {}
    for w, im in g.items():
        E.setdefault(w + n0, im)
h = 200; cols = []
for n in frames:
    a = cv2.resize(R[n], (int(R[n].shape[1] * h / R[n].shape[0]), h))
    b = E.get(n); b = cv2.resize(b, (int(b.shape[1] * h / b.shape[0]), h)) if b is not None else np.zeros((h, a.shape[1], 3), np.uint8)
    w = max(a.shape[1], b.shape[1])
    a = np.pad(a, ((0, 0), (0, w - a.shape[1]), (0, 0))); b = np.pad(b, ((0, 0), (0, w - b.shape[1]), (0, 0)))
    c = np.vstack([a, b]); cv2.putText(c, '%.2f' % (n / 60), (4, 18), 0, 0.55, (0, 255, 255), 1); cols.append(c)
rows = [np.hstack(cols[i:i + 6]) for i in range(0, len(cols), 6)]
W = max(r.shape[1] for r in rows); rows = [np.pad(r, ((0, 0), (0, W - r.shape[1]), (0, 0))) for r in rows]
cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
