"""selfcheck.py OUT_DIR V11 V13 V14 : Gesichtsvergleich (v11/v13/v14 bei 1,8 / 3,55 / 6,0 s) und 12 Bilder ab 1,72 s.
Jeder Ausschnitt ist auf das eigene Gesicht des Videos zentriert (YuNet), Größe = 2,1 x Gesichtshöhe aus v14."""
import sys, subprocess, numpy as np, cv2
sys.path.insert(0, '/home/user/mein-projekt/edit-toolkit')
from face_track import FaceTracker
out, vids = sys.argv[1], sys.argv[2:5]
names = ['v11', 'v13', 'v14']
W, H = 1672, 1080
ft = FaceTracker(score=0.3)
def read(v):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', v, '-vf', 'format=gray', '-f', 'rawvideo', '-'], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W)
V = [read(v) for v in vids]
last = {}
def face(vi, n):
    d = ft.detect(cv2.cvtColor(V[vi][n], cv2.COLOR_GRAY2RGB))
    if d:
        last[vi] = max(d, key=lambda q: q[3])
    return last.get(vi)
def crop(vi, n, size, sz=340):
    b = face(vi, n) or face(2, n)
    cx, cy = b[0], b[1]
    s = int(size)
    pad = cv2.copyMakeBorder(V[vi][n], s, s, s, s, cv2.BORDER_CONSTANT, value=0)
    x0, y0 = int(cx - s / 2) + s, int(cy - s / 2) + s
    c = cv2.resize(pad[y0:y0 + s, x0:x0 + s], (sz, sz), interpolation=cv2.INTER_AREA if s > sz else cv2.INTER_CUBIC)
    return cv2.cvtColor(c, cv2.COLOR_GRAY2BGR)
def lab(img, txt):
    cv2.putText(img, txt, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4)
    cv2.putText(img, txt, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 230, 255), 2)
    return img
rows = []
for vi in range(3):
    row = []
    for t in (1.8, 3.55, 6.0):
        n = int(round(t * 60))
        b = face(2, n)
        row.append(lab(crop(vi, n, 2.1 * max(b[2], b[3])), '%s  %.2f s' % (names[vi], t)))
    rows.append(np.hstack(row))
cv2.imwrite(out + '/gesicht_v11_v13_v14.jpg', np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
seq = []
for vi in (1, 2):
    row = []
    b = face(2, 103)
    size = 2.0 * max(b[2], b[3])
    for n in range(103, 115):
        row.append(lab(crop(vi, n, size, 260), '%s %.3f' % (names[vi], n / 60)))
    seq.append(np.vstack([np.hstack(row[:6]), np.hstack(row[6:])]))
cv2.imwrite(out + '/v14_12bilder_ab_1_72s.jpg', seq[1], [cv2.IMWRITE_JPEG_QUALITY, 92])
cv2.imwrite(out + '/v13_12bilder_ab_1_72s.jpg', seq[0], [cv2.IMWRITE_JPEG_QUALITY, 88])
print('ok')
