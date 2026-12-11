"""Gesichtsausschnitte: facecrops.py OUT.jpg FRAMES(komma, a-b) VIDEO1 [VIDEO2 ...]  (Zeilen = Videos, Spalten = Bilder)
Ausschnitt je Bild um das per YuNet gefundene Gesicht (gleiche Lage für alle Videos: aus dem ersten Video)."""
import sys, subprocess, numpy as np, cv2
sys.path.insert(0, '/home/user/mein-projekt/edit-toolkit')
from face_track import FaceTracker
out, fr_s, vids = sys.argv[1], sys.argv[2], sys.argv[3:]
frames = []
for p in fr_s.split(','):
    if '-' in p:
        a, b = map(int, p.split('-')); frames += list(range(a, b + 1))
    else:
        frames.append(int(p))
W, H = 1672, 1080
OFF = {}
def read(v):
    if '@' in v:
        v, o = v.split('@'); OFF[len(OFF)] = int(o)
    else:
        OFF[len(OFF)] = 0
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', v, '-vf', 'format=gray', '-f', 'rawvideo', '-'], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W)
ft = FaceTracker(score=0.4)
V = [read(v) for v in vids]
SZ = int(sys.argv[0] and 300)
rows = []
boxes = {}
for n in frames:
    best = None
    for vv in V:
        g = vv[min(max(n - OFF[V.index(vv) if False else 0], 0), len(vv) - 1)]
        d = ft.detect(cv2.cvtColor(g, cv2.COLOR_GRAY2RGB))
        if d:
            d = max(d, key=lambda q: q[3])
            best = d if best is None else best
            break
    boxes[n] = best
cs = [b for b in boxes.values() if b is not None]
for vi, vv in enumerate(V):
    row = []
    for n in frames:
        b = boxes[n] or (cs[0] if cs else (W / 2, H / 3, 200, 200, 0))
        cx, cy, fh = b[0], b[1], max(b[2], b[3])
        s = int(fh * 1.9)
        x0, y0 = int(cx - s / 2), int(cy - s / 2)
        g = vv[min(max(n - OFF[vi], 0), len(vv) - 1)]
        pad = cv2.copyMakeBorder(g, s, s, s, s, cv2.BORDER_CONSTANT, value=0)
        c = pad[y0 + s:y0 + 2 * s, x0 + s:x0 + 2 * s]
        c = cv2.resize(c, (300, 300), interpolation=cv2.INTER_LANCZOS4)
        c = cv2.cvtColor(c, cv2.COLOR_GRAY2BGR)
        cv2.putText(c, '%d %.2fs' % (n, n / 60), (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        row.append(c)
    rows.append(np.hstack(row))
cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
print(boxes)
