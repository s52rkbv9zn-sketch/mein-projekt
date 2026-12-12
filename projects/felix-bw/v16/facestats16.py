"""facestats.py FRAMES VIDEO[@off] ... : je Video Mittel über die Bilder: Gesicht-Helligkeit (innen 60 % der Box),
Anteil > 235, Feinzeichnung (Laplace-Varianz, Median 3), Detail-Änderung Bild zu Bild (Morphing-Maß)"""
import sys, subprocess, numpy as np, cv2
sys.path.insert(0, '/home/user/mein-projekt/edit-toolkit')
from face_track import FaceTracker
W, H = 1672, 1080
ft = FaceTracker(score=0.4)
fr = []
for p in sys.argv[1].split(','):
    a, b = (p.split('-') + [p])[:2]
    fr += list(range(int(a), int(b) + 1))
for v in sys.argv[2:]:
    off = 0
    if '@' in v:
        v, off = v.split('@'); off = int(off)
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', v, '-vf', 'format=gray', '-f', 'rawvideo', '-'], capture_output=True).stdout
    V = np.frombuffer(raw, np.uint8).reshape(-1, H, W)
    L, B, Lap, Ch = [], [], [], []
    prev = None
    for n in fr:
        g = V[n - off]
        d = ft.detect(cv2.cvtColor(g, cv2.COLOR_GRAY2RGB))
        if not d:
            prev = None; continue
        cx, cy, w, h, _ = max(d, key=lambda q: q[3])
        x0, x1, y0, y1 = max(0, int(cx - 0.3 * w)), int(cx + 0.3 * w), max(0, int(cy - 0.3 * h)), int(cy + 0.3 * h)
        c = g[y0:y1, x0:x1]
        L.append(c.mean()); B.append((c > 235).mean() * 100)
        c2 = cv2.resize(c, (c.shape[1] // 2, c.shape[0] // 2), interpolation=cv2.INTER_AREA)   # halbe Größe: Korn zählt kaum
        Lap.append(cv2.Laplacian(c2, cv2.CV_64F).var())
        cc = cv2.resize(g[max(0, int(cy - 0.5 * h)):int(cy + 0.5 * h), max(0, int(cx - 0.5 * w)):int(cx + 0.5 * w)], (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
        hp = cc - cv2.GaussianBlur(cc, (0, 0), 3)
        if prev is not None:
            Ch.append(np.abs(hp - prev).mean())
        prev = hp
    print('%-40s n=%d hell %.1f  >235 %.1f%%  lap/2 %.0f  detail-wechsel %.2f' % (v.split('/')[-1] + ('@%d' % off if off else ''), len(L), np.mean(L), np.mean(B), np.median(Lap), np.mean(Ch) if Ch else -1))
