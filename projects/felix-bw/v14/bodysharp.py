"""bodysharp.py T0 T1 VIDEO...: Laplace-Varianz bei 940 px außerhalb des Kopfs (Ellipse aus YuNet im ersten Video), nur Körper (hell>0.08)"""
import sys, subprocess, numpy as np, cv2
sys.path.insert(0, '/home/user/mein-projekt/edit-toolkit')
from face_track import FaceTracker
W, H = 1672, 1080
t0, t1 = float(sys.argv[1]), float(sys.argv[2]); s, e = int(t0 * 60), int(t1 * 60)
def rd(v):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', v, '-vf', 'fps=60,format=gray', '-f', 'rawvideo', '-'], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W)[s:e]
V = [rd(v) for v in sys.argv[3:]]
ft = FaceTracker(score=0.3); last = None
w2, h2 = 940, int(round(H * 940 / W))
res = [[] for _ in V]; resh = [[] for _ in V]
for i in range(len(V[0])):
    d = ft.detect(cv2.cvtColor(V[-1][i], cv2.COLOR_GRAY2RGB))
    if d: last = max(d, key=lambda q: q[3])
    hm = np.zeros((h2, w2), np.uint8)
    if last is not None:
        x, y, bw, bh = last[:4]; k = 940 / W
        cv2.ellipse(hm, (int((x + bw / 2) * k), int((y + bh * 0.3) * k)), (int(bw * 1.1 * k), int(bh * 1.4 * k)), 0, 0, 360, 1, -1)
    for j, F in enumerate(V):
        g = cv2.resize(F[i], (w2, h2), interpolation=cv2.INTER_AREA)
        L = cv2.Laplacian(g, cv2.CV_64F)
        m = (hm == 0) & (cv2.GaussianBlur(g, (0, 0), 3) > 20)
        res[j].append(L[m].var()); resh[j].append(L[hm > 0].var())
for j, v in enumerate(sys.argv[3:]):
    print('%-40s Körper %.1f  Kopf %.1f' % (v[-40:], np.median(res[j]), np.median(resh[j])))
