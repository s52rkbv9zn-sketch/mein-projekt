"""swap.py V13 V14 : ECC-affin-Beschleunigung (rohe Verschiebung, 256 px) für v13, v14, v14 mit Kopf aus v13, v14 mit geschärftem Kopf"""
import sys, subprocess, numpy as np, cv2
sys.path.insert(0, '/home/user/mein-projekt/edit-toolkit')
from face_track import FaceTracker
W, H = 1672, 1080; w, h = 320, 206
def rd(v):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', v, '-vf', 'fps=60,format=gray', '-f', 'rawvideo', '-'], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W)
A, B = rd(sys.argv[1]), rd(sys.argv[2]); n = min(len(A), len(B))
ft = FaceTracker(score=0.3); last = None
crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5)
names = ['v13', 'v14', 'v14+Kopf v13', 'v13+Kopf v14', 'v13 Kopf weich']
prev = [None] * 5; T = [[] for _ in names]
for i in range(n):
    d = ft.detect(cv2.cvtColor(B[i], cv2.COLOR_GRAY2RGB))
    if d: last = max(d, key=lambda q: q[3])
    m = np.zeros((H, W), np.float32)
    if last is not None:
        x, y, bw, bh = last[:4]
        cv2.ellipse(m, (int(x + bw / 2), int(y + bh * 0.3)), (int(bw * 1.0), int(bh * 1.3)), 0, 0, 360, 1.0, -1)
        m = cv2.GaussianBlur(m, (0, 0), bw * 0.1)
    a, b = A[i].astype(np.float32), B[i].astype(np.float32)
    bs = b + (b - cv2.GaussianBlur(b, (0, 0), 1.0)) * 2.0
    asoft = cv2.GaussianBlur(a, (0, 0), 1.2)
    V = [a, b, b * (1 - m) + a * m, a * (1 - m) + b * m, a * (1 - m) + asoft * m]
    for j, v in enumerate(V):
        s = cv2.resize(v, (w, h), interpolation=cv2.INTER_AREA)
        if prev[j] is not None:
            M = np.eye(2, 3, dtype=np.float32)
            try: _, M = cv2.findTransformECC(prev[j], s, M, cv2.MOTION_AFFINE, crit, None, 5)
            except cv2.error: M = np.full((2, 3), np.nan, np.float32)
            T[j].append(M.ravel())
        prev[j] = s
TR = [(0.53,11),(1.20,5),(2.42,9),(3.01,19),(3.87,5),(4.33,14),(5.16,6),(5.71,7),(6.38,5),(7.60,9),(8.19,19),(8.92,13),(9.51,14),(9.91,15)]
tr = np.zeros(609, bool)
for s_, k_ in TR:
    a_ = int(round(s_ * 60)); tr[max(0, a_ - 1):a_ + k_ + 1] = True
for j, nm in enumerate(names):
    M = np.array(T[j])[:611].reshape(-1, 2, 3); t = M[:, :, 2]
    z = ((M[:, 0, 0] + M[:, 1, 1]) / 2 - 1) * 100; r = np.degrees(np.arctan2(M[:, 1, 0], M[:, 0, 0]))
    v_, z_, r_ = np.linalg.norm(np.diff(t, 2, axis=0), axis=1)[:609], np.abs(np.diff(z, 2))[:609], np.abs(np.diff(r, 2))[:609]
    print('%-20s alle v %.3f z %.3f r %.3f | ruhig v %.3f z %.3f r %.3f' % (nm, np.nanmedian(v_), np.nanmedian(z_), np.nanmedian(r_), np.nanmedian(v_[~tr]), np.nanmedian(z_[~tr]), np.nanmedian(r_[~tr])))
