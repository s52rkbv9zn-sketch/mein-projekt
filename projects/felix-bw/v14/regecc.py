"""regecc.py V13 V14 T0 T1: ECC-Beschleunigung global / ohne Kopf / nur Kopf je Video"""
import sys, subprocess, numpy as np, cv2
sys.path.insert(0, '/home/user/mein-projekt/edit-toolkit')
from face_track import FaceTracker
W, H = 1672, 1080; w, h = 256, 160
t0, t1 = float(sys.argv[3]), float(sys.argv[4]); s, e = int(t0 * 60), int(t1 * 60)
def rd(v):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', v, '-vf', 'fps=60,format=gray', '-f', 'rawvideo', '-'], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W)[s:e]
V = [rd(sys.argv[1]), rd(sys.argv[2])]
ft = FaceTracker(score=0.3)
boxes = []
last = None
for g in V[1]:
    d = ft.detect(cv2.cvtColor(g, cv2.COLOR_GRAY2RGB))
    if d: last = max(d, key=lambda q: q[3])
    boxes.append(last)
MODEL = cv2.MOTION_TRANSLATION if "--tr" in sys.argv else cv2.MOTION_AFFINE
crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5)
def acc(F, mode):
    c = np.array([w / 2, h / 2]); out = []; prev = None; pm = None
    for i, g in enumerate(F):
        sm = cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
        m = np.ones((h, w), np.uint8)
        b = boxes[i]
        if b is not None and mode != 'all':
            x, y, bw, bh = b[0], b[1], b[2], b[3]
            cx, cy = (x + bw / 2) * w / W, (y + bh / 2 - 0.2 * bh) * h / H
            hm = np.zeros((h, w), np.uint8)
            cv2.ellipse(hm, (int(cx), int(cy)), (int(bw * 1.0 * w / W), int(bh * 1.2 * h / H)), 0, 0, 360, 1, -1)
            m = (1 - hm).astype(np.uint8) if mode == 'nohead' else hm
        if prev is not None:
            M = np.eye(2, 3, dtype=np.float32)
            try: _, M = cv2.findTransformECC(prev, sm, M, MODEL, crit, pm, 5)
            except cv2.error: pass
            out.append(M[:, 2].astype(np.float64))
        prev, pm = sm, m
    o = np.array(out)
    return np.median(np.linalg.norm(np.diff(o, 2, axis=0), axis=1))
for mode in ('all', 'nohead', 'head'):
    print('%-7s v13 %.3f  v14 %.3f' % (mode, acc(V[0], mode), acc(V[1], mode)))
