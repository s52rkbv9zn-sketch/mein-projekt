"""motion.py VIDEO OUT.npz [--crop-right 0.2] : Kamerabewegung je Bildpaar per ECC (MOTION_AFFINE, 256x160 grau, 60 fps)
Spalten: tx, ty (px bei 256 Breite, Bewegung der Bildmitte), zoom (Faktor), rot (Grad), cc; dazu Laplace-Schärfe je Bild (320 px)"""
import sys, subprocess, argparse, numpy as np, cv2
ap = argparse.ArgumentParser(); ap.add_argument('video'); ap.add_argument('out'); ap.add_argument('--crop-right', type=float, default=0)
ap.add_argument('--raw', action='store_true'); ap.add_argument('--w', type=int, default=256); ap.add_argument('--h', type=int, default=160)
a = ap.parse_args()
pr = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v', '-show_entries', 'stream=width,height', '-of', 'csv=p=0', a.video], capture_output=True, text=True).stdout.strip().split(',')
w, h = int(pr[0]), int(pr[1]); vf = 'null' if a.raw else 'fps=60'
if a.crop_right:
    cw = int(w * (1 - a.crop_right)) // 2 * 2; vf += ',crop=%d:%d:0:0' % (cw, h); w = cw
p = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', a.video, '-vf', vf + ',format=gray', '-f', 'rawvideo', '-'], stdout=subprocess.PIPE)
W, H = a.w, a.h
h320 = int(round(h * 320 / w))
crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5)
prev, rows, lap, raw = None, [], [], []
c = np.array([W / 2, H / 2])
while True:
    b = p.stdout.read(w * h)
    if len(b) < w * h: break
    g = np.frombuffer(b, np.uint8).reshape(h, w)
    s = cv2.resize(g, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
    g3 = cv2.resize(g, (320, h320), interpolation=cv2.INTER_AREA)
    lap.append(cv2.Laplacian(g3, cv2.CV_64F).var())
    if prev is not None:
        M = np.eye(2, 3, dtype=np.float32)
        try:
            cc, M = cv2.findTransformECC(prev, s, M, cv2.MOTION_AFFINE, crit, None, 5)
        except cv2.error:
            cc = np.nan
        A, t = M[:, :2].astype(np.float64), M[:, 2].astype(np.float64)
        # M: Koordinaten im aktuellen Bild = A x + t (x im vorigen). Bewegung der Bildinhalte vorige -> aktuelle: Inverse
        Ai = np.linalg.inv(A); ti = -Ai @ t
        d = Ai @ c + ti - c
        z = float(np.sqrt(abs(np.linalg.det(Ai))))
        r = float(np.degrees(np.arctan2(Ai[1, 0], Ai[0, 0])))
        rows.append((d[0], d[1], z, r, cc)); raw.append(M.ravel())
    else:
        rows.append((np.nan,) * 5); raw.append(np.full(6, np.nan))
    prev = s
np.savez(a.out, m=np.array(rows), lap=np.array(lap), raw=np.array(raw))
