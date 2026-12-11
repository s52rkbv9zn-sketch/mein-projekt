"""pullicheck.py VIDEO PM.npz T0 [--cmp V14] : Anteil Pulli-Pixel > 140 je Bild (Pulli = Maske > 0.5, Rand 3 px weg)"""
import sys, subprocess, numpy as np, cv2
v, pmf, t0 = sys.argv[1], sys.argv[2], float(sys.argv[3])
cmpv = sys.argv[sys.argv.index('--cmp') + 1] if '--cmp' in sys.argv else None
d = np.load(pmf); pm = d['pm']; n0 = int(d['n0'])
def frames(path, start, cnt):
    W, H = 1672, 1080
    cmd = ['ffmpeg', '-v', 'error', '-ss', '%.4f' % (start / 60), '-i', path, '-frames:v', str(cnt), '-f', 'rawvideo', '-pix_fmt', 'gray', '-']
    raw = subprocess.run(cmd, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W)
F = frames(v, n0 if '--full' in sys.argv else 0, len(pm))
G = frames(cmpv, n0, len(pm)) if cmpv else None
k = np.ones((7, 7), np.uint8)
prev = None
mx = 0; jm = 0
for i in range(len(pm)):
    m = cv2.erode((pm[i] > 128).astype(np.uint8), k)
    m = cv2.resize(m, (1672, 1080), interpolation=cv2.INTER_NEAREST) > 0
    if m.sum() < 500: continue
    y = F[i][m]
    sh = 100 * (y > 140).mean(); med = np.median(y)
    q = 100 * (y > 60).mean()
    s2 = ''
    if G is not None and i < len(G):
        s2 = '  v14 %.1f%%' % (100 * (G[i][m] > 140).mean())
    j = abs(sh - prev) if prev is not None else 0
    mx = max(mx, sh); jm = max(jm, j)
    tt = (n0 + i) / 60
    if 7.0 <= tt <= 7.8 or i % 6 == 0:
        print('%.3f  >140 %.2f%%  Sprung %.2f  median %.0f  >60 %.1f%%  px %d%s' % (tt, sh, j, med, q, m.sum(), s2))
    prev = sh
print('MAX >140 %.2f%%  MAX Sprung %.2f Pp' % (mx, jm))
