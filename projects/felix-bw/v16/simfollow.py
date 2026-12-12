"""simfollow.py VIDEO REF.npz [--pull 0.35]: Folger auf ein fertiges Video anwenden (Simulation), Kennzahlen."""
import sys, subprocess, numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import follow
import report16

v, refp = sys.argv[1], sys.argv[2]
pull = float(sys.argv[sys.argv.index('--pull') + 1]) if '--pull' in sys.argv else 0.35
W, H = 836, 540
b = subprocess.run(['ffmpeg', '-v', 'error', '-i', v, '-vf', 'fps=60:start_time=0,scale=%d:%d:flags=area,format=gray' % (W, H),
                    '-f', 'rawvideo', '-pix_fmt', 'gray', '-'], capture_output=True).stdout
F = np.frombuffer(b, np.uint8).reshape(-1, H, W).astype(np.float32) / 255
N = len(F)
ref = np.load(refp)['m']
T, w = follow.targets(ref, N, pull)
import cv2
sm = []
for n in range(N):
    o, m0, m1, mode = follow.apply(F[n], T[n], 1.0)
    sm.append(cv2.resize(o, (160, 100), interpolation=cv2.INTER_AREA) * 255)
sm = np.array(sm)
m = sm.reshape(N, -1).mean(1)
d = np.concatenate([[0], np.abs(np.diff(sm, axis=0)).reshape(N - 1, -1).mean(1)])
np.savez(sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else '/dev/null', m=m, d=d)
report16.report(m, d, np.load(refp))
