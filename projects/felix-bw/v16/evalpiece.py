"""evalpiece.py PIECE.mp4 T0 : Helligkeit/Bewegung je Bild gegen Vorlage (Rohindex) und v15"""
import sys, subprocess, numpy as np
p, t0 = sys.argv[1], float(sys.argv[2])
n0 = int(round(t0 * 60))
b = subprocess.run(['ffmpeg', '-v', 'error', '-i', p, '-vf', 'fps=60:start_time=0,scale=160:100:flags=area,format=gray', '-f', 'rawvideo', '-pix_fmt', 'gray', '-'], capture_output=True).stdout
F = np.frombuffer(b, np.uint8).reshape(-1, 100, 160).astype(np.float32)
m = F.reshape(len(F), -1).mean(1); d = np.concatenate([[np.nan], np.abs(np.diff(F, axis=0)).reshape(len(F) - 1, -1).mean(1)])
r = np.load(sys.argv[0].rsplit('/', 1)[0] + '/c_refraw.npz'); v = np.load(sys.argv[0].rsplit('/', 1)[0] + '/c_v15_0.npz')
print(' n     t   | m ref  v16  v15 |  d ref  v16  v15')
for i in range(len(F)):
    n = n0 + i
    print('%3d %6.3f | %5.1f %5.1f %5.1f | %5.1f %5.1f %5.1f' % (n, n / 60, r['m'][n], m[i], v['m'][n], r['d'][n], d[i], v['d'][n]))
sl = slice(n0 + 1, n0 + len(F))
print('Mittel d: ref %.2f v16 %.2f v15 %.2f   |m-ref| %.2f max %.1f' % (r['d'][sl].mean(), np.nanmean(d[1:]), v['d'][sl].mean(),
      np.abs(m - r['m'][n0:n0 + len(F)]).mean(), np.abs(m - r['m'][n0:n0 + len(F)]).max()))
