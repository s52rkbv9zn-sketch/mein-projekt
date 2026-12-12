"""curves.py VIDEO OUT.npz [--crop-right 0.2] [--fps 60] : je Bild Helligkeit und Differenz (160x100 Graustufen)"""
import sys, subprocess, numpy as np
v, out = sys.argv[1], sys.argv[2]
cr = float(sys.argv[sys.argv.index('--crop-right') + 1]) if '--crop-right' in sys.argv else 0.0
fps = sys.argv[sys.argv.index('--fps') + 1] if '--fps' in sys.argv else '60'
pr = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v', '-show_entries', 'stream=width,height', '-of', 'csv=p=0', v], capture_output=True, text=True).stdout.strip().split(',')
w, h = int(pr[0]), int(pr[1])
vf = 'fps=%s:start_time=0' % fps
if cr:
    vf += ',crop=%d:%d:0:0' % (int(w * (1 - cr)) // 2 * 2, h)
vf += ',scale=160:100:flags=area,format=gray'
b = subprocess.run(['ffmpeg', '-v', 'error', '-i', v, '-vf', vf, '-f', 'rawvideo', '-pix_fmt', 'gray', '-'], capture_output=True).stdout
F = np.frombuffer(b, np.uint8).reshape(-1, 100, 160).astype(np.float32)
m = F.reshape(len(F), -1).mean(1)
d = np.concatenate([[0], np.abs(np.diff(F, axis=0)).reshape(len(F) - 1, -1).mean(1)])
np.savez(out, m=m, d=d)
print(out, len(F), 'Mittel %.1f' % m.mean())
