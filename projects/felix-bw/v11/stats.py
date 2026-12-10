"""Je Bild: Mittel, Diff (160x100), Laplace (940 px), Anteile <12, 40-120, >200, >240 (940 px). stats.py VIDEO OUT.npy [--crop-right 0.2]"""
import sys, subprocess, numpy as np, cv2, argparse
ap = argparse.ArgumentParser(); ap.add_argument('video'); ap.add_argument('out'); ap.add_argument('--crop-right', type=float, default=0)
a = ap.parse_args()
pr = subprocess.run(['ffprobe','-v','error','-select_streams','v','-show_entries','stream=width,height','-of','csv=p=0',a.video],capture_output=True,text=True).stdout.strip().split(',')
w, h = int(pr[0]), int(pr[1]); vf = 'fps=60'
if a.crop_right:
    cw = int(w * (1 - a.crop_right)) // 2 * 2; vf += ',crop=%d:%d:0:0' % (cw, h); w = cw
p = subprocess.Popen(['ffmpeg','-v','error','-i',a.video,'-vf',vf+',format=gray','-f','rawvideo','-'],stdout=subprocess.PIPE)
rows, prev = [], None
h9 = int(round(h * 940 / w))
while True:
    b = p.stdout.read(w * h)
    if len(b) < w * h: break
    g = np.frombuffer(b, np.uint8).reshape(h, w)
    s = cv2.resize(g, (160, 100), interpolation=cv2.INTER_AREA).astype(np.float32)
    g9 = cv2.resize(g, (940, h9), interpolation=cv2.INTER_AREA)
    lap = cv2.Laplacian(g9, cv2.CV_64F).var()
    d = np.abs(s - prev).mean() if prev is not None else 0.0
    rows.append((s.mean(), d, lap, (g9 < 12).mean(), ((g9 >= 40) & (g9 <= 120)).mean(), (g9 > 200).mean(), (g9 > 240).mean(),
                 (s < 12).mean(), ((s >= 40) & (s <= 120)).mean()))
    prev = s
np.save(a.out, np.array(rows))
