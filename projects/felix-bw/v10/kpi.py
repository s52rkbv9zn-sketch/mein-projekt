"""Kennzahlen wie der Nutzer: 160x100 Graustufen. kpi.py VIDEO [--crop-right 0.2] [--rows y0:y1] [--save f.npy]"""
import sys, subprocess, numpy as np, cv2, argparse
ap = argparse.ArgumentParser(); ap.add_argument('video'); ap.add_argument('--crop-right', type=float, default=0)
ap.add_argument('--rows'); ap.add_argument('--save'); ap.add_argument('--t0', type=float, default=0); ap.add_argument('--t1', type=float, default=99)
a = ap.parse_args()
pr = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v', '-show_entries', 'stream=width,height', '-of', 'csv=p=0', a.video],
                    capture_output=True, text=True).stdout.strip().split(',')
w, h = int(pr[0]), int(pr[1])
vf = 'fps=60'
if a.rows:
    y0, y1 = map(int, a.rows.split(':')); vf += ',crop=%d:%d:0:%d' % (w, y1 - y0, y0); h = y1 - y0
if a.crop_right:
    cw = int(w * (1 - a.crop_right)) // 2 * 2; vf += ',crop=%d:%d:0:0' % (cw, h); w = cw
p = subprocess.Popen(['ffmpeg', '-v', 'error', '-ss', str(a.t0), '-to', str(a.t1), '-i', a.video, '-vf', vf + ',format=gray', '-f', 'rawvideo', '-'], stdout=subprocess.PIPE)
L, prev, rows = [], None, []
while True:
    b = p.stdout.read(w * h)
    if len(b) < w * h: break
    g = np.frombuffer(b, np.uint8).reshape(h, w)
    s = cv2.resize(g, (160, 100), interpolation=cv2.INTER_AREA).astype(np.float32)
    g9 = cv2.resize(g, (940, int(round(h * 940 / w))), interpolation=cv2.INTER_AREA)
    lap = cv2.Laplacian(g9, cv2.CV_64F).var()
    d = np.abs(s - prev).mean() if prev is not None else np.nan
    rows.append((s.mean(), (s < 12).mean(), (s > 50).mean(), (s > 100).mean(), lap, d))
    prev = s
R = np.array(rows)
m, lo, b50, b100, lap, d = R.T
dd = d[1:]
print('Bilder %d | Mittel %.1f | >80: %d | Max %.0f | Sprung>25: %d | sanft 4-12: %d | <12: %.0f%% | >50: %.0f%% | >100: %.0f%% | Lap %.0f | dMittel %.1f'
      % (len(R), m.mean(), (m > 80).sum(), m.max(), (dd > 25).sum(), ((dd >= 4) & (dd <= 12)).sum(), lo.mean() * 100,
         b50.mean() * 100, b100.mean() * 100, lap.mean(), np.nanmean(dd)))
if a.save: np.save(a.save, R)
