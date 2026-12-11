import sys; sys.path.insert(0, '/home/user/mein-projekt/projects/felix-bw')
import render_v15 as R, numpy as np, cv2
from render_v15 import sstep, _XX as X, _YY as Y, HW, HH
def stage(t, hw=0.060, hh=0.62, c1=1.05, c2=0.16, c3=0.035, amb=0.0, ar=0.75, haze=0.06, ap=3.0, ah=0.22):
    sm = R.smoke_at(t, 'A'); cx = R.INTRO_X * HW
    d = np.sqrt(((X - cx) / (hw * HW)) ** 2 + ((Y - 0.50 * HH) / (hh * HH)) ** 2)
    col = c1 * np.exp(-d ** 2.4) + c2 * np.exp(-(d / 1.7) ** 2) + c3 * np.exp(-(d / 4.0) ** 2) + amb
    streak = cv2.GaussianBlur(sm, (0, 0), sigmaX=1.0, sigmaY=12.0); col = col * (0.78 + 0.35 * streak)
    arches = np.zeros_like(X)
    for xa, amp, wa in ((0.15, 0.50, 0.060), (0.29, 0.70, 0.070), (0.47, 0.45, 0.060), (0.63, 0.65, 0.075), (0.78, 0.45, 0.060)):
        da = np.sqrt(((X - xa * HW) / (wa * HW)) ** 2 + ((Y - 0.98 * HH) / (ah * HH)) ** 2)
        arches += amp * np.exp(-da ** ap)
    hz = haze * sstep(0.60, 1.0, Y / HH)
    return col + (ar * arches + hz) * (0.55 + 0.45 * sm)
def rep(b, nm):
    b = np.clip((b - 0.04) / 0.96, 0, None)
    sp = cv2.resize(R.intro_sparks(0.1), (HW, HH), interpolation=cv2.INTER_AREA)
    b = b + sp
    k = (44 / 255) / b.mean(); a = np.clip(b * min(1.6, max(0.6, k)), 0, 1) * 255
    e = [0, 12, 40, 120, 200, 256]
    h = [((a >= lo) & (a < hi)).mean() * 100 for lo, hi in zip(e[:-1], e[1:])]
    row = a.mean(1)
    print('%-28s k %.2f mean %.1f  %s | rows %s' % (nm, k, a.mean(), ' '.join('%.1f' % x for x in h), ' '.join('%.0f' % row[i] for i in range(0, HH, HH // 8))))
rep(R.stage_back(0.1), 'alt')
rep(stage(0.1), 'neu')
rep(stage(0.1, hw=0.075, c2=0.22), 'neu breit')
rep(stage(0.1, ar=1.0, ah=0.30), 'neu boegen')
rep(stage(0.1, hw=0.07, ar=1.0, ah=0.30, c2=0.12, c3=0.02, haze=0.03), 'neu2')
def stage2(t, hw=0.060, cy=0.60, hh=0.50, c1=1.10, c2=0.14, c3=0.03, ar=0.9, ah=0.26, ap=3.0, haze=0.04):
    sm = R.smoke_at(t, 'A'); cx = R.INTRO_X * HW
    d = np.sqrt(((X - cx) / (hw * HW)) ** 2 + ((Y - cy * HH) / (hh * HH)) ** 2)
    col = c1 * np.exp(-d ** 2.4) + c2 * np.exp(-(d / 1.7) ** 2) + c3 * np.exp(-(d / 4.0) ** 2)
    streak = cv2.GaussianBlur(sm, (0, 0), sigmaX=1.0, sigmaY=12.0); col = col * (0.78 + 0.35 * streak)
    arches = np.zeros_like(X)
    for xa, amp, wa in ((0.15, 0.50, 0.060), (0.29, 0.70, 0.070), (0.47, 0.45, 0.060), (0.63, 0.65, 0.075), (0.78, 0.45, 0.060)):
        da = np.sqrt(((X - xa * HW) / (wa * HW)) ** 2 + ((Y - 0.98 * HH) / (ah * HH)) ** 2)
        arches += amp * np.exp(-da ** ap)
    hz = haze * sstep(0.60, 1.0, Y / HH)
    return col + (ar * arches + hz) * (0.55 + 0.45 * sm)
print('ref ziel: 46.4 29.1 12.5 9.3 2.8 | rows 7 7 14 27 32 31 52 90')
for kw in [dict(), dict(hw=0.07), dict(hw=0.07, c2=0.20, c3=0.05), dict(hw=0.07, c2=0.20, c3=0.05, ar=1.2, ah=0.32)]:
    rep(stage2(0.1, **kw), str(kw)[:28])
b = stage2(0.1, hw=0.07, c2=0.20, c3=0.05, ar=1.2, ah=0.32)
b = np.clip((b-0.04)/0.96,0,None) + cv2.resize(R.intro_sparks(0.1), (HW, HH), interpolation=cv2.INTER_AREA)
k = (44/255)/b.mean(); cv2.imwrite('look/stage2.png', np.clip(b*k*255,0,255).astype(np.uint8)[::2, ::2])
