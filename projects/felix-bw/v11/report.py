"""Kennzahlen nach dem Wunsch des Nutzers. report.py STATS.npy [REF.npy]"""
import sys, numpy as np
TR = [(0.53, 11), (1.20, 5), (2.42, 9), (3.01, 19), (3.87, 5), (4.33, 14), (5.16, 6), (5.71, 7), (6.38, 5), (7.60, 9),
      (8.19, 19), (8.92, 13), (9.51, 14), (9.91, 15)]
def rep(R, name, calm_thr=4.0):
    n = len(R); m, d, lap, lo, mid, b200, b240, lo_s, mid_s = R.T
    tr = np.zeros(n, bool)
    for t, L in TR:
        i = int(round(t * 60)); tr[i:i + L] = True
    calm = (~tr) & (d < calm_thr); mov = (~tr) & (d >= calm_thr)
    dark = m < 3
    runs, c = [], 0
    for x in dark:
        c = c + 1 if x else 0; runs.append(c)
    fl = m > 70; ph = []
    for i in range(n):
        if fl[i] and (i == 0 or not fl[i - 1]): ph.append(i / 60)
    print('%-8s n%3d | Lap ruhig %4.0f bewegt %4.0f Übergang %4.0f | Mittel %4.1f | <12 %4.1f%% | Mittelgrau %4.1f%% (160: %4.1f%%) | >200 Übergang %4.1f%% | >240 %4.2f%% | <3: %d (Folge %d) | d>12: %d | Flash ab %s'
          % (name, n, lap[calm].mean(), lap[mov].mean(), lap[tr].mean(), m.mean(), lo.mean() * 100, mid.mean() * 100, mid_s.mean() * 100,
             b200[tr].mean() * 100, b240.mean() * 100, dark.sum(), max(runs), (d[1:] > 12).sum(), ['%.2f' % x for x in ph]))
for f in sys.argv[1:]:
    rep(np.load(f), f.split('/')[-1][:8])
