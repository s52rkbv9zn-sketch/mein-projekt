"""Kennzahlen für ein Teilstück: piece.py STATS_PIECE T0 REF.npy [V10.npy]"""
import sys, numpy as np
TR = [(0.53, 11), (1.20, 5), (2.42, 9), (3.01, 19), (3.87, 5), (4.33, 14), (5.16, 6), (5.71, 7), (6.38, 5), (7.60, 9),
      (8.19, 19), (8.92, 13), (9.51, 14), (9.91, 15)]
P = np.load(sys.argv[1]); n0 = int(round(float(sys.argv[2]) * 60)); n1 = n0 + len(P)
def rep(R, name, off):
    R = R[off:off + (n1 - n0)]
    n = len(R); m, d, lap, lo, mid, b200, b240, lo_s, mid_s = R.T
    tr = np.zeros(n, bool)
    for t, L in TR:
        i = int(round(t * 60)) - n0
        tr[max(0, i):max(0, i + L)] = True
    calm = (~tr) & (d < 4); mov = (~tr) & (d >= 4)
    dark = m < 3; runs, c = [], 0
    for x in dark:
        c = c + 1 if x else 0; runs.append(c)
    fl = m > 70; ph = [(n0 + i) / 60 for i in range(n) if fl[i] and (i == 0 or not fl[i - 1])]
    f = lambda a, k: a[k].mean() if k.any() else float('nan')
    print('%-6s | Lap ruhig %4.0f (%d) bewegt %4.0f (%d) Übergang %4.0f | Mittel %4.1f | <12 %4.1f%% | Mittelgrau %4.1f%% | >200 Ü %4.1f%% | >240 %4.2f%% | <3: %d (%d) | d>12: %d | Flash %s'
          % (name, f(lap, calm), calm.sum(), f(lap, mov), mov.sum(), f(lap, tr), m.mean(), lo.mean() * 100, mid.mean() * 100,
             f(b200, tr) * 100, b240.mean() * 100, dark.sum(), max(runs), (d[1:] > 12).sum(), ['%.2f' % x for x in ph]))
rep(P, 'v11', 0)
for f in sys.argv[3:]:
    rep(np.load(f), f.split('/')[-1][2:6], n0)
