"""regan.py M.npz ...: Anteil über Zielwert je Bereich (Übergang/ruhig), nötiges Quantil"""
import sys, numpy as np
TR = [(0.53,11),(1.20,5),(2.42,9),(3.01,19),(3.87,5),(4.33,14),(5.16,6),(5.71,7),(6.38,5),(7.60,9),(8.19,19),(8.92,13),(9.51,14),(9.91,15)]
TG = (0.6, 0.15, 0.08)
for f in sys.argv[1:]:
    d = np.load(f); M = d['raw'].reshape(-1, 2, 3)[:612]
    t = M[:, :, 2] * 1.25; z = ((M[:, 0, 0] + M[:, 1, 1]) / 2 - 1) * 100; r = np.degrees(np.arctan2(M[:, 1, 0], M[:, 0, 0]))
    A = [np.linalg.norm(np.diff(t, 2, axis=0), axis=1), np.abs(np.diff(z, 2)), np.abs(np.diff(r, 2))]
    n = len(A[0]); tr = np.zeros(n, bool)
    for s, k in TR:
        a = int(round(s * 60)); tr[max(0, a - 2):a + k] = True
    out = []
    for nm, x, tg in zip('vzr', A, TG):
        out.append('%s: TR>%.2f %.0f%% ruhig> %.0f%% gesamt> %.0f%%' % (nm, tg, 100*np.mean(x[tr] > tg), 100*np.mean(x[~tr] > tg), 100*np.mean(x > tg)))
    print(f[-16:], 'TR-Anteil %.0f%%' % (100*tr.mean()), ' | '.join(out))
