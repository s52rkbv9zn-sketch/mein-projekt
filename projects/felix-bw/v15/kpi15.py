"""kpi15.py M.npz ... : Median Beschleunigung je Bild (ECC affin 256x160), Verschiebung auf 320 px umgerechnet (x1.25)"""
import sys, numpy as np
TR = [(0.53,11),(1.20,5),(2.42,9),(3.01,19),(3.87,5),(4.33,14),(5.16,6),(5.71,7),(6.38,5),(7.60,9),(8.19,19),(8.92,13),(9.51,14),(9.91,15)]
for f in sys.argv[1:]:
    d = np.load(f); M = d['raw'].reshape(-1, 2, 3)[:612]
    t = M[:, :, 2] * 1.25; z = ((M[:, 0, 0] + M[:, 1, 1]) / 2 - 1) * 100; r = np.degrees(np.arctan2(M[:, 1, 0], M[:, 0, 0]))
    v = np.linalg.norm(np.diff(t, 2, axis=0), axis=1); az = np.abs(np.diff(z, 2)); ar = np.abs(np.diff(r, 2))
    n = len(v); tr = np.zeros(n, bool)
    for s, k in TR:
        a = int(round(s * 60)); tr[max(0, a - 2):a + k] = True
    # Mittenbewegung (nicht Ecke)
    m = d['m'][:612]; mv = np.linalg.norm(np.diff(m[:, :2] * 1.25, 2, axis=0), axis=1)
    print('%-22s alle: v %.2f z %.3f r %.3f | ruhig: v %.2f z %.3f r %.3f | Mitte v %.2f' % (f[-22:], np.nanmedian(v), np.nanmedian(az), np.nanmedian(ar),
          np.nanmedian(v[~tr]), np.nanmedian(az[~tr]), np.nanmedian(ar[~tr]), np.nanmedian(mv)))
