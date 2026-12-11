"""tcmp.py A.npy B.npy : Übergänge/Flashes/Helligkeit zweier Läufe vergleichen (stats.py: Spalte 0 Mittel, 1 Bildänderung)"""
import sys, numpy as np
TR = [(0.53,11),(1.20,5),(2.42,9),(3.01,19),(3.87,5),(4.33,14),(5.16,6),(5.71,7),(6.38,5),(7.60,9),(8.19,19),(8.92,13),(9.51,14),(9.91,15)]
A, B = np.load(sys.argv[1]), np.load(sys.argv[2]); n = min(len(A), len(B), 613); A, B = A[:n], B[:n]
print('Übergang   Helligkeit A/B    Änderung A/B    max Änderung A/B')
for t, L in TR:
    i = int(round(t * 60)); s = slice(i, i + L)
    print('%5.2f s   %5.1f / %5.1f     %5.1f / %5.1f     %5.1f / %5.1f' % (t, A[s, 0].mean(), B[s, 0].mean(), A[s, 1].mean(), B[s, 1].mean(), A[s, 1].max(), B[s, 1].max()))
print('gesamt Helligkeit %.1f / %.1f, Korrelation Helligkeitskurve %.3f, mittl. Abweichung %.2f' % (A[:, 0].mean(), B[:, 0].mean(), np.corrcoef(A[:, 0], B[:, 0])[0, 1], np.abs(A[:, 0] - B[:, 0]).mean()))
