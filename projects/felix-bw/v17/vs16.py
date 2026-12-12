"""vs16.py c_v17.npz s_v17.npy c_v16.npz s_v16.npy REF.npz : v17 gegen v16 (Helligkeit je Bild, Bewegung je s, >240 je s, Blitze)"""
import sys
import numpy as np
c7, s7, c6, s6, r = np.load(sys.argv[1]), np.load(sys.argv[2]), np.load(sys.argv[3]), np.load(sys.argv[4]), np.load(sys.argv[5])
N = min(len(c7['m']), len(c6['m']), len(r['m']))
m7, m6, rm = c7['m'][:N], c6['m'][:N], r['m'][:N]
d7, d6 = c7['d'][:N], c6['d'][:N]
print('Korrelation zur Vorlage: v17 %.3f  v16 %.3f   v17~v16 %.3f' % (np.corrcoef(m7, rm)[0, 1], np.corrcoef(m6, rm)[0, 1], np.corrcoef(m7, m6)[0, 1]))
print('Mittel: v17 %.1f  v16 %.1f   |v17-v16| je Bild: Mittel %.2f  max %.1f bei %.2f s' % (m7.mean(), m6.mean(), np.abs(m7 - m6).mean(),
      np.abs(m7 - m6).max(), np.abs(m7 - m6).argmax() / 60))
print('Bewegung je s  v17: ' + ' '.join('%.1f' % d7[k * 60 + 1:(k + 1) * 60].mean() for k in range(10)))
print('               v16: ' + ' '.join('%.1f' % d6[k * 60 + 1:(k + 1) * 60].mean() for k in range(10)))
print('>240 %% je s    v17: ' + ' '.join('%.2f' % (100 * s7[k * 60:(k + 1) * 60, 6].mean()) for k in range(10)) + '   gesamt %.2f' % (100 * s7[:, 6].mean()))
print('               v16: ' + ' '.join('%.2f' % (100 * s6[k * 60:(k + 1) * 60, 6].mean()) for k in range(10)) + '   gesamt %.2f' % (100 * s6[:, 6].mean()))
for a, b in ((530, 560), (590, 613)):
    print('Blitz %d-%d: v17 %.1f @%d (%.2f s)  v16 %.1f @%d (%.2f s)' % (a, b, m7[a:b].max(), m7[a:b].argmax() + a, (m7[a:b].argmax() + a) / 60,
          m6[a:b].max(), m6[a:b].argmax() + a, (m6[a:b].argmax() + a) / 60))
run = 0
worst = 99
for i in range(1, N - 5):
    worst = min(worst, d7[i:i + 6].mean())
print('kleinstes 6er-Mittel der Bildänderung v17: %.2f' % worst)
