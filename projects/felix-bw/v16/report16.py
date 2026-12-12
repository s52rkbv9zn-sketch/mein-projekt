"""report16.py EDIT.npz REF.npz : Kennzahlen wie der Nutzer (Korrelation, Fenster, Bewegung je Sekunde, Standphasen)"""
import sys
import numpy as np

WINS = [0.53, 0.66, 1.20, 2.42, 3.01, 3.87, 4.33, 5.16, 5.71, 6.38, 7.60, 8.19, 8.92, 9.51, 9.91]
TGT = [5.7, 5.4, 7.2, 9.9, 7.7, 6.5, 5.2, 7.2, 9.5, 8.2]


def report(m, d, ref, quiet=False):
    rm, rd = ref['m'], ref['d']
    N = min(len(m), len(rm))
    c = np.corrcoef(m[:N], rm[:N])[0, 1]
    out = ['Korrelation Helligkeit %.3f   Mittel %.1f (Vorlage %.1f)' % (c, m.mean(), rm[:N].mean())]
    out.append('Fenster   Vorlage min@+k   Edit min@+k   max|Abw| mittl|Abw|')
    for t in WINS:
        n0 = int(t * 60)
        L = min(20, N - n0)
        a, b = rm[n0:n0 + L], m[n0:n0 + L]
        out.append('%5.2f  %6.1f@+%-2d   %6.1f@+%-2d   %5.1f %5.1f' % (t, a.min(), a.argmin(), b.min(), b.argmin(),
                                                                 np.abs(a - b).max(), np.abs(a - b).mean()))
    sec = [d[max(1, s * 60):(s + 1) * 60].mean() for s in range(10)]
    out.append('Bewegung je s: ' + ' '.join('%.1f' % x for x in sec))
    out.append('Ziel:          ' + ' '.join('%.1f' % x for x in TGT))
    out.append('Intro 0-0,5 s Bewegung %.2f Helligkeit %.1f' % (d[1:30].mean(), m[0:30].mean()))
    # Standphasen: d<1,5 über >=6 Bilder
    low = d < 1.5
    low[0] = False
    runs, i = [], 1
    while i < len(low):
        if low[i]:
            j = i
            while j < len(low) and low[j]:
                j += 1
            if j - i >= 6:
                runs.append((i, j - i))
            i = j
        else:
            i += 1
    out.append('Standphasen (d<1,5, >=6 Bilder): ' + (', '.join('%.2f s (%d)' % (a / 60, l) for a, l in runs) or 'keine'))
    # gleitend 6 Bilder
    mv = np.convolve(d[1:], np.ones(6) / 6, mode='valid')
    k = int(np.argmin(mv))
    out.append('kleinstes 6er-Mittel %.2f bei %.2f s' % (mv[k], (k + 1) / 60))
    txt = '\n'.join(out)
    if not quiet:
        print(txt)
    return txt


if __name__ == '__main__':
    e = np.load(sys.argv[1])
    report(e['m'], e['d'], np.load(sys.argv[2]))
