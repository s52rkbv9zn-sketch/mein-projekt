"""report12.py NAME... : Kennzahlen v12 (s_NAME.npy + l_NAME.npy)"""
import sys, numpy as np
TR=[(0.53,11),(1.20,5),(2.42,9),(3.01,19),(3.87,5),(4.33,14),(5.16,6),(5.71,7),(6.38,5),(7.60,9),(8.19,19),(8.92,13),(9.51,14),(9.91,15)]
for nm in sys.argv[1:]:
    S = np.load('s_%s.npy' % nm); L = np.load('l_%s.npy' % nm); n = min(len(S), len(L), 613); S, L = S[:n], L[:n]
    m, d = S[:, 0], S[:, 1]
    tr = np.zeros(n, bool)
    for t, Ln in TR: i = int(round(t*60)); tr[i:i+Ln] = True
    c = (~tr) & (d < 4); mv = (~tr) & (d >= 4)
    fl = m > 70; ph = []; i = 0
    while i < n:
        if fl[i]:
            j = i
            while j < n and fl[j]: j += 1
            ph.append('%.2f(%d)' % (i/60, j-i)); i = j
        else: i += 1
    win = ' '.join('%.2f:%.1f' % (w, d[int(w*60):int(w*60)+15].mean()) for w in (2.0, 2.75, 3.25, 4.0, 4.75, 5.5))
    print('%-5s raw %3.0f/%3.0f/%3.0f med3 %3.0f/%3.0f/%3.0f 470 %3.0f/%3.0f/%3.0f | M %4.1f mid %4.1f%% >200Ü %4.1f%% >240 %4.2f%% <3 %d d>12 %d | Flash %s | Fenster %s' % (
        nm, L[c,0].mean(), L[mv,0].mean(), L[tr,0].mean(), L[c,4].mean(), L[mv,4].mean(), L[tr,4].mean(), L[c,2].mean(), L[mv,2].mean(), L[tr,2].mean(),
        m.mean(), S[:,4].mean()*100, S[tr,5].mean()*100, S[:,6].mean()*100, (m < 3).sum(), (d[1:] > 12).sum(), ' '.join(ph), win))
