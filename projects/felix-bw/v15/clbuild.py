"""clbuild.py M.npz OUT.npz [--sigma 4] [--gain 1.3] [--prev CL.npz] [--px 6] [--lin 0.04] [--sim]
Geschlossene Schleife: aus der Messung des fertigen Videos (motion.py, ECC 256x160, rechte 20 % weg) je ruhigem Abschnitt
(zwischen Schnitten und Übergängen) die Bahn T glätten (S) und D = S T^-1 je Bild (Messraster) speichern.
--prev: Korrektur des letzten Laufs; neue Korrektur wird davor gesetzt (D = R . D_prev)."""
import argparse, numpy as np
from scipy.ndimage import gaussian_filter1d
ap = argparse.ArgumentParser(); ap.add_argument('m'); ap.add_argument('out')
ap.add_argument('--sigma', type=float, default=4.0); ap.add_argument('--gain', type=float, default=1.3)
ap.add_argument('--prev'); ap.add_argument('--px', type=float, default=6.0); ap.add_argument('--lin', type=float, default=0.04)
ap.add_argument('--taper', type=int, default=3); ap.add_argument('--intr', action='store_true'); ap.add_argument('--gx', type=float, default=1.0); ap.add_argument('--gy', type=float, default=1.0); ap.add_argument('--gl', type=float, default=1.0); ap.add_argument('--wtr', type=float, default=1.0); ap.add_argument('--lintr', type=float, default=0.02); ap.add_argument('--sim', action='store_true'); ap.add_argument('--cc', type=float, default=0.6); ap.add_argument('--norot', action='store_true'); ap.add_argument('--exact', action='store_true'); ap.add_argument('--rotlim', type=float, default=0.0); ap.add_argument('--zlim', type=float, default=0.0)
a = ap.parse_args()
N = 613
TR = [(0.53,11),(1.20,5),(2.42,9),(3.01,19),(3.87,5),(4.33,14),(5.16,6),(5.71,7),(6.38,5),(7.60,9),(8.19,19),(8.92,13),(9.51,14),(9.91,15)]
STARTS = [0, 0.6, 1.167, 1.9, 2.533, 3.067, 3.933, 4.4]
LOOP = 311 / 60
cuts = sorted(set([int(round(s * 60)) for s in STARTS] + [int(round((s + LOOP) * 60)) for s in STARTS]))
d = np.load(a.m); raw = d['raw'].reshape(-1, 2, 3); cc = d['m'][:, 4]
n = min(N, len(raw))
# Bild-Maske: True = ruhig (nicht im Übergang); Übergang wie kpi15 (Index der 2. Differenz j -> Bilder j..j+2)
calm = np.ones(N, bool)
for s, k in ([] if a.intr else TR):
    a0 = int(round(s * 60)); calm[(a0 if a.exact else max(0, a0 - 1)):a0 + k + (0 if a.exact else 2)] = False
for c in cuts:
    calm[c] = False                       # Schnittbild: neuer Abschnitt
trm = np.zeros(N, bool)
for s_, k_ in TR:
    a0 = int(round(s_ * 60)); trm[max(0, a0 - 1):a0 + k_ + 2] = True
wfr = gaussian_filter1d(np.where(trm, a.wtr, 1.0), 1.5)
segs = []
i = 0
while i < N:
    if not calm[i]:
        i += 1; continue
    j = i
    while j + 1 < N and calm[j + 1] and (j + 1) not in cuts:
        j += 1
    segs.append((i, j)); i = j + 1
def a3(M):
    return np.vstack([M, [0, 0, 1]])
c0 = np.array([128.0, 80.0, 1.0])
D = np.tile(np.eye(3), (N, 1, 1))
for i0, i1 in segs:
    L = i1 - i0 + 1
    if L < 6:
        continue
    T = [np.eye(3)]
    for f in range(i0 + 1, i1 + 1):
        M = raw[f] if f < n else np.full((2, 3), np.nan)
        A = a3(M) if (np.all(np.isfinite(M)) and cc[f] > a.cc) else np.eye(3)
        T.append(A @ T[-1])
    T = np.array(T)
    p = np.array([(Ti @ c0)[:2] for Ti in T]); Lm = T[:, :2, :2].reshape(-1, 4)
    pad = int(4 * a.sigma) + 1
    def odd_pad(x):                      # Punktspiegelung an den Enden: lineare Bahn bleibt erhalten
        lo = 2 * x[0] - x[1:pad + 1][::-1]; hi = 2 * x[-1] - x[-pad - 1:-1][::-1]
        return np.concatenate([lo, x, hi])
    if L > pad + 1:
        ps = gaussian_filter1d(odd_pad(p), a.sigma, axis=0)[pad:-pad]
        Ls = gaussian_filter1d(odd_pad(Lm), a.sigma, axis=0)[pad:-pad]
    else:
        ps = gaussian_filter1d(p, a.sigma, axis=0, mode='nearest'); Ls = gaussian_filter1d(Lm, a.sigma, axis=0, mode='nearest')
    for k in range(L):
        Cl = Ls[k].reshape(2, 2) @ np.linalg.inv(Lm[k].reshape(2, 2))
        f_ = i0 + k
        lim, pxl = (a.lintr, a.px * 0.67) if trm[f_] else (a.lin, a.px)
        dp = ps[k] - p[k]
        w = min(1.0, (k + 1) / (a.taper + 1), (L - k) / (a.taper + 1)) * wfr[i0 + k]     # an den Abschnittsenden weich auf 0
        g_ = w * a.gain
        Cl = np.eye(2) + np.clip(g_ * a.gl * (Cl - np.eye(2)), -lim, lim)       # Grenzen nach dem Gewinn
        if a.rotlim > 0 or a.zlim > 0:   # Drehung / Zoom der Korrektur begrenzen (Polarzerlegung Cl = R S)
            U_, S_, Vt_ = np.linalg.svd(Cl); R_ = U_ @ Vt_; Sm = Vt_.T @ np.diag(S_) @ Vt_
            th = np.arctan2(R_[1, 0], R_[0, 0])
            if a.rotlim > 0:
                th = np.clip(th, -np.radians(a.rotlim), np.radians(a.rotlim))
            sc = np.sqrt(abs(np.linalg.det(Sm)))
            if a.zlim > 0:
                Sm = Sm / sc * np.clip(sc, 1 - a.zlim, 1 + a.zlim)
            Cl = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) @ Sm
        if a.norot:                      # nur gleichmäßiger Zoom, keine Drehung/Scherung
            Cl = np.eye(2) * np.sqrt(abs(np.linalg.det(Cl)))
        dp = g_ * np.array([a.gx, a.gy]) * dp; nd = np.linalg.norm(dp)
        if nd > pxl:
            dp *= pxl / nd
        C = np.eye(3); C[:2, :2] = Cl; C[:2, 2] = p[k] + dp - Cl @ p[k]
        D[i0 + k] = C
if a.prev:
    Dp = np.load(a.prev)['D']
    D = np.array([D[i] @ Dp[i] for i in range(N)])
np.savez(a.out, D=D, segs=np.array(segs))
mag = np.array([np.linalg.norm((Di - np.eye(3))[:2, 2]) for Di in D])
print('Abschnitte %d, Verschiebung Median %.2f / Max %.2f px (256er)' % (len(segs), np.median(mag[calm]), mag.max()))
if a.sim:                                   # bei Gewinn 1: was die Messung hätte, wenn nur Felix im Bild wäre
    Dr = np.load(a.out)['D'] if not a.prev else D
    M2 = raw.copy()
    for f in range(1, n):
        if np.all(np.isfinite(raw[f])):
            M2[f] = (Dr[f] @ a3(raw[f]) @ np.linalg.inv(Dr[f - 1]))[:2]
    np.savez(a.out.replace('.npz', '_sim.npz'), raw=M2.reshape(-1, 6), m=d['m'])
