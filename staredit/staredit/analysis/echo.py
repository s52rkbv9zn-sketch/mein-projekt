"""Echo / Doppelbild: über dem Bild liegt eine zweite, vergrößerte und leicht verschobene Kopie (Geisterbild), die
sich oft Bild für Bild auf das Bild zusammenzieht (Zoom-Echo).

Modell: Vorlagenbild F ~ (1 - a) * X + a * Z(X). X = sauberes Bild derselben Szene, per ECC auf F ausgerichtet;
Z = Vergrößerung um z um die Bildmitte plus Versatz (dx, dy) in Bildbreiten; a = Deckkraft der Kopie.
Wiedergabe: effects/reference.py ref_echo."""
import itertools

import numpy as np
import cv2

S = 128


def small_gray(rgb, side=S):
    g = rgb if rgb.ndim == 2 else cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY)
    g = g.astype(np.float32)
    if g.max() > 1.5:
        g = g / 255.0
    H, W = g.shape
    return cv2.resize(g, (side, max(8, int(round(side * H / float(W))))), interpolation=cv2.INTER_AREA)


def ncc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))


def _aligned(F, A):
    """A auf F ausrichten (affin, mehrere Startzooms). Liefert alle Kandidaten (ohne Verschiebung zuerst): ist die
    Kopie kräftiger als das Bild selbst, rastet die Ausrichtung sonst auf der Kopie ein."""
    H, W = F.shape
    out = [A]
    a = cv2.GaussianBlur(A, (0, 0), 1.2)
    f = cv2.GaussianBlur(F, (0, 0), 1.2)
    seen = []
    for s in (0.85, 1.0, 1.15, 1.3):
        W0 = np.array([[s, 0, (1 - s) * W / 2], [0, s, (1 - s) * H / 2]], np.float32)
        try:
            cc, Wf = cv2.findTransformECC(a, f, W0.copy(), cv2.MOTION_AFFINE,
                                          (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5), None, 1)
        except cv2.error:
            continue
        if any(np.abs(Wf[:, :2] - w[:, :2]).max() < 0.01 and np.abs(Wf[:, 2] - w[:, 2]).max() < 0.5 for w in seen):
            continue                                                    # gleiche Lösung von anderem Start
        seen.append(Wf)
        out.append(cv2.warpAffine(A, Wf, (W, H), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE))
    return out


def ghost(X, z, dx, dy):
    """Kopie von X, um z um die Bildmitte vergrößert und um (dx, dy) Bildbreiten verschoben"""
    H, W = X.shape[:2]
    M = np.array([[z, 0, (1 - z) * W / 2 + dx * W], [0, z, (1 - z) * H / 2 + dy * W]], np.float32)
    return cv2.warpAffine(X, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def fit_echo(F, A):
    """F: Vorlagenbild, A: sauberes Bild derselben Szene (Grau 0..1, gleiche Größe). Gibt (Gewinn, ncc_ohne,
    [z, dx, dy, a]) zurück; Gewinn = wie viel besser das Echo-Modell F erklärt"""
    from scipy.optimize import minimize
    cands = _aligned(F, A)
    if len(cands) > 1:
        # Ausrichtung wählen, mit der das Echo-Modell F am besten erklärt (grobes Raster)
        def coarse(X):
            b = ncc(F, X)
            for z, dx, dy in itertools.product(np.arange(1.1, 2.06, 0.15), (-0.08, 0.0, 0.08), (-0.08, 0.0, 0.08)):
                G = ghost(X, z, dx, dy)
                for a in (0.3, 0.6, 0.85):
                    b = max(b, ncc(F, (1 - a) * X + a * G))
            return b
        X = max(cands, key=coarse)
    else:
        X = cands[0]
    base = max(ncc(F, c) for c in cands)
    best = (ncc(F, X), 1.0, 0.0, 0.0, 0.0)
    for z, dx, dy in itertools.product(np.arange(1.05, 2.06, 0.08), np.arange(-0.12, 0.121, 0.04), np.arange(-0.12, 0.121, 0.04)):
        G = ghost(X, z, dx, dy)
        for a in (0.2, 0.4, 0.6, 0.8):
            c = ncc(F, (1 - a) * X + a * G)
            if c > best[0]:
                best = (c, z, dx, dy, a)
    if best[4] <= 0:
        return 0.0, base, [1.0, 0.0, 0.0, 0.0]

    def cost(q):
        z, dx, dy, a = q
        if not (1.0 <= z <= 2.6 and 0.0 <= a <= 0.95 and abs(dx) <= 0.3 and abs(dy) <= 0.3):
            return 1.0
        return -ncc(F, (1 - a) * X + a * ghost(X, z, dx, dy))
    r = minimize(cost, np.array(best[1:5]), method='Powell', options={'xtol': 1e-3, 'ftol': 1e-4, 'maxfev': 400})
    q = r.x if -r.fun >= best[0] else np.array(best[1:5])
    c = max(-float(r.fun), best[0])
    return c - base, base, [round(float(q[0]), 4), round(float(q[1]), 4), round(float(q[2]), 4), round(float(q[3]), 3)]


def find_echoes(get, candidates, bounds, clean, max_ext=10, min_seeds=3):
    """get(i) -> Grau-Bild; candidates: Bilder, deren Kamera-Messung fehlschlug (scharf, ohne andere Effekte);
    clean(i): Bild ist sauber (Anker möglich). Gibt {Bild: [z, dx, dy, a]} zurück.
    Ein Echo braucht mehrere solche Bilder hintereinander (ein einzelnes ist eher ein schneller Kamerastoß)."""
    out = {}
    cand = sorted(candidates)
    runs = []
    for i in cand:
        if runs and i - runs[-1][-1] <= 2 and np.searchsorted(bounds, i, 'right') == np.searchsorted(bounds, runs[-1][-1], 'right'):
            runs[-1].append(i)
        else:
            runs.append([i])
    for run in runs:
        if len(run) < min_seeds:
            continue
        r0, r1 = run[0], run[-1]
        s = int(np.searchsorted(bounds, r0, 'right')) - 1
        a0, a1 = bounds[s], bounds[s + 1]
        after = [j for j in range(r1 + 6, a1) if clean(j)]
        before = [j for j in range(a0, r0 - 5) if clean(j)]
        if after:
            anchor = min(after, key=lambda j: abs(j - (r1 + 8)))
        elif before:
            anchor = min(before, key=lambda j: abs(j - (r0 - 8)))
        else:
            continue
        A = get(anchor)
        fits = {i: fit_echo(get(i), A) for i in range(r0, r1 + 1)}
        if float(np.median([f[0] for f in fits.values()])) < 0.08 or float(np.median([f[2][0] for f in fits.values()])) < 1.1:
            continue
        for i, (gn, b0, prm) in fits.items():
            if gn >= 0.03 and prm[0] >= 1.015 and prm[3] >= 0.05:
                out[i] = prm
        # das Echo beginnt oft schon am Schnitt und läuft weiter, während sich die Kopie auf das Bild zusammenzieht
        for step, start in ((1, r1 + 1), (-1, r0 - 1)):
            i, n_ext = start, 0
            while a0 <= i < a1 and i != anchor and n_ext < max_ext:
                gn, b0, prm = fit_echo(get(i), A)
                if gn < 0.015 or prm[0] < 1.015 or prm[3] < 0.05:
                    break
                out[i] = prm
                i += step
                n_ext += 1
    return out
