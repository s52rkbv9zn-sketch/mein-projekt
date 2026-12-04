"""Keyframes wie in Video Star aus gemessenen Bewegungen ableiten.

Eine Messung (z. B. Zoom der Vorlage Bild für Bild) wird durch möglichst WENIGE Keyframes mit passender Kurve
beschrieben: zwischen zwei Keyframes eine benannte Kurve (easeIn, easeOut, expoOut, back …) oder eine frei
angepasste Bezier-Kurve [x1, y1, x2, y2] wie im Graph-Editor. Mehrere Werte (x, y, Zoom, Drehung) bekommen
gemeinsame Keyframe-Zeiten – so wie ein Keyframe in Video Star Position, Größe und Drehung zugleich festhält –,
aber je Wert eine eigene Kurve. Die Abweichung zur Messung bleibt unter einer Toleranz je Wert.

Verfahren: Kandidaten für Keyframe-Zeiten (Ramer-Douglas-Peucker mit feiner Toleranz, Wendepunkte der
Geschwindigkeit), dann dynamische Programmierung: kleinste Zahl von Abschnitten, in denen jede Kurve passt
(Gleichstand: kleinerer Fehler)."""
import numpy as np

from . import anim

NAMED = ['linear', 'easeIn', 'easeOut', 'easeInOut', 'smooth', 'easeInStrong', 'easeOutStrong', 'sineInOut',
         'expoIn', 'expoOut', 'expoInOut', 'back', 'backIn']
_TAB = {}


def _named_table(u):
    key = tuple(np.round(u, 6))
    tab = _TAB.get(key)
    if tab is None:
        tab = {c: np.array([anim.ease(c, x) for x in u]) for c in NAMED}
        if len(_TAB) > 4000:
            _TAB.clear()
        _TAB[key] = tab
    return tab


_S = np.linspace(0.0, 1.0, 257)


def bezier_y(p, u):
    """Bezier-Kurve (wie anim._bezier_fn) vektorisiert ausgewertet"""
    x1, y1, x2, y2 = min(max(p[0], 0.0), 1.0), p[1], min(max(p[2], 0.0), 1.0), p[3]
    s = _S
    bx = 3 * (1 - s) ** 2 * s * x1 + 3 * (1 - s) * s * s * x2 + s ** 3
    by = 3 * (1 - s) ** 2 * s * y1 + 3 * (1 - s) * s * s * y2 + s ** 3
    return np.interp(u, bx, by)


def _bezier_solve(u, y, pairs):
    """Für feste Griff-x (x1, x2) ist die Kurve linear in y1, y2: je Paar kleinste Quadrate (alle Paare auf einmal),
    Rückgabe (größter Fehler, Griffe) des besten Paars. pairs: Liste (x1, x2)."""
    P = np.asarray(pairs, np.float64)
    s = _S[None, :]
    BX = 3 * (1 - s) ** 2 * s * P[:, :1] + 3 * (1 - s) * s * s * P[:, 1:] + s ** 3          # (p, 257), steigend
    # s(u) je Paar: Position von u in der jeweiligen Zeile (linear interpoliert)
    idx = np.clip(np.array([np.searchsorted(row, u) for row in BX]), 1, len(_S) - 1)   # (p, n)
    x0 = np.take_along_axis(BX, idx - 1, 1)
    x1 = np.take_along_axis(BX, idx, 1)
    f = np.clip((u[None, :] - x0) / np.maximum(x1 - x0, 1e-12), 0, 1)
    su = _S[idx - 1] + f * (_S[1] - _S[0])
    a1 = 3 * (1 - su) ** 2 * su
    a2 = 3 * (1 - su) * su * su
    r = y[None, :] - su ** 3
    m11, m12, m22 = (a1 * a1).sum(1), (a1 * a2).sum(1), (a2 * a2).sum(1)
    b1, b2 = (a1 * r).sum(1), (a2 * r).sum(1)
    det = m11 * m22 - m12 * m12
    det = np.where(np.abs(det) < 1e-12, 1e-12, det)
    y1 = np.clip((b1 * m22 - b2 * m12) / det, -1.5, 2.5)
    y2 = np.clip((m11 * b2 - m12 * b1) / det, -0.5, 2.5)
    err = np.abs(a1 * y1[:, None] + a2 * y2[:, None] - r).max(1)
    k = int(err.argmin())
    return float(err[k]), (float(P[k, 0]), float(y1[k]), float(P[k, 1]), float(y2[k]))


_PAIRS0 = [(x1, x2) for x1 in np.linspace(0.0, 1.0, 11) for x2 in np.linspace(0.0, 1.0, 11)]


def _fit_bezier(u, y, start=None):
    """Bezier-Griffe so wählen, dass die Kurve die normierten Messwerte trifft: grobes Raster über die x-Griffe
    (y-Griffe jeweils exakt per kleinsten Quadraten), dann feines Raster um das beste"""
    err, p = _bezier_solve(u, y, _PAIRS0)
    for step in (0.04, 0.012):
        x1c, x2c = p[0], p[2]
        pairs = [(min(1.0, max(0.0, x1c + i * step)), min(1.0, max(0.0, x2c + j * step))) for i in range(-2, 3) for j in range(-2, 3)]
        e2, p2 = _bezier_solve(u, y, pairs)
        if e2 < err:
            err, p = e2, p2
    return [round(float(v), 4) for v in p]


def fit_segment(t, v, tol, bezier=True):
    """Beste Kurve für EINEN Abschnitt (erster und letzter Punkt sind die Keyframes).
    Gibt (kurve, max. Fehler) zurück; kurve None, wenn nichts unter tol passt."""
    t, v = np.asarray(t, np.float64), np.asarray(v, np.float64)
    v0, v1 = v[0], v[-1]
    d = v1 - v0
    if len(v) <= 2:
        return 'linear', 0.0
    u = (t - t[0]) / (t[-1] - t[0])
    if abs(d) < 1e-12:
        err = float(np.abs(v - v0).max())
        return ('linear', err) if err <= tol else (None, err)
    tab = _named_table(u)
    best, best_err = None, np.inf
    for c in NAMED:
        err = float(np.abs(v0 + d * tab[c] - v).max())
        if err < best_err - 1e-12:
            best, best_err = c, err
        if c == 'linear' and err <= tol:              # linear passt: einfachste Kurve nehmen
            return c, err
    if best_err <= tol:
        return best, best_err
    if not bezier or len(v) < 4:
        return None, best_err
    y = (v - v0) / d
    if y.min() < -1.2 or y.max() > 2.2:               # Hin und Her innerhalb des Abschnitts: braucht mehr Keyframes
        return None, best_err
    p = _fit_bezier(u, y, start=anim.NAMED_BEZIER.get(best))
    err = float(np.abs(v0 + d * np.array([anim.ease(p, x) for x in u]) - v).max())
    return (p, err) if err <= tol else (None, min(err, best_err))


def _rdp_idx(ts, V, tols):
    """RDP über mehrere Kanäle (Abstand je Kanal in Toleranz-Einheiten)"""
    n = len(ts)
    keep = {0, n - 1}
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        u = (ts[a + 1:b] - ts[a]) / (ts[b] - ts[a])
        lin = V[a] + (V[b] - V[a]) * u[:, None]
        dev = (np.abs(V[a + 1:b] - lin) / tols).max(axis=1)
        k = int(dev.argmax())
        if dev[k] > 1.0:
            keep.add(a + 1 + k)
            stack += [(a, a + 1 + k), (a + 1 + k, b)]
    return sorted(keep)


def candidates(ts, V, tols, limit=36):
    """mögliche Keyframe-Zeiten: feines RDP + Umkehr-/Stillstandspunkte der Bewegung"""
    n = len(ts)
    c = set(_rdp_idx(ts, V, tols * 0.35))
    vel = np.diff(V, axis=0) / tols
    for j in range(V.shape[1]):
        s = np.sign(np.where(np.abs(vel[:, j]) < 0.05, 0, vel[:, j]))
        for i in range(1, len(s)):
            if s[i] != s[i - 1]:
                c.add(i)
        acc = np.abs(np.diff(vel[:, j]))               # Knicke der Geschwindigkeit = typische Keyframe-Stellen
        if len(acc) >= 3:
            thr = max(0.15, 4 * float(np.median(acc)))
            for i in range(len(acc)):
                if acc[i] > thr and acc[i] >= acc[max(0, i - 1)] and acc[i] >= acc[min(len(acc) - 1, i + 1)]:
                    c.add(i + 1)
    c = sorted(c)
    if len(c) > limit:                                 # zu viele: gröberes RDP (benachbarte passen immer noch linear)
        c = sorted(set(_rdp_idx(ts, V, tols * 0.8)) | {0, n - 1})
    return c


def fit_keys(ts, values, tols, bezier=True, limit=36):
    """values: Liste von Kanälen (gleich lang wie ts). Gibt (zeit_indizes, kurven) zurück:
    kurven[j][s] = Kurve des Kanals j im Abschnitt s (zwischen zeit_indizes[s] und [s+1])."""
    ts = np.asarray(ts, np.float64)
    V = np.stack([np.asarray(v, np.float64) for v in values], axis=1)
    tols = np.asarray(tols, np.float64)
    n = len(ts)
    if n <= 2:
        return list(range(n)), [['linear'] * max(0, n - 1) for _ in values]
    C = candidates(ts, V, tols, limit)
    m = len(C)
    INF = (10 ** 9, 0.0)
    best = [INF] * m
    prev = [-1] * m
    seg = {}
    best[0] = (0, 0.0)
    for b in range(1, m):
        fails = 0
        for a in range(b - 1, -1, -1):
            if best[a][0] >= best[b][0]:              # kann nicht besser werden
                continue
            i, k = C[a], C[b]
            curves, worst, ok = [], 0.0, True
            for j in range(V.shape[1]):
                cv, err = fit_segment(ts[i:k + 1], V[i:k + 1, j], tols[j], bezier=bezier)
                if cv is None:
                    ok = False
                    break
                curves.append(cv)
                worst = max(worst, err / tols[j])
            if not ok:
                fails += 1
                if fails >= 10 and b - a > 12:         # oft über einen Keyframe hinweg: weiter zurück passt nicht
                    break
                continue
            fails = 0
            cand = (best[a][0] + 1, best[a][1] + worst)
            if cand < best[b]:
                best[b], prev[b] = cand, a
                seg[(a, b)] = curves
    if best[m - 1] == INF:                             # Rückfall: alle Kandidaten, linear (sollte nicht vorkommen)
        idx = _rdp_idx(ts, V, tols)
        return idx, [['linear'] * (len(idx) - 1) for _ in values]
    path, b = [], m - 1
    while b > 0:
        path.append((prev[b], b))
        b = prev[b]
    path.reverse()
    idx = [C[0]] + [C[b] for _, b in path]
    curves = [[seg[ab][j] for ab in path] for j in range(V.shape[1])]
    return idx, curves


def to_keys(ts, v, idx, curves, nd=6):
    """Keyframes im Projektformat für einen Kanal"""
    keys = []
    for s, i in enumerate(idx):
        c = curves[s] if s < len(curves) else 'linear'
        keys.append({'t': round(float(ts[i]), 6), 'v': round(float(v[i]), nd), 'i': c})
    return {'keys': keys}


def max_error(ts, v, spec):
    return float(max(abs(anim.value(spec, float(t)) - float(x)) for t, x in zip(ts, v)))


def curve_name(c):
    """Kurve für Menschen (Bauplan): Video-Star-Begriffe"""
    names = {'linear': 'linear', 'easeIn': 'Ease In', 'easeOut': 'Ease Out', 'easeInOut': 'Ease In/Out', 'smooth': 'weich',
             'easeInStrong': 'starkes Ease In', 'easeOutStrong': 'starkes Ease Out', 'sineInOut': 'sanft In/Out',
             'expoIn': 'Expo In (Beschleunigen)', 'expoOut': 'Expo Out (Abbremsen)', 'expoInOut': 'Expo In/Out',
             'back': 'Überschwingen', 'backIn': 'Ausholen', 'hold': 'halten'}
    if isinstance(c, str):
        return names.get(c, c)
    if isinstance(c, (list, tuple)):
        x1, y1, x2, y2 = c
        if y1 > 1.0 or y2 > 1.0:
            kind = 'mit Überschwingen'
        elif x1 < 0.25 and y1 > 0.5:
            kind = 'schnell, dann abbremsen'
        elif x2 > 0.75 and y2 < 0.5:
            kind = 'langsam, dann beschleunigen'
        else:
            kind = 'S-Kurve'
        return 'eigene Kurve (%s) [%.2f, %.2f, %.2f, %.2f]' % (kind, x1, y1, x2, y2)
    return str(c)
