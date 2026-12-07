"""Keyframes und Kurven (Graph-Editor): bildgenaue Auswertung animierbarer Werte.

Ein animierbarer Wert ist entweder ein fester Wert (Zahl, Liste, Text, bool) oder
    {"keys": [{"t": sekunden_ab_clipanfang, "v": wert, "i": kurve}, ...]}
Die Kurve eines Keyframes gilt vom Keyframe bis zum nächsten. Kurven:
    "linear", "hold", "easeIn", "easeOut", "easeInOut", "smooth", "expoIn", "expoOut", "expoInOut",
    "sineInOut", "back" (Überschwingen am Ende), "backIn", "elastic", "bounce",
    "auto"                               weich durch die Nachbar-Keyframes (Geschwindigkeit stetig, ohne Überschwingen;
                                         wie „Auto-Bezier“: Kamerafahrten über mehrere Keys ohne Ruck an den Keys)
    [x1, y1, x2, y2]                     kubische Bezier wie im Graph-Editor (Griffe)
    {"points": [[x, y], ...]}            eigene Kurve (monoton-kubisch durch die Punkte, x 0..1)
Zahlen und Listen von Zahlen werden interpoliert, alles andere springt (hold).
"""
import bisect
import copy
import math

import numpy as np

NAMED_BEZIER = {
    'easeIn': (0.42, 0.0, 1.0, 1.0),
    'easeOut': (0.0, 0.0, 0.58, 1.0),
    'easeInOut': (0.42, 0.0, 0.58, 1.0),
    'smooth': (0.4, 0.0, 0.2, 1.0),
    'easeInStrong': (0.7, 0.0, 0.84, 0.0),
    'easeOutStrong': (0.16, 1.0, 0.3, 1.0),
    'sineInOut': (0.37, 0.0, 0.63, 1.0),
}
CURVES = ['linear', 'auto', 'hold', 'easeIn', 'easeOut', 'easeInOut', 'smooth', 'easeInStrong', 'easeOutStrong', 'sineInOut',
          'expoIn', 'expoOut', 'expoInOut', 'back', 'backIn', 'elastic', 'bounce']


def _bezier_fn(x1, y1, x2, y2):
    x1 = min(max(x1, 0.0), 1.0)
    x2 = min(max(x2, 0.0), 1.0)

    def bx(s):
        return 3 * (1 - s) ** 2 * s * x1 + 3 * (1 - s) * s * s * x2 + s ** 3

    def by(s):
        return 3 * (1 - s) ** 2 * s * y1 + 3 * (1 - s) * s * s * y2 + s ** 3

    def dbx(s):
        return 3 * (1 - s) ** 2 * x1 + 6 * (1 - s) * s * (x2 - x1) + 3 * s * s * (1 - x2)

    def f(x):
        if x <= 0.0:
            return 0.0
        if x >= 1.0:
            return 1.0
        s = x
        for _ in range(8):                         # Newton
            d = dbx(s)
            if abs(d) < 1e-6:
                break
            s2 = s - (bx(s) - x) / d
            if not 0.0 <= s2 <= 1.0:
                break
            s = s2
        if abs(bx(s) - x) > 1e-5:                 # Halbierung als Rückfall
            lo, hi = 0.0, 1.0
            for _ in range(40):
                s = (lo + hi) / 2
                if bx(s) < x:
                    lo = s
                else:
                    hi = s
        return by(s)
    return f


def _pchip_fn(points):
    """monotone kubische Interpolation (Fritsch-Carlson) durch Punkte [[x, y], ...]"""
    pts = sorted((float(p[0]), float(p[1])) for p in points)
    if not pts or pts[0][0] > 0:
        pts.insert(0, (0.0, 0.0))
    if pts[-1][0] < 1:
        pts.append((1.0, 1.0))
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    n = len(xs)
    h = [max(xs[i + 1] - xs[i], 1e-9) for i in range(n - 1)]
    d = [(ys[i + 1] - ys[i]) / h[i] for i in range(n - 1)]
    m = [0.0] * n
    m[0], m[-1] = d[0], d[-1]
    for i in range(1, n - 1):
        if d[i - 1] * d[i] <= 0:
            m[i] = 0.0
        else:
            w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])

    def f(x):
        if x <= xs[0]:
            return ys[0]
        if x >= xs[-1]:
            return ys[-1]
        i = min(bisect.bisect_right(xs, x) - 1, n - 2)
        u = (x - xs[i]) / h[i]
        h00, h10, h01, h11 = 2 * u ** 3 - 3 * u ** 2 + 1, u ** 3 - 2 * u ** 2 + u, -2 * u ** 3 + 3 * u ** 2, u ** 3 - u ** 2
        return h00 * ys[i] + h10 * h[i] * m[i] + h01 * ys[i + 1] + h11 * h[i] * m[i + 1]
    return f


_CACHE = {}


def curve_fn(curve):
    """Kurve -> Funktion x(0..1) -> y"""
    if curve is None:
        curve = 'linear'
    key = repr(curve)
    fn = _CACHE.get(key)
    if fn is not None:
        return fn
    if isinstance(curve, (list, tuple)) and len(curve) == 4:
        try:
            fn = _bezier_fn(*[float(c) for c in curve])
        except (TypeError, ValueError):
            raise ValueError('unbekannte Kurve: %r (Bezier braucht 4 Zahlen)' % (curve,))
    elif isinstance(curve, dict) and 'points' in curve:
        try:
            fn = _pchip_fn(curve['points'])
        except (TypeError, ValueError, IndexError):
            raise ValueError('unbekannte Kurve: %r (Punkte als [[x, y], ...])' % (curve,))
    elif isinstance(curve, str) and curve in NAMED_BEZIER:
        fn = _bezier_fn(*NAMED_BEZIER[curve])
    elif curve == 'linear':
        fn = lambda x: x
    elif curve == 'auto':                       # ohne Nachbarn (einzelnes Stück): sanft an beiden Enden
        fn = lambda x: x * x * (3 - 2 * x)
    elif curve == 'hold':
        fn = lambda x: 0.0 if x < 1.0 else 1.0
    elif curve == 'expoIn':
        fn = lambda x: 0.0 if x <= 0 else 2 ** (10 * x - 10)
    elif curve == 'expoOut':
        fn = lambda x: 1.0 if x >= 1 else 1 - 2 ** (-10 * x)
    elif curve == 'expoInOut':
        fn = lambda x: 0.0 if x <= 0 else 1.0 if x >= 1 else (2 ** (20 * x - 10) / 2 if x < 0.5 else (2 - 2 ** (-20 * x + 10)) / 2)
    elif curve == 'back':
        c1, c3 = 1.70158, 2.70158
        fn = lambda x: 1 + c3 * (x - 1) ** 3 + c1 * (x - 1) ** 2
    elif curve == 'backIn':
        c1, c3 = 1.70158, 2.70158
        fn = lambda x: c3 * x ** 3 - c1 * x ** 2
    elif curve == 'elastic':
        c4 = 2 * math.pi / 3
        fn = lambda x: 0.0 if x <= 0 else 1.0 if x >= 1 else 2 ** (-10 * x) * math.sin((x * 10 - 0.75) * c4) + 1
    elif curve == 'bounce':
        def fn(x):
            n1, d1 = 7.5625, 2.75
            if x < 1 / d1:
                return n1 * x * x
            if x < 2 / d1:
                x -= 1.5 / d1
                return n1 * x * x + 0.75
            if x < 2.5 / d1:
                x -= 2.25 / d1
                return n1 * x * x + 0.9375
            x -= 2.625 / d1
            return n1 * x * x + 0.984375
    else:
        raise ValueError('unbekannte Kurve: %r' % (curve,))
    _CACHE[key] = fn
    return fn


def ease(curve, x):
    return curve_fn(curve)(min(max(float(x), 0.0), 1.0))


# ------------------------------------------------------------------------------------------ Werte
def is_animated(spec):
    return isinstance(spec, dict) and 'keys' in spec


def _lerp(a, b, u):
    if isinstance(a, bool) or isinstance(b, bool):
        return a if u < 1.0 else b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a + (b - a) * u
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b):
        return [_lerp(x, y, u) for x, y in zip(a, b)]
    return a if u < 1.0 else b


def value(spec, t):
    """Wert zur Zeit t (Sekunden ab Clip-Anfang)"""
    if not is_animated(spec):
        return spec
    keys = spec['keys']
    if not keys:
        return spec.get('default', 0.0)
    if t <= keys[0]['t']:
        return keys[0]['v']
    if t >= keys[-1]['t']:
        return keys[-1]['v']
    ts = [k['t'] for k in keys]
    i = bisect.bisect_right(ts, t) - 1
    k0, k1 = keys[i], keys[i + 1]
    span = k1['t'] - k0['t']
    u = 0.0 if span <= 0 else (t - k0['t']) / span
    if k0.get('i') == 'auto' and span > 0:
        return _auto_value(keys, i, u)
    return _lerp(k0['v'], k1['v'], curve_fn(k0.get('i', 'linear'))(u))


def _slope_at(keys, j, comp):
    """Steigung (Wert je Sekunde) am Keyframe j für Auto-Kurven: gewichtetes Mittel der Nachbar-Steigungen, 0 an Umkehrpunkten
    und an den Enden (weich anfahren/abbremsen), nach Fritsch-Carlson begrenzt (kein Überschwingen)"""
    n = len(keys)
    if j <= 0 or j >= n - 1:
        return 0.0
    ka, kb, kc = keys[j - 1], keys[j], keys[j + 1]
    va, vb, vc = comp(ka['v']), comp(kb['v']), comp(kc['v'])
    if va is None or vb is None or vc is None:
        return 0.0
    h0, h1 = kb['t'] - ka['t'], kc['t'] - kb['t']
    if h0 <= 0 or h1 <= 0:
        return 0.0
    d0, d1 = (vb - va) / h0, (vc - vb) / h1
    if d0 * d1 <= 0:
        return 0.0
    w0, w1 = 2 * h1 + h0, h1 + 2 * h0                     # Fritsch-Butland (wie pchip, ungleiche Abstände)
    return (w0 + w1) / (w0 / d0 + w1 / d1)


def _auto_value(keys, i, u):
    k0, k1 = keys[i], keys[i + 1]
    h = k1['t'] - k0['t']
    h00, h10, h01, h11 = 2 * u ** 3 - 3 * u ** 2 + 1, u ** 3 - 2 * u ** 2 + u, -2 * u ** 3 + 3 * u ** 2, u ** 3 - u ** 2

    def one(idx):
        def comp(v):
            if idx is None:
                return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None
            if isinstance(v, (list, tuple)) and len(v) > idx and isinstance(v[idx], (int, float)):
                return float(v[idx])
            return None
        a, b = comp(k0['v']), comp(k1['v'])
        m0, m1 = _slope_at(keys, i, comp), _slope_at(keys, i + 1, comp)
        return h00 * a + h10 * h * m0 + h01 * b + h11 * h * m1

    a, b = k0['v'], k1['v']
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return one(None)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b) and \
            all(isinstance(x, (int, float)) for x in list(a) + list(b)):
        return [one(j) for j in range(len(a))]
    return _lerp(a, b, u)


def sample(spec, times):
    return [value(spec, float(t)) for t in times]


def velocity(spec, t, dt=1e-3):
    """Änderung pro Sekunde (für Graph-Editor und Bewegungsvektoren)"""
    a, b = value(spec, t - dt), value(spec, t + dt)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return (b - a) / (2 * dt)
    return None


# ------------------------------------------------------------------------------------------ Bearbeiten
def _norm(spec):
    if is_animated(spec):
        spec['keys'].sort(key=lambda k: k['t'])
        return spec
    return spec


def set_key(spec, t, v, curve=None, tol=1e-4):
    """Keyframe setzen (vorhandenen an gleicher Stelle ersetzen). Gibt den neuen Wert-Spec zurück."""
    if not is_animated(spec):
        base = spec
        spec = {'keys': []}
        if base is not None and abs(t) > tol:
            spec['keys'].append({'t': 0.0, 'v': base, 'i': curve or 'linear'})
    for k in spec['keys']:
        if abs(k['t'] - t) <= tol:
            k['v'] = v
            if curve is not None:
                k['i'] = curve
            return _norm(spec)
    spec['keys'].append({'t': float(t), 'v': v, 'i': curve or 'linear'})
    return _norm(spec)


def remove_key(spec, t, tol=1e-3):
    if not is_animated(spec):
        return spec
    keys = [k for k in spec['keys'] if abs(k['t'] - t) > tol]
    if len(keys) == len(spec['keys']):
        raise KeyError('kein Keyframe bei %.3f s' % t)
    if not keys:                                     # letzter Keyframe weg: sein Wert bleibt als fester Wert
        return spec['keys'][0]['v']
    if len(keys) == 1:
        return keys[0]['v']
    spec['keys'] = keys
    return spec


def move_key(spec, t_old, t_new, tol=1e-3):
    if not is_animated(spec):
        raise KeyError('Wert ist nicht animiert')
    for k in spec['keys']:
        if abs(k['t'] - t_old) <= tol:
            k['t'] = float(t_new)
            return _norm(spec)
    raise KeyError('kein Keyframe bei %.3f s' % t_old)


def set_curve(spec, t, curve, tol=1e-3):
    curve_fn(curve)                                  # prüfen
    if not is_animated(spec):
        raise KeyError('Wert ist nicht animiert')
    for k in spec['keys']:
        if abs(k['t'] - t) <= tol:
            k['i'] = curve
            return spec
    raise KeyError('kein Keyframe bei %.3f s' % t)


def shift_keys(spec, dt):
    if is_animated(spec):
        spec = copy.deepcopy(spec)
        for k in spec['keys']:
            k['t'] += dt
    return spec


def scale_time(spec, f):
    if is_animated(spec):
        spec = copy.deepcopy(spec)
        for k in spec['keys']:
            k['t'] *= f
    return spec


def keys_between(spec, t0, t1):
    if not is_animated(spec):
        return []
    return [k for k in spec['keys'] if t0 <= k['t'] <= t1]


def curve_table(curve, n=64):
    """Kurve als Punkteliste (für Graph-Editor-Vorschau)"""
    fn = curve_fn(curve)
    return [[i / (n - 1), fn(i / (n - 1))] for i in range(n)]


def keys_from(points, curve='easeInOut'):
    """[(t, v), ...], [(t, v, kurve), ...] oder [{'t', 'v', 'i'}, ...] -> animierter Wert.
    Kaputte Eingaben -> ValueError mit verständlicher Meldung."""
    if isinstance(points, dict) and 'keys' in points:
        points = points['keys']
    if not isinstance(points, (list, tuple)) or not points:
        raise ValueError('Keyframes als Liste [[t, wert, kurve], ...] angeben')
    keys = []
    for p in points:
        if isinstance(p, dict):
            t, v, i = p.get('t'), p.get('v'), p.get('i', p.get('curve', curve))
        elif isinstance(p, (list, tuple)) and len(p) >= 2:
            t, v, i = p[0], p[1], (p[2] if len(p) > 2 else curve)
        else:
            raise ValueError('Keyframe %r: erwartet [t, wert] oder {"t": .., "v": ..}' % (p,))
        try:
            t = float(t)
        except (TypeError, ValueError):
            raise ValueError('Keyframe-Zeit %r ist keine Zahl' % (t,))
        if not math.isfinite(t):
            raise ValueError('Keyframe-Zeit %r ungültig' % (t,))
        curve_fn(i or 'linear')
        keys.append({'t': t, 'v': v, 'i': i or 'linear'})
    keys.sort(key=lambda k: k['t'])
    return {'keys': keys}


def as_array(spec, times):
    return np.array(sample(spec, times), dtype=np.float64)


# ------------------------------------------------------------------------------------------ Keyframe-Werkzeuge
_REVERSE_NAMED = {'easeIn': 'easeOut', 'easeOut': 'easeIn', 'expoIn': 'expoOut', 'expoOut': 'expoIn',
                  'easeInStrong': 'easeOutStrong', 'easeOutStrong': 'easeInStrong', 'back': 'backIn', 'backIn': 'back'}


def reverse_curve(curve):
    """Kurve rückwärts in der Zeit: y(x) -> 1 - y(1 - x) (aus Ease In wird Ease Out usw.)"""
    if curve in (None, 'linear', 'hold', 'auto', 'easeInOut', 'smooth', 'sineInOut', 'expoInOut'):
        return curve or 'linear'
    if isinstance(curve, str) and curve in _REVERSE_NAMED:
        return _REVERSE_NAMED[curve]
    if isinstance(curve, (list, tuple)) and len(curve) == 4:
        x1, y1, x2, y2 = [float(c) for c in curve]
        return [round(1 - x2, 6), round(1 - y2, 6), round(1 - x1, 6), round(1 - y1, 6)]
    fn = curve_fn(curve)                                     # elastic, bounce, eigene Punkte: als Punkte-Kurve
    xs = [i / 64 for i in range(65)]
    return {'points': [[round(x, 6), round(1 - fn(1 - x), 6)] for x in xs]}


def _range_keys(spec, t0, t1, tol=1e-6):
    keys = spec['keys']
    lo = keys[0]['t'] if t0 is None else float(t0)
    hi = keys[-1]['t'] if t1 is None else float(t1)
    return lo, hi, [k for k in keys if lo - tol <= k['t'] <= hi + tol]


def reverse_keys(spec, t0=None, t1=None):
    """Animation im Bereich t0..t1 rückwärts abspielen (Zeiten gespiegelt, Kurven umgedreht)"""
    if not is_animated(spec) or not spec['keys']:
        return spec
    spec = copy.deepcopy(spec)
    lo, hi, sel = _range_keys(spec, t0, t1)
    if len(sel) < 2:
        return spec
    sel_sorted = sorted(sel, key=lambda k: k['t'])
    curves = [k.get('i', 'linear') for k in sel_sorted]
    n = len(sel_sorted)
    for j, k in enumerate(sel_sorted):
        k['t'] = round(lo + hi - k['t'], 6)
        # neuer Abschnitt ab diesem Key = alter Abschnitt davor, rückwärts
        k['i'] = reverse_curve(curves[j - 1]) if j > 0 else curves[-1]
    spec['keys'].sort(key=lambda k: k['t'])
    if n:                                               # letzter Key im Bereich: Kurve des Abschnitts danach bleibt
        sel_sorted[0]['i'] = curves[-1]
    return spec


def stretch_keys(spec, factor, pivot=None, t0=None, t1=None):
    """Abstände der Keyframes im Bereich um pivot strecken (factor > 1) oder stauchen (< 1); Keys danach rücken mit"""
    if not is_animated(spec) or not spec['keys']:
        return spec
    factor = float(factor)
    if not (factor > 0 and math.isfinite(factor)):
        raise ValueError('Faktor muss größer als 0 sein')
    spec = copy.deepcopy(spec)
    lo, hi, sel = _range_keys(spec, t0, t1)
    pv = lo if pivot is None else float(pivot)
    shift = (hi - pv) * (factor - 1)
    ids = set(map(id, sel))
    for k in spec['keys']:
        if id(k) in ids:
            k['t'] = round(pv + (k['t'] - pv) * factor, 6)
        elif k['t'] > hi:
            k['t'] = round(k['t'] + shift, 6)
    spec['keys'].sort(key=lambda k: k['t'])
    return spec


def duplicate_keys(spec, t0, t1, at):
    """Keyframes im Bereich t0..t1 kopieren, Kopie beginnt bei at (vorhandene Keys im Zielbereich werden ersetzt)"""
    if not is_animated(spec) or not spec['keys']:
        return spec
    spec = copy.deepcopy(spec)
    lo, hi, sel = _range_keys(spec, t0, t1)
    if not sel:
        return spec
    dt = float(at) - lo
    copies = [dict(copy.deepcopy(k), t=round(k['t'] + dt, 6)) for k in sel]
    a, b = lo + dt, hi + dt
    spec['keys'] = [k for k in spec['keys'] if not (a - 1e-6 <= k['t'] <= b + 1e-6)] + copies
    spec['keys'].sort(key=lambda k: k['t'])
    return spec


def loop_keys(spec, t0=None, t1=None, count=1, pingpong=False):
    """Bereich t0..t1 count-mal anhängen (Schleife); pingpong = abwechselnd rückwärts (hin und her)"""
    if not is_animated(spec) or not spec['keys']:
        return spec
    count = int(count)
    if count < 1 or count > 200:
        raise ValueError('count 1..200')
    lo, hi, sel = _range_keys(spec, t0, t1)
    if len(sel) < 2 or hi - lo <= 1e-6:
        return spec
    piece = {'keys': copy.deepcopy(sorted(sel, key=lambda k: k['t']))}
    out = copy.deepcopy(spec)
    L = hi - lo
    for n in range(1, count + 1):
        part = reverse_keys(piece) if (pingpong and n % 2 == 1) else piece
        a, b = lo + n * L, hi + n * L
        moved = [dict(copy.deepcopy(k), t=round(k['t'] + n * L, 6)) for k in part['keys']]
        out['keys'] = [k for k in out['keys'] if not (a + 1e-6 < k['t'] <= b + 1e-6)]
        at_a = next((k for k in out['keys'] if abs(k['t'] - a) <= 1e-6), None)
        if at_a is not None:                  # Nahtstelle: Wert bleibt (kein Sprung), Kurve des neuen Durchgangs
            at_a['i'] = moved[0].get('i', 'linear')
            moved = moved[1:]
        out['keys'] = sorted(out['keys'] + moved, key=lambda k: k['t'])
    return out


def offset_values(spec, dv, t0=None, t1=None):
    """Werte der Keyframes im Bereich um dv verschieben (z. B. ganze Bewegung 10 % nach rechts)"""
    if not is_animated(spec):
        return _lerp(spec, spec, 0) + dv if isinstance(spec, (int, float)) and not isinstance(spec, bool) else spec
    spec = copy.deepcopy(spec)
    _, _, sel = _range_keys(spec, t0, t1)
    for k in sel:
        if isinstance(k['v'], (int, float)) and not isinstance(k['v'], bool):
            k['v'] = k['v'] + float(dv)
    return spec


# ------------------------------------------------------------------------------------------ Bewegungsbahn (Pfad)
_PATH_CACHE = {}


def _key_sig(spec):
    if not is_animated(spec):
        return ('c', repr(spec))
    return tuple((k['t'], repr(k['v']), repr(k.get('i', 'linear'))) for k in spec['keys'])


def _cr_segment(p0, p1, p2, p3, alpha):
    """Catmull-Rom (Barry-Goldman, alpha 0.5 = zentripetal: keine Schleifen, keine Spitzen) zwischen p1 und p2"""
    def tj(ti, a, b):
        d = math.hypot(b[0] - a[0], b[1] - a[1])
        return ti + max(d, 1e-6) ** alpha
    t0 = 0.0
    t1 = tj(t0, p0, p1)
    t2 = tj(t1, p1, p2)
    t3 = tj(t2, p2, p3)
    P = [np.asarray(p, np.float64) for p in (p0, p1, p2, p3)]

    def f(u):
        u = np.atleast_1d(np.asarray(u, np.float64))
        t = (t1 + (t2 - t1) * u)[:, None]
        A1 = (t1 - t) / (t1 - t0) * P[0] + (t - t0) / (t1 - t0) * P[1]
        A2 = (t2 - t) / (t2 - t1) * P[1] + (t - t1) / (t2 - t1) * P[2]
        A3 = (t3 - t) / (t3 - t2) * P[2] + (t - t2) / (t3 - t2) * P[3]
        B1 = (t2 - t) / (t2 - t0) * A1 + (t - t0) / (t2 - t0) * A2
        B2 = (t3 - t) / (t3 - t1) * A2 + (t - t1) / (t3 - t1) * A3
        return (t2 - t) / (t2 - t1) * B1 + (t - t1) / (t2 - t1) * B2
    return f


def _build_path(xs, ys, aspect, alpha):
    sig = (_key_sig(xs), _key_sig(ys), round(aspect, 6), round(alpha, 4))
    hit = _PATH_CACHE.get(sig)
    if hit is not None:
        return hit
    times = sorted({k['t'] for s in (xs, ys) if is_animated(s) for k in s['keys']})
    if len(times) < 3:
        _PATH_CACHE[sig] = None
        return None
    pts = [(float(value(xs, t)) * aspect, float(value(ys, t))) for t in times]
    curves = []
    for t in times:
        c = 'linear'
        for s in (xs, ys):
            if is_animated(s):
                k = next((k for k in s['keys'] if abs(k['t'] - t) < 1e-9), None)
                if k is not None:
                    c = k.get('i', 'linear')
                    break
        curves.append(c)
    ext = [(2 * pts[0][0] - pts[1][0], 2 * pts[0][1] - pts[1][1])] + pts + \
          [(2 * pts[-1][0] - pts[-2][0], 2 * pts[-1][1] - pts[-2][1])]
    segs, S = [], [0.0]
    us = np.linspace(0.0, 1.0, 33)
    for i in range(len(pts) - 1):
        if math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) < 1e-9:
            f = (lambda p: (lambda u: np.repeat(np.asarray([p], np.float64), len(np.atleast_1d(u)), 0)))(pts[i])
        else:
            f = _cr_segment(ext[i], ext[i + 1], ext[i + 2], ext[i + 3], alpha)
        q = f(us)
        cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))])
        segs.append((f, cum))
        S.append(S[-1] + float(cum[-1]))
    prog = {'keys': [{'t': t, 'v': s, 'i': c} for t, s, c in zip(times, S, curves)]}
    hit = (segs, S, prog, pts)
    if len(_PATH_CACHE) > 256:
        _PATH_CACHE.clear()
    _PATH_CACHE[sig] = hit
    return hit


def path_position(xs, ys, t, aspect=1.0, alpha=0.5):
    """Position (x, y) auf einer weichen Bahn durch alle Positions-Keyframes (Video-Star-„Pfad“).
    Die Kurve des Keyframes steuert das Tempo entlang der Bahn (gleichmäßig nach Bogenlänge, Ease bremst auf der Bahn);
    aspect = Breite/Höhe des Bildes, damit Bögen im Bild rund sind. Unter 3 Keys: wie ohne Pfad."""
    b = _build_path(xs, ys, float(aspect), float(alpha))
    if b is None:
        return float(value(xs, t)), float(value(ys, t))
    segs, S, prog, pts = b
    s = float(value(prog, t))
    if s <= 0.0:                                       # Überschwingen vor dem Anfang: entlang der Anfangsrichtung
        f, cum = segs[0]
        q = f(np.array([0.0, 0.02]))
        d = q[1] - q[0]
        n = float(np.hypot(*d)) or 1.0
        p = q[0] + d / n * s
    elif s >= S[-1]:
        f, cum = segs[-1]
        q = f(np.array([0.98, 1.0]))
        d = q[1] - q[0]
        n = float(np.hypot(*d)) or 1.0
        p = q[1] + d / n * (s - S[-1])
    else:
        j = min(bisect.bisect_right(S, s) - 1, len(segs) - 1)
        f, cum = segs[j]
        r = s - S[j]
        if cum[-1] <= 1e-12:
            u = 0.0
        else:
            u = float(np.interp(r, cum, np.linspace(0.0, 1.0, len(cum))))
        p = f(u)[0]
    return float(p[0]) / aspect, float(p[1])
