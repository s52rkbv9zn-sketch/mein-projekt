"""Keyframes und Kurven (Graph-Editor): bildgenaue Auswertung animierbarer Werte.

Ein animierbarer Wert ist entweder ein fester Wert (Zahl, Liste, Text, bool) oder
    {"keys": [{"t": sekunden_ab_clipanfang, "v": wert, "i": kurve}, ...]}
Die Kurve eines Keyframes gilt vom Keyframe bis zum nächsten. Kurven:
    "linear", "hold", "easeIn", "easeOut", "easeInOut", "smooth", "expoIn", "expoOut", "expoInOut",
    "sineInOut", "back" (Überschwingen am Ende), "backIn", "elastic", "bounce",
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
CURVES = ['linear', 'hold', 'easeIn', 'easeOut', 'easeInOut', 'smooth', 'easeInStrong', 'easeOutStrong', 'sineInOut',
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
    return _lerp(k0['v'], k1['v'], curve_fn(k0.get('i', 'linear'))(u))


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
