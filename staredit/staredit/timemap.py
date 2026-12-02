"""Velocity & Zeitabbildung: welche Quellzeit gehört zu einer Timeline-Zeit eines Clips?

clip['time'] kann enthalten:
    speed:   Zahl oder animierter Wert (Geschwindigkeitskurve, 1 = normal, 0.5 = Zeitlupe, 0 = Standbild,
             negativ = rückwärts). Die Quellzeit ist das Integral der Geschwindigkeit.
    map:     animierter Wert Quellzeit(t) (direkte Zeitabbildung, Keyframes in Sekunden ab src_in);
             hat Vorrang vor speed
    reverse: ganzen Abschnitt rückwärts abspielen
    interp:  nearest | blend | flow | ai  (Zwischenbilder bei Zeitlupe)
"""
import json

import numpy as np

from . import anim

STEP = 1.0 / 480.0              # Integrationsschritt der Geschwindigkeitskurve
_CACHE = {}


def _key(clip, dur):
    tm = clip.get('time', {})
    return json.dumps([tm.get('speed', 1.0), tm.get('map'), dur], sort_keys=True)


def _integral(clip, dur):
    """Tabelle (t, Quellversatz) für animierte Geschwindigkeit; reicht etwas über die Cliplänge hinaus (Übergänge)"""
    k = _key(clip, dur)
    tab = _CACHE.get(k)
    if tab is None:
        spec = clip['time'].get('speed', 1.0)
        pad = max(1.0, 0.5 * dur)
        ts = np.arange(-pad, dur + pad + STEP, STEP)
        v = np.array([anim.value(spec, float(t)) for t in ts], dtype=np.float64)
        cum = np.concatenate([[0.0], np.cumsum((v[1:] + v[:-1]) * 0.5 * STEP)])
        cum -= np.interp(0.0, ts, cum)
        tab = (ts, cum)
        if len(_CACHE) > 256:
            _CACHE.clear()
        _CACHE[k] = tab
    return tab


def offset(clip, t):
    """Quellversatz (Sekunden ab src_in, vor Rückwärts) zur Clip-Zeit t"""
    tm = clip.get('time', {})
    m = tm.get('map')
    if m is not None:
        return float(anim.value(m, t))
    sp = tm.get('speed', 1.0)
    if not anim.is_animated(sp):
        return float(sp) * t
    ts, cum = _integral(clip, clip['dur'])
    if t < ts[0] or t > ts[-1]:                    # außerhalb der Tabelle: letzte Geschwindigkeit fortsetzen
        edge = ts[0] if t < ts[0] else ts[-1]
        return float(np.interp(edge, ts, cum)) + (t - edge) * float(anim.value(sp, edge))
    return float(np.interp(t, ts, cum))


def source_span(clip):
    """benutzter Quellbereich (relativ zu src_in) über die Cliplänge: (min, max)"""
    ts = np.linspace(0.0, clip['dur'], 64)
    o = [offset(clip, float(t)) for t in ts]
    return min(o), max(o)


def src_time(clip, t, media_dur=None):
    """Quellzeit in Sekunden zur Clip-Zeit t (t = Timeline-Zeit - clip.start)"""
    o = offset(clip, t)
    if clip.get('time', {}).get('reverse'):
        lo, hi = source_span(clip)
        o = hi - (o - lo)
    s = clip.get('src_in', 0.0) + o
    if media_dur is not None and media_dur > 0:
        s = min(max(s, 0.0), max(media_dur - 1e-3, 0.0))
    return s


def speed_at(clip, t):
    tm = clip.get('time', {})
    if tm.get('map') is not None:
        v = anim.velocity(tm['map'], t)
    else:
        v = anim.value(tm.get('speed', 1.0), t)
    if tm.get('reverse'):
        v = -v
    return float(v)


def needed_source(clip, media_dur=None):
    """Quellbereich, den der Clip braucht (für Dekodieren und Prüfung): (start, ende) in Sekunden"""
    lo, hi = source_span(clip)
    a, b = clip.get('src_in', 0.0) + lo, clip.get('src_in', 0.0) + hi
    if media_dur:
        a, b = max(0.0, a), min(media_dur, b)
    return a, b


def ramp(points, curve='easeInOut'):
    """Geschwindigkeitskurve aus [(t, speed), ...] (Velocity-Edit), z. B. [(0, 2.0), (0.4, 0.35), (1.0, 2.0)]"""
    return anim.keys_from(points, curve)


def fit_speed_to_source(clip, available):
    """Faktor, um die Geschwindigkeit so zu verkleinern, dass der Clip nicht über das Quellende läuft"""
    lo, hi = source_span(clip)
    need = hi - lo
    if need <= available or need <= 0:
        return 1.0
    return available / need
