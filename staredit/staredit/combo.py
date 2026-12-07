"""Kombi-Übergänge: mehrere animierte Eigenschaften gleichzeitig über einen Schnitt (wie in Video Star mit Keyframes auf
beiden Clips gebaut): Zoom, Drehung, Wisch, Unschärfe, Blitz, Shake, RGB-Versatz, Velocity – mit echter
Bewegungsunschärfe aus der Bewegung selbst.

Alles wird als **Effekte mit Keyframes** geschrieben (Clip A: Ausklang vor dem Schnitt, Clip B: Einstieg danach), also
in der Timeline und im Graph-Editor änderbar. Die Effekte addieren sich zur vorhandenen Bewegung des Clips (keine
Konflikte mit eigenen Keyframes). Damit nie leere Ränder entstehen, wird pro Bild geprüft, ob das Bild die Fläche deckt,
und nur dort so viel nachgezoomt wie nötig (Ränder werden nie gespiegelt).
"""
import copy
import math

from . import anim, model, timemap
from .effects import base as fxb

# Rezept -> Bausteine; Stärke 1 = kräftig wie in typischen K-Pop-Edits
RECIPES = {
    'zoom_blur_spin': {'label': 'Zoom + Unschärfe + Drehung', 'parts': ['zoom', 'spin', 'blur'], 'mb': True, 'frames': (5, 6)},
    'flash_zoom_shake': {'label': 'Blitz + Zoom-Stoß + Shake', 'parts': ['flash', 'punch', 'shake'], 'mb': True, 'frames': (3, 8)},
    'whip_blur': {'label': 'Wischer + Bewegungsunschärfe', 'parts': ['whip', 'zoom_s'], 'mb': True, 'frames': (4, 5)},
    'velocity_punch': {'label': 'Velocity-Rampe + Zoom + Unschärfe', 'parts': ['velocity', 'zoom', 'blur_s'], 'mb': True, 'frames': (8, 8)},
    'blur_to_sharp': {'label': 'Unschärfe → scharf', 'parts': ['blur', 'settle'], 'mb': False, 'frames': (4, 9)},
    'spin_flash': {'label': 'Drehung + Blitz + Zoom', 'parts': ['spin', 'flash', 'zoom'], 'mb': True, 'frames': (5, 6)},
    'rgb_punch': {'label': 'RGB-Versatz + Zoom-Stoß + Blitz', 'parts': ['rgb', 'punch', 'flash_s'], 'mb': True, 'frames': (3, 6)},
    'zoom_through': {'label': 'Zoom durch (smooth)', 'parts': ['zoom', 'blur_s'], 'mb': True, 'frames': (6, 7)},
}
MAX_COVER_ZOOM = 1.6


def recipes():
    return [{'name': k, 'label': v['label'], 'parts': v['parts'], 'frames': list(v['frames'])} for k, v in RECIPES.items()]


def _keys(pts):
    return {'keys': [{'t': round(float(t), 6), 'v': (round(v, 6) if isinstance(v, float) else v), 'i': c} for t, v, c in pts]}


def _parts(name, s, na, nb, fps, da, db, direction):
    """Effekte (Seite, Art, Parameter) eines Bausteins. da/db = Clip-Dauern; Zeiten clip-lokal"""
    A0, A1 = da - na / fps, da                    # Ausklang von A (endet genau am Schnitt)
    B1 = nb / fps                                 # Einstieg von B
    out = []
    if name in ('zoom', 'zoom_s'):
        z = (0.45 if name == 'zoom' else 0.14) * s
        out.append(('out', 'zoom', {'scale': _keys([(A0, 1.0, 'expoIn'), (A1, 1.0 + z, 'linear')])}))
        if name == 'zoom':
            out.append(('in', 'zoom', {'scale': _keys([(0.0, 1.0 + z, 'expoOut'), (B1, 1.0, 'linear')])}))
        else:
            out.append(('in', 'zoom', {'scale': _keys([(0.0, 1.0 + z, 'easeOut'), (B1, 1.0, 'linear')])}))
    elif name == 'punch':                         # kurzer Stoß in B (Aufprall), A zieht leicht an
        out.append(('out', 'zoom', {'scale': _keys([(A0, 1.0, 'easeIn'), (A1, 1.0 + 0.08 * s, 'linear')])}))
        out.append(('in', 'zoom', {'scale': _keys([(0.0, 1.0 + 0.3 * s, 'back'), (B1, 1.0, 'linear')])}))
    elif name == 'settle':
        out.append(('in', 'zoom', {'scale': _keys([(0.0, 1.0 + 0.12 * s, 'easeOut'), (B1, 1.0, 'linear')])}))
    elif name == 'spin':
        a = 14.0 * s * direction
        out.append(('out', 'rotate', {'angle': _keys([(A0, 0.0, 'expoIn'), (A1, a, 'linear')])}))
        out.append(('in', 'rotate', {'angle': _keys([(0.0, -a, 'expoOut'), (B1, 0.0, 'linear')])}))
    elif name == 'whip':
        d = 0.2 * s * direction
        out.append(('out', 'pan', {'x': _keys([(A0, 0.0, 'expoIn'), (A1, -d, 'linear')]), 'y': 0.0}))
        out.append(('in', 'pan', {'x': _keys([(0.0, d, 'expoOut'), (B1, 0.0, 'linear')]), 'y': 0.0}))
    elif name in ('blur', 'blur_s'):
        r = (16.0 if name == 'blur' else 7.0) * s
        out.append(('out', 'gaussian_blur', {'radius': _keys([(A0, 0.0, 'easeIn'), (A1, r, 'linear')])}))
        out.append(('in', 'gaussian_blur', {'radius': _keys([(0.0, r, 'easeOut'), (B1, 0.0, 'linear')])}))
    elif name in ('flash', 'flash_s'):
        f = min(1.0, (0.9 if name == 'flash' else 0.45) * s)
        out.append(('out', 'flash', {'amount': _keys([(da - min(na, 3) / fps, 0.0, 'expoIn'), (A1, f * 0.5, 'linear')])}))
        out.append(('in', 'flash', {'amount': _keys([(0.0, f, 'expoOut'), (min(nb, 4) / fps, 0.0, 'linear')])}))
    elif name == 'shake':
        n = max(nb, 6) / fps
        out.append(('in', 'shake', {'amplitude': _keys([(0.0, 42.0 * s, 'expoOut'), (n, 0.0, 'linear')]),
                                    'rotation': _keys([(0.0, 2.2 * s, 'expoOut'), (n, 0.0, 'linear')]),
                                    'zoom': _keys([(0.0, 1.0 + 0.06 * s, 'easeOut'), (n, 1.0, 'linear')]),
                                    'frequency': 11.0, 'style': 'impact'}))
    elif name == 'rgb':
        d = 22.0 * s
        out.append(('out', 'rgb_split', {'distance': _keys([(da - min(na, 3) / fps, 0.0, 'expoIn'), (A1, d, 'linear')]), 'angle': 0.0}))
        out.append(('in', 'rgb_split', {'distance': _keys([(0.0, d, 'expoOut'), (min(nb, 5) / fps, 0.0, 'linear')]), 'angle': 0.0}))
    elif name == 'velocity':
        out.append(('out', '_speed', 1.0 + 1.4 * s))
        out.append(('in', '_speed', 1.0 + 1.4 * s))
    return out


def _clear(clip, side):
    clip['effects'] = [e for e in clip.get('effects', []) if (e.get('combo') or {}).get('side') != side]
    if (clip.get('time') or {}).get('combo_speed') == side:
        clip['time'].pop('speed', None)
        clip['time'].pop('combo_speed', None)
    mb = clip.get('motion_blur') or {}
    if mb.get('combo_' + side):
        mb.pop('combo_' + side)
        if not (mb.get('combo_in') or mb.get('combo_out')):
            prev = mb.pop('combo_prev', None)
            clip['motion_blur'] = prev if prev is not None else {'on': False}


def remove(clip_a, clip_b):
    """Kombi-Übergang am Schnitt entfernen (nur die Teile, die er geschrieben hat)"""
    if clip_a is not None:
        _clear(clip_a, 'out')
    if clip_b is not None:
        _clear(clip_b, 'in')


def _media_dur(p, clip):
    m = p['media'].get(clip.get('media')) if clip.get('kind') == 'media' else None
    return m, (m or {}).get('duration')


def _speed(p, clip, side, peak, n, fps):
    """Velocity-Rampe am Clip-Ende (A) bzw. -Anfang (B); nur wenn der Clip noch kein eigenes Tempo hat und die Quelle reicht"""
    tm = clip.setdefault('time', {})
    if anim.is_animated(tm.get('speed')) or tm.get('map') is not None or tm.get('reverse') or abs(float(tm.get('speed', 1.0)) - 1.0) > 1e-6:
        return False
    d = clip['dur']
    if side == 'out':
        spec = _keys([(0.0, 1.0, 'linear'), (max(0.0, d - n / fps), 1.0, 'expoIn'), (d, peak, 'linear')])
    else:
        spec = _keys([(0.0, peak, 'expoOut'), (min(d, n / fps), 1.0, 'linear'), (d, 1.0, 'linear')])
    m, mdur = _media_dur(p, clip)
    if m is None or m.get('kind') != 'video' or not mdur:
        return False
    old = tm.get('speed', 1.0)
    for k in range(4):                                   # Quelle zu kurz -> Spitze verkleinern
        tm['speed'] = spec
        tm['combo_speed'] = side
        if timemap.src_time(clip, d, mdur) <= mdur - 0.5 / fps:
            return True
        for kk in spec['keys']:
            if kk['v'] > 1.0:
                kk['v'] = 1.0 + (kk['v'] - 1.0) * 0.5
    tm['speed'] = old
    tm.pop('combo_speed', None)
    return False


def _cover(p, clip, side, n, fps, notes):
    """an jedem Bild des Übergangs (mit Verschlusszeit) prüfen, ob das Bild die Fläche deckt; sonst Zoom nur dort"""
    if clip.get('kind') != 'media':
        return 1.0
    from .compositor import Renderer
    m = p['media'].get(clip.get('media'))
    if not m or m.get('kind') not in ('video', 'image') or isinstance(clip.get('object3d'), dict):
        return 1.0                                      # Ton auf einer Bildspur / 3D-Objekt: nichts zu decken
    r = Renderer(p, scale=0.25)
    try:
        crop = m.get('crop')
        sw, sh = (crop[2], crop[3]) if crop else (m.get('width') or 0, m.get('height') or 0)
        if not (sw and sh):
            sw, sh = r._source_size(clip)
        mb = clip.get('motion_blur') or {}
        shut = (float(anim.value(mb.get('shutter', 180.0), 0.0)) / 360.0 / fps) if mb.get('on') else 0.0
        d = clip['dur']
        times = [d - (k + 0.5) / fps for k in range(n + 2)] if side == 'out' else [k / fps for k in range(n + 2)]
        times = [t for t in times if 0.0 <= t <= d]
        need = []
        for t in times:
            f = 1.0
            for off in ((-shut / 2, 0.0, shut / 2) if shut else (0.0,)):
                tt = min(max(t + off, 0.0), d)
                f = max(f, r.cover_factor(clip, tt, sw, sh, m))
            need.append(min(f * 1.004 if f > 1.0005 else 1.0, MAX_COVER_ZOOM))
    finally:
        r.close()
    worst = max(need) if need else 1.0
    if worst <= 1.0005:
        return 1.0
    order = sorted(zip(times, need))
    vals = [v for _, v in order]                          # zum Schnitt hin nie weniger (kein Pumpen), dann weich
    if side == 'out':
        for i in range(1, len(vals)):
            vals[i] = max(vals[i], vals[i - 1])
        pts = [(order[0][0], 1.0, 'auto')] + [(t, v, 'auto') for (t, _), v in zip(order[1:], vals[1:])] + [(d, vals[-1], 'linear')]
    else:
        for i in range(len(vals) - 2, -1, -1):
            vals[i] = max(vals[i], vals[i + 1])
        pts = [(0.0, vals[0], 'auto')] + [(t, v, 'auto') for (t, _), v in zip(order[1:-1], vals[1:-1])] + [(order[-1][0], 1.0, 'linear')]
    pts = sorted({round(t, 6): (t, v, c) for t, v, c in pts}.values())
    e = fxb.new_effect('zoom', scale=_keys(pts))
    e['combo'] = {'side': side, 'part': 'cover', 'spec': spec_of(clip, side)}
    e['name'] = 'Übergang: Randschutz'
    clip['effects'].append(e)
    notes.append('Randschutz-Zoom bis %.2fx (%s)' % (worst, 'vor' if side == 'out' else 'nach'))
    return worst


def spec_of(clip, side):
    """mit welchen Einstellungen wurde die Seite eines Clips zuletzt geschrieben (None = kein Kombi-Übergang)"""
    for e in (clip or {}).get('effects', []):
        cb = e.get('combo') or {}
        if cb.get('side') == side and cb.get('spec'):
            return cb['spec']
    return None


def apply(p, clip_a, clip_b, recipe, strength=1.0, frames=None, direction=1, fps=None, sides=('out', 'in')):
    """Kombi-Übergang am Schnitt A|B schreiben (ersetzt einen früheren an diesem Schnitt). sides: nur diese Seiten
    schreiben (z. B. wenn nur ein Clip neu ist). Gibt eine Zusammenfassung zurück."""
    if recipe not in RECIPES:
        raise ValueError('Rezept %r unbekannt (%s)' % (recipe, ', '.join(RECIPES)))
    R = RECIPES[recipe]
    fps = float(fps or p['settings']['fps'])
    s = float(strength)
    if not (0.0 < s <= 3.0):
        raise ValueError('Stärke 0..3')
    na, nb = frames or R['frames']
    na, nb = int(na), int(nb)
    if not (1 <= na <= 60 and 1 <= nb <= 60):
        raise ValueError('Bilder vor/nach dem Schnitt: 1..60')
    direction = -1 if direction in (-1, 'left', 'links') else 1
    spec = [recipe, round(s, 4), na, nb, direction]
    if 'out' not in sides:
        clip_a = None
    if 'in' not in sides:
        clip_b_w = None
    else:
        clip_b_w = clip_b
    if clip_a is not None:
        na = min(na, max(1, int(clip_a['dur'] * fps * 0.6)))
    nb = min(nb, max(1, int(clip_b['dur'] * fps * 0.6)))
    clip_b = clip_b_w
    remove(clip_a, clip_b)
    notes = []
    da = clip_a['dur'] if clip_a is not None else 0.0
    db = clip_b['dur'] if clip_b is not None else 1.0
    for part in R['parts']:
        for side, kind, params in _parts(part, s, na, nb, fps, da, db, direction):
            clip = clip_a if side == 'out' else clip_b
            if clip is None:
                continue
            if kind == '_speed':
                ok = _speed(p, clip, side, params, na if side == 'out' else nb, fps)
                if not ok:
                    notes.append('Velocity %s übersprungen (eigenes Tempo oder Quelle zu kurz)' % ('vor' if side == 'out' else 'nach'))
                continue
            e = fxb.new_effect(kind, **params)
            e['combo'] = {'side': side, 'part': part, 'recipe': recipe, 'spec': spec}
            e['name'] = 'Übergang: ' + R['label']
            clip.setdefault('effects', []).append(e)
    if R['mb']:
        for side, clip in (('out', clip_a), ('in', clip_b)):
            if clip is None:
                continue
            mb = clip.get('motion_blur') or {'on': False}
            if not (mb.get('combo_in') or mb.get('combo_out')):
                prev = copy.deepcopy(mb)
            else:
                prev = mb.get('combo_prev')
            new = {'on': True, 'shutter': max(300.0, float(mb.get('shutter', 0.0) if mb.get('on') else 0.0)),
                   'samples': max(16, int(mb.get('samples', 0) or 0)), 'content': bool(mb.get('content', False)) if mb.get('on') else False,
                   'combo_prev': prev}
            for k in mb:
                if k.startswith('combo_') and k != 'combo_prev':
                    new[k] = True
            new['combo_' + side] = True
            clip['motion_blur'] = new
    cov = [1.0]
    if clip_a is not None:
        cov.append(_cover(p, clip_a, 'out', na, fps, notes))
    if clip_b is not None:
        cov.append(_cover(p, clip_b, 'in', nb, fps, notes))
    return {'recipe': recipe, 'label': R['label'], 'frames': [na, nb], 'strength': s, 'cover_zoom': round(max(cov), 3), 'notes': notes}


def at_cut(p, clip_b_id):
    """(Spur, Clip A, Clip B) am Schnitt vor Clip B (A = Clip derselben Spur, der dort endet)"""
    tr, b = model.find_clip(p, clip_b_id)
    a = None
    for c in tr['clips']:
        if c is not b and abs(model.clip_end(c) - b['start']) < 0.5 / float(p['settings']['fps']):
            a = c
    return tr, a, b


def describe(clip_a, clip_b):
    """welcher Kombi-Übergang liegt an diesem Schnitt (für Oberfläche/Bauplan)"""
    for c, side in ((clip_b, 'in'), (clip_a, 'out')):
        for e in (c or {}).get('effects', []):
            cb = e.get('combo') or {}
            if cb.get('side') == side and cb.get('recipe'):
                return cb['recipe']
    return None
