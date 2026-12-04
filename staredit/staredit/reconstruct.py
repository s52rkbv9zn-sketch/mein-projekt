"""Vorlagen-Nachbau als bearbeitbares Projekt.

Die Bild-für-Bild-Messung einer Vorlage (analysis/transfer.py -> transfer.json) wird hier in ganz normale
Timeline-Objekte übersetzt: je Aspekt eine Effekt-Ebene, je Szene (oder je Effekt-Moment) ein Block mit Keyframes
(Effekte siehe effects/reference.py). Dazu kommt die Vorlage selbst als ausgeblendete, gesperrte Spur (Vergleich).

    Vorlage (Original)        ausgeblendet, nur zum Vergleichen
    Vorlage · Licht & Farbe   je Szene ein Block   ref_tone
    Vorlage · Glitch          je Effekt-Moment     ref_glitch, ref_rgb, ref_flat (ref_flash bei Presets)
    Vorlage · Unschärfe       je Szene ein Block   ref_blur
    Vorlage · Balken          je Effekt-Moment     ref_bars
    Vorlage · Kamera          je Szene ein Block   ref_camera
    (darunter die eigenen Clips: Szene 1, Szene 2, …)

Danach ist alles in der Timeline sichtbar und änderbar (Keyframes, Kurven, Parameter, Blöcke, Ebenen aus/an); die
eigenen Clips darunter lassen sich austauschen, ohne dass der Nachbau verloren geht (die Farbe wird je Szene neu
gemessen). Keyframes werden ausgedünnt, aber nur so weit, dass das Ergebnis praktisch gleich bleibt
(Kamera: höchstens 0,02 % der Bildbreite Abweichung, Licht: 0,2 L)."""
import os

import numpy as np

from .effects import base as fxb
from . import model
from .reftransfer import scene_camera

PARTS = ('camera', 'bars', 'blur', 'glitch', 'tone')
TRACK_NAMES = {'source': 'Vorlage (Original)', 'camera': 'Vorlage · Kamera', 'bars': 'Vorlage · Balken',
               'blur': 'Vorlage · Unschärfe', 'glitch': 'Vorlage · Glitch', 'tone': 'Vorlage · Licht & Farbe'}
HOLD_EPS = 1e-4          # Halte-Keys minimal vor die Bildzeit legen (Rundung der Zeit trifft sonst das Bild davor)
GLITCH_NAMES = {'streifen': 'Streifen', 'welle': 'Welle', 'teilung': 'Teilung'}


# ------------------------------------------------------------------------------------------ Keyframes ausdünnen
def _rdp(ts, vs, tol):
    """Ramer-Douglas-Peucker: Punkte, die eine stückweise lineare Kurve mit höchstens tol Abweichung braucht"""
    n = len(vs)
    if n <= 2:
        return list(range(n))
    keep = {0, n - 1}
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        seg = ts[a + 1:b]
        lin = vs[a] + (vs[b] - vs[a]) * (seg - ts[a]) / max(ts[b] - ts[a], 1e-12)
        err = np.abs(vs[a + 1:b] - lin)
        j = int(np.argmax(err))
        if err[j] > tol:
            m = a + 1 + j
            keep.add(m)
            stack += [(a, m), (m, b)]
    return sorted(keep)


def linear_keys(ts, vs, tol, nd=6):
    """gleitende Werte (Kamera): lineare Keys, nur so viele wie für tol nötig; konstant -> einfache Zahl"""
    ts, vs = np.asarray(ts, np.float64), np.asarray(vs, np.float64)
    if len(vs) == 0:
        return 0.0
    if np.all(np.abs(vs - vs[0]) <= tol):
        return round(float(vs[0]), nd)
    return {'keys': [{'t': round(float(ts[i]), 6), 'v': round(float(vs[i]), nd), 'i': 'linear'} for i in _rdp(ts, vs, tol)]}


def _same(a, b, tol):
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= (tol or 0.0)
    return a == b


def _rnd(v, nd):
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, (int, float, np.floating)):
        return round(float(v), nd)
    return v


CAM_CHANNELS = (('x', 2e-4, 6), ('y', 2e-4, 6), ('zoom', 2e-4, 6), ('rotation', 0.01, 4))


def curve_camera_keys(ts, P):
    """Kamera einer Szene wie in Video Star: gemeinsame Keyframe-Zeiten für x, y, Zoom, Drehung mit Kurven
    (curvefit). Nur wenn das weniger Keyframes braucht als die lineare Ausdünnung und genauso genau ist."""
    from . import curvefit
    if len(ts) < 4:
        return {}
    tols = [c[1] for c in CAM_CHANNELS]
    try:
        idx, cur = curvefit.fit_keys(ts, [P[:, j] for j in range(4)], tols)
    except Exception:
        return {}
    out, n_lin = {}, 0
    for j, (name, tol, nd) in enumerate(CAM_CHANNELS):
        lin = linear_keys(ts, P[:, j], tol, nd)
        n_lin += len(lin['keys']) if isinstance(lin, dict) else 1
        spec = curvefit.to_keys(ts, P[:, j], idx, cur[j], nd)
        if curvefit.max_error(ts, P[:, j], spec) > tol * 1.05:
            return {}
        if not isinstance(lin, dict):
            spec = lin                                   # bleibt stehen: fester Wert
        out[name] = spec
    n_cur = sum(len(v['keys']) if isinstance(v, dict) else 1 for v in out.values())
    return out if n_cur < n_lin else {}


def hold_keys(ts, vs, tol=0.0, nd=4):
    """Werte je Bild (Licht, Unschärfe, Glitch): Halte-Keys – ein Wert gilt bis zum nächsten Key, Blitze und
    Schwarzbilder bleiben bildgenau. Gleiche Werte hintereinander werden zusammengefasst."""
    keys = []
    for t, v in zip(ts, vs):
        v = _rnd(v, nd)
        if keys and _same(v, keys[-1]['v'], tol):
            continue
        keys.append({'t': round(max(0.0, float(t) - (HOLD_EPS if t > 0 else 0.0)), 6), 'v': v, 'i': 'hold'})
    if not keys:
        return None
    if len(keys) == 1:
        return keys[0]['v']
    return {'keys': keys}


# ------------------------------------------------------------------------------------------ Spuren bauen
def _adjust_clip(start, dur, name, effects, **extra):
    c = model.new_clip(None, round(start, 6), round(dur, 6), kind='adjust', name=name)
    c['effects'] = effects
    c.update(extra)
    return c


def _track(part, clips, **extra):
    t = model.new_track('video' if part == 'source' else 'adjust', TRACK_NAMES[part])
    t['ref_part'] = part
    t['ai_role'] = 'ref_' + part
    t['clips'] = clips
    t.update(extra)
    return t


def ref_tracks(p):
    return {t['ref_part']: t for t in p['tracks'] if t.get('ref_part')}


def remove_tracks(p):
    p['tracks'] = [t for t in p['tracks'] if not t.get('ref_part')]


def _runs(flags):
    """zusammenhängende Bereiche [a, b) mit flags[i] wahr"""
    out, i, n = [], 0, len(flags)
    while i < n:
        if flags[i]:
            j = i
            while j < n and flags[j]:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


def build_tracks(p, prof, reference=None, parts=PARTS, shutter=0.75, learned=None, curves=True):
    """Spuren des Vorlagen-Nachbaus aus einem Übertragungsprofil anlegen (vorhandene Vorlagen-Spuren werden ersetzt).
    reference: Medien-ID der Vorlage (für die Vergleichsspur). learned: Startwerte aus früheren Abgleichen
    (calibrate.learned_defaults: darken_offset, blur_gain). Gibt eine kurze Zusammenfassung zurück."""
    learned = learned or {}
    blur_gain = float(learned.get('blur_gain', 1.0))
    from .calibrate import DARKEN_RANGE
    darken0 = float(np.clip(2.0 + float(learned.get('darken_offset', 0.0)), *DARKEN_RANGE))
    fps = float(prof['fps'])
    n = int(prof['n'])
    b = [int(x) for x in prof['bounds']]
    W, H = p['settings']['width'], p['settings']['height']
    h = H / float(W)
    dark = prof['dark']
    fx = prof.get('fx') or [0.0] * n
    bars = {int(k): v for k, v in (prof.get('bars') or {}).items()}
    circles = {int(k): v for k, v in (prof.get('circles') or {}).items()}
    glitch = {int(k): v for k, v in (prof.get('glitch') or {}).items()}
    strips = {int(k): v for k, v in (prof.get('strips') or {}).items()}
    kinds = {int(k): v for k, v in (prof.get('blur_kind') or {}).items()}
    echo = {int(k): v for k, v in (prof.get('echo') or {}).items()}
    rgb = prof.get('rgb') or [[0.0, 0.0]] * n
    flat = prof.get('flat') or [False] * n
    ref_w = float((prof.get('size') or [256, 256])[0])
    cam = np.array(prof['cam'])
    tone = np.array(prof['tone'], np.float64)
    rel = np.array(prof['rel'], np.float64)
    scenes = list(zip(b[:-1], b[1:]))
    remove_tracks(p)
    made = {}
    new_tracks = []

    if 'camera' in parts:
        clips = []
        for k, (a0, a1) in enumerate(scenes):
            path, cov = scene_camera(cam[a0:a1], h)
            if not path:
                path, cov = [(0.0, 0.0, 1.0, 0.0)] * (a1 - a0), 1.0
            ts = np.arange(a1 - a0) / fps
            P = np.array(path, np.float64)
            prm = curve_camera_keys(ts, P) if curves else {}
            for j, (name, tol, nd) in enumerate(CAM_CHANNELS):
                v = prm.get(name) or linear_keys(ts, P[:, j], tol, nd)
                if isinstance(v, dict) and len(P) >= 2:
                    # über das letzte Bild hinaus weiterlaufen (60 fps: kein Stehenbleiben vor dem Schnitt)
                    v['keys'].append({'t': round((a1 - a0) / fps, 6), 'v': round(float(2 * P[-1, j] - P[-2, j]), nd), 'i': 'linear'})
                prm[name] = v
            e = fxb.new_effect('ref_camera', cover=round(float(cov), 5), shutter=shutter, **prm)
            clips.append(_adjust_clip(a0 / fps, (a1 - a0) / fps, 'Szene %d' % (k + 1), [e], ref_scene=k))
        new_tracks.append(_track('camera', clips))
        made['camera'] = len(clips)

    if 'bars' in parts:
        clips = []
        for a, z in _runs([i in bars or i in circles or i in strips for i in range(n)]):
            ts = (np.arange(a, z) - a) / fps
            effs, names = [], []
            if any(i in strips for i in range(a, z)):
                effs.append(fxb.new_effect('ref_strips', strips=hold_keys(ts, [strips.get(i) for i in range(a, z)]),
                                           step=round(1.0 / fps, 6)))
                names.append('3D-Streifen')
            if any(i in bars or i in circles for i in range(a, z)):
                prm = {'grid': hold_keys(ts, [bars.get(i) for i in range(a, z)])}
                if any(i in circles for i in range(a, z)):
                    prm['circle'] = hold_keys(ts, [circles.get(i) for i in range(a, z)])
                effs.append(fxb.new_effect('ref_bars', **prm))
                names.append('Kreis' if not any(i in bars for i in range(a, z)) else 'Balken')
            clips.append(_adjust_clip(a / fps, (z - a) / fps, ' + '.join(names), effs))
        new_tracks.append(_track('bars', clips))
        made['bars'] = len(clips)

    if 'blur' in parts:
        clips = []
        for k, (a0, a1) in enumerate(scenes):
            ts = (np.arange(a0, a1) - a0) / fps
            rx = [1.0 if dark[i] else _gain(float(rel[i][0]), blur_gain) for i in range(a0, a1)]
            ry = [1.0 if dark[i] else _gain(float(rel[i][1]), blur_gain) for i in range(a0, a1)]
            if min(min(rx), min(ry)) >= 0.9:
                continue                                       # Szene ohne Unschärfe: kein Block nötig
            prm = {'rel_x': hold_keys(ts, rx, 0.004, 3), 'rel_y': hold_keys(ts, ry, 0.004, 3)}
            if any(i in kinds for i in range(a0, a1)):
                kv = [kinds.get(i) or ['gauss', 0.0, 0.5, 0.5, -1.0, 0.0] for i in range(a0, a1)]
                kv = [list(v) + [-1.0, 0.0][len(v) - 4:] if len(v) < 6 else v for v in kv]
                prm['kind'] = hold_keys(ts, [v[0] for v in kv])
                for j, name in ((1, 'angle'), (2, 'cx'), (3, 'cy'), (4, 'length'), (5, 'soft')):
                    prm[name] = hold_keys(ts, [float(v[j]) for v in kv], 0.0, 4)
            e = fxb.new_effect('ref_blur', **prm)
            clips.append(_adjust_clip(a0 / fps, (a1 - a0) / fps, 'Szene %d' % (k + 1), [e], ref_scene=k))
        new_tracks.append(_track('blur', clips))
        made['blur'] = len(clips)

    if 'glitch' in parts:
        clips = []
        has_rgb = [abs(rgb[i][0]) + abs(rgb[i][1]) > 0 for i in range(n)]
        has_flat = [bool(flat[i]) and not dark[i] for i in range(n)]
        for a, z in _runs([i in glitch or has_rgb[i] or has_flat[i] or i in echo for i in range(n)]):
            ts = (np.arange(a, z) - a) / fps
            effs, names = [], []
            if any(i in echo for i in range(a, z)):
                # Zoom-Echo läuft flüssig (lineare Keys); ein Bild nach dem Echo ist die Kopie wieder deckungsgleich
                ev = [echo.get(i) or [1.0, 0.0, 0.0, 0.0] for i in range(a, z)]
                ts_e = list(ts)
                last = max(i for i in range(a, z) if i in echo)
                if last + 1 >= z:
                    ts_e.append((z - a) / fps)
                    ev.append([1.0, 0.0, 0.0, ev[-1][3]])
                prm = {}
                for j, (name, tol) in enumerate((('zoom', 1e-4), ('dx', 1e-4), ('dy', 1e-4), ('opacity', 1e-3))):
                    prm[name] = linear_keys(np.array(ts_e), np.array([float(v[j]) for v in ev]), tol, 5)
                effs.append(fxb.new_effect('ref_echo', **prm))
                names.append('Echo')
            if any(i in glitch for i in range(a, z)):
                effs.append(fxb.new_effect('ref_glitch', pattern=hold_keys(ts, [glitch.get(i) for i in range(a, z)])))
                names += sorted({GLITCH_NAMES.get((glitch.get(i) or {}).get('kind'), 'Glitch') for i in range(a, z) if i in glitch})
            if any(has_rgb[a:z]):
                effs.append(fxb.new_effect('ref_rgb', dx=hold_keys(ts, [rgb[i][0] / ref_w for i in range(a, z)], 0, 5),
                                           dy=hold_keys(ts, [rgb[i][1] / ref_w for i in range(a, z)], 0, 5)))
                names.append('RGB')
            if any(has_flat[a:z]):
                effs.append(fxb.new_effect('ref_flat', on=hold_keys(ts, has_flat[a:z])))
                names.append('Auflösen')
            clips.append(_adjust_clip(a / fps, (z - a) / fps, ' + '.join(names), effs))
        new_tracks.append(_track('glitch', clips))
        made['glitch'] = len(clips)

    if 'tone' in parts:
        from .effects.reference import TONE_KEYS
        clips = []
        tol = [0.2] * 5 + [0.1] * 4
        for k, (a0, a1) in enumerate(scenes):
            ts = (np.arange(a0, a1) - a0) / fps
            ok = [i for i in range(a0, a1) if not dark[i] and fx[i] < 0.5 and i not in bars and i not in glitch
                  and i not in circles]
            mid = (a0 + a1 - 1) / 2.0
            rep = min(ok, key=lambda i: abs(i - mid)) if ok else None
            prm = {name: hold_keys(ts, tone[a0:a1, j], tol[j], 3) for j, name in enumerate(TONE_KEYS)}
            prm['fx'] = hold_keys(ts, [float(v) for v in fx[a0:a1]], 0.001, 3)
            prm['dark'] = hold_keys(ts, [bool(d) for d in dark[a0:a1]])
            prm['measure_t'] = round((rep - a0) / fps, 6) if rep is not None else -1.0
            if abs(darken0 - 2.0) > 0.05:
                prm['darken'] = round(darken0, 2)
            clips.append(_adjust_clip(a0 / fps, (a1 - a0) / fps, 'Szene %d' % (k + 1), [fxb.new_effect('ref_tone', **prm)],
                                      ref_scene=k))
        new_tracks.append(_track('tone', clips))
        made['tone'] = len(clips)

    order = {'camera': 0, 'bars': 1, 'blur': 2, 'glitch': 3, 'tone': 4}
    new_tracks.sort(key=lambda t: order[t['ref_part']])
    p['tracks'] += new_tracks
    if reference and reference in p['media']:
        src = model.new_clip(reference, 0.0, round(n / fps, 6), 0.0, name='Vorlage')
        src['audio']['mute'] = True
        p['tracks'].append(_track('source', [src], visible=False, locked=True, muted=True))
    p['reference'] = {'media': reference, 'fps': fps, 'frames': n, 'bounds': b,
                      'cuts': [round(x / fps, 6) for x in b[1:-1]], 'profile': 'transfer.json', 'parts': list(parts),
                      # angewandte Startwerte (der Abgleich lernt daraus den Gesamtwert, nicht nur seine Nachbesserung)
                      'learned': {'darken_offset': round(darken0 - 2.0, 3), 'blur_gain': round(blur_gain, 4)}}
    p['transfer'] = {'file': 'transfer.json', 'mode': 'tracks'}
    return {'scenes': len(scenes), 'blocks': made,
            'keyframes': sum(count_keys(c) for t in new_tracks for c in t['clips'])}


def _gain(v, g):
    """gelernte Unschärfe-Stärke: nur echte Unschärfe-Bilder verändern"""
    return v if v >= 0.95 or abs(g - 1.0) < 1e-3 else float(np.clip(v * g, 0.02, 0.97))


def count_keys(clip):
    n = 0
    for e in clip.get('effects', []):
        for v in e.get('params', {}).values():
            if isinstance(v, dict) and 'keys' in v:
                n += len(v['keys'])
    return n


def convert_project(session):
    """älteres Projekt (Vorlage als versteckter Filter) in bearbeitbare Vorlagen-Spuren umwandeln"""
    import json
    import os
    p = session.p
    cfg = p.get('transfer') or {}
    if not cfg.get('file'):
        raise ValueError('Projekt hat keinen Vorlagen-Nachbau (transfer.json fehlt)')
    path = cfg['file'] if os.path.isabs(cfg['file']) else os.path.join(session.dir, cfg['file'])
    with open(path, encoding='utf-8') as f:
        prof = json.load(f)
    ref = (p.get('ai') or {}).get('reference') or next((m for m, v in p['media'].items() if v.get('role') == 'reference'), None)
    res = {}

    def fn(pp):
        res.update(build_tracks(pp, prof, reference=ref))
        return ['Vorlagen-Spuren angelegt']
    session.bulk('Vorlage als Spuren', fn)
    return res


# ------------------------------------------------------------------------------------------ Übergänge als Objekte
# Ein Übergang = die Bilder um einen Schnitt auf allen Vorlagen-Ebenen (Kamera, Unschärfe, Glitch, Balken, Blitz).
# Er lässt sich ansehen, als Preset in die Effektbibliothek speichern und an jedem Schnitt wieder einsetzen – das
# Einsetzen schreibt ganz normale Keyframes und Blöcke in die Ebenen (danach von Hand änderbar).
from . import anim  # noqa: E402

IDENT = (0.0, 0.0, 1.0, 0.0)


def _fps(p):
    ref = p.get('reference') or {}
    return float(ref.get('fps') or p['settings']['fps'])


def cut_list(p):
    """Schnitte des Projekts (Sekunden): aus dem Vorlagen-Nachbau, sonst die Clip-Anfänge der Haupt-Videospur"""
    ref = p.get('reference') or {}
    if ref.get('cuts'):
        return [float(c) for c in ref['cuts']]
    vt = next((t for t in p['tracks'] if t.get('ai_role') == 'video'), None) or next(
        (t for t in p['tracks'] if t['kind'] == 'video' and t['clips'] and not t.get('ref_part')), None)
    if not vt:
        return []
    starts = sorted(c['start'] for c in vt['clips'])
    return [s for s in starts if s > 1e-6]


def nearest_cut(p, T, tol=0.25):
    cuts = cut_list(p)
    if not cuts:
        raise ValueError('Projekt hat keine Schnitte')
    c = min(cuts, key=lambda x: abs(x - T))
    if abs(c - T) > tol:
        raise ValueError('kein Schnitt bei %.2f s (nächster: %.2f s)' % (T, c))
    return c


def _active_clip(track, T):
    for c in track['clips']:
        if c.get('visible', True) and model.active(c, T):
            return c
    return None


def _eff(clip, typ):
    return next((e for e in clip.get('effects', []) if e['type'] == typ and e.get('on', True)), None) if clip else None


def _pv(e, name, t, default=None):
    if e is None:
        return default
    return anim.value(e['params'].get(name, fxb.defaults(e['type'])[name]), t)


def frame_state(p, T):
    """Werte aller Vorlagen-Ebenen zur Zeit T"""
    tr = ref_tracks(p)
    st = {'cam': IDENT, 'cover': 1.0, 'rel': [1.0, 1.0], 'glitch': None, 'rgb': [0.0, 0.0], 'flat': False, 'bars': None,
          'circle': None, 'dark': False, 'fx': 0.0, 'L': None, 'dL': 0.0, 'kind': None, 'strips': None, 'echo': None}
    if 'camera' in tr:
        c = _active_clip(tr['camera'], T)
        e = _eff(c, 'ref_camera')
        if e:
            t = T - c['start']
            st['cam'] = tuple(float(_pv(e, k, t)) for k in ('x', 'y', 'zoom', 'rotation'))
            st['cover'] = float(_pv(e, 'cover', t))
    if 'blur' in tr:
        c = _active_clip(tr['blur'], T)
        e = _eff(c, 'ref_blur')
        if e:
            t = T - c['start']
            st['rel'] = [float(_pv(e, 'rel_x', t)), float(_pv(e, 'rel_y', t))]
            kd = _pv(e, 'kind', t, 'gauss')
            if kd and kd != 'gauss':
                st['kind'] = [kd] + [round(float(_pv(e, k, t)), 4) for k in ('angle', 'cx', 'cy', 'length', 'soft')]
    if 'glitch' in tr:
        c = _active_clip(tr['glitch'], T)
        if c:
            t = T - c['start']
            st['glitch'] = _pv(_eff(c, 'ref_glitch'), 'pattern', t)
            e = _eff(c, 'ref_rgb')
            st['rgb'] = [float(_pv(e, 'dx', t, 0.0)), float(_pv(e, 'dy', t, 0.0))]
            st['flat'] = bool(_pv(_eff(c, 'ref_flat'), 'on', t, False))
            e = _eff(c, 'ref_echo')
            if e:
                ev = [float(_pv(e, k, t)) for k in ('zoom', 'dx', 'dy', 'opacity')]
                if ev[3] > 1e-3 and (abs(ev[0] - 1) > 1e-3 or abs(ev[1]) + abs(ev[2]) > 1e-4):
                    st['echo'] = [round(v, 4) for v in ev]
            e = _eff(c, 'ref_flash')
            if e:
                st['dL'] = float(_pv(e, 'dL', t))
                st['dark'] = bool(_pv(e, 'dark', t))
    if 'bars' in tr:
        c = _active_clip(tr['bars'], T)
        if c:
            st['bars'] = _pv(_eff(c, 'ref_bars'), 'grid', T - c['start'])
            st['strips'] = _pv(_eff(c, 'ref_strips'), 'strips', T - c['start'])
            e = _eff(c, 'ref_bars')
            if e and 'circle' in e['params']:
                st['circle'] = _pv(e, 'circle', T - c['start'])
    if 'tone' in tr:
        c = _active_clip(tr['tone'], T)
        e = _eff(c, 'ref_tone')
        if e:
            t = T - c['start']
            st['fx'] = float(_pv(e, 'fx', t))
            st['dark'] = st['dark'] or bool(_pv(e, 'dark', t))
            st['L'] = float(_pv(e, 'L_mid', t))
    return st


def _labels(frames):
    lab = []
    mv = max([abs(f['cam'][0]) + abs(f['cam'][1]) for f in frames] or [0])
    zm = max([abs(np.log(max(f['cam'][2], 1e-3))) for f in frames] or [0])
    if mv > 0.04:
        lab.append('Wischer')
    if zm > 0.025:
        lab.append('Zoom-Stoß')
    if max([abs(f['cam'][3]) for f in frames] or [0]) > 2:
        lab.append('Drehung')
    if any(f['dL'] > 15 for f in frames):
        lab.append('Blitz')
    if any(f['dark'] for f in frames):
        lab.append('Schwarzbild')
    if any(f.get('bars') for f in frames):
        lab.append('geteilt')
    if any(f.get('circle') for f in frames):
        lab.append('Kreis')
    if min([min(f['rel']) for f in frames] or [1]) < 0.6:
        lab.append('Unschärfe')
    if any(abs(f['rgb'][0]) + abs(f['rgb'][1]) > 0 for f in frames):
        lab.append('Glitch')
    for kind, label in (('streifen', 'Streifen'), ('welle', 'Welle'), ('teilung', 'Teilung')):
        if any((f.get('glitch') or {}).get('kind') == kind for f in frames):
            lab.append(label)
    from .transfer_presets import extra_labels
    return lab + extra_labels(frames)


def _active(st, prev_cam):
    d = [st['cam'][0] - prev_cam[0], st['cam'][1] - prev_cam[1], np.log(max(st['cam'][2], 1e-3) / max(prev_cam[2], 1e-3)),
         st['cam'][3] - prev_cam[3]]
    move = abs(d[0]) + abs(d[1]) + abs(d[2]) + abs(d[3]) / 50.0
    return (move > 0.006 or min(st['rel']) < 0.85 or st['dark'] or st['fx'] >= 0.5 or abs(st['dL']) > 15 or st['bars']
            or abs(st['rgb'][0]) + abs(st['rgb'][1]) > 0 or st['glitch'] or st['flat'] or st.get('circle')
            or st.get('strips') or st.get('echo'))


def transition_at(p, cut, max_side=8):
    """der Übergang an einem Schnitt: Bilder davor/danach mit ihren Werten (Format der Effektbibliothek)"""
    fps = _fps(p)
    ci = int(round(cut * fps))
    states = {d: frame_state(p, (ci + d) / fps) for d in range(-max_side - 1, max_side + 1)}
    cuts = cut_list(p)
    prev_cut = max([c for c in cuts if c < cut - 1e-6] or [0.0])
    next_cut = min([c for c in cuts if c > cut + 1e-6] or [cut + 3600.0])
    lo_lim, hi_lim = int(round(prev_cut * fps)) - ci, int(round(next_cut * fps)) - ci

    def act(d):
        if d < lo_lim or d >= hi_lim or d not in states:
            return False
        prev = states.get(d - 1)
        return bool(_active(states[d], prev['cam'] if (prev and d != 0) else IDENT))
    lo = 0
    while lo - 1 >= max(lo_lim, -max_side) and (act(lo - 1) or act(lo - 2)):
        lo -= 1
    hi = 0
    while hi < min(hi_lim, max_side) and (act(hi) or act(hi + 1)):
        hi += 1
    lo, hi = max(min(lo, -2), lo_lim), min(max(hi, 2), hi_lim)
    # Helligkeit der Szenen ohne Effektbilder (für den relativen Blitz)
    base = {}
    for side, rng_ in (('a', range(lo_lim, 0)), ('b', range(0, min(hi_lim, 30)))):
        Ls = [frame_state(p, (ci + d) / fps) for d in list(rng_)[-30:]] if side == 'a' else [frame_state(p, (ci + d) / fps) for d in rng_]
        vals = [s['L'] for s in Ls if s['L'] is not None and s['fx'] < 0.5 and not s['dark']]
        base[side] = float(np.median(vals)) if vals else None
    frames = []
    for d in range(lo, hi):
        st = states.get(d) or frame_state(p, (ci + d) / fps)
        pv = states.get(d - 1) or frame_state(p, (ci + d - 1) / fps)
        if d == 0 or d == lo:
            inc = [0.0, 0.0, 1.0, 0.0]
        else:
            inc = [st['cam'][0] - pv['cam'][0], st['cam'][1] - pv['cam'][1], st['cam'][2] / max(pv['cam'][2], 1e-6),
                   st['cam'][3] - pv['cam'][3]]
        b0 = base['a' if d < 0 else 'b']
        dL = st['dL']
        if st['fx'] >= 0.5 and st['L'] is not None and b0 is not None:
            dL = st['L'] - b0
        frames.append({'d': d, 'cam': [round(float(v), 5) for v in inc], 'rel': [round(float(v), 3) for v in st['rel']],
                       'dark': bool(st['dark']), 'dL': round(float(dL), 2), 'bars': st['bars'], 'circle': st.get('circle'),
                       'rgb': [round(float(st['rgb'][0]) * 256.0, 2), round(float(st['rgb'][1]) * 256.0, 2)],
                       'glitch': st['glitch'], 'flat': bool(st['flat']), 'kind': st.get('kind'), 'strips': st.get('strips'),
                       'echo': st.get('echo')})
    return {'cut': cut, 'fps': fps, 'size': [256, 256], 'frames': frames, 'labels': _labels(frames)}


def save_transition(lib_root, p, cut, name):
    """Übergang an einem Schnitt als Preset in die Effektbibliothek"""
    from . import transfer_presets as tp
    tr = transition_at(p, cut)
    pre = {'name': name, 'labels': tr['labels'] or ['harter Schnitt'], 'fps': tr['fps'], 'size': tr['size'], 'frames': tr['frames'],
           'source_cut': int(round(cut * tr['fps'])), 'from': 'timeline'}
    tp.save(lib_root, [pre])
    return {'name': name, 'labels': pre['labels'], 'frames': len(pre['frames'])}


def _ensure_track(p, part):
    tr = ref_tracks(p)
    if part in tr:
        return tr[part]
    t = _track(part, [])
    order = ['camera', 'bars', 'blur', 'glitch', 'tone']
    # über allen eigenen Ebenen, in der festen Reihenfolge der Vorlagen-Ebenen
    idx = len(p['tracks'])
    for j, other in enumerate(p['tracks']):
        if other.get('ref_part') == 'source' or (other.get('ref_part') in order and order.index(other['ref_part']) > order.index(part)):
            idx = j
            break
    p['tracks'].insert(idx, t)
    return t


def _segment_clip(track, a, b, name, effect_type, video_clip=None):
    """Block der Ebene, der [a, b) abdeckt – vorhandener Block (falls er die Zeit enthält) oder ein neuer"""
    for c in track['clips']:
        if c['start'] - model.EDGE <= a and b <= model.clip_end(c) + model.EDGE:
            if not _eff(c, effect_type):
                c['effects'].append(fxb.new_effect(effect_type))
            return c
    c = _adjust_clip(a, b - a, name, [fxb.new_effect(effect_type)])
    track['clips'].append(c)
    track['clips'].sort(key=lambda x: x['start'])
    return c


def _video_span(p, T):
    """Anfang/Ende des eigenen Clips, der bei T läuft (Haupt-Videospur)"""
    for t in p['tracks']:
        if t['kind'] != 'video' or t.get('ref_part'):
            continue
        for c in t['clips']:
            if model.active(c, T):
                return c['start'], model.clip_end(c)
    return None


def _set_samples(e, name, ts, vals, mode, tol, nd, fps, block_dur):
    """Werte eines Parameters für die Bilder ts (Blockzeit) durch neue Werte je Bild ersetzen; davor und danach bleibt
    der bisherige Verlauf (Halte-Werte springen nach dem letzten Bild auf den alten Wert zurück)"""
    spec = e['params'].get(name, fxb.defaults(e['type'])[name])
    t_lo, t_hi = float(ts[0]), float(ts[-1])
    t_back = t_hi + 1.0 / fps - HOLD_EPS
    old_after = anim.value(spec, t_back + HOLD_EPS)
    if anim.is_animated(spec):
        keep_before = [k for k in spec['keys'] if k['t'] < t_lo - 1e-6]
        keep_after = [k for k in spec['keys'] if k['t'] > t_hi + 1e-6]
    else:
        keep_before = [{'t': 0.0, 'v': spec, 'i': 'hold' if mode == 'hold' else 'linear'}] if t_lo > 1e-6 else []
        keep_after = []
    new = linear_keys(ts, vals, tol, nd) if mode == 'linear' else hold_keys(ts, vals, tol, nd)
    new_keys = new['keys'] if anim.is_animated(new) else [{'t': round(t_lo, 6), 'v': new, 'i': mode}]
    if mode == 'linear' and len(new_keys) == 1 and len(ts) > 1:
        new_keys.append({'t': round(t_hi, 6), 'v': new_keys[0]['v'], 'i': 'linear'})
    if mode == 'hold' and t_back < block_dur - 1e-6 and not any(abs(k['t'] - t_back) < 2e-4 for k in keep_after):
        keep_after.insert(0, {'t': round(t_back, 6), 'v': old_after, 'i': 'hold'})
    if keep_before and keep_before[-1].get('i') == 'hold' and mode == 'linear':
        keep_before[-1] = dict(keep_before[-1], i='linear')
    keys = keep_before + new_keys + keep_after
    e['params'][name] = {'keys': keys} if len(keys) > 1 else keys[0]['v']


def apply_transition(p, cut, preset, strength=1.0):
    """Übergangs-Preset am Schnitt einsetzen: schreibt Kamera-Keyframes (auf die vorhandene Bewegung gerechnet),
    Unschärfe je Bild und Blöcke für Glitch, Balken und Blitz in die Vorlagen-Ebenen"""
    from .reftransfer import smooth_path, _cover, _sim, MAX_PREZOOM
    fps = float(preset.get('fps', 30))
    W, H = p['settings']['width'], p['settings']['height']
    h = H / float(W)
    fr = preset['frames']
    s = float(strength)
    pre = [f for f in fr if f['d'] < 0]
    post = [f for f in fr if f['d'] >= 0]
    span = _video_span(p, cut) or (cut, cut + max(1, len(post)) / fps)
    span_a = _video_span(p, cut - 0.5 / fps) or (cut - max(1, len(pre)) / fps, cut)
    out = {'frames': len(fr)}
    # ---- Kamera: Bahn je Seite (wie in der Vorlage geglättet) auf die vorhandene Bewegung rechnen
    cam_tr = _ensure_track(p, 'camera')
    for side, ff in (('a', pre), ('b', post)):
        blk = span_a if side == 'a' else (cut, span[1])
        if not ff or blk[1] - blk[0] <= 1e-6:
            continue
        c = _segment_clip(cam_tr, blk[0], blk[1], 'Übergang', 'ref_camera')
        ff = [f for f in ff if c['start'] - model.EDGE <= cut + f['d'] / fps < model.clip_end(c) - model.EDGE]
        if not ff:
            continue
        path = smooth_path([list(f['cam']) + [0.0] for f in ff])
        path = [(x * s, y * s, z ** s, r * s) for x, y, z, r in path]
        k_need = max(_cover(_sim(*v, h), h) for v in path)
        e = _eff(c, 'ref_camera')
        ts = np.array([(cut + f['d'] / fps) - c['start'] for f in ff])
        old = [tuple(float(_pv(e, k, t)) for k in ('x', 'y', 'zoom', 'rotation')) for t in ts]
        comb = np.array([(o[0] + q[0], o[1] + q[1], o[2] * q[2], o[3] + q[3]) for o, q in zip(old, path)])
        last = path[-1]
        for j, (name, tol, nd) in enumerate((('x', 2e-4, 6), ('y', 2e-4, 6), ('zoom', 2e-4, 6), ('rotation', 0.01, 4))):
            after = None
            if side == 'b':                                      # nach dem Fenster: Versatz bleibt (kein Sprung)
                spec = e['params'].get(name, fxb.defaults('ref_camera')[name])
                if anim.is_animated(spec):
                    after = [dict(kk, v=round(kk['v'] * last[2] if name == 'zoom' else kk['v'] + last[j], nd))
                             for kk in spec['keys'] if kk['t'] > ts[-1] + 1e-6]
            _set_samples(e, name, ts, comb[:, j], 'linear', tol, nd, fps, c['dur'])
            if after:
                spec = e['params'][name]
                keys = spec['keys'] if anim.is_animated(spec) else [{'t': round(float(ts[-1]), 6), 'v': spec, 'i': 'linear'}]
                keys = [kk for kk in keys if kk['t'] <= ts[-1] + 1e-6] + after
                e['params'][name] = {'keys': keys}
        e['params']['cover'] = round(float(min(MAX_PREZOOM, max(float(_pv(e, 'cover', 0.0)), k_need))), 5)
    # ---- Unschärfe je Bild
    if any(min(f['rel']) < 0.9 for f in fr):
        bl_tr = _ensure_track(p, 'blur')
        for side, ff in (('a', pre), ('b', post)):
            blk = span_a if side == 'a' else (cut, span[1])
            if not ff or blk[1] - blk[0] <= 1e-6:
                continue
            c = _segment_clip(bl_tr, blk[0], blk[1], 'Übergang', 'ref_blur')
            ff = [f for f in ff if c['start'] - model.EDGE <= cut + f['d'] / fps < model.clip_end(c) - model.EDGE]
            if not ff:
                continue
            e = _eff(c, 'ref_blur')
            ts = np.array([(cut + f['d'] / fps) - c['start'] for f in ff])
            for j, name in enumerate(('rel_x', 'rel_y')):
                vals = [1.0 - (1.0 - f['rel'][j]) * s for f in ff]
                _set_samples(e, name, ts, vals, 'hold', 0.004, 3, fps, c['dur'])
            if any(f.get('kind') for f in ff):
                kv = [list(f.get('kind') or ['gauss', 0.0, 0.5, 0.5, -1.0, 0.0]) for f in ff]
                kv = [v + [-1.0, 0.0][len(v) - 4:] if len(v) < 6 else v for v in kv]
                _set_samples(e, 'kind', ts, [v[0] for v in kv], 'hold', 0.0, 4, fps, c['dur'])
                for j, name in ((1, 'angle'), (2, 'cx'), (3, 'cy'), (4, 'length'), (5, 'soft')):
                    vals = [float(v[j]) * (s if name in ('length', 'soft') and v[j] > 0 else 1.0) for v in kv]
                    _set_samples(e, name, ts, vals, 'hold', 0.0, 4, fps, c['dur'])
    # ---- Glitch, RGB, Blitz, Schwarzbild: ein Block über die Effektbilder
    ev = [f for f in fr if f.get('glitch') or abs(f['rgb'][0]) + abs(f['rgb'][1]) > 0 or f.get('flat') or f['dark'] or abs(f['dL']) >= 1
          or f.get('echo')]
    if ev:
        gl_tr = _ensure_track(p, 'glitch')
        a, b = cut + ev[0]['d'] / fps, cut + (ev[-1]['d'] + 1) / fps
        gl_tr['clips'] = [c for c in gl_tr['clips'] if not (a - model.EDGE <= c['start'] and model.clip_end(c) <= b + model.EDGE)]
        rng_ = [f for f in fr if ev[0]['d'] <= f['d'] <= ev[-1]['d']]
        ts = np.array([(f['d'] - ev[0]['d']) / fps for f in rng_])
        effs = []
        if any(f.get('echo') for f in rng_):
            evs = [f.get('echo') or [1.0, 0.0, 0.0, 0.0] for f in rng_]
            ts_e = list(ts) + [ts[-1] + 1.0 / fps]
            evs = evs + [[1.0, 0.0, 0.0, evs[-1][3]]]
            b = max(b, a + ts_e[-1] + 1e-6)
            effs.append(fxb.new_effect('ref_echo', **{name: linear_keys(np.array(ts_e), np.array(
                [(1.0 + (float(v[0]) - 1.0) * s) if j == 0 else float(v[j]) * (s if j < 3 else 1.0) for v in evs]), 1e-4, 5)
                for j, name in enumerate(('zoom', 'dx', 'dy', 'opacity'))}))
        if any(f.get('glitch') for f in rng_):
            effs.append(fxb.new_effect('ref_glitch', pattern=hold_keys(ts, [f.get('glitch') for f in rng_]), amount=round(s, 3)))
        sw = float((preset.get('size') or [256, 256])[0])
        if any(abs(f['rgb'][0]) + abs(f['rgb'][1]) > 0 for f in rng_):
            effs.append(fxb.new_effect('ref_rgb', dx=hold_keys(ts, [f['rgb'][0] / sw * s for f in rng_], 0, 5),
                                       dy=hold_keys(ts, [f['rgb'][1] / sw * s for f in rng_], 0, 5)))
        if any(f.get('flat') for f in rng_):
            effs.append(fxb.new_effect('ref_flat', on=hold_keys(ts, [bool(f.get('flat')) for f in rng_])))
        if any(f['dark'] or abs(f['dL']) >= 1 for f in rng_):
            effs.append(fxb.new_effect('ref_flash', dL=hold_keys(ts, [f['dL'] * s for f in rng_], 0.5, 2),
                                       dark=hold_keys(ts, [bool(f['dark']) for f in rng_])))
        gl_tr['clips'].append(_adjust_clip(a, b - a, preset.get('name', 'Übergang')[:40], effs))
        gl_tr['clips'].sort(key=lambda c: c['start'])
    # ---- Balken
    bf = [f for f in fr if f.get('bars') or f.get('circle') or f.get('strips')]
    if bf:
        ba_tr = _ensure_track(p, 'bars')
        a, b = cut + bf[0]['d'] / fps, cut + (bf[-1]['d'] + 1) / fps
        rng_ = [f for f in fr if bf[0]['d'] <= f['d'] <= bf[-1]['d']]
        ts = np.array([(f['d'] - bf[0]['d']) / fps for f in rng_])
        ba_tr['clips'] = [c for c in ba_tr['clips'] if not (a - model.EDGE <= c['start'] and model.clip_end(c) <= b + model.EDGE)]
        effs = []
        if any(f.get('strips') for f in rng_):
            effs.append(fxb.new_effect('ref_strips', strips=hold_keys(ts, [f.get('strips') for f in rng_]), step=round(1.0 / fps, 6)))
        if any(f.get('bars') or f.get('circle') for f in rng_):
            prm = {'grid': hold_keys(ts, [f.get('bars') for f in rng_])}
            if any(f.get('circle') for f in rng_):
                prm['circle'] = hold_keys(ts, [f.get('circle') for f in rng_])
            effs.append(fxb.new_effect('ref_bars', **prm))
        ba_tr['clips'].append(_adjust_clip(a, b - a, '3D-Streifen' if not any(f.get('bars') or f.get('circle') for f in rng_)
                                           else 'Balken', effs))
        ba_tr['clips'].sort(key=lambda c: c['start'])
    out['labels'] = preset.get('labels', [])
    return out


# ------------------------------------------------------------------------------------------ gelernte Übergänge
def apply_library(p, lib_root, every=2, names=None, strength=1.0, max_presets=3):
    """Gespeicherte Übergänge der Effektbibliothek (aus früheren Vorlagen) in ein Edit einsetzen: jeder `every`-te
    Schnitt, je zwei Schnitte hintereinander derselbe Übergang (wie in den Vorlagen), die neuesten Presets im
    Wechsel. Der Standard-Übergang des Clips an diesen Schnitten fällt weg (sonst doppelte Effekte).
    names: nur diese Presets. Gibt die eingesetzten Übergänge zurück."""
    from . import transfer_presets as tp
    avail = [a for a in tp.list_presets(lib_root) if a['labels'] and (not names or a['name'] in names)]
    if not avail:
        return []
    d = os.path.join(lib_root, tp.DIR)

    def mtime(a):
        try:
            return os.path.getmtime(os.path.join(d, tp._slug(a['name']) + '.json'))
        except OSError:
            return 0.0
    avail.sort(key=mtime, reverse=True)
    pick = [tp.load(lib_root, a['name']) for a in avail[:max(1, int(max_presets))]]
    cuts = cut_list(p)
    every = max(1, int(every))
    vt = next((t for t in p['tracks'] if t.get('ai_role') == 'video'), None) or next(
        (t for t in p['tracks'] if t['kind'] == 'video' and t['clips'] and not t.get('ref_part')), None)
    used = []
    for k, c in enumerate(cuts[every - 1::every]):
        pre = pick[(k // 2) % len(pick)]
        res = apply_transition(p, c, pre, strength)
        for clip in (vt or {}).get('clips', []):
            if abs(clip['start'] - c) < 1e-3 and clip.get('transition_in'):
                clip['transition_in'] = None
        used.append({'t': round(c, 3), 'preset': pre['name'], 'labels': res.get('labels', pre.get('labels', []))})
    return used
