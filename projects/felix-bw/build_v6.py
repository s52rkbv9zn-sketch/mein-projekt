#!/usr/bin/env python3
"""Felix-S/W-Edit v6 (Feedback zu v5: „Übergänge gefallen, aber sehr hart; die Lichter auch; Szene ab 4,4 s springt,
die Punkte auf Felix gibt es in der Vorlage nicht; alles viel weicher und flüssiger“).

Nimmt das fertige v5-Projekt (Kopie, v5 bleibt) und macht es weicher:

* Kamera der zweiten Runde = Kamera der ersten (die Vorlage wiederholt sich Bild für Bild; vorher andere Bahn,
  dadurch z. B. bei 5,6 s nur Beine im Bild).
* Kamera ohne Sprünge: Wo die Vorlage-Kamera einen neuen Abschnitt beginnt (z. B. 4,6 s mitten in Szene G), springen
  Lage, Zoom und Drehung nicht mehr, sondern laufen weich in die neue Bahn (Ausgleich klingt in 0,35 s ab).
  Ausnahme: das gewollte Hereinfallen am Anfang von Szene B.
* Glitzer auf Felix weg, harte Einzelbild-Balken (Teilung/Auflösen) weg.
* Übergänge: alle Kurven weich (Ease), Streifen breiter und kürzer, danach weichgezeichnet, Schwarz nicht ganz schwarz,
  Glitch-Blöcke schwächer und weich; an jedem Schnitt eine kurze Überblendung (0,13 s), damit nichts hart springt.
* Lichter: weiche, breite Strahlen (`stage_light.softness`), Stern-Zacken und Reflexe schwächer, Ein-/Ausblenden weich.
* Kantenlicht an Felix breiter und schwächer (kein dünner heller Umriss).
* Szene G: weicher Schein hinter Felix (kein „aufgeklebt“ vor dem Rauch).

    STAREDIT_HOME=… STAREDIT_RVM=… python3 build_v6.py V5-PROJEKT [--name Felix_SW_v6]
    danach: tone_v3.py NEUE-PID VORLAGE --workers 3, render --res 1080p --fps 60 --workers 3
"""
import copy
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'staredit'))
sys.path.insert(0, HERE)
import build_v3 as b3                            # noqa: E402
from build_v3 import K, effect, adjust_clip, track   # noqa: E402
import build_v5 as b5                            # noqa: E402
from staredit.library import Library            # noqa: E402
from staredit.tools import Session               # noqa: E402
from staredit import anim, model                 # noqa: E402

NAME = 'Felix_SW_v6'
SETTLE = 0.35            # Kamera-Ausgleich klingt in dieser Zeit ab (s)
XFADE = 0.13             # Überblendung an jedem harten Schnitt (s)
LIGHT_SOFT = 0.75        # Weichheit der Bühnenlichter
G_GLOW = {0: [0.52, 0.30], 1: [0.50, 0.30]}   # Schein hinter Felix in Szene G (Runde 1/2, Bildanteile)


def val(spec, t):
    return float(anim.value(spec, t))


def smoothstep(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def add_decay(params, key, t_end, delta, mul=False):
    """params[key] im Clip von 0 bis t_end um delta verschieben (bzw. mit delta malnehmen), Ausgleich klingt weich ab"""
    spec = params.get(key)
    n = max(2, int(round(t_end * 60)))
    new = []
    for i in range(n + 1):
        t = t_end * i / n
        w = 1.0 - smoothstep(t / t_end)
        v = val(spec, t)
        new.append({'t': round(t, 4), 'v': round(v * (1 + (delta - 1) * w) if mul else v + delta * w, 6), 'i': 'linear'})
    rest = [k for k in (spec.get('keys', []) if isinstance(spec, dict) else []) if k['t'] > t_end + 1e-4]
    if not isinstance(spec, dict) and not rest:
        rest = [{'t': round(t_end + 0.05, 4), 'v': float(spec), 'i': 'linear'}]
    params[key] = {'keys': new + rest}


def camera_loop(p):
    """Die Vorlage wiederholt sich ab 5,18 s Bild für Bild: Kamera der zweiten Runde = Kamera der ersten Runde
    (die Analyse hatte die Abschnitte in Runde 2 anders geschnitten, dadurch andere Bahn und Ausschnitt)"""
    cam = track(p, 'Vorlage · Kamera')
    L, D = b3.LOOP, b3.DUR
    first = []
    for c in sorted(cam['clips'], key=lambda c: c['start']):
        if c['start'] >= L - 1e-3:
            continue
        if c['start'] + c['dur'] > L:
            c['dur'] = round(L - c['start'], 6)
        first.append(c)
    out = list(first)
    for c in first:
        if c['start'] + L >= D - 1e-3:
            continue
        q = copy.deepcopy(c)
        q['id'] = model.new_id('c')
        q['start'] = round(c['start'] + L, 6)
        q['dur'] = round(min(c['dur'], D - q['start']), 6)
        out.append(q)
    cam['clips'] = out
    return len(out)


def camera_continuity(p):
    """Kamera-Sprünge an Abschnittsgrenzen weich ausgleichen (außer dem gewollten Hereinfallen in Szene B)"""
    cam = track(p, 'Vorlage · Kamera')
    clips = sorted(cam['clips'], key=lambda c: c['start'])
    b_clips = {id(b5.cam_b(cam, r * b3.LOOP)) for r in range(len(b3.SOURCES))}
    n = 0
    for a, b in zip(clips, clips[1:]):
        if id(b) in b_clips or abs(a['start'] + a['dur'] - b['start']) > 0.02:
            continue
        pa, pb = a['effects'][0]['params'], b['effects'][0]['params']
        ta = a['dur'] - 1.0 / 120
        za = val(pa.get('zoom', 1.0), ta) * val(pa.get('cover', 1.0), ta)
        zb = val(pb.get('zoom', 1.0), 0.0) * val(pb.get('cover', 1.0), 0.0)
        T = min(SETTLE, b['dur'] * 0.8)
        for k in ('x', 'y', 'rotation'):
            d = val(pa.get(k, 0.0), ta) - val(pb.get(k, 0.0), 0.0)
            if abs(d) > 1e-4:
                add_decay(pb, k, T, d)
        if abs(za / zb - 1) > 1e-4:
            add_decay(pb, 'zoom', T, za / zb, mul=True)
        n += 1
        print('Kamera weich bei %.3f s' % b['start'])
    return n


def ease_all(spec):
    if isinstance(spec, dict):
        for k in spec.get('keys', []):
            k['i'] = 'easeInOut'


def scale_keys(spec, f, lo=None):
    if isinstance(spec, dict):
        for k in spec['keys']:
            if not isinstance(k['v'], list):
                k['v'] = round(k['v'] * f if lo is None else max(lo, k['v'] * f), 4)
        return spec
    return round(float(spec) * f, 4)


def soften_transitions(p):
    for c in track(p, 'Übergänge')['clips']:
        extra = None
        for e in c['effects']:
            prm = e['params']
            for v in prm.values():
                ease_all(v)
            if e['type'] == 'pixel_smear':
                prm['band'] = round(float(prm['band']) * 1.8, 2)
                prm['length'] = scale_keys(prm['length'], 0.75)
                prm['amount'] = scale_keys(prm['amount'], 0.8)
                prm['variation'] = 0.6
                amt = prm['amount']
                extra = effect('gaussian_blur', {'radius': scale_keys(K(*[(k['t'], k['v']) for k in amt['keys']])
                                                                     if isinstance(amt, dict) else amt, 7.0),
                                                 'horizontal': 1.0, 'vertical': 1.0})
            elif e['type'] == 'exposure':
                prm['stops'] = scale_keys(prm['stops'], 0.6)              # dunkel, aber nicht ganz schwarz
            elif e['type'] == 'glitch':
                prm['intensity'] = scale_keys(prm['intensity'], 0.35)
                prm['blocks'] = 0.4
            elif e['type'] == 'directional_blur':
                prm['length'] = scale_keys(prm['length'], 1.4)
        if extra is not None:
            ex = next((i for i, e in enumerate(c['effects']) if e['type'] == 'exposure'), len(c['effects']))
            c['effects'].insert(ex, extra)                                    # weichzeichnen vor dem Abdunkeln


def crossfades(p):
    """an jedem harten Schnitt der Felix-Spuren eine kurze Überblendung"""
    n = 0
    for tn in ('KI-Video', 'Person vorn'):
        clips = sorted(track(p, tn)['clips'], key=lambda c: c['start'])
        for a, b in zip(clips, clips[1:]):
            if b.get('transition_in') or abs(a['start'] + a['dur'] - b['start']) > 0.02:
                continue
            b['transition_in'] = {'type': 'dissolve', 'dur': XFADE, 'align': 0.5, 'params': {'mode': 'normal'},
                                  'curve': 'easeInOut'}
            n += 1
    return n


def soften_lights(p):
    for tn in ('Licht hinten', 'Licht vorn'):
        for c in track(p, tn)['clips']:
            for e in c['effects']:
                if e['type'] != 'stage_light':
                    continue
                prm = e['params']
                prm['softness'] = LIGHT_SOFT
                prm['rays'] = scale_keys(prm['rays'], 0.8)
                prm['star'] = scale_keys(prm.get('star', 0.0), 0.45)
                prm['ghosts'] = scale_keys(prm.get('ghosts', 0.0), 0.5)
                prm['haze'] = round(min(1.0, float(prm.get('haze', 0.0)) * 1.3), 3) if not isinstance(prm.get('haze'), dict) else prm['haze']
                for v in prm.values():
                    ease_all(v)
    for c in track(p, 'Person vorn')['clips']:
        for e in c['effects']:
            if e['type'] == 'rim_light':
                e['params']['intensity'] = round(float(e['params']['intensity']) * 0.55, 3)
                e['params']['width'] = round(float(e['params']['width']) * 1.6, 2)


def g_glow(p):
    """Szene G: weicher Schein hinter Felix (Licht hinten), ein- und ausgeblendet"""
    lt = track(p, 'Licht hinten')
    for c in track(p, 'KI-Video')['clips']:
        if b5.scene_of(c['name']) != 'G':
            continue
        rnd = 0 if c['start'] < b3.LOOP - 0.1 else 1
        d = c['dur']
        prm = {'position': G_GLOW[rnd], 'intensity': K((0, 0.0), (0.15, 0.55), (d - 0.15, 0.55), (d, 0.0)),
               'size': 0.11, 'core': 0.0, 'rays': 0.0, 'ray_count': 9, 'ray_dir': -90.0, 'ray_spread': 1.0,
               'ray_length': 0.6, 'ray_turn': 0.0, 'star': 0.0, 'star_points': 4, 'ghosts': 0.0, 'haze': 0.5,
               'color': [0.92, 0.97, 1.0], 'seed': 21, 'smoke': 0.9, 'smoke_scale': 260.0, 'softness': 1.0}
        lt['clips'].append(adjust_clip('Licht G: Schein hinter Felix', c['start'], c['start'] + d,
                                       [effect('stage_light', prm)]))
    lt['clips'].sort(key=lambda c: c['start'])


def main():
    src = sys.argv[1]
    name = sys.argv[sys.argv.index('--name') + 1] if '--name' in sys.argv else NAME
    lib = Library(os.environ['STAREDIT_HOME'])
    for q in lib.list_projects():
        if q.get('name') == name:
            lib.delete(q['id'])
    pid = lib.duplicate(src, name)
    s = Session.open(lib, pid)
    p = s.p
    print('Kamera-Abschnitte (Runde 2 = Runde 1):', camera_loop(p))
    print('Kamera-Ausgleich:', camera_continuity(p))
    for tn in ('Glitzer', 'Vorlage · Glitch'):
        track(p, tn)['visible'] = False
    soften_transitions(p)
    print('Überblendungen:', crossfades(p))
    soften_lights(p)
    g_glow(p)
    s.call('save_version', note='v6: weicher (Kamera ohne Sprünge, weiche Übergänge und Lichter, kein Glitzer)', author='ki')
    s.save()
    print('PID', pid)


if __name__ == '__main__':
    main()
