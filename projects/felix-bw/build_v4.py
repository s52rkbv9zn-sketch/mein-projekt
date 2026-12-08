#!/usr/bin/env python3
"""Felix-S/W-Edit v4 (Feedback: „Felix sieht nicht wie eine echte Person aus“, „Effekte unecht“, „Übergänge flüssiger“,
„das Hyunjin-Video wirkt lebendiger wegen des Rauchs und weil es dynamisch aussieht“, dazu die Bildschirmaufnahmen der
ersten drei Übergänge aus Video Star).

Baut wie build_v3.py (Szenen, Zeitlupe, Lichter, Übergänge) und ändert dann:

* Quellen aus `prep.py --natural` (weiche Grauwerte, kein Aufkleber-Umriss) und sanftere Tonwerte (Gesicht nicht weiß).
* Rauch: Ebene „Rauch hinten“ (zwischen Licht und Felix, vom Licht angestrahlt, Bodennebel) und dünn „Rauch vorn“
  (vor Felix) mit dem Effekt `smoke`; Scheinwerfer-Strahlen mit Schwaden (`stage_light.smoke`), Spot in C mit
  ungleichem Funkelstern statt langer Kreuzlinien.
* Übergang 0,6 s (Aufnahme 01d9196c, Bild für Bild gemessen): altes Bild zerfällt ganz in senkrechte Streifen ->
  Schwarz -> neue Szene fällt von oben herein und bremst ab (Kamera fährt von unten nach oben: 45, 29, 19, 14, 10 …
  Pixel je Bild, danach ruhiges Weitergleiten 3–5 px), mit Bewegungsunschärfe.
* Übergang 1,2 s: Überblendung 0,2 s (1,10–1,30 s) im Modus „ineinander“ (beide Personen in der Mitte voll sichtbar,
  helle Stellen überlagern sich), die Szene davor gleitet weiter, die neue zoomt heraus (Kamera der Vorlage).
* Übergang am Anfang: Zoom (Kamera der Vorlage, 1,0 -> 1,31 bis 0,48 s) bleibt.
* Look: kühles S/W + weicher Bloom + feines Filmkorn.

    STAREDIT_HOME=… STAREDIT_RVM=… python3 build_v4.py QUELL-PROJEKT VORLAGE_CLEAN.mp4 CLIPS120_V4_ORDNER [--name Felix_SW_v4]
"""
import copy
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'staredit'))
sys.path.insert(0, HERE)
import build_v3 as b3                            # noqa: E402
from build_v3 import K, effect, adjust_clip, track   # noqa: E402
from staredit.library import Library            # noqa: E402
from staredit.tools import Session               # noqa: E402
from staredit import model, anim                 # noqa: E402

NAME = 'Felix_SW_v4'
LEVELS = {'in_black': 0.03, 'in_white': 0.93, 'gamma': 1.0, 'out_black': 0.0, 'out_white': 1.0}
W_REF = 1180.0
# Lage der neuen Szene B nach dem Schwarz (Pixel der 1180 breiten Vorlage, nach unten positiv), Bild für Bild gemessen
SLIDE_B = [(0.617, -66.0), (0.633, 0.0), (0.650, 44.9), (0.667, 74.0), (0.683, 92.9), (0.700, 107.0), (0.717, 116.6),
           (0.733, 124.2), (0.750, 130.4), (0.767, 138.6), (0.783, 143.7), (0.800, 149.4), (0.833, 158.5), (0.867, 167.5),
           (0.900, 176.7), (0.933, 182.1), (0.967, 187.6), (1.000, 193.2), (1.033, 200.4), (1.067, 209.2), (1.100, 218.5),
           (1.133, 228.2), (1.167, 238.5)]
SMOKE_BACK = {'amount': 1.0, 'density': 0.5, 'scale': 300.0, 'speed': 0.8, 'direction': -90.0, 'swirl': 0.5, 'detail': 0.35,
              'ambient': 0.02, 'lit': 3.0, 'threshold': 0.25, 'light_radius': 80.0, 'floor': 0.8, 'floor_height': 0.35, 'color': [0.9, 0.95, 1.0],
              'seed': 3}
SMOKE_FRONT = {'amount': 0.3, 'density': 0.45, 'scale': 420.0, 'speed': 1.2, 'direction': -75.0, 'swirl': 0.5, 'detail': 0.3,
               'ambient': 0.0, 'lit': 2.0, 'threshold': 0.35, 'light_radius': 120.0, 'floor': 1.2, 'floor_height': 0.3, 'color': [0.9, 0.95, 1.0],
               'seed': 8}


def first_transition(o):
    """0,48–0,78 s: altes Bild zerfällt ganz in senkrechte Streifen, Schwarz (0,567–0,617), neue Szene oben scharf, darunter
    Streifen, die sich bis 0,78 s auflösen (die Bewegung macht die Kamera, siehe slide_b)"""
    return adjust_clip('Übergang 0,6 s: Streifen-Schwarz-Wisch', o + 0.483, o + 0.783, [
        effect('pixel_smear', {'amount': K((0, 0, 'linear'), (0.034, 0.0, 'linear'), (0.05, 1.0, 'linear'), (0.22, 1.0), (0.30, 0.0)),
                               'start': K((0, 0.0, 'linear'), (0.08, 0.0), (0.15, 0.12, 'linear'), (0.21, 0.35), (0.30, 1.0)),
                               'length': K((0, 900.0), (0.12, 900.0, 'linear'), (0.14, 260.0)), 'angle': 90.0, 'band': 14.0, 'variation': 0.7, 'mode': 'mean', 'rate': 20.0,
                               'start_jitter': 0.08, 'seed': 7}),
        effect('exposure', {'stops': K((0, 0), (0.034, 0.0), (0.084, -4.0, 'linear'), (0.134, -4.0, 'linear'), (0.16, -1.2),
                                       (0.20, 0.0)), 'offset': 0.0})])


def _cam_clip_at(cam, t):
    return next((c for c in cam['clips'] if c['start'] - 1e-6 <= t <= c['start'] + c['dur'] + 1e-6), None)


def slide_b(cam, o):
    """Kamera-y in Szene B durch die gemessene Fallbewegung ersetzen (Ende = bisheriger Wert bei 1,167 s)"""
    t_end = o + SLIDE_B[-1][0]
    ce = _cam_clip_at(cam, t_end)
    if ce is None:
        return
    yk = ce['effects'][0]['params']['y']
    y_end = float(anim.value(yk, t_end - ce['start']))
    t0 = o + SLIDE_B[0][0] - 0.004
    for c in cam['clips']:                                   # alte Keys im Bereich entfernen
        prm = c['effects'][0]['params']
        if isinstance(prm['y'], dict):
            prm['y']['keys'] = [k for k in prm['y']['keys'] if not (t0 <= c['start'] + k['t'] <= t_end + 1e-4)]
    for t, px in SLIDE_B:
        ta = o + t
        c = _cam_clip_at(cam, ta)
        if c is None:
            continue
        prm = c['effects'][0]['params']
        if not isinstance(prm['y'], dict):
            prm['y'] = K((0, float(prm['y'])))
        prm['y']['keys'].append({'t': round(ta - c['start'], 4), 'v': round(y_end + (px - SLIDE_B[-1][1]) / W_REF, 5),
                                 'i': 'linear'})
        prm['y']['keys'].sort(key=lambda k: k['t'])


def main():
    src_pid, ref, c120 = sys.argv[1:4]
    name = sys.argv[sys.argv.index('--name') + 1] if '--name' in sys.argv else NAME
    b3.LEVELS = LEVELS
    sys.argv = [sys.argv[0], src_pid, ref, c120, '--name', name]
    b3.main()

    lib = Library(os.environ['STAREDIT_HOME'])
    pid = next(q['id'] for q in lib.list_projects() if q.get('name') == name)
    s = Session.open(lib, pid)
    p = s.p

    # Überblendung in C: 0,2 s (1,10–1,30), Personen gehen ineinander
    for t in p['tracks']:
        for c in t['clips']:
            tr = c.get('transition_in')
            if tr and tr.get('type') == 'dissolve' and 'Szene C' in (c.get('name') or ''):
                tr.update({'dur': 0.20, 'align': 0.335, 'params': {'mode': 'screen'}, 'curve': 'easeInOut'})

    # Kamera: Szene B fällt von oben herein (beide Runden)
    cam = track(p, 'Vorlage · Kamera')
    for rnd in range(len(b3.SOURCES)):
        slide_b(cam, rnd * b3.LOOP)

    # erster Übergang neu
    trans = track(p, 'Übergänge')
    trans['clips'] = [c for c in trans['clips'] if not c['name'].startswith('Übergang 0,6 s')]
    for rnd in range(len(b3.SOURCES)):
        c = first_transition(rnd * b3.LOOP)
        if c['start'] < b3.DUR - 0.02:
            trans['clips'].append(c)
    for c in trans['clips']:                                 # Unschärfe unter dem Licht nur leicht (Person bleibt erkennbar)
        if c['name'].startswith('Übergang 3,9 s'):
            c['effects'][0]['params']['radius'] = K((0, 0), (0.18, 4.0), (0.23, 7.0), (0.30, 6.0), (0.40, 0.0))
    model.sort_track(trans)

    # Lichter: Schwaden in Schein und Strahlen; Spot C als ungleicher Funkelstern
    for tn in ('Licht hinten', 'Licht vorn'):
        for c in track(p, tn)['clips']:
            for e in c['effects']:
                if e['type'] != 'stage_light':
                    continue
                e['params']['smoke'] = 0.9
                e['params'].setdefault('smoke_scale', 260.0)
                if c['name'].startswith('Licht B'):          # Gegenlicht hinter dem Kopf, Fächer nach oben/außen
                    e['params'].update({'position': [0.5, 0.37], 'size': 0.06, 'core': 0.3, 'ray_count': 9, 'ray_dir': -90.0,
                                        'ray_spread': 0.75, 'ray_length': 0.9})
                    if not isinstance(e['params'].get('rays'), dict):
                        e['params']['rays'] = 1.4 if tn == 'Licht hinten' else 0.7
                if c['name'].startswith('Übergang 3,9 s: Licht-Blüte'):   # kleiner: Felix bleibt sichtbar
                    e['params']['size'] = K((0, 0.05), (0.33, 0.085), (0.70, 0.06))
                    for k in e['params']['intensity']['keys']:
                        k['v'] = round(k['v'] * 0.85, 4)
                if c['name'].startswith('Licht C'):
                    e['params'].update({'star_points': 8, 'star_length': 2.6, 'star_random': 0.7})
                    if not isinstance(e['params'].get('star'), dict):
                        e['params']['star'] = 0.55 if tn == 'Licht hinten' else 0.3

    # Rauch hinten (über dem Licht, unter Felix) und dünn vorn (über Felix)
    idx_front = p['tracks'].index(track(p, 'Person vorn'))
    tb = s.call('add_track', kind='adjust', name='Rauch hinten', index=idx_front)['track']
    idx_lv = p['tracks'].index(track(p, 'Licht vorn'))
    tf = s.call('add_track', kind='adjust', name='Rauch vorn', index=idx_lv + 1)['track']
    trk = {t['id']: t for t in p['tracks']}
    trk[tb]['clips'].append(adjust_clip('Rauch hinten (vom Licht angestrahlt)', 0.0, b3.DUR, [effect('smoke', dict(SMOKE_BACK))]))
    trk[tf]['clips'].append(adjust_clip('Rauch vorn (dünn)', 0.0, b3.DUR, [effect('smoke', dict(SMOKE_FRONT))]))

    # Szene B: Licht nur von oben hinter dem Kopf, unten Schwarz (wie die Vorlage) – Verlauf über der Szene, fällt mit
    # der Kamera herein; in der Überblendung nach C ausgeblendet
    ts = s.call('add_track', kind='adjust', name='Licht & Schatten', index=p['tracks'].index(track(p, 'Rauch vorn')) + 1)['track']
    trk = {t['id']: t for t in p['tracks']}
    for rnd in range(len(b3.SOURCES)):
        o = rnd * b3.LOOP
        if o + 0.60 >= b3.DUR:
            continue
        ex = effect('exposure', {'stops': K((0, -3.0), (0.55, -3.0), (0.70, 0.0)), 'offset': 0.0})
        ex['mask'] = {'id': model.new_id('m'), 'type': 'linear', 'mode': 'add', 'cx': 0.5, 'cy': 0.48, 'angle': 90.0,
                      'softness': 0.28, 'on': True}
        trk[ts]['clips'].append(adjust_clip('Szene B: unten dunkel (Licht von oben)', o + 0.60, min(b3.DUR, o + 1.30), [ex]))

    # Look: kühles S/W, weicher Bloom, feines Filmkorn
    p['grade'] = [effect('gradient_map', dict(b3.COOL)),
                  effect('bloom', {'threshold': 0.62, 'radius': 36.0, 'intensity': 0.32, 'warmth': -0.1}),
                  effect('film_grain', {'amount': 0.02, 'size': 1.6, 'response': 0.7, 'seed': 2})]
    s.call('save_version', note='v4: natürlicher Felix, Rauch, Wisch von unten nach oben, Überblendung ineinander', author='ki')
    s.save()
    print(json.dumps({'pid': pid}))


if __name__ == '__main__':
    main()
