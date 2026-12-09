#!/usr/bin/env python3
"""Felix-S/W-Edit v7 (Feedback zu v6: „verwaschen, Wolken-Hintergrund, Felix sieht nicht aus wie Hyunjin in der
Vorlage“; Wunsch: genau wie die Vorlage – Übergänge, Lichter, Rauch – und Felix so dargestellt wie Hyunjin).

Nimmt das v6-Projekt (Kopie, v6 bleibt), Übergänge und Kamera der Vorlage bleiben, dazu:

* Kein Dunst-Hintergrund mehr: Die Hauptspur (Felix mit eingebautem Dunst-Hintergrund aus prep.py) ist aus, Felix kommt
  nur noch freigestellt aus „Person vorn“ (KI-Maske) vor schwarzer Bühne. Überblendungen der Hauptspur übernommen.
* Felix wie Hyunjin: harter Kontrast (helles Gesicht, tiefes Schwarz), Klarheit + Schärfe, Kantenlicht schwächer,
  Lage im Bild je Szene wie Hyunjin (Kopf-Position aus der Vorlage gemessen, REF_FACE).
* Rauch wie die Vorlage: kein Grundlicht (kein grauer Schleier), nur vom Scheinwerfer angestrahlte Schwaden und
  Bodennebel unten.
* Lichter klar statt weich (Kern, Strahlen, Stern-Zacken), weniger Dunst; Schein vor Felix halb so stark; kein Bloom.
* Intro-Doppelbild schärfer (Vorlage: große helle Silhouette mit Struktur, kein Leuchtnebel).

    STAREDIT_HOME=… STAREDIT_RVM=… python3 build_v7.py V6-PROJEKT [--name Felix_SW_v7] [--faces faces_ref_v6.json]
    danach: tone_v3.py NEUE-PID VORLAGE --workers 3, render --res 1080p --fps 60 --workers 3
"""
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'staredit'))
sys.path.insert(0, HERE)
from build_v3 import K, effect, track            # noqa: E402
from staredit.library import Library            # noqa: E402
from staredit.tools import Session               # noqa: E402

NAME = 'Felix_SW_v7'
CAM = 1.4                  # mittlere Vergrößerung der Vorlage-Kamera (Verschiebung im Clip wirkt 1,4-fach)
FELIX_LEVELS = {'in_black': 0.05, 'in_white': 0.70, 'gamma': 0.86, 'out_black': 0.0, 'out_white': 1.0}
RIM_MUL = 0.0            # kein Kantenlicht: der helle Umriss wirkte aufgeklebt
SMOKE_BACK = {'ambient': 0.004, 'lit': 4.5, 'threshold': 0.5, 'light_radius': 130.0, 'density': 0.6, 'floor': 1.1,
              'floor_height': 0.30, 'detail': 0.55, 'amount': 1.2}
SMOKE_FRONT = {'ambient': 0.0, 'amount': 0.22, 'floor': 1.0, 'floor_height': 0.22, 'threshold': 0.5}
LIGHT_SOFT = 0.3
HAZE_MUL = 0.5
LIGHT_SMOKE = 0.35        # Schwaden im Schein (0,9 machte eine graue Wolke um jedes Licht)
SIZE_MUL = 1.0           # Größe des Scheins wie gemessen
INT_MUL = 1.3            # Scheinwerfer hinter Felix heller (Vorlage: ausgebrannter Kern)
DROP_LIGHTS = ('Licht G',)  # Schein hinter Felix in Szene G gibt es in der Vorlage nicht
FRONT_MUL = 0.5
DROP_FRONT = '(Schein vorn)'   # Schleier der Lichter über Felix weg (Felix klar wie Hyunjin); Übergangs-Lichter bleiben
GHOST_MUL = 1.0          # Intro-Doppelbild wie v6 (Nebel kam vom Gegenlicht, nicht vom Doppelbild)
MASK_EDGE = {'expand': 0.0, 'feather': 0.002}   # harte Kante: weiche Kante ließ das Licht dahinter als hellen Rand durch
INTRO_LIGHT = {'haze': 0.04, 'rays': 0.3, 'smoke': 0.12}   # 'Licht A' im Intro: sonst Nebelwand statt Schwarz
INTRO_INT_MUL = 0.6
# Kopf-Position (x, y im fertigen Bild) je Szene: Vorlage (Hyunjin) und v6 (Felix), gemessen mit YuNet (Median je Szene).
# Szenen ohne sichere Messung (A, D, B wegen Hereinfallen von oben) bleiben, wie sie sind.
SCENES = [('A', 0.000, 0.600), ('B', 0.600, 1.167), ('C', 1.167, 1.900), ('D', 1.900, 2.533),
          ('E', 2.533, 3.067), ('F', 3.067, 3.933), ('F2', 3.933, 4.400), ('G', 4.400, 311 / 60.0)]
MOVE = ('C', 'E', 'F', 'F2')
MAX_SHIFT = 0.12           # höchstens so weit verschieben (Bildanteile im Clip)


def scene_shift(faces, loop=311 / 60.0):
    """Verschiebung (dx, dy) je Szenen-Start (Sekunde) = (Hyunjin − Felix) / Kamera-Zoom"""
    ref, ed = faces['ref'], faces['edit']
    out = {}
    for rnd in (0, 1):
        for n, a, b in SCENES:
            if n not in MOVE:
                continue
            o = rnd * loop
            sl = slice(int((a + o) * 60), int(min(10.2, b + o) * 60))
            r = np.array([q for q in ref[sl] if q] or [[np.nan] * 4])
            e = np.array([q for q in ed[sl] if q] or [[np.nan] * 4])
            if len(r) < 5:                                # Runde 2 der Vorlage = Runde 1
                r = np.array([q for q in ref[int(a * 60):int(b * 60)] if q] or [[np.nan] * 4])
            if len(r) < 5 or len(e) < 5:
                continue
            dx = (np.median(r[:, 0]) - np.median(e[:, 0])) / CAM
            dy = (np.median(r[:, 1]) - np.median(e[:, 1])) / CAM
            out[round(a + o, 2)] = (float(np.clip(dx, -MAX_SHIFT, MAX_SHIFT)), float(np.clip(dy, -MAX_SHIFT, MAX_SHIFT)))
    return out


def add_offset(tf, key, d):
    v = tf.get(key, 0.0)
    if isinstance(v, dict):
        for kk in v['keys']:
            kk['v'] = round(kk['v'] + d, 4)
    else:
        tf[key] = round(float(v) + d, 4)


def main():
    src_pid = sys.argv[1]
    name = sys.argv[sys.argv.index('--name') + 1] if '--name' in sys.argv else NAME
    fpath = sys.argv[sys.argv.index('--faces') + 1] if '--faces' in sys.argv else None
    lib = Library(os.environ['STAREDIT_HOME'])
    for q in lib.list_projects():
        if q.get('name') == name:
            shutil.rmtree(lib.path(q['id']), ignore_errors=True)
    pid = lib.duplicate(src_pid, name)
    s = Session.open(lib, pid)
    p = s.p
    while track(p, 'Vorlage · Helligkeit'):              # wird mit tone_v3.py neu bestimmt
        s.call('remove_track', track=track(p, 'Vorlage · Helligkeit')['id'])

    main_tr, front = track(p, 'KI-Video'), track(p, 'Person vorn')
    main_tr['visible'] = False
    shifts = scene_shift(json.load(open(fpath))) if fpath else {}
    by_start = {round(c['start'], 2): c for c in main_tr['clips']}
    for c in front['clips']:
        m = by_start.get(round(c['start'], 2))
        if m is not None:
            c['transition_in'] = m.get('transition_in')
            if round(c['start'], 2) in shifts:
                dx, dy = shifts[round(c['start'], 2)]
                for cc in (c, m):
                    add_offset(cc['transform'], 'x', dx)
                    add_offset(cc['transform'], 'y', dy)
        for e in c['effects']:
            if e['type'] == 'levels':
                e['params'] = dict(FELIX_LEVELS)
        c['effects'] = [e for e in c['effects'] if e['type'] != 'rim_light' or RIM_MUL > 0]
        for e in c['effects']:
            if e['type'] == 'rim_light':
                e['params']['intensity'] = round(float(e['params']['intensity']) * RIM_MUL, 3)
        for mk in c.get('masks', []):
            if mk.get('type') == 'subject':
                mk.update(MASK_EDGE)
        c['effects'].append(effect('clarity', {'amount': 0.35, 'radius': 28.0}))
        c['effects'].append(effect('sharpen', {'amount': 0.5, 'radius': 1.2, 'threshold': 0.0}))

    for tn, upd in (('Rauch hinten', SMOKE_BACK), ('Rauch vorn', SMOKE_FRONT)):
        for c in track(p, tn)['clips']:
            for e in c['effects']:
                if e['type'] == 'smoke':
                    e['params'].update(upd)
    for tn, mul in (('Licht hinten', INT_MUL), ('Licht vorn', FRONT_MUL)):
        tr_l = track(p, tn)
        tr_l['clips'] = [c for c in tr_l['clips'] if not c['name'].startswith(DROP_LIGHTS) and DROP_FRONT not in c['name']]
        for c in tr_l['clips']:
            for e in c['effects']:
                if e['type'] != 'stage_light':
                    continue
                q = e['params']
                q['softness'] = LIGHT_SOFT
                q['smoke'] = LIGHT_SMOKE
                sz = q['size']
                if isinstance(sz, dict):
                    for kk in sz['keys']:
                        kk['v'] = round(kk['v'] * SIZE_MUL, 4)
                else:
                    q['size'] = round(float(sz) * SIZE_MUL, 4)
                if not isinstance(q.get('haze'), dict):
                    q['haze'] = round(float(q.get('haze', 0.0)) * HAZE_MUL, 3)
                if c['name'].startswith('Licht A'):
                    q.update(INTRO_LIGHT)
                m2 = mul * (INTRO_INT_MUL if c['name'].startswith('Licht A') else 1.0)
                if m2 != 1.0:
                    it = q['intensity']
                    if isinstance(it, dict):
                        for kk in it['keys']:
                            kk['v'] = round(kk['v'] * m2, 4)
                    else:
                        q['intensity'] = round(float(it) * m2, 4)
    for c in track(p, 'Intro-Doppelbild')['clips']:
        op = c['transform'].get('opacity')
        if isinstance(op, dict):
            for kk in op['keys']:
                kk['v'] = round(kk['v'] * GHOST_MUL, 4)
        for e in c['effects']:
            if e['type'] == 'gaussian_blur':
                e['params']['radius'] = 4.0
    p['grade'] = [e for e in p['grade'] if e['type'] != 'bloom']
    p.setdefault('ai', {})['v7'] = {'shifts': {str(k): v for k, v in shifts.items()}}
    s.call('save_version', note='v7: kein Dunst-Hintergrund, Felix hart wie Hyunjin, Rauch und Lichter wie die Vorlage', author='ki')
    s.save()
    print(json.dumps({'pid': pid, 'verschiebung': {str(k): [round(v[0], 3), round(v[1], 3)] for k, v in shifts.items()}}))


if __name__ == '__main__':
    main()
