#!/usr/bin/env python3
"""Felix-S/W-Edit v5 (Feedback: „Übergänge immer noch nicht gelungen“, Vergleichsbild Hyunjin/Felix vom Nutzer).

Baut wie build_v4.py und ändert dann, was der Bild-für-Bild-Vergleich mit der Vorlage zeigt:

* Übergang 0,6 s: Das alte Bild zerfällt in senkrechte Streifen NUR aus den hellen Stellen (Pixel-Schmieren „max“,
  Dunkles bleibt schwarz, kein grauer Vorhang), dann Schwarz. Die neue Szene fällt von oben herein: Kamera mit
  Randumbruch und Spalten-Nachzug (`ref_camera.wrap`/`drag`, Treppen-Streifen nur an hellen Kanten), Bahn wie gemessen.
* Szene B wie die Vorlage: Felix sitzt oben im Bild (Hände/Arme an der Oberkante), Licht nur von oben hinter dem Kopf,
  der Rest schwarz.
* Übergang 1,2 s: Überblenden nach Helligkeit (`dissolve` mode luma): das Licht und das Gesicht der neuen Szene kommen
  zuerst, das Dunkle der alten geht zuerst.
* Felix: kein heller Umriss mehr (Motiv-Maske 2–3 px größer, das Licht dahinter scheint nicht mehr durch die Kante),
  dafür gerichtetes Kantenlicht von der Lichtquelle der Szene (`rim_light`), Lichter etwas heller.
* Licht-Blüte 3,9 s kleiner, Felix bleibt darin sichtbar.

    STAREDIT_HOME=… STAREDIT_RVM=… python3 build_v5.py QUELL-PROJEKT VORLAGE_CLEAN.mp4 CLIPS120_V4_ORDNER [--name Felix_SW_v5]
    python3 build_v5.py --patch PID    (nur die Kamera eines fertigen Projekts erneuern, Helligkeits-Ebene bleibt)
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'staredit'))
sys.path.insert(0, HERE)
import build_v3 as b3                            # noqa: E402
import build_v4 as b4                            # noqa: E402
from build_v3 import K, effect, adjust_clip, track   # noqa: E402
from staredit.library import Library            # noqa: E402
from staredit.tools import Session               # noqa: E402
from staredit import model, anim                 # noqa: E402

NAME = 'Felix_SW_v5'
LEVELS = {'in_black': 0.03, 'in_white': 0.86, 'gamma': 1.0, 'out_black': 0.0, 'out_white': 1.0}
B_UP = 0.13            # Szene B: Felix höher (Anteil der Bildhöhe vor dem Randschutz-Zoom 1,4 -> 0,18 im Bild)
B_UP2 = 0.04           # Runde 2 (felix_b 2,00 s, Arme um den Kopf): weniger, sonst ist der Kopf oben abgeschnitten
MASK_GROW = 0.0022     # Motiv-Maske größer (Anteil der Quellbreite, ca. 3,5 px bei 1600 px)
# Kantenlicht je Szene: Lichtquelle im Bild (aus den gemessenen Lichtern der Vorlage) und Stärke
RIM = {'A': ([0.5, 0.62], 0.7), 'B': ([0.5, -0.25], 1.8), 'C': ([0.66, 0.40], 0.9), 'D': ([0.5, 0.15], 0.6),
       'E': ([0.95, 0.90], 0.8), 'F': ([0.62, 0.50], 0.8), 'F2': ([0.68, 0.43], 0.8), 'G': ([0.5, 0.20], 0.6)}


def first_transition_v5(o):
    """0,48–0,62 s: helle Teile des alten Bildes ziehen senkrechte Streifen (Dunkles bleibt schwarz), dann Schwarz;
    die neue Szene erscheint ab 0,617 s oben (Bewegung und Streifen macht die Kamera)."""
    return adjust_clip('Übergang 0,6 s: Streifen aus hellen Stellen, Schwarz', o + 0.483, o + 0.640, [
        effect('pixel_smear', {'amount': K((0, 0.0, 'linear'), (0.034, 0.0, 'linear'), (0.05, 1.0, 'linear'), (0.134, 1.0)),
                               'length': K((0, 700.0, 'linear'), (0.084, 420.0)), 'angle': 90.0, 'band': 16.0,
                               'variation': 0.85, 'mode': 'max', 'rate': 30.0, 'seed': 7}),
        effect('exposure', {'stops': K((0, 0.0), (0.034, 0.0, 'linear'), (0.067, -3.0, 'linear'), (0.08, -7.0, 'linear'),
                                       (0.134, -7.0, 'linear'), (0.150, 0.0)), 'offset': 0.0})])


WRAP_KEYS = ('wrap', 'wrap_key', 'wrap_mix', 'drag', 'drag_frames', 'drag_band', 'drag_rate')


def cam_b(cam, o):
    """Kamera-Clip der Szene B: der Clip, dessen Anfang dem Schnitt bei o+0,633 s am nächsten liegt (die Analyse
    setzt den Schnitt je Runde mal ein Bild früher oder später)"""
    t0 = o + 0.633
    c = min(cam['clips'], key=lambda c: abs(c['start'] - t0))
    return c if abs(c['start'] - t0) <= 0.05 else None


def cam_wrap_drag(cam, o):
    """Kamera-Clip der Szene B: Randumbruch während des Hereinfallens, Spalten-Nachzug am Anfang stark, dann aus"""
    t0 = o + 0.633
    c = cam_b(cam, o)
    if c is None:
        return
    e = c['effects'][0]
    lt = t0 - c['start']
    if lt - 0.01 > 1e-4:                                     # Schnitt im Clip: kurz davor einschalten
        on = [(0, 0.0), (max(0.0, lt - 0.02), 0.0, 'linear'), (lt - 0.01, 1.0, 'linear')]
    else:                                                    # Clip beginnt erst nach dem Schnitt: sofort an
        on = [(0, 1.0, 'linear')]
    e['params']['wrap'] = K(*on, (lt + 0.15, 1.0, 'linear'), (lt + 0.16, 0.0, 'linear'), interp='linear')
    e['params']['wrap_key'] = 1.0                            # unten kommen nur die hellen Stellen wieder herein
    e['params']['wrap_mix'] = K((0, 1.0), (lt + 0.09, 1.0), (lt + 0.15, 0.0))   # weich ausblenden, kein Sprung
    e['params']['drag'] = K(*on, (lt + 0.10, 0.85), (lt + 0.25, 0.3), (lt + 0.40, 0.0))
    e['params'].update({'drag_frames': 1.3, 'drag_band': 9.0, 'drag_rate': 60.0, 'seed': 5})
    # die Messung beginnt erst ein Bild nach dem Schnitt (davor Schwarz): Schub dort weiterführen, sonst steht
    # das erste Bild still und zeigt unten eine scharfe Kopie statt Treppen-Streifen
    y = e['params'].get('y')
    ks = sorted(y.get('keys', []), key=lambda k: k['t']) if isinstance(y, dict) else []
    tk = max(0.0, lt)
    if len(ks) >= 2 and ks[0]['t'] > tk + 1e-3:
        v1, v2 = float(ks[0]['v']), float(ks[1]['v'])
        f = (ks[0]['t'] - tk) / max(1e-4, ks[1]['t'] - ks[0]['t'])
        y['keys'] = [{'t': round(tk, 4), 'v': v1 - 1.6 * f * (v2 - v1), 'i': 'linear'}] + ks


def ensure_cover(cam, t0, t1, W, H, step=1.0 / 60.0):
    """Randschutz je Bild nur wo nötig: wo die Kamera (ohne Umbruch) über den Bildrand hinausfährt, den
    Randschutz-Zoom weich so weit anheben, dass kein gestreckter Rand sichtbar wird (wie combo-Übergänge)."""
    import numpy as np
    from staredit.effects.reference import cam_matrix
    h = H / float(W)
    corners = np.array([[0, 0, 1], [1, 0, 1], [0, h, 1], [1, h, 1]], np.float64).T
    need = {}
    t = t0
    while t <= t1 + 1e-9:
        c = b4._cam_clip_at(cam, t)
        if c is not None:
            e = c['effects'][0]
            prm = {k: anim.value(v, t - c['start']) for k, v in e['params'].items()}
            if float(prm.get('wrap', 0)) < 0.5:
                lo, hi = float(prm.get('cover', 1.0)), 1.8
                if not _inside(cam_matrix(prm, h), corners, h):
                    for _ in range(30):
                        mid = 0.5 * (lo + hi)
                        prm['cover'] = mid
                        if _inside(cam_matrix(prm, h), corners, h):
                            hi = mid
                        else:
                            lo = mid
                    need[round(t, 4)] = (c, hi + 0.004)
        t += step
    if not need:
        return 0
    by_clip = {}
    for t, (c, v) in need.items():
        by_clip.setdefault(c['id'], (c, []))[1].append((t, v))
    for c, pts in by_clip.values():
        e = c['effects'][0]
        base = float(anim.value(e['params'].get('cover', 1.4), 0.0))
        pts.sort()
        ta, tb = pts[0][0], pts[-1][0]
        top = max(v for _, v in pts)
        e['params']['cover'] = K((0, base), (max(0.0, ta - c['start'] - 0.12), base), (ta - c['start'], top),
                                 (tb - c['start'], top), (tb - c['start'] + 0.25, base))
    return len(need)


def _inside(M, corners, h):
    import numpy as np
    Mi = np.linalg.inv(M)
    q = Mi @ corners                                         # Bildecken in Koordinaten des Bildes darunter
    return bool(np.all(q[0] >= -1e-4) and np.all(q[0] <= 1 + 1e-4) and np.all(q[1] >= -1e-4) and np.all(q[1] <= h + 1e-4))


def scene_of(name):
    for nm, _, _ in sorted(b3.SCENES, key=lambda s: -len(s[0])):
        if name.startswith('Szene %s ' % nm) or name.startswith("Szene %s' " % nm):
            return nm
    return None


def b_up(start):
    return B_UP if start < b3.LOOP - 0.1 else B_UP2


def place_b(p):
    """Szene B je Runde: Felix oben im Bild, Licht dahinter, unten dunkel (Lage absolut, mehrfach aufrufbar)"""
    for tn in ('KI-Video', 'Person vorn'):
        for c in track(p, tn)['clips']:
            if scene_of(c['name']) == 'B':
                c['transform']['y'] = -b_up(c['start'])
    for c in track(p, 'Licht hinten')['clips'] + track(p, 'Licht vorn')['clips']:
        for e in c['effects']:
            if e['type'] == 'stage_light' and c['name'].startswith('Licht B'):
                e['params']['position'] = [0.5, round(0.37 - b_up(c['start']), 3)]
    for c in track(p, 'Licht & Schatten')['clips']:
        if c['name'].startswith('Szene B'):
            c['effects'][0]['mask']['cy'] = round(0.48 - b_up(c['start']) + 0.01, 3)


def patch(pid):
    """nur Kamera (Umbruch, Nachzug, Randschutz) in einem fertigen v5-Projekt erneuern (Helligkeits-Ebene bleibt)"""
    lib = Library(os.environ['STAREDIT_HOME'])
    s = Session.open(lib, pid)
    p = s.p
    cam = track(p, 'Vorlage · Kamera')
    for c in cam['clips']:                                   # Umbruch/Nachzug nur in den B-Clips (alte Fehlsetzung weg)
        for k in WRAP_KEYS:
            c['effects'][0]['params'].pop(k, None)
    for rnd in range(len(b3.SOURCES)):
        o = rnd * b3.LOOP
        if o + 0.6 >= b3.DUR:
            continue
        c = cam_b(cam, o)
        if c is None:
            continue
        c['effects'][0]['params']['cover'] = float(anim.value(c['effects'][0]['params'].get('cover', 1.4), 0.0))
        cam_wrap_drag(cam, o)
        n = ensure_cover(cam, o + 0.6, min(b3.DUR, o + 1.5), p['settings']['width'], p['settings']['height'])
        print('Randschutz Szene B Runde %d: %d Bilder' % (rnd + 1, n))
    place_b(p)
    s.call('save_version', note='v5: Umbruch nur helle Stellen, Schub ab dem ersten Bild, Runde 2 am richtigen Schnitt, '
                                'Szene B in Runde 2 mit ganzem Kopf', author='ki')
    s.save()


def main():
    if '--patch' in sys.argv:
        patch(sys.argv[sys.argv.index('--patch') + 1])
        return
    src_pid, ref, c120 = sys.argv[1:4]
    name = sys.argv[sys.argv.index('--name') + 1] if '--name' in sys.argv else NAME
    b4.LEVELS = LEVELS
    sys.argv = [sys.argv[0], src_pid, ref, c120, '--name', name]
    b4.main()

    lib = Library(os.environ['STAREDIT_HOME'])
    pid = next(q['id'] for q in lib.list_projects() if q.get('name') == name)
    s = Session.open(lib, pid)
    p = s.p

    # Übergang 1,2 s: nach Helligkeit überblenden (1,10–1,30 s)
    for t in p['tracks']:
        for c in t['clips']:
            tr = c.get('transition_in')
            if tr and tr.get('type') == 'dissolve' and 'Szene C' in (c.get('name') or ''):
                tr.update({'dur': 0.16, 'align': 0.42, 'params': {'mode': 'luma', 'soft': 0.4, 'hold': 0.3},
                           'curve': 'linear'})

    # Übergang 0,6 s neu
    trans = track(p, 'Übergänge')
    trans['clips'] = [c for c in trans['clips'] if not c['name'].startswith('Übergang 0,6 s')]
    for rnd in range(len(b3.SOURCES)):
        c = first_transition_v5(rnd * b3.LOOP)
        if c['start'] < b3.DUR - 0.02:
            trans['clips'].append(c)
    model.sort_track(trans)

    # Kamera: Randumbruch + Spalten-Nachzug beim Hereinfallen
    cam = track(p, 'Vorlage · Kamera')
    for rnd in range(len(b3.SOURCES)):
        cam_wrap_drag(cam, rnd * b3.LOOP)
        o = rnd * b3.LOOP
        if o + 0.6 < b3.DUR:
            n = ensure_cover(cam, o + 0.6, min(b3.DUR, o + 1.5), p['settings']['width'], p['settings']['height'])
            print('Randschutz Szene B Runde %d: %d Bilder' % (rnd + 1, n))

    # Szene B: Felix oben im Bild, Licht von oben, unten dunkel
    place_b(p)
    for c in track(p, 'Licht hinten')['clips'] + track(p, 'Licht vorn')['clips']:
        for e in c['effects']:
            if e['type'] == 'stage_light' and c['name'].startswith('Licht B'):
                e['params']['size'] = 0.08
                it = e['params']['intensity']
                if isinstance(it, dict):
                    for k in it['keys']:
                        k['v'] = round(k['v'] * 1.2, 4)
                else:
                    e['params']['intensity'] = round(float(it) * 1.2, 4)
    for c in track(p, 'Licht & Schatten')['clips']:
        if c['name'].startswith('Szene B'):
            c['effects'][0]['mask']['softness'] = 0.12
            c['effects'][0]['params']['stops'] = K((0, -4.0), (0.55, -4.0), (0.70, 0.0))

    # Felix: Maske etwas größer (kein Licht-Saum), gerichtetes Kantenlicht
    for c in track(p, 'Person vorn')['clips']:
        for mk in c.get('masks', []):
            if mk.get('type') == 'subject':
                mk['expand'] = MASK_GROW
        nm = scene_of(c['name'])
        if nm in RIM:
            src, it = RIM[nm]
            # B: Arme und Hände von oben hinten angestrahlt (in der Vorlage die hellsten Flächen der Szene)
            wd, dp, sp, tx = (10.0, 1.6, 0.5, 0.8) if nm == 'B' else (7.0, 1.2, 0.3, 0.5)
            c['effects'].append(effect('rim_light', {'intensity': it, 'width': wd, 'source': src, 'spread': sp,
                                                     'depth': dp, 'texture': tx, 'color': [0.95, 0.98, 1.0]}))

    # Licht-Blüte 3,9 s kleiner (Felix bleibt sichtbar)
    for tn in ('Licht hinten', 'Licht vorn'):
        for c in track(p, tn)['clips']:
            if c['name'].startswith('Übergang 3,9 s: Licht-Blüte'):
                for e in c['effects']:
                    if e['type'] == 'stage_light':
                        e['params']['size'] = K((0, 0.035), (0.33, 0.05), (0.70, 0.04))
                        it = e['params']['intensity']
                        for k in (it['keys'] if isinstance(it, dict) else []):
                            k['v'] = round(k['v'] * 0.55, 4)

    s.call('save_version', note='v5: Streifen aus hellen Stellen, Hereinfallen mit Spalten-Nachzug, Überblenden nach '
                                'Helligkeit, Felix oben in B, Kantenlicht statt Umriss', author='ki')
    s.save()
    print(json.dumps({'pid': pid}))


if __name__ == '__main__':
    main()
