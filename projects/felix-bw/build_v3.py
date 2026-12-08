#!/usr/bin/env python3
"""Felix-S/W-Edit v3 (Feedback: Übergänge besser, Zeitlupe wie in der Vorlage, Lichter wie in der Vorlage).

Baut aus dem Nachbau-Projekt (staredit make + finish.py) ein neues, bearbeitbares Projekt:

* Szenen wie die Vorlage (Bild für Bild bei 60 fps bestimmt): je Runde 8 Aufnahmen, die Vorlage ist ein Loop
  (311 Bilder), Runde 2 hat dieselben Übergänge/Lichter, aber andere Felix-Stellen (Clips wechseln sich ab).
* Zeitlupe 0,5x in jeder Szene: Quellen per KI (RIFE) auf 120 fps, also bei 60 fps Ausgabe jedes Bild ein eigenes.
* Übergänge als Keyframe-Ebene „Übergänge“ (Pixel-Schmieren, Schwarz, Zoom-Unschärfe, Glitch-Blöcke, Unschärfe unter
  dem Licht) plus Überblendungen am Schnitt, gemessen an den Bildern der Vorlage:
    0,50–0,73 s  senkrechte Pixel-Streifen -> Schwarz -> Streifen lösen sich auf
    1,08–1,25 s  Überblendung, Scheinwerfer geht dabei an
    1,80–1,98 s  Pixel-Schmier-Wischer schräg nach links oben
    2,37–2,57 s  Lichtschwenk mit Strahlen + Glitch-Blöcke
    2,97–3,20 s  waagerechter Schmier-Wischer durch Schwarz, neue Szene gleitet herein
    3,67–4,25 s  Licht-Blüte deckt den Schnitt (3,93 s), Unschärfe unter dem Licht
    4,30–4,60 s  Glitzer-Auflösen (Überblendung, kurzer Schatten)
    5,05–5,30 s  Zoom-Unschärfe + Strahlen von oben in die nächste Runde
* Lichter als Effekt „Bühnenlicht“ (Kern, Schein, Strahlen durch Dunst, Stern-Zacken, Linsen-Reflexe) je Szene:
  hinter Felix (Ebene „Licht hinten“, Felix per KI-Maske davor) und als Schein davor („Licht vorn“); Lage,
  Stärke und Größe der Scheinwerfer Bild für Bild aus staredit.analysis.lights (60 fps).
* Look: kühles Schwarz-Weiß wie die Vorlage (Mitteltöne a -3, b -4), Felix heller und kontrastreicher.

    STAREDIT_HOME=… python3 build_v3.py QUELL-PROJEKT VORLAGE_CLEAN.mp4 CLIPS120_ORDNER [--name Felix_SW_v3]
"""
import copy
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'staredit'))
sys.path.insert(0, HERE)
from staredit.library import Library            # noqa: E402
from staredit.tools import Session               # noqa: E402
from staredit import model                       # noqa: E402
from staredit.analysis import lights, video      # noqa: E402

FPS = 60
LOOP = 311 / 60.0
DUR = 10.217
SPEED = 0.5
COVER = 1.4                 # Randschutz-Zoom der Ebene „Vorlage · Kamera“ (vergrößert alles darunter)
FACE_H = 0.15 / COVER       # Gesichtshöhe im fertigen Bild 0,15 (Halbtotale wie die Vorlage)
FACE_Y = 0.5 - 0.14 / COVER # Gesicht im fertigen Bild bei 0,36 der Höhe
PUSH = 1.07                 # durchgehender Zoom je Szene
LEVELS = {'in_black': 0.09, 'in_white': 0.80, 'gamma': 0.92, 'out_black': 0.0, 'out_white': 1.0}
COOL = {'dark': [0.0, 0.0, 0.0], 'mid': [0.43, 0.5, 0.55], 'light': [0.95, 0.99, 1.0], 'amount': 1.0}

# Runde 1: Szenen (Name, Start, Ende) wie die Vorlage; Quellen je Runde (Clip, Sekunde im Clip)
SCENES = [('A', 0.000, 0.600), ('B', 0.600, 1.167), ('C', 1.167, 1.900), ('D', 1.900, 2.533),
          ('E', 2.533, 3.067), ('F', 3.067, 3.933), ('F2', 3.933, 4.400), ('G', 4.400, LOOP)]
SOURCES = [
    {'A': ('felix_a', 1.40), 'B': ('felix_b', 6.00), 'C': ('felix_a', 5.40), 'D': ('felix_b', 1.10),
     'E': ('felix_c1', 2.30), 'F': ('felix_b', 5.20), 'F2': ('felix_a', 6.40), 'G': ('felix_c3', 1.00)},
    {'A': ('felix_c1', 1.20), 'B': ('felix_b', 2.00), 'C': ('felix_c2', 0.00), 'D': ('felix_c1', 2.80),
     'E': ('felix_a', 2.50), 'F': ('felix_b', 4.40), 'F2': ('felix_a', 0.50), 'G': ('felix_c3', 2.00)},
]
DISSOLVE = {'C': 0.167, 'G': 0.10}          # Überblendung in diese Szene (Sekunden, mittig am Schnitt)
OWN = ('KI-Video', 'Vorlage · Licht hinten', 'Vorlage · Person vorn', 'Vorlage · Glitzer', 'Vorlage · Lichtquelle',
       'Vorlage · Balken', 'Vorlage · Unschärfe', 'Vorlage · Licht & Farbe', 'Licht hinten', 'Person vorn', 'Glitzer', 'Übergänge', 'Licht vorn')


def track(p, name):
    return next((t for t in p['tracks'] if t.get('name') == name), None)


def K(*pts, interp='easeInOut'):
    """Keyframes aus (t, v[, kurve])"""
    out = []
    for q in pts:
        t, v = q[0], q[1]
        i = q[2] if len(q) > 2 else interp
        out.append({'t': round(float(t), 4), 'v': [round(float(x), 4) for x in v] if isinstance(v, (list, tuple)) else round(float(v), 4), 'i': i})
    return {'keys': out}


def effect(etype, params, eid=None):
    return {'id': eid or model.new_id('e'), 'type': etype, 'on': True, 'mix': 1.0, 'params': params}


def adjust_clip(name, start, end, effects):
    c = model.new_clip(None, round(start, 4), round(end - start, 4), 0.0, kind='adjust')
    c['name'] = name
    c['effects'] = effects
    return c


# ------------------------------------------------------------------------------------------------ Ausschnitt
def framing(face, crop, s0, length, W, H):
    """Zoom und Anker (Gesicht waagerecht mittig, Höhe FACE_Y), Bildrand nie sichtbar"""
    cw, ch = crop[2], crop[3]
    sx0 = max(W / cw, H / ch)
    tt = np.array(face['t'])
    has = 'cx' in face
    sel = (tt >= s0 - 0.05) & (tt <= s0 + length + 0.05)
    if has and sel.sum() >= 2:
        fh = float(np.median(np.array(face['h'])[sel]))
    else:
        fh = 0.055
    scale = float(np.clip(FACE_H * H / (fh * ch * sx0), 1.0, 1.6))
    keys_x, keys_y = [], []
    n = max(2, int(round(length / 0.1)) + 1)
    for k in range(n):
        ts = s0 + length * k / (n - 1)
        cx = float(np.interp(ts, tt, face['cx'])) if has else 0.5
        cy = float(np.interp(ts, tt, face['cy'])) if has else 0.3
        z = scale * (1 + (PUSH - 1) * k / (n - 1))
        vw, vh = W / (sx0 * z) / cw, H / (sx0 * z) / ch                 # sichtbarer Anteil der Quelle
        ax = float(np.clip(cx, vw / 2 + 0.01, 1 - vw / 2 - 0.01))
        # Anker landet bei Bildmitte + y*H; Gesicht soll bei FACE_Y liegen: Anker = Gesicht + (0,5 - FACE_Y) * vh
        ay = cy + (0.5 - FACE_Y) * vh
        ay = float(np.clip(ay, vh / 2 + 0.01, 1 - vh / 2 - 0.01))
        t = (ts - s0) / SPEED
        keys_x.append((t, ax, 'linear'))
        keys_y.append((t, ay, 'linear'))
    return scale, keys_x, keys_y


# ------------------------------------------------------------------------------------------------ Lichter
def measured(m, t0, t1, off, pos_scale=1.0, imax=1.4, smax=0.5):
    """Keyframes (Lage, Stärke, Größe) des Scheinwerfers der Vorlage zwischen t0 und t1 (Sekunden der Vorlage),
    Zeiten relativ zum Clip (off = Clip-Start in der Vorlage)"""
    pos, inten, size = [], [], []
    for i, t in enumerate(m['t']):
        if t < t0 - 1e-6 or t > t1 + 1e-6 or i % 2:
            continue
        x, y, st, r = m['light'][i]
        # die Ebene liegt unter der Vorlage-Kamera (Randschutz-Zoom): Lage und Größe dafür zurückrechnen
        pos.append((t - off, [0.5 + (x - 0.5) / COVER, 0.5 + (y - 0.5) / COVER], 'linear'))
        inten.append((t - off, min(imax, st * 0.95), 'linear'))
        size.append((t - off, min(smax, max(0.025, r * 0.55 / COVER)), 'linear'))
    # Lage glätten (Messung springt in verwischten Bildern)
    if len(pos) > 4:
        xs = np.array([q[1] for q in pos])
        k = np.ones(5) / 5
        sm = np.stack([np.convolve(np.pad(xs[:, j], 2, mode='edge'), k, mode='valid') for j in range(2)], 1)
        pos = [(q[0], list(sm[n]), 'linear') for n, q in enumerate(pos)]
    return pos, inten, size


def light(name, start, end, base, keys):
    p = dict({'position': [0.5, 0.4], 'intensity': 0.0, 'size': 0.08, 'core': 0.4, 'rays': 0.0, 'ray_count': 9,
              'ray_dir': -90.0, 'ray_spread': 1.0, 'ray_length': 0.6, 'ray_turn': 0.0, 'star': 0.0, 'star_points': 4,
              'ghosts': 0.0, 'haze': 0.0, 'color': [0.92, 0.97, 1.0], 'seed': 5}, **base)
    for k, v in keys.items():
        p[k] = K(*v)
    return adjust_clip(name, start, end, [effect('stage_light', p)])


def light_plan(m, o):
    """Lichter einer Runde (o = Versatz der Runde in Sekunden): Liste (Ebene, Clip)"""
    back, front = [], []
    # A: Gegenlicht hinter Felix, weicher Strahlenfächer nach oben (Intro-Glühen)
    back.append(light('Licht A: Gegenlicht', o + 0.0, o + 0.60,
                      {'position': [0.5, 0.66], 'size': 0.10, 'core': 0.35, 'rays': 0.9, 'ray_count': 7, 'ray_dir': -90,
                       'ray_spread': 0.35, 'ray_length': 0.75, 'haze': 0.4, 'seed': 3},
                      {'intensity': [(0, 0.55), (0.25, 0.8), (0.48, 0.75), (0.56, 0.0)]}))
    # B: Scheinwerfer-Fächer von oben
    back.append(light('Licht B: Strahlen von oben', o + 0.60, o + 1.25,
                      {'position': [0.5, -0.03], 'size': 0.05, 'core': 0.6, 'rays': 1.6, 'ray_count': 11, 'ray_dir': 90,
                       'ray_spread': 0.55, 'ray_length': 1.0, 'haze': 0.3, 'seed': 8},
                      {'intensity': [(0, 0.0), (0.10, 1.0), (0.45, 0.85), (0.62, 0.0)],
                       'ray_turn': [(0, -6.0, 'linear'), (0.65, 6.0, 'linear')]}))
    # C: Spot mit Stern und Reflexen (Lage/Stärke wie die Vorlage), geht in der Überblendung an
    pos, inten, size = measured(m, 1.10, 1.80, 1.083)
    inten = [(0, 0.0)] + [q for q in inten if q[0] > 0.06] + [(1.80 - 1.083 + 0.05, 0.0)]
    back.append(light('Licht C: Spot', o + 1.083, o + 1.90,
                      {'core': 0.7, 'star': 0.7, 'ghosts': 0.5, 'haze': 0.35, 'seed': 4},
                      {'position': pos, 'intensity': inten, 'size': size}))
    # D->E: Lichtschwenk mit Strahlen (vor Felix, wie in der Vorlage)
    front.append(light('Übergang 2,4 s: Lichtschwenk', o + 2.35, o + 2.58,
                       {'position': [0.30, 0.35], 'size': 0.07, 'core': 0.6, 'rays': 1.5, 'ray_count': 5, 'ray_dir': 0,
                        'ray_spread': 0.25, 'ray_length': 0.9, 'haze': 0.3, 'seed': 6},
                       {'intensity': [(0, 0.0), (0.06, 1.1), (0.15, 0.9), (0.23, 0.0)],
                        'ray_turn': [(0, -30.0, 'linear'), (0.23, 70.0, 'linear')]}))
    # E: Lichtkegel von rechts unten durch den Dunst
    back.append(light('Licht E: Kegel von unten', o + 2.533, o + 3.0,
                      {'position': [0.97, 0.88], 'size': 0.06, 'core': 0.3, 'rays': 1.4, 'ray_count': 3, 'ray_dir': -150,
                       'ray_spread': 0.10, 'ray_length': 1.2, 'haze': 0.6, 'seed': 2},
                      {'intensity': [(0, 0.0), (0.06, 0.85), (0.40, 0.8), (0.467, 0.0)]}))
    # F: Spot hinter Felix wird stärker -> Licht-Blüte vor Felix deckt den Schnitt (3,93 s)
    pos, inten, size = measured(m, 3.33, 4.20, 3.30, imax=0.6, smax=0.05)
    back.append(light('Licht F: Spot', o + 3.30, o + 4.25,
                      {'core': 0.9, 'ghosts': 0.4, 'haze': 0.4, 'seed': 9},
                      {'position': pos, 'intensity': [(0, 0.0)] + [q for q in inten if q[0] > 0.05] + [(0.95, 0.0)], 'size': size}))
    front.append(light('Übergang 3,9 s: Licht-Blüte', o + 3.60, o + 4.30,
                       {'position': [0.52, 0.50], 'core': 0.5, 'haze': 0.5, 'seed': 9},
                       {'intensity': [(0, 0.0), (0.12, 0.4), (0.30, 0.95), (0.36, 1.0), (0.55, 0.55), (0.70, 0.0)],
                        'size': [(0, 0.06), (0.33, 0.13), (0.70, 0.08)],
                        'position': [(0, [0.50, 0.50], 'linear'), (0.30, [0.55, 0.49], 'linear'), (0.55, [0.78, 0.40], 'linear')]}))
    # F2: Licht rechts hinten mit Reflexen (bis 4,2 s)
    pos, inten, size = measured(m, 3.95, 4.22, 3.933, imax=0.6, smax=0.04)
    back.append(light('Licht F2: rechts hinten', o + 3.933, o + 4.30,
                      {'core': 0.9, 'ghosts': 0.6, 'haze': 0.4, 'seed': 12},
                      {'position': pos, 'intensity': [(0, 0.7)] + [q for q in inten if q[0] > 0.02] + [(0.367, 0.0)], 'size': size}))
    # G -> nächste Runde: Strahlen von oben im Zoom-Übergang
    front.append(light('Übergang 5,2 s: Strahlen', o + 5.05, o + 5.45,
                       {'position': [0.5, -0.04], 'size': 0.05, 'core': 0.5, 'rays': 1.5, 'ray_count': 10, 'ray_dir': 90,
                        'ray_spread': 0.6, 'ray_length': 1.0, 'haze': 0.3, 'seed': 13},
                       {'intensity': [(0, 0.0), (0.13, 1.0), (0.22, 0.8), (0.40, 0.0)],
                        'ray_turn': [(0, 10.0, 'linear'), (0.40, -10.0, 'linear')]}))
    return back, front


# ------------------------------------------------------------------------------------------------ Übergänge
def transitions_plan(o):
    out = []
    # 0,50–0,73: alte Szene wird ab der Mitte nach unten gestreckt -> Schwarz -> neue Szene baut sich von oben auf
    # (Startlinie wandert nach unten, darunter gestreckte Pixelstreifen), wie die Vorlage Bild für Bild
    out.append(adjust_clip('Übergang 0,6 s: Streifen-Schwarz', o + 0.467, o + 0.767, [
        effect('pixel_smear', {'amount': K((0, 0, 'linear'), (0.04, 0.0, 'linear'), (0.05, 1.0, 'linear'), (0.27, 1.0), (0.30, 0.0)),
                               'start': K((0, 0.6, 'linear'), (0.05, 0.5), (0.12, 0.15, 'linear'), (0.18, 0.3), (0.30, 1.0)),
                               'length': 900.0, 'angle': 90.0, 'band': 14.0, 'variation': 0.7, 'mode': 'mean', 'rate': 20.0,
                               'start_jitter': 0.08, 'seed': 7}),
        effect('exposure', {'stops': K((0, 0), (0.05, 0.0), (0.09, -4.0, 'linear'), (0.15, -4.0, 'linear'), (0.18, -0.5), (0.21, 0.0)),
                            'offset': 0.0})]))
    # 1,80–1,98: Schmier-Wischer schräg nach links oben (Pixel ziehen, weich)
    out.append(adjust_clip('Übergang 1,9 s: Schmier-Wischer', o + 1.783, o + 1.983, [
        effect('pixel_smear', {'amount': K((0, 0), (0.117, 1.0), (0.2, 0.0)), 'length': 380.0, 'angle': -155.0,
                               'band': 22.0, 'variation': 0.8, 'mode': 'max', 'rate': 30.0, 'seed': 11}),
        effect('directional_blur', {'length': K((0, 0), (0.117, 60.0), (0.2, 0.0)), 'angle': -155.0})]))
    # 2,37–2,57: Glitch-Blöcke + kurzes Schmieren während des Lichtschwenks
    out.append(adjust_clip('Übergang 2,5 s: Glitch-Blöcke', o + 2.40, o + 2.583, [
        effect('glitch', {'intensity': K((0, 0), (0.07, 0.75), (0.13, 0.75), (0.183, 0.0)), 'slices': 6, 'shift': 50.0,
                          'rgb_shift': 0.0, 'blocks': 0.9, 'rate': 30.0, 'seed': 5}),
        effect('pixel_smear', {'amount': K((0, 0), (0.08, 0.6), (0.183, 0.0)), 'length': 260.0, 'angle': 0.0, 'band': 26.0,
                               'variation': 0.9, 'mode': 'max', 'rate': 30.0, 'seed': 13})]))
    # 2,97–3,20: waagerechter Schmier-Wischer durch Schwarz (beginnt erst bei 3,0 s, neue Szene noch kurz streifig)
    out.append(adjust_clip('Übergang 3,1 s: Wischer durch Schwarz', o + 2.967, o + 3.217, [
        effect('pixel_smear', {'amount': K((0, 0, 'linear'), (0.03, 0.0, 'linear'), (0.05, 1.0), (0.15, 1.0), (0.20, 0.5), (0.25, 0.0)),
                               'length': 480.0, 'angle': 180.0, 'band': 20.0, 'variation': 0.85, 'mode': 'max', 'rate': 30.0, 'seed': 17}),
        effect('directional_blur', {'length': K((0, 0, 'linear'), (0.03, 0.0, 'linear'), (0.05, 90.0), (0.13, 90.0), (0.20, 20.0), (0.25, 0.0)),
                                    'angle': 0.0}),
        effect('exposure', {'stops': K((0, 0, 'linear'), (0.03, 0.0, 'linear'), (0.05, -1.5), (0.07, -4.0, 'linear'), (0.117, -4.0, 'linear'),
                                       (0.15, -0.4), (0.2, 0.0)), 'offset': 0.0})]))
    # 3,70–4,10: Unschärfe unter der Licht-Blüte
    out.append(adjust_clip('Übergang 3,9 s: Unschärfe unter dem Licht', o + 3.70, o + 4.15, [
        effect('gaussian_blur', {'radius': K((0, 0), (0.23, 16.0), (0.30, 14.0), (0.45, 0.0)), 'horizontal': 1.3, 'vertical': 1.0})]))
    # 4,37–4,43: kurzer Schatten im Glitzer-Auflösen
    out.append(adjust_clip('Übergang 4,4 s: Glitzer-Schatten', o + 4.35, o + 4.47, [
        effect('exposure', {'stops': K((0, 0), (0.05, -1.3), (0.12, 0.0)), 'offset': 0.0})]))
    # 5,05–5,30: Zoom-Unschärfe in die nächste Runde
    out.append(adjust_clip('Übergang 5,2 s: Zoom', o + 5.033, o + 5.317, [
        effect('zoom_blur', {'amount': K((0, 0, 'linear'), (0.10, 0.0, 'linear'), (0.15, 0.22), (0.19, 0.25), (0.283, 0.0)), 'center': [0.5, 0.42]})]))
    return out


def main():
    src_pid, ref, c120 = sys.argv[1:4]
    name = sys.argv[sys.argv.index('--name') + 1] if '--name' in sys.argv else 'Felix_SW_v3'
    lib = Library(os.environ['STAREDIT_HOME'])
    for q in lib.list_projects():
        if q.get('name') == name:
            shutil.rmtree(lib.path(q['id']), ignore_errors=True)
    pid = lib.duplicate(src_pid, name)
    s = Session.open(lib, pid)
    p = s.p
    W, H = p['settings']['width'], p['settings']['height']
    p['settings']['duration'] = DUR
    old_media = {m['name']: m for m in p['media'].values()}
    for n in OWN:
        while track(p, n) and n != 'KI-Video':
            s.call('remove_track', track=track(p, n)['id'])
    main_tr = track(p, 'KI-Video')
    main_tr['clips'] = []
    # Das „Zoom-Echo“ bei 5,07 s ist hier eine Fehlerkennung (Kopie 2,6x bei 95 % Deckkraft; die Vorlage zeigt dort nur
    # Bewegungsspuren und Strahlen) – der Übergang „5,2 s: Zoom“ übernimmt diese Stelle
    gl = track(p, 'Vorlage · Glitch')
    if gl:
        gl['clips'] = [c for c in gl['clips'] if not any(e['type'] == 'ref_echo' for e in c['effects'])]

    # Medien: 120 fps (Zeitlupe)
    faces_path = os.path.join(c120, 'faces.json')
    mids, faces = {}, {}
    for n in ('felix_a', 'felix_b', 'felix_c1', 'felix_c2', 'felix_c3'):
        r = s.call('import_media', path=os.path.join(c120, n + '.mp4'), person='Felix', name=n + '_120.mp4')
        mids[n] = r['media']
        crop = (old_media.get(n + '.mp4') or {}).get('crop')
        if crop:
            p['media'][r['media']]['crop'] = crop
    if os.path.exists(faces_path):
        faces = json.load(open(faces_path))
    for n, mid in mids.items():
        if n not in faces:
            m = p['media'][mid]
            faces[n] = video.face_track(m['path'], 0.0, m['duration'], crop=m.get('crop'), fps=15)
    json.dump(faces, open(faces_path, 'w'))

    # Szenen
    plan = []
    for rnd, srcs in enumerate(SOURCES):
        o = rnd * LOOP
        for nm, a, b in SCENES:
            a, b = o + a, min(DUR, o + b)
            if a >= DUR - 1e-3:
                continue
            clip, s0 = srcs[nm]
            plan.append((nm + ("'" if rnd else ''), nm, a, b, clip, s0))
    for label, nm, a, b, clip, s0 in plan:
        mid = mids[clip]
        med = p['media'][mid]
        crop = med.get('crop') or [0, 0, med['width'], med['height']]
        dur = b - a
        cid = s.call('add_clip', track=main_tr['id'], start=round(a, 4), dur=round(dur, 4), media=mid, src_in=round(s0, 4))['clip']
        c = next(x for x in main_tr['clips'] if x['id'] == cid)
        c['name'] = 'Szene %s (%s %.2f s, Zeitlupe)' % (label, clip, s0)
        c['time'] = {'speed': SPEED, 'reverse': False, 'interp': 'nearest'}
        scale, kx, ky = framing(faces[clip], crop, s0, dur * SPEED, W, H)
        c['transform'] = {'scale': K((0, scale), (dur, scale * PUSH, 'linear')), 'anchor_x': K(*kx), 'anchor_y': K(*ky),
                          'y': 0.0}
        if nm == 'F':                                  # gleitet nach dem Schmier-Wischer von rechts herein
            c['transform']['x'] = K((0, 0.16, 'expoOut'), (0.20, 0.0, 'linear'))
        c['effects'] = [effect('levels', dict(LEVELS))]
        if nm in DISSOLVE:
            s.call('set_transition', clip=cid, type='dissolve', dur=DISSOLVE[nm], align=0.5)
    base = p['tracks'].index(main_tr)

    # Lichter
    m = json.load(open(os.path.join(s.dir, 'lights60.json'))) if os.path.exists(os.path.join(s.dir, 'lights60.json')) else None
    if m is None:
        m = lights.measure(ref, FPS)
        json.dump(m, open(os.path.join(s.dir, 'lights60.json'), 'w'))
    back_t = s.call('add_track', kind='adjust', name='Licht hinten', index=base + 1)['track']
    front_v = s.call('add_track', kind='video', name='Person vorn', index=base + 2)['track']
    glit_t = s.call('add_track', kind='video', name='Glitzer', index=base + 3)['track']
    cam = track(p, 'Vorlage · Kamera')
    front_t = s.call('add_track', kind='adjust', name='Licht vorn', index=p['tracks'].index(cam))['track']
    trans_t = s.call('add_track', kind='adjust', name='Übergänge', index=p['tracks'].index(cam) + 1)['track']
    tr = {t['id']: t for t in p['tracks']}
    for rnd in range(len(SOURCES)):
        o = rnd * LOOP
        back, front = light_plan(m, o)
        for c in back:
            if c['start'] < DUR - 0.02:
                c['dur'] = round(min(c['dur'], DUR - c['start']), 4)
                tr[back_t]['clips'].append(c)
        for c in front:
            if c['start'] < DUR - 0.02:
                c['dur'] = round(min(c['dur'], DUR - c['start']), 4)
                tr[front_t]['clips'].append(c)
        for c in transitions_plan(o):
            if c['start'] < DUR - 0.02:
                c['dur'] = round(min(c['dur'], DUR - c['start']), 4)
                tr[trans_t]['clips'].append(c)
    for t in (back_t, front_t, trans_t):
        model.sort_track(tr[t])
    # Licht vorn: schwacher Schein der hinteren Lichter vor Felix (35 %), damit das Licht ihn umfließt
    for c in tr[back_t]['clips']:
        f = copy.deepcopy(c)
        f['id'] = model.new_id('c')
        f['name'] = c['name'] + ' (Schein vorn)'
        e = f['effects'][0]
        e['id'] = model.new_id('e')
        it = e['params']['intensity']
        for kk in (it['keys'] if isinstance(it, dict) else []):
            kk['v'] = round(kk['v'] * 0.35, 4)
        e['params']['rays'] = round(float(e['params']['rays']) * 0.5, 3) if not isinstance(e['params']['rays'], dict) else e['params']['rays']
        e['params']['star'] = e['params']['star'] if isinstance(e['params']['star'], dict) else round(float(e['params']['star']) * 0.6, 3)
        e['params']['haze'] = 0.0
        tr[front_t]['clips'].append(f)
    model.sort_track(tr[front_t])

    # Person vorn: Felix per KI-Maske vor dem hinteren Licht
    for c in main_tr['clips']:
        d = copy.deepcopy(c)
        d['id'] = model.new_id('c')
        d['name'] = c['name'] + ' (vor dem Licht)'
        for e in d['effects']:
            e['id'] = model.new_id('e')
        d['masks'] = []
        tr[front_v]['clips'].append(d)
        s.call('add_mask', clip=d['id'], type='subject')
    model.sort_track(tr[front_v])

    # Intro: großes, leuchtendes Doppelbild von Felix hinter ihm (wie die riesige helle Silhouette der Vorlage)
    ghost_t = s.call('add_track', kind='video', name='Intro-Doppelbild', index=base + 1)['track']
    tr = {t['id']: t for t in p['tracks']}
    for c in main_tr['clips']:
        if not c['name'].startswith('Szene A'):
            continue
        d = copy.deepcopy(c)
        d['id'] = model.new_id('c')
        d['name'] = 'Doppelbild (Intro)'
        sc = d['transform']['scale']['keys']
        d['transform']['scale'] = K((0, sc[0]['v'] * 2.1, 'linear'), (c['dur'], sc[-1]['v'] * 2.3, 'linear'))
        d['transform']['y'] = 0.12
        d['transform']['opacity'] = K((0, 0.55), (c['dur'] - 0.12, 0.6), (c['dur'], 0.0))
        d['effects'] = [effect('levels', {'in_black': 0.04, 'in_white': 0.55, 'gamma': 1.1, 'out_black': 0.0, 'out_white': 1.0}),
                        effect('gaussian_blur', {'radius': 12.0, 'horizontal': 1.0, 'vertical': 1.0})]
        d['blend'] = 'screen'
        d['masks'] = []
        tr[ghost_t]['clips'].append(d)
        s.call('add_mask', clip=d['id'], type='subject')

    # Glitzer auf Felix in den Glitzer-Szenen (Stärke wie die Glitzermenge der Vorlage)
    for c in main_tr['clips']:
        if not c['name'].startswith('Szene G'):
            continue
        d = copy.deepcopy(c)
        d['id'] = model.new_id('c')
        d['name'] = 'Glitzer auf Felix'
        d['transition_in'] = None
        d['effects'] = [effect('levels', {'in_black': 0.0, 'in_white': 1.0, 'gamma': 1.0, 'out_black': 0.0, 'out_white': 0.0})]
        o = LOOP if c['start'] > LOOP - 0.1 else 0.0
        ks = []
        for i, t in enumerate(m['t']):
            tl = t + o - c['start']
            if -0.15 <= tl <= c['dur'] + 1e-6 and i % 2 == 0:
                ks.append((max(0.0, tl), float(np.clip((m['glitter'][i][0] - 40) / 70.0, 0, 1)), 'linear'))
        op = K(*ks) if len(ks) >= 2 else 1.0
        # dichte kleine Lichtpunkte (Pailletten) und wenige Funkel-Sterne, wie der Glitzer der Vorlage
        d['effects'].append(effect('particles', {'type': 'dust', 'count': 600, 'size': 2.4, 'speed': 18.0, 'direction': -90.0,
                                                 'opacity': op, 'color': [1.0, 1.0, 1.0], 'twinkle': 0.9, 'seed': 11}))
        d['effects'].append(effect('particles', {'type': 'sparkle', 'count': 140, 'size': 1.6, 'speed': 18.0, 'direction': -90.0,
                                                 'opacity': copy.deepcopy(op), 'color': [1.0, 1.0, 1.0], 'twinkle': 0.95, 'seed': 23}))
        d['effects'].append(effect('glow', {'threshold': 0.5, 'radius': 10.0, 'intensity': 0.8, 'color': [0.95, 0.98, 1.0], 'mode': 'screen'}))
        d['blend'] = 'screen'
        d['masks'] = []
        tr[glit_t]['clips'].append(d)
        s.call('add_mask', clip=d['id'], type='subject')
    model.sort_track(tr[glit_t])

    # Look: kühles Schwarz-Weiß wie die Vorlage
    p['grade'] = [effect('gradient_map', dict(COOL))]
    p.setdefault('ai', {})['v3'] = {'speed': SPEED, 'scenes': [(q[0], q[2], q[3], q[4], q[5]) for q in plan]}
    s.call('save_version', note='v3: Zeitlupe 0,5x (KI 120 fps), Übergänge und Lichter wie die Vorlage', author='ki')
    s.save()
    print(json.dumps({'pid': pid, 'szenen': len(plan)}))


if __name__ == '__main__':
    main()
