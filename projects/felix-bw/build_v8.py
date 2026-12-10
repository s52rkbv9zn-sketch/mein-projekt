#!/usr/bin/env python3
"""Felix-S/W-Edit v8 (Feedback zu v7: „Felix sieht nicht so gut/real aus wie Hyunjin in der Vorlage“ und
„bei 2,15 s ist der Clip doof“ – Arme vor dem Gesicht, schwarz auf schwarz).

Gemessen (Gesicht, Vorlage gegen v7, gleiche Messung): Felix' Gesicht war zu 30–60 % reines Weiß (Hyunjin fast 0 %,
Mittelwert 0,45–0,65), 2–3-mal so viel Feinzeichnung (Schärfe/Klarheit wirken wie ein KI-Filter) und ein Drittel größer
im Bild. Nimmt das v7-Projekt (Kopie, v7 bleibt) und ändert nur Felix:

* Tonwerte ohne Abschneiden der Lichter, dazu eine S-Kurve (Kontrast wie Hyunjin: Haut mit Schattierung, kein weißes
  Gesicht), keine Schärfe/Klarheit, leichter Lichter-Schimmer (wie Bühnenvideo), echte Bewegungsunschärfe aus dem
  Clip (Verschluss 360°).
* Felix 0,85-mal so groß (Gesichtshöhe wie Hyunjin, ca. 0,18 der Bildhöhe).
* Szene D (1,9 s): statt Arme vor dem Gesicht (felix_b 1,10 s) Hand am Kopf mit sichtbarem Gesicht (felix_b 2,18 s,
  wie Hyunjin in der Vorlage). Die 120-fps-Datei muss das Fenster enthalten (interp60.py --only …, --media120).

    STAREDIT_HOME=… STAREDIT_RVM=… python3 build_v8.py V7-PROJEKT --media120 felix_b=…/clips120_v8/felix_b.mp4 \
        --faces120 …/clips120_v4/faces.json
    danach: tone_v3.py NEUE-PID VORLAGE --workers 4, render --res 1080p --fps 60 --workers 4 --bitrate 20M
"""
import json
import os
import shutil
import sys
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'staredit'))
sys.path.insert(0, HERE)
from build_v3 import framing, track            # noqa: E402
from staredit.library import Library           # noqa: E402
from staredit.tools import Session              # noqa: E402

NAME = 'Felix_SW_v8'
LEVELS = {'in_black': 0.08, 'in_white': 0.82, 'gamma': 1.0, 'out_black': 0.0, 'out_white': 1.0}
S_CURVE = [[0, 0], [0.25, 0.15], [0.5, 0.5], [0.75, 0.88], [1, 1]]   # hell wie Hyunjin, aber Haut mit Schattierung
GLOW = {'amount': 0.4, 'radius': 14.0, 'soft': 0.5}
MOTION_BLUR = {'on': True, 'shutter': 360.0, 'samples': 6, 'content': True}
SIZE = 0.85
D_START, D_SRC = 1.9, 2.18          # Szene D: neuer Quell-Ausschnitt (felix_b)


def eff(kind, params):
    return {'id': 'e' + uuid.uuid4().hex[:8], 'type': kind, 'on': True, 'mix': 1.0, 'params': params}


def mul_keys(tf, key, f):
    v = tf.get(key, 1.0)
    if isinstance(v, dict):
        for k in v['keys']:
            k['v'] = round(k['v'] * f, 5)
    else:
        tf[key] = round(float(v) * f, 5)


def keys(pairs):
    return {'keys': [{'t': round(t, 4), 'v': round(v, 5), 'i': i} for t, v, i in pairs]}


def main():
    src_pid = sys.argv[1]
    arg = lambda k, d=None: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d   # noqa: E731
    name = arg('--name', NAME)
    media120 = dict(x.split('=', 1) for x in arg('--media120', '').split(',') if '=' in x)
    lib = Library(os.environ['STAREDIT_HOME'])
    for q in lib.list_projects():
        if q.get('name') == name:
            shutil.rmtree(lib.path(q['id']), ignore_errors=True)
    pid = lib.duplicate(src_pid, name)
    s = Session.open(lib, pid)
    p = s.p
    while track(p, 'Vorlage · Helligkeit'):                 # wird mit tone_v3.py neu bestimmt
        s.call('remove_track', track=track(p, 'Vorlage · Helligkeit')['id'])

    # neue 120-fps-Dateien (gleiche Zeitachse, zusätzliche Zwischenbild-Fenster)
    for mid, m in p['media'].items():
        base = os.path.basename(m.get('path', ''))
        if base[:-4] in media120 and '/clips120' in m['path']:
            m['path'] = os.path.abspath(media120[base[:-4]])

    W, H = p['settings']['width'], p['settings']['height']
    faces = json.load(open(arg('--faces120')))
    main_tr, front = track(p, 'KI-Video'), track(p, 'Person vorn')
    for tr in (main_tr, front):
        for c in tr['clips']:
            if abs(c['start'] - D_START) < 0.01:
                med = p['media'][c['media']]
                crop = med.get('crop') or [0, 0, med['width'], med['height']]
                L = c['dur'] * 0.5
                _, kx, ky = framing(faces['felix_b'], crop, D_SRC, L, W, H)
                c['src_in'] = D_SRC
                c['name'] = c['name'].replace('1.10 s', '%.2f s' % D_SRC)
                c['transform']['anchor_x'] = keys(kx)
                c['transform']['anchor_y'] = keys(ky)
            if abs(c['start'] - D_START) >= 0.01:          # D bleibt groß (Hyunjin füllt dort das Bild)
                mul_keys(c['transform'], 'scale', SIZE)

    for c in front['clips']:
        c['effects'] = [e for e in c['effects'] if e['type'] not in ('sharpen', 'clarity')]
        for e in c['effects']:
            if e['type'] == 'levels':
                e['params'] = dict(LEVELS)
        c['effects'].append(eff('curves', {'master': S_CURVE, 'red': [[0, 0], [1, 1]], 'green': [[0, 0], [1, 1]],
                                           'blue': [[0, 0], [1, 1]]}))
        c['effects'].append(eff('highlight_glow', dict(GLOW)))
        c['motion_blur'] = dict(MOTION_BLUR)
    s.call('save_version', note='v8: Felix natürlicher (kein weißes Gesicht, weicher, kleiner, Bewegungsunschärfe), '
                                'Szene D neuer Ausschnitt', author='ki')
    s.save()
    print(json.dumps({'pid': pid}))


if __name__ == '__main__':
    main()
