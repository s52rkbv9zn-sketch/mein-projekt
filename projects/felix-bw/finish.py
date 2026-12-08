#!/usr/bin/env python3
"""Nachbau-Projekt (aus `staredit make`) für die dunkle Bühnen-Vorlage fertigstellen – alles als bearbeitbare Ebenen:

* falsch erkannte 3D-Streifen/Kreisblenden entfernen (die Vorlage hat dort gespiegelte Scheinwerfer, keine Blende)
* Farbangleich aus (der hob die dunkle Bühne um +14 L an), Schwarz tiefer (Tonwerte auf den Felix-Clips)
* Vorlage-Unschärfe halb so stark, nie unter 0,6 (der grelle Schein der Vorlage senkt die gemessene Schärfe mit)
* Lichtquellen der Vorlage Bild für Bild (staredit.analysis.lights) als Linsenreflex HINTER Felix
  („Vorlage · Licht hinten“ + „Vorlage · Person vorn“ = Felix per KI-Maske davor) und schwach als Schein davor
  („Vorlage · Lichtquelle“), damit das Licht nie das Gesicht zudeckt
* Glitzer auf dem Körper in den Glitzer-Fenstern der Vorlage („Vorlage · Glitzer“: Partikel nur auf der Person)

Mehrfach aufrufbar (eigene Ebenen werden neu gebaut, Abschwächungen nur einmal).

    STAREDIT_HOME=… STAREDIT_RVM=… python3 finish.py PROJEKT-ID VORLAGE.mp4
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'staredit'))
from staredit.library import Library          # noqa: E402
from staredit.tools import Session             # noqa: E402
from staredit.analysis import lights           # noqa: E402

FPS = 30
BLUR_SCALE, BLUR_MIN = 0.5, 0.6
LEVELS = {'in_black': 0.08, 'in_white': 1.0, 'gamma': 0.85, 'out_black': 0.0, 'out_white': 1.0}
GLITTER_N = 80             # ab so vielen Glitzerpunkten (Messbreite 320) ist es ein Glitzer-Bild
LIGHT_MIN = 0.45
FRONT = 0.35               # Anteil des Lichts vor der Person (Schein)
FLARE = {'ghosts': 0, 'streak': 0.35, 'color': [0.92, 0.97, 1.0]}
OWN_TRACKS = ('Vorlage · Lichtquelle', 'Vorlage · Licht hinten', 'Vorlage · Person vorn', 'Vorlage · Glitzer')


def track(p, name):
    return next((t for t in p['tracks'] if t.get('name') == name), None)


def windows(flags, gap=3, min_len=4):
    out, a = [], None
    for i, f in enumerate(list(flags) + [False] * (gap + 1)):
        if f and a is None:
            a, last = i, i
        elif f:
            last = i
        elif a is not None and i - last > gap:
            if last - a + 1 >= min_len:
                out.append((a, last + 1))
            a = None
    return out


def find_effect(p, eid):
    for tr in p['tracks']:
        for c in tr['clips']:
            for e in c['effects']:
                if e['id'] == eid:
                    return e
    raise KeyError(eid)


def copy_window(s, src, dst, ta, tb):
    """Clips der Spur src im Zeitfenster [ta, tb] als Kopie auf die Spur dst legen (gleiches Bild, gleiche Bewegung)"""
    made = []
    for c in list(track(s.p, src)['clips']):
        ca, cb = c['start'], c['start'] + c['dur']
        lo, hi = max(ta, ca), min(tb, cb)
        if hi - lo < 0.04:
            continue
        d = s.call('duplicate_clip', clip=c['id'], start=ca, track=track(s.p, dst)['id'])['clip']
        if lo - ca > 1e-3:
            parts = s.call('split_clip', clip=d, at=lo)
            s.call('delete_clip', clip=parts['left'])
            d = parts['right']
        if cb - hi > 1e-3:
            parts = s.call('split_clip', clip=d, at=hi)
            s.call('delete_clip', clip=parts['right'])
            d = parts['left']
        made.append(d)
    return made


def flare_track(s, name, index, dur, keys, scale):
    tid = s.call('add_track', kind='adjust', name=name, index=index)['track']
    cid = s.call('add_clip', track=tid, kind='adjust', start=0.0, dur=dur)['clip']
    eid = s.call('add_effect', target=cid, type='lens_flare', params=dict(FLARE, intensity=0.0, size=0.1))['effect']
    e = find_effect(s.p, eid)
    for k, v in keys.items():
        e['params'][k] = {'keys': [dict(x, v=round(x['v'] * scale, 3)) if k == 'intensity' else x for x in v]}
    return tid


def main():
    pid, ref = sys.argv[1:3]
    s = Session.open(Library(os.environ['STAREDIT_HOME']), pid)
    p = s.p
    done = p.setdefault('ai', {}).setdefault('finish', {})
    if not done and track(p, 'Vorlage · Lichtquelle'):           # erster Lauf (ältere Fassung) hatte schon rel halbiert
        done['blur_rel'] = True
    for name in OWN_TRACKS:
        while track(s.p, name):
            s.call('remove_track', track=track(s.p, name)['id'])
    main_tr = track(p, 'KI-Video')

    # 1) Streifen/Kreisblenden der Vorlage, die keine sind
    bars = track(p, 'Vorlage · Balken')
    for c in list(bars['clips'] if bars else []):
        s.call('delete_clip', clip=c['id'])

    # 2) Farbangleich aus, Schwarz tiefer
    for c in main_tr['clips']:
        for e in c['effects']:
            if e['type'] == 'color_match':
                s.call('set_value', clip=c['id'], path='effects.%s.params.strength' % e['id'], value=0.0)
        if not any(e['type'] == 'levels' for e in c['effects']):
            s.call('add_effect', target=c['id'], type='levels', params=LEVELS, index=0)

    # 3) Unschärfe abschwächen (Schärfe-Verhältnis und feste Wischlänge)
    f_rel = lambda x: max(BLUR_MIN, 1.0 - (1.0 - x) * BLUR_SCALE)
    f_len = lambda x: x * BLUR_SCALE if x > 0 else x
    todo = [(k, f_rel, 'blur_rel') for k in ('rel_x', 'rel_y')] + [(k, f_len, 'blur_len') for k in ('length', 'soft')]
    for c in track(p, 'Vorlage · Unschärfe')['clips']:
        for e in c['effects']:
            if e['type'] != 'ref_blur':
                continue
            for k, f, flag in todo:
                if done.get(flag):
                    continue
                v = e['params'][k]
                if isinstance(v, dict):
                    for kk in v['keys']:
                        kk['v'] = round(f(kk['v']), 4)
                else:
                    e['params'][k] = round(f(v), 4)
    done['blur_rel'] = done['blur_len'] = True

    # 4) Lichtquellen und Glitzer der Vorlage
    cache = os.path.join(s.dir, 'lights.json')
    if os.path.exists(cache):
        m = json.load(open(cache))
    else:
        m = lights.measure(ref, FPS)
        json.dump(m, open(cache, 'w'))
    n = len(m['t'])
    dur = p['settings'].get('duration') or max(c['start'] + c['dur'] for c in main_tr['clips'])
    gwin = windows([g[0] >= GLITTER_N for g in m['glitter']])
    in_glit = set(i for a, b in gwin for i in range(a, b))
    act = [m['light'][i][2] >= LIGHT_MIN and i not in in_glit for i in range(n)]
    keys = {'intensity': [], 'position': [], 'size': []}
    for i in range(n):
        t = round(i / float(FPS), 4)
        if t > dur:
            break
        if not any(act[max(0, i - 1):i + 2]) and i not in (0, n - 1):
            continue
        x, y, st, r = m['light'][i]
        keys['intensity'].append({'t': t, 'v': round(min(1.3, st * 0.8), 3) if act[i] else 0.0, 'i': 'linear'})
        keys['position'].append({'t': t, 'v': [round(x, 4), round(y, 4)], 'i': 'linear'})
        keys['size'].append({'t': t, 'v': round(max(0.03, r * 0.8), 4), 'i': 'linear'})

    base = s.p['tracks'].index(main_tr)
    flare_track(s, 'Vorlage · Licht hinten', base + 1, dur, keys, 1.0)
    front = s.call('add_track', kind='video', name='Vorlage · Person vorn', index=base + 2)['track']
    lwin = windows(act, gap=4, min_len=1)
    for a, b in lwin:
        for d in copy_window(s, 'KI-Video', 'Vorlage · Person vorn', max(0.0, (a - 2) / FPS), min(dur, (b + 2) / FPS)):
            s.call('add_mask', clip=d, type='subject')
    flare_track(s, 'Vorlage · Lichtquelle', None, dur, keys, FRONT)

    # 5) Glitzer auf dem Körper
    gt = s.call('add_track', kind='video', name='Vorlage · Glitzer', index=base + 3)['track']
    for a, b in gwin:
        for d in copy_window(s, 'KI-Video', 'Vorlage · Glitzer', a / float(FPS), min(dur, b / float(FPS))):
            cl = next(x for x in track(s.p, 'Vorlage · Glitzer')['clips'] if x['id'] == d)
            for e in list(cl['effects']):
                s.call('remove_effect', target=d, effect=e['id'])
            s.call('add_effect', target=d, type='levels', params={'out_white': 0.0})
            pe = s.call('add_effect', target=d, type='particles',
                        params={'type': 'sparkle', 'count': 600, 'size': 2.2, 'speed': 25.0, 'direction': -90.0,
                                'opacity': 1.0, 'color': [1.0, 1.0, 1.0], 'twinkle': 0.85, 'seed': 11})['effect']
            ks = []                                    # Stärke wie die Glitzermenge der Vorlage
            for i in range(a, b):
                t = i / float(FPS) - cl['start']
                if 0 <= t <= cl['dur']:
                    ks.append({'t': round(t, 4), 'v': round(min(1.0, max(0.0, (m['glitter'][i][0] - 40) / 70.0)), 3), 'i': 'linear'})
            if len(ks) >= 2:
                find_effect(s.p, pe)['params']['opacity'] = {'keys': ks}
            s.call('set_clip', clip=d, blend='screen', name='Glitzer')
            s.call('add_mask', clip=d, type='subject')
    s.call('save_version', note='Bühnen-Look: Schwarz, Licht hinter Felix, Glitzer, Unschärfe halb', author='ki')
    s.save()
    print(json.dumps({'licht_fenster': [(round(a / FPS, 2), round(b / FPS, 2)) for a, b in lwin],
                      'glitzer_fenster': [(round(a / FPS, 2), round(b / FPS, 2)) for a, b in gwin]}))


if __name__ == '__main__':
    main()
