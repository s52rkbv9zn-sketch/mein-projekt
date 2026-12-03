"""Abgleich-Schleife: Edit und Vorlage Bild für Bild vergleichen und die Vorlage-Ebenen nachstellen.

Gemessen wird mit derselben Messung auf beiden Seiten (gleiche Größe, gleiche Zeilen), je Szene zwischen den
Schnitten der Vorlage:

  Helligkeit   Lab-L (Median) in ruhigen Bildern     -> ref_tone.darken der Szene (Clips heller/dunkler)
  Unschärfe    Schärfe relativ zur ruhigen Szene      -> ref_blur.rel_x/rel_y der Szene (stärker/schwächer)

Die Unschärfe wird bewusst relativ verglichen: die absolute Schärfe hängt vom Bildinhalt ab (eigene Clips ≠ Vorlage).
Effektbilder (Blitze, Schwarzbilder, S/W) übernimmt der Nachbau ohnehin ganz; sie zählen nicht zur Helligkeit.

Lernen: Jede Runde speichert ihre Korrekturen in der Bibliothek (learn/calibration.json). Der nächste Nachbau
startet mit dem Mittel aller bisherigen Korrekturen (learned_defaults -> build_tracks), so wird jede Vorlage
ein wenig genauer getroffen als die vorige.
"""
import copy
import json
import os
import time

import numpy as np
import cv2

from . import anim
from . import reconstruct
from .analysis.transfer import sharp_xy

LEARN_FILE = os.path.join('learn', 'calibration.json')
# heller als die Clips höchstens +6 L (sonst Rauschen); dunkler nur wenig (+3 L zum Standard 2): gleichmäßiges Abdunkeln
# macht Gesichter dunkel und rotstichig – ist die Vorlage viel dunkler, sorgt der Lichtkegel (ref_tone.spot) dafür
DARKEN_RANGE = (-4.0, 5.0)
MAX_LEARN = 20                       # gleitendes Mittel: neuere Projekte zählen weiter mit


# ------------------------------------------------------------------------------------------ Messen
def _measure(img):
    """(Helligkeit L-Median 0..100, Schärfe) eines Bildes; img RGB 0..1"""
    u8 = (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    L = cv2.cvtColor(u8, cv2.COLOR_RGB2LAB)[..., 0]
    g = cv2.cvtColor(u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    sx, sy = sharp_xy(g)
    return float(np.median(L)) * 100.0 / 255.0, 0.5 * (float(sx) + float(sy))


def _fps_n(p):
    ref = p.get('reference') or {}
    fps = float(ref.get('fps') or p['settings']['fps'])
    n = int(ref.get('frames') or 0)
    if not n:
        from .model import project_duration
        n = int(round(project_duration(p) * fps))
    return fps, n


def _states(p, fps, n):
    return [reconstruct.frame_state(p, i / fps) for i in range(n)]


def _calm(st):
    return not st['dark'] and st['fx'] < 0.5 and not st['glitch'] and not st['flat'] and min(st['rel']) >= 0.95


def measure(p, project_dir, scale=0.25, step=2, log=None, cancel=None):
    """Edit und Vorlage messen. Ruhige Bilder in Abständen von step, Unschärfe-Bilder alle (dort zählt jedes Bild).
    Gibt {Bild: ((L, Schärfe) Edit, (L, Schärfe) Vorlage)} und die Zustände je Bild zurück."""
    from .compositor import Renderer
    src = next((tr['id'] for tr in p['tracks'] if tr.get('ref_part') == 'source'), None)
    if src is None:
        raise ValueError('Projekt hat keine Vorlage zum Abgleichen (Nachbau mit Vorlage nötig)')
    fps, n = _fps_n(p)
    st = _states(p, fps, n)
    want = set(range(0, n, max(1, int(step))))
    for i in range(n):
        if min(st[i]['rel']) < 0.95 and not st[i]['dark']:
            want.update((i - 1, i, i + 1))
    frames = sorted(i for i in want if 0 <= i < n)
    r = Renderer(copy.deepcopy(p), scale=scale, preview=True, project_dir=project_dir)
    out = {}
    t0 = time.time()
    try:
        for k, i in enumerate(frames):
            if cancel is not None and cancel.is_set():
                raise RuntimeError('abgebrochen')
            T = i / fps
            out[i] = (_measure(r.frame(T)), _measure(r.frame(T, only=src)))
            if log and k and k % 100 == 0:
                log('Abgleich: %d/%d Bilder gemessen (%.0f s)' % (k, len(frames), time.time() - t0))
    finally:
        r.close()
    return out, st


# ------------------------------------------------------------------------------------------ Vergleichen
def _blocks(p, part, fps):
    tr = reconstruct.ref_tracks(p).get(part)
    if not tr:
        return []
    out = []
    for c in tr['clips']:
        a0 = int(round(c['start'] * fps))
        a1 = a0 + int(round(c['dur'] * fps))
        out.append((c, a0, a1))
    return out


def analyse(p, meas, st):
    """Abweichungen je Szene: Helligkeit (Vorlage − Edit) und Unschärfe-Verhältnis (Vorlage / Edit)"""
    fps, n = _fps_n(p)
    scenes = []
    for c, a0, a1 in _blocks(p, 'tone', fps):
        calm = [i for i in range(a0, a1) if i in meas and _calm(st[i])]
        if len(calm) < 2:
            continue
        dL = float(np.median([meas[i][1][0] - meas[i][0][0] for i in calm]))
        scenes.append({'clip': c['id'], 'name': c.get('name'), 'start': a0, 'end': a1, 'dL': round(dL, 2), 'frames': len(calm)})
    blur = []
    for c, a0, a1 in _blocks(p, 'blur', fps):
        calm = [i for i in range(a0, a1) if i in meas and _calm(st[i])]
        fr = [i for i in range(a0, a1) if i in meas and not st[i]['dark'] and min(st[i]['rel']) < 0.9]
        if len(calm) < 2 or not fr:
            continue
        be = float(np.median([meas[i][0][1] for i in calm]))
        br = float(np.median([meas[i][1][1] for i in calm]))
        if be <= 1e-6 or br <= 1e-6:
            continue
        ratios = []
        for i in fr:
            re_, rr = meas[i][0][1] / be, meas[i][1][1] / br
            ratios.append(rr / max(re_, 1e-3))
        g = float(np.exp(np.median(np.log(np.clip(ratios, 0.2, 5.0)))))
        blur.append({'clip': c['id'], 'name': c.get('name'), 'start': a0, 'end': a1, 'gain': round(g, 3), 'frames': len(fr),
                     'edit_rel': round(float(np.median([meas[i][0][1] / be for i in fr])), 3),
                     'ref_rel': round(float(np.median([meas[i][1][1] / br for i in fr])), 3)})
    dls = [abs(s['dL']) for s in scenes]
    gs = [abs(np.log(b['gain'])) for b in blur]
    return {'scenes': scenes, 'blur': blur,
            'brightness_err': round(float(np.median(dls)), 2) if dls else None,
            'blur_err': round(float(np.exp(np.median(gs))), 3) if gs else None}


# ------------------------------------------------------------------------------------------ Nachstellen
def _map_values(spec, fn):
    """fn auf einen (evtl. animierten) Wert anwenden"""
    if anim.is_animated(spec):
        out = copy.deepcopy(spec)
        for k in out['keys']:
            k['v'] = fn(k['v'])
        return out
    return fn(spec)


def _find(p, cid):
    for tr in p['tracks']:
        for c in tr['clips']:
            if c['id'] == cid:
                return c
    return None


def correct(p, rep, damping=0.8, dl_tol=1.5, blur_tol=0.12):
    """Korrekturen in die Vorlage-Ebenen schreiben; gibt die angewandten Änderungen zurück"""
    lo, hi = DARKEN_RANGE
    done = {'darken': [], 'blur': []}
    for s in rep['scenes']:
        if abs(s['dL']) < dl_tol:
            continue
        c = _find(p, s['clip'])
        e = next((e for e in (c or {}).get('effects', []) if e['type'] == 'ref_tone'), None)
        if e is None:
            continue
        delta = -damping * s['dL']                                   # Edit zu dunkel (dL > 0): weniger abdunkeln
        e['params']['darken'] = _map_values(e['params'].get('darken', 2.0),
                                            lambda v: round(float(np.clip(float(v) + delta, lo, hi)), 2))
        done['darken'].append({'scene': s['name'], 'dL': s['dL'], 'delta': round(delta, 2)})
    for b in rep['blur']:
        if abs(np.log(b['gain'])) < blur_tol:
            continue
        c = _find(p, b['clip'])
        e = next((e for e in (c or {}).get('effects', []) if e['type'] == 'ref_blur'), None)
        if e is None:
            continue
        g = float(np.clip(b['gain'], 0.5, 2.0)) ** damping

        def scale(v, g=g):
            v = float(v)
            return v if v >= 0.95 else round(float(np.clip(v * g, 0.02, 0.97)), 3)
        for k in ('rel_x', 'rel_y'):
            e['params'][k] = _map_values(e['params'].get(k, 1.0), scale)
        done['blur'].append({'scene': b['name'], 'gain': b['gain'], 'factor': round(g, 3)})
    return done


# ------------------------------------------------------------------------------------------ Lernen
def load_learned(lib_root):
    path = os.path.join(lib_root, LEARN_FILE)
    try:
        with open(path, encoding='utf-8') as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def learned_defaults(lib_root):
    """Startwerte für den nächsten Nachbau aus allen bisherigen Abgleichen"""
    d = load_learned(lib_root)
    n = int(d.get('n') or 0)
    if not n:
        return {}
    w = n / (n + 1.0)                    # wenige Abgleiche: vorsichtig übernehmen (1 Projekt: halb, 4: 80 %)
    return {'darken_offset': round(w * float(d.get('darken_offset', 0.0)), 3),
            'blur_gain': round(float(d.get('blur_gain', 1.0)) ** w, 4), 'n': n}


def learn(lib_root, project_id, done, rep_before, rep_after=None):
    """Korrekturen eines Abgleichs ins gleitende Mittel der Bibliothek übernehmen"""
    d = load_learned(lib_root)
    n = min(int(d.get('n', 0)), MAX_LEARN - 1)
    dk = [x['delta'] for x in done['darken']]
    bg = [np.log(x['factor']) for x in done['blur']]
    # auch Szenen ohne Korrektur zählen (Mittel über alle Szenen, nicht nur die abweichenden)
    ns = max(1, len(rep_before.get('scenes') or []))
    nb = max(1, len(rep_before.get('blur') or []))
    m_dark = float(np.sum(dk)) / ns
    m_blur = float(np.exp(np.sum(bg) / nb))
    d['darken_offset'] = round((float(d.get('darken_offset', 0.0)) * n + m_dark) / (n + 1), 3)
    d['blur_gain'] = round(float(np.exp((np.log(float(d.get('blur_gain', 1.0))) * n + np.log(m_blur)) / (n + 1))), 4)
    d['n'] = n + 1
    hist = d.setdefault('history', [])
    hist.append({'project': project_id, 'time': time.strftime('%Y-%m-%dT%H:%M:%S'), 'darken_mean': round(m_dark, 3),
                 'blur_factor': round(m_blur, 4), 'brightness_err': rep_before.get('brightness_err'),
                 'blur_err': rep_before.get('blur_err'),
                 'brightness_err_after': (rep_after or {}).get('brightness_err'), 'blur_err_after': (rep_after or {}).get('blur_err')})
    del hist[:-200]
    path = os.path.join(lib_root, LEARN_FILE)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as fh:
        json.dump(d, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, path)
    return d


# ------------------------------------------------------------------------------------------ Ablauf
def calibrate(session, rounds=1, scale=0.25, step=2, verify=True, log=None, cancel=None, learn_lib=True):
    """Abgleich-Schleife auf einem Projekt der Werkzeug-API (rückgängig machbar). rounds: Mess-/Korrektur-Runden;
    verify: danach noch einmal messen (zeigt die Verbesserung)."""
    log = log or (lambda m: None)
    p = session.p
    meas, st = measure(p, session.dir, scale, step, log, cancel)
    first = rep = analyse(p, meas, st)
    log('Abgleich vorher: Helligkeit ±%s L, Unschärfe-Faktor %s' % (rep['brightness_err'], rep['blur_err']))
    total = {'darken': [], 'blur': []}
    for r in range(max(1, int(rounds))):
        holder = {}

        def fn(pp, rep=rep):
            holder['done'] = correct(pp, rep)
            return []
        session.bulk('Abgleich mit der Vorlage (Runde %d)' % (r + 1), fn)
        done = holder['done']
        total['darken'] += done['darken']
        total['blur'] += done['blur']
        if not done['darken'] and not done['blur']:
            break
        if r + 1 < rounds or verify:
            meas, st = measure(session.p, session.dir, scale, step, log, cancel)
            rep = analyse(session.p, meas, st)
            log('Abgleich nach Runde %d: Helligkeit ±%s L, Unschärfe-Faktor %s' % (r + 1, rep['brightness_err'], rep['blur_err']))
    out = {'before': {k: first[k] for k in ('brightness_err', 'blur_err')},
           'after': {k: rep[k] for k in ('brightness_err', 'blur_err')} if rep is not first else None,
           'changes': total, 'scenes': rep['scenes'], 'blur': rep['blur']}
    if learn_lib and (total['darken'] or total['blur']):
        lib_root = session.lib.root
        out['learned'] = {k: v for k, v in learn(lib_root, p.get('id'), total, first, out['after']).items() if k != 'history'}
    return out
