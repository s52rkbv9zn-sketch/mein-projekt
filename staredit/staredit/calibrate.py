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
        cb = p.setdefault('reference', {}).setdefault('calib_blur', {})       # Gesamtfaktor je Block (fürs Lernen)
        cb[c['id']] = round(float(cb.get(c['id'], 1.0)) * g, 4)
        done['blur'].append({'scene': b['name'], 'gain': b['gain'], 'factor': round(g, 3)})
    return done


def _mean_value(spec, default):
    if anim.is_animated(spec):
        vs = [float(k['v']) for k in spec['keys']]
        return float(np.mean(vs)) if vs else default
    return default if spec is None else float(spec)


def estimate(p, rep):
    """Was hätte bei diesem Projekt gepasst? Gesamtwerte gegenüber einem Nachbau ohne Gelerntes, bezogen auf den
    Stand, in dem rep gemessen wurde: Versatz von ref_tone.darken (Mittel der Szenen) und Unschärfe-Stärke
    (geometrisches Mittel der Blöcke). Nicht nur die Nachbesserung, sonst lernt die Bibliothek zu wenig."""
    lo, hi = DARKEN_RANGE
    offs = []
    for s in rep.get('scenes') or []:
        c = _find(p, s['clip'])
        e = next((e for e in (c or {}).get('effects', []) if e['type'] == 'ref_tone'), None)
        if e is None:
            continue
        cur = _mean_value(e['params'].get('darken'), 2.0)
        offs.append(float(np.clip(cur - s['dL'], lo, hi)) - 2.0)        # 1 Stufe darken ≈ 1 L
    ref = p.get('reference') or {}
    g0 = float((ref.get('learned') or {}).get('blur_gain', 1.0))
    cb = ref.get('calib_blur') or {}
    gains = [g0 * float(cb.get(b['clip'], 1.0)) * float(np.clip(b['gain'], 0.5, 2.0)) for b in rep.get('blur') or []]
    return {'darken_offset': round(float(np.mean(offs)), 3) if offs else None,
            'blur_gain': round(float(np.exp(np.mean(np.log(gains)))), 4) if gains else None,
            'scenes': len(offs), 'blocks': len(gains)}


# ------------------------------------------------------------------------------------------ Klarheit (Detail)
DETAIL_SIDE = 540


def _detail(img):
    """(Feinzeichnung, mittlere Details) relativ zum Kontrast, auf DETAIL_SIDE Pixel Breite gemessen"""
    from .effects.reference import detail_bands
    h, w = img.shape[:2]
    im = cv2.resize(np.clip(img, 0, 1).astype(np.float32), (DETAIL_SIDE, max(8, int(round(DETAIL_SIDE * h / w)))),
                    interpolation=cv2.INTER_AREA)
    L = cv2.cvtColor(im, cv2.COLOR_RGB2LAB)[..., 0]
    f, m, b4 = detail_bands(L, DETAIL_SIDE)
    c = max(float(L.std()), 1.0)
    return float(np.abs(f).mean()) / c, float(np.abs(m).mean()) / c


def calibrate_detail(p, project_dir, video_track=None, step=4, rounds=2, strength=0.6, max_gain=(1.8, 2.0), log=None):
    """Schärfe/Klarheit je Szene der Vorlage angleichen: ruhige Bilder von Edit und Vorlage messen, Verhältnis der
    Feinzeichnung (relativ zum Kontrast) -> Effekt ref_detail auf den Clips der Szene. Nur schärfen, nie weicher
    machen (Unschärfe ist Sache von ref_blur). strength < 1: der Bildinhalt unterscheidet sich (eigene Clips), deshalb
    nur teilweise angleichen. Ändert p, gibt die Gewinne je Szene zurück."""
    from .compositor import Renderer
    log = log or (lambda m: None)
    src = next((tr['id'] for tr in p['tracks'] if tr.get('ref_part') == 'source'), None)
    if src is None:
        raise ValueError('Projekt hat keine Vorlage zum Abgleichen')
    fps, n = _fps_n(p)
    st = _states(p, fps, n)
    vt = video_track or next(tr for tr in p['tracks'] if tr.get('kind', 'video') == 'video' and not tr.get('ref_part')
                             and any(c.get('kind') == 'media' for c in tr['clips']))
    blocks = _blocks(p, 'tone', fps)
    gains = {}
    ref_cache = {}
    for r in range(max(1, int(rounds))):
        rr = Renderer(copy.deepcopy(p), scale=DETAIL_SIDE / float(p['settings']['width']), preview=False, project_dir=project_dir)
        res = []
        try:
            for c, a0, a1 in blocks:
                calm = [i for i in range(a0, a1) if i < n and _calm(st[i])][::max(1, int(step))]
                if len(calm) < 2:
                    continue
                e = np.array([_detail(rr.frame(i / fps)) for i in calm])
                if c['id'] not in ref_cache:
                    ref_cache[c['id']] = np.array([_detail(rr.frame(i / fps, only=src)) for i in calm])
                q = ref_cache[c['id']]
                ratio = np.median(q, 0) / np.maximum(np.median(e, 0), 1e-4)
                res.append((c, a0, a1, ratio))
        finally:
            rr.close()
        changed = False
        for c, a0, a1, ratio in res:
            T0, T1 = a0 / fps, a1 / fps
            for cl in vt['clips']:
                s0, s1 = cl['start'], cl['start'] + cl['dur']
                if min(s1, T1) - max(s0, T0) < 0.5 * min(cl['dur'], T1 - T0):
                    continue
                fx = next((x for x in cl.setdefault('effects', []) if x['type'] == 'ref_detail'), None)
                if fx is None:
                    fx = {'id': 'fx' + cl['id'][-6:] + 'dt', 'type': 'ref_detail', 'on': True,
                          'params': {'fine': 1.0, 'mid': 1.0, 'limit': 10.0}}
                    cl['effects'].append(fx)
                for k, j, gmax in (('fine', 0, max_gain[0]), ('mid', 1, max_gain[1])):
                    g = float(np.clip(ratio[j], 0.7, 2.5)) ** strength
                    old = float(fx['params'].get(k, 1.0))
                    new = float(np.clip(old * g, 1.0, gmax))
                    if abs(new - old) > 0.03:
                        changed = True
                    fx['params'][k] = round(new, 3)
                gains[cl['id']] = (fx['params']['fine'], fx['params']['mid'])
            log('Klarheit %s: Vorlage/Edit fein %.2f, mittel %.2f' % (c.get('name'), ratio[0], ratio[1]))
        if not changed:
            break
    return gains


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


def learn(lib_root, project_id, est, rep_before=None, rep_after=None):
    """Schätzung eines Projekts (estimate) in die Bibliothek übernehmen. Je Projekt zählt nur die neueste Schätzung
    (mehrmaliges Abgleichen desselben Projekts verzerrt nichts); gelernt wird das Mittel der neuesten Projekte."""
    if est.get('darken_offset') is None and est.get('blur_gain') is None:
        return load_learned(lib_root)
    d = load_learned(lib_root)
    projs = d.get('projects')
    if not isinstance(projs, dict):                        # altes Format: bisheriges Mittel als ein Eintrag
        projs = {}
        if d.get('n'):
            projs['_bisher'] = {'darken_offset': float(d.get('darken_offset', 0.0)),
                                'blur_gain': float(d.get('blur_gain', 1.0)), 'time': ''}
    old = projs.get(project_id) or {}
    ent = {'time': time.strftime('%Y-%m-%dT%H:%M:%S')}
    for k in ('darken_offset', 'blur_gain'):
        ent[k] = est[k] if est.get(k) is not None else old.get(k)
    projs[project_id] = ent
    projs = dict(sorted(projs.items(), key=lambda kv: kv[1].get('time') or '')[-MAX_LEARN:])
    dv = [float(v['darken_offset']) for v in projs.values() if v.get('darken_offset') is not None]
    bv = [np.log(float(v['blur_gain'])) for v in projs.values() if v.get('blur_gain')]
    d['darken_offset'] = round(float(np.mean(dv)), 3) if dv else 0.0
    d['blur_gain'] = round(float(np.exp(np.mean(bv))), 4) if bv else 1.0
    d['n'] = len(projs)
    d['projects'] = projs
    hist = d.setdefault('history', [])
    hist.append({'project': project_id, 'time': ent['time'], 'darken_offset': ent['darken_offset'],
                 'blur_gain': ent['blur_gain'], 'brightness_err': (rep_before or {}).get('brightness_err'),
                 'blur_err': (rep_before or {}).get('blur_err'),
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

    def snapshot():                                    # Stand unter der Sperre kopieren (Oberfläche kann parallel ändern)
        with session.lock:
            return json.loads(json.dumps(session.p))

    def run_measure():
        pp = snapshot()
        meas, st = measure(pp, session.dir, scale, step, log, cancel)
        rep = analyse(pp, meas, st)
        return rep, estimate(pp, rep)

    first, est = run_measure()
    rep = first
    pid = session.p.get('id')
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
            rep, est = run_measure()
            log('Abgleich nach Runde %d: Helligkeit ±%s L, Unschärfe-Faktor %s' % (r + 1, rep['brightness_err'], rep['blur_err']))
    out = {'before': {k: first[k] for k in ('brightness_err', 'blur_err')},
           'after': {k: rep[k] for k in ('brightness_err', 'blur_err')} if rep is not first else None,
           'changes': total, 'scenes': rep['scenes'], 'blur': rep['blur'], 'estimate': est}
    if learn_lib and (est.get('darken_offset') is not None or est.get('blur_gain') is not None):
        out['learned'] = {k: v for k, v in learn(session.lib.root, pid, est, first, out['after']).items()
                          if k not in ('history', 'projects')}
    return out
