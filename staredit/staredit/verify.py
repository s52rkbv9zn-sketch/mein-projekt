"""Prüfung des fertigen Videos gegen die Vorlage – Bestandteil für Bestandteil – und automatische Korrektur.

Ein Effekt gilt erst als umgesetzt, wenn er im gerenderten Video sichtbar ist und an der richtigen Stelle liegt.
Deshalb wird das Render mit DERSELBEN Analyse gemessen wie die Vorlage (analysis/transfer.py) und beide Baupläne
(blueprint.py) werden verglichen:

    Übergänge   Clipwechsel da, wo die Vorlage den Clip wechselt? Läuft der Clip weiter, wo die Vorlage im selben
                Clip bleibt (Regel 19)? Liegt der Schnitt auf demselben Bild?
    Bestandteile  je Unschärfe, Blitz, Schwarzbild, Helligkeitsstoß, Glitch, RGB-Split, Streifen, Echo, Kreisblende,
                Zoom-Stoß, Wischer: fehlt / zu früh / zu spät / zu kurz / zu lang / zu schwach / zu stark /
                falsche Art / falsche Richtung; Bestandteile, die die Vorlage gar nicht hat (zusätzlich)
    Bewegung    Verlauf der Kamera je Szene (Richtung und Stärke)

Korrekturen (fix): Keyframes der Vorlage-Ebenen im Bereich eines verschobenen Bestandteils zeitlich verschieben,
Unschärfe/Blitz lokal stärker oder schwächer stellen, ausgeschaltete Ebenen einschalten. Danach wird neu gerendert
und neu gemessen; eine Korrektur bleibt nur, wenn die Übereinstimmung besser wird."""
import copy
import json
import os
import tempfile

import numpy as np

from . import anim, blueprint as bpm
from .reconstruct import ref_tracks

TOL_T = 1                 # Bilder: so viel Versatz gilt noch als richtig
FAMILY_TRACK = {'blur': 'blur', 'flash': 'tone', 'pulse': 'tone', 'bw': 'tone', 'dark': 'tone', 'flat': 'glitch',
                'glitch': 'glitch', 'rgb': 'glitch', 'strips': 'bars', 'bars': 'bars', 'circle': 'bars', 'echo': 'blur',
                'push': 'camera', 'whip': 'camera', 'dissolve': None}
NAME = {'blur': 'Unschärfe', 'flash': 'Weißblitz', 'pulse': 'Helligkeitsstoß', 'bw': 'Schwarz-Weiß', 'dark': 'Schwarzbild',
        'flat': 'Farbfläche', 'glitch': 'Glitch', 'rgb': 'RGB-Split', 'strips': '3D-Streifen', 'bars': 'geteiltes Bild',
        'circle': 'Kreisblende', 'echo': 'Zoom-Echo', 'push': 'Zoom-Stoß', 'whip': 'Wischer', 'dissolve': 'Überblendung'}


def _fam(art):
    return art.split(':')[0]


def components(bp):
    """alle Bestandteile (aus Übergängen und Effekten) mit Zugehörigkeit"""
    out = []
    for tr in bp['übergänge']:
        for r in tr['bestandteile']:
            out.append(dict(r, fam=_fam(r['art']), wo='%s %s' % ('Clipwechsel' if tr['art'] == 'clipwechsel' else 'Übergang im Clip',
                                                                  bpm._clock(tr['zeit'])), schnitt=tr['schnitt_bild']))
    for r in bp['effekte']:
        out.append(dict(r, fam=_fam(r['art']), wo='Effekt %s' % bpm._clock(r['von']), schnitt=None))
    return out


def _strength(prof, fam, a, z, sp=None):
    """Spitze der Stärke einer Familie in den Bildern a..z (gleiches Maß für Vorlage und Edit)"""
    cur = bpm.intensity(prof, sp if sp is not None else bpm.camera_speed(prof)[0]).get(fam)
    if cur is None:
        return None
    a, z = max(0, a), min(len(cur), z + 1)
    return float(np.max(cur[a:z])) if z > a else None


def compare(ref_prof, edit_prof):
    """Bericht: je Übergang und Bestandteil ein Befund (status ok oder Liste von Fehlern)"""
    fps = float(ref_prof['fps'])
    rb, eb = bpm.blueprint(ref_prof), bpm.blueprint(edit_prof)
    rc, ec = components(rb), components(eb)
    findings, matched = [], set()
    # 1) Übergänge: Clipwechsel oder im selben Clip?
    e_cuts = [int(x) for x in edit_prof['bounds'][1:-1]]
    e_fx = [int(x) for x in (edit_prof.get('effect_cuts') or [])]
    for tr in rb['übergänge']:
        c = tr['schnitt_bild']
        near_cut = min(e_cuts, key=lambda x: abs(x - c)) if e_cuts else None
        has_cut = near_cut is not None and abs(near_cut - c) <= 2
        probs = []
        if tr['art'] == 'clipwechsel' and not has_cut:
            probs.append('Clipwechsel fehlt (Edit zeigt denselben Clip weiter)')
        elif tr['art'] == 'clipwechsel' and near_cut != c:
            probs.append('Schnitt %+d Bild(er) versetzt' % (near_cut - c))
        if tr['art'] == 'im_clip' and has_cut and not any(abs(x - c) <= 2 for x in e_fx):
            probs.append('Edit wechselt den Clip, die Vorlage bleibt im selben Clip')
        findings.append({'was': 'Schnitt' if tr['art'] == 'clipwechsel' else 'Übergang im Clip', 'bild': c,
                         'zeit': tr['zeit'], 'fehler': probs, 'ok': not probs})
    # 2) Bestandteile
    sp_r, sp_e = bpm.camera_speed(ref_prof)[0], bpm.camera_speed(edit_prof)[0]
    for r in rc:
        a, z = r['von_bild'], r['bis_bild']
        cands = [(k, e) for k, e in enumerate(ec) if e['fam'] == r['fam'] and e['von_bild'] <= z + 3 and e['bis_bild'] >= a - 3]
        f = {'was': NAME.get(r['fam'], r['fam']), 'art': r['art'], 'wo': r['wo'], 'von_bild': a, 'bis_bild': z,
             'zeit': r['von'], 'schnitt': r['schnitt'], 'fehler': []}
        if not cands:
            f['fehler'].append('fehlt')
            f['ok'] = False
            findings.append(f)
            continue
        k, e = min(cands, key=lambda q: abs(q[1]['von_bild'] - a) + abs(q[1]['bis_bild'] - z))
        matched.add(k)
        d0 = e['von_bild'] - a
        dl = (e['bis_bild'] - e['von_bild']) - (z - a)
        if d0 < -TOL_T:
            f['fehler'].append('beginnt %d Bild(er) zu früh' % -d0)
        elif d0 > TOL_T:
            f['fehler'].append('beginnt %d Bild(er) zu spät' % d0)
        if abs(dl) >= max(2, 0.4 * (z - a + 1)):
            f['fehler'].append('%d Bild(er) zu %s' % (abs(dl), 'lang' if dl > 0 else 'kurz'))
        sr = _strength(ref_prof, r['fam'], a, z, sp_r)
        se = _strength(edit_prof, r['fam'], e['von_bild'], e['bis_bild'], sp_e)
        if sr and se is not None and sr > 0.05:
            ratio = se / sr
            f['stärke'] = round(ratio, 2)
            if ratio < 0.7:
                f['fehler'].append('zu schwach (%d %%)' % round(100 * ratio))
            elif ratio > 1.45:
                f['fehler'].append('zu stark (%d %%)' % round(100 * ratio))
        if r['art'] != e['art'] and r['fam'] == 'blur' and r['art'] != 'blur:gauss':
            f['fehler'].append('falsche Art (%s statt %s)' % (bpm.KIND_DE.get(e['art'][5:], e['art']), bpm.KIND_DE.get(r['art'][5:], r['art'])))
        rw, ew = r.get('werte') or {}, e.get('werte') or {}
        if r['fam'] in ('push', 'whip') and rw.get('richtung') and ew.get('richtung') and rw['richtung'] != ew['richtung']:
            f['fehler'].append('falsche Richtung (%s statt %s)' % (ew['richtung'], rw['richtung']))
        f['versatz'] = d0
        f['ok'] = not f['fehler']
        findings.append(f)
    for k, e in enumerate(ec):
        if k not in matched and e['fam'] not in ('push', 'whip', 'pulse'):
            findings.append({'was': NAME.get(e['fam'], e['fam']), 'art': e['art'], 'wo': 'nur im Edit', 'von_bild': e['von_bild'],
                             'bis_bild': e['bis_bild'], 'zeit': e['von'], 'schnitt': None, 'fehler': ['zusätzlich (nicht in der Vorlage)'],
                             'ok': False, 'extra': True})
    # 3) Bewegungsverlauf je Szene
    cam_r, cam_e = np.array(ref_prof['cam'])[:, :4], np.array(edit_prof['cam'])[:, :4]
    m = min(len(cam_r), len(cam_e))
    b = [int(x) for x in ref_prof['bounds']]
    for s, (a0, a1) in enumerate(zip(b[:-1], b[1:])):
        a1 = min(a1, m)
        if a1 - a0 < 6:
            continue
        R = np.c_[cam_r[a0:a1, :2], np.log(np.maximum(cam_r[a0:a1, 2], 1e-3))]
        E = np.c_[cam_e[a0:a1, :2], np.log(np.maximum(cam_e[a0:a1, 2], 1e-3))]
        if np.abs(R).sum(axis=1).mean() < 0.004:
            continue                                         # Vorlage steht: nichts zu vergleichen
        num = float((R * E).sum())
        den = float(np.sqrt((R * R).sum() * (E * E).sum())) + 1e-9
        corr = num / den
        ratio = float(np.abs(E).sum() / max(np.abs(R).sum(), 1e-9))
        probs = []
        if corr < 0.3:
            probs.append('Bewegung läuft anders (Übereinstimmung %d %%)' % round(100 * max(corr, 0)))
        elif ratio < 0.6 or ratio > 1.7:
            probs.append('Bewegung %s (%d %%)' % ('zu schwach' if ratio < 0.6 else 'zu stark', round(100 * ratio)))
        findings.append({'was': 'Kamerabewegung', 'wo': 'Szene %d' % (s + 1), 'von_bild': a0, 'bis_bild': a1 - 1,
                         'zeit': round(a0 / fps, 3), 'fehler': probs, 'ok': not probs, 'übereinstimmung': round(corr, 2)})
    core = [f for f in findings if not f.get('extra')]
    score = round(100.0 * sum(1 for f in core if f['ok']) / max(1, len(core)), 1)
    return {'score': score, 'befunde': sorted(findings, key=lambda f: (f['zeit'], f['was'])), 'fps': fps,
            'fehler': sum(1 for f in findings if not f['ok'])}


def text(rep, limit=40):
    lines = ['Prüfung gegen die Vorlage: %.0f %% richtig, %d Abweichung(en)' % (rep['score'], rep['fehler'])]
    for f in [f for f in rep['befunde'] if not f['ok']][:limit]:
        lines.append('  %s  %s (%s): %s' % (bpm._clock(f['zeit']), f['was'], f.get('wo', ''), '; '.join(f['fehler'])))
    return '\n'.join(lines)


# ------------------------------------------------------------------------------------------ Messen des Renders
def measure_edit(edit_path, ref_prof, progress=None):
    """Render mit derselben Analyse wie die Vorlage messen (gleiche Bildrate, Länge und Schnittvorschläge)"""
    from .analysis.transfer import transfer_profile
    fps = float(ref_prof['fps'])
    cuts = [c / fps for c in ref_prof['bounds'][1:-1]] + [c / fps for c in (ref_prof.get('effect_cuts') or [])]
    return transfer_profile(edit_path, cuts=sorted(cuts), duration=ref_prof['n'] / fps, fps=fps, progress=progress)


def render_small(p, project_dir, out, side=360, cancel=None):
    from .render import export, export_settings
    short = min(p['settings']['width'], p['settings']['height'])
    es = export_settings(p, resolution=min(1.0, side / float(short)), preset='veryfast', crf=20, workers=4)
    return export(p, out, es, cancel=cancel, project_dir=project_dir, with_audio=False)


# ------------------------------------------------------------------------------------------ Korrekturen
def _window_clips(p, part, a, z, fps):
    tr = ref_tracks(p).get(part)
    if not tr:
        return []
    t0, t1 = a / fps, (z + 1) / fps
    return [c for c in tr['clips'] if c['start'] < t1 and c['start'] + c['dur'] > t0]


def _shift_keys(c, t0, t1, dt):
    """Keyframes aller Effekte eines Clips mit Zeit in [t0, t1) (Clip-Zeit) gemeinsam um dt verschieben. Die Reihenfolge
    bleibt erhalten: die Verschiebung wird so begrenzt, dass kein Keyframe einen Nachbarn außerhalb des Bereichs
    überholt oder erreicht (sonst gingen Keyframes verloren und eine Unschärfe bliebe z. B. bis zum Szenenende stehen)."""
    n = 0
    eps = 1.0 / 120
    for e in c.get('effects', []):
        for k, v in e['params'].items():
            if not anim.is_animated(v):
                continue
            keys = v['keys']
            idx = [i for i, kk in enumerate(keys) if t0 - 1e-6 <= kk['t'] < t1]
            if not idx:
                continue
            i0, i1 = idx[0], idx[-1]
            lo = (keys[i0 - 1]['t'] + eps) if i0 > 0 else 0.0
            hi = (keys[i1 + 1]['t'] - eps) if i1 + 1 < len(keys) else float(c['dur'])
            d = min(max(dt, lo - keys[i0]['t']), hi - keys[i1]['t'])
            if dt * d <= 0 or abs(d) < 1e-6:
                continue                                         # kein Platz in diese Richtung
            for i in idx:
                keys[i]['t'] = round(keys[i]['t'] + d, 6)
                n += 1
    return n


def _scale_blur(c, t0, t1, g):
    """Unschärfe im Bereich stärker (g > 1) oder schwächer machen: Abstand zur vollen Schärfe skalieren"""
    n = 0
    for e in c.get('effects', []):
        if e['type'] != 'ref_blur':
            continue
        for name in ('rel_x', 'rel_y'):
            v = e['params'].get(name)
            if anim.is_animated(v):
                for kk in v['keys']:
                    if t0 - 1e-6 <= kk['t'] < t1 and float(kk['v']) < 0.97:
                        kk['v'] = round(float(np.clip(1 - (1 - float(kk['v'])) * g, 0.02, 0.97)), 3)
                        n += 1
    return n


def _scale_flash(c, t0, t1, g):
    n = 0
    for e in c.get('effects', []):
        if e['type'] != 'ref_tone':
            continue
        cur = e['params'].get('flash_max', 88.0)
        if not anim.is_animated(cur):
            e['params']['flash_max'] = round(float(np.clip(float(cur) * g, 50.0, 100.0)), 1)
            n += 1
    return n


def fix(p, rep):
    """Korrekturen aus einem Bericht in die Vorlage-Ebenen schreiben; gibt die Liste der Änderungen zurück"""
    fps = rep['fps']
    done = []
    for f in rep['befunde']:
        if f['ok'] or f.get('extra') or 'art' not in f:
            continue
        fam = _fam(f['art'])
        part = FAMILY_TRACK.get(fam)
        if not part:
            continue
        clips = _window_clips(p, part, f['von_bild'] - 2, f['bis_bild'] + 2, fps)
        if not clips:
            done.append({'befund': f['was'], 'zeit': f['zeit'], 'änderung': 'Ebene fehlt – nicht korrigierbar', 'unsicher': True})
            continue
        for c in clips:
            if c.get('visible') is False:
                c['visible'] = True
                done.append({'befund': f['was'], 'zeit': f['zeit'], 'änderung': 'Ebene eingeschaltet'})
        d = f.get('versatz') or 0
        if abs(d) > TOL_T:
            for c in clips:
                t0 = (f['von_bild'] - 3) / fps - c['start']
                t1 = (f['bis_bild'] + 4) / fps - c['start']
                n = _shift_keys(c, t0, t1, -d / fps)
                if n:
                    done.append({'befund': f['was'], 'zeit': f['zeit'], 'änderung': '%d Keyframes um %+d Bild(er)' % (n, -d)})
        g = f.get('stärke')
        if g and (g < 0.7 or g > 1.45):
            gain = float(np.clip(1.0 / g, 0.5, 2.0))
            for c in clips:
                t0 = f['von_bild'] / fps - c['start']
                t1 = (f['bis_bild'] + 1) / fps - c['start']
                n = _scale_blur(c, t0, t1, gain) if fam == 'blur' else _scale_flash(c, t0, t1, gain ** 0.25) if fam in ('flash', 'pulse') else 0
                if n:
                    done.append({'befund': f['was'], 'zeit': f['zeit'], 'änderung': 'Stärke ×%.2f' % gain})
    return done


def load_profile(session):
    tf = os.path.join(session.dir, 'transfer.json')
    if not os.path.exists(tf):
        raise ValueError('Kein Vorlagen-Nachbau in diesem Projekt (erst make/Nachbau ausführen)')
    with open(tf, encoding='utf-8') as fh:
        return json.load(fh)


def damage(ref_prof, before, after):
    """Schäden, die einzelne Befunde nicht zeigen: eine Szene wird über weite Strecken unscharf oder deutlich heller/
    dunkler als vorher (gemessen gegen die Vorlage). Liste der Gründe (leer = kein Schaden)."""
    b = [int(x) for x in ref_prof['bounds']]
    fps = float(ref_prof['fps'])

    def per_scene(prof):
        rel = np.array(prof.get('rel') or [[1, 1]] * int(prof['n']), np.float64).min(axis=1)
        L = np.array(prof.get('tone') or [[0] * 9] * int(prof['n']), np.float64)[:, 2]
        out = []
        for a0, a1 in zip(b[:-1], b[1:]):
            a1 = min(a1, len(rel))
            out.append((float(np.mean(rel[a0:a1] < 0.85)) if a1 > a0 else 0.0, float(np.median(L[a0:a1])) if a1 > a0 else 0.0))
        return out
    R, B, A = per_scene(ref_prof), per_scene(before), per_scene(after)
    why = []
    for k, (r, x, y) in enumerate(zip(R, B, A)):
        if y[0] > r[0] + 0.25 and y[0] > x[0] + 0.15:
            why.append('Szene %d (%s) wird zu lange unscharf' % (k + 1, bpm._clock(b[k] / fps)))
        if abs(y[1] - r[1]) > abs(x[1] - r[1]) + 10:
            why.append('Szene %d (%s) Helligkeit weiter weg von der Vorlage' % (k + 1, bpm._clock(b[k] / fps)))
    return why


def verify_and_fix(session, ref_prof=None, rounds=1, fix_errors=True, edit_path=None, log=None, cancel=None):
    """Render -> messen -> vergleichen -> (korrigieren -> neu rendern -> messen; nur behalten, wenn besser)"""
    log = log or (lambda m: None)
    ref_prof = ref_prof or load_profile(session)
    tmp = tempfile.mkdtemp(prefix='staredit_pruef_')
    out = os.path.join(tmp, 'pruef.mp4')
    with session.lock:
        p = copy.deepcopy(session.p)
    if not edit_path:
        render_small(p, session.dir, out, cancel=cancel)
    e_prof = measure_edit(edit_path or out, ref_prof)
    rep = compare(ref_prof, e_prof)
    log('Prüfung: %.0f %% richtig, %d Abweichungen' % (rep['score'], rep['fehler']))
    history = [{'score': rep['score'], 'fehler': rep['fehler']}]
    applied = []
    for r in range(rounds if fix_errors else 0):
        q = copy.deepcopy(p)
        ch = fix(q, rep)
        if not any(not c.get('unsicher') for c in ch):
            break
        render_small(q, session.dir, out, cancel=cancel)
        e2 = measure_edit(out, ref_prof)
        rep2 = compare(ref_prof, e2)
        dmg = damage(ref_prof, e_prof, e2)
        log('Korrektur %d: %d Änderungen -> %.0f %% richtig' % (r + 1, len(ch), rep2['score']))
        history.append({'score': rep2['score'], 'fehler': rep2['fehler'], 'änderungen': len(ch)})
        if dmg:
            log('Korrektur verworfen: %s' % '; '.join(dmg))
            history[-1]['verworfen'] = dmg
            break
        if rep2['score'] >= rep['score'] + 1.5 and rep2['fehler'] < rep['fehler']:
            p, rep, e_prof = q, rep2, e2
            applied += ch
        else:
            log('Korrektur verworfen (nicht besser)')
            break
    if applied:
        new = {t['id']: t for t in p['tracks'] if t.get('ref_part')}

        def put(pp):                                         # nur die Vorlage-Ebenen übernehmen, der Rest bleibt
            pp['tracks'] = [new.get(t['id'], t) if t.get('ref_part') else t for t in pp['tracks']]
        session.bulk('Prüfung: Korrekturen', put)
    for x in (out,):
        if os.path.exists(x):
            os.remove(x)
    try:
        os.rmdir(tmp)
    except OSError:
        pass
    rep['verlauf'] = history
    rep['korrekturen'] = applied
    return rep
