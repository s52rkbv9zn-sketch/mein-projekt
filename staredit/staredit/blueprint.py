"""Bauplan einer Vorlage: was passiert wann, mit welchen Keyframes und Effekten (technische Beschreibung).

Aus dem Übertragungsprofil (analysis/transfer.py, Messung Bild für Bild) wird eine Zeitleiste gemacht:
    Szenen     Start/Ende, Kamera-Keyframes (Position, Zoom, Drehung) mit Kurven (curvefit), Tempo, Licht
    Übergänge  je Schnitt alle beteiligten Bestandteile in zeitlicher Reihenfolge (Unschärfe-Art, Blitz, Schwarzbild,
               Glitch, RGB-Split, Streifen, Echo, Kreisblende, Balken, Überblendung, Kamerastoß), auf/neben dem Schlag
    Effekte    dasselbe für Momente mitten in einer Szene (Übergang ≠ Clipwechsel)
Ausgabe als JSON (für Programme) und als kurzer Video-Star-Bauplan (Sekunde → Effekt → Einstellung)."""
import numpy as np

from . import curvefit
from .reftransfer import scene_camera

NEAR_CUT = 6              # Bilder: so nah an einem Schnitt gehört ein Effekt zum Übergang
BW_SPREAD = 4.0

KIND_DE = {'linear': 'Wisch-Unschärfe', 'zoom': 'Zoom-Unschärfe', 'spin': 'Dreh-Unschärfe', 'spiral': 'Spiral-Unschärfe',
           'gauss': 'weiche Unschärfe', 'soft': 'weiche Unschärfe'}
VS = {   # Video-Star-Entsprechung (Name im Effekt-Menü / Einstellung)
    'blur:linear': 'Re-Effect › Blur › Motion Blur (Richtung %(angle).0f°)',
    'blur:zoom': 'Re-Effect › Blur › Zoom Blur',
    'blur:spin': 'Re-Effect › Blur › Radial/Spin Blur',
    'blur:spiral': 'Re-Effect › Blur › Zoom Blur + Spin',
    'blur:gauss': 'Re-Effect › Blur › Gaussian Blur',
    'flash': 'Re-Effect › Flash (weiß)',
    'dark': 'Schwarzbild (Clip-Lücke oder Helligkeit 0)',
    'bw': 'Re-Effect › Color › Black & White',
    'pulse': 'Re-Effect › Brightness-Keyframe',
    'flat': 'Farbfläche / Fade',
    'glitch': 'Re-Effect › Glitch',
    'rgb': 'Re-Effect › RGB Split',
    'strips': 'Transition › Blinds/3D-Streifen',
    'echo': 'Multi-Layer: Kopie vergrößert, Deckkraft runter',
    'circle': 'Mask › Circle (animierter Radius)',
    'bars': 'Multi-Layer: geteiltes Bild',
    'dissolve': 'Transition › Crossfade',
    'push': 'Keyframe: Zoom-Stoß',
    'whip': 'Keyframe: Wischer (Position)',
}


def _t(i, fps):
    return round(i / float(fps), 3)


def _clock(t):
    m, s = divmod(max(0.0, t), 60)
    return '%d:%05.2f' % (m, s)


def frame_events(prof):
    """je Bild die erkannten Effekt-Bestandteile: Liste von (art, werte)"""
    n = int(prof['n'])
    dark = prof.get('dark') or [False] * n
    fx = prof.get('fx') or [0.0] * n
    tone = prof.get('tone') or [[0] * 9] * n
    rel = prof.get('rel') or [[1.0, 1.0]] * n
    flat = prof.get('flat') or [False] * n
    rgb = prof.get('rgb') or [[0.0, 0.0]] * n
    kinds = {int(k): v for k, v in (prof.get('blur_kind') or {}).items()}
    glitch = {int(k): v for k, v in (prof.get('glitch') or {}).items()}
    strips = {int(k): v for k, v in (prof.get('strips') or {}).items()}
    echo = {int(k): v for k, v in (prof.get('echo') or {}).items()}
    circles = {int(k): v for k, v in (prof.get('circles') or {}).items()}
    bars = {int(k): v for k, v in (prof.get('bars') or {}).items()}
    ev = [[] for _ in range(n)]
    for i in range(n):
        if dark[i]:
            ev[i].append(('dark', {}))
        elif fx[i] >= 0.5 and tone[i][0] > 70:
            ev[i].append(('flash', {'L': round(tone[i][2], 1)}))
        elif flat[i]:
            ev[i].append(('flat', {}))
        elif fx[i] >= 0.5 and tone[i][6] + tone[i][8] < BW_SPREAD:
            ev[i].append(('bw', {}))
        elif fx[i] > 0.05:
            ev[i].append(('pulse', {'L': round(tone[i][2], 1), 'stärke': round(fx[i], 2)}))
        r = min(rel[i])
        if r < 0.85 and not dark[i]:
            k = kinds.get(i)
            kind = k[0] if k else ('linear' if max(rel[i]) / max(r, 1e-3) > 1.45 else 'gauss')
            v = {'schärfe': round(r, 2)}
            if k:
                k = list(k) + [0.0] * (6 - len(k))                  # kurze Einträge (Spirale ohne Länge)
                v.update(winkel=round(float(k[1]), 0), mitte=[round(float(k[2]), 2), round(float(k[3]), 2)],
                         länge=round(float(k[4]), 3), weich=round(float(k[5]), 3))
            elif kind == 'linear':
                v['winkel'] = 0.0 if rel[i][0] < rel[i][1] else 90.0
            ev[i].append(('blur:' + ('gauss' if kind == 'soft' else kind), v))
        if i in glitch:
            ev[i].append(('glitch', {'muster': glitch[i] if isinstance(glitch[i], str) else (glitch[i] or {}).get('kind', 'ja')}))
        if abs(rgb[i][0]) + abs(rgb[i][1]) > 0.5:
            ev[i].append(('rgb', {'dx_px': rgb[i][0], 'dy_px': rgb[i][1]}))
        if i in strips:
            ev[i].append(('strips', {'streifen': strips[i].get('n')}))
        if i in echo:
            s, dx, dy, a = echo[i]
            ev[i].append(('echo', {'größe': round(s * 100), 'deckkraft': round(a * 100)}))
        if i in circles:
            ev[i].append(('circle', {'radius': circles[i][2]}))
        if i in bars:
            ev[i].append(('bars', {}))
    return ev


def camera_speed(prof):
    """Kamerabewegung je Bild (Bildbreiten): Verschiebung + Zoom + Drehung, für Stöße/Wischer am Übergang"""
    cam = np.array(prof.get('cam') or [[0, 0, 1, 0, 0]] * int(prof['n']), np.float64)
    return (np.hypot(cam[:, 0], cam[:, 1]) + np.abs(np.log(np.maximum(cam[:, 2], 1e-3))) + np.abs(cam[:, 3]) / 90.0), cam


def camera_events(prof, ev):
    """Kamerastöße (Zoom/Wischer/Drehung), die deutlich über der ruhigen Bewegung der Szene liegen"""
    sp, cam = camera_speed(prof)
    b = [int(x) for x in prof['bounds']]
    for a0, a1 in zip(b[:-1], b[1:]):
        base = float(np.median(sp[a0:a1])) if a1 > a0 else 0.0
        thr = max(0.012, 3.0 * base)
        for i in range(a0, a1):
            if sp[i] <= thr or len(cam[i]) > 4 and cam[i][4] > 0.06:
                continue
            dx, dy, z, rot = cam[i][:4]
            parts = {}
            if abs(np.log(max(z, 1e-3))) > 0.008:
                parts['zoom_%'] = round(100 * (z - 1), 1)
            if np.hypot(dx, dy) > 0.006:
                parts['richtung'] = ('rechts' if dx > 0 else 'links') if abs(dx) >= abs(dy) else ('unten' if dy > 0 else 'oben')
                parts['weg_%'] = round(100 * float(np.hypot(dx, dy)), 1)
            if abs(rot) > 0.5:
                parts['drehung'] = round(float(rot), 1)
            if parts:
                kind = 'whip' if 'richtung' in parts and parts['weg_%'] >= 3 * abs(parts.get('zoom_%', 0)) else 'push'
                ev[i].append((kind, parts))
    return sp


def _runs(ev, fps, kind):
    """zusammenhängende Bilder mit derselben Art -> Abschnitte"""
    out, cur = [], None
    for i, e in enumerate(ev):
        hit = next((v for k, v in e if k == kind), None)
        if hit is not None and cur is not None and cur['bis_bild'] == i - 1:
            cur['bis_bild'] = i
            cur['werte'].append(hit)
        elif hit is not None:
            cur = {'art': kind, 'von_bild': i, 'bis_bild': i, 'werte': [hit]}
            out.append(cur)
    for r in out:
        r['von'], r['bis'], r['bilder'] = _t(r['von_bild'], fps), _t(r['bis_bild'] + 1, fps), r['bis_bild'] - r['von_bild'] + 1
    return out


def _summ(run):
    """Werte eines Abschnitts zusammenfassen (Spitze / Verlauf)"""
    w = run.pop('werte')
    out = {}
    for key in w[0]:
        vals = [x[key] for x in w if key in x]
        if all(isinstance(v, (int, float)) for v in vals):
            if key == 'schärfe':
                out['schärfe_min'] = min(vals)
                out['verlauf'] = vals
            elif len(set(vals)) > 1:
                out[key] = [vals[0], vals[-1]] if len(vals) > 2 else vals
            else:
                out[key] = vals[0]
        else:
            out[key] = vals[0]
    run['werte'] = out
    return run


def camera_keys(prof, a0, a1, w_over_h=1.0):
    """Kamera einer Szene als Keyframes mit Kurven (Video-Star-Einheiten: Position in % der Bildbreite/-höhe,
    Zoom in %, Drehung in Grad)"""
    fps = float(prof['fps'])
    cam = np.array(prof['cam'])
    h = 1.0 / w_over_h
    path, cover = scene_camera(cam[a0:a1], h)
    if not path or a1 - a0 < 2:
        return None
    P = np.array(path, np.float64)
    ts = np.arange(a1 - a0) / fps
    tols = [2e-3, 2e-3, 2e-3, 0.1]                  # sichtbare Genauigkeit (0,2 %, 0,1°) für einen lesbaren Bauplan
    idx, cur = curvefit.fit_keys(ts, [P[:, j] for j in range(4)], tols)
    keys = []
    for s, i in enumerate(idx):
        k = {'zeit': round(float(ts[i] + a0 / fps), 3), 'bild': a0 + int(i),
             'x_%': round(100 * P[i, 0], 2), 'y_%': round(100 * P[i, 1] * h, 2),
             'zoom_%': round(100 * P[i, 2] * cover, 1), 'drehung': round(float(P[i, 3]), 2)}
        if s < len(idx) - 1:
            k['kurve'] = {n: cur[j][s] for j, n in enumerate(('x', 'y', 'zoom', 'drehung'))
                          if abs(P[idx[s + 1], j] - P[i, j]) > tols[j]}
        keys.append(k)
    moving = any(abs(P[:, j].max() - P[:, j].min()) > tols[j] for j in range(4))
    return {'keyframes': keys if moving else keys[:1], 'randschutz_zoom_%': round(100 * cover, 1), 'bewegt': moving}


def intensity(prof, sp):
    """Stärke je Bild und Effekt-Familie (0..1), für Spitze und Verlauf eines Bestandteils"""
    n = int(prof['n'])
    rel = np.array(prof.get('rel') or [[1, 1]] * n, np.float64)
    tone = np.array(prof.get('tone') or [[0] * 9] * n, np.float64)
    fx = np.array(prof.get('fx') or [0.0] * n, np.float64)
    rgb = np.array(prof.get('rgb') or [[0, 0]] * n, np.float64)
    return {'blur': 1.0 - rel.min(axis=1), 'flash': np.clip(tone[:, 2] / 100.0, 0, 1), 'pulse': fx, 'bw': fx,
            'dark': 1.0 - np.clip(tone[:, 4] / 100.0, 0, 1), 'rgb': np.clip(np.hypot(rgb[:, 0], rgb[:, 1]) / 10.0, 0, 1),
            'push': np.clip(sp * 10, 0, 1), 'whip': np.clip(sp * 10, 0, 1)}


def structure(parts):
    """Aufbau eines Übergangs: gemeinsam (Spitzen fast gleichzeitig), nacheinander oder überlappend"""
    if len(parts) < 2:
        return 'einzeln'
    peaks = [r.get('spitze_bild', (r['von_bild'] + r['bis_bild']) // 2) for r in parts]
    if max(peaks) - min(peaks) <= 2:
        return 'gemeinsam (gleichzeitig, ein Übergang)'
    order = sorted(parts, key=lambda r: r['von_bild'])
    if all(order[k + 1]['von_bild'] > order[k]['bis_bild'] for k in range(len(order) - 1)):
        return 'nacheinander'
    return 'überlappend'


def scope(r, bounds):
    """Lage eines Effekts: ganzer Clip, Teil eines Clips oder über mehrere Clips"""
    a, z = r['von_bild'], r['bis_bild'] + 1
    inside = [(a0, a1) for a0, a1 in zip(bounds[:-1], bounds[1:]) if a < a1 and z > a0]
    if len(inside) > 1:
        return 'über %d Clips' % len(inside)
    a0, a1 = inside[0]
    return 'ganzer Clip' if (z - a) >= 0.9 * (a1 - a0) else 'Teil des Clips'


def overlaps(runs, fps):
    """gleichzeitig aktive Effekte (Ebenen): Bereiche, in denen mehrere Bestandteile übereinanderliegen"""
    out = []
    ev = sorted(runs, key=lambda r: r['von_bild'])
    for i, r in enumerate(ev):
        for q in ev[i + 1:]:
            if q['von_bild'] > r['bis_bild']:
                break
            lo, hi = max(r['von_bild'], q['von_bild']), min(r['bis_bild'], q['bis_bild'])
            if hi >= lo and r['art'] != q['art']:
                out.append({'von': _t(lo, fps), 'bis': _t(hi + 1, fps), 'effekte': [r['art'], q['art']]})
    return out


def clips_of(bounds, effect_cuts, fps):
    """Clips der Vorlage: Abschnitte zwischen echten Schnitten; Übergänge im selben Clip als Marken"""
    return [{'clip': k + 1, 'von_bild': a0, 'bis_bild': a1 - 1, 'von': _t(a0, fps), 'bis': _t(a1, fps),
             'übergänge_im_clip': [_t(c, fps) for c in effect_cuts if a0 < c < a1]}
            for k, (a0, a1) in enumerate(zip(bounds[:-1], bounds[1:]))]


def _vs(r):
    s = VS.get(r['art'], '')
    if '%' in s:
        a = r['werte'].get('winkel', 0) or 0
        s = s % {'angle': a[0] if isinstance(a, list) else a}
    return s


def blueprint(prof, beats=None, w_over_h=1.0):
    """vollständiger Bauplan (dict). beats: Schlag-Zeiten in s (optional, für „auf dem Schlag“)."""
    fps = float(prof['fps'])
    n = int(prof['n'])
    b = [int(x) for x in prof['bounds']]
    cuts = b[1:-1]
    ev = frame_events(prof)
    diss = {int(k): int(v) for k, v in (prof.get('dissolves') or {}).items()}
    speed = prof.get('speed') or [1.0] * (len(b) - 1)
    beats = sorted(beats or [])

    def on_beat(t):
        if not beats:
            return None
        d = min(beats, key=lambda x: abs(x - t)) - t
        return round(d, 3)

    def grid(t):
        """Lage im Takt: Anteil zwischen zwei Schlägen (0 = auf dem Schlag, 0,5 = genau dazwischen)"""
        if len(beats) < 2:
            return None
        import bisect
        i = bisect.bisect_right(beats, t) - 1
        if i < 0 or i >= len(beats) - 1:
            return None
        return round((t - beats[i]) / max(beats[i + 1] - beats[i], 1e-6), 2)

    sp = camera_events(prof, ev)
    kinds = sorted({k for e in ev for k, _ in e})
    runs = sorted((_summ(r) for k in kinds for r in _runs(ev, fps, k)), key=lambda r: (r['von_bild'], r['art']))
    curves = intensity(prof, sp)
    for r in runs:
        cv = curves.get(r['art'].split(':')[0])
        if cv is not None:
            seg = cv[r['von_bild']:r['bis_bild'] + 1]
            r['spitze_bild'] = r['von_bild'] + int(np.argmax(seg))
            r['verlauf_stärke'] = [round(float(x), 3) for x in seg]
    effect_cuts = sorted(int(x) for x in (prof.get('effect_cuts') or []))
    kinds_unsure = {int(k) for k in (prof.get('blur_kind') or {})}
    trans = []
    points = sorted([(c, 'clipwechsel') for c in cuts] + [(c, 'im_clip') for c in effect_cuts])

    def dist(r, c):
        return 0 if r['von_bild'] <= c <= r['bis_bild'] + 1 else min(abs(r['von_bild'] - c), abs(r['bis_bild'] + 1 - c))
    owner = {}                                       # jeder Bestandteil gehört zu genau einem Übergang (dem nächsten)
    for k, r in enumerate(runs):
        near = [(dist(r, c), c) for c, _ in points if dist(r, c) <= NEAR_CUT]
        if near:
            owner[k] = min(near)[1]
    for c, typ in points:
        parts = [r for k, r in enumerate(runs) if owner.get(k) == c]
        if c in diss:
            parts.append({'art': 'dissolve', 'von_bild': c - diss[c] // 2, 'bis_bild': c + (diss[c] + 1) // 2 - 1,
                          'bilder': diss[c], 'von': _t(c - diss[c] // 2, fps), 'bis': _t(c + (diss[c] + 1) // 2, fps), 'werte': {}})
        parts.sort(key=lambda r: (r['von_bild'], r['art']))
        t = _t(c, fps)
        unsure = []
        for r in parts:
            if r['art'].startswith('blur:') and not any(i in kinds_unsure for i in range(r['von_bild'], r['bis_bild'] + 1)):
                unsure.append('Art der Unschärfe bei %s nur aus der Richtung geschätzt' % _clock(r['von']))
        if c in diss and any(r['art'].startswith('blur:') for r in parts):
            unsure.append('Überblendung oder Unschärfe? Beides möglich, beim Abgleich prüfen')
        trans.append({'schnitt_bild': c, 'zeit': t, 'art': typ, 'abstand_zum_schlag_s': on_beat(t), 'taktlage': grid(t),
                      'von': _t(min([r['von_bild'] for r in parts] + [c]), fps),
                      'bis': _t(max([r['bis_bild'] + 1 for r in parts] + [c]), fps),
                      'aufbau': structure(parts), 'unsicher': unsure,
                      'bestandteile': [dict(r, video_star=_vs(r), lage=('vor' if r['bis_bild'] < c else 'nach' if r['von_bild'] >= c
                                                                        else 'über')) for r in parts]})
    in_trans = {(r['art'], r['von_bild']) for tr in trans for r in tr['bestandteile']}
    effects = []
    for r in runs:
        if (r['art'], r['von_bild']) in in_trans:
            continue
        e = dict(r, video_star=_vs(r))
        e['bereich'] = scope(r, b)
        effects.append(e)
    layers = overlaps(runs, fps)
    scenes = []
    for k, (a0, a1) in enumerate(zip(b[:-1], b[1:])):
        sp = speed[k] if k < len(speed) else 1.0
        tone = np.array(prof['tone'][a0:a1]) if prof.get('tone') else None
        scenes.append({'szene': k + 1, 'von': _t(a0, fps), 'bis': _t(a1, fps), 'bilder': a1 - a0,
                       'tempo': sp if not isinstance(sp, list) else {'verlauf': sp},
                       'helligkeit': round(float(np.median(tone[:, 2])), 1) if tone is not None and len(tone) else None,
                       'schwarzweiß': bool(tone is not None and len(tone) and np.median(tone[:, 6] + tone[:, 8]) < BW_SPREAD),
                       'kamera': camera_keys(prof, a0, a1, w_over_h)})
    rhythm = None
    if beats and trans:
        tol = 1.5 / fps / max(np.median(np.diff(beats)), 1e-3)          # 1,5 Bilder als Anteil eines Schlags
        cls = {'auf dem Schlag': 0, 'halbe Zählzeit': 0, 'Viertel dazwischen': 0, 'frei': 0}
        for tr in trans:
            g = tr['taktlage']
            if g is None:
                tr['takt'] = 'frei'
            elif min(g, 1 - g) <= tol:
                tr['takt'] = 'auf dem Schlag'
            elif abs(g - 0.5) <= tol:
                tr['takt'] = 'halbe Zählzeit'
            elif min(abs(g - 0.25), abs(g - 0.75)) <= tol:
                tr['takt'] = 'Viertel dazwischen'
            else:
                tr['takt'] = 'frei'
            cls[tr['takt']] += 1
        top = max(cls, key=cls.get)
        rhythm = {'bpm': round(60.0 / float(np.median(np.diff(beats))), 1), 'verteilung': cls,
                  'hinweis': ('Alle Schnitte liegen gleich versetzt zwischen den Schlägen: Schnitt-Raster = %s '
                              '(oder die Schlag-Erkennung ist um diesen Anteil verschoben).' % top)
                  if top != 'auf dem Schlag' and cls[top] >= 0.8 * len(trans) else None}
    return {'fps': fps, 'bilder': n, 'dauer': _t(n, fps), 'szenen': scenes, 'übergänge': trans, 'effekte': effects,
            'rhythmus': rhythm, 'ebenen': layers, 'clips': clips_of(b, effect_cuts, fps),
            'schnitte_auf_schlag': (sum(1 for tr in trans if tr.get('takt') in ('auf dem Schlag', 'halbe Zählzeit'))
                                    if beats else None)}


def _part_text(r):
    w = r['werte']
    name = {'dark': 'Schwarzbild', 'flash': 'Weißblitz', 'flat': 'Farbfläche', 'bw': 'Schwarz-Weiß', 'pulse': 'Helligkeitsstoß',
            'glitch': 'Glitch', 'rgb': 'RGB-Split', 'strips': '3D-Streifen', 'echo': 'Zoom-Echo', 'circle': 'Kreisblende',
            'bars': 'geteiltes Bild', 'dissolve': 'Überblendung', 'push': 'Zoom-Stoß', 'whip': 'Wischer'}.get(r['art'])
    if r['art'].startswith('blur:'):
        name = KIND_DE.get(r['art'][5:], 'Unschärfe')
        extra = []
        if 'winkel' in w and r['art'] == 'blur:linear':
            extra.append('%s°' % (w['winkel'] if not isinstance(w['winkel'], list) else w['winkel'][0]))
        extra.append('Schärfe bis %d %%' % round(100 * w.get('schärfe_min', 1)))
        name += ' (' + ', '.join(extra) + ')'
    elif r['art'] == 'rgb':
        name += ' (%s px)' % w.get('dx_px')
    elif r['art'] in ('push', 'whip'):
        bits = []
        if 'zoom_%' in w:
            z = w['zoom_%'] if not isinstance(w['zoom_%'], list) else w['zoom_%'][0]
            bits.append('Zoom %+.0f %%/Bild' % z)
        if 'richtung' in w:
            bits.append('nach %s' % w['richtung'])
        if 'drehung' in w:
            d = w['drehung'] if not isinstance(w['drehung'], list) else w['drehung'][0]
            bits.append('Drehung %+.1f°/Bild' % d)
        name += ' (' + ', '.join(bits) + ')'
    elif r['art'] == 'echo':
        name += ' (%s %%)' % w.get('größe')
    return '%s %d Bild%s' % (name, r['bilder'], '' if r['bilder'] == 1 else 'er')


def _curve_short(c):
    return curvefit.curve_name(c).split(' [')[0]


def text(bp):
    """kurzer Video-Star-Bauplan: Sekunde → Effekt → Einstellung"""
    rh = bp.get('rhythmus')
    lines = ['Bauplan  %.2f s · %d Szenen · %d Übergänge%s' % (
        bp['dauer'], len(bp['szenen']), len(bp['übergänge']),
        (' · %.0f BPM · Schnitte: %s' % (rh['bpm'], ', '.join('%d %s' % (v, k) for k, v in rh['verteilung'].items() if v))) if rh else '')]
    if rh and rh.get('hinweis'):
        lines.append(rh['hinweis'])
    trans = {tr['schnitt_bild']: tr for tr in bp['übergänge'] if tr['art'] == 'clipwechsel'}
    for sc in bp['szenen']:
        tag = ' S/W' if sc['schwarzweiß'] else ''
        tempo = sc['tempo'] if isinstance(sc['tempo'], (int, float)) else 'Rampe'
        lines.append('')
        lines.append('%s  Szene %d (%d Bilder, Tempo %s%s)' % (_clock(sc['von']), sc['szene'], sc['bilder'], tempo, tag))
        cam = sc['kamera']
        if cam and cam['bewegt']:
            for k in cam['keyframes']:
                cv = ', '.join('%s %s' % (n, _curve_short(c)) for n, c in (k.get('kurve') or {}).items())
                lines.append('   ◆ %s  Pos %+.1f/%+.1f %%  Zoom %.0f %%  Drehung %+.1f°%s' % (
                    _clock(k['zeit']), k['x_%'], k['y_%'], k['zoom_%'], k['drehung'], ('  → ' + cv) if cv else ''))
        a0, a1 = int(round(sc['von'] * bp['fps'])), int(round(sc['bis'] * bp['fps']))
        items = [(e['von_bild'], 'e', e) for e in bp['effekte'] if a0 <= e['von_bild'] < a1]
        items += [(t['schnitt_bild'], 't', t) for t in bp['übergänge'] if t['art'] == 'im_clip' and a0 < t['schnitt_bild'] < a1]
        for _, kind, x in sorted(items, key=lambda q: q[0]):
            if kind == 'e':
                lines.append('   ✦ %s  %s  [%s]' % (_clock(x['von']), _part_text(x), x.get('bereich', '')))
            else:
                parts = ' + '.join(_part_text(r) for r in x['bestandteile']) or '?'
                lines.append('   ↻ %s  Übergang im selben Clip (Clip läuft weiter): %s  [%s]' % (_clock(x['zeit']), parts, x['aufbau']))
                for u in x['unsicher']:
                    lines.append('      ? ' + u)
        tr = trans.get(a1)
        if tr:
            bt = ('  (%s)' % tr['takt']) if tr.get('takt') else ''
            parts = ' + '.join(_part_text(r) for r in tr['bestandteile']) or 'harter Schnitt'
            lines.append('%s  ✂ Clipwechsel: %s%s  [%s, %s–%s]' % (_clock(tr['zeit']), parts, bt, tr['aufbau'], _clock(tr['von']), _clock(tr['bis'])))
            for u in tr['unsicher']:
                lines.append('      ? ' + u)
    return '\n'.join(lines)
