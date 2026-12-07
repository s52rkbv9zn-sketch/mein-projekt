"""Projektmodell von StarEdit (JSON-Format "staredit/1").

Das Projekt ist ein reines dict (direkt als JSON speicherbar). Diese Datei legt die Standardwerte fest und bietet
Hilfsfunktionen zum Finden und Prüfen. Geschrieben wird nur über staredit.tools (mit Undo).
"""
import math
import copy
import time
import uuid

FORMAT = 'staredit/1'

TRACK_KINDS = ('video', 'audio', 'text', 'adjust')
CLIP_KINDS = ('media', 'text', 'shape', 'solid', 'adjust', 'null')   # null = Nullebene (unsichtbar, Eltern-Bewegung)


def clip_fits(track_kind, clip_kind, media=None):
    """darf ein Clip dieser Art auf diese Spur? Einstellungsebenen nur auf Einstellungsspuren, Tonspuren nur Medien
    mit Ton, Bildspuren keine reinen Tondateien (media: Eigenschaften des Mediums, falls bekannt)"""
    if track_kind == 'adjust':
        return clip_kind == 'adjust'
    if track_kind == 'audio':
        return clip_kind == 'media' and (not media or media.get('kind') == 'audio' or bool(media.get('has_audio')))
    if clip_kind == 'media' and media and media.get('kind') == 'audio':
        return False
    return clip_kind in CLIP_KINDS and clip_kind != 'adjust'

TRANSFORM_DEFAULTS = {
    'x': 0.0, 'y': 0.0,                 # Verschiebung des Ankers gegen die Bildmitte, in Bildbreiten/-höhen
    'scale': 1.0, 'scale_x': 1.0, 'scale_y': 1.0,
    'rotation': 0.0,                    # Grad, positiv = im Uhrzeigersinn
    'anchor_x': 0.5, 'anchor_y': 0.5,   # Anker im Quellbild (0..1)
    'opacity': 1.0,
    'skew_x': 0.0, 'skew_y': 0.0,       # Grad
    'persp_x': 0.0, 'persp_y': 0.0,     # Kippen um die waagerechte / senkrechte Achse (Grad)
    'flip_h': False, 'flip_v': False,
    'crop_l': 0.0, 'crop_t': 0.0, 'crop_r': 0.0, 'crop_b': 0.0,
}
ANIMATABLE_TRANSFORM = [k for k in TRANSFORM_DEFAULTS if not k.startswith('flip')]

BLEND_MODES = ('normal', 'screen', 'multiply', 'overlay', 'add', 'soft_light', 'hard_light', 'darken', 'lighten',
               'difference', 'exclusion', 'hue', 'saturation', 'color', 'luminosity', 'subtract', 'color_dodge',
               'color_burn', 'linear_light')

FIT_MODES = ('cover', 'contain', 'stretch', 'none')

INTERP_MODES = ('nearest', 'blend', 'flow', 'ai')


def new_id(prefix):
    return prefix + uuid.uuid4().hex[:8]


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%S')


def new_project(name='Neues Projekt', width=1080, height=1920, fps=30, duration=0.0):
    return {
        'format': FORMAT,
        'id': new_id('p'),
        'name': name,
        'created': now(),
        'modified': now(),
        'settings': {'width': int(width), 'height': int(height), 'fps': float(fps), 'duration': float(duration),
                     'background': [0, 0, 0]},
        'media': {},
        'tracks': [new_track('video', 'Video 1'), new_track('audio', 'Musik')],
        'grade': [],
        'markers': [],
        'ai': {},
    }


def new_track(kind='video', name=None):
    if kind not in TRACK_KINDS:
        raise ValueError('Spurart %r unbekannt (%s)' % (kind, ', '.join(TRACK_KINDS)))
    return {'id': new_id('t'), 'kind': kind, 'name': name or kind.capitalize(), 'visible': True, 'locked': False,
            'muted': False, 'clips': []}


def new_clip(media=None, start=0.0, dur=1.0, src_in=0.0, kind='media', **extra):
    c = {
        'id': new_id('c'), 'kind': kind, 'name': extra.pop('name', ''),
        'media': media, 'start': float(start), 'dur': float(dur), 'src_in': float(src_in),
        'time': {'speed': 1.0, 'reverse': False, 'interp': 'blend'},
        'fit': 'cover',
        'transform': {},
        'motion_blur': {'on': False, 'shutter': 180.0, 'samples': 12, 'content': True},
        'effects': [], 'masks': [], 'blend': 'normal', 'transition_in': None,
        'audio': {'volume': 1.0, 'fade_in': 0.0, 'fade_out': 0.0, 'pitch': 0.0, 'mute': False},
        'group': None, 'locked': False, 'visible': True,
    }
    if kind == 'text':
        c['text'] = default_text()
        c['fit'] = 'none'
    elif kind == 'shape':
        c['shape'] = {'type': 'star', 'points': 5, 'inner': 0.45, 'size': 0.3, 'fill': [1, 0.85, 0.3], 'stroke': 0.0,
                      'stroke_color': [1, 1, 1], 'glow': 0.0}
        c['fit'] = 'none'
    elif kind == 'solid':
        c['color'] = [0, 0, 0]
    elif kind == 'adjust':
        pass
    c.update(extra)
    return c


def default_text():
    return {'text': 'Text', 'font': 'Inter', 'size': 96, 'bold': True, 'italic': False, 'tracking': 0.0,
            'line_spacing': 1.15, 'align': 'center', 'color': [1, 1, 1], 'gradient': None, 'stroke': 0.0,
            'stroke_color': [0, 0, 0], 'shadow': {'on': False, 'dx': 4, 'dy': 4, 'blur': 6, 'color': [0, 0, 0], 'opacity': 0.6},
            'glow': {'on': False, 'radius': 18, 'color': [1, 1, 1], 'strength': 0.6},
            'anim_in': {'type': 'none', 'dur': 0.6, 'stagger': 0.04, 'curve': 'easeOut'},
            'anim_out': {'type': 'none', 'dur': 0.5, 'stagger': 0.03, 'curve': 'easeIn'}}


def transform_value(clip, key):
    return clip.get('transform', {}).get(key, TRANSFORM_DEFAULTS[key])


def clip_end(c):
    return c['start'] + c['dur']


def project_duration(p):
    d = p['settings'].get('duration') or 0.0
    if d > 0:
        return d
    end = 0.0
    for tr in p['tracks']:
        for c in tr['clips']:
            end = max(end, clip_end(c))
    return end


def n_frames(p):
    return int(round(project_duration(p) * p['settings']['fps']))


def find_track(p, tid):
    for tr in p['tracks']:
        if tr['id'] == tid:
            return tr
    raise KeyError('Spur %s nicht gefunden' % tid)


def find_clip(p, cid):
    for tr in p['tracks']:
        for c in tr['clips']:
            if c['id'] == cid:
                return tr, c
    raise KeyError('Clip %s nicht gefunden' % cid)


def all_clips(p, kinds=None):
    for tr in p['tracks']:
        if kinds and tr['kind'] not in kinds:
            continue
        for c in tr['clips']:
            yield tr, c


def sort_track(tr):
    tr['clips'].sort(key=lambda c: c['start'])


EDGE = 1e-3   # Schnittgrenzen sind auf ms gerundet: ein Bild bei t = 233/30 = 7.76667 gehört zum Clip ab 7.767


def active(c, t, pre=0.0):
    """ist der Clip zur Zeit t sichtbar? Grenzen mit 1 ms Toleranz (gerundete Zeiten treffen sonst das Bild davor)"""
    return c['start'] - pre - EDGE <= t < clip_end(c) - EDGE


def clips_at(tr, t):
    """Clips der Spur, die zur Zeit t sichtbar sind (inkl. Übergangsbereiche)"""
    out = []
    for c in tr['clips']:
        a, b = c['start'], clip_end(c)
        tin = c.get('transition_in')
        pre = 0.0
        if tin and tin.get('type', 'none') not in ('none', 'vorlage'):   # Vorlagen-Übergang: harter Schnitt + Effekt
            pre = tin.get('dur', 0.0) * tin.get('align', 0.5)
        if active(c, t, pre):
            out.append(c)
    return out


def neighbors(tr, clip):
    """vorheriger und nächster Clip auf derselben Spur (nach Startzeit)"""
    cl = sorted(tr['clips'], key=lambda c: c['start'])
    i = [c['id'] for c in cl].index(clip['id'])
    return (cl[i - 1] if i > 0 else None), (cl[i + 1] if i + 1 < len(cl) else None)


def migrate(p):
    """fehlende Felder mit Standardwerten auffüllen (ältere Projektdateien)"""
    if p.get('format') != FORMAT:
        raise ValueError('kein StarEdit-Projekt (format=%r)' % p.get('format'))
    p.setdefault('grade', [])
    p.setdefault('markers', [])
    p.setdefault('ai', {})
    p.setdefault('media', {})
    s = p['settings']
    s.setdefault('background', [0, 0, 0])
    s.setdefault('duration', 0.0)
    tmpl = new_clip()
    for tr in p['tracks']:
        tr.setdefault('visible', True)
        tr.setdefault('locked', False)
        tr.setdefault('muted', False)
        for c in tr['clips']:
            for k, v in tmpl.items():
                if k not in c:
                    c[k] = copy.deepcopy(v)
            for k, v in tmpl['time'].items():
                c['time'].setdefault(k, v)
            for k, v in tmpl['motion_blur'].items():
                c['motion_blur'].setdefault(k, v)
            for k, v in tmpl['audio'].items():
                c['audio'].setdefault(k, v)
    return p


def _finite(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _num_spec(v):
    """Zahl oder Keyframes mit Zahlen"""
    if isinstance(v, dict) and 'keys' in v:
        ks = v['keys']
        return isinstance(ks, list) and all(isinstance(k, dict) and _finite(k.get('t')) and _finite(k.get('v')) for k in ks)
    return _finite(v)


def validate(p, strict=True):
    """Liste der Probleme (leer = in Ordnung). strict=False: nur, was das Rendern wirklich verhindert (Fehler, die der
    Compositor abfängt – Einstellungsebene/Ton auf falscher Spur, kaputte Transformation, kaputter Bildbereich –
    blockieren dann keinen Export alter Projekte)"""
    prob = []
    s = p['settings']
    if s['width'] < 16 or s['height'] < 16 or s['width'] % 2 or s['height'] % 2:
        prob.append('Auflösung muss gerade und mindestens 16 sein (%dx%d)' % (s['width'], s['height']))
    if not 1 <= s['fps'] <= 240:
        prob.append('Bildrate %.2f ungültig' % s['fps'])
    bg = s.get('background', [0, 0, 0])
    if not (isinstance(bg, (list, tuple)) and len(bg) == 3 and all(_finite(v) for v in bg)):
        prob.append('Hintergrundfarbe %r ungültig (erwartet [r, g, b] von 0 bis 1)' % (bg,))
    for mid, m in p['media'].items():
        cr = m.get('crop')
        if strict and cr and not (isinstance(cr, (list, tuple)) and len(cr) == 4 and all(_finite(v) for v in cr) and cr[2] >= 16 and cr[3] >= 16):
            prob.append('Medium %s: Bildbereich %r ungültig' % (mid, cr))
    ids = set()
    for tr in p['tracks']:
        if tr['kind'] not in TRACK_KINDS:
            prob.append('Spur %s: Art %r unbekannt' % (tr['id'], tr['kind']))
        for c in tr['clips']:
            if c['id'] in ids:
                prob.append('Clip-ID doppelt: %s' % c['id'])
            ids.add(c['id'])
            if not _finite(c.get('dur')) or not _finite(c.get('start')):
                prob.append('Clip %s: Start/Dauer keine Zahl' % c['id'])
                continue
            if c['dur'] <= 0:
                prob.append('Clip %s: Dauer <= 0' % c['id'])
            if c['start'] < -1e-6:
                prob.append('Clip %s: beginnt vor 0 s' % c['id'])
            if c.get('kind') not in CLIP_KINDS:
                prob.append('Clip %s: Art %r unbekannt' % (c['id'], c.get('kind')))
            elif strict and tr['kind'] in TRACK_KINDS and not clip_fits(tr['kind'], c['kind'], p['media'].get(c.get('media'))):
                prob.append('Clip %s (%s) passt nicht auf Spur %s (%s)' % (c['id'], c['kind'], tr['id'], tr['kind']))
            for k, v in ((c.get('transform') or {}).items() if strict else ()):
                if k not in TRANSFORM_DEFAULTS:
                    prob.append('Clip %s: Transformation %r unbekannt' % (c['id'], k))
                elif not k.startswith('flip') and not _num_spec(v):
                    prob.append('Clip %s: transform.%s=%r keine Zahl' % (c['id'], k, v))
            tm = c.get('time') or {}
            if not _num_spec(tm.get('speed', 1.0)) or (tm.get('map') is not None and not _num_spec(tm['map'])):
                prob.append('Clip %s: Tempo/Zeitabbildung ungültig' % c['id'])
            if c['kind'] == 'media':
                if c['media'] not in p['media']:
                    prob.append('Clip %s: Medium %s fehlt' % (c['id'], c['media']))
            if c.get('blend', 'normal') not in BLEND_MODES:
                prob.append('Clip %s: Mischmodus %r unbekannt' % (c['id'], c['blend']))
            if c.get('fit', 'cover') not in FIT_MODES:
                prob.append('Clip %s: Einpassung %r unbekannt' % (c['id'], c['fit']))
    return prob


def summary(p):
    """kurze Textübersicht (für Agent, CLI und Versionsvergleich)"""
    lines = ['%s: %dx%d, %.0f fps, %.2f s' % (p['name'], p['settings']['width'], p['settings']['height'],
                                              p['settings']['fps'], project_duration(p))]
    for i, tr in enumerate(p['tracks']):
        lines.append('Spur %d (%s, %s)%s%s: %d Clips' % (i, tr['kind'], tr['name'], '' if tr['visible'] else ' unsichtbar',
                                                         ' gesperrt' if tr['locked'] else '', len(tr['clips'])))
        for j, c in enumerate(sorted(tr['clips'], key=lambda c: c['start'])):
            med = p['media'].get(c.get('media'), {})
            lines.append('   %2d. %s %6.2f-%6.2f s  %s  Effekte: %s  Übergang: %s' % (
                j + 1, c['id'], c['start'], clip_end(c), med.get('name', c['kind']),
                ','.join(e['type'] for e in c['effects']) or '-',
                (c.get('transition_in') or {}).get('type', '-')))
    return '\n'.join(lines)
