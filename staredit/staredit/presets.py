"""Presets: eingebaute (Teil des Programms) und eigene (im Bibliotheksordner, als JSON).
Arten: effect, stack, grade, curve, anim, transition, shake, text, layout, mask."""
import copy
import json
import os
import re

KINDS = ('effect', 'stack', 'grade', 'curve', 'anim', 'transition', 'shake', 'text', 'layout', 'mask')


def _e(t, **p):
    return {'type': t, 'on': True, 'mix': 1.0, 'params': p}


BUILTIN = {
    'grade': {
        'Clean (wie geleckt)': [_e('denoise', strength=0.35), _e('clarity', amount=0.3, radius=30.0), _e('sharpen', amount=0.45, radius=1.2),
                                _e('contrast', amount=0.08), _e('vibrance', amount=0.15), _e('highlight_glow', amount=0.2, radius=14.0, soft=0.3)],
        'Dunkel & scharf': [_e('exposure', stops=-0.3), _e('contrast', amount=0.14, pivot=0.4), _e('shadows', amount=0.15), _e('blacks', amount=-0.12),
                            _e('saturation', amount=-0.1), _e('sharpen', amount=0.7, radius=1.2), _e('clarity', amount=0.35, radius=24.0),
                            _e('vignette', amount=0.4, radius=0.85, softness=0.6)],
        'Cinematic Teal-Orange': [_e('split_tone', shadow_color=[0.0, 0.45, 0.55], highlight_color=[1.0, 0.62, 0.35], amount=0.45),
                                  _e('contrast', amount=0.15), _e('saturation', amount=-0.05), _e('vignette', amount=0.3), _e('film_grain', amount=0.04)],
        'Soft Dreamy': [_e('fade_film', amount=0.25), _e('glow', threshold=0.55, radius=40.0, intensity=0.45), _e('temperature', amount=0.12),
                        _e('saturation', amount=-0.1), _e('highlight_glow', amount=0.35, soft=0.6)],
        'Schwarz-Weiß Kontrast': [_e('black_white', amount=1.0), _e('contrast', amount=0.3), _e('clarity', amount=0.4), _e('film_grain', amount=0.05)],
        'Warmes Leuchten': [_e('temperature', amount=0.3), _e('bloom', threshold=0.6, intensity=0.5), _e('vibrance', amount=0.2), _e('vignette', amount=0.25)],
        'Kaltes Blau': [_e('temperature', amount=-0.35), _e('tint', amount=-0.05), _e('contrast', amount=0.12), _e('highlights', amount=-0.2)],
        'Vintage': [_e('fade_film', amount=0.4), _e('split_tone', shadow_color=[0.3, 0.2, 0.5], highlight_color=[1.0, 0.85, 0.6], amount=0.35),
                    _e('film_grain', amount=0.08), _e('vignette', amount=0.4)],
    },
    'stack': {
        'Glow-Pop': [_e('glow', threshold=0.5, radius=30.0, intensity=0.7), _e('vibrance', amount=0.3)],
        'Glitch-Treffer': [_e('glitch', intensity=0.7), _e('rgb_split', distance=14.0), _e('noise', amount=0.08)],
        'Traum-Unschärfe': [_e('gaussian_blur', radius=6.0), _e('glow', threshold=0.4, radius=50.0, intensity=0.6), _e('fade_film', amount=0.2)],
        'Velocity-Glanz': [_e('highlight_glow', amount=0.4), _e('chromatic_aberration', amount=0.004), _e('sharpen', amount=0.5)],
        'Licht-Leck warm': [_e('light_leak', intensity=0.7), _e('film_grain', amount=0.05)],
    },
    'shake': {
        'Leicht': {'amplitude': 8.0, 'rotation': 0.6, 'frequency': 6.0, 'zoom': 1.03, 'style': 'smooth'},
        'Mittel': {'amplitude': 18.0, 'rotation': 1.5, 'frequency': 9.0, 'zoom': 1.06, 'style': 'smooth'},
        'Stark (Aufprall)': {'amplitude': 40.0, 'rotation': 3.0, 'frequency': 14.0, 'zoom': 1.1, 'style': 'impact'},
        'Zittern': {'amplitude': 12.0, 'rotation': 1.0, 'frequency': 24.0, 'zoom': 1.05, 'style': 'jitter'},
    },
    'transition': {
        'Whip links': {'type': 'whip', 'dur': 0.3, 'params': {'direction': 'left'}},
        'Whip rechts': {'type': 'whip', 'dur': 0.3, 'params': {'direction': 'right'}},
        'Zoom-Stoß': {'type': 'zoom_in', 'dur': 0.35, 'params': {'amount': 0.7, 'blur': 0.45}},
        'Weicher Blitz': {'type': 'flash', 'dur': 0.25, 'params': {'strength': 0.9}},
        'Glitch-Schnitt': {'type': 'glitch', 'dur': 0.2},
        'Kreis': {'type': 'circle', 'dur': 0.5},
        'Herz': {'type': 'shape', 'dur': 0.6, 'params': {'shape': 'heart', 'rotate': 0.0}},
        'Drehung': {'type': 'spin', 'dur': 0.4, 'params': {'angle': 180.0}},
        'Überblenden': {'type': 'dissolve', 'dur': 0.5},
        'Morph': {'type': 'morph', 'dur': 0.4},
    },
    'curve': {
        'Velocity S-Kurve': [0.75, 0.0, 0.25, 1.0],
        'Hart rein': 'expoIn',
        'Weich raus': 'easeOutStrong',
        'Überschwingen': 'back',
        'Federn': 'elastic',
        'Linear': 'linear',
    },
    'anim': {
        'Zoom-In langsam': {'relative': True, 'tracks': {'transform.scale': [[0.0, 1.0, 'easeInOut'], [1.0, 1.15]]}},
        'Zoom-Punch': {'relative': True, 'tracks': {'transform.scale': [[0.0, 1.3, 'easeOutStrong'], [0.35, 1.0, 'linear'], [1.0, 1.05]]}},
        'Schwenk links nach rechts': {'relative': True, 'tracks': {'transform.x': [[0.0, -0.06, 'easeInOut'], [1.0, 0.06]],
                                                                  'transform.scale': [[0.0, 1.15], [1.0, 1.15]]}},
        'Dreh-Einstieg': {'relative': True, 'tracks': {'transform.rotation': [[0.0, -25.0, 'easeOutStrong'], [0.4, 0.0]],
                                                      'transform.scale': [[0.0, 1.4, 'easeOutStrong'], [0.4, 1.0]]}},
        'Velocity-Rampe': {'relative': True, 'tracks': {'time.speed': [[0.0, 2.0, [0.75, 0.0, 0.25, 1.0]], [0.45, 0.3, [0.75, 0.0, 0.25, 1.0]], [1.0, 2.0]]}},
    },
    'text': {
        'TikTok weiß mit Kontur': {'font': 'TikTokSans', 'bold': True, 'size': 72, 'color': [1, 1, 1], 'stroke': 6.0, 'stroke_color': [0, 0, 0],
                                   'anim_in': {'type': 'none'}, 'anim_out': {'type': 'none'}},
        'Leucht-Titel': {'font': 'Inter', 'bold': True, 'size': 110, 'color': [1, 1, 1], 'glow': {'on': True, 'radius': 24, 'color': [1, 0.8, 0.95], 'strength': 0.8},
                         'anim_in': {'type': 'blur', 'dur': 0.6, 'stagger': 0.04, 'curve': 'easeOut'}},
        'Schreibmaschine': {'font': 'DejaVu Sans Mono', 'bold': False, 'size': 64, 'anim_in': {'type': 'typewriter', 'dur': 0.1, 'stagger': 0.07}},
        'Pop-In bunt': {'font': 'Inter', 'bold': True, 'size': 96, 'gradient': {'colors': [[1, 0.4, 0.7], [0.5, 0.6, 1.0]], 'angle': 0.0},
                        'anim_in': {'type': 'pop', 'dur': 0.45, 'stagger': 0.05, 'curve': 'easeOut'}},
    },
    'layout': {
        'Raster 2x2 Pop': _e('grid', rows=2, cols=2, gap=8.0, tile_anim='pop', progress=1.0, stagger=0.3),
        'Raster 3x3 Spiegel': _e('grid', rows=3, cols=3, mirror=True),
        'Waben': _e('hexagon', size=0.35, zoom=1.4),
        'Spiegel': _e('mirror', mode='left'),
        'Kaleidoskop': _e('kaleidoscope', segments=8),
        'Spirale': _e('spiral', count=8, scale_step=0.8, rotation_step=15.0),
        'Streifen': _e('strips', count=6, offset=0.08),
    },
    'mask': {
        'Kreis weich': {'type': 'circle', 'w': 0.8, 'h': 0.55, 'feather': 0.12},
        'Herz': {'type': 'shape', 'shape': 'heart', 'w': 0.7, 'h': 0.55, 'feather': 0.01},
        'Verlauf unten': {'type': 'linear', 'cy': 0.75, 'angle': -90.0, 'softness': 0.5},
        'Rechteck rund': {'type': 'rect', 'w': 0.8, 'h': 0.6, 'radius': 0.15, 'feather': 0.01},
    },
    'effect': {
        'Blitz kurz': _e('flash', amount=0.0),
        'Vignette dezent': _e('vignette', amount=0.3),
        'Filmkorn': _e('film_grain', amount=0.06),
        'Turbulenz weich': _e('turbulence', strength=25.0, scale=300.0, complexity=3, evolution=0.4),
    },
}


def _safe(name):
    s = re.sub(r'[^\w\- äöüÄÖÜß()]+', '_', name).strip()
    if not s:
        raise ValueError('ungültiger Preset-Name')
    return s


class Presets:
    def __init__(self, root):
        self.root = os.path.join(root, 'presets')

    def _dir(self, kind):
        if kind not in KINDS:
            raise ValueError('Preset-Art %r unbekannt (%s)' % (kind, ', '.join(KINDS)))
        d = os.path.join(self.root, kind)
        os.makedirs(d, exist_ok=True)
        return d

    def list(self, kind):
        out = [{'name': n, 'builtin': True} for n in BUILTIN.get(kind, {})]
        d = self._dir(kind)
        for f in sorted(os.listdir(d)):
            if f.endswith('.json'):
                out.append({'name': f[:-5], 'builtin': False})
        return out

    def get(self, kind, name):
        d = self._dir(kind)
        path = os.path.join(d, _safe(name) + '.json')
        if os.path.exists(path):
            with open(path, encoding='utf-8') as f:
                return json.load(f)['data']
        if name in BUILTIN.get(kind, {}):
            return copy.deepcopy(BUILTIN[kind][name])
        raise KeyError('Preset %s/%s nicht gefunden' % (kind, name))

    def save(self, kind, name, data, overwrite=True):
        path = os.path.join(self._dir(kind), _safe(name) + '.json')
        if os.path.exists(path) and not overwrite:
            raise FileExistsError('Preset %s/%s gibt es schon' % (kind, name))
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({'kind': kind, 'name': name, 'data': data}, f, ensure_ascii=False, indent=1)
        return name

    def delete(self, kind, name):
        path = os.path.join(self._dir(kind), _safe(name) + '.json')
        if not os.path.exists(path):
            if name in BUILTIN.get(kind, {}):
                raise PermissionError('eingebaute Presets können nicht gelöscht werden')
            raise KeyError('Preset %s/%s nicht gefunden' % (kind, name))
        os.remove(path)

    def duplicate(self, kind, name, new_name):
        return self.save(kind, new_name, self.get(kind, name), overwrite=False)
