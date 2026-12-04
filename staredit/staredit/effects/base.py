"""Effekt-Architektur: Register, Parameter-Schema, Auswertung eines Effekt-Stapels.

Ein Effekt im Projekt:  {"id": "e1a2b3c4", "type": "glow", "on": true, "mix": 1.0, "params": {...}, "mask": optional}
Jeder Parameter darf animiert sein (Keyframes, siehe anim.py). "mix" (0..1) blendet zwischen Eingang und Ergebnis.

Arten:
  color      fn(rgb_gerade[H,W,3], p, ctx) -> rgb        Farbe/Licht, pro Pixel (Alpha bleibt)
  spatial    fn(rgba_vormult[H,W,4], p, ctx) -> rgba     Geometrie, Unschärfe, Layouts (Alpha wandert mit)
  transform  fn(p, ctx) -> {dx, dy, scale, rot}          Kamera-Effekte (Shake, Zoom, Drehung): wirken auf die
                                                          Clip-Transformation, dadurch mit Bewegungsunschärfe
  temporal   vom Compositor ausgewertet (Bildmischung, Bewegungsspuren, Vektor-Unschärfe)

Pixelwerte (Radius, Versatz …) gelten in Pixeln der Export-Auflösung und werden für die Vorschau mit ctx['px']
skaliert, damit Vorschau und Export gleich aussehen.
"""
import copy

import numpy as np

from .. import anim
from ..model import new_id

REGISTRY = {}
CATEGORIES = ['color', 'blur', 'glow', 'distortion', 'motion', 'image', 'overlay', 'layout', 'turbulence']
CATEGORY_LABELS = {'color': 'Farbe', 'blur': 'Unschärfe', 'glow': 'Leuchten', 'distortion': 'Verzerrung',
                   'motion': 'Bewegung', 'image': 'Bildbearbeitung', 'overlay': 'Overlay', 'layout': 'Layout',
                   'turbulence': 'Turbulenz-Labor'}


class P:
    """Parameter-Beschreibung (für UI, Presets, Agent und Prüfung)"""

    def __init__(self, name, default, lo=None, hi=None, label=None, kind=None, choices=None, anim=True, unit=''):
        self.name, self.default, self.lo, self.hi = name, default, lo, hi
        self.label = label or name
        self.choices = choices
        self.anim = anim
        self.unit = unit
        if kind is None:
            if choices:
                kind = 'choice'
            elif isinstance(default, bool):
                kind = 'bool'
            elif isinstance(default, int) and not isinstance(default, bool) and isinstance(lo, int):
                kind = 'int'
            elif isinstance(default, (int, float)):
                kind = 'float'
            elif isinstance(default, (list, tuple)) and len(default) == 3 and all(isinstance(v, (int, float)) for v in default) and unit == 'color':
                kind = 'color'
            elif isinstance(default, (list, tuple)) and len(default) == 2:
                kind = 'point'
            elif isinstance(default, str):
                kind = 'text'
            else:
                kind = 'list'
        self.kind = kind

    def schema(self):
        d = {'name': self.name, 'label': self.label, 'kind': self.kind, 'default': self.default, 'anim': self.anim}
        if self.lo is not None:
            d['min'] = self.lo
        if self.hi is not None:
            d['max'] = self.hi
        if self.choices:
            d['choices'] = list(self.choices)
        if self.unit:
            d['unit'] = self.unit
        return d


class Effect:
    def __init__(self, name, label, category, kind, params, fn, desc='', needs=()):
        self.name, self.label, self.category, self.kind = name, label, category, kind
        self.params = params
        self.fn = fn
        self.desc = desc
        self.needs = set(needs)

    def schema(self):
        return {'type': self.name, 'label': self.label, 'category': self.category, 'kind': self.kind, 'desc': self.desc,
                'params': [p.schema() for p in self.params]}


def register(name, label, category, kind='color', params=(), desc='', needs=()):
    def deco(fn):
        if name in REGISTRY:
            raise ValueError('Effekt doppelt registriert: ' + name)
        REGISTRY[name] = Effect(name, label, category, kind, list(params), fn, desc, needs)
        return fn
    return deco


def get(name):
    try:
        return REGISTRY[name]
    except KeyError:
        raise KeyError('Effekt %r unbekannt' % name)


def defaults(name):
    return {p.name: copy.deepcopy(p.default) for p in get(name).params}


def new_effect(name, mix=1.0, **params):
    eff = get(name)
    p = defaults(name)
    for k, v in params.items():
        if k not in p:
            raise KeyError('Effekt %s hat keinen Parameter %r (%s)' % (name, k, ', '.join(p)))
        p[k] = v
    return {'id': new_id('e'), 'type': eff.name, 'on': True, 'mix': mix, 'params': p}


def check_params(effect_dict):
    """Parameter prüfen (Bereiche, bekannte Namen); gibt Liste von Problemen zurück"""
    eff = get(effect_dict['type'])
    prob = []
    known = {p.name: p for p in eff.params}
    for k, v in effect_dict.get('params', {}).items():
        if k not in known:
            prob.append('%s: unbekannter Parameter %s' % (eff.name, k))
            continue
        pd = known[k]
        if anim.is_animated(v) and not (isinstance(v.get('keys'), list) and all(isinstance(kk, dict) and 'v' in kk for kk in v['keys'])):
            prob.append('%s.%s: Keyframes kaputt' % (eff.name, k))
            continue
        vals = [kk['v'] for kk in v['keys']] if anim.is_animated(v) else [v]
        for x in vals:
            if pd.kind in ('float', 'int'):
                if not _is_num(x):
                    prob.append('%s.%s=%r ist keine Zahl' % (eff.name, k, x))
                elif (pd.lo is not None and x < pd.lo - 1e-9) or (pd.hi is not None and x > pd.hi + 1e-9):
                    prob.append('%s.%s=%s außerhalb %s..%s' % (eff.name, k, x, pd.lo, pd.hi))
            elif pd.kind == 'bool' and not isinstance(x, (bool, int)):
                prob.append('%s.%s=%r ist kein Ja/Nein-Wert' % (eff.name, k, x))
            elif pd.kind in ('color', 'point') and not (isinstance(x, (list, tuple)) and len(x) == len(pd.default) and all(_is_num(y) for y in x)):
                prob.append('%s.%s=%r: erwartet %d Zahlen' % (eff.name, k, x, len(pd.default)))
            elif pd.kind == 'choice' and x not in pd.choices:
                prob.append('%s.%s=%r nicht in %s' % (eff.name, k, x, pd.choices))
    mix = effect_dict.get('mix', 1.0)
    mixes = [kk.get('v') for kk in mix['keys']] if anim.is_animated(mix) and isinstance(mix.get('keys'), list) else [mix]
    if not all(_is_num(m) for m in mixes):
        prob.append('%s: mix=%r ist keine Zahl' % (eff.name, mix))
    return prob


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and np.isfinite(x)


def eval_params(effect_dict, t):
    eff = get(effect_dict['type'])
    out = {}
    params = effect_dict.get('params', {})
    for p in eff.params:
        v = params.get(p.name, p.default)
        out[p.name] = anim.value(v, t)
    return out


# ------------------------------------------------------------------------------------------ Hilfen
def to_straight(rgba):
    a = rgba[..., 3:4]
    rgb = np.where(a > 1e-4, rgba[..., :3] / np.maximum(a, 1e-4), 0.0)
    return np.clip(rgb, 0.0, 1.0), rgba[..., 3]


def to_premult(rgb, alpha):
    out = np.empty(rgb.shape[:2] + (4,), np.float32)
    out[..., :3] = rgb * alpha[..., None]
    out[..., 3] = alpha
    return out


def luma(rgb):
    return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722


def apply_stack(effects, rgba, t, ctx, mask_fn=None):
    """Effekt-Stapel (nur color/spatial) auf ein vormultipliziertes RGBA-Bild anwenden"""
    for e in effects:
        if not e.get('on', True):
            continue
        eff = get(e['type'])
        if eff.kind not in ('color', 'spatial'):
            continue
        mix = float(anim.value(e.get('mix', 1.0), t))
        if mix <= 0.0:
            continue
        p = eval_params(e, t)
        ctx['effect_id'] = e.get('id', '')
        ctx['params_at'] = lambda tt, _e=e: eval_params(_e, tt)      # Werte zu anderen Zeiten (Bewegungsunschärfe)
        before = rgba
        if eff.kind == 'color':
            opaque = ctx.get('opaque', False)
            if opaque:
                rgb = np.clip(rgba[..., :3], 0, 1)
                res = eff.fn(rgb, p, ctx)
                rgba = np.concatenate([np.clip(res, 0, 1), rgba[..., 3:4]], axis=2).astype(np.float32)
            else:
                rgb, a = to_straight(rgba)
                res = eff.fn(rgb, p, ctx)
                rgba = to_premult(np.clip(res, 0, 1).astype(np.float32), a)
        else:
            rgba = eff.fn(rgba, p, ctx).astype(np.float32)
            if ctx.get('opaque', False) and rgba[..., 3].min() < 0.999:
                ctx['opaque'] = False
        m = None
        if e.get('mask') and mask_fn is not None:
            m = mask_fn(e['mask'], t)
        if m is not None:
            mm = (m * mix)[..., None].astype(np.float32)
            rgba = before * (1 - mm) + rgba * mm
        elif mix < 1.0:
            rgba = before * (1 - mix) + rgba * mix
    return rgba


def transform_deltas(effects, t, ctx):
    """Summe der Kamera-Effekte: Verschiebung (Bildanteile), Zoom (Faktor), Drehung (Grad)"""
    dx = dy = rot = 0.0
    sc = 1.0
    for e in effects:
        if not e.get('on', True):
            continue
        eff = get(e['type'])
        if eff.kind != 'transform':
            continue
        mix = float(anim.value(e.get('mix', 1.0), t))
        if mix <= 0:
            continue
        d = eff.fn(eval_params(e, t), dict(ctx, t=t))
        dx += d.get('dx', 0.0) * mix
        dy += d.get('dy', 0.0) * mix
        rot += d.get('rot', 0.0) * mix
        sc *= 1.0 + (d.get('scale', 1.0) - 1.0) * mix
    return dx, dy, sc, rot


def catalog():
    out = {}
    for name, eff in REGISTRY.items():
        out.setdefault(eff.category, []).append(eff.schema())
    return out
