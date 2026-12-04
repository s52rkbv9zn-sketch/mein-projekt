"""Mischmodi (nach der W3C-Compositing-Spezifikation). Leinwand ist immer deckend; die Ebene ist vormultipliziert."""
import numpy as np

from .effects.base import luma


def _lum(c):
    return c[..., 0] * 0.3 + c[..., 1] * 0.59 + c[..., 2] * 0.11


def _clip_color(c):
    L = _lum(c)[..., None]
    n = c.min(axis=-1, keepdims=True)
    x = c.max(axis=-1, keepdims=True)
    c = np.where(n < 0, L + (c - L) * L / np.maximum(L - n, 1e-6), c)
    c = np.where(x > 1, L + (c - L) * (1 - L) / np.maximum(x - L, 1e-6), c)
    return c


def _set_lum(c, l):
    d = l - _lum(c)
    return _clip_color(c + d[..., None])


def _sat(c):
    return c.max(axis=-1) - c.min(axis=-1)


def _set_sat(c, s):
    mx = c.max(axis=-1, keepdims=True)
    mn = c.min(axis=-1, keepdims=True)
    rng = mx - mn
    out = np.where(rng > 1e-6, (c - mn) * s[..., None] / np.maximum(rng, 1e-6), 0.0)
    return out


def blend_rgb(cb, cs, mode):
    """Mischfunktion B(Cb, Cs) auf geraden Farben 0..1"""
    if mode == 'normal':
        return cs
    if mode == 'multiply':
        return cb * cs
    if mode == 'screen':
        return cb + cs - cb * cs
    if mode == 'overlay':
        return np.where(cb <= 0.5, 2 * cb * cs, 1 - 2 * (1 - cb) * (1 - cs))
    if mode == 'hard_light':
        return np.where(cs <= 0.5, 2 * cb * cs, 1 - 2 * (1 - cb) * (1 - cs))
    if mode == 'soft_light':
        d = np.where(cb <= 0.25, ((16 * cb - 12) * cb + 4) * cb, np.sqrt(np.clip(cb, 0, 1)))
        return np.where(cs <= 0.5, cb - (1 - 2 * cs) * cb * (1 - cb), cb + (2 * cs - 1) * (d - cb))
    if mode == 'darken':
        return np.minimum(cb, cs)
    if mode == 'lighten':
        return np.maximum(cb, cs)
    if mode == 'difference':
        return np.abs(cb - cs)
    if mode == 'exclusion':
        return cb + cs - 2 * cb * cs
    if mode == 'add':
        return np.minimum(cb + cs, 1.0)
    if mode == 'subtract':
        return np.maximum(cb - cs, 0.0)
    if mode == 'color_dodge':
        return np.where(cb <= 0, 0.0, np.where(cs >= 1, 1.0, np.minimum(1.0, cb / np.maximum(1 - cs, 1e-6))))
    if mode == 'color_burn':
        return np.where(cb >= 1, 1.0, np.where(cs <= 0, 0.0, 1 - np.minimum(1.0, (1 - cb) / np.maximum(cs, 1e-6))))
    if mode == 'linear_light':
        return np.clip(cb + 2 * cs - 1, 0, 1)
    if mode == 'hue':
        return _set_lum(_set_sat(cs, _sat(cb)), _lum(cb))
    if mode == 'saturation':
        return _set_lum(_set_sat(cb, _sat(cs)), _lum(cb))
    if mode == 'color':
        return _set_lum(cs, _lum(cb))
    if mode == 'luminosity':
        return _set_lum(cb, _lum(cs))
    raise ValueError('Mischmodus %r unbekannt' % mode)


def composite(canvas, layer_premult, mode='normal', opacity=1.0):
    """Ebene (vormult. RGBA, float32) auf die deckende Leinwand (RGB float32) mischen; ändert canvas direkt"""
    a = layer_premult[..., 3:4] * opacity
    if not np.any(a > 1e-4):
        return canvas
    if mode == 'normal':
        canvas *= (1 - a)
        canvas += layer_premult[..., :3] * opacity
        return canvas
    cs = np.where(layer_premult[..., 3:4] > 1e-4, layer_premult[..., :3] / np.maximum(layer_premult[..., 3:4], 1e-4), 0.0)
    cs = np.clip(cs, 0, 1)
    b = blend_rgb(np.clip(canvas, 0, 1), cs, mode)
    canvas[...] = canvas * (1 - a) + b * a
    return canvas
