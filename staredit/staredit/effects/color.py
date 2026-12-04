"""Farb-Effekte (Farbkorrektur und Color Grading). Arbeiten auf geraden RGB-Werten 0..1."""
import os

import numpy as np
import cv2

from .base import register, P, luma
from .. import anim


def _smooth(e0, e1, x):
    t = np.clip((x - e0) / max(e1 - e0, 1e-6), 0, 1)
    return t * t * (3 - 2 * t)


def _scale_luma(rgb, L, L2):
    """Helligkeit von L auf L2 ändern, Farbe behalten. Helle Pixel: mit Faktor (begrenzt); fast schwarze Pixel: additiv
    (ein reiner Faktor würde winzige Farbreste vervielfachen und z. B. blaue Flecken in dunklen Haaren erzeugen)."""
    f = np.clip((L2 + 1e-3) / (L + 1e-3), 0.0, 3.0)[..., None]
    w = np.clip(L / 0.15, 0.0, 1.0)[..., None]
    return (rgb * f) * w + (rgb + (L2 - L)[..., None]) * (1 - w)


@register('brightness', 'Helligkeit', 'color', params=[P('amount', 0.0, -1.0, 1.0, 'Stärke')])
def brightness(rgb, p, ctx):
    return rgb + p['amount']


@register('contrast', 'Kontrast', 'color', params=[P('amount', 0.0, -1.0, 2.0, 'Stärke'), P('pivot', 0.5, 0.0, 1.0, 'Mitte')])
def contrast(rgb, p, ctx):
    return (rgb - p['pivot']) * (1 + p['amount']) + p['pivot']


@register('saturation', 'Sättigung', 'color', params=[P('amount', 0.0, -1.0, 2.0, 'Stärke')])
def saturation(rgb, p, ctx):
    L = luma(rgb)[..., None]
    return L + (rgb - L) * (1 + p['amount'])


@register('vibrance', 'Dynamik', 'color', params=[P('amount', 0.3, -1.0, 2.0, 'Stärke'), P('protect_skin', True, label='Hauttöne schützen')])
def vibrance(rgb, p, ctx):
    mx, mn = rgb.max(axis=2), rgb.min(axis=2)
    s = mx - mn
    w = p['amount'] * (1 - s)
    if p['protect_skin']:
        w = w * (1 - 0.6 * _skin_mask(rgb))
    L = luma(rgb)[..., None]
    return L + (rgb - L) * (1 + w[..., None])


def _skin_mask(rgb):
    hsv = cv2.cvtColor(np.clip(rgb, 0, 1).astype(np.float32), cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    hd = np.minimum(np.abs(h - 25.0), 360 - np.abs(h - 25.0))
    return (1 - _smooth(18, 35, hd)) * _smooth(0.08, 0.2, s) * (1 - _smooth(0.75, 0.95, s)) * _smooth(0.15, 0.35, v)


@register('hue', 'Farbton', 'color', params=[P('degrees', 0.0, -180.0, 180.0, 'Drehung', unit='°')])
def hue(rgb, p, ctx):
    a = np.radians(p['degrees'])
    # Drehung im YIQ-Raum (Helligkeit bleibt)
    T = np.array([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]], np.float32)
    Ti = np.linalg.inv(T).astype(np.float32)
    R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]], np.float32)
    M = (Ti @ R @ T).astype(np.float32)
    return rgb @ M.T


def _to_lin(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _to_srgb(x):
    x = np.clip(x, 0, None)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055)


@register('exposure', 'Belichtung', 'color', params=[P('stops', 0.0, -4.0, 4.0, 'Blenden'), P('offset', 0.0, -0.5, 0.5, 'Versatz')])
def exposure(rgb, p, ctx):
    lin = _to_lin(rgb) * (2.0 ** p['stops']) + p['offset']
    return _to_srgb(lin)


@register('temperature', 'Temperatur', 'color', params=[P('amount', 0.0, -1.0, 1.0, 'kalt … warm')])
def temperature(rgb, p, ctx):
    a = p['amount']
    m = np.array([1 + 0.28 * a, 1 + 0.04 * a, 1 - 0.32 * a], np.float32)
    return rgb * m


@register('tint', 'Tönung', 'color', params=[P('amount', 0.0, -1.0, 1.0, 'grün … magenta')])
def tint(rgb, p, ctx):
    a = p['amount']
    m = np.array([1 + 0.1 * a, 1 - 0.25 * a, 1 + 0.1 * a], np.float32)
    return rgb * m


@register('highlights', 'Lichter', 'color', params=[P('amount', 0.0, -1.0, 1.0, 'Stärke')])
def highlights(rgb, p, ctx):
    L = luma(rgb)
    return _scale_luma(rgb, L, L + p['amount'] * _smooth(0.45, 1.0, L) * 0.35)


@register('shadows', 'Tiefen', 'color', params=[P('amount', 0.0, -1.0, 1.0, 'Stärke')])
def shadows(rgb, p, ctx):
    L = luma(rgb)
    return _scale_luma(rgb, L, np.maximum(L + p['amount'] * (1 - _smooth(0.0, 0.55, L)) * 0.3, 0))


@register('whites', 'Weiß', 'color', params=[P('amount', 0.0, -1.0, 1.0, 'Stärke')])
def whites(rgb, p, ctx):
    return rgb + p['amount'] * 0.25 * _smooth(0.6, 1.0, luma(rgb))[..., None]


@register('blacks', 'Schwarz', 'color', params=[P('amount', 0.0, -1.0, 1.0, 'Stärke')])
def blacks(rgb, p, ctx):
    return rgb + p['amount'] * 0.2 * (1 - _smooth(0.0, 0.35, luma(rgb)))[..., None]


@register('gamma', 'Gamma', 'color', params=[P('gamma', 1.0, 0.2, 5.0, 'Gamma')])
def gamma(rgb, p, ctx):
    return np.power(np.clip(rgb, 0, 1), 1.0 / max(p['gamma'], 1e-3))


@register('levels', 'Tonwerte', 'color', params=[P('in_black', 0.0, 0.0, 1.0, 'Eingang Schwarz'), P('in_white', 1.0, 0.0, 1.0, 'Eingang Weiß'),
                                                 P('gamma', 1.0, 0.2, 5.0, 'Gamma'), P('out_black', 0.0, 0.0, 1.0, 'Ausgang Schwarz'),
                                                 P('out_white', 1.0, 0.0, 1.0, 'Ausgang Weiß')])
def levels(rgb, p, ctx):
    x = np.clip((rgb - p['in_black']) / max(p['in_white'] - p['in_black'], 1e-4), 0, 1)
    x = np.power(x, 1.0 / max(p['gamma'], 1e-3))
    return p['out_black'] + x * (p['out_white'] - p['out_black'])


_LUTS = {}


def _curve_lut(points):
    key = repr(points)
    lut = _LUTS.get(key)
    if lut is None:
        fn = anim._pchip_fn(points)
        xs = np.linspace(0, 1, 1024)
        lut = np.clip(np.array([fn(x) for x in xs], np.float32), 0, 1)
        _LUTS[key] = lut
    return lut


def _apply_curve(x, points):
    if points is None or points == [[0, 0], [1, 1]] or len(points) < 2:
        return x
    lut = _curve_lut(points)
    return np.interp(np.clip(x, 0, 1), np.linspace(0, 1, len(lut)), lut).astype(np.float32)


@register('curves', 'Kurven (RGB)', 'color', params=[P('master', [[0, 0], [1, 1]], label='Gesamt', kind='curve'),
                                                    P('red', [[0, 0], [1, 1]], label='Rot', kind='curve'),
                                                    P('green', [[0, 0], [1, 1]], label='Grün', kind='curve'),
                                                    P('blue', [[0, 0], [1, 1]], label='Blau', kind='curve')])
def curves(rgb, p, ctx):
    out = _apply_curve(rgb, p['master'])
    out = out.copy()
    for i, k in enumerate(('red', 'green', 'blue')):
        out[..., i] = _apply_curve(out[..., i], p[k])
    return out


@register('luma_curve', 'Helligkeitskurve', 'color', params=[P('points', [[0, 0], [0.25, 0.22], [0.75, 0.8], [1, 1]], label='Kurve', kind='curve')])
def luma_curve(rgb, p, ctx):
    L = luma(rgb)
    return _scale_luma(rgb, L, _apply_curve(L, p['points']))


@register('luma_gamma', 'Helligkeit (Gamma, Farbe bleibt)', 'color', params=[P('gamma', 1.0, 0.3, 3.0, 'Gamma (> 1 heller)')])
def luma_gamma(rgb, p, ctx):
    """Mitten heller/dunkler über die Helligkeit allein: Schwarz und Weiß bleiben, Sättigung bleibt"""
    g = max(float(p['gamma']), 1e-3)
    if abs(g - 1.0) < 1e-4:
        return rgb
    L = luma(rgb)
    return _scale_luma(rgb, L, np.power(np.clip(L, 0, 1), 1.0 / g))


@register('color_wheels', 'Farbräder', 'color', params=[
    P('lift', [0.0, 0.0, 0.0], label='Tiefen (Lift)', unit='rgb'), P('gamma', [0.0, 0.0, 0.0], label='Mitten (Gamma)', unit='rgb'),
    P('gain', [0.0, 0.0, 0.0], label='Lichter (Gain)', unit='rgb'), P('offset', [0.0, 0.0, 0.0], label='Versatz', unit='rgb')])
def color_wheels(rgb, p, ctx):
    lift = np.array(p['lift'], np.float32)
    gam = np.array(p['gamma'], np.float32)
    gain = np.array(p['gain'], np.float32)
    off = np.array(p['offset'], np.float32)
    x = rgb * (1 + gain) + lift * (1 - rgb) + off
    return np.power(np.clip(x, 0, None), 1.0 / np.maximum(1 + gam, 0.05))


@register('split_tone', 'Teiltonung', 'color', params=[
    P('shadow_color', [0.0, 0.45, 0.55], label='Farbe Tiefen', unit='color'), P('highlight_color', [1.0, 0.62, 0.35], label='Farbe Lichter', unit='color'),
    P('balance', 0.0, -1.0, 1.0, 'Balance'), P('amount', 0.3, 0.0, 1.0, 'Stärke')])
def split_tone(rgb, p, ctx):
    L = luma(rgb)[..., None]
    b = p['balance'] * 0.3
    ws = 1 - _smooth(0.0, 0.5 + b, L)
    wh = _smooth(0.5 + b, 1.0, L)
    sc = np.array(p['shadow_color'], np.float32) - 0.5
    hc = np.array(p['highlight_color'], np.float32) - 0.5
    return rgb + p['amount'] * 0.35 * (ws * sc + wh * hc)


_CUBES = {}


def _load_cube(path):
    if path in _CUBES:
        return _CUBES[path]
    size = None
    data = []
    dmin, dmax = np.zeros(3, np.float32), np.ones(3, np.float32)
    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith('#'):
                continue
            up = s.upper()
            if up.startswith('LUT_3D_SIZE'):
                size = int(s.split()[1])
            elif up.startswith('DOMAIN_MIN'):
                dmin = np.array([float(v) for v in s.split()[1:4]], np.float32)
            elif up.startswith('DOMAIN_MAX'):
                dmax = np.array([float(v) for v in s.split()[1:4]], np.float32)
            elif up[0].isalpha():
                continue
            else:
                data.append([float(v) for v in s.split()[:3]])
    if not size or len(data) != size ** 3:
        raise ValueError('LUT %s: erwartet %s^3 Einträge, gefunden %d' % (path, size, len(data)))
    lut = np.array(data, np.float32).reshape(size, size, size, 3)        # Index [b][g][r] (Rot läuft am schnellsten)
    _CUBES[path] = (lut, dmin, dmax)
    return _CUBES[path]


def apply_lut3d(rgb, lut, dmin=0.0, dmax=1.0):
    n = lut.shape[0]
    x = np.clip((rgb - dmin) / (dmax - dmin), 0, 1) * (n - 1)
    i0 = np.floor(x).astype(np.int32)
    i0 = np.minimum(i0, n - 2)
    f = x - i0
    r0, g0, b0 = i0[..., 0], i0[..., 1], i0[..., 2]
    fr, fg, fb = f[..., 0:1], f[..., 1:2], f[..., 2:3]
    out = 0
    for db, wb in ((0, 1 - fb), (1, fb)):
        for dg, wg in ((0, 1 - fg), (1, fg)):
            for dr, wr in ((0, 1 - fr), (1, fr)):
                out = out + lut[b0 + db, g0 + dg, r0 + dr] * (wb * wg * wr)
    return out


@register('lut', 'LUT (.cube)', 'color', params=[P('path', '', label='Datei', kind='file', anim=False), P('intensity', 1.0, 0.0, 1.0, 'Stärke')])
def lut(rgb, p, ctx):
    path = p['path']
    if not path:
        return rgb
    if not os.path.isabs(path) and ctx.get('project_dir'):
        path = os.path.join(ctx['project_dir'], path)
    table, dmin, dmax = _load_cube(path)
    out = apply_lut3d(rgb, table, dmin, dmax)
    return rgb + (out - rgb) * p['intensity']


def _hsv(rgb):
    return cv2.cvtColor(np.clip(rgb, 0, 1).astype(np.float32), cv2.COLOR_RGB2HSV)


def _hue_weight(hsv, center, width, soft):
    d = np.abs(hsv[..., 0] - center)
    d = np.minimum(d, 360 - d)
    return (1 - _smooth(width / 2, width / 2 + max(soft, 1e-3), d)) * _smooth(0.04, 0.15, hsv[..., 1])


@register('selective_color', 'Selektive Farbe', 'color', params=[
    P('hue', 0.0, 0.0, 360.0, 'Zielfarbton', unit='°'), P('width', 40.0, 2.0, 180.0, 'Breite', unit='°'), P('softness', 25.0, 0.0, 90.0, 'Weichheit', unit='°'),
    P('hue_shift', 0.0, -180.0, 180.0, 'Farbton verschieben', unit='°'), P('saturation', 0.0, -1.0, 1.0, 'Sättigung'), P('lightness', 0.0, -1.0, 1.0, 'Helligkeit')])
def selective_color(rgb, p, ctx):
    hsv = _hsv(rgb)
    w = _hue_weight(hsv, p['hue'], p['width'], p['softness'])
    hsv[..., 0] = (hsv[..., 0] + p['hue_shift'] * w) % 360
    hsv[..., 1] = np.clip(hsv[..., 1] * (1 + p['saturation'] * w), 0, 1)
    hsv[..., 2] = np.clip(hsv[..., 2] * (1 + p['lightness'] * w), 0, 1)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


@register('color_isolate', 'Farbe isolieren', 'color', params=[
    P('hue', 0.0, 0.0, 360.0, 'Farbton behalten', unit='°'), P('width', 40.0, 2.0, 180.0, 'Breite', unit='°'), P('softness', 20.0, 0.0, 90.0, 'Weichheit', unit='°'),
    P('amount', 1.0, 0.0, 1.0, 'Rest entsättigen')])
def color_isolate(rgb, p, ctx):
    hsv = _hsv(rgb)
    w = _hue_weight(hsv, p['hue'], p['width'], p['softness'])[..., None]
    L = luma(rgb)[..., None]
    grey = rgb + (L - rgb) * p['amount']
    return grey * (1 - w) + rgb * w


@register('black_white', 'Schwarz-Weiß', 'color', params=[
    P('amount', 1.0, 0.0, 1.0, 'Stärke'), P('red', 0.3, -1.0, 2.0, 'Rot-Anteil'), P('green', 0.59, -1.0, 2.0, 'Grün-Anteil'), P('blue', 0.11, -1.0, 2.0, 'Blau-Anteil'),
    P('tint_color', [1.0, 0.92, 0.8], label='Tönung', unit='color'), P('tint', 0.0, 0.0, 1.0, 'Tönung Stärke')])
def black_white(rgb, p, ctx):
    w = np.array([p['red'], p['green'], p['blue']], np.float32)
    g = (rgb @ (w / max(abs(w.sum()), 1e-3)))[..., None]
    toned = g * (1 - p['tint']) + g * np.array(p['tint_color'], np.float32) * p['tint']
    return rgb + (toned - rgb) * p['amount']


@register('invert', 'Umkehren', 'color', params=[P('amount', 1.0, 0.0, 1.0, 'Stärke')])
def invert(rgb, p, ctx):
    return rgb + (1 - 2 * rgb) * p['amount']


@register('channel_mixer', 'Kanalmixer', 'color', params=[
    P('red', [1.0, 0.0, 0.0], label='Rot aus (R,G,B)', unit='rgb'), P('green', [0.0, 1.0, 0.0], label='Grün aus (R,G,B)', unit='rgb'),
    P('blue', [0.0, 0.0, 1.0], label='Blau aus (R,G,B)', unit='rgb')])
def channel_mixer(rgb, p, ctx):
    M = np.array([p['red'], p['green'], p['blue']], np.float32)
    return rgb @ M.T


@register('gradient_map', 'Verlaufsumsetzung', 'color', params=[
    P('dark', [0.05, 0.02, 0.15], label='Dunkel', unit='color'), P('mid', [0.75, 0.2, 0.45], label='Mitte', unit='color'),
    P('light', [1.0, 0.9, 0.7], label='Hell', unit='color'), P('amount', 1.0, 0.0, 1.0, 'Stärke')])
def gradient_map(rgb, p, ctx):
    L = np.clip(luma(rgb), 0, 1)[..., None]
    d, m, l = [np.array(p[k], np.float32) for k in ('dark', 'mid', 'light')]
    lo = d + (m - d) * np.clip(L * 2, 0, 1)
    hi = m + (l - m) * np.clip(L * 2 - 1, 0, 1)
    out = np.where(L < 0.5, lo, hi)
    return rgb + (out - rgb) * p['amount']


@register('colorize', 'Einfärben', 'color', params=[P('color', [1.0, 0.3, 0.5], label='Farbe', unit='color'), P('amount', 0.5, 0.0, 1.0, 'Stärke')])
def colorize(rgb, p, ctx):
    L = luma(rgb)[..., None]
    target = L * np.array(p['color'], np.float32) * 1.6
    return rgb + (np.clip(target, 0, 1) - rgb) * p['amount']


@register('flash', 'Blitz', 'overlay', params=[P('amount', 0.0, 0.0, 1.0, 'Stärke'), P('color', [1.0, 1.0, 1.0], label='Farbe', unit='color')],
          desc='Bild Richtung Farbe ziehen (mit Keyframes als Blitz auf dem Takt)')
def flash(rgb, p, ctx):
    return rgb + (np.array(p['color'], np.float32) - rgb) * p['amount']


@register('fade_film', 'Verblassen (Film)', 'color', params=[P('amount', 0.3, 0.0, 1.0, 'Stärke')])
def fade_film(rgb, p, ctx):
    a = p['amount']
    L = luma(rgb)[..., None]
    x = rgb * (1 - 0.18 * a) + 0.08 * a
    return L + (x - L) * (1 - 0.3 * a)


@register('color_match', 'Farbangleich (Lab)', 'color', params=[
    P('l_gain', 1.0, 0.2, 3.0, 'Helligkeit Kontrast'), P('l_off', 0.0, -60.0, 60.0, 'Helligkeit Versatz'),
    P('a_gain', 1.0, 0.0, 3.0, 'a Streuung'), P('a_off', 0.0, -40.0, 40.0, 'a Versatz (grün-rot)'),
    P('b_gain', 1.0, 0.0, 3.0, 'b Streuung'), P('b_off', 0.0, -40.0, 40.0, 'b Versatz (blau-gelb)'),
    P('l_mean', 50.0, 0.0, 100.0, 'Bezug L'), P('strength', 1.0, 0.0, 1.0, 'Stärke'), P('protect_skin', 0.5, 0.0, 1.0, 'Haut schützen')],
    desc='Vom KI-Coloring gesetzt: gleicht Helligkeit, Kontrast und Farbstich eines Clips an ein Ziel an')
def color_match(rgb, p, ctx):
    lab = cv2.cvtColor(np.clip(rgb, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
    out = lab.copy()
    out[..., 0] = (lab[..., 0] - p['l_mean']) * p['l_gain'] + p['l_mean'] + p['l_off']
    out[..., 1] = lab[..., 1] * p['a_gain'] + p['a_off']
    out[..., 2] = lab[..., 2] * p['b_gain'] + p['b_off']
    if p['protect_skin'] > 0:
        sk = _skin_mask(rgb) * p['protect_skin']
        for c in (1, 2):
            out[..., c] = out[..., c] * (1 - sk) + (lab[..., c] + (out[..., c] - lab[..., c]) * 0.35) * sk
    out[..., 0] = np.clip(out[..., 0], 0, 100)
    res = cv2.cvtColor(out, cv2.COLOR_LAB2RGB)
    return rgb + (res - rgb) * p['strength']
