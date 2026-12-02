"""Bildbearbeitung und Overlays: Schärfen, Klarheit, Entrauschen, Kanten, Relief, Tontrennung, Schwelle,
Verpixeln, Mosaik, Raster, Körnung, Partikel, Textur, Rahmen, Kinobalken, Form-Overlay."""
import math

import numpy as np
import cv2

from .base import register, P, luma
from .blur import gauss
from .. import noise


def _px(ctx, v):
    return float(v) * float(ctx.get('px', 1.0))


@register('sharpen', 'Schärfen', 'image', params=[
    P('amount', 0.6, 0.0, 3.0, 'Stärke'), P('radius', 1.5, 0.3, 20.0, 'Radius', unit='px'), P('threshold', 0.0, 0.0, 0.2, 'Schwelle')])
def sharpen(rgb, p, ctx):
    bl = gauss(rgb, max(0.3, _px(ctx, p['radius'])))
    d = rgb - bl
    if p['threshold'] > 0:
        d = d * np.clip((np.abs(d) - p['threshold']) / max(p['threshold'], 1e-3), 0, 1)
    return rgb + d * p['amount']


@register('clarity', 'Klarheit', 'image', params=[P('amount', 0.3, -1.0, 2.0, 'Stärke'), P('radius', 30.0, 2.0, 300.0, 'Radius', unit='px')])
def clarity(rgb, p, ctx):
    L = luma(rgb)
    Lb = gauss(L, _px(ctx, p['radius']))
    mid = 1 - np.abs(L - 0.5) * 2
    L2 = L + (L - Lb) * p['amount'] * (0.4 + 0.6 * mid)
    from .color import _scale_luma
    return _scale_luma(rgb, L, L2)


@register('denoise', 'Entrauschen', 'image', params=[P('strength', 0.4, 0.0, 1.0, 'Stärke')])
def denoise(rgb, p, ctx):
    s = p['strength']
    if s <= 0:
        return rgb
    out = cv2.bilateralFilter(rgb.astype(np.float32), 0, 0.04 + 0.12 * s, max(1.0, _px(ctx, 2 + 6 * s)))
    return rgb + (out - rgb) * min(1.0, s * 1.5)


@register('edge_detect', 'Kanten', 'image', params=[
    P('mode', 'sobel', label='Verfahren', choices=['sobel', 'laplace', 'canny']), P('strength', 1.0, 0.0, 4.0, 'Stärke'),
    P('invert', False, label='Umkehren'), P('colored', False, label='farbig')])
def edge_detect(rgb, p, ctx):
    g = luma(rgb).astype(np.float32)
    if p['mode'] == 'canny':
        e = cv2.Canny((np.clip(g, 0, 1) * 255).astype(np.uint8), 60, 140).astype(np.float32) / 255.0
    elif p['mode'] == 'laplace':
        e = np.abs(cv2.Laplacian(gauss(g, 1.0), cv2.CV_32F, ksize=3)) * 4
    else:
        e = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)) * 0.5
    e = np.clip(e * p['strength'], 0, 1)
    if p['invert']:
        e = 1 - e
    return rgb * e[..., None] * 1.5 if p['colored'] else np.repeat(e[..., None], 3, axis=2)


@register('emboss', 'Relief', 'image', params=[P('strength', 1.0, 0.0, 4.0, 'Stärke'), P('angle', 135.0, -180.0, 180.0, 'Lichtrichtung', unit='°'),
                                              P('color', 0.0, 0.0, 1.0, 'Farbe behalten')])
def emboss(rgb, p, ctx):
    g = luma(rgb).astype(np.float32)
    a = math.radians(p['angle'])
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    e = np.clip(0.5 + (gx * math.cos(a) + gy * math.sin(a)) * 0.25 * p['strength'], 0, 1)[..., None]
    grey = np.repeat(e, 3, axis=2)
    return grey * (1 - p['color']) + np.clip(rgb * e * 2, 0, 1) * p['color']


@register('posterize', 'Tontrennung', 'image', params=[P('levels', 6, 2, 64, 'Stufen')])
def posterize(rgb, p, ctx):
    n = max(2, int(p['levels']))
    return np.round(np.clip(rgb, 0, 1) * (n - 1)) / (n - 1)


@register('threshold', 'Schwellenwert', 'image', params=[P('level', 0.5, 0.0, 1.0, 'Schwelle'), P('softness', 0.02, 0.0, 0.5, 'Weichheit'),
                                                        P('dark', [0.0, 0.0, 0.0], label='Dunkel', unit='color'), P('light', [1.0, 1.0, 1.0], label='Hell', unit='color')])
def threshold(rgb, p, ctx):
    L = luma(rgb)
    s = max(p['softness'], 1e-4)
    m = np.clip((L - p['level'] + s / 2) / s, 0, 1)[..., None]
    return np.array(p['dark'], np.float32) * (1 - m) + np.array(p['light'], np.float32) * m


@register('pixelate', 'Verpixeln', 'image', kind='spatial', params=[P('size', 24.0, 1.0, 400.0, 'Pixelgröße', unit='px')])
def pixelate(rgba, p, ctx):
    s = max(1.0, _px(ctx, p['size']))
    h, w = rgba.shape[:2]
    small = cv2.resize(rgba, (max(1, int(round(w / s))), max(1, int(round(h / s)))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


@register('mosaic', 'Mosaik', 'image', kind='spatial', params=[P('size', 40.0, 4.0, 400.0, 'Kachelgröße', unit='px'), P('gap', 2.0, 0.0, 40.0, 'Fuge', unit='px'),
                                                              P('bevel', 0.3, 0.0, 1.0, 'Kante')])
def mosaic(rgba, p, ctx):
    s = max(2.0, _px(ctx, p['size']))
    h, w = rgba.shape[:2]
    out = pixelate(rgba, {'size': p['size']}, ctx)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    fx, fy = (x % s) / s, (y % s) / s
    g = _px(ctx, p['gap']) / s
    inside = ((fx > g / 2) & (fx < 1 - g / 2) & (fy > g / 2) & (fy < 1 - g / 2)).astype(np.float32)
    shade = 1 + p['bevel'] * 0.25 * ((0.5 - fx) + (0.5 - fy))
    out = out * (inside * shade)[..., None]
    return out


@register('halftone', 'Raster (Halbton)', 'image', params=[
    P('size', 10.0, 2.0, 100.0, 'Punktgröße', unit='px'), P('angle', 45.0, -90.0, 90.0, 'Winkel', unit='°'), P('color', False, label='farbig'),
    P('ink', [0.05, 0.05, 0.08], label='Druckfarbe', unit='color'), P('paper', [0.97, 0.95, 0.9], label='Papier', unit='color')])
def halftone(rgb, p, ctx):
    h, w = rgb.shape[:2]
    s = max(2.0, _px(ctx, p['size']))
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    a = math.radians(p['angle'])
    u = (x * math.cos(a) + y * math.sin(a)) / s
    v = (-x * math.sin(a) + y * math.cos(a)) / s
    du, dv = u - np.floor(u) - 0.5, v - np.floor(v) - 0.5
    d = np.sqrt(du * du + dv * dv) * 2                         # 0 Mitte .. ~1.41 Ecke
    L = gauss(luma(rgb), s * 0.4)
    rad = np.sqrt(np.clip(1 - L, 0, 1)) * 1.0
    m = np.clip((rad - d) * s * 0.5 + 0.5, 0, 1)[..., None]
    if p['color']:
        return np.array(p['paper'], np.float32) * (1 - m) + gauss(rgb, s * 0.4) * m
    return np.array(p['paper'], np.float32) * (1 - m) + np.array(p['ink'], np.float32) * m


def _grain_field(h, w, ctx, size, seed, animated):
    frame = int(ctx.get('frame', 0)) if animated else 0
    rng = np.random.default_rng((int(seed) * 7919 + frame * 104729) & 0xFFFFFFFF)
    s = max(1.0, size)
    gh, gw = max(2, int(h / s)), max(2, int(w / s))
    n = rng.standard_normal((gh, gw, 3)).astype(np.float32)
    if (gh, gw) != (h, w):
        n = cv2.resize(n, (w, h), interpolation=cv2.INTER_LINEAR)
    return n


@register('grain', 'Körnung', 'image', params=[
    P('amount', 0.06, 0.0, 0.5, 'Stärke'), P('size', 1.5, 1.0, 10.0, 'Korngröße', unit='px'), P('mono', True, label='einfarbig'),
    P('animated', True, label='bewegt'), P('seed', 1, 0, 9999, 'Zufall')])
def grain(rgb, p, ctx):
    h, w = rgb.shape[:2]
    n = _grain_field(h, w, ctx, _px(ctx, p['size']), p['seed'], p['animated'])
    if p['mono']:
        n = np.repeat(n[..., :1], 3, axis=2)
    return rgb + n * p['amount']


@register('film_grain', 'Filmkorn', 'overlay', params=[
    P('amount', 0.08, 0.0, 0.5, 'Stärke'), P('size', 2.0, 1.0, 10.0, 'Korngröße', unit='px'), P('response', 0.7, 0.0, 1.0, 'Mitten betonen'),
    P('seed', 2, 0, 9999, 'Zufall')])
def film_grain(rgb, p, ctx):
    h, w = rgb.shape[:2]
    n = _grain_field(h, w, ctx, _px(ctx, p['size']), p['seed'], True)
    n = n[..., :1] * 0.8 + n * 0.2
    L = luma(rgb)[..., None]
    resp = 1 - p['response'] * np.abs(L - 0.5) * 2
    return rgb + n * p['amount'] * resp


@register('noise', 'Rauschen', 'distortion', params=[P('amount', 0.1, 0.0, 1.0, 'Stärke'), P('mono', False, label='einfarbig'),
                                                    P('animated', True, label='bewegt'), P('seed', 3, 0, 9999, 'Zufall')])
def noise_fx(rgb, p, ctx):
    h, w = rgb.shape[:2]
    n = _grain_field(h, w, ctx, 1.0, p['seed'], p['animated'])
    if p['mono']:
        n = np.repeat(n[..., :1], 3, axis=2)
    return rgb + n * p['amount'] * 0.5


_PART_TYPES = ['dust', 'sparkle', 'snow', 'bokeh', 'stars']


@register('particles', 'Partikel', 'overlay', params=[
    P('type', 'sparkle', label='Art', choices=_PART_TYPES), P('count', 60, 1, 600, 'Anzahl'), P('size', 6.0, 1.0, 80.0, 'Größe', unit='px'),
    P('speed', 60.0, 0.0, 1500.0, 'Tempo', unit='px/s'), P('direction', -90.0, -180.0, 180.0, 'Richtung', unit='°'),
    P('opacity', 0.8, 0.0, 1.0, 'Deckkraft'), P('color', [1.0, 0.95, 0.85], label='Farbe', unit='color'), P('twinkle', 0.6, 0.0, 1.0, 'Funkeln'),
    P('seed', 5, 0, 9999, 'Zufall')])
def particles(rgb, p, ctx):
    h, w = rgb.shape[:2]
    t = ctx.get('t', 0.0)
    layer = np.zeros((h, w), np.float32)
    s = int(p['seed'])
    a = math.radians(p['direction'])
    vx, vy = math.cos(a) * _px(ctx, p['speed']), math.sin(a) * _px(ctx, p['speed'])
    kind = p['type']
    for i in range(int(p['count'])):
        r1, r2, r3, r4 = (noise.hash01(s, i, k) for k in range(4))
        sp = 0.5 + r3
        x = (r1 * w + vx * sp * t + math.sin(t * (0.5 + r4) + i) * 6 * ctx.get('px', 1.0)) % w
        y = (r2 * h + vy * sp * t) % h
        size = _px(ctx, p['size']) * (0.4 + r4 * 1.2)
        tw = 1 - p['twinkle'] * (0.5 + 0.5 * math.sin(t * (3 + 5 * r1) + 10 * r2))
        val = float(tw)
        c = (int(x * 16), int(y * 16))
        if kind == 'sparkle' or kind == 'stars':
            L = int(size * 2.2 * 16)
            cv2.line(layer, (c[0] - L, c[1]), (c[0] + L, c[1]), val, 1, cv2.LINE_AA, shift=4)
            cv2.line(layer, (c[0], c[1] - L), (c[0], c[1] + L), val, 1, cv2.LINE_AA, shift=4)
            cv2.circle(layer, c, max(1, int(size * 0.35 * 16)), val, -1, cv2.LINE_AA, shift=4)
        else:
            rad = size if kind != 'dust' else size * 0.35
            cv2.circle(layer, c, max(1, int(rad * 16)), val * (0.5 if kind == 'bokeh' else 1.0), -1, cv2.LINE_AA, shift=4)
    if kind in ('bokeh', 'snow'):
        layer = gauss(layer, _px(ctx, p['size']) * 0.35)
    glow = gauss(layer, _px(ctx, p['size']) * 1.2) * 0.6
    m = np.clip(layer + glow, 0, 1)[..., None] * p['opacity']
    return 1 - (1 - rgb) * (1 - m * np.array(p['color'], np.float32))


@register('texture', 'Textur', 'overlay', params=[
    P('kind', 'paper', label='Art', choices=['paper', 'dust', 'scratches', 'noise', 'file']), P('path', '', label='Bilddatei', kind='file', anim=False),
    P('blend', 'overlay', label='Mischmodus', choices=['overlay', 'screen', 'multiply', 'soft_light']), P('opacity', 0.4, 0.0, 1.0, 'Deckkraft'),
    P('scale', 1.0, 0.2, 5.0, 'Größe'), P('seed', 4, 0, 9999, 'Zufall'), P('animated', False, label='bewegt')])
def texture(rgb, p, ctx):
    from ..blend import blend_rgb
    h, w = rgb.shape[:2]
    tex = None
    if p['kind'] == 'file' and p['path']:
        from ..media import load_image
        img = load_image(p['path'])[..., :3].astype(np.float32) / 255.0
        s = p['scale']
        tex = cv2.resize(img, (max(2, int(w / s)), max(2, int(h / s))), interpolation=cv2.INTER_AREA)
        tex = np.tile(tex, (int(math.ceil(h / tex.shape[0])), int(math.ceil(w / tex.shape[1])), 1))[:h, :w]
    else:
        seed = int(p['seed']) + (int(ctx.get('frame', 0)) // 3 if p['animated'] else 0)
        sc = _px(ctx, 60) * p['scale']
        if p['kind'] == 'paper':
            n = noise.field(h, w, sc, 0.0, 5, seed=seed, step=4) * 0.25 + noise.field(h, w, sc * 0.08, 1.0, 2, seed=seed + 1, step=2) * 0.15
            tex = np.repeat((0.5 + n)[..., None], 3, axis=2)
        elif p['kind'] == 'noise':
            tex = 0.5 + _grain_field(h, w, ctx, 1.0, seed, p['animated']) * 0.15
        else:
            tex = np.full((h, w), 0.5, np.float32)
            rng = np.random.default_rng(seed)
            if p['kind'] == 'dust':
                for _ in range(int(80 * p['scale'])):
                    cv2.circle(tex, (int(rng.uniform(0, w)), int(rng.uniform(0, h))), int(rng.uniform(1, 4) * ctx.get('px', 1.0)) + 1, float(rng.uniform(0.75, 1.0)), -1, cv2.LINE_AA)
            else:
                for _ in range(int(14 * p['scale'])):
                    x = int(rng.uniform(0, w))
                    cv2.line(tex, (x, 0), (x + int(rng.uniform(-30, 30)), h), float(rng.uniform(0.7, 0.95)), 1, cv2.LINE_AA)
            tex = np.repeat(tex[..., None], 3, axis=2)
    res = blend_rgb(rgb, tex.astype(np.float32), p['blend'])
    return rgb + (res - rgb) * p['opacity']


@register('frame_border', 'Rahmen', 'overlay', kind='spatial', params=[
    P('thickness', 24.0, 0.0, 400.0, 'Stärke', unit='px'), P('color', [1.0, 1.0, 1.0], label='Farbe', unit='color'),
    P('radius', 0.0, 0.0, 600.0, 'Eckenradius', unit='px'), P('inset', 0.0, 0.0, 400.0, 'Abstand', unit='px'), P('glow', 0.0, 0.0, 1.0, 'Leuchten')])
def frame_border(rgba, p, ctx):
    h, w = rgba.shape[:2]
    th, ins, rad = _px(ctx, p['thickness']), _px(ctx, p['inset']), _px(ctx, p['radius'])
    m = np.zeros((h, w), np.float32)
    outer = _rounded_rect_mask(h, w, ins, ins, w - ins, h - ins, rad)
    inner = _rounded_rect_mask(h, w, ins + th, ins + th, w - ins - th, h - ins - th, max(0.0, rad - th))
    m = np.clip(outer - inner, 0, 1)
    if p['glow'] > 0:
        m = np.clip(m + gauss(m, th * 1.5 + 2) * p['glow'] * 1.5, 0, 1)
    col = np.array(list(p['color']) + [1.0], np.float32)
    out = rgba * (1 - m[..., None]) + col * m[..., None]
    cut = 1 - (1 - outer) * (1 if rad > 0 else 0)
    if rad > 0:
        out = out * cut[..., None]
    return out


def _rounded_rect_mask(h, w, x0, y0, x1, y1, r, ss=4):
    m = np.zeros((h * 1, w * 1), np.uint8)
    if x1 <= x0 or y1 <= y0:
        return m.astype(np.float32)
    r = max(0.0, min(r, (x1 - x0) / 2, (y1 - y0) / 2))
    s = 16
    X0, Y0, X1, Y1, R = [int(round(v * s)) for v in (x0, y0, x1, y1, r)]
    big = np.zeros((h, w), np.uint8)
    if R > 0:
        cv2.rectangle(big, ((X0 + R) // s, Y0 // s), ((X1 - R) // s, Y1 // s), 255, -1)
        cv2.rectangle(big, (X0 // s, (Y0 + R) // s), (X1 // s, (Y1 - R) // s), 255, -1)
        for cx, cy in ((X0 + R, Y0 + R), (X1 - R, Y0 + R), (X0 + R, Y1 - R), (X1 - R, Y1 - R)):
            cv2.circle(big, (cx, cy), R, 255, -1, cv2.LINE_AA, shift=4)
    else:
        pts = np.array([[X0, Y0], [X1, Y0], [X1, Y1], [X0, Y1]], np.int32)
        cv2.fillPoly(big, [pts], 255, cv2.LINE_AA, shift=4)
    return big.astype(np.float32) / 255.0


@register('letterbox', 'Kinobalken', 'overlay', params=[P('amount', 0.12, 0.0, 0.45, 'Balkenhöhe'), P('color', [0.0, 0.0, 0.0], label='Farbe', unit='color'),
                                                       P('vertical', False, label='seitlich')])
def letterbox(rgb, p, ctx):
    h, w = rgb.shape[:2]
    out = rgb.copy()
    col = np.array(p['color'], np.float32)
    if p['vertical']:
        b = int(round(w * p['amount']))
        if b > 0:
            out[:, :b] = col
            out[:, w - b:] = col
    else:
        b = int(round(h * p['amount']))
        if b > 0:
            out[:b] = col
            out[h - b:] = col
    return out


def shape_points(kind, n=5, inner=0.45, rot=0.0):
    """Umriss einer Form in Einheitskoordinaten (-1..1)"""
    pts = []
    if kind == 'star':
        for i in range(2 * n):
            r = 1.0 if i % 2 == 0 else inner
            a = math.pi * i / n - math.pi / 2 + math.radians(rot)
            pts.append((r * math.cos(a), r * math.sin(a)))
    elif kind == 'heart':
        for i in range(120):
            t = 2 * math.pi * i / 120
            x = 16 * math.sin(t) ** 3
            y = -(13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t))
            pts.append((x / 17.0, y / 17.0))
    elif kind == 'circle':
        for i in range(96):
            a = 2 * math.pi * i / 96
            pts.append((math.cos(a), math.sin(a)))
    elif kind == 'diamond':
        pts = [(0, -1), (1, 0), (0, 1), (-1, 0)]
    elif kind == 'sparkle':
        for i in range(8):
            r = 1.0 if i % 2 == 0 else 0.18
            a = math.pi * i / 4 - math.pi / 2 + math.radians(rot)
            pts.append((r * math.cos(a), r * math.sin(a)))
    else:                                     # Vieleck
        for i in range(max(3, n)):
            a = 2 * math.pi * i / max(3, n) - math.pi / 2 + math.radians(rot)
            pts.append((math.cos(a), math.sin(a)))
    if kind not in ('star', 'sparkle', 'polygon') and rot:
        ca, sa = math.cos(math.radians(rot)), math.sin(math.radians(rot))
        pts = [(x * ca - y * sa, x * sa + y * ca) for x, y in pts]
    return pts


@register('shape_overlay', 'Form / Sticker', 'overlay', params=[
    P('shape', 'sparkle', label='Form', choices=['star', 'heart', 'circle', 'diamond', 'sparkle', 'polygon']), P('position', [0.8, 0.2], label='Lage'),
    P('size', 0.08, 0.005, 1.0, 'Größe'), P('rotation', 0.0, -720.0, 720.0, 'Drehung', unit='°'), P('color', [1.0, 1.0, 1.0], label='Farbe', unit='color'),
    P('opacity', 1.0, 0.0, 1.0, 'Deckkraft'), P('glow', 0.5, 0.0, 2.0, 'Leuchten'), P('sides', 6, 3, 12, 'Ecken')])
def shape_overlay(rgb, p, ctx):
    h, w = rgb.shape[:2]
    R = p['size'] * min(w, h)
    cx, cy = p['position'][0] * w, p['position'][1] * h
    pts = shape_points(p['shape'], int(p['sides']), 0.45, p['rotation'])
    poly = np.array([[int((cx + x * R) * 16), int((cy + y * R) * 16)] for x, y in pts], np.int32)
    m = np.zeros((h, w), np.float32)
    cv2.fillPoly(m, [poly], 1.0, cv2.LINE_AA, shift=4)
    if p['glow'] > 0:
        m = np.clip(m + gauss(m, R * 0.35 + 1) * p['glow'], 0, 1)
    m = m[..., None] * p['opacity']
    return rgb * (1 - m) + np.array(p['color'], np.float32) * m
