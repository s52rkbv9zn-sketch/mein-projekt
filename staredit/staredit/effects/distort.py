"""Verzerrungs-Effekte (Welle, Kräuseln, Strudel, Wölbung, Verschiebung, Glitch, RGB-Versatz, Farbsaum, Strecken)
und das Turbulenz-Labor. Arbeiten über Abbildungs-Felder (cv2.remap) auf vormultipliziertem RGBA."""
import math

import numpy as np
import cv2

from .base import register, P, luma
from .. import noise


def _px(ctx, v):
    return float(v) * float(ctx.get('px', 1.0))


def _grid(h, w):
    return np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))


def remap(rgba, mx, my, ctx):
    border = cv2.BORDER_REFLECT if ctx.get('opaque', True) else cv2.BORDER_CONSTANT
    return cv2.remap(rgba, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR, borderMode=border)


@register('wave', 'Welle', 'distortion', kind='spatial', params=[
    P('amplitude', 20.0, 0.0, 400.0, 'Ausschlag', unit='px'), P('wavelength', 200.0, 4.0, 4000.0, 'Wellenlänge', unit='px'),
    P('angle', 0.0, -180.0, 180.0, 'Richtung', unit='°'), P('speed', 1.0, -20.0, 20.0, 'Tempo (Wellen/s)'), P('phase', 0.0, 0.0, 360.0, 'Phase', unit='°')])
def wave(rgba, p, ctx):
    h, w = rgba.shape[:2]
    gx, gy = _grid(h, w)
    a = math.radians(p['angle'])
    along = gx * math.cos(a) + gy * math.sin(a)
    ph = math.radians(p['phase']) + 2 * math.pi * p['speed'] * ctx.get('t', 0.0)
    d = _px(ctx, p['amplitude']) * np.sin(2 * math.pi * along / max(_px(ctx, p['wavelength']), 1) + ph)
    return remap(rgba, gx - d * math.sin(a), gy + d * math.cos(a), ctx)


@register('ripple', 'Kräuseln', 'distortion', kind='spatial', params=[
    P('center', [0.5, 0.5], label='Mitte'), P('amplitude', 12.0, 0.0, 200.0, 'Ausschlag', unit='px'), P('wavelength', 60.0, 4.0, 1000.0, 'Wellenlänge', unit='px'),
    P('speed', 2.0, -20.0, 20.0, 'Tempo'), P('decay', 0.5, 0.0, 1.0, 'Abklingen nach außen')])
def ripple(rgba, p, ctx):
    h, w = rgba.shape[:2]
    gx, gy = _grid(h, w)
    cx, cy = p['center'][0] * w, p['center'][1] * h
    dx, dy = gx - cx, gy - cy
    r = np.sqrt(dx * dx + dy * dy) + 1e-3
    lam = max(_px(ctx, p['wavelength']), 1)
    fall = np.exp(-p['decay'] * r / (0.5 * max(w, h)))
    d = _px(ctx, p['amplitude']) * np.sin(2 * math.pi * (r / lam - p['speed'] * ctx.get('t', 0.0))) * fall
    return remap(rgba, gx + dx / r * d, gy + dy / r * d, ctx)


@register('twirl', 'Strudel', 'distortion', kind='spatial', params=[
    P('center', [0.5, 0.5], label='Mitte'), P('radius', 0.5, 0.01, 2.0, 'Radius'), P('angle', 90.0, -1080.0, 1080.0, 'Drehung', unit='°')])
def twirl(rgba, p, ctx):
    h, w = rgba.shape[:2]
    gx, gy = _grid(h, w)
    cx, cy = p['center'][0] * w, p['center'][1] * h
    R = p['radius'] * min(w, h)
    dx, dy = gx - cx, gy - cy
    r = np.sqrt(dx * dx + dy * dy)
    f = np.clip(1 - r / max(R, 1), 0, 1) ** 2
    a = np.radians(p['angle']) * f
    ca, sa = np.cos(a), np.sin(a)
    return remap(rgba, cx + dx * ca - dy * sa, cy + dx * sa + dy * ca, ctx)


def _bulge(rgba, p, ctx, sign=1.0):
    h, w = rgba.shape[:2]
    gx, gy = _grid(h, w)
    cx, cy = p['center'][0] * w, p['center'][1] * h
    R = p['radius'] * min(w, h)
    dx, dy = gx - cx, gy - cy
    r = np.sqrt(dx * dx + dy * dy) / max(R, 1)
    amt = sign * p['amount']
    e = 1.0 + (amt if amt >= 0 else amt * 0.5)          # Quellradius = r^e (e > 1 vergrößert die Mitte)
    scale = np.where(r < 1, np.power(np.clip(r, 1e-4, 1), e - 1.0), 1.0)
    return remap(rgba, cx + dx * scale, cy + dy * scale, ctx)


@register('bulge', 'Wölbung', 'distortion', kind='spatial', params=[
    P('center', [0.5, 0.5], label='Mitte'), P('radius', 0.45, 0.01, 2.0, 'Radius'), P('amount', 0.5, -1.0, 1.0, 'Stärke')])
def bulge(rgba, p, ctx):
    return _bulge(rgba, p, ctx, 1.0)


@register('pinch', 'Zusammenziehen', 'distortion', kind='spatial', params=[
    P('center', [0.5, 0.5], label='Mitte'), P('radius', 0.45, 0.01, 2.0, 'Radius'), P('amount', 0.5, -1.0, 1.0, 'Stärke')])
def pinch(rgba, p, ctx):
    return _bulge(rgba, p, ctx, -1.0)


@register('fisheye', 'Fischauge / Kissen', 'distortion', kind='spatial', params=[P('amount', 0.3, -1.0, 1.0, 'Stärke'), P('zoom', 1.0, 0.5, 2.0, 'Zoom')])
def fisheye(rgba, p, ctx):
    h, w = rgba.shape[:2]
    gx, gy = _grid(h, w)
    cx, cy = w / 2, h / 2
    nx, ny = (gx - cx) / (max(w, h) / 2), (gy - cy) / (max(w, h) / 2)
    r2 = nx * nx + ny * ny
    f = (1 + p['amount'] * r2 * 0.5) / p['zoom']
    return remap(rgba, cx + nx * f * max(w, h) / 2, cy + ny * f * max(w, h) / 2, ctx)


@register('warp', 'Verbiegen', 'distortion', kind='spatial', params=[
    P('amount', 30.0, 0.0, 400.0, 'Stärke', unit='px'), P('scale', 300.0, 20.0, 3000.0, 'Größe der Wellen', unit='px'),
    P('speed', 0.5, 0.0, 10.0, 'Tempo'), P('seed', 7, 0, 999, 'Zufall')], desc='weiches, organisches Verbiegen (Rausch-Feld)')
def warp(rgba, p, ctx):
    h, w = rgba.shape[:2]
    gx, gy = _grid(h, w)
    s = _px(ctx, p['scale'])
    z = ctx.get('t', 0.0) * p['speed']
    st = max(4, int(8 * ctx.get('px', 1.0)))
    nx = noise.field(h, w, s, z, 2, seed=int(p['seed']), step=st)
    ny = noise.field(h, w, s, z + 17.3, 2, seed=int(p['seed']) + 1, step=st)
    a = _px(ctx, p['amount'])
    return remap(rgba, gx + nx * a, gy + ny * a, ctx)


@register('displacement', 'Verschiebung (Map)', 'distortion', kind='spatial', params=[
    P('source', 'noise', label='Quelle', choices=['noise', 'luma']), P('strength_x', 25.0, -400.0, 400.0, 'Stärke X', unit='px'),
    P('strength_y', 25.0, -400.0, 400.0, 'Stärke Y', unit='px'), P('scale', 200.0, 10.0, 3000.0, 'Größe', unit='px'),
    P('evolution', 0.4, 0.0, 10.0, 'Entwicklung/s'), P('seed', 11, 0, 999, 'Zufall')])
def displacement(rgba, p, ctx):
    h, w = rgba.shape[:2]
    gx, gy = _grid(h, w)
    if p['source'] == 'luma':
        a = np.clip(rgba[..., 3], 1e-4, 1)
        L = luma(rgba[..., :3] / a[..., None])
        L = cv2.GaussianBlur(L, (0, 0), max(1.0, _px(ctx, p['scale']) * 0.05))
        mx = my = (L - 0.5) * 2
    else:
        st = max(4, int(8 * ctx.get('px', 1.0)))
        z = ctx.get('t', 0.0) * p['evolution']
        mx = noise.field(h, w, _px(ctx, p['scale']), z, 3, seed=int(p['seed']), step=st)
        my = noise.field(h, w, _px(ctx, p['scale']), z + 31.7, 3, seed=int(p['seed']) + 5, step=st)
    return remap(rgba, gx + mx * _px(ctx, p['strength_x']), gy + my * _px(ctx, p['strength_y']), ctx)


@register('glitch', 'Glitch', 'distortion', kind='spatial', params=[
    P('intensity', 0.5, 0.0, 1.0, 'Stärke'), P('slices', 12, 1, 80, 'Streifen'), P('shift', 60.0, 0.0, 600.0, 'Versatz', unit='px'),
    P('rgb_shift', 14.0, 0.0, 200.0, 'RGB-Versatz', unit='px'), P('blocks', 0.3, 0.0, 1.0, 'Blockstörungen'), P('rate', 12.0, 1.0, 60.0, 'Wechsel pro Sekunde'),
    P('seed', 1, 0, 999, 'Zufall')])
def glitch(rgba, p, ctx):
    it = p['intensity']
    if it <= 0:
        return rgba
    h, w = rgba.shape[:2]
    k = int(ctx.get('t', 0.0) * p['rate'])
    s = int(p['seed'])
    out = rgba.copy()
    n = int(p['slices'])
    sh = _px(ctx, p['shift'])
    for i in range(n):
        r = noise.hash01(s, k, i, 1)
        if r > 0.35 + 0.6 * (1 - it):
            continue
        y0 = int(noise.hash01(s, k, i, 2) * h)
        hh = max(1, int((0.01 + 0.08 * noise.hash01(s, k, i, 3)) * h))
        dx = int((noise.hash01(s, k, i, 4) - 0.5) * 2 * sh * it)
        out[y0:y0 + hh] = np.roll(rgba[y0:y0 + hh], dx, axis=1)
    rs = _px(ctx, p['rgb_shift']) * it * (0.5 + noise.hash01(s, k, 99))
    if rs >= 0.5:
        M1 = np.float32([[1, 0, rs], [0, 1, 0]])
        M2 = np.float32([[1, 0, -rs], [0, 1, 0]])
        out[..., 0] = cv2.warpAffine(out[..., 0], M1, (w, h), borderMode=cv2.BORDER_REFLECT)
        out[..., 2] = cv2.warpAffine(out[..., 2], M2, (w, h), borderMode=cv2.BORDER_REFLECT)
    nb = int(p['blocks'] * it * 10)
    for j in range(nb):
        bw = int((0.05 + 0.2 * noise.hash01(s, k, j, 5)) * w)
        bh = int((0.01 + 0.05 * noise.hash01(s, k, j, 6)) * h)
        x0 = int(noise.hash01(s, k, j, 7) * max(1, w - bw))
        y0 = int(noise.hash01(s, k, j, 8) * max(1, h - bh))
        sx = int(noise.hash01(s, k, j, 9) * max(1, w - bw))
        sy = int(noise.hash01(s, k, j, 10) * max(1, h - bh))
        out[y0:y0 + bh, x0:x0 + bw] = rgba[sy:sy + bh, sx:sx + bw]
    return out


def _smear_rows(img, lengths, mode, starts=None):
    """jede Zeile nach rechts verschmieren: Nachleuchten mit Zerfall exp(-1/L) (L je Zeile in Pixeln).
    starts (je Zeile, Spalte): erst ab dieser Spalte schmieren, davor bleibt das Bild unverändert."""
    a = np.exp(-1.0 / np.maximum(lengths, 1e-3)).astype(np.float32)[:, None]
    a = np.where(lengths[:, None] < 0.5, 0.0, a).astype(np.float32)
    out = np.empty_like(img)
    acc = img[:, 0].copy()
    out[:, 0] = acc
    on = None
    for x in range(1, img.shape[1]):
        v = img[:, x]
        if starts is not None:
            on = (starts <= x)[:, None]
            ax = np.where(on, a, 0.0).astype(np.float32)          # vor der Startlinie: kein Nachleuchten
        else:
            ax = a
        acc = np.maximum(v, acc * ax) if mode == 'max' else v * (1 - ax) + acc * ax
        out[:, x] = acc
    return out


@register('pixel_smear', 'Pixel-Schmieren', 'distortion', kind='spatial', params=[
    P('amount', 0.0, 0.0, 1.0, 'Stärke'), P('length', 260.0, 0.0, 2000.0, 'Länge', unit='px'), P('angle', 0.0, -180.0, 180.0, 'Richtung', unit='°'),
    P('band', 14.0, 1.0, 200.0, 'Streifenbreite', unit='px'), P('variation', 0.8, 0.0, 1.0, 'Unterschied je Streifen'),
    P('mode', 'max', label='Art', choices=['max', 'mean']), P('rate', 15.0, 0.0, 60.0, 'Wechsel pro Sekunde'), P('seed', 3, 0, 999, 'Zufall'),
    P('start', 0.0, 0.0, 1.0, 'Startlinie (0 = ganzes Bild, 0,5 = ab der Mitte in Richtung)'),
    P('start_jitter', 0.0, 0.0, 0.5, 'Startlinie je Streifen versetzt')],
    desc='Pixel in eine Richtung ziehen (Streifen mit Treppenkanten, helle Teile bleiben als Spur stehen) – Glitch-Wischer; '
         'mit Startlinie: davor sauber, dahinter gestreckte Pixel (Pixel-Stretch-Auf-/Abbau)')
def pixel_smear(rgba, p, ctx):
    """Streifen quer zur Richtung (Breite band, zufällig), jeder Streifen mit eigener Schmierlänge; 'max' lässt helle
    Teile als Spur stehen (Pixel-Stretch), 'mean' ist ein weicher Schmier (Bewegungsspur)."""
    amt = float(p['amount'])
    L = _px(ctx, p['length']) * amt
    if L < 0.5:
        return rgba
    h, w = rgba.shape[:2]
    ang = float(p['angle']) % 360.0
    k = int(round(ang / 90.0)) % 4
    rot = abs(ang - 90.0 * round(ang / 90.0)) > 0.5
    img = rgba
    if rot:
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang, 1.0)
        img = cv2.warpAffine(rgba, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        k = 0
    img = np.rot90(img, k) if k else img                     # Richtung -> nach rechts (Bild gedreht)
    if k:
        img = np.ascontiguousarray(img)
    H = img.shape[0]
    s = int(p['seed'])
    fr = int(ctx.get('t', 0.0) * p['rate']) if p['rate'] > 0 else 0
    band = max(1.0, _px(ctx, p['band']))
    lengths = np.zeros(H, np.float32)
    st0, jit = float(p.get('start', 0.0)), float(p.get('start_jitter', 0.0))
    starts = np.zeros(H, np.float32) if (st0 > 0 or jit > 0) else None
    Wd = img.shape[1]
    y0, i = 0, 0
    while y0 < H:
        bh = max(1, int(round(band * (0.4 + 1.2 * noise.hash01(s, fr, i, 1)))))
        v = 1.0 - p['variation'] * noise.hash01(s, fr, i, 2)
        lengths[y0:y0 + bh] = L * v
        if starts is not None:
            starts[y0:y0 + bh] = (st0 + jit * (noise.hash01(s, fr, i, 3) - 0.5) * 2) * Wd
        y0 += bh
        i += 1
    out = _smear_rows(img.astype(np.float32), lengths, p['mode'], starts)
    if k:
        out = np.ascontiguousarray(np.rot90(out, -k))
    if rot:
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -ang, 1.0)
        out = cv2.warpAffine(out, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out


@register('rgb_split', 'RGB-Versatz', 'distortion', kind='spatial', params=[
    P('distance', 10.0, 0.0, 300.0, 'Abstand', unit='px'), P('angle', 0.0, -180.0, 180.0, 'Richtung', unit='°')])
def rgb_split(rgba, p, ctx):
    d = _px(ctx, p['distance'])
    if d < 0.2:
        return rgba
    h, w = rgba.shape[:2]
    a = math.radians(p['angle'])
    dx, dy = d * math.cos(a), d * math.sin(a)
    out = rgba.copy()
    out[..., 0] = cv2.warpAffine(rgba[..., 0], np.float32([[1, 0, dx], [0, 1, dy]]), (w, h), borderMode=cv2.BORDER_REFLECT)
    out[..., 2] = cv2.warpAffine(rgba[..., 2], np.float32([[1, 0, -dx], [0, 1, -dy]]), (w, h), borderMode=cv2.BORDER_REFLECT)
    return out


@register('chromatic_aberration', 'Farbsaum', 'distortion', kind='spatial', params=[
    P('amount', 0.006, 0.0, 0.08, 'Stärke'), P('center', [0.5, 0.5], label='Mitte')])
def chromatic_aberration(rgba, p, ctx):
    a = p['amount']
    if a <= 0:
        return rgba
    h, w = rgba.shape[:2]
    cx, cy = p['center'][0] * w, p['center'][1] * h
    out = rgba.copy()
    for ch, s in ((0, 1 + a), (2, 1 - a)):
        M = np.float32([[s, 0, cx * (1 - s)], [0, s, cy * (1 - s)]])
        out[..., ch] = cv2.warpAffine(rgba[..., ch], M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return out


@register('stretch', 'Strecken', 'distortion', kind='spatial', params=[
    P('x', 1.0, 0.2, 5.0, 'Breite'), P('y', 1.0, 0.2, 5.0, 'Höhe'), P('center', [0.5, 0.5], label='Mitte')])
def stretch(rgba, p, ctx):
    h, w = rgba.shape[:2]
    cx, cy = p['center'][0] * w, p['center'][1] * h
    M = np.float32([[p['x'], 0, cx * (1 - p['x'])], [0, p['y'], cy * (1 - p['y'])]])
    border = cv2.BORDER_REFLECT if ctx.get('opaque', True) else cv2.BORDER_CONSTANT
    return cv2.warpAffine(rgba, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=border)


# ------------------------------------------------------------------------------------------ Turbulenz-Labor
@register('turbulence', 'Turbulenz', 'turbulence', kind='spatial', params=[
    P('noise', 'perlin', label='Rauschart', choices=['perlin', 'simplex', 'value']),
    P('fractal', 'fbm', label='Fraktal', choices=['fbm', 'ridged', 'billow', 'turbulence']),
    P('strength', 40.0, 0.0, 600.0, 'Stärke', unit='px'), P('scale', 260.0, 8.0, 4000.0, 'Größe', unit='px'),
    P('frequency', 1.0, 0.1, 8.0, 'Frequenz'), P('complexity', 4, 1, 8, 'Komplexität (Oktaven)'),
    P('lacunarity', 2.0, 1.2, 4.0, 'Frequenzsprung'), P('gain', 0.5, 0.1, 0.9, 'Detailstärke'),
    P('direction', 0.0, -180.0, 180.0, 'Richtung', unit='°'), P('directional', 0.0, 0.0, 1.0, 'nur in Richtung'),
    P('evolution', 0.5, 0.0, 10.0, 'Entwicklung/s'), P('drift', 0.0, -2000.0, 2000.0, 'Wandern', unit='px/s'),
    P('twist', 0.0, -1.0, 1.0, 'Verwirbeln'), P('wave_amp', 0.0, 0.0, 300.0, 'Welle Stärke', unit='px'),
    P('wave_freq', 2.0, 0.1, 30.0, 'Welle Frequenz'), P('seed', 0, 0, 9999, 'Zufall')],
    desc='prozedurale Verschiebung aus fraktalem Rauschen; alle Werte animierbar')
def turbulence(rgba, p, ctx):
    h, w = rgba.shape[:2]
    gx, gy = _grid(h, w)
    t = ctx.get('t', 0.0)
    px = ctx.get('px', 1.0)
    a = math.radians(p['direction'])
    drift = p['drift'] * t * px
    st = max(4, int(8 * px))
    scale = _px(ctx, p['scale']) / max(p['frequency'], 1e-3)
    off = (drift * math.cos(a), drift * math.sin(a))
    z = t * p['evolution']
    kw = dict(octaves=p['complexity'], kind=p['noise'], mode=p['fractal'], lacunarity=p['lacunarity'], gain=p['gain'], step=st, offset=off)
    n1 = noise.field(h, w, scale, z, seed=int(p['seed']), **kw)
    n2 = noise.field(h, w, scale, z + 19.1, seed=int(p['seed']) + 7, **kw)
    S = _px(ctx, p['strength'])
    dx, dy = n1 * S, n2 * S
    if p['directional'] > 0:
        along = n1 * S
        dx = dx * (1 - p['directional']) + along * math.cos(a) * p['directional']
        dy = dy * (1 - p['directional']) + along * math.sin(a) * p['directional']
    if p['twist'] != 0:
        cx, cy = w / 2, h / 2
        rx, ry = gx - cx, gy - cy
        ang = n1 * p['twist'] * 0.6
        dx = dx + (rx * np.cos(ang) - ry * np.sin(ang) - rx)
        dy = dy + (rx * np.sin(ang) + ry * np.cos(ang) - ry)
    if p['wave_amp'] > 0:
        wa = _px(ctx, p['wave_amp'])
        along = gx * math.cos(a) + gy * math.sin(a)
        wv = wa * np.sin(2 * math.pi * along / max(w, h) * p['wave_freq'] + t * 2 * math.pi * 0.5 * p['evolution'])
        dx = dx - wv * math.sin(a)
        dy = dy + wv * math.cos(a)
    return remap(rgba, gx + dx, gy + dy, ctx)
