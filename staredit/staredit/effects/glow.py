"""Leucht- und Licht-Effekte (Glow, Bloom, Lichtstrahlen, Lichtlecks, Linsenreflex, Vignette)."""
import math

import numpy as np
import cv2

from .base import register, P, luma
from .blur import gauss, zoom as zoom_blur_img
from .. import noise


def _px(ctx, v):
    return float(v) * float(ctx.get('px', 1.0))


def screen(a, b):
    return 1 - (1 - a) * (1 - np.clip(b, 0, 1))


def _bright(rgb, threshold, knee=0.1):
    L = luma(rgb)[..., None]
    w = np.clip((L - threshold) / max(knee, 1e-3), 0, 1)
    return rgb * w


@register('glow', 'Glühen', 'glow', params=[
    P('threshold', 0.6, 0.0, 1.0, 'Schwelle'), P('radius', 24.0, 1.0, 300.0, 'Radius', unit='px'), P('intensity', 0.6, 0.0, 3.0, 'Stärke'),
    P('color', [1.0, 1.0, 1.0], label='Farbe', unit='color'), P('mode', 'screen', label='Mischung', choices=['screen', 'add'])])
def glow(rgb, p, ctx):
    src = _bright(rgb, p['threshold'], 0.2) * np.array(p['color'], np.float32)
    g = gauss(src, _px(ctx, p['radius'])) * p['intensity']
    return screen(rgb, g) if p['mode'] == 'screen' else rgb + g


@register('bloom', 'Bloom', 'glow', params=[
    P('threshold', 0.7, 0.0, 1.0, 'Schwelle'), P('radius', 40.0, 2.0, 400.0, 'Radius', unit='px'), P('intensity', 0.5, 0.0, 3.0, 'Stärke'),
    P('warmth', 0.1, -1.0, 1.0, 'Wärme')])
def bloom(rgb, p, ctx):
    src = _bright(rgb, p['threshold'], 0.15)
    r = _px(ctx, p['radius'])
    acc = gauss(src, r * 0.15) * 0.25 + gauss(src, r * 0.4) * 0.35 + gauss(src, r) * 0.4
    w = p['warmth']
    acc = acc * np.array([1 + 0.15 * w, 1.0, 1 - 0.2 * w], np.float32)
    return screen(rgb, acc * p['intensity'])


@register('highlight_glow', 'Lichter-Schimmer', 'glow', params=[
    P('amount', 0.35, 0.0, 2.0, 'Stärke'), P('radius', 12.0, 1.0, 120.0, 'Radius', unit='px'), P('soft', 0.5, 0.0, 1.0, 'Weichzeichnen')])
def highlight_glow(rgb, p, ctx):
    L = luma(rgb)[..., None]
    hi = rgb * np.clip((L - 0.45) / 0.4, 0, 1)
    g = gauss(hi, _px(ctx, p['radius']))
    soft = gauss(rgb, _px(ctx, p['radius']) * 0.3)
    base = rgb * (1 - 0.35 * p['soft']) + soft * 0.35 * p['soft']
    return screen(base, g * p['amount'])


@register('light_rays', 'Lichtstrahlen', 'glow', params=[
    P('center', [0.5, 0.25], label='Lichtquelle'), P('length', 0.35, 0.0, 1.0, 'Länge'), P('threshold', 0.65, 0.0, 1.0, 'Schwelle'),
    P('intensity', 0.8, 0.0, 3.0, 'Stärke'), P('color', [1.0, 0.95, 0.85], label='Farbe', unit='color')])
def light_rays(rgb, p, ctx):
    h, w = rgb.shape[:2]
    f = 0.5
    small = cv2.resize(_bright(rgb, p['threshold'], 0.2), (max(2, int(w * f)), max(2, int(h * f))), interpolation=cv2.INTER_AREA)
    rays = zoom_blur_img(small, p['length'], p['center'][0] * small.shape[1], p['center'][1] * small.shape[0], max_samples=40)
    rays = cv2.resize(rays, (w, h), interpolation=cv2.INTER_LINEAR) * np.array(p['color'], np.float32)
    return screen(rgb, rays * p['intensity'])


@register('light_leak', 'Lichtleck', 'glow', params=[
    P('color', [1.0, 0.45, 0.15], label='Farbe 1', unit='color'), P('color2', [1.0, 0.15, 0.4], label='Farbe 2', unit='color'),
    P('position', [0.85, 0.2], label='Lage'), P('size', 0.6, 0.05, 2.0, 'Größe'), P('intensity', 0.6, 0.0, 2.0, 'Stärke'),
    P('drift', 0.15, 0.0, 2.0, 'Bewegung'), P('seed', 3, 0, 999, 'Zufall')])
def light_leak(rgb, p, ctx):
    h, w = rgb.shape[:2]
    t = ctx.get('t', 0.0)
    s = int(p['seed'])
    px = p['position'][0] + 0.15 * p['drift'] * float(noise.perlin3(t * 0.4, s, 0.5, s))
    py = p['position'][1] + 0.15 * p['drift'] * float(noise.perlin3(s, t * 0.4, 1.5, s))
    gw, gh = max(16, w // 8), max(16, h // 8)
    y, x = np.mgrid[0:gh, 0:gw].astype(np.float32)
    x, y = x / gw, y / gh * (h / w)
    d = np.sqrt((x - px) ** 2 + (y - py * (h / w)) ** 2) / max(p['size'], 1e-3)
    n = noise.perlin3(x * 3, y * 3, t * 0.3 * p['drift'] + s, s) * 0.35
    m1 = np.clip(1 - d + n, 0, 1) ** 2
    m2 = np.clip(1 - d * 1.6 + n, 0, 1) ** 2
    leak = m1[..., None] * np.array(p['color'], np.float32) + m2[..., None] * np.array(p['color2'], np.float32) * 0.8
    leak = cv2.resize(leak.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    return screen(rgb, leak * p['intensity'])


@register('lens_flare', 'Linsenreflex', 'glow', params=[
    P('position', [0.75, 0.25], label='Lichtquelle'), P('intensity', 0.8, 0.0, 3.0, 'Stärke'), P('size', 0.08, 0.01, 0.5, 'Größe'),
    P('color', [1.0, 0.85, 0.6], label='Farbe', unit='color'), P('ghosts', 4, 0, 8, 'Reflexe'), P('streak', 0.6, 0.0, 2.0, 'Streifen')])
def lens_flare(rgb, p, ctx):
    h, w = rgb.shape[:2]
    f = 0.5
    sw, sh = max(4, int(w * f)), max(4, int(h * f))
    layer = np.zeros((sh, sw, 3), np.float32)
    cx, cy = p['position'][0] * sw, p['position'][1] * sh
    col = np.array(p['color'], np.float32)
    R = p['size'] * max(sw, sh)
    y, x = np.mgrid[0:sh, 0:sw].astype(np.float32)
    d = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    layer += np.exp(-(d / max(R, 1)) ** 2)[..., None] * col * 1.4
    layer += np.exp(-(d / max(R * 0.25, 1)) ** 2)[..., None] * 1.0
    if p['streak'] > 0:
        st = np.exp(-((y - cy) / max(R * 0.08, 1)) ** 2) * np.exp(-np.abs(x - cx) / max(sw * 0.35, 1))
        layer += (st * p['streak'])[..., None] * np.array([0.6, 0.75, 1.0], np.float32)
    mx, my = sw / 2, sh / 2
    for k in range(int(p['ghosts'])):
        q = -0.4 - 0.45 * k
        gx, gy = mx + (cx - mx) * q, my + (cy - my) * q
        gr = R * (0.5 + 0.35 * ((k * 37) % 5) / 5)
        dg = np.sqrt((x - gx) ** 2 + (y - gy) ** 2)
        ring = np.clip(1 - np.abs(dg - gr * 0.8) / max(gr * 0.25, 1), 0, 1) * 0.25 + np.clip(1 - dg / max(gr, 1), 0, 1) * 0.15
        hue = np.array([[0.5, 0.8, 1.0], [1.0, 0.6, 0.3], [0.6, 1.0, 0.6], [1.0, 0.4, 0.8]][k % 4], np.float32)
        layer += ring[..., None] * hue
    layer = cv2.resize(layer, (w, h), interpolation=cv2.INTER_LINEAR)
    return screen(rgb, layer * p['intensity'])


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


@register('stage_light', 'Bühnenlicht', 'glow', params=[
    P('position', [0.7, 0.35], label='Lichtquelle'), P('intensity', 1.0, 0.0, 3.0, 'Stärke'), P('size', 0.08, 0.01, 0.6, 'Größe des Scheins'),
    P('core', 0.25, 0.0, 1.0, 'Kern'), P('rays', 0.0, 0.0, 2.0, 'Lichtstrahlen'), P('ray_count', 9, 1, 40, 'Anzahl Strahlen'),
    P('ray_dir', -90.0, -360.0, 360.0, 'Strahlrichtung', unit='°'), P('ray_spread', 1.0, 0.02, 1.0, 'Fächer (1 = rundum)'),
    P('ray_length', 0.6, 0.05, 2.0, 'Strahllänge'), P('ray_turn', 0.0, -3600.0, 3600.0, 'Strahlen drehen', unit='°'),
    P('star', 0.0, 0.0, 2.0, 'Stern-Zacken'), P('star_points', 4, 2, 8, 'Zacken'), P('ghosts', 0.0, 0.0, 1.0, 'Linsen-Reflexe'),
    P('haze', 0.0, 0.0, 2.0, 'Dunst aufhellen'), P('color', [0.92, 0.97, 1.0], label='Farbe', unit='color'), P('seed', 5, 0, 999, 'Zufall')],
    desc='Scheinwerfer wie auf der Bühne: greller Kern, Schein, Lichtstrahlen durch den Dunst, Stern-Zacken, Linsen-Reflexe')
def stage_light(rgb, p, ctx):
    """Bühnen-Scheinwerfer (auf halber Größe gerechnet, Bildschirm-Mischung). size = Radius des Scheins in Bildbreiten,
    ray_length in Bildbreiten. Strahlen: ray_count Lichtkegel im Fächer um ray_dir (0° = rechts, -90° = oben),
    Breite und Helligkeit je Strahl aus seed; haze hellt vorhandenen Dunst/Rauch nahe der Lichtquelle auf."""
    h, w = rgb.shape[:2]
    it = float(p['intensity'])
    if it <= 0:
        return rgb
    sw, sh = max(8, w // 2), max(8, h // 2)
    cx, cy = p['position'][0] * sw, p['position'][1] * sh
    R = max(1.0, p['size'] * sw)
    y, x = np.mgrid[0:sh, 0:sw].astype(np.float32)
    dx, dy = x - cx, y - cy
    d = np.sqrt(dx * dx + dy * dy) + 1e-3
    lay = 0.85 * np.exp(-(d / R) ** 2) + 0.3 * np.exp(-(d / (2.6 * R)) ** 2) + 0.08 * np.exp(-d / (6.0 * R))
    if p['core'] > 0:
        lay += 1.6 * p['core'] * np.exp(-(d / max(1.0, 0.22 * R)) ** 2)
    th = np.arctan2(dy, dx)
    rng = np.random.default_rng(int(p['seed']))
    if p['rays'] > 0:
        n = int(p['ray_count'])
        spread = float(p['ray_spread']) * np.pi
        base = math.radians(p['ray_dir'] + p['ray_turn'])
        ang = base + (np.linspace(-1, 1, n) * spread * (1 - 1.0 / n) if n > 1 else np.zeros(1)) + rng.uniform(-0.5, 0.5, n) * spread / max(n, 1)
        wid = rng.uniform(0.035, 0.11, n) * (0.4 + 0.6 * min(1.0, spread / np.pi) ** 0.5)
        stg = rng.uniform(0.45, 1.0, n)
        beam = np.zeros_like(d)
        for a, ww, ss in zip(ang, wid, stg):
            beam += ss * np.exp(-(_wrap(th - a) / ww) ** 2)
        L = max(1.0, p['ray_length'] * sw)
        radial = np.exp(-d / L) * (1 - np.exp(-(d / (0.6 * R)) ** 2))
        lay += p['rays'] * 0.55 * cv2.GaussianBlur((beam * radial).astype(np.float32), (0, 0), 2.0)
    if p['star'] > 0:
        k = int(p['star_points'])
        st = np.zeros_like(d)
        for j in range(k):
            a = j * 2 * np.pi / k                              # 4 Zacken = Kreuz (rechts, unten, links, oben)
            perp = np.abs(d * np.sin(th - a))
            along = np.cos(th - a) > 0
            st += along * np.exp(-(perp / 1.1) ** 2) * np.exp(-d / (2.2 * R))
        lay += p['star'] * 1.2 * st
    if p['ghosts'] > 0:
        mx, my = sw / 2.0, sh / 2.0
        for q, rr, a in ((-0.45, 0.35, 0.22), (-0.8, 0.22, 0.3), (-1.15, 0.5, 0.12), (0.35, 0.15, 0.18)):
            gx, gy = mx + (cx - mx) * q, my + (cy - my) * q
            gr = max(2.0, R * rr * 1.6)
            dg = np.sqrt((x - gx) ** 2 + (y - gy) ** 2)
            ring = np.clip(1 - np.abs(dg - gr * 0.85) / max(gr * 0.18, 1), 0, 1)
            lay += p['ghosts'] * a * (np.clip(1 - dg / gr, 0, 1) ** 0.5 * 0.6 + ring * 0.8)
    lay = cv2.resize(lay.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    out = screen(rgb, lay[..., None] * np.array(p['color'], np.float32) * it)
    if p['haze'] > 0:
        near = cv2.resize(np.exp(-(d / (3.5 * R)) ** 2).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
        out = np.clip(out + rgb * near * p['haze'] * it, 0, 1)
    return out


@register('vignette', 'Vignette', 'glow', params=[
    P('amount', 0.4, -1.0, 1.0, 'Stärke'), P('radius', 0.75, 0.1, 1.5, 'Radius'), P('softness', 0.5, 0.01, 1.0, 'Weichheit'),
    P('roundness', 0.5, 0.0, 1.0, 'Rundheit'), P('color', [0.0, 0.0, 0.0], label='Farbe', unit='color')])
def vignette(rgb, p, ctx):
    h, w = rgb.shape[:2]
    gw, gh = max(16, w // 4), max(16, h // 4)
    y, x = np.mgrid[0:gh, 0:gw].astype(np.float32)
    px_, py_ = (x / (gw - 1) - 0.5) * w, (y / (gh - 1) - 0.5) * h
    r = p['roundness']
    m_ = min(w, h) / 2
    Rx, Ry = (w / 2) * (1 - r) + m_ * r, (h / 2) * (1 - r) + m_ * r
    d = np.sqrt((px_ / Rx) ** 2 + (py_ / Ry) ** 2)                      # 1 = Rand der Ellipse
    inner = p['radius'] * (1 - p['softness'])
    m = np.clip((d - inner) / max(p['radius'] * p['softness'] + 0.35 * p['softness'], 1e-3), 0, 1)
    m = (m * m * (3 - 2 * m)).astype(np.float32)
    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_CUBIC)[..., None]
    a = p['amount']
    if a >= 0:
        return rgb + (np.array(p['color'], np.float32) - rgb) * m * a
    return rgb + (1 - rgb) * m * (-a) * 0.7
