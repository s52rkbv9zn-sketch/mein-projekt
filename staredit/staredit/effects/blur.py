"""Unschärfe-Effekte. Arbeiten auf vormultipliziertem RGBA (Alpha wird mit verwischt)."""
import math

import numpy as np
import cv2

from .base import register, P


def _px(ctx, v):
    return float(v) * float(ctx.get('px', 1.0))


def gauss(img, sx, sy=None):
    """Gauß-Unschärfe; große Radien werden verkleinert gerechnet (gleiches Ergebnis, viel schneller)"""
    sy = sx if sy is None else sy
    if sx < 0.05 and sy < 0.05:
        return img
    big = min(sx, sy)
    if big > 6.0:
        h, w = img.shape[:2]
        f = 3.0 / big
        sw, sh = max(4, int(round(w * f))), max(4, int(round(h * f)))
        fx, fy = sw / w, sh / h
        small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), sigmaX=max(sx * fx, 0.01), sigmaY=max(sy * fy, 0.01), borderType=cv2.BORDER_REFLECT)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(img, (0, 0), sigmaX=max(sx, 0.01), sigmaY=max(sy, 0.01), borderType=cv2.BORDER_REFLECT)


@register('gaussian_blur', 'Gaußsche Unschärfe', 'blur', kind='spatial', params=[
    P('radius', 8.0, 0.0, 200.0, 'Radius', unit='px'), P('horizontal', 1.0, 0.0, 3.0, 'Anteil waagerecht'), P('vertical', 1.0, 0.0, 3.0, 'Anteil senkrecht')])
def gaussian_blur(rgba, p, ctx):
    r = _px(ctx, p['radius'])
    return gauss(rgba, r * p['horizontal'], r * p['vertical'])


@register('box_blur', 'Kasten-Unschärfe', 'blur', kind='spatial', params=[P('radius', 8.0, 0.0, 200.0, 'Radius', unit='px'), P('passes', 1, 1, 3, 'Durchgänge')])
def box_blur(rgba, p, ctx):
    k = int(round(_px(ctx, p['radius']))) * 2 + 1
    if k <= 1:
        return rgba
    for _ in range(int(p['passes'])):
        rgba = cv2.blur(rgba, (k, k), borderType=cv2.BORDER_REFLECT)
    return rgba


def line_kernel(length, angle_deg):
    L = max(1, int(math.ceil(length)))
    size = L * 2 + 1
    k = np.zeros((size, size), np.float32)
    a = math.radians(angle_deg)
    dx, dy = math.cos(a), math.sin(a)
    n = max(2, L * 3)
    for i in range(n):
        s = (i / (n - 1) - 0.5) * length
        x, y = L + s * dx, L + s * dy
        x0, y0 = int(math.floor(x)), int(math.floor(y))
        fx, fy = x - x0, y - y0
        for xx, yy, w in ((x0, y0, (1 - fx) * (1 - fy)), (x0 + 1, y0, fx * (1 - fy)), (x0, y0 + 1, (1 - fx) * fy), (x0 + 1, y0 + 1, fx * fy)):
            if 0 <= xx < size and 0 <= yy < size:
                k[yy, xx] += w
    return k / max(k.sum(), 1e-6)


def directional(img, length, angle_deg, max_kernel=48):
    """Bewegungsunschärfe entlang einer Richtung (Länge in Pixeln)"""
    if length < 1.0:
        return img
    h, w = img.shape[:2]
    if length > max_kernel:
        f = max_kernel / length
        small = cv2.resize(img, (max(2, int(w * f)), max(2, int(h * f))), interpolation=cv2.INTER_AREA)
        small = cv2.filter2D(small, -1, line_kernel(max_kernel, angle_deg), borderType=cv2.BORDER_REFLECT)
        blurred = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        return blurred
    return cv2.filter2D(img, -1, line_kernel(length, angle_deg), borderType=cv2.BORDER_REFLECT)


@register('directional_blur', 'Richtungs-Unschärfe', 'blur', kind='spatial', params=[
    P('length', 30.0, 0.0, 600.0, 'Länge', unit='px'), P('angle', 0.0, -180.0, 180.0, 'Richtung', unit='°')])
def directional_blur(rgba, p, ctx):
    return directional(rgba, _px(ctx, p['length']), p['angle'])


@register('motion_blur_fx', 'Bewegungsunschärfe (Effekt)', 'motion', kind='spatial', params=[
    P('length', 40.0, 0.0, 600.0, 'Länge', unit='px'), P('angle', 0.0, -180.0, 180.0, 'Richtung', unit='°'), P('mix_sharp', 0.0, 0.0, 1.0, 'Schärfe behalten')],
    desc='feste Wisch-Unschärfe; echte Bewegungsunschärfe aus Keyframes: Clip-Einstellung motion_blur')
def motion_blur_fx(rgba, p, ctx):
    b = directional(rgba, _px(ctx, p['length']), p['angle'])
    return b * (1 - p['mix_sharp']) + rgba * p['mix_sharp']


def _center(p, w, h):
    return p['center'][0] * w, p['center'][1] * h


def radial(img, angle_deg, cx, cy, max_samples=40):
    h, w = img.shape[:2]
    r = math.hypot(max(cx, w - cx), max(cy, h - cy))
    arc = math.radians(abs(angle_deg)) * r
    n = int(np.clip(arc / 2.0, 3, max_samples))
    acc = np.zeros_like(img, dtype=np.float32)
    for i in range(n):
        a = (i / (n - 1) - 0.5) * angle_deg
        M = cv2.getRotationMatrix2D((cx, cy), a, 1.0)
        acc += cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return acc / n


@register('radial_blur', 'Kreis-Unschärfe (Drehung)', 'blur', kind='spatial', params=[
    P('angle', 10.0, 0.0, 90.0, 'Winkel', unit='°'), P('center', [0.5, 0.5], label='Mitte')])
def radial_blur(rgba, p, ctx):
    if p['angle'] <= 0.01:
        return rgba
    h, w = rgba.shape[:2]
    return radial(rgba, p['angle'], *_center(p, w, h))


def zoom(img, amount, cx, cy, max_samples=32):
    if amount <= 1e-3:
        return img
    h, w = img.shape[:2]
    reach = amount * math.hypot(w, h) / 2
    n = int(np.clip(reach / 2.0, 3, max_samples))
    acc = np.zeros_like(img, dtype=np.float32)
    for i in range(n):
        s = 1.0 + amount * i / (n - 1)
        M = np.float32([[s, 0, cx * (1 - s)], [0, s, cy * (1 - s)]])
        acc += cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return acc / n


@register('zoom_blur', 'Zoom-Unschärfe', 'blur', kind='spatial', params=[
    P('amount', 0.15, 0.0, 1.0, 'Stärke'), P('center', [0.5, 0.5], label='Mitte')])
def zoom_blur(rgba, p, ctx):
    h, w = rgba.shape[:2]
    return zoom(rgba, p['amount'], *_center(p, w, h))


def disk_kernel(r):
    R = int(math.ceil(r))
    y, x = np.mgrid[-R:R + 1, -R:R + 1]
    d = np.sqrt(x * x + y * y)
    k = np.clip(r + 0.5 - d, 0, 1).astype(np.float32)
    return k / k.sum()


@register('lens_blur', 'Objektiv-Unschärfe (Bokeh)', 'blur', kind='spatial', params=[
    P('radius', 10.0, 0.0, 120.0, 'Radius', unit='px'), P('highlights', 0.6, 0.0, 1.0, 'Lichter betonen')])
def lens_blur(rgba, p, ctx):
    r = _px(ctx, p['radius'])
    if r < 0.6:
        return rgba
    h, w = rgba.shape[:2]
    f = min(1.0, 14.0 / r)
    small = cv2.resize(rgba, (max(2, int(w * f)), max(2, int(h * f))), interpolation=cv2.INTER_AREA) if f < 1 else rgba
    k = disk_kernel(r * f)
    g = 1.0 + 2.0 * p['highlights']
    work = small.copy()
    work[..., :3] = np.power(np.clip(work[..., :3], 0, None), g)
    work = cv2.filter2D(work, -1, k, borderType=cv2.BORDER_REFLECT)
    work[..., :3] = np.power(np.clip(work[..., :3], 0, None), 1.0 / g)
    if f < 1:
        work = cv2.resize(work, (w, h), interpolation=cv2.INTER_CUBIC)
    return work


@register('pixel_blur', 'Pixel-Unschärfe', 'blur', kind='spatial', params=[
    P('size', 16.0, 1.0, 200.0, 'Pixelgröße', unit='px'), P('softness', 0.5, 0.0, 1.0, 'Weichheit')])
def pixel_blur(rgba, p, ctx):
    s = max(1.0, _px(ctx, p['size']))
    h, w = rgba.shape[:2]
    small = cv2.resize(rgba, (max(1, int(w / s)), max(1, int(h / s))), interpolation=cv2.INTER_AREA)
    big = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    return gauss(big, s * p['softness'] * 0.6)


@register('tilt_shift', 'Tilt-Shift', 'blur', kind='spatial', params=[
    P('focus', 0.5, 0.0, 1.0, 'Schärfe-Lage'), P('width', 0.25, 0.0, 1.0, 'Schärfe-Breite'), P('softness', 0.2, 0.01, 1.0, 'Übergang'),
    P('radius', 14.0, 0.0, 100.0, 'Unschärfe', unit='px'), P('angle', 0.0, -90.0, 90.0, 'Winkel', unit='°')])
def tilt_shift(rgba, p, ctx):
    h, w = rgba.shape[:2]
    bl = gauss(rgba, _px(ctx, p['radius']))
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    a = math.radians(p['angle'])
    d = ((y / h - p['focus']) * math.cos(a) - (x / w - 0.5) * math.sin(a))
    m = np.clip((np.abs(d) - p['width'] / 2) / p['softness'], 0, 1)[..., None]
    return rgba * (1 - m) + bl * m
