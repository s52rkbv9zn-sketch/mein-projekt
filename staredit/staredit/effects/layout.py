"""Layout-Effekte: Raster, Multi-Raster, Kacheln, Spiegel, Kaleidoskop, Streifen, Vieleck, Waben, Rauten, Kreise, Spirale.
Einzelne Kacheln lassen sich animieren (drehen, skalieren, spiegeln, ausblenden, verschieben) – mit Versatz je Kachel."""
import math

import numpy as np
import cv2

from .base import register, P
from .. import anim
from .stylize import shape_points

TILE_ANIMS = ['none', 'pop', 'spin', 'flip_x', 'flip_y', 'fade', 'slide_up', 'slide_left', 'wave', 'shuffle']
ORDERS = ['index', 'reverse', 'center', 'random', 'diagonal']


def _px(ctx, v):
    return float(v) * float(ctx.get('px', 1.0))


def cover(img, tw, th):
    """Bild so skalieren und mittig beschneiden, dass es tw x th füllt"""
    h, w = img.shape[:2]
    tw, th = max(1, int(round(tw))), max(1, int(round(th)))
    s = max(tw / w, th / h)
    nw, nh = max(tw, int(math.ceil(w * s))), max(th, int(math.ceil(h * s)))
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    x0, y0 = (nw - tw) // 2, (nh - th) // 2
    return r[y0:y0 + th, x0:x0 + tw]


def _order(i, n, mode, cx=0.0, cy=0.0, seed=0):
    if mode == 'reverse':
        return (n - 1 - i) / max(n - 1, 1)
    if mode == 'center':
        return min(1.0, math.hypot(cx, cy) / 0.75)
    if mode == 'random':
        from ..noise import hash01
        return hash01(seed, i)
    if mode == 'diagonal':
        return (cx + cy + 1) / 2
    return i / max(n - 1, 1)


def tile_state(kind, u, i, t):
    """Zustand einer Kachel bei Fortschritt u (0 = Start der Animation, 1 = fertig)"""
    rot = 0.0
    sc = 1.0
    sx = sy = 1.0
    alpha = 1.0
    dx = dy = 0.0
    e = anim.ease('easeOut', u)
    if kind == 'pop':
        sc = anim.ease('back', u)
    elif kind == 'spin':
        rot = (1 - e) * 180.0
        sc = 0.3 + 0.7 * e
    elif kind == 'flip_x':
        sx = math.cos((1 - e) * math.pi)
    elif kind == 'flip_y':
        sy = math.cos((1 - e) * math.pi)
    elif kind == 'fade':
        alpha = e
    elif kind == 'slide_up':
        dy = (1 - e) * 1.0
        alpha = e
    elif kind == 'slide_left':
        dx = (1 - e) * 1.0
        alpha = e
    elif kind == 'wave':
        sc = 1.0 + 0.12 * math.sin(2 * math.pi * (t * 1.5 - i * 0.15))
        rot = 6.0 * math.sin(2 * math.pi * (t * 0.8 - i * 0.2))
    elif kind == 'shuffle':
        dx = (1 - e) * math.sin(i * 2.3)
        dy = (1 - e) * math.cos(i * 1.7)
        rot = (1 - e) * 90 * math.sin(i)
    return rot, sc, sx, sy, alpha, dx, dy


def place(canvas, tile, cx, cy, rot=0.0, sc=1.0, sx=1.0, sy=1.0, alpha=1.0, mask=None):
    """Kachel (vormult. RGBA) mit Drehung/Skalierung/Spiegelung um ihren Mittelpunkt (cx, cy) einsetzen"""
    if alpha <= 0.001 or abs(sc * sx) < 1e-3 or abs(sc * sy) < 1e-3:
        return
    th, tw = tile.shape[:2]
    if mask is not None:
        tile = tile * mask[..., None]
    a = math.radians(rot)
    ca, sa = math.cos(a), math.sin(a)
    A = np.array([[ca, -sa], [sa, ca]]) @ np.diag([sc * sx, sc * sy])
    t = np.array([cx, cy]) - A @ np.array([tw / 2.0, th / 2.0])
    M = np.hstack([A, t[:, None]]).astype(np.float32)
    H, W = canvas.shape[:2]
    warped = cv2.warpAffine(tile, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    if alpha < 1:
        warped = warped * alpha
    canvas *= (1 - warped[..., 3:4])
    canvas += warped


_ANIM_PARAMS = [P('tile_anim', 'none', label='Kachel-Animation', choices=TILE_ANIMS), P('progress', 1.0, 0.0, 1.0, 'Fortschritt (Keyframes)'),
                P('stagger', 0.4, 0.0, 1.0, 'Versatz zwischen Kacheln'), P('order', 'index', label='Reihenfolge', choices=ORDERS)]


def _u(p, order_val):
    st = p['stagger']
    return float(np.clip((p['progress'] - order_val * st) / max(1 - st, 1e-3), 0, 1))


@register('grid', 'Raster', 'layout', kind='spatial', params=[
    P('rows', 2, 1, 12, 'Zeilen'), P('cols', 2, 1, 12, 'Spalten'), P('gap', 0.0, 0.0, 200.0, 'Abstand', unit='px'),
    P('zoom', 1.0, 0.3, 3.0, 'Inhalt-Zoom'), P('mirror', False, label='abwechselnd spiegeln')] + _ANIM_PARAMS)
def grid(rgba, p, ctx):
    H, W = rgba.shape[:2]
    R, C = int(p['rows']), int(p['cols'])
    g = _px(ctx, p['gap'])
    tw, th = (W - g * (C + 1)) / C, (H - g * (R + 1)) / R
    base = cover(rgba, tw * p['zoom'], th * p['zoom'])
    base = cover(base, tw, th) if p['zoom'] != 1 else base
    out = np.zeros_like(rgba)
    n = R * C
    t = ctx.get('t', 0.0)
    for r in range(R):
        for c in range(C):
            i = r * C + c
            tile = base
            if p['mirror'] and (r + c) % 2 == 1:
                tile = tile[:, ::-1]
            cx = g + c * (tw + g) + tw / 2
            cy = g + r * (th + g) + th / 2
            u = _u(p, _order(i, n, p['order'], (c + 0.5) / C * 2 - 1, (r + 0.5) / R * 2 - 1))
            rot, sc, sx, sy, al, dx, dy = tile_state(p['tile_anim'], u, i, t)
            place(out, np.ascontiguousarray(tile), cx + dx * tw, cy + dy * th, rot, sc, sx, sy, al)
    return out


_MULTI = {
    '1+2': [(0, 0, 0.5, 1), (0.5, 0, 0.5, 0.5), (0.5, 0.5, 0.5, 0.5)],
    '2+1': [(0, 0, 0.5, 0.5), (0, 0.5, 0.5, 0.5), (0.5, 0, 0.5, 1)],
    '1+3': [(0, 0, 1, 0.5), (0, 0.5, 1 / 3, 0.5), (1 / 3, 0.5, 1 / 3, 0.5), (2 / 3, 0.5, 1 / 3, 0.5)],
    'triptych': [(0, 0, 1 / 3, 1), (1 / 3, 0, 1 / 3, 1), (2 / 3, 0, 1 / 3, 1)],
    'stack3': [(0, 0, 1, 1 / 3), (0, 1 / 3, 1, 1 / 3), (0, 2 / 3, 1, 1 / 3)],
    'center+4': [(0, 0, 0.5, 0.5), (0.5, 0, 0.5, 0.5), (0, 0.5, 0.5, 0.5), (0.5, 0.5, 0.5, 0.5), (0.2, 0.2, 0.6, 0.6)],
    '1+4': [(0, 0, 1, 0.6), (0, 0.6, 0.25, 0.4), (0.25, 0.6, 0.25, 0.4), (0.5, 0.6, 0.25, 0.4), (0.75, 0.6, 0.25, 0.4)],
}


@register('multigrid', 'Multi-Raster', 'layout', kind='spatial', params=[
    P('layout', '1+2', label='Aufteilung', choices=list(_MULTI)), P('gap', 8.0, 0.0, 200.0, 'Abstand', unit='px'),
    P('zoom_step', 0.15, 0.0, 1.0, 'Zoom je Feld')] + _ANIM_PARAMS)
def multigrid(rgba, p, ctx):
    H, W = rgba.shape[:2]
    g = _px(ctx, p['gap'])
    out = np.zeros_like(rgba)
    cells = _MULTI[p['layout']]
    t = ctx.get('t', 0.0)
    for i, (x, y, w, h) in enumerate(cells):
        tw, th = w * W - g, h * H - g
        if tw < 2 or th < 2:
            continue
        z = 1 + p['zoom_step'] * i
        tile = cover(rgba, tw * z, th * z)
        tile = cover(tile, tw, th)
        u = _u(p, _order(i, len(cells), p['order']))
        rot, sc, sx, sy, al, dx, dy = tile_state(p['tile_anim'], u, i, t)
        place(out, np.ascontiguousarray(tile), (x + w / 2) * W + dx * tw, (y + h / 2) * H + dy * th, rot, sc, sx, sy, al)
    return out


@register('tile', 'Kacheln (endlos)', 'layout', kind='spatial', params=[
    P('scale', 0.5, 0.05, 1.0, 'Kachelgröße'), P('offset_x', 0.0, -10.0, 10.0, 'Versatz X (Kacheln)'), P('offset_y', 0.0, -10.0, 10.0, 'Versatz Y (Kacheln)'),
    P('mirror', True, label='gespiegelt'), P('scroll_x', 0.0, -5.0, 5.0, 'Laufen X/s'), P('scroll_y', 0.0, -5.0, 5.0, 'Laufen Y/s')])
def tile(rgba, p, ctx):
    H, W = rgba.shape[:2]
    s = p['scale']
    t = ctx.get('t', 0.0)
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    u = (gx - W / 2) / (W * s) + 0.5 + p['offset_x'] + p['scroll_x'] * t
    v = (gy - H / 2) / (H * s) + 0.5 + p['offset_y'] + p['scroll_y'] * t
    if p['mirror']:
        u = 1 - np.abs((u % 2) - 1)
        v = 1 - np.abs((v % 2) - 1)
    else:
        u, v = u % 1.0, v % 1.0
    return cv2.remap(rgba, u * (W - 1), v * (H - 1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


@register('mirror', 'Spiegeln', 'layout', kind='spatial', params=[
    P('mode', 'left', label='Art', choices=['left', 'right', 'top', 'bottom', 'quad']), P('position', 0.5, 0.1, 0.9, 'Spiegelachse')])
def mirror(rgba, p, ctx):
    H, W = rgba.shape[:2]
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    ax, ay = p['position'] * W, p['position'] * H
    m = p['mode']
    mx, my = gx.copy(), gy.copy()
    if m in ('left', 'quad'):
        mx = np.where(gx > ax, 2 * ax - gx, gx)
    if m == 'right':
        mx = np.where(gx < ax, 2 * ax - gx, gx)
    if m in ('top', 'quad'):
        my = np.where(gy > ay, 2 * ay - gy, gy)
    if m == 'bottom':
        my = np.where(gy < ay, 2 * ay - gy, gy)
    return cv2.remap(rgba, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


@register('kaleidoscope', 'Kaleidoskop', 'layout', kind='spatial', params=[
    P('segments', 6, 2, 32, 'Segmente'), P('angle', 0.0, -360.0, 360.0, 'Drehung', unit='°'), P('center', [0.5, 0.5], label='Mitte'),
    P('zoom', 1.0, 0.2, 4.0, 'Zoom')])
def kaleidoscope(rgba, p, ctx):
    H, W = rgba.shape[:2]
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    cx, cy = p['center'][0] * W, p['center'][1] * H
    dx, dy = gx - cx, gy - cy
    r = np.sqrt(dx * dx + dy * dy) / p['zoom']
    a = np.arctan2(dy, dx) - math.radians(p['angle'])
    seg = 2 * math.pi / int(p['segments'])
    a = np.mod(a, seg)
    a = np.where(a > seg / 2, seg - a, a) + math.radians(p['angle'])
    return cv2.remap(rgba, (cx + r * np.cos(a)).astype(np.float32), (cy + r * np.sin(a)).astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REFLECT)


@register('strips', 'Streifen', 'layout', kind='spatial', params=[
    P('count', 6, 2, 64, 'Anzahl'), P('direction', 'vertical', label='Richtung', choices=['vertical', 'horizontal']),
    P('offset', 0.0, -2.0, 2.0, 'Versatz (abwechselnd)'), P('gap', 0.0, 0.0, 100.0, 'Fuge', unit='px')] + _ANIM_PARAMS)
def strips(rgba, p, ctx):
    H, W = rgba.shape[:2]
    n = int(p['count'])
    out = np.zeros_like(rgba)
    vert = p['direction'] == 'vertical'
    L = W if vert else H
    g = _px(ctx, p['gap'])
    t = ctx.get('t', 0.0)
    for i in range(n):
        a, b = int(round(i * L / n)), int(round((i + 1) * L / n))
        u = _u(p, _order(i, n, p['order']))
        rot, sc, sx, sy, al, dx, dy = tile_state(p['tile_anim'], u, i, t)
        off = p['offset'] * (1 if i % 2 == 0 else -1)
        if vert:
            band = rgba[:, a:b]
            shift = int(round((off + dy) * H))
            band = np.roll(band, shift, axis=0) if shift else band
            if g > 0:
                band = band.copy()
                band[:, :int(g / 2)] = 0
                band[:, max(0, band.shape[1] - int(g / 2)):] = 0
            out[:, a:b] = band * al
        else:
            band = rgba[a:b]
            shift = int(round((off + dx) * W))
            band = np.roll(band, shift, axis=1) if shift else band
            if g > 0:
                band = band.copy()
                band[:int(g / 2)] = 0
                band[max(0, band.shape[0] - int(g / 2)):] = 0
            out[a:b] = band * al
    return out


def _poly_mask(h, w, pts_px):
    m = np.zeros((h, w), np.float32)
    poly = np.array([[int(x * 16), int(y * 16)] for x, y in pts_px], np.int32)
    cv2.fillPoly(m, [poly], 1.0, cv2.LINE_AA, shift=4)
    return m


@register('polygon', 'Vieleck-Ausschnitt', 'layout', kind='spatial', params=[
    P('shape', 'polygon', label='Form', choices=['polygon', 'star', 'heart', 'circle', 'diamond']), P('sides', 6, 3, 16, 'Ecken'),
    P('size', 0.45, 0.05, 1.5, 'Größe'), P('rotation', 0.0, -720.0, 720.0, 'Drehung', unit='°'), P('border', 0.0, 0.0, 100.0, 'Rand', unit='px'),
    P('border_color', [1.0, 1.0, 1.0], label='Randfarbe', unit='color')])
def polygon(rgba, p, ctx):
    H, W = rgba.shape[:2]
    R = p['size'] * min(W, H)
    pts = [(W / 2 + x * R, H / 2 + y * R) for x, y in shape_points(p['shape'], int(p['sides']), 0.5, p['rotation'])]
    m = _poly_mask(H, W, pts)
    out = rgba * m[..., None]
    b = _px(ctx, p['border'])
    if b > 0:
        edge = np.zeros((H, W), np.float32)
        cv2.polylines(edge, [np.array([[int(x * 16), int(y * 16)] for x, y in pts], np.int32)], True, 1.0, max(1, int(b)), cv2.LINE_AA, shift=4)
        col = np.array(list(p['border_color']) + [1.0], np.float32)
        out = out * (1 - edge[..., None]) + col * edge[..., None]
    return out


def _cell_layout(rgba, p, ctx, centers, cell_w, cell_h, shape, sides=6, rot=0.0):
    H, W = rgba.shape[:2]
    tile = cover(rgba, cell_w * p['zoom'], cell_h * p['zoom'])
    tile = np.ascontiguousarray(cover(tile, cell_w, cell_h))
    th, tw = tile.shape[:2]
    mask = _poly_mask(th, tw, [(tw / 2 + x * tw / 2 * p['fill'], th / 2 + y * th / 2 * p['fill']) for x, y in shape_points(shape, sides, 0.5, rot)])
    out = np.zeros_like(rgba)
    n = len(centers)
    t = ctx.get('t', 0.0)
    for i, (cx, cy) in enumerate(centers):
        u = _u(p, _order(i, n, p['order'], cx / W * 2 - 1, cy / H * 2 - 1))
        r, sc, sx, sy, al, dx, dy = tile_state(p['tile_anim'], u, i, t)
        place(out, tile, cx + dx * tw, cy + dy * th, r, sc, sx, sy, al, mask)
    return out


_CELL_PARAMS = [P('size', 0.33, 0.05, 1.0, 'Zellgröße'), P('zoom', 1.4, 0.5, 4.0, 'Inhalt-Zoom'), P('fill', 0.96, 0.3, 1.2, 'Füllung')] + _ANIM_PARAMS


@register('hexagon', 'Waben', 'layout', kind='spatial', params=list(_CELL_PARAMS))
def hexagon(rgba, p, ctx):
    H, W = rgba.shape[:2]
    r = p['size'] * min(W, H) / 2
    dx, dy = math.sqrt(3) * r, 1.5 * r
    centers = []
    row = 0
    y = H / 2 - dy * math.ceil(H / 2 / dy)
    while y < H + r:
        x0 = W / 2 - dx * math.ceil(W / 2 / dx) + (dx / 2 if row % 2 else 0)
        x = x0
        while x < W + r:
            centers.append((x, y))
            x += dx
        y += dy
        row += 1
    return _cell_layout(rgba, p, ctx, centers, 2 * r, 2 * r, 'polygon', 6, 30.0)


@register('diamond', 'Rauten', 'layout', kind='spatial', params=list(_CELL_PARAMS))
def diamond(rgba, p, ctx):
    H, W = rgba.shape[:2]
    s = p['size'] * min(W, H)
    centers = []
    j = 0
    y = H / 2 - s / 2 * math.ceil(H / s)
    while y < H + s:
        x = W / 2 - s * math.ceil(W / 2 / s) + (s / 2 if j % 2 else 0)
        while x < W + s:
            centers.append((x, y))
            x += s
        y += s / 2
        j += 1
    return _cell_layout(rgba, p, ctx, centers, s, s, 'diamond')


@register('circles', 'Kreise', 'layout', kind='spatial', params=[P('arrangement', 'grid', label='Anordnung', choices=['grid', 'ring', 'single']),
                                                                P('count', 6, 1, 24, 'Anzahl (Ring)')] + list(_CELL_PARAMS))
def circles(rgba, p, ctx):
    H, W = rgba.shape[:2]
    s = p['size'] * min(W, H)
    if p['arrangement'] == 'single':
        centers = [(W / 2, H / 2)]
    elif p['arrangement'] == 'ring':
        n = int(p['count'])
        R = min(W, H) * 0.32
        rot = ctx.get('t', 0.0) * 20.0
        centers = [(W / 2 + R * math.cos(math.radians(rot + 360 * i / n)), H / 2 + R * math.sin(math.radians(rot + 360 * i / n))) for i in range(n)]
    else:
        cols = max(1, int(round(W / s)))
        rows = max(1, int(round(H / s)))
        centers = [((c + 0.5) * W / cols, (r + 0.5) * H / rows) for r in range(rows) for c in range(cols)]
    return _cell_layout(rgba, p, ctx, centers, s, s, 'circle')


@register('spiral', 'Spirale', 'layout', kind='spatial', params=[
    P('count', 8, 2, 30, 'Anzahl'), P('scale_step', 0.8, 0.3, 0.98, 'Verkleinerung je Stufe'), P('rotation_step', 20.0, -180.0, 180.0, 'Drehung je Stufe', unit='°'),
    P('spin', 0.0, -360.0, 360.0, 'Drehen/s', unit='°'), P('center', [0.5, 0.5], label='Mitte')])
def spiral(rgba, p, ctx):
    H, W = rgba.shape[:2]
    out = np.zeros_like(rgba)
    t = ctx.get('t', 0.0)
    src = np.ascontiguousarray(rgba)
    for k in range(int(p['count'])):
        sc = p['scale_step'] ** k
        rot = p['rotation_step'] * k + p['spin'] * t
        cx = W / 2 + (p['center'][0] - 0.5) * W * (1 - sc)
        cy = H / 2 + (p['center'][1] - 0.5) * H * (1 - sc)
        place(out, src, cx, cy, rot, sc)
    return out
