"""Übergänge zwischen zwei Clips derselben Spur. Der Übergang gehört zum späteren Clip (clip['transition_in']):
    {"type": "whip", "dur": 0.3, "align": 0.5, "curve": "easeInOut", "params": {...}}
align = Anteil der Dauer vor dem Schnitt (0.5 = mittig). Beide Clips laufen im Übergangsbereich weiter (Handles).
Jede Funktion bekommt A (alter Clip) und B (neuer Clip) als vormultipliziertes RGBA und den Fortschritt p (0..1)."""
import math

import numpy as np
import cv2

from . import anim
from .effects.blur import directional, zoom as zoom_blur, radial as radial_blur, gauss
from .effects.distort import glitch as glitch_fx, twirl as twirl_fx
from .effects.layout import place
from .effects.stylize import shape_points
from .effects.base import luma

REGISTRY = {}


def transition(name, label, params=None, desc=''):
    def deco(fn):
        REGISTRY[name] = {'fn': fn, 'label': label, 'params': params or {}, 'desc': desc}
        return fn
    return deco


def _opaque(img):
    """deckt die Ebene das ganze Bild? (Ränder prüfen genügt)"""
    a = img[..., 3]
    return min(a[0].min(), a[-1].min(), a[:, 0].min(), a[:, -1].min()) > 0.999


def _affine(img, M, ctx):
    """verschieben/drehen; deckende Ebenen am Rand gespiegelt fortsetzen (Wischer zeigen sonst schwarze Kanten)"""
    h, w = img.shape[:2]
    border = cv2.BORDER_REFLECT if _opaque(img) else cv2.BORDER_CONSTANT
    return cv2.warpAffine(img, np.asarray(M, np.float32), (w, h), flags=cv2.INTER_LINEAR, borderMode=border)


def _scale_about(img, s, ctx, cx=None, cy=None, rot=0.0, dx=0.0, dy=0.0):
    h, w = img.shape[:2]
    cx = w / 2 if cx is None else cx
    cy = h / 2 if cy is None else cy
    M = cv2.getRotationMatrix2D((cx, cy), -rot, s)
    M[0, 2] += dx
    M[1, 2] += dy
    return _affine(img, M, ctx)


def mix(a, b, u):
    return a * (1 - u) + b * u


@transition('cut', 'harter Schnitt')
def cut(A, B, p, prm, ctx):
    return A if p < 0.5 else B


def _soft_luma(img, W):
    L = luma(img[..., :3]) if img.shape[-1] >= 3 else img[..., 0]
    return cv2.GaussianBlur(np.ascontiguousarray(L, np.float32), (0, 0), max(1.0, W / 160.0))


def _ramp(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


@transition('dissolve', 'Überblenden', {'mode': 'normal', 'soft': 0.35, 'hold': 1.0},
            desc='mode normal = Kreuzblende; lighten/screen = Personen gehen ineinander (beide Bilder in der Mitte voll '
                 'sichtbar, helle Stellen beider Bilder überlagern sich wie eine Doppelbelichtung); luma = nach '
                 'Helligkeit: helle Stellen des neuen Bildes (Licht, Gesicht) kommen zuerst, dunkle Teile des alten '
                 'Bildes gehen zuerst, helle bleiben am längsten (soft = Weichheit der Schwelle, hold = wie lange '
                 'das Helle des alten Bildes bleibt: 1 = bis zum Schluss, 0 = blendet gleichmäßig aus)')
def dissolve(A, B, p, prm, ctx):
    mode = prm.get('mode', 'normal')
    if mode == 'luma':
        W = A.shape[1]
        sft = float(np.clip(prm.get('soft', 0.35), 0.05, 1.0))
        u = p * (1.0 + sft)
        LB, LA = _soft_luma(B, W), _soft_luma(A, W)
        LB = LB / max(1e-3, float(np.percentile(LB, 99.5)))
        LA = LA / max(1e-3, float(np.percentile(LA, 99.5)))
        wb = _ramp((u - (1.0 - np.clip(LB, 0, 1))) / sft)[..., None]      # Helles von B zuerst
        hold = float(np.clip(prm.get('hold', 1.0), 0.0, 1.0))
        wa = 1.0 - _ramp((u - hold * np.clip(LA, 0, 1)) / sft)[..., None]  # Dunkles von A geht zuerst
        a, b = A * wa, B * wb
        return a + b - a * b
    if mode not in ('lighten', 'screen'):
        return mix(A, B, p)
    wa, wb = min(1.0, 1.6 * (1.0 - p)), min(1.0, 1.6 * p)     # in der Mitte beide (fast) voll
    a, b = A * wa, B * wb
    if mode == 'lighten':
        return np.maximum(a, b)
    return a + b - a * b                                     # vormultipliziert: Bildschirm-Mischung, Alpha ebenso


@transition('dip', 'Abblenden (Farbe)', {'color': [0, 0, 0]})
def dip(A, B, p, prm, ctx):
    col = np.array(list(prm.get('color', [0, 0, 0])) + [1.0], np.float32)
    if p < 0.5:
        return mix(A, col, p * 2)
    return mix(col, B, p * 2 - 1)


@transition('fade_black', 'Schwarzblende')
def fade_black(A, B, p, prm, ctx):
    return dip(A, B, p, {'color': [0, 0, 0]}, ctx)


@transition('fade_white', 'Weißblende')
def fade_white(A, B, p, prm, ctx):
    return dip(A, B, p, {'color': [1, 1, 1]}, ctx)


@transition('flash', 'Blitz', {'color': [1, 1, 1], 'strength': 1.0})
def flash(A, B, p, prm, ctx):
    base = A if p < 0.5 else B
    k = max(0.0, 1 - abs(p - 0.5) * 2) ** 1.5 * prm.get('strength', 1.0)
    a = base[..., 3:4]
    target = np.concatenate([np.array(prm.get('color', [1, 1, 1]), np.float32) * a, a], axis=2)
    return mix(base, target, k)


@transition('zoom_in', 'Zoom hinein', {'amount': 0.6, 'blur': 0.35})
def zoom_in(A, B, p, prm, ctx):
    h, w = A.shape[:2]
    a = prm.get('amount', 0.6)
    if p < 0.5:
        u = p * 2
        img = _scale_about(A, 1 + a * u * u, ctx)
        vel = 2 * u
    else:
        u = p * 2 - 1
        img = _scale_about(B, 1 + a * (1 - u) ** 2 * 0.6, ctx)
        vel = 2 * (1 - u)
    bl = prm.get('blur', 0.35) * vel * 0.5
    return zoom_blur(img, bl, w / 2, h / 2) if bl > 0.01 else img


@transition('zoom_out', 'Zoom heraus', {'amount': 0.6, 'blur': 0.35})
def zoom_out(A, B, p, prm, ctx):
    h, w = A.shape[:2]
    a = prm.get('amount', 0.6)
    if p < 0.5:
        u = p * 2
        img = _scale_about(A, 1 / (1 + a * u * u), ctx)
        vel = 2 * u
    else:
        u = p * 2 - 1
        img = _scale_about(B, 1 + a * (1 - u) ** 2, ctx)
        vel = 2 * (1 - u)
    bl = prm.get('blur', 0.35) * vel * 0.5
    return zoom_blur(img, bl, w / 2, h / 2) if bl > 0.01 else img


@transition('blur', 'Unschärfe', {'radius': 40.0})
def blur_t(A, B, p, prm, ctx):
    r = prm.get('radius', 40.0) * ctx.get('px', 1.0) * (1 - abs(p - 0.5) * 2)
    img = mix(A, B, float(np.clip((p - 0.35) / 0.3, 0, 1)))
    return gauss(img, r) if r > 0.3 else img


@transition('spin', 'Drehung', {'angle': 180.0, 'zoom': 0.35})
def spin(A, B, p, prm, ctx):
    h, w = A.shape[:2]
    ang = prm.get('angle', 180.0)
    z = prm.get('zoom', 0.35)
    if p < 0.5:
        u = p * 2
        img = _scale_about(A, 1 + z * u * u, ctx, rot=ang / 2 * u * u)
        vel = u
    else:
        u = p * 2 - 1
        img = _scale_about(B, 1 + z * (1 - u) ** 2, ctx, rot=-ang / 2 * (1 - u) ** 2)
        vel = 1 - u
    blur_ang = ang * 0.25 * vel
    return radial_blur(img, blur_ang, w / 2, h / 2, 24) if blur_ang > 0.5 else img


@transition('whip', 'Wischer (Whip)', {'direction': 'left', 'blur': 1.0})
def whip(A, B, p, prm, ctx):
    h, w = A.shape[:2]
    d = prm.get('direction', 'left')
    vx, vy = {'left': (-1, 0), 'right': (1, 0), 'up': (0, -1), 'down': (0, 1)}[d]
    L = w if vx else h
    if p < 0.5:
        u = p * 2
        off = anim.ease('expoIn', u) * L * 0.6
        img = _affine(A, [[1, 0, vx * off], [0, 1, vy * off]], ctx)
        vel = anim.velocity({'keys': [{'t': 0, 'v': 0, 'i': 'expoIn'}, {'t': 1, 'v': 1}]}, min(u, 0.999)) * 0.6 * L / 12
    else:
        u = p * 2 - 1
        off = (1 - anim.ease('expoOut', u)) * L * 0.6
        img = _affine(B, [[1, 0, -vx * off], [0, 1, -vy * off]], ctx)
        vel = anim.velocity({'keys': [{'t': 0, 'v': 0, 'i': 'expoOut'}, {'t': 1, 'v': 1}]}, max(u, 0.001)) * 0.6 * L / 12
    length = min(L * 0.5, vel * prm.get('blur', 1.0))
    return directional(img, length, 0.0 if vx else 90.0)


@transition('slide', 'Schieben', {'direction': 'left'})
def slide(A, B, p, prm, ctx):
    h, w = A.shape[:2]
    vx, vy = {'left': (-1, 0), 'right': (1, 0), 'up': (0, -1), 'down': (0, 1)}[prm.get('direction', 'left')]
    ox, oy = vx * w * p, vy * h * p
    out = np.zeros_like(A)
    a = cv2.warpAffine(A, np.float32([[1, 0, ox], [0, 1, oy]]), (w, h), borderMode=cv2.BORDER_CONSTANT)
    b = cv2.warpAffine(B, np.float32([[1, 0, ox - vx * w], [0, 1, oy - vy * h]]), (w, h), borderMode=cv2.BORDER_CONSTANT)
    out = a + b * (1 - a[..., 3:4])
    speed = abs(anim.velocity({'keys': [{'t': 0, 'v': 0, 'i': prm.get('_curve', 'easeInOut')}, {'t': 1, 'v': 1}]}, min(max(p, 0.001), 0.999)))
    blur = speed * (w if vx else h) / 30.0
    return directional(out, blur, 0.0 if vx else 90.0) if blur > 1 else out


@transition('wipe', 'Wischen (Kante)', {'angle': 0.0, 'softness': 0.08})
def wipe(A, B, p, prm, ctx):
    h, w = A.shape[:2]
    a = math.radians(prm.get('angle', 0.0))
    gx, gy = np.meshgrid(np.linspace(-0.5, 0.5, w, dtype=np.float32), np.linspace(-0.5, 0.5, h, dtype=np.float32))
    d = gx * math.cos(a) + gy * math.sin(a)
    rng = 0.5 * (abs(math.cos(a)) + abs(math.sin(a)))
    s = max(prm.get('softness', 0.08), 1e-3)
    edge = -rng - s + (2 * rng + 2 * s) * p
    m = np.clip((edge - d) / s + 0.5, 0, 1)[..., None]
    return mix(A, B, m)


def _shape_mask(h, w, kind, p, sides=6, rot=0.0):
    R = p * math.hypot(w, h) * (0.75 if kind != 'circle' else 0.55)
    if kind == 'heart':
        R *= 1.4
    m = np.zeros((h, w), np.float32)
    if R <= 0:
        return m
    pts = shape_points(kind if kind != 'hexagon' else 'polygon', 6 if kind == 'hexagon' else sides, 0.45, rot)
    poly = np.array([[int((w / 2 + x * R) * 16), int((h / 2 + y * R) * 16)] for x, y in pts], np.int32)
    cv2.fillPoly(m, [poly], 1.0, cv2.LINE_AA, shift=4)
    return m


@transition('circle', 'Kreis (Iris)', {'softness': 0.02})
def circle(A, B, p, prm, ctx):
    h, w = A.shape[:2]
    m = _shape_mask(h, w, 'circle', p)
    s = prm.get('softness', 0.02) * min(w, h)
    if s > 0.5:
        m = gauss(m, s)
    return mix(A, B, m[..., None])


@transition('shape', 'Form-Maske', {'shape': 'star', 'rotate': 90.0, 'softness': 0.01})
def shape_t(A, B, p, prm, ctx):
    h, w = A.shape[:2]
    m = _shape_mask(h, w, prm.get('shape', 'star'), p, 5, prm.get('rotate', 90.0) * p)
    s = prm.get('softness', 0.01) * min(w, h)
    if s > 0.5:
        m = gauss(m, s)
    return mix(A, B, m[..., None])


@transition('clock', 'Uhr-Wischen')
def clock(A, B, p, prm, ctx):
    h, w = A.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32) - w / 2, np.arange(h, dtype=np.float32) - h / 2)
    ang = (np.arctan2(gx, -gy) / (2 * math.pi)) % 1.0
    m = np.clip((p - ang) * 40 + 0.5, 0, 1)[..., None]
    return mix(A, B, m)


@transition('blinds', 'Jalousie', {'count': 8, 'direction': 'vertical'})
def blinds(A, B, p, prm, ctx):
    h, w = A.shape[:2]
    n = int(prm.get('count', 8))
    vert = prm.get('direction', 'vertical') == 'vertical'
    coord = np.arange(w if vert else h, dtype=np.float32)
    L = (w if vert else h) / n
    f = (coord % L) / L
    m = np.clip((p - f) * 24 + 0.5, 0, 1).astype(np.float32)
    m = m[None, :, None] if vert else m[:, None, None]
    return mix(A, B, m)


@transition('shake', 'Wackel-Schnitt', {'amount': 40.0, 'rotation': 4.0})
def shake_t(A, B, p, prm, ctx):
    from .noise import hash01
    k = int(p * 12)
    amp = prm.get('amount', 40.0) * ctx.get('px', 1.0) * (1 - abs(p - 0.5) * 2) ** 0.7
    dx = (hash01(3, k, 1) * 2 - 1) * amp
    dy = (hash01(3, k, 2) * 2 - 1) * amp
    r = (hash01(3, k, 3) * 2 - 1) * prm.get('rotation', 4.0) * (1 - abs(p - 0.5) * 2)
    base = A if p < 0.5 else B
    out = _scale_about(base, 1.08, ctx, rot=r, dx=dx, dy=dy)
    return directional(out, abs(dx) * 0.6, 0.0) if abs(dx) > 2 else out


@transition('glitch', 'Glitch', {'intensity': 0.9})
def glitch_t(A, B, p, prm, ctx):
    base = A if p < 0.5 else B
    it = prm.get('intensity', 0.9) * (1 - abs(p - 0.5) * 2) ** 0.5
    c = dict(ctx, t=p * 2.0)
    return glitch_fx(base, {'intensity': it, 'slices': 18, 'shift': 120.0, 'rgb_shift': 24.0, 'blocks': 0.5, 'rate': 24.0, 'seed': 7}, c)


@transition('rgb', 'RGB-Wechsel', {'distance': 60.0})
def rgb_t(A, B, p, prm, ctx):
    out = np.empty_like(A)
    d = prm.get('distance', 60.0) * ctx.get('px', 1.0)
    h, w = A.shape[:2]
    for ch, delay in ((0, 0.0), (1, 0.15), (2, 0.3)):
        u = float(np.clip((p - delay) / 0.7, 0, 1))
        sh = (1 - abs(u - 0.5) * 2) * d * (1 if ch != 1 else -1)
        src = A if u < 0.5 else B
        M = np.float32([[1, 0, sh], [0, 1, 0]])
        out[..., ch] = cv2.warpAffine(np.ascontiguousarray(src[..., ch]), M, (w, h), borderMode=cv2.BORDER_REFLECT)
    out[..., 3] = (A if p < 0.5 else B)[..., 3]
    return out


@transition('warp', 'Verzerren', {'angle': 220.0})
def warp_t(A, B, p, prm, ctx):
    k = 1 - abs(p - 0.5) * 2
    ang = prm.get('angle', 220.0) * k * k * (1 if p < 0.5 else -1)
    img = mix(A, B, float(np.clip((p - 0.4) / 0.2, 0, 1)))
    return twirl_fx(img, {'center': [0.5, 0.5], 'radius': 0.9, 'angle': ang}, ctx)


@transition('tile', 'Kacheln', {'rows': 4, 'cols': 3, 'mode': 'flip'})
def tile_t(A, B, p, prm, ctx):
    h, w = A.shape[:2]
    R, C = int(prm.get('rows', 4)), int(prm.get('cols', 3))
    th, tw = h / R, w / C
    out = np.zeros_like(A)
    for r in range(R):
        for c in range(C):
            i = r * C + c
            delay = (r + c) / max(R + C - 2, 1) * 0.5
            u = float(np.clip((p - delay) / 0.5, 0, 1))
            y0, y1 = int(round(r * th)), int(round((r + 1) * th))
            x0, x1 = int(round(c * tw)), int(round((c + 1) * tw))
            src = A if u < 0.5 else B
            tile = np.ascontiguousarray(src[y0:y1, x0:x1])
            sx = abs(math.cos(u * math.pi)) if prm.get('mode', 'flip') == 'flip' else 1.0
            sc = 1.0 if prm.get('mode', 'flip') == 'flip' else 0.3 + 0.7 * abs(math.cos(u * math.pi))
            place(out, tile, (x0 + x1) / 2, (y0 + y1) / 2, 0.0, sc, max(sx, 0.02), 1.0, 1.0)
    return out


@transition('luma', 'Helligkeits-Blende', {'softness': 0.2, 'invert': False})
def luma_t(A, B, p, prm, ctx):
    a = np.clip(A[..., :3] / np.maximum(A[..., 3:4], 1e-4), 0, 1)
    L = gauss(luma(a), 3.0 * ctx.get('px', 1.0))
    if prm.get('invert'):
        L = 1 - L
    s = max(prm.get('softness', 0.2), 1e-3)
    m = np.clip((p * (1 + s) - L) / s, 0, 1)[..., None]
    return mix(A, B, m)


@transition('pixelate', 'Verpixeln', {'size': 60.0})
def pixelate_t(A, B, p, prm, ctx):
    from .effects.stylize import pixelate
    k = 1 - abs(p - 0.5) * 2
    base = mix(A, B, float(np.clip((p - 0.45) / 0.1, 0, 1)))
    return pixelate(base, {'size': max(1.0, prm.get('size', 60.0) * k * k)}, ctx) if k > 0.02 else base


@transition('stretch', 'Strecken', {'amount': 3.0, 'direction': 'horizontal'})
def stretch_t(A, B, p, prm, ctx):
    h, w = A.shape[:2]
    a = prm.get('amount', 3.0)
    horiz = prm.get('direction', 'horizontal') == 'horizontal'
    if p < 0.5:
        u = (p * 2) ** 2
        s = 1 + (a - 1) * u
        img = A
    else:
        u = (1 - (p * 2 - 1)) ** 2
        s = 1 + (a - 1) * u
        img = B
    M = np.float32([[s if horiz else 1, 0, (w / 2) * (1 - (s if horiz else 1))], [0, 1 if horiz else s, (h / 2) * (1 - (1 if horiz else s))]])
    out = _affine(img, M, ctx)
    return directional(out, (s - 1) * 6 * ctx.get('px', 1.0), 0.0 if horiz else 90.0)


@transition('morph', 'Morph (Fluss)', {'strength': 1.0}, desc='verformt das letzte Bild von A in das erste von B (optischer Fluss)')
def morph(A, B, p, prm, ctx):
    from .media import flows, flow_interpolate
    a8 = (np.clip(A[..., :3], 0, 1) * 255).astype(np.uint8)
    b8 = (np.clip(B[..., :3], 0, 1) * 255).astype(np.uint8)
    key = ctx.get('morph_key')
    cache = ctx.setdefault('_morph_cache', {})
    fl = cache.get(key) if key else None
    if fl is None:
        fl = flows(a8, b8, 480)
        if key:
            cache.clear()
            cache[key] = fl
    mid = flow_interpolate(a8, b8, float(p), fl).astype(np.float32) / 255.0
    alpha = mix(A[..., 3:4], B[..., 3:4], p)
    return np.concatenate([mid * alpha, alpha], axis=2)


@transition('cube', '3D-Würfel', {'direction': 'left', 'zoom_out': 0.12, 'light': 0.35, 'blur': 0.5},
            desc='Bild dreht sich als Würfel weiter (links/rechts/hoch/runter), mit Bewegungsunschärfe')
def cube_t(A, B, p, prm, ctx):
    from . import obj3d
    d = prm.get('direction', 'left')
    if d not in obj3d.CUBE_DIRS:
        d = 'left'
    zo = float(np.clip(float(prm.get('zoom_out', 0.12)), 0.0, 1.0))
    li = float(np.clip(float(prm.get('light', 0.35)), 0.0, 1.0))
    blur = float(np.clip(float(prm.get('blur', 0.5)), 0.0, 1.0))
    p_a = p_b = None
    if blur > 0 and prm.get('_dp_lin'):                    # Verschlusszeit als Anteil eines Bildes
        pl, dpl = prm['_p_lin'], prm['_dp_lin'] * blur
        p_a, p_b = (float(np.clip(anim.ease(prm['_curve'], float(np.clip(pl + s * dpl / 2, 0, 1))), 0, 1)) for s in (-1, 1))
    return obj3d.cube_transition(A, B, p, d, zo, li, p_a=p_a, p_b=p_b)


def apply(tr, A, B, p_lin, ctx):
    """Übergang mit Kurve: p_lin = linearer Fortschritt 0..1"""
    kind = tr.get('type', 'dissolve')
    entry = REGISTRY.get(kind)
    if entry is None:
        raise KeyError('Übergang %r unbekannt' % kind)
    prm = dict(entry['params'])
    prm.update(tr.get('params') or {})
    curve = tr.get('curve', 'linear' if kind in ('whip', 'zoom_in', 'zoom_out', 'spin', 'stretch') else 'easeInOut')
    prm['_curve'] = curve
    prm['_p_lin'] = float(p_lin)
    try:
        prm['_dp_lin'] = 1.0 / max(float(tr.get('dur', 0.4)) * float(ctx.get('fps', 30.0)), 1e-3)
    except (TypeError, ValueError):
        prm['_dp_lin'] = 0.0
    try:
        p = anim.ease(curve, p_lin)
    except ValueError:                                   # kaputte Kurve (alte Projekte): gleichmäßig
        p = p_lin
    return entry['fn'](A, B, float(np.clip(p, 0, 1)), prm, ctx).astype(np.float32)


def catalog():
    return [{'type': k, 'label': v['label'], 'params': v['params'], 'desc': v['desc']} for k, v in REGISTRY.items()]
