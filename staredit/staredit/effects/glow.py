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
    P('star', 0.0, 0.0, 2.0, 'Stern-Zacken'), P('star_points', 4, 2, 24, 'Zacken'), P('ghosts', 0.0, 0.0, 1.0, 'Linsen-Reflexe'),
    P('haze', 0.0, 0.0, 2.0, 'Dunst aufhellen'), P('color', [0.92, 0.97, 1.0], label='Farbe', unit='color'), P('seed', 5, 0, 999, 'Zufall'),
    P('star_length', 2.2, 0.3, 10.0, 'Zackenlänge (x Schein)'), P('star_random', 0.0, 0.0, 1.0, 'Zacken ungleich (Länge, Stärke, Winkel)'),
    P('smoke', 0.0, 0.0, 1.0, 'Rauch im Licht (Schein und Strahlen mit Schwaden)'),
    P('smoke_scale', 240.0, 20.0, 1200.0, 'Größe der Schwaden', unit='px'), P('smoke_speed', 1.0, 0.0, 5.0, 'Tempo der Schwaden'),
    P('softness', 0.0, 0.0, 1.0, 'Weichheit (breite, verlaufende Strahlen und Zacken, weicher Kern)')],
    desc='Scheinwerfer wie auf der Bühne: greller Kern, Schein, Lichtstrahlen durch den Dunst (mit Rauchschwaden), '
         'Stern-Zacken (gleichmäßig oder als Sternfunkeln), Linsen-Reflexe')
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
    soft = float(np.clip(p.get('softness', 0.0), 0.0, 1.0))
    lens = np.zeros_like(d)                                    # Kern, Zacken, Reflexe: Linse, ohne Rauch
    if p['core'] > 0:
        lens += 1.6 * p['core'] * (1 - 0.4 * soft) * np.exp(-(d / max(1.0, 0.22 * R * (1 + 1.5 * soft))) ** 2)
    th = np.arctan2(dy, dx)
    rng = np.random.default_rng(int(p['seed']))
    if p['rays'] > 0:
        n = int(p['ray_count'])
        spread = float(p['ray_spread']) * np.pi
        base = math.radians(p['ray_dir'] + p['ray_turn'])
        ang = base + (np.linspace(-1, 1, n) * spread * (1 - 1.0 / n) if n > 1 else np.zeros(1)) + rng.uniform(-0.5, 0.5, n) * spread / max(n, 1)
        wid = rng.uniform(0.035, 0.11, n) * (0.4 + 0.6 * min(1.0, spread / np.pi) ** 0.5) * (1 + 2.0 * soft)
        stg = rng.uniform(0.45, 1.0, n)
        beam = np.zeros_like(d)
        for a, ww, ss in zip(ang, wid, stg):
            beam += ss * np.exp(-(_wrap(th - a) / ww) ** 2)
        L = max(1.0, p['ray_length'] * sw)
        radial = np.exp(-d / L) * (1 - np.exp(-(d / (0.6 * R)) ** 2))
        bm = (beam * radial).astype(np.float32) / (1 + 1.2 * soft)             # breitere Strahlen, gleiche Lichtmenge
        lay += p['rays'] * 0.55 * cv2.GaussianBlur(bm, (0, 0), 2.0 + 0.04 * sw * soft)
    if p['star'] > 0:
        k = int(p['star_points'])
        rr = float(p.get('star_random', 0.0))
        SL = float(p.get('star_length', 2.2))
        srng = np.random.default_rng(int(p['seed']) + 7)
        st = np.zeros_like(d)
        for j in range(k):
            a = j * 2 * np.pi / k + rr * srng.uniform(-0.5, 0.5) * 2 * np.pi / k   # 4 Zacken = Kreuz
            ln = SL * (1 - rr * srng.uniform(0.0, 0.8))
            sg = 1 - rr * srng.uniform(0.0, 0.7)
            perp = np.abs(d * np.sin(th - a))
            along = np.cos(th - a) > 0
            wid = 1.1 * (1 - 0.4 * rr) + 0.004 * d * rr                          # Funkeln: zur Spitze hin weicher
            st += sg * along * np.exp(-(perp / wid) ** 2) * np.exp(-d / (ln * R))
        if rr > 0 or soft > 0:
            st = cv2.GaussianBlur(st.astype(np.float32), (0, 0), 0.6 + 0.6 * R * soft)
        lens += p['star'] * 1.2 * st
    if p['ghosts'] > 0:
        mx, my = sw / 2.0, sh / 2.0
        for q, rr, a in ((-0.45, 0.35, 0.22), (-0.8, 0.22, 0.3), (-1.15, 0.5, 0.12), (0.35, 0.15, 0.18)):
            gx, gy = mx + (cx - mx) * q, my + (cy - my) * q
            gr = max(2.0, R * rr * 1.6)
            dg = np.sqrt((x - gx) ** 2 + (y - gy) ** 2)
            ring = np.clip(1 - np.abs(dg - gr * 0.85) / max(gr * 0.18, 1), 0, 1)
            lens += p['ghosts'] * a * (np.clip(1 - dg / gr, 0, 1) ** 0.5 * 0.6 + ring * 0.8)
    sm = float(p.get('smoke', 0.0))
    if sm > 0:                                                 # Licht im Rauch: Schein und Strahlen mit Schwaden
        tt = float(ctx.get('t', 0.0)) * float(p.get('smoke_speed', 1.0))
        sc = max(4.0, _px(ctx, p.get('smoke_scale', 90.0)) / 2.0)
        f = noise.field(sh, sw, sc, tt * 0.35, 3, seed=int(p['seed']) + 101, step=4,
                        offset=(tt * sc * 0.15, -tt * sc * 0.45))
        f = cv2.GaussianBlur(f.astype(np.float32), (0, 0), max(0.8, sc * 0.04))
        z = (f - float(f.mean())) / (float(f.std()) + 1e-6)
        tex = np.clip(1.0 + 0.45 * z, 0.12, 2.0)
        k = sm * np.clip(d / (1.5 * R), 0.0, 1.0)              # am Kern kein Rauch-Loch
        lay = lay * (1.0 - k + k * tex)
    lay = cv2.resize((lay + lens).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    out = screen(rgb, lay[..., None] * np.array(p['color'], np.float32) * it)
    if p['haze'] > 0:
        near = cv2.resize(np.exp(-(d / (3.5 * R)) ** 2).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
        out = np.clip(out + rgb * near * p['haze'] * it, 0, 1)
    return out


@register('smoke', 'Rauch', 'glow', params=[
    P('amount', 0.6, 0.0, 3.0, 'Stärke'), P('density', 0.5, 0.0, 1.0, 'Dichte (Anteil mit Schwaden)'),
    P('scale', 260.0, 20.0, 2000.0, 'Größe der Schwaden', unit='px'), P('speed', 1.0, 0.0, 10.0, 'Tempo'),
    P('direction', -90.0, -360.0, 360.0, 'Zugrichtung (-90 = steigt auf)', unit='°'),
    P('swirl', 0.7, 0.0, 2.0, 'Verwirbelung'), P('detail', 0.35, 0.0, 1.0, 'feine Fasern'),
    P('ambient', 0.06, 0.0, 1.0, 'Grundlicht'), P('lit', 1.5, 0.0, 6.0, 'vom Licht im Bild angestrahlt'),
    P('light_radius', 90.0, 5.0, 1000.0, 'Streuweite des Lichts', unit='px'),
    P('threshold', 0.0, 0.0, 0.95, 'nur Licht über dieser Helligkeit strahlt den Rauch an'),
    P('floor', 0.0, 0.0, 3.0, 'Bodennebel'), P('floor_height', 0.3, 0.02, 1.0, 'Höhe des Bodennebels'),
    P('color', [0.9, 0.95, 1.0], label='Farbe', unit='color'), P('seed', 1, 0, 999, 'Zufall')],
    desc='Bühnenrauch: verwirbelte, langsam ziehende Schwaden, die vom Licht im Bild angestrahlt werden (hell um '
         'Scheinwerfer und Strahlen, dunkel im Schatten), optional Bodennebel. Unter eine Person gelegt = Rauch hinten, '
         'darüber mit wenig Stärke = Rauch vorn.')
def smoke(rgb, p, ctx):
    """Rauch auf Viertelgröße: Rauschfeld (fbm) mit Verwirbelung (Koordinaten über zwei langsame Felder verschoben),
    zieht in `direction`. Beleuchtung = Grundlicht + weichgezeichnete Helligkeit des Bildes (Licht streut im Rauch)."""
    h, w = rgb.shape[:2]
    a = float(p['amount'])
    if a <= 0:
        return rgb
    sw, sh = max(16, w // 4), max(16, h // 4)
    t = float(ctx.get('t', 0.0)) * float(p['speed'])
    sc = max(4.0, _px(ctx, p['scale']) / 4.0)
    seed = int(p['seed'])
    ang = math.radians(float(p['direction']))
    run = t * sc * 0.35                                         # Zug: Strukturen wandern je Sekunde ~ein Drittel ihrer Größe
    off = (-math.cos(ang) * run, -math.sin(ang) * run)
    base = noise.field(sh, sw, sc, t * 0.10, 4, seed=seed, step=2, offset=off)
    sw2 = float(p['swirl'])
    if sw2 > 0:
        u = noise.field(sh, sw, sc * 1.7, t * 0.07, 2, seed=seed + 11, step=4, offset=(off[0] * 0.5, off[1] * 0.5))
        v = noise.field(sh, sw, sc * 1.7, t * 0.07 + 5.3, 2, seed=seed + 23, step=4, offset=(off[0] * 0.5, off[1] * 0.5))
        gx, gy = np.meshgrid(np.arange(sw, dtype=np.float32), np.arange(sh, dtype=np.float32))
        k = sc * sw2 * 2.2
        base = cv2.remap(base, gx + u * k, gy + v * k, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    z = base / 0.16                                             # ~Standardabweichung des fbm-Felds
    s = np.clip(0.5 + 0.32 * (z + 2.4 * (float(p['density']) - 0.5)), 0.0, 1.0) ** 1.6
    if p['detail'] > 0:                                         # feine Fasern in den Schwaden
        fine = noise.field(sh, sw, sc * 0.22, t * 0.25, 3, seed=seed + 41, step=1, offset=(off[0] * 1.3, off[1] * 1.3))
        s = s * np.clip(1.0 + float(p['detail']) * fine / 0.16 * 0.45, 0.2, 1.8)
    if p['floor'] > 0:
        yy = np.linspace(0, 1, sh, dtype=np.float32)[:, None]
        fh = max(0.02, float(p['floor_height']))
        s = s * (1.0 + float(p['floor']) * np.clip((yy - (1 - fh)) / fh, 0, 1) ** 1.3)
    L = cv2.resize(np.ascontiguousarray(luma(rgb)), (sw, sh), interpolation=cv2.INTER_AREA)
    thr = float(p.get('threshold', 0.0))
    if thr > 0:
        L = np.clip((L - thr) / (1.0 - thr), 0.0, 1.0)
    r = max(1.0, _px(ctx, p['light_radius']) / 4.0)
    illum = float(p['ambient']) + float(p['lit']) * (0.55 * gauss(L, r) + 0.45 * gauss(L, r * 3.0))
    S = (0.85 * (1.0 - np.exp(-a * s * illum))).astype(np.float32)   # weich sättigen: Schwaden bleiben auch am Licht sichtbar
    S = cv2.resize(cv2.GaussianBlur(S, (0, 0), 0.8), (w, h), interpolation=cv2.INTER_CUBIC)
    return screen(rgb, np.clip(S, 0, 1)[..., None] * np.array(p['color'], np.float32))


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


@register('rim_light', 'Kantenlicht', 'glow', kind='spatial', params=[
    P('intensity', 0.8, 0.0, 3.0, 'Stärke'), P('width', 5.0, 0.5, 60.0, 'Breite', unit='px je 1000 px'),
    P('source', [0.5, 0.2], label='Lichtquelle (Lage im Bild)'), P('spread', 0.25, 0.0, 2.0, 'Umgreifen (0 = nur die Lichtseite)'),
    P('depth', 1.0, 0.2, 4.0, 'Tiefe ins Motiv'), P('texture', 0.5, 0.0, 1.0, 'Stoff/Haut mitnehmen'),
    P('color', [0.95, 0.98, 1.0], label='Farbe')],
    desc='Gegenlicht auf der Kante einer freigestellten Ebene (Person mit Motiv-Maske): hell nur auf der Seite, die zur '
         'Lichtquelle zeigt, nach innen weich auslaufend – wie ein Scheinwerfer hinter der Person statt eines Umrisses')
def rim_light(rgba, p, ctx):
    a = rgba[..., 3]
    amt = float(p['intensity'])
    if amt <= 0 or float(a.max()) < 0.01 or float(a.min()) > 0.99:
        return rgba
    H, W = a.shape
    wpx = max(0.6, float(p['width']) * W / 1000.0)
    a32 = np.ascontiguousarray(a, np.float32)
    inner = np.clip(a32 - cv2.GaussianBlur(a32, (0, 0), wpx * float(p['depth'])), 0.0, 1.0)
    rim = np.clip(inner * 2.5, 0.0, 1.0) * a32
    sm = cv2.GaussianBlur(a32, (0, 0), wpx * 1.5)
    gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3)
    gn = np.sqrt(gx * gx + gy * gy) + 1e-6
    nx, ny = -gx / gn, -gy / gn                               # Kantennormale nach außen
    src = p['source']
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    lx, ly = float(src[0]) * W - xx, float(src[1]) * H - yy
    ln = np.sqrt(lx * lx + ly * ly) + 1e-6
    sp = float(p['spread'])
    facing = np.clip((nx * lx / ln + ny * ly / ln + sp) / (1.0 + sp), 0.0, 1.0) ** 1.5
    lit = rim * facing
    tx = float(p['texture'])
    if tx > 0:                                                # Stoffstruktur/Haut bleibt sichtbar (kein flacher Strich)
        L = luma(rgba[..., :3]) / np.maximum(a32, 1e-3)
        L = cv2.GaussianBlur(np.ascontiguousarray(L, np.float32), (0, 0), 1.0)
        lit = lit * ((1.0 - tx) + tx * np.clip(0.35 + 1.6 * L, 0.0, 1.5))
    out = rgba.copy()
    col = np.asarray(p['color'], np.float32)[:3]
    add = (amt * lit)[..., None] * col
    out[..., :3] = rgba[..., :3] + add * (1.0 - np.clip(rgba[..., :3] / np.maximum(a32[..., None], 1e-3), 0, 1) * 0.6)
    out[..., :3] = np.minimum(out[..., :3], a32[..., None])  # vormultipliziert: nie heller als die Deckkraft
    return out
