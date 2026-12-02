"""Text-Ebenen (Schrift, Größe, Fett, Laufweite, Ausrichtung, Farbe/Verlauf, Kontur, Schatten, Leuchten) mit
Buchstaben-Animationen (fade, slide, drop, pop, scale, rotate, swing, bounce, reveal, typewriter, blur, tracking)
und erzeugte Formen (Sticker: Stern, Herz, Funkeln, Kreis, Raute, Vieleck)."""
import functools
import math
import os
import subprocess

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

from . import anim
from .effects.stylize import shape_points

TEXT_ANIMS = ['none', 'fade', 'slide', 'drop', 'slide_left', 'slide_right', 'pop', 'scale', 'rotate', 'swing', 'bounce', 'reveal',
              'typewriter', 'blur', 'tracking']
HERE = os.path.dirname(os.path.abspath(__file__))
_TOOLKIT_FONTS = os.path.join(HERE, '..', '..', 'edit-toolkit')


@functools.lru_cache(maxsize=64)
def find_font(family='Inter', bold=False, italic=False):
    """Schriftdatei zu einem Namen (Datei-Pfad, Schriften aus edit-toolkit oder fontconfig)"""
    if family and os.path.exists(family):
        return family
    for f in os.listdir(_TOOLKIT_FONTS) if os.path.isdir(_TOOLKIT_FONTS) else []:
        stem = os.path.splitext(f)[0].lower()
        if f.lower().endswith(('.ttf', '.otf')) and family and family.lower().replace(' ', '') in stem.replace('-', '').replace('_', ''):
            if bold and '600' not in stem and 'bold' not in stem:
                continue
            return os.path.join(_TOOLKIT_FONTS, f)
    style = []
    if bold:
        style.append('Bold')
    if italic:
        style.append('Italic')
    pat = (family or 'sans') + (':style=' + ' '.join(style) if style else '')
    try:
        path = subprocess.run(['fc-match', '-f', '%{file}', pat], capture_output=True, text=True, timeout=5).stdout.strip()
        if path and os.path.exists(path):
            return path
    except Exception:
        pass
    for p in ('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):
        if os.path.exists(p):
            return p
    raise FileNotFoundError('keine Schrift gefunden für %r' % family)


@functools.lru_cache(maxsize=32)
def _font(path, size):
    return ImageFont.truetype(path, max(4, int(round(size))))


@functools.lru_cache(maxsize=4096)
def _glyph(path, size, ch, stroke):
    """Masken eines Zeichens: (Füllung, Füllung+Kontur) als float32, Versatz (x, y) zum Zeichenursprung"""
    font = _font(path, size)
    st = int(round(stroke))
    l, t, r, b = font.getbbox(ch, stroke_width=st)
    w, h = max(1, r - l + 4), max(1, b - t + 4)
    full = Image.new('L', (w, h), 0)
    ImageDraw.Draw(full).text((2 - l, 2 - t), ch, font=font, fill=255, stroke_width=st, stroke_fill=255)
    fill = Image.new('L', (w, h), 0)
    ImageDraw.Draw(fill).text((2 - l, 2 - t), ch, font=font, fill=255)
    return np.asarray(fill, np.float32) / 255.0, np.asarray(full, np.float32) / 255.0, (l - 2, t - 2)


def _paste(dst, src, x, y, alpha=1.0, mode='over'):
    H, W = dst.shape[:2]
    h, w = src.shape[:2]
    x0, y0 = int(round(x)), int(round(y))
    ax, ay = max(0, x0), max(0, y0)
    bx, by = min(W, x0 + w), min(H, y0 + h)
    if bx <= ax or by <= ay:
        return
    s = src[ay - y0:by - y0, ax - x0:bx - x0] * alpha
    d = dst[ay:by, ax:bx]
    dst[ay:by, ax:bx] = 1 - (1 - d) * (1 - s)


def _glyph_state(kind, u, size, i):
    """(dx, dy, scale, rot, alpha, blur, extra_tracking) für Fortschritt u (1 = fertig)"""
    dx = dy = rot = blur = trk = 0.0
    sc, al = 1.0, 1.0
    if kind in ('none', 'reveal', 'typewriter'):
        return dx, dy, sc, rot, al, blur, trk
    e = u
    if kind == 'fade':
        al = e
    elif kind == 'slide':
        dy, al = (1 - e) * size * 0.8, min(1.0, e * 1.5)
    elif kind == 'drop':
        dy, al = -(1 - e) * size * 0.8, min(1.0, e * 1.5)
    elif kind == 'slide_left':
        dx, al = (1 - e) * size * 1.2, min(1.0, e * 1.5)
    elif kind == 'slide_right':
        dx, al = -(1 - e) * size * 1.2, min(1.0, e * 1.5)
    elif kind == 'pop':
        sc, al = max(0.0, anim.ease('back', u)), min(1.0, u * 3)
    elif kind == 'scale':
        sc, al = 0.2 + 0.8 * e, e
    elif kind == 'rotate':
        rot, al = (1 - e) * 90.0, e
    elif kind == 'swing':
        rot, al = (1 - u) * 70.0 * math.cos(u * 3 * math.pi), min(1.0, u * 2)
    elif kind == 'bounce':
        dy, al = -(1 - anim.ease('bounce', u)) * size * 1.2, min(1.0, u * 4)
    elif kind == 'blur':
        blur, al = (1 - e) * size * 0.25, e
    elif kind == 'tracking':
        trk, al = (1 - e) * size * 0.6, e
    return dx, dy, sc, rot, al, blur, trk


def _progress(cfg, t, i, n, total_dur, out=False):
    kind = cfg.get('type', 'none')
    if kind == 'none':
        return 1.0
    dur = max(cfg.get('dur', 0.5), 1e-3)
    st = cfg.get('stagger', 0.03)
    if out:
        j = i
        start = total_dur - dur - st * (n - 1) + st * j
        u = (t - start) / dur
        return 1.0 - anim.ease(cfg.get('curve', 'easeIn'), u)
    u = (t - st * i) / dur
    if kind == 'typewriter':
        return 1.0 if t >= st * i else 0.0
    return anim.ease(cfg.get('curve', 'easeOut'), u)


def _color_field(spec, x0, y0, x1, y1, H, W):
    g = spec.get('gradient')
    if not g:
        return np.array(spec.get('color', [1, 1, 1]), np.float32)
    cols = [np.array(c, np.float32) for c in g.get('colors', [[1, 0.4, 0.7], [0.4, 0.6, 1]])]
    a = math.radians(g.get('angle', 0.0))
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(abs((x1 - x0) / 2 * math.cos(a)) + abs((y1 - y0) / 2 * math.sin(a)), 1)
    u = np.clip(((gx - cx) * math.cos(a) + (gy - cy) * math.sin(a)) / half * 0.5 + 0.5, 0, 1)
    n = len(cols) - 1
    pos = u * n
    k = np.clip(np.floor(pos).astype(int), 0, max(n - 1, 0))
    f = (pos - k)[..., None]
    stack = np.stack(cols)
    return stack[k] * (1 - f) + stack[np.minimum(k + 1, n)] * f


def render_text(spec, t, clip_dur, W, H, px=1.0):
    """Textebene als vormultipliziertes RGBA (H, W, 4) float32; Text mittig, Lage über die Clip-Transformation"""
    text = str(anim.value(spec.get('text', ''), t))
    size = float(anim.value(spec.get('size', 96), t)) * px
    path = find_font(spec.get('font', 'Inter'), bool(spec.get('bold', True)), bool(spec.get('italic', False)))
    stroke = float(anim.value(spec.get('stroke', 0.0), t)) * px
    track = float(anim.value(spec.get('tracking', 0.0), t)) * px
    lines = text.split('\n')
    font = _font(path, size)
    asc, desc = font.getmetrics()
    lh = (asc + desc) * float(spec.get('line_spacing', 1.15))
    n_total = sum(len(l) for l in lines)
    ain, aout = spec.get('anim_in', {}) or {}, spec.get('anim_out', {}) or {}
    # Layout: Zeichen-Positionen
    glyphs = []
    idx = 0
    widths = []
    for li, line in enumerate(lines):
        x = 0.0
        row = []
        for ch in line:
            u_in = _progress(ain, t, idx, n_total, clip_dur)
            u_out = _progress(aout, t, idx, n_total, clip_dur, out=True) if aout.get('type', 'none') != 'none' else 1.0
            s_in = _glyph_state(ain.get('type', 'none'), u_in, size, idx)
            s_out = _glyph_state(aout.get('type', 'none'), u_out, size, idx)
            extra = s_in[6] + s_out[6]
            row.append((ch, x, li, idx, u_in, u_out, s_in, s_out))
            x += font.getlength(ch) + track + extra
            idx += 1
        widths.append(max(0.0, x - track))
        glyphs.append(row)
    block_w = max(widths) if widths else 0
    block_h = lh * len(lines)
    x_base, y_base = W / 2 - block_w / 2, H / 2 - block_h / 2
    fillm = np.zeros((H, W), np.float32)
    fullm = np.zeros((H, W), np.float32)
    align = spec.get('align', 'center')
    for li, row in enumerate(glyphs):
        lw = widths[li]
        off = {'left': 0.0, 'right': block_w - lw}.get(align, (block_w - lw) / 2)
        for ch, x, _, i, u_in, u_out, s_in, s_out in row:
            if ch == ' ':
                continue
            if ain.get('type') == 'typewriter' and u_in <= 0:
                continue
            fm, am, (gx0, gy0) = _glyph(path, round(size, 1), ch, round(stroke, 1))
            dx = s_in[0] + s_out[0]
            dy = s_in[1] + s_out[1]
            sc = s_in[2] * s_out[2]
            rot = s_in[3] + s_out[3]
            al = s_in[4] * s_out[4]
            bl = s_in[5] + s_out[5]
            if al <= 0.002 or sc <= 0.01:
                continue
            ox = x_base + off + x + gx0 + dx
            oy = y_base + li * lh + gy0 + dy
            if sc != 1.0 or rot != 0.0 or bl > 0.3:
                h0, w0 = am.shape
                pad = int(max(h0, w0) * (sc * 0.75 + 0.3) + bl * 3)
                big_f = np.zeros((h0 + 2 * pad, w0 + 2 * pad), np.float32)
                big_a = np.zeros_like(big_f)
                big_f[pad:pad + h0, pad:pad + w0] = fm
                big_a[pad:pad + h0, pad:pad + w0] = am
                c = (pad + w0 / 2, pad + h0 / 2)
                M = cv2.getRotationMatrix2D(c, -rot, sc)
                big_f = cv2.warpAffine(big_f, M, big_f.shape[::-1], flags=cv2.INTER_LINEAR)
                big_a = cv2.warpAffine(big_a, M, big_a.shape[::-1], flags=cv2.INTER_LINEAR)
                if bl > 0.3:
                    big_f = cv2.GaussianBlur(big_f, (0, 0), bl)
                    big_a = cv2.GaussianBlur(big_a, (0, 0), bl)
                fm, am, ox, oy = big_f, big_a, ox - pad, oy - pad
            _paste(fillm, fm, ox, oy, al)
            _paste(fullm, am, ox, oy, al)
    if ain.get('type') == 'reveal' or aout.get('type') == 'reveal':
        u = 1.0
        if ain.get('type') == 'reveal':
            u = min(u, anim.ease(ain.get('curve', 'easeOut'), t / max(ain.get('dur', 0.6), 1e-3)))
        if aout.get('type') == 'reveal':
            u = min(u, 1 - anim.ease(aout.get('curve', 'easeIn'), (t - (clip_dur - aout.get('dur', 0.5))) / max(aout.get('dur', 0.5), 1e-3)))
        edge = x_base + block_w * u
        ramp = np.clip((edge - np.arange(W, dtype=np.float32)) / max(size * 0.3, 1), 0, 1)[None, :]
        fillm *= ramp
        fullm *= ramp
    col = _color_field(spec, x_base, y_base, x_base + block_w, y_base + block_h, H, W)
    stroke_col = np.array(spec.get('stroke_color', [0, 0, 0]), np.float32)
    rgb = col * fillm[..., None] + stroke_col * np.clip(fullm - fillm, 0, 1)[..., None]
    out = np.zeros((H, W, 4), np.float32)
    out[..., :3] = rgb
    out[..., 3] = fullm
    gl = spec.get('glow') or {}
    if gl.get('on'):
        r = float(anim.value(gl.get('radius', 18), t)) * px
        g = cv2.GaussianBlur(fullm, (0, 0), max(r, 0.5)) * float(anim.value(gl.get('strength', 0.6), t))
        gcol = np.array(gl.get('color', [1, 1, 1]), np.float32)
        ga = np.clip(g, 0, 1)
        under = np.zeros_like(out)
        under[..., :3] = gcol * ga[..., None]
        under[..., 3] = ga
        out = out + under * (1 - out[..., 3:4])
    sh = spec.get('shadow') or {}
    if sh.get('on'):
        M = np.float32([[1, 0, sh.get('dx', 4) * px], [0, 1, sh.get('dy', 4) * px]])
        s = cv2.warpAffine(fullm, M, (W, H))
        if sh.get('blur', 6) > 0:
            s = cv2.GaussianBlur(s, (0, 0), max(0.5, sh.get('blur', 6) * px))
        s = s * float(sh.get('opacity', 0.6))
        under = np.zeros_like(out)
        under[..., :3] = np.array(sh.get('color', [0, 0, 0]), np.float32) * s[..., None]
        under[..., 3] = s
        out = out + under * (1 - out[..., 3:4])
    return out


def render_shape(spec, t, W, H, px=1.0):
    """erzeugte Form (Sticker) mittig, als vormultipliziertes RGBA"""
    kind = spec.get('type', 'star')
    size = float(anim.value(spec.get('size', 0.3), t)) * min(W, H)
    pts = shape_points(kind, int(spec.get('points', 5)), float(spec.get('inner', 0.45)), 0.0)
    poly = np.array([[int((W / 2 + x * size / 2) * 16), int((H / 2 + y * size / 2) * 16)] for x, y in pts], np.int32)
    fill = np.zeros((H, W), np.float32)
    cv2.fillPoly(fill, [poly], 1.0, cv2.LINE_AA, shift=4)
    col = np.array(anim.value(spec.get('fill', [1, 0.85, 0.3]), t), np.float32)
    out = np.zeros((H, W, 4), np.float32)
    st = float(anim.value(spec.get('stroke', 0.0), t)) * px
    if st > 0:
        edge = np.zeros((H, W), np.float32)
        cv2.polylines(edge, [poly], True, 1.0, max(1, int(st)), cv2.LINE_AA, shift=4)
        scol = np.array(spec.get('stroke_color', [1, 1, 1]), np.float32)
        a = np.clip(fill + edge, 0, 1)
        out[..., :3] = col * (fill * (1 - edge))[..., None] + scol * edge[..., None]
        out[..., 3] = a
    else:
        out[..., :3] = col * fill[..., None]
        out[..., 3] = fill
    g = float(anim.value(spec.get('glow', 0.0), t))
    if g > 0:
        ga = np.clip(cv2.GaussianBlur(out[..., 3], (0, 0), max(1.0, size * 0.08)) * g, 0, 1)
        under = np.zeros_like(out)
        under[..., :3] = col * ga[..., None]
        under[..., 3] = ga
        out = out + under * (1 - out[..., 3:4])
    return out
