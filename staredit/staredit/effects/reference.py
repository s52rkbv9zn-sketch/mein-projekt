"""Vorlagen-Effekte: die Bausteine des Vorlagen-Nachbaus als ganz normale Effekte mit Keyframes.

Der Nachbau (staredit/reconstruct.py) legt sie auf eigene Effekt-Ebenen über die Clips, je Szene ein Block:
  Vorlage · Kamera          ref_camera   Zoom, Drehung, Verschiebung je Bild mit echter Bewegungsunschärfe
  Vorlage · Balken          ref_bars, ref_strips   schwarze Balken / geteilte Bilder, 3D-Streifen
  Vorlage · Unschärfe       ref_blur     Unschärfe je Richtung und nach Art (Wisch/Zoom/Drehung/Spirale/weich)
  Vorlage · Glitch          ref_echo, ref_glitch, ref_rgb, ref_flat, ref_flash   Zoom-Echo, Streifen, Welle, Teilung,
                                                                                RGB-Versatz, Auflösen, Blitz
  Vorlage · Licht & Farbe   ref_tone     Tonkurve (5 Helligkeitsstufen) und Farbe je Bild
Alle Werte sind Parameter mit Keyframes: in der Timeline sichtbar, im Graph-Editor änderbar, als Preset speicherbar.
Ein Effekt kann auch auf jeder eigenen Effekt-Ebene oder jedem Clip benutzt werden.

Gemeinsamer Zustand eines Bildes (ctx['frame_shared']): die Kamera merkt sich die Schärfe des unverwischten Bildes
('ref_sharp0'), die Balken ihr Raster ('ref_grid') – die Unschärfe misst danach nur im Bildinhalt und ergänzt nur,
was die Bewegungsunschärfe nicht schon liefert.
"""
import numpy as np
import cv2

from .base import register, P
from .. import noise
from .smear import smear, KINDS
from ..analysis.transfer import sharp_xy, frame_tone
from ..analysis import glitch as glitch_mod

SW = 256                                   # Messbreite (wie die Vorlagen-Analyse)


def _sim(dx, dy, z, rot, h):
    """Ähnlichkeitsabbildung um die Bildmitte in normierten Koordinaten (Breite 1, Höhe h)"""
    c = np.array([0.5, h / 2])
    a = np.radians(rot)
    R = z * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    M = np.eye(3)
    M[:2, :2] = R
    M[:2, 2] = c + np.array([dx, dy]) - R @ c
    return M


def cam_matrix(p, h):
    M = _sim(float(p['x']), float(p['y']), float(p['zoom']), float(p['rotation']), h)
    k = float(p.get('cover', 1.0))
    if abs(k - 1.0) > 1e-9:
        M = M @ _sim(0.0, 0.0, k, 0.0, h)
    return M


def _px(M, W):
    Pm = np.diag([float(W), float(W), 1.0])
    return (Pm @ M @ np.linalg.inv(Pm))[:2].astype(np.float32)


def _warp(img, M, W, H, wrap=False):
    return cv2.warpAffine(img, _px(M, W), (W, H), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_WRAP if wrap else cv2.BORDER_REPLICATE)


def _wrap_warp(img, M, d, W, H, key=0.0, mix=1.0):
    """Randumbruch im sichtbaren Bild: erst Zoom/Drehung/Randschutz (Rand wie sonst), dann die Verschiebung d
    (Bildbreiten) mit Umbruch – was oben hinausläuft, kommt unten wieder herein, unabhängig vom Randschutz-Zoom.
    key > 0: vom wieder hereinkommenden Teil bleiben nur die hellen Stellen, dazwischen das normale (nicht
    umgebrochene) Bild – keine harte Kante, keine Doppel-Kopie. mix < 1: Umbruch nur teilweise (weich aus-/einblenden)."""
    M0 = np.array(M, np.float64).copy()
    M0[:2, 2] -= d
    base = _warp(img, M0, W, H)
    tx, ty = float(d[0]) * W, float(d[1]) * W
    T = np.float32([[1, 0, tx], [0, 1, ty]])
    out = cv2.warpAffine(base, T, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    mix = float(np.clip(mix, 0.0, 1.0))
    if (key > 0 or mix < 1.0) and (abs(tx) >= 0.5 or abs(ty) >= 0.5):
        yy = np.arange(H, dtype=np.float32) - ty                 # Herkunftszeile/-spalte vor dem Umbruch
        xx = np.arange(W, dtype=np.float32) - tx
        wy = ((yy < 0) | (yy >= H)).astype(np.float32)
        wx = ((xx < 0) | (xx >= W)).astype(np.float32)
        wrapped = np.maximum(wy[:, None], wx[None, :])          # 1 = kommt über den Rand wieder herein
        if wrapped.any():
            L = 0.299 * out[..., 0] + 0.587 * out[..., 1] + 0.114 * out[..., 2]
            k = np.clip((L - 0.55) / 0.3, 0.0, 1.0)            # nur die hellsten Stellen (Lichtkanten)
            k = k * k * (3 - 2 * k)
            w = wrapped * mix * (1.0 - float(key) * (1.0 - k))  # Anteil des umgebrochenen Bildes
            plain = _warp(img, M, W, H)
            out = plain + (out - plain) * w[..., None]
    return out


def _drag(img, v, p, t, wrap):
    """Spalten-Nachzug: quer zur Bewegung schmale Streifen, jeder hängt der Bewegung etwas nach oder läuft vor
    (Zeitversatz je Streifen). Helle Teile ziehen dabei Treppen-Streifen, Dunkles bleibt dunkel (wie ein schneller
    Schub mit Pixel-Stretch in Edit-Apps). v = Bewegung des Bildinhalts in diesem Bild (Pixel)."""
    H, W = img.shape[:2]
    sp = float(np.hypot(v[0], v[1]))
    amp = float(p['drag']) * sp * float(p['drag_frames'])
    if amp < 1.0:
        return img
    vert = abs(v[1]) >= abs(v[0])
    n_ax = W if vert else H                                   # Streifen quer zur Bewegung
    u = np.zeros(n_ax, np.float32)
    band = max(1.0, float(p['drag_band']) * W / 1000.0)
    seed = int(p['seed'])
    fr = int(t * float(p['drag_rate'])) if float(p['drag_rate']) > 0 else 0
    a, k = 0, 0
    while a < n_ax:
        bw = max(1, int(round(band * (0.3 + 1.4 * noise.hash01(seed, fr, k, 1)))))
        r = noise.hash01(seed, fr, k, 2)
        # viele Streifen bleiben fast an Ort und Stelle, einige hängen weit nach (Treppen)
        u[a:a + bw] = (2.0 * r - 1.0) * (abs(2.0 * r - 1.0) ** 0.6)
        a += bw
        k += 1
    d = np.array([v[0], v[1]], np.float32) / max(sp, 1e-6)    # Richtung der Bewegung
    lag = (u * amp).astype(np.float32)                         # >0: hängt nach (zeigt Inhalt von vorher)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    L = lag[None, :] if vert else lag[:, None]
    n = int(np.clip(np.ceil(np.abs(lag).max() / max(2.0, band / 2.0)), 1, 10))
    out = None
    for j in range(n + 1):
        s = j / float(n)
        mx = xx + d[0] * L * s
        my = yy + d[1] * L * s
        smp = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP if wrap else cv2.BORDER_REPLICATE)
        out = smp if out is None else np.maximum(out, smp)
    mix = float(np.clip(p['drag'], 0.0, 1.0))
    return out if mix >= 1.0 else img * (1.0 - mix) + out * mix


def _small_gray(rgb):
    H, W = rgb.shape[:2]
    sh = max(8, int(round(SW * H / W)))
    return cv2.cvtColor(np.ascontiguousarray(cv2.resize(rgb, (SW, sh), interpolation=cv2.INTER_AREA)), cv2.COLOR_RGB2GRAY) * 255.0


def _sharp(img):
    return sharp_xy(_small_gray(np.ascontiguousarray(img[..., :3])), None)


# ------------------------------------------------------------------------------------------ Kamera
@register('ref_camera', 'Vorlage-Kamera', 'motion', 'spatial', params=[
    P('x', 0.0, -0.5, 0.5, 'Verschiebung waagerecht', unit='Bildbreiten'),
    P('y', 0.0, -0.5, 0.5, 'Verschiebung senkrecht', unit='Bildbreiten'),
    P('zoom', 1.0, 0.5, 2.0, 'Zoom'),
    P('rotation', 0.0, -45.0, 45.0, 'Drehung', unit='°'),
    P('cover', 1.0, 1.0, 1.6, 'Randschutz-Zoom'),
    P('shutter', 0.75, 0.0, 1.0, 'Verschluss (Bewegungsunschärfe)'),
    P('samples', 6, 1, 16, 'Proben der Bewegungsunschärfe'),
    P('wrap', 0, 0, 1, 'Rand umbrechen (was oben hinausläuft, kommt unten wieder herein)'),
    P('wrap_key', 0.0, 0.0, 1.0, 'Umbruch nur helle Stellen (dazwischen das normale Bild)'),
    P('wrap_mix', 1.0, 0.0, 1.0, 'Stärke des Umbruchs (zum weichen Aus- und Einblenden)'),
    P('drag', 0.0, 0.0, 1.0, 'Spalten-Nachzug (Treppen-Streifen bei schnellem Schub)'),
    P('drag_frames', 3.0, 0.0, 12.0, 'Nachzug-Länge', unit='Bilder Bewegung'),
    P('drag_band', 12.0, 1.0, 120.0, 'Nachzug-Streifenbreite', unit='px je 1000 px'),
    P('drag_rate', 30.0, 0.0, 60.0, 'Nachzug-Wechsel pro Sekunde'),
    P('seed', 5, 0, 999, 'Zufall')],
    desc='Kamerabewegung Bild für Bild (aus einer Vorlage gemessen oder eigene Keyframes) mit echter Bewegungsunschärfe '
         'zwischen dem vorigen und dem aktuellen Bild; wahlweise mit Randumbruch und Spalten-Nachzug (Bild fällt mit '
         'Pixel-Streifen herein)')
def ref_camera(rgba, p, ctx):
    H, W = rgba.shape[:2]
    h = H / float(W)
    M = cam_matrix(p, h)
    wrap = bool(int(round(float(p.get('wrap', 0)))))
    ident = np.allclose(M, np.eye(3), atol=1e-5)
    d = np.array([float(p['x']), float(p['y'])])

    wkey = float(p.get('wrap_key', 0.0))
    wmix = float(p.get('wrap_mix', 1.0))

    def warp(img, Mx, dx):
        return _wrap_warp(img, Mx, dx, W, H, wkey, wmix) if wrap else _warp(img, Mx, W, H)

    fs = ctx.get('frame_shared')
    if fs is not None:                                       # Schärfe des unverwischten Bildes (für die Vorlage-Unschärfe)
        fs['ref_sharp0'] = lambda img=rgba, M=M, d=d: _sharp(warp(img, M, d))
    pa = ctx.get('params_at')
    t = float(ctx.get('t', 0.0))
    dt = 1.0 / float(ctx.get('fps') or 30.0)
    ns = int(p['samples'])
    Mp = dp = None
    if pa is not None and t - dt >= -1e-6:
        pp = pa(t - dt)
        Mp = cam_matrix(pp, h)
        dp = np.array([float(pp['x']), float(pp['y'])])
    elif pa is not None and float(p.get('drag', 0.0)) > 0:
        # erstes Bild des Clips mit Nachzug: Bewegung aus dem nächsten Bild fortschreiben, sonst steht der
        # Schub genau im ersten Bild still (scharfe Kopie statt Treppen-Streifen)
        pn = pa(t + dt)
        Mp = 2.0 * M - cam_matrix(pn, h)
        dp = 2.0 * d - np.array([float(pn['x']), float(pn['y'])])
    out = None
    if Mp is not None and p['shutter'] > 0 and ns > 1 and not np.allclose(M, Mp, atol=2e-3):
        # echte Bewegungsunschärfe: Zwischenlagen der Bewegung während der Belichtung mitteln
        acc = np.zeros_like(rgba)
        for k in range(ns):
            u = 1.0 - float(p['shutter']) * k / (ns - 1)
            acc += warp(rgba, Mp + (M - Mp) * u, dp + (d - dp) * u)
        out = acc / ns
    elif not ident:
        out = warp(rgba, M, d)
    else:
        out = rgba
    if Mp is not None and float(p.get('drag', 0.0)) > 0:
        c = np.array([W / 2.0, H / 2.0, 1.0], np.float32)
        v = _px(M, W) @ c - _px(Mp, W) @ c                    # Bewegung des Bildinhalts in diesem Bild (Pixel)
        out = _drag(out, v, p, t, wrap)
    return out


# ------------------------------------------------------------------------------------------ Balken / geteilte Bilder
def circle_alpha(c, W, H, soft=1.0):
    """Kreisblende als weiche Maske (1 = schwarz): c = [cx/Breite, cy/Höhe, r/Breite, inside]
    (inside 1: schwarze Scheibe, 0: Kreisfenster mit schwarzem Umfeld)"""
    if not c or len(c) < 4:
        return None
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.hypot(xx - float(c[0]) * W, yy - float(c[1]) * H) - float(c[2]) * W
    s = max(0.5, W / 400.0 * float(soft))
    return np.clip((-d if int(c[3]) else d) / s + 0.5, 0.0, 1.0).astype(np.float32)


def black_mask(g, c, W, H, soft=1.0):
    """schwarze Flächen aus Balken-Raster g und Kreisblende c: (weiche Maske H x W mit 1 = schwarz, Raster für die
    Schärfemessung im Bildinhalt mit 1 = schwarz). Auch vom festen Vorlagen-Filter (reftransfer) benutzt."""
    a = np.zeros((H, W), np.float32)
    grid = None
    if g is not None:
        grid = np.asarray(g, np.uint8)
        m = cv2.resize(grid.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST)
        a = (np.abs(m - 1.0) < 0.5).astype(np.float32)            # 1 = schwarz (auch nach Interpolation)
        sg = max(1.0, W / 400.0) * float(soft)
        if sg > 0 and a.max() > 0:
            a = cv2.GaussianBlur(a, (0, 0), sg)
    ca = circle_alpha(c, W, H, float(soft)) if c else None
    if ca is not None:
        a = np.maximum(a, ca)
        cg = (cv2.resize(ca, (64, 64), interpolation=cv2.INTER_AREA) > 0.5).astype(np.uint8)
        if grid is not None:
            cg = np.maximum(cg, cv2.resize(grid, (64, 64), interpolation=cv2.INTER_NEAREST))
        grid = cg
    return a, grid


@register('ref_bars', 'Vorlage-Balken', 'overlay', 'spatial', params=[
    P('grid', None, label='Balken-Raster (aus der Vorlage)', kind='data'),
    P('circle', None, label='Kreisblende [x, y, Radius, innen schwarz] (aus der Vorlage)', kind='data'),
    P('soft', 1.0, 0.0, 6.0, 'Weichheit der Kante')],
    desc='schwarze Balken, geteilte Bilder und Kreisblenden: Raster bzw. Kreis aus der Vorlage (1 = schwarz)')
def ref_bars(rgba, p, ctx):
    g, c = p['grid'], p.get('circle')
    if g is None and not c:
        return rgba
    H, W = rgba.shape[:2]
    a, grid = black_mask(g, c, W, H, float(p['soft']))
    fs = ctx.get('frame_shared')
    if fs is not None:
        fs['ref_grid'] = grid                                     # Unschärfe misst nur im Bildinhalt
        fs['ref_mask'] = a                                        # Unschärfe/Licht halten das Schwarz sauber
    if a.max() <= 0:
        return rgba
    out = rgba.copy()
    out[..., :3] *= (1.0 - a)[..., None]
    return out


# ------------------------------------------------------------------------------------------ Unschärfe
def blur_to(img, rx, ry, s0, grid=None, mask=None):
    """img so weichzeichnen, dass seine Schärfe je Richtung rx/ry mal s0 beträgt (s0 = Schärfe des unverwischten
    Bildes). Was schon unscharf genug ist (Bewegungsunschärfe), bleibt. mask (1 = schwarz, Balken/Kreisblende):
    nur der Bildinhalt wird weichgezeichnet, die schwarze Fläche färbt nicht ein und ihre Kante bleibt hart."""
    sx, sy = blur_sigmas(img, rx, ry, s0, grid)
    if sx < 0.3 and sy < 0.3:
        return img
    if mask is None or float(mask.max()) <= 0:
        return gauss_blur(img, sx, sy)
    keep = (1.0 - mask).astype(np.float32)
    num = gauss_blur(img * keep[..., None], sx, sy)
    den = gauss_blur(keep, sx, sy)
    out = num / np.maximum(den, 1e-3)[..., None]
    if out.shape[2] == 4:
        out[..., 3] = img[..., 3]
    return out * keep[..., None] if out.shape[2] == 3 else np.concatenate([out[..., :3] * keep[..., None], out[..., 3:]], 2)


def gauss_blur(img, sx, sy):
    H, W = img.shape[:2]
    d = max(1.0, min(sx, sy) / 3.0) if min(sx, sy) > 6 else 1.0
    if d > 1.0:
        w2, h2 = max(8, int(W / d)), max(8, int(H / d))
        sm = cv2.resize(img, (w2, h2), interpolation=cv2.INTER_AREA)
        sm = cv2.GaussianBlur(sm, (0, 0), sigmaX=max(0.01, sx / d), sigmaY=max(0.01, sy / d))
        return cv2.resize(sm, (W, H), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(img, (0, 0), sigmaX=max(0.01, sx), sigmaY=max(0.01, sy))


def blur_sigmas(img, rx, ry, s0, grid=None):
    """Gauß-Stärke je Richtung (Pixel), mit der img die Schärfe rx/ry mal s0 erreicht"""
    H, W = img.shape[:2]
    small = _small_gray(np.ascontiguousarray(img[..., :3]))
    content = None if grid is None else (grid == 0)
    s_now = sharp_xy(small, content)

    def solve(axis, rel):
        target = rel * max(s0[axis], 1e-4)
        if s_now[axis] <= target * 1.03:
            return 0.0                                          # Bewegungsunschärfe reicht schon
        lo, hi = 0.0, 16.0
        for _ in range(7):
            mid = (lo + hi) / 2
            b = cv2.GaussianBlur(small, (0, 0), sigmaX=mid if axis == 0 else 0.01, sigmaY=mid if axis == 1 else 0.01)
            if sharp_xy(b, content)[axis] > target:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2
    f = W / float(SW)
    return solve(0, rx) * f, solve(1, ry) * f


def smear_length(img, rx, ry, s0, kind, angle=0.0, cx=0.5, cy=0.5, grid=None):
    """Länge (Pixel) der Verwischung nach Art, bei der die Schärfe in keiner Richtung unter rx/ry mal s0 fällt"""
    H, W = img.shape[:2]
    small = _small_gray(np.ascontiguousarray(img[..., :3]))
    content = None if grid is None else (grid == 0)
    tx, ty = rx * max(s0[0], 1e-4), ry * max(s0[1], 1e-4)
    s_now = sharp_xy(small, content)
    if s_now[0] <= tx * 1.03 or s_now[1] <= ty * 1.03:
        return 0.0                                              # eine Richtung ist schon weich genug
    lo, hi = 0.0, 0.6 * SW
    for _ in range(9):
        mid = (lo + hi) / 2
        sx, sy = sharp_xy(smear(small, kind, mid, cx, cy, angle), content)
        if sx >= tx and sy >= ty:
            lo = mid
        else:
            hi = mid
    return lo * W / float(SW)


AUTO_MAX = {'linear': 0.25, 'zoom': 0.06, 'spin': 0.06, 'spiral': 0.06}   # ohne Messung: höchstens (Bildbreiten)


def kind_blur_to(img, rx, ry, s0, kind, angle=0.0, cx=0.5, cy=0.5, grid=None, mask=None, length=-1.0, soft=0.0):
    """wie blur_to, aber zuerst die Verwischung nach Art der Vorlage (Wisch, Zoom, Drehung, Spirale): Länge und weicher
    Anteil wie in der Vorlage gemessen (length/soft in Bildbreiten) oder – ohne Messung – so stark, wie es die Schärfe
    erlaubt; was dann noch fehlt, gleicht die Gauß-Unschärfe je Richtung aus"""
    H, W = img.shape[:2]
    if kind in KINDS and kind != 'gauss':
        if length is not None and float(length) >= 0:
            L = float(length) * W
        else:
            L = min(smear_length(img, rx, ry, s0, kind, angle, cx, cy, grid), AUTO_MAX.get(kind, 0.1) * W)
        if L >= 0.6:
            if mask is None or float(mask.max()) <= 0:
                img = smear(img, kind, L, cx, cy, angle)
            else:
                keep = (1.0 - mask).astype(np.float32)
                num = smear(img * keep[..., None], kind, L, cx, cy, angle)
                den = smear(np.ascontiguousarray(keep), kind, L, cx, cy, angle)
                out = num / np.maximum(den, 1e-3)[..., None] * keep[..., None]
                if out.shape[2] == 4:
                    out[..., 3] = img[..., 3]
                img = out
        if soft and float(soft) * W > 0.3:
            img = _soft(img, float(soft) * W, mask)
    return blur_to(img, rx, ry, s0, grid, mask)


def _soft(img, sigma, mask=None):
    if mask is None or float(mask.max()) <= 0:
        return gauss_blur(img, sigma, sigma)
    keep = (1.0 - mask).astype(np.float32)
    num = gauss_blur(img * keep[..., None], sigma, sigma)
    den = gauss_blur(keep, sigma, sigma)
    out = num / np.maximum(den, 1e-3)[..., None] * keep[..., None]
    if out.shape[2] == 4:
        out[..., 3] = img[..., 3]
    return out


@register('ref_blur', 'Vorlage-Unschärfe', 'blur', 'spatial', params=[
    P('rel_x', 1.0, 0.0, 1.0, 'Schärfe waagerecht (1 = scharf)'),
    P('rel_y', 1.0, 0.0, 1.0, 'Schärfe senkrecht (1 = scharf)'),
    P('kind', 'gauss', label='Art (Wisch, Zoom, Drehung, Spirale, weich)', choices=list(KINDS)),
    P('angle', 0.0, 0.0, 180.0, 'Wischrichtung bzw. Spiral-Winkel', unit='°'),
    P('cx', 0.5, 0.0, 1.0, 'Mittelpunkt waagerecht (Zoom/Drehung)'),
    P('cy', 0.5, 0.0, 1.0, 'Mittelpunkt senkrecht (Zoom/Drehung)'),
    P('length', -1.0, -1.0, 1.0, 'Länge der Verwischung (Bildbreiten, -1 = aus der Schärfe)'),
    P('soft', 0.0, 0.0, 0.2, 'weicher Anteil (Bildbreiten)')],
    desc='Unschärfe relativ zur Schärfe der Szene, nach Art der Vorlage: Wisch in einer Richtung, Zoom- oder '
         'Dreh-Unschärfe um einen Punkt, Spirale oder weich; misst das Bild und ergänzt nur, was die '
         'Bewegungsunschärfe nicht schon liefert')
def ref_blur(rgba, p, ctx):
    rx, ry = float(p['rel_x']), float(p['rel_y'])
    if min(rx, ry) >= 0.9:
        return rgba
    fs = ctx.get('frame_shared') or {}
    s0 = fs.get('ref_sharp0')
    s0 = s0() if callable(s0) else s0
    if s0 is None:
        s0 = _sharp(rgba)
    return kind_blur_to(rgba, rx, ry, s0, p.get('kind', 'gauss'), float(p.get('angle', 0.0)), float(p.get('cx', 0.5)),
                        float(p.get('cy', 0.5)), fs.get('ref_grid'), fs.get('ref_mask'), float(p.get('length', -1.0)),
                        float(p.get('soft', 0.0)))


# ------------------------------------------------------------------------------------------ 3D-Streifen
def strip_quads(st, st_next=None, u=0.0):
    """Vierecke der Streifen (Anteile), bei u > 0 zum nächsten Vorlagenbild hin gemischt (60 fps flüssig)"""
    if not st:
        return 0, []
    n = int(st['n'])
    q = [None if v is None else [float(x) for x in v] for v in st['q']]
    if st_next and int(st_next.get('n', 0)) == n and u > 1e-3:
        for k, v in enumerate(st_next['q']):
            if q[k] is not None and v is not None:
                q[k] = [a + (float(b) - a) * u for a, b in zip(q[k], v)]
    return n, q


def render_strips(img, n, quads):
    """jeden Streifen k (Spalten k/n .. (k+1)/n des Bildes) perspektivisch auf sein Viereck, Rest schwarz.
    Gibt (Bild, Maske mit 1 = schwarz) zurück."""
    H, W = img.shape[:2]
    C = img.shape[2]
    out = np.zeros_like(img)
    cover = np.zeros((H, W), np.float32)
    for k, q in enumerate(quads):
        if q is None:
            continue
        x0, t0, x1, t1 = q
        if x1 - x0 < 1.0 / W:
            continue
        sx0, sx1 = int(round(k * W / float(n))), int(round((k + 1) * W / float(n)))
        crop = np.ascontiguousarray(img[:, sx0:sx1])
        cw = crop.shape[1]
        src = np.float32([[0, 0], [cw, 0], [cw, H], [0, H]])
        dst = np.float32([[x0 * W, t0 * H], [x1 * W, t1 * H], [x1 * W, (1 - t1) * H], [x0 * W, (1 - t0) * H]])
        M = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(crop, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        m = cv2.warpPerspective(np.ones((H, cw), np.float32), M, (W, H), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        out = out * (1.0 - m)[..., None] + warped * m[..., None]
        cover = np.maximum(cover, m)
    if C == 4:
        out[..., 3] = img[..., 3]
    return out, (1.0 - cover).astype(np.float32)


def _frame_step(p, ctx, key):
    """Wert desselben Parameters ein Vorlagenbild später und Anteil dorthin (für Ausgaben mit mehr Bildern/s)"""
    step = float(p.get('step') or 0.0)
    pa = ctx.get('params_at')
    t = float(ctx.get('t', 0.0))
    if step <= 0 or pa is None:
        return None, 0.0
    k = np.floor(t / step + 1e-6)
    u = float(t / step - k)
    if u < 0.02:
        return None, 0.0
    return pa((k + 1) * step + 1e-6).get(key), u


@register('ref_strips', 'Vorlage-3D-Streifen', 'layout', 'spatial', params=[
    P('strips', None, label='Streifen je Bild {n, q: [[x0, oben0, x1, oben1], ...]} (aus der Vorlage)', kind='data'),
    P('step', 0.0, 0.0, 1.0, 'Dauer eines Vorlagenbildes (s, für flüssige 60 fps)', anim=False)],
    desc='3D-Streifen-Übergang: das Bild in senkrechte Streifen geteilt, jeder kippt perspektivisch um seine Achse, '
         'dazwischen schwarz (Vierecke Bild für Bild aus der Vorlage)')
def ref_strips(rgba, p, ctx):
    st = p['strips']
    if not st:
        return rgba
    nxt, u = _frame_step(p, ctx, 'strips')
    n, quads = strip_quads(st, nxt, u)
    if n <= 0:
        return rgba
    out, black = render_strips(rgba, n, quads)
    fs = ctx.get('frame_shared')
    if fs is not None:
        fs['ref_mask'] = black                                    # Licht & Farbe halten das Schwarz sauber
        fs['ref_grid'] = (cv2.resize(black, (64, 64), interpolation=cv2.INTER_AREA) > 0.5).astype(np.uint8)
    return out


# ------------------------------------------------------------------------------------------ Echo
def echo_layer(img, zoom, dx, dy, opacity):
    """(1 - a) * Bild + a * (Bild um zoom vergrößert und um dx, dy Bildbreiten verschoben)"""
    a = float(opacity)
    if a <= 1e-3 or (abs(zoom - 1.0) < 1e-4 and abs(dx) < 1e-5 and abs(dy) < 1e-5):
        return img
    H, W = img.shape[:2]
    z = float(zoom)
    M = np.float32([[z, 0, (1 - z) * W / 2 + dx * W], [0, z, (1 - z) * H / 2 + dy * W]])
    g = cv2.warpAffine(np.ascontiguousarray(img), M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return img * (1.0 - a) + g * a


@register('ref_echo', 'Vorlage-Echo', 'distortion', 'spatial', params=[
    P('zoom', 1.0, 0.5, 3.0, 'Vergrößerung der Kopie'),
    P('dx', 0.0, -0.5, 0.5, 'Versatz der Kopie waagerecht', unit='Bildbreiten'),
    P('dy', 0.0, -0.5, 0.5, 'Versatz der Kopie senkrecht', unit='Bildbreiten'),
    P('opacity', 0.0, 0.0, 1.0, 'Deckkraft der Kopie')],
    desc='Zoom-Echo / Doppelbild: vergrößerte, verschobene Kopie des Bildes darüber (aus der Vorlage Bild für Bild '
         'gemessen; zieht sich meist auf das Bild zusammen)')
def ref_echo(rgba, p, ctx):
    return echo_layer(rgba, float(p['zoom']), float(p['dx']), float(p['dy']), float(p['opacity']))


# ------------------------------------------------------------------------------------------ Glitch
@register('ref_glitch', 'Vorlage-Glitch', 'distortion', 'spatial', params=[
    P('pattern', None, label='Glitch-Muster (Streifen, Welle, Teilung)', kind='data'),
    P('amount', 1.0, 0.0, 3.0, 'Stärke des Versatzes')],
    desc='Glitch aus einer Vorlage: Streifen-Versatz, Welle (Zickzack von Zeile zu Zeile) und schwarze Teilung, '
         'Bild für Bild gemessen')
def ref_glitch(rgba, p, ctx):
    gl = p['pattern']
    if not gl:
        return rgba
    amt = float(p['amount'])
    if gl.get('rows') and abs(amt - 1.0) > 1e-6:
        gl = dict(gl, rows=[float(v) * amt for v in gl['rows']])
    rgb = glitch_mod.apply(np.ascontiguousarray(rgba[..., :3]), gl)
    out = np.empty_like(rgba)
    out[..., :3] = rgb
    a = rgba[..., 3]
    if gl.get('rows') and a.min() < 0.999:
        a = glitch_mod.apply(np.ascontiguousarray(np.repeat(a[..., None], 3, axis=2)), {'kind': gl.get('kind'), 'rows': gl['rows']})[..., 0]
    out[..., 3] = a
    return out


@register('ref_rgb', 'Vorlage-RGB-Versatz', 'distortion', 'spatial', params=[
    P('dx', 0.0, -0.2, 0.2, 'Versatz waagerecht', unit='Bildbreiten'),
    P('dy', 0.0, -0.2, 0.2, 'Versatz senkrecht', unit='Bildbreiten')],
    desc='Rot und Blau gegeneinander versetzt (RGB-Glitch der Vorlage)')
def ref_rgb(rgba, p, ctx):
    H, W = rgba.shape[:2]
    dx, dy = float(p['dx']) * W, float(p['dy']) * W
    if abs(dx) + abs(dy) <= 0:
        return rgba
    out = rgba.copy()
    for ch, sgn in ((0, -0.5), (2, 0.5)):
        M = np.float32([[1, 0, sgn * dx], [0, 1, sgn * dy]])
        out[..., ch] = cv2.warpAffine(np.ascontiguousarray(rgba[..., ch]), M, (W, H), flags=cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_REPLICATE)
    return out


@register('ref_flat', 'Vorlage-Auflösen', 'blur', 'spatial', params=[
    P('on', True, label='Bild auflösen'),
    P('size', 64.0, 8.0, 256.0, 'Feinheit (Bildbreite / Blockgröße)')],
    desc='Bild löst sich in eine weiche Farbfläche auf (Vorlage ohne Inhalt: Ausblende, Verlauf)')
def ref_flat(rgba, p, ctx):
    if not p['on']:
        return rgba
    H, W = rgba.shape[:2]
    d = max(4, int(W / float(p['size'])))
    sm = cv2.resize(rgba, (max(8, W // d), max(8, H // d)), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(sm, (0, 0), 3.0), (W, H), interpolation=cv2.INTER_LINEAR)


@register('ref_flash', 'Vorlage-Blitz', 'color', 'color', params=[
    P('dL', 0.0, -100.0, 100.0, 'Helligkeitsstoß (L)'),
    P('dark', False, label='Schwarzbild')],
    desc='Blitz oder Abdunkeln relativ zum Bild (Zeichnung bleibt sichtbar); Schwarzbild')
def ref_flash(rgb, p, ctx):
    if p['dark']:
        return rgb * 0.03
    dl = float(p['dL'])
    if abs(dl) < 1:
        return rgb
    lab = cv2.cvtColor(np.ascontiguousarray(rgb.astype(np.float32)), cv2.COLOR_RGB2LAB)
    L = lab[..., 0]
    if dl > 0:
        k = min(1.0, dl / 60.0)
        lab[..., 0] = np.clip(L + (100 - L) * k * 0.85, 0, 100)
    else:
        lab[..., 0] = np.clip(L * max(0.1, 1 + dl / 60.0), 0, 100)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


# ------------------------------------------------------------------------------------------ Licht & Farbe
_SPOT = {}


def _spot(W, H):
    """weiche Maske: 1 am Gesicht (Personen stehen mittig, Gesicht im oberen Teil), 0 am Rand"""
    m = _SPOT.get((W, H))
    if m is None:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        d2 = ((xx - 0.5 * W) / (0.42 * W)) ** 2 + ((yy - 0.42 * H) / (0.5 * H)) ** 2
        m = np.exp(-d2).astype(np.float32)
        if len(_SPOT) > 8:
            _SPOT.clear()
        _SPOT[(W, H)] = m
    return m


def tone_of(rgb):
    H, W = rgb.shape[:2]
    return frame_tone(cv2.resize(np.ascontiguousarray(rgb), (SW, max(8, int(round(SW * H / W)))), interpolation=cv2.INTER_AREA))


def map_tone(img, ref, fx, dark, own, darken=2.0, white=92.0, flash_max=88.0, spot=True, lift=2.0, spread=1.35, follow=0.5):
    """Licht und Farbe eines eigenen Bildes auf die Werte der Vorlage bringen (ref/own: 5 L-Quantile, a/b Mittel+Streuung)"""
    H, W = img.shape[:2]
    if own is None:
        own = tone_of(img)
    qo, qr = np.array(own[:5], np.float64), np.array(ref[:5], np.float64)
    qo = np.maximum.accumulate(qo + np.arange(5) * 1e-3)
    if not dark and fx < 0.5:
        # normale Bilder: Stimmung der Vorlage (Schwarzpunkt, Kontrast), aber nicht heller als das eigene Bild,
        # eher etwas dunkler und ohne ausgebrannte Lichter
        if ref[2] >= 15:
            low = np.full(5, -8.0)
        else:                                                   # sehr dunkle Vorlage-Szene (z. B. Ausblende): folgen
            low = -np.maximum(8.0, qo - qr - 8.0)
        sh = np.clip(qr - qo, low, lift) - darken                # lift: wie weit heller als der Clip (Vorlage heller)
        sh[0] = float(np.clip(qr[0] - qo[0], -6.0, 8.0))       # leichter Fade im Schwarz
        qr = qo + sh
        qr[4] = min(qr[4], white)
        qr = np.maximum.accumulate(np.clip(qr, 0, 100) + np.arange(5) * 1e-3)
        for j in range(4):                                   # Tonwerte nicht zu stark spreizen (sonst Blöcke/Stufen)
            qr[j + 1] = min(qr[j + 1], qr[j] + spread * (qo[j + 1] - qo[j]) + 0.5)
    elif not dark:
        qr = qr.copy()
        qr[1:] = np.minimum(qr[1:], flash_max)              # Blitze weniger grell
    s0 = min(3.0, (qr[1] - qr[0]) / max(qo[1] - qo[0], 1e-3))     # Fortsetzung außen: nie steiler als 3 (sonst kippen gleichfarbige Flächen)
    s4 = min(3.0, (qr[4] - qr[3]) / max(qo[4] - qo[3], 1e-3))
    xk = np.concatenate([[qo[0] - 100], qo, [qo[4] + 100]])
    yk = np.concatenate([[qr[0] - 100 * s0], qr, [qr[4] + 100 * s4]])
    lab = cv2.cvtColor(np.ascontiguousarray(img.astype(np.float32)), cv2.COLOR_RGB2LAB)
    L = lab[..., 0]
    Lm = np.interp(L, xk, yk)
    if not dark and qr[2] > 70:
        # heller Blitz: Gesicht/Umrisse sichtbar lassen (Feinzeichnung des Originals teilweise behalten)
        k = 0.35 * float(np.clip((qr[2] - 70) / 20.0, 0.0, 1.0))
        Lm = Lm + k * (L - cv2.GaussianBlur(L, (0, 0), W / 60.0)) - k * np.clip(Lm - L, 0, None) * 0.5
    if spot and not dark and fx < 0.5 and ref[2] < own[2] - 12:
        # Vorlage deutlich dunkler: Lichtkegel um das Gesicht (Mitte, oberes Drittel) statt alles gleich abzudunkeln
        st = float(np.clip((own[2] - ref[2] - 12) / 40.0, 0.0, 0.6))
        Lm = Lm * (1.0 - st * (1.0 - _spot(W, H)))
    lab[..., 0] = np.clip(Lm, 0, 100)
    # fast farblose Vorlage: Farbstich ganz übernehmen, sonst bleibt die Farbe der eigenen Clips sichtbar;
    # bunte Vorlagen: zur Hälfte
    muted = float(np.hypot(ref[5], ref[7])) < 6.0 and max(ref[6], ref[8]) < 6.0
    bw = bw_amount(ref)
    if follow > 0.5 and not dark and fx < 0.5 and bw < 0.99:
        lab = look_chroma(lab, ref, follow, bw)
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    for ch, (mo, so, mr, sr) in ((1, (own[5], own[6], ref[5], ref[6])), (2, (own[7], own[8], ref[7], ref[8]))):
        if not dark and fx < 0.5:
            g = float(np.clip(sr / max(so, 0.5), 0.35, 1.15))   # Sättigung der Vorlage, Haut bleibt natürlich
            target = mr if muted else mo + follow * (mr - mo)   # follow: wie weit die Farbe der Vorlage folgt
            g, target = (1.0 - bw) * g, (1.0 - bw) * target + bw * mr   # Schwarz-Weiß-Vorlage: Farbe ganz heraus
        else:
            g = float(np.clip(sr / max(so, 0.5), 0.0, 2.0))
            target = mr
        lab[..., ch] = (lab[..., ch] - mo) * g + target
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def skin_weight(a, b):
    """0..1: wie sehr ein Lab-Farbwert nach Haut aussieht (Farbwinkel 25–75° in der a/b-Ebene, nicht grau, nicht grell)"""
    h = np.degrees(np.arctan2(b, a))
    C = np.hypot(a, b)
    w = np.exp(-0.5 * ((h - 50.0) / 18.0) ** 2)
    w *= np.clip((C - 5.0) / 7.0, 0.0, 1.0) * np.clip((60.0 - C) / 20.0, 0.0, 1.0)
    return w.astype(np.float32)


def look_chroma(lab, ref, follow=1.0, bw=0.0):
    """Farb-Look der Vorlage auf ein Bild übertragen, ohne Hautfarben zu verbiegen: Farbstich und Sättigung der
    Nicht-Haut-Flächen (Hintergrund, Licht, Kleidung) auf Mittelwert und Streuung der Vorlage bringen (Farbwinkel
    bleibt, nur Stich und Stärke ändern sich), Haut nur in der Sättigung leicht angleichen. follow 0.5..1: Anteil."""
    a, b = lab[..., 1], lab[..., 2]
    ws = skin_weight(a, b)
    small = cv2.resize(np.dstack([a, b, ws]), (96, 96), interpolation=cv2.INTER_AREA).reshape(-1, 3)
    wn = np.clip(1.0 - small[:, 2], 0.05, 1.0)
    ma, mb = float(np.average(small[:, 0], weights=wn)), float(np.average(small[:, 1], weights=wn))
    sa = float(np.sqrt(np.average((small[:, 0] - ma) ** 2, weights=wn)))
    sb = float(np.sqrt(np.average((small[:, 1] - mb) ** 2, weights=wn)))
    k = float(np.clip((follow - 0.5) * 2.0, 0.0, 1.0))           # 0.5 → wie bisher (halb), 1 → ganz
    t = 0.5 + 0.5 * k
    # 1) Farbstich entfernen/übernehmen, nur wo Farbe ist (fast graue und dunkle Flächen wie Haare bleiben neutral)
    wc = np.clip(np.hypot(a, b) / 12.0, 0.0, 1.0) * np.clip((lab[..., 0] - 8.0) / 20.0, 0.0, 1.0)
    # nur Farben in Richtung des Stichs (z. B. lila Licht) – kräftige andere Töne (rote Haare, Kleidung) bleiben
    cm = float(np.hypot(ma, mb))
    if cm > 2.0:
        cosd = (a * ma + b * mb) / (np.maximum(np.hypot(a, b), 1e-3) * cm)
        wc = wc * np.clip(0.25 + 0.75 * cosd, 0.0, 1.0)
    da, db = t * (ref[5] - ma), t * (ref[7] - mb)
    na, nb = a + da * wc, b + db * wc
    # 2) Sättigung um Grau (nicht um den Stich) auf die der Vorlage
    c_own = float(np.sqrt((ma + da) ** 2 + (mb + db) ** 2 + sa ** 2 + sb ** 2))
    c_ref = float(np.sqrt(ref[5] ** 2 + ref[7] ** 2 + ref[6] ** 2 + ref[8] ** 2))
    g = 1.0 + t * (float(np.clip(c_ref / max(c_own, 1.0), 0.3, 1.1)) - 1.0)
    na, nb = na * g, nb * g
    # 3) grelle Farben weich begrenzen auf das, was in der Vorlage vorkommt (etwa Mittel + 2 Streuungen)
    cmax = 1.15 * float(np.hypot(abs(ref[5]) + 2.0 * ref[6], abs(ref[7]) + 2.0 * ref[8]))
    cmax = max(cmax, 8.0) * (1.0 + (1.0 - t) * 2.0)
    C = np.maximum(np.hypot(na, nb), 1e-3)
    f = cmax * np.tanh(C / cmax) / C
    na, nb = na * f, nb * f
    gs = float(np.clip((ref[6] + ref[8]) / max(sa + sb, 1.0), 0.7, 1.0))     # Haut: höchstens etwas entsättigen
    w = cv2.GaussianBlur(ws, (0, 0), 3.0)
    lab[..., 1] = (1.0 - bw) * (w * a * gs + (1.0 - w) * na)
    lab[..., 2] = (1.0 - bw) * (w * b * gs + (1.0 - w) * nb)
    return lab


def bw_amount(ref):
    """wie sehr ein Vorlagenbild Schwarz-Weiß ist (0..1) aus der Farbstreuung a+b: unter 3 ganz, ab 5 gar nicht
    (Kompressionsrauschen lässt auch in S/W-Bildern etwas Streuung)"""
    return float(np.clip((5.0 - (float(ref[6]) + float(ref[8]))) / 2.0, 0.0, 1.0))


def detail_bands(L, W):
    """Feinzeichnung eines L-Bildes (0..100) in zwei Bändern; Radien relativ zur Bildbreite (wie bei 1080 px: 1,5 / 6)"""
    k = W / 1080.0
    b1 = cv2.GaussianBlur(L, (0, 0), max(0.4, 1.5 * k))
    b4 = cv2.GaussianBlur(L, (0, 0), max(1.0, 6.0 * k))
    return L - b1, b1 - b4, b4


@register('ref_detail', 'Klarheit wie die Vorlage', 'image', params=[
    P('fine', 1.0, 0.5, 3.0, 'Feinzeichnung (Schärfe)'),
    P('mid', 1.0, 0.5, 3.0, 'Klarheit (mittlere Details)'),
    P('limit', 10.0, 2.0, 30.0, 'höchstens so viel heller/dunkler je Pixel (L), gegen Säume')],
    desc='Schärfe und Klarheit je Szene so, wie die Vorlage aussieht (vom Abgleich gemessen): zwei Bänder auf der '
         'Helligkeit, Farbe bleibt, Säume an harten Kanten begrenzt')
def ref_detail(rgb, p, ctx):
    gf, gm = float(p['fine']), float(p['mid'])
    if abs(gf - 1.0) < 1e-3 and abs(gm - 1.0) < 1e-3:
        return rgb
    H, W = rgb.shape[:2]
    lab = cv2.cvtColor(np.ascontiguousarray(np.clip(rgb, 0, 1).astype(np.float32)), cv2.COLOR_RGB2LAB)
    L = lab[..., 0]
    f, m, _ = detail_bands(L, W)
    lim = float(p.get('limit', 10.0))
    add = np.clip((gf - 1.0) * f + (gm - 1.0) * m, -lim, lim)
    lab[..., 0] = np.clip(L + add, 0, 100)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


TONE_KEYS = ('L_black', 'L_shadow', 'L_mid', 'L_light', 'L_white', 'a', 'a_spread', 'b', 'b_spread')


@register('ref_tone', 'Vorlage-Licht & Farbe', 'color', 'color', params=[
    P('L_black', 2.0, 0.0, 100.0, 'Schwarzpunkt (L)'), P('L_shadow', 25.0, 0.0, 100.0, 'Schatten (L)'),
    P('L_mid', 50.0, 0.0, 100.0, 'Mitten (L)'), P('L_light', 75.0, 0.0, 100.0, 'Lichter (L)'),
    P('L_white', 98.0, 0.0, 100.0, 'Weißpunkt (L)'),
    P('a', 0.0, -60.0, 60.0, 'Farbe grün–rot (a)'), P('a_spread', 6.0, 0.0, 60.0, 'Farbstärke a'),
    P('b', 0.0, -60.0, 60.0, 'Farbe blau–gelb (b)'), P('b_spread', 6.0, 0.0, 60.0, 'Farbstärke b'),
    P('fx', 0.0, 0.0, 1.0, 'Effektbild (Blitz, S/W: Werte ganz übernehmen)'),
    P('dark', False, label='Schwarzbild'),
    P('darken', 2.0, -10.0, 20.0, 'etwas dunkler als die Clips'),
    P('white_max', 92.0, 50.0, 100.0, 'Lichter höchstens (L)'),
    P('flash_max', 88.0, 50.0, 100.0, 'Blitze höchstens (L)'),
    P('spot', True, label='Lichtkegel ums Gesicht, wenn die Vorlage viel dunkler ist'),
    P('lift', 2.0, 0.0, 30.0, 'höchstens so viel heller als der Clip (L), wenn die Vorlage heller ist'),
    P('spread', 1.35, 1.0, 2.5, 'Tonwerte höchstens so stark spreizen (dunkle Clips aufhellen)'),
    P('follow', 0.5, 0.0, 1.0, 'Farbe der Vorlage übernehmen (1 = einheitlicher Look über alle Clips)'),
    P('measure_t', -1.0, -1.0, 3600.0, 'Messbild der Clip-Farbe (s ab Blockanfang, -1 = jedes Bild)', anim=False),
    P('own', None, label='Clip-Farbe fest (leer = automatisch messen)', kind='data', anim=False)],
    desc='Licht und Farbe der Vorlage Bild für Bild: Tonkurve in 5 Stufen und Farbe (Lab); die Farbe der Clips wird je '
         'Szene an einem ruhigen Bild gemessen, damit nichts pumpt – getauschte Clips werden automatisch neu gemessen')
def ref_tone(rgb, p, ctx):
    ref = [float(p[k]) for k in TONE_KEYS]
    fx, dark = float(p['fx']), bool(p['dark'])
    own = None
    if fx < 0.5 and not dark:
        own = p['own'] or _own_at(p, ctx)
    out = map_tone(rgb, ref, fx, dark, own, float(p['darken']), float(p['white_max']), float(p['flash_max']), bool(p['spot']), float(p.get('lift', 2.0)),
                   float(p.get('spread', 1.35)), float(p.get('follow', 0.5)))
    m = (ctx.get('frame_shared') or {}).get('ref_mask')
    if m is not None and m.shape == out.shape[:2] and float(m.max()) > 0:
        out = out * (1.0 - m)[..., None]                       # Balken/Kreisblende bleiben rein schwarz
    return out


def _own_at(p, ctx):
    """Farbwerte der Clips (ohne Vorlagen-Ebenen) an einem ruhigen Bild der Szene – einmal je Block und Stand"""
    mt = float(p['measure_t'])
    fn = ctx.get('render_base')
    if mt < 0 or fn is None:
        return None
    T = float(ctx['T']) - float(ctx['t']) + mt
    cache = ctx.get('cache')
    key = ('ref_own', ctx.get('clip'), round(T, 4))
    if cache is not None and key in cache:
        return cache[key]
    own = tone_of(np.clip(fn(T), 0, 1).astype(np.float32))
    if cache is not None:
        cache[key] = own
    return own
