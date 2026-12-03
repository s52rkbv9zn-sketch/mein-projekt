"""Masken: Kreis/Ellipse, Rechteck (abgerundet), Vieleck, Freihand, Formen (Stern, Herz, Raute, Sechseck),
Verläufe (linear, radial) und automatische Personen-Maske (KI-Freistellung, falls Modell vorhanden).

Masken liegen im Clip-Raum (Koordinaten 0..1 des Quellbilds) und wandern mit der Transformation mit.
Maske im Projekt:
  {"id", "type", "mode": add|subtract|intersect|difference, "invert": false,
   "cx", "cy" (Mitte 0..1), "w", "h" (Größe als Anteil), "rotation" (Grad), "points" (lokal, -0.5..0.5 in w/h-Einheiten),
   "feather", "blur" (Anteil der kürzeren Bildseite), "expand" (Anteil, negativ = schrumpfen), "opacity",
   "radius" (Ecken bei rect), "shape", "sides", "angle" (Verlauf), "softness"}
Alle Zahlen und Punktlisten dürfen Keyframes haben.
"""
import math
import os

import numpy as np
import cv2

from . import anim
from .model import new_id
from .effects.stylize import shape_points

MASK_TYPES = ('circle', 'rect', 'polygon', 'freehand', 'shape', 'linear', 'radial', 'subject')
MASK_MODES = ('add', 'subtract', 'intersect', 'difference')

DEFAULTS = {'mode': 'add', 'invert': False, 'cx': 0.5, 'cy': 0.5, 'w': 0.5, 'h': 0.5, 'rotation': 0.0, 'points': None,
            'feather': 0.01, 'blur': 0.0, 'expand': 0.0, 'opacity': 1.0, 'radius': 0.0, 'shape': 'star', 'sides': 5,
            'angle': 90.0, 'softness': 0.3, 'on': True}


def new_mask(kind='circle', **kw):
    if kind not in MASK_TYPES:
        raise ValueError('Maskenart %r unbekannt (%s)' % (kind, ', '.join(MASK_TYPES)))
    m = dict(DEFAULTS)
    m.update(id=new_id('m'), type=kind)
    if kind in ('polygon', 'freehand') and 'points' not in kw:
        m['points'] = [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]
    if kind == 'linear':
        m.update(w=1.0, h=1.0, softness=0.4)
    m.update(kw)
    if m['mode'] not in MASK_MODES:
        raise ValueError('Maskenmodus %r unbekannt' % m['mode'])
    return m


def from_absolute_points(points, kind='freehand', **kw):
    """Punkte in Bildkoordinaten (0..1), z. B. aus dem Freihand-Zeichnen -> Maske mit Mitte und lokalen Punkten"""
    pts = np.array(points, np.float64)
    cx, cy = pts.mean(axis=0)
    w = max(pts[:, 0].max() - pts[:, 0].min(), 1e-3)
    h = max(pts[:, 1].max() - pts[:, 1].min(), 1e-3)
    local = [[(x - cx) / w, (y - cy) / h] for x, y in pts]
    return new_mask(kind, cx=float(cx), cy=float(cy), w=float(w), h=float(h), points=local, **kw)


def _catmull(points, n=12):
    p = np.array(points, np.float64)
    if len(p) < 3:
        return p
    out = []
    m = len(p)
    for i in range(m):
        p0, p1, p2, p3 = p[(i - 1) % m], p[i], p[(i + 1) % m], p[(i + 2) % m]
        for k in range(n):
            t = k / n
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    return np.array(out)


def _outline(m, W, H):
    """Umriss in Pixelkoordinaten (Liste von Punkten) für flächige Masken"""
    cx, cy, w, h = m['cx'] * W, m['cy'] * H, m['w'] * W, m['h'] * H
    a = math.radians(m['rotation'])
    ca, sa = math.cos(a), math.sin(a)
    t = m['type']
    if t == 'circle':
        loc = [(0.5 * math.cos(2 * math.pi * i / 128), 0.5 * math.sin(2 * math.pi * i / 128)) for i in range(128)]
    elif t == 'rect':
        r = max(0.0, min(m['radius'], 0.5))
        if r <= 0:
            loc = [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)]
        else:
            loc = []
            rx, ry = r * min(w, h) / max(w, 1e-6), r * min(w, h) / max(h, 1e-6)
            for (qx, qy, a0) in ((0.5 - rx, -0.5 + ry, -90), (0.5 - rx, 0.5 - ry, 0), (-0.5 + rx, 0.5 - ry, 90), (-0.5 + rx, -0.5 + ry, 180)):
                for k in range(9):
                    ang = math.radians(a0 + 90 * k / 8)
                    loc.append((qx + rx * math.cos(ang), qy + ry * math.sin(ang)))
    elif t == 'shape':
        loc = [(x * 0.5, y * 0.5) for x, y in shape_points(m['shape'], int(m['sides']), 0.45, 0.0)]
    elif t == 'freehand':
        loc = [tuple(p) for p in _catmull(m['points'] or [], 10)]
    else:
        loc = [tuple(p) for p in (m['points'] or [])]
    pts = []
    for x, y in loc:
        px, py = x * w, y * h
        pts.append((cx + px * ca - py * sa, cy + px * sa + py * ca))
    return pts


_RVM = None


def _rvm_path():
    here = os.path.dirname(os.path.abspath(__file__))
    cands = [os.environ.get('STAREDIT_RVM', ''), os.path.join(os.environ.get('AI_MODELS', ''), 'rvm_resnet50_fp32.onnx'),
             os.path.join(here, '..', 'models', 'rvm_resnet50_fp32.onnx'), os.path.join(here, '..', 'models', 'rvm_mobilenetv3_fp32.onnx')]
    return next((c for c in cands if c and os.path.exists(c)), None)


def subject_available():
    """ist das Freistell-Modell für Personen-Masken da?"""
    return _RVM is not None or _rvm_path() is not None


def _rvm_session():
    global _RVM
    if _RVM is None:
        path = _rvm_path()
        if path is None:
            raise RuntimeError('Personen-Maske braucht das Freistell-Modell (RobustVideoMatting ONNX). Pfad über STAREDIT_RVM angeben.')
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = os.cpu_count() or 4
        _RVM = ort.InferenceSession(path, so, providers=['CPUExecutionProvider'])
    return _RVM


_SUBJECT_CACHE = {}


def subject_alpha(img_rgb, key=None, internal=512):
    """KI-Freistellung der Person (Alpha 0..1) für ein Quellbild"""
    if key is not None and key in _SUBJECT_CACHE:
        return _SUBJECT_CACHE[key]
    sess = _rvm_session()
    h, w = img_rgb.shape[:2]
    src = (img_rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
    ratio = np.array([min(1.0, internal / max(h, w))], np.float32)
    rec = [np.zeros((1, 1, 1, 1), np.float32)] * 4
    pha = None
    for _ in range(3):
        _, pha, *rec = sess.run(None, {'src': src, 'r1i': rec[0], 'r2i': rec[1], 'r3i': rec[2], 'r4i': rec[3], 'downsample_ratio': ratio})
    a = pha[0, 0].astype(np.float32)
    if key is not None:
        if len(_SUBJECT_CACHE) > 64:
            _SUBJECT_CACHE.clear()
        _SUBJECT_CACHE[key] = a
    return a


def render_mask(spec, t, W, H, src_img=None, src_key=None):
    """eine Maske als float32 (H, W) 0..1. Weiche Masken werden verkleinert gerechnet und hochskaliert."""
    m = dict(DEFAULTS)
    for k, v in spec.items():
        m[k] = anim.value(v, t) if k not in ('id', 'type', 'mode') else v
    if not m.get('on', True):
        return None
    sig_full = (m['feather'] * 0.5 + m['blur']) * min(W, H)
    if m['type'] != 'subject' and sig_full > 6.0 and max(W, H) > 64:
        f = max(0.12, 3.0 / sig_full)
        w2, h2 = max(8, int(round(W * f))), max(8, int(round(H * f)))
        small = _render_mask_full(m, t, w2, h2, None, None)
        return cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)
    return _render_mask_full(m, t, W, H, src_img, src_key)


def _render_mask_full(m, t, W, H, src_img, src_key):
    t_ = m['type']
    ref = min(W, H)
    if t_ == 'linear':
        a = math.radians(m['angle'])
        gx, gy = np.meshgrid(np.linspace(0, 1, W, dtype=np.float32), np.linspace(0, 1, H, dtype=np.float32))
        d = (gx - m['cx']) * math.cos(a) * W / ref + (gy - m['cy']) * math.sin(a) * H / ref
        out = np.clip(0.5 + d / max(m['softness'], 1e-3), 0, 1)
    elif t_ == 'radial':
        gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        rx, ry = max(m['w'] * W / 2, 1), max(m['h'] * H / 2, 1)
        d = np.sqrt(((gx - m['cx'] * W) / rx) ** 2 + ((gy - m['cy'] * H) / ry) ** 2)
        s = max(m['softness'], 1e-3)
        out = np.clip((1 - d) / s + 0.5 * 0, 0, 1)
    elif t_ == 'subject':
        if src_img is None or not subject_available():   # ohne Modell (z. B. Projekt von anderem Rechner): Maske aus
            return None
        a = subject_alpha(src_img, src_key)
        out = cv2.resize(a, (W, H), interpolation=cv2.INTER_LINEAR) if a.shape != (H, W) else a
    else:
        pts = _outline(m, W, H)
        out = np.zeros((H, W), np.float32)
        if len(pts) >= 3:
            poly = np.array([[int(round(x * 16)), int(round(y * 16))] for x, y in pts], np.int32)
            cv2.fillPoly(out, [poly], 1.0, cv2.LINE_AA, shift=4)
    e = m['expand'] * ref
    if abs(e) >= 0.5:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(abs(e)) * 2 + 1, int(abs(e)) * 2 + 1))
        out = cv2.dilate(out, k) if e > 0 else cv2.erode(out, k)
    sig = (m['feather'] * 0.5 + m['blur']) * ref
    if sig >= 0.3:
        out = cv2.GaussianBlur(out, (0, 0), sig)
    out = out * float(m['opacity'])
    if m['invert']:
        out = 1.0 - out
    return out.astype(np.float32)


def combine(masks, t, W, H, src_img=None, src_key=None):
    """alle Masken eines Clips zu einem Alpha (H, W) verrechnen; None = keine Masken"""
    active = [mk for mk in masks if mk.get('on', True)]
    if not active:
        return None
    first_mode = active[0].get('mode', 'add')
    res = np.zeros((H, W), np.float32) if first_mode == 'add' else np.ones((H, W), np.float32)
    for mk in active:
        a = render_mask(mk, t, W, H, src_img, src_key)
        if a is None:
            continue
        mode = mk.get('mode', 'add')
        if mode == 'add':
            res = 1 - (1 - res) * (1 - a)
        elif mode == 'subtract':
            res = res * (1 - a)
        elif mode == 'intersect':
            res = res * a
        elif mode == 'difference':
            res = np.abs(res - a)
    return np.clip(res, 0, 1)
