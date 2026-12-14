"""Freisteller für Start- und Schlussbild.

KI-Matte mit RobustVideoMatting (projects/gta-hyunjin/matte.py, onnxruntime), danach gesäubert:
Kante gehärtet (graue Schleier vor dunklen Hintergrundflecken fallen weg), kleine Inseln entfernt,
Randfarbe aus dem RVM-Vordergrund (kein Hintergrund-Grau an Haaren). Bildränder, an denen die Person
abgeschnitten ist, liegen beim Einsetzen am Bildrand der Folie oder werden weich ausgeblendet."""
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def sstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def get_matte(img_path, cache_dir, model=None, internal=1024):
    """Alpha (0..1) und RVM-Vordergrund (BGR uint8); Ergebnis wird im cache_dir abgelegt."""
    name = os.path.splitext(os.path.basename(img_path))[0]
    pa = os.path.join(cache_dir, '%s_%d_alpha.png' % (name, internal))
    pf = os.path.join(cache_dir, '%s_%d_fgr.png' % (name, internal))
    if not (os.path.exists(pa) and os.path.exists(pf)):
        model = model or os.environ.get('RVM_MODEL')
        if not model or not os.path.exists(model):
            raise SystemExit('RVM-Modell fehlt (RVM_MODEL=…/rvm_resnet50_fp32.onnx)')
        import onnxruntime as ort
        sys.path.insert(0, os.path.join(HERE, '..', 'gta-hyunjin'))
        from matte import matte
        so = ort.SessionOptions()
        so.intra_op_num_threads = os.cpu_count() or 4
        sess = ort.InferenceSession(model, so, providers=['CPUExecutionProvider'])
        a, f = matte(sess, cv2.imread(img_path), iters=6, internal=internal)
        os.makedirs(cache_dir, exist_ok=True)
        cv2.imwrite(pa, (a * 255).clip(0, 255).astype(np.uint8))
        cv2.imwrite(pf, f)
    return cv2.imread(pa, 0).astype(np.float32) / 255, cv2.imread(pf)


def clean_alpha(alpha, lo=0.3, hi=0.85, min_area=3000, near=6):
    a = sstep(lo, hi, alpha)
    n, lab, st, _ = cv2.connectedComponentsWithStats((a > 0.5).astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= min_area
    km = keep[lab].astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * near + 1, 2 * near + 1))
    a = a * cv2.dilate(km, k)                    # lose Flecken weit weg vom Körper fallen weg
    return cv2.GaussianBlur(a, (0, 0), 0.6)


def cutout(img_path, cache_dir, fade=None, close=None, **kw):
    """RGBA (float 0..1, RGB-Reihenfolge) des gesäuberten Freistellers.
    fade: {'top': px, 'bottom': px, 'left': px, 'right': px} weiche Ausblendung an abgeschnittenen Rändern;
          'top_round': Tiefe in px = Ausblendung oben als Bogen (am Rand der Schnittkante tiefer, wie ein Kopf).
    close: [[x0, y0, x1, y1, k], …] Lücken bis k px in diesem Bereich füllen (z. B. gestreifter Stoff,
           dessen dunkle Streifen die KI für Hintergrund hält)."""
    raw, fgr = get_matte(img_path, cache_dir)
    src = cv2.imread(img_path).astype(np.float32) / 255
    raw = raw.copy()
    for x0, y0, x1, y1, k in close or []:
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        raw[y0:y1, x0:x1] = cv2.morphologyEx(raw[y0:y1, x0:x1], cv2.MORPH_CLOSE, ker)
    a = clean_alpha(raw, **kw)
    w = sstep(0.88, 0.99, raw)[..., None]       # innen Originalfarbe, am Rand RVM-Vordergrund
    col = src * w + fgr.astype(np.float32) / 255 * (1 - w)
    h, wd = a.shape
    fade = dict(fade or {})
    depth = fade.pop('top_round', 0)
    for side, px in fade.items():
        if px <= 0:
            continue
        if side == 'top':
            yb = np.zeros(wd, np.float32)
            xs = np.where(a[0] > 0.15)[0]
            if depth > 0 and xs.size:
                xc, hw = (xs[0] + xs[-1]) / 2, (xs[-1] - xs[0]) / 2 + 1
                yb = np.minimum(depth * ((np.arange(wd) - xc) / hw) ** 2, depth).astype(np.float32)
            yy = np.arange(h, dtype=np.float32)[:, None]
            a *= sstep(yb[None], yb[None] + px, yy)
        elif side == 'bottom':
            a *= sstep(0, px, np.arange(h, dtype=np.float32)[::-1])[:, None]
        elif side == 'left':
            a *= sstep(0, px, np.arange(wd, dtype=np.float32))[None]
        elif side == 'right':
            a *= sstep(0, px, np.arange(wd, dtype=np.float32)[::-1])[None]
    return np.dstack([col[..., ::-1], a]).astype(np.float32)


def place(canvas, rgba, scale, x, y):
    """Freisteller skaliert an (x, y) (linke obere Ecke des Fotos) auf die Leinwand (float RGB) legen.
    Gibt die eingesetzte Alpha-Ebene in Leinwandgröße zurück."""
    h, w = rgba.shape[:2]
    nw, nh = int(round(w * scale)), int(round(h * scale))
    pm = rgba.copy()
    pm[..., :3] *= pm[..., 3:]
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LANCZOS4
    pm = np.clip(cv2.resize(pm, (nw, nh), interpolation=interp), 0, 1)
    H, W = canvas.shape[:2]
    x, y = int(round(x)), int(round(y))
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + nw), min(H, y + nh)
    full = np.zeros((H, W), np.float32)
    if x1 <= x0 or y1 <= y0:
        return full
    part = pm[y0 - y:y1 - y, x0 - x:x1 - x]
    al = part[..., 3:]
    canvas[y0:y1, x0:x1] = canvas[y0:y1, x0:x1] * (1 - al) + part[..., :3]
    full[y0:y1, x0:x1] = al[..., 0]
    return full
