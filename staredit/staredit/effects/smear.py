"""Bewegungsunschärfe nach Art, wie in Edit-Apps: Wisch (linear, beliebiger Winkel), Zoom (strahlenförmig um einen
Mittelpunkt), Drehung (kreisförmig) und Spirale (dazwischen).

length = Verschiebung in Pixeln; bei Zoom/Drehung/Spirale im Abstand 0,3 * Bildbreite vom Mittelpunkt (die
Verschiebung wächst mit dem Abstand wie bei einer echten Kamera-Drehung oder -Zoomfahrt).
Zoom, Drehung und Spirale werden in (log-)Polarkoordinaten gerechnet: dort ist die Bewegung eine gerade Linie."""
import math

import numpy as np
import cv2

KINDS = ('gauss', 'linear', 'zoom', 'spin', 'spiral')


def line_kernel(dx, dy):
    """normierter Linienkern mit der Ausdehnung (dx, dy) Pixel, zentriert (Belichtung während der Bewegung)"""
    L = max(abs(dx), abs(dy))
    n = int(math.ceil(L)) * 2 + 1
    k = np.zeros((n, n), np.float32)
    c = n // 2
    steps = max(2, int(math.ceil(L * 2)) + 1)
    for s in np.linspace(-0.5, 0.5, steps):
        x, y = c + s * dx, c + s * dy
        x0, y0 = int(math.floor(x)), int(math.floor(y))
        fx, fy = x - x0, y - y0
        for xx, yy, ww in ((x0, y0, (1 - fx) * (1 - fy)), (x0 + 1, y0, fx * (1 - fy)),
                           (x0, y0 + 1, (1 - fx) * fy), (x0 + 1, y0 + 1, fx * fy)):
            if 0 <= xx < n and 0 <= yy < n:
                k[yy, xx] += ww
    return k / max(float(k.sum()), 1e-9)


def _down(img, length, keep=14.0):
    """sehr lange Verwischungen auf verkleinertem Bild rechnen (gleiches Ergebnis, viel schneller)"""
    H, W = img.shape[:2]
    d = max(1.0, length / keep)
    if d <= 1.25:
        return img, 1.0
    return cv2.resize(img, (max(8, int(round(W / d))), max(8, int(round(H / d)))), interpolation=cv2.INTER_AREA), d


def _up(small, d, W, H):
    if d <= 1.0:
        return small
    return cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)


def linear_blur(img, length, angle_deg):
    """Wisch-Unschärfe: Linie der Länge length (Pixel) im Winkel angle (Grad, Bildkoordinaten: 0 = waagerecht,
    90 = senkrecht nach unten)"""
    if length < 0.6:
        return img
    H, W = img.shape[:2]
    small, d = _down(img, length, 24.0)
    ln = length / d
    a = math.radians(angle_deg)
    dx, dy = ln * math.cos(a), ln * math.sin(a)
    if abs(dy) < 0.3 and ln >= 1.5:
        out = cv2.blur(small, (max(1, int(round(ln))) | 1, 1), borderType=cv2.BORDER_REPLICATE)
    elif abs(dx) < 0.3 and ln >= 1.5:
        out = cv2.blur(small, (1, max(1, int(round(ln))) | 1), borderType=cv2.BORDER_REPLICATE)
    else:
        out = cv2.filter2D(small, -1, line_kernel(dx, dy), borderType=cv2.BORDER_REPLICATE)
    return _up(out, d, W, H)


_POLAR = {}


def _polar_maps(W, H, cx, cy, pad_rows):
    """Abbildungen Bild -> log-Polarbild (x: log Radius, y: Winkel, oben/unten um pad Zeilen rundherum fortgesetzt) und
    zurück; Randpixel werden fortgesetzt statt schwarz (sonst dunkeln die Bildränder ein)"""
    key = (W, H, round(cx, 4), round(cy, 4), pad_rows)
    m = _POLAR.get(key)
    if m is not None:
        return m
    c = (cx * W, cy * H)
    R = math.hypot(max(c[0], W - c[0]), max(c[1], H - c[1])) + 2.0
    nr = int(2 * max(W, H))
    na = int(2 * math.pi * R * 0.75)
    Klog = nr / math.log(R)
    Kang = na / (2 * math.pi)
    rho = np.arange(nr, dtype=np.float32)
    phi = (np.arange(-pad_rows, na + pad_rows, dtype=np.float32)) / Kang
    rr = np.exp(rho / Klog)[None, :]
    fx = (c[0] + rr * np.cos(phi)[:, None]).astype(np.float32)
    fy = (c[1] + rr * np.sin(phi)[:, None]).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx, dy = xx - c[0], yy - c[1]
    r = np.maximum(np.hypot(dx, dy), 1.0)
    ix = (np.log(r) * Klog).astype(np.float32)
    iy = ((np.arctan2(dy, dx) % (2 * np.pi)) * Kang + pad_rows).astype(np.float32)
    m = (fx, fy, ix, iy, Klog, Kang)
    if len(_POLAR) > 6:
        _POLAR.clear()
    _POLAR[key] = m
    return m


def radial_blur(img, length, cx=0.5, cy=0.5, beta_deg=0.0):
    """beta 0: Zoom (strahlenförmig), 90: Drehung (kreisförmig), dazwischen Spirale. (cx, cy): Mittelpunkt in
    Anteilen von Breite und Höhe"""
    if length < 0.6:
        return img
    H0, W0 = img.shape[:2]
    small, d = _down(img, length, 20.0)
    H, W = small.shape[:2]
    ln = length / d
    rref = 0.3 * W
    b = math.radians(beta_deg)
    cb = math.cos(b)
    dlog = math.copysign(math.log1p(abs(ln * cb) / rref), cb)
    dth = ln * math.sin(b) / rref
    R = math.hypot(max(cx * W, W - cx * W), max(cy * H, H - cy * H)) + 2.0
    Kang0 = int(2 * math.pi * R * 0.75) / (2 * math.pi)
    need = int(math.ceil(abs(dth * Kang0) / 2.0)) + 3
    pad = 8
    while pad < need:
        pad *= 2                                                # wenige Größen: Abbildungen bleiben im Zwischenspeicher
    fx, fy, ix, iy, Klog, Kang = _polar_maps(W, H, float(cx), float(cy), pad)
    pol = cv2.remap(np.ascontiguousarray(small), fx, fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    polb = cv2.filter2D(pol, -1, line_kernel(dlog * Klog, dth * Kang), borderType=cv2.BORDER_REPLICATE)
    out = cv2.remap(polb, ix, iy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return _up(out, d, W0, H0)


def smear(img, kind, length, cx=0.5, cy=0.5, angle=0.0):
    """Verwischung nach Art: 'linear' (angle = Richtung), 'zoom', 'spin', 'spiral' (angle = Winkel zur
    Strahlrichtung) um (cx, cy); sonst Gauß (length / 2,5 als Sigma)"""
    if kind == 'linear':
        return linear_blur(img, length, angle)
    if kind == 'zoom':
        return radial_blur(img, length, cx, cy, 0.0)
    if kind == 'spin':
        return radial_blur(img, length, cx, cy, 90.0)
    if kind == 'spiral':
        return radial_blur(img, length, cx, cy, angle)
    if length < 0.3:
        return img
    s = length / 2.5
    return cv2.GaussianBlur(img, (0, 0), s)
