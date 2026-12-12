"""Helligkeits-Folger v16: Ziel je Bild aus der Vorlage (Rohbild-Index, rechts 20 % weg, 160x100 grau).
In den 15 Übergangsfenstern und im Intro voll, sonst Zug PULL zur geglätteten Vorlage.
Abdunkeln = Multiplizieren, Aufhellen = weicher Bloom (Screen mit großem Weichzeichner)."""
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter1d

WINS = [0.53, 0.66, 1.20, 2.42, 3.01, 3.87, 4.33, 5.16, 5.71, 6.38, 7.60, 8.19, 8.92, 9.51, 9.91]
INTRO = [(0, 32), (311, 343)]


def weights(N, pull=0.35, pre=3, post=22, taper=5):
    w = np.full(N, pull, np.float32)
    full = np.zeros(N, bool)
    for t in WINS:
        n0 = int(t * 60)
        full[max(0, n0 - pre):min(N, n0 + post + 1)] = True
    for a, b in INTRO:
        full[a:min(N, b)] = True
    w[full] = 1.0
    # weiche Ränder
    idx = np.where(full)[0]
    dist = np.full(N, 1e9)
    for i in range(N):
        if not full[i]:
            dist[i] = np.min(np.abs(idx - i))
    ramp = np.clip(1 - (dist - 0) / (taper + 1), 0, 1)
    w = np.maximum(w, pull + (1 - pull) * ramp)
    return w, full


def targets(ref, N, pull=0.35, smooth=4.0):
    ref = np.asarray(ref, np.float32)[:N]
    rs = gaussian_filter1d(ref, smooth, mode='nearest')
    w, full = weights(N, pull)
    T = np.where(full, ref, rs)
    # Übergang Ziel exakt/geglättet weich
    k = (w - pull) / (1 - pull)
    T = k * ref + (1 - k) * rs
    return T.astype(np.float32), w


def mean160(img):
    """img float 0..1 (H,W) -> Mittel wie die Messung (160x100 area, 0..255)"""
    return float(cv2.resize(img, (160, 100), interpolation=cv2.INTER_AREA).mean() * 255)


def bloom_base(img, sig=None):
    H, W = img.shape
    s = sig or W * 0.035
    sm = cv2.resize(img, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    b = cv2.GaussianBlur(sm, (0, 0), s / 4)
    b2 = cv2.GaussianBlur(sm, (0, 0), s)
    g = np.clip(0.65 * b + 0.35 * b2, 0, 1)
    g = g / max(float(g.max()), 1e-3)
    g = 0.25 + 0.75 * g ** 0.8            # auch dunkle Stellen etwas Schleier, Licht stärker
    return cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR)


def apply(img, target, w=1.0, tol=0.25, protect=None):
    """img float32 0..1; Ziel 0..255; w = Gewicht (Ziel = m + w*(target-m)). Gibt (img, m0, m1, mode) zurück."""
    m0 = mean160(img)
    goal = m0 + w * (target - m0)
    if abs(goal - m0) < tol:
        return img, m0, m0, 0
    if goal < m0:
        out = img * (goal / max(m0, 1e-3))
        for _ in range(2):
            m1 = mean160(out)
            if m1 < 1e-3 or abs(m1 - goal) < tol:
                break
            out = out * (goal / m1)
        return out, m0, mean160(out), -1
    g = bloom_base(img)
    if protect is not None:
        g = g * (1 - 0.6 * protect)
    lo, hi = 0.0, 1.0

    def f(a):
        return np.clip(img + (1 - img) * a * g, 0, 1)
    if mean160(f(1.0)) < goal:            # Bloom reicht nicht: zusätzlich Gamma
        base = f(1.0)
        glo, ghi = 0.3, 1.0
        for _ in range(14):
            gm = 0.5 * (glo + ghi)
            if mean160(np.power(base, gm)) < goal:
                ghi = gm
            else:
                glo = gm
        out = np.power(base, ghi)
        return out, m0, mean160(out), 2
    for _ in range(14):
        a = 0.5 * (lo + hi)
        if mean160(f(a)) < goal:
            lo = a
        else:
            hi = a
    out = f(hi)
    return out, m0, mean160(out), 1
