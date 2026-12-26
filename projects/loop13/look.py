"""Farblook der Vorlage: Verteilung der Helligkeit je Slot + Teiltonung (Schatten neutral, dunkle Mitten magenta-lila,
Lichter creme). Die Werte stehen in ref_look.json (messen.py)."""
import cv2
import numpy as np

QP = np.array([0, 2, 5, 10, 25, 40, 50, 60, 75, 85, 90, 95, 98, 99.5, 100.])


def lab(img):
    return cv2.cvtColor(np.clip(img, 0, 1).astype(np.float32), cv2.COLOR_BGR2LAB)


def bgr(l):
    return np.clip(cv2.cvtColor(l.astype(np.float32), cv2.COLOR_LAB2BGR), 0, 1)


def quant(L):
    return np.percentile(L, QP)


def tonkurve(q_ein, q_ziel, stark=0.85, steig_max=3.0):
    """Tonwertkurve (0..100 → 0..100), die die Verteilung des Clips auf die des Vorlagen-Slots bringt; glatt und monoton,
    Steigung begrenzt (sonst Rauschen und Stufen in dunklen Flächen)"""
    x = np.maximum.accumulate(q_ein + np.arange(len(q_ein)) * 1e-3)
    g = np.arange(0, 100.5, 0.5)
    y = np.interp(g, np.r_[0, x, 100.001], np.r_[0, q_ziel, max(100, q_ziel[-1])])
    y = stark * y + (1 - stark) * g
    d = np.clip(np.diff(y), 0.05 * 0.5, steig_max * 0.5)
    d = cv2.GaussianBlur(np.pad(d, 12, 'edge')[None].astype(np.float32), (0, 0), 6)[0][12:-12]
    y = np.r_[0, np.cumsum(d)]
    if y[-1] > 100:
        y *= 100 / y[-1]
    return g, y


def anwenden(img, kurve, ton, saett=0.42, bloom=0.22, mittel=(0, 0)):
    """img float BGR → Look. ton = {'L': [...], 'a': [...], 'b': [...]}: Farbe je Helligkeit (Vorlage); saett = Rest der eigenen Farbe,
    mittel = mittlere eigene Farbe (wird abgezogen, damit der Farbton der Vorlage genau getroffen wird)"""
    l = lab(img)
    L0 = l[..., 0]
    L = np.interp(L0, *kurve).astype(np.float32)
    fein = L0 - cv2.GaussianBlur(L0, (0, 0), 1.2 * img.shape[0] / 1080)          # Zeichnung bleibt klar
    L = np.clip(L + 0.35 * fein, 0, 100)
    k = np.clip(L / np.maximum(L0, 4), 0.25, 1.0)                               # beim Abdunkeln Farbe mitnehmen
    w = np.clip(L / 12, 0, 1)                                                    # Schwarz bleibt neutral
    a = (l[..., 1] - mittel[0]) * saett * k * w + np.interp(L, ton['L'], ton['a']).astype(np.float32)
    b = (l[..., 2] - mittel[1]) * saett * k * w + np.interp(L, ton['L'], ton['b']).astype(np.float32)
    o = bgr(np.dstack([L, a, b]))
    s = img.shape[0] / 1080
    g = cv2.GaussianBlur(np.clip((o - 0.45) / 0.55, 0, 1), (0, 0), 12 * s)
    return 1 - (1 - o) * (1 - bloom * g)


def nachton(img, ton, stark=1.0, rest=0.3):
    """Teiltonung nach den Effekten neu setzen (Farbe folgt der endgültigen Helligkeit), rest = Anteil der vorhandenen Farbe"""
    l = lab(img)
    for i, c in ((1, 'a'), (2, 'b')):
        l[..., i] = rest * l[..., i] + (1 - rest) * stark * np.interp(l[..., 0], ton['L'], ton[c]).astype(np.float32)
    return bgr(l)


def vignette(n, stark=0.32):
    y, x = np.mgrid[0:n, 0:n].astype(np.float32) / (n - 1) * 2 - 1
    r = np.sqrt(x * x + y * y) / np.sqrt(2)
    return (1 - stark * np.clip((r - 0.35) / 0.65, 0, 1) ** 2)[..., None]


def saettigung(img, f):
    g = img @ np.float32([0.114, 0.587, 0.299])
    return g[..., None] + (img - g[..., None]) * f


def helligkeit(img, ziel, gmin=0.12, gmax=2.2, maske=None):
    """mittlere Helligkeit (0..255, grau) auf `ziel` bringen: dunkler = Verstärkung (Lichter werden grau wie in der Vorlage),
    heller = Belichtung (Lichter laufen weich aus)"""
    w = np.float32([0.114, 0.587, 0.299])
    kl = cv2.resize(img, (180, 180), interpolation=cv2.INTER_AREA)
    mw = np.ones(kl.shape[:2], np.float32) if maske is None else maske
    mw = mw / mw.sum()
    m = float(((kl @ w) * mw).sum()) * 255
    if ziel <= 0.5 or m < 0.3:
        return img * min(1.0, ziel / max(m, 0.3))
    if ziel < m:
        return img * max(gmin, ziel / m)
    lo, hi = 1.0, gmax
    for _ in range(14):
        g = (lo + hi) / 2
        if float((((1 - (1 - np.clip(kl, 0, 1)) ** g) @ w) * mw).sum()) * 255 < ziel:
            lo = g
        else:
            hi = g
    return 1 - (1 - np.clip(img, 0, 1)) ** lo
