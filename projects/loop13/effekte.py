"""Übergangs-Effekte der Vorlage 68d3e078 („13 Slots, 2 Runden“, 576×576, 30 fps).

Alle Bilder: float32 BGR 0..1, quadratisch. Alle Längen in Pixeln bei 1080 (werden mit `s = Kantenlänge/1080` umgerechnet).
Zufall ist je Bildnummer fest (seed), damit jeder Lauf gleich aussieht.
"""
import cv2
import numpy as np


def _s(img):
    return img.shape[0] / 1080.0


def _blur1d(img, laenge, achse):
    """Verwischen entlang einer Achse: Kasten (Bewegung) ∘ Gauß (weiche Enden), Rand wiederholt"""
    n = max(1, int(round(laenge * _s(img) * 0.75)) | 1)
    sig = max(0.3, laenge * _s(img) * 0.14)
    k = np.ones(n, np.float32) / n
    g = cv2.getGaussianKernel(int(sig * 6) | 1, sig).ravel().astype(np.float32)
    k = np.convolve(k, g)
    k = (k / k.sum()).astype(np.float32)
    one = np.ones(1, np.float32)
    return cv2.sepFilter2D(img, -1, one if achse else k, k if achse else one, borderType=cv2.BORDER_REPLICATE)


def motion_blur_v(img, laenge):
    return _blur1d(img, laenge, 1)


def motion_blur_h(img, laenge):
    return _blur1d(img, laenge, 0)


def strobe_v(img, laenge, n=5):
    """Verwischen aus wenigen Einzelbildern (Bild 62: man sieht die einzelnen Stufen)"""
    h = img.shape[0]
    out = np.zeros_like(img)
    for i in range(n):
        out += versetzt(img, dy=(i / (n - 1) - 0.5) * laenge / 1080, rand='kante')
    return motion_blur_v(out / n, laenge / n * 0.8)


def versetzt(img, dx=0.0, dy=0.0, zoom=1.0, rand='schwarz'):
    """Bild verschieben (Anteil der Kantenlänge) und um die Mitte vergrößern; rand: schwarz | kante"""
    h, w = img.shape[:2]
    M = np.float32([[zoom, 0, (1 - zoom) * w / 2 + dx * w], [0, zoom, (1 - zoom) * h / 2 + dy * h]])
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT if rand == 'schwarz' else cv2.BORDER_REPLICATE)


def flash(img, belichtung=1.6, weiss=0.0):
    """Überbelichtung; Lichter fressen aus, Schwarz bleibt schwarz (so ist es in der Vorlage), wahlweise Weiß darüber"""
    o = 1 - (1 - np.clip(img, 0, 1)) ** belichtung
    return o * (1 - weiss) + weiss


def vertical_slide(img, y0=0.0, y1=1.0, dy=0.0):
    """Bild um dy versetzt, nur der Streifen y0..y1 sichtbar, Rest schwarz"""
    h = img.shape[0]
    o = versetzt(img, dy=dy, rand='kante')
    o[:int(round(y0 * h))] = 0
    o[int(round(y1 * h)):] = 0
    return o


def wave_glitch(img, amp=55, welle=28, seed=0, zeilenweise=1.0, halb=None):
    """Waagerechter Versatz je Zeile aus bandbegrenztem Rauschen (Zacken ungleich groß wie in der Vorlage).
    zeilenweise < 1: Versatz ändert sich zusätzlich über die Breite. halb: nur bis zu dieser Höhe sichtbar, darunter schwarz"""
    h, w = img.shape[:2]
    s = _s(img)
    rng = np.random.default_rng(seed)
    n = int(np.ceil(1080 / (welle / 2))) + 4
    v = rng.uniform(0.35, 1.0, n) * np.where(np.arange(n) % 2, 1, -1)          # Zacken abwechselnd links/rechts
    pos = np.cumsum(rng.uniform(0.6, 1.4, n)) * welle / 2 * s
    dz = np.interp(np.arange(h), pos, v).astype(np.float32)
    dz = cv2.GaussianBlur(dz[:, None], (1, 3), 0.8)
    env = cv2.GaussianBlur(rng.uniform(0.5, 1.3, (h, 1)).astype(np.float32), (1, 2 * int(40 * s) + 1), 0)
    d = dz * env / env.mean() * amp * s
    d = np.repeat(d, w, 1)
    if zeilenweise < 1:
        q = cv2.resize(rng.uniform(0, 1, (4, 4)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        d = d * (zeilenweise + (1 - zeilenweise) * 2 * q)
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    o = cv2.remap(img, xx + d, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if halb:
        o[int(round(halb * h)):] = 0
    return o


def slice_glitch(img, streifen, anderes=None, umlauf=True):
    """Waagerechte Streifen (y0, y1, dx[, quelle]) seitlich versetzt; quelle 1 = Streifen aus dem anderen Clip"""
    h, w = img.shape[:2]
    o = img.copy()
    for st in streifen:
        y0, y1, dx = st[:3]
        a, b = int(round(y0 * h)), int(round(y1 * h))
        src = anderes if (len(st) > 3 and st[3] and anderes is not None) else img
        z = np.roll(src[a:b], int(round(dx * w)), 1) if umlauf else versetzt(src, dx=dx, rand='kante')[a:b]
        o[a:b] = z
    return o


def block_tear(img, streifen, seed=0, bloecke=6, vorher=None):
    """Risse: Streifen versetzt, dazu flache Rechtecke, die aus einer anderen Stelle der Zeile (oder dem alten Clip) stammen"""
    h, w = img.shape[:2]
    o = slice_glitch(img, streifen)
    rng = np.random.default_rng(seed)
    kanten = [y for st in streifen for y in st[:2] if 0.02 < y < 0.98] or [0.5]
    for _ in range(bloecke):
        bh = int(rng.uniform(0.008, 0.03) * h)
        bw = int(rng.uniform(0.12, 0.5) * w)
        y = int(np.clip(rng.choice(kanten) * h - bh * rng.integers(0, 2), 0, h - bh))
        x = int(rng.uniform(0, w - bw))
        sx = int(np.clip(x + rng.uniform(-0.3, 0.3) * w, 0, w - bw))
        q = vorher if (vorher is not None and rng.random() < 0.3) else img
        o[y:y + bh, x:x + bw] = q[y:y + bh, sx:sx + bw]
    return o


def echo_ghost(alt, neu, w):
    """Überblendung, in der beide Clips weiterlaufen (Doppelbelichtung); w = Anteil des neuen Clips (gemessen)"""
    return alt * (1 - w) + neu * w


def ghost_fade_in(img, hell=1.0, versatz=15, deck=0.35):
    """Einblenden aus dem Dunkeln mit leichter Doppelbelichtung"""
    d = versatz / 1080
    g = versetzt(img, dx=d, dy=-d * 0.5, rand='kante')
    return (img * (1 - deck) + g * deck) * hell


def dark_dip(img, hell=0.3):
    return img * hell


def toenung(img, a, b, rest=0.3):
    """Farbstich für einzelne Übergangsbilder (Vorlage 176/401: violett, 203: rot); a/b = Lab-Zielfarbe, rest = Anteil eigene Farbe"""
    l = cv2.cvtColor(np.clip(img, 0, 1), cv2.COLOR_BGR2LAB)
    w = np.clip(l[..., 0] / 14, 0, 1) * np.clip((95 - l[..., 0]) / 40, 0, 1)
    l[..., 1] = l[..., 1] * rest + a * w
    l[..., 2] = l[..., 2] * rest + b * w
    return np.clip(cv2.cvtColor(l, cv2.COLOR_LAB2BGR), 0, 1)


def staub(img, bild, dichte=1.0):
    """Kleine helle Staubpunkte wie in der Vorlage (gemessen: 4–16 je Bild, 2–5 px bei 576, einzeln, jedes Bild neu)"""
    h, w = img.shape[:2]
    s = h / 576
    rng = np.random.default_rng(90000 + bild)
    lay = np.zeros((h, w), np.float32)
    for _ in range(int(rng.integers(5, 14) * dichte)):
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        r = rng.uniform(0.7, 1.6) * s
        a = rng.choice([0.08, 0.15, 0.3, 0.55], p=[0.35, 0.3, 0.2, 0.15])
        ang, l = rng.uniform(0, np.pi), rng.uniform(0, 2.2) * s
        p0 = (int((x - np.cos(ang) * l) * 16), int((y - np.sin(ang) * l) * 16))
        p1 = (int((x + np.cos(ang) * l) * 16), int((y + np.sin(ang) * l) * 16))
        cv2.line(lay, p0, p1, float(a), max(1, int(round(r))), cv2.LINE_AA, 4)
    lay = cv2.GaussianBlur(lay, (0, 0), 0.5 * s)
    return 1 - (1 - img) * (1 - lay[..., None])


def korn(img, bild, staerke=0.012):
    rng = np.random.default_rng(50000 + bild)
    n = cv2.GaussianBlur(rng.normal(0, 1, img.shape[:2]).astype(np.float32), (0, 0), 0.7 * max(1, _s(img)))
    n *= staerke / max(1e-6, float(n.std()))
    l = img.mean(2)
    return img + (n * (0.35 + 1.3 * np.sqrt(np.clip(l, 0, 1)) * (1 - 0.5 * l)))[..., None]
