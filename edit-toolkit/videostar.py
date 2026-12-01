"""Video-Star-Werkzeugkasten: Kamera-Übergänge und Effekte wie in Edit-Apps (Video Star „Transform“/„Keyframes“, CapCut), mit
weichen Kurven (Ease) und echter Bewegungsunschärfe. Für neue Edits: entweder den gemessenen Kameraweg einer Vorlage nehmen
(projects/hyunjin-fancammix: measure_motion.py) oder die Bausteine hier kombinieren.

Kamera = (zoom, winkel, dx, dy): Zoom um die Bildmitte (1 = unverändert), Drehung in Grad, Verschiebung in Ausgabepixeln.

    from videostar import ease, Keys, render_cam, whip, zoom_punch, spin, shake, flash, rgb_split, glow, velocity_times

    k = Keys([(0, 1.0, 'out'), (10, 1.3)])          # Zoom von 1 auf 1,3 in 10 Bildern, abbremsend (Kurve gilt ab dem Keyframe)
    cam = [(k(t), 0, 0, 0) for t in range(12)]
    bild = render_cam(src, cam, t, out=(1080, 1080))   # mit Bewegungsunschärfe aus cam[t-1], cam[t+1]

Übergänge liefern je Bild die Kamera für den alten (vor dem Schnitt) und den neuen Clip (nach dem Schnitt):
    whip(n_out=4, n_in=6, weite=0.5, richtung='links')   Wischer (beschleunigt raus, bremst rein)
    zoom_punch(n=4, staerke=0.25)                        Zoom-Stoß vor/nach dem Schnitt
    spin(n_out=4, n_in=6, grad=180)                      Dreh-Übergang mit Zoom
    shake(n=6, staerke=18, seed=1)                       Wackeln auf dem Takt, abklingend
Tempo-Rampen (Velocity): velocity_times(n, quell_dauer, kurve) -> Quellzeiten; die Bilder dazu mit KI-Zwischenbildern
    (edit-toolkit/ai/rife.py) holen, dann wirkt die Zeitlupe flüssig.
"""
import math
import numpy as np
import cv2


# ------------------------------------------------------------------------------------------------ Kurven
def ease(name, x):
    """Verlaufskurven wie in Edit-Apps: x 0..1 -> 0..1"""
    x = float(np.clip(x, 0.0, 1.0))
    if name == 'linear':
        return x
    if name == 'in':                      # langsam anfangen, schnell enden
        return x ** 3
    if name == 'out':                     # schnell anfangen, weich abbremsen
        return 1 - (1 - x) ** 3
    if name == 'inout':
        return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2
    if name == 'expo_in':
        return 0.0 if x == 0 else 2 ** (10 * x - 10)
    if name == 'expo_out':
        return 1.0 if x == 1 else 1 - 2 ** (-10 * x)
    if name == 'back_out':                # leicht über das Ziel hinaus, dann zurück („Pop“)
        c1, c3 = 1.70158, 2.70158
        return 1 + c3 * (x - 1) ** 3 + c1 * (x - 1) ** 2
    raise ValueError(name)


class Keys:
    """Keyframes: Liste (bild, wert[, kurve zum nächsten]) -> Wert zu jeder (auch gebrochenen) Bildzeit"""

    def __init__(self, keys):
        self.k = sorted([(float(k[0]), float(k[1]), k[2] if len(k) > 2 else 'inout') for k in keys])

    def __call__(self, t):
        k = self.k
        if t <= k[0][0]:
            return k[0][1]
        for (t0, v0, e), (t1, v1, _) in zip(k, k[1:]):
            if t <= t1:
                return v0 + (v1 - v0) * ease(e, (t - t0) / max(t1 - t0, 1e-9))
        return k[-1][1]


# ------------------------------------------------------------------------------------------------ Kamera mit Bewegungsunschärfe
def cam_matrix(cam, out, src_shape, base_scale=None):
    """Abbildung Quelle -> Ausgabe: Quelle bildfüllend eingepasst (base_scale), dann Kamera um die Ausgabemitte:
    Zoom z, Drehung (Grad, gegen den Uhrzeigersinn), Verschiebung (dx, dy) in Ausgabepixeln"""
    z, ang, dx, dy = cam
    W, H = out
    h, w = src_shape[:2]
    s0 = base_scale if base_scale is not None else max(W / w, H / h)
    a = math.radians(ang)
    al, be = z * s0 * math.cos(a), z * s0 * math.sin(a)
    A = np.array([[al, be], [-be, al]])
    t = np.array([W / 2.0 + dx, H / 2.0 + dy]) - A @ np.array([w / 2.0, h / 2.0])
    return np.hstack([A, t[:, None]]).astype(np.float32)


def _lerp_cam(a, b, u):
    za, zb = max(a[0], 1e-6), max(b[0], 1e-6)
    return (za * (zb / za) ** u, a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u, a[3] + (b[3] - a[3]) * u)


def render_cam(img, cams, t, out=(1080, 1080), shutter=0.5, max_samples=32, border=cv2.BORDER_REFLECT_101):
    """Bild zur Zeit t mit der Kamera cams[t]; Bewegungsunschärfe über die Kamerastellungen zwischen t-shutter/2 und t+shutter/2
    (Nachbarn cams[t-1], cams[t+1]; an den Enden wird die Bewegung fortgesetzt). Rand: gespiegelt (bei Wischern ohnehin verwischt;
    sonst die Kamera so wählen, dass kein Rand sichtbar wird: Zoom >= 1)."""
    n = len(cams)
    cur = cams[t]
    prv = cams[t - 1] if t > 0 else tuple(2 * np.array(cur) - np.array(cams[min(t + 1, n - 1)]))
    nxt = cams[t + 1] if t + 1 < n else tuple(2 * np.array(cur) - np.array(cams[max(t - 1, 0)]))
    h = shutter / 2
    pa, pb = _lerp_cam(cur, prv, h), _lerp_cam(cur, nxt, h)
    W, H = out
    corners = np.array([[0, 0], [W, 0], [0, H], [W, H]], np.float32)

    def where(c):
        M = cam_matrix(c, out, img.shape)
        Mi = cv2.invertAffineTransform(M)
        return corners @ Mi[:, :2].T + Mi[:, 2]

    disp = np.abs(where(pa) - where(pb)).max() * (W / img.shape[1])
    N = int(np.clip(np.ceil(disp / 3.0), 1, max_samples))
    acc = np.zeros((H, W, 3), np.float32)
    for j in range(N):
        u = (j + 0.5) / N * 2 - 1
        c = _lerp_cam(cur, pa, -u) if u < 0 else _lerp_cam(cur, pb, u)
        acc += cv2.warpAffine(img, cam_matrix(c, out, img.shape), out, flags=cv2.INTER_CUBIC, borderMode=border).astype(np.float32)
    return np.clip(acc / N + 0.5, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------------------------------------ Übergänge (Kamera je Bild)
def whip(n_out=4, n_in=6, weite=0.5, richtung='links', W=1080, H=1080):
    """Wischer: der alte Clip beschleunigt in Richtung (ease in), der neue kommt aus der Gegenrichtung und bremst ab (ease out).
    weite = Strecke als Anteil der Bildbreite/-höhe. Rückgabe: (kameras_alt, kameras_neu), je Liste (zoom, winkel, dx, dy)."""
    vx, vy = {'links': (-1, 0), 'rechts': (1, 0), 'oben': (0, -1), 'unten': (0, 1)}[richtung]
    L = weite * (W if vx else H)
    old = [(1.0, 0.0, vx * L * ease('in', (k + 1) / n_out), vy * L * ease('in', (k + 1) / n_out)) for k in range(n_out)]
    new = [(1.0, 0.0, -vx * L * (1 - ease('out', k / n_in)), -vy * L * (1 - ease('out', k / n_in))) for k in range(n_in)]
    return old, new


def zoom_punch(n=4, staerke=0.25):
    """Zoom-Stoß: der alte Clip zoomt beschleunigend hinein, der neue startet gezoomt und kommt abbremsend auf 1 zurück
    (nie unter 1, also keine Ränder)"""
    z = 1 + staerke
    old = [(z ** ease('in', (k + 1) / n), 0.0, 0.0, 0.0) for k in range(n)]
    new = [(z ** (1 - ease('out', k / n)), 0.0, 0.0, 0.0) for k in range(n)]
    return old, new


def spin(n_out=4, n_in=6, grad=180, zoom=1.35):
    """Dreh-Übergang: alter Clip dreht beschleunigend und zoomt hinein, neuer dreht weiter und kommt abbremsend zur Ruhe"""
    old = [(1 + (zoom - 1) * ease('in', (k + 1) / n_out), grad / 2 * ease('in', (k + 1) / n_out), 0.0, 0.0) for k in range(n_out)]
    new = [(zoom - (zoom - 1) * ease('out', k / n_in), -grad / 2 * (1 - ease('out', k / n_in)), 0.0, 0.0) for k in range(n_in)]
    return old, new


def shake(n=6, staerke=18.0, drehung=1.5, seed=1, zoom=1.06):
    """Wackeln (z. B. auf einem Schlag): zufällige Stöße, die abklingen; leicht gezoomt, damit keine Ränder sichtbar werden"""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        a = (1 - k / n) ** 2
        out.append((zoom, drehung * a * rng.uniform(-1, 1), staerke * a * rng.uniform(-1, 1), staerke * a * rng.uniform(-1, 1)))
    return out


# ------------------------------------------------------------------------------------------------ Effekte
def flash(img, staerke=1.0, farbe=(255, 255, 255)):
    f = img.astype(np.float32)
    return np.clip(f + (np.array(farbe, np.float32) - f) * staerke + 0.5, 0, 255).astype(np.uint8)


def rgb_split(img, px=6, winkel=0.0):
    """Farbversatz (Chromatic Aberration): Rot und Blau gegeneinander verschoben"""
    dx, dy = px * math.cos(math.radians(winkel)), px * math.sin(math.radians(winkel))
    out = img.copy()
    M1 = np.float32([[1, 0, dx], [0, 1, dy]])
    M2 = np.float32([[1, 0, -dx], [0, 1, -dy]])
    out[..., 2] = cv2.warpAffine(img[..., 2], M1, img.shape[1::-1], borderMode=cv2.BORDER_REFLECT_101)
    out[..., 0] = cv2.warpAffine(img[..., 0], M2, img.shape[1::-1], borderMode=cv2.BORDER_REFLECT_101)
    return out


def glow(img, staerke=0.25, radius=18, schwelle=150):
    """Glanz: helle Stellen weich überstrahlen (Screen-Mischung)"""
    f = img.astype(np.float32)
    hi = np.clip((f - schwelle) / (255 - schwelle), 0, 1) * f
    bl = cv2.GaussianBlur(hi, (0, 0), radius)
    return np.clip(255 - (255 - f) * (255 - staerke * bl) / 255 + 0.5, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------------------------------------ Tempo-Rampen (Velocity)
def velocity_times(n, quell_dauer, kurve='inout', fps=30.0, start=0.0):
    """n Ausgabebilder; die Quellzeit läuft entlang der Kurve von start bis start + quell_dauer (z. B. 'inout': langsam - schnell -
    langsam). Rückgabe: Quellzeiten in Sekunden. Für flüssige Zeitlupe die Bilder mit KI-Zwischenbildern holen (rife.interpolate)."""
    return np.array([start + quell_dauer * ease(kurve, k / max(n - 1, 1)) for k in range(n)])
