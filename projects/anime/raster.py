"""Manga-Druck: aus einem gemalten Graubild reine Tusche + Rasterfolie (Punkte im 45°-Raster), schwarz auf weiß.

    tusche(img, breite) → uint8 BGR in Zielbreite
Schwarzflächen und Linien werden hart, Weiß bleibt frei, Zwischentöne werden zu Rasterpunkten (3 Tonstufen wie Rasterfolie).
"""
import cv2
import numpy as np


def glatt(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def raster(ton, punkt):
    """ton 0…1 (Deckung) → Rasterpunkte mit Abstand `punkt` Pixel, 45° gedreht, Kanten geglättet"""
    h, w = ton.shape
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = (x + y) * np.float32(np.pi / punkt * 2 ** .5 / 2 * 2 ** .5), (x - y) * np.float32(np.pi / punkt * 2 ** .5 / 2 * 2 ** .5)
    s = (np.cos(u) + np.cos(v)) / 4 + .5                                # 0…1, Schwelle = Punktgröße
    # Schwelle so, dass die bedeckte Fläche dem Ton entspricht
    q = np.sort(s[:min(h, 400), :min(w, 400)].ravel())
    lut = q[np.clip(((1 - np.linspace(0, 1, 256)) * (len(q) - 1)).astype(int), 0, len(q) - 1)]
    t = np.interp(ton, np.linspace(0, 1, 256), lut).astype(np.float32)
    k = 1.6 * np.pi / punkt / 2
    return np.clip((s - t) / k + .5, 0, 1) * (ton > .02)


def hintergrund(h, w, punkt, art='verlauf'):
    """ruhiger Manga-Hintergrund: Weiß, nach oben hin eine Rasterfolie, die ausläuft"""
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None] * np.ones((1, w), np.float32)
    x = np.linspace(-1, 1, w, dtype=np.float32)[None] * np.ones((h, 1), np.float32)
    t = {'verlauf': .34 * glatt(1 - y, .3, 1.1) + .05 * x * glatt(1 - y, .3, 1.),
         'seiten': .34 * glatt(np.abs(x), .35, 1.05), 'weiss': 0 * y, 'dunkel': .30 + .45 * glatt(1 - y, .1, 1.)}[art]
    return np.clip(t, 0, 1)


def tusche(img, maske=None, art='verlauf', punkt=7., schwarz=.22, weiss=.76, gamma=1., punkte=.55, stufen=(0., .10, .22, .37, .55, .72)):
    """img: gemaltes Graubild in Zielgröße; maske 0…1 = Person (dahinter kommt die Rasterfolie `art`; 'bild' = Hintergrund bleibt)"""
    g = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img).astype(np.float32) / 255
    h, w = g.shape
    W = w / 1440
    p = g if maske is None or art == 'bild' else g[maske > .9]
    lo, hi = np.percentile(p, 1), np.percentile(p, 96)
    g = np.clip((g - lo) / max(.2, hi - lo), 0, 1) ** gamma
    fl = cv2.bilateralFilter(cv2.bilateralFilter(g, 0, .08, 4 * W), 0, .06, 4 * W)                          # ruhige Flächen
    d = cv2.GaussianBlur(g, (0, 0), 4. * W) - cv2.GaussianBlur(g, (0, 0), .9 * W)
    li = glatt(d, .04, .16)                                             # Tuschelinien: dunkler als ihre Umgebung
    ton = np.clip((weiss - fl) / (weiss - schwarz), 0, 1)
    st, n = np.zeros_like(ton), len(stufen)
    for k, (a, b) in enumerate(zip(stufen[:-1], stufen[1:])):           # Rasterfolie in wenigen Stufen
        m = (k + .5) / n
        st += (b - a) * glatt(ton, m - .05, m + .05)
    if maske is not None and art != 'bild':
        frei = (1 - glatt(maske, .05, .6)) * glatt(fl, .72, .88)          # leerer Grund; gemalte Haarspitzen bleiben
        st = np.maximum(st * (1 - frei), hintergrund(h, w, punkt, art) * frei)
    sw = np.maximum(1 - glatt(fl, schwarz - .09, schwarz + .09), li * (.35 + .65 * glatt(1 - g, .15, .6)))
    r = raster(st, punkt * W)
    grau = st * (1 - punkte) + r * punkte                               # Punkte weich gedruckt: kein Flimmern beim Verkleinern
    aus = 1 - np.maximum(sw * .97, grau)
    return cv2.cvtColor((np.clip(aus, 0, 1) * 255 + .5).astype(np.uint8), cv2.COLOR_GRAY2BGR)
