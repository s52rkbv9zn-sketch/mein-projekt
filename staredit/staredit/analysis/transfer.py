"""Effekte einer Vorlage Bild für Bild messen, um sie auf ein neues Edit zu übertragen:
Tonkurve (Helligkeit in 5 Stufen) und Farbe (Lab), Schärfe je Richtung relativ zur Szene (nur im Bildinhalt),
Kamerabewegung je Bild, schwarze/weiße Teilflächen (Balken, geteilte Bilder).
So entstehen Filter, Schwarzbilder, Blitze, Schwarz-Weiß-Momente, Unschärfe-Übergänge, Wischer, Zoom-Stöße, Shakes und
Drehungen der Vorlage im neuen Edit – ohne den Inhalt der Vorlage (Personen, Schrift, Logos) zu übernehmen.
Normale Bilder bekommen die ruhige Farbe ihrer Szene; nur Effekt-Bilder (Blitz, Schwarzbild, S/W) ihre eigenen Werte."""
import math

import numpy as np
import cv2

from .video import iter_frames, camera_motion, phase_motion
from . import glitch as glitch_mod
from .strips import strip_info, find_strips

QUANT = (2, 25, 50, 75, 98)
GRID = 16


def cell_stats(L):
    """Mittel und Streuung der Helligkeit in GRID x GRID Feldern"""
    H, W = L.shape
    ys = np.linspace(0, H, GRID + 1).astype(int)
    xs = np.linspace(0, W, GRID + 1).astype(int)
    m = np.zeros((GRID, GRID), np.float32)
    s = np.zeros((GRID, GRID), np.float32)
    for i in range(GRID):
        for j in range(GRID):
            c = L[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            m[i, j], s[i, j] = c.mean(), c.std()
    return m, s, ys, xs


def sharp_xy(g, content=None):
    """Kantenstärke waagerecht/senkrecht im Bildinhalt, bezogen auf den Kontrast des Inhalts.
    Verwischte Bilder (auch sehr helle) haben deutlich kleinere Werte; schwarze Balken (content = False) zählen nicht."""
    gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    if content is not None:
        H, W = g.shape
        m = cv2.resize(np.asarray(content, np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        if m.sum() < 0.05 * m.size:
            return 0.0, 0.0
        sd = float(g[m].std()) + 4.0
        return float(gx[m].mean()) / sd, float(gy[m].mean()) / sd
    sd = float(g.std()) + 4.0
    return float(gx.mean()) / sd, float(gy.mean()) / sd


def frame_tone(rgb):
    """Tonkurve und Farbe eines Bildes (Mitte ohne 5 % Rand: dort sitzen Logos): L-Quantile, a/b Mittel und Streuung"""
    H, W = rgb.shape[:2]
    c = rgb[int(0.05 * H):H - int(0.05 * H), int(0.05 * W):W - int(0.05 * W)]
    c = c.astype(np.float32) / 255.0 if c.dtype == np.uint8 else c.astype(np.float32)
    lab = cv2.cvtColor(np.ascontiguousarray(c), cv2.COLOR_RGB2LAB)
    q = np.percentile(lab[..., 0], QUANT)
    a, b = lab[..., 1], lab[..., 2]
    return [float(v) for v in q] + [float(a.mean()), float(a.std()), float(b.mean()), float(b.std())]


def black_cells(L):
    """tiefschwarze, glatte Felder (GRID x GRID)"""
    m, s, _, _ = cell_stats(L)
    return (m < 4) & (s < 1.8)


def _crisp(L, axis, lo, hi):
    """hat der Balken (Zeilen/Spalten lo..hi in Rasterfeldern) eine harte, gerade Kante zum Bildinhalt?
    Echte Balken/geteilte Bilder: ja. Dunkle Hintergründe laufen weich aus: nein. Die Kante kann im angrenzenden
    Feld liegen (das Raster ist grob), deshalb wird dort nach der stärksten geraden Kante gesucht."""
    n = L.shape[axis]
    edges = np.linspace(0, n, GRID + 1).astype(int)
    step = max(2, n // GRID)
    found = False
    for e, direction in ((edges[lo], -1), (edges[hi], 1)):
        if e <= 2 or e >= n - 3:
            continue                                            # Bildrand: keine Kante nötig
        best = 0.0
        for y in range(e - 2 * direction, e + direction * (step + 2), direction):
            if y - 2 < 0 or y + 2 >= n:
                continue
            a = L[y - 2, :] if axis == 0 else L[:, y - 2]
            c = L[y + 2, :] if axis == 0 else L[:, y + 2]
            best = max(best, float(np.mean(np.abs(a - c) > 15)))
        if best < 0.6:
            return False
        found = True
    return found


def bars_from_cells(blk, L=None):
    """Balken/Bildhälften aus schwarzen Feldern: ganze Zeilen/Spalten mit harter Kante; Raster 0/1 oder None (ganze
    Schwarzbilder zählen nicht, die übernimmt die Tonkurve)"""
    grid = np.zeros((GRID, GRID), np.uint8)
    rows = blk.mean(axis=1) >= 0.9
    cols = blk.mean(axis=0) >= 0.9
    if L is not None:
        for axis, sel in ((0, rows), (1, cols)):
            k = 0
            while k < GRID:
                if sel[k]:
                    j = k
                    while j < GRID and sel[j]:
                        j += 1
                    if not _crisp(L, axis, k, j):
                        sel[k:j] = False
                    k = j
                else:
                    k += 1
    grid[rows, :] = 1
    grid[:, cols] = 1
    share = (grid > 0).mean()
    return grid if 0.08 <= share <= 0.92 else None


def bars(L):
    """schwarze/weiße Balken oder Bildhälften (ganze Zeilen/Spalten aus flachen Feldern): Raster 0/1 (schwarz)/2 (weiß)
    oder None. Ganze Schwarz-/Weißbilder zählen nicht (die übernimmt die Tonkurve)."""
    m, s, _, _ = cell_stats(L)
    blk = (m < 4) & (s < 1.8)
    wht = (m > 95) & (s < 2.5)
    grid = np.zeros((GRID, GRID), np.uint8)
    # nur schwarze Balken: weiße Flächen sind meist helle Wände/Hintergründe der Vorlage, keine Balken
    for kind, f in ((1, blk),):
        rows = f.mean(axis=1) >= 0.9
        cols = f.mean(axis=0) >= 0.9
        grid[rows, :] = kind
        grid[:, cols] = kind
    share = (grid > 0).mean()
    if not 0.08 <= share <= 0.92:
        return None
    return grid


CIRCLE_BLACK = 5.0          # reines Schwarz (L) einer Kreis-Blende


_RAD = {}


def _radius_map(H, W, cx, cy):
    key = (H, W, cx, cy)
    r = _RAD.get(key)
    if r is None:
        if len(_RAD) > 16:
            _RAD.clear()
        yy, xx = np.mgrid[0:H, 0:W]
        r = _RAD[key] = np.hypot(xx - cx, yy - cy).astype(np.int32).ravel()
    return r


def _circle_at(blk, content, cx, cy):
    """Kreisblende um (cx, cy) über das Radialprofil: Anteil Schwarz und Bildinhalt je Abstand (1 Pixel breite Ringe).
    Scheibe: innen alles schwarz, dicht außerhalb Bildinhalt. Fenster: außen (im Bild) schwarz, dicht innerhalb Inhalt."""
    H, W = blk.shape
    rad = _radius_map(H, W, round(cx, 1), round(cy, 1))
    m = int(rad.max()) + 2
    nb = np.bincount(rad, minlength=m).astype(np.float64)
    bb = np.bincount(rad, weights=blk.ravel().astype(np.float64), minlength=m)
    cc = np.bincount(rad, weights=content.ravel().astype(np.float64), minlength=m)
    cn, cb = np.cumsum(nb), np.cumsum(bb)
    tot_n, tot_b = cn[-1], cb[-1]

    def frac(arr, a, z):
        a, z = max(0, a), min(m, z)
        n = nb[a:z].sum()
        return float(arr[a:z].sum() / n) if n > 0 else 0.0
    rmin = max(4, int(0.03 * W))
    best = None
    for R in range(rmin, m - 6):                      # Scheibe: größter Radius mit ganz schwarzer Fläche innen
        inner = cb[R - 2] / max(cn[R - 2], 1.0)
        if inner < 0.97:
            break
        if frac(cc, R + 2, R + 6) >= 0.5 and nb[R + 2:R + 6].sum() > 0:
            best = [R, 1]
    if best is None:
        for R in range(rmin, m - 3):                  # Fenster: kleinster Radius, ab dem außen (im Bild) alles schwarz ist
            out_n = tot_n - cn[R + 1]
            if out_n < 0.004 * H * W:
                break
            outer = (tot_b - cb[R + 1]) / out_n
            if (outer >= 0.85 and frac(cc, R - 5, R - 1) >= 0.5 and frac(bb, 0, max(1, R - 6)) < 0.35
                    and frac(cc, 0, max(1, R - 2)) >= 0.6):   # im Fenster echtes Bild (kein Logo auf Schwarz)
                best = [R, 0]
                break
    if best is None:
        return None
    R, inside = best
    # Kante genau: erster Ring (vom gefundenen Radius aus), der zur Hälfte schwarz (Fenster) bzw. nicht mehr
    # schwarz (Scheibe) ist; die Toleranz für Logos im schwarzen Umfeld macht den ersten Treffer sonst zu klein
    fb = bb / np.maximum(nb, 1.0)
    r = max(1, R - 2)
    while r < m - 1 and nb[r] > 0 and ((fb[r] < 0.5) if inside == 0 else (fb[r] >= 0.5)):
        r += 1
    return [round(float(cx / W), 4), round(float(cy / H), 4), round(float(r / W), 4), inside]


def find_circle(L):
    """Kreis-Übergang in einem Bild: schwarze Scheibe (inside=1) oder Kreisfenster mit schwarzem Umfeld (inside=0).
    Rückgabe [cx/Breite, cy/Höhe, r/Breite, inside] oder None. Zählt nur bei reinem Schwarz in der ganzen Kreisfläche
    (bzw. rundum im Bild) und harter Kante zum Bildinhalt; dunkle Haare oder Hintergründe laufen weich aus.
    Mittelpunkt: Bildmitte (Video-Star-Standard), sonst Schwerpunkt der schwarzen Fläche bzw. des Bildinhalts."""
    H, W = L.shape
    blk = L < CIRCLE_BLACK
    frac = float(blk.mean())
    if frac < 0.004 or frac > 0.96:
        return None
    blk = cv2.morphologyEx(blk.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    content = L > CIRCLE_BLACK + 7
    cands = [((W - 1) / 2.0, (H - 1) / 2.0)]
    for m in (blk, ~blk):
        n, lab, st, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        if n >= 2:
            k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
            cands.append((float(cen[k][0]), float(cen[k][1])))
    for cx, cy in cands:
        c = _circle_at(blk, content, cx, cy)
        if c is not None:
            return c
    return None


def circle_black(c, W, H):
    """schwarze Fläche eines Kreis-Übergangs als Maske (H, W): True = schwarz"""
    yy, xx = np.mgrid[0:H, 0:W]
    d = np.hypot(xx - c[0] * W, yy - c[1] * H)
    return d <= c[2] * W if c[3] else d > c[2] * W


def keep_circle_runs(circles, min_change=0.12, min_peak=0.2):
    """Kreis-Übergänge sind kurze Bewegungen: mindestens 2 Bilder hintereinander (gleiche Art), der Kreis wächst oder
    schrumpft gleichmäßig und deutlich und wird groß (mind. 0,2 Bildbreiten). Stehende oder kleine runde schwarze
    Flächen (Schilder, Kleidung) und pulsierende Logos fallen weg."""
    out = [None] * len(circles)
    i, n = 0, len(circles)
    while i < n:
        if circles[i] is None:
            i += 1
            continue
        j = i + 1
        while j < n and circles[j] is not None and circles[j][3] == circles[i][3]:
            j += 1
        rs = [circles[k][2] for k in range(i, j)]
        d = np.diff(rs)
        mono = bool((d >= -0.01).all() or (d <= 0.01).all())
        if j - i >= 2 and mono and max(rs) >= min_peak and max(rs) - min(rs) > min_change * max(rs):
            out[i:j] = circles[i:j]
        i = j
    return out


BW_SPREAD = 3.6            # Farbstreuung a+b darunter: Schwarz-Weiß (Kompressionsrauschen lässt etwas Rest)


def color_ramp(tone, idx, min_bw=3):
    """Szene mit Schwarz-Weiß-Teil (mind. min_bw Bilder), der in Farbe übergeht oder umgekehrt: Werte je Bild
    (leicht geglättet) statt der ruhigen Szenenfarbe, damit der Verlauf (S/W -> Farbe, oft mit Aufhellen) bleibt.
    Gibt {Bild: Tonwerte} oder None zurück."""
    if len(idx) < min_bw + 2:
        return None
    spread = np.array([tone[i][6] + tone[i][8] for i in idx])
    if int((spread < BW_SPREAD).sum()) < min_bw or float(spread.max()) < BW_SPREAD + 4.0:
        return None
    from scipy.ndimage import median_filter
    vals = median_filter(np.array([tone[i] for i in idx], np.float64), size=(3, 1), mode='nearest')
    return {i: vals[k] for k, i in enumerate(idx)}


def _thumb(f):
    g = cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    g -= g.mean()
    return g / (np.linalg.norm(g) + 1e-6)


_CLAHE = None


def _eq_thumb(gray):
    """Vorschaubild mit angeglichener Helligkeit/Kontrast: dieselbe Szene bleibt gleich, auch wenn sie abgedunkelt,
    aufgeblitzt oder ausgeblendet wird"""
    global _CLAHE
    if _CLAHE is None:
        _CLAHE = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
    t = cv2.resize(_CLAHE.apply(gray), (40, 40), interpolation=cv2.INTER_AREA).astype(np.float32)
    return cv2.GaussianBlur(t, (0, 0), 1.0)


def _same_shot_score(a, b, sh=3):
    """Ähnlichkeit zweier angeglichener Vorschaubilder, kleine Verschiebungen (Bewegung) erlaubt: 1 = gleiche Szene"""
    c = a[sh:-sh, sh:-sh]
    c = (c - c.mean()) / (c.std() + 1e-6)
    best = -1.0
    for dy in range(-sh, sh + 1):
        for dx in range(-sh, sh + 1):
            d = b[sh + dy:b.shape[0] - sh + dy, sh + dx:b.shape[1] - sh + dx]
            d = (d - d.mean()) / (d.std() + 1e-6)
            best = max(best, float((c * d).mean()))
    return best


class OverlayMask:
    """feste Einblendungen (TikTok-Zeichen, Sender-Logos) finden: Stellen mit Kanten, die sich von Bild zu Bild kaum
    ändern, während der Rest sich bewegt. Läuft beim Lesen mit (zwei Zähl-Felder, wenig Speicher)."""

    def __init__(self):
        self.still = self.edge = None
        self.pairs = self.frames = 0
        self.prev = None

    def add(self, g):
        e = np.abs(cv2.Laplacian(g, cv2.CV_16S)) > 20
        if self.edge is None or self.edge.shape != e.shape:
            self.still = np.zeros(g.shape, np.float32)
            self.edge = np.zeros(g.shape, np.float32)
            self.pairs = self.frames = 0
            self.prev = None
        self.edge += e
        self.frames += 1
        if self.prev is not None:
            self.still += np.abs(g.astype(np.int16) - self.prev) < 4
            self.pairs += 1
        self.prev = g.astype(np.int16)

    def mask(self):
        """uint8-Maske für die Merkmalssuche: 255 = Bildinhalt, 0 = feste Einblendung"""
        if self.edge is None or self.pairs < 10:
            return None
        m = (self.still / self.pairs > 0.5) & (self.edge / self.frames > 0.15)
        m = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8))
        return ((1 - m) * 255).astype(np.uint8)


_ORB = None


def feature_match(ga, gb, mask=None):
    """Anzahl übereinstimmender Merkmale zweier Graubilder bei erlaubter Verschiebung, Drehung und Größenänderung
    (dieselbe Aufnahme bleibt erkennbar, auch wenn der Übergang hineinzoomt oder dreht). Feste Einblendungen zählen
    nicht (mask)."""
    global _ORB
    if _ORB is None:
        _ORB = cv2.ORB_create(500, fastThreshold=8, edgeThreshold=16, patchSize=16)
    clahe = cv2.createCLAHE(2.0, (4, 4))
    ka, da = _ORB.detectAndCompute(clahe.apply(ga), mask)
    kb, db = _ORB.detectAndCompute(clahe.apply(gb), mask)
    if da is None or db is None or len(ka) < 30 or len(kb) < 30:
        return -1                                               # zu wenig Struktur (flaches/dunkles Bild): keine Aussage
    m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    if len(m) < 8:
        return 0
    p = np.float32([ka[x.queryIdx].pt for x in m])
    q = np.float32([kb[x.trainIdx].pt for x in m])
    M, inl = cv2.estimateAffinePartial2D(p, q, method=cv2.RANSAC, ransacReprojThreshold=max(2.0, ga.shape[1] / 64.0))
    if M is None:
        return 0
    sc = float(np.hypot(M[0, 0], M[0, 1]))
    return int(inl.sum()) if 0.6 < sc < 1.7 else 0


def frames_at(path, fps, max_side, idx):
    """bestimmte Bilder (Graustufen) noch einmal lesen"""
    want, out = set(idx), {}
    if not want:
        return out
    last = max(want)
    for i, t, f in iter_frames(path, fps, max_side):
        if i in want:
            out[i] = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
        if i >= last:
            break
    return out


def drop_effect_cuts(cuts, eqs, special, soft, limit=0.8, verify=None, low=0.6, min_match=20):
    """Schnitte entfernen, an denen die Vorlage gar nicht schneidet: dieselbe Szene läuft hinter einem Blitz,
    Schwarzbild, geteilten Bild oder Unschärfe-Stoß weiter (verglichen werden die sauberen Bilder davor und danach,
    unabhängig von der Helligkeit). Gibt (verbleibende Schnitte, entfernte Schnitte) zurück."""
    n = len(eqs)
    keep, dropped = [], []
    for c in cuts:
        # mit etwas Abstand zum Schnitt vergleichen (Überblendungen mischen die Nachbarbilder)
        before = [k for k in range(c - 2, max(-1, c - 9), -1) if not special[k] and not soft[k]][:2]
        after = [k for k in range(c + 2, min(n, c + 9)) if not special[k] and not soft[k]][:2]
        if not before or not after:
            keep.append(c)
            continue
        sc = max(_same_shot_score(eqs[a], eqs[b]) for a in before for b in after)
        if low <= sc < limit and verify is not None:
            # Grenzfall: der Übergang zoomt/dreht, das Vorschaubild passt dann nicht mehr genau -> Merkmale vergleichen
            # (gleiche Aufnahme = viele Merkmale passen nach Verschiebung/Zoom/Drehung zusammen)
            if verify(before, after) >= min_match:
                sc = limit
        (dropped if sc >= limit else keep).append(c)
    # kurze Abschnitte nur aus Effektbildern (z. B. geteiltes Bild vor dem Schnitt): gehören sie zur Szene davor oder
    # danach? Dann ist nur einer der beiden Schnitte echt.
    changed = True
    while changed:
        changed = False
        for k in range(len(keep) - 1):
            a, b = keep[k], keep[k + 1]
            if b - a > 6 or (b - a > 3 and any(not special[j] and not soft[j] for j in range(a, b))):
                continue                                        # nur sehr kurze Abschnitte oder reine Effektbilder
            pre = [j for j in range(a - 1, max(-1, a - 8), -1) if not special[j] and not soft[j]][:1]
            post = [j for j in range(b, min(n, b + 8)) if not special[j] and not soft[j]][:1]
            if not pre or not post:
                continue
            sim_pre = np.mean([_same_shot_score(eqs[j], eqs[pre[0]], 2) for j in range(a, b)])
            sim_post = np.mean([_same_shot_score(eqs[j], eqs[post[0]], 2) for j in range(a, b)])
            effect = any(special[j] or soft[j] for j in range(a, b))
            if max(sim_pre, sim_post) < 0.45 and not effect:
                continue                                        # saubere kurze Einblendung: beide Schnitte bleiben
            if max(sim_pre, sim_post) < 0.45:
                drop = a                                        # verzerrte Effektbilder (Wischer, Wellen): Übergang der Szene davor
            else:
                drop = a if sim_pre >= sim_post else b          # Effektbilder gehören zur Szene davor/danach
            keep.remove(drop)
            dropped.append(drop)
            changed = True
            break
    return keep, sorted(dropped)


def refine_cuts(thumbs, bright, dark, grids, cuts):
    """Schnitte ergänzen, die hinter Schwarzbildern, Blitzen oder geteilten Bildern versteckt sind (Szene A – schwarz –
    Szene B – schwarz – Szene C), und harte Schnitte zwischen zwei normalen Bildern. Rückgabe: Bildnummern."""
    n = len(thumbs)
    special = [bool(dark[i] or grids[i] is not None or bright[i]) for i in range(n)]
    th = thumbs
    out = set(cuts)
    i = 1
    while i < n:
        if special[i]:
            j = i
            while j < n and special[j]:
                j += 1
            if j < n and i - 1 >= 0 and not special[i - 1]:
                if float((th[i - 1] * th[j]).sum()) < 0.6:       # vor und nach den Schwarzbildern andere Szene
                    out.add(j)
            i = j + 1
            continue
        if not special[i - 1] and float((th[i - 1] * th[i]).sum()) < 0.4:
            out.add(i)                                       # harter Schnitt
        i += 1
    res = []
    for c in sorted(out):
        if 0 < c < n and (not res or c - res[-1] >= 2):
            res.append(c)
    return res


_DIS_SMALL = None


def flow_speed(prev, cur, side=128):
    """wie schnell sich das Bild bewegt: mittlere Flusslänge in strukturierten Bereichen, in Bildbreiten je Bild"""
    global _DIS_SMALL
    if _DIS_SMALL is None:
        _DIS_SMALL = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    h, w = prev.shape[:2]
    s = side / float(max(h, w))
    sz = (max(16, int(w * s)), max(16, int(h * s)))
    a = cv2.cvtColor(cv2.resize(prev, sz, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    b = cv2.cvtColor(cv2.resize(cur, sz, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    f = _DIS_SMALL.calc(a, b, None)
    gm = np.hypot(cv2.Sobel(a, cv2.CV_32F, 1, 0), cv2.Sobel(a, cv2.CV_32F, 0, 1))
    m = gm > np.percentile(gm, 70)
    if m.sum() < 20:
        return None
    return float(np.median(np.hypot(f[..., 0], f[..., 1])[m])) / sz[0]


def rgb_shift(f):
    """Versatz zwischen Rot- und Blaukanal (Glitch/RGB-Split) in Pixeln bei 256er Bildbreite: (dx, dy); 0 wenn keiner"""
    r = f[..., 0].astype(np.float32)
    b = f[..., 2].astype(np.float32)
    if r.std() < 4 or b.std() < 4:
        return 0.0, 0.0
    win = cv2.createHanningWindow((f.shape[1], f.shape[0]), cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(r, b, win)
    if resp < 0.25 or (abs(dx) < 1.5 and abs(dy) < 1.5) or max(abs(dx), abs(dy)) > 30:
        return 0.0, 0.0
    return float(dx), float(dy)


def scene_speeds(act, bounds, fps):
    """Tempo je Szene aus der Bewegung der Person in der Vorlage (geschätzt): ruhige Szenen = Zeitlupe, Bewegungsspitzen
    = schneller (Velocity). Rückgabe je Szene: Liste von (Zeit in der Szene, Tempo) oder 1.0."""
    from scipy.ndimage import gaussian_filter1d
    vals = np.array([a for a in act if a is not None and a > 0])
    if len(vals) < 10:
        return [1.0] * (len(bounds) - 1)
    glob = float(np.median(vals))
    out = []
    for a0, a1 in zip(bounds[:-1], bounds[1:]):
        seq = [act[i] for i in range(a0, a1)]
        ok = [v for v in seq if v is not None and v > 0]
        if len(ok) < max(4, 0.5 * (a1 - a0)):
            out.append(1.0)
            continue
        filled = np.array([v if (v is not None and v > 0) else np.median(ok) for v in seq])
        sm = gaussian_filter1d(filled, 2.0, mode='nearest')
        sp = np.clip((sm / glob) ** 0.5, 0.6, 1.4)
        if sp.max() - sp.min() < 0.35:
            v = float(np.median(sp))
            out.append(round(v, 3) if abs(v - 1) > 0.15 else 1.0)
        else:
            step = max(1, (a1 - a0) // 6)
            keys = [(round((j) / float(fps), 4), round(float(sp[j]), 3)) for j in range(0, a1 - a0, step)]
            if keys[-1][0] < (a1 - a0 - 1) / float(fps):
                keys.append((round((a1 - a0) / float(fps), 4), round(float(sp[-1]), 3)))
            out.append(keys)
    return out


def cut_dissolves(small, bounds):
    """Überblendungen an Schnitten: Bilder um den Schnitt sind Mischungen aus der Szene davor und danach, mit
    gleichmäßig wanderndem Mischanteil. Gesucht wird das Fenster [a, b] um den Schnitt, das die Bilder dazwischen am
    besten als Mischung erklärt. Rückgabe: {Schnittbild: Länge in Bildern}"""
    out = {}
    n = len(small)
    for c in bounds[1:-1]:
        best = None
        for a in range(c - 6, c):
            for b in range(c + 1, c + 6):
                if a < 0 or b >= n or b - a < 3:
                    continue
                A, B = small[a], small[b]
                d = (A - B).ravel()
                dd = float(np.dot(d, d))
                if dd < 0.1 * d.size:
                    continue                                        # beide Seiten fast gleich: keine Aussage
                inner, als = [], []
                for i in range(a + 1, b):
                    C = small[i]
                    al = float(np.clip(np.dot((C - B).ravel(), d) / dd, 0, 1))
                    em = np.abs(C - (al * A + (1 - al) * B)).mean()
                    r = em / max(min(np.abs(C - A).mean(), np.abs(C - B).mean()), 1e-3)
                    als.append(al)
                    if 0.12 < al < 0.88:
                        inner.append(r)
                mono = all(als[j] >= als[j + 1] - 0.05 for j in range(len(als) - 1))
                if mono and len(inner) >= 2:
                    sc = float(np.mean(inner))
                    if best is None or sc < best[0]:
                        best = (sc, len(inner))
        if best and best[0] < 0.62:
            out[str(c)] = best[1]
    return out


def _scene_of(bounds, i):
    return int(np.searchsorted(bounds, i, 'right')) - 1


def _fill_cam(cam, affected, bounds, cutset, reach=6):
    """Kamera in Effektbildern (Streifen, Echo) nicht messbar: Bewegung der nächsten sauberen Bilder derselben Szene"""
    for k in sorted(affected):
        if k in cutset:
            continue
        s = _scene_of(bounds, k)
        a0, a1 = bounds[s], bounds[s + 1]
        nb = []
        for step in (-1, 1):
            j = k + step
            while a0 <= j < a1 and abs(j - k) <= reach:
                if j not in affected and j not in cutset:
                    nb.append(cam[j])
                    break
                j += step
        cam[k] = np.mean(nb, axis=0) if nb else [0.0, 0.0, 1.0, 0.0, 0.0]


def _row_mat(row, w, h):
    """Kamerazeile (dx, dy in Bildbreiten, Zoom, Drehung in Grad) als affine Abbildung vorheriges -> aktuelles Bild"""
    dx, dy, z, rot = [float(v) for v in row[:4]]
    a = math.radians(rot)
    c, s = z * math.cos(a), z * math.sin(a)
    cx, cy = w / 2.0, h / 2.0
    return np.array([[c, -s, cx + dx * w - (c * cx - s * cy)], [s, c, cy + dy * w - (s * cx + c * cy)]], np.float32)


def _pair_fit(prev, cur, row, sg=3.0):
    """wie gut die Kamerabewegung row das Bildpaar erklärt: Korrelation der weichgezeichneten Bilder im gemeinsamen
    Bereich (verwischte Bilder lassen sich so noch vergleichen)"""
    h, w = prev.shape
    a = cv2.GaussianBlur(prev, (0, 0), sg)
    b = cv2.GaussianBlur(cur, (0, 0), sg)
    M = _row_mat(row, w, h)
    pa = cv2.warpAffine(a, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    m = cv2.warpAffine(np.ones_like(a), M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0) > 0.99
    if m.sum() < 0.3 * m.size:
        return -1.0
    x, y = pa[m] - pa[m].mean(), b[m] - b[m].mean()
    return float((x * y).sum() / (np.sqrt((x * x).sum() * (y * y).sum()) + 1e-9))


def _refit_failed_cam(path, fps, max_side, frames, cam, margin=0.004):
    """Kamera in stark verwischten Bildern (Wirbel, Zoom-Stoß) erneut messen: auf weichgezeichneten Bildpaaren, am Rand
    und im ganzen Bild. Übernommen nur, wenn die Bewegung das Bildpaar besser erklärt als Stillstand und als die von den
    Nachbarn übernommene Bewegung."""
    want = set(frames) | {i - 1 for i in frames}
    if not frames:
        return {}
    last = max(want)
    got = {}
    for i, t, f in iter_frames(path, fps, max_side):
        if i > last:
            break
        if i in want:
            got[i] = f
    changed = {}
    for i in frames:
        if i not in got or i - 1 not in got:
            continue
        pv, cu = got[i - 1], got[i]
        gp = cv2.cvtColor(pv, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gc = cv2.cvtColor(cu, cv2.COLOR_RGB2GRAY).astype(np.float32)
        base = max(_pair_fit(gp, gc, [0.0, 0.0, 1.0, 0.0]), _pair_fit(gp, gc, cam[i]))
        best = None
        for sg in (0.0, 3.0, 6.0):
            if sg > 0:
                a = cv2.GaussianBlur(pv, (0, 0), sg)
                b = cv2.GaussianBlur(cu, (0, 0), sg)
            else:
                a, b = pv, cu
            for ring in (True, False):
                dx, dy, z, rot, res = camera_motion(a, b, ring=ring)
                row = [float(np.clip(dx, -0.3, 0.3)), float(np.clip(dy, -0.3, 0.3)), float(np.clip(z, 0.7, 1.4)),
                       float(np.clip(rot, -20, 20)), float(res)]
                sc = _pair_fit(gp, gc, row)
                if best is None or sc > best[0]:
                    best = (sc, row)
            if sg <= 3.0:
                # schnelle Schübe (Bild fällt herein, Wisch) in fast schwarzen/verwischten Bildern: Phasenkorrelation
                for pad in (False, True):
                    dx, dy, r = phase_motion(gp, gc, sg=sg, pad=pad)
                    if r < 0.1:
                        continue
                    row = [float(np.clip(dx, -0.3, 0.3)), float(np.clip(dy, -0.3, 0.3)), 1.0, 0.0, 0.0]
                    sc = _pair_fit(gp, gc, row)
                    if best is None or sc > best[0]:
                        best = (sc, row)
        if best and best[0] > base + margin:
            cam[i] = best[1]
            changed[i] = (round(base, 4), round(best[0], 4))
    return changed


def _apply_phase_rows(cam, ph_rows, cutset, skip, bounds, gain=0.012):
    """Schübe aus der Phasenkorrelation übernehmen, wo sie das Bildpaar deutlich besser erklären als Stillstand und
    als der optische Fluss (fast schwarze Bilder, Pixel-Streifen, Bild fällt von oben herein). Zoom und Drehung des
    Flusses bleiben, wenn er gemessen hat."""
    used = []
    for i, (dx, dy, f_ph, f_id, f_fl, fl_row) in ((k, v) for k, v in ph_rows.items() if len(v) == 6):
        if i in cutset or i in skip or _scene_of(bounds, i) != _scene_of(bounds, i - 1):
            continue
        cur = [float(v) for v in cam[i]]
        kept = np.allclose(cur[:4], fl_row[:4], atol=1e-6)      # Fluss-Messung noch drin (nicht von Nachbarn gefüllt)
        ph_row = [float(np.clip(dx, -0.3, 0.3)), float(np.clip(dy, -0.3, 0.3)),
                  float(fl_row[2]) if kept else 1.0, float(fl_row[3]) if kept else 0.0, 0.0]
        if kept:
            best, fb = (ph_row, f_ph) if f_ph >= f_fl + gain else (None, f_fl)
        else:
            # Effektbild (Streifen, Echo, Glitch): Kamera war von den Nachbarn übernommen. Eine echte Verschiebung, die
            # das Paar klar besser erklärt als Stillstand, gilt trotzdem (Bild fällt durch die Streifen herein).
            best, fb = max(((ph_row, f_ph), (list(fl_row), f_fl)), key=lambda c: c[1])
            if fb < f_id + 2 * gain or math.hypot(best[0], best[1]) < 0.004:
                best = None
        if best is None or fb < 0.5 or math.hypot(best[0] - cur[0], best[1] - cur[1]) < 0.002:
            continue
        cam[i] = best
        used.append(i)
    return used


def _smooth_echo(echoes, bounds):
    """Zoom-Echo läuft gleichmäßig: Zoom je Folge monoton und geglättet, Versatz und Deckkraft leicht geglättet"""
    out = {}
    ks = sorted(echoes)
    runs = []
    for k in ks:
        if runs and k - runs[-1][-1] == 1 and _scene_of(bounds, k) == _scene_of(bounds, runs[-1][-1]):
            runs[-1].append(k)
        else:
            runs.append([k])
    for run in runs:
        P = np.array([echoes[k] for k in run], np.float64)
        lz = np.log(np.maximum(P[:, 0], 1.0))
        if len(run) >= 3:
            dec = lz[0] >= lz[-1]
            v = lz if dec else lz[::-1]
            v = np.maximum.accumulate(v[::-1])[::-1]               # monoton fallend (bzw. steigend)
            lz = v if dec else v[::-1]
            pad = np.concatenate([[lz[0]], lz, [lz[-1]]])
            lz = (pad[:-2] + 2 * pad[1:-1] + pad[2:]) / 4.0
            for j in (1, 2, 3):
                pj = np.concatenate([[P[0, j]], P[:, j], [P[-1, j]]])
                P[:, j] = (pj[:-2] + 2 * pj[1:-1] + pj[2:]) / 4.0
        for k, z, row in zip(run, np.exp(lz), P):
            out[k] = [round(float(z), 4), round(float(row[1]), 4), round(float(row[2]), 4), round(float(row[3]), 3)]
    return out


def _kinds_and_echoes(path, fps, max_side, n, bounds, rel, dark, grids, circles, strips, glitches, cam, cutset):
    """dritter Durchlauf (nur die nötigen Bilder): Art jeder Verwischung (gegen das nächste scharfe Bild derselben
    Szene) und Zoom-Echos (Bilder, deren Kamera-Messung fehlschlug, gegen ein sauberes Bild der Szene)"""
    from .blurkind import blur_kind
    from .echo import find_echoes, small_gray

    def plain(i):
        return not dark[i] and grids[i] is None and circles[i] is None and i not in strips and i not in glitches

    need = [i for i in range(n) if min(rel[i]) < 0.9 and plain(i)]
    anchors = {}
    for i in need:
        s = _scene_of(bounds, i)
        ok = [j for j in range(bounds[s], bounds[s + 1]) if plain(j) and min(rel[j]) >= 0.95 and abs(j - i) <= 15]
        anchors[i] = min(ok, key=lambda j: (abs(j - i), -j)) if ok else None
    cand = [i for i in range(n) if cam[i][4] > 0.03 and min(rel[i]) >= 0.9 and plain(i) and i not in cutset]
    scenes = sorted({_scene_of(bounds, i) for i in cand})
    echo_frames = {i for s in scenes for i in range(bounds[s], bounds[s + 1])}
    kind_frames = set(need) | {a for a in anchors.values() if a is not None}
    if not kind_frames and not cand:
        return {}, {}
    last = max(kind_frames | echo_frames)
    grays, smalls = {}, {}
    for i, t, f in iter_frames(path, fps, max_side):
        if i > last:
            break
        if i in kind_frames:
            grays[i] = f
        if i in echo_frames:
            smalls[i] = small_gray(f)
    kinds = {}
    for i in need:
        if i not in grays:
            continue
        a = anchors[i]
        # Stärke wie in der Vorlage messen (Länge der Verwischung + weicher Anteil), nur bei deutlicher Unschärfe
        r = blur_kind(grays[i], grays.get(a) if a is not None else None, strength=min(rel[i]) < 0.75)
        kinds[i] = r
    # sehr starke weiche Verwischung neben einer Dreh-/Zoom-Verwischung: dieselbe Bewegung (nur noch stärker)
    for i in sorted(kinds):
        r = kinds[i]
        if r['kind'] != 'gauss' or r.get('loss', 0) < 2.5:
            continue
        for j in (i + 1, i - 1):
            q = kinds.get(j)
            if q and q['kind'] in ('spin', 'zoom', 'spiral') and _scene_of(bounds, j) == _scene_of(bounds, i):
                r.update(kind=q['kind'], angle=q['angle'], cx=q['cx'], cy=q['cy'])
                break
    blur_kinds = {i: [r['kind'], round(float(r['angle']), 1), round(float(r['cx']), 3), round(float(r['cy']), 3),
                      round(float(r.get('length', -1.0)), 4), round(float(r.get('soft', 0.0)), 4)]
                  for i, r in kinds.items() if r['kind'] != 'gauss'}
    echoes = {}
    if cand:
        def clean(j):
            return plain(j) and min(rel[j]) >= 0.95 and cam[j][4] < 0.008 and j not in cutset
        echoes = _smooth_echo(find_echoes(lambda i: smalls[i], cand, bounds, clean), bounds)
    blur_kinds = {i: v for i, v in blur_kinds.items() if i not in echoes}    # dort kommt die Weichheit vom Doppelbild
    return blur_kinds, echoes


def transfer_profile(path, cuts=None, duration=None, fps=30, max_side=256, progress=None, glitch_scan=True):
    """Ein Durchlauf über die Vorlage (Bild für Bild gelesen, auch für mehrminütige Videos mit wenig Speicher)."""
    tone, sxy, dark, grids, thumbs, bright, cam, act, rgb, small, blacks, raws, eqs, flw = [], [], [], [], [], [], [], [], [], [], [], [], [], []
    circles = []
    strip_inf = []
    overlay = OverlayMask()
    prev, prev_special, prev_dark, prev_g = None, True, True, None
    ph_rows = {}                                                # Bild -> [dx, dy, Passung Schub, Passung Stillstand, Passung Fluss]
    size = None
    for i, t, f in iter_frames(path, fps, max_side):
        if duration and t >= duration - 1e-6:
            break
        size = size or [int(f.shape[1]), int(f.shape[0])]
        tone.append(frame_tone(f))
        lab = cv2.cvtColor(f.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
        L = lab[..., 0]
        bc = black_cells(L)
        blacks.append(bc)
        raw = bars_from_cells(bc)
        gr = bars_from_cells(bc, L) if raw is not None else None
        raws.append(raw)
        grids.append(gr)
        g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
        circ = find_circle(L)
        circles.append(circ)
        strip_inf.append(strip_info(L))
        content = None if gr is None else (gr == 0)
        if circ is not None:                                    # Kreisblende: Schärfe nur im Bildinhalt messen
            cm = ~circle_black(circ, L.shape[1], L.shape[0])
            if content is not None:
                cm &= cv2.resize(content.astype(np.uint8), (L.shape[1], L.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
            content = cm
        sxy.append(sharp_xy(g.astype(np.float32), content))
        dk = float(np.percentile(L, 98)) < 10 or float(L.std()) < 1.5
        dark.append(dk)
        bright.append(float(np.percentile(g, 5)) > 200)
        thumbs.append(_thumb(f))
        eqs.append(_eq_thumb(g))
        overlay.add(g)
        small.append(cv2.resize(g, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32))
        rgb.append(rgb_shift(f) if not dk else (0.0, 0.0))
        special = dk or gr is not None or (circ is not None and circ[2] >= 0.1)
        row = [0.0, 0.0, 1.0, 0.0, 0.0]
        a_i = None
        flows_i = None
        gq = g.astype(np.float32)
        if prev is not None and not dk and not prev_dark:
            # schnelle Schübe (Bild fällt herein, Wisch) in fast schwarzen/verwischten Bildern: optischer Fluss sieht
            # dort kaum etwas, Phasenkorrelation schon. Gespeichert wird, wie gut die Verschiebung das Bildpaar erklärt.
            pdx, pdy, pr = phase_motion(prev_g, gq)
            if pr >= 0.2 and math.hypot(pdx, pdy) > 0.004:
                ph_rows[i] = [pdx, pdy, _pair_fit(prev_g, gq, [pdx, pdy, 1.0, 0.0]), _pair_fit(prev_g, gq, [0.0, 0.0, 1.0, 0.0])]
        if prev is not None and not special and not prev_special:
            a_i = float(camera_motion(prev, f)[4])
            dx, dy, z, rot, res = camera_motion(prev, f, ring=True)     # Kamera am Bildrand messen (Person stört nicht)
            flows_i = flow_speed(prev, f)
            if not (abs(dx) < 0.0015 and abs(dy) < 0.0015 and abs(z - 1) < 0.002 and abs(rot) < 0.1):
                row = [float(np.clip(dx, -0.3, 0.3)), float(np.clip(dy, -0.3, 0.3)), float(np.clip(z, 0.7, 1.4)),
                       float(np.clip(rot, -20, 20)), float(res)]     # res: Restfehler (hoch = Messung unsicher)
        if i in ph_rows:
            ph_rows[i].append(_pair_fit(prev_g, gq, row) if row[2] != 1.0 or row[0] or row[1] else ph_rows[i][3])
            ph_rows[i].append(list(row))
        cam.append(row)
        act.append(a_i)
        flw.append(flows_i if a_i is not None else None)
        prev, prev_special, prev_dark, prev_g = f.copy(), special, dk, gq
        if progress and i % 150 == 0:
            progress(i)
    n = len(tone)
    if n < 2:
        raise ValueError('Vorlage zu kurz')
    tone, sxy, cam = np.array(tone), np.array(sxy), np.array(cam)
    circles = keep_circle_runs(circles)
    for i, c in enumerate(circles):
        if c is not None:
            grids[i] = None                                     # die Kreisblende erklärt das Schwarz
    strips = find_strips(strip_inf, size[0])                     # 3D-Streifen: das Schwarz gehört zum Übergang
    del strip_inf
    for k in strips:
        grids[k] = None
        raws[k] = None
        circles[k] = None
    cut_idx = refine_cuts(thumbs, bright, dark, grids, sorted({int(round(c * fps)) for c in (cuts or []) if 0 < round(c * fps) < n}))
    med_sx = float(np.median([np.mean(sxy[i]) for i in range(n) if not dark[i]] or [0.4]))
    special = [bool(dark[i] or raws[i] is not None or bright[i]) for i in range(n)]
    soft = [float(np.mean(sxy[i])) < 0.55 * med_sx for i in range(n)]
    ov_mask = overlay.mask()
    del overlay
    _gcache = {}

    def verify(before, after):
        if not _gcache:                                         # einmal lesen: alle Bilder rund um die Schnitte
            _gcache.update(frames_at(path, fps, max_side, {k for c in cut_idx for k in range(c - 9, c + 10) if 0 <= k < n}))
            _gcache[-1] = None
        try:
            return max(feature_match(_gcache[a], _gcache[b], ov_mask) for a in before for b in after)
        except KeyError:
            return 0
    cut_idx, effect_cuts = drop_effect_cuts(cut_idx, eqs, special, soft, verify=verify)
    del _gcache
    bounds = [0] + cut_idx + [n]
    for c in cut_idx:
        cam[c] = [0.0, 0.0, 1.0, 0.0, 0.0]                         # am Schnitt keine Kamerabewegung
    # Glitch-Übergänge (Streifen-Versatz, Welle, schwarze Teilung): zweiter Durchlauf, jedes Effektbild gegen das
    # nächste saubere Bild derselben Szene gemessen
    glitches = {}
    if glitch_scan:
        raw_rel = np.ones((n, 2))
        for a0, a1 in zip(bounds[:-1], bounds[1:]):
            ok = [i for i in range(a0, a1) if not dark[i] and sxy[i].max() > 0]
            if ok:
                ref = np.percentile(sxy[ok], 75, axis=0)
                for i in ok:
                    raw_rel[i] = sxy[i] / np.maximum(ref, 1e-4)
        bad = [i for i in range(n) if dark[i] or raw_rel[i].min() < 0.8]
        glitches = glitch_mod.scan(((i, f) for i, t, f in iter_frames(path, fps, max_side)), bounds, n, bad=bad)
        glitches = {k: g for k, g in glitches.items() if circles[k] is None and k not in strips}   # Kreisblende/Streifen: kein Glitch
        cutset = set(cut_idx)
        for k, g in glitches.items():
            if g.get('sxy') is not None:
                sxy[k] = g.pop('sxy')
            if k in cutset:
                continue
            # Kamera im Effektbild nicht messbar: Bewegung der Nachbarbilder derselben Szene
            nb = [cam[j] for j in (k - 1, k + 1) if 0 <= j < n and j not in glitches and j not in cutset
                  and np.searchsorted(bounds, j, 'right') == np.searchsorted(bounds, k, 'right')]
            cam[k] = np.mean(nb, axis=0) if nb else [0.0, 0.0, 1.0, 0.0, 0.0]
    # Balken sind kurze Effekte: echte Balken haben eine harte Kante ODER blitzen nur kurz auf (3 Bilder davor/danach
    # ist die Stelle nicht schwarz); dunkle Hintergründe bleiben stehen und laufen weich aus
    i = 0
    while i < n:
        if raws[i] is None:
            i += 1
            continue
        j = i
        while j < n and (raws[j] is not None or dark[j]):
            j += 1                                              # Folge von Balken-/Schwarzbildern (z. B. Flacker-Teilung)
        if j - i <= 8:
            nb = [k for k in (i - 1, i - 2, j, j + 1) if 0 <= k < n and not dark[k] and raws[k] is None]
            for k in range(i, j):
                if raws[k] is None or grids[k] is not None:
                    continue
                band = raws[k] > 0
                if nb and all(float((blacks[m] & band).sum()) < 0.3 * band.sum() for m in nb):
                    grids[k] = raws[k]
        i = j
    for a0, a1 in zip(bounds[:-1], bounds[1:]):                 # in längeren Szenen: meist schwarze Felder = Hintergrund
        if a1 - a0 < 6:
            continue
        ok = [i for i in range(a0, a1) if not dark[i]]
        if not ok:
            continue
        persist = np.mean([blacks[i] for i in ok], axis=0) >= 0.5
        for i in range(a0, a1):
            if grids[i] is not None and persist[grids[i] > 0].mean() > 0.5:
                grids[i] = bars_from_cells((grids[i] > 0) & ~persist)
    # Schärfe relativ zur Szene; nur deutliche Unschärfe zählt (Inhaltsbewegung der Vorlage soll nicht pumpen)
    from scipy.ndimage import median_filter
    rel = np.ones((n, 2))
    for a0, a1 in zip(bounds[:-1], bounds[1:]):
        ok = [i for i in range(a0, a1) if not dark[i] and sxy[i].max() > 0]
        if not ok:
            continue
        ref = np.percentile(sxy[ok], 75, axis=0)
        for i in ok:
            rel[i] = np.clip(sxy[i] / np.maximum(ref, 1e-4), 0.0, 1.0)
        if a1 - a0 >= 3:                                         # leichtes Pumpen glätten, starke Einzelbild-Unschärfe
            med = median_filter(rel[a0:a1], size=(3, 1), mode='nearest')   # (Schlieren am Übergang) bleibt
            rel[a0:a1] = np.where(rel[a0:a1] < 0.6, rel[a0:a1], med)
    rel = np.where(rel > 0.75, 1.0, rel)
    for k in strips:
        rel[k] = 1.0                                             # Streifenkanten sind keine Schärfe der Szene
    cutset = set(cut_idx)
    blur_kinds, echoes = _kinds_and_echoes(path, fps, max_side, n, bounds, rel, dark, grids, circles, strips, glitches, cam,
                                           cutset)
    for k in echoes:
        if min(rel[k]) >= 0.6:
            rel[k] = 1.0                                         # die weiche Wirkung kommt vom Doppelbild selbst
    # stark verwischte Bilder, deren Kamera-Messung offensichtlich fehlschlug (großer Restfehler): Bewegung der Nachbarn
    # (die Verwischung selbst kommt aus der Art der Unschärfe, nicht aus einem falschen Kamerasprung)
    failed = {i for i in range(n) if min(rel[i]) < 0.75 and cam[i][4] > 0.06 and i not in cutset}
    _fill_cam(cam, set(strips) | set(echoes) | failed, bounds, cutset)
    refit = _refit_failed_cam(path, fps, max_side, sorted(failed - set(strips) - set(echoes)), cam)
    _apply_phase_rows(cam, ph_rows, cutset, set(refit), bounds)
    for k in set(strips) | set(echoes):
        act[k] = None
        flw[k] = None
    # Farbe: normale Bilder = ruhige Szenenfarbe; nur echte Effekte bekommen eigene Werte:
    # Schwarzbild, weißer Blitz, kurzer Helligkeitsstoß bei gleichem Bildinhalt, Schwarz-Weiß-Bild
    normal = [i for i in range(n) if not dark[i] and grids[i] is None and circles[i] is None and i not in strips]
    glob = np.median(tone[normal], axis=0) if normal else np.median(tone, axis=0)
    target = tone.copy()
    fxw = np.zeros(n)
    flat = [False] * n
    med_sharp = float(np.median([np.mean(sxy[i]) for i in range(n) if not dark[i]] or [0.4]))
    for a0, a1 in zip(bounds[:-1], bounds[1:]):
        idx = [i for i in range(a0, a1) if i in normal] or list(range(a0, a1))
        med = np.median(tone[idx], axis=0)
        base = med.copy()
        base[5:] = 0.5 * med[5:] + 0.5 * glob[5:]
        ramp = color_ramp(tone, idx)
        for i in range(a0, a1):
            w = 0.0
            if circles[i] is not None or i in strips:
                target[i] = base                                    # Kreisblende/Streifen: Schwarz kommt aus der Maske
                continue
            if ramp is not None and i in ramp:
                # Schwarz-Weiß, das in Farbe übergeht (oder umgekehrt): Licht und Farbstärke Bild für Bild
                target[i] = ramp[i]
                target[i][5] = 0.5 * ramp[i][5] + 0.5 * glob[5]
                target[i][7] = 0.5 * ramp[i][7] + 0.5 * glob[7]
                continue
            if dark[i]:
                w = 1.0
            elif tone[i][0] > 70:                                   # ganzes Bild hell: weißer Blitz
                w = 1.0
            elif tone[i][4] - tone[i][0] < 25 and float(np.mean(sxy[i])) < 0.6 * med_sharp:
                w = 1.0                                             # ohne Inhalt (Ausblende, Verlauf, Farbfläche)
                flat[i] = True
            elif tone[i][6] + tone[i][8] < BW_SPREAD and med[6] + med[8] > 6:
                w = 1.0                                             # Schwarz-Weiß-Moment
            else:
                dq = abs(tone[i][2] - med[2])
                if dq > 25:                                         # Helligkeitsstoß: kurz und gleicher Inhalt
                    nb = [j for j in (i - 2, i - 1, i + 1, i + 2) if a0 <= j < a1 and not dark[j]]
                    same = any(float((thumbs[i] * thumbs[j]).sum()) > 0.5 for j in nb)
                    same = same or min(rel[i]) < 0.6 or i in glitches    # heller Schlieren-/Glitch-Blitz am Übergang
                    short = sum(1 for j in range(max(a0, i - 3), min(a1, i + 4)) if abs(tone[j][2] - med[2]) > 25) <= 4
                    if same and short:
                        w = float(np.clip((dq - 20) / 15.0, 0.0, 1.0))
            fxw[i] = w
            target[i] = w * tone[i] + (1 - w) * base
    # Tempo nur aus scharfen Bildern schätzen (in verwischten Übergangsbildern misst man die Unschärfe, nicht die Person)
    # Tempo der Bildbewegung je Szene (Bildbreiten je Bild, scharfe Bilder ohne Effekte): für die Zeitlupe
    flow_scene = []
    for a0, a1 in zip(bounds[:-1], bounds[1:]):
        v = [flw[i] for i in range(a0 + 1, a1) if flw[i] is not None and min(rel[i]) >= 0.75 and not dark[i] and not flat[i]]
        flow_scene.append(round(float(np.median(v)), 5) if len(v) >= 4 else None)
    speed = scene_speeds([a if (a is not None and min(rel[i]) >= 0.75 and fxw[i] < 0.5) else None for i, a in enumerate(act)],
                         bounds, fps)
    diss = cut_dissolves(small, bounds)
    out_grids = {str(i): g.tolist() for i, g in enumerate(grids) if g is not None}
    return {'fps': fps, 'n': n, 'size': size, 'bounds': bounds,
            'tone': np.round(target, 3).tolist(), 'fx': np.round(fxw, 3).tolist(), 'rel': np.round(rel, 3).tolist(),
            'cam': np.round(cam, 5).tolist(), 'dark': [bool(d) for d in dark], 'bars': out_grids,
            'rgb': [[round(float(a), 2), round(float(b), 2)] for a, b in rgb], 'speed': speed, 'dissolves': diss, 'flat': flat,
            'effect_cuts': effect_cuts, 'flow_scene': flow_scene,
            'glitch': {str(k): v for k, v in sorted(glitches.items())},
            'circles': {str(i): c for i, c in enumerate(circles) if c is not None},
            'strips': {str(k): v for k, v in sorted(strips.items())},
            'blur_kind': {str(k): v for k, v in sorted(blur_kinds.items())},
            'echo': {str(k): v for k, v in sorted(echoes.items())},
            'measured': ['tone', 'fx', 'rel', 'cam', 'dark', 'bars', 'rgb', 'speed (geschätzt aus der Bewegung)', 'dissolves',
                         'glitch (Streifen, Welle, Teilung)', 'circles (Kreisblende)', 'Farbverlauf S/W <-> Farbe',
                         'strips (3D-Streifen)', 'blur_kind (Wisch/Zoom/Drehung/Spirale)', 'echo (Zoom-Echo)']}
