"""Effekte einer Vorlage Bild für Bild messen, um sie auf ein neues Edit zu übertragen:
Tonkurve (Helligkeit in 5 Stufen) und Farbe (Lab), Schärfe je Richtung relativ zur Szene (nur im Bildinhalt),
Kamerabewegung je Bild, schwarze/weiße Teilflächen (Balken, geteilte Bilder).
So entstehen Filter, Schwarzbilder, Blitze, Schwarz-Weiß-Momente, Unschärfe-Übergänge, Wischer, Zoom-Stöße, Shakes und
Drehungen der Vorlage im neuen Edit – ohne den Inhalt der Vorlage (Personen, Schrift, Logos) zu übernehmen.
Normale Bilder bekommen die ruhige Farbe ihrer Szene; nur Effekt-Bilder (Blitz, Schwarzbild, S/W) ihre eigenen Werte."""
import numpy as np
import cv2

from .video import decode_samples, camera_motion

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
    """Kantenstärke waagerecht/senkrecht, je Feld auf den örtlichen Kontrast bezogen; nur Felder mit Bildinhalt"""
    gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    m, s, ys, xs = cell_stats(g)
    vx, vy = [], []
    for i in range(GRID):
        for j in range(GRID):
            if s[i, j] < 3.0 or (content is not None and not content[i, j]):
                continue
            sl = (slice(ys[i], ys[i + 1]), slice(xs[j], xs[j + 1]))
            vx.append(gx[sl].mean() / (s[i, j] + 4.0))
            vy.append(gy[sl].mean() / (s[i, j] + 4.0))
    if not vx:
        return 0.0, 0.0
    return float(np.mean(vx)), float(np.mean(vy))


def frame_tone(rgb):
    """Tonkurve und Farbe eines Bildes (Mitte ohne 5 % Rand: dort sitzen Logos): L-Quantile, a/b Mittel und Streuung"""
    H, W = rgb.shape[:2]
    c = rgb[int(0.05 * H):H - int(0.05 * H), int(0.05 * W):W - int(0.05 * W)]
    c = c.astype(np.float32) / 255.0 if c.dtype == np.uint8 else c.astype(np.float32)
    lab = cv2.cvtColor(np.ascontiguousarray(c), cv2.COLOR_RGB2LAB)
    q = np.percentile(lab[..., 0], QUANT)
    a, b = lab[..., 1], lab[..., 2]
    return [float(v) for v in q] + [float(a.mean()), float(a.std()), float(b.mean()), float(b.std())]


def bars(L):
    """schwarze/weiße Balken oder Bildhälften (ganze Zeilen/Spalten aus flachen Feldern): Raster 0/1 (schwarz)/2 (weiß)
    oder None. Ganze Schwarz-/Weißbilder zählen nicht (die übernimmt die Tonkurve)."""
    m, s, _, _ = cell_stats(L)
    blk = (m < 6) & (s < 2.5)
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


def _thumb(f):
    g = cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    g -= g.mean()
    return g / (np.linalg.norm(g) + 1e-6)


def refine_cuts(frames, dark, grids, cuts):
    """Schnitte ergänzen, die hinter Schwarzbildern, Blitzen oder geteilten Bildern versteckt sind (Szene A – schwarz –
    Szene B – schwarz – Szene C), und harte Schnitte zwischen zwei normalen Bildern. Rückgabe: Bildnummern."""
    n = len(frames)
    bright = [float(np.percentile(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), 5)) > 200 for f in frames]   # weißer Blitz
    special = [bool(dark[i] or grids[i] is not None or bright[i]) for i in range(n)]
    th = [_thumb(f) for f in frames]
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


def transfer_profile(path, cuts=None, duration=None, fps=30, max_side=256):
    frames, times, info = decode_samples(path, fps, max_side)
    if duration:
        keep = times < duration - 1e-6
        frames, times = frames[keep], times[keep]
    n = len(frames)
    if n < 2:
        raise ValueError('Vorlage zu kurz')
    tone, sxy, dark, grids = [], [], [], []
    for f in frames:
        tone.append(frame_tone(f))
        lab = cv2.cvtColor(f.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
        L = lab[..., 0]
        gr = bars(L)
        grids.append(gr)
        content = None if gr is None else (gr == 0)
        g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32)
        sxy.append(sharp_xy(g, content))
        dark.append(float(np.percentile(L, 98)) < 10 or float(L.std()) < 1.5)
    tone, sxy = np.array(tone), np.array(sxy)
    cut_idx = refine_cuts(frames, dark, grids, sorted({int(round(c * fps)) for c in (cuts or []) if 0 < round(c * fps) < n}))
    bounds = [0] + cut_idx + [n]
    # Kamerabewegung je Bild (am Schnitt, in Schwarz-/Flächenbildern keine)
    cam = np.zeros((n, 4))
    cam[:, 2] = 1.0
    for i in range(1, n):
        if i in cut_idx or dark[i] or dark[i - 1] or grids[i] is not None or grids[i - 1] is not None:
            continue
        dx, dy, z, rot, _ = camera_motion(frames[i - 1], frames[i])
        if abs(dx) < 0.0015 and abs(dy) < 0.0015 and abs(z - 1) < 0.002 and abs(rot) < 0.1:
            continue                                           # Rauschen
        cam[i] = [float(np.clip(dx, -0.12, 0.12)), float(np.clip(dy, -0.12, 0.12)), float(np.clip(z, 0.8, 1.25)), float(np.clip(rot, -10, 10))]
    # Schärfe relativ zur Szene
    rel = np.ones((n, 2))
    for a0, a1 in zip(bounds[:-1], bounds[1:]):
        ok = [i for i in range(a0, a1) if not dark[i] and sxy[i].max() > 0]
        if not ok:
            continue
        ref = np.percentile(sxy[ok], 75, axis=0)
        for i in ok:
            rel[i] = np.clip(sxy[i] / np.maximum(ref, 1e-4), 0.0, 1.0)
    # Farbe: normale Bilder = ruhige Szenenfarbe (halb Szene, halb ganze Vorlage); Effekt-Bilder = eigene Werte
    normal = [i for i in range(n) if not dark[i] and grids[i] is None]
    glob = np.median(tone[normal], axis=0) if normal else np.median(tone, axis=0)
    target = tone.copy()
    fxw = np.zeros(n)
    for a0, a1 in zip(bounds[:-1], bounds[1:]):
        idx = [i for i in range(a0, a1) if i in normal] or list(range(a0, a1))
        med = np.median(tone[idx], axis=0)
        base = med.copy()
        base[5:] = 0.5 * med[5:] + 0.5 * glob[5:]
        for i in range(a0, a1):
            d = max(abs(tone[i][2] - med[2]) / 12.0, abs(tone[i][4] - med[4]) / 15.0, abs(tone[i][0] - med[0]) / 15.0,
                    abs(tone[i][6] - med[6]) / 4.0 + abs(tone[i][8] - med[8]) / 4.0)
            w = float(np.clip(d - 0.5, 0.0, 1.0)) if not dark[i] else 1.0
            fxw[i] = w
            target[i] = w * tone[i] + (1 - w) * base
    out_grids = {str(i): g.tolist() for i, g in enumerate(grids) if g is not None}
    return {'fps': fps, 'n': n, 'size': [int(frames.shape[2]), int(frames.shape[1])], 'bounds': bounds,
            'tone': np.round(target, 3).tolist(), 'fx': np.round(fxw, 3).tolist(), 'rel': np.round(rel, 3).tolist(),
            'cam': np.round(cam, 5).tolist(), 'dark': [bool(d) for d in dark], 'bars': out_grids,
            'measured': ['tone', 'fx', 'rel', 'cam', 'dark', 'bars']}
