#!/usr/bin/env python3
"""Hyunjin-Edit nach der Vorlage a07d7d2d (16,3 s, quadratisch): Schnitte nur an den Szenenwechseln, Blitze, Unschärfe
(waagerecht und senkrecht getrennt), Schwarz-Weiß-Wechsel, Kreis-Übergänge und der Kamerazoom je Szene Bild für Bild
aus der Vorlage übertragen. Ausschnitte aus den eigenen Clips B, C, D und der Bildschirmaufnahme M (ohne Bedienleisten),
verteilt: jeder Clip 2- bis 4-mal, nie derselbe Clip zweimal hintereinander. MTV-Zeichen in C und D entfernt. Ton aus
der Vorlage.

    python3 build.py OUT.mp4 [test]

Voraussetzungen (im Projekt enthalten bzw. aus den Uploads zu erzeugen):
  refparams.npz  Messwerte der Vorlage je Bild: L (Helligkeit), C (Farbe), G (Schärfe), face (Gesicht), iris (Kreis)
  refgrad.npz    Kantenstärke der Vorlage je Bild getrennt waagerecht/senkrecht (wird bei Bedarf aus A.raw erzeugt)
  srcparams.npz  Messwerte der eigenen Clips je Bild: Gesicht (x, y, Höhe, Sicherheit), G, L, Bildänderung
  A.raw          Vorlage a07d7d2d als 30-fps-Bilder (ffmpeg fps=30:start_time=0, 576x576, bgr24)
  A_audio.wav    Ton der Vorlage
  plan.txt       Ergebnis der Auswahl (welcher Clip, welcher Ausschnitt je Szene)
"""
import itertools, numpy as np, cv2, subprocess, sys, os
from scipy.ndimage import gaussian_filter1d

W = os.path.dirname(os.path.abspath(__file__)) + '/'
UP = '/root/.claude/uploads/76d9ce0a-98dc-58e6-a780-8724a9822ba8/'
SRC = {
    'B': dict(path=UP + '34fcde22-v26044gc0000dau2al7og65ub5o20cj0.mp4', kind='vid', wm=[(0, 458, 196, 566), (392, 762, 576, 872), (196, 822, 368, 854)]),
    'C': dict(path=UP + '4601a722-v24044gl0000d6k1c2fog65v4s2rsno0.mp4', kind='vid', wm=[(0, 458, 104, 566), (486, 764, 576, 872)]),
    'D': dict(path=UP + '2285a50f-v24044gl0000datv6fvog65s86s5d8d0.mp4', kind='vid', wm=[(0, 452, 104, 566), (490, 762, 576, 872)]),
    'M': dict(path=UP + 'f491f470-ScreenRecording_11-30-2026_22-29-39_1.mov', kind='crop', wm=[]),
}
SRC_SIZE = {'vid': (576, 1024), 'crop': (576, 576)}
# Szenenwechsel der Vorlage: erstes Bild jeder neuen Szene (gemessen Bild für Bild). Nach einem schwarzen Blitz ist das
# das nächste helle Bild; mitten in einer Unschärfe-Blende das Bild, ab dem die neue Szene überwiegt.
# Die Vorlage schneidet nur auf jedem zweiten Effekt-Takt (19,3 Bilder). Die Takte 27, 162 und 316 sind nur Effekte.
SCENE_START = [0, 47, 67, 86, 105, 125, 145, 183, 201, 221, 240, 259, 279, 299]
SHOTS = list(zip(SCENE_START, SCENE_START[1:] + [335]))
MONT_END = 335              # Montage 0-334, danach das Logo der Vorlage (335-366, TikTok-Endbildschirm nicht übernommen)
N_OUT = 367
# Kamerazoom der Vorlage je Szene: (Gesamtfaktor, erstes, letztes scharfes Bild), gemessen mit refzoom.py
SCENE_ZOOM = [
    (1.081, 0, 43), (0.898, 51, 65), (0.950, 69, 83), (1.119, 89, 103), (1.086, 110, 122), (1.033, 125, 140),
    (0.808, 148, 180), (1.129, 186, 197), (0.900, 205, 219), (0.928, 223, 237), (1.123, 243, 257), (1.087, 264, 276),
    (1.049, 280, 294), (0.833, 302, 334),
]
# Kreis-Übergänge der Vorlage (Bild -> Radius im 576er-Bild, Schwarz außen)
IRIS = {162: 231, 163: 296, 164: 334, 165: 393, 166: 393, 167: 398,
        316: 231, 317: 296, 318: 334, 319: 393, 320: 393, 321: 396}
# Streifen-Übergang der Vorlage (Bilder 120-129 und, um 154 versetzt, 274-283): das Bild liegt in drei senkrechten Tafeln,
# die schwarzen Spalten (von, bis) schließen sich in 5 Bildern. Bild 124 und 278 sind ganz schwarz (Helligkeit regelt das).
_GAPS0 = {120: [(381, 386), (570, 575)], 121: [(190, 192), (378, 389), (565, 575)], 122: [(186, 197), (372, 396), (557, 575)],
          123: [(0, 8), (175, 210), (357, 413), (443, 448), (539, 575)], 125: [(0, 31), (166, 214), (369, 397), (571, 575)],
          126: [(0, 14), (182, 200), (380, 386)], 127: [(0, 6), (188, 195)], 128: [(0, 3), (190, 193)], 129: [(0, 1), (191, 192)]}
GAPS = dict(_GAPS0)
GAPS.update({k + 154: v for k, v in _GAPS0.items()})

RP = np.load(W + 'refparams.npz')
SP = np.load(W + 'srcparams.npz')
L_A, C_A, G_A, F_A = RP['L'], RP['C'], RP['G'], RP['face']
A_RAW = np.memmap(W + 'A.raw', dtype=np.uint8, mode='r', shape=(488, 576, 576, 3))
W_SRC = {'B': 1.0, 'M': 1.0, 'C': 0.9, 'D': 0.8}   # Bevorzugung: B und M haben die passende Gesichtsgröße
G75 = {k: float(np.percentile(SP[k][:, 4][np.isfinite(SP[k][:, 4])], 75)) for k in SRC}


def _mtv_mask():
    """MTV-Zeichen oben rechts in den Clips C und D: fester Ort im Quellbild (x 392-445, y 67-101), Form aus dem
    Zeitmedian vieler Bilder bestimmt (logo_mask.npz, Suchfeld ab x 360, y 40), um 1 Pixel aufgeweitet."""
    full = np.zeros((1024, 576), np.uint8)
    full[40:130, 360:480] = np.load(W + 'logo_mask.npz')['m'].astype(np.uint8)
    return cv2.dilate(full, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))


MTV = _mtv_mask()
MTV_CLIPS = ('C', 'D')


def remove_mtv(img):
    return cv2.inpaint(img, MTV, 5, cv2.INPAINT_TELEA)


def _ref_gradients():
    """Kantenstärke je Bild der Vorlage, waagerecht (Sobel x) und senkrecht (Sobel y), obere 460 Zeilen"""
    f = W + 'refgrad.npz'
    if os.path.exists(f):
        d = np.load(f)
        return d['gx'], d['gy']
    gx, gy = np.zeros(488), np.zeros(488)
    for i in range(488):
        g = cv2.cvtColor(np.ascontiguousarray(A_RAW[i]), cv2.COLOR_BGR2GRAY).astype(np.float32)[:460]
        gx[i] = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0)).mean()
        gy[i] = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1)).mean()
    np.savez(f, gx=gx, gy=gy)
    return gx, gy


GX_A, GY_A = _ref_gradients()


def fill(src, m):
    """Wasserzeichen-Fläche mit den umgebenden Farben füllen (klein gerechnet, dann weich eingeblendet)"""
    hole = m.astype(bool)
    H, Wd = hole.shape
    s = 8
    lw, lh = Wd // s, H // s
    small = cv2.resize(src, (lw, lh), interpolation=cv2.INTER_AREA).astype(np.float32)
    hs = cv2.resize(hole.astype(np.float32), (lw, lh), interpolation=cv2.INTER_AREA) > 0.2
    keep = (~hs).astype(np.float32)
    est_s = small.copy()
    done = np.zeros((lh, lw), bool)
    for sig in (0.5, 1.2, 2.5, 5.0, 10.0):
        num = cv2.GaussianBlur(small * keep[..., None], (0, 0), sig)
        den = cv2.GaussianBlur(keep, (0, 0), sig)
        take = hs & ~done & (den > 0.05)
        est_s[take] = num[take] / den[take][:, None]
        done |= take
    est = cv2.resize(est_s, (Wd, H), interpolation=cv2.INTER_CUBIC)
    soft = np.clip(cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 1.5) * 1.6, 0, 1)[..., None]
    out = src.astype(np.float32) * (1 - soft) + est * soft
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def clean_src(img, boxes):
    """Nur die hellen Schriftpixel (weiß) und die farbigen Ränder des TikTok-Logos in den Zonen füllen."""
    if not boxes:
        return img
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, sat, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    white = (v >= 175) & (sat <= 70)
    cyan = (h >= 80) & (h <= 100) & (sat >= 90) & (v >= 120)
    pink = ((h >= 160) | (h <= 10)) & (sat >= 90) & (v >= 120)
    zone = np.zeros(img.shape[:2], bool)
    for x0, y0, x1, y1 in boxes:
        zone[y0:y1, x0:x1] = True
    m = ((white | cyan | pink) & zone).astype(np.uint8)
    if not m.any():
        return img
    m = cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=2)
    return fill(img, m)


def shot_target(a, b):
    """Gesicht der Hauptperson in diesem Schnitt: Höhe und Höhe im Bild (Median), waagerecht immer mittig.
    Kleine Gesichter am unteren Rand (Publikum) und am Bildrand zählen nicht; sonst Standardwert."""
    f = F_A[a:b]
    ok = np.isfinite(f).all(1) & (f[:, 0] > 150) & (f[:, 0] < 420) & (f[:, 1] < 320) & (f[:, 2] >= 50)
    if ok.sum() >= 2:
        m = np.median(f[ok], 0)
        return 288.0, float(m[1]), float(m[2])
    return 288.0, 200.0, 130.0


def shot_hue_A(a, b):
    vals = []
    for i in range(a, b):
        if C_A[i] > 3:
            lab = cv2.cvtColor(np.ascontiguousarray(A_RAW[i][:460]), cv2.COLOR_BGR2LAB).astype(np.float32)
            vals.append([lab[..., 1].mean(), lab[..., 2].mean()])
    return np.median(vals, 0) if vals else np.array([128.0, 128.0])


def window_candidates(key, length, t_h, t_L, Lrng=(30, 210), smin=0.7, hmin=0.6):
    """Mögliche Ausschnitte eines Clips für eine Szene mit Güte q (Gesichtsgröße, Schärfe, mittig, Helligkeit)"""
    d = SP[key]
    N = len(d)
    valid = (d[:, 3] >= smin) & (d[:, 5] >= Lrng[0]) & (d[:, 5] <= Lrng[1]) & (d[:, 2] >= hmin * t_h)
    valid &= np.isfinite(d[:, 0]) & np.isfinite(d[:, 1]) & np.isfinite(d[:, 2]) & (d[:, 0] > 120) & (d[:, 0] < 456)
    cs = np.concatenate([[0], np.cumsum(valid)])
    res = []
    for s in range(0, N - length + 1):
        if cs[s + length] - cs[s] == length:
            seg = d[s:s + length]
            if np.abs(seg[:, 0] - np.median(seg[:, 0])).max() > 30 or np.abs(seg[:, 1] - np.median(seg[:, 1])).max() > 30:
                continue                              # Gesicht springt (zwei Personen): kein ruhiger Ausschnitt
            size_f = np.exp(-np.abs(np.log(seg[:, 2] / t_h)) * 1.5)
            cen_f = float(np.exp(-abs(np.median(seg[:, 0]) - 288.0) / 100.0))   # Gesicht möglichst mittig
            lr = t_L / max(float(np.mean(seg[:, 5])), 1.0)                       # nötige Aufhellung
            light_f = 1.0 if lr <= 1.6 else (1.6 / lr) ** 1.5                    # starke Aufhellung ist schlechter
            q = float(np.mean(size_f) * min(1.3, np.mean(seg[:, 4]) / G75[key]) * cen_f * light_f)
            if np.isfinite(q):
                res.append((q, s))
    return res


def make_plan(restarts=3000, seed=1):
    """Je Szene ein Ausschnitt. Jeder Clip kommt 2- bis 4-mal vor und nie zweimal hintereinander. Viele zufällige
    Clipfolgen und Reihenfolgen werden probiert, die beste Gesamtpassung bleibt."""
    keys = list(SRC.keys())
    n = len(SHOTS)
    cands = []
    for a, b in SHOTS:
        length, th, tL = b - a, shot_target(a, b)[2], float(np.median(L_A[a:b]))
        per = {}
        for key in keys:
            lst = [(q * W_SRC[key], s) for q, s in window_candidates(key, length, th, tL)]
            lst.sort(reverse=True)
            per[key] = lst[:200]
        cands.append(per)
    rng = np.random.default_rng(seed)
    combos = [c for c in itertools.product(range(2, 5), repeat=len(keys)) if sum(c) == n]   # Einsätze je Clip: 2 bis 4
    best = None
    for _ in range(restarts):
        counts = dict(zip(keys, combos[int(rng.integers(len(combos)))]))
        labels = [k for k in keys for _ in range(counts[k])]
        for _try in range(60):
            rng.shuffle(labels)
            if all(labels[i] != labels[i + 1] for i in range(n - 1)):
                break
        else:
            continue
        used = {k: np.zeros(len(SP[k]), bool) for k in keys}
        pick, total, ok = [None] * n, 0.0, True
        for j in rng.permutation(n):
            key = labels[j]
            length = SHOTS[j][1] - SHOTS[j][0]
            for q, s in cands[j][key]:
                if used[key][max(0, s - 10):s + length + 10].any():
                    continue
                used[key][s:s + length] = True
                pick[j] = (key, s, q)
                total += float(np.log(q + 0.05))      # sehr schlechte Ausschnitte stärker bestrafen
                break
            if pick[j] is None:
                ok = False
                break
        if ok and (best is None or total > best[0]):
            best = (total, pick)
    if best is None:
        raise SystemExit('Keine Clipfolge gefunden, die alle Bedingungen erfüllt')
    plan = []
    for j, (a, b) in enumerate(SHOTS):
        key, s, q = best[1][j]
        length = b - a
        seg = SP[key][s:s + length]
        p_s = (float(np.median(seg[:, 0])), float(np.median(seg[:, 1])))
        h_s = float(np.median(seg[:, 2]))
        plan.append((key, s, length, p_s, h_s, q))
    return plan


def decode_window(key, s0, length):
    cfg = SRC[key]
    if cfg['kind'] == 'vid':
        vf, fw, fh = 'fps=30:start_time=0', 576, 1024
    else:
        vf, fw, fh = 'crop=900:900:140:350,scale=576:576,fps=30:start_time=0', 576, 576
    cmd = ['ffmpeg', '-v', 'error', '-ss', '%.6f' % (s0 / 30.0), '-i', cfg['path'], '-vf', vf,
           '-frames:v', str(length), '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-']
    raw = subprocess.run(cmd, capture_output=True).stdout
    n = len(raw) // (fw * fh * 3)
    arr = np.frombuffer(raw, np.uint8)[:n * fw * fh * 3].reshape(n, fh, fw, 3)
    return arr


def zoom_mats(j, n, p):
    """Kamerazoom der Vorlage in Szene j: gleichmäßig hinein oder heraus um den Gesichtspunkt p, nie unter 1.
    Wird in der Vorlage herausgezoomt, beginnt der Ausschnitt näher und endet bei 1."""
    Z, ma, mb = SCENE_ZOOM[j]
    rho = np.log(Z) / max(mb - ma, 1)
    n_scene = SHOTS[j][1] - SHOTS[j][0]
    shift = min(0.0, rho * (n_scene - 1))
    out = []
    for t in range(n):
        c = float(np.exp(rho * t - shift))
        out.append(np.array([[c, 0.0, p[0] * (1 - c)], [0.0, c, p[1] * (1 - c)], [0.0, 0.0, 1.0]]))
    return out


def warp_window(frames, key, seg, p_t, h_t, zms):
    """Kamera folgt dem Gesicht (geglättet, Ziel Mitte/Höhe) und macht den Zoom der Vorlage nach."""
    W_src, H_src = SRC_SIZE[SRC[key]['kind']]
    cx = gaussian_filter1d(seg[:, 0].astype(float), 8.0, mode='nearest')
    cy = gaussian_filter1d(seg[:, 1].astype(float), 8.0, mode='nearest')
    hh = gaussian_filter1d(seg[:, 2].astype(float), 8.0, mode='nearest')
    out = []
    for t, f in enumerate(frames):
        k = max(1.0, h_t / hh[t])
        S = 576.0 / k
        ox = min(max(cx[t] - p_t[0] / k, 0.0), W_src - S)
        oy = min(max(cy[t] - p_t[1] / k, 0.0), H_src - S)
        M_face = np.array([[k, 0.0, -k * ox], [0.0, k, -k * oy], [0.0, 0.0, 1.0]])
        F = (zms[t] @ M_face)[:2].astype(np.float32)
        if key in MTV_CLIPS:
            f = remove_mtv(f)
        f = clean_src(f, SRC[key]['wm'])
        out.append(cv2.warpAffine(f, F, (576, 576), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE))
    return out


def stats_lab(img):
    lab = cv2.cvtColor(np.ascontiguousarray(img[:460]), cv2.COLOR_BGR2LAB).astype(np.float32)
    a, b = lab[..., 1] - 128, lab[..., 2] - 128
    return lab[..., 0].mean(), np.sqrt(a * a + b * b).mean(), lab[..., 1].mean(), lab[..., 2].mean()


def gmeas(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)[:460]
    return float(np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)).mean())


def gxy(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)[:460]
    return float(np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0)).mean()), float(np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1)).mean())


def mean_L(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0].mean()


def lut_gamma(g):
    return (255.0 * (np.arange(256) / 255.0) ** g).clip(0, 255).astype(np.uint8)


def brighten(img, Lt):
    """Mittlere Helligkeit (Lab) auf Lt bringen: Verstärkung. Braucht eine dunkle Quelle mehr als 1,5-fach, nimmt man
    Gamma (hebt die Schatten, die Lichter bleiben unter 255 und brennen nicht aus)."""
    lo, hi = 0.05, 5.0
    for _ in range(10):
        mid = np.sqrt(lo * hi)
        if mean_L(np.clip(img.astype(np.float32) * mid, 0, 255).astype(np.uint8)) < Lt:
            lo = mid
        else:
            hi = mid
    gL = np.sqrt(lo * hi)
    if gL <= 1.5:
        return np.clip(img.astype(np.float32) * gL, 0, 255).astype(np.uint8)
    lo, hi = 0.25, 1.0
    for _ in range(10):
        mid = 0.5 * (lo + hi)
        if mean_L(cv2.LUT(img, lut_gamma(mid))) > Lt:
            lo = mid
        else:
            hi = mid
    return cv2.LUT(img, lut_gamma(0.5 * (lo + hi)))


def blur_xy(img, sx, sy):
    """Weiche Gauß-Unschärfe getrennt waagerecht (sx) und senkrecht (sy), in Pixeln"""
    kx = cv2.getGaussianKernel(int(2 * np.ceil(3 * sx) + 1), sx).ravel() if sx > 0.05 else np.array([1.0])
    ky = cv2.getGaussianKernel(int(2 * np.ceil(3 * sy) + 1), sy).ravel() if sy > 0.05 else np.array([1.0])
    return cv2.sepFilter2D(img, -1, kx, ky, borderType=cv2.BORDER_REPLICATE)


def _sigma_for(fn, target, hi=60.0, it=12):
    lo = 0.0
    for _ in range(it):
        mid = 0.5 * (lo + hi)
        if fn(mid) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def match_blur(out, gx_t, gy_t):
    """Unschärfe so wählen, dass die Kantenstärke waagerecht und senkrecht wie in der Vorlage ist (Schwenk-Schlieren)"""
    sx = sy = 0.0
    for _ in range(2):
        if gxy(blur_xy(out, sx, sy))[0] > gx_t:
            sx = _sigma_for(lambda s: gxy(blur_xy(out, s, sy))[0], gx_t)
        if gxy(blur_xy(out, sx, sy))[1] > gy_t:
            sy = _sigma_for(lambda s: gxy(blur_xy(out, sx, s))[1], gy_t)
    return blur_xy(out, sx, sy)


def grade(img, i, Lsrc, Csrc, da, db):
    Lt, Ct, Gt = L_A[i], C_A[i], G_A[i]
    out = brighten(img, Lt)
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(np.float32)
    c = min(1.5, Ct / max(Csrc, 1e-3))
    lab[..., 1] = np.clip(128 + (lab[..., 1] - 128) * c + da * min(1.0, c), 0, 255)
    lab[..., 2] = np.clip(128 + (lab[..., 2] - 128) * c + db * min(1.0, c), 0, 255)
    out = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
    gm_now = max(gmeas(out), 1e-3)
    r = Gt / gm_now
    if r < 0.97:                       # Unschärfe (Blitz, Schwenk): waagerecht und senkrecht getrennt
        out = match_blur(out, GX_A[i], GY_A[i])
    elif r > 1.03:                     # etwas nachschärfen, höchstens 2,2-fach
        rt = min(r, 2.2)
        sh = out.astype(np.float32)
        bl = cv2.GaussianBlur(sh, (0, 0), 1.0)
        lo, hi = 0.0, 3.0
        for _ in range(10):
            mid = 0.5 * (lo + hi)
            cand = np.clip(sh + mid * (sh - bl), 0, 255).astype(np.uint8)
            if gmeas(cand) / gm_now < rt:
                lo = mid
            else:
                hi = mid
        amt = 0.5 * (lo + hi)
        out = np.clip(sh + amt * (sh - bl), 0, 255).astype(np.uint8)
    return out


def gaps_black(img, runs):
    out = img.copy()
    for x0, x1 in runs:
        out[:, x0:x1 + 1] = 0
    return out


def iris(img, R):
    yy, xx = np.mgrid[0:576, 0:576]
    d = np.sqrt((xx - 288.0) ** 2 + (yy - 288.0) ** 2)
    m = np.clip((R - d) / 2.0 + 0.5, 0, 1)
    return (img.astype(np.float32) * m[..., None]).astype(np.uint8)


def clean_logo_end(img):
    """TikTok-Zeichen unten rechts entfernen (weiße Schrift und farbige Ränder); das Neon-Logo bleibt"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, sat, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    white = (v >= 175) & (sat <= 70)
    cyan = (h >= 80) & (h <= 100) & (sat >= 90) & (v >= 120)
    pink = ((h >= 160) | (h <= 10)) & (sat >= 90) & (v >= 120)
    zone = np.zeros(img.shape[:2], bool)
    zone[468:576, 478:576] = True
    m = ((white | cyan | pink) & zone).astype(np.uint8)
    if not m.any():
        return img
    m = cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=2)
    return fill(img, m)


def main():
    out_path = sys.argv[1]
    test = len(sys.argv) > 2 and sys.argv[2] == 'test'
    n_out = 40 if test else N_OUT
    plan = make_plan()
    with open(W + 'plan.txt', 'w') as fh_:
        for j, (key, s, length, p_s, h_s, q) in enumerate(plan):
            fh_.write('S%02d %s %4d len %2d  Gesicht_Quelle x %5.0f y %5.0f h %4.0f  Qualitaet %.2f\n'
                      % (j, key, s, length, p_s[0], p_s[1], h_s, q))
    print('Clips je Szene:', ' '.join(p[0] for p in plan), flush=True)
    cmd = ['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '1080x1080', '-r', '30', '-i', '-',
           '-i', W + 'A_audio.wav', '-map', '0:v', '-map', '1:a', '-t', '%.4f' % (n_out / 30.0),
           '-af', 'afade=t=out:st=%.3f:d=0.5' % (n_out / 30.0 - 0.5),
           '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k',
           '-movflags', '+faststart', out_path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for j, (a, b) in enumerate(SHOTS):
        if a >= n_out:
            break
        key, s0, length, p_s, h_s, q = plan[j]
        frames = decode_window(key, s0, length)
        p_t = shot_target(a, b)
        zms = zoom_mats(j, len(frames), (p_t[0], p_t[1]))
        warped = warp_window(frames, key, SP[key][s0:s0 + len(frames)], (p_t[0], p_t[1]), p_t[2], zms)
        st = np.array([stats_lab(w) for w in warped])
        Lsrc, Csrc = float(np.median(st[:, 0])), float(np.median(st[:, 1]))
        am_src, bm_src = float(np.median(st[:, 2])), float(np.median(st[:, 3]))
        A_hue = shot_hue_A(a, b)
        da, db = float(A_hue[0] - am_src), float(A_hue[1] - bm_src)
        for i in range(a, min(b, n_out)):
            idx = min(i - a, len(warped) - 1)
            img = grade(warped[idx], i, Lsrc, Csrc, da, db)
            if i in GAPS:
                img = gaps_black(img, GAPS[i])
            if i in IRIS:
                img = iris(img, IRIS[i])
            proc.stdin.write(cv2.resize(img, (1080, 1080), interpolation=cv2.INTER_LANCZOS4).tobytes())
        print('Szene %02d (%s %d) fertig' % (j, key, s0), flush=True)
    if not test:
        for i in range(MONT_END, N_OUT):
            img = clean_logo_end(np.ascontiguousarray(A_RAW[i]))
            proc.stdin.write(cv2.resize(img, (1080, 1080), interpolation=cv2.INTER_LANCZOS4).tobytes())
    proc.stdin.close()
    proc.wait()
    print('fertig:', out_path)


if __name__ == '__main__':
    main()
