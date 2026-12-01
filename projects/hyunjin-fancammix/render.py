#!/usr/bin/env python3
"""Hyunjin-Edit nach Vorlage 14 (754f8973: 576x576, 20,7 s, Jungkook-Edit mit GTA-Zeichen) - nur mit Hyunjin.

Aufbau der Vorlage (gemessen, siehe measure_ref.py und docs/effekte-katalog.md, Vorlage 14):
  Bild 0-166    Einleitung, 8 Szenen (S1-S7), 166: weißer Schleier in der unteren Bildhälfte
  Bild 167-322  Hauptteil, 9 Szenen (A1-A9); 323 wieder halber Schleier
  Bild 324-479  derselbe Hauptteil noch einmal (Bild für Bild gleich, Versatz 157)
  Bild 480      Schleier, 481 weiß, 482-494 Grau-Verlauf, 495-500 schwarz (danach kommt in der Vorlage die TikTok-Karte)
Je Bild der Vorlage werden Helligkeit, Farbe (Schwarz-Weiß-Blitze), Schärfe (Unschärfe waagerecht/senkrecht getrennt),
Kamerazoom je Szene und die Sonder-Übergänge (Schleier, Vorhang, Schwarzbilder, Grau-Verlauf) auf Hyunjin-Ausschnitte
übertragen. Schrift, Logos und Wasserzeichen der Vorlage und der Quellen werden nicht übernommen. Ton: Ton der Vorlage bis
kurz vor dem TikTok-Jingle.

    python3 render.py OUT.mp4              ganzer Film (ca. 2 Minuten)
    python3 render.py frames S1 A2 ...     nur diese Szenen, Bildstreifen nach check/ (zum Prüfen)

Voraussetzungen: refparams.npz + ref_tables.json (measure_ref.py), plan.json (Auswahl der Ausschnitte), logo_mask.npz,
A_audio.wav (Ton der Vorlage; wird bei Bedarf aus REF erzeugt), Quellen unter projects/skz-material/media (hyunjin_0x.mov, per
link_media.py) und die vier Clips B, C, D, M aus den Uploads (Ordner UPLOADS, Vorlage REF; beides als Umgebungsvariable setzbar).
Zwischendateien liegen in WORK (Standard /tmp/hyunjin-fancammix/).
"""
import json, os, re, subprocess, sys, time
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__)) + '/'
sys.path.insert(0, os.path.join(HERE, '..', '..', 'edit-toolkit'))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'edit-toolkit', 'ai'))
from face_track import FaceTracker, track, smooth_track
from dedupe import unique_indices
from slowmo import resample

MEDIA = HERE + '../skz-material/media/'
UP = os.environ.get('UPLOADS', '/root/.claude/uploads/76d9ce0a-98dc-58e6-a780-8724a9822ba8/')
REF = os.environ.get('REF', UP + '754f8973-v10025g50000dc5h0tfog65oq0qjtkn0.mp4')
WORK = os.environ.get('WORK', '/tmp/hyunjin-fancammix/')   # Zwischendateien (Hauptteil als rohe Bilder, Prüfbilder)
os.makedirs(WORK, exist_ok=True)
OUT = 1080
FPS = 30.0
PAD = 4                                                    # Zusatzbilder vor/nach dem Ausschnitt (Kamera glätten)
FPS_OUT = int(os.environ.get('FPS_OUT', '60'))             # 60: doppelt so flüssig (KI-Zwischenbilder); 30: Bildtakt der Vorlage
SUB = max(1, FPS_OUT // 30)                                # Ausgabebilder je Bild der Vorlage
USE_AI = os.environ.get('KI', '1') == '1'                  # KI-Hochrechnen (Real-ESRGAN) und KI-Zwischenbilder (RIFE)
AI_DENOISE = 0.5                                           # Real-ESRGAN: 0 = mehr Struktur, 1 = sehr glatt
N_TOTAL = 501                                              # Bild 0-500
LOOP_FROM, LOOP_TO, LOOP_OFF = 167, 323, 157               # Bilder 167-322 wiederholen sich bei 324-479

# ----------------------------------------------------------------------------------------------- Szenen der Vorlage
# Name, erstes Bild, Ende (ausschließlich), Gesichtshöhe (Anteil der Bildhöhe), Gesichtslage y (Anteil von oben),
# Kamerazoom der Vorlage (Gesamtfaktor, erstes und letztes scharfes Bild; gemessen mit DIS-Fluss je Szene)
SCENES = [
    ('S1', 0, 22, .297, .24, (1.034, 0, 21)),
    ('S2', 22, 43, .344, .36, (1.096, 22, 36)),
    ('S3', 43, 64, .351, .31, (1.067, 43, 63)),
    ('S4a', 64, 85, .168, .32, (1.112, 64, 84)),
    ('S4b', 85, 105, .09, .22, (1.081, 85, 104)),
    ('S5', 105, 125, .351, .28, (1.168, 105, 119)),
    ('S6', 125, 146, .420, .38, (1.017, 125, 145)),
    ('S7', 146, 167, .22, .45, (0.906, 153, 165)),
    ('A1', 167, 185, .234, .19, (1.036, 171, 184)),
    ('A2', 185, 205, .152, .23, (1.117, 187, 203)),
    ('A3', 205, 224, .312, .32, (1.102, 206, 223)),
    ('A4', 224, 246, .303, .40, (0.908, 224, 244)),
    ('A5', 246, 265, .416, .27, (1.117, 246, 264)),
    ('A6', 265, 284, .549, .41, (0.910, 267, 283)),
    ('A7', 284, 304, .381, .34, (0.963, 284, 303)),
    ('A8', 304, 318, .381, .35, (0.995, 304, 314)),
    ('A9', 318, 324, .361, .37, (0.961, 318, 322)),
]
BLACK = [37, 38, 120, 121, 122, 245, 290, 291, 292, 315, 316, 317]                 # Schwarzbilder (Helligkeit unter 8)
BW = list(range(39, 43)) + [123, 124] + [i for i in range(284, 304) if i not in (290, 291, 292)] + list(range(318, 324))
VEIL_FRAMES = [166, 167, 168, 169, 170, 171, 172, 323]                              # weißer Schleier (Verlauf aus ref_tables)
CURTAIN = {204: ('left', 275), 205: ('right', 294)}                                 # schwarze Spalten (Bild 204 links bis x<275, 205 ab x>=294)
SPOT_BELOW = 0.60                                                                    # Szene wird auf unter 60 % der Quellhelligkeit abgedunkelt: Lichtkegel statt Verstärkung
BLUR_MAX_RATIO = 0.85                                                                # Schärfe unter 85 % der Szene: Unschärfe übertragen

# ----------------------------------------------------------------------------------------------- Quellen
BASE_X = 230                                                # Videobereich der Bildschirmaufnahmen: crop=2096:1180:230:0
# Eintrag: Datei, sicherer Bereich (x0, y0, x1, y1) im Videobereich (ohne Logos, Untertitel, Ränder), Zeitraum (s)
SCREEN = {
    'stage_look': ('hyunjin_03.mov', (240, 0, 1750, 1180), (0.00, 6.08)),
    'stage_calm': ('hyunjin_03.mov', (240, 0, 1750, 1180), (6.08, 10.37)),
    'vlog': ('hyunjin_02.mov', (0, 0, 1920, 1000), (0.00, 8.54)),
    'heart': ('hyunjin_05.mov', (0, 0, 1920, 1000), (4.03, 10.18)),
    'crest': ('hyunjin_05.mov', (40, 90, 2056, 1150), (10.18, 11.66)),
    'glasses': ('hyunjin_05.mov', (0, 0, 1340, 1090), (0.00, 1.52)),
    'mirror': ('hyunjin_01.mov', (116, 0, 1978, 1180), (0.00, 5.53)),
    'kiss': ('hyunjin_04.mov', (0, 0, 2096, 1020), (7.06, 8.50)),
    'green_pose': ('hyunjin_04.mov', (0, 0, 2096, 1180), (8.50, 10.37)),
    'grey_hood': ('hyunjin_04.mov', (0, 0, 2096, 1180), (11.55, 12.86)),
    'concert': ('hyunjin_06.mov', (214, 0, 1881, 990), (0.00, 4.80)),
    'concert_mic': ('hyunjin_06.mov', (360, 0, 1735, 990), (10.20, 11.96)),
}
CLIPS = {
    'B': UP + '34fcde22-v26044gc0000dau2al7og65ub5o20cj0.mp4',
    'C': UP + '4601a722-v24044gl0000d6k1c2fog65v4s2rsno0.mp4',
    'D': UP + '2285a50f-v24044gl0000datv6fvog65s86s5d8d0.mp4',
    'M': UP + 'f491f470-ScreenRecording_11-30-2026_22-29-39_1.mov',
}
CLIP_SIZE = {'B': (576, 1024), 'C': (576, 1024), 'D': (576, 1024), 'M': (900, 900)}
M_CROP = 'crop=900:900:140:350'                             # Dior-Aufnahme: Videobereich ohne Bedienleisten, in Originalgröße
# Wasserzeichen der TikTok-Downloads wandert (links Mitte, später unten rechts). Nur die Stellen, die im Ausschnitt liegen:
# D, Anfang (bis 5,5 s): TikTok-Zeichen mit Nutzername links Mitte (x 0-104, y 452-566)
WM_BOXES = {'D': (5.5, [(0, 452, 104, 566)])}

RP = np.load(HERE + 'refparams.npz')
L_R, C_R, G_R, GX_R, GY_R = RP['L'], RP['C'], RP['G'], RP['gx'], RP['gy']
TAB = json.load(open(HERE + 'ref_tables.json'))
# Kamerabewegung der Vorlage je Bildpaar (t, t+1): [Zoom s, dx, dy, Verfahren] (576er Pixel; Inhalt von t+1, um s vergrößert und um
# (dx, dy) verschoben, ergibt Bild t). Gemessen mit measure_motion.py.
MOTION = {int(k): v for k, v in json.load(open(HERE + 'ref_motion.json')).items()}
# Wischer zu A2 (185-186): die Bilder sind so verschmiert, dass die Messung nicht trägt -> Einschub von rechts, abbremsend
MOTION_FIX = {185: [1.0, 120.0, 0.0, 'fest'], 186: [1.0, 40.0, 0.0, 'fest']}
SHUTTER = 0.5                                              # Bewegungsunschärfe: halbe Bilddauer (wie eine Kamera mit 180°-Verschluss)
ZMAX = 1.45                                                # Kamerazoom höchstens 1,45-fach (Qualität)
LOGOS = np.load(HERE + 'logos.npz')                        # GTA-Zeichen der Vorlage (logos.py), auf Wunsch des Nutzers im Edit
TRACKER = None


# ----------------------------------------------------------------------------------------------- Bildhelfer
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


def clean_src(img_bgr, boxes):
    """Nur die hellen Schriftpixel (weiß) und die farbigen Ränder des TikTok-Zeichens in den Zonen füllen."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, sat, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    white = (v >= 175) & (sat <= 70)
    cyan = (h >= 80) & (h <= 100) & (sat >= 90) & (v >= 120)
    pink = ((h >= 160) | (h <= 10)) & (sat >= 90) & (v >= 120)
    zone = np.zeros(img_bgr.shape[:2], bool)
    for x0, y0, x1, y1 in boxes:
        zone[y0:y1, x0:x1] = True
    m = ((white | cyan | pink) & zone).astype(np.uint8)
    if not m.any():
        return img_bgr
    m = cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=2)
    return fill(img_bgr, m)


def blur_xy(img, sx, sy):
    """Weiche Gauß-Unschärfe getrennt waagerecht (sx) und senkrecht (sy), in Pixeln"""
    kx = cv2.getGaussianKernel(int(2 * np.ceil(3 * sx) + 1), sx).ravel() if sx > 0.05 else np.array([1.0])
    ky = cv2.getGaussianKernel(int(2 * np.ceil(3 * sy) + 1), sy).ravel() if sy > 0.05 else np.array([1.0])
    return cv2.sepFilter2D(img, -1, kx, ky, borderType=cv2.BORDER_REPLICATE)


def small_of(img):
    return cv2.resize(img, (576, 576), interpolation=cv2.INTER_AREA)


def lab_stats(small):
    """Helligkeit, Farbe, mittleres a, b über die oberen 460 Zeilen eines 576er-Bildes (wie die Messung der Vorlage)"""
    lab = cv2.cvtColor(np.ascontiguousarray(small[:460]), cv2.COLOR_BGR2LAB).astype(np.float32)
    a, b = lab[..., 1] - 128, lab[..., 2] - 128
    return float(lab[..., 0].mean()), float(np.sqrt(a * a + b * b).mean()), float(lab[..., 1].mean()), float(lab[..., 2].mean())


def edge_xy(small):
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)[:460]
    return float(np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0)).mean()), float(np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1)).mean())


def edge_g(small):
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)[:460]
    return float(np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)).mean())


def lut_gain(g):
    return np.clip(np.arange(256, dtype=np.float32) * g, 0, 255).astype(np.uint8)


def lut_gamma(g):
    return (255.0 * (np.arange(256) / 255.0) ** g).clip(0, 255).astype(np.uint8)


def mean_L_lut(small, lut):
    return float(cv2.cvtColor(np.ascontiguousarray(cv2.LUT(small[:460], lut)), cv2.COLOR_BGR2LAB)[..., 0].mean())


_SPOT = {}


def spot_masks(yf):
    """Lichtkegel um das Gesicht (Mitte waagerecht, yf senkrecht): 1 am Gesicht, nach außen fallend (576er und Ausgabegröße)"""
    key = round(float(yf), 3)
    if key not in _SPOT:
        def mk(size):
            ys, xs = np.mgrid[0:size, 0:size].astype(np.float32)
            nx = (xs / (size - 1) - 0.5) / 0.30
            ny = (ys / (size - 1) - float(yf)) / 0.40
            return np.exp(-0.5 * (nx * nx + ny * ny)).astype(np.float32)
        _SPOT[key] = (mk(576), mk(OUT))
    return _SPOT[key]


def apply_spot(img, spot, m):
    k = (m + (1.0 - m) * spot)[..., None]
    return np.clip(img.astype(np.float32) * k + 0.5, 0, 255).astype(np.uint8)


def brighten(img, small, Lt):
    """Heller machen: Verstärkung bis 1,5-fach, darüber Gamma (hebt die Schatten, Lichter brennen nicht aus)"""
    lo, hi = 1.0, 6.0
    for _ in range(11):
        mid = np.sqrt(lo * hi)
        if mean_L_lut(small, lut_gain(mid)) < Lt:
            lo = mid
        else:
            hi = mid
    g = np.sqrt(lo * hi)
    if g <= 1.5:
        return cv2.LUT(img, lut_gain(g))
    lo, hi = 0.2, 1.0
    for _ in range(11):
        mid = 0.5 * (lo + hi)
        if mean_L_lut(small, lut_gamma(mid)) > Lt:
            lo = mid
        else:
            hi = mid
    return cv2.LUT(img, lut_gamma(0.5 * (lo + hi)))


def match_L(img, small, Lt, yf, mode):
    """Mittlere Helligkeit (Lab, wie in der Vorlage gemessen) auf Lt bringen.
    mode 'spot' (Szene soll deutlich dunkler werden): Lichtkegel um das Gesicht - der Hintergrund wird dunkel, das Gesicht bleibt hell
    (wie ein Scheinwerfer auf dunkler Bühne; ein gleichmäßiges Abdunkeln würde das Gesicht schwärzen). Heller als die Quelle: Verstärkung.
    mode 'gain': Verstärkung/Gamma wie im Video-Star-Edit (Aufhellen bis 1,5-fach, darüber Gamma; Abdunkeln mit Verstärkung unter 1)."""
    Ls = mean_L_lut(small, lut_gain(1.0))
    if abs(Lt - Ls) < 0.4:
        return img
    if Lt > Ls:
        return brighten(img, small, Lt)
    if mode == 'gain' or Lt < 6:
        lo, hi = 0.0, 1.0
        for _ in range(11):
            mid = 0.5 * (lo + hi)
            if mean_L_lut(small, lut_gain(mid)) > Lt:
                hi = mid
            else:
                lo = mid
        return cv2.LUT(img, lut_gain(0.5 * (lo + hi)))
    sp_s, sp_f = spot_masks(yf)
    # sehr starkes Abdunkeln (Quelle mehr als 3-mal heller als das Ziel): zusätzlich Gamma, damit Lichter hell bleiben und die
    # Mitteltöne in den Schatten sinken (Scheinwerfer-Look statt grauem Dunst)
    gam = 1.0 + float(np.clip((np.log(Ls / max(Lt, 1.0)) - 0.7) / 1.2, 0.0, 1.0))
    if gam > 1.01:
        lg = lut_gamma(gam)
        small, img = cv2.LUT(small, lg), cv2.LUT(img, lg)
    lo, hi = 0.03, 1.0
    for _ in range(10):
        mid = 0.5 * (lo + hi)
        if float(cv2.cvtColor(np.ascontiguousarray(apply_spot(small, sp_s, mid)[:460]), cv2.COLOR_BGR2LAB)[..., 0].mean()) > Lt:
            hi = mid
        else:
            lo = mid
    out = apply_spot(img, sp_f, 0.5 * (lo + hi))
    Lc = float(cv2.cvtColor(np.ascontiguousarray(small_of(out)[:460]), cv2.COLOR_BGR2LAB)[..., 0].mean())
    if Lc > Lt * 1.08:                                    # Lichtkegel allein reicht nicht: zusätzlich gleichmäßig abdunkeln
        out = cv2.LUT(out, lut_gain(Lt / Lc))
    return out


def colorize(img, c, da, db):
    """Farbe (a, b) mit Faktor c skalieren, Farbton um (da, db) verschieben; Helligkeit bleibt (Rechnung in Gleitkomma-Lab)"""
    lab = cv2.cvtColor(img.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    lab[..., 1] = np.clip(lab[..., 1] * c + da * min(1.0, c), -127, 127)
    lab[..., 2] = np.clip(lab[..., 2] * c + db * min(1.0, c), -127, 127)
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR) * 255.0 + 0.5, 0, 255).astype(np.uint8)


def unsharp(img, amount, sigma):
    if amount <= 0.02:
        return img
    bl = cv2.GaussianBlur(img, (0, 0), sigma)
    return np.clip(img.astype(np.float32) + amount * (img.astype(np.float32) - bl), 0, 255).astype(np.uint8)


def _sigma_for(fn, target, hi=60.0, it=11):
    lo = 0.0
    for _ in range(it):
        mid = 0.5 * (lo + hi)
        if fn(mid) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def match_blur(img, small, gx_t, gy_t):
    """Unschärfe so wählen, dass die Kantenstärke waagerecht und senkrecht die Ziele erreicht (gemessen an der 576er Fassung)"""
    sx = sy = 0.0
    for _ in range(2):
        if edge_xy(blur_xy(small, sx, sy))[0] > gx_t:
            sx = _sigma_for(lambda s: edge_xy(blur_xy(small, s, sy))[0], gx_t)
        if edge_xy(blur_xy(small, sx, sy))[1] > gy_t:
            sy = _sigma_for(lambda s: edge_xy(blur_xy(small, sx, s))[1], gy_t)
    k = OUT / 576.0
    return blur_xy(img, sx * k, sy * k), (sx, sy)


def match_blur_iso(img, small, g_t):
    """Gleichmäßige Unschärfe (Schärfe-Verlust in alle Richtungen, wie eine Tiefenunschärfe) bis die Kantenstärke g_t erreicht ist"""
    sg = _sigma_for(lambda s_: edge_g(cv2.GaussianBlur(small, (0, 0), max(s_, 0.05))), g_t)
    k = OUT / 576.0
    return cv2.GaussianBlur(img, (0, 0), max(sg * k, 0.05)), (sg, sg)


def veil(img, a_top, a_bot, y_from=0):
    """Weißer Schleier: Anteil Weiß wächst/fällt linear von a_top (Zeile y_from) bis a_bot (letzte Zeile); darüber nichts"""
    ys = np.arange(OUT, dtype=np.float32)
    al = a_top + (a_bot - a_top) * np.clip((ys - y_from) / max(OUT - 1 - y_from, 1), 0, 1)
    al[:y_from] = 0.0
    al = al[:, None, None]
    return np.clip(img.astype(np.float32) * (1 - al) + 255.0 * al, 0, 255).astype(np.uint8)


_GRAY_L = None


def gray_for_L(Lt):
    """Grauwert (0-255), dessen Lab-Helligkeit (cv2-Maß) Lt ist"""
    global _GRAY_L
    if _GRAY_L is None:
        _GRAY_L = np.array([cv2.cvtColor(np.full((1, 1, 3), g, np.uint8), cv2.COLOR_BGR2LAB)[0, 0, 0] for g in range(256)], np.float32)
    return int(np.argmin(np.abs(_GRAY_L - Lt)))


# ----------------------------------------------------------------------------------------------- Quellen laden
def _gray96(img_rgb):
    return cv2.resize(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY), (96, 96), interpolation=cv2.INTER_AREA).astype(np.float32)


def real_frames(arr):
    """Indizes der echten (neuen) Bilder einer Aufnahme. Bildschirmaufnahmen und Fancams enthalten doppelte Bilder (60-fps-Aufnahme eines
    30-fps-Videos, 24-fps-Video im 30-fps-Behälter: jedes 5. Bild doppelt). dedupe.unique_indices wirft die meisten weg; Bilder, die sich
    kaum von dem zuletzt behaltenen unterscheiden (unter 8 % der typischen Änderung), fallen zusätzlich weg."""
    keep = unique_indices(arr)
    sm = [_gray96(arr[k]) for k in keep]
    d = np.array([np.abs(sm[i + 1] - sm[i]).mean() for i in range(len(sm) - 1)]) if len(sm) > 1 else np.array([1.0])
    thr = max(0.02, 0.08 * float(np.median(d)))
    out, last = [keep[0]], sm[0]
    for j in range(1, len(keep)):
        if float(np.abs(sm[j] - last).mean()) >= thr:
            out.append(keep[j])
            last = sm[j]
    return out


def decode_real(path, vf, w, h, s, e):
    """Bilder (RGB) mit ihren echten Zeiten im Bereich s..e Sekunden, ohne Auffüllen oder Verwerfen von Bildern"""
    r = subprocess.run(['ffmpeg', '-v', 'info', '-ss', '%.3f' % s, '-t', '%.3f' % (e - s), '-i', path, '-vf', vf + ',format=rgb24,showinfo',
                        '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True)
    arr = np.frombuffer(r.stdout, np.uint8).reshape(-1, h, w, 3)
    times = np.array([float(x) for x in re.findall(rb'pts_time:([0-9.]+)', r.stderr)])
    m = min(len(arr), len(times))
    return arr[:m], times[:m] + s


def load_window(en, t0, n, hint_frac):
    """Echte Bilder (RGB, ohne Doppelte, Wasserzeichen entfernt) mit ihren Zeiten und die geglättete Gesichtsspur (cx, cy, h) zu den
    Ausgabezeiten t0 + k/FPS_OUT (k = -PAD*SUB ... (n+PAD)*SUB-1). Die Spur wird auf gleichmäßig nachgerechneten Bildern gemessen."""
    global TRACKER
    TRACKER = TRACKER or FaceTracker(score=0.5)
    want = t0 + np.arange(-PAD * SUB, (n + PAD) * SUB) / float(FPS_OUT)
    if en in SCREEN:
        f, (x0, y0, x1, y1), (tmin, tmax) = SCREEN[en]
        s = max(tmin, float(want[0]) - 0.25)
        e = min(tmax, float(want[-1]) + 0.35)
        w, h = (x1 - x0) // 2 * 2, (y1 - y0) // 2 * 2                       # gerade Maße (ffmpeg rundet bei YUV 4:2:0 sonst selbst)
        vf = 'crop=%d:%d:%d:%d,hqdn3d=1.6:1.2:2.5:2.5,scale=in_color_matrix=bt709:in_range=tv' % (w, h, (BASE_X + x0) // 2 * 2, y0 // 2 * 2)
        arr, times = decode_real(MEDIA + f, vf, w, h, s, e)
    else:
        w, h = CLIP_SIZE[en]
        s = max(0.0, float(want[0]) - 0.25)
        e = float(want[-1]) + 0.35
        arr, times = decode_real(CLIPS[en], (M_CROP if en == 'M' else 'null'), w, h, s, e)
    keep = real_frames(arr)
    arr, times = arr[keep].copy(), times[keep]
    if en not in SCREEN:                                                    # Wasserzeichen / Sendersymbole der TikTok-Downloads
        wm = WM_BOXES.get(en)
        for k in range(len(arr)):
            bgr = np.ascontiguousarray(arr[k][:, :, ::-1])
            if wm and t0 < wm[0]:
                bgr = clean_src(bgr, wm[1])
            if en in ('C', 'D'):
                bgr = remove_mtv(bgr)
            arr[k] = bgr[:, :, ::-1]
    want = np.clip(want, float(times[0]), float(times[-1]))
    frames, _ = resample(arr, times, want)
    H_, W_ = frames.shape[1:3]
    hint = (hint_frac[0] * W_, hint_frac[1] * H_)
    raw = track(list(frames), hint=hint, tracker=TRACKER, max_jump=0.35)
    del frames
    fx, fy, fh = smooth_track(want, raw, sigma_s=0.2)
    found = int((~np.isnan(raw[:, 0])).sum())
    return dict(real=arr, real_t=times, times=want, fx=fx, fy=fy, fh=fh, safe=(0, 0, W_, H_), found=found, total=len(want),
                kind='screen' if en in SCREEN else 'clip', n_real=len(keep))


class Source:
    """Liefert den Quellbereich (alle Ausschnitte der Szene plus Rand) zu jeder Ausgabezeit: echte Bilder per KI hochgerechnet
    (Real-ESRGAN) und leicht nachbearbeitet; liegt die Zeit zwischen zwei echten Bildern, ein KI-Zwischenbild (RIFE: Bewegungsfeld auf
    den Originalbildern, angewendet auf die hochgerechneten Fassungen). Ohne KI: Clean-Filter und das bisherige Verfahren."""

    def __init__(self, win, crops):
        self.R, self.rt = win['real'], win['real_t']
        H, W = self.R.shape[1:3]
        m = 0.58
        self.x0 = int(max(0, np.floor((crops[:, 0] - crops[:, 2] * m).min())))
        self.y0 = int(max(0, np.floor((crops[:, 1] - crops[:, 2] * m).min())))
        self.x1 = int(min(W, np.ceil((crops[:, 0] + crops[:, 2] * m).max())))
        self.y1 = int(min(H, np.ceil((crops[:, 1] + crops[:, 2] * m).max())))
        S_med = float(np.median(crops[:, 2]))
        g = OUT / S_med                                                   # Ausgabepixel je Quellpixel
        self.p = float(min(1.0, max(0.5, 1.6 * g / 4.0))) if USE_AI else 1.0
        self.E = 4.0 * self.p if USE_AI else 1.0                         # Vergrößerung des Quellbereichs
        self.k_out = S_med * self.E / OUT                                 # Pixel des Quellbereichs je Ausgabepixel
        self.k_src = S_med / OUT
        self.cache, self.fcache = {}, {}

    def roi(self, idx):
        return np.ascontiguousarray(self.R[idx][self.y0:self.y1, self.x0:self.x1])

    def enhanced(self, idx):
        if idx not in self.cache:
            r = self.roi(idx)
            if USE_AI:
                from realesrgan import upscale
                if self.p < 0.999:
                    r = cv2.resize(r, (int(round(r.shape[1] * self.p)), int(round(r.shape[0] * self.p))), interpolation=cv2.INTER_AREA)
                big = upscale(r, denoise=AI_DENOISE)
                self.cache[idx] = polish(big, self.k_out, smooth=False, sharp=0.35, micro=0.15)
            else:
                self.cache[idx] = polish(r, self.k_src)
        return self.cache[idx]

    def at(self, tw):
        rt = self.rt
        j = int(np.searchsorted(rt, tw))
        for c in (j, j - 1):
            if 0 <= c < len(rt) and abs(rt[c] - tw) <= 0.0025:
                return self.enhanced(c)
        if j <= 0:
            return self.enhanced(0)
        if j >= len(rt):
            return self.enhanced(len(rt) - 1)
        a, b = j - 1, j
        w = float((tw - rt[a]) / (rt[b] - rt[a]))
        if not USE_AI:
            from slowmo import midframe
            return polish(midframe(self.roi(a), self.roi(b), t=w), self.k_src)
        from rife import flow_mask, apply_flow
        key = (a, round(w, 3))
        if key not in self.fcache:
            ra, rb = self.roi(a), self.roi(b)
            sc = min(1.0, 760.0 / max(ra.shape[:2]))
            if sc < 0.999:
                size = (int(round(ra.shape[1] * sc)), int(round(ra.shape[0] * sc)))
                ra, rb = cv2.resize(ra, size, interpolation=cv2.INTER_AREA), cv2.resize(rb, size, interpolation=cv2.INTER_AREA)
            self.fcache[key] = flow_mask(ra, rb, w)
        flow, mask = self.fcache[key]
        return apply_flow(self.enhanced(a), self.enhanced(b), flow, mask)

    def to_local(self, crops):
        """Ausschnitte (Quellkoordinaten) in Koordinaten des (hochgerechneten) Quellbereichs"""
        out = crops.astype(float).copy()
        out[:, 0] = (out[:, 0] - self.x0) * self.E
        out[:, 1] = (out[:, 1] - self.y0) * self.E
        out[:, 2] = out[:, 2] * self.E
        return out


_MTV = None


def remove_mtv(img_bgr):
    """MTV-Zeichen oben rechts in den Clips C und D (fester Ort, Form aus dem Zeitmedian vieler Bilder)"""
    global _MTV
    if _MTV is None:
        full = np.zeros((1024, 576), np.uint8)
        full[40:130, 360:480] = np.load(HERE + 'logo_mask.npz')['m'].astype(np.uint8)
        _MTV = cv2.dilate(full, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return cv2.inpaint(np.ascontiguousarray(img_bgr), _MTV, 5, cv2.INPAINT_TELEA)


# ----------------------------------------------------------------------------------------------- Kamera
def zoom_curve(zoom, a, b):
    """Kamerazoom der Vorlage in der Szene: gleichmäßig hinein oder heraus, nie über den Ausgangsausschnitt hinaus.
    Wird in der Vorlage herausgezoomt, beginnt der Ausschnitt näher und endet beim Ausgangsausschnitt."""
    Z, ma, mb = zoom
    rho = np.log(Z) / max(mb - ma, 1)
    n = b - a
    shift = min(0.0, rho * (n - 1))
    return np.exp(rho * np.arange(n) - shift)


def crop_geometry(win, f_t, yf, a, b):
    """Grundausschnitt je Ausgabebild: Mitte (cx, cy) und Seitenlänge S. Gesicht waagerecht in der Mitte, Höhe und Größe wie in der
    Vorlage (soweit die Quelle es erlaubt), immer im sicheren Bereich. Die Kamerabewegung kommt danach dazu (camera_path)."""
    n = (b - a) * SUB
    sl = slice(PAD * SUB, PAD * SUB + n)
    fx, fy, fh = win['fx'][sl].astype(float), win['fy'][sl].astype(float), win['fh'][sl].astype(float)
    x0, y0, x1, y1 = win['safe']
    fh_med = float(np.median(fh))
    smax = float(min(x1 - x0, y1 - y0))
    lim = float(min(np.percentile(2 * np.minimum(fx - x0, x1 - fx), 5), np.percentile((fy - y0) / yf, 5), np.percentile((y1 - fy) / (1 - yf), 5)))
    s0 = max(min(fh_med / f_t, smax, lim), 0.3 * smax)
    S = np.clip(s0 * fh / fh_med, 0.88 * s0, 1.12 * s0)
    S = np.minimum(S, smax)
    cx = np.clip(fx, x0 + S / 2, x1 - S / 2)
    cy = np.clip(fy + (0.5 - yf) * S, y0 + S / 2, y1 - S / 2)
    return cx, cy, S, dict(face_frac=float(fh_med / s0), s0=s0, smax=smax)


def camera_path(a, b, zoom):
    """Kamerabewegung der Vorlage in der Szene, Bild für Bild: Zoom Z (>= 1) und Verschiebung T (x, y in 576er Pixeln).
    Aus den gemessenen Bildpaaren aufsummiert; Lücken (Schleier, Schwarzbilder, Vorhang) mit den Nachbarwerten gefüllt. Kleine
    Verschiebungen (unter 3 px) sind meist Bewegung der Person in der Vorlage, keine Kamera: sie fallen weg. In ruhigen Bildern
    liegt die Kamera auf dem Grundausschnitt (Gesicht mittig); bei Wischern, Zoom-Stößen und Schwenks bewegt sie sich wie im Vorbild."""
    n = b - a
    Zs, ma, mb = zoom
    s_steady = float(np.exp(-np.log(Zs) / max(mb - ma, 1)))     # gleichmäßiger Szenenzoom je Bild
    s, d = np.full(n - 1, s_steady), np.full((n - 1, 2), np.nan)
    for k in range(n - 1):
        t = a + k
        m = MOTION_FIX.get(t) or MOTION.get(t)
        if m is not None:
            s[k], d[k] = m[0], (m[1], m[2])
    for arr in (d[:, 0], d[:, 1]):
        ok = np.isfinite(arr)
        if not ok.any():
            arr[:] = 0.0
        elif not ok.all():
            arr[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), arr[ok])
    s = np.clip(s, 0.85, 1.18)
    mag = np.hypot(d[:, 0], d[:, 1])
    d *= np.clip((mag - 3.0) / 6.0, 0.0, 1.0)[:, None]
    Z, T = np.ones(n), np.zeros((n, 2))
    for k in range(n - 1):
        Z[k + 1] = Z[k] / s[k]
        T[k + 1] = (T[k] - d[k]) / s[k]
    Z = Z / Z.min()
    if Z.max() > ZMAX:                                       # sehr starker Zoom: Verlauf behalten, Umfang begrenzen
        Z = Z ** (np.log(ZMAX) / np.log(Z.max()))
    speed = np.r_[np.hypot(*np.diff(T, axis=0).T), 0.0]
    calm = speed < 3.0
    T = T - (np.median(T[calm], axis=0) if calm.any() else T[-1])
    return Z, np.clip(T, -0.6 * 576, 0.6 * 576)


def camera_path_out(a, b, zoom):
    """Kameraweg im Ausgabetakt: die Werte je Vorlagenbild weich (PCHIP, ohne Überschwingen) auf die Zwischenzeiten gelegt"""
    Z, T = camera_path(a, b, zoom)
    if SUB == 1:
        return Z, T
    from scipy.interpolate import PchipInterpolator
    n = b - a
    k = np.arange(n)
    kk = np.arange(n * SUB) / float(SUB)
    lz = PchipInterpolator(k, np.log(Z), extrapolate=True)(kk)
    tx = PchipInterpolator(k, T[:, 0], extrapolate=True)(kk)
    ty = PchipInterpolator(k, T[:, 1], extrapolate=True)(kk)
    Zo = np.exp(lz)
    return Zo / min(1.0, Zo.min()), np.stack([tx, ty], 1)


def camera_crops(cx, cy, S, Z, T, safe):
    """Grundausschnitt + Kamerabewegung. Läuft der Ausschnitt dabei aus der Quelle (Wischer), wird etwas näher herangezoomt statt
    gespiegelte Ränder zu zeigen; dieser Zusatzzoom verläuft weich über die Nachbarbilder."""
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d
    x0, y0, x1, y1 = safe
    n = len(cx)

    def place(k, f):
        Sk = S[k] / (Z[k] * f)
        return cx[k] - T[k, 0] * Sk / 576.0, cy[k] - T[k, 1] * Sk / 576.0, Sk

    need = np.ones(n)
    for k in range(n):
        f = 1.0
        while f < 1.6:
            c_x, c_y, Sk = place(k, f)
            if c_x - Sk / 2 >= x0 - 0.5 and c_x + Sk / 2 <= x1 + 0.5 and c_y - Sk / 2 >= y0 - 0.5 and c_y + Sk / 2 <= y1 + 0.5:
                break
            f *= 1.02
        need[k] = f
    f_s = gaussian_filter1d(maximum_filter1d(need, 7 * SUB), 2.5 * SUB) if n > 1 else need     # Zusatzzoom über mehrere Bilder verteilen (kein Ruck)
    f_s = np.maximum(f_s, need)
    out = []
    for k in range(n):
        c_x, c_y, Sk = place(k, f_s[k])
        c_x = float(np.clip(c_x, x0 + Sk / 2, x1 - Sk / 2))
        c_y = float(np.clip(c_y, y0 + Sk / 2, y1 - Sk / 2))
        out.append((c_x, c_y, Sk))
    return np.array(out)


def warp(img_rgb, cx, cy, S, flags=cv2.INTER_LANCZOS4):
    sc = OUT / S
    M = np.array([[sc, 0, (OUT - 1) / 2 - sc * cx], [0, sc, (OUT - 1) / 2 - sc * cy]], np.float32)
    out = cv2.warpAffine(img_rgb, M, (OUT, OUT), flags=flags, borderMode=cv2.BORDER_REPLICATE)
    return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)


def warp_motion(img_rgb, crops, k, n_max=28):
    """Ausschnitt mit Bewegungsunschärfe der Kamera: Mittelwert über Zwischenstellungen der Kamera zwischen k-SHUTTER/2 und
    k+SHUTTER/2 (Schwenk = Schlieren in Bewegungsrichtung, Zoom = Zoom-Schlieren). An den Szenenrändern läuft die Bewegung weiter."""
    n = len(crops)
    cur = crops[k].astype(float)
    prv = crops[k - 1].astype(float) if k > 0 else 2 * cur - crops[min(k + 1, n - 1)]
    nxt = crops[k + 1].astype(float) if k + 1 < n else 2 * cur - crops[max(k - 1, 0)]
    h = SHUTTER / 2
    pa = cur + (prv - cur) * h
    pb = cur + (nxt - cur) * h
    disp = np.hypot(pb[0] - pa[0], pb[1] - pa[1]) * OUT / cur[2] + abs(np.log(max(pb[2], 1) / max(pa[2], 1))) * OUT / 2
    N = int(np.clip(np.ceil(disp / 3.0), 1, n_max))
    if N == 1:
        return warp(img_rgb, *cur), 1
    acc = np.zeros((OUT, OUT, 3), np.float32)
    for j in range(N):
        u = (j + 0.5) / N * 2 - 1                                  # -1 .. 1
        p = cur + (pa - cur) * (-u) if u < 0 else cur + (pb - cur) * u
        acc += warp(img_rgb, p[0], p[1], p[2], cv2.INTER_CUBIC).astype(np.float32)
    return np.clip(acc / N + 0.5, 0, 255).astype(np.uint8), N


def polish(img_rgb, k, smooth=True, sharp=1.0, micro=0.35):
    """„Clean“-Filter (Wunsch: „wie geleckt“): Rauschen und Kompressionsblöcke kantenerhaltend glätten, feine Kanten nachschärfen,
    lokaler Kontrast (Klarheit), leichte Kontrastkurve und ein weicher Glanz auf hellen Stellen. k = Quellpixel je Ausgabepixel
    (die Stärken sind für das 1080er Bild gewählt und werden auf die Quelle umgerechnet)."""
    x = cv2.bilateralFilter(img_rgb, 0, 12, max(0.8, 3.0 * k)) if smooth else img_rgb
    f = x.astype(np.float32)
    f = f + sharp * (f - cv2.GaussianBlur(f, (0, 0), max(0.5, 1.4 * k)))
    f = f + micro * (f - cv2.GaussianBlur(f, (0, 0), max(0.4, 0.8 * k)))
    lab = cv2.cvtColor(np.clip(f / 255.0, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
    Lc = lab[..., 0]
    Lc = Lc + 0.35 * (Lc - cv2.GaussianBlur(Lc, (0, 0), max(2.0, 22 * k)))
    m = float(Lc.mean())
    lab[..., 0] = np.clip(m + (Lc - m) * 1.08, 0, 100)
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB) * 255.0
    hi = np.clip((out - 150.0) / 105.0, 0, 1) * out
    bl = cv2.GaussianBlur(hi, (0, 0), max(2.0, 18 * k))
    out = 255.0 - (255.0 - out) * (255.0 - 0.12 * bl) / 255.0
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def add_logo(img, i):
    """GTA-Zeichen der Vorlage unten links: Einleitung (bis Bild 166) „VI“, danach „San Andreas“; ab Bild 481 (Weiß, Grau, Schwarz) keins"""
    if i >= 481:
        return img
    name = 'vi' if i <= 166 else 'sa'
    p = LOGOS[name + '_p'].astype(np.float32)
    al = LOGOS[name + '_a'].astype(np.float32)[..., None] / 255.0
    x, y = (int(v) for v in LOGOS[name + '_xy'])
    h, w = al.shape[:2]
    out = img.copy()
    reg = out[y:y + h, x:x + w].astype(np.float32)
    out[y:y + h, x:x + w] = np.clip(p + (1 - al) * reg + 0.5, 0, 255).astype(np.uint8)
    return out


# ----------------------------------------------------------------------------------------------- Szene bauen
def _runs(idx):
    """Folgen aufeinanderfolgender Zahlen"""
    out, cur = [], []
    for i in idx:
        if cur and i != cur[-1] + 1:
            out.append(cur)
            cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return out


def special(i):
    return i in BLACK or i in VEIL_FRAMES or i in CURTAIN


def scene_frames(sc, p):
    """Alle Ausgabebilder (BGR, 1080x1080) einer Szene im Ausgabetakt (SUB Bilder je Vorlagenbild): Ausschnitt mit der Kamerabewegung
    der Vorlage und Bewegungsunschärfe, Quelle per KI hochgerechnet (Zwischenbilder per KI), Helligkeit/Farbe/Schärfe je Bild aus der
    Vorlage, Sonder-Übergänge. Rückgabe: {Ausgabebild j: Bild}, Vorlagenbild zu j ist a + j // SUB."""
    name, a, b, f_t, yf, zoom = sc
    n = b - a
    no = n * SUB
    win = load_window(p['entry'], p['t0'], n, p['hint'])
    cx, cy, S, info = crop_geometry(win, f_t, yf, a, b)
    Z, T = camera_path_out(a, b, zoom)
    crops = camera_crops(cx, cy, S, Z, T, win['safe'])
    up = OUT / float(np.median(crops[:, 2]))
    src = Source(win, crops)
    lcrops = src.to_local(crops)
    tw = win['times'][PAD * SUB: PAD * SUB + no]
    ref = lambda j: a + j // SUB                                          # Vorlagenbild zu Ausgabebild j
    idx = list(range(a, b))
    # --- Stufe 1: Ausschnitt mit Kamerabewegung und Bewegungsunschärfe, Helligkeit je Bild der Vorlage
    steady = [i for i in idx if not special(i) and GX_R[i] >= 0.85 * np.median(GX_R[[j for j in idx if not special(j)]])]
    if not steady:
        steady = [i for i in idx if not special(i)]
    L_steady = float(np.median(L_R[steady]))
    raw, raw_small, Ls, mb_count = {}, {}, {}, {}
    for j in range(no):
        i = ref(j)
        if i in BLACK:
            continue
        img, nmb = warp_motion(src.at(float(tw[j])), lcrops, j)
        mb_count[j] = nmb
        raw[j] = img
        raw_small[j] = small_of(img)
        Ls[j] = mean_L_lut(raw_small[j], lut_gain(1.0))
    src.cache.clear()
    ratio = L_steady / max(float(np.median(list(Ls.values()))), 1.0)
    mode = 'spot' if ratio < SPOT_BELOW else 'gain'
    imgs, smalls = {}, {}
    for j in raw:
        i = ref(j)
        Lt = L_steady if (i in VEIL_FRAMES or i in CURTAIN) else float(L_R[i])
        imgs[j] = match_L(raw[j], raw_small[j], Lt, yf, mode)
        smalls[j] = small_of(imgs[j])
    del raw, raw_small
    # --- Stufe 2: Farbe. Szenenfarbe teilweise an die Vorlage angleichen, Farbblitze/Schwarz-Weiß je Bild wie in der Vorlage
    ok = [j for j in imgs if ref(j) not in BW and not special(ref(j))]
    st = np.array([lab_stats(smalls[j]) for j in ok]) if ok else np.zeros((1, 4))
    Cn = float(np.median(st[:, 1]))
    cidx = [i for i in idx if i not in BW and not special(i) and C_R[i] >= 1.0]
    Ct_med = float(np.median(C_R[cidx])) if cidx else Cn
    s_scene = float(np.clip(Ct_med / max(Cn, 1e-3), 0.55, 1.15))
    am, bm = float(np.median(st[:, 2])), float(np.median(st[:, 3]))
    ha, hb = TAB['hue'][name]
    da = float(np.clip(0.25 * (ha - am), -4, 4))
    db = float(np.clip(0.25 * (hb - bm), -4, 4))
    for j in list(imgs):
        i = ref(j)
        if i in BW:
            c, d_a, d_b = 0.0, 0.0, 0.0
        elif special(i):
            c, d_a, d_b = s_scene, da, db
        else:
            c, d_a, d_b = s_scene * float(np.clip(C_R[i] / max(Ct_med, 1.0), 0.0, 1.6)), da, db
        imgs[j] = colorize(imgs[j], c, d_a, d_b)
        smalls[j] = small_of(imgs[j])
    # --- Stufe 3: Rest-Unschärfe der Vorlage (waagerecht/senkrecht getrennt), relativ zur Schärfe der Szene
    base = [j for j in imgs if ref(j) in steady and mb_count.get(j, 1) <= 3] or [j for j in imgs if ref(j) in steady]
    bgx = float(np.median([edge_xy(smalls[j])[0] for j in base])) if base else 1.0
    bgy = float(np.median([edge_xy(smalls[j])[1] for j in base])) if base else 1.0
    bgg = float(np.median([edge_g(smalls[j]) for j in base])) if base else 1.0
    gxs = float(np.median(GX_R[steady]))
    gys = float(np.median(GY_R[steady]))
    gs = float(np.median(G_R[steady]))
    plan_blur = {}
    for i in idx:
        if special(i):
            continue
        rx, ry, rg = min(1.0, GX_R[i] / gxs), min(1.0, GY_R[i] / gys), min(1.0, G_R[i] / gs)
        if min(rx, ry) < BLUR_MAX_RATIO:
            plan_blur[i] = ['xy' if ry / max(rx, 1e-3) >= 1.45 else 'iso', rx, ry, rg]
    iso = sorted(i for i, v in plan_blur.items() if v[0] == 'iso')
    for run in _runs(iso):
        if len(run) >= 3:
            rg_ = np.array([plan_blur[i][3] for i in run])
            sm = rg_.copy()
            sm[1:-1] = 0.25 * rg_[:-2] + 0.5 * rg_[1:-1] + 0.25 * rg_[2:]
            for i, v in zip(run, sm):
                plan_blur[i][3] = float(v)
    blur_log = {}
    for j in list(imgs):
        i = ref(j)
        if i not in plan_blur:
            continue
        kind, rx, ry, rg = plan_blur[i]
        if kind == 'xy':
            imgs[j], sig = match_blur(imgs[j], smalls[j], bgx * rx, bgy * ry)
        else:
            imgs[j], sig = match_blur_iso(imgs[j], smalls[j], bgg * rg)
        if j % SUB == 0:
            blur_log[i] = (round(rx, 2), round(ry, 2), round(sig[0], 1), round(sig[1], 1))
    # --- Stufe 4: Sonder-Übergänge (gelten für alle Ausgabebilder eines Vorlagenbilds)
    out = {}
    for j in range(no):
        i = ref(j)
        if i in BLACK:
            out[j] = np.zeros((OUT, OUT, 3), np.uint8)
            continue
        img = imgs[j]
        if i in VEIL_FRAMES:
            at, ab = TAB['veil'][str(i)]
            img = veil(img, at, ab, y_from=OUT // 2 if i in (166, 323) else 0)
        elif i in CURTAIN:
            side, x = CURTAIN[i]
            xs = int(round(x * OUT / 576.0))
            img = img.copy()
            if side == 'left':
                img[:, :xs] = 0
            else:
                img[:, xs:] = 0
            img = match_L(img, small_of(img), float(L_R[i]), yf, 'gain')            # sichtbarer Teil so hell wie in der Vorlage
        out[j] = img
    log = dict(entry=p['entry'], t0=p['t0'], found='%d/%d' % (win['found'], win['total']), real=win['n_real'], face_frac=round(info['face_frac'], 2),
               side=round(float(np.median(crops[:, 2]))), safe_max=round(info['smax']), up=round(up, 2), ki_scale=round(src.E, 2),
               L_steady=round(L_steady, 1), zoom=(round(float(Z.min()), 2), round(float(Z.max()), 2)), shift=round(float(np.abs(T).max())),
               mblur=max(mb_count.values() or [1]), s_scene=round(s_scene, 2), hue=(round(da, 1), round(db, 1)), mode=mode,
               ratio=round(ratio, 2), blur=blur_log)
    return out, log


# ----------------------------------------------------------------------------------------------- Ton
def ensure_audio():
    wav = WORK + 'A_audio.wav'
    if not os.path.exists(wav):
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', REF, '-vn', '-ac', '2', '-ar', '44100', '-c:a', 'pcm_s16le', wav], check=True)
    return wav


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'OUT.mp4'
    plan = {p['scene']: p for p in json.load(open(HERE + 'plan.json'))}
    if mode == 'frames':
        names = sys.argv[2:] or [s[0] for s in SCENES]
        os.makedirs(WORK + 'check', exist_ok=True)
        for sc in SCENES:
            if sc[0] not in names:
                continue
            t = time.time()
            frames, log = scene_frames(sc, plan[sc[0]])
            keys = sorted(frames)
            sel = keys[::max(1, len(keys) // 8)][:9]
            strip = np.hstack([cv2.resize(add_logo(frames[j], sc[1] + j // SUB), (240, 240), interpolation=cv2.INTER_AREA) for j in sel])
            for q, j in enumerate(sel):
                cv2.putText(strip, '%d.%d' % (sc[1] + j // SUB, j % SUB), (q * 240 + 4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
            cv2.imwrite(WORK + 'check/szene_%s.jpg' % sc[0], strip, [cv2.IMWRITE_JPEG_QUALITY, 90])
            np.savez_compressed(WORK + 'check/szene_%s.npz' % sc[0], **{'%d_%d' % (sc[1] + j // SUB, j % SUB): frames[j] for j in keys})
            print(sc[0], '%.1f s' % (time.time() - t), {k: v for k, v in log.items() if k != 'blur'}, flush=True)
        return
    out_path = mode
    wav = ensure_audio()
    n_audio = 16.63
    dur = N_TOTAL / FPS
    cmd = ['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '%dx%d' % (OUT, OUT), '-r', str(FPS_OUT), '-i', '-',
           '-i', wav, '-map', '0:v', '-map', '1:a', '-t', '%.4f' % dur,
           '-af', 'atrim=end=%.3f,afade=t=out:st=%.3f:d=0.18,apad=whole_dur=%.4f' % (n_audio, n_audio - 0.2, dur),
           '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k',
           '-movflags', '+faststart', out_path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    main_raw = WORK + 'main_167_322.raw'
    fmain = open(main_raw, 'wb')
    written = 0
    t_all = time.time()
    for sc in SCENES:
        t = time.time()
        frames, log = scene_frames(sc, plan[sc[0]])
        for j in range((sc[2] - sc[1]) * SUB):
            i = sc[1] + j // SUB
            proc.stdin.write(add_logo(frames[j], i).tobytes())
            written += 1
            if LOOP_FROM <= i < LOOP_TO:
                fmain.write(frames[j].tobytes())                             # ohne Zeichen (kommt beim Schreiben dazu)
        del frames
        print('%s fertig (%.0f s, gesamt %.0f s): %s' % (sc[0], time.time() - t, time.time() - t_all, {k: v for k, v in log.items() if k != 'blur'}), flush=True)
        if log['blur']:
            print('     Unschärfe je Bild (rx, ry, sigma x, sigma y):', log['blur'], flush=True)
    fmain.close()
    assert written == (LOOP_TO + 1) * SUB, written                          # Bild 0-323
    n_main = (LOOP_TO - LOOP_FROM) * SUB
    fsize = OUT * OUT * 3
    with open(main_raw, 'rb') as f:                                          # Bild 324-479: Hauptteil noch einmal
        for k in range(n_main):
            img = np.frombuffer(f.read(fsize), np.uint8).reshape(OUT, OUT, 3)
            proc.stdin.write(add_logo(img, LOOP_FROM + LOOP_OFF + k // SUB).tobytes())
            written += 1
        f.seek((n_main - 1) * fsize)                                         # Bild 480: letztes Hauptteil-Bild unter dem Schleier
        last = np.frombuffer(f.read(fsize), np.uint8).reshape(OUT, OUT, 3)
    at, ab = TAB['veil']['480']
    for _ in range(SUB):
        proc.stdin.write(add_logo(veil(last, at, ab), 480).tobytes())
        written += 1
    for i in range(481, N_TOTAL):                                            # Bild 481-500: weiß, Grau-Verlauf, schwarz
        g = gray_for_L(float(L_R[i])) if L_R[i] >= 1 else 0
        for _ in range(SUB):
            proc.stdin.write(np.full((OUT, OUT, 3), g, np.uint8).tobytes())
            written += 1
    proc.stdin.close()
    proc.wait()
    assert written == N_TOTAL * SUB, written
    os.remove(main_raw)
    print('fertig: %s (%d Bilder, %d fps, KI %s, %.0f s)' % (out_path, written, FPS_OUT, 'an' if USE_AI else 'aus', time.time() - t_all))


if __name__ == '__main__':
    main()
