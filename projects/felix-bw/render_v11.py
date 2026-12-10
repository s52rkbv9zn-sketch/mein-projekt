#!/usr/bin/env python3
"""Felix-S/W v10: v9 (Material, Ton, Schnittfolge, Look) mit neuen Übergängen nach der Hyunjin-Vorlage (TikTok 4494a0b0).

Neu gegenüber v9 (render_v9.py bleibt unverändert):
* Übergänge wie die Vorlage: der neue Shot kommt stark vergrößert und waagerecht verwischt herein (helle Körperteile
  groß verschmiert) und wird über 8–19 Bilder scharf (Zoom mit leichtem Überschwingen, Unschärfe nimmt ab);
  Datamosh-Blöcke und Scanline-Risse liegen mitten im Übergang. Kein Rauschen, kein harter Sprung auf ein scharfes
  Bild. Drops (3,0 s / 8,2 s) je 19 Bilder, vorher zoomt der alte Shot verwischt ins Dunkel.
* Keine Weißblitze mehr: bei 3,9 s / 8,9 s wächst ein Bloom von der Lichtquelle über Felix, der Schnitt liegt darin,
  danach schrumpft er. Helligkeit je Bild an die Vorlage angeglichen (Gamma außerhalb des Gesichts, höchstens ~92/255).
* Dauernde Handkamera (Drift, Wackeln, leichte Drehung) mit Bewegungsunschärfe in jedem Shot.
* Glitzer entsteht über ~8 Bilder an der ganzen Körperkontur, breitet sich mit der Bewegung aus und füllt den Körper.
* Kantenlicht nur von der Lichtquelle (heller Umriss aus der Quelle wird entfernt), Schwarz tiefer.

    STAREDIT_RVM=… python3 render_v10.py PROJEKT_DIR FACES.json OUT.mp4 --cache DIR --ref-curve VORLAGE.mp4 [--audio V9.mp4]
    … --t0 2.9 --t1 3.4   (Teststück)    … --stills 3.1,4.5 --ref VORLAGE.mp4   (Einzelbilder neben der Vorlage)
"""
import argparse
import json
import math
import os
import subprocess
import sys

import cv2
import numpy as np

W, H = 1672, 1080
FPS = 60
SS = 1.25                                    # Szene größer rechnen; die Kamera verkleinert danach (bleibt scharf)
WS, HS = int(round(W * SS / 2)) * 2, int(round(H * SS / 2)) * 2
LOOP = 311 / 60.0
DUR = 613 / 60.0
BEAT0, BEAT = 0.615, 0.638                   # gemessen aus dem Ton (94 BPM)
SLOTS = ['A', 'B', 'C', 'D', 'E', 'F', 'F2', 'G']

FACE_H = dict(A=0.17, B=0.22, C=0.21, D=0.25, E=0.21, F=0.23, F2=0.25, G=0.25)    # Gesichtshöhe / Bildhöhe
FACE_Y = dict(A=0.36, B=0.40, C=0.30, D=0.34, E=0.30, F=0.30, F2=0.33, G=0.32)
FACE_X = dict(A=0.50, B=0.50, C=0.46, D=0.50, E=0.47, F=0.50, F2=0.52, G=0.53)
MAG_MAX = 1.75                               # höchstens so stark vergrößern (Ausgabepixel je Quellpixel)
PAD_T = 0.30                                 # Quellbilder vor/nach jeder Szene (Übergänge)

LOOK = dict(black=0.02, white=0.95, gamma=0.85, clahe=0.55, hi_boost=0.10, sharp=1.25, sharp_face=0.25, rim=0.95)

rng_global = np.random.default_rng(7)


# ------------------------------------------------------------------------------------------------ Hilfen
def sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def env(t, t0, t1, t2, t3):
    """0 vor t0, steigt bis t1 auf 1, hält bis t2, fällt bis t3 auf 0"""
    if t < t0 or t >= t3:
        return 0.0
    if t < t1:
        return float(sstep(t0, t1, t))
    if t <= t2:
        return 1.0
    return float(1 - sstep(t2, t3, t))


def hit(t, t0, amp, tau=0.05):
    """harter Einsatz bei t0, danach abklingend (Blitz)"""
    d = t - t0
    if d < -0.5 / FPS or d > 8 * tau:
        return 0.0
    return amp * math.exp(-max(d, 0) / tau)


def ease_out(x):
    x = min(max(x, 0.0), 1.0)
    return 1 - (1 - x) ** 3


def beats():
    b = []
    t = BEAT0
    while t > BEAT:
        t -= BEAT
    while t < DUR + BEAT:
        b.append(t)
        t += BEAT
    return np.array(b)


BEATS = beats()
OFFBEATS = BEATS + BEAT / 2


# ------------------------------------------------------------------------------------------------ Szenen
class Shot:
    def __init__(self, i, clip, media, faces):
        self.i = i
        self.slot = SLOTS[i % 8]
        self.round = i // 8
        self.start = clip['start']
        self.dur = clip['dur']
        self.src_in = clip['src_in']
        self.speed = clip['time']['speed']
        self.path = media['path']
        self.fps = media['fps']
        self.nfr = media['nb_frames']
        self.sw, self.sh = media['width'], media['height']
        base = os.path.basename(self.path).replace('_120', '').split('.')[0]
        self.key = base
        self.face = faces[base]
        crop = self.face.get('crop') or [0, 0, self.sw, self.sh]
        self.crop = crop
        self.frames = None
        self.alpha = None
        self.f0 = None
        # Gesicht (Quellpixel) über die ganze Szene geglättet
        tt = np.array(self.face['t'])
        s0 = self.src_t(self.start - PAD_T)
        s1 = self.src_t(self.start + self.dur + PAD_T)
        ts = np.linspace(s0, s1, 40)
        cx = np.interp(ts, tt, self.face['cx']) * crop[2] + crop[0]
        cy = np.interp(ts, tt, self.face['cy']) * crop[3] + crop[1]
        fh = np.interp(ts, tt, self.face['h']) * crop[3]
        k = np.ones(9) / 9.0
        pad = lambda a: np.convolve(np.pad(a, 4, mode='edge'), k, mode='valid')
        self.ft, self.fx, self.fy = ts, pad(cx), pad(cy)
        sel = (ts >= self.src_t(self.start)) & (ts <= self.src_t(self.start + self.dur))
        self.fh = float(np.median(fh[sel])) if sel.any() else float(np.median(fh))
        self.mag = min(MAG_MAX, FACE_H[self.slot] * H / self.fh)

    def src_t(self, t):
        return self.src_in + (t - self.start) * self.speed

    def src_index(self, t):
        return int(np.clip(round(self.src_t(t) * self.fps), 0, self.nfr - 1))

    def face_src(self, t):
        s = self.src_t(t)
        return float(np.interp(s, self.ft, self.fx)), float(np.interp(s, self.ft, self.fy))

    def load(self, cache):
        if self.frames is not None:
            return
        a = self.src_index(self.start - PAD_T)
        b = self.src_index(self.start + self.dur + PAD_T)
        n = b - a + 1
        raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', '%.5f' % (a / self.fps - 0.25 / self.fps), '-i', self.path,
                              '-frames:v', str(n), '-f', 'rawvideo', '-pix_fmt', 'gray', '-'],
                             capture_output=True, check=True).stdout
        fr = np.frombuffer(raw, np.uint8).reshape(-1, self.sh, self.sw)
        self.frames, self.f0 = fr, a
        cf = os.path.join(cache, 'alpha_%s_%d_%d.npz' % (self.key, a, a + len(fr) - 1))
        if os.path.exists(cf):
            self.alpha = np.load(cf)['a']
        else:
            self.alpha = rvm_sequence(fr)
            np.savez_compressed(cf, a=self.alpha)
        # Rand der gültigen Quelle weich ausblenden (keine harte Schnittkante am Körper)
        x0, y0, cw, ch = self.crop
        m = np.ones((self.sh, self.sw), np.float32)
        yy = np.arange(self.sh, dtype=np.float32)[:, None]
        xx = np.arange(self.sw, dtype=np.float32)[None, :]
        fade = 40.0
        m *= np.clip((yy - y0) / fade, 0, 1) * np.clip((y0 + ch - 1 - yy) / fade, 0, 1)
        m *= np.clip((xx - x0) / fade, 0, 1) * np.clip((x0 + cw - 1 - xx) / fade, 0, 1)
        self.valid = m

    def unload(self):
        self.frames = self.alpha = None

    def get(self, t):
        k = int(np.clip(self.src_index(t) - self.f0, 0, len(self.frames) - 1))
        return self.frames[k], self.alpha[k]


_RVM = None


def rvm_sequence(frames):
    """Alpha je Bild (uint8), RVM über die Bildfolge mit Gedächtnis (ruhiger als Einzelbilder)"""
    global _RVM
    if _RVM is None:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'staredit'))
        from staredit import masks
        _RVM = masks._rvm_session()
    out = np.zeros(frames.shape, np.uint8)
    rec = [np.zeros((1, 1, 1, 1), np.float32)] * 4
    ratio = np.array([512.0 / max(frames.shape[1:])], np.float32)
    for i, g in enumerate(frames):
        src = np.repeat((g.astype(np.float32) / 255.0)[None, None], 3, axis=1)
        for _ in range(3 if i == 0 else 1):
            _, pha, *rec = _RVM.run(None, {'src': src, 'r1i': rec[0], 'r2i': rec[1], 'r3i': rec[2], 'r4i': rec[3],
                                           'downsample_ratio': ratio})
        out[i] = np.clip(pha[0, 0] * 255 + 0.5, 0, 255).astype(np.uint8)
    return out


def load_shots(proj_dir, faces_path):
    p = json.load(open(os.path.join(proj_dir, 'project.json')))
    faces = json.load(open(faces_path))
    tr = [t for t in p['tracks'] if t.get('name') == 'Person vorn'][0]
    clips = sorted(tr['clips'], key=lambda c: c['start'])
    return [Shot(i, c, p['media'][c['media']], faces) for i, c in enumerate(clips)]


# ------------------------------------------------------------------------------------------------ Kamera
# Schwenk je Szene am Shot-Ende (Ausgabepixel); startet bei 0, wächst mit dem Zoom (Rand bleibt im Bild)
DRIFT = dict(A=(75, 90), B=(-110, 130), C=(130, 110), D=(-130, -60), E=(110, 130), F=(-95, 120), F2=(110, -60), G=(-120, -60))


def handheld(t, seed):
    """Handkamera: weiche Zufallsbewegung aus mehreren Sinus (Ausgabepixel / Grad / Zoomfaktor)"""
    r = np.random.default_rng(seed)
    ph = r.random(12) * 6.283
    dx = 21 * math.sin(6.283 * 1.3 * t + ph[0]) + 12.5 * math.sin(6.283 * 2.5 * t + ph[1]) + 6.3 * math.sin(6.283 * 4.1 * t + ph[2])
    dy = 15 * math.sin(6.283 * 1.05 * t + ph[3]) + 9.8 * math.sin(6.283 * 2.1 * t + ph[4]) + 4.9 * math.sin(6.283 * 3.7 * t + ph[5])
    rot = 0.8 * math.sin(6.283 * 0.8 * t + ph[6]) + 0.48 * math.sin(6.283 * 1.7 * t + ph[7]) + 0.25 * math.sin(6.283 * 3.2 * t + ph[8])
    z = 0.024 * math.sin(6.283 * 0.7 * t + ph[9]) + 0.012 * math.sin(6.283 * 1.9 * t + ph[10])
    return dx, dy, rot, z


def camera(t, shot):
    """Grund-Kamera: Zoom, Drehung (Grad), Verschiebung (Ausgabepixel). Übergangs-Zoom kommt in Renderer.frame dazu."""
    u = (t - shot.start) / max(shot.dur, 1e-3)
    uu = min(max(u, 0.0), 1.15)
    z = 1.13 + 0.18 * uu ** 1.1                                   # stetiges Heranfahren, zum Schnitt schneller
    rot = (1 if shot.i % 2 else -1) * (-0.5 + 1.0 * uu)
    ex, ey = DRIFT[shot.slot]                                     # Schwenk je Szene (Vorlage: 5–10 px je Bild)
    drift_x, drift_y = ex * uu ** 1.25, ey * uu ** 1.25
    hx, hy, hr, hz = handheld(t, 7)
    dx = drift_x + hx
    dy = drift_y + hy
    drop = shot.slot == 'F'                                       # nach dem Drop schwingt die Kamera stärker und länger aus
    e = math.exp(-max(t - shot.start, 0.0) / (0.40 if drop else 0.28))   # nach dem Schnitt: Kamera schwingt aus (Vorlage)
    z += (0.10 if drop else 0.07) * e
    dx += (1 if shot.i % 2 else -1) * (110 if drop else 55) * e
    dy += (1 if shot.i % 3 else -1) * 18 * e
    rot += hr
    z += hz
    for b in BEATS:
        d = t - b
        if -2.5 / FPS <= d < 0.6:
            a = ease_out((d + 2.5 / FPS) / (2.5 / FPS)) if d < 0 else math.exp(-d / 0.16)
            z += 0.09 * a
            if d >= 0:
                k = math.exp(-d / 0.09)
                dx += 14 * k * math.sin(2 * math.pi * 13 * d + b)
                dy += 10 * k * math.sin(2 * math.pi * 11 * d + 2 * b)
                rot += 1.0 * k * math.sin(2 * math.pi * 9 * d + b)
    for b in OFFBEATS:
        d = t - b
        if -1.5 / FPS <= d < 0.4:
            a = ease_out((d + 1.5 / FPS) / (1.5 / FPS)) if d < 0 else math.exp(-d / 0.12)
            z += 0.04 * a
    return [z, rot, dx, dy, 1.0, W / 2, H / 2]                    # + Übergangs-Zoom zx um Punkt (px, py)


def cam_matrix(c):
    z, rot, dx, dy, zx, px, py = c
    a = math.radians(rot)
    s = z / SS
    ca, sa = math.cos(a) * s, math.sin(a) * s
    # Szene -> Ausgabe: Szenenmitte auf Bildmitte
    M = np.array([[ca, -sa, 0.0], [sa, ca, 0.0]], np.float32)
    M[:, 2] = np.array([W / 2 + dx, H / 2 + dy]) - M[:, :2] @ np.array([WS / 2, HS / 2])
    if abs(zx - 1) > 1e-4:                                        # Übergangs-Zoom um einen hellen Körperpunkt
        M = zx * M
        M[:, 2] += np.array([px * (1 - zx), py * (1 - zx)], np.float32)
    return M


def apply_camera(scene, c_prev, c_now, extra=None):
    """Kamera mit Bewegungsunschärfe (Unterbilder zwischen vorigem und aktuellem Bild)"""
    M1, M0 = cam_matrix(c_now), cam_matrix(c_prev)
    corners = np.array([[0, 0, 1], [WS, 0, 1], [0, HS, 1], [WS, HS, 1]], np.float32).T
    disp = np.abs(M1 @ corners - M0 @ corners).max()
    n = int(np.clip(math.ceil(disp / 3.0), 1, 9))
    if n == 1:
        return cv2.warpAffine(scene, M1, (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT)
    acc = np.zeros((H, W), np.float32)
    for k in range(n):
        f = 0.5 + 0.5 * k / (n - 1)                                  # Verschluss 180°: zweite Hälfte des Wegs
        c = [a + (b - a) * f for a, b in zip(c_prev, c_now)]
        acc += cv2.warpAffine(scene, cam_matrix(c), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return acc / n


# ------------------------------------------------------------------------------------------------ Hintergrund
HW, HH = WS // 2, HS // 2
_YY, _XX = np.mgrid[0:HH, 0:HW].astype(np.float32)


def make_smoke(seed, w, h):
    r = np.random.default_rng(seed)
    acc = np.zeros((h, w), np.float32)
    for sig, amp in [(90, 1.0), (40, 0.6), (16, 0.35), (6, 0.15)]:
        n = r.standard_normal((h, w)).astype(np.float32)
        n = cv2.GaussianBlur(n, (0, 0), sig)
        acc += amp * n / (n.std() + 1e-6)
    acc = (acc - acc.min()) / (acc.max() - acc.min())
    return np.clip((acc - 0.35) / 0.5, 0, 1) ** 1.4


SMOKE_A = make_smoke(11, HW * 2, HH * 2)
SMOKE_B = make_smoke(23, HW * 2, HH * 2)


def smoke_at(t, slot):
    ox = int((t * 38 + 200 * SLOTS.index(slot)) % HW)
    oy = int((t * 14 + 90 * SLOTS.index(slot)) % HH)
    a = SMOKE_A[oy:oy + HH, ox:ox + HW]
    ox2 = int((HW - t * 23 % HW) % HW)
    oy2 = int((t * 9) % HH)
    b = SMOKE_B[oy2:oy2 + HH, ox2:ox2 + HW]
    return 0.55 * a + 0.45 * b


def rays(P, phi, fan, n, reach, t, seed, width=(0.025, 0.075)):
    """harte Lichtstrahlen von P (Halbbild-Koordinaten) in Richtung phi (Grad), Fächer fan (Grad)"""
    r = np.random.default_rng(seed)
    th = np.arctan2(_YY - P[1], _XX - P[0])
    d = np.hypot(_XX - P[0], _YY - P[1])
    ang = math.radians(phi) + math.radians(fan) * (r.random(n) - 0.5)
    ph = r.random(n) * 6.28
    wid = r.uniform(width[0], width[1], n)
    amp = r.uniform(0.35, 1.0, n)
    f = np.zeros((HH, HW), np.float32)
    for k in range(n):
        a = ang[k] + 0.04 * math.sin(t * 1.7 + ph[k])
        dth = np.abs((th - a + np.pi) % (2 * np.pi) - np.pi)
        w = wid[k] * (0.85 + 0.3 * math.sin(t * 3.1 + ph[k]))
        f += amp[k] * (1 - sstep(w * 0.25, w, dth))
    fall = np.exp(-d / reach) * sstep(2, 30, d)
    return np.clip(f, 0, 1.4) * fall


def blob(P, r, p=2.0):
    d = np.hypot(_XX - P[0], _YY - P[1]) / max(r, 1e-3)
    return np.exp(-d ** p)


# ------------------------------------------------------------------------------------------------ Licht je Szene
def lights(shot, tl, t, face):
    """Licht der Szene: Strahlen/Dunst hinten, Orbs vorn, Richtung des Kantenlichts.
    face = (x, y, h) in Szenenpixeln. Rückgabe: back (Halbbild), orbs [(x, y, r_kern, stärke)], rim_dir (dx, dy), rim"""
    s = shot.slot
    fx, fy, fh = face[0] / 2, face[1] / 2, face[2] / 2          # Halbbild
    sm = 0.72 + 0.28 * smoke_at(t, s)                            # v11: kein Wolkenmuster mehr, nur leichtes Leben
    back = np.zeros((HH, HW), np.float32)
    orbs, back_orbs = [], []
    rim_dir, rim = (0.0, -1.0), 1.0
    bsrc = rpos = front = None
    seed = 100 + shot.i
    if s == 'A':
        back += 0.40 * rays((HW * 0.5, -HH * 0.05), 90, 70, 6, HH * 0.7, t, seed) * (0.25 + 0.75 * sm)
        back += 0.30 * blob((fx, fy + fh * 1.5), fh * 2.6) * (0.4 + 0.6 * sm)
        rim_dir, rim = (0.0, -1.0), 0.8
    elif s == 'B':
        P = (fx, fy - fh * 0.9)
        back += 1.15 * rays(P, -90, 200, 8, HH * 0.6, t, seed) * (0.3 + 0.7 * sm)
        back += 0.6 * blob(P, fh * 1.4) * (0.5 + 0.5 * sm)
        rim_dir, rim, rpos = (0.0, -1.0), 1.15, P
    elif s == 'C':
        grow = sstep(1.165, 1.24, tl) * (1 - 0.35 * sstep(1.3, 1.85, tl))
        ox, oy = fx + fh * 1.05, fy + fh * 1.55
        orbs.append((ox, oy, fh * 0.20, 1.25 * grow))
        back += 0.4 * grow * blob((ox, oy), fh * 1.4) * (0.25 + 0.75 * sm)
        back += 0.25 * rays((ox, oy), -150, 120, 6, HH * 0.5, t, seed) * grow * (0.25 + 0.75 * sm)
        rim_dir, rim, rpos = (1.0, -0.2), 1.0, (ox, oy)
    elif s == 'D':
        burst = env(tl, 2.30, 2.40, 2.45, 2.55)
        P = (fx - fh * 1.1, fy - fh * 0.6)
        back += (0.2 + 1.1 * burst) * rays(P, -110, 300, 10, HH * (0.45 + 0.3 * burst), t, seed) * (0.3 + 0.7 * sm)
        back += (0.15 + 0.5 * burst) * blob(P, fh * 1.4)
        if burst > 0:
            back_orbs.append((P[0], P[1], fh * 0.18, 1.1 * burst))
        rim_dir, rim, rpos = (-0.6, -0.8), 1.0, P
    elif s == 'E':
        P = (HW * 0.97, HH * 0.92)
        back += 0.9 * rays(P, -150, 60, 5, HH * 0.9, t, seed, (0.06, 0.13)) * (0.25 + 0.75 * sm)
        back += 0.55 * blob(P, HW * 0.14) * (0.3 + 0.7 * sm)
        rim_dir, rim, rpos = (1.0, 0.4), 1.1, P
    elif s == 'F':
        g = 0.55 * sstep(3.30, 3.48, tl) + 0.45 * sstep(3.48, 3.93, tl) ** 1.3
        if shot.round == 1:                                       # Runde 2: Blitz größer und früher (Vorlage)
            g = 0.6 * sstep(3.28, 3.45, tl) + 0.4 * sstep(3.45, 3.90, tl) ** 1.1
        ox, oy = fx + fh * 0.15, fy + fh * 2.3
        r = fh * (0.12 + 0.30 * g ** 1.5)
        orbs.append((ox, oy, r, 0.6 + 0.6 * g))
        back += (0.25 + 0.35 * g) * blob((ox, oy), fh * (1.3 + 1.4 * g)) * (0.3 + 0.7 * sm)
        bsrc = (ox, oy)
        rim_dir, rim, rpos = (0.1, 1.0), 0.9, (ox, oy)
    elif s == 'F2':
        d = 1 - sstep(3.95, 4.30, tl)
        P = (HW * 0.80, HH * 0.36)
        back += (0.35 + 0.9 * d) * blob(P, HW * (0.09 + 0.09 * d), 2.0) * (0.45 + 0.55 * sm)
        back += 0.35 * rays(P, 180, 90, 6, HH * 0.6, t, seed) * (0.3 + 0.7 * sm)
        back_orbs.append((P[0], P[1], fh * 0.16, 0.5 + 0.6 * d))
        bsrc = P
        rim_dir, rim, rpos = (1.0, -0.3), 1.1, P
    elif s == 'G':
        P = (HW * 0.08, HH * 0.05)
        back += 0.30 * blob(P, HW * 0.15, 2.0) * (0.3 + 0.7 * sm)
        if shot.round == 1:                                       # Schluss: Strahlen-Ausbruch aus dem Körper
            burst = env(tl, 4.70, 4.82, 4.90, 4.96)
            if burst > 0:
                Pb = (fx - fh * 1.0, fy + fh * 2.0)
                rb = rays(Pb, 120, 170, 11, HH * 0.9, t, seed + 3, (0.04, 0.11))
                back += 2.4 * burst * rb * (0.5 + 0.5 * sm)
                back += 0.6 * burst * blob(Pb, fh * 1.0)
                front = 1.2 * burst * rb
                bsrc = Pb
        shaft = env(tl, 5.05, 5.10, 5.17, 5.19)
        if shaft > 0:
            back += 1.3 * shaft * rays((HW * 0.95, -HH * 0.05), 150, 6, 2, HH * 1.6, t, seed + 7, (0.03, 0.05))
        rim_dir, rim, rpos = (-1.0, -0.4), 0.9, P
    return back, orbs, back_orbs, rim_dir, rim, bsrc, rpos, front


def orb_layer(orbs, rmax=1e9, core=True, rcore=1e9):
    """ausgebrannte Licht-Orbs (Kern weiß, harter Rand, großer Schein, kurzer Streifen) – keine Ringe.
    Rückgabe: Lichtschicht (Szenenpixel) zum Addieren"""
    if not orbs:
        return None
    glow = np.zeros((HH, HW), np.float32)
    for (x, y, r, a) in orbs:
        if a <= 0:
            continue
        r = r * 1.3                                               # v11: größer und heller
        a = a * 1.2
        d = np.hypot(_XX - x, _YY - y)
        rw = min(r * 3.5, rmax * 1.3)
        glow += a * (0.95 * np.exp(-(d / (r * 2.2)) ** 2) + 0.45 * np.exp(-(d / rw) ** 1.6))
        glow += a * 0.16 * np.exp(-((d - r * 2.6) / (r * 0.16)) ** 2)          # Lens-Ring (dezent)
        dy = np.abs(_YY - y)
        glow += a * 0.22 * np.exp(-(dy / max(1.5, r * 0.05)) ** 2) * np.exp(-np.abs(_XX - x) / (r * 7))
        cx, cy = HW * 0.5, HH * 0.5                               # Linsen-Geister auf der Linie durch die Bildmitte
        for kk, rr, aa in ((0.55, 0.45, 0.16), (1.35, 0.8, 0.10), (1.75, 0.35, 0.14)):
            gx, gy = x + (cx - x) * kk, y + (cy - y) * kk
            dg = np.hypot(_XX - gx, _YY - gy)
            glow += a * aa * (np.exp(-(dg / (r * rr)) ** 4) + 0.8 * np.exp(-((dg - r * rr) / (r * 0.08)) ** 2))
    glow = 1.2 * (1 - np.exp(-glow / 1.2))
    lay = cv2.resize(glow, (WS, HS), interpolation=cv2.INTER_LINEAR)
    if not core:
        return lay
    core = np.zeros((HS, WS), np.float32)
    for (x, y, r, a) in orbs:
        if a <= 0.05:
            continue
        rc = min(r * 1.3, rcore * 1.3) * 0.9 * min(1.0, a)
        cv2.circle(core, (int(x * 2 * 16), int(y * 2 * 16)), int(rc * 16), 1.0, -1, cv2.LINE_AA, 4)
    core = cv2.GaussianBlur(core, (0, 0), 2.0)
    return lay + core * 1.5


# ------------------------------------------------------------------------------------------------ Felix
_CLAHE = cv2.createCLAHE(clipLimit=2.6, tileGridSize=(10, 10))


def tone_lut():
    x = np.linspace(0, 1, 1024, dtype=np.float32)
    y = np.clip((x - LOOK['black']) / (LOOK['white'] - LOOK['black']), 0, 1.2)
    # S-Kurve: Schatten satt, Lichter hart
    s = np.where(y < 0.5, 0.5 * (2 * y) ** 1.35, 1 - 0.5 * np.clip(2 - 2 * y, 0, None) ** 1.25)
    return s.astype(np.float32)


LUT = tone_lut()


def face_mask(shape, cx, cy, fh, scale=1.0):
    """weiche Gesichtsmaske (Ellipse), klein gerechnet und hochskaliert"""
    h, w = shape
    q = 8
    m = np.zeros((h // q + 1, w // q + 1), np.float32)
    ax, ay = fh * 0.62 * scale / q, fh * 0.80 * scale / q
    cv2.ellipse(m, (int(cx / q * 16), int((cy - fh * 0.05) / q * 16)), (max(1, int(ax * 16)), max(1, int(ay * 16))), 0, 0, 360,
                1.0, -1, cv2.LINE_AA, 4)
    m = cv2.GaussianBlur(m, (0, 0), max(0.6, fh * 0.15 / q))
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)[:h, :w]


def scene_frame(shot, t, ghost=0.0):
    """Szene (ohne Kamera) in Szenenpixeln WSxHS: Hintergrund, Felix, Lichter. Rückgabe: Bild, Alpha, Gesicht"""
    g8, a8 = shot.get(t)
    a8 = cv2.erode(a8, np.ones((5, 5), np.uint8))
    fxs, fys = shot.face_src(t)
    s = shot.mag * SS
    tx = FACE_X[shot.slot] * WS
    ty = FACE_Y[shot.slot] * HS
    M = np.array([[s, 0, tx - s * fxs], [0, s, ty - s * fys]], np.float32)
    g = cv2.warpAffine(g8, M, (WS, HS), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT).astype(np.float32) / 255
    a = cv2.warpAffine(a8, M, (WS, HS), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT).astype(np.float32) / 255
    a *= cv2.warpAffine(shot.valid, M, (WS, HS), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    a = np.clip((a - 0.12) / 0.8, 0, 1)
    fh = shot.fh * s
    fm = face_mask((HS, WS), tx, ty, fh)
    tl = t - shot.round * LOOP
    back, orbs, back_orbs, rim_dir, rim_k, bsrc, info_rp, front = lights(shot, tl, t, (tx, ty, fh))

    # --- Felix: Tonwerte, Pulli-Falten, Lichter, Schärfe, Kantenlicht
    y = np.clip((g - LOOK['black']) / (LOOK['white'] - LOOK['black']), 0, 1) ** LOOK['gamma']
    c = _CLAHE.apply((y * 255).astype(np.uint8)).astype(np.float32) / 255
    wd = 1 - sstep(0.22, 0.55, y)
    y = y + (c - y) * LOOK['clahe'] * wd * (1 - fm)
    y = LUT[np.clip((y * 1023 + 0.5).astype(np.int32), 0, 1023)]
    y = y + sstep(0.5, 0.85, y) * LOOK['hi_boost'] * (1 - fm)
    y = np.where(y > 0.80, 0.80 + 0.14 * (1 - np.exp(-(y - 0.80) / 0.14)), y)   # Hände behalten Form
    det = g - cv2.GaussianBlur(g, (0, 0), 3.0)
    y = y + det * 1.6 * sstep(0.7, 0.95, y) * (1 - fm)          # Zeichnung in hellen Stellen (Hände)
    bl = cv2.GaussianBlur(y, (0, 0), 1.3)
    y = y + (y - bl) * (LOOK['sharp'] * (1 - fm) + LOOK['sharp_face'] * fm)
    # heller Umriss aus der Quelle (Freistellung) weg: im Randstreifen auf das dunkle Minimum ziehen
    eb = np.clip((a - cv2.erode(a, np.ones((11, 11), np.uint8))) * 1.6, 0, 1) * (1 - fm)
    y = y * (1 - eb) + np.minimum(y, cv2.erode(y, np.ones((9, 9), np.uint8))) * eb
    # Kantenlicht: innerer Randstreifen, stärker auf der Seite zur Lichtquelle
    small = cv2.resize(a, (HW, HH), interpolation=cv2.INTER_AREA)
    wide = cv2.GaussianBlur(small, (0, 0), 7)
    band = np.clip((small - cv2.GaussianBlur(small, (0, 0), 10)) * 1.8, 0, 1)
    gx = cv2.Sobel(wide, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(wide, cv2.CV_32F, 0, 1, ksize=3)
    nn = np.sqrt(gx * gx + gy * gy) + 1e-4
    L = np.array(rim_dir, np.float32)
    L /= np.linalg.norm(L) + 1e-6
    dirk = np.clip((-gx * L[0] - gy * L[1]) / nn, 0, 1) ** 1.3
    rim = band * dirk
    if info_rp is not None:                                       # nur nahe der Lichtquelle (kein Umriss)
        dl = np.hypot(_XX - info_rp[0], _YY - info_rp[1])
        rim = rim * np.clip(1.3 * np.exp(-(dl / (0.75 * HW)) ** 1.5), 0, 1)
    band2 = np.clip((small - cv2.GaussianBlur(small, (0, 0), 22)) * 1.6, 0, 1)
    rim = rim + 0.30 * band2 * dirk * (1 - sstep(0.35, 0.7, cv2.resize(y, (HW, HH))))
    rim = cv2.resize(rim, (WS, HS), interpolation=cv2.INTER_LINEAR)
    y = y + rim * LOOK['rim'] * rim_k * (1 - 0.75 * fm)

    back = 1.1 * (1 - np.exp(-back / 1.1))
    bg = cv2.resize(back, (WS, HS), interpolation=cv2.INTER_LINEAR)
    if ghost > 0:                                            # Intro: riesiges helles Doppelbild hinter Felix
        Mg = M.copy()
        k = 1.9
        Mg[:, :2] *= k
        Mg[:, 2] = np.array([WS * 0.5, HS * 0.42]) - Mg[:, :2] @ np.array([fxs, fys + shot.fh * 1.6])
        gg = cv2.warpAffine(g8, Mg, (WS, HS), flags=cv2.INTER_LINEAR).astype(np.float32) / 255
        ga = cv2.warpAffine(a8, Mg, (WS, HS), flags=cv2.INTER_LINEAR).astype(np.float32) / 255
        rad = blob((HW * 0.5, HH * 0.45), HW * 0.42, 1.6)
        gimg = cv2.GaussianBlur(np.clip(gg * 2.0 + 0.2, 0, 1.2) * ga, (0, 0), 10) * cv2.resize(rad, (WS, HS)) * 1.0
        bg = 1 - (1 - bg) * (1 - ghost * gimg)
    bo = orb_layer(back_orbs, rmax=fh / 2 * 2.0, core=False)
    if bo is not None:
        bg = bg + bo
    img = bg * (1 - a) + np.clip(y, 0, 1.3) * a
    fo = orb_layer(orbs, rmax=fh / 2 * 1.6, rcore=fh / 2 * 0.13)
    if fo is not None:                                       # Orbs vorn, aber nie über dem Gesicht
        img = img + fo * (1 - 0.8 * face_mask((HS, WS), tx, ty, fh, 1.2) * a)
    img = img + 0.05 * cv2.resize(back, (WS, HS)) * a          # Dunst vor Felix (sehr schwach)
    if front is not None:                                    # Strahlen brechen durch den Körper (nicht übers Gesicht)
        img = img + cv2.resize(front, (WS, HS)) * a * (1 - face_mask((HS, WS), tx, ty, fh, 1.3))
    info = dict(bsrc=None if bsrc is None else (bsrc[0] * 2, bsrc[1] * 2))
    return img, a, (tx, ty, fh), info


# ------------------------------------------------------------------------------------------------ Glitzer
class Glitter:
    """Glitzer: entsteht über ~8 Bilder an der ganzen Körperkontur (build 0 -> 1), wächst nach innen und füllt den
    Körper (funkelnde Punkte, flüssig helle Stellen, Klumpen); Partikel spritzen mit der Körperbewegung nach außen"""

    def __init__(self, seed):
        self.r = np.random.default_rng(seed)
        n = 110000
        self.px = self.r.random(n).astype(np.float32)
        self.py = self.r.random(n).astype(np.float32)
        self.ph = self.r.random(n).astype(np.float32) * 6.28
        self.u = self.r.random(n).astype(np.float32)
        self.sz = self.r.choice([1, 1, 1, 2, 2, 3], n)
        self.parts = np.zeros((0, 6), np.float32)              # x, y, vx, vy, leben, hell

    def draw(self, img, a, fm, k, t, build=1.0, side=(1.0, 0.0), vel=(0.0, 0.0), fly=0.0):
        if k <= 0.01:
            self.parts = self.parts[:0]
            return img
        h, w = a.shape
        q = 4
        a4 = cv2.resize(a, (w // q, h // q), interpolation=cv2.INTER_AREA)
        ins4 = cv2.distanceTransform((a4 > 0.5).astype(np.uint8), cv2.DIST_L2, 3) * q
        ins = cv2.resize(ins4, (w, h))
        inside = cv2.resize((a4 > 0.3).astype(np.float32), (w, h))
        bu = float(np.clip(build, 0, 1))
        depth = 5 + 0.15 * w * bu ** 1.2                        # erst dünn an der Kontur, dann tiefer in den Körper
        dens = np.exp(-(ins / depth) ** 1.6) * inside * (0.35 + 0.65 * sstep(0.0, 3 + 0.3 * depth, ins))   # Maximum etwas innen
        ox = int(t * 30) % (SMOKE_A.shape[1] - w // 2)
        patch = cv2.resize(SMOKE_A[:h // 2, ox:ox + w // 2], (w, h))
        dens = dens * np.clip((patch - 0.28 + 0.10 * bu) * 2.6, 0, 1.0)        # Ströme, dazwischen dunkel
        a8 = cv2.GaussianBlur(a4, (0, 0), 6)
        gx = cv2.resize(cv2.Sobel(a8, cv2.CV_32F, 1, 0, ksize=3), (w, h))
        gy = cv2.resize(cv2.Sobel(a8, cv2.CV_32F, 0, 1, ksize=3), (w, h))
        nn = np.sqrt(gx * gx + gy * gy) + 1e-4
        sidew = np.clip((-gx * side[0] - gy * side[1]) / nn, 0, 1)
        dens = np.clip(dens * (0.55 + 0.45 * sidew) * (1 - fm), 0, 1)
        X = (self.px * (w - 1)).astype(np.int32)
        Y = (self.py * (h - 1)).astype(np.int32)
        p = dens[Y, X]
        tw = 0.5 + 0.5 * np.sin(t * 14 + self.ph)
        on = self.u < p * k * 0.45
        lay = np.zeros((h, w), np.float32)
        bri = (0.5 + 0.8 * tw[on] ** 2) * 1.6
        for sz in (1, 2, 3):
            sel = self.sz[on] == sz
            if sel.any():
                tmp = np.zeros((h, w), np.float32)
                np.add.at(tmp, (Y[on][sel], X[on][sel]), bri[sel])
                if sz > 1:
                    tmp = cv2.dilate(tmp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (sz * 2 - 1, sz * 2 - 1)))
                lay += tmp
        lay = cv2.GaussianBlur(lay, (0, 0), 1.6) * 3.5                  # Punkte weich (nicht nadelscharf)
        # flüssig helle Stellen (dichter Glitzer verschmilzt)
        liq = sstep(0.22, 0.70, cv2.GaussianBlur(dens, (0, 0), 6)) * k * bu
        lay += liq * 1.0
        # Klumpen
        ci = np.arange(0, len(X), 80)
        cp = dens[Y[ci], X[ci]]
        for qq, pv in zip(ci, cp):
            if pv > 0.3 and self.u[qq] < k * 0.85:
                rr = 2 + int(9 * self.u[(qq * 7) % len(self.u)])
                cv2.circle(lay, (int(X[qq]), int(Y[qq])), rr, float(0.8 + 0.5 * tw[qq]), -1, cv2.LINE_AA)
        # Partikel: an der Kontur geboren, fliegen mit der Körperbewegung und nach außen weg
        edge = (ins > 2) & (ins < 6 + 30 * bu) & (dens > 0.05)
        ys, xs = np.nonzero(edge)
        if len(xs):
            m = int((120 + 220 * bu) * k)
            j = self.r.integers(0, len(xs), m)
            ex, ey = xs[j], ys[j]
            nx, ny = -gx[ey, ex] / nn[ey, ex], -gy[ey, ex] / nn[ey, ex]
            sp = self.r.uniform(0.5, 4, m)
            vx = vel[0] * self.r.uniform(0.6, 1.4, m) + nx * sp + self.r.normal(0, 1.5, m)
            vy = vel[1] * self.r.uniform(0.6, 1.4, m) + ny * sp - self.r.uniform(0.5, 3, m) - fly * self.r.uniform(20, 45, m)
            new = np.stack([ex, ey, vx, vy, self.r.uniform(6, 22, m), self.r.uniform(0.7, 1.6, m)], 1).astype(np.float32)
            self.parts = np.concatenate([self.parts, new])
        P = self.parts
        if fly > 0:
            P[:, 3] -= fly * 4.0
        P[:, 0] += P[:, 2]
        P[:, 1] += P[:, 3]
        P[:, 2] *= 0.96
        P[:, 3] = P[:, 3] * 0.96 + 0.15
        P[:, 4] -= 1
        P = P[(P[:, 4] > 0) & (P[:, 0] >= 0) & (P[:, 0] < w - 1) & (P[:, 1] >= 0) & (P[:, 1] < h - 1)]
        self.parts = P
        pl = np.zeros((h, w), np.float32)
        np.add.at(pl, (P[:, 1].astype(int), P[:, 0].astype(int)), P[:, 5] * np.clip(P[:, 4] / 8, 0, 1))
        lay += cv2.GaussianBlur(pl, (0, 0), 1.0) * 3.0
        lay = lay * (1 - fm)
        glow = cv2.GaussianBlur(lay, (0, 0), 4) * 1.4 + cv2.GaussianBlur(lay, (0, 0), 16) * 1.2
        return img + lay + glow


# ------------------------------------------------------------------------------------------------ Glitch
def block_flow(prev, cur, bs):
    sp = cv2.resize(prev, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    sc = cv2.resize(cur, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    fl = cv2.calcOpticalFlowFarneback((np.clip(sp, 0, 1) * 255).astype(np.uint8), (np.clip(sc, 0, 1) * 255).astype(np.uint8),
                                      None, 0.5, 3, 15, 3, 5, 1.2, 0)
    nb = (W // bs, H // bs)
    fb = cv2.resize(fl, nb, interpolation=cv2.INTER_AREA) * 4
    return fb


def datamosh(mosh_prev, prev_clean, cur, m, fm, rng, bias=0.0, bs=32, body=None):
    """Datamosh: alte Bildpunkte werden mit den neuen Bewegungsvektoren blockweise weitergeschoben"""
    fb = block_flow(prev_clean, cur, bs)
    fb[..., 0] = fb[..., 0] * (1.2 + 1.4 * m) + bias * 40 * m
    fb[..., 1] = fb[..., 1] * (1.0 + 0.8 * m)
    nbx, nby = fb.shape[1], fb.shape[0]
    fx = cv2.resize(fb[..., 0], (nbx * bs, nby * bs), interpolation=cv2.INTER_NEAREST)
    fy = cv2.resize(fb[..., 1], (nbx * bs, nby * bs), interpolation=cv2.INTER_NEAREST)
    fx = cv2.copyMakeBorder(fx, 0, H - fx.shape[0], 0, W - fx.shape[1], cv2.BORDER_REPLICATE)
    fy = cv2.copyMakeBorder(fy, 0, H - fy.shape[0], 0, W - fy.shape[1], cv2.BORDER_REPLICATE)
    gy, gx = np.mgrid[0:H, 0:W].astype(np.float32)
    moved = cv2.remap(mosh_prev, gx - fx, gy - fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    sel = np.zeros((nby, nbx), np.float32)
    for j in range(nby):                                       # je Blockzeile ein Lauf über mehrere Blöcke
        if rng.random() < 0.25 + 0.5 * m:
            ln = int(rng.integers(2, 9))
            x0 = int(rng.integers(0, max(1, nbx - ln)))
            sel[j, x0:x0 + ln] = 1
    # Blöcke mit Bewegung bevorzugt verschmieren
    mag = np.hypot(fb[..., 0], fb[..., 1])
    sel *= (mag > 0.8 + 1.5 * (1 - m))
    lum = cv2.resize(cur, (nbx, nby), interpolation=cv2.INTER_AREA)
    lum_prev = cv2.resize(mosh_prev, (nbx, nby), interpolation=cv2.INTER_AREA)
    sel *= (np.maximum(lum, lum_prev) > 0.22)                  # nur helle Körperteile verschmieren (kein Rauschen)
    if body is not None:
        sel *= (cv2.resize(body, (nbx, nby), interpolation=cv2.INTER_AREA) > 0.3)
    selu = cv2.resize(sel, (nbx * bs, nby * bs), interpolation=cv2.INTER_NEAREST)
    selu = cv2.copyMakeBorder(selu, 0, H - selu.shape[0], 0, W - selu.shape[1], cv2.BORDER_REPLICATE)
    selu *= (1 - fm)
    out = cur * (1 - selu) + moved * selu
    return out


def smear_blocks(img, g, fm, rng):
    """verschmierte Blöcke: eine Spalte/Zeile über den ganzen Block gezogen"""
    n = int(2 + 7 * g)
    for _ in range(n):
        bw, bh = int(rng.integers(30, 220)), int(rng.integers(12, 90))
        x0, y0 = int(rng.integers(0, W - bw)), int(rng.integers(0, H - bh))
        if fm[y0:y0 + bh, x0:x0 + bw].max() > 0.2:
            continue
        blk = img[y0:y0 + bh, x0:x0 + bw]
        if rng.random() < 0.6:
            col = blk[:, int(rng.integers(0, bw)):][:, :1]
            img[y0:y0 + bh, x0:x0 + bw] = np.repeat(col, bw, axis=1)
        else:
            row = blk[int(rng.integers(0, bh)):][:1]
            img[y0:y0 + bh, x0:x0 + bw] = np.repeat(row, bh, axis=0)
    return img


def pixel_strips(img, g, fm, rng, region=None):
    """verschobene waagerechte Pixelstreifen (Gesicht geschützt)"""
    n = int(3 + 9 * g)
    src = img.copy()
    for _ in range(n):
        h = int(rng.integers(3, 46))
        if region is None:
            y0 = int(rng.integers(0, H - h))
        else:
            y0 = int(rng.integers(int(region[1] * H), max(int(region[1] * H) + 1, int(region[3] * H) - h)))
        dx = int(rng.normal(0, 40 + 140 * g))
        band = np.roll(src[y0:y0 + h], dx, axis=1)
        if rng.random() < 0.35:                         # gestreckter Streifen
            row = band[h // 2:h // 2 + 1]
            x0 = int(rng.integers(0, W // 2))
            x1 = int(min(W, x0 + rng.integers(W // 6, W)))
            band = band.copy()
            band[:, x0:x1] = np.repeat(row[:, x0:x1], h, axis=0)
        f = fm[y0:y0 + h]
        img[y0:y0 + h] = band * (1 - f) + img[y0:y0 + h] * f
    return img


def tears(img, g, fm, rng):
    """weiße Scanline-Risse"""
    n = int(1 + 3 * g)
    for _ in range(n):
        y = int(rng.integers(0, H - 3))
        th = int(rng.choice([1, 1, 2, 3]))
        x0 = int(rng.integers(0, W * 3 // 4))
        x1 = int(min(W, x0 + rng.integers(W // 8, W)))
        v = float(rng.uniform(0.75, 1.1))
        ramp = np.ones(x1 - x0, np.float32)
        e = min(40, (x1 - x0) // 3)
        if e > 1:
            ramp[:e] = np.linspace(0, 1, e)
            ramp[-e:] = np.linspace(1, 0, e)
        f = 1 - fm[y:y + th, x0:x1]
        img[y:y + th, x0:x1] = np.maximum(img[y:y + th, x0:x1], v * ramp[None] * f)
        # Zeilen darunter versetzt (Riss)
        h2 = int(rng.integers(2, 14))
        dx = int(rng.normal(0, 30))
        seg = img[y + th:y + th + h2]
        ff = fm[y + th:y + th + h2]
        img[y + th:y + th + h2] = np.roll(seg, dx, axis=1) * (1 - ff) + seg * ff
    return img


class BlockMosh:
    """Digitaler Datamosh wie die Vorlage (v11): eckige Blöcke (40–160 x 10–60 Vorlagen-px) entstehen am Körper,
    Körperteile 20–120 px in Bewegungsrichtung versetzt, treppenartig gestapelt; ein Teil als grauer Verlauf.
    Blöcke bleiben 2–5 Bilder stehen, während sich der Körper weiterbewegt. Kurze weiße Risse nur an hellen Stellen.
    Außerhalb der Übergänge: nichts."""
    K = W / 1180.0                                               # Vorlagen-Pixel -> Ausgabepixel

    def __init__(self):
        self.blocks = []

    def step(self, out, clean, body, fm, g, rng, dirx, region=None):
        if g < 0.03:
            self.blocks = []
            return out
        K, q = self.K, 4
        hs, ws = H // q, W // q
        bs = cv2.resize(body, (ws, hs), interpolation=cv2.INTER_AREA)
        cs = cv2.resize(np.clip(clean, 0, 1), (ws, hs), interpolation=cv2.INTER_AREA)
        fs = cv2.resize(fm, (ws, hs), interpolation=cv2.INTER_AREA)
        edge = np.clip(bs - cv2.erode(bs, np.ones((9, 9), np.uint8)), 0, 1)
        wgt = (0.35 * bs + edge) * sstep(0.20, 0.60, cs) * (fs < 0.05)
        if region is not None:
            yy, xx = np.mgrid[0:hs, 0:ws]
            wgt = wgt * ((xx >= region[0] * ws) & (xx < region[2] * ws) & (yy >= region[1] * hs) & (yy < region[3] * hs))
        tot = float(wgt.sum())
        if tot > 1e-3:
            pr = (wgt / tot).ravel()
            for idx in rng.choice(pr.size, int(rng.poisson(0.6 + 3.2 * g)) + 1, p=pr):
                y0, x0 = divmod(int(idx), ws)
                x0, y0 = x0 * q, y0 * q
                d = dirx if dirx != 0 else (1 if rng.random() < 0.5 else -1)
                nst = int(rng.integers(1, 6))
                bw = int(rng.uniform(40, 160) * K)
                sh = d * rng.uniform(20, 120) * K * (0.5 + 0.5 * g)
                stp = d * rng.uniform(3, 22) * K
                kind = rng.choice(['copy', 'copy', 'copy', 'copy', 'grad', 'smear'])
                up = rng.random() < 0.5
                life = int(rng.integers(2, 6))
                y = y0
                for i in range(nst):
                    bh = int(rng.uniform(10, 60) * K)
                    x = int(x0 - bw / 2 + i * stp + sh)
                    yb = y - bh if up else y
                    y = yb if up else y + bh
                    if x < 0 or yb < 0 or x + bw > W or yb + bh > H:
                        continue
                    xs = int(np.clip(x - sh * (1 + 0.15 * i), 0, W - bw))
                    src = clean[yb:yb + bh, xs:xs + bw]
                    if kind == 'grad':                            # grauer Verlauf (Block ohne Zeichnung)
                        c0 = float(src[:, :4].mean())
                        c1 = float(src[:, -4:].mean())
                        r0, r1 = float(src[:3].mean()), float(src[-3:].mean())
                        gx = np.linspace(c0, c1, bw, dtype=np.float32)[None]
                        gy = np.linspace(r0 - 0.5 * (r0 + r1), r1 - 0.5 * (r0 + r1), bh, dtype=np.float32)[:, None]
                        patch = np.clip(gx + 0.6 * gy, 0, 1.2) * float(rng.uniform(0.85, 1.25))
                    elif kind == 'smear':                         # eine Spalte über den Block gezogen
                        col = src[:, int(rng.integers(0, bw)):][:, :1]
                        patch = np.repeat(col, bw, axis=1)
                    else:
                        patch = src.copy()
                    self.blocks.append(dict(x=x, y=yb, p=patch.astype(np.float32), life=life))
        keep = []
        for b in self.blocks:
            x, y = b['x'], b['y']
            bh, bw = b['p'].shape
            a = 1 - np.clip(fm[y:y + bh, x:x + bw] * 3, 0, 1)
            if b['life'] == 1:
                a = a * 0.6
            out[y:y + bh, x:x + bw] = b['p'] * a + out[y:y + bh, x:x + bw] * (1 - a)
            b['life'] -= 1
            if b['life'] > 0:
                keep.append(b)
        self.blocks = keep[-60:]
        # kurze weiße Risse an hellen Kanten
        hot = (edge > 0.2) * (cs > 0.6) * (fs < 0.05)
        ys, xs = np.nonzero(hot)
        if len(ys):
            for k in rng.choice(len(ys), min(len(ys), int(rng.poisson(1.0 + 4.0 * g))), replace=False):
                y, x = int(ys[k] * q), int(xs[k] * q)
                L = int(rng.uniform(20, 120) * K)
                th = int(rng.choice([1, 2, 2, 3]))
                d = dirx if dirx != 0 else 1
                x0, x1 = (x, min(W, x + L)) if d > 0 else (max(0, x - L), x)
                if x1 - x0 < 4 or y + th > H:
                    continue
                ramp = np.linspace(1.0, 0.25, x1 - x0, dtype=np.float32) if d > 0 else np.linspace(0.25, 1.0, x1 - x0, dtype=np.float32)
                v = float(rng.uniform(0.9, 1.15))
                ff = 1 - np.clip(fm[y:y + th, x0:x1] * 3, 0, 1)
                out[y:y + th, x0:x1] = np.maximum(out[y:y + th, x0:x1], v * ramp[None] * ff)
        return out


def hstretch(img, k, rng):
    """Drop: Bild waagerecht auseinanderziehen (Streifen unterschiedlich stark) + Wischunschärfe"""
    out = np.empty_like(img)
    y = 0
    while y < H:
        h = int(rng.integers(6, 48))
        f = 1 + (k - 1) * float(rng.uniform(0.4, 1.6))
        cx = W * float(rng.uniform(0.35, 0.65))
        M = np.array([[f, 0, cx - f * cx], [0, 1, 0]], np.float32)
        band = img[y:y + h]
        out[y:y + h] = cv2.warpAffine(band, M, (W, band.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        y += h
    sig = 3 + 9 * (k - 1)
    return cv2.GaussianBlur(out, (0, 0), sigmaX=sig, sigmaY=0.6)


def vstrips(img, g, rng, src=None):
    """senkrechte Streifen: eine Zeile senkrecht durchgezogen (Übergang 0,6 s)"""
    src = img if src is None else src
    out = img.copy()
    x = 0
    while x < W:
        w = int(rng.integers(4, 30))
        if rng.random() < g:
            yy = int(rng.integers(0, H))
            y0 = int(rng.integers(0, H // 2))
            y1 = int(rng.integers(y0 + H // 6, H + 1))
            col = src[yy:yy + 1, x:x + w] * float(rng.uniform(0.7, 1.4))
            out[y0:y1, x:x + w] = np.repeat(col, y1 - y0, axis=0)
        x += w
    return out


def zoom_blur(img, s, center=None, n=9):
    if s <= 0.003:
        return img
    cx, cy = center if center else (W / 2, H / 2)
    acc = np.zeros_like(img)
    for k in range(n):
        z = 1 + s * k / (n - 1)
        M = np.array([[z, 0, cx - z * cx], [0, z, cy - z * cy]], np.float32)
        acc += cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return acc / n


def dir_blur(img, length, angle, n=11):
    if length < 1:
        return img
    a = math.radians(angle)
    acc = np.zeros_like(img)
    for k in range(n):
        d = length * (k / (n - 1) - 0.5)
        M = np.array([[1, 0, d * math.cos(a)], [0, 1, d * math.sin(a)]], np.float32)
        acc += cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return acc / n


# ------------------------------------------------------------------------------------------------ Ablauf je Bild
# Z-Übergänge (Zeit in der Runde): der neue Shot kommt um einen hellen Körperpunkt stark vergrößert und waagerecht
# verwischt herein und wird über `dur` scharf (Zoom mit leichtem Überschwingen). Vorher zoomt der alte Shot `pre`
# Sekunden lang hinein (zp), verwischt (sp) und wird dunkel (dp). xin = neuer Shot schon vorher doppelt belichtet.
ZTRANS = [
    dict(cut=1.9000, pre=0.06, zp=0.06, sp=8, dp=0.00, z0=1.12, s0=10, dur=0.13, dx0=-0.02),
    dict(cut=2.5333, pre=0.12, zp=0.26, sp=24, dp=0.00, z0=1.45, s0=30, dur=0.16, dx0=0.07, xin=0.65),
    dict(cut=3.0667, pre=0.10, zp=1.30, sp=70, dp=0.92, z0=2.60, s0=75, dur=0.22, dx0=0.10),            # Drop
    dict(cut=4.4000, pre=0.10, zp=0.12, sp=10, dp=0.20, z0=1.15, s0=10, dur=0.15, dx0=-0.03),       # Glitzer: Vorlage scharf
    dict(cut=5.1833, pre=0.10, zp=0.12, sp=22, dp=0.00, z0=1.25, s0=22, dur=0.16, dx0=0.03),
]


def zshape(u):
    """1 -> 0 mit leichtem Überschwingen unter 0 (Zoom federt nach)"""
    return (1 - u) ** 2.4 - 0.05 * math.sin(math.pi * min(max(u, 0), 1))


def ztrans(t, shot):
    """Übergangs-Zustand des Shots bei t: Zoom zx, waagerechte Unschärfe sig (Ausgabepixel), Versatz dx, Dunkel, xin"""
    tl = t - shot.round * LOOP
    st = shot.start - shot.round * LOOP
    en = st + shot.dur
    r = dict(zx=1.0, sig=0.0, dx=0.0, dark=0.0, xin=0.0, active=False)
    if shot.slot == 'A' and shot.round == 1:                  # Wiederholung: Anfang = Schnitt 5,18 s der Runde 1
        tl, st, en = tl + LOOP, st + LOOP, en + LOOP
    for tr in ZTRANS:
        c = tr['cut']
        if abs(st - c) < 0.02 and -1.5 / FPS <= tl - c < tr['dur']:          # neuer Shot: groß + verwischt -> scharf
            u = (tl - c) / tr['dur']
            r['zx'] = 1 + (tr['z0'] - 1) * zshape(u)
            r['sig'] = tr['s0'] * max(0.0, 1 - u) ** 1.8
            r['dx'] = tr['dx0'] * W * max(0.0, 1 - u) ** 2
            if tr['dp'] > 0.5:                                     # Drop: Bild springt Bild für Bild waagerecht (Vorlage)
                kf = int(round((tl - c) * FPS))
                r['dx'] += (1 if kf % 2 else -1) * 0.05 * W * max(0.0, 1 - u) ** 0.7
            r['active'] = True
        if abs(en - c) < 0.02 and c - tr['pre'] <= tl < c + 1.5 / FPS:      # alter Shot: zoomt verwischt hinein
            v = min(1.0, (tl - (c - tr['pre'])) / tr['pre'])
            r['zx'] = 1 + tr['zp'] * v ** 1.5
            r['sig'] = tr['sp'] * v ** 1.2
            r['dark'] = tr['dp'] * float(sstep(0.1, 0.55, v))
            r['xin'] = tr.get('xin', 0.0) * float(sstep(0.0, 1.0, v))
            r['active'] = True
    return r


# Übergänge der Vorlage (Start s, Länge in Bildern, Stärke Block-Datamosh, Glitch-Fenster in Bildern ab Start, Bereich)
TRW = [(0.53, 11, 0.0, None, None), (1.20, 5, 0.0, None, None), (2.42, 9, 1.0, (1, 9), None),
       (3.01, 19, 1.0, (4, 13), None), (3.87, 5, 0.45, (0, 6), (0.0, 0.5, 0.6, 1.0)), (4.33, 14, 0.30, (0, 8), None),
       (5.16, 6, 0.6, (0, 6), None), (5.71, 7, 0.0, None, None), (6.38, 5, 0.0, None, None), (7.60, 9, 1.0, (1, 9), None),
       (8.19, 19, 1.0, (4, 13), None), (8.92, 13, 0.45, (0, 6), (0.0, 0.5, 0.6, 1.0)), (9.51, 14, 0.0, None, None),
       (9.91, 15, 0.0, None, None)]
# zusätzliche waagerechte Unschärfe (sigma Ausgabepixel) je Übergang
TBLUR = {0.53: 3.5, 1.20: 1.5, 3.87: 2.5, 5.16: 2, 5.71: 3.5, 6.38: 1.5, 8.92: 2.5, 9.91: 2}
# überbelichtete, waagerecht verwischte Körperteile in diesen Übergängen (Vorlage: fast weiß vor tiefem Schwarz)
HOT = {0.53: 0.6, 2.42: 1.0, 3.01: 1.0, 5.16: 0.8, 5.71: 0.6, 7.60: 1.0, 8.19: 1.0}


def trans_glitch(t):
    """Block-Datamosh-Stärke, Bereich und Übergangs-Stärke (0..1) bei t (absolut)"""
    g, region, q, qa, bl = 0.0, None, 0.0, 0.0, 0.0
    for (s, L, gs, win, reg) in TRW:
        e = s + L / FPS
        w = env(t, s - 0.5 / FPS, s + 1.5 / FPS, e - 2.5 / FPS, e)
        q = max(q, HOT.get(s, 0.0) * w)
        qa = max(qa, w)
        bl = max(bl, TBLUR.get(s, 0.0) * w)
        if gs > 0 and win is not None:
            a, b = s + win[0] / FPS, s + win[1] / FPS
            v = gs * env(t, a - 0.5 / FPS, a + 1.0 / FPS, b - 1.5 / FPS, b)
            if v > g:
                g, region = v, reg
    return g, region, q, qa, bl


def fx_at(t, shot):
    """Effektstärken für Bild t (Vorlagen-Übergänge über die Zeit in der Runde, Glitch auf den Schlägen)"""
    tl = t - shot.round * LOOP
    r2 = shot.round == 1
    f = dict(mosh=0.0, bias=0.0, strips=0.0, strip_region=None, tears=0.0, smear=0.0, vstrips=0.0, trq=0.0, tra=0.0, tblur=0.0,
             zoomblur=0.0, dirblur=(0.0, 0.0), dark=0.0, slide=0.0, mirror=0.0, dexp=0.0, ghost=0.0,
             glitter=0.0, build=1.0, fly=0.0, bloom=0.0, bloom_r=0.3)
    # Intro / A: Doppelbild
    if shot.slot == 'A':
        f['ghost'] = 0.85 * (1 - sstep(0.40, 0.55, tl)) if not r2 else 0.85 * (1 - sstep(0.42, 0.57, tl))
    # 0,53 / 0,66 s: senkrechte Streifen, Schwarz, B fällt von oben herein
    f['vstrips'] = env(tl, 0.50, 0.535, 0.60, 0.66)
    f['dark'] = max(f['dark'], 0.93 * env(tl, 0.535, 0.565, 0.615, 0.645))
    if shot.slot == 'B' and tl < 0.82:
        u = (tl - 0.615) / 0.11
        f['slide'] = 1 - ease_out(u) if u > 0 else 1.0
        f['mirror'] = 0.75 * env(tl, 0.60, 0.62, 0.66, 0.72)
    # 1,2 s: Doppelbelichtung (alter Shot scheint durch), leichte Zoom-Unschärfe – kein Blitz
    f['zoomblur'] = max(f['zoomblur'], 0.10 * env(tl, 1.12, 1.167, 1.18, 1.26))
    if shot.slot == 'C':
        f['dexp'] = 0.60 * env(tl, 1.14, 1.167, 1.20, 1.31)
    # v11: Block-Datamosh nur in den 14 Übergängen der Vorlage (TRW), kein Glitch in ruhigen Shots
    f['mosh'], f['strip_region'], f['trq'], f['tra'], f['tblur'] = trans_glitch(t)
    if 3.0 <= tl < 3.32:
        f['bias'] = 1.0
    # 3,87–3,95 s: Bloom wächst von der Lichtquelle über Felix, Schnitt darin, schrumpft wieder
    f['zoomblur'] = max(f['zoomblur'], 0.08 * env(tl, 3.89, 3.93, 3.94, 4.01))
    if not r2:
        f['bloom'] = 0.32 * env(tl, 3.78, 3.925, 3.95, 4.16)
        f['bloom_r'] = 0.22 + 0.30 * env(tl, 3.78, 3.925, 3.95, 4.16)
    else:                                                   # Runde 2: größer und früher (8,92 s)
        f['bloom'] = 0.62 * env(tl, 3.74, 3.87, 3.92, 4.10)
        f['bloom_r'] = 0.25 + 0.42 * env(tl, 3.70, 3.84, 3.925, 4.18)
    if shot.slot == 'F2':
        f['dexp'] = 0.45 * env(tl, 3.92, 3.933, 3.96, 4.12)
    # 4,31 s: Glitzer entsteht über 8 Bilder an der Kontur, füllt den Körper (Schnitt 4,4 s liegt darin)
    f['build'] = float(sstep(4.31, 4.45, tl))
    if not r2:
        f['glitter'] = env(tl, 4.30, 4.42, 4.82, 5.02)
    else:
        f['glitter'] = env(tl, 4.30, 4.42, 4.80, 4.93)
        f['fly'] = env(tl, 4.62, 4.70, 4.84, 4.92)           # 9,87 s: Glitzer fliegt nach oben weg
    # 5,1 s (Runde 1): Wisch in die Wiederholung (Blöcke kommen aus TRW)
    if not r2:
        e = env(tl, 4.98, 5.10, 5.17, 5.20)
        if e > 0:
            f['dirblur'] = (60 * e, -20.0)
    # Schluss (Runde 2, 9,91 s): Strahlen aus dem Körper, Wisch wird stärker, Schluss-Blitz (kein Glitch)
    if r2 and shot.slot == 'G':
        e = float(sstep(4.78, 4.98, tl))
        if e > 0:
            f['dirblur'] = (150 * e, -25.0)
        eb = env(tl, 4.74, 4.82, 4.92, 4.99)                  # Licht-Ausbruch überstrahlt den Körper
        if eb > 0:
            f['bloom'], f['bloom_r'] = 0.40 * eb, 0.30 + 0.25 * eb
    return f


def tint(y):
    """kühles Schwarz-Weiß wie die Vorlage (Schatten/Mitten leicht blaugrün)"""
    y = np.clip(y, 0, 1)
    r = y * (1 - 0.11 * (1 - y))
    b = y * (1 + 0.03 * (1 - y))
    return np.dstack([r, y, np.clip(b, 0, 1)])


def ref_curve(path, cache):
    """mittlere Helligkeit der Vorlage je Bild (160x100 Graustufen, ohne rechte 20 % mit der TikTok-Leiste)"""
    cf = os.path.join(cache, 'refcurve.npy')
    if os.path.exists(cf):
        return np.load(cf)
    pr = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v', '-show_entries', 'stream=width,height', '-of', 'csv=p=0',
                         path], capture_output=True, text=True).stdout.strip().split(',')
    w, h = int(pr[0]), int(pr[1])
    cw = int(w * 0.8) // 2 * 2
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-vf', 'fps=60,crop=%d:%d:0:0,scale=160:100:flags=area,format=gray' % (cw, h),
                          '-f', 'rawvideo', '-'], capture_output=True).stdout
    m = np.frombuffer(raw, np.uint8).reshape(-1, 100, 160).astype(np.float32).mean(axis=(1, 2)) / 255
    np.save(cf, m)
    return m


QLEV = np.linspace(0, 1, 257)
FLASH_OK = [(8.85, 9.25), (9.90, 10.30)]                         # nur hier darf das Bild im Mittel über 70 gehen


def ref_quant(path, cache):
    """Tonwert-Verteilung der Vorlage je Bild (257 Quantile, 320x200 grau, ohne rechte 20 %)"""
    cf = os.path.join(cache, 'refquant.npy')
    if os.path.exists(cf):
        return np.load(cf)
    pr = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v', '-show_entries', 'stream=width,height', '-of', 'csv=p=0',
                         path], capture_output=True, text=True).stdout.strip().split(',')
    w, h = int(pr[0]), int(pr[1])
    cw = int(w * 0.8) // 2 * 2
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-vf', 'fps=60,crop=%d:%d:0:0,scale=320:200:flags=area,format=gray' % (cw, h),
                          '-f', 'rawvideo', '-'], capture_output=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, 200 * 320).astype(np.float32) / 255
    Q = np.quantile(fr, QLEV, axis=1).T.astype(np.float32)
    np.save(cf, Q)
    return Q


def ref_diff(path, cache):
    """Bildänderung der Vorlage je Bild (160x100 grau, ohne rechte 20 %, mittlere absolute Differenz 0..255)"""
    cf = os.path.join(cache, 'refdiff.npy')
    if os.path.exists(cf):
        return np.load(cf)
    pr = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v', '-show_entries', 'stream=width,height', '-of', 'csv=p=0',
                         path], capture_output=True, text=True).stdout.strip().split(',')
    w, h = int(pr[0]), int(pr[1])
    cw = int(w * 0.8) // 2 * 2
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-vf', 'fps=60,crop=%d:%d:0:0,scale=160:100:flags=area,format=gray' % (cw, h),
                          '-f', 'rawvideo', '-'], capture_output=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, 100, 160).astype(np.float32)
    d = np.concatenate([[0.0], np.abs(np.diff(fr, axis=0)).mean(axis=(1, 2))]).astype(np.float32)
    np.save(cf, d)
    return d


def match_hist(out, fm, qref, qprev=None, strength=0.85):
    """Tonwerte wie die Vorlage: Rang im eigenen Bild -> Wert der Vorlage (außerhalb des Gesichts).
    Damit stimmen Schwarzanteil, Mittelgrau und Spitzlichter je Bild mit der Vorlage überein."""
    o = np.clip(out, 0, 1.6)
    sm = cv2.resize(o, (320, 200), interpolation=cv2.INTER_AREA)
    qo = np.quantile(sm, QLEV).astype(np.float32)
    if qprev is not None:
        qo = 0.35 * qprev + 0.65 * qo
    qs = qo + QLEV.astype(np.float32) * 1e-4                     # streng steigend
    xs = np.linspace(0, 1.6, 1024, dtype=np.float32)
    rank = np.interp(xs, qs, QLEV)
    lut = np.interp(rank, QLEV, qref).astype(np.float32)
    lut = np.convolve(np.pad(lut, 6, mode='edge'), np.ones(13) / 13, mode='valid').astype(np.float32)
    mapped = lut[np.clip((o * (1023 / 1.6) + 0.5).astype(np.int32), 0, 1023)]
    k = strength * (1 - fm)
    return o + (mapped - o) * k, qo


def match_brightness(out, fm, target, w=0.95, cap=0.36):
    """Helligkeit an die Vorlage angleichen: Gamma außerhalb des Gesichts (Schwarz bleibt schwarz, Weiß weiß)"""
    o = np.clip(out, 0, 1)
    sm = cv2.resize(o, (160, 100), interpolation=cv2.INTER_AREA)
    fs = cv2.resize(fm, (160, 100), interpolation=cv2.INTER_AREA)
    m = float(sm.mean())
    if m < 1e-3:
        return o
    want = m ** (1 - w) * max(target, 1e-3) ** w
    want = min(want, cap)
    b0 = 0.045                                                   # Schwarz (< 12) bleibt, wo es ist
    lift = lambda x, g: np.where(x > b0, b0 + (1 - b0) * (np.clip(x - b0, 0, None) / (1 - b0)) ** g, x)
    lo, hi = 0.45, 3.0
    g = 1.0
    for _ in range(14):
        g = 0.5 * (lo + hi)
        mm = float((lift(sm, g) * (1 - fs) + sm * fs).mean())
        if mm > want:
            lo = g
        else:
            hi = g
    if abs(g - 1) < 0.01:
        return o
    return lift(o, g) * (1 - fm) + o * fm


class Renderer:
    def __init__(self, shots, cache, curve=None, qref=None, refd=None):
        self.shots, self.cache = shots, cache
        self.glitter = Glitter(5)
        self.prev_clean = None
        self.mosh = None
        self.bmosh = BlockMosh()
        self.cam_prev = None
        self.last_out = None
        self.last_pre = None
        self.fade = None
        self.last_shot = -1
        self.last_shot_q = -1
        self.refd = refd
        self.prev_final = None
        self.grain_r = np.random.default_rng(3)
        self.hot = {}
        self.cent = None
        self.vel = (0.0, 0.0)
        self.curve = None
        self.qref = None
        self.qprev = None
        if curve is not None:                                   # Zielhelligkeit: Vorlage, 9 Bilder Median
            from scipy.ndimage import median_filter
            self.curve = median_filter(curve, size=9, mode='nearest')
        if qref is not None:                                    # Tonwertverteilung: Vorlage, 5 Bilder Median
            from scipy.ndimage import median_filter
            Q = median_filter(qref, size=(5, 1), mode='nearest')
            c = 80 / 255.0                                       # Mittelgrau (40–120) etwas zu den Enden schieben
            Q = np.clip(Q + 0.38 * (Q - c) * np.exp(-((Q - c) / 0.13) ** 2), 0, 1)
            for i in range(len(Q)):                             # kein Blitz außerhalb der zwei Schluss-Flashes
                tt = i / FPS
                if 9.975 <= tt < 10.09:
                    Q[i] = np.clip(Q[i] * 1.08, 0, 1)
                if not any(a <= tt < b for a, b in FLASH_OK):
                    m = float(Q[i].mean())
                    if m > 0.25:
                        Q[i] *= 0.25 / m
            self.qref = Q

    def shot_at(self, t):
        k = 0
        for i, s in enumerate(self.shots):
            if s.start <= t + 1e-6:
                k = i
        return k

    def ensure(self, idxs):
        for i, s in enumerate(self.shots):
            if i in idxs:
                s.load(self.cache)
            elif s.frames is not None:
                s.unload()

    def hot_point(self, shot, scene, a, face):
        """hellster Körperbereich außerhalb des Gesichts (Szenenpixel) – Mittelpunkt des Übergangs-Zooms"""
        if shot.i in self.hot:
            return self.hot[shot.i]
        q = 8
        sm = cv2.resize(np.clip(scene, 0, 1.5) * a, (WS // q, HS // q), interpolation=cv2.INTER_AREA)
        fq = face_mask((HS // q, WS // q), face[0] / q, face[1] / q, face[2] / q, 1.6)
        b = cv2.GaussianBlur(sm * (1 - fq), (0, 0), 5)
        yy, xx = np.unravel_index(int(np.argmax(b)), b.shape)
        P = (xx * q + q / 2, yy * q + q / 2)
        self.hot[shot.i] = P
        return P

    def cam_full(self, t, shot, P):
        """Kamera inkl. Übergangs-Zoom um den hellen Punkt P (Szenenpixel)"""
        f = fx_at(t, shot)
        cam = camera(t, shot)
        if f['slide'] > 0:
            cam[3] -= 0.38 * H * f['slide']
        tr = ztrans(t, shot)
        if tr['active']:
            Mb = cam_matrix(cam)
            po = Mb @ np.array([P[0], P[1], 1.0])
            cam[2] += tr['dx']
            cam[4], cam[5], cam[6] = tr['zx'], float(po[0]), float(po[1])
        return cam, tr

    def other_shot(self, shot, t, zmul, sig):
        """anderer Shot zum Doppelbelichten (vergrößert, verwischt)"""
        sc, a2, face2, _ = scene_frame(shot, t)
        P = self.hot_point(shot, sc, a2, face2)
        cam = camera(t, shot)
        po = cam_matrix(cam) @ np.array([P[0], P[1], 1.0])
        cam[4], cam[5], cam[6] = zmul, float(po[0]), float(po[1])
        o = cv2.warpAffine(sc, cam_matrix(cam), (W, H), flags=cv2.INTER_LINEAR)
        if sig > 0.5:
            o = cv2.GaussianBlur(o, (0, 0), sigmaX=sig, sigmaY=max(0.6, 0.05 * sig))
        return o

    def frame(self, n):
        t = n / FPS
        k = self.shot_at(t)
        shot = self.shots[k]
        need = {k}
        f = fx_at(t, shot)
        tr0 = ztrans(t, shot)
        if f['dexp'] > 0 and k > 0:
            need.add(k - 1)
        if tr0['xin'] > 0.01 and k + 1 < len(self.shots):
            need.add(k + 1)
        self.ensure(need)
        rng = np.random.default_rng(1000 + n)
        scene, a, face, info = scene_frame(shot, t, ghost=f['ghost'])
        fm_s = face_mask((HS, WS), face[0], face[1], face[2], 1.15)
        # Körperbewegung (für die Glitzer-Partikel)
        q = 8
        aq = cv2.resize(a, (WS // q, HS // q), interpolation=cv2.INTER_AREA)
        msum = aq.sum()
        cent = None
        if msum > 5:
            yy, xx = np.mgrid[0:aq.shape[0], 0:aq.shape[1]]
            cent = (float((aq * xx).sum() / msum * q), float((aq * yy).sum() / msum * q))
        if cent is not None and self.cent is not None and self.last_shot == k:
            v = (cent[0] - self.cent[0], cent[1] - self.cent[1])
            self.vel = (0.6 * self.vel[0] + 0.4 * v[0], 0.6 * self.vel[1] + 0.4 * v[1])
        elif self.last_shot != k:
            self.vel = (0.0, 0.0)
        self.cent = cent
        if f['glitter'] > 0:
            scene = self.glitter.draw(scene, a, fm_s, f['glitter'], t, f['build'], (1.0, 0.0), self.vel, f['fly'])
        elif self.glitter.parts.shape[0]:
            self.glitter.parts = self.glitter.parts[:0]
        P = self.hot_point(shot, scene, a, face)
        cam, tr = self.cam_full(t, shot, P)
        if self.cam_prev is not None and self.last_shot == k:
            cp = self.cam_prev
        else:                                                   # erstes Bild des Shots: Bewegung aus dem Vorbild davor
            cp, _ = self.cam_full(t - 1.0 / FPS, shot, P)
        if self.last_shot != k and self.last_out is not None:
            stl = shot.start - shot.round * LOOP
            self.fade = None if abs(stl - 3.0667) < 0.02 else dict(img=self.last_pre, n=0,
                                                                   nf=9 if min(abs(stl - 1.1667), abs(stl - 1.9)) < 0.02 else 5)
        self.last_shot = k
        out = apply_camera(scene, cp, cam)
        self.cam_prev = cam
        if tr['sig'] > 0.5:                                     # waagerechte Wischunschärfe des Übergangs
            out = cv2.GaussianBlur(out, (0, 0), sigmaX=tr['sig'], sigmaY=max(0.6, 0.05 * tr['sig']))
        Mc = cam_matrix(cam)
        fxo, fyo = Mc @ np.array([face[0], face[1], 1.0])
        fm = face_mask((H, W), fxo, fyo, face[2] * cam[0] * cam[4] / SS, 1.2)
        if tr['xin'] > 0.01 and k + 1 < len(self.shots):        # neuer Shot scheint schon vergrößert + verwischt durch
            nx = self.shots[k + 1]
            trn = [z for z in ZTRANS if abs(z['cut'] - (nx.start - nx.round * LOOP)) < 0.02]
            z0, s0 = (trn[0]['z0'], trn[0]['s0']) if trn else (1.5, 30)
            o2 = self.other_shot(nx, t, z0 * 1.15, s0 * 1.3)
            scr = 1 - (1 - np.clip(out, 0, 1)) * (1 - tr['xin'] * np.clip(o2, 0, 1))
            out = scr * (1 - fm) + out * fm
        if f['slide'] > 0.02:                                     # senkrechte Wischunschärfe beim Hereinfallen
            vel = 0.38 * H * 3 * (1 - f['slide']) ** 0.67 * (1 / 0.11) / FPS * 0.5
            out = dir_blur(out, min(140, vel + 40 * f['slide']), 90.0)
        if f['mirror'] > 0:
            mir = np.maximum(out, out[:, ::-1])
            out = out * (1 - f['mirror']) + mir * f['mirror']
        if f['dexp'] > 0 and k > 0:
            ps = self.shots[k - 1]
            o2 = self.other_shot(ps, t, 1.12, 0.0)
            scr = 1 - (1 - np.clip(out, 0, 1)) * (1 - f['dexp'] * np.clip(o2, 0, 1))
            out = scr * (1 - fm) + out * fm
        if f['trq'] > 0.02:                                       # Übergang: Körper überbelichtet + waagerecht verwischt
            hq = f['trq']
            gain = 1 + 2.2 * hq
            ex = 1.15 * (1 - np.exp(-np.clip(out, 0, None) * gain / 1.15))
            ex = cv2.GaussianBlur(ex, (0, 0), sigmaX=6 + 34 * hq, sigmaY=0.8)
            out = out + (np.maximum(ex, out) - out) * (1 - fm)
        clean = out.copy()
        # Glitch
        if f['mosh'] > 0.02 or self.bmosh.blocks:
            body = cv2.warpAffine(a, Mc, (W, H), flags=cv2.INTER_LINEAR)
            dirx = 0
            if self.prev_clean is not None:                       # Bewegungsrichtung des Körpers (waagerecht)
                fb = block_flow(self.prev_clean, clean, 32)
                bq = cv2.resize(body, (fb.shape[1], fb.shape[0]), interpolation=cv2.INTER_AREA)
                if bq.sum() > 1:
                    mx = float((fb[..., 0] * bq).sum() / bq.sum())
                    dirx = 1 if mx > 0.6 else (-1 if mx < -0.6 else 0)
            if dirx == 0 and abs(tr['dx']) > 1:
                dirx = 1 if tr['dx'] < 0 else -1
            out = self.bmosh.step(out, clean, body, fm, f['mosh'], rng, dirx, f['strip_region'])
        if f['vstrips'] > 0:
            out = cv2.GaussianBlur(vstrips(out, f['vstrips'], rng), (0, 0), sigmaX=3.0, sigmaY=0.6)
        if f['smear'] > 0.15:
            out = smear_blocks(out, f['smear'], fm, rng)
        if f['strips'] > 0.15:
            out = pixel_strips(out, f['strips'], fm, rng, f['strip_region'])
        if f['tears'] > 0.15:
            out = tears(out, f['tears'], fm, rng)
        if f['mosh'] > 0.02 or f['vstrips'] > 0:                  # Glitch-Kanten leicht weich (Vorlage: Kompression)
            out = clean + cv2.GaussianBlur(out - clean, (0, 0), 1.0)
        if f['tblur'] > 0.5:                                      # Übergangsbilder weicher (waagerecht)
            out = cv2.GaussianBlur(out, (0, 0), sigmaX=f['tblur'], sigmaY=0.6)
        if f['zoomblur'] > 0:
            out = zoom_blur(out, f['zoomblur'], (fxo, fyo))
        if f['dirblur'][0] > 1:
            out = dir_blur(out, *f['dirblur'], n=15)
        self.mosh = out.copy()
        self.prev_clean = clean
        dark = min(0.72, max(f['dark'], tr['dark']))
        if dark > 0:                                             # nie ganz schwarz: Restbild + heller verwischter Streifen am Rand
            out = out * (1 - dark)
            if dark > 0.3:
                q4 = cv2.resize(np.clip(clean, 0, 1.2), (W // 4, H // 4), interpolation=cv2.INTER_AREA)
                st = cv2.GaussianBlur(q4, (0, 0), sigmaX=22, sigmaY=1.5)
                xx = np.arange(W // 4, dtype=np.float32)[None] / (W // 4)
                side = 1 if (n // 9) % 2 else 0
                band = sstep(0.78, 0.97, xx) if side else sstep(0.78, 0.97, 1 - xx)
                st = cv2.resize(st * band * 2.2, (W, H), interpolation=cv2.INTER_LINEAR)
                out = out + st * (1 - fm) * float(sstep(0.3, 0.7, dark))
        # Glühen der Lichter
        hi = np.clip(out - 0.80, 0, None)
        small = cv2.resize(hi, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        bloom = cv2.GaussianBlur(small, (0, 0), 5) * 0.7 + cv2.GaussianBlur(small, (0, 0), 20) * 0.45
        out = out + cv2.resize(bloom, (W, H), interpolation=cv2.INTER_LINEAR)
        # Bloom-Übergang: wächst von der Lichtquelle über Felix (nie ganz weiß)
        if f['bloom'] > 0.01:
            src = info['bsrc'] or (face[0], face[1] + face[2] * 2.0)
            bx, by = Mc @ np.array([src[0], src[1], 1.0])
            R = f['bloom_r'] * H
            ys, xs = np.ogrid[0:H // 4, 0:W // 4]
            d = np.hypot(xs * 4 - bx, ys * 4 - by) / R
            lay = f['bloom'] * (np.exp(-d ** 1.4) * 0.85 + 0.25 * np.exp(-d * 0.6))
            lay = cv2.resize(lay.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) * (1 - 0.5 * fm)
            out = 1 - (1 - np.clip(out, 0, 1)) * (1 - lay)
        out = np.clip((out - 0.04) / 0.96, 0, None)                # Schwarz tiefer
        if self.fade is not None:                                # Schnitt (vor dem Tonwert-Abgleich, sonst Grauschleier): altes Bild läuft vergrößert + verwischt aus
            fd = self.fade
            fd['n'] += 1
            NF = fd.get('nf', 5)
            if fd['n'] > NF:
                self.fade = None
            else:
                z = 1 + 0.035 * fd['n']
                Mz = np.float32([[z, 0, W / 2 * (1 - z)], [0, z, H / 2 * (1 - z)]])
                old = cv2.warpAffine(fd['img'], Mz, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                old = cv2.GaussianBlur(old, (0, 0), sigmaX=4 + 5 * fd['n'], sigmaY=1 + fd['n'])
                wn = sstep(0.0, 1.0, fd['n'] / (NF + 1))
                out = out * wn + old * (1 - wn)
        self.last_pre = out
        if self.qref is not None:
            if self.last_shot_q != k:
                self.qprev = None
            self.last_shot_q = k
            qn = self.qref[min(n, len(self.qref) - 1)]
            fm_t = face_mask((H, W), fxo, fyo, face[2] * cam[0] * cam[4] / SS, 0.9)
            out, self.qprev = match_hist(out, fm_t, qn, self.qprev, strength=1.0)
            out = match_brightness(out, fm_t, float(qn.mean()), w=1.0, cap=1.0)   # Gesicht bleibt: Rest trägt das Mittel
        elif self.curve is not None:
            tgt = float(self.curve[min(n, len(self.curve) - 1)])
            out = match_brightness(out, fm, tgt)
        # Schärfe wie v9 (der stärkere Kamerazoom macht weicher): leicht nachschärfen, Gesicht kaum
        out = out + (1.0 - out) * 0.65 * (1 - 0.3 * f['tra']) * sstep(0.84, 0.97, out) * (1 - fm)   # Spitzlichter ausbrennen
        sk = (0.75 - 0.45 * fm) * (1 - 0.6 * f['tra'])              # v11: schärfer, Übergänge nicht
        out = out + (out - cv2.GaussianBlur(out, (0, 0), 1.3)) * sk
        if dark > 0.3:
            q4 = cv2.resize(np.clip(clean, 0, 1.2), (W // 4, H // 4), interpolation=cv2.INTER_AREA)
            prof = np.sort(q4, axis=1)[:, -max(4, W // 40):].mean(axis=1)           # hellste Stellen je Zeile
            prof = cv2.GaussianBlur(prof[:, None], (0, 0), 3)[:, 0]
            prof = prof / (prof.max() + 1e-4)
            xx = np.arange(W // 4, dtype=np.float32)[None] / (W // 4)
            band = sstep(0.80, 0.985, xx) if (n // 9) % 2 else sstep(0.80, 0.985, 1 - xx)
            streak = cv2.resize((prof[:, None] * band).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
            m = float(cv2.resize(np.clip(out, 0, 1), (160, 100), interpolation=cv2.INTER_AREA).mean())
            sm_ = float(cv2.resize(streak, (160, 100), interpolation=cv2.INTER_AREA).mean())
            want = 5.5 / 255
            if m < want and sm_ > 1e-4:
                out = out + streak * (1 - fm) * min(1.2 / max(float(streak.max()), 1e-3), (want - m) / sm_)
        if self.refd is not None and self.prev_final is not None:
            rd = float(self.refd[min(n, len(self.refd) - 1)])
            if rd <= 12.0:                                         # Vorlage ruhig: unser Sprung höchstens Vorlage + 2 (weich nachziehen)
                cur_s = cv2.resize(np.clip(out, 0, 1), (160, 100), interpolation=cv2.INTER_AREA)
                prv_s = cv2.resize(np.clip(self.prev_final, 0, 1), (160, 100), interpolation=cv2.INTER_AREA)
                dd = float(np.abs(cur_s - prv_s).mean()) * 255
                lim = max(11.5, rd + 2.0)
                if dd > lim:
                    al = lim / dd
                    out = self.prev_final + (out - self.prev_final) * al
        self.prev_final = out
        self.last_out = out
        self.last_body = (Mc, a)
        out = out + self.grain_r.normal(0, 0.010, (H, W)).astype(np.float32) * (0.3 + 0.7 * np.clip(out, 0, 1))
        return (tint(out) * 255 + 0.5).astype(np.uint8)


# ------------------------------------------------------------------------------------------------ Hauptprogramm
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('project')
    ap.add_argument('faces')
    ap.add_argument('out')
    ap.add_argument('--cache', required=True)
    ap.add_argument('--audio')
    ap.add_argument('--t0', type=float, default=0.0)
    ap.add_argument('--t1', type=float, default=DUR)
    ap.add_argument('--stills')
    ap.add_argument('--ref')
    ap.add_argument('--bitrate', default='24M')
    ap.add_argument('--prep', action='store_true')
    ap.add_argument('--ref-curve', help='Vorlage: Helligkeit je Bild als Ziel')
    a = ap.parse_args()
    os.makedirs(a.cache, exist_ok=True)
    shots = load_shots(a.project, a.faces)
    curve = ref_curve(a.ref_curve, a.cache) if a.ref_curve else None
    qref = ref_quant(a.ref_curve, a.cache) if a.ref_curve else None
    refd = ref_diff(a.ref_curve, a.cache) if a.ref_curve else None
    R = Renderer(shots, a.cache, curve, qref, refd)
    if a.prep:
        for s in shots:
            s.load(a.cache)
            print('Alpha', s.i, s.key, flush=True)
            s.unload()
        return
    if a.stills:
        ts = [float(x) for x in a.stills.split(',')]
        rows = []
        for tt in ts:
            n = int(round(tt * FPS))
            for m in range(max(0, n - 6), n):                      # Vorlauf (Datamosh, Kamera)
                R.frame(m)
            img = R.frame(n)[..., ::-1]
            if a.ref:
                raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', '%.4f' % (n / FPS), '-i', a.ref, '-frames:v', '1',
                                      '-vf', 'scale=%d:%d' % (W, H), '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'],
                                     capture_output=True).stdout
                ref = np.frombuffer(raw, np.uint8).reshape(H, W, 3)
                img = np.hstack([ref, img])
            img = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_AREA)
            cv2.putText(img, '%.3f' % tt, (8, 24), 0, 0.8, (0, 255, 255), 2)
            rows.append(img)
        cv2.imwrite(a.out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
        return
    n0, n1 = int(round(a.t0 * FPS)), min(int(round(a.t1 * FPS)), int(round(DUR * FPS)))
    cmd = ['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (W, H), '-r', str(FPS),
           '-i', '-']
    if a.audio:
        cmd += ['-ss', '%.4f' % (n0 / FPS), '-t', '%.4f' % ((n1 - n0) / FPS), '-i', a.audio, '-map', '0:v', '-map', '1:a',
                '-c:a', 'aac', '-b:a', '256k']
    cmd += ['-c:v', 'libx264', '-preset', 'slow', '-b:v', a.bitrate, '-maxrate', '40M', '-bufsize', '60M',
            '-pix_fmt', 'yuv420p', '-profile:v', 'high', '-movflags', '+faststart', a.out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for m in range(max(0, n0 - 6), n0):
        R.frame(m)
    import time
    t_start = time.time()
    for n in range(n0, n1):
        p.stdin.write(R.frame(n).tobytes())
        if (n - n0) % 30 == 0:
            print('Bild %d/%d  %.1f s' % (n, n1, time.time() - t_start), flush=True)
    p.stdin.close()
    p.wait()
    print('FERTIG', a.out)


if __name__ == '__main__':
    main()
