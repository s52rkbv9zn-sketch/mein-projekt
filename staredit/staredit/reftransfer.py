"""Vorlage Bild für Bild auf das fertige Bild übertragen: Kamerabewegung mit echter Bewegungsunschärfe, schwarze/weiße
Teilflächen, restliche Unschärfe je Richtung, Tonkurve und Farbe. Wird vom Compositor nach allen Ebenen angewendet,
wenn das Projekt 'transfer' gesetzt hat."""
import json
import os

import numpy as np
import cv2

from .analysis.transfer import GRID, frame_tone, sharp_xy
from .analysis import glitch as glitch_mod

MAX_PREZOOM = 1.4          # Projektregel: Zoom höchstens ~1,4x (mehr macht niedrig aufgelöste Clips blockig)


def _sim(dx, dy, z, rot, h):
    """Ähnlichkeitsabbildung um die Bildmitte in normierten Koordinaten (Breite 1, Höhe h)"""
    c = np.array([0.5, h / 2])
    a = np.radians(rot)
    R = z * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    M = np.eye(3)
    M[:2, :2] = R
    M[:2, 2] = c + np.array([dx, dy]) - R @ c
    return M


def _cover(M, h):
    """kleinster Zusatz-Zoom k >= 1 (um die Mitte, vor M), mit dem das Bild nach M die ganze Fläche deckt"""
    corners = np.array([[0, 0, 1], [1, 0, 1], [0, h, 1], [1, h, 1]], np.float64).T

    def ok(k):
        q = np.linalg.inv(M @ _sim(0, 0, k, 0, h)) @ corners
        x, y = q[0] / q[2], q[1] / q[2]
        return x.min() >= -1e-4 and x.max() <= 1 + 1e-4 and y.min() >= -1e-4 and y.max() <= h + 1e-4
    if ok(1.0):
        return 1.0
    lo, hi = 1.0, 3.0
    for _ in range(24):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if ok(mid) else (mid, hi)
    return hi


def smooth_path(d):
    """Kamerabahn einer Szene aus Einzelbild-Bewegungen (dx, dy, Zoom, Drehung[, Restfehler]).
    Nur isolierte, unsicher gemessene Ausreißer werden entfernt; kleines Zittern wird stark geglättet, schnelle
    gleichmäßige Bewegungen (Zoom-Stoß, Wischer, auch 1-2 Bilder lang, auch direkt vor dem Schnitt) bleiben erhalten.
    Gibt je Bild (x, y, Zoom, Drehung) relativ zum Szenenanfang zurück."""
    from scipy.ndimage import gaussian_filter1d
    d = np.array(d, np.float64)
    if d.ndim != 2 or len(d) == 0:
        return []
    m = len(d)
    res = d[:, 4].copy() if d.shape[1] > 4 else np.zeros(m)
    d = d[:, :4].copy()
    d[0] = [0.0, 0.0, 1.0, 0.0]
    v = np.stack([d[:, 0], d[:, 1], np.log(np.clip(d[:, 2], 0.5, 2.0)), d[:, 3] / 50.0], 1)
    mag = np.abs(v).sum(axis=1)
    moving = mag > 0
    if moving.sum() >= 3:
        lim = 2.5 * float(np.median(res[moving])) + 0.002
        for i in range(1, m):
            nb = [mag[j] for j in (i - 1, i + 1) if 0 <= j < m]
            if res[i] > lim and mag[i] > 0.02 and all(x < 0.3 * mag[i] for x in nb):
                v[i] = 0.0                                     # einzelner Messfehler
    p = np.cumsum(v, axis=0)
    if m >= 4:
        k = 6                                                  # Enden linear fortsetzen: letzte Bewegung nicht abschwächen
        pre = p[0] - (p[1] - p[0]) * np.arange(k, 0, -1)[:, None]
        post = p[-1] + (p[-1] - p[-2]) * np.arange(1, k + 1)[:, None]
        pp = np.vstack([pre, p, post])
        calm = gaussian_filter1d(pp, 2.0, axis=0)[k:-k]
        light = gaussian_filter1d(pp, 0.5, axis=0)[k:-k]
        speed = np.abs(np.gradient(light, axis=0)).sum(axis=1)
        w = np.clip((speed - 0.0015) / 0.0035, 0.0, 1.0)[:, None]   # nur feinstes Zittern stark glätten
        p = calm * (1 - w) + light * w
        # Bezug sind die ruhigen Bilder der Szene, nicht ihr erstes Bild: nach einem Übergang am Szenenanfang (Wirbel,
        # Zoom) steht das Bild danach gerade, die Übergangsbilder tragen die Abweichung; gleichmäßige Fahrten liegen
        # mittig (braucht weniger Randschutz-Zoom)
        sp = np.abs(np.gradient(p, axis=0)).sum(axis=1)
        quiet = sp <= float(np.median(sp)) + 1e-12
        p -= np.median(p[quiet], axis=0)
    else:
        p -= p[0]
    p[:, 2] = np.clip(p[:, 2], np.log(0.6), np.log(1.8))
    return [(float(x), float(y), float(np.exp(lz)), float(r * 50.0)) for x, y, lz, r in p]


def scene_camera(cam, h):
    """Kamerabahn einer Szene wie im Nachbau: geglättet (smooth_path), wenn nötig abgeschwächt (nie Ränder bei höchstens
    MAX_PREZOOM) und der feste Randschutz-Zoom k. Gibt ([(x, y, Zoom, Drehung) je Bild], k) zurück."""
    path = smooth_path(cam)
    if not path:
        return [], 1.0
    mats = [_sim(*v, h) for v in path]
    if max(_cover(m, h) for m in mats) > MAX_PREZOOM:
        lo, hi = 0.0, 1.0
        for _ in range(14):
            mid = (lo + hi) / 2
            ms = [_sim(x * mid, y * mid, z ** mid, r * mid, h) for x, y, z, r in path]
            lo, hi = (mid, hi) if max(_cover(m, h) for m in ms) <= MAX_PREZOOM else (lo, mid)
        alpha = lo
        path = [(x * alpha, y * alpha, z ** alpha, r * alpha) for x, y, z, r in path]
        mats = [_sim(*v, h) for v in path]
    k = min(MAX_PREZOOM, max(_cover(m, h) for m in mats))
    return path, k


class RefTransfer:
    def __init__(self, prof, W, H, strength=1.0, parts=('motion', 'bars', 'blur', 'color'), shutter=0.75):
        self.p, self.W, self.H, self.s, self.parts, self.shutter = prof, W, H, float(strength), set(parts), shutter
        self.darken, self.white, self.flash_max = 2.0, 92.0, 88.0          # Stimmung: etwas dunkler, Lichter nicht ausbrennen
        n = prof['n']
        h = H / float(W)
        cam = np.array(prof['cam'])
        self.M = [np.eye(3)] * n
        self.Mprev = [None] * n
        b = prof['bounds']
        for a0, a1 in zip(b[:-1], b[1:]):
            # nie Ränder zeigen: braucht die Bewegung mehr Vergrößerung als erlaubt, wird sie abgeschwächt
            path, k = scene_camera(cam[a0:a1], h)
            if not path:
                continue
            mats = [_sim(*v, h) for v in path]
            Z = _sim(0, 0, k, 0, h)
            for j, i in enumerate(range(a0, a1)):
                self.M[i] = mats[j] @ Z
                self.Mprev[i] = (mats[j - 1] @ Z) if j > 0 else None
        self.raw_fn = None                                                  # Bild ohne Übertragung (vom Compositor)
        self.step = 1.0                                                     # Vorlagenbilder je Ausgabebild (60 fps: 0,5)
        self._own = {}
        self.scene_of = np.zeros(n, int)
        self.rep = []
        dark = prof['dark']
        fxl = prof.get('fx') or [0.0] * n
        for k, (a0, a1) in enumerate(zip(b[:-1], b[1:])):
            self.scene_of[a0:a1] = k
            ok = [i for i in range(a0, a1) if not dark[i] and fxl[i] < 0.5 and str(i) not in (prof.get('bars') or {})
                  and str(i) not in (prof.get('glitch') or {})]
            mid = (a0 + a1 - 1) / 2.0
            self.rep.append(min(ok, key=lambda i: abs(i - mid)) if ok else None)
        self.tone = np.array(prof['tone'])
        self.fx = np.array(prof.get('fx') or [0.0] * n)
        self.rel = np.array(prof['rel'])
        self.bars = {int(k): np.array(v, np.uint8) for k, v in (prof.get('bars') or {}).items()}
        self.rgb = np.array(prof.get('rgb') or [[0.0, 0.0]] * n, np.float64)
        self.flat = prof.get('flat') or [False] * n
        self.ref_w = float((prof.get('size') or [256, 256])[0])
        self.glitch = {int(k): v for k, v in (prof.get('glitch') or {}).items()}
        self.circles = {int(k): v for k, v in (prof.get('circles') or {}).items()}
        self.strips = {int(k): v for k, v in (prof.get('strips') or {}).items()}
        self.kinds = {int(k): v for k, v in (prof.get('blur_kind') or {}).items()}
        self.echo = {int(k): v for k, v in (prof.get('echo') or {}).items()}

    @classmethod
    def load(cls, project, project_dir, W, H):
        cfg = project.get('transfer') or {}
        path = cfg.get('file')
        if not path:
            return None
        if project_dir and not os.path.isabs(path):
            path = os.path.join(project_dir, path)
        with open(path, encoding='utf-8') as f:
            prof = json.load(f)
        return cls(prof, W, H, cfg.get('strength', 1.0), cfg.get('parts', ('motion', 'bars', 'blur', 'color')))

    def index(self, T):
        return int(min(self.p['n'] - 1, max(0, round(T * self.p['fps']))))

    def _scene_start(self, i):
        return self.p['bounds'][int(self.scene_of[i])]

    def _M_at(self, x):
        """Kameramatrix an einer Bruchstelle x (Vorlagenbilder) innerhalb der Szene, linear zwischen den Bildern"""
        i0 = int(np.floor(x + 1e-9))
        i0 = min(max(i0, 0), self.p['n'] - 1)
        u = x - i0
        if u < 1e-6 or i0 + 1 >= self.p['n'] or self.scene_of[i0 + 1] != self.scene_of[i0]:
            return self.M[i0]
        return self.M[i0] + (self.M[i0 + 1] - self.M[i0]) * u

    def position(self, T):
        """(Vorlagenbild, Anteil zum nächsten Bild derselben Szene) – für Ausgaben mit mehr Bildern/s als die Vorlage
        (z. B. 60 fps): die Kamera läuft dann flüssig zwischen den Vorlagenbildern, Effekte gelten je Vorlagenbild."""
        x = T * self.p['fps']
        i0 = int(min(self.p['n'] - 1, max(0, np.floor(x + 1e-6))))
        u = float(x - i0)
        if u < 0.02 or i0 + 1 >= self.p['n'] or self.scene_of[i0 + 1] != self.scene_of[i0]:
            return int(min(self.p['n'] - 1, round(x))), 0.0
        return i0, u

    def _px(self, M):
        P = np.diag([self.W, self.W, 1.0])
        return (P @ M @ np.linalg.inv(P))[:2].astype(np.float32)

    def _warp(self, img, M):
        return cv2.warpAffine(img, self._px(M), (self.W, self.H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def apply(self, img, T):
        """img: float32 RGB 0..1 (H, W, 3)"""
        i, u = self.position(T)
        u_cam = u
        out = img
        if 'motion' in self.parts:
            x = i + u
            M = self._M_at(x)
            Mp = self._M_at(x - self.step) if x - self.step >= self._scene_start(i) - 1e-6 else None
            if Mp is not None and not np.allclose(M, Mp, atol=2e-3):
                # echte Bewegungsunschärfe: Zwischenlagen der Bewegung während der Belichtung mitteln
                acc = np.zeros_like(img)
                ns = 6
                for k in range(ns):
                    u = 1.0 - self.shutter * k / (ns - 1)
                    acc += self._warp(img, Mp + (M - Mp) * u)
                out = acc / ns
            elif not np.allclose(M, np.eye(3), atol=1e-5):
                out = self._warp(img, M)
        sharp0 = self._sharp(out if 'motion' not in self.parts else self._warp(img, self.M[i]))
        cmask, cgrid = None, self.bars.get(i)
        same_next = i + 1 < self.p['n'] and self.scene_of[i + 1] == self.scene_of[i]
        if 'bars' in self.parts and i in self.strips:
            # wie die Ebene 'Vorlage · Balken': 3D-Streifen, dazwischen schwarz
            from .effects.reference import strip_quads, render_strips
            nq, quads = strip_quads(self.strips[i], self.strips.get(i + 1) if same_next else None, u_cam)
            out, cmask = render_strips(out, nq, quads)
            cgrid = (cv2.resize(cmask, (64, 64), interpolation=cv2.INTER_AREA) > 0.5).astype(np.uint8)
        if 'bars' in self.parts and (i in self.bars or i in self.circles):
            # wie die Ebene 'Vorlage · Balken': Balken und Kreisblende schwarz, Unschärfe nur im Bildinhalt
            from .effects.reference import black_mask
            cmask, cgrid = black_mask(self.bars.get(i), self.circles.get(i), self.W, self.H)
            out = out * (1.0 - cmask)[..., None]
        if 'blur' in self.parts:
            rx, ry = self.rel[i]
            if min(rx, ry) < 0.9 and not self.p['dark'][i]:
                from .effects.reference import kind_blur_to
                k = list(self.kinds.get(i) or ['gauss', 0.0, 0.5, 0.5])
                k += [-1.0, 0.0][len(k) - 4:] if len(k) < 6 else []
                out = kind_blur_to(out, rx, ry, sharp0, k[0], float(k[1]), float(k[2]), float(k[3]), cgrid, cmask,
                                   float(k[4]), float(k[5]))
        if ('bars' in self.parts or 'glitch' in self.parts) and i in self.echo:
            from .effects.reference import echo_layer
            e0 = np.array(self.echo[i], np.float64)
            if u_cam > 0:
                e1 = np.array(self.echo.get(i + 1) or [1.0, 0.0, 0.0, e0[3]], np.float64) if same_next else e0
                e0 = e0 + (e1 - e0) * u_cam
            out = echo_layer(out, *[float(v) for v in e0])
        if ('bars' in self.parts or 'glitch' in self.parts) and i in self.glitch:
            out = glitch_mod.apply(out, self.glitch[i])                # Streifen-Versatz, Welle, schwarze Teilung
        if 'rgb' in self.parts or 'color' in self.parts:
            dx, dy = self.rgb[i]
            if abs(dx) + abs(dy) > 0:                                   # Glitch: Rot und Blau gegeneinander versetzt
                out = self._rgb(out, dx * self.W / self.ref_w, dy * self.W / self.ref_w)
        if 'color' in self.parts:
            if self.flat[i] and not self.p['dark'][i]:              # Vorlage ohne Inhalt (Ausblende/Verlauf): Bild löst sich auf
                d = max(4, int(self.W / 64))
                sm = cv2.resize(out, (max(8, self.W // d), max(8, self.H // d)), interpolation=cv2.INTER_AREA)
                out = cv2.resize(cv2.GaussianBlur(sm, (0, 0), 3.0), (self.W, self.H), interpolation=cv2.INTER_LINEAR)
            out = self._color(out, self.tone[i], self.fx[i], self.p['dark'][i], self._scene_own(i))
        if cmask is not None:
            out = out * (1.0 - cmask)[..., None]                    # Kreisblende bleibt rein schwarz
        if self.s < 1.0:
            out = img * (1 - self.s) + out * self.s
        return np.clip(out, 0.0, 1.0)

    def _rgb(self, img, dx, dy):
        out = img.copy()
        for ch, sgn in ((0, -0.5), (2, 0.5)):
            M = np.float32([[1, 0, sgn * dx], [0, 1, sgn * dy]])
            out[..., ch] = cv2.warpAffine(np.ascontiguousarray(img[..., ch]), M, (self.W, self.H), flags=cv2.INTER_LINEAR,
                                          borderMode=cv2.BORDER_REPLICATE)
        return out

    def _small_gray(self, img):
        sw = 256
        sh = max(8, int(round(sw * self.H / self.W)))
        return cv2.cvtColor(cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY) * 255.0

    def _sharp(self, img, grid=None):
        return sharp_xy(self._small_gray(img), None if grid is None else (grid == 0))

    def _bars(self, img, grid):
        m = cv2.resize(grid.astype(np.float32), (self.W, self.H), interpolation=cv2.INTER_NEAREST)
        out = img.copy()
        for kind, val in ((1, 0.0),):
            a = cv2.GaussianBlur((m == kind).astype(np.float32), (0, 0), max(1.0, self.W / 400.0))[..., None]
            if a.max() > 0:
                out = out * (1 - a) + val * a
        return out

    def _blur(self, img, rx, ry, s0, grid=None):
        small = self._small_gray(img)
        content = None if grid is None else (grid == 0)
        s_now = sharp_xy(small, content)

        def solve(axis, rel):
            target = rel * max(s0[axis], 1e-4)
            if s_now[axis] <= target * 1.03:
                return 0.0                                          # Bewegungsunschärfe reicht schon
            lo, hi = 0.0, 16.0
            for _ in range(7):
                mid = (lo + hi) / 2
                b = cv2.GaussianBlur(small, (0, 0), sigmaX=mid if axis == 0 else 0.01, sigmaY=mid if axis == 1 else 0.01)
                if sharp_xy(b, content)[axis] > target:
                    lo = mid
                else:
                    hi = mid
            return (lo + hi) / 2
        f = self.W / 256.0
        sx, sy = solve(0, rx) * f, solve(1, ry) * f
        if sx < 0.3 and sy < 0.3:
            return img
        d = max(1.0, min(sx, sy) / 3.0) if min(sx, sy) > 6 else 1.0
        if d > 1.0:
            w2, h2 = max(8, int(self.W / d)), max(8, int(self.H / d))
            sm = cv2.resize(img, (w2, h2), interpolation=cv2.INTER_AREA)
            sm = cv2.GaussianBlur(sm, (0, 0), sigmaX=max(0.01, sx / d), sigmaY=max(0.01, sy / d))
            return cv2.resize(sm, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        return cv2.GaussianBlur(img, (0, 0), sigmaX=max(0.01, sx), sigmaY=max(0.01, sy))

    def _spot(self):
        """weiche Maske: 1 am Gesicht (Personen stehen mittig, Gesicht im oberen Teil), 0 am Rand"""
        if getattr(self, '_spot_mask', None) is None or self._spot_mask.shape != (self.H, self.W):
            yy, xx = np.mgrid[0:self.H, 0:self.W].astype(np.float32)
            d2 = ((xx - 0.5 * self.W) / (0.42 * self.W)) ** 2 + ((yy - 0.42 * self.H) / (0.5 * self.H)) ** 2
            self._spot_mask = np.exp(-d2).astype(np.float32)
        return self._spot_mask

    @staticmethod
    def _spot_strength(own50, ref50):
        return float(np.clip((own50 - ref50 - 12) / 40.0, 0.0, 0.6))

    def _scene_own(self, i):
        """Farbwerte des eigenen Bildes einmal je Szene (an einem ruhigen Bild der Szene gemessen): so bleibt die
        Abbildung innerhalb der Szene gleich und nichts pumpt"""
        if self.fx[i] >= 0.5 or self.p['dark'][i] or self.raw_fn is None:
            return None
        k = int(self.scene_of[i])
        if k not in self._own:
            r = self.rep[k]
            if r is None:
                self._own[k] = None
            else:
                raw = self.raw_fn(r / float(self.p['fps']))
                sw = 256
                self._own[k] = frame_tone(cv2.resize(raw, (sw, max(8, int(round(sw * self.H / self.W)))), interpolation=cv2.INTER_AREA))
        return self._own[k]

    def _color(self, img, ref, fx, dark, own=None):
        sw = 256
        if own is None:
            small = cv2.resize(img, (sw, max(8, int(round(sw * self.H / self.W)))), interpolation=cv2.INTER_AREA)
            own = frame_tone(small)
        qo, qr = np.array(own[:5]), np.array(ref[:5])
        qo = np.maximum.accumulate(qo + np.arange(5) * 1e-3)
        if not dark and fx < 0.5:
            # normale Bilder: Stimmung der Vorlage (Schwarzpunkt, Kontrast), aber nicht heller als das eigene Bild,
            # eher etwas dunkler und ohne ausgebrannte Lichter
            if ref[2] >= 15:
                low = np.full(5, -8.0)
            else:                                                       # sehr dunkle Vorlage-Szene (z. B. Ausblende): folgen
                low = -np.maximum(8.0, qo - qr - 8.0)
            sh = np.clip(qr - qo, low, 2.0) - self.darken
            sh[0] = float(np.clip(qr[0] - qo[0], -6.0, 8.0))           # leichter Fade im Schwarz
            qr = qo + sh
            qr[4] = min(qr[4], self.white)
            qr = np.maximum.accumulate(np.clip(qr, 0, 100) + np.arange(5) * 1e-3)
            for j in range(4):                                       # Tonwerte nicht zu stark spreizen (sonst Blöcke/Stufen)
                qr[j + 1] = min(qr[j + 1], qr[j] + 1.35 * (qo[j + 1] - qo[j]) + 0.5)
        elif not dark:
            qr = qr.copy()
            qr[1:] = np.minimum(qr[1:], self.flash_max)              # Blitze weniger grell
        s0 = min(3.0, (qr[1] - qr[0]) / max(qo[1] - qo[0], 1e-3))     # Fortsetzung außen: nie steiler als 3 (sonst kippen gleichfarbige Flächen)
        s4 = min(3.0, (qr[4] - qr[3]) / max(qo[4] - qo[3], 1e-3))
        xk = np.concatenate([[qo[0] - 100], qo, [qo[4] + 100]])
        yk = np.concatenate([[qr[0] - 100 * s0], qr, [qr[4] + 100 * s4]])
        lab = cv2.cvtColor(np.ascontiguousarray(img.astype(np.float32)), cv2.COLOR_RGB2LAB)
        L = lab[..., 0]
        Lm = np.interp(L, xk, yk)
        if not dark and qr[2] > 70:
            # heller Blitz: Gesicht/Umrisse sichtbar lassen (Feinzeichnung des Originals teilweise behalten)
            k = 0.35 * float(np.clip((qr[2] - 70) / 20.0, 0.0, 1.0))
            Lm = Lm + k * (L - cv2.GaussianBlur(L, (0, 0), self.W / 60.0)) - k * np.clip(Lm - L, 0, None) * 0.5
        if not dark and fx < 0.5 and ref[2] < own[2] - 12:
            # Vorlage deutlich dunkler: Lichtkegel um das Gesicht (Mitte, oberes Drittel) statt alles gleich abzudunkeln
            Lm = Lm * (1.0 - self._spot_strength(own[2], ref[2]) * (1.0 - self._spot()))
        lab[..., 0] = np.clip(Lm, 0, 100)
        # fast farblose Vorlage (entsättigter Look, z. B. grau mit leichtem Stich): Farbstich ganz übernehmen,
        # sonst bleibt die Farbe der eigenen Clips (lila Bühne, orange Zimmer) sichtbar; bunte Vorlagen: zur Hälfte
        muted = float(np.hypot(ref[5], ref[7])) < 6.0 and max(ref[6], ref[8]) < 6.0
        from .effects.reference import bw_amount
        bw = bw_amount(ref)
        for ch, (mo, so, mr, sr) in ((1, (own[5], own[6], ref[5], ref[6])), (2, (own[7], own[8], ref[7], ref[8]))):
            if not dark and fx < 0.5:
                g = float(np.clip(sr / max(so, 0.5), 0.35, 1.15))   # Sättigung der Vorlage (auch fast farblos), Haut bleibt natürlich
                target = mr if muted else mo + 0.5 * (mr - mo)
                g, target = (1.0 - bw) * g, (1.0 - bw) * target + bw * mr   # Schwarz-Weiß-Vorlage: Farbe ganz heraus
            else:
                g = float(np.clip(sr / max(so, 0.5), 0.0, 2.0))
                target = mr
            lab[..., ch] = (lab[..., ch] - mo) * g + target
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
