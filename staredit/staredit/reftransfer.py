"""Vorlage Bild für Bild auf das fertige Bild übertragen: Kamerabewegung mit echter Bewegungsunschärfe, schwarze/weiße
Teilflächen, restliche Unschärfe je Richtung, Tonkurve und Farbe. Wird vom Compositor nach allen Ebenen angewendet,
wenn das Projekt 'transfer' gesetzt hat."""
import json
import os

import numpy as np
import cv2

from .analysis.transfer import GRID, frame_tone, sharp_xy

MAX_PREZOOM = 1.4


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


def smooth_path(d, sigma=1.4):
    """Kamerabahn einer Szene aus Einzelbild-Bewegungen (dx, dy, Zoom, Drehung): einzelne Ausreißer entfernen,
    aufsummieren, Zittern glätten (große Bewegungen wie Zoom-Stöße und Wischer bleiben). Gibt je Bild
    (x, y, Zoom, Drehung) relativ zum Szenenanfang zurück."""
    from scipy.ndimage import gaussian_filter1d, median_filter
    d = np.array(d, np.float64).reshape(-1, 4)
    m = len(d)
    if m == 0:
        return []
    d[0] = [0.0, 0.0, 1.0, 0.0]
    v = np.stack([d[:, 0], d[:, 1], np.log(np.clip(d[:, 2], 0.5, 2.0)), d[:, 3]], 1)
    if m >= 3:
        v = median_filter(v, size=(3, 1), mode='nearest')          # Einzelbild-Ausreißer (Messfehler in Unschärfe)
    p = np.cumsum(v, axis=0)
    if m >= 4:
        p = gaussian_filter1d(p, sigma, axis=0, mode='nearest')    # Zittern weg, Bewegungen weich
    p -= p[0]
    p[:, 2] = np.clip(p[:, 2], np.log(0.7), np.log(1.6))
    return [(float(x), float(y), float(np.exp(lz)), float(r)) for x, y, lz, r in p]


class RefTransfer:
    def __init__(self, prof, W, H, strength=1.0, parts=('motion', 'bars', 'blur', 'color'), shutter=0.75):
        self.p, self.W, self.H, self.s, self.parts, self.shutter = prof, W, H, float(strength), set(parts), shutter
        self.darken, self.white, self.flash_max = 3.0, 92.0, 88.0          # Stimmung: etwas dunkler, Lichter nicht ausbrennen
        n = prof['n']
        h = H / float(W)
        cam = np.array(prof['cam'])
        self.M = [np.eye(3)] * n
        self.Mprev = [None] * n
        b = prof['bounds']
        for a0, a1 in zip(b[:-1], b[1:]):
            mats = [_sim(*v, h) for v in smooth_path(cam[a0:a1])]
            if not mats:
                continue
            k = min(MAX_PREZOOM, max(_cover(m, h) for m in mats)) if mats else 1.0
            Z = _sim(0, 0, k, 0, h)
            for j, i in enumerate(range(a0, a1)):
                self.M[i] = mats[j] @ Z
                self.Mprev[i] = (mats[j - 1] @ Z) if j > 0 else None
        self.tone = np.array(prof['tone'])
        self.fx = np.array(prof.get('fx') or [0.0] * n)
        self.rel = np.array(prof['rel'])
        self.bars = {int(k): np.array(v, np.uint8) for k, v in (prof.get('bars') or {}).items()}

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

    def _px(self, M):
        P = np.diag([self.W, self.W, 1.0])
        return (P @ M @ np.linalg.inv(P))[:2].astype(np.float32)

    def _warp(self, img, M):
        return cv2.warpAffine(img, self._px(M), (self.W, self.H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def apply(self, img, T):
        """img: float32 RGB 0..1 (H, W, 3)"""
        i = self.index(T)
        out = img
        if 'motion' in self.parts:
            M, Mp = self.M[i], self.Mprev[i]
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
        if 'bars' in self.parts and i in self.bars:
            out = self._bars(out, self.bars[i])
        if 'blur' in self.parts:
            rx, ry = self.rel[i]
            if min(rx, ry) < 0.9 and not self.p['dark'][i]:
                out = self._blur(out, rx, ry, sharp0, self.bars.get(i))
        if 'color' in self.parts:
            out = self._color(out, self.tone[i], self.fx[i], self.p['dark'][i])
        if self.s < 1.0:
            out = img * (1 - self.s) + out * self.s
        return np.clip(out, 0.0, 1.0)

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

    def _color(self, img, ref, fx, dark):
        sw = 256
        small = cv2.resize(img, (sw, max(8, int(round(sw * self.H / self.W)))), interpolation=cv2.INTER_AREA)
        own = frame_tone(small)
        qo, qr = np.array(own[:5]), np.array(ref[:5])
        qo = np.maximum.accumulate(qo + np.arange(5) * 1e-3)
        if not dark and fx < 0.5:
            # normale Bilder: Stimmung der Vorlage (Schwarzpunkt, Kontrast), aber nicht heller als das eigene Bild,
            # eher etwas dunkler und ohne ausgebrannte Lichter
            sh = np.clip(qr - qo, -14.0, 2.0) - self.darken
            sh[0] = float(np.clip(qr[0] - qo[0], -6.0, 8.0))           # leichter Fade im Schwarz
            qr = qo + sh
            qr[4] = min(qr[4], self.white)
            qr = np.maximum.accumulate(np.clip(qr, 0, 100) + np.arange(5) * 1e-3)
        elif not dark:
            qr = qr.copy()
            qr[1:] = np.minimum(qr[1:], self.flash_max)              # Blitze weniger grell
        s0 = (qr[1] - qr[0]) / max(qo[1] - qo[0], 1e-3)
        s4 = (qr[4] - qr[3]) / max(qo[4] - qo[3], 1e-3)
        xk = np.concatenate([[qo[0] - 100], qo, [qo[4] + 100]])
        yk = np.concatenate([[qr[0] - 100 * s0], qr, [qr[4] + 100 * s4]])
        lab = cv2.cvtColor(np.ascontiguousarray(img.astype(np.float32)), cv2.COLOR_RGB2LAB)
        L = lab[..., 0]
        Lm = np.interp(L, xk, yk)
        if not dark and qr[2] > 70:
            # heller Blitz: Gesicht/Umrisse sichtbar lassen (Feinzeichnung des Originals teilweise behalten)
            k = 0.35 * float(np.clip((qr[2] - 70) / 20.0, 0.0, 1.0))
            Lm = Lm + k * (L - cv2.GaussianBlur(L, (0, 0), self.W / 60.0)) - k * np.clip(Lm - L, 0, None) * 0.5
        lab[..., 0] = np.clip(Lm, 0, 100)
        for ch, (mo, so, mr, sr) in ((1, (own[5], own[6], ref[5], ref[6])), (2, (own[7], own[8], ref[7], ref[8]))):
            if not dark and fx < 0.5:
                g = float(np.clip(sr / max(so, 0.5), 0.55, 1.15))   # Sättigung der Vorlage, aber natürliche Haut
                target = mo + 0.5 * (mr - mo)                        # Farbstich nur zur Hälfte
            else:
                g = float(np.clip(sr / max(so, 0.5), 0.0, 2.0))
                target = mr
            lab[..., ch] = (lab[..., ch] - mo) * g + target
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
