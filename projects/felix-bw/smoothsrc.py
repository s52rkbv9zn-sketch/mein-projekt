"""v13: glatte Bewegung aus KI-hochgerechneten Quellen (30 fps echt -> 120 fps RIFE).

RIFE legt zwischen zwei echte Bilder 3 Zwischenbilder auf einer geraden Bahn: das Tempo ist je Abschnitt (4 Bilder bei
120 fps) gleich und springt an jedem echten Bild. In 0,5x-Zeitlupe (60 fps) ergibt das alle 4 Bilder einen Knick.
CubicPath legt die Bahn je Bildpunkt als Kurve (Catmull-Rom) durch die echten Bilder und verschiebt die Zwischenbilder
per optischem Fluss (DIS) auf diese Kurve: keine Duplikate, keine Überblendung, echte Bilder bleiben unverändert.
"""
import cv2
import numpy as np

SEG = 4                                       # 120 fps / 30 fps echt


def _flow(a, b, q):
    """Fluss a -> b (volle Auflösung, aus 1/q gerechnet)"""
    h, w = a.shape
    sa = cv2.resize(a, (w // q, h // q), interpolation=cv2.INTER_AREA)
    sb = cv2.resize(b, (w // q, h // q), interpolation=cv2.INTER_AREA)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    f = dis.calc(sa, sb, None)
    return cv2.resize(f, (w, h), interpolation=cv2.INTER_LINEAR) * q


class CubicPath:
    """v13: Bahn durch die echten Bilder als Kurve (Catmull-Rom je Bildpunkt) statt gerader Stücke.
    Das RIFE-Zwischenbild liegt auf der geraden Bahn x1 + tau*u_b; es wird um die kleine Korrektur
    c = h10*m1 + h11*m2 + (h01 - tau)*u_b verschoben (m1, m2 = Tangenten aus den Nachbarabschnitten).
    Echte Bilder bleiben unverändert, keine Duplikate, keine Überblendung."""

    def __init__(self, frames, alpha, f0, phase=0, q=4, gain=1.0):
        self.fr, self.al, self.f0, self.q, self.gain = frames, alpha, f0, q, gain
        self.phase = (phase - f0) % SEG
        self.flows = {}
        h, w = frames[0].shape
        self.g = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))

    def _f(self, i, j):
        if (i, j) not in self.flows:
            if len(self.flows) > 12:
                self.flows.pop(next(iter(self.flows)))
            self.flows[(i, j)] = _flow(self.fr[i], self.fr[j], self.q)
        return self.flows[(i, j)]

    def corr(self, x):
        """Korrekturfeld (Quellpixel) für Fensterindex x (ganzzahlig, 120-fps-Raster) oder None"""
        j = (x - self.phase) % SEG
        if j == 0:
            return None
        r1 = x - j
        r0, r2, r3 = r1 - SEG, r1 + SEG, r1 + 2 * SEG
        n = len(self.fr)
        if r1 < 0 or r2 >= n:
            return None
        tau = j / SEG
        ub = self._f(r1, r2)
        ua = -self._f(r1, r0) if r0 >= 0 else ub
        uc = self._f(r2, r3) if r3 < n else ub
        m1, m2 = 0.5 * (ua + ub), 0.5 * (ub + uc)
        t2, t3 = tau * tau, tau ** 3
        h10, h01, h11 = t3 - 2 * t2 + tau, -2 * t3 + 3 * t2, t3 - t2
        c = h10 * m1 + h11 * m2 + (h01 - tau) * ub
        return c * self.gain

    def get(self, x):
        x = int(x)
        c = self.corr(x)
        if c is None:
            return self.fr[x], self.al[x]
        gx, gy = self.g
        mx, my = gx - c[..., 0], gy - c[..., 1]
        img = cv2.remap(self.fr[x], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        al = cv2.remap(self.al[x], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return img, al
