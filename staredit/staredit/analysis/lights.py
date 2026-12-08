"""Lichtquellen und Glitzer einer Vorlage Bild für Bild messen.

Bühnen-Edits leben oft von grellen Scheinwerfern im Bild (heller Kern mit großem Schein) und von Glitzer auf der Person
(viele kleine helle Punkte). Beides ist Bildinhalt der Vorlage, kein Filter – im Nachbau mit eigenen Clips fehlt es
deshalb. Gemessen wird so, dass es sich als Effekt nachstellen lässt:

* Lichtquelle: Lage, Stärke und Größe des hellsten großen Lichtflecks (Schein = stark weichgezeichnete Helligkeit,
  Kern = fast weiße Fläche um das Maximum). Helle Haut gibt nur einen kleinen Schein und zählt nicht.
* Glitzer: Anzahl kleiner, punktförmiger heller Flecken (Top-Hat-Filter), Lage ihres Schwerpunkts.

    from staredit.analysis.lights import measure
    m = measure('vorlage.mp4', fps=30)   # {'t': [...], 'light': [[x, y, stärke, größe], ...], 'glitter': [[anzahl, x, y], ...]}
"""
import subprocess

import cv2
import numpy as np

W = 320                                   # Messbreite


def _frames(path, fps):
    info = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height',
                           '-of', 'csv=p=0', path], capture_output=True, text=True, check=True).stdout.split(',')
    w0, h0 = int(info[0]), int(info[1])
    h = int(round(W * h0 / w0 / 2)) * 2
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', path, '-vf', 'fps=%g:start_time=0,scale=%d:%d,format=gray' % (fps, W, h),
                          '-f', 'rawvideo', '-'], stdout=subprocess.PIPE)
    n = W * h
    while True:
        buf = p.stdout.read(n)
        if len(buf) < n:
            break
        yield np.frombuffer(buf, np.uint8).reshape(h, W).astype(np.float32) / 255.0
    p.wait()


def light_of(g):
    """[x, y, stärke, größe] des stärksten Lichtflecks (x, y in 0..1, größe = Radius des Scheins in Bildbreiten)"""
    h, w = g.shape
    glow = cv2.GaussianBlur(g, (0, 0), w * 0.06)
    y, x = np.unravel_index(int(np.argmax(glow)), glow.shape)
    peak = float(glow[y, x])
    core = (g > 0.93).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(core)
    k = lab[y, x]
    if k == 0:                                         # Kern neben dem Maximum: nächster weißer Fleck
        d = cv2.distanceTransformWithLabels(1 - core, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        r = d[0][y, x]
        k = lab[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)] if r > w * 0.05 else 0
    area = float(st[k, cv2.CC_STAT_AREA]) if k > 0 else 0.0
    size = float(np.sqrt((glow > peak * 0.6).sum() / np.pi)) / w
    strength = float(np.clip((peak - 0.30) / 0.45, 0.0, 1.5))
    if area < (w * 0.012) ** 2 * np.pi:               # kein grelles Zentrum: nur helle Fläche (Haut, Nebel)
        strength *= 0.25
    return [x / float(w), y / float(h), round(strength, 3), round(size, 4)]


def glitter_of(g):
    """[anzahl, x, y]: kleine helle Punkte (heller als ihre Umgebung, höchstens wenige Pixel groß)"""
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    m = ((th > 0.22) & (g > 0.55)).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    small = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] <= 12]
    if not small:
        return [0, 0.5, 0.5]
    c = cen[small].mean(axis=0)
    return [len(small), float(c[0]) / g.shape[1], float(c[1]) / g.shape[0]]


def measure(path, fps=30):
    out = {'fps': fps, 't': [], 'light': [], 'glitter': []}
    for i, g in enumerate(_frames(path, fps)):
        out['t'].append(round(i / float(fps), 4))
        out['light'].append(light_of(g))
        out['glitter'].append(glitter_of(g))
    return out
