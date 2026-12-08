"""Lichtquellen und Glitzer einer Vorlage Bild für Bild messen.

Bühnen-Edits leben oft von grellen Scheinwerfern im Bild (heller Kern mit großem Schein) und von Glitzer auf der Person
(viele kleine helle Punkte). Beides ist Bildinhalt der Vorlage, kein Filter – im Nachbau mit eigenen Clips fehlt es
deshalb. Gemessen wird so, dass es sich als Effekt nachstellen lässt:

* Lichtquelle: Lage, Stärke und Größe des hellsten großen Lichtflecks (Schein = stark weichgezeichnete Helligkeit,
  Kern = fast weiße Fläche um das Maximum). Helle Haut gibt nur einen kleinen Schein und zählt nicht.
* Glitzer: Anzahl kleiner, punktförmiger heller Flecken (Top-Hat-Filter), Lage ihres Schwerpunkts.
* Lichtstrahlen: helle Kegel, die von der Lichtquelle ausgehen (Winkelprofil der Helligkeit im Ring um die Quelle):
  Stärke, Hauptrichtung und Fächerbreite.

    from staredit.analysis.lights import measure
    m = measure('vorlage.mp4', fps=30)   # {'t': [...], 'light': [[x, y, stärke, größe], ...], 'glitter': [[anzahl, x, y], ...],
                                         #  'rays': [[stärke, richtung_grad, fächer_0_1], ...]}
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


def rays_of(g, x, y):
    """[stärke, richtung, fächer]: Lichtkegel um die Quelle (x, y relativ). Im Ring 0,08..0,45 Bildbreiten wird die
    Helligkeit je Winkel gemittelt; Strahlen = Winkel deutlich heller als der Median (schmale helle Kegel, kein
    gleichmäßiger Schein). richtung in Grad (0 = rechts, 90 = unten), fächer = Anteil des Vollkreises mit Strahlen."""
    h, w = g.shape
    cx, cy = x * w, y * h
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    ring = (d > 0.08 * w) & (d < 0.45 * w)
    if ring.sum() < 50:
        return [0.0, 0.0, 0.0]
    ang = np.arctan2(yy - cy, xx - cx)[ring]
    rb = (d[ring] / (0.02 * w)).astype(int)                        # runder Schein: Mittel je Abstand abziehen
    rmean = np.bincount(rb, weights=g[ring]) / np.maximum(np.bincount(rb), 1)
    res = g[ring] - rmean[rb]
    nb = 72
    b = ((ang + np.pi) / (2 * np.pi) * nb).astype(int) % nb
    cnt = np.bincount(b, minlength=nb)
    prof = np.bincount(b, weights=res, minlength=nb) / np.maximum(cnt, 1)
    level = float(g[ring].mean())
    valid = cnt > 3
    if valid.sum() < 8:
        return [0.0, 0.0, 0.0]
    pv = prof[valid]
    med = float(np.median(pv))
    ex = np.clip(prof - med, 0, None) * valid
    # schmale Spitzen (Strahlen) statt breiter Helligkeit: Spitzen gegen das geglättete Profil
    sm = np.convolve(np.concatenate([prof[-6:], prof, prof[:6]]), np.ones(13) / 13, mode='same')[6:-6]
    peaky = float(np.clip(prof - sm, 0, None)[valid].mean())
    strength = float(np.clip((float(ex[valid].mean()) * 2.0 + peaky * 6.0) / max(level + 0.05, 0.05), 0.0, 2.0))
    if ex.sum() < 1e-6:
        return [0.0, 0.0, 0.0]
    ctr = (np.arange(nb) + 0.5) / nb * 2 * np.pi - np.pi
    c, s_ = float((ex * np.cos(ctr)).sum()), float((ex * np.sin(ctr)).sum())
    direction = float(np.degrees(np.arctan2(s_, c)))
    spread = float((ex > 0.35 * ex.max()).sum()) / nb
    return [round(strength, 3), round(direction, 1), round(spread, 3)]


def measure(path, fps=30):
    out = {'fps': fps, 't': [], 'light': [], 'glitter': [], 'rays': []}
    for i, g in enumerate(_frames(path, fps)):
        out['t'].append(round(i / float(fps), 4))
        lt = light_of(g)
        out['light'].append(lt)
        out['glitter'].append(glitter_of(g))
        out['rays'].append(rays_of(g, lt[0], lt[1]))
    return out
