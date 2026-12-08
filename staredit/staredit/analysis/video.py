"""Clip-Analyse: Bildbereich (Balken/Bedienleisten), doppelte Bilder, Helligkeit, Kontrast, Farbigkeit, Schärfe, Rauschen,
Bewegung (Person und Kamera getrennt), Wackeln, Gesichter (Lage und Größe, ohne Erkennung WER es ist), Szenenwechsel.
Daraus Abschnitte mit Qualitätswert und Eignung (Zeitlupe, Zoom, Drop, ruhig, Nah, Weit) und die besten Momente."""
import math
import os
import subprocess
import sys

import numpy as np
import cv2

from ..media import probe

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLKIT = os.environ.get('STAREDIT_TOOLKIT', os.path.join(HERE, '..', '..', '..', 'edit-toolkit'))
_FACE = None


def face_detector():
    global _FACE
    if _FACE is None:
        sys.path.insert(0, TOOLKIT)
        from face_track import FaceTracker
        _FACE = FaceTracker(score=0.6)
    return _FACE


def decode_samples(path, fps, max_side, crop=None, start=None, dur=None):
    info = probe(path)
    w, h = (crop[2], crop[3]) if crop else (info['width'], info['height'])
    s = min(1.0, max_side / max(w, h))
    ow, oh = max(2, int(round(w * s / 2)) * 2), max(2, int(round(h * s / 2)) * 2)
    vf = []
    if crop:
        vf.append('crop=%d:%d:%d:%d' % tuple(int(v) for v in (crop[2], crop[3], crop[0], crop[1])))
    vf += ['fps=%s:start_time=0' % fps, 'scale=%d:%d:flags=area' % (ow, oh)]
    cmd = ['ffmpeg', '-v', 'error', '-nostdin']
    if start:
        cmd += ['-ss', '%.3f' % start]
    cmd += ['-i', path]
    if dur:
        cmd += ['-t', '%.3f' % dur]
    cmd += ['-an', '-vf', ','.join(vf), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-']
    raw = subprocess.run(cmd, capture_output=True).stdout
    n = len(raw) // (ow * oh * 3)
    frames = np.frombuffer(raw[:n * ow * oh * 3], np.uint8).reshape(n, oh, ow, 3)
    times = (start or 0.0) + np.arange(n) / fps
    return frames, times, info


def iter_frames(path, fps, max_side, crop=None, start=None, dur=None):
    """Bilder einzeln lesen (Generator): (Index, Zeit, RGB-Bild). Für lange Videos – es liegt immer nur ein Bild im
    Speicher, egal wie lang das Video ist. Gleiche Zeitachse wie decode_samples (fps=…:start_time=0)."""
    info = probe(path)
    w, h = (crop[2], crop[3]) if crop else (info['width'], info['height'])
    s = min(1.0, max_side / max(w, h))
    ow, oh = max(2, int(round(w * s / 2)) * 2), max(2, int(round(h * s / 2)) * 2)
    vf = []
    if crop:
        vf.append('crop=%d:%d:%d:%d' % tuple(int(v) for v in (crop[2], crop[3], crop[0], crop[1])))
    vf += ['fps=%s:start_time=0' % fps, 'scale=%d:%d:flags=area' % (ow, oh)]
    cmd = ['ffmpeg', '-v', 'error', '-nostdin']
    if start:
        cmd += ['-ss', '%.3f' % start]
    cmd += ['-i', path]
    if dur:
        cmd += ['-t', '%.3f' % dur]
    cmd += ['-an', '-vf', ','.join(vf), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-']
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=ow * oh * 3 * 4)
    size = ow * oh * 3
    i = 0
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield i, (start or 0.0) + i / float(fps), np.frombuffer(buf, np.uint8).reshape(oh, ow, 3)
            i += 1
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


def duplicate_ratio(path, info, seconds=4.0):
    """Anteil doppelter Bilder bei voller Bildrate (Bildschirmaufnahmen: 60 fps mit 30 echten Bildern)"""
    fr, _, _ = decode_samples(path, info['fps'] or 30, 96, dur=min(seconds, info['duration']))
    if len(fr) < 4:
        return 0.0, info['fps']
    g = fr.mean(axis=3)
    d = np.abs(np.diff(g, axis=0)).mean(axis=(1, 2))
    typical = np.median(d[d > 0.3]) if np.any(d > 0.3) else 1.0
    dup = float(np.mean(d < max(0.3, 0.08 * typical)))
    return dup, round((info['fps'] or 30) * (1 - dup), 2)


def content_box(frames, info):
    """Bildbereich ohne feste Balken/Leisten an den Rändern (in Quellpixeln, gerade Werte) oder None"""
    if len(frames) < 8:
        return None
    g = frames.mean(axis=3).astype(np.float32)
    H, W = g.shape[1:]
    tstd = g.std(axis=0)                                    # zeitliche Streuung je Pixel (feste Leisten: ~0)
    mean = g.mean(axis=0)
    thr_t = max(1.2, 0.08 * float(np.median(tstd)))
    # sicher erkennbar: feste Leisten (ändern sich nie) und reines Schwarz (Letterbox). Unscharfe, bewegte Ränder von
    # Bildschirmaufnahmen sind von dunklen Bildteilen nicht sicher zu trennen -> dafür die bekannte iPhone-Aufteilung.
    cols_b = (tstd.mean(axis=0) < thr_t) | ((mean.mean(axis=0) < 5) & (tstd.mean(axis=0) < 3))
    # schwarz in fast allen Bildern (einzelne Bilder mit Einblendungen, z. B. Bedienleiste am Ende, zählen nicht)
    cols_b |= (np.percentile(g, 95, axis=1) < 20).mean(axis=0) >= 0.75
    if (info['width'], info['height']) in ((2556, 1180), (2532, 1170), (2796, 1290), (2778, 1284)):
        side = int(round(W * 230 / 2556.0))                 # Querformat-Bildschirmaufnahme: Video sitzt mittig
        cols_b[:side] = True
        cols_b[W - side:] = True
    # Zeilen nur innerhalb der Video-Spalten prüfen (sonst verdecken die Ränder daneben schwarze Balken oben/unten)
    cx0 = int(np.argmin(cols_b)) if not cols_b.all() else 0
    cx1 = W - int(np.argmin(cols_b[::-1])) if not cols_b.all() else W
    inner_t, inner_m = tstd[:, cx0:cx1], mean[:, cx0:cx1]
    rows_b = (inner_t.mean(axis=1) < thr_t) | ((inner_m.mean(axis=1) < 5) & (inner_t.mean(axis=1) < 3))
    rows_b |= (np.percentile(g[:, :, cx0:cx1], 95, axis=2) < 20).mean(axis=0) >= 0.75

    def run(b):
        a = 0
        while a < len(b) and b[a]:
            a += 1
        e = len(b)
        while e > a and b[e - 1]:
            e -= 1
        return a, e
    y0, y1 = run(rows_b)
    x0, x1 = run(cols_b)
    if (y0 < 0.02 * H and H - y1 < 0.02 * H and x0 < 0.02 * W and W - x1 < 0.02 * W) or y1 - y0 < 0.3 * H or x1 - x0 < 0.3 * W:
        return None
    sx, sy = info['width'] / W, info['height'] / H
    X0, Y0 = int(math.ceil(x0 * sx / 2)) * 2, int(math.ceil(y0 * sy / 2)) * 2
    X1, Y1 = int(math.floor(x1 * sx / 2)) * 2, int(math.floor(y1 * sy / 2)) * 2
    return [X0, Y0, X1 - X0, Y1 - Y0]


def _caption_comps(frame):
    """Textzeilen-Kandidaten eines Bildes: [(y0, y1, x0, x1), ...] in Pixeln"""
    H, W = frame.shape[:2]
    k3 = np.ones((3, 3), np.uint8)
    close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, W // 30), 1))
    g = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    grad = cv2.morphologyEx(g, cv2.MORPH_GRADIENT, k3)
    bw = (grad > 70).astype(np.uint8)
    gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0))
    gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1))
    lines = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, close_k)
    num, lab, stats, _ = cv2.connectedComponentsWithStats(lines, 8)
    out = []
    for i in range(1, num):
        x, y, w, h, area = stats[i]
        if not (0.05 * W <= w <= 0.92 * W) or not (0.012 * H <= h <= 0.1 * H) or w < 2.5 * h:
            continue                                    # Textzeile: breit, flach, nicht über die ganze Breite
        if y < 0.005 * H:
            continue                                    # Einblendungen berühren den oberen Rand nicht
        if area < 0.6 * w * h or bw[y:y + h, x:x + w].mean() < 0.28:
            continue                                    # Schrift: dichte, kräftige Kanten (Haare/LED-Wände/Muster nicht)
        if gx[y:y + h, x:x + w].mean() < 0.5 * gy[y:y + h, x:x + w].mean():
            continue                                    # nur waagerechte Kanten (Streifen), keine Schrift
        above = bw[max(0, y - h):y, x:x + w].mean() if y >= 2 else 0.0
        below = bw[y + h:min(H, y + 2 * h), x:x + w].mean() if y + h <= H - 2 else 0.0
        if min(above, below) > 0.08:
            continue                                    # ringsum ebenso dichte Kanten: Fläche (LED-Wand, Muster)
        out.append((y, y + h, x, x + w))
    return out


def caption_bands_stream(path, crop=None, fps=3, max_side=720, max_frames=400):
    """wie caption_bands, aber Bild für Bild aus der Datei gelesen (lange Clips ohne großen Speicherbedarf)"""
    info = probe(path)
    dur = info.get('duration') or 0
    use_fps = min(float(fps), max_frames / max(dur, 1e-3)) if dur else fps
    comps, times, H, W = [], [], None, None
    for i, t, f in iter_frames(path, '%.4f' % use_fps, max_side, crop=crop):
        H, W = f.shape[:2]
        times.append(t)
        comps += [(i,) + c for c in _caption_comps(f)]
    if len(times) < 3:
        return []
    return _caption_group(comps, np.array(times), H, W)


def caption_bands(frames, times=None, min_frames=2, y_tol=0.015):
    """Eingeblendete Schrift (Untertitel, Namens- und Senderleisten) am oberen/unteren Rand.
    Rückgabe: [[y0, y1, t0, t1, x0, x1], ...] (Höhe/Breite in Anteilen des Bildes, Zeit in Sekunden der Quelle).
    Merkmale einer Textzeile: breit, flach, dicht gefüllt (nach waagerechtem Schließen), viele senkrechte Kanten, und in
    mehreren Bildern auf genau derselben Höhe (Haare, Taschen, LED-Wände wandern oder füllen ihr Rechteck nicht)."""
    n = len(frames)
    if n < 3:
        return []
    if times is None:
        times = np.arange(n) / 3.0
    H, W = frames.shape[1:3]
    step = max(1, n // 48)
    comps = []
    for fi in range(0, n, step):
        comps += [(fi,) + c for c in _caption_comps(frames[fi])]
    return _caption_group(comps, np.asarray(times), H, W, min_frames, y_tol, step)


def _caption_group(comps, times, H, W, min_frames=2, y_tol=0.015, step=1):
    n = len(times)
    groups = []
    for fi, a0, a1, c0, c1 in sorted(comps, key=lambda c: (c[1], c[2])):
        for gr in groups:
            if abs(gr['a'] - a0) <= y_tol * H and abs(gr['b'] - a1) <= y_tol * H:
                gr['f'].add(fi)
                gr['ys'].append((a0, a1))
                gr['xs'].append((c0, c1))
                break
        else:
            groups.append({'a': a0, 'b': a1, 'f': {fi}, 'ys': [(a0, a1)], 'xs': [(c0, c1)]})
    dt = float(np.median(np.diff(times))) * step if n > 1 else 0.33
    out = []
    for gr in groups:
        if len(gr['f']) < min_frames:
            continue
        y0 = (min(y for y, _ in gr['ys']) - 0.015 * H) / H
        y1 = (max(y for _, y in gr['ys']) + 0.015 * H) / H
        y0, y1 = max(0.0, y0), min(1.0, y1)
        x0 = max(0.0, min(x for x, _ in gr['xs']) / W - 0.01)
        x1 = min(1.0, max(x for _, x in gr['xs']) / W + 0.01)
        if not (y1 - y0 <= 0.16 and (y0 >= 0.66 or y1 <= 0.3)):
            continue                                        # Mitte: Muster/Kleidung, nicht vermeidbar ohne die Person
        if y0 >= 0.66:
            y0 -= 0.03                                      # Abstand zur Bildmitte: kleine Namensschilder über dem Untertitel
        else:
            y1 += 0.02
        ts = sorted(float(times[f]) for f in gr['f'])
        runs = [[ts[0], ts[0]]]
        for t in ts[1:]:
            if t - runs[-1][1] <= 1.6:
                runs[-1][1] = t
            else:
                runs.append([t, t])
        for r0, r1 in runs:
            if r0 == r1 and len(gr['f']) < 3:
                continue                                    # nur ein einzelnes Bild: zu unsicher
            out.append([round(y0, 4), round(y1, 4), round(max(0.0, r0 - dt), 3), round(r1 + dt, 3), round(x0, 4), round(x1, 4)])
    # überlappende Bänder (Höhe und Zeit) zusammenfassen
    out.sort(key=lambda b: (b[2], b[0]))
    merged = []
    for bnd in out:
        for m in merged:
            if bnd[0] <= m[1] + 0.02 and bnd[1] >= m[0] - 0.02 and bnd[2] <= m[3] and bnd[3] >= m[2]:
                m[0], m[1] = min(m[0], bnd[0]), max(m[1], bnd[1])
                m[2], m[3] = min(m[2], bnd[2]), max(m[3], bnd[3])
                m[4], m[5] = min(m[4], bnd[4]), max(m[5], bnd[5])
                break
        else:
            merged.append(list(bnd))
    return merged


def source_dissolves(path, crop=None, fps=15, max_side=200, k=2):
    """Überblendungen in der Quelle (z. B. TV-Kamerawechsel mit kurzer Überblendung): Zeiträume [[t0, t1], ...].
    Ein Bild mitten in einer Überblendung ist eine Mischung seiner Nachbarn (Abstand k Bilder), die sich durch Bewegung
    nicht ineinander überführen lassen. Gemessen mit 15 Bildern/s, weil solche Überblendungen oft nur 0,2 s dauern.
    Bild für Bild gelesen (gleitendes Fenster), auch für lange Clips."""
    from collections import deque
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    grid = {}
    m = 5

    def photo(a, b):
        h, w = a.shape
        if (h, w) not in grid:
            grid[(h, w)] = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        gx, gy = grid[(h, w)]
        f = dis.calc(a.astype(np.uint8), b.astype(np.uint8), None)
        wb = cv2.remap(b, gx + f[..., 0], gy + f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return float(np.abs(a - wb)[m:-m, m:-m].mean() / (a.std() + 8.0))

    win = deque(maxlen=2 * k + 1)
    cand, ref = [], []
    for i, t, f in iter_frames(path, fps, max_side, crop=crop):
        win.append((t, cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 1.0)))
        if len(win) < 2 * k + 1:
            continue
        (_, a), (tc, c), (_, b) = win[0], win[k], win[-1]
        if (i - 2 * k) % 8 == 0:
            ref.append(photo(a, b))                                   # Maßstab: typische Bewegung des Clips
        d = (a - b).ravel()
        al = float(np.clip(np.dot((c - b).ravel(), d) / (np.dot(d, d) + 1e-6), 0.0, 1.0))
        if not 0.2 < al < 0.8:
            continue
        em = np.abs(c - (al * a + (1 - al) * b)).mean()
        r = em / max(min(np.abs(c - a).mean(), np.abs(c - b).mean()), 1e-3)
        if r < 0.55:
            cand.append((tc, photo(a, b)))
    if not cand or not ref:
        return []
    med = float(np.median(ref))
    out = []
    for tc, ph in cand:
        if ph < 1.5 * med:
            continue
        t0, t1 = tc - (k + 1.5) / fps, tc + (k + 1.5) / fps
        if out and t0 <= out[-1][1] + 0.1:
            out[-1][1] = t1
        else:
            out.append([t0, t1])
    return [[round(max(0.0, a), 3), round(b, 3)] for a, b in out]


def layout_breaks(frames):
    """Bilder, in denen das Video plötzlich kleiner wird oder verschwindet (Bildschirmaufnahme: Bedienleiste, Wischen, Ende):
    links UND rechts (oder oben UND unten) wird der Rand schwarz, obwohl er sonst Bildinhalt zeigt. Rückgabe: bool je Bild."""
    n = len(frames)
    if n == 0:
        return np.zeros(0, bool)
    g = frames.mean(axis=3)
    H, W = g.shape[1:]
    bx, by = max(2, int(0.03 * W)), max(2, int(0.03 * H))
    dark = lambda a: np.percentile(a.reshape(n, -1), 95, axis=1) < 20
    lr = dark(g[:, :, :bx]) & dark(g[:, :, W - bx:])
    tb = dark(g[:, :by, :]) & dark(g[:, H - by:, :])
    whole = g.reshape(n, -1).mean(axis=1) < 3                   # ganz schwarz zählt nicht (Abblende gehört zum Clip)
    bad = np.zeros(n, bool)
    for m in (lr, tb):
        if m.mean() < 0.5:                                  # nur wenn der Rand sonst Inhalt zeigt
            bad |= m & ~whole
    return bad


def _colorfulness(rgb):
    r, g, b = [rgb[..., i].astype(np.float32) for i in range(3)]
    rg, yb = r - g, 0.5 * (r + g) - b
    return float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))


def frame_stats(rgb):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0] * (100.0 / 255.0)
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    grad = np.sqrt(gx * gx + gy * gy)
    sharp = float(grad.mean() / (g.std() + 8.0))
    hp = g - cv2.GaussianBlur(g, (0, 0), 1.0)
    flat = grad < np.percentile(grad, 30)
    noise = float(np.median(np.abs(hp[flat]))) if flat.any() else 0.0
    a, b = lab[..., 1] - 128, lab[..., 2] - 128
    return {'L': float(L.mean()), 'contrast': float(L.std()), 'color': _colorfulness(rgb), 'sharp': sharp, 'noise': noise,
            'a': float(a.mean()), 'b': float(b.mean())}


_DIS = None


def camera_motion(prev, cur, ring=False):
    """(Kamera dx, dy in Bildbreiten, Zoom, Drehung in Grad, Restbewegung der Person in Bildbreiten).
    ring=True: nur der Rand des Bildes zählt (dort ist Hintergrund; Zoom/Drehung/Wackeln eines Edits wirken dort am
    stärksten, die Bewegung der Person in der Mitte verfälscht die Kamerabewegung nicht). Zu wenig Struktur am Rand:
    ganzes Bild."""
    global _DIS
    if _DIS is None:
        _DIS = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    a = cv2.cvtColor(prev, cv2.COLOR_RGB2GRAY)
    b = cv2.cvtColor(cur, cv2.COLOR_RGB2GRAY)
    h, w = a.shape
    f = _DIS.calc(a, b, None)
    ys, xs = np.mgrid[4:h - 4:max(1, h // 18), 4:w - 4:max(1, w // 18)]
    if ring:
        rx, ry = np.abs(xs - w / 2.0) / (w / 2.0), np.abs(ys - h / 2.0) / (h / 2.0)
        sel = np.maximum(rx, ry) > 0.55
        gm = np.hypot(cv2.Sobel(a, cv2.CV_32F, 1, 0), cv2.Sobel(a, cv2.CV_32F, 0, 1))
        tex = gm[ys, xs] > max(8.0, float(np.percentile(gm, 40)))
        if (sel & tex).sum() >= 40:
            ys, xs = ys[sel & tex], xs[sel & tex]
    p0 = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float32)
    v = f[ys.ravel(), xs.ravel()]
    p1 = p0 + v
    M, inl = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=1.5)
    if M is None:
        mag = float(np.median(np.linalg.norm(v, axis=1))) / w
        return 0.0, 0.0, 1.0, 0.0, mag
    sc = float(math.hypot(M[0, 0], M[1, 0]))
    rot = float(math.degrees(math.atan2(M[1, 0], M[0, 0])))
    cx, cy = w / 2, h / 2
    dx = (M[0, 0] * cx + M[0, 1] * cy + M[0, 2] - cx) / w
    dy = (M[1, 0] * cx + M[1, 1] * cy + M[1, 2] - cy) / w
    pred = p0 @ M[:, :2].T + M[:, 2]
    resid = np.linalg.norm(p1 - pred, axis=1)
    return float(dx), float(dy), sc, rot, float(np.percentile(resid, 75)) / w


def phase_motion(a, b, sg=0.0, pad=False):
    """Verschiebung zwischen zwei Graubildern per Phasenkorrelation: (dx, dy in Bildbreiten, Antwortstärke).
    Funktioniert auch in verwischten oder fast schwarzen Bildern (Wisch von oben, Bild fällt herein), wo Merkmale und
    optischer Fluss versagen. pad=True: mit Rand auffüllen statt Fenster (Inhalt direkt am Bildrand zählt mit)."""
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    if a.ndim == 3:
        a = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
        b = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY)
    if sg > 0:
        a = cv2.GaussianBlur(a, (0, 0), sg)
        b = cv2.GaussianBlur(b, (0, 0), sg)
    h, w = a.shape
    if pad:
        ph, pw = h // 2, w // 2
        A = cv2.copyMakeBorder(a - float(np.median(a)), ph, ph, pw, pw, cv2.BORDER_CONSTANT, value=0)
        B = cv2.copyMakeBorder(b - float(np.median(b)), ph, ph, pw, pw, cv2.BORDER_CONSTANT, value=0)
        (dx, dy), r = cv2.phaseCorrelate(A, B)
    else:
        (dx, dy), r = cv2.phaseCorrelate(a, b, cv2.createHanningWindow((w, h), cv2.CV_32F))
    return float(dx) / w, float(dy) / w, float(r)


def analyze_clip(path, sample_fps=6, max_side=320, faces=True, person=None, crop=None):
    """Clip vermessen. crop = [x, y, w, h] erzwingt einen Bildbereich (sonst automatisch ohne Leisten); alle Lagen
    (Gesichter, Schrift) sind Anteile dieses Bereichs."""
    info = probe(path)
    if info['kind'] == 'image':
        img = cv2.cvtColor(cv2.imread(path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        s = min(1.0, max_side / max(img.shape[:2]))
        img = cv2.resize(img, (max(2, int(img.shape[1] * s)), max(2, int(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
        st = frame_stats(img)
        fc = face_detector().detect(img, max_side) if faces else []
        f = max(fc, key=lambda z: z[3] * z[4]) if fc else None
        seg = dict(start=0.0, end=0.0, duration=0.0, **{k: round(v, 3) for k, v in st.items()},
                   motion=0.0, cam_speed=0.0, shake=0.0, face_ratio=1.0 if f else 0.0,
                   face_h=round(f[3] / img.shape[0], 3) if f else 0.0, face_cx=round(f[0] / img.shape[1], 3) if f else 0.5,
                   face_cy=round(f[1] / img.shape[0], 3) if f else 0.4)
        seg['quality'] = _quality(seg, info, 1.0)
        seg['tags'] = _tags(seg, info['fps'] or 0)
        return {'path': path, 'kind': 'image', 'duration': 0.0, 'size': [info['width'], info['height']], 'segments': [seg],
                'highlights': [], 'person': person or []}
    dup, eff_fps = duplicate_ratio(path, info)
    if crop:
        crop = [int(v) for v in crop]
    else:
        frames, times, _ = decode_samples(path, sample_fps, max_side)
        crop = content_box(frames, info)
    if crop:
        frames, times, _ = decode_samples(path, sample_fps, max_side, crop=crop)
    n = len(frames)
    if n == 0:
        raise ValueError('keine Bilder lesbar: %s' % path)
    H, W = frames.shape[1:3]
    captions = caption_bands_stream(path, crop)                     # Schrift erst bei höherer Auflösung sicher erkennbar
    breaks = layout_breaks(frames)
    dissolves = source_dissolves(path, crop)
    for a_, b_ in dissolves:
        breaks |= (times >= a_ - 0.5 / sample_fps) & (times <= b_ + 0.5 / sample_fps)
    bad_iv = dissolves + [[float(times[i]) - 0.5 / sample_fps, float(times[i]) + 0.5 / sample_fps] for i in np.flatnonzero(breaks)]
    stats = [frame_stats(f) for f in frames]
    cam = [(0.0, 0.0, 1.0, 0.0, 0.0)] + [camera_motion(frames[i - 1], frames[i]) for i in range(1, n)]
    det = face_detector() if faces else None
    fdat = []
    for f in frames:
        best = None
        if det is not None:
            fc = [z for z in det.detect(f, max_side) if z[3] > 0.04 * H]
            if fc:
                best = max(fc, key=lambda z: z[3] * z[4])
        fdat.append((best[0] / W, best[1] / H, best[3] / H, len(fc)) if best is not None else (np.nan, np.nan, 0.0, 0))
    # Szenenwechsel
    hists = []
    for f in frames:
        hsv = cv2.cvtColor(f, cv2.COLOR_RGB2HSV)
        hst = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])
        hists.append(cv2.normalize(hst, None).flatten())
    dist = np.array([0.0] + [1 - cv2.compareHist(hists[i - 1], hists[i], cv2.HISTCMP_CORREL) for i in range(1, n)])
    med = float(np.median(dist[1:])) if n > 2 else 0.0
    cut_idx = [i for i in range(1, n) if dist[i] > max(0.45, 4 * med) and cam[i][4] > 0.01 or dist[i] > 0.8]
    # gleiche Farben, andere Kamera (TV-Bühne, Studio): Histogramm sieht keinen Schnitt -> Bildmerkmale vergleichen
    from .transfer import feature_match
    grays = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]
    fm = [None] + [None if (i in cut_idx or breaks[i] or breaks[i - 1]) else feature_match(grays[i - 1], grays[i]) for i in range(1, n)]
    valid = [v for v in fm if v is not None and v >= 0]
    lim = max(10.0, 0.12 * float(np.median(valid))) if valid else 10.0      # weit unter dem, was im Clip sonst passt
    cut_idx += [i for i in range(1, n) if fm[i] is not None and 0 <= fm[i] < lim]
    cut_idx.sort()
    del grays
    cuts = [round(float(times[i] - 0.5 / sample_fps), 3) for i in cut_idx]
    # Bild-Brüche (Video wird kleiner, Bedienleiste) sind eigene Abschnitte und werden nicht verwendet
    brk_idx = [i for i in range(1, n) if breaks[i] != breaks[i - 1]]
    bounds = sorted(set([0] + cut_idx + brk_idx + [n]))
    screen_rec = (info['width'], info['height']) in ((2556, 1180), (2532, 1170), (2796, 1290), (2778, 1284), (1180, 2556), (1170, 2532))
    segments = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a < 2 or breaks[a:b].mean() > 0.3:
            continue
        idx = range(a, b)
        st = {k: float(np.median([stats[i][k] for i in idx])) for k in stats[0]}
        cams = np.array([cam[i] for i in idx if i > a])
        mot = float(np.median(cams[:, 4])) if len(cams) else 0.0
        speed = float(np.median(np.hypot(cams[:, 0], cams[:, 1]) + np.abs(np.log(cams[:, 2])))) if len(cams) else 0.0
        shake = float(np.std(np.diff(cams[:, 0]))) if len(cams) > 3 else 0.0
        fd = np.array([fdat[i] for i in idx], np.float64)
        has = ~np.isnan(fd[:, 0])
        seg = dict(start=round(float(times[a]), 3), end=round(float(min(times[b - 1] + 1.0 / sample_fps, info['duration'])), 3),
                   **{k: round(v, 3) for k, v in st.items()}, motion=round(mot, 4), cam_speed=round(speed, 4), shake=round(shake, 4),
                   face_ratio=round(float(has.mean()), 2), face_h=round(float(np.median(fd[has, 2])), 3) if has.any() else 0.0,
                   face_cx=round(float(np.median(fd[has, 0])), 3) if has.any() else 0.5,
                   face_cy=round(float(np.median(fd[has, 1])), 3) if has.any() else 0.4)
        if screen_rec:                                       # Anfang/Ende einer Bildschirmaufnahme: Bedienleiste, Wischen
            seg['start'] = round(max(seg['start'], 0.3), 3)
            seg['end'] = round(min(seg['end'], info['duration'] - 0.4), 3)
        for a_, b_ in bad_iv:                                # nicht in Überblendungen/Brüche hineinragen
            if a_ < seg['start'] < b_:
                seg['start'] = round(b_, 3)
            if a_ < seg['end'] < b_ or (seg['start'] < a_ < seg['end'] and b_ >= seg['end']):
                seg['end'] = round(a_, 3)
        seg['duration'] = round(seg['end'] - seg['start'], 3)
        if seg['duration'] < 0.3:
            continue
        segments.append(seg)
    sharp_ref = max([s['sharp'] for s in segments] + [1e-6])
    for s in segments:
        s['quality'] = _quality(s, info, s['sharp'] / sharp_ref)
        s['tags'] = _tags(s, eff_fps)
    per = {'t': [round(float(t), 3) for t in times], 'L': [round(s['L'], 2) for s in stats], 'sharp': [round(s['sharp'], 4) for s in stats],
           'color': [round(s['color'], 2) for s in stats], 'motion': [round(c[4], 4) for c in cam],
           'cam_dx': [round(c[0], 4) for c in cam], 'cam_dy': [round(c[1], 4) for c in cam], 'cam_zoom': [round(c[2], 4) for c in cam],
           'face_cx': [None if np.isnan(f[0]) else round(f[0], 3) for f in fdat], 'face_cy': [None if np.isnan(f[1]) else round(f[1], 3) for f in fdat],
           'face_h': [round(f[2], 3) for f in fdat], 'cut_dist': [round(float(d), 3) for d in dist]}
    return {'path': path, 'kind': 'video', 'duration': info['duration'], 'fps': info['fps'], 'eff_fps': eff_fps, 'dup_ratio': round(dup, 2),
            'size': [info['width'], info['height']], 'crop': crop, 'captions': captions, 'cuts': cuts, 'segments': segments,
            'layout_breaks': [round(float(times[i]), 3) for i in np.flatnonzero(breaks)], 'dissolves': dissolves,
            'highlights': _highlights(per, segments, sample_fps), 'samples': per, 'person': person or [],
            'measured': ['L', 'contrast', 'color', 'sharp', 'noise', 'motion', 'cam_*', 'face_*', 'cuts', 'dup_ratio', 'crop', 'captions',
                         'layout_breaks', 'dissolves'],
            'estimated': ['quality', 'tags', 'highlights']}


def _quality(s, info, sharp_rel):
    res = min(1.0, (min(info.get('width') or 1080, info.get('height') or 1080)) / 1080.0) ** 0.5
    expo = 1.0 - min(1.0, max(0.0, abs(s['L'] - 52) - 22) / 30.0)
    noise = 1.0 - min(1.0, s['noise'] / 6.0)
    face = 0.15 if s.get('face_ratio', 0) > 0.6 else 0.0
    q = 0.4 * sharp_rel + 0.2 * res + 0.2 * expo + 0.1 * noise + 0.1 + face
    return round(float(min(1.0, q)), 3)


def _tags(s, eff_fps):
    t = []
    if s['face_ratio'] > 0.6 and s['face_h'] > 0.22:
        t.append('closeup')
    if s['face_ratio'] < 0.3 or s['face_h'] < 0.1:
        t.append('wide')
    if s['motion'] < 0.004 and s['cam_speed'] < 0.006:
        t.append('calm')
    if s['motion'] > 0.012 or s['cam_speed'] > 0.02:
        t.append('dynamic')
    if (eff_fps or 0) >= 45 and s['motion'] > 0.003:
        t.append('slowmo_ok')
    elif s['motion'] < 0.01:
        t.append('slowmo_flow')                      # langsam genug für KI-Zwischenbilder
    if s['face_ratio'] > 0.5 and s['shake'] < 0.01:
        t.append('zoom_ok')
    if s['motion'] > 0.008 and s.get('quality', 0.5) >= 0.45:
        t.append('drop_ok')
    if s['L'] < 30:
        t.append('dark')
    if s['L'] > 72:
        t.append('bright')
    if s['color'] < 6:
        t.append('bw')
    elif s['color'] > 35:
        t.append('colorful')
    if s['shake'] > 0.012:
        t.append('shaky')
    return t


def _highlights(per, segments, fps, win=1.5):
    t = np.array(per['t'])
    sh = np.array(per['sharp'])
    sh = sh / (sh.max() + 1e-9)
    mo = np.array(per['motion'])
    face = np.array([0.0 if v is None else 1.0 for v in per['face_cx']])
    out = []
    for s in segments:
        sel = np.where((t >= s['start'] + 0.15) & (t + win <= s['end'] - 0.15))[0]
        cands = []
        for i in sel:
            j = np.where((t >= t[i]) & (t < t[i] + win))[0]
            sc = 0.5 * sh[j].mean() + 0.35 * face[j].mean() + 0.15 * min(1.0, mo[j].mean() / 0.01)
            cands.append((sc, float(t[i])))
        cands.sort(reverse=True)
        taken = []
        for sc, t0 in cands:
            if all(abs(t0 - x) >= win for _, x in taken):
                taken.append((sc, t0))
            if len(taken) >= 3:
                break
        for sc, t0 in taken:
            out.append({'start': round(t0, 3), 'end': round(t0 + win, 3), 'score': round(sc, 3), 'segment_start': s['start']})
    out.sort(key=lambda h: -h['score'])
    return out


def face_track(path, start, dur, crop=None, fps=10, max_side=480):
    """Gesichtsspur in einem Bereich (für mittigen Ausschnitt), geglättet; Werte relativ zum (zugeschnittenen) Bild"""
    frames, times, info = decode_samples(path, fps, max_side, crop=crop, start=start, dur=dur)
    det = face_detector()
    H, W = frames.shape[1:3] if len(frames) else (1, 1)
    pts = []
    for f in frames:
        fc = [z for z in det.detect(f, max_side) if z[3] > 0.04 * H]
        if fc:
            z = max(fc, key=lambda q: q[3] * q[4])
            pts.append((z[0] / W, z[1] / H, z[3] / H))
        else:
            pts.append((np.nan, np.nan, np.nan))
    arr = np.array(pts, np.float64)
    ok = ~np.isnan(arr[:, 0])
    out = {'t': [round(float(x - (start or 0)), 3) for x in times], 'found': int(ok.sum()), 'n': len(arr)}
    if ok.sum() >= 2:
        from scipy.interpolate import UnivariateSpline
        tt = np.array(out['t'])
        sm = {}
        for k, col in (('cx', 0), ('cy', 1), ('h', 2)):
            y = np.interp(tt, tt[ok], arr[ok, col])
            knots = max(4, len(tt) // 3)
            try:
                spl = UnivariateSpline(tt, y, k=3, s=len(tt) * (0.012 if col < 2 else 0.02) ** 2)
                y = spl(tt)
            except Exception:
                y = np.convolve(np.pad(y, 3, mode='edge'), np.ones(7) / 7, mode='valid')
            sm[k] = [round(float(v), 4) for v in y]
        out.update(sm)
    return out
