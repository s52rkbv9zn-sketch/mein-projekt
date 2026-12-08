#!/usr/bin/env python3
"""Felix-Clips (weißes Studio, Bildschirmaufnahmen 1180x2556) für die dunkle Schwarz-Weiß-Bühnen-Vorlage vorbereiten.

Je Abschnitt: Videobereich ausschneiden, doppelte Bilder der Aufnahme entfernen, auf festen Bildtakt bringen,
Felix per KI freistellen (RobustVideoMatting, zeitlich durchgehend), auf dunkle Bühne setzen
(Dunst, Gegenlicht hinter dem Oberkörper, Kantenlicht an der Silhouette), Schwarz-Weiß.
Das Sender-Logo oben rechts fällt mit dem Hintergrund weg (Alpha dort zusätzlich auf 0).

    python3 prep.py RVM.onnx QUELL_ORDNER AUSGABE_ORDNER [--natural] [NAME ...]

--natural (v4, Feedback „Felix sieht unecht aus“): weiche Grauwerte statt Kontrast-Kurve, kein heller Umriss (nur ein
schwaches, breites Kantenlicht von oben), kein eingebranntes Gegenlicht-Oval, Dunst als mehrstufiges Rauschen
(Rauchschwaden statt glatter Flecken) – Licht und Schein kommen im Edit von den Bühnenlicht-Ebenen.
"""
import os
import subprocess
import sys

import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'staredit'))

Y0, Y1 = 178, 2272            # Videobereich der Aufnahme (Zeilen), volle Breite 1180
PAD = 210                     # Bühne links/rechts verbreitern (Platz für Querformat-Ausschnitte)
LOGO = (60, 170, 740, 1150)   # Sender-Logo im Ausschnitt (y0, y1, x0, x1)

# Abschnitte ohne Bedienfeld, Spul-Anzeige und Übergänge der Aufnahme (Sekunden in der Datei)
SEGMENTS = {
    'felix_a': ('127d9c71', 0.05, 7.05),
    'felix_b': ('816651c9', 0.05, 7.10),
    'felix_c1': ('57ba0450', 0.30, 4.87),
    'felix_c2': ('57ba0450', 7.13, 8.24),
    'felix_c3': ('57ba0450', 9.18, 11.90),
}


def find(src_dir, tag):
    for f in sorted(os.listdir(src_dir)):
        if f.startswith(tag):
            return os.path.join(src_dir, f)
    raise SystemExit('Datei fehlt: ' + tag)


def unique_frames(path, t0, t1):
    """echte Einzelbilder (ohne Wiederholungen der Aufnahme) mit Zeitstempel"""
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t0 - 0.2) * 1000)
    out, last = [], None
    while True:
        ok, im = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if t < t0 - 1e-3:
            continue
        if t > t1:
            break
        c = im[Y0:Y1]
        red = ((c[..., 2] > 180) & (c[..., 1] < 80) & (c[..., 0] < 120)).sum()
        bg = cv2.cvtColor(c[:, :40], cv2.COLOR_BGR2GRAY).mean()
        if red > 50 or bg < 245:                       # Bedienelemente der Aufnahme
            continue
        small = cv2.resize(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), (118, 209), interpolation=cv2.INTER_AREA).astype(np.float32)
        if last is not None and np.abs(small - last).mean() < 0.15:
            continue
        last = small
        out.append((t, c))
    cap.release()
    return out


def resample(frames, fps):
    """fester Bildtakt: je Ausgabezeit das nächstliegende echte Bild"""
    ts = np.array([t for t, _ in frames])
    n = int(np.floor((ts[-1] - ts[0]) * fps)) + 1
    idx = [int(np.argmin(np.abs(ts - (ts[0] + k / fps)))) for k in range(n)]
    return [frames[i][1] for i in idx], idx


NATURAL = False


def smoke_field(h, w, t, seed):
    """Rauchschwaden: mehrstufiges Rauschen, langsam aufsteigend und sich verformend (0..1)"""
    from staredit import noise as nz
    f = nz.field(h, w, w * 0.22, t * 0.25, 5, seed=seed, step=8, offset=(t * w * 0.01, -t * h * 0.05))
    f = (f - f.min()) / max(1e-6, float(f.max() - f.min()))
    return f


class Stage:
    """dunkle Bühne: Dunst (langsam ziehend), Boden-Nebel, Gegenlicht hinter dem Oberkörper"""

    def __init__(self, w, h, seed):
        self.seed = seed
        self.w, self.h = w, h
        rng = np.random.default_rng(seed)
        self.sw, self.sh = w // 16, h // 16
        self.fields = [cv2.GaussianBlur(rng.random((self.sh * 2, self.sw), np.float32), (0, 0), 5) for _ in range(6)]
        for f in self.fields:
            f -= f.min()
            f /= max(1e-6, f.max())
        yy = np.linspace(0, 1, self.sh, dtype=np.float32)[:, None]
        self.floor = np.clip((yy - 0.72) / 0.28, 0, 1) ** 1.5
        self.cx = None

    def frame(self, k, fps, alpha):
        t = k / fps
        if NATURAL:                                            # Rauch statt Flecken, kein Oval
            sm = smoke_field(self.sh, self.sw, t, self.seed)
            bg = 0.018 + 0.05 * sm ** 2.2 + self.floor * (0.05 + 0.16 * sm ** 1.5)
            return cv2.resize(bg, (self.w, self.h), interpolation=cv2.INTER_CUBIC)
        ph = t * 0.35
        i = int(ph) % len(self.fields)
        j = (i + 1) % len(self.fields)
        f = ph - int(ph)
        sh = self.sh
        off = int((t * 18) % sh)                               # Dunst steigt langsam
        haze = (1 - f) * self.fields[i][off:off + sh] + f * self.fields[j][off:off + sh]
        bg = 0.035 + 0.07 * haze ** 2 + self.floor * (0.10 + 0.22 * haze)
        # Gegenlicht: hinter dem Oberkörper, Lage weich nachgeführt
        a = cv2.resize(alpha, (self.sw, self.sh), interpolation=cv2.INTER_AREA)
        ys, xs = np.nonzero(a > 0.5)
        if len(xs):
            top = ys.min()
            cx, cy = xs.mean(), top + 0.22 * (ys.max() - top)
            if self.cx is None:
                self.cx, self.cy = cx, cy
            self.cx += 0.15 * (cx - self.cx)
            self.cy += 0.15 * (cy - self.cy)
        if self.cx is not None:
            gx, gy = np.meshgrid(np.arange(self.sw, dtype=np.float32), np.arange(self.sh, dtype=np.float32))
            r2 = ((gx - self.cx) / (self.sw * 0.30)) ** 2 + ((gy - self.cy) / (self.sh * 0.20)) ** 2
            bg = bg + 0.30 * np.exp(-r2) * (0.8 + 0.4 * haze)
        return cv2.resize(bg, (self.w, self.h), interpolation=cv2.INTER_CUBIC)


def to_bw(rgb):
    """Schwarz-Weiß mit kräftigem Kontrast (Lichter offen, Schwarz satt); natürlich: nur leichte Kurve, Haut behält
    ihre Zwischentöne (die Studio-Haut liegt sehr hell, deshalb Lichter etwas zurücknehmen)"""
    g = rgb[..., 0] * 0.30 + rgb[..., 1] * 0.59 + rgb[..., 2] * 0.11
    g = np.clip(g, 0, 1)
    if NATURAL:
        g = np.power(g, 1.12) * 0.97
        return np.clip(g + 0.05 * np.sin(np.pi * (g - 0.5)) * g * (1 - g) * 4, 0, 1)
    return np.clip(g + 0.18 * np.sin(np.pi * (g - 0.5)) * g * (1 - g) * 4, 0, 1)


def process(sess, src, t0, t1, out, seed):
    frames = unique_frames(src, t0, t1)
    ts = np.array([t for t, _ in frames])
    step = np.median(np.diff(ts))
    fps = 60 if step < 0.025 else 30
    imgs, _ = resample(frames, fps)
    h, w = imgs[0].shape[:2]
    W = w + 2 * PAD
    enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'gray', '-s', f'{W}x{h}', '-r', str(fps),
                            '-i', '-', '-c:v', 'libx264', '-preset', 'slow', '-crf', '12', '-pix_fmt', 'yuv420p', out],
                           stdin=subprocess.PIPE)
    stage = Stage(W, h, seed)
    rec = [np.zeros((1, 1, 1, 1), np.float32)] * 4
    ratio = np.array([0.3], np.float32)
    first = True
    for k, im in enumerate(imgs):
        src_t = (cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255).transpose(2, 0, 1)[None]
        for _ in range(3 if first else 1):
            fgr, pha, *rec = sess.run(None, {'src': src_t, 'r1i': rec[0], 'r2i': rec[1], 'r3i': rec[2], 'r4i': rec[3],
                                             'downsample_ratio': ratio})
        first = False
        a = pha[0, 0].astype(np.float32)
        a[LOGO[0]:LOGO[1], LOGO[2]:LOGO[3]] = 0
        a = np.where(a < 0.04, 0, a)
        fg = to_bw(fgr[0].transpose(1, 2, 0))
        # Kantenlicht wie Gegenlicht von oben: weich, oben/seitlich stärker als unten (kein gleichmäßiger Umriss)
        ab = cv2.GaussianBlur(a, (0, 0), 11)
        gx, gy = cv2.Sobel(ab, cv2.CV_32F, 1, 0, ksize=5), cv2.Sobel(ab, cv2.CV_32F, 0, 1, ksize=5)
        ny = gy / (np.sqrt(gx * gx + gy * gy) + 1e-4)
        weight = 0.25 + 0.75 * np.clip(ny, 0, 1) + 0.25 * (1 - np.abs(ny))
        rim = np.clip(a - ab, 0, 1) * 1.5 * cv2.GaussianBlur(weight, (0, 0), 3)
        if NATURAL:                                    # breit und schwach, nur von oben: kein Aufkleber-Umriss
            ab2 = cv2.GaussianBlur(a, (0, 0), 26)
            rim = np.clip(a - ab2, 0, 1) * np.clip(ny, 0, 1) ** 1.5
            fg = np.clip(fg + rim * fg * 0.35, 0, 1)
        else:
            fg = np.clip(fg + rim * 0.5, 0, 1)
        A = np.zeros((h, W), np.float32)
        F = np.zeros((h, W), np.float32)
        A[:, PAD:PAD + w] = a
        F[:, PAD:PAD + w] = fg
        bg = stage.frame(k, fps, A)
        o = bg * (1 - A) + F * A
        enc.stdin.write((np.clip(o, 0, 1) * 255 + 0.5).astype(np.uint8).tobytes())
    enc.stdin.close()
    enc.wait()
    return fps, len(imgs), step


def main():
    global NATURAL
    args = [a for a in sys.argv[1:] if a != '--natural']
    NATURAL = '--natural' in sys.argv
    model, src_dir, out_dir = args[:3]
    names = args[3:] or list(SEGMENTS)
    os.makedirs(out_dir, exist_ok=True)
    so = ort.SessionOptions()
    so.intra_op_num_threads = os.cpu_count() or 4
    sess = ort.InferenceSession(model, so, providers=['CPUExecutionProvider'])
    for i, n in enumerate(names):
        tag, t0, t1 = SEGMENTS[n]
        fps, cnt, step = process(sess, find(src_dir, tag), t0, t1, os.path.join(out_dir, n + '.mp4'), 7 + i)
        print(n, f'{cnt} Bilder, {fps} fps (Abstand echter Bilder {step * 1000:.1f} ms)', flush=True)


if __name__ == '__main__':
    main()
