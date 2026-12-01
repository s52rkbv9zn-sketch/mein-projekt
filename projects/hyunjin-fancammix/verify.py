#!/usr/bin/env python3
"""Prüfung des fertigen Edits gegen die Vorlage (gleiche Messung für beide):
  - Helligkeit L, Farbe C, Schärfe G je Bild (obere 460 Zeilen der 576er Fassung) -> Abweichung je Szene
  - größte Bildänderung an jedem Schnitt (Vorlage / Edit)
  - Wechsel-Unruhe der Bildänderung je Szene (Ruckeln)
  - Gesicht: waagerechte Mitte, Höhe, Größe (YuNet) je Szene
  - Streifen "Vorlage oben / Edit unten" an allen Schnitten und Sonder-Übergängen
    python3 verify.py EDIT.mp4 A.raw [Ausgabeordner]
"""
import os, sys, subprocess
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__)) + '/'
sys.path.insert(0, os.path.join(HERE, '..', '..', 'edit-toolkit'))
from render import SCENES, L_R, C_R, G_R, LOOP_OFF, N_TOTAL

EDIT = sys.argv[1]
RAW = sys.argv[2]
OUTD = (sys.argv[3] if len(sys.argv) > 3 else '/tmp/verify/')
os.makedirs(OUTD, exist_ok=True)
A = np.memmap(RAW, dtype=np.uint8, mode='r', shape=(621, 576, 576, 3))

# --- Edit als 576er Bilder laden
r = subprocess.run(['ffmpeg', '-v', 'error', '-i', EDIT, '-vf', 'fps=30:start_time=0,scale=576:576:flags=area', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'],
                   capture_output=True).stdout
n = len(r) // (576 * 576 * 3)
E = np.frombuffer(r, np.uint8)[:n * 576 * 576 * 3].reshape(n, 576, 576, 3)
print('Edit: %d Bilder (Vorlage-Teil 0-%d)' % (n, N_TOTAL - 1))


def meas(im):
    lab = cv2.cvtColor(np.ascontiguousarray(im[:460]), cv2.COLOR_BGR2LAB).astype(np.float32)
    a, b = lab[..., 1] - 128, lab[..., 2] - 128
    g = cv2.cvtColor(np.ascontiguousarray(im), cv2.COLOR_BGR2GRAY).astype(np.float32)[:460]
    return lab[..., 0].mean(), np.sqrt(a * a + b * b).mean(), np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)).mean()


M = np.array([meas(E[i]) for i in range(min(n, N_TOTAL))])
print('\nSzene   Helligkeit L: Vorlage/Edit (Abw.)   Farbe C: Vorlage/Edit   Schärfe G (Median, Vorlage/Edit)')
for name, a, b, *_ in SCENES:
    ii = [i for i in range(a, b) if i < len(M)]
    print('%-4s    L %5.1f / %5.1f (%+5.1f)         C %4.1f / %4.1f        G %4.1f / %4.1f' % (
        name, np.median(L_R[ii]), np.median(M[ii, 0]), np.median(M[ii, 0] - L_R[ii]), np.median(C_R[ii]), np.median(M[ii, 1]),
        np.median(G_R[ii]), np.median(M[ii, 2])))
big = [(i, round(float(L_R[i]), 1), round(float(M[i, 0]), 1)) for i in range(min(n, N_TOTAL)) if abs(M[i, 0] - L_R[i]) > 20]
print('\nBilder mit Helligkeitsabweichung über 20 (Bild, Vorlage, Edit):', big)
print('Mittlere |Abweichung L|: %.1f' % np.abs(M[:, 0] - L_R[:len(M)]).mean())

# --- größte Bildänderung an den Schnitten
cuts = [s[1] for s in SCENES[1:]]


def d(imgs, i):
    a = cv2.resize(cv2.cvtColor(np.ascontiguousarray(imgs[i - 1]), cv2.COLOR_BGR2GRAY), (96, 96), interpolation=cv2.INTER_AREA).astype(np.float32)
    b = cv2.resize(cv2.cvtColor(np.ascontiguousarray(imgs[i]), cv2.COLOR_BGR2GRAY), (96, 96), interpolation=cv2.INTER_AREA).astype(np.float32)
    return float(np.abs(a - b).mean())


print('\nBildänderung am Schnitt (mittlere Grauwert-Änderung zum Vorbild-Bild): Bild: Vorlage / Edit')
print('  ' + '  '.join('%d: %.0f/%.0f' % (c, d(A, c), d(E, c)) for c in cuts))

# --- Wechsel-Unruhe je Szene (Ruckeln): Mittelwert |Δd| / d über scharfe Bilder
print('\nWechsel-Unruhe je Szene (Vorlage / Edit):')
out = []
for name, a, b, *_ in SCENES:
    def unruhe(imgs):
        ds = np.array([d(imgs, i) for i in range(a + 2, b - 1)])
        return float(np.abs(np.diff(ds)).mean() / max(ds.mean(), 1e-3)) if len(ds) > 3 else float('nan')
    out.append('%s %.2f/%.2f' % (name, unruhe(A), unruhe(E)))
print('  ' + '   '.join(out))

# --- Gesicht
from face_track import FaceTracker
ft = FaceTracker(score=0.45)
print('\nGesicht im Edit je Szene: x (Soll 0,50), y (Ziel Vorlage), Höhe (Ziel Vorlage), Treffer')
for name, a, b, f_t, yf, _ in SCENES:
    res = []
    for i in range(a, min(b, len(E))):
        if i in (204, 205):
            continue
        det = [z for z in ft.detect(cv2.cvtColor(np.ascontiguousarray(E[i]), cv2.COLOR_BGR2RGB), max_side=576) if z[4] >= 0.5 and z[2] > 20]
        if det:
            z = max(det, key=lambda q: q[3] * q[4])
            res.append((z[0] / 576, z[1] / 576, z[3] / 576))
    if res:
        m = np.median(np.array(res), 0)
        sx = np.abs(np.array(res)[:, 0] - 0.5).max()
        print('  %-4s x %.2f (max Abw. %.2f)  y %.2f (Ziel %.2f)  h %.2f (Ziel %.2f)  Treffer %d/%d' % (name, m[0], sx, m[1], yf, m[2], f_t, len(res), b - a))
    else:
        print('  %-4s kein Gesicht erkannt (Schwarz-Weiß/dunkel)' % name)


# --- Streifen
def strip(frames_a, frames_e, ids, path, tw=150):
    top = np.hstack([cv2.resize(np.ascontiguousarray(frames_a[i]), (tw, tw), interpolation=cv2.INTER_AREA) if i < len(frames_a) else np.zeros((tw, tw, 3), np.uint8) for i in ids])
    bot = np.hstack([cv2.resize(np.ascontiguousarray(frames_e[i]), (tw, tw), interpolation=cv2.INTER_AREA) if i < len(frames_e) else np.zeros((tw, tw, 3), np.uint8) for i in ids])
    img = np.vstack([top, bot])
    for j, i in enumerate(ids):
        cv2.putText(img, str(i), (j * tw + 3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
    return img


groups = {
    'schnitte_a': [22, 43, 64, 85, 105, 125, 146],
    'schnitte_b': [167, 185, 205, 224, 246, 265, 284, 304, 318],
    'sonder': [37, 120, 166, 204, 290, 315, 323, 480],
}
for gname, cs in groups.items():
    rows = []
    for c in cs:
        ids = list(range(c - 2, c + 5))
        rows.append(strip(A, E, ids, None))
    cv2.imwrite(OUTD + gname + '.jpg', np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print('Streifen:', OUTD + gname + '.jpg', np.vstack(rows).shape)
# Schluss: 478-500 und Schleife (Bild 324-327 gegen 167-170)
cv2.imwrite(OUTD + 'ende.jpg', np.vstack([strip(A, E, list(range(478, 486)), None), strip(A, E, list(range(486, 500, 2)) + [500], None)]), [cv2.IMWRITE_JPEG_QUALITY, 88])
same = np.mean([np.abs(E[i].astype(np.int16) - E[i + LOOP_OFF].astype(np.int16)).mean() for i in range(167, 323)])
print('\nSchleife: mittlere Abweichung Bild i gegen i+%d (soll ~0): %.3f' % (LOOP_OFF, same))
