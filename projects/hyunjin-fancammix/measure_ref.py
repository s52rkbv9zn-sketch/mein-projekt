#!/usr/bin/env python3
"""Vorlage 14 (754f8973, 576x576, 30 fps, 621 Bilder) vermessen: je Bild Helligkeit, Farbe, Schärfe; je Szene den Farbton.

    python3 measure_ref.py [A.raw]

Liest die Vorlage als rohe Bilder (A.raw: ffmpeg -i REF -vf fps=30:start_time=0 -f rawvideo -pix_fmt bgr24 A.raw; wird
bei Bedarf aus der Vorlage erzeugt: REF=Pfad) und schreibt
  refparams.npz   L (Lab-Helligkeit, 0-255), C (Farbe, Lab-Betrag), G (Kantenstärke), gx, gy (waagerecht/senkrecht),
                  ch (Farbspanne max-min) je Bild, gemessen über die oberen 460 Zeilen (ohne Logo unten)
  ref_tables.json Farbton (mittleres a, b) je Szene, Schleier-Verläufe (weißer Schleier bei 166-172, 323 und 480)
"""
import json, os, subprocess, sys
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__)) + '/'
N = 621
RAW = sys.argv[1] if len(sys.argv) > 1 else HERE + 'A.raw'
REF = os.environ.get('REF', '/root/.claude/uploads/76d9ce0a-98dc-58e6-a780-8724a9822ba8/754f8973-v10025g50000dc5h0tfog65oq0qjtkn0.mp4')
SCENES = [('S1', 0, 22), ('S2', 22, 43), ('S3', 43, 64), ('S4a', 64, 85), ('S4b', 85, 105), ('S5', 105, 125), ('S6', 125, 146),
          ('S7', 146, 167), ('A1', 167, 185), ('A2', 185, 205), ('A3', 205, 224), ('A4', 224, 246), ('A5', 246, 265),
          ('A6', 265, 284), ('A7', 284, 304), ('A8', 304, 318), ('A9', 318, 324)]


def main():
    if not os.path.exists(RAW):
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', REF, '-vf', 'fps=30:start_time=0', '-f', 'rawvideo', '-pix_fmt', 'bgr24', RAW], check=True)
    A = np.memmap(RAW, dtype=np.uint8, mode='r', shape=(N, 576, 576, 3))
    L = np.zeros(N); C = np.zeros(N); G = np.zeros(N); GX = np.zeros(N); GY = np.zeros(N); CH = np.zeros(N)
    LAB_A = np.zeros(N); LAB_B = np.zeros(N)
    for i in range(N):
        im = np.ascontiguousarray(A[i])
        lab = cv2.cvtColor(im[:460], cv2.COLOR_BGR2LAB).astype(np.float32)
        a, b = lab[..., 1] - 128, lab[..., 2] - 128
        L[i] = lab[..., 0].mean(); C[i] = np.sqrt(a * a + b * b).mean(); LAB_A[i] = lab[..., 1].mean(); LAB_B[i] = lab[..., 2].mean()
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)[:460]
        sx, sy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
        G[i] = np.hypot(sx, sy).mean(); GX[i] = np.abs(sx).mean(); GY[i] = np.abs(sy).mean()
        f = im.astype(np.float32)
        CH[i] = (f.max(2) - f.min(2)).mean()
    np.savez(HERE + 'refparams.npz', L=L, C=C, G=G, gx=GX, gy=GY, ch=CH)
    skip = set([37, 38, 120, 121, 122, 245, 290, 291, 292, 315, 316, 317] + list(range(166, 173)))
    hue = {}
    for name, a, b in SCENES:
        idx = [i for i in range(a, b) if i not in skip and L[i] >= 8 and C[i] >= 1.5]
        if idx:
            hue[name] = [float(np.median(LAB_A[idx])), float(np.median(LAB_B[idx]))]
        else:
            hue[name] = [128.0, 128.0]
    # Schleier: Anteil Weiß je Zeile (Zeilenmittel), Grund = saubere Nachbarbilder
    def rows(i):
        g = cv2.cvtColor(np.ascontiguousarray(A[i]), cv2.COLOR_BGR2GRAY).astype(np.float32)
        return g[:, 90:470].mean(1)
    ys = np.arange(576)
    base = np.mean([rows(i) for i in (173, 174, 175)], 0)
    veil = {}
    for i in range(167, 173):
        a = np.clip((rows(i) - base) / (255 - base + 1e-3), 0, 1)
        k = np.polyfit(ys, a, 1)                      # Gerade über die Höhe: alpha(y) = k0*y + k1
        veil[str(i)] = [float(k[1]), float(k[0] * 575 + k[1])]      # alpha oben, alpha unten
    r165, r166 = rows(165), rows(166)
    a = np.clip((r166 - r165) / (255 - r165 + 1e-3), 0, 1)
    k = np.polyfit(ys[288:], a[288:], 1)
    veil['166'] = [float(k[0] * 288 + k[1]), float(k[0] * 575 + k[1])]       # untere Hälfte, oben (Zeile 288) / unten
    r322, r323 = rows(322), rows(323)
    a = np.clip((r323 - r322) / (255 - r322 + 1e-3), 0, 1)
    k = np.polyfit(ys[288:], a[288:], 1)
    veil['323'] = [float(k[0] * 288 + k[1]), float(k[0] * 575 + k[1])]
    r479, r480 = rows(479), rows(480)
    a = np.clip((r480 - r479) / (255 - r479 + 1e-3), 0, 1)
    k = np.polyfit(ys, a, 1)
    veil['480'] = [float(k[1]), float(k[0] * 575 + k[1])]
    json.dump(dict(hue=hue, veil=veil), open(HERE + 'ref_tables.json', 'w'), indent=1)
    print('Farbton je Szene:', {k: [round(x, 1) for x in v] for k, v in hue.items()})
    print('Schleier (alpha oben, unten):', {k: [round(x, 2) for x in v] for k, v in veil.items()})


if __name__ == '__main__':
    main()
