#!/usr/bin/env python3
"""Vorlage (TikTok-Bildschirmaufnahme 1180x770, 60 fps) für die Messung säubern: schwarze Ränder oben/unten weg,
TikTok-Bedienelemente rechts (Kommentar, Profilbild, Plus, Herz, Like-Zahl) an festen Stellen wegrechnen.
Die Vorlage wird nur gemessen und zum Vergleich gezeigt; ins Edit kommt von ihr nur der Ton.

    python3 clean_ref.py VORLAGE.mov AUSGABE.mp4
"""
import subprocess
import sys

import cv2
import numpy as np

Y0, Y1, W = 6, 768, 1180          # Videobereich (Zeilen 6..767)


def ui_mask():
    m = np.zeros((Y1 - Y0, W), np.uint8)
    for cx, cy, r in ((1088, 230, 58), (1088, 413, 70), (1088, 477, 37)):      # Kommentar, Profilbild, Plus
        cv2.circle(m, (cx, cy - Y0), r, 255, -1)
    cv2.rectangle(m, (1036, 582 - Y0), (1142, 672 - Y0), 255, -1)                # Herz
    cv2.rectangle(m, (1010, 678 - Y0), (1168, 718 - Y0), 255, -1)                # Like-Zahl
    return cv2.dilate(m, np.ones((7, 7), np.uint8))


def main():
    src, out = sys.argv[1:3]
    h = Y1 - Y0
    m = ui_mask()
    dec = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', src, '-vf', f'fps=60,crop={W}:{h}:0:{Y0}', '-f', 'rawvideo',
                            '-pix_fmt', 'bgr24', '-'], stdout=subprocess.PIPE)
    enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{h}', '-r', '60',
                            '-i', '-', '-i', src, '-map', '0:v', '-map', '1:a', '-c:v', 'libx264', '-crf', '12', '-preset', 'slow',
                            '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '256k', '-shortest', out], stdin=subprocess.PIPE)
    n = 0
    sz = W * h * 3
    while True:
        buf = dec.stdout.read(sz)
        if len(buf) < sz:
            break
        im = np.frombuffer(buf, np.uint8).reshape(h, W, 3)
        enc.stdin.write(cv2.inpaint(im, m, 6, cv2.INPAINT_TELEA).tobytes())
        n += 1
    enc.stdin.close()
    enc.wait()
    print(n, 'Bilder')


if __name__ == '__main__':
    main()
