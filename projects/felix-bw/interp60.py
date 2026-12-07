#!/usr/bin/env python3
"""30-fps-Clips per KI-Zwischenbild (RIFE v4.6) auf 60 fps bringen (die Vorlage ist echtes 60 fps).
Bewegungsfeld auf halber Größe, Zwischenbild auf voller Größe (rife.flow_mask + rife.apply_flow).

    AI_MODELS=… python3 interp60.py EIN.mp4 AUS.mp4
"""
import os
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'edit-toolkit', 'ai'))
import rife  # noqa: E402


def frames(path):
    cap = cv2.VideoCapture(path)
    while True:
        ok, im = cap.read()
        if not ok:
            break
        yield im


def main():
    src, out = sys.argv[1:3]
    cap = cv2.VideoCapture(src)
    W, H = int(cap.get(3)), int(cap.get(4))
    cap.release()
    enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', '60',
                            '-i', '-', '-c:v', 'libx264', '-preset', 'slow', '-crf', '12', '-pix_fmt', 'yuv420p', out],
                           stdin=subprocess.PIPE)
    prev = None
    n = 0
    for im in frames(src):
        if prev is not None:
            a = cv2.resize(prev, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
            b = cv2.resize(im, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
            fl, m = rife.flow_mask(a[..., ::-1].copy(), b[..., ::-1].copy(), 0.5)
            mid = rife.apply_flow(prev, im, fl, m)
            enc.stdin.write(prev.tobytes())
            enc.stdin.write(mid.tobytes())
            n += 2
        prev = im
    enc.stdin.write(prev.tobytes())
    enc.stdin.write(prev.tobytes())                 # Länge bleibt gleich (letztes Bild zweimal)
    enc.stdin.close()
    enc.wait()
    print(os.path.basename(out), n + 2, 'Bilder (60 fps)')


if __name__ == '__main__':
    main()
