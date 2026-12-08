#!/usr/bin/env python3
"""30-fps-Clips per KI-Zwischenbild (RIFE v4.6) auf 60 fps bringen (die Vorlage ist echtes 60 fps), mit --factor 4
auf 120 fps (Zeitlupe 0,5x bei 60 fps Ausgabe: jedes Ausgabebild ein eigenes Bild). Zwischenbilder immer aus den
echten Nachbarbildern (t = 1/f, 2/f, ...), nie aus erfundenen.
Bewegungsfeld auf halber Größe, Zwischenbild auf voller Größe (rife.flow_mask + rife.apply_flow).

    AI_MODELS=… python3 interp60.py EIN.mp4 AUS.mp4 [--factor 4] [--only 1.2-1.6,3.0-3.4]

--only: nur in diesen Abschnitten (Sekunden) Zwischenbilder rechnen, sonst das Bild wiederholen (gleiche Länge und
Zeitachse wie der ganze Clip, viel schneller, wenn nur Teile ins Edit kommen).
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
    f = int(sys.argv[sys.argv.index('--factor') + 1]) if '--factor' in sys.argv else 2
    fps0 = cv2.VideoCapture(src).get(cv2.CAP_PROP_FPS)
    fps = int(round(fps0)) * f
    only = None
    if '--only' in sys.argv:
        only = [tuple(float(x) for x in w.split('-')) for w in sys.argv[sys.argv.index('--only') + 1].split(',')]
    cap = cv2.VideoCapture(src)
    W, H = int(cap.get(3)), int(cap.get(4))
    cap.release()
    enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', str(fps),
                            '-i', '-', '-c:v', 'libx264', '-preset', 'slow', '-crf', '12', '-pix_fmt', 'yuv420p', out],
                           stdin=subprocess.PIPE)
    prev = None
    n = 0
    for i, im in enumerate(frames(src)):
        t = (i - 1) / fps0
        if prev is not None and only is not None and not any(a0 - 0.05 <= t <= a1 + 0.05 for a0, a1 in only):
            for _ in range(f):
                enc.stdin.write(prev.tobytes())
            n += f
        elif prev is not None:
            a = cv2.resize(prev, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
            b = cv2.resize(im, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
            enc.stdin.write(prev.tobytes())
            for k in range(1, f):
                fl, m = rife.flow_mask(a[..., ::-1].copy(), b[..., ::-1].copy(), k / float(f))
                enc.stdin.write(rife.apply_flow(prev, im, fl, m).tobytes())
            n += f
        prev = im
    for _ in range(f):
        enc.stdin.write(prev.tobytes())             # Länge bleibt gleich (letztes Bild wiederholt)
    enc.stdin.close()
    enc.wait()
    print(os.path.basename(out), n + f, 'Bilder (%d fps)' % fps, flush=True)


if __name__ == '__main__':
    main()
