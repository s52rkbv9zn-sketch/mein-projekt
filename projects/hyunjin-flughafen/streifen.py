"""Streifen je Schnitt: oben Vorlage, unten Edit, Bilder c-3 .. c+4. Aufruf: streifen.py REF EDIT OUT.jpg c1,c2,..."""
import subprocess, sys
import numpy as np, cv2
S = 150


def frames(path, n_max):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-vf', 'fps=30,scale=%d:%d' % (S, S), '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'],
                         capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, S, S, 3)[:n_max]


ref, ed = frames(sys.argv[1], 10000), frames(sys.argv[2], 10000)
rows = []
for c in [int(x) for x in sys.argv[4].split(',')]:
    for src in (ref, ed):
        r = []
        for k in range(c - 3, c + 5):
            im = src[k].copy() if 0 <= k < len(src) else np.zeros((S, S, 3), np.uint8)
            cv2.putText(im, str(k), (3, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            r.append(im)
        rows.append(np.hstack(r))
    rows.append(np.zeros((6, rows[-1].shape[1], 3), np.uint8))
cv2.imwrite(sys.argv[3], np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
