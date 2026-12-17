"""Kleines Foto per KI (Real-ESRGAN) schärfer machen, bevor es als Profilbild vergrößert würde.
python3 hq_crop.py SRC.jpg OUT.jpg X Y SEITE   (Bereich X, Y, SEITE wird 2× so groß gespeichert;
der Ausschnitt in der Folienliste dann in doppelten Koordinaten, z. B. Jake: 0 0 560 → crop [0, 20, 1080])"""
import os
import sys

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'edit-toolkit', 'ai'))
import realesrgan as R  # noqa: E402

src, out, x, y, s = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:6])
im = cv2.imread(src)[y:y + s, x:x + s]
up = R.upscale(im[..., ::-1].copy(), denoise=0.5)
cv2.imwrite(out, cv2.resize(up[..., ::-1], (2 * s, 2 * s), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 96])
print('fertig', out)
