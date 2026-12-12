"""stills17.py VIDEO OUT.jpg [V16.mp4] : Standbilder 0,3 / 3,0 / 6,0 / 6,2 / 7,0 / 8,0 s, je links das ganze Bild (halbe Größe,
Kästen = Ausschnitte), rechts zwei Körperkanten bei 200 % (nächste Nachbarn, keine Glättung). Mit V16: Ausschnitte v16 | v17."""
import sys
import subprocess
import numpy as np
import cv2

W, H = 1672, 1080
CW, CH = 210, 135
CROPS = {0.3: [(440, 600), (540, 760)], 3.0: [(930, 480), (60, 40)], 6.0: [(470, 800), (1010, 520)],
         6.2: [(380, 700), (960, 150)], 7.0: [(360, 680), (800, 560)], 8.0: [(405, 462), (420, 880)]}


def grab(p, t):
    b = subprocess.run(['ffmpeg', '-v', 'error', '-ss', '%.4f' % (t + 0.5 / 60), '-i', p, '-frames:v', '1', '-f', 'rawvideo',
                        '-pix_fmt', 'gray', '-'], capture_output=True).stdout
    return np.frombuffer(b, np.uint8).reshape(H, W)


def main():
    vid, out = sys.argv[1], sys.argv[2]
    v16 = sys.argv[3] if len(sys.argv) > 3 else None
    rows = []
    for t, cs in CROPS.items():
        im = grab(vid, t)
        full = cv2.cvtColor(cv2.resize(im, (W // 2, H // 2), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
        tiles = []
        for i, (x, y) in enumerate(cs):
            cv2.rectangle(full, (x // 2, y // 2), ((x + CW) // 2, (y + CH) // 2), (0, 0, 255), 1)
            cv2.putText(full, str(i + 1), (x // 2 + 3, y // 2 + 14), 0, 0.45, (0, 0, 255), 1)
            z = cv2.resize(im[y:y + CH, x:x + CW], (CW * 2, CH * 2), interpolation=cv2.INTER_NEAREST)
            z = cv2.cvtColor(z, cv2.COLOR_GRAY2BGR)
            if v16:
                z0 = cv2.cvtColor(cv2.resize(grab(v16, t)[y:y + CH, x:x + CW], (CW * 2, CH * 2), interpolation=cv2.INTER_NEAREST),
                                  cv2.COLOR_GRAY2BGR)
                cv2.putText(z0, 'v16', (6, 18), 0, 0.55, (0, 200, 255), 1)
                z = np.hstack([z0, np.full((CH * 2, 4, 3), 90, np.uint8), z])
            cv2.putText(z, '%d  200 %%' % (i + 1), (z.shape[1] - 110, 18), 0, 0.55, (0, 0, 255), 1)
            tiles.append(z)
        right = np.vstack([tiles[0], np.full((H // 2 - 2 * CH * 2, tiles[0].shape[1], 3), 40, np.uint8), tiles[1]])
        cv2.putText(full, '%.1f s' % t, (10, 28), 0, 0.9, (0, 255, 0), 2)
        rows.append(np.hstack([full, np.full((H // 2, 6, 3), 40, np.uint8), right]))
        rows.append(np.full((6, rows[-1].shape[1], 3), 40, np.uint8))
    cv2.imwrite(out, np.vstack(rows[:-1]), [cv2.IMWRITE_JPEG_QUALITY, 90])


if __name__ == '__main__':
    main()
