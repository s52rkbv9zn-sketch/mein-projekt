"""14 Übergänge: je 8 Bilder im 20-fps-Takt, Vorlage oben (ohne rechte 20 %), Edit darunter.
trans14.py VORLAGE EDIT OUTPREFIX [--edit-t0 SEK] [--only i,j]"""
import sys, subprocess, numpy as np, cv2, argparse
TR = [0.53, 1.20, 2.42, 3.01, 3.87, 4.33, 5.16, 5.71, 6.38, 7.60, 8.19, 8.92, 9.51, 9.91]
ap = argparse.ArgumentParser(); ap.add_argument('ref'); ap.add_argument('edit'); ap.add_argument('out')
ap.add_argument('--edit-t0', type=float, default=0.0); ap.add_argument('--only'); ap.add_argument('--h', type=int, default=170)
a = ap.parse_args()
def frames(path, crop_r, t0=0.0):
    pr = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v', '-show_entries', 'stream=width,height', '-of', 'csv=p=0', path],
                        capture_output=True, text=True).stdout.strip().split(',')
    w, h = int(pr[0]), int(pr[1]); cw = int(w * (1 - crop_r)) // 2 * 2
    H = a.h; Wd = int(round(cw / h * H)) // 2 * 2
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-vf', 'fps=60,crop=%d:%d:0:0,scale=%d:%d:flags=area' % (cw, h, Wd, H),
                          '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, Wd, 3), t0
R, _ = frames(a.ref, 0.2)
E, _ = frames(a.edit, 0.2)
sel = range(len(TR)) if not a.only else [int(x) for x in a.only.split(',')]
groups = [list(sel)[i:i + 4] for i in range(0, len(list(sel)), 4)]
for gi, grp in enumerate(groups):
    rows = []
    for i in grp:
        t = TR[i]; n0 = int(round(t * 60))
        top, bot = [], []
        for k in range(8):
            n = n0 + 3 * k
            r = R[min(n, len(R) - 1)].copy()
            ne = n - int(round(a.edit_t0 * 60))
            e = E[ne].copy() if 0 <= ne < len(E) else np.zeros_like(E[0])
            e = cv2.resize(e, (r.shape[1], r.shape[0]), interpolation=cv2.INTER_AREA)
            cv2.putText(r, '%.2f' % (n / 60), (4, 16), 0, 0.45, (0, 255, 255), 1)
            top.append(r); bot.append(e)
        rows.append(np.vstack([np.hstack(top), np.hstack(bot), np.full((6, sum(x.shape[1] for x in top), 3), 80, np.uint8)]))
    cv2.imwrite('%s_%d.jpg' % (a.out, gi), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print('%s_%d.jpg' % (a.out, gi))
