"""Bilder je Shot vorbereiten: Quelle lesen, doppelte Bilder weg, Felix verfolgen, 9:16-Ausschnitt,
Zwischenbilder (RIFE) fuer 60 fps / Zeitlupe, KI-Hochrechnen (Real-ESRGAN) auf 1080x1920.

    AI_MODELS=... python3 prep.py CACHE_ORDNER [--fast] [--only 1,5,9]

--fast: ohne KI (Lanczos, naechstes echtes Bild) fuer eine schnelle Vorschau der Ausschnitte.
Ergebnis je Shot: CACHE/S01/000.jpg ... und CACHE/S01/meta.json (Ausschnitte, Gesicht im Ausgabebild).
"""
import json, os, subprocess, sys, time
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'edit-toolkit'))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'edit-toolkit', 'ai'))
from sources import SOURCES, PATCHES, vf, path
from shots import shots, FPS
from face_track import FaceTracker, smooth_track
from dedupe import unique_indices

W_OUT, H_OUT = 1080, 1920
FACE_X = 0.425            # Gesicht waagerecht: Mitte der linken 85 % (rechts liegen die TikTok-Knoepfe)
MIN_CROP_H = 760          # hoechstens ca. 2,5-fach hochrechnen
# Gesicht von Felix je Quelle und Startzeit (Hinweis fuer die Verfolgung, gemessen mit YuNet)
HINTS = {
    ('blau', 0.30): (419, 618), ('blau', 2.00): (728, 629),
    ('handschuh', 0.90): (1080, 388), ('handschuh', 3.70): (1034, 347), ('handschuh', 2.00): (1119, 305),
    ('handschuh', 5.30): (1080, 329), ('handschuh', 0.25): (1075, 368),
    ('show', 1.69): (970, 313), ('show', 0.10): (1085, 360), ('show', 1.10): (903, 489), ('show', 3.30): (1048, 330),
    ('show', 4.60): (1101, 448), ('show', 5.50): (897, 503),
    ('silber', 0.72): (801, 579), ('silber', 3.00): (836, 497),
    ('mikro', 1.00): (448, 631), ('mikro', 2.60): (455, 584),
    ('konzert2', 10.00): (1127, 354), ('konzert2', 10.60): (1101, 395),
    ('rot', 4.25): (910, 446),
    ('boden', 10.10): (1037, 302), ('boden', 11.40): (999, 344),
}


def decode(name, t0, t1):
    W, H = (1180, 2096) if 'transpose' in vf(name) else (2096, 1180)
    r = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{max(0, t0):.3f}', '-t', f'{t1 - max(0, t0):.3f}', '-i', path(name),
                        '-vf', vf(name), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True)
    fr = np.frombuffer(r.stdout, np.uint8).reshape(-1, H, W, 3)
    times = max(0, t0) + np.arange(len(fr)) / 60.0
    return fr, times


def patch(name, img):
    for (x0, y0, x1, y1) in PATCHES.get(name, []):
        m = np.zeros(img.shape[:2], np.uint8)
        m[y0:y1, x0:x1] = 255
        img = cv2.inpaint(img, m, 5, cv2.INPAINT_TELEA)
    return img


def crop(img, x0, y0, cw, ch):
    M = np.float32([[1, 0, -x0], [0, 1, -y0]])
    return cv2.warpAffine(img, M, (cw, ch), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def to_out(c, fast):
    ch = c.shape[0]
    if fast or ch >= 1600:
        interp = cv2.INTER_AREA if ch >= H_OUT else cv2.INTER_LANCZOS4
        return cv2.resize(c, (W_OUT, H_OUT), interpolation=interp)
    from realesrgan import upscale
    f = min(0.5, 560.0 / ch)
    small = cv2.resize(c, (max(8, int(round(c.shape[1] * f))), max(8, int(round(ch * f)))), interpolation=cv2.INTER_AREA)
    big = upscale(small, denoise=0.5)
    return cv2.resize(big, (W_OUT, H_OUT), interpolation=cv2.INTER_AREA)


def prep_shot(s, out_dir, fast, ft):
    name = s['src']
    n = s['f1'] - s['f0']
    src_t = s['t'] + np.arange(n) / FPS * s['speed']
    frames, times = decode(name, src_t[0] - 0.12, src_t[-1] + 0.12)
    keep = unique_indices(list(frames))
    rf, rt = frames[keep], times[keep]
    rf = np.stack([patch(name, f) for f in rf])
    # Felix verfolgen (Hinweis = gemessene Startposition)
    from face_track import track
    hint = HINTS[(name, s['t'])]
    raw = track(list(rf), hint, tracker=ft)
    found = int(np.sum(~np.isnan(raw[:, 0])))
    fcx, fcy, fh = smooth_track(rt, raw, sigma_s=0.2)
    if np.isnan(fcx).all():
        fcx, fcy, fh = (np.full(len(rt), v, np.float32) for v in (hint[0], hint[1], 300.0))
    x0s, y0s, x1s, y1s = SOURCES[name][2]
    sw, sh = x1s - x0s, y1s - y0s
    ch = float(np.clip(np.median(fh) / s['frac'], MIN_CROP_H, sh))
    cw = ch * W_OUT / H_OUT
    if cw > sw:
        cw = sw
        ch = cw * H_OUT / W_OUT
    cw_i, ch_i = int(round(cw)), int(round(ch))
    # Ausschnitt je Ausgabebild: Gesicht auf (FACE_X, fy), im sicheren Bereich gehalten
    fx_t = np.interp(src_t, rt, fcx)
    fy_t = np.interp(src_t, rt, fcy)
    cx0 = np.clip(fx_t - FACE_X * cw, x0s, x1s - cw)
    cy0 = np.clip(fy_t - s['fy'] * ch, y0s, y1s - ch)
    os.makedirs(out_dir, exist_ok=True)
    meta = dict(src=name, crop_w=cw, crop_h=ch, found=found, real=len(rt), n=n,
                real_fps=round(float(1.0 / np.median(np.diff(rt))), 1) if len(rt) > 1 else 0,
                face=[], crop=[])
    if not fast:
        from rife import interpolate
    for j in range(n):
        st = src_t[j]
        k = int(np.searchsorted(rt, st))
        k0, k1 = max(0, k - 1), min(len(rt) - 1, k)
        if abs(rt[k0] - st) < 0.004 or fast:
            kk = k0 if abs(rt[k0] - st) <= abs(rt[k1] - st) else k1
            c = crop(rf[kk], cx0[j], cy0[j], cw_i, ch_i)
        elif abs(rt[k1] - st) < 0.004 or k0 == k1:
            c = crop(rf[k1], cx0[j], cy0[j], cw_i, ch_i)
        else:
            u = float((st - rt[k0]) / (rt[k1] - rt[k0]))
            c = interpolate(crop(rf[k0], cx0[j], cy0[j], cw_i, ch_i), crop(rf[k1], cx0[j], cy0[j], cw_i, ch_i), u)
        img = to_out(c, fast)
        cv2.imwrite(os.path.join(out_dir, f'{j:03d}.jpg'), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 96])
        sc = W_OUT / cw
        meta['face'].append([float((fx_t[j] - cx0[j]) * sc), float((fy_t[j] - cy0[j]) * sc), float(np.interp(st, rt, fh) * sc)])
        meta['crop'].append([float(cx0[j]), float(cy0[j])])
    json.dump(meta, open(os.path.join(out_dir, 'meta.json'), 'w'))
    return meta


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    cache = args[0]
    fast = '--fast' in sys.argv
    only = None
    if '--only' in sys.argv:
        only = {int(v) for v in sys.argv[sys.argv.index('--only') + 1].split(',')}
        args = [a for a in args if a != sys.argv[sys.argv.index('--only') + 1]]
    ft = FaceTracker(0.55)
    for s in shots():
        if only and s['idx'] + 1 not in only:
            continue
        d = os.path.join(cache, 'S%02d' % (s['idx'] + 1))
        if not only and os.path.exists(os.path.join(d, 'meta.json')):
            continue
        t = time.time()
        m = prep_shot(s, d, fast, ft)
        print(f"S{s['idx'] + 1:02d} {s['src']:<10} Bilder {m['n']:3d}  echt {m['real']:3d} ({m['real_fps']} fps)  Gesicht {m['found']}/{m['real']}  "
              f"Ausschnitt {m['crop_w']:.0f}x{m['crop_h']:.0f}  {time.time() - t:.0f}s", flush=True)


if __name__ == '__main__':
    main()
