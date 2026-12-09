"""Hartes Schwarz-Weiss-Edit rendern (1080x1920, 60 fps, H.264 >= 15 Mbit/s, AAC).

    python3 render.py CACHE_ORDNER SONG.mp4 OUT.mp4 [--workers 3] [--frames 0-120] [--png ORDNER]

Je Bild: vorbereitetes Bild (prep.py) -> Kamera (Grundzoom, Zoom-Punch mit Drehung und Bewegungsunschaerfe)
-> S/W-Look (Kanalmischung je Shot, Schwarz/Weiss-Punkt je Shot, Kurve, Klarheit, Schaerfe)
-> Effekte auf den Schlaegen (Weiss-Blitz, Glitch, Lens Flare / Strahlen, Glitzer) -> Korn, Vignette.
"""
import json, os, subprocess, sys
from multiprocessing import Pool
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from shots import shots, FPS, DUR

W, H = 1080, 1920
SHOTS = shots()
N_TOTAL = SHOTS[-1]['f1']

# ---------------------------------------------------------------- Werte
PUNCH = dict(punch=(0.14, 0.0), rot=(0.12, 2.6))      # Zoom-Staerke, Drehung (Grad)
PUNCH_T = 0.26                                          # Abklingzeit (s)
FLASH_WHITE = 2                                         # Bilder komplett weiss (60 fps)
FLASH_FADE = 2                                          # danach ausblenden
GLITCH_N = 3                                            # Bilder mit Zeilen-/Block-Versatz
FLARE_T = 0.40
SPARK_T = 0.45
# Kanalmischung je Quelle (rote Hintergruende dunkel, Haut hell)
MIX = {'handschuh': (0.25, 0.60, 0.15), 'konzert2': (0.25, 0.60, 0.15), 'rot': (0.22, 0.65, 0.13),
       'show': (0.35, 0.50, 0.15), 'boden': (0.30, 0.55, 0.15)}
MIX_DEFAULT = (0.40, 0.45, 0.15)


def ease_out(x):
    x = np.clip(x, 0.0, 1.0)
    return 1 - (1 - x) ** 3


def shot_of(f):
    for s in SHOTS:
        if s['f0'] <= f < s['f1']:
            return s
    return SHOTS[-1]


# ---------------------------------------------------------------- Kamera
def cam_params(s, j):
    """Zoom und Drehung zur Zeit j/60 im Shot: Grundbewegung + Punch"""
    n = s['f1'] - s['f0']
    u = j / max(1, n - 1)
    push = s.get('push', 0.035)
    z = 1.0 + push * u
    rot = 0.0
    for fx in s['fx']:
        if fx in PUNCH:
            a, r = PUNCH[fx]
            d = 1 - ease_out(j / FPS / PUNCH_T)
            z *= 1 + a * d
            sign = -1 if s['idx'] % 2 else 1
            rot += sign * r * d
    return z, rot


def cover_scale(z, rot_deg):
    """Mindestzoom, damit bei Drehung keine Raender sichtbar werden"""
    t = np.radians(abs(rot_deg))
    return max(z, np.cos(t) + (H / W) * np.sin(t) + 0.002)


def warp(img, z, rot, center):
    zmin = cover_scale(1.0, rot)
    z = max(z, zmin)
    M = cv2.getRotationMatrix2D((W / 2, H / 2), rot, z)
    # Zoom um das Gesicht: Gesicht bleibt an seiner Stelle, soweit das Bild bedeckt bleibt
    cx, cy = center
    shift = (1 - z) * (np.array([cx, cy]) - np.array([W / 2, H / 2]))
    lim = (z - zmin) * np.array([W / 2, H / 2])
    M[:, 2] += np.clip(shift, -lim, lim)
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def camera(img, s, j, face):
    z1, r1 = cam_params(s, j)
    z0, r0 = cam_params(s, j - 0.5) if j > 0 else (z1, r1)
    fast = abs(z1 - z0) > 0.004 or abs(r1 - r0) > 0.15
    if not fast:
        return warp(img, z1, r1, face)
    # Bewegungsunschaerfe nur bei schnellen Bewegungen (Punch)
    acc = np.zeros((H, W, 3), np.float32)
    k = 6
    for i in range(k):
        u = i / (k - 1)
        acc += warp(img, z0 + (z1 - z0) * u, r0 + (r1 - r0) * u, face)
    return (acc / k).astype(np.uint8)


# ---------------------------------------------------------------- Look
def shot_levels(cache, s):
    """Schwarz-/Weiss-Punkt je Shot (nicht je Bild, sonst flackert es)"""
    d = os.path.join(cache, 'S%02d' % (s['idx'] + 1))
    n = s['f1'] - s['f0']
    mix = np.array(MIX.get(s['src'], MIX_DEFAULT), np.float32)
    vals = []
    for j in np.linspace(0, n - 1, min(n, 8)).astype(int):
        im = cv2.cvtColor(cv2.imread(os.path.join(d, '%03d.jpg' % j)), cv2.COLOR_BGR2RGB)
        g = cv2.resize(im, (270, 480), interpolation=cv2.INTER_AREA).astype(np.float32) @ mix
        vals.append(g.ravel())
    v = np.concatenate(vals)
    return float(np.percentile(v, 6)), float(np.percentile(v, 99.5))


def look(img, s, lv):
    mix = np.array(MIX.get(s['src'], MIX_DEFAULT), np.float32)
    g = img.astype(np.float32) @ mix / 255.0
    lo, hi = lv[0] / 255.0, lv[1] / 255.0
    x = np.clip((g - lo) / max(0.05, hi - lo), 0, 1.15)
    # Klarheit (lokaler Kontrast) und Schaerfe
    big = cv2.GaussianBlur(x, (0, 0), 24)
    x = x + 0.28 * (x - big)
    sm = cv2.GaussianBlur(x, (0, 0), 1.0)
    x = x + 0.30 * (x - sm)
    x = np.clip(x, 0, 1.2)
    # harte Kurve: tiefes Schwarz, ausgebrannte Lichter
    x = np.clip(x, 0, 1) ** 1.12
    sc = x * x * (3 - 2 * x)
    x = 0.65 * sc + 0.35 * x
    x = np.clip((x - 0.04) / 0.90, 0, 1)
    return x


def vignette():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.sqrt(((xx - W / 2) / (W * 0.75)) ** 2 + ((yy - H * 0.42) / (H * 0.72)) ** 2)
    return np.clip(1.0 - 0.45 * np.clip(r - 0.45, 0, None) ** 1.6, 0.55, 1.0).astype(np.float32)


VIG = None


# ---------------------------------------------------------------- Effekte
def glitch(x, k, seed):
    """Zeilen- und Block-Versatz, nimmt ueber GLITCH_N Bilder ab"""
    rng = np.random.default_rng(seed * 97 + k)
    amp = [1.0, 0.7, 0.4, 0.2][min(k, 3)]
    out = x.copy()
    for _ in range(int(10 * amp) + 3):
        y0 = int(rng.integers(0, H - 20))
        h = int(rng.integers(6, int(30 + 140 * amp)))
        dx = int(rng.choice([-1, 1]) * rng.integers(20, int(40 + 200 * amp)))
        out[y0:y0 + h] = np.roll(x[y0:y0 + h], dx, axis=1)
    for _ in range(int(5 * amp) + 1):
        bw, bh = int(rng.integers(80, 360)), int(rng.integers(30, 160))
        x0, y0 = int(rng.integers(0, W - bw)), int(rng.integers(0, H - bh))
        sx, sy = int(rng.integers(-120, 120)), int(rng.integers(-40, 40))
        xs, ys = np.clip(x0 + sx, 0, W - bw), np.clip(y0 + sy, 0, H - bh)
        out[y0:y0 + bh, x0:x0 + bw] = x[ys:ys + bh, xs:xs + bw] * (1.0 + 0.25 * amp)
    if k == 0:                       # Riss: untere Bildhaelfte verschoben
        y = int(rng.integers(H // 3, 2 * H // 3))
        out[y:] = np.roll(out[y:], int(rng.integers(30, 90)) * (1 if seed % 2 else -1), axis=1)
    # feine Zeilen (Scanlines) im Glitch-Bild
    out[::3] *= 0.85
    return out


def find_lights(x, n=3, min_dist=120):
    """Helle Lichtquellen (Scheinwerfer, Lampen) im Hintergrund: kleine, sehr helle Flecken"""
    sm = cv2.resize(x, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    sm = cv2.GaussianBlur(sm, (0, 0), 2)
    pts = []
    work = sm.copy()
    for _ in range(n):
        y, xx = np.unravel_index(np.argmax(work), work.shape)
        if work[y, xx] < 0.80:
            break
        pts.append((xx * 4 + 2, y * 4 + 2, float(work[y, xx])))
        cv2.circle(work, (int(xx), int(y)), min_dist // 4, 0, -1)
    return pts


def flare(x, pts, amt):
    """Lens Flare: harter Kern, waagerechter Streifen, 6 Strahlen, kurz auf dem Schlag"""
    if amt <= 0.01 or not pts:
        return x
    add = np.zeros_like(x)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    for (px, py, v) in pts:
        dx, dy = xx - px, yy - py
        r = np.sqrt(dx * dx + dy * dy) + 1e-3
        core = np.exp(-(r / 26.0) ** 2) * 1.2 + np.exp(-(r / 90.0) ** 2) * 0.25
        streak = np.exp(-(dy / 4.0) ** 2) * np.exp(-np.abs(dx) / 520.0) * 0.9
        ang = np.arctan2(dy, dx)
        spikes = (np.abs(np.cos(3 * ang)) ** 60) * np.exp(-r / 380.0) * 0.8
        add += (core + streak + spikes) * v
    return x + add * amt


def sparkle_points(x, face, n=4):
    """Einzelne Glanzpunkte (Ohrring, Kette, Augenlicht) in der Naehe des Gesichts/Oberkoerpers"""
    fx, fy, fh = face
    y0, y1 = int(max(80, fy - 0.8 * fh)), int(min(H * 0.78, fy + 2.2 * fh))
    x0, x1 = int(max(80, fx - 1.4 * fh)), int(min(W * 0.82, fx + 1.4 * fh))
    roi = x[y0:y1, x0:x1]
    if roi.size == 0:
        return []
    hp = roi - cv2.GaussianBlur(roi, (0, 0), 6)       # kleine helle Punkte, nicht grosse helle Flaechen
    dark = 1.15 - cv2.GaussianBlur(roi, (0, 0), 22)    # auf dunklem Grund (Schmuck auf Haar/Kleidung) sichtbar
    score = hp * dark
    pts = []
    for _ in range(n):
        yy, xx = np.unravel_index(np.argmax(score), score.shape)
        if hp[yy, xx] < 0.08 or score[yy, xx] < 0.05:
            break
        pts.append((x0 + xx, y0 + yy))
        cv2.circle(score, (int(xx), int(yy)), 160, -1, -1)
    return pts


def star(size):
    """4-zackiger Glitzerstern mit kurzen Diagonalen und hellem Kern"""
    r = int(size * 1.2)
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
    d = np.sqrt(xx * xx + yy * yy) + 1e-3
    arms = (np.exp(-(yy / 2.2) ** 2) * np.exp(-np.abs(xx) / (size * 0.38)) +
            np.exp(-(xx / 2.2) ** 2) * np.exp(-np.abs(yy) / (size * 0.38)))
    diag = (np.exp(-((xx - yy) / 2.0) ** 2) + np.exp(-((xx + yy) / 2.0) ** 2)) * np.exp(-d / (size * 0.16)) * 0.6
    core = np.exp(-(d / 5.0) ** 2) * 1.4 + np.exp(-(d / 13.0) ** 2) * 0.35
    return np.clip(arms + diag + core, 0, 1.6)


STARS = {}


def sparkle(x, pts, amt, seed):
    if amt <= 0.01:
        return x
    rng = np.random.default_rng(seed)
    out = x.copy()
    for i, (px, py) in enumerate(pts):
        size = int(48 + 30 * rng.random())
        ph = rng.random() * 0.5
        a = 1.5 * amt * (0.6 + 0.4 * np.sin(np.pi * np.clip(amt + ph, 0, 1)))
        st = STARS.setdefault(size, star(size))
        r = st.shape[0] // 2
        xa, ya = int(px) - r, int(py) - r
        xb, yb = xa + st.shape[1], ya + st.shape[0]
        sx0, sy0 = max(0, -xa), max(0, -ya)
        xa, ya = max(0, xa), max(0, ya)
        xb, yb = min(W, xb), min(H, yb)
        if xb <= xa or yb <= ya:
            continue
        out[ya:yb, xa:xb] += st[sy0:sy0 + yb - ya, sx0:sx0 + xb - xa] * a
    return out


def grain(x, f):
    rng = np.random.default_rng(f)
    n = rng.normal(0, 1, (H, W)).astype(np.float32)
    n = 0.6 * n + 0.4 * cv2.GaussianBlur(n, (0, 0), 1.2) * 2.2     # feines Filmkorn
    mid = np.clip(4 * x * (1 - x), 0, 1) ** 0.7   # kein Korn im tiefen Schwarz und reinen Weiss
    return x + n * 0.034 * mid


# ---------------------------------------------------------------- Bild
CTX = {}


def render_frame(f):
    cache, levels, lights_cache, spark_cache = CTX['cache'], CTX['levels'], CTX['lights'], CTX['sparks']
    s = shot_of(f)
    j = f - s['f0']
    i = s['idx']
    if 'flash' in s['fx'] and j < FLASH_WHITE:
        return np.full((H, W), 255, np.uint8)
    d = os.path.join(cache, 'S%02d' % (i + 1))
    meta = CTX['meta'][i]
    img = cv2.cvtColor(cv2.imread(os.path.join(d, '%03d.jpg' % j)), cv2.COLOR_BGR2RGB)
    face = meta['face'][j]
    img = camera(img, s, j, face[:2])
    x = look(img, s, levels[i])
    t_in = j / FPS
    if 'glitch' in s['fx'] and j < GLITCH_N:
        x = glitch(x, j, i)
    if 'flare' in s['fx']:
        amt = np.interp(t_in, [0, 0.05, FLARE_T], [0.9, 1.0, 0.0])
        x = flare(x, lights_cache[i], amt)
    if 'sparkle' in s['fx']:
        ts = s.get('spark_at', s['cut']) - s['cut']
        amt = float(np.interp(t_in - ts, [-0.08, 0.04, SPARK_T], [0.0, 1.0, 0.0]))
        x = sparkle(x, spark_cache[i], amt, i)
    x = grain(x, f)
    x = x * VIG
    if 'flash' in s['fx'] and j < FLASH_WHITE + FLASH_FADE:
        a = 1.0 - (j - FLASH_WHITE + 1) / (FLASH_FADE + 1)
        x = x + (1.2 - x) * a
    x = np.where(x < 0.018, 0.0, x)               # echtes Schwarz
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def init(ctx):
    global VIG
    CTX.update(ctx)
    VIG = vignette()


def prepare(cache):
    levels, lights, sparks, metas = [], [], [], []
    for s in SHOTS:
        i = s['idx']
        d = os.path.join(cache, 'S%02d' % (i + 1))
        meta = json.load(open(os.path.join(d, 'meta.json')))
        metas.append(meta)
        lv = shot_levels(cache, s)
        levels.append(lv)
        lights.append([])
        sparks.append([])
        if 'flare' in s['fx'] or 'sparkle' in s['fx']:
            j = 0 if 'flare' in s['fx'] else int(round((s.get('spark_at', s['cut']) - s['cut']) * FPS))
            j = min(j, s['f1'] - s['f0'] - 1)
            img = cv2.cvtColor(cv2.imread(os.path.join(d, '%03d.jpg' % j)), cv2.COLOR_BGR2RGB)
            x = look(img, s, lv)
            if 'flare' in s['fx']:
                lights[i] = find_lights(x)
            if 'sparkle' in s['fx']:
                sparks[i] = sparkle_points(x, meta['face'][j])
    return dict(cache=cache, levels=levels, lights=lights, sparks=sparks, meta=metas)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    opts = {}
    for k in ('--workers', '--frames', '--png'):
        if k in sys.argv:
            v = sys.argv[sys.argv.index(k) + 1]
            opts[k] = v
            args.remove(v)
    cache, song, out = args[:3]
    ctx = prepare(cache)
    for s in SHOTS:
        i = s['idx']
        print(f"S{i + 1:02d} Schwarz/Weiss-Punkt {ctx['levels'][i][0]:.0f}/{ctx['levels'][i][1]:.0f}  Lichter {len(ctx['lights'][i])}  Glanzpunkte {len(ctx['sparks'][i])}")
    frames = range(N_TOTAL)
    if '--frames' in opts:
        a, b = opts['--frames'].split('-')
        frames = range(int(a), int(b))
    workers = int(opts.get('--workers', 3))
    if '--png' in opts:
        os.makedirs(opts['--png'], exist_ok=True)
        with Pool(workers, initializer=init, initargs=(ctx,)) as pool:
            for f, im in zip(frames, pool.imap(render_frame, frames, chunksize=2)):
                cv2.imwrite(os.path.join(opts['--png'], '%04d.jpg' % f), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
        return
    cmd = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'gray', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
           '-i', song, '-map', '0:v', '-map', '1:a', '-t', f'{N_TOTAL / FPS:.4f}',
           '-vf', 'scale=in_range=full:out_range=tv', '-color_range', 'tv',
           '-c:v', 'libx264', '-preset', 'slow', '-profile:v', 'high', '-pix_fmt', 'yuv420p',
           '-b:v', '22M', '-minrate', '16M', '-maxrate', '30M', '-bufsize', '30M', '-x264-params', 'nal-hrd=vbr',
           '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709',
           '-c:a', 'aac', '-b:a', '256k', '-ar', '48000', '-movflags', '+faststart', out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    with Pool(workers, initializer=init, initargs=(ctx,)) as pool:
        for k, im in enumerate(pool.imap(render_frame, frames, chunksize=2)):
            p.stdin.write(im.tobytes())
            if k % 60 == 0:
                print('Bild', k, '/', len(frames), flush=True)
    p.stdin.close()
    p.wait()
    print('fertig', out)


if __name__ == '__main__':
    main()
