"""Banner-Hintergründe für das Pfp+Banner-Edit, ganz selbst gerechnet (keine fremden Bilder).
Jede Funktion bekommt Breite/Höhe (in doppelter Auflösung gerechnet) und einen Zufallsgenerator
und liefert ein RGB-Bild als float 0..1."""
import math
import numpy as np
import cv2


def smooth_noise(h, w, scale, rng, octaves=4, persist=0.5):
    """weiches Rauschen (mehrere Größen übereinander), Werte etwa 0..1"""
    acc = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    s = scale
    for _ in range(octaves):
        gh, gw = max(2, int(h / s) + 2), max(2, int(w / s) + 2)
        g = rng.random((gh, gw)).astype(np.float32)
        acc += amp * cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
        tot += amp
        amp *= persist
        s /= 2
    acc /= tot
    return np.clip((acc - acc.mean()) / (acc.std() + 1e-6) * 0.18 + 0.5, 0, 1)


def sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def col(*c):
    return np.array(c, np.float32) / 255.0


def mix(a, b, t):
    t = t[..., None] if np.ndim(t) == 2 else t
    return a * (1 - t) + b * t


def vignette(img, strength=0.35, power=2.2):
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2) / math.sqrt(2)
    return img * (1 - strength * d ** power)[..., None]


def sparkle(img, x, y, r, color, glow=0.6):
    """vierzackiger Glitzerstern (wie die Sterne in der Vorlage) mit weichem Schein"""
    h, w = img.shape[:2]
    x0, x1, y0, y1 = int(max(0, x - r * 2)), int(min(w, x + r * 2)), int(max(0, y - r * 2)), int(min(h, y + r * 2))
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx, dy = np.abs(xx - x) / r, np.abs(yy - y) / r
    star = np.clip(1 - (np.sqrt(dx) + np.sqrt(dy)) ** 1.0, 0, 1)        # Astroide: spitze Zacken
    star = sstep(0.0, 0.25, star)
    halo = np.exp(-(dx * dx + dy * dy) * 6) * glow
    a = np.clip(star + halo, 0, 1)[..., None]
    img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - a) + color * a


def grain(img, rng, sigma=0.03, blur=0.7):
    n = rng.normal(0, 1, img.shape[:2]).astype(np.float32)
    if blur > 0:
        n = cv2.GaussianBlur(n, (0, 0), blur)
        n /= n.std() + 1e-6
    return np.clip(img + sigma * n[..., None], 0, 1)


# ---------------------------------------------------------------- Seungmin: Karo-Stoff (wie die Krawatte)
def tartan(W, H, rng):
    camel, black, white, red, dark = col(196, 158, 108), col(28, 24, 22), col(236, 226, 208), col(176, 40, 32), col(120, 88, 58)
    sett = [(camel, 46), (black, 7), (camel, 5), (black, 7), (camel, 5), (black, 7), (camel, 46), (white, 3),
            (camel, 20), (red, 3), (camel, 20), (white, 3)]
    unit = np.concatenate([np.repeat(c[None], n, 0) for c, n in sett])
    u = len(unit)
    th = 2                                            # Fadenbreite (doppelte Auflösung)
    xs = (np.arange(W) // th) % u
    ys = (np.arange(H) // th) % u
    warp = unit[xs][None, :, :].repeat(H, 0)
    weft = unit[ys][:, None, :].repeat(W, 1)
    yy, xx = np.mgrid[0:H, 0:W]
    twill = (((xx // th) + (yy // th)) % 4) < 2         # Köperbindung: diagonale Rippen
    img = np.where(twill[..., None], warp, weft).astype(np.float32)
    rib = 0.92 + 0.08 * np.sin(((xx + yy) % (4 * th)) / (4 * th) * 2 * np.pi)
    img *= rib[..., None]
    img = cv2.GaussianBlur(img, (0, 0), 0.8)
    folds = smooth_noise(H, W, 260, rng, 3)
    light = 0.78 + 0.42 * folds + 0.15 * (1 - yy / H)
    img = img * light[..., None]
    img = vignette(img, 0.45)
    for _ in range(5):
        sparkle(img, rng.uniform(0.05, 0.95) * W, rng.uniform(0.08, 0.92) * H, rng.uniform(14, 30), col(250, 236, 205), 0.5)
    return grain(np.clip(img, 0, 1), rng, 0.025)


# ---------------------------------------------------------------- Changbin: Metallgitter + Silberkette (S/W)
def _link_mask(h, w, cx, cy, a, b, t, ang):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ca, sa = math.cos(ang), math.sin(ang)
    u = (xx - cx) * ca + (yy - cy) * sa
    v = -(xx - cx) * sa + (yy - cy) * ca
    # Abstand zur Mittellinie eines Stadion-Ovals (Länge 2a, Radius b)
    du = np.maximum(np.abs(u) - (a - b), 0)
    d = np.abs(np.sqrt(du * du + v * v) - b)
    prof = np.clip(1 - (d / t) ** 2, 0, 1)                 # runder Draht
    return prof, u, v


def chain_grate(W, H, rng):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    # Streckmetall (Treppenstufe im Foto), mit Relief und Spotlicht
    cell = 70.0
    u = xx / (cell * 1.8)
    v = yy / cell
    rowshift = (np.floor(v) % 2) * 0.5
    fu = (u + rowshift) % 1.0 - 0.5
    fv = v % 1.0 - 0.5
    dia = np.abs(fu) + np.abs(fv)
    hole = sstep(0.33, 0.39, dia)                        # 0 = Loch, 1 = Steg
    hb = cv2.GaussianBlur(hole, (0, 0), 3)
    gx = cv2.Sobel(hb, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(hb, cv2.CV_32F, 0, 1, ksize=3)
    relief = np.clip(-(gx * 0.7 + gy * 0.7) * 2.2, -1, 1)
    metal = 0.42 + 0.22 * smooth_noise(H, W, 90, rng, 4) + 0.35 * relief
    scr = (rng.random((H, W)) > 0.9975).astype(np.float32)
    scr = cv2.filter2D(scr, -1, np.ones((1, 61), np.float32) / 6)
    metal = np.clip(metal + scr * 0.5, 0, 1)
    spot = np.exp(-(((xx - W * 0.3) / (0.55 * W)) ** 2 + ((yy - H * 0.25) / (0.8 * H)) ** 2))
    g = (0.02 * (1 - hole) + metal * hole) * (0.25 + 0.95 * spot)
    img = np.repeat(g[..., None], 3, 2)
    for (y_left, y_right, sag, size) in [(0.10, 0.36, 0.55, 1.0), (0.62, 0.50, 0.25, 0.7)]:
        a = 62 * size
        b = 30 * size
        t = 10.0 * size
        n = int(W / (a * 1.42)) + 4
        pts = []
        for k in range(n):
            s_ = (k - 1) / (n - 3)
            pts.append((s_ * W, (y_left + (y_right - y_left) * s_ + sag * 2 * s_ * (1 - s_)) * H))
        layer = np.zeros((H, W), np.float32)
        alpha = np.zeros((H, W), np.float32)
        for k in range(1, len(pts) - 1):
            (x0, y0), (x1, y1) = pts[k - 1], pts[k + 1]
            ang_k = math.atan2(y1 - y0, x1 - x0)
            cx, cy = pts[k]
            bb = b if k % 2 == 0 else b * 0.36
            prof, uu, vv = _link_mask(H, W, cx, cy, a, bb, t, ang_k)
            spec = np.clip(prof - 0.8, 0, 1) * 5 * sstep(0.0, -t, vv - 0 * uu)
            shade = 0.25 + 0.6 * prof ** 0.7 + 0.8 * spec
            m = sstep(0.02, 0.25, prof)
            layer = np.where(m > alpha, shade, layer)
            alpha = np.maximum(alpha, m)
        shadow = cv2.GaussianBlur(alpha, (0, 0), 12)
        shadow = np.roll(np.roll(shadow, 22, 0), 12, 1)
        img = img * (1 - 0.8 * shadow[..., None])
        img = img * (1 - alpha[..., None]) + np.clip(layer, 0, 1.5)[..., None] * alpha[..., None]
    gimg = np.clip(img.mean(2), 0, 1)
    gimg = np.clip((gimg - 0.03) / 0.85, 0, 1) ** 1.2
    img = np.repeat(gimg[..., None], 3, 2)
    img = vignette(img, 0.45)
    return grain(img, rng, 0.05, 0.6)


# ---------------------------------------------------------------- I.N: Jeansstoff + Streifen-Teppich
def denim(W, H, rng):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    indigo, light, cream = col(34, 56, 98), col(132, 160, 192), col(226, 222, 206)
    period = 11.0
    tw = 0.5 + 0.5 * np.sin(2 * np.pi * (xx * 0.55 + yy) / period)
    slub = cv2.resize(rng.random((H // 3, W // 40 + 2)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    slub2 = cv2.resize(rng.random((H // 2, W // 3)).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    fade = cv2.resize(rng.random((3, 110)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)   # feine senkrechte Ausbleichstreifen
    wear = smooth_noise(H, W, 500, rng, 2)
    t = np.clip(0.12 + 0.3 * (1 - tw) + 0.18 * (slub - 0.5) + 0.12 * (slub2 - 0.5) + 0.1 * (fade - 0.5) + 0.22 * sstep(0.45, 0.8, wear), 0, 1)
    img = mix(indigo[None, None], light[None, None], t)
    speck = (rng.random((H, W)) > 0.98).astype(np.float32)
    speck = cv2.GaussianBlur(speck, (0, 0), 0.8) * 1.4
    img = mix(img, cream[None, None], np.clip(speck * (1 - tw), 0, 0.45))
    d = (xx * 0.45 + yy) / H - 1.05
    band = sstep(-0.02, 0.0, d) * (1 - sstep(0.55, 0.57, d))
    stripes = [col(30, 34, 52), col(220, 206, 176), col(176, 92, 52), col(220, 206, 176), col(56, 92, 120),
               col(200, 182, 140), col(30, 34, 52), col(236, 226, 200), col(140, 150, 88), col(220, 206, 176)]
    widths = [8, 22, 6, 18, 10, 26, 6, 20, 5, 24]
    lut = np.concatenate([np.repeat(c[None], w_, 0) for c, w_ in zip(stripes, widths)])
    idx = (((d * H).astype(np.int32)) % len(lut))
    rug = lut[idx]
    weave = 0.82 + 0.18 * ((((xx // 4) + (yy // 4)) % 2))
    rug = rug * weave[..., None] * (0.9 + 0.2 * smooth_noise(H, W, 40, rng, 2))[..., None]
    shadow = sstep(-0.07, 0.0, d) * (1 - sstep(0.0, 0.01, d))
    img = img * (1 - 0.4 * shadow[..., None])
    img = mix(img, rug, band)
    seam_x = W * 0.62 + 60 * np.sin(yy / H * 2.4)
    ds = xx - seam_x
    ridge = np.exp(-(ds / 7) ** 2) * 0.22 - np.exp(-((ds + 10) / 6) ** 2) * 0.28 + np.exp(-((ds - 26) / 14) ** 2) * 0.08
    img = np.clip(img + ridge[..., None] * (1 - band[..., None]), 0, 1)
    thread = col(214, 148, 70)
    for off in (24, 44):
        on = (np.abs(ds - off) < 2.6) & (((yy + off * 3) % 28) < 17)
        m = cv2.GaussianBlur(on.astype(np.float32), (0, 0), 0.8) * (1 - band)
        img = mix(img, thread[None, None], np.clip(m * 1.4, 0, 1))
    rx, ry, rr = W * 0.62 + 60 * math.sin(0.2 * 2.4) + 34, H * 0.2, 19
    dd = np.sqrt((xx - rx) ** 2 + (yy - ry) ** 2)
    rivet = sstep(rr, rr - 2, dd)
    rshade = np.clip(0.55 + 0.6 * (-(xx - rx) - (yy - ry)) / rr * 0.5, 0.2, 1.1)
    img = mix(img, (col(184, 116, 62)[None, None] * rshade[..., None]), rivet)
    img = vignette(img, 0.4)
    return grain(np.clip(img, 0, 1), rng, 0.02)


# ---------------------------------------------------------------- Lee Know: Zielflagge + Speed-Linien, Rasterpunkte
def racing(W, H, rng):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cream, red, dark = col(242, 230, 214), col(160, 22, 30), col(54, 8, 12)
    img = np.zeros((H, W, 3), np.float32) + cream
    # Speed-Linien links
    for _ in range(46):
        y = rng.uniform(0, H)
        L = rng.uniform(0.15, 0.6) * W
        x0 = rng.uniform(-0.2, 0.25) * W
        th = rng.uniform(1.5, 7)
        c = red if rng.random() < 0.7 else dark
        m = sstep(th, th - 1.5, np.abs(yy - y)) * sstep(x0, x0 + 30, xx) * (1 - sstep(x0 + L * 0.6, x0 + L, xx))
        img = mix(img, c[None, None], m * rng.uniform(0.5, 1))
    # wehende Zielflagge rechts
    wave = np.sin(xx / W * 7.0 - yy / H * 2.0) * 28 + np.sin(xx / W * 13 + 1) * 8
    fx, fy = xx - W * 0.42, yy + wave
    check = 64.0
    ang = -0.18
    u = (fx * math.cos(ang) + fy * math.sin(ang)) / check
    v = (-fx * math.sin(ang) + fy * math.cos(ang)) / check
    cb = ((np.floor(u) + np.floor(v)) % 2).astype(np.float32)
    edge = np.minimum(np.abs(u - np.round(u)), np.abs(v - np.round(v))) * check
    cb = np.where(edge < 1.0, 0.5 + (cb - 0.5) * edge, cb)
    shade = 0.75 + 0.25 * np.cos(xx / W * 7.0 - yy / H * 2.0)
    flag = mix(dark[None, None], cream[None, None], cb) * shade[..., None]
    fmask = sstep(0, 40, fx + 40 * np.sin(yy / H * 3)) * sstep(-0.0, 30, yy - (H * 0.05 - wave)) * sstep(0, 30, H * 0.95 - yy + wave)
    sh = cv2.GaussianBlur(fmask, (0, 0), 18)
    img = img * (1 - 0.35 * np.roll(sh, 20, 1)[..., None])
    img = mix(img, flag, fmask)
    # Rasterpunkte (rot) zur Ecke hin größer
    cell = 14.0
    a = math.radians(45)
    uu = (xx * math.cos(a) + yy * math.sin(a)) / cell
    vv = (-xx * math.sin(a) + yy * math.cos(a)) / cell
    du, dv = uu - np.round(uu), vv - np.round(vv)
    dist = np.sqrt(du * du + dv * dv) * cell
    grad = np.clip(1 - (xx / W * 0.8 + (1 - yy / H) * 0.6), 0, 1) ** 1.5
    rad = cell * 0.5 * grad
    dots = sstep(rad + 0.8, rad - 0.8, dist) * (1 - fmask)
    img = mix(img, red[None, None], dots * 0.85)
    grunge = sstep(0.62, 0.75, smooth_noise(H, W, 30, rng, 4))
    img = mix(img, cream[None, None] * 1.02, grunge * 0.35)
    img = vignette(img, 0.3)
    return grain(np.clip(img, 0, 1), rng, 0.03)


# ---------------------------------------------------------------- Han: Leoparden-Fell (wie die Jacke) in Bernstein
LEO_PAL = {'natur': ((238, 218, 184), (200, 154, 100), (150, 98, 52), (42, 26, 16)),
           'lila': ((226, 208, 240), (168, 128, 210), (112, 64, 168), (40, 14, 62))}


def leopard(W, H, rng, pal='natur'):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cream, tan, brown, dark = (col(*c) for c in LEO_PAL[pal])
    base = mix(cream[None, None], tan[None, None], smooth_noise(H, W, 300, rng, 3) * 0.95)
    # Fell: kurze Haare, Richtung fließt langsam
    fur = np.zeros((H, W), np.float32)
    for angd in (40, 55, 70):
        k = np.zeros((13, 13), np.float32)
        a = math.radians(angd)
        cv2.line(k, (int(6 - 6 * math.cos(a)), int(6 + 6 * math.sin(a))), (int(6 + 6 * math.cos(a)), int(6 - 6 * math.sin(a))), 1, 1)
        k /= k.sum()
        f = cv2.filter2D(rng.random((H, W)).astype(np.float32), -1, k)
        wgt = np.exp(-((smooth_noise(H, W, 300, rng, 2) * 3 - (angd - 40) / 15) ** 2))
        fur += f * wgt
    fur = (fur - fur.mean()) / (fur.std() + 1e-6)
    img = base * (1 + 0.06 * fur[..., None])
    spots = np.zeros((H, W), np.float32)
    centers = np.zeros((H, W), np.float32)
    pts = []
    tries = 0
    while len(pts) < 80 and tries < 5000:
        tries += 1
        p = (rng.uniform(-60, W + 60), rng.uniform(-60, H + 60))
        if all((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 > 140 ** 2 for q in pts):
            pts.append(p)
    for (cx, cy) in pts:
        R = rng.uniform(34, 52)
        x0, x1, y0, y1 = int(max(0, cx - 2 * R)), int(min(W, cx + 2 * R)), int(max(0, cy - 2 * R)), int(min(H, cy + 2 * R))
        if x1 <= x0 or y1 <= y0:
            continue
        sy, sx = yy[y0:y1, x0:x1] - cy, xx[y0:y1, x0:x1] - cx
        th = np.arctan2(sy, sx)
        ph = rng.uniform(0, 6.3, 4)
        rad = R * (1 + 0.18 * np.sin(2 * th + ph[0]) + 0.1 * np.sin(3 * th + ph[1]))
        d = np.sqrt(sx * sx * (1.0 / 1.15) + sy * sy * 1.15)
        thick = R * (0.26 + 0.16 * np.sin(3 * th + ph[2]) + 0.1 * np.sin(5 * th + ph[3]))
        gaps = 0.5 + 0.5 * np.sin(rng.integers(3, 6) * th + ph[1] * 2)
        ring = np.clip(1 - np.abs(d - rad) / np.maximum(thick, 1), 0, 1) * sstep(0.18, 0.4, gaps)
        spots[y0:y1, x0:x1] = np.maximum(spots[y0:y1, x0:x1], ring)
        centers[y0:y1, x0:x1] = np.maximum(centers[y0:y1, x0:x1], sstep(rad * 0.95, rad * 0.6, d))
    for _ in range(90):
        cv2.ellipse(spots, (int(rng.uniform(0, W)), int(rng.uniform(0, H))), (int(rng.uniform(5, 13)), int(rng.uniform(4, 9))),
                    float(rng.uniform(0, 180)), 0, 360, 1, -1)
    warpn = (smooth_noise(H, W, 14, rng, 3) - 0.5) * 0.7
    spots = sstep(0.25, 0.42, cv2.GaussianBlur(spots, (0, 0), 2.5) + warpn + 0.04 * fur)
    img = mix(img, img * (brown / tan)[None, None], centers * 0.55)
    img = mix(img, dark[None, None] * (1 + 0.12 * fur[..., None]), spots)
    light = 0.8 + 0.32 * smooth_noise(H, W, 420, rng, 2)
    img = img * light[..., None]
    img = vignette(img, 0.45)
    return grain(np.clip(img, 0, 1), rng, 0.02)


# ---------------------------------------------------------------- Bang Chan: Goldene Stunde mit Bokeh
def golden(W, H, rng):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    top, mid, bot = col(236, 150, 128), col(246, 196, 120), col(250, 228, 190)
    t = yy / H
    img = mix(mix(top[None, None], mid[None, None], sstep(0, 0.65, t)), bot[None, None], sstep(0.5, 1, t))
    sx, sy = W * 0.78, H * 0.2
    d = np.sqrt((xx - sx) ** 2 + (yy - sy) ** 2)
    img = img + col(255, 240, 210)[None, None] * (np.exp(-(d / (0.28 * W)) ** 2) * 0.45 + np.exp(-(d / 30) ** 2) * 0.7)[..., None]
    streak = np.exp(-((yy - sy) / 6) ** 2) * np.exp(-((xx - sx) / (0.45 * W)) ** 2) * 0.35
    img = img + streak[..., None] * col(255, 230, 200)
    bok = np.zeros((H, W, 3), np.float32)
    for _ in range(34):
        r = rng.uniform(26, 110)
        x, y = rng.uniform(0, W), rng.uniform(0, H)
        c = [col(255, 226, 180), col(255, 186, 150), col(250, 214, 120), col(255, 244, 220)][rng.integers(0, 4)]
        dd = np.sqrt((xx - x) ** 2 + (yy - y) ** 2)
        m = sstep(r, r - 5, dd) * (0.75 + 0.25 * (dd / r)) * rng.uniform(0.18, 0.4)
        bok = bok + m[..., None] * c
    img = 1 - (1 - np.clip(img, 0, 1)) * (1 - np.clip(bok, 0, 1))
    leak = np.exp(-(((xx - W * 0.02) / (0.22 * W)) ** 2)) * 0.45
    img = 1 - (1 - img) * (1 - leak[..., None] * col(255, 120, 70)[None, None])
    for _ in range(10):
        sparkle(img, rng.uniform(0, W), rng.uniform(0, H), rng.uniform(10, 24), col(255, 252, 240), 0.5)
    img = vignette(img, 0.22)
    return grain(np.clip(img, 0, 1), rng, 0.022)


# ---------------------------------------------------------------- Hyunjin: Schiefer-Marmor mit beigen Adern
def aniso_noise(H, W, along, across, angle, rng, octaves=5, persist=0.55):
    """Rauschen, das in Richtung angle (Grad) gestreckt ist: Höhenlinien werden zu langen Adern statt Kreisen"""
    D = int(math.hypot(H, W)) + 8
    acc = np.zeros((D, D), np.float32)
    amp, tot, sa, sc = 1.0, 0.0, along, across
    for _ in range(octaves):
        g = rng.random((max(2, int(D / sc) + 2), max(2, int(D / sa) + 2))).astype(np.float32)
        acc += amp * cv2.resize(g, (D, D), interpolation=cv2.INTER_CUBIC)
        tot += amp
        amp *= persist
        sa /= 2
        sc /= 2
    acc /= tot
    M = cv2.getRotationMatrix2D((D / 2, D / 2), angle, 1.0)
    rot = cv2.warpAffine(acc, M, (D, D), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    y0, x0 = (D - H) // 2, (D - W) // 2
    n = rot[y0:y0 + H, x0:x0 + W]
    return (n - n.mean()) / (n.std() + 1e-6)


def marble(W, H, rng):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    slate, slate2, beige, gold = col(50, 58, 68), col(94, 104, 114), col(228, 220, 204), col(206, 174, 118)
    base = mix(slate[None, None], slate2[None, None], sstep(0.2, 0.85, smooth_noise(H, W, 300, rng, 5, 0.55)))
    img = base
    for (along, across, ang, width, amt) in [(900, 200, 28, 26, 0.9), (700, 140, -18, 60, 0.7), (500, 90, 52, 120, 0.5)]:
        n = aniso_noise(H, W, along, across, ang, rng)
        v = np.clip(1 - np.abs(n) * 0.9, 0, 1) ** width
        v = v * (0.35 + 0.65 * sstep(0.3, 0.7, smooth_noise(H, W, 260, rng, 3)))
        soft = cv2.GaussianBlur(v, (0, 0), 10)
        img = mix(img, beige[None, None], np.clip((v * 0.95 + soft * 0.6) * amt, 0, 1))
    n = aniso_noise(H, W, 1100, 260, 35, rng)
    gv = np.clip(1 - np.abs(n - 0.6) * 0.9, 0, 1) ** 220
    img = mix(img, gold[None, None], np.clip(gv * 1.3, 0, 0.9))
    sheen = np.exp(-(((xx - yy * 0.8) / W - 0.25) / 0.2) ** 2) * 0.1
    img = img + sheen[..., None]
    img = vignette(img, 0.35)
    return grain(np.clip(img, 0, 1), rng, 0.018)

# ---------------------------------------------------------------- Felix: schwarzer Satin + Goldglitzer
SATIN_PAL = {'gold': ((10, 9, 9), (120, 110, 100), (210, 196, 172), (232, 186, 90), (255, 236, 180)),
             'lila': ((34, 12, 54), (150, 100, 200), (226, 196, 255), (214, 200, 240), (255, 246, 255))}


def satin(W, H, rng, pal='gold'):
    b0, b1, sp, g0, g1 = (col(*c) for c in SATIN_PAL[pal])
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    h = aniso_noise(H, W, 1400, 260, -24, rng, 3, 0.45) + 0.35 * aniso_noise(H, W, 900, 160, -10, rng, 2, 0.4)   # lange Stofffalten
    h = cv2.GaussianBlur(h, (0, 0), 4)
    gx = cv2.Sobel(h, cv2.CV_32F, 1, 0, ksize=5)
    gy = cv2.Sobel(h, cv2.CV_32F, 0, 1, ksize=5)
    nrm = np.sqrt(gx * gx + gy * gy + 0.02)
    lx, ly = -0.6, -0.8
    diff = np.clip((gx * lx + gy * ly) / nrm, -1, 1)
    spec = np.clip(diff, 0, 1) ** 6
    img = b0 + (0.10 + 0.08 * diff)[..., None] * b1 + spec[..., None] * sp * 0.8
    gold, pale = g0, g1
    dust = (rng.random((H, W)) > 0.9965).astype(np.float32)
    dust = cv2.GaussianBlur(dust, (0, 0), 0.9) * 3
    dmask = smooth_noise(H, W, 200, rng, 3)
    img = img + dust[..., None] * gold * sstep(0.45, 0.75, dmask)[..., None]
    glow = cv2.GaussianBlur(dust * sstep(0.45, 0.75, dmask), (0, 0), 6) * 4
    img = img + glow[..., None] * gold * 0.3
    for _ in range(14):
        sparkle(img, rng.uniform(0, W), rng.uniform(0, H), rng.uniform(10, 34), pale if rng.random() < 0.4 else gold, 0.7)
    img = vignette(img, 0.3)
    return grain(np.clip(img, 0, 1), rng, 0.02)


def leopard_purple(W, H, rng):
    """Leopard in Lila (Wunsch „purple Han“) mit ein paar Glitzersternen"""
    img = leopard(W, H, rng, 'lila')
    for _ in range(9):
        sparkle(img, rng.uniform(0, W), rng.uniform(0, H), rng.uniform(10, 22), col(250, 240, 255), 0.5)
    return np.clip(img, 0, 1)


# ---------------------------------------------------------------- Wunsch mia: passend zum Ring-Profilbild
# (Ring oben schwarz mit orangen Sternen, unten orange mit schwarzen Sternen, rosa Schleife, grüne Bäume)
MIA_ORANGE, MIA_BLACK, MIA_PINK = col(218, 105, 58), col(12, 11, 10), col(240, 166, 196)


def star5(cov, cx, cy, r, rot=0.0, inner=0.45, alpha=1.0):
    """fünfzackigen Stern (Kanten geglättet) in die Deckungs-Ebene cov eintragen"""
    h, w = cov.shape[:2]
    pts = []
    for k in range(10):
        a = rot - math.pi / 2 + k * math.pi / 5
        rr = r if k % 2 == 0 else r * inner
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    x0, y0 = int(max(0, cx - r - 2)), int(max(0, cy - r - 2))
    x1, y1 = int(min(w, cx + r + 3)), int(min(h, cy + r + 3))
    if x1 <= x0 or y1 <= y0:
        return
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    p = np.array([[(x - x0) * 16, (y - y0) * 16] for x, y in pts], np.int32)
    cv2.fillPoly(m, [p], 255, lineType=cv2.LINE_AA, shift=4)
    cov[y0:y1, x0:x1] = np.maximum(cov[y0:y1, x0:x1], m.astype(np.float32) / 255 * alpha)


def _bokeh_dark(H, W, rng, n=26):
    """sehr dunkles Grün mit unscharfen Lichtflecken (wie die Bäume hinter dem Profilbild)"""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    img = mix(col(8, 12, 9)[None, None], col(22, 34, 24)[None, None], smooth_noise(H, W, 260, rng, 3)[..., None])
    for _ in range(n):
        r = rng.uniform(30, 120)
        x, y = rng.uniform(0, W), rng.uniform(0, H)
        d = np.sqrt((xx - x) ** 2 + (yy - y) ** 2)
        c = [col(60, 92, 60), col(96, 120, 80), col(40, 66, 48)][rng.integers(0, 3)]
        img = img + (sstep(r, r * 0.55, d) * rng.uniform(0.15, 0.35))[..., None] * c
    return img


def ring_band(W, H, rng):
    """der Ring des Profilbilds groß im Banner: oben schwarz mit orangen Sternen, unten orange mit
    schwarzen Sternen (Farbe je Pixel getauscht); innen und außen dunkles, unscharfes Grün wie die Bäume"""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    img = _bokeh_dark(H, W, rng)
    cx, cy = W * 0.60, H * 0.50
    Ro, bw = H * 0.64, H * 0.17
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    img = img * (0.55 + 0.45 * sstep(Ro + 40, Ro - bw - 40, d))[..., None]      # außen dunkler
    band = sstep(Ro + 1.2, Ro - 1.2, d) * sstep(Ro - bw - 1.2, Ro - bw + 1.2, d)
    lower = sstep(cy - 1.5, cy + 1.5, yy)[..., None]
    shade = 1 + 0.06 * (smooth_noise(H, W, 120, rng, 3)[..., None] - 0.5)
    img = mix(img, mix(MIA_BLACK[None, None], MIA_ORANGE[None, None], lower) * shade, band[..., None])
    cov = np.zeros((H, W), np.float32)
    rm = Ro - bw / 2
    for k in range(16):                                # Sterne mittig im Band, wie im Ring
        a = k * 2 * math.pi / 16 + 0.1
        star5(cov, cx + rm * math.cos(a), cy + rm * math.sin(a), bw * 0.21, rot=a + math.pi / 2)
    img = mix(img, mix(MIA_ORANGE[None, None], MIA_BLACK[None, None], lower), (cov * band)[..., None])
    edge = np.exp(-((d - Ro) / 1.4) ** 2) + np.exp(-((d - (Ro - bw)) / 1.4) ** 2)   # feine orange Kante,
    img = mix(img, MIA_ORANGE[None, None], (np.clip(edge, 0, 1) * (1 - lower[..., 0]) * 0.9)[..., None])  # damit der schwarze Teil sichtbar bleibt
    cov2 = np.zeros((H, W), np.float32)               # ein paar kleine Sterne außerhalb
    for _ in range(14):
        x, y = rng.uniform(0, W), rng.uniform(0, H)
        if abs(math.hypot(x - cx, y - cy) - rm) > bw:
            star5(cov2, x, y, rng.uniform(8, 18), rot=rng.uniform(-0.6, 0.6), alpha=rng.uniform(0.5, 0.9))
    img = mix(img, MIA_ORANGE[None, None], cov2[..., None])
    for _ in range(6):
        sparkle(img, cx + rng.uniform(-0.6, 0.6) * (Ro - bw), cy + rng.uniform(-0.6, 0.6) * (Ro - bw),
                rng.uniform(9, 20), MIA_PINK, 0.5)
    img = vignette(img, 0.3)
    return grain(np.clip(img, 0, 1), rng, 0.022)


def star_split(W, H, rng):
    """zweigeteilt wie der Ring: oben schwarz mit orangen Sternen, unten orange mit schwarzen Sternen"""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    split = H * 0.5 + H * 0.05 * np.sin(xx / W * math.pi * 1.2 + 0.4)
    lower = sstep(split - 1.5, split + 1.5, yy)
    tex = 1 + 0.07 * (smooth_noise(H, W, 180, rng, 4)[..., None] - 0.5)
    img = mix(MIA_BLACK[None, None], MIA_ORANGE[None, None], lower[..., None]) * tex
    cov = np.zeros((H, W), np.float32)
    pts = []
    tries = 0
    while len(pts) < 34 and tries < 4000:
        tries += 1
        p = (rng.uniform(-20, W + 20), rng.uniform(-20, H + 20), rng.uniform(14, 54))
        if all((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 > (p[2] + q[2] + 40) ** 2 for q in pts):
            pts.append(p)
    for x, y, r in pts:
        star5(cov, x, y, r, rot=rng.uniform(-0.5, 0.5), alpha=rng.uniform(0.75, 1.0))
    img = mix(img, mix(MIA_ORANGE[None, None], MIA_BLACK[None, None], lower[..., None]), cov[..., None])
    for _ in range(8):
        x, y = rng.uniform(0, W), rng.uniform(0, H)
        sparkle(img, x, y, rng.uniform(8, 18), MIA_PINK, 0.4)
    img = vignette(img, 0.3)
    return grain(np.clip(img, 0, 1), rng, 0.025)


# ================================================================ Wunsch ellen: ENHYPEN ot7
def _disc(xx, yy, x, y, r, edge=2.0):
    """Deckung einer Kreisscheibe mit weicher Kante"""
    return np.clip((r - np.sqrt((xx - x) ** 2 + (yy - y) ** 2)) / edge + 0.5, 0, 1)


def _screen(img, add):
    return 1 - (1 - np.clip(img, 0, 1)) * (1 - np.clip(add, 0, 1))


def coral_night(W, H, rng):
    """Heeseung (korallenrote Haare, dunkle Scheune): Nacht mit korallenfarbenen Lichtspuren und Bokeh"""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    img = mix(col(16, 10, 20)[None, None], col(44, 20, 30)[None, None], sstep(0, 1, yy / H)[..., None])
    img = img + (smooth_noise(H, W, 300, rng, 3) - 0.5)[..., None] * col(30, 14, 20)
    add = np.zeros((H, W, 3), np.float32)
    for k in range(7):                           # lange Lichtspuren (wie Langzeitbelichtung)
        y0 = H * rng.uniform(0.15, 0.9)
        amp, per, ph = H * rng.uniform(0.04, 0.16), W * rng.uniform(0.7, 1.6), rng.uniform(0, 6.3)
        yc = y0 + amp * np.sin(2 * math.pi * xx / per + ph) - (xx / W - 0.5) * H * rng.uniform(-0.3, 0.3)
        wdt = rng.uniform(2.5, 7)
        core = np.exp(-((yy - yc) / wdt) ** 2)
        halo = np.exp(-((yy - yc) / (wdt * 7)) ** 2) * 0.35
        fade = sstep(0, 0.25, xx / W) * sstep(1, 0.7, xx / W) if k % 2 else sstep(0, 0.4, xx / W)
        c = [col(255, 120, 96), col(255, 168, 132), col(255, 96, 110), col(255, 206, 170)][k % 4]
        add = add + ((core + halo) * fade * rng.uniform(0.5, 0.9))[..., None] * c
    for _ in range(30):                          # unscharfe Lichtpunkte
        r = rng.uniform(14, 70)
        x, y = rng.uniform(0, W), rng.uniform(0, H)
        c = [col(255, 140, 110), col(255, 190, 150), col(220, 90, 110)][rng.integers(0, 3)]
        d = np.sqrt((xx - x) ** 2 + (yy - y) ** 2)
        add = add + (sstep(r, r - 4, d) * (0.6 + 0.4 * d / r) * rng.uniform(0.12, 0.35))[..., None] * c
    img = _screen(img, add)
    for _ in range(12):
        sparkle(img, rng.uniform(0, W), rng.uniform(0, H), rng.uniform(8, 22), col(255, 236, 222), 0.5)
    img = vignette(img, 0.3)
    return grain(np.clip(img, 0, 1), rng, 0.025)


def navy_leather(W, H, rng):
    """Ni-Ki (dunkelblaue, geknitterte Lederjacke): Knautschleder mit goldenem Reißverschluss"""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    h = aniso_noise(H, W, 700, 220, 75, rng, 4, 0.5) * 0.8
    for ang in (60, 95, 120):                    # Knitterfalten: scharfe Grate
        n = aniso_noise(H, W, 420, 90, ang, rng, 4, 0.55)
        h = h + (1 - np.abs(n)) ** 3 * 0.55
    h = cv2.GaussianBlur(h, (0, 0), 4.0)
    gx = cv2.Sobel(h, cv2.CV_32F, 1, 0, ksize=5)
    gy = cv2.Sobel(h, cv2.CV_32F, 0, 1, ksize=5)
    nrm = np.sqrt(gx * gx + gy * gy + 0.25)
    diff = np.clip((-gx * 0.55 - gy * 0.83) / nrm, -1, 1)
    spec = np.clip(diff, 0, 1) ** 4
    base, hi = col(22, 30, 54), col(92, 112, 158)
    img = base + diff[..., None] * col(18, 24, 40) + spec[..., None] * hi * 0.9
    img = img + ((rng.random((H, W)) - 0.5) * 0.02)[..., None]
    # Reißverschluss, leicht schräg
    ang = math.radians(-8)
    v = (yy - H * 0.58) * math.cos(ang) - (xx - W / 2) * math.sin(ang)     # Abstand zur Mittellinie
    u = (xx - W / 2) * math.cos(ang) + (yy - H * 0.58) * math.sin(ang)
    tape = sstep(46, 40, np.abs(v))
    img = mix(img, col(14, 16, 24)[None, None] + (rng.random((H, W, 1)) * 0.03), tape * 0.95)
    pitch = 16.0
    ph = np.mod(u, pitch) / pitch
    side = np.where(v < 0, 0.0, 0.5)
    tooth = sstep(0.42, 0.36, np.abs(np.mod(ph + side, 1.0) - 0.5) * 2 - 0.0) * sstep(20, 15, np.abs(np.abs(v) - 9))
    tooth = tooth * sstep(0.5, 0.2, np.abs(np.mod(ph + side, 1.0) - 0.5))
    shade = 0.75 + 0.35 * np.cos((np.abs(v) - 4) / 16 * math.pi)
    gold = col(214, 168, 84)
    img = mix(img, gold[None, None] * shade[..., None], np.clip(tooth, 0, 1))
    # Schieber
    pu = W * 0.18
    pull = (np.abs(u - pu) < 34) & (np.abs(v) < 30)
    pm = cv2.GaussianBlur(pull.astype(np.float32), (0, 0), 1.2)
    img = mix(img, gold[None, None] * (0.85 + 0.25 * np.cos(v / 30 * math.pi / 2))[..., None], pm)
    tab = cv2.GaussianBlur(((np.abs(u - pu) < 12) & (v > 20) & (v < 120)).astype(np.float32), (0, 0), 1.2)
    img = mix(img, gold[None, None] * 0.95, tab)
    hole = cv2.GaussianBlur(((np.abs(u - pu) < 5) & (v > 84) & (v < 108)).astype(np.float32), (0, 0), 1)
    img = mix(img, col(14, 16, 24)[None, None], hole)
    sheen = np.exp(-(((xx + yy * 0.6) / W - 0.55) / 0.25) ** 2) * 0.08
    img = img + sheen[..., None]
    img = vignette(img, 0.35)
    return grain(np.clip(img, 0, 1), rng, 0.02)


def pearl_curtain(W, H, rng):
    """Sunghoon (weißer Vorhang, bunte Perlenkette): helle Vorhangfalten mit Pastell-Perlenkette"""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    f = np.zeros(W, np.float32)
    x = 0.0
    while x < W:                                 # unregelmäßige senkrechte Falten
        p = rng.uniform(70, 170)
        f += rng.uniform(0.5, 1.0) * np.exp(-((np.arange(W) - x) / (p * 0.35)) ** 2)
        x += p
    f = cv2.GaussianBlur(f[None], (0, 0), 6)[0]
    wav = 0.06 * np.sin(yy / H * 2.4 + xx / W * 3)
    fold = f[None, :] + wav
    slope = np.gradient(f)[None, :] * 40
    lum = 0.9 + 0.05 * fold - 0.08 * np.clip(slope, -1, 1) - 0.06 * sstep(0.2, 1.4, fold) * 0 + 0.0
    img = lum[..., None] * col(250, 246, 248)[None, None]
    img = mix(img, col(236, 232, 244)[None, None], sstep(0.3, 1.0, yy / H) * 0.35)
    light = np.exp(-(((xx - W * 0.25) / (0.5 * W)) ** 2 + ((yy - H * 0.1) / (0.8 * H)) ** 2)) * 0.06
    img = img + light[..., None]
    # Perlenkette als Kettenlinie
    pal = [col(244, 170, 196), col(186, 168, 236), col(250, 222, 120), col(160, 220, 196), col(250, 160, 110),
           col(170, 200, 244), col(236, 236, 240), col(240, 120, 150)]
    shadow = np.zeros((H, W), np.float32)
    beads = []
    for (x0, x1, sag, yb, rr) in [(-60, W + 60, H * 0.40, H * 0.16, 25), (-60, W + 60, H * 0.62, H * 0.06, 19)]:
        t = 0.0
        L = x1 - x0
        xs = np.linspace(x0, x1, 4000)
        ys = yb + sag * (1 - ((xs - (x0 + x1) / 2) / (L / 2)) ** 2)
        seg = np.sqrt(np.diff(xs) ** 2 + np.diff(ys) ** 2)
        cum = np.concatenate([[0], np.cumsum(seg)])
        pos = 0.0
        while pos < cum[-1]:
            r = rr * rng.uniform(0.75, 1.15)
            j = int(np.searchsorted(cum, pos))
            j = min(j, len(xs) - 1)
            beads.append((xs[j], ys[j], r, pal[rng.integers(0, len(pal))], rng.random() < 0.2))
            pos += 2 * r + 2
    for bx, by, r, c, star in beads:
        shadow = np.maximum(shadow, _disc(xx, yy, bx + r * 0.45, by + r * 0.6, r * 1.05, 6) * 0.22)
    img = img * (1 - cv2.GaussianBlur(shadow, (0, 0), 6)[..., None])
    for bx, by, r, c, star in beads:
        x0, x1 = int(max(0, bx - r - 3)), int(min(W, bx + r + 3))
        y0, y1 = int(max(0, by - r - 3)), int(min(H, by + r + 3))
        if x1 <= x0 or y1 <= y0:
            continue
        sx, sy = xx[y0:y1, x0:x1], yy[y0:y1, x0:x1]
        a = _disc(sx, sy, bx, by, r, 1.5)
        dx, dy = (sx - bx) / r, (sy - by) / r
        z = np.sqrt(np.clip(1 - dx * dx - dy * dy, 0, 1))
        dif = np.clip(-0.45 * dx - 0.6 * dy + 0.65 * z, 0, 1)
        spec = np.clip(-0.45 * dx - 0.6 * dy + 0.65 * z, 0, 1) ** 24
        bead = c[None, None] * (0.45 + 0.6 * dif[..., None]) + spec[..., None] * 0.9
        img[y0:y1, x0:x1] = mix(img[y0:y1, x0:x1], np.clip(bead, 0, 1), a)
    img = vignette(img, 0.1)
    return grain(np.clip(img, 0, 1), rng, 0.012)


def candy_swirl(W, H, rng):
    """Jungwon (roter Hoodie, Lolli): rote Fläche mit glänzenden Spirallollis"""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    img = mix(col(178, 20, 34)[None, None], col(214, 44, 52)[None, None], smooth_noise(H, W, 380, rng, 3)[..., None])
    img = img * (0.94 + 0.06 * (rng.random((H, W, 1)) > 0.5))      # feine Stoffstruktur
    img = cv2.GaussianBlur(img, (0, 0), 0.8)
    pops = [(W * 0.70, H * 0.44, H * 0.36, -0.6), (W * 0.18, H * 0.30, H * 0.16, 0.9), (W * 0.36, H * 0.86, H * 0.11, 0.3)]
    for cx, cy, R, rot in pops:
        # Stiel
        ang = math.radians(115 if cx > W / 2 else 70)
        ex, ey = cx + math.cos(ang) * R * 2.2, cy + math.sin(ang) * R * 2.2
        dxs, dys = ex - cx, ey - cy
        t = np.clip(((xx - cx) * dxs + (yy - cy) * dys) / (dxs * dxs + dys * dys), 0, 1)
        dist = np.sqrt((xx - cx - t * dxs) ** 2 + (yy - cy - t * dys) ** 2)
        sw = R * 0.07
        stick = np.clip((sw - dist) / 1.5 + 0.5, 0, 1)
        shade = 0.82 + 0.18 * np.clip(1 - dist / sw, 0, 1)
        img = mix(img, col(246, 242, 236)[None, None] * shade[..., None], stick)
        # Schatten der Scheibe
        sh = cv2.GaussianBlur(_disc(xx, yy, cx + R * 0.08, cy + R * 0.1, R, 2), (0, 0), R * 0.08)
        img = img * (1 - 0.35 * sh[..., None])
        d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        th = np.arctan2(yy - cy, xx - cx) + rot
        sp = np.mod(th / (2 * math.pi) * 3 + d / R * 3.2, 1.0)                  # 3-armige Spirale
        band = np.where(sp < 0.33, 0, np.where(sp < 0.66, 1, 2))
        cols = np.stack([col(250, 246, 240), col(226, 30, 60), col(255, 140, 170)])
        sw2 = 0.035
        e = np.minimum(np.abs(sp - 0.33), np.minimum(np.abs(sp - 0.66), np.minimum(sp, 1 - sp)))
        disc_col = cols[band]
        dn = np.clip(d / R, 0, 1)
        z = np.sqrt(np.clip(1 - dn * dn * 0.85, 0, 1))
        disc_col = disc_col * (0.72 + 0.3 * z)[..., None]
        disc_col = disc_col * (0.85 + 0.15 * sstep(0, sw2, e))[..., None]
        hx, hy = cx - R * 0.35, cy - R * 0.38
        spec = np.exp(-(((xx - hx) / (R * 0.28)) ** 2 + ((yy - hy) / (R * 0.16)) ** 2)) * 0.55
        rim = np.exp(-((dn - 0.93) / 0.04) ** 2) * 0.25
        disc_col = disc_col + (spec + rim)[..., None]
        img = mix(img, np.clip(disc_col, 0, 1), _disc(xx, yy, cx, cy, R, 1.5))
    for _ in range(14):
        sparkle(img, rng.uniform(0, W), rng.uniform(0, H), rng.uniform(8, 20), col(255, 236, 236), 0.45)
    img = vignette(img, 0.3)
    return grain(np.clip(img, 0, 1), rng, 0.02)


def led_grid(W, H, rng):
    """Sunoo (hellblaue LED-Wand auf der Bühne): Raster aus leuchtenden LEDs mit Schein"""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    pitch = 22.0
    gxc = (np.floor(xx / pitch) + 0.5) * pitch
    gyc = (np.floor(yy / pitch) + 0.5) * pitch
    d = np.sqrt((xx - gxc) ** 2 + (yy - gyc) ** 2)
    level = sstep(0.25, 0.85, smooth_noise(H, W, 420, rng, 3))
    wave = 0.5 + 0.5 * np.sin(xx / W * 5.0 + yy / H * 2.0)
    lvl = np.clip(level * 0.75 + wave * 0.35, 0, 1)
    lvl_c = cv2.resize(cv2.resize(lvl, (int(W / pitch) + 1, int(H / pitch) + 1), interpolation=cv2.INTER_AREA),
                       (W, H), interpolation=cv2.INTER_NEAREST)
    dot = sstep(7.5, 5.5, d) * (0.3 + 0.7 * lvl_c)
    base = mix(col(70, 120, 190)[None, None], col(150, 196, 245)[None, None], lvl[..., None])
    img = base * 0.75
    led = mix(col(150, 200, 255)[None, None], col(250, 253, 255)[None, None], (lvl_c ** 1.5)[..., None])
    img = mix(img, led, dot)
    glow = cv2.GaussianBlur(dot, (0, 0), 10) * 1.0 + cv2.GaussianBlur(dot, (0, 0), 45) * 1.1
    img = _screen(img, glow[..., None] * col(150, 205, 255) * 0.6)
    flare = np.exp(-(((xx - W * 0.82) / (0.3 * W)) ** 2 + ((yy - H * 0.2) / (0.5 * H)) ** 2)) * 0.35
    img = _screen(img, flare[..., None] * col(255, 255, 255))
    for _ in range(10):
        sparkle(img, rng.uniform(0, W), rng.uniform(0, H), rng.uniform(10, 26), col(255, 255, 255), 0.6)
    img = vignette(img, 0.18)
    return grain(np.clip(img, 0, 1), rng, 0.015)


def red_studs(W, H, rng):
    """Jay (rote Lederjacke, Nietengürtel): rotes Leder mit schwarzem Nietenband"""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    h = aniso_noise(H, W, 600, 260, 20, rng, 4, 0.5) * 0.6 + smooth_noise(H, W, 8, rng, 2) * 0.6
    h = cv2.GaussianBlur(h, (0, 0), 1.6)
    gx = cv2.Sobel(h, cv2.CV_32F, 1, 0, ksize=5)
    gy = cv2.Sobel(h, cv2.CV_32F, 0, 1, ksize=5)
    nrm = np.sqrt(gx * gx + gy * gy + 0.4)
    diff = np.clip((-gx * 0.5 - gy * 0.86) / nrm, -1, 1)
    img = col(140, 14, 22) + diff[..., None] * col(40, 6, 8) + (np.clip(diff, 0, 1) ** 6)[..., None] * col(255, 150, 140) * 0.35
    sheen = np.exp(-(((xx - yy * 0.9) / W - 0.15) / 0.22) ** 2) * 0.12
    img = img + sheen[..., None] * col(255, 190, 180)
    ang = math.radians(-12)
    for yc, bw in ((H * 0.36, 92), (H * 0.80, 60)):
        v = (yy - yc) * math.cos(ang) - (xx - W / 2) * math.sin(ang)
        u = (xx - W / 2) * math.cos(ang) + (yy - yc) * math.sin(ang)
        band = sstep(bw / 2 + 2, bw / 2 - 2, np.abs(v))
        bc = col(18, 16, 18) + (0.04 * (1 - np.abs(v) / (bw / 2)))[..., None] * col(255, 255, 255) * 0.5
        sh = cv2.GaussianBlur(sstep(bw / 2 + 2, bw / 2 - 2, np.abs(v - 10)), (0, 0), 8)
        img = img * (1 - 0.4 * sh[..., None])
        img = mix(img, bc, band)
        stitch = band * sstep(2.2, 1.0, np.abs(np.abs(v) - (bw / 2 - 9))) * (np.mod(u, 14) < 8)
        img = mix(img, col(80, 76, 72)[None, None], stitch * 0.9)
        pitch = bw * 0.9
        rows = [0.0] if bw < 80 else [-bw * 0.2, bw * 0.2]
        for k, off in enumerate(rows):
            uc = (np.floor((u + k * pitch / 2) / pitch) + 0.5) * pitch - k * pitch / 2
            du, dv = u - uc, v - off
            r = bw * (0.2 if len(rows) == 2 else 0.28)
            dd = np.sqrt(du * du + dv * dv) / r
            stud = np.clip((1 - dd) * r / 1.5 + 0.5, 0, 1)
            z = np.sqrt(np.clip(1 - dd * dd, 0, 1))
            dif = np.clip(-0.45 * du / r - 0.7 * dv / r + 0.55 * z, 0, 1)
            spec = dif ** 20
            metal = col(120, 122, 128)[None, None] * (0.45 + 0.75 * dif[..., None]) + spec[..., None] * 0.9
            shadow = cv2.GaussianBlur(np.clip((1 - np.sqrt((du - 4) ** 2 + (dv - 6) ** 2) / r) * 8, 0, 1), (0, 0), 3)
            img = img * (1 - 0.5 * (shadow * band)[..., None])
            img = mix(img, np.clip(metal, 0, 1), stud)
    img = vignette(img, 0.3)
    return grain(np.clip(img, 0, 1), rng, 0.02)


def blue_concert(W, H, rng):
    """Jake (Bühne, blaue Lichter): tiefblaues Konzertlicht mit Bokeh, Strahlen und Glitzer"""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    img = mix(col(4, 8, 30)[None, None], col(18, 44, 110)[None, None], sstep(0.0, 1.0, 1 - yy / H)[..., None] * 0.7)
    add = np.zeros((H, W, 3), np.float32)
    for k in range(5):                           # Scheinwerfer-Strahlen von oben
        sx = W * (0.1 + 0.2 * k + rng.uniform(-0.05, 0.05))
        a = math.radians(rng.uniform(-25, 25))
        dx, dy = math.sin(a), math.cos(a)
        along = (xx - sx) * dx + (yy + 40) * dy
        across = np.abs((xx - sx) * dy - (yy + 40) * dx)
        beam = np.exp(-(across / (12 + along * 0.12)) ** 2) * sstep(H * 1.2, 0, along) * 0.35
        add = add + beam[..., None] * col(120, 170, 255)
    for _ in range(70):
        r = rng.uniform(6, 50)
        x, y = rng.uniform(0, W), rng.uniform(H * 0.25, H)
        c = [col(90, 150, 255), col(160, 210, 255), col(60, 90, 220), col(230, 240, 255)][rng.integers(0, 4)]
        d = np.sqrt((xx - x) ** 2 + (yy - y) ** 2)
        add = add + (sstep(r, r - 3, d) * (0.6 + 0.4 * d / r) * rng.uniform(0.15, 0.45))[..., None] * c
    haze = smooth_noise(H, W, 260, rng, 3)
    add = add + (sstep(0.5, 0.9, haze) * 0.12)[..., None] * col(100, 150, 255)
    img = _screen(img, add)
    dots = (rng.random((H, W)) > 0.9975).astype(np.float32)
    dots = cv2.GaussianBlur(dots, (0, 0), 0.9) * 2.5
    img = _screen(img, (dots + cv2.GaussianBlur(dots, (0, 0), 5) * 2)[..., None] * col(200, 225, 255))
    for _ in range(16):
        sparkle(img, rng.uniform(0, W), rng.uniform(0, H), rng.uniform(8, 26), col(235, 245, 255), 0.6)
    img = vignette(img, 0.3)
    return grain(np.clip(img, 0, 1), rng, 0.02)


BANNERS = {'coral_night': coral_night, 'navy_leather': navy_leather, 'pearl_curtain': pearl_curtain,
           'candy_swirl': candy_swirl, 'led_grid': led_grid, 'red_studs': red_studs, 'blue_concert': blue_concert,
           'ring_band': ring_band, 'star_split': star_split, 'leopard_purple': leopard_purple, 'satin_purple': lambda W, H, rng: satin(W, H, rng, 'lila'), 'tartan': tartan, 'chain_grate': chain_grate, 'denim': denim, 'racing': racing,
           'leopard': leopard, 'golden': golden, 'marble': marble, 'satin': satin}
