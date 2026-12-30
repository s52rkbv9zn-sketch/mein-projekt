"""Fotos als Anime-Bilder malen (Anything V3 + Kanten-ControlNet, Gesichter in Gruppenfotos einzeln in groß).

    SD_ANIME=… AI_MODELS=… python3 anime.py SRC_ORDNER CACHE malen   05 06 …     # Stufe 1: ganzes Bild
    …                                       … gesichter 01 03 04                 # Stufe 2: Gesichter nachmalen
    …                                       … fertig   05 06 … OUT_ORDNER        # Stufe 3: hochrechnen, zusammensetzen
Einstellungen je Bild in bilder.json: groesse (Malgröße, Vielfache von 64), ausschnitt [x,y,w,h], flicken (Wasserzeichen/
Schrift wegrechnen), staerke (wie frei gemalt wird), control (Kantentreue), gesichter [[x,y,w,h,"Prompt"], …] im Foto.
"""
import json, os, sys, time
import cv2
import numpy as np
HIER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HIER, '..', '..', 'edit-toolkit', 'ai'))
from anime_sd import NEG
CFG = json.load(open(os.path.join(HIER, 'bilder.json')))


def quelle(src, i):
    c = CFG[i]
    im = cv2.imread(os.path.join(src, i + '.jpg'))
    for x, y, w, h in c.get('flicken', []):
        r = im[y - 8:y + h + 8, max(0, x - 8):x + w + 8].astype(int)
        m = np.zeros(im.shape[:2], np.uint8)
        m[y:y + h, x:x + w] = 255
        im = cv2.inpaint(im, m, 5, cv2.INPAINT_TELEA)
        gl = cv2.GaussianBlur(im, (0, 0), 6)
        w2 = cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), 3)[..., None]
        im = (im * (1 - w2) + gl * w2).astype(np.uint8)
    if 'schrift_weg' in c:                                              # helle Schrift + Schatten in diesem Feld
        x, y, w, h = c['schrift_weg']
        m = np.zeros(im.shape[:2], np.uint8)
        m[y:y + h, x:x + w] = cv2.dilate((im[y:y + h, x:x + w].min(2) > 165).astype(np.uint8), np.ones((15, 15), np.uint8)) * 255
        im = cv2.inpaint(im, m, 9, cv2.INPAINT_TELEA)
    x, y, w, h = c.get('ausschnitt', [0, 0, im.shape[1], im.shape[0]])
    return im, (x, y, w, h)


def schrift(img, t, F):
    """Bildtext neu setzen (Inter 500, an der Vorlage gemessen), weiß mit weichem Schatten"""
    from PIL import Image, ImageDraw, ImageFont
    f = ImageFont.truetype(os.path.join(HIER, 'Inter.ttf'), round(t['groesse'] * F))
    f.set_variation_by_axes([32, 500])
    m = Image.new('L', img.shape[1::-1], 0)
    for z, y in zip(t['zeilen'], t['grundlinie']):
        ImageDraw.Draw(m).text((t['mitte'] * F, y * F), z, fill=255, font=f, anchor='ms')
    a = np.asarray(m, np.float32) / 255
    s = np.clip(cv2.GaussianBlur(a, (0, 0), 5 * F) * 1.1, 0, .55)[..., None]
    a = a[..., None]
    return np.clip(img * (1 - s) * (1 - a) + 255 * a + .5, 0, 255).astype(np.uint8)


def vorbereiten(k, c):
    """Vorlage für das Malmodell: Haut geglättet, Licht und Farbe klarer, halb Zeichenfilter (AnimeGANv3) mit den Farben des Fotos"""
    from anime import stil
    g = stil(k, 'v3_ghibli')
    L = lambda b: cv2.cvtColor(b.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    q, z = L(cv2.bilateralFilter(k, 0, 22, 4)), L(g)
    t = lambda a, r: cv2.GaussianBlur(a, (0, 0), r)
    z[..., 0] += t(q[..., 0], 25) - t(z[..., 0], 25)                    # Licht und Farbe des Fotos, Zeichnung des Filters
    z[..., 1:] += t(q[..., 1:], 6) - t(z[..., 1:], 6)
    m = c.get('zeichenfilter', .5)
    o = q * (1 - m) + z * m
    x = np.clip(o[..., 0] / 100, 0, 1)
    ge = c.get('licht', .82)
    x = np.where(x > .10, x ** ge, x * (.10 ** (ge - 1)) * (x / .10) ** .35)   # Mitten heller, Schwarz bleibt
    o[..., 0] = np.clip(x, 0, 1) * 100
    o[..., 1:] *= c.get('farbe', 1.15)
    return np.clip(cv2.cvtColor(o.astype(np.float32), cv2.COLOR_LAB2BGR) * 255 + .5, 0, 255).astype(np.uint8)


def farbe_zurueck(bild, vorb, c={}):
    """Das Malmodell liefert blasse, graue Farben: Licht (Tonwertkurve) und Farbe (kantentreu, örtlich) der Vorlage zurückholen"""
    L = lambda b: cv2.cvtColor(b.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    z, q = L(bild), L(vorb)
    p = np.linspace(0, 100, 101)
    a, b = np.percentile(z[..., 0], p), np.percentile(q[..., 0], p)
    l = np.interp(z[..., 0], np.maximum.accumulate(a + np.arange(101) * 1e-4), cv2.GaussianBlur(b[None].astype(np.float32), (0, 0), 2)[0])
    tief = lambda x, f, r, e: cv2.ximgproc.guidedFilter(f, x, r, e) if hasattr(cv2, 'ximgproc') else gf(f, x, r, e)
    f = z[..., 0] / 100
    d = tief(q[..., 0] - l.astype(np.float32), f, 13, 1.5e-3)             # Differenz an den Kanten des gemalten Bilds geglättet
    z[..., 0] = l + d * c.get('licht_zurueck', .8)
    for k in (1, 2):
        z[..., k] += tief(q[..., k] - z[..., k], f, 7, 1e-3) * c.get('farbe_zurueck', .95)
    z[..., 0] = np.clip(z[..., 0], 0, 100)
    return np.clip(cv2.cvtColor(z.astype(np.float32), cv2.COLOR_LAB2BGR) * 255 + .5, 0, 255).astype(np.uint8)


def gf(I, x, r, e):
    """kantentreues Glätten von x entlang der Kanten von I (Guided Filter)"""
    B = lambda v: cv2.blur(v, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT_101)
    I, x = I.astype(np.float32), x.astype(np.float32)
    mi, mx = B(I), B(x)
    a = (B(I * x) - mi * mx) / (B(I * I) - mi * mi + e)
    return B(a) * I + B(mx - a * mi)


def malen(src, cache, i, a):
    c = CFG[i]
    im, (x, y, w, h) = quelle(src, i)
    k = cv2.resize(im[y:y + h, x:x + w], tuple(c['groesse']), interpolation=cv2.INTER_AREA)
    k = vorbereiten(k, c)
    out = a.male(k, CFG['stil'] + c['prompt'], neg=NEG + c.get('nicht', ''), staerke=c.get('staerke', .55), control=c.get('control', .8), schritte=c.get('schritte', 13),
                 cfg=c.get('cfg', 7.), seed=c.get('seed', 1), kachel=tuple(c.get('kachel', (104, 72))))
    cv2.imwrite(f'{cache}/{i}_1.png', out)
    cv2.imwrite(f'{cache}/{i}_vgl.jpg', cv2.hconcat([k, out]), [1, 93])


def kasten(f):
    """quadratischer Kopfausschnitt um ein Gesicht [x, y, w, h]"""
    x, y, w, h = f[:4]
    s = 2.3 * max(w, h)
    return x + w / 2 - s / 2, y + h * .42 - s / 2, s


def holen(im, x, y, s, n):
    """Quadrat (x, y, s) in Größe n, Rand gespiegelt"""
    M = np.float32([[n / s, 0, -x * n / s], [0, n / s, -y * n / s]])
    k = n / s
    q = cv2.GaussianBlur(im, (0, 0), .5 / k) if k < .8 else im
    return cv2.warpAffine(q, M, (n, n), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)


def gesichter(src, cache, i, a, nur=None):
    c = CFG[i]
    im, (x0, y0, w0, h0) = quelle(src, i)
    s1 = cv2.imread(f'{cache}/{i}_1.png')
    voll = im.copy()                                                    # Stufe 1 in Fotokoordinaten
    voll[y0:y0 + h0, x0:x0 + w0] = cv2.resize(s1, (w0, h0), interpolation=cv2.INTER_LANCZOS4)
    N = c.get('gesicht_groesse', 448)
    for j, f in enumerate(c['gesichter']):
        if nur is not None and j not in nur:
            continue
        c = dict(CFG[i], **(f[6] if len(f) > 6 else {}))                # je Ausschnitt eigene Werte möglich
        kx, ky, ks = kasten(f)
        alt, foto = holen(voll, kx, ky, ks, N), holen(im, kx, ky, ks, N)
        mi = c.get('gesicht_mischung', .5)                              # Ausgangsbild: halb gemalt, halb Foto (Ähnlichkeit)
        st = cv2.addWeighted(alt, 1 - mi, foto, mi, 0)
        k = cv2.Canny(cv2.bilateralFilter(foto, 7, 30, 5), 40, 110)
        out = a.male(vorbereiten(st, c), CFG['stil'] + c.get('gesicht_vor', 'portrait, face focus, ') + f[4], neg=NEG + c.get('nicht', ''), staerke=c.get('gesicht_staerke', .5), control=c.get('gesicht_control', .75),
                     schritte=c.get('schritte', 13), seed=int(os.environ.get('SEED', c.get('gesicht_seed', 1))) + j, kanten=k, kachel=(104, 72))
        cv2.imwrite(f'{cache}/{i}_g{j}.png', out)
        cv2.imwrite(f'{cache}/{i}_g{j}_vgl.jpg', cv2.hconcat([foto, alt, out]), [1, 92])


def gross(img, faktor, cache_datei=None):
    """Anime-Hochrechnen (RealESRGAN_x4plus_anime_6B) und auf den Zielfaktor verkleinern"""
    from realesrgan_plus import upscale
    if cache_datei:
        import hashlib
        cache_datei = cache_datei.replace('.png', '_' + hashlib.md5(np.ascontiguousarray(img)).hexdigest()[:8] + '.png')
    if cache_datei and os.path.exists(cache_datei):
        g = cv2.imread(cache_datei)
    else:
        g = upscale(np.ascontiguousarray(img[..., ::-1]), name='RealESRGAN_x4plus_anime_6B')[..., ::-1]
        if cache_datei:
            cv2.imwrite(cache_datei, g)
    return g if faktor is None else cv2.resize(g, faktor, interpolation=cv2.INTER_AREA)


def fertig(src, cache, i, ziel):
    c = CFG[i]
    im, (x0, y0, w0, h0) = quelle(src, i)
    H, W = im.shape[:2]
    F = c.get('ausgabe_breite', 1440) / W
    WW, HH = int(round(W * F / 2)) * 2, int(round(H * F / 2)) * 2
    fx, fy = WW / W, HH / H
    s1 = cv2.imread(f'{cache}/{i}_1.png')
    for x, y, w, h in c.get('putzen', []):                              # kleine Malfehler auf glattem Grund wegnehmen
        sx, sy = s1.shape[1] / w0, s1.shape[0] / h0
        m = np.zeros(s1.shape[:2], np.uint8)
        m[max(0, round((y - y0) * sy)):round((y - y0 + h) * sy), max(0, round((x - x0) * sx)):round((x - x0 + w) * sx)] = 255
        s1 = cv2.inpaint(s1, m, 5, cv2.INPAINT_TELEA)
    kl = cv2.resize(im[y0:y0 + h0, x0:x0 + w0], s1.shape[1::-1], interpolation=cv2.INTER_AREA)
    s1 = farbe_zurueck(s1, vorbereiten(kl, c), c)
    X0, Y0, X1, Y1 = round(x0 * fx), round(y0 * fy), round((x0 + w0) * fx), round((y0 + h0) * fy)
    teil = gross(s1, (X1 - X0, Y1 - Y0), f'{cache}/{i}_1x4.png')
    if (w0, h0) == (W, H):
        B = teil.astype(np.float32)
    else:                                                               # Rest des Fotos (leerer Hintergrund) weich geglättet, Naht weich
        g = cv2.resize(cv2.bilateralFilter(im, 0, 18, 6), (WW, HH), interpolation=cv2.INTER_CUBIC)
        B = cv2.GaussianBlur(g, (0, 0), 5 * F).astype(np.float32)
        r = int(c.get('naht', 60) * F)
        t = np.zeros((HH, WW), np.float32)
        a = np.ones(Y1 - Y0, np.float32)
        if Y0 > 0:
            a[:r] = np.linspace(0, 1, r)
        if Y1 < HH:
            a[-r:] = np.minimum(a[-r:], np.linspace(1, 0, r))
        t[Y0:Y1, X0:X1] = a[:, None]
        v = B.copy()
        v[Y0:Y1, X0:X1] = teil
        # Farbe des Rests an der Naht an das Gemalte angleichen
        for kante, zone in ((Y0, slice(0, Y0 + r)), (Y1, slice(Y1 - r, HH))):
            if 0 < kante < HH:
                b = slice(Y0, Y0 + r) if kante == Y0 else slice(Y1 - r, Y1)
                B[zone] += np.median(v[b] - B[b], axis=(0, 1)) if c.get('naht_farbe', True) else 0
        t = (t * t * (3 - 2 * t))[..., None]
        B = B * (1 - t) + v * t
    for j, f in enumerate(c.get('gesichter', [])):
        p = f'{cache}/{i}_g{j}.png'
        if not os.path.exists(p):
            continue
        kx, ky, ks = kasten(f)
        g = cv2.imread(p)
        g = gross(farbe_zurueck(g, vorbereiten(holen(im, kx, ky, ks, g.shape[0]), c), c), None, f'{cache}/{i}_g{j}x4.png')
        n = g.shape[0]
        M = np.float32([[ks * fx / n, 0, kx * fx], [0, ks * fy / n, ky * fy]])
        k = ks * fx / n
        gb = cv2.warpAffine(cv2.GaussianBlur(g, (0, 0), max(.3, .45 / k)), M, (WW, HH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101).astype(np.float32)
        m = np.zeros((HH, WW), np.float32)
        rx, ry = f[5] if len(f) > 5 else (.60, .66)                     # Halbachsen der Maske in Gesichtsbreiten/-höhen
        cv2.ellipse(m, (int((f[0] + f[2] / 2) * fx), int((f[1] + f[3] * .46) * fy)), (int(f[2] * rx * fx), int(f[3] * ry * fy)), 0, 0, 360, 1, -1)
        m = cv2.GaussianBlur(m, (0, 0), f[2] * .07 * fx)[..., None]
        d = ((B - gb) * m).sum((0, 1)) / m.sum()                        # Farbton ans ganze Bild angleichen
        B = B * (1 - m) + (gb + .7 * d) * m
    if c.get('rest') == 'weiss':                                        # freigestelltes Foto: Hintergrund rein weiß, Saum aufgehellt
        w = (im.min(2) > 246).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(w)
        gr = np.isin(lab, [k for k in range(1, n) if st[k, 4] > 250 and k not in {lab[b, a] for a, b in c.get('weiss_nicht', [])}]).astype(np.uint8)
        innen = cv2.erode(gr, np.ones((9, 9), np.uint8), borderValue=1).astype(np.float32)
        saum = cv2.dilate(gr, np.ones((7, 7), np.uint8)).astype(np.float32)
        gz = lambda v, r: cv2.GaussianBlur(cv2.resize(v, (WW, HH), interpolation=cv2.INTER_LINEAR), (0, 0), r * F)[..., None]
        innen, saum = gz(innen, 2), gz(saum, 2)
        hell = np.clip((B.min(2, keepdims=True) - 175) / 45, 0, 1)      # graue Reste am Rand → weiß, Haare und Kleidung bleiben
        B = B + (255 - B) * hell * saum
        B = B * (1 - innen) + 255 * innen
    for x, y, w, h in c.get('aufdruck', []):                            # Schrift auf Kleidung: vom Foto, nur gezeichnet gefiltert
        from anime import stil
        r = 24
        k = cv2.copyMakeBorder(im, r, r, r, r, cv2.BORDER_REFLECT_101)[y:y + h + 2 * r, x:x + w + 2 * r]
        k = cv2.bilateralFilter(gross(k, (round(k.shape[1] * fx), round(k.shape[0] * fy)), f'{cache}/{i}_schrift.png'), 0, 14, 2)
        k = cv2.addWeighted(farbe_zurueck(stil(k, 'v3_ghibli'), k, dict(licht_zurueck=1.)), .5, k, .5, 0)
        px, py = round((x - r) * fx), round((y - r) * fy)
        m = np.zeros((HH, WW), np.float32)
        m[round(y * fy):round((y + h) * fy), round(x * fx):round((x + w) * fx)] = 1
        m = cv2.GaussianBlur(m, (0, 0), 7 * F)
        T = B.copy()
        ya, xa, yb, xb = max(0, py), max(0, px), min(HH, py + k.shape[0]), min(WW, px + k.shape[1])
        T[ya:yb, xa:xb] = k[ya - py:yb - py, xa - px:xb - px]
        rand = (m > .02) & (m < .6)
        T += np.median(B[rand] - T[rand], axis=0)
        B = B * (1 - m[..., None]) + T * m[..., None]
    q = np.clip(B, 0, 255).astype(np.uint8)
    q = cv2.addWeighted(q, 1.35, cv2.GaussianBlur(q, (0, 0), 1.6 * WW / 1440), -.35, 0)          # Linien etwas knackiger
    z = cv2.cvtColor(q.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    x = z[..., 0] / 100
    x = np.clip(x + c.get('klarheit', .22) * (x - cv2.GaussianBlur(x, (0, 0), 11 * WW / 1440)), 0, 1)
    h = c.get('helle', .86)                                             # Haut und Mitten heller, Schwarz und Weiß bleiben
    z[..., 0] = 100 * (x + (np.power(np.maximum(x, 1e-4), h) - x) * np.clip(x / .25, 0, 1))
    z[..., 1:] *= c.get('kraft', 1.06)
    out = np.clip(cv2.cvtColor(z, cv2.COLOR_LAB2BGR) * 255 + .5, 0, 255).astype(np.uint8)
    if 'text' in c:
        os.makedirs(ziel, exist_ok=True)
        cv2.imwrite(f'{ziel}/{i}_ohne_text.png', out)
        out = schrift(out, c['text'], F)
    os.makedirs(ziel, exist_ok=True)
    cv2.imwrite(f'{ziel}/{i}.png', out)
    print(i, out.shape, flush=True)


def main():
    src, cache, was = sys.argv[1:4]
    ids = sys.argv[4:]
    os.makedirs(cache, exist_ok=True)
    if was == 'vorher':
        for i in ids:
            im, (x, y, w, h) = quelle(src, i)
            k = cv2.resize(im[y:y + h, x:x + w], tuple(CFG[i]['groesse']), interpolation=cv2.INTER_AREA)
            cv2.imwrite(f'{cache}/{i}_vorher.jpg', cv2.hconcat([k, vorbereiten(k, CFG[i])]), [1, 92])
    elif was == 'malen':
        from anime_sd import Anime
        a = Anime()
        for i in ids:
            t = time.time()
            print('==', i, flush=True)
            malen(src, cache, i, a)
            print('==', i, 'fertig', round(time.time() - t), 's', flush=True)
    elif was == 'gesichter':                                            # 03 oder 03:0,4 (nur diese Gesichter)
        from anime_sd import Anime
        a = Anime()
        for i in ids:
            i, _, n = i.partition(':')
            t = time.time()
            gesichter(src, cache, i, a, [int(v) for v in n.split(',')] if n else None)
            print('==', i, 'Gesichter fertig', round(time.time() - t), 's', flush=True)
    else:
        for i in ids[:-1]:
            fertig(src, cache, i, ids[-1])


if __name__ == '__main__':
    main()
