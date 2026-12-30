"""Fotos als Manga-Bilder (schwarz-weiß, Tusche + Rasterfolie). Baut auf den fertigen Bildern von anime.py auf.

    SD_ANIME=… AI_MODELS=… RVM_MODEL=… python3 manga.py FERTIG_ORDNER CACHE malen|gesichter|fertig 01 03:2,4 … [OUT_ORDNER]
FERTIG_ORDNER: farbige Bilder NN.png aus anime.py (Wasserzeichen weg, Schrift auf Kleidung richtig).
Einstellungen: bilder.json (Prompts, Gesichter) + manga.json (Hintergrund, Helligkeit, eigene Prompts).
"""
import json, os, re, sys, time
import cv2
import numpy as np
from anime import CFG, HIER, holen, gross
from raster import tusche, glatt
MCFG = json.load(open(os.path.join(HIER, 'manga.json')))
STIL = 'masterpiece, best quality, (manga:1.2), (monochrome, greyscale:1.2), clean ink lineart, screentone, '
NEIN = ('nsfw, nude, lowres, bad anatomy, bad hands, text, speech bubble, error, extra digit, worst quality, low quality, '
        'jpeg artifacts, signature, watermark, blurry, color, photo, realistic, 3d, wrinkles, beard, child')


def cfg(i):
    return {**CFG[i], **MCFG['alle'], **MCFG.get(i, {})}


def ausschnitt(f, c):
    """Kopfausschnitt wie in anime.py, aber wählbar eng (gk = Seite in Gesichtsgrößen): eng = Augen und Mund sauberer gezeichnet"""
    s = c.get('gk', 2.3) * max(f[2:4])
    return f[0] + f[2] / 2 - s / 2, f[1] + f[3] * .42 - s / 2, s


def ohne_farbe(p):
    p = re.sub(r'\(dark brown eyes:1\.3\)|\(black eyes:1\.3\)|brown eyes', '(black eyes:1.3), beautiful detailed eyes', p)
    p = re.sub(r'\b(dark blue|olive green|muted colors|blue|red|yellow|pink|green|warm|dark grey) ?', '', p)
    p = re.sub(r'\b(stage light|light|stage|night|fog|background|dark background|concert)\b(?=,|$)', '', p)
    return ', '.join(t.strip() for t in p.split(',') if t.strip())


def matte(bild, datei):
    """Person 0…1 (RobustVideoMatting), im Cache"""
    if not os.path.exists(datei):
        import onnxruntime as ort
        sys.path.insert(0, os.path.join(HIER, '..', 'gta-hyunjin'))
        from matte import matte as rvm
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        s = ort.InferenceSession(os.environ['RVM_MODEL'], so, providers=['CPUExecutionProvider'])
        k = 1280 / max(bild.shape[:2])
        cv2.imwrite(datei, (rvm(s, cv2.resize(bild, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), 4, 576)[0] * 255).astype(np.uint8))
    return cv2.resize(cv2.imread(datei, 0), bild.shape[1::-1], interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255


def vorlage(src, cache, i):
    """Graubild mit hellem Hintergrund, Haut hell: Ausgang für das Malen"""
    c = cfg(i)
    b = cv2.imread(f'{src}/{i}_ohne_text.png' if os.path.exists(f'{src}/{i}_ohne_text.png') else f'{src}/{i}.png')
    m = matte(b, f'{cache}/{i}_matte.png')
    if 'FOTOS' in os.environ:                                           # Matte des Fotos dazu: jede für sich hat Lücken
        f = matte(cv2.imread(f"{os.environ['FOTOS']}/{i}.jpg"), f'{cache}/{i}_matte_foto.png')
        f = cv2.resize(f, m.shape[::-1], interpolation=cv2.INTER_CUBIC)
        m = f if c.get('nur_foto_matte') else np.maximum(m, f)
    for x, y, w, h, *art in c.get('person', []):                        # sicher Person (Anteile 0…1): dunkle Kleidung, mit 'hell' helle
        H, W = m.shape
        s = np.s_[int(y * H):int((y + h) * H), int(x * W):int((x + w) * W)]
        v = cv2.GaussianBlur(b, (0, 0), 3)[s].max(2) / 255
        m[s] = np.maximum(m[s], glatt(v, .45, .58) if art else 1 - glatt(v, .25, .40))
    for wert, schl in ((1, 'voll'), (0, 'leer')):                       # von Hand: Vielecke sicher Person / sicher leer (Punkte im fertigen Bild)
        for pol in c.get(schl, []):
            z = np.zeros(m.shape, np.float32)
            cv2.fillPoly(z, [np.int32(pol)], 1)
            z = cv2.GaussianBlur(z, (0, 0), 3)
            m = np.maximum(m, z) if wert else m * (1 - z)
    g = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    p = g[m > .9]
    lo, hi = np.percentile(p, 1), np.percentile(p, c.get('haut', 90))
    g = np.clip((g - lo) / (hi - lo) * .93, 0, 1) ** c.get('gamma', .85)
    a = glatt(m, .15, .85)
    if c['grund'] != 'bild':
        g = g * a + .97 * (1 - a)
    return np.clip(g * 255 + .5, 0, 255).astype(np.uint8), m


def malen(src, cache, i, a):
    c = cfg(i)
    g, m = vorlage(src, cache, i)
    H, W = g.shape
    x, y, w, h = [v / q for v, q in zip(c['ausschnitt'], c['foto'] * 2)] if 'ausschnitt' in c else (0, 0, 1, 1)
    k = cv2.cvtColor(cv2.resize(g[int(y * H):int((y + h) * H), int(x * W):int((x + w) * W)], tuple(c['groesse']), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    p = ohne_farbe(c.get('mprompt', c['prompt'])) + ('' if c['grund'] == 'bild' else ', white background, simple background')
    o = a.male(k, STIL + p, neg=NEIN + ohne_farbe(c.get('mnicht', '')), staerke=c['mstaerke'], control=c['mcontrol'], schritte=c['mschritte'], cfg=8., seed=int(os.environ.get('SEED', c.get('mseed', 3))),
               kachel=tuple(c.get('kachel', (104, 72))))
    cv2.imwrite(f'{cache}/{i}_1.png', cv2.cvtColor(o, cv2.COLOR_BGR2GRAY))
    cv2.imwrite(f'{cache}/{i}_vgl.jpg', cv2.hconcat([k, o]), [1, 93])


def gesichter(src, cache, i, a, nur=None):
    g, _ = vorlage(src, cache, i)
    F = g.shape[1] / CFG_FOTO(i)[0]
    for j, f in enumerate(CFG[i]['gesichter']):
        if nur is not None and j not in nur:
            continue
        c = {**cfg(i), **MCFG.get(f'{i}_{j}', {})}
        kx, ky, ks = [v * F for v in ausschnitt(f, c)]
        N = c['gesicht_n']
        st = cv2.cvtColor(holen(g, kx, ky, ks, N), cv2.COLOR_GRAY2BGR)
        o = a.male(st, STIL + c.get('gesicht_vor', 'portrait, face focus, ') + ohne_farbe(c.get('mprompt_g', f[4])) + ', white background', neg=NEIN + ohne_farbe(c.get('mnicht', '')),
                   staerke=c['gstaerke'], control=c['gcontrol'], schritte=c['mschritte'], cfg=8., seed=int(os.environ.get('SEED', c.get('gseed', 3))) + j, kachel=(104, 72))
        cv2.imwrite(f'{cache}/{i}_g{j}.png', cv2.cvtColor(o, cv2.COLOR_BGR2GRAY))
        cv2.imwrite(f'{cache}/{i}_g{j}_vgl.jpg', cv2.hconcat([st, o]), [1, 92])


def CFG_FOTO(i):
    return MCFG[i]['foto']


def fertig(src, cache, i, ziel):
    c = cfg(i)
    vor, m = vorlage(src, cache, i)
    H, W = vor.shape
    F = W / c['foto'][0]
    s1 = cv2.imread(f'{cache}/{i}_1.png')
    B = vor.astype(np.float32)
    x, y, w, h = c.get('ausschnitt', [0, 0] + c['foto'])
    X0, Y0, X1, Y1 = [round(v * F) for v in (x, y, x + w, y + h)]
    X1, Y1 = min(X1, W), min(Y1, H)
    if (X0, Y0, X1, Y1) != (0, 0, W, H) and c['grund'] != 'bild':
        B[:] = 247
    B[Y0:Y1, X0:X1] = cv2.cvtColor(gross(s1, (X1 - X0, Y1 - Y0), f'{cache}/{i}_1x4.png'), cv2.COLOR_BGR2GRAY)
    if c['grund'] == 'bild' and (Y0 > 8 or Y1 < H - 8):                      # Rest über/unter dem gemalten Teil: Wand und Boden ohne Naht weiterführen
        if Y0 > 0:
            t = np.linspace(1, 0, Y0, dtype=np.float32)[:, None]
            B[:Y0] = np.median(B[Y0 + 4:Y0 + 24]) * (1 - .35 * t)
            r = int(.03 * H)
            k = np.linspace(0, 1, r, dtype=np.float32)[:, None]
            B[Y0:Y0 + r] = B[Y0:Y0 + r] * k + np.median(B[Y0 + 4:Y0 + 24]) * (1 - k)
        if Y1 < H:
            z = cv2.GaussianBlur(B[Y1 - 14:Y1 - 2].mean(0, keepdims=True), (0, 0), 14)
            k = np.clip(np.arange(H - Y1 + 160, dtype=np.float32) / 200, 0, 1)[:, None]
            k = k * k * (3 - 2 * k)
            B[Y1:] = z
            B[Y1 - 160:] = B[Y1 - 160:] * (1 - k) + 18 * k
    for j, f in enumerate(c.get('gesichter', [])):
        p = f'{cache}/{i}_g{j}.png'
        if not os.path.exists(p) or j in c.get('ohne_gesicht', []):
            continue
        kx, ky, ks = [v * F for v in ausschnitt(f, c)]
        g = cv2.cvtColor(gross(cv2.imread(p), None, f'{cache}/{i}_g{j}x4.png'), cv2.COLOR_BGR2GRAY)
        k = ks / g.shape[0]
        gb = cv2.warpAffine(cv2.GaussianBlur(g, (0, 0), max(.3, .45 / k)), np.float32([[k, 0, kx], [0, k, ky]]), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101).astype(np.float32)
        z = np.zeros((H, W), np.float32)
        rx, ry = f[5] if len(f) > 5 else (.62, .68)
        cv2.ellipse(z, (int((f[0] + f[2] / 2) * F), int((f[1] + f[3] * .46) * F)), (int(f[2] * rx * F), int(f[3] * ry * F)), 0, 0, 360, 1, -1)
        if 'nur_mund' in c:                                             # nur diese Ellipse (Mitte, Halbachsen im fertigen Bild) übernehmen
            z[:] = 0
            x, y, rx, ry = c['nur_mund']
            cv2.ellipse(z, (x, y), (rx, ry), 0, 0, 360, 1, -1)
        z = cv2.GaussianBlur(z, (0, 0), 9 if 'nur_mund' in c else f[2] * .06 * F)
        q = lambda v: np.percentile(v[z > .9], 80)                      # Haut gleich hell wie im ganzen Bild
        gb = np.clip(gb * np.clip(q(B) / q(gb), .8, 1.3), 0, 255)
        B = B * (1 - z) + gb * z
    for x, y, w, h in c.get('aufdruck', []):                            # Schrift auf Kleidung aus der Vorlage
        z = np.zeros((H, W), np.float32)
        z[round(y * F):round((y + h) * F), round(x * F):round((x + w) * F)] = 1
        z = cv2.GaussianBlur(z, (0, 0), 7 * F)
        r = (z > .02) & (z < .6)
        B = B * (1 - z) + np.clip(vor + np.median(B[r] - vor[r]), 0, 255) * z
    for x, y, w, h in c.get('weg', []):                                 # kleine Malfehler auf glatter Haut (Stelle im fertigen Bild)
        z = np.zeros((H, W), np.uint8)
        z[y:y + h, x:x + w] = 255
        B = cv2.inpaint(np.clip(B, 0, 255).astype(np.uint8), z, 5, cv2.INPAINT_TELEA).astype(np.float32)
    for k, pol in c.get('dunkler', []):                                 # Fläche abdunkeln (z. B. Haare, die zu hell gemalt wurden)
        z = np.zeros((H, W), np.float32)
        cv2.fillPoly(z, [np.int32(pol)], 1)
        z = cv2.GaussianBlur(z, (0, 0), 4)
        B = B * (1 - z) + np.minimum(B, 40 + B * k) * z
    out = tusche(np.clip(B, 0, 255).astype(np.uint8), m, art=c['grund'], **c.get('druck', {}))
    os.makedirs(ziel, exist_ok=True)
    if 'text' in c:
        cv2.imwrite(f'{ziel}/{i}_ohne_text.png', out)
        out = schrift(out, c['text'], F)
    cv2.imwrite(f'{ziel}/{i}.png', out)
    print(i, out.shape, flush=True)


def schrift(img, t, F):
    """Bildtext schwarz mit weißem Saum (wie im Manga)"""
    from PIL import Image, ImageDraw, ImageFont
    f = ImageFont.truetype(os.path.join(HIER, 'Inter.ttf'), round(t['groesse'] * F))
    f.set_variation_by_axes([32, 600])
    m = Image.new('L', img.shape[1::-1], 0)
    for z, y in zip(t['zeilen'], t['grundlinie']):
        ImageDraw.Draw(m).text((t['mitte'] * F, y * F), z, fill=255, font=f, anchor='ms')
    a = np.asarray(m, np.float32) / 255
    s = cv2.GaussianBlur(cv2.dilate(a, cv2.getStructuringElement(2, (int(12 * F) | 1,) * 2)), (0, 0), 1.2 * F)[..., None]
    a = a[..., None]
    return np.clip((img * (1 - s) + 255 * s) * (1 - a) + 12 * a + .5, 0, 255).astype(np.uint8)


def main():
    src, cache, was = sys.argv[1:4]
    ids = sys.argv[4:]
    os.makedirs(cache, exist_ok=True)
    if was == 'vorlage':
        for i in ids:
            cv2.imwrite(f'{cache}/{i}_vorlage.jpg', vorlage(src, cache, i)[0])
    elif was == 'fertig':
        for i in ids[:-1]:
            fertig(src, cache, i, ids[-1])
    else:
        from anime_sd import Anime
        a = Anime()
        for i in ids:
            i, _, n = i.partition(':')
            t = time.time()
            malen(src, cache, i, a) if was == 'malen' else gesichter(src, cache, i, a, [int(v) for v in n.split(',')] if n else None)
            print('==', i, was, 'fertig', round(time.time() - t), 's', flush=True)


if __name__ == '__main__':
    main()
