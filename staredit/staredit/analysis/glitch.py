"""Glitch-Übergänge einer Vorlage Bild für Bild messen und nachbauen.

Gemessen wird, wie ein Effektbild der Vorlage aus einem sauberen Nachbarbild entsteht:
* Streifen-Versatz: waagerechte Streifen gegeneinander verschoben (Zeilenversatz, stückweise gleich),
* Welle: Zeilen im Zickzack verschoben (Versatz von Zeile zu Zeile),
* schwarze Teilung: ganze Zeilen schwarz (Bildhälfte weg, Rest zeigt Inhalt).
Der Nachbau verschiebt die Zeilen des eigenen Bildes genauso (Anteile der Bildbreite) und schwärzt dieselben Zeilen.
"""
import numpy as np
import cv2

AW = 256                      # Messbreite


def _gray(f, w=AW):
    g = f if f.ndim == 2 else cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
    h = max(8, int(round(w * g.shape[0] / g.shape[1])))
    return cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)


def black_rows(g, lo=16.0):
    """Zeilen, die (fast) ganz schwarz sind: 85 % der Pixel unter lo (kleine Logos in der Zeile stören nicht)"""
    return np.percentile(g, 85, axis=1) < lo


def black_runs(g, src=None, min_frac=0.06):
    """zusammenhängende schwarze Zeilenbereiche mit harter Kante, die im Quellbild nicht schwarz sind:
    Liste [y0, y1) als Anteile der Bildhöhe"""
    H = g.shape[0]
    br = black_rows(g)
    sb = black_rows(src) if src is not None else np.zeros(H, bool)
    rm = g.mean(axis=1)
    runs = []
    y = 0
    while y < H:
        if not br[y]:
            y += 1
            continue
        e = y
        while e < H and br[e]:
            e += 1
        if max(3, min_frac * H) <= e - y < 0.92 * H and (src is None or sb[y:e].mean() < 0.5):
            inner = float(rm[y:e].mean())
            crisp = True                                         # harte Kante: gleich daneben deutlich heller
            if y > 0:
                crisp &= float(rm[max(0, y - 3):y].max()) - inner > 10
            if e < H:
                crisp &= float(rm[e:min(H, e + 3)].max()) - inner > 10
            if crisp:
                runs.append([round(y / H, 4), round(e / H, 4)])
        y = e
    return runs


def _grad_rows(g):
    return cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)


def _ncc_shifts(g, c, maxs, band=3):
    """NCC je Zeile (über band Zeilen gemittelt) für alle waagerechten Verschiebungen -maxs..maxs (Inhalt von c um s
    nach rechts verschoben ergibt g): Matrix (H, 2*maxs+1)"""
    H, W = g.shape
    gx, cx = _grad_rows(g), _grad_rows(c)
    n = 2 * W
    cc = np.fft.irfft(np.fft.rfft(gx, n, axis=1) * np.conj(np.fft.rfft(cx, n, axis=1)), n, axis=1).astype(np.float32)
    k = np.ones((band, 1), np.float32) / band
    cc = cv2.filter2D(cc, -1, k, borderType=cv2.BORDER_REPLICATE)
    eg = cv2.filter2D((gx ** 2).sum(1, keepdims=True), -1, k, borderType=cv2.BORDER_REPLICATE)[:, 0]
    ec = cv2.filter2D((cx ** 2).sum(1, keepdims=True), -1, k, borderType=cv2.BORDER_REPLICATE)[:, 0]
    idx = np.r_[np.arange(n - maxs, n), np.arange(0, maxs + 1)]          # s = -maxs .. maxs
    return cc[:, idx] / np.sqrt(eg * ec + 1e-3)[:, None], eg, ec


def slice_shifts(g, c, valid=None, lam=1.2, mu=0.04):
    """stückweise gleicher Zeilenversatz von g gegenüber c (dynamische Programmierung über die Zeilen):
    (Versatz je Zeile in Pixeln, mittlere NCC mit Versatz, mittlere NCC ohne Versatz)"""
    H, W = g.shape
    maxs = W // 2
    ncc, eg, ec = _ncc_shifts(g, c, maxs)
    S = ncc.shape[1]
    zero = maxs
    tex = (eg > 0.02 * np.median(eg[eg > 0]) if np.any(eg > 0) else eg > 0) & (ec > 0)
    ok = tex if valid is None else (tex & valid)
    cost = 1.0 - ncc
    cost[:, np.arange(S) != zero] += mu
    cost[~ok] = 0.0                                              # ohne Inhalt: jede Verschiebung gleich gut
    D = cost[0].copy()
    back = np.zeros((H, S), np.int32)
    for y in range(1, H):
        j = int(D.argmin())
        stay = D
        jump = D[j] + lam
        take_jump = jump < stay
        back[y] = np.where(take_jump, j, np.arange(S))
        D = np.where(take_jump, jump, stay) + cost[y]
    path = np.zeros(H, np.int32)
    path[-1] = int(D.argmin())
    for y in range(H - 1, 0, -1):
        path[y - 1] = back[y, path[y]]
    s = path - zero
    if ok.sum() == 0:
        return s, 0.0, 0.0
    q = float(ncc[np.arange(H), path][ok].mean())
    q0 = float(ncc[:, zero][ok].mean())
    return s, q, q0


def wave_shifts(g, valid=None, maxt=10):
    """Zickzack-Versatz innerhalb eines Bildes: Versatz von Zeile zu Zeile messen, aufsummieren, langsame Anteile
    (schräge Kanten, Kamerabewegung) entfernen. (Versatz je Zeile in Pixeln, Stärke, Verbesserung der NCC)"""
    H, W = g.shape
    gx = _grad_rows(g)
    t = np.zeros(H)
    gain = []
    n = 2 * W
    F = np.fft.rfft(gx, n, axis=1)
    cc = np.fft.irfft(F[1:] * np.conj(F[:-1]), n, axis=1)          # Zeile y+1 gegen Zeile y
    e = (gx ** 2).sum(1)
    norm = np.sqrt(e[1:] * e[:-1] + 1e-3)
    idx = np.r_[np.arange(n - maxt, n), np.arange(0, maxt + 1)]
    sub = cc[:, idx] / norm[:, None]
    best = sub.argmax(1)
    t[1:] = best - maxt
    ok = (e[1:] > 0.05 * (np.median(e) + 1e-3))
    if valid is not None:
        ok &= valid[1:] & valid[:-1]
    t[1:][~ok] = 0
    s = np.cumsum(t)
    from scipy.ndimage import gaussian_filter1d
    hp = s - gaussian_filter1d(s, 6.0, mode='nearest')
    vals = hp[valid] if valid is not None and valid.any() else hp
    amp = float(np.std(vals)) if vals.size else 0.0
    # nur in Bildern mit Inhalt (flache Ausblenden haben nur Rauschen) und wenn viele Zeilen versetzt sind
    tex = float(np.median(e[valid] if valid is not None and valid.any() else e)) >= 2000.0
    frac = float((t[1:][ok] != 0).mean()) if ok.any() else 0.0
    return hp, (amp if tex and frac >= 0.2 else 0.0), frac


def _strip_filter(s, ncc, valid, maxs, base, min_gain=0.12):
    """jeder Streifen muss seinen Versatz verdienen: NCC mit Versatz deutlich besser als ohne, sonst zurück auf base"""
    H = len(s)
    out = s.copy()
    y = 0
    while y < H:
        e = y
        while e < H and s[e] == s[y]:
            e += 1
        if s[y] != base:
            rows = np.arange(y, e)[valid[y:e]]
            if rows.size == 0 or float((ncc[rows, s[y] + maxs] - ncc[rows, base + maxs]).mean()) < min_gain:
                out[y:e] = base
        y = e
    return out


def _dilate_max(v, r=2):
    out = v.copy()
    for d in range(1, r + 1):
        out[d:] = np.maximum(out[d:], v[:-d])
        out[:-d] = np.maximum(out[:-d], v[d:])
    return out


def measure(f, src, seam_nb=None):
    """Effektbild f gegen sauberes Nachbarbild src (gleiche Einstellung): (Ergebnis oder None, Güte, Passung).
    seam_nb: Zeilensprünge der Nachbarbilder (Streifenkanten müssen neu sein, Logos/Balken stehen auch dort).
    Ergebnis: {'kind': 'streifen'|'welle'|'teilung', 'black': [[y0, y1], ...] (Anteile der Höhe),
    'rows': Versatz je Zeile als Anteil der Breite (Länge = Messhöhe)}"""
    g, c = _gray(f), _gray(src)
    H, W = g.shape
    runs = black_runs(g, c)
    valid = np.ones(H, bool)
    for y0, y1 in runs:
        valid[int(y0 * H):int(np.ceil(y1 * H))] = False
    valid &= ~black_rows(g)
    out, score, fit = {}, 0.0, 0.0
    if runs:
        out['black'] = runs
        score = 0.5
    if valid.sum() >= 0.15 * H:
        hp, amp, _ = wave_shifts(g, valid)
        if amp >= 1.5:                                            # Zickzack kommt in normalen Bildern nicht vor
            out['rows'] = np.round(np.where(valid, hp, 0) / W, 4).tolist()
            out['kind'] = 'welle'
            score = max(score, 0.5 + 0.1 * amp)
        else:
            maxs = W // 2
            sh, q, q0 = slice_shifts(g, c, valid)
            fit = q
            ncc, _, _ = _ncc_shifts(g, c, maxs)
            sv = sh[valid]
            base = int(np.median(sv)) if sv.size else 0
            sh = _strip_filter(sh, ncc, valid, maxs, base)
            off = np.where(valid, sh - base, 0)
            moved = float((np.abs(off) >= max(3, 0.015 * W))[valid].mean())
            # Streifenkanten müssen neue harte Zeilenkanten sein (im sauberen Bild derselben Stelle nicht da)
            seam = _dilate_max(np.abs(np.diff(g, axis=0)).mean(axis=1), 1)
            other = _dilate_max(np.abs(np.diff(c, axis=0)).mean(axis=1), 2)
            sup = []
            for y in np.where(np.diff(sh) != 0)[0]:
                if abs(int(sh[y + 1]) - int(sh[y])) >= max(6, 0.025 * W) and valid[y] and valid[y + 1]:
                    sup.append(float(seam[y] - other[y]))
            strong = sorted(v for v in sup if v >= 4.0)
            edges_ok = (len(strong) >= 2 and strong[-1] >= 7.0) or (strong and strong[-1] >= 12.0 and moved >= 0.1)
            if q - q0 > 0.08 and q > 0.2 and moved > 0.06 and edges_ok:
                out['rows'] = np.round(off / W, 4).tolist()
                out['kind'] = 'streifen'
                score = max(score, q - q0 + 0.3)
    if 'black' in out and 'kind' not in out:
        out['kind'] = 'teilung'
    return (out or None), score, fit


def best(f, srcs, seam_nb=None):
    """Messung gegen das Nachbarbild, das das Effektbild am besten erklärt (davor oder danach: der Effekt zeigt die
    alte oder die neue Szene). Ein Nachbarbild, zu dem das Bild auch ohne Effekt passt, gewinnt: dann kein Effekt."""
    res, fit_best = None, -1.0
    for c in srcs:
        if c is None:
            continue
        r, _, fit = measure(f, c, seam_nb)
        if fit > fit_best:
            res, fit_best = r, fit
    return res


def features(f):
    """billige Merkmale je Bild (beim Einlesen): schwarze Zeilen, Zickzack-Stärke, Zeilensprünge"""
    g = _gray(f)
    br = black_rows(g)
    amp = wave_shifts(g, ~br)[1] if (~br).sum() > 8 else 0.0
    return {'br': br, 'amp': amp, 'seam': np.abs(np.diff(g, axis=0)).mean(axis=1)}


def is_candidate(fp, fk, fn):
    """lohnt die genaue Messung? fp/fk/fn: Merkmale davor/jetzt/danach (fp/fn dürfen None sein)"""
    nb = [x for x in (fp, fn) if x is not None]
    br = fk['br']
    if 0.06 <= br.mean() <= 0.92 and any(np.mean(br & ~x['br']) > 0.05 for x in nb):
        return True
    if fk['amp'] >= 1.5:
        return True
    if nb:
        d = fk['seam']
        other = np.max([x['seam'] for x in nb], axis=0)
        md = float(np.median(d)) + 1e-3
        if int(np.sum(d - other > max(4.0, 3 * md))) >= 2:            # neue harte Zeilenkanten (Streifen)
            return True
    return False


def scan(frames, bounds, n, radius=6, bad=()):
    """zweiter Durchlauf über die Vorlage (Bilder einzeln, Puffer von ±radius Bildern): Effektbilder finden und gegen
    das nächste saubere Bild derselben Szene davor/danach messen (bad: Bilder, die nicht als Quelle taugen, z. B.
    verwischt oder schwarz). Ergebnis {Bildnummer: Messung}"""
    bad = set(int(b) for b in bad)
    scene = np.zeros(n, int)
    for k, (a0, a1) in enumerate(zip(bounds[:-1], bounds[1:])):
        scene[a0:a1] = k
    buf, feat, cand, out = {}, {}, {}, {}

    def decide(j):
        cand[j] = is_candidate(feat.get(j - 1), feat[j], feat.get(j + 1))

    def process(k):
        if not cand.get(k):
            return
        srcs = []
        for rng in (range(k - 1, k - radius - 1, -1), range(k + 1, k + radius + 1)):
            j = next((j for j in rng if j in buf and j in cand and not cand[j] and j not in bad and scene[j] == scene[k]), None)
            srcs.append(buf[j] if j is not None else None)
        nb = []                                                  # Zeilensprünge der nächsten sauberen Bilder
        for rng in (range(k - 1, k - radius - 1, -1), range(k + 1, k + radius + 1)):
            j = next((j for j in rng if j in feat and j in cand and not cand[j]), None)
            if j is not None:
                nb.append(feat[j]['seam'])
        r = best(buf[k], srcs, np.max(nb, axis=0) if nb else None)
        if r:
            if r.get('black'):                                   # Schärfe nur im sichtbaren Teil messen
                from .transfer import sharp_xy
                g = cv2.cvtColor(buf[k], cv2.COLOR_RGB2GRAY).astype(np.float32)
                m = np.ones(g.shape, bool)
                for y0, y1 in r['black']:
                    m[int(y0 * g.shape[0]):int(np.ceil(y1 * g.shape[0]))] = False
                r['sxy'] = [float(v) for v in sharp_xy(g, m)]
            out[k] = r

    last = -1
    for i, f in frames:
        if i >= n:
            break
        last = i
        buf[i] = _small(f)
        feat[i] = features(buf[i])
        if i - 1 >= 0:
            decide(i - 1)
        if i - radius >= 0:
            process(i - radius)
        for j in [j for j in buf if j < i - 2 * radius - 1]:
            buf.pop(j, None)
            feat.pop(j, None)
    if last >= 0:
        decide(last)
        for k in range(max(0, last - radius + 1), last + 1):
            process(k)
    return out


def _small(f, w=AW):
    h = max(8, int(round(w * f.shape[0] / f.shape[1])))
    return cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA) if f.shape[1] != w else f


def apply(img, gl, W=None, H=None):
    """Glitch auf ein eigenes Bild (float32 0..1, H x W x 3) übertragen"""
    if not gl:
        return img
    H, W = img.shape[:2]
    out = img
    rows = gl.get('rows')
    if rows:
        r = np.asarray(rows, np.float32)
        ys = (np.arange(H) + 0.5) * len(r) / H - 0.5
        if gl.get('kind') == 'streifen':
            sh = r[np.clip(np.round(ys).astype(int), 0, len(r) - 1)]          # harte Streifenkanten
        else:
            sh = np.interp(ys, np.arange(len(r)), r)
        if np.abs(sh).max() * W >= 0.5:
            mx = (np.arange(W, dtype=np.float32)[None, :] - sh[:, None] * W).astype(np.float32)
            my = np.repeat(np.arange(H, dtype=np.float32)[:, None], W, axis=1)
            out = cv2.remap(out, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    for y0, y1 in gl.get('black') or []:
        a, b = int(round(y0 * H)), int(round(y1 * H))
        if b > a:
            out = out.copy() if out is img else out
            out[a:b] = 0.0
    return out
