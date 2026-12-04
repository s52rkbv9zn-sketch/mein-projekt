"""Art der Verwischung eines Vorlagenbildes: Wisch (linear), Zoom, Drehung, Spirale oder weiche Gauß-Unschärfe.

Je Zelle (8 x 8) wird die Kantenenergie in 8 Richtungen gemessen und mit dem nächsten scharfen Bild derselben Szene
verglichen: die Richtung, in der am meisten Energie verloren geht, ist die Verwischrichtung. In sehr stark
verwischten Bildern zählt zusätzlich die Ausrichtung im Bild selbst (Schlieren). Das Richtungsfeld wird dann mit
den Modellen verglichen: überall gleich = Wisch, strahlenförmig um einen Punkt = Zoom, kreisförmig = Drehung,
schräg dazu = Spirale."""
import numpy as np
import cv2

NDIR = 8
PHI = np.arange(NDIR) * np.pi / NDIR
SIDE = 256
_C2, _S2 = np.cos(2 * PHI), np.sin(2 * PHI)


def gray_small(rgb_or_gray, side=SIDE):
    g = rgb_or_gray
    if g.ndim == 3:
        g = cv2.cvtColor(np.ascontiguousarray(g), cv2.COLOR_RGB2GRAY)
    g = g.astype(np.float32)
    H, W = g.shape
    s = side / float(max(H, W))
    if abs(s - 1.0) > 1e-3:
        g = cv2.resize(g, (max(16, int(round(W * s))), max(16, int(round(H * s)))), interpolation=cv2.INTER_AREA)
    return g


def _grid(H, W, cells=8):
    cs = max(H, W) / float(cells)
    return max(2, int(round(H / cs))), max(2, int(round(W / cs)))


def denergy(g, cells=8):
    """Kantenenergie je Zelle und Richtung (ny x nx x NDIR)"""
    H, W = g.shape
    ny, nx = _grid(H, W, cells)
    g = cv2.GaussianBlur(g, (0, 0), 0.8)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    cs = min(H / ny, W / nx)
    E = []
    for p in PHI:
        d = (gx * np.cos(p) + gy * np.sin(p)) ** 2
        d = cv2.GaussianBlur(d, (0, 0), cs * 0.35)
        E.append(cv2.resize(d, (nx, ny), interpolation=cv2.INTER_AREA))
    return np.stack(E, -1)


def _fit(lr):
    a1 = (lr * _C2).sum(-1) * 2 / NDIR
    b1 = (lr * _S2).sum(-1) * 2 / NDIR
    return 0.5 * np.arctan2(-b1, -a1), np.hypot(a1, b1)


def smear_field(F, A=None, cells=8):
    """Verwischrichtung je Zelle (psi, Bogenmaß, Bildkoordinaten), Gewicht und Gesamtverlust gegenüber dem Anker"""
    EF = denergy(F, cells)
    psi_o, amp_o = _fit(np.log(EF + 1.0))
    if A is None or A.shape != F.shape:
        return psi_o, amp_o, 3.0
    lr = np.log((EF + 1.0) / (denergy(A, cells) + 1.0))
    psi_r, amp_r = _fit(lr)
    loss = float(-lr.mean())
    wo = float(np.clip((loss - 1.0) / 1.5, 0.0, 1.0))              # stark verwischt: Schlieren im Bild selbst
    v = (1 - wo) * amp_r * np.exp(2j * psi_r) + wo * amp_o * np.exp(2j * psi_o)
    return 0.5 * np.angle(v), np.abs(v), loss


_MODELS = {}


def _models(ny, nx, H, W):
    key = (ny, nx, H, W)
    if key not in _MODELS:
        yy, xx = np.mgrid[0:ny, 0:nx].astype(np.float64)
        yy, xx = (yy + 0.5) / ny, (xx + 0.5) / nx
        cs = np.linspace(0.25, 0.75, 11)
        betas = np.arange(0, 180, 10)
        cen, ms, oks = [], [], []
        for cx in cs:
            for cy in cs:
                rad = np.arctan2((yy - cy) * H, (xx - cx) * W)
                ok = np.hypot(yy - cy, (xx - cx) * W / float(H)) > 0.08
                cen.append((float(cx), float(cy)))
                ms.append(np.exp(-2j * (rad[None] + np.radians(betas)[:, None, None])))
                oks.append(ok)
        _MODELS[key] = (cen, betas, np.array(ms), np.array(oks, np.float64))
    return _MODELS[key]


def classify(psi, w, shape):
    """Modellvergleich: dict(kind, angle, cx, cy, lin, rad). angle: Wischrichtung (linear) bzw. Winkel zur
    Strahlrichtung (Spirale), Grad"""
    H, W = shape
    ny, nx = psi.shape
    tot = float(w.sum()) + 1e-9
    v = w * np.exp(2j * psi)
    s = v.sum()
    lin = float(abs(s) / tot)
    lin_ang = float(np.degrees(np.angle(s) / 2.0)) % 180.0
    cen, betas, ms, oks = _models(ny, nx, H, W)
    sc = np.real(v[None, None] * ms) * oks[:, None]
    sc = sc.sum((2, 3)) / tot                                        # (Mittelpunkte, Winkel)
    k, j = np.unravel_index(int(np.argmax(sc)), sc.shape)
    rad = float(sc[k, j])
    cx, cy = cen[k]
    beta = int(betas[j])
    res = {'lin': round(lin, 3), 'rad': round(rad, 3), 'cx': round(cx, 3), 'cy': round(cy, 3)}
    if max(lin, rad) < 0.45:
        res.update(kind='gauss', angle=0.0)
    elif rad >= 0.5 and rad > lin + 0.12:
        if beta <= 10 or beta >= 170:
            kind = 'zoom'
        elif 65 <= beta <= 115:
            kind = 'spin'
        else:
            kind = 'spiral'
        res.update(kind=kind, angle=float(beta))
    elif lin >= 0.45:
        res.update(kind='linear', angle=round(lin_ang, 1), cx=0.5, cy=0.5)
    else:
        res.update(kind='gauss', angle=0.0)
    return res


def _norm(g):
    """Kontrast angleichen (Blitze/Abdunkeln sollen nicht als Unschärfe zählen): Spannweite des groben Bildes"""
    sm = cv2.resize(g, (16, 16), interpolation=cv2.INTER_AREA)
    lo, hi = np.percentile(sm, [5, 95])
    return (g - float(lo)) * (100.0 / max(float(hi - lo), 4.0))


def fit_strength(F, A, kind, angle=0.0, cx=0.5, cy=0.5):
    """Stärke der Verwischung wie in der Vorlage: Länge L der Verwischung nach Art plus weiche Unschärfe sigma (Pixel
    dieser Bildgröße), so dass das verwischte scharfe Bild A dieselbe Kantenenergie je Zelle und Richtung hat wie F"""
    from ..effects.smear import smear
    f, a = _norm(F), _norm(A)
    lf = np.log(denergy(f) + 1.0)
    ea = denergy(a)
    w = (np.log(ea.sum(-1) + 1.0) > 2.0).astype(np.float64) + 0.05         # Zellen mit Zeichnung zählen

    def cost(L, sg):
        X = smear(a, kind, L, cx, cy, angle) if L >= 0.6 else a
        if sg > 0.25:
            X = cv2.GaussianBlur(X, (0, 0), sg)
        d = (np.log(denergy(X) + 1.0) - lf) ** 2
        return float((d.mean(-1) * w).sum() / w.sum())
    Ls = [0.0, 2.0, 3.0, 4.5, 6.5, 9.0, 13.0, 18.0, 25.0, 35.0, 50.0, 70.0, 100.0]
    ss = [0.0, 0.7, 1.2, 2.0, 3.0, 4.5, 6.5, 9.0]
    L = min(Ls, key=lambda v: cost(v, 0.0))
    sg = min(ss, key=lambda v: cost(L, v))
    L = min(Ls, key=lambda v: cost(v, sg))
    sg = min(ss, key=lambda v: cost(L, v))
    # fein: zwischen den Nachbarwerten
    for _ in range(2):
        L = min([L * 0.85, L, L * 1.15] if L > 0 else [0.0, 1.0], key=lambda v: cost(v, sg))
        sg = min([sg * 0.8, sg, sg * 1.25] if sg > 0 else [0.0, 0.4], key=lambda v: cost(L, v))
    return float(L), float(sg)


SYN = 96                                                             # Seitenlänge für die Analyse durch Synthese


def _warp_sim(a, th, z, dx, dy):
    h, w = a.shape
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(th), float(z))
    M[0, 2] += dx * w
    M[1, 2] += dy * w
    return cv2.warpAffine(a, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def _disk(h, w):
    yy, xx = np.mgrid[0:h, 0:w]
    return np.hypot((xx + 0.5) / w - 0.5, (yy + 0.5) / h - 0.5) < 0.47     # Ecken zählen nicht (Ränder, Logos)


def _ncc(x, y, m):
    x, y = x[m] - x[m].mean(), y[m] - y[m].mean()
    return float((x * y).sum() / (np.sqrt((x * x).sum() * (y * y).sum()) + 1e-9))


def align_anchor(f, a):
    """scharfes Bild a auf das verwischte f legen: Zoom, Drehung und Versatz der Kamera zwischen beiden (weichgezeichnet
    verglichen, Versatz per Phasenkorrelation). Gibt (Drehung Grad, Zoom, dx, dy in Bildbreiten) zurück."""
    h, w = f.shape
    m = _disk(h, w)
    fb = cv2.GaussianBlur(f, (0, 0), 1.0)
    best = None
    for th in np.arange(-10.0, 10.1, 2.5):
        for z in (0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1):
            wa = _warp_sim(a, th, z, 0.0, 0.0)
            for sg in (2.0, 5.0):
                wb = cv2.GaussianBlur(wa, (0, 0), sg)
                (sx, sy), _ = cv2.phaseCorrelate(np.float64(wb), np.float64(cv2.GaussianBlur(f, (0, 0), sg)))
                cands = [(0.0, 0.0)]
                if abs(sx) < 0.35 * w and abs(sy) < 0.35 * h and (abs(sx) > 0.5 or abs(sy) > 0.5):
                    cands.append((sx / w, sy / w))
                for dx, dy in cands:
                    x = cv2.GaussianBlur(_warp_sim(a, th, z, dx, dy), (0, 0), sg) if (dx or dy) else wb
                    sc = _ncc(x, fb, m)
                    if best is None or sc > best[0]:
                        best = (sc, th, z, dx, dy, sg)
    sc, th, z, dx, dy, sg = best
    for step in (1.0, 0.5):
        for th2 in th + np.array([-1.25, 0.0, 1.25]) * step:
            for z2 in z * (1.0 + np.array([-0.025, 0.0, 0.025]) * step):
                for dx2 in dx + np.array([-0.03, 0.0, 0.03]) * step:
                    for dy2 in dy + np.array([-0.03, 0.0, 0.03]) * step:
                        x = cv2.GaussianBlur(_warp_sim(a, th2, z2, dx2, dy2), (0, 0), sg)
                        s2 = _ncc(x, fb, m)
                        if s2 > best[0]:
                            best = (s2, th2, z2, dx2, dy2, sg)
        sc, th, z, dx, dy, sg = best
    return float(th), float(z), float(dx), float(dy)


def _bands(x):
    """tief- und bandpassgefiltert: grobe Helligkeit und die Schlieren (Richtung, Länge) getrennt vergleichen"""
    return cv2.GaussianBlur(x, (0, 0), 1.5), cv2.GaussianBlur(x, (0, 0), 0.6) - cv2.GaussianBlur(x, (0, 0), 2.25)


def synth_fit(F, A, align=True):
    """Analyse durch Synthese: Art (Wisch/Zoom/Drehung/Spirale/weich), Richtung bzw. Mittelpunkt, Länge und weicher
    Anteil, mit denen das (auf F ausgerichtete) scharfe Bild A dem verwischten Bild F am ähnlichsten wird. Längen und
    weicher Anteil in Bildbreiten. Zuverlässiger als das Richtungsfeld allein, wenn sich zwischen Anker und Bild die
    Kamera bewegt hat (Zoom, Drehung) oder mehrere Verwischungen zusammenkommen."""
    from ..effects.smear import smear
    H, W = F.shape
    s = SYN / float(max(H, W))
    size = (max(16, int(round(W * s))), max(16, int(round(H * s))))
    f = cv2.resize(_norm(F), size, interpolation=cv2.INTER_AREA)
    a = cv2.resize(_norm(A), size, interpolation=cv2.INTER_AREA)
    w = float(size[0])
    al = align_anchor(f, a) if align else (0.0, 1.0, 0.0, 0.0)
    a = _warp_sim(a, *al)
    m = _disk(size[1], size[0])
    fl, fbp = _bands(f)
    softs = {}

    def soft_img(sg):
        k = round(sg, 4)
        if k not in softs:
            softs[k] = cv2.GaussianBlur(a, (0, 0), sg * w) if sg * w > 0.25 else a
        return softs[k]

    def score(kind, beta, cx, cy, L, sg):
        x = soft_img(sg)
        if L * w >= 0.6:
            x = smear(x, kind, L * w, cx, cy, beta)
        lo, bp = _bands(x)
        return 0.5 * _ncc(lo, fl, m) + 0.5 * _ncc(bp, fbp, m)
    Ls = (0.03, 0.06, 0.12, 0.2, 0.3, 0.42)
    sgs = (0.0, 0.01, 0.02)
    gauss = max((score('gauss', 0, 0.5, 0.5, 0.0, sg), sg) for sg in (0.0, 0.005, 0.01, 0.02, 0.035, 0.05))
    res = []
    for sg in sgs:
        for L in Ls:
            for ang in range(0, 180, 15):
                res.append((score('linear', ang, 0.5, 0.5, L, sg), 'linear', float(ang), 0.5, 0.5, L, sg))
            for kind, beta in (('spin', 90.0), ('zoom', 0.0), ('spiral', 45.0), ('spiral', 135.0)):
                res.append((score(kind, beta, 0.5, 0.5, L, sg), kind, beta, 0.5, 0.5, L, sg))
    best = max(res)
    if best[1] != 'linear':                                          # Mittelpunkt und Winkel zur Strahlrichtung suchen
        L0 = best[5]
        for cx in (0.3, 0.5, 0.7):
            for cy in (0.3, 0.5, 0.7):
                for beta in range(0, 180, 30):
                    for L in (L0 * 0.7, L0, L0 * 1.4):
                        sc = score('spiral', float(beta), cx, cy, L, best[6])
                        if sc > best[0]:
                            best = (sc, 'spiral', float(beta), cx, cy, L, best[6])
    # fein: Richtung, Länge, weicher Anteil nacheinander
    for _ in range(2):
        sc0, kind, beta, cx, cy, L, sg = best
        opts = [(beta + d) % 180.0 for d in (-10.0, -5.0, 5.0, 10.0)]
        for b2 in opts:
            k2 = kind if kind == 'linear' else 'spiral'
            sc = score(k2, b2, cx, cy, L, sg)
            if sc > best[0]:
                best = (sc, k2, b2, cx, cy, L, sg)
        sc0, kind, beta, cx, cy, L, sg = best
        for L2 in (L * 0.8, L * 0.9, L * 1.12, L * 1.25):
            sc = score(kind, beta, cx, cy, min(L2, 0.6), sg)
            if sc > best[0]:
                best = (sc, kind, beta, cx, cy, min(L2, 0.6), sg)
        sc0, kind, beta, cx, cy, L, sg = best
        for sg2 in (sg * 0.6, sg * 1.5, sg + 0.005, max(0.0, sg - 0.005)):
            sc = score(kind, beta, cx, cy, L, sg2)
            if sc > best[0]:
                best = (sc, kind, beta, cx, cy, L, sg2)
    sc, kind, beta, cx, cy, L, sg = best
    if kind == 'spiral':
        if beta <= 10 or beta >= 170:
            kind, beta = 'zoom', 0.0
        elif 65 <= beta <= 115:
            kind, beta = 'spin', 90.0
    out = {'kind': kind, 'angle': round(float(beta), 1), 'cx': round(float(cx), 3), 'cy': round(float(cy), 3),
           'length': round(float(L), 4), 'soft': round(float(sg), 4), 'syn': round(float(sc), 4),
           'syn_gain': round(float(sc - gauss[0]), 4), 'align': [round(v, 4) for v in al]}
    if sc - gauss[0] < 0.012:                                        # Verwischung erklärt nichts besser als weich
        out.update(kind='gauss', angle=0.0, cx=0.5, cy=0.5, length=0.0, soft=round(float(gauss[1]), 4))
    return out


def blur_kind(F, A=None, strength=True):
    """F: verwischtes Bild, A: scharfes Bild derselben Szene (oder None); Grau oder RGB, beliebige Größe.
    Mit Anker und strength: zusätzlich 'length' und 'soft' (Anteile der Bildbreite) wie in der Vorlage."""
    f = gray_small(F)
    a = gray_small(A) if A is not None else None
    psi, w, loss = smear_field(f, a)
    r = classify(psi, w, f.shape)
    r['loss'] = round(loss, 3)
    if strength and a is not None and a.shape == f.shape:
        # deutliche Unschärfe mit Anker: Art, Richtung und Stärke durch Nachstellen bestimmen (Kamera dazwischen
        # ausgeglichen); das Richtungsfeld allein verwechselt schräge Wische mit Drehungen, wenn gezoomt wurde
        sy = synth_fit(f, a)
        for k in ('kind', 'angle', 'cx', 'cy', 'syn', 'syn_gain', 'align'):
            r[k] = sy[k]
        if sy['kind'] != 'gauss':
            r['length'], r['soft'] = sy['length'], sy['soft']
    return r
