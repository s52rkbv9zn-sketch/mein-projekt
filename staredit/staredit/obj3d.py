"""3D-Objekte wie die Video-Star-Ebene „3D-Objekt“ (Würfel, Platte, Kugel, Röhre): der Clip-Inhalt (Video, Bild,
Farbe, Form) liegt als Textur auf den Flächen, gedreht um x/y/z mit Keyframes, mit Perspektive und Licht.

Gerechnet wird je Bildpunkt (Strahl von der Kamera ins Objekt, exakte Schnittpunkte für Quader, Kugel und Zylinder),
mit 2-fach-Überabtastung für glatte Kanten; die Textur wird vorher auf die nötige Größe verkleinert (kein Flimmern).
Die 2D-Transformation des Clips (Position, Größe, Drehung, Kippen, Eltern-Ebene) wirkt danach auf das Bild des Objekts.

Koordinaten: Kamera im Ursprung, x rechts, y unten, z ins Bild. Das Objekt sitzt bei z = Abstand, eine Fläche in der
Objektmitte erscheint 1:1 (Größe 1 = Höhe des Bildes)."""
import math

import cv2
import numpy as np

from . import anim

SHAPES = ('cube', 'plate', 'sphere', 'tube')
SHAPE_LABELS = {'cube': 'Würfel', 'plate': 'Platte', 'sphere': 'Kugel', 'tube': 'Röhre'}
FACES = ('front', 'back', 'right', 'left', 'top', 'bottom')
FACE_LABELS = {'front': 'vorne', 'back': 'hinten', 'right': 'rechts', 'left': 'links', 'top': 'oben', 'bottom': 'unten'}

DEFAULTS = {
    'shape': 'cube',
    'rot_x': 0.0, 'rot_y': 0.0, 'rot_z': 0.0,   # Grad, Reihenfolge: erst z, dann x (kippen), dann y (drehen)
    'size': 0.6,          # Höhe des Objekts (Anteil der Bildhöhe)
    'aspect': None,       # Breite/Höhe der Vorderseite (Platte; None = wie die Textur, Würfel immer 1)
    'depth': 0.04,        # Dicke der Platte (Anteil der Höhe)
    'height': 1.2,        # Höhe der Röhre (Anteil des Durchmessers)
    'fov': 40.0,          # Blickwinkel der Kamera (Grad, senkrecht): klein = flach, groß = starke Perspektive
    'light': 0.35,        # Stärke der Schattierung (0 = flach, 1 = stark)
    'inside': 0.55,       # Helligkeit der Innenseite (Röhre)
    'edge_color': [0.92, 0.92, 0.92],   # Kanten der Platte
    'repeat': 2,          # Kugel/Röhre: wie oft die Textur rundherum liegt (2 = vorne das ganze Bild)
    'faces': {},          # eigene Inhalte je Fläche: {'right': {'media': ID, 'src_in': s}, ...}
}
ANIMATABLE = ('rot_x', 'rot_y', 'rot_z', 'size', 'depth', 'height', 'fov', 'light', 'inside', 'edge_color', 'aspect')
RANGES = {'rot_x': (-3600, 3600), 'rot_y': (-3600, 3600), 'rot_z': (-3600, 3600), 'size': (0.02, 4.0),
          'aspect': (0.1, 10.0), 'depth': (0.0, 1.0), 'height': (0.05, 6.0), 'fov': (5.0, 120.0), 'light': (0.0, 1.0),
          'inside': (0.0, 1.0), 'repeat': (1, 8)}
_L = np.array([-0.35, -0.55, -1.0])
LIGHT_DIR = _L / np.linalg.norm(_L)                  # zum Licht hin: von vorne oben links


def params(spec, t):
    """Werte zur Clip-Zeit t (Keyframes ausgewertet, Bereiche begrenzt)"""
    v = {}
    for k, d in DEFAULTS.items():
        x = spec.get(k, d)
        if k in ANIMATABLE and x is not None:
            try:
                x = anim.value(x, t)
            except (TypeError, ValueError, KeyError, IndexError):
                x = d
        v[k] = x
    if v['shape'] not in SHAPES:
        v['shape'] = 'cube'
    for k, (lo, hi) in RANGES.items():
        if v.get(k) is None:
            continue
        try:
            v[k] = float(min(max(float(v[k]), lo), hi))
        except (TypeError, ValueError):
            v[k] = DEFAULTS[k]
    v['repeat'] = int(round(v['repeat'] or 1))
    ec = v['edge_color']
    if not (isinstance(ec, (list, tuple)) and len(ec) == 3):
        v['edge_color'] = DEFAULTS['edge_color']
    if not isinstance(v['faces'], dict):
        v['faces'] = {}
    return v


def rotation(rx, ry, rz):
    """Objekt -> Kamera: erst um z (in der Bildebene), dann um x (kippen), dann um y (drehen)"""
    ax, ay, az = (math.radians(a) for a in (rx, ry, rz))
    cx, sx, cy, sy, cz, sz = math.cos(ax), math.sin(ax), math.cos(ay), math.sin(ay), math.cos(az), math.sin(az)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Ry @ Rx @ Rz


def geometry(v, H, tex_aspect=1.0):
    """Maße in Bildpunkten: halbe Kantenlängen (Quader) bzw. Radius/halbe Höhe, Brennweite, Abstand, Hüllradius"""
    s = v['size'] * H / 2.0
    f = (H / 2.0) / math.tan(math.radians(v['fov']) / 2.0)
    sh = v['shape']
    if sh == 'cube':
        ext = (s, s, s)
        rb = s * math.sqrt(3)
    elif sh == 'plate':
        asp = v['aspect'] if v.get('aspect') else tex_aspect
        ext = (s * asp, s, max(s * v['depth'], 0.5))
        rb = math.sqrt(ext[0] ** 2 + ext[1] ** 2 + ext[2] ** 2)
    elif sh == 'sphere':
        ext = (s, s, s)
        rb = s
    else:                                            # Röhre: Radius s, halbe Höhe
        hh = s * v['height']
        ext = (s, hh, s)
        rb = math.hypot(s, hh)
    return {'ext': ext, 'f': f, 'D': f, 'rb': rb}


def screen_bbox(M2, W, H, g, ss=2):
    """Bereich im Ausgabebild, in dem das Objekt liegen kann (x0, y0, x1, y1) oder None"""
    f, D, rb = g['f'], g['D'], g['rb']
    if D - rb <= f * 0.02:
        return 0, 0, W, H
    r = f * rb / math.sqrt(max(D * D - rb * rb, 1e-6)) + 2
    cx, cy = W / 2.0, H / 2.0
    pts = np.array([[cx - r, cy - r, 1], [cx + r, cy - r, 1], [cx - r, cy + r, 1], [cx + r, cy + r, 1]], np.float64).T
    q = M2 @ pts
    if np.any(q[2] <= 1e-9):
        return 0, 0, W, H
    q = q[:2] / q[2]
    x0, y0 = max(0, int(math.floor(q[0].min())) - 1), max(0, int(math.floor(q[1].min())) - 1)
    x1, y1 = min(W, int(math.ceil(q[0].max())) + 1), min(H, int(math.ceil(q[1].max())) + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def _prep_texture(tex, max_w, max_h):
    """Textur höchstens so groß wie nötig (Mip-Stufe), damit verkleinerte Flächen nicht flimmern"""
    h, w = tex.shape[:2]
    sc = min(1.0, max(max_w / float(w), max_h / float(h)))
    if sc < 0.95:
        tex = cv2.resize(tex, (max(2, int(round(w * sc))), max(2, int(round(h * sc)))), interpolation=cv2.INTER_AREA)
    return tex


def _sample(tex, u, v, face_aspect, wrap=False):
    """Textur an den Punkten (u, v) in 0..1 abtasten -> (N, Kanäle); die Textur wird wie „cover“ auf das
    Seitenverhältnis der Fläche zugeschnitten"""
    h, w = tex.shape[:2]
    ta = w / float(h)
    if face_aspect is None or wrap:
        cu, cv = 1.0, 1.0
    elif ta > face_aspect:
        cu, cv = face_aspect / ta, 1.0
    else:
        cu, cv = 1.0, ta / face_aspect
    mx = ((0.5 + (np.ravel(u) - 0.5) * cu) * w - 0.5).astype(np.float32)
    my = ((0.5 + (np.ravel(v) - 0.5) * cv) * h - 0.5).astype(np.float32)
    n = mx.size
    cols = 4096                                       # remap verlangt Maße < 32767: Punkte in Zeilen legen
    rows = -(-n // cols)
    pad = rows * cols - n
    mx = np.pad(mx, (0, pad)).reshape(rows, cols)
    my = np.pad(my, (0, pad)).reshape(rows, cols)
    border = cv2.BORDER_WRAP if wrap else cv2.BORDER_REPLICATE
    out = cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=border)
    return out.reshape(rows * cols, -1)[:n]


def _box_hits(o, d, ext):
    """Strahl-Quader (Slab): t und getroffene Fläche (0..5 = +z vorne... siehe FACES) je Strahl"""
    hx, hy, hz = ext
    inv = 1.0 / np.where(np.abs(d) < 1e-12, 1e-12, d)
    lo = (-np.array(ext)[:, None] - o[:, None]) * inv
    hi = (np.array(ext)[:, None] - o[:, None]) * inv
    tmin, tmax = np.minimum(lo, hi), np.maximum(lo, hi)
    tn = tmin.max(axis=0)
    tf = tmax.min(axis=0)
    axis = tmin.argmax(axis=0)
    hit = (tn <= tf) & (tf > 1e-6)
    t = np.where(tn > 1e-6, tn, tf)
    return hit, t, axis


def render(v, textures, M2, W, H, ss=2, geom=None, light_dir=None, motion=None):
    """Objekt als vormult. float32 RGBA (H, W, 4). textures: {'main': RGBA, 'front': RGBA, ...}; M2: 3x3-Matrix
    Objektbild -> Ausgabebild (2D-Transformation des Clips). Kanten (Umriss und Flächengrenzen) werden mit
    ss x ss Unterproben geglättet, die Flächen selbst einmal je Bildpunkt aus der passend verkleinerten Textur.
    motion = [(v_a, M2_a, geom_a), (v_b, M2_b, geom_b)]: Zustand am Anfang/Ende der Verschlusszeit -> echte
    Bewegungsunschärfe: jeder Oberflächenpunkt wird auf beide Zeiten projiziert und entlang seiner Bahn verwischt
    (lückenlos, keine Doppelbilder); der Umriss verwischt mit."""
    out = np.zeros((H, W, 4), np.float32)
    main = textures.get('main')
    if main is None:
        return out
    g = geom or geometry(v, H, main.shape[1] / float(main.shape[0]))
    bb = screen_bbox(M2, W, H, g)
    if bb is None:
        return out
    x0, y0, x1, y1 = bb
    bw, bh = x1 - x0, y1 - y0
    try:
        Mi = np.linalg.inv(M2)
    except np.linalg.LinAlgError:
        return out
    f, D = g['f'], g['D']
    R = rotation(v['rot_x'], v['rot_y'], v['rot_z'])
    Rt = R.T
    o = Rt @ np.array([0.0, 0.0, -D])                # Kamera im Objektraum
    A = Rt @ np.array([[1 / f, 0, -W / 2.0 / f], [0, 1 / f, -H / 2.0 / f], [0, 0, 1]]) @ Mi   # Bildpunkt -> Strahl
    shape = v['shape']
    ext = g['ext']
    sc_tex = max(bw, bh) * 1.25
    tex_cache = {}
    light = R.T @ (LIGHT_DIR if light_dir is None else np.asarray(light_dir, np.float64))   # Licht im Objektraum

    def tex_for(face):
        key = face if face in textures else 'main'
        if key not in tex_cache:
            tex_cache[key] = _prep_texture(textures[key], sc_tex, sc_tex)
        return tex_cache[key]

    def shade(nobj, inside=False):
        lam = np.clip(light @ nobj, 0.0, 1.0)
        s = (1.0 - v['light']) + v['light'] * lam
        if inside:
            s = s * v['inside']
        return s.astype(np.float32)

    def trace(X, Y):
        """Farbe (N, 4) und Flächen-Nummer (N,; -1 = kein Treffer) für Bildpunkte X, Y des Ausgabebildes"""
        n = X.size
        Q = A @ np.stack([X, Y, np.ones(n)])          # Strahlrichtung (bis auf den Faktor w) im Objektraum
        w = (Mi[2] @ np.stack([X, Y, np.ones(n)]))
        valid = w > 1e-9
        d = Q / np.where(valid, w, 1.0)
        col = np.zeros((n, 4), np.float32)
        fid = np.full(n, -1, np.int8)
        qs = np.zeros((3, n))
        if shape in ('cube', 'plate'):
            hit, t, axis = _box_hits(o, d, ext)
            hit &= valid
            if not hit.any():
                return col, fid, qs
            hi = np.nonzero(hit)[0]
            p = o[:, None] + d[:, hi] * t[hi]
            ax = axis[hi]
            sign = np.sign(p[ax, np.arange(hi.size)])
            hx, hy, hz = ext
            specs = (                                 # Fläche, Auswahl, u, v, Seitenverhältnis, Normale (von außen richtig herum)
                ('front', (ax == 2) & (sign < 0), lambda q: (q[0] + hx) / (2 * hx), lambda q: (q[1] + hy) / (2 * hy), hx / hy, (0, 0, -1)),
                ('back', (ax == 2) & (sign > 0), lambda q: (hx - q[0]) / (2 * hx), lambda q: (q[1] + hy) / (2 * hy), hx / hy, (0, 0, 1)),
                ('right', (ax == 0) & (sign > 0), lambda q: (q[2] + hz) / (2 * hz), lambda q: (q[1] + hy) / (2 * hy), hz / hy, (1, 0, 0)),
                ('left', (ax == 0) & (sign < 0), lambda q: (hz - q[2]) / (2 * hz), lambda q: (q[1] + hy) / (2 * hy), hz / hy, (-1, 0, 0)),
                ('top', (ax == 1) & (sign < 0), lambda q: (q[0] + hx) / (2 * hx), lambda q: (hz - q[2]) / (2 * hz), hx / hz, (0, -1, 0)),
                ('bottom', (ax == 1) & (sign > 0), lambda q: (q[0] + hx) / (2 * hx), lambda q: (q[2] + hz) / (2 * hz), hx / hz, (0, 1, 0)),
            )
            for k, (face, m, fu, fv, fa, nrm) in enumerate(specs):
                if not m.any():
                    continue
                q = p[:, m]
                idx = hi[m]
                s = shade(np.array(nrm, np.float64))
                if shape == 'plate' and face not in ('front', 'back'):
                    c = np.empty((idx.size, 4), np.float32)
                    c[:, :3] = np.array(v['edge_color'], np.float32)[None] * s
                    c[:, 3] = 1.0
                else:
                    c = _sample(tex_for(face), fu(q), fv(q), fa).reshape(-1, 4).copy()
                    c[:, :3] *= s
                col[idx] = c
                fid[idx] = k
                qs[:, idx] = q
            return col, fid, qs
        r = ext[0]
        if shape == 'sphere':
            a = (d * d).sum(0)
            b = 2 * (o[:, None] * d).sum(0)
            c0 = float(o @ o) - r * r
            disc = b * b - 4 * a * c0
            sq = np.sqrt(np.maximum(disc, 0))
            t0, t1 = (-b - sq) / (2 * a), (-b + sq) / (2 * a)
            t = np.where(t0 > 1e-6, t0, t1)
            hits = [((disc >= 0) & valid & (t > 1e-6), t, False)]
        else:                                         # Röhre (offen, innen sichtbar)
            hh = ext[1]
            a = d[0] ** 2 + d[2] ** 2
            a = np.where(a < 1e-12, 1e-12, a)
            b = 2 * (o[0] * d[0] + o[2] * d[2])
            c0 = o[0] ** 2 + o[2] ** 2 - r * r
            disc = b * b - 4 * a * c0
            ok = (disc >= 0) & valid
            sq = np.sqrt(np.maximum(disc, 0))
            ta, tb = (-b - sq) / (2 * a), (-b + sq) / (2 * a)
            outer = ok & (ta > 1e-6) & (np.abs(o[1] + d[1] * ta) <= hh) & (c0 > 0)
            inner = ok & ~outer & (tb > 1e-6) & (np.abs(o[1] + d[1] * tb) <= hh)
            hits = [(outer, ta, False), (inner, tb, True)]
        for k, (m, tt, ins) in enumerate(hits):
            idx = np.nonzero(m)[0]
            if not idx.size:
                continue
            q = o[:, None] + d[:, idx] * tt[idx]
            lon = np.arctan2(q[0], -q[2])
            uu = np.mod(lon / (2 * math.pi) * v['repeat'] + 0.5, 1.0)     # Bildmitte vorne, Naht an der Seite
            if shape == 'sphere':
                nobj = q / r
                vv = np.arccos(np.clip(-q[1] / r, -1, 1)) / math.pi
            else:
                nobj = np.stack([q[0] / r, np.zeros(idx.size), q[2] / r]) * (-1 if ins else 1)
                vv = (q[1] + ext[1]) / (2 * ext[1])
            c = _sample(tex_for('main'), uu, vv, None, wrap=True).reshape(-1, 4).copy()
            c[:, :3] *= shade(nobj, inside=ins)[:, None]
            col[idx] = c
            fid[idx] = k
            qs[:, idx] = q
        return col, fid, qs

    X, Y = np.meshgrid(x0 + 0.5 + np.arange(bw, dtype=np.float64), y0 + 0.5 + np.arange(bh, dtype=np.float64))
    col, fid, qs = trace(X.ravel(), Y.ravel())
    img = col.reshape(bh, bw, 4)
    if ss > 1:
        F = fid.reshape(bh, bw)
        edge = np.zeros((bh, bw), bool)               # Umriss und Flächengrenzen: dort Unterproben
        edge[1:] |= F[1:] != F[:-1]
        edge[:-1] |= F[1:] != F[:-1]
        edge[:, 1:] |= F[:, 1:] != F[:, :-1]
        edge[:, :-1] |= F[:, 1:] != F[:, :-1]
        ey, ex = np.nonzero(edge)
        if ey.size:
            offs = (np.arange(ss) + 0.5) / ss - 0.5
            acc = np.zeros((ey.size, 4), np.float32)
            for oy in offs:
                for ox in offs:
                    c, _, _ = trace(x0 + ex + 0.5 + ox, y0 + ey + 0.5 + oy)
                    acc += c
            img[ey, ex] = acc / (ss * ss)
    out[y0:y1, x0:x1] = img
    if motion:
        hitm = fid >= 0
        if hitm.any():
            px = np.stack([X.ravel()[hitm], Y.ravel()[hitm]])
            ends = [_project(qs[:, hitm], st[0], st[1], st[2] or geometry(st[0], H, main.shape[1] / float(main.shape[0])), W, H) - px
                    for st in motion]
            out = _vector_blur(out, fid.reshape(bh, bw) >= 0, (x0, y0, x1, y1), ends[0], ends[1], W, H)
    return out


def _project(q, v, M2, g, W, H):
    """Punkte im Objektraum (3, N) -> Bildpunkte (2, N) im Ausgabebild für den Zustand v / M2 / g"""
    R = rotation(v['rot_x'], v['rot_y'], v['rot_z'])
    c = R @ q
    z = np.maximum(c[2] + g['D'], 1e-3)
    u = g['f'] * c[0] / z + W / 2.0
    w = g['f'] * c[1] / z + H / 2.0
    P = M2 @ np.stack([u, w, np.ones_like(u)])
    return P[:2] / np.where(np.abs(P[2]) < 1e-9, 1e-9, P[2])


def _vector_blur(img, hitmask, bb, va, vb, W, H):
    """Verwischen entlang der Bahn jedes Punktes (von va nach vb, relativ zum Bildpunkt). Außerhalb des Objekts gilt die
    Bewegung der nächsten Objektpunkte (weich gemittelt), damit auch der Umriss verwischt."""
    x0, y0, x1, y1 = bb
    va_f = np.zeros((2, H, W), np.float32)
    vb_f = np.zeros((2, H, W), np.float32)
    m = np.zeros((H, W), np.float32)
    m[y0:y1, x0:x1] = hitmask
    for dst, vec in ((va_f, va), (vb_f, vb)):
        for k in range(2):
            sub = np.zeros((y1 - y0, x1 - x0), np.float32)
            sub[hitmask] = vec[k]
            dst[k, y0:y1, x0:x1] = sub
    span = float(np.abs(vb - va).max()) if va.size else 0.0
    if span < 0.75:
        return img
    r = int(min(max(span, 3.0), 200.0))                 # Bewegung ins Umfeld tragen (Umriss verwischt mit)
    k = 2 * r + 1
    mb = cv2.blur(m, (k, k))
    for dst in (va_f, vb_f):
        for c in range(2):
            fill = cv2.blur(dst[c] * m, (k, k)) / np.maximum(mb, 1e-6)
            dst[c] = np.where(m > 0.5, dst[c], np.where(mb > 1e-4, fill, 0.0))
    n = int(np.clip(math.ceil(span / 1.5), 2, 32))
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32) + 0.5, np.arange(H, dtype=np.float32) + 0.5)
    acc = np.zeros_like(img)
    for i in range(n):
        u = i / (n - 1.0)
        mx = gx + va_f[0] + (vb_f[0] - va_f[0]) * u - 0.5
        my = gy + va_f[1] + (vb_f[1] - va_f[1]) * u - 0.5
        acc += cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return acc / n


CUBE_DIRS = {'left': ('rot_y', 90.0, 'right'), 'right': ('rot_y', -90.0, 'left'),
             'up': ('rot_x', -90.0, 'bottom'), 'down': ('rot_x', 90.0, 'top')}


def _cube_state(W, H, p, direction, zoom_out, light, fov):
    key, ang, face = CUBE_DIRS.get(direction, CUBE_DIRS['left'])
    hz = W / 2.0 if key == 'rot_y' else H / 2.0
    f = (H / 2.0) / math.tan(math.radians(fov) / 2.0)
    D = f + hz + float(zoom_out) * math.sin(math.pi * p) * 2 * hz
    v = dict(DEFAULTS, shape='cube', light=float(light), rot_x=0.0, rot_y=0.0, rot_z=0.0)
    v[key] = ang * p
    g = {'ext': (W / 2.0, H / 2.0, hz), 'f': f, 'D': D, 'rb': math.sqrt((W / 2.0) ** 2 + (H / 2.0) ** 2 + hz * hz)}
    return v, g, face


def cube_transition(A, B, p, direction='left', zoom_out=0.12, light=0.35, fov=50.0, p_a=None, p_b=None):
    """Würfel-Übergang: A liegt vorne, B auf der Seite, aus der er kommt; der Würfel dreht sich um 90°.
    Am Anfang und Ende füllt die Vorderseite genau das Bild (kein Sprung), dazwischen weicht der Würfel um zoom_out zurück.
    Licht von der Kamera: nur die schräg stehende Seite wird dunkler."""
    H, W = A.shape[:2]
    v, g, face = _cube_state(W, H, p, direction, zoom_out, light, fov)
    motion = None
    if p_a is not None and p_b is not None and abs(p_b - p_a) > 1e-6:
        motion = []
        for q in (p_a, p_b):
            vq, gq, _ = _cube_state(W, H, q, direction, zoom_out, light, fov)
            motion.append((vq, np.eye(3), gq))
    return render(v, {'main': A, 'front': A, face: B}, np.eye(3), W, H, geom=g, light_dir=(0.0, 0.0, -1.0), motion=motion)


def max_angular_speed(spec, t, dt):
    """größte Drehung (Grad) zwischen t - dt/2 und t + dt/2 (für die Bewegungsunschärfe)"""
    a, b = params(spec, t - dt / 2), params(spec, t + dt / 2)
    return max(abs(a[k] - b[k]) for k in ('rot_x', 'rot_y', 'rot_z')), abs(a['size'] - b['size'])


def describe(spec):
    v = params(spec or {}, 0.0)
    return '%s, Drehung %d/%d/%d°' % (SHAPE_LABELS[v['shape']], v['rot_x'], v['rot_y'], v['rot_z'])
